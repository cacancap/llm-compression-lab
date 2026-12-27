"""Post-Training Quantization (PTQ) utilities for Week 4 (`bitsandbytes`, `GPTQ`, `AWQ`)."""

from __future__ import annotations

from datetime import datetime, timezone
import gc
import importlib.metadata
import json
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn

from .checkpoint import push_hf_pretrained_to_hub
from .data import MemmapTokenDataset
from .train import set_seed


def get_quant_package_versions() -> dict[str, str]:
    """Return installed versions of quantization & inference packages."""
    pkgs = (
        "torch",
        "transformers",
        "safetensors",
        "accelerate",
        "bitsandbytes",
        "llmcompressor",
        "compressed-tensors",
        "gptqmodel",
        "datasets",
    )
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "NOT INSTALLED"
    return versions


def import_llmcompressor_modifiers() -> tuple[Any, Any, Any]:
    """Import `(oneshot, GPTQModifier, AWQModifier)` resiliently across `llmcompressor` versions."""
    from llmcompressor import oneshot

    gptq_mod = None
    for mod_path in ("llmcompressor.modifiers.quantization", "llmcompressor.modifiers.gptq"):
        try:
            module = __import__(mod_path, fromlist=["GPTQModifier"])
            gptq_mod = getattr(module, "GPTQModifier")
            break
        except (ImportError, AttributeError):
            continue
    if gptq_mod is None:
        raise ImportError("Could not import GPTQModifier from llmcompressor.")

    awq_mod = None
    for mod_path in ("llmcompressor.modifiers.awq", "llmcompressor.modifiers.transform.awq"):
        try:
            module = __import__(mod_path, fromlist=["AWQModifier"])
            awq_mod = getattr(module, "AWQModifier")
            break
        except (ImportError, AttributeError):
            continue
    if awq_mod is None:
        raise ImportError("Could not import AWQModifier from llmcompressor.")

    return oneshot, gptq_mod, awq_mod


def load_calibration_samples(
    data_dir: str | Path,
    num_samples: int = 256,
    seq_len: int = 512,
) -> dict[str, Any]:
    """Load fixed calibration token windows strictly from `train.bin` + `calib_indices.json`.

    Raises ValueError if `calib_indices.json` does not come from the `train` split to
    guarantee zero validation/test leakage.
    """
    data_path = Path(data_dir)
    calib_file = data_path / "calib_indices.json"
    train_bin = data_path / "train.bin"
    if not calib_file.exists():
        raise FileNotFoundError(f"Missing calibration index file: {calib_file}")
    if not train_bin.exists():
        raise FileNotFoundError(f"Missing train binary cache: {train_bin}")

    calib_meta = json.loads(calib_file.read_text(encoding="utf-8"))
    source_split = calib_meta.get("source_split")
    if source_split != "train":
        raise ValueError(
            f"Calibration data must come strictly from 'train' split, got source_split={source_split!r}."
        )

    saved_seq_len = int(calib_meta.get("seq_len", seq_len))
    if saved_seq_len != int(seq_len):
        raise ValueError(f"Calibration seq_len mismatch: file has {saved_seq_len}, requested {seq_len}.")

    indices: list[int] = [int(i) for i in calib_meta["chunk_indices"][:num_samples]]
    if not indices:
        raise ValueError("Calibration chunk_indices is empty.")

    input_ids_list: list[list[int]] = []
    attention_masks: list[list[int]] = []
    with MemmapTokenDataset(train_bin, seq_len=seq_len) as ds:
        for idx in indices:
            x, _ = ds[idx]
            ids = x.tolist()
            input_ids_list.append(ids)
            attention_masks.append([1] * len(ids))

    return {
        "source_split": source_split,
        "seed": int(calib_meta.get("seed", 42)),
        "seq_len": int(seq_len),
        "num_samples": len(indices),
        "chunk_indices_preview": indices[:10],
        "input_ids": input_ids_list,
        "attention_mask": attention_masks,
    }


def summarize_model_footprint(model: nn.Module, save_dir: str | Path | None = None) -> dict[str, Any]:
    """Summarize parameter/layer breakdown, GPU VRAM footprint, and on-disk checkpoint size."""
    total_param_bytes = 0
    seen_storage: set[int] = set()
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr in seen_storage:
            continue
        seen_storage.add(ptr)
        total_param_bytes += p.numel() * p.element_size()

    linear_layers_total = 0
    transformer_linear_layers = 0
    quantized_modules = 0
    embed_params = 0

    for name, module in model.named_modules():
        cls_name = module.__class__.__name__.lower()
        if isinstance(module, nn.Embedding):
            embed_params += module.weight.numel()
        if isinstance(module, nn.Linear):
            linear_layers_total += 1
            if "lm_head" not in name:
                transformer_linear_layers += 1
        if any(tag in cls_name for tag in ("4bit", "8bit", "quantlinear", "compressedlinear")) or (
            hasattr(module, "quantization_scheme") and getattr(module, "quantization_scheme") is not None
        ):
            quantized_modules += 1

    disk_summary: dict[str, Any] = {"disk_dir": None, "safetensors_mb": None, "total_dir_mb": None}
    if save_dir is not None:
        sdir = Path(save_dir)
        if sdir.exists():
            st_bytes = sum(p.stat().st_size for p in sdir.glob("*.safetensors"))
            all_bytes = sum(p.stat().st_size for p in sdir.rglob("*") if p.is_file())
            disk_summary = {
                "disk_dir": str(sdir),
                "safetensors_mb": round(st_bytes / (1024**2), 2),
                "total_dir_mb": round(all_bytes / (1024**2), 2),
            }

    vram_allocated_mb = (
        round(torch.cuda.memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
    )
    vram_reserved_mb = (
        round(torch.cuda.memory_reserved() / (1024**2), 2) if torch.cuda.is_available() else 0.0
    )

    return {
        "in_memory_param_mb": round(total_param_bytes / (1024**2), 2),
        "embed_params": int(embed_params),
        "linear_layers_total": int(linear_layers_total),
        "transformer_linear_layers": int(transformer_linear_layers),
        "quantized_modules_detected": int(quantized_modules),
        "vram_allocated_mb": vram_allocated_mb,
        "vram_reserved_mb": vram_reserved_mb,
        **disk_summary,
    }


@torch.inference_mode()
def run_sanity_check_and_generate(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_p: float = 0.9,
    seed: int = 42,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify finite forward logits and generate 5 fixed stories for qualitative comparison."""
    model.eval()
    probe = tokenizer(prompts[0], return_tensors="pt", add_special_tokens=False)
    probe_ids = probe["input_ids"].to(device)
    logits = model(probe_ids).logits
    sanity = {
        "probe_logits_shape": list(logits.shape),
        "logits_finite": bool(torch.isfinite(logits).all().item()),
        "logits_dtype": str(logits.dtype),
    }
    if not sanity["logits_finite"]:
        raise RuntimeError("Quantized model produced non-finite logits (NaN/Inf)!")

    samples: list[dict[str, Any]] = []
    for idx, prompt in enumerate(prompts, start=1):
        set_seed(seed + idx)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            temperature=temperature if temperature > 0.0 else None,
            top_p=top_p if temperature > 0.0 else None,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        new_tokens = gen_ids[0, inputs["input_ids"].shape[1] :]
        samples.append(
            {
                "id": idx,
                "prompt": prompt,
                "prompt_tokens": int(inputs["input_ids"].shape[1]),
                "generated_tokens": int(new_tokens.shape[0]),
                "completion": tokenizer.decode(new_tokens, skip_special_tokens=True),
                "full_text": tokenizer.decode(gen_ids[0], skip_special_tokens=True),
            }
        )
    return sanity, samples


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _resolve_dtype(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype {name!r}; expected one of {list(mapping)}.")
    return mapping[name]


def quantize_bnb(
    base_repo: str,
    base_revision: str | None,
    method_name: str,
    method_cfg: dict[str, Any],
    prompts: list[str],
    gen_cfg: dict[str, Any],
    output_dir: str | Path,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """On-the-fly quantization with `bitsandbytes` (`bnb-int8` or `bnb-nf4`)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("bitsandbytes quantization requires a CUDA GPU (run on Colab L4).")

    _cleanup_cuda()
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(base_repo, revision=base_revision, token=hf_token)

    if method_name == "bnb-int8":
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
    elif method_name == "bnb-nf4":
        compute_dtype = _resolve_dtype(method_cfg.get("compute_dtype", "bfloat16"))
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=method_cfg.get("quant_type", "nf4"),
            bnb_4bit_use_double_quant=bool(method_cfg.get("double_quant", True)),
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        raise ValueError(f"Unsupported bitsandbytes method: {method_name!r}")

    model = AutoModelForCausalLM.from_pretrained(
        base_repo,
        revision=base_revision,
        token=hf_token,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    quant_seconds = time.perf_counter() - t0
    footprint = summarize_model_footprint(model)
    device = next(model.parameters()).device
    sanity, samples = run_sanity_check_and_generate(
        model,
        tokenizer=tokenizer,
        prompts=prompts,
        device=device,
        max_new_tokens=int(gen_cfg.get("max_new_tokens", 80)),
        temperature=float(gen_cfg.get("temperature", 0.8)),
        top_p=float(gen_cfg.get("top_p", 0.9)),
        seed=int(gen_cfg.get("seed", 42)),
    )
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)

    del model
    _cleanup_cuda()

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": method_name,
        "algorithm": method_cfg.get("algorithm"),
        "backend": "bitsandbytes",
        "bits": int(method_cfg["bits"]),
        "base_model_repo": base_repo,
        "base_model_revision": base_revision,
        "calibration": None,
        "quant_config": bnb_cfg.to_dict(),
        "gpu_name": torch.cuda.get_device_name(0),
        "packages": get_quant_package_versions(),
        "footprint": footprint,
        "peak_vram_mb": peak_vram_mb,
        "sanity_check": sanity,
        "elapsed_seconds": round(quant_seconds, 2),
        "hf_quant_repo_id": None,
        "hf_quant_revision": None,
    }
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{method_name}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / f"{method_name}_samples.json").write_text(
        json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def quantize_with_llmcompressor(
    base_repo: str,
    base_revision: str | None,
    method_name: str,
    method_cfg: dict[str, Any],
    calib_data: dict[str, Any],
    save_dir: str | Path,
    prompts: list[str],
    gen_cfg: dict[str, Any],
    output_dir: str | Path,
    hf_token: str | None = None,
    hf_quant_repo_id: str | None = None,
) -> dict[str, Any]:
    """Static PTQ (`gptq-w4` or `awq-w4`) via unified `llmcompressor` (`oneshot`)."""
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError(f"{method_name} quantization requires a CUDA GPU (run on Colab L4).")

    oneshot, GPTQModifier, AWQModifier = import_llmcompressor_modifiers()
    _cleanup_cuda()

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(base_repo, revision=base_revision, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        base_repo,
        revision=base_revision,
        token=hf_token,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    calib_ds = Dataset.from_dict(
        {
            "input_ids": calib_data["input_ids"],
            "attention_mask": calib_data["attention_mask"],
        }
    )

    ignore_layers = list(method_cfg.get("ignore", ["lm_head"]))
    scheme = str(method_cfg.get("scheme", "W4A16"))
    if method_name == "gptq-w4":
        recipe = GPTQModifier(
            targets="Linear",
            scheme=scheme,
            ignore=ignore_layers,
        )
    elif method_name == "awq-w4":
        recipe = AWQModifier(
            targets=["Linear"],
            scheme=scheme,
            ignore=ignore_layers,
        )
    else:
        raise ValueError(f"Unsupported llmcompressor method: {method_name!r}")

    oneshot(
        model=model,
        dataset=calib_ds,
        recipe=recipe,
        output_dir=str(save_path),
        max_seq_length=int(calib_data["seq_len"]),
        num_calibration_samples=int(calib_data["num_samples"]),
    )
    tokenizer.save_pretrained(save_path)
    quant_seconds = time.perf_counter() - t0

    # Release calibration graph and reload cleanly from saved compressed safetensors to verify roundtrip
    del model
    _cleanup_cuda()

    reloaded = AutoModelForCausalLM.from_pretrained(
        save_path,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    footprint = summarize_model_footprint(reloaded, save_dir=save_path)
    device = next(reloaded.parameters()).device
    sanity, samples = run_sanity_check_and_generate(
        reloaded,
        tokenizer=tokenizer,
        prompts=prompts,
        device=device,
        max_new_tokens=int(gen_cfg.get("max_new_tokens", 80)),
        temperature=float(gen_cfg.get("temperature", 0.8)),
        top_p=float(gen_cfg.get("top_p", 0.9)),
        seed=int(gen_cfg.get("seed", 42)),
    )
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)

    del reloaded
    _cleanup_cuda()

    hf_quant_revision: str | None = None
    if hf_quant_repo_id:
        hf_quant_revision = push_hf_pretrained_to_hub(
            save_path,
            repo_id=hf_quant_repo_id,
            commit_message=(
                f"Week 4 PTQ {method_name} ({scheme}, {calib_data['num_samples']} train calib samples) "
                f"from {base_repo}@{base_revision}"
            ),
            token=hf_token,
            private=True,
        )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "method": method_name,
        "algorithm": method_cfg.get("algorithm"),
        "backend": "llmcompressor",
        "bits": int(method_cfg["bits"]),
        "group_size": int(method_cfg.get("group_size", 128)),
        "scheme": scheme,
        "ignore": ignore_layers,
        "base_model_repo": base_repo,
        "base_model_revision": base_revision,
        "calibration": {
            "source_split": calib_data["source_split"],
            "seed": calib_data["seed"],
            "seq_len": calib_data["seq_len"],
            "num_samples": calib_data["num_samples"],
            "chunk_indices_preview": calib_data["chunk_indices_preview"],
        },
        "gpu_name": torch.cuda.get_device_name(0),
        "packages": get_quant_package_versions(),
        "footprint": footprint,
        "peak_vram_mb": peak_vram_mb,
        "sanity_check": sanity,
        "elapsed_seconds": round(quant_seconds, 2),
        "saved_dir": str(save_path),
        "hf_quant_repo_id": hf_quant_repo_id,
        "hf_quant_revision": hf_quant_revision,
    }
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{method_name}_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / f"{method_name}_samples.json").write_text(
        json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
