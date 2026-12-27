"""Early quantization compatibility check for Qwen3ForCausalLM on Colab (Linux + CUDA)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import tempfile
import traceback


PACKAGES_TO_CHECK = (
    "torch",
    "transformers",
    "safetensors",
    "accelerate",
    "bitsandbytes",
    "gptqmodel",
    "llmcompressor",
    "datasets",
)


def get_package_versions() -> dict[str, str]:
    """Return installed versions for core ML and quantization packages."""
    versions: dict[str, str] = {}
    for pkg in PACKAGES_TO_CHECK:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "NOT INSTALLED"
    return versions


def get_hardware_info() -> dict:
    """Collect OS, Python, PyTorch, and GPU metadata."""
    info: dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_vram_gb": None,
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception as exc:  # noqa: BLE001
        info["torch_error"] = repr(exc)
    return info


def build_and_save_tiny_qwen3(save_dir: Path) -> dict:
    """Create a tiny Qwen3ForCausalLM, save via safetensors, and verify AutoModel reload."""
    import torch
    from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(
        vocab_size=1024,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        intermediate_size=512,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        attention_bias=False,
        tie_word_embeddings=True,
    )
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    model.save_pretrained(save_dir, safe_serialization=True)

    reloaded = AutoModelForCausalLM.from_pretrained(save_dir)
    reloaded.eval()
    input_ids = torch.randint(0, cfg.vocab_size, (1, 16))
    with torch.inference_mode():
        orig_logits = model(input_ids).logits
        reload_logits = reloaded(input_ids).logits
        max_diff = float((orig_logits - reload_logits).abs().max().item())

    return {
        "status": "ok",
        "saved_files": sorted(p.name for p in save_dir.iterdir()),
        "reload_max_abs_diff": max_diff,
    }


def check_bitsandbytes(model_dir: Path, cuda_available: bool) -> dict:
    """Smoke-test 4-bit NF4 loading and forward pass with bitsandbytes."""
    if not _is_installed("bitsandbytes"):
        return {"status": "skipped", "reason": "bitsandbytes is not installed"}
    if not cuda_available:
        return {"status": "skipped", "reason": "CUDA GPU is required for bitsandbytes 4-bit check"}

    try:
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        qmodel = AutoModelForCausalLM.from_pretrained(
            model_dir,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
        qmodel.eval()
        input_ids = torch.randint(0, 1024, (1, 16), device="cuda")
        with torch.inference_mode():
            logits = qmodel(input_ids).logits
        return {
            "status": "ok",
            "logits_shape": list(logits.shape),
            "logits_finite": bool(torch.isfinite(logits).all().item()),
        }
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "error": repr(exc), "traceback": traceback.format_exc()}


def check_gptqmodel(model_dir: Path, cuda_available: bool, run_smoke_quant: bool) -> dict:
    """Check gptqmodel support for Qwen3ForCausalLM and optionally run a tiny 4-bit quant."""
    if not _is_installed("gptqmodel"):
        return {"status": "skipped", "reason": "gptqmodel is not installed"}

    result: dict = {"status": "ok", "smoke_quant_ran": False}
    try:
        import gptqmodel
        from gptqmodel.models.auto import MODEL_MAP

        supported = "qwen3" in MODEL_MAP
        result["qwen3_in_model_map"] = supported
        result["model_class"] = repr(MODEL_MAP.get("qwen3"))
        if not supported:
            result["status"] = "unsupported"
            return result

        if run_smoke_quant:
            if not cuda_available:
                result["smoke_quant_status"] = "skipped (requires CUDA)"
                return result
            import torch
            from gptqmodel import GPTQModel, QuantizeConfig

            calib_data = [
                {
                    "input_ids": torch.randint(0, 1024, (1, 32)).squeeze(0).tolist(),
                    "attention_mask": [1] * 32,
                }
                for _ in range(2)
            ]
            quant_cfg = QuantizeConfig(bits=4, group_size=128)
            qmodel = GPTQModel.load(str(model_dir), quantize_config=quant_cfg)
            qmodel.quantize(calib_data)
            with tempfile.TemporaryDirectory() as out_dir:
                qmodel.save(out_dir)
                result["saved_quant_files"] = sorted(p.name for p in Path(out_dir).iterdir())
            result["smoke_quant_ran"] = True
            result["smoke_quant_status"] = "ok"
        return result
    except Exception as exc:  # noqa: BLE001
        result["status"] = "error"
        result["error"] = repr(exc)
        result["traceback"] = traceback.format_exc()
        return result


def check_llmcompressor(model_dir: Path, cuda_available: bool, run_smoke_quant: bool) -> dict:
    """Check llmcompressor (AWQ & GPTQ successor) availability and optionally run AWQ smoke test."""
    if not _is_installed("llmcompressor"):
        return {"status": "skipped", "reason": "llmcompressor is not installed"}

    result: dict = {"status": "ok", "smoke_quant_ran": False}
    try:
        from llmcompressor import oneshot

        awq_mod = None
        for mod_path in ("llmcompressor.modifiers.awq", "llmcompressor.modifiers.transform.awq"):
            try:
                awq_mod = getattr(__import__(mod_path, fromlist=["AWQModifier"]), "AWQModifier")
                break
            except (ImportError, AttributeError):
                continue

        gptq_mod = None
        for mod_path in ("llmcompressor.modifiers.quantization", "llmcompressor.modifiers.gptq"):
            try:
                gptq_mod = getattr(__import__(mod_path, fromlist=["GPTQModifier"]), "GPTQModifier")
                break
            except (ImportError, AttributeError):
                continue

        result["oneshot_available"] = callable(oneshot)
        result["awq_modifier_available"] = awq_mod is not None
        result["gptq_modifier_available"] = gptq_mod is not None

        if run_smoke_quant:
            if not cuda_available:
                result["smoke_quant_status"] = "skipped (requires CUDA)"
                return result
            if awq_mod is None:
                result["status"] = "error"
                result["error"] = "AWQModifier not found in llmcompressor"
                return result
            from datasets import Dataset
            import torch
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="auto")
            calib_ds = Dataset.from_dict(
                {
                    "input_ids": [torch.randint(0, 1024, (32,)).tolist() for _ in range(2)],
                    "attention_mask": [[1] * 32 for _ in range(2)],
                }
            )
            recipe = awq_mod(ignore=["lm_head"], scheme="W4A16_ASYM", targets=["Linear"])
            with tempfile.TemporaryDirectory() as out_dir:
                oneshot(
                    model=model,
                    dataset=calib_ds,
                    recipe=recipe,
                    output_dir=out_dir,
                    max_seq_length=32,
                    num_calibration_samples=2,
                )
                result["saved_quant_files"] = sorted(p.name for p in Path(out_dir).iterdir())
            result["smoke_quant_ran"] = True
            result["smoke_quant_status"] = "ok"
        return result
    except Exception as exc:  # noqa: BLE001
        result["status"] = "error"
        result["error"] = repr(exc)
        result["traceback"] = traceback.format_exc()
        return result


def _is_installed(pkg: str) -> bool:
    try:
        importlib.metadata.version(pkg)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/week02/colab_quant_compat.json"),
        help="Path to write JSON compatibility report.",
    )
    parser.add_argument(
        "--run-gptq",
        action="store_true",
        help="Run a tiny 2-sample GPTQ 4-bit quantization smoke test via gptqmodel.",
    )
    parser.add_argument(
        "--run-awq",
        action="store_true",
        help="Run a tiny 2-sample AWQ 4-bit quantization smoke test via llmcompressor.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hardware = get_hardware_info()
    packages = get_package_versions()

    report: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware,
        "packages": packages,
        "checks": {},
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        model_dir = Path(tmp_dir) / "tiny_qwen3"
        try:
            report["checks"]["hf_qwen3_roundtrip"] = build_and_save_tiny_qwen3(model_dir)
        except Exception as exc:  # noqa: BLE001
            report["checks"]["hf_qwen3_roundtrip"] = {
                "status": "error",
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }

        if report["checks"]["hf_qwen3_roundtrip"].get("status") == "ok":
            cuda_ok = bool(hardware.get("cuda_available"))
            report["checks"]["bitsandbytes_nf4"] = check_bitsandbytes(model_dir, cuda_ok)
            report["checks"]["gptqmodel"] = check_gptqmodel(model_dir, cuda_ok, args.run_gptq)
            report["checks"]["llmcompressor_awq"] = check_llmcompressor(model_dir, cuda_ok, args.run_awq)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote compatibility report to: {args.output}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
