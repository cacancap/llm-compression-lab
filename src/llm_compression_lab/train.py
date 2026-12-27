"""Training loop, overfit sanity check, attention/gradient diagnostics, and teacher eval."""

from __future__ import annotations

from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn

from .checkpoint import (
    atomic_copy_file,
    load_best_checkpoint,
    load_latest_checkpoint,
    push_hf_pretrained_to_hub,
    save_atomic_checkpoint,
)
from .data import DeterministicChunkBatcher, MemmapTokenDataset
from .model import MiniQwen3ForCausalLM, Qwen3StudentConfig


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_autocast_context(device: torch.device, dtype_name: str):
    if device.type != "cuda":
        return nullcontext()
    if dtype_name == "bfloat16":
        if torch.cuda.is_bf16_supported():
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    if dtype_name == "float16":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def build_adamw_optimizer(
    raw_model: MiniQwen3ForCausalLM,
    lr: float,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Create AdamW with weight decay ONLY on 2D Transformer projection matrices (not embed/norms)."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen_ids: set[int] = set()

    for name, param in raw_model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        is_embed_or_head = "embed_tokens" in name or "lm_head" in name
        if param.ndim >= 2 and not is_embed_or_head:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay, "group_name": "decay"},
        {"params": no_decay_params, "weight_decay": 0.0, "group_name": "no_decay"},
    ]

    use_fused = raw_model.model.embed_tokens.weight.device.type == "cuda"
    kwargs: dict[str, Any] = {"lr": lr, "betas": betas, "eps": eps}
    if use_fused:
        try:
            return torch.optim.AdamW(param_groups, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(param_groups, **kwargs)


def get_cosine_lr(
    step: int,
    max_steps: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine decay down to `min_lr`."""
    if warmup_steps > 0 and step < warmup_steps:
        return lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr
    decay_steps = max(1, max_steps - warmup_steps)
    progress = float(step - warmup_steps) / float(decay_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (lr - min_lr)


def compute_layer_grad_norms(raw_model: MiniQwen3ForCausalLM) -> dict[str, float]:
    """Compute L2 gradient norms by component to verify healthy backpropagation."""
    last_idx = max(0, len(raw_model.model.layers) - 1)
    buckets: dict[str, float] = {
        "total": 0.0,
        "embed_tokens": 0.0,
        "layer_first": 0.0,
        "layer_last": 0.0,
        "self_attn": 0.0,
        "mlp": 0.0,
    }
    seen_ids: set[int] = set()
    for name, param in raw_model.named_parameters():
        if param.grad is None or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        sq = float(param.grad.detach().float().pow(2).sum().item())
        buckets["total"] += sq
        if "embed_tokens" in name:
            buckets["embed_tokens"] += sq
        if name.startswith("model.layers.0."):
            buckets["layer_first"] += sq
        if name.startswith(f"model.layers.{last_idx}."):
            buckets["layer_last"] += sq
        if ".self_attn." in name:
            buckets["self_attn"] += sq
        if ".mlp." in name:
            buckets["mlp"] += sq
    return {k: math.sqrt(v) for k, v in buckets.items()}


@torch.inference_mode()
def evaluate_student_val(
    eval_model: nn.Module,
    val_dataset: MemmapTokenDataset,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    dtype_name: str,
) -> dict[str, float]:
    """Evaluate average cross-entropy loss and perplexity on fixed validation chunks."""
    was_training = eval_model.training
    eval_model.eval()
    num_chunks = len(val_dataset)
    total_needed = min(num_chunks, batch_size * max_batches)
    losses: list[float] = []
    tokens_evaluated = 0

    for start in range(0, total_needed, batch_size):
        end = min(start + batch_size, total_needed)
        x, y = val_dataset.get_batch(range(start, end))
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with get_autocast_context(device, dtype_name):
            _, loss = eval_model(x, targets=y)
        assert loss is not None
        losses.append(float(loss.item()))
        tokens_evaluated += int(y.numel())

    if was_training:
        eval_model.train()

    avg_loss = sum(losses) / max(1, len(losses))
    ppl = math.exp(min(avg_loss, 20.0))
    return {
        "val_loss": avg_loss,
        "val_perplexity": ppl,
        "val_tokens_evaluated": float(tokens_evaluated),
    }


def write_history_csv(history: list[dict[str, Any]], csv_path: Path, backup_path: Path | None = None) -> None:
    if not history:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in history:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    tmp_path = csv_path.with_name(csv_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow(row)
    tmp_path.replace(csv_path)
    if backup_path is not None:
        atomic_copy_file(csv_path, backup_path)


def plot_loss_curve(history: list[dict[str, Any]], out_path: Path) -> bool:
    """Lazy-import matplotlib to plot train/val loss curve; returns False if unavailable."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not installed; skipping loss_curve.png generation.")
        return False

    train_steps = [r["step"] for r in history if r.get("train_loss") is not None]
    train_losses = [r["train_loss"] for r in history if r.get("train_loss") is not None]
    val_steps = [r["step"] for r in history if r.get("val_loss") is not None]
    val_losses = [r["val_loss"] for r in history if r.get("val_loss") is not None]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    if train_steps:
        ax.plot(train_steps, train_losses, label="Train Loss", linewidth=1.6)
    if val_steps:
        ax.plot(val_steps, val_losses, label="Validation Loss", marker="o", markersize=4, linewidth=1.8)
    ax.set_xlabel("Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Week 03 — Mini-Qwen3 Training & Validation Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def plot_attention_heatmap(
    raw_model: MiniQwen3ForCausalLM,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    out_path: Path,
) -> bool:
    """Lazy-import matplotlib to plot Layer 0 & last-layer causal attention heatmaps."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not installed; skipping attention_heatmap.png generation.")
        return False

    raw_model.eval()
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"][:, :24].to(device)
    tokens = [tokenizer.decode([tid]).replace("\n", "\\n") for tid in input_ids[0].tolist()]

    all_attn = raw_model.collect_attention_weights(input_ids)
    layer_indices = [0, len(all_attn) - 1] if len(all_attn) > 1 else [0]

    fig, axes = plt.subplots(1, len(layer_indices), figsize=(6 * len(layer_indices), 5))
    if len(layer_indices) == 1:
        axes = [axes]
    for ax, layer_idx in zip(axes, layer_indices):
        mat = all_attn[layer_idx][0, 0].float().numpy()  # head 0
        im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=0.0, vmax=float(mat.max()))
        ax.set_title(f"Layer {layer_idx} — Head 0 Causal Attention")
        ax.set_xticks(range(len(tokens)))
        ax.set_yticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=60, ha="right", fontsize=8)
        ax.set_yticklabels(tokens, fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


@torch.inference_mode()
def generate_samples_from_hf_dir(
    hf_model_dir: str | Path,
    prompts: list[str],
    device: torch.device,
    max_new_tokens: int = 80,
    temperature: float = 0.8,
    top_p: float = 0.9,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Reload exported `safetensors` checkpoint via AutoModelForCausalLM and generate samples."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(hf_model_dir)
    model = AutoModelForCausalLM.from_pretrained(hf_model_dir).to(device).eval()

    results: list[dict[str, Any]] = []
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
        results.append(
            {
                "id": idx,
                "prompt": prompt,
                "prompt_tokens": int(inputs["input_ids"].shape[1]),
                "generated_tokens": int(new_tokens.shape[0]),
                "completion": tokenizer.decode(new_tokens, skip_special_tokens=True),
                "full_text": tokenizer.decode(gen_ids[0], skip_special_tokens=True),
            }
        )
    return results


def run_overfit_check(
    model_cfg: Qwen3StudentConfig,
    overfit_cfg: dict[str, Any],
    output_dir: str | Path,
    device: torch.device,
    seed: int = 42,
) -> dict[str, Any]:
    """Overfit a single small batch to verify forward/loss/backward/optimizer pipeline."""
    set_seed(seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    batch_size = int(overfit_cfg.get("batch_size", 2))
    seq_len = int(overfit_cfg.get("seq_len", 128))
    steps = int(overfit_cfg.get("steps", 150))
    lr = float(overfit_cfg.get("lr", 1e-3))
    dtype_name = str(overfit_cfg.get("dtype", "bfloat16"))

    raw_model = MiniQwen3ForCausalLM(model_cfg).to(device).train()
    optimizer = build_adamw_optimizer(raw_model, lr=lr, weight_decay=0.0)

    # Fixed single batch (length seq_len + 1 sliced to non-contiguous inputs/targets)
    batch_tokens = torch.randint(0, model_cfg.vocab_size, (batch_size, seq_len + 1), device=device)
    x = batch_tokens[:, :-1]
    y = batch_tokens[:, 1:]

    losses: list[dict[str, float | int]] = []
    start_time = time.perf_counter()
    final_grad_norms: dict[str, float] = {}

    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with get_autocast_context(device, dtype_name):
            _, loss = raw_model(x, targets=y)
        assert loss is not None
        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite loss at overfit step {step}: {loss_val}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        if step in (0, steps - 1):
            final_grad_norms = compute_layer_grad_norms(raw_model)
        optimizer.step()

        if step == 0 or (step + 1) % 25 == 0 or step == steps - 1:
            losses.append({"step": step, "loss": loss_val})
            print(f"[overfit] step={step:4d}/{steps} loss={loss_val:.4f}")

    elapsed = time.perf_counter() - start_time
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "overfit",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "dtype": dtype_name,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "steps": steps,
        "lr": lr,
        "seed": seed,
        "parameter_counts": raw_model.count_parameters(),
        "initial_loss": losses[0]["loss"],
        "final_loss": losses[-1]["loss"],
        "loss_trace": losses,
        "final_grad_norms": final_grad_norms,
        "elapsed_seconds": round(elapsed, 2),
        "peak_vram_mb": peak_vram_mb,
    }
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "overfit_check.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


@torch.inference_mode()
def evaluate_hf_teacher_perplexity(
    model_id: str,
    val_bin_path: str | Path,
    seq_len: int,
    output_path: str | Path,
    batch_size: int = 8,
    max_batches: int = 50,
    device: torch.device | None = None,
    revision: str | None = None,
) -> dict[str, Any]:
    """Measure zero-shot validation loss & perplexity of Teacher `Qwen/Qwen3-0.6B-Base` on `val.bin`."""
    from transformers import AutoModelForCausalLM

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    load_kwargs: dict[str, Any] = {}
    if revision:
        load_kwargs["revision"] = revision
    if device.type == "cuda":
        load_kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    t0 = time.perf_counter()
    teacher = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).to(device).eval()

    with MemmapTokenDataset(val_bin_path, seq_len=seq_len) as val_ds:
        num_chunks = len(val_ds)
        total_needed = min(num_chunks, batch_size * max_batches)
        losses: list[float] = []
        tokens_evaluated = 0
        for start in range(0, total_needed, batch_size):
            end = min(start + batch_size, total_needed)
            x, y = val_ds.get_batch(range(start, end))
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = teacher(x).logits
            loss = nn.functional.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            losses.append(float(loss.item()))
            tokens_evaluated += int(y.numel())

    avg_loss = sum(losses) / max(1, len(losses))
    ppl = math.exp(min(avg_loss, 20.0))
    elapsed = time.perf_counter() - t0

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "teacher_model_id": model_id,
        "requested_revision": revision,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "seq_len": seq_len,
        "val_tokens_evaluated": tokens_evaluated,
        "val_loss": avg_loss,
        "val_perplexity": ppl,
        "elapsed_seconds": round(elapsed, 2),
    }
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_training(
    model_cfg: Qwen3StudentConfig,
    train_cfg: dict[str, Any],
    data_dir: str | Path,
    work_dir: str | Path,
    output_dir: str | Path,
    device: torch.device,
    backup_dir: str | Path | None = None,
    resume: bool = False,
    compile_model: bool = False,
    use_wandb: bool = False,
    wandb_project: str = "llm-compression-lab",
    wandb_run_name: str | None = None,
    hf_repo_id: str | None = None,
    hf_token: str | None = None,
    tokenizer_id: str | None = None,
    prompts: list[str] | None = None,
) -> dict[str, Any]:
    """Full Week 3 training loop with raw_model/compile split, atomic checkpoints, and diagnostics."""
    seed = int(train_cfg.get("seed", 42))
    set_seed(seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    seq_len = int(train_cfg["seq_len"])
    micro_batch_size = int(train_cfg["micro_batch_size"])
    grad_accum_steps = int(train_cfg["grad_accum_steps"])
    seqs_per_step = micro_batch_size * grad_accum_steps
    tokens_per_step = seqs_per_step * seq_len
    max_steps = int(train_cfg["max_steps"])
    lr = float(train_cfg["lr"])
    min_lr = float(train_cfg["min_lr"])
    warmup_steps = int(train_cfg["warmup_steps"])
    weight_decay = float(train_cfg.get("weight_decay", 0.1))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    dtype_name = str(train_cfg.get("dtype", "bfloat16"))
    log_interval = int(train_cfg.get("log_interval", 50))
    eval_interval = int(train_cfg.get("eval_interval", 200))
    eval_batches = int(train_cfg.get("eval_batches", 50))
    save_interval = int(train_cfg.get("save_interval", 500))

    data_path = Path(data_dir)
    work_path = Path(work_dir)
    out_path = Path(output_dir)
    backup_path = Path(backup_dir) if backup_dir is not None else None
    work_path.mkdir(parents=True, exist_ok=True)
    out_path.mkdir(parents=True, exist_ok=True)

    train_ds = MemmapTokenDataset(data_path / "train.bin", seq_len=seq_len)
    val_ds = MemmapTokenDataset(data_path / "val.bin", seq_len=seq_len)
    batcher = DeterministicChunkBatcher(train_ds, seqs_per_step=seqs_per_step, seed=seed)

    # Always keep `raw_model` unwrapped for clean state_dict, grad_norm, and HF export
    raw_model = MiniQwen3ForCausalLM(model_cfg).to(device)
    optimizer = build_adamw_optimizer(raw_model, lr=lr, weight_decay=weight_decay)

    local_last = work_path / "last.pt"
    local_best = work_path / "best.pt"
    backup_last = (backup_path / "last.pt") if backup_path is not None else None
    backup_best = (backup_path / "best.pt") if backup_path is not None else None
    backup_csv = (backup_path / "train_history.csv") if backup_path is not None else None

    start_step = 0
    best_val_loss = float("inf")
    tokens_seen = 0
    history: list[dict[str, Any]] = []
    resumed_from: str | None = None

    if resume:
        ckpt, ckpt_path = load_latest_checkpoint(local_last, backup_last, map_location=device)
        if ckpt is not None:
            raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_step = int(ckpt["step"]) + 1
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            tokens_seen = int(ckpt.get("tokens_seen", start_step * tokens_per_step))
            history = list(ckpt.get("history", []))
            resumed_from = str(ckpt_path)
            print(
                f"[resume] Loaded {ckpt_path} -> continuing at step {start_step}/{max_steps} "
                f"(best_val_loss={best_val_loss:.4f}, tokens_seen={tokens_seen:,})"
            )

    train_model: nn.Module = raw_model
    if compile_model and device.type == "cuda":
        train_model = torch.compile(raw_model)

    wandb_run = None
    if use_wandb:
        try:
            import wandb

            wandb_run = wandb.init(
                project=wandb_project,
                name=wandb_run_name or f"week03-mini-qwen3-{max_steps}steps",
                config={**model_cfg.to_dict(), **train_cfg},
                resume="allow" if resume else None,
            )
        except ImportError:
            print("[WARN] --wandb enabled but `wandb` package is not installed; continuing without W&B.")

    t_start = time.perf_counter()
    try:
        train_model.train()
        for step in range(start_step, max_steps):
            step_t0 = time.perf_counter()
            current_lr = get_cosine_lr(step, max_steps, lr, min_lr, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            for micro_idx in range(grad_accum_steps):
                x, y = batcher.get_micro_batch(step, micro_idx, micro_batch_size)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                with get_autocast_context(device, dtype_name):
                    _, loss = train_model(x, targets=y)
                assert loss is not None
                scaled_loss = loss / grad_accum_steps
                scaled_loss.backward()
                accum_loss += float(loss.item()) / grad_accum_steps

            if not math.isfinite(accum_loss):
                raise RuntimeError(f"Non-finite training loss at step {step}: {accum_loss}")

            grad_norm_total = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip).item())
            do_log = (step == start_step) or ((step + 1) % log_interval == 0) or (step == max_steps - 1)
            layer_norms = compute_layer_grad_norms(raw_model) if do_log else {}

            optimizer.step()
            tokens_seen += tokens_per_step
            step_dt = max(1e-6, time.perf_counter() - step_t0)
            tok_per_sec = tokens_per_step / step_dt

            do_eval = ((step + 1) % eval_interval == 0) or (step == max_steps - 1)
            val_metrics: dict[str, float] = {}
            if do_eval:
                val_metrics = evaluate_student_val(
                    raw_model,
                    val_ds,
                    batch_size=micro_batch_size,
                    max_batches=eval_batches,
                    device=device,
                    dtype_name=dtype_name,
                )
                if val_metrics["val_loss"] < best_val_loss:
                    best_val_loss = val_metrics["val_loss"]
                    best_state = {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "best_val_loss": best_val_loss,
                        "val_perplexity": val_metrics["val_perplexity"],
                        "model_config": model_cfg.to_dict(),
                        "model_state_dict": raw_model.state_dict(),
                    }
                    save_atomic_checkpoint(best_state, local_best, backup_best)
                    print(
                        f"[best] step={step + 1} new best_val_loss={best_val_loss:.4f} "
                        f"(ppl={val_metrics['val_perplexity']:.2f})"
                    )

            if do_log or do_eval:
                row: dict[str, Any] = {
                    "step": step + 1,
                    "tokens_seen": tokens_seen,
                    "lr": current_lr,
                    "train_loss": accum_loss,
                    "grad_norm_total": grad_norm_total,
                    "tokens_per_sec": round(tok_per_sec, 1),
                    "val_loss": val_metrics.get("val_loss"),
                    "val_perplexity": val_metrics.get("val_perplexity"),
                }
                for k, v in layer_norms.items():
                    row[f"grad_norm_{k}"] = round(v, 5)
                history.append(row)

                val_str = (
                    f" val_loss={val_metrics['val_loss']:.4f} val_ppl={val_metrics['val_perplexity']:.2f}"
                    if val_metrics
                    else ""
                )
                print(
                    f"[step {step + 1:5d}/{max_steps}] loss={accum_loss:.4f}{val_str} "
                    f"lr={current_lr:.2e} gnorm={grad_norm_total:.3f} tok/s={tok_per_sec:,.0f}"
                )
                if wandb_run is not None:
                    wb_payload = {
                        "train/loss": accum_loss,
                        "train/lr": current_lr,
                        "train/grad_norm_total": grad_norm_total,
                        "train/tokens_seen": tokens_seen,
                        "train/tokens_per_sec": tok_per_sec,
                    }
                    for k, v in layer_norms.items():
                        wb_payload[f"grad_norm/{k}"] = v
                    if val_metrics:
                        wb_payload["val/loss"] = val_metrics["val_loss"]
                        wb_payload["val/perplexity"] = val_metrics["val_perplexity"]
                    wandb_run.log(wb_payload, step=step + 1)

            if ((step + 1) % save_interval == 0) or (step == max_steps - 1):
                ckpt_state = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "best_val_loss": best_val_loss,
                    "model_config": model_cfg.to_dict(),
                    "train_config": train_cfg,
                    "model_state_dict": raw_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "history": history,
                }
                save_atomic_checkpoint(ckpt_state, local_last, backup_last)
                write_history_csv(history, out_path / "train_history.csv", backup_csv)

    finally:
        train_ds.close()
        val_ds.close()
        if wandb_run is not None:
            wandb_run.finish()

    # Ensure history CSV & loss curve are saved
    write_history_csv(history, out_path / "train_history.csv", backup_csv)
    loss_curve_saved = plot_loss_curve(history, out_path / "loss_curve.png")

    # Restore best checkpoint (local SSD or Drive backup) before exporting best_hf
    best_payload, best_source = load_best_checkpoint(local_best, backup_best, map_location=device)
    if best_payload is not None:
        raw_model.load_state_dict(best_payload["model_state_dict"], strict=True)
        best_val_loss = float(best_payload["best_val_loss"])

    best_hf_dir = work_path / "best_hf"
    tokenizer = None
    if tokenizer_id:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    raw_model.save_hf_pretrained(best_hf_dir, tokenizer=tokenizer)

    # Attention heatmap + independent generation reload verification
    attention_heatmap_saved = False
    generation_samples: list[dict[str, Any]] = []
    if tokenizer is not None and prompts:
        attention_heatmap_saved = plot_attention_heatmap(
            raw_model,
            tokenizer=tokenizer,
            prompt=prompts[0],
            device=device,
            out_path=out_path / "attention_heatmap.png",
        )
        generation_samples = generate_samples_from_hf_dir(
            best_hf_dir,
            prompts=prompts,
            device=device,
            seed=seed,
        )
        (out_path / "generation_samples.json").write_text(
            json.dumps(generation_samples, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    hf_revision: str | None = None
    if hf_repo_id:
        hf_revision = push_hf_pretrained_to_hub(
            best_hf_dir,
            repo_id=hf_repo_id,
            commit_message=f"Week 3 baseline Mini-Qwen3 ({tokens_seen:,} tokens, val_loss={best_val_loss:.4f})",
            token=hf_token,
            private=True,
        )
        print(f"[hf] Pushed best_hf to {hf_repo_id} @ revision {hf_revision}")

    elapsed = time.perf_counter() - t_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "train",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "dtype": dtype_name,
        "compiled": bool(compile_model and device.type == "cuda"),
        "resumed_from": resumed_from,
        "best_checkpoint_source": str(best_source) if best_source is not None else "final_weights",
        "max_steps": max_steps,
        "seqs_per_step": seqs_per_step,
        "tokens_per_step": tokens_per_step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "best_val_perplexity": math.exp(min(best_val_loss, 20.0)) if math.isfinite(best_val_loss) else None,
        "parameter_counts": raw_model.count_parameters(),
        "best_hf_dir": str(best_hf_dir),
        "hf_repo_id": hf_repo_id,
        "hf_revision": hf_revision,
        "loss_curve_saved": loss_curve_saved,
        "attention_heatmap_saved": attention_heatmap_saved,
        "num_generation_samples": len(generation_samples),
        "elapsed_seconds": round(elapsed, 2),
        "peak_vram_mb": peak_vram_mb,
    }
    (out_path / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if backup_path is not None:
        atomic_copy_file(out_path / "run_summary.json", backup_path / "run_summary.json")
    return summary
