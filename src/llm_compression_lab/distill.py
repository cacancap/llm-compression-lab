"""Knowledge Distillation (Hinton et al.) for Qwen3-0.6B -> Mini-Qwen3 (~80M).

Includes:
- Memory-safe chunked KL + CE distillation loss wrapped with activation checkpointing
  (`use_reentrant=False`) for large vocabularies (`V = 151,936`).
- Phase 6A: Domain-adapting Teacher (`Qwen/Qwen3-0.6B-Base`) on `TinyStories` (`seed=100`).
- Phase 6B: Pilot tuning over `(temperature, alpha)` candidates (`pilot_warmup_steps=30`).
- Phase 6C: Full soft+hard label Knowledge Distillation (`4,600` steps, `seed=42`) with
  `torch.compile` for both Student and frozen Teacher (`use_cache=False`), clean CSV
  filtering on `--resume`, HF Hub upload, and Google Drive artifact backup.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .checkpoint import (
    atomic_copy_file,
    load_best_checkpoint,
    load_latest_checkpoint,
    push_hf_pretrained_to_hub,
    save_atomic_checkpoint,
)
from .data import DeterministicChunkBatcher, MemmapTokenDataset
from .model import MiniQwen3ForCausalLM, Qwen3StudentConfig
from .train import (
    build_adamw_optimizer,
    compute_layer_grad_norms,
    evaluate_student_val,
    generate_samples_from_hf_dir,
    get_autocast_context,
    get_cosine_lr,
    set_seed,
    write_history_csv,
)


def freeze_teacher_model(teacher: nn.Module) -> nn.Module:
    """Put Teacher strictly in eval mode and disable gradients on all parameters."""
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    trainable = sum(1 for p in teacher.parameters() if p.requires_grad)
    if trainable != 0:
        raise RuntimeError(f"Expected 0 trainable Teacher parameters, found {trainable}.")
    return teacher


def assert_teacher_frozen(teacher: nn.Module) -> None:
    """Verify Teacher remains in eval mode with no gradients allocated."""
    if teacher.training:
        raise RuntimeError("Teacher model unexpectedly entered training mode.")
    for name, param in teacher.named_parameters():
        if param.requires_grad:
            raise RuntimeError(f"Teacher parameter {name!r} has requires_grad=True.")
        if param.grad is not None:
            raise RuntimeError(f"Teacher parameter {name!r} unexpectedly has non-None grad.")


def maybe_compile_model(
    model: nn.Module,
    enable: bool,
    device: torch.device,
    label: str = "model",
) -> tuple[nn.Module, bool]:
    """Compile model on CUDA with safe fallback to eager execution on error."""
    if not enable or device.type != "cuda":
        return model, False
    try:
        compiled = torch.compile(model)
        print(f"[compile] Enabled torch.compile for {label}.")
        return compiled, True
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] torch.compile failed for {label} ({exc}); falling back to eager model.")
        return model, False


def _is_mini_qwen3(model: nn.Module) -> bool:
    if isinstance(model, MiniQwen3ForCausalLM):
        return True
    orig = getattr(model, "_orig_mod", None)
    return isinstance(orig, MiniQwen3ForCausalLM)


def forward_teacher_logits(teacher_model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """Run Teacher forward pass (always with `use_cache=False` for HF models) and return logits."""
    if _is_mini_qwen3(teacher_model):
        logits, _ = teacher_model(input_ids)
        return logits
    outputs = teacher_model(input_ids, use_cache=False)
    return outputs.logits if hasattr(outputs, "logits") else outputs[0]


def _chunk_ce_sum(s_chunk: torch.Tensor, y_chunk: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(s_chunk.float(), y_chunk, reduction="sum")


def compute_chunked_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    chunk_tokens: int = 256,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Memory-safe chunked FP32 cross-entropy with optional activation checkpointing for V=151,936."""
    vocab_size = logits.size(-1)
    s_flat = logits.reshape(-1, vocab_size)
    y_flat = targets.reshape(-1)
    total_tokens = int(y_flat.numel())
    if total_tokens <= 0:
        raise ValueError("targets must contain at least one token.")

    step_size = total_tokens if (chunk_tokens is None or chunk_tokens <= 0) else int(chunk_tokens)
    do_ckpt = bool(use_checkpoint and s_flat.requires_grad)

    ce_sum_total: torch.Tensor | None = None
    for start in range(0, total_tokens, step_size):
        end = min(start + step_size, total_tokens)
        s_chunk = s_flat[start:end]
        y_chunk = y_flat[start:end]
        if do_ckpt:
            ce_c = grad_checkpoint(_chunk_ce_sum, s_chunk, y_chunk, use_reentrant=False)
        else:
            ce_c = _chunk_ce_sum(s_chunk, y_chunk)
        ce_sum_total = ce_c if ce_sum_total is None else (ce_sum_total + ce_c)
    assert ce_sum_total is not None
    return ce_sum_total / float(total_tokens)


class _ChunkedDistillationLossFn(torch.autograd.Function):
    """Analytical chunked Hinton KD + CE loss avoiding backward activation recomputation.

    Computes exact scalar (total_loss, kl_loss, ce_loss) and exact dL/d(student_logits)
    strictly in fp32 per chunk of `chunk_tokens`, then casts each chunk's gradient to
    `s_flat.dtype`. When T == 1.0, Student softmax is computed only once per chunk.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        s_flat: torch.Tensor,
        t_flat: torch.Tensor,
        y_flat: torch.Tensor,
        temperature: float,
        alpha: float,
        chunk_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        total_tokens = int(y_flat.numel())
        step_size = total_tokens if chunk_tokens <= 0 else int(chunk_tokens)
        need_grad = bool(ctx.needs_input_grad[0])
        grad_s_flat = torch.empty_like(s_flat) if need_grad else None

        inv_n = 1.0 / float(total_tokens)
        inv_t = 1.0 / float(temperature)
        unit_temp = abs(float(temperature) - 1.0) < 1e-12

        kl_sum_total = s_flat.new_zeros((), dtype=torch.float32)
        ce_sum_total = s_flat.new_zeros((), dtype=torch.float32)

        for start in range(0, total_tokens, step_size):
            end = min(start + step_size, total_tokens)
            s_fp32 = s_flat[start:end].float()
            t_fp32 = t_flat[start:end].float()
            y_chunk = y_flat[start:end]
            chunk_len = end - start

            if unit_temp:
                s_log_p = F.log_softmax(s_fp32, dim=-1)
                t_log_p = F.log_softmax(t_fp32, dim=-1)
                ce_sum_total = ce_sum_total + F.nll_loss(s_log_p, y_chunk, reduction="sum")
                p_t = t_log_p.exp()
                kl_sum_total = kl_sum_total + (p_t * (t_log_p - s_log_p)).sum()
                if need_grad and grad_s_flat is not None:
                    # alpha*(p_s - p_t) + (1 - alpha)*(p_s - e_y) = p_s - alpha*p_t - (1 - alpha)*e_y
                    g = s_log_p.exp()
                    if alpha > 0.0:
                        g.add_(p_t, alpha=-alpha)
                    if alpha < 1.0:
                        row_idx = torch.arange(chunk_len, device=y_chunk.device)
                        g[row_idx, y_chunk] -= 1.0 - alpha
                    g.mul_(inv_n)
                    grad_s_flat[start:end] = g.to(dtype=s_flat.dtype)
            else:
                s_log_p1 = F.log_softmax(s_fp32, dim=-1)
                ce_sum_total = ce_sum_total + F.nll_loss(s_log_p1, y_chunk, reduction="sum")
                s_log_pt = F.log_softmax(s_fp32 * inv_t, dim=-1)
                t_log_pt = F.log_softmax(t_fp32 * inv_t, dim=-1)
                p_tt = t_log_pt.exp()
                kl_sum_total = kl_sum_total + (p_tt * (t_log_pt - s_log_pt)).sum()
                if need_grad and grad_s_flat is not None:
                    # (alpha * T * (p_s_T - p_t_T) + (1 - alpha) * (p_s_1 - e_y)) / N
                    g = s_log_pt.exp()
                    g.sub_(p_tt)
                    g.mul_(alpha * float(temperature))
                    if alpha < 1.0:
                        g.add_(s_log_p1.exp(), alpha=(1.0 - alpha))
                        row_idx = torch.arange(chunk_len, device=y_chunk.device)
                        g[row_idx, y_chunk] -= 1.0 - alpha
                    g.mul_(inv_n)
                    grad_s_flat[start:end] = g.to(dtype=s_flat.dtype)

        kl_loss = (kl_sum_total * inv_n) * (float(temperature) * float(temperature))
        ce_loss = ce_sum_total * inv_n
        total_loss = alpha * kl_loss + (1.0 - alpha) * ce_loss

        ctx.mark_non_differentiable(kl_loss, ce_loss)
        if need_grad and grad_s_flat is not None:
            ctx.save_for_backward(grad_s_flat)
        return total_loss, kl_loss, ce_loss

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_total: torch.Tensor,
        _grad_kl: torch.Tensor | None,
        _grad_ce: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, None, None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None
        (grad_s_flat,) = ctx.saved_tensors
        scale = grad_total.to(dtype=grad_s_flat.dtype)
        return grad_s_flat * scale, None, None, None, None, None


def compute_distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 2.0,
    alpha: float = 0.5,
    chunk_tokens: int = 1024,
    use_checkpoint: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Hinton soft-label KL + hard-label CE loss via analytical chunked autograd.

    L_total = alpha * (T^2 * KL(softmax(z_T / T) || softmax(z_S / T))) + (1 - alpha) * CE(z_S, y)

    Uses `_ChunkedDistillationLossFn` to compute loss and exact fp32 gradients chunk-by-chunk
    without backward activation recomputation (`use_checkpoint` is accepted for backward API
    compatibility).
    """
    _ = use_checkpoint  # kept for signature compatibility; analytical chunked autograd frees chunks directly
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: student={tuple(student_logits.shape)} vs "
            f"teacher={tuple(teacher_logits.shape)}"
        )
    if student_logits.shape[:-1] != targets.shape:
        raise ValueError(
            f"Target shape mismatch: logits prefix={tuple(student_logits.shape[:-1])} vs "
            f"targets={tuple(targets.shape)}"
        )

    vocab_size = student_logits.size(-1)
    s_flat = student_logits.reshape(-1, vocab_size)
    t_flat = teacher_logits.detach().reshape(-1, vocab_size)
    y_flat = targets.reshape(-1)
    total_tokens = int(y_flat.numel())
    if total_tokens <= 0:
        raise ValueError("targets must contain at least one token.")

    step_size = total_tokens if (chunk_tokens is None or chunk_tokens <= 0) else int(chunk_tokens)
    total_loss, kl_loss, ce_loss = _ChunkedDistillationLossFn.apply(
        s_flat,
        t_flat,
        y_flat,
        float(temperature),
        float(alpha),
        step_size,
    )

    metrics = {
        "total_loss": float(total_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
    }
    return total_loss, metrics


def filter_history_for_resume(
    history: list[dict[str, Any]],
    resume_step: int,
) -> list[dict[str, Any]]:
    """Keep only rows with `step <= resume_step`, deduplicated and sorted ascending by step."""
    by_step: dict[int, dict[str, Any]] = {}
    for row in history:
        step_val = row.get("step")
        if step_val is None:
            continue
        step_int = int(step_val)
        if step_int <= resume_step:
            by_step[step_int] = dict(row)
    return [by_step[s] for s in sorted(by_step)]


def backup_output_files(
    output_dir: str | Path,
    backup_dir: str | Path | None,
    filenames: list[str],
) -> list[str]:
    """Atomically copy existing output artifacts from `output_dir` to `backup_dir`."""
    if backup_dir is None:
        return []
    src_root = Path(output_dir)
    dst_root = Path(backup_dir)
    backed_up: list[str] = []
    for name in filenames:
        src = src_root / name
        if src.exists():
            atomic_copy_file(src, dst_root / name)
            backed_up.append(name)
    return backed_up


def build_generic_adamw_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Create AdamW with weight decay only on 2D non-embedding projection matrices."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen_ids: set[int] = set()
    first_device: torch.device | None = None

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        if first_device is None:
            first_device = param.device
        is_embed_or_head = "embed_tokens" in name or "lm_head" in name
        if param.ndim >= 2 and not is_embed_or_head:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay, "group_name": "decay"},
        {"params": no_decay_params, "weight_decay": 0.0, "group_name": "no_decay"},
    ]
    use_fused = first_device is not None and first_device.type == "cuda"
    kwargs: dict[str, Any] = {"lr": lr, "betas": betas, "eps": eps}
    if use_fused:
        try:
            return torch.optim.AdamW(param_groups, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(param_groups, **kwargs)


def _resolve_eval_batch_and_count(
    cfg: dict[str, Any],
    micro_batch_size: int,
) -> tuple[int, int]:
    """Keep total evaluated validation chunks consistent (400 chunks = 204,800 tokens) across GPUs."""
    eval_bs = min(8, max(1, int(micro_batch_size)))
    if "eval_chunks" in cfg and cfg["eval_chunks"] is not None:
        eval_chunks = int(cfg["eval_chunks"])
        max_batches = max(1, math.ceil(eval_chunks / eval_bs))
        return eval_bs, max_batches
    return eval_bs, int(cfg.get("eval_batches", 50))


@torch.inference_mode()
def evaluate_hf_causal_lm_val(
    model: nn.Module,
    val_dataset: MemmapTokenDataset,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    dtype_name: str,
    max_chunks: int | None = None,
) -> dict[str, float]:
    """Evaluate average CE loss and perplexity for a Hugging Face CausalLM on `val.bin`."""
    was_training = model.training
    model.eval()
    num_chunks = len(val_dataset)
    target_chunks = max_chunks if max_chunks is not None else (batch_size * max_batches)
    total_needed = min(num_chunks, target_chunks)
    losses: list[float] = []
    tokens_evaluated = 0

    for start in range(0, total_needed, batch_size):
        end = min(start + batch_size, total_needed)
        x, y = val_dataset.get_batch(range(start, end))
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with get_autocast_context(device, dtype_name):
            logits = forward_teacher_logits(model, x)
            loss = compute_chunked_ce_loss(logits, y, chunk_tokens=256, use_checkpoint=False)
        losses.append(float(loss.item()))
        tokens_evaluated += int(y.numel())

    if was_training:
        model.train()

    avg_loss = sum(losses) / max(1, len(losses))
    ppl = math.exp(min(avg_loss, 20.0))
    return {
        "val_loss": avg_loss,
        "val_perplexity": ppl,
        "val_tokens_evaluated": float(tokens_evaluated),
    }


def _read_baseline_val_curve(csv_path: str | Path | None) -> tuple[list[int], list[float]]:
    if csv_path is None:
        return [], []
    path = Path(csv_path)
    if not path.exists():
        return [], []
    steps: list[int] = []
    ppls: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_ppl = row.get("val_perplexity")
            raw_step = row.get("step")
            if raw_ppl and raw_step:
                try:
                    steps.append(int(raw_step))
                    ppls.append(float(raw_ppl))
                except ValueError:
                    continue
    return steps, ppls


def plot_teacher_finetune_curve(history: list[dict[str, Any]], out_path: Path) -> bool:
    """Lazy-import matplotlib to plot Teacher domain adaptation loss & perplexity curve."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not installed; skipping teacher_finetune_curve.png.")
        return False

    train_steps = [r["step"] for r in history if r.get("train_loss") is not None]
    train_losses = [r["train_loss"] for r in history if r.get("train_loss") is not None]
    val_steps = [r["step"] for r in history if r.get("val_perplexity") is not None]
    val_ppls = [r["val_perplexity"] for r in history if r.get("val_perplexity") is not None]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    if train_steps:
        axes[0].plot(train_steps, train_losses, linewidth=1.6, label="Train Loss")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_title("Phase 6A — Teacher Train Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    if val_steps:
        axes[1].plot(val_steps, val_ppls, marker="o", markersize=5, linewidth=1.8, color="#d95f02", label="Teacher Val PPL")
        axes[1].axhline(4.4315, linestyle="--", color="#1b9e77", linewidth=1.3, label="Week 3 Student (4.43)")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Validation Perplexity (lower is better)")
    axes[1].set_title("Phase 6A — Teacher Domain Adaptation (TinyStories)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def plot_distill_curves(
    history: list[dict[str, Any]],
    out_path: Path,
    baseline_history_csv: str | Path | None = None,
    teacher_val_ppl: float | None = None,
) -> bool:
    """Plot 2-panel Week 6 distillation curve: (1) Total/KL/CE train losses, (2) Val PPL vs Week 3."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not installed; skipping distill_loss_curve.png.")
        return False

    t_steps = [r["step"] for r in history if r.get("train_total_loss") is not None]
    t_total = [r["train_total_loss"] for r in history if r.get("train_total_loss") is not None]
    t_kl = [r["train_kl_loss"] for r in history if r.get("train_kl_loss") is not None]
    t_ce = [r["train_ce_loss"] for r in history if r.get("train_ce_loss") is not None]

    v_steps = [r["step"] for r in history if r.get("val_perplexity") is not None]
    v_ppls = [r["val_perplexity"] for r in history if r.get("val_perplexity") is not None]

    base_steps, base_ppls = _read_baseline_val_curve(baseline_history_csv)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    if t_steps:
        axes[0].plot(t_steps, t_total, label="Total Loss", linewidth=1.8, color="#1f77b4")
        axes[0].plot(t_steps, t_ce, label="Hard CE Loss", linewidth=1.4, linestyle="--", color="#2ca02c")
        axes[0].plot(t_steps, t_kl, label="Soft KL Loss (T^2)", linewidth=1.4, linestyle=":", color="#ff7f0e")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Week 06 — Distillation Loss Components")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    if base_steps:
        axes[1].plot(
            base_steps,
            base_ppls,
            marker="s",
            markersize=3.5,
            linewidth=1.5,
            linestyle="--",
            color="#7f7f7f",
            label="Week 3 Base Student (Hard CE)",
        )
    if v_steps:
        axes[1].plot(
            v_steps,
            v_ppls,
            marker="o",
            markersize=4,
            linewidth=1.9,
            color="#1f77b4",
            label="Week 6 Distilled Student (KL+CE)",
        )
    if teacher_val_ppl is not None and math.isfinite(teacher_val_ppl):
        axes[1].axhline(
            teacher_val_ppl,
            linestyle="-.",
            linewidth=1.3,
            color="#d62728",
            label=f"Fine-tuned Teacher ({teacher_val_ppl:.2f})",
        )
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Validation Perplexity (lower is better)")
    axes[1].set_title("Validation Perplexity: Distilled vs. Base Student")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def plot_week06_analysis_chart(
    distill_history_csv: str | Path,
    baseline_history_csv: str | Path,
    pilot_json_path: str | Path,
    out_path: str | Path,
    teacher_val_ppl: float = 3.8942,
    zoom_min_step: int = 1000,
) -> bool:
    """Render a 2-panel Week 6 analysis chart: (1) Pilot 4-config sweep, (2) Val PPL zoom."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib not installed; skipping distill_val_ppl_zoom.png.")
        return False

    pilot_payload = json.loads(Path(pilot_json_path).read_text(encoding="utf-8"))
    candidates = sorted(pilot_payload.get("candidates", []), key=lambda r: float(r["val_perplexity"]), reverse=True)

    d_steps, d_ppls = _read_baseline_val_curve(distill_history_csv)
    b_steps, b_ppls = _read_baseline_val_curve(baseline_history_csv)

    d_zoom = [(s, p) for s, p in zip(d_steps, d_ppls) if s >= zoom_min_step]
    b_zoom = [(s, p) for s, p in zip(b_steps, b_ppls) if s >= zoom_min_step]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    # Left panel: Phase 6B Pilot Tuning (4 configurations)
    ax0 = axes[0]
    labels = [f"T={c['temperature']}, a={c['alpha']}" for c in candidates]
    vals = [float(c["val_perplexity"]) for c in candidates]
    best_idx = vals.index(min(vals))
    colors = ["#1f77b4" if i == best_idx else "#8c96a0" for i in range(len(vals))]
    bars = ax0.bar(range(len(vals)), vals, color=colors, width=0.58, edgecolor="#222222", linewidth=0.7)
    ax0.set_xticks(range(len(vals)))
    ax0.set_xticklabels(labels, fontsize=9.5)
    ax0.set_ylabel("Validation Perplexity at Step 200 (lower is better)")
    ax0.set_title("Phase 6B — Pilot Sweep on Vocab 151,936 (200 steps)")
    ax0.set_ylim(0, max(vals) * 1.18)
    ax0.grid(True, axis="y", alpha=0.3)
    for idx, (bar, v) in enumerate(zip(bars, vals)):
        tag = f"{v:.2f}\n(Best)" if idx == best_idx else f"{v:.2f}"
        weight = "bold" if idx == best_idx else "normal"
        ax0.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + max(vals) * 0.025,
            tag,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight=weight,
            color="#0b3d91" if idx == best_idx else "#222222",
        )

    # Right panel: Phase 6C Val PPL Zoom (steps 1,000 -> 4,600)
    ax1 = axes[1]
    if b_zoom:
        ax1.plot(
            [x[0] for x in b_zoom],
            [x[1] for x in b_zoom],
            marker="s",
            markersize=4,
            linewidth=1.7,
            linestyle="--",
            color="#6e7681",
            label="Week 3 Base Student (Hard CE)",
        )
    if d_zoom:
        ax1.plot(
            [x[0] for x in d_zoom],
            [x[1] for x in d_zoom],
            marker="o",
            markersize=4.5,
            linewidth=2.0,
            color="#1f77b4",
            label="Week 6 Distilled Student (T=1.0, a=0.5)",
        )
    ax1.axhline(
        teacher_val_ppl,
        linestyle="-.",
        linewidth=1.4,
        color="#d62728",
        label=f"Fine-tuned Teacher ({teacher_val_ppl:.2f})",
    )

    if b_zoom and d_zoom:
        b_final_step, b_final_ppl = b_zoom[-1]
        d_final_step, d_final_ppl = d_zoom[-1]
        ax1.axhline(b_final_ppl, linestyle=":", linewidth=1.0, color="#6e7681", alpha=0.7)
        # Highlight crossover around step 3600 where Distilled first beats Week 3 final
        crossover = next(((s, p) for s, p in d_zoom if p <= b_final_ppl), None)
        if crossover is not None:
            cs, cp = crossover
            ax1.scatter([cs], [cp], s=65, color="#2ca02c", zorder=5, edgecolor="#111111", linewidth=0.8)
            ax1.annotate(
                f"Beats Base final @ step {cs}\n({cp:.3f} < {b_final_ppl:.3f}, -21.7% tok)",
                xy=(cs, cp),
                xytext=(cs - 1020, cp + 0.88),
                fontsize=8.5,
                color="#1b5e20",
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": "#2ca02c", "lw": 1.15},
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#f0fff4", "edgecolor": "#2ca02c", "alpha": 0.94},
            )
        ax1.annotate(
            f"Final: {d_final_ppl:.3f} vs {b_final_ppl:.3f}\n(-0.110 PPL, 20.4% gap)",
            xy=(d_final_step, d_final_ppl),
            xytext=(d_final_step - 1550, teacher_val_ppl + 0.08),
            fontsize=8.5,
            color="#0b3d91",
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "#1f77b4", "lw": 1.15},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#eef6ff", "edgecolor": "#1f77b4", "alpha": 0.94},
        )

    ax1.set_xlim(zoom_min_step - 100, 4750)
    ax1.set_ylim(3.75, 6.55)
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Validation Perplexity (lower is better)")
    ax1.set_title("Phase 6C — Convergence Zoom (Steps 1,000 → 4,600)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.8)

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return True


def _get_package_versions() -> dict[str, str]:
    import transformers

    versions = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    try:
        import safetensors

        versions["safetensors"] = safetensors.__version__
    except ImportError:
        pass
    return versions


def run_teacher_finetune(
    teacher_cfg: dict[str, Any],
    data_dir: str | Path,
    work_dir: str | Path,
    output_dir: str | Path,
    device: torch.device,
    backup_dir: str | Path | None = None,
    resume: bool = False,
    use_wandb: bool = False,
    wandb_project: str = "llm-compression-lab",
    wandb_run_name: str | None = None,
    hf_repo_id: str | None = None,
    hf_token: str | None = None,
    tokenizer_id: str | None = None,
) -> dict[str, Any]:
    """Phase 6A: Lightly domain-adapt `Qwen/Qwen3-0.6B-Base` on TinyStories (`seed=100`)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    seed = int(teacher_cfg.get("seed", 100))
    set_seed(seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    base_model_id = str(teacher_cfg["base_model_id"])
    base_revision = teacher_cfg.get("base_revision")
    seq_len = int(teacher_cfg["seq_len"])
    micro_batch_size = int(teacher_cfg["micro_batch_size"])
    grad_accum_steps = int(teacher_cfg["grad_accum_steps"])
    seqs_per_step = micro_batch_size * grad_accum_steps
    tokens_per_step = seqs_per_step * seq_len
    max_steps = int(teacher_cfg["max_steps"])
    lr = float(teacher_cfg["lr"])
    min_lr = float(teacher_cfg["min_lr"])
    warmup_steps = int(teacher_cfg["warmup_steps"])
    weight_decay = float(teacher_cfg.get("weight_decay", 0.01))
    grad_clip = float(teacher_cfg.get("grad_clip", 1.0))
    dtype_name = str(teacher_cfg.get("dtype", "bfloat16"))
    use_grad_ckpt = bool(teacher_cfg.get("gradient_checkpointing", True))
    log_interval = int(teacher_cfg.get("log_interval", 25))
    eval_interval = int(teacher_cfg.get("eval_interval", 150))
    eval_bs, eval_batches = _resolve_eval_batch_and_count(teacher_cfg, micro_batch_size)
    eval_chunks = int(teacher_cfg["eval_chunks"]) if teacher_cfg.get("eval_chunks") is not None else None
    chunk_tokens = int(teacher_cfg.get("chunk_tokens", 256))
    save_interval = int(teacher_cfg.get("save_interval", 300))

    data_path = Path(data_dir)
    work_path = Path(work_dir)
    out_path = Path(output_dir)
    backup_path = Path(backup_dir) if backup_dir is not None else None
    work_path.mkdir(parents=True, exist_ok=True)
    out_path.mkdir(parents=True, exist_ok=True)

    train_ds = MemmapTokenDataset(data_path / "train.bin", seq_len=seq_len)
    val_ds = MemmapTokenDataset(data_path / "val.bin", seq_len=seq_len)
    batcher = DeterministicChunkBatcher(train_ds, seqs_per_step=seqs_per_step, seed=seed)

    load_kwargs: dict[str, Any] = {"dtype": torch.float32}
    if base_revision:
        load_kwargs["revision"] = base_revision
    model = AutoModelForCausalLM.from_pretrained(base_model_id, **load_kwargs).to(device)
    model.config.use_cache = False
    if use_grad_ckpt:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable()
        elif hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    optimizer = build_generic_adamw_optimizer(model, lr=lr, weight_decay=weight_decay)

    local_last = work_path / "teacher_last.pt"
    local_best = work_path / "teacher_best.pt"
    backup_last = (backup_path / "teacher_last.pt") if backup_path is not None else None
    backup_best = (backup_path / "teacher_best.pt") if backup_path is not None else None
    backup_csv = (backup_path / "teacher_finetune_history.csv") if backup_path is not None else None

    start_step = 0
    best_val_loss = float("inf")
    tokens_seen = 0
    history: list[dict[str, Any]] = []
    resumed_from: str | None = None

    if resume:
        ckpt, ckpt_path = load_latest_checkpoint(local_last, backup_last, map_location="cpu")
        if ckpt is not None:
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_step = int(ckpt["step"]) + 1
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            tokens_seen = int(ckpt.get("tokens_seen", start_step * tokens_per_step))
            history = filter_history_for_resume(list(ckpt.get("history", [])), resume_step=start_step)
            resumed_from = str(ckpt_path)
            del ckpt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            write_history_csv(history, out_path / "teacher_finetune_history.csv", backup_csv)
            print(
                f"[teacher-resume] Loaded {ckpt_path} -> continuing at step {start_step}/{max_steps} "
                f"(best_val_loss={best_val_loss:.4f}, tokens_seen={tokens_seen:,})"
            )

    wandb_run = None
    if use_wandb:
        try:
            import wandb

            wandb_run = wandb.init(
                project=wandb_project,
                name=wandb_run_name or f"week06-teacher-ft-{max_steps}steps",
                config=teacher_cfg,
                resume="allow" if resume else None,
            )
        except ImportError:
            print("[WARN] --wandb enabled but `wandb` is not installed; continuing without W&B.")

    t_start = time.perf_counter()
    try:
        # Evaluate step 0 baseline before fine-tuning if starting fresh
        if start_step == 0:
            init_val = evaluate_hf_causal_lm_val(
                model,
                val_ds,
                batch_size=eval_bs,
                max_batches=eval_batches,
                device=device,
                dtype_name=dtype_name,
                max_chunks=eval_chunks,
            )
            best_val_loss = init_val["val_loss"]
            history.append(
                {
                    "step": 0,
                    "tokens_seen": 0,
                    "lr": 0.0,
                    "train_loss": None,
                    "grad_norm_total": None,
                    "tokens_per_sec": None,
                    "val_loss": init_val["val_loss"],
                    "val_perplexity": init_val["val_perplexity"],
                }
            )
            print(
                f"[teacher step     0/{max_steps}] zero-shot val_loss={init_val['val_loss']:.4f} "
                f"val_ppl={init_val['val_perplexity']:.2f}"
            )
            if wandb_run is not None:
                wandb_run.log(
                    {"teacher/val_loss": init_val["val_loss"], "teacher/val_ppl": init_val["val_perplexity"]},
                    step=0,
                )

        model.train()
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
                    logits = forward_teacher_logits(model, x)
                loss = compute_chunked_ce_loss(logits, y, chunk_tokens=chunk_tokens, use_checkpoint=True)
                (loss / grad_accum_steps).backward()
                accum_loss += float(loss.item()) / grad_accum_steps
                del logits, loss, x, y

            if not math.isfinite(accum_loss):
                raise RuntimeError(f"Non-finite teacher loss at step {step}: {accum_loss}")

            grad_norm_total = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            tokens_seen += tokens_per_step
            step_dt = max(1e-6, time.perf_counter() - step_t0)
            tok_per_sec = tokens_per_step / step_dt

            do_log = (step == start_step) or ((step + 1) % log_interval == 0) or (step == max_steps - 1)
            do_eval = ((step + 1) % eval_interval == 0) or (step == max_steps - 1)
            val_metrics: dict[str, float] = {}

            if do_eval:
                val_metrics = evaluate_hf_causal_lm_val(
                    model,
                    val_ds,
                    batch_size=eval_bs,
                    max_batches=eval_batches,
                    device=device,
                    dtype_name=dtype_name,
                    max_chunks=eval_chunks,
                )
                if val_metrics["val_loss"] < best_val_loss:
                    best_val_loss = val_metrics["val_loss"]
                    # Store best weights in bfloat16 for compact/fast Drive backup
                    bf16_state = {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in model.state_dict().items()}
                    best_state = {
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "best_val_loss": best_val_loss,
                        "val_perplexity": val_metrics["val_perplexity"],
                        "model_state_dict": bf16_state,
                    }
                    save_atomic_checkpoint(best_state, local_best, backup_best)
                    print(
                        f"[teacher-best] step={step + 1} new best_val_loss={best_val_loss:.4f} "
                        f"(ppl={val_metrics['val_perplexity']:.2f})"
                    )

            if do_log or do_eval:
                row = {
                    "step": step + 1,
                    "tokens_seen": tokens_seen,
                    "lr": current_lr,
                    "train_loss": accum_loss,
                    "grad_norm_total": grad_norm_total,
                    "tokens_per_sec": round(tok_per_sec, 1),
                    "val_loss": val_metrics.get("val_loss"),
                    "val_perplexity": val_metrics.get("val_perplexity"),
                }
                history.append(row)
                val_str = (
                    f" val_loss={val_metrics['val_loss']:.4f} val_ppl={val_metrics['val_perplexity']:.2f}"
                    if val_metrics
                    else ""
                )
                print(
                    f"[teacher {step + 1:4d}/{max_steps}] loss={accum_loss:.4f}{val_str} "
                    f"lr={current_lr:.2e} gnorm={grad_norm_total:.3f} tok/s={tok_per_sec:,.0f}"
                )
                if wandb_run is not None:
                    wb_payload = {
                        "teacher/train_loss": accum_loss,
                        "teacher/lr": current_lr,
                        "teacher/grad_norm": grad_norm_total,
                        "teacher/tokens_per_sec": tok_per_sec,
                    }
                    if val_metrics:
                        wb_payload["teacher/val_loss"] = val_metrics["val_loss"]
                        wb_payload["teacher/val_ppl"] = val_metrics["val_perplexity"]
                    wandb_run.log(wb_payload, step=step + 1)

            if ((step + 1) % save_interval == 0) or (step == max_steps - 1):
                ckpt_state = {
                    "step": step,
                    "tokens_seen": tokens_seen,
                    "best_val_loss": best_val_loss,
                    "teacher_config": teacher_cfg,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "history": history,
                }
                save_atomic_checkpoint(ckpt_state, local_last, backup_last)
                del ckpt_state
                write_history_csv(history, out_path / "teacher_finetune_history.csv", backup_csv)
    finally:
        train_ds.close()
        val_ds.close()
        if wandb_run is not None:
            wandb_run.finish()

    write_history_csv(history, out_path / "teacher_finetune_history.csv", backup_csv)
    curve_saved = plot_teacher_finetune_curve(history, out_path / "teacher_finetune_curve.png")

    # Free optimizer VRAM before restoring best weights and exporting compact BF16 safetensors
    del optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_payload, best_source = load_best_checkpoint(local_best, backup_best, map_location="cpu")
    model.to("cpu")
    if best_payload is not None:
        model.load_state_dict(best_payload["model_state_dict"], strict=True)
        best_val_loss = float(best_payload["best_val_loss"])
        del best_payload
        gc.collect()

    if hasattr(model, "activation_checkpointing_disable"):
        model.activation_checkpointing_disable()
    elif hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.to(dtype=torch.bfloat16)

    best_hf_dir = work_path / "teacher_best_hf"
    best_hf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_hf_dir, safe_serialization=True)
    tok_src = tokenizer_id or base_model_id
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    tokenizer.save_pretrained(best_hf_dir)

    hf_revision: str | None = None
    if hf_repo_id:
        hf_revision = push_hf_pretrained_to_hub(
            best_hf_dir,
            repo_id=hf_repo_id,
            commit_message=(
                f"Week 6A fine-tuned Qwen3-0.6B Teacher on TinyStories "
                f"({tokens_seen:,} tokens, seed={seed}, val_ppl={math.exp(min(best_val_loss, 20.0)):.2f})"
            ),
            token=hf_token,
            private=True,
        )
        print(f"[hf] Pushed Teacher best_hf to {hf_repo_id} @ revision {hf_revision}")

    elapsed = time.perf_counter() - t_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "6A_teacher_finetune",
        "base_model_id": base_model_id,
        "base_revision": base_revision,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "packages": _get_package_versions(),
        "dtype": dtype_name,
        "gradient_checkpointing": use_grad_ckpt,
        "seed": seed,
        "resumed_from": resumed_from,
        "best_checkpoint_source": str(best_source) if best_source is not None else "final_weights",
        "max_steps": max_steps,
        "seqs_per_step": seqs_per_step,
        "tokens_per_step": tokens_per_step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "best_val_perplexity": math.exp(min(best_val_loss, 20.0)) if math.isfinite(best_val_loss) else None,
        "best_hf_dir": str(best_hf_dir),
        "hf_repo_id": hf_repo_id,
        "hf_revision": hf_revision,
        "curve_saved": curve_saved,
        "elapsed_seconds": round(elapsed, 2),
        "peak_vram_mb": peak_vram_mb,
    }
    (out_path / "teacher_finetune_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    backup_output_files(
        out_path,
        backup_path,
        ["teacher_finetune_summary.json", "teacher_finetune_history.csv", "teacher_finetune_curve.png"],
    )
    return summary


def load_frozen_teacher(
    teacher_repo_id: str,
    device: torch.device,
    teacher_revision: str | None = None,
    hf_token: str | None = None,
) -> nn.Module:
    """Load a Hugging Face CausalLM Teacher in BF16/FP16 and freeze it strictly."""
    from transformers import AutoModelForCausalLM

    load_kwargs: dict[str, Any] = {}
    if teacher_revision:
        load_kwargs["revision"] = teacher_revision
    if hf_token:
        load_kwargs["token"] = hf_token
    if device.type == "cuda":
        load_kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    teacher = AutoModelForCausalLM.from_pretrained(teacher_repo_id, **load_kwargs).to(device)
    if hasattr(teacher, "config"):
        teacher.config.use_cache = False
    return freeze_teacher_model(teacher)


def _load_existing_pilot_results(
    output_dir: Path,
    backup_dir: Path | None,
) -> dict[str, dict[str, Any]]:
    """Load previously completed pilot candidate rows from local output and Drive backup (non-destructive)."""
    existing: dict[str, dict[str, Any]] = {}
    search_dirs: list[Path] = []
    if backup_dir is not None:
        search_dirs.append(backup_dir)
    search_dirs.append(output_dir)

    for d in search_dirs:
        json_path = d / "pilot_tuning.json"
        if json_path.exists():
            try:
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                for row in payload.get("candidates", []):
                    name = row.get("name")
                    if name:
                        existing[str(name)] = dict(row)
            except Exception:  # noqa: BLE001
                pass
        csv_path = d / "pilot_tuning.csv"
        if csv_path.exists():
            try:
                with csv_path.open("r", encoding="utf-8", newline="") as f:
                    for raw_row in csv.DictReader(f):
                        name = raw_row.get("name")
                        if not name or str(name) in existing:
                            continue
                        parsed: dict[str, Any] = {"name": str(name)}
                        for k, v in raw_row.items():
                            if k == "name" or v is None or v == "":
                                continue
                            if k in ("steps", "pilot_warmup_steps", "tokens_seen"):
                                parsed[k] = int(float(v))
                            elif k == "compiled":
                                parsed[k] = str(v).lower() == "true"
                            else:
                                try:
                                    parsed[k] = float(v)
                                except ValueError:
                                    parsed[k] = v
                        existing[str(name)] = parsed
            except Exception:  # noqa: BLE001
                pass
    return existing


def run_distillation_pilot(
    model_cfg: Qwen3StudentConfig,
    pilot_cfg: dict[str, Any],
    teacher_repo_id: str,
    data_dir: str | Path,
    output_dir: str | Path,
    device: torch.device,
    teacher_revision: str | None = None,
    backup_dir: str | Path | None = None,
    compile_model: bool = False,
    force_rerun: bool = False,
    use_wandb: bool = False,
    wandb_project: str = "llm-compression-lab",
    hf_token: str | None = None,
    teacher_model: nn.Module | None = None,
) -> dict[str, Any]:
    """Phase 6B: Pilot sweep over `(temperature, alpha)` merging any completed Drive/local candidates."""
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    seq_len = int(pilot_cfg["seq_len"])
    micro_batch_size = int(pilot_cfg["micro_batch_size"])
    grad_accum_steps = int(pilot_cfg["grad_accum_steps"])
    seqs_per_step = micro_batch_size * grad_accum_steps
    tokens_per_step = seqs_per_step * seq_len
    max_steps = int(pilot_cfg["max_steps"])
    warmup_steps = int(pilot_cfg.get("pilot_warmup_steps", 30))
    lr = float(pilot_cfg["lr"])
    min_lr = float(pilot_cfg["min_lr"])
    weight_decay = float(pilot_cfg.get("weight_decay", 0.1))
    grad_clip = float(pilot_cfg.get("grad_clip", 1.0))
    dtype_name = str(pilot_cfg.get("dtype", "bfloat16"))
    chunk_tokens = int(pilot_cfg.get("chunk_tokens", 1024))
    log_interval = int(pilot_cfg.get("log_interval", 50))
    eval_bs, eval_batches = _resolve_eval_batch_and_count(pilot_cfg, micro_batch_size)
    seed = int(pilot_cfg.get("seed", 42))
    candidates = list(pilot_cfg["candidates"])

    data_path = Path(data_dir)
    out_path = Path(output_dir)
    backup_path = Path(backup_dir) if backup_dir is not None else None
    out_path.mkdir(parents=True, exist_ok=True)

    merged_results = {} if force_rerun else _load_existing_pilot_results(out_path, backup_path)
    pending_candidates = [c for c in candidates if str(c["name"]) not in merged_results]
    for c in candidates:
        cname = str(c["name"])
        if cname in merged_results:
            prev = merged_results[cname]
            print(
                f"[pilot-skip] Reusing existing result for {cname}: "
                f"val_loss={prev.get('val_loss')}, val_ppl={prev.get('val_perplexity')}"
            )

    t_all = time.perf_counter()
    teacher_compiled = False
    student_compiled_any = False

    if pending_candidates:
        raw_teacher = (
            freeze_teacher_model(teacher_model.to(device))
            if teacher_model is not None
            else load_frozen_teacher(teacher_repo_id, device, teacher_revision=teacher_revision, hf_token=hf_token)
        )
        eval_teacher, teacher_compiled = maybe_compile_model(raw_teacher, compile_model, device, label="pilot-teacher")

        train_ds = MemmapTokenDataset(data_path / "train.bin", seq_len=seq_len)
        val_ds = MemmapTokenDataset(data_path / "val.bin", seq_len=seq_len)

        try:
            for cand in pending_candidates:
                name = str(cand["name"])
                temperature = float(cand["temperature"])
                alpha = float(cand["alpha"])
                print(
                    f"\n=== Pilot [{name}]: T={temperature}, alpha={alpha}, steps={max_steps}, "
                    f"warmup={warmup_steps}, compile={compile_model} ==="
                )

                set_seed(seed)
                batcher = DeterministicChunkBatcher(train_ds, seqs_per_step=seqs_per_step, seed=seed)
                raw_student = MiniQwen3ForCausalLM(model_cfg).to(device).train()
                optimizer = build_adamw_optimizer(raw_student, lr=lr, weight_decay=weight_decay)
                train_student, student_compiled = maybe_compile_model(
                    raw_student, compile_model, device, label=f"pilot-student-{name}"
                )
                student_compiled_any = student_compiled_any or student_compiled

                wandb_run = None
                if use_wandb:
                    try:
                        import wandb

                        wandb_run = wandb.init(
                            project=wandb_project,
                            name=f"week06-pilot-{name}",
                            config={
                                "phase": "6B_pilot",
                                "candidate": name,
                                "temperature": temperature,
                                "alpha": alpha,
                                "max_steps": max_steps,
                                "pilot_warmup_steps": warmup_steps,
                                "chunk_tokens": chunk_tokens,
                                "compiled": student_compiled,
                                "seed": seed,
                            },
                            reinit="finish_previous",
                        )
                    except ImportError:
                        print("[WARN] --wandb enabled but `wandb` is not installed; continuing without W&B.")

                t0 = time.perf_counter()
                last_total = 0.0
                last_kl = 0.0
                last_ce = 0.0
                try:
                    for step in range(max_steps):
                        step_t0 = time.perf_counter()
                        current_lr = get_cosine_lr(step, max_steps, lr, min_lr, warmup_steps)
                        for group in optimizer.param_groups:
                            group["lr"] = current_lr

                        optimizer.zero_grad(set_to_none=True)
                        accum_total = 0.0
                        accum_kl = 0.0
                        accum_ce = 0.0

                        for micro_idx in range(grad_accum_steps):
                            x, y = batcher.get_micro_batch(step, micro_idx, micro_batch_size)
                            x = x.to(device, non_blocking=True)
                            y = y.to(device, non_blocking=True)
                            with torch.no_grad(), get_autocast_context(device, dtype_name):
                                if teacher_compiled:
                                    try:
                                        t_logits = forward_teacher_logits(eval_teacher, x)
                                    except Exception as exc:  # noqa: BLE001
                                        print(f"[WARN] Compiled pilot teacher failed ({exc}); using eager teacher.")
                                        eval_teacher = raw_teacher
                                        teacher_compiled = False
                                        t_logits = forward_teacher_logits(eval_teacher, x)
                                else:
                                    t_logits = forward_teacher_logits(eval_teacher, x)
                            with get_autocast_context(device, dtype_name):
                                s_logits, _ = train_student(x)
                            loss, parts = compute_distillation_loss(
                                s_logits,
                                t_logits,
                                y,
                                temperature=temperature,
                                alpha=alpha,
                                chunk_tokens=chunk_tokens,
                            )
                            (loss / grad_accum_steps).backward()
                            accum_total += parts["total_loss"] / grad_accum_steps
                            accum_kl += parts["kl_loss"] / grad_accum_steps
                            accum_ce += parts["ce_loss"] / grad_accum_steps
                            del s_logits, t_logits, loss, x, y

                        if not (math.isfinite(accum_total) and math.isfinite(accum_kl) and math.isfinite(accum_ce)):
                            raise RuntimeError(f"Non-finite pilot loss in {name} at step {step}")

                        torch.nn.utils.clip_grad_norm_(raw_student.parameters(), grad_clip)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        last_total, last_kl, last_ce = accum_total, accum_kl, accum_ce
                        tok_per_sec = tokens_per_step / max(1e-6, time.perf_counter() - step_t0)

                        if step == 0 or (step + 1) % log_interval == 0 or step == max_steps - 1:
                            print(
                                f"  [pilot {name} {step + 1:3d}/{max_steps}] total={accum_total:.4f} "
                                f"kl={accum_kl:.4f} ce={accum_ce:.4f} lr={current_lr:.2e} tok/s={tok_per_sec:,.0f}"
                            )
                            if wandb_run is not None:
                                wandb_run.log(
                                    {
                                        "pilot/total_loss": accum_total,
                                        "pilot/kl_loss": accum_kl,
                                        "pilot/ce_loss": accum_ce,
                                        "pilot/lr": current_lr,
                                        "pilot/tokens_per_sec": tok_per_sec,
                                    },
                                    step=step + 1,
                                )

                    assert_teacher_frozen(raw_teacher)
                    val_metrics = evaluate_student_val(
                        raw_student,
                        val_ds,
                        batch_size=eval_bs,
                        max_batches=eval_batches,
                        device=device,
                        dtype_name=dtype_name,
                    )
                    elapsed_cand = time.perf_counter() - t0
                    avg_tok_s = (max_steps * tokens_per_step) / max(1e-6, elapsed_cand)
                    if wandb_run is not None:
                        wandb_run.log(
                            {"pilot/val_loss": val_metrics["val_loss"], "pilot/val_ppl": val_metrics["val_perplexity"]},
                            step=max_steps,
                        )

                    row = {
                        "name": name,
                        "temperature": temperature,
                        "alpha": alpha,
                        "steps": max_steps,
                        "pilot_warmup_steps": warmup_steps,
                        "tokens_seen": max_steps * tokens_per_step,
                        "final_train_total_loss": round(last_total, 5),
                        "final_train_kl_loss": round(last_kl, 5),
                        "final_train_ce_loss": round(last_ce, 5),
                        "val_loss": round(val_metrics["val_loss"], 5),
                        "val_perplexity": round(val_metrics["val_perplexity"], 4),
                        "elapsed_seconds": round(elapsed_cand, 2),
                        "avg_tokens_per_sec": round(avg_tok_s, 1),
                        "compiled": bool(student_compiled),
                    }
                    merged_results[name] = row
                    print(
                        f"  => [{name}] val_loss={row['val_loss']:.4f}, val_ppl={row['val_perplexity']:.2f} "
                        f"({elapsed_cand:.1f}s, avg={avg_tok_s:,.0f} tok/s)"
                    )
                finally:
                    if wandb_run is not None:
                        wandb_run.finish()
                    del train_student, raw_student, optimizer
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
        finally:
            train_ds.close()
            val_ds.close()
            del raw_teacher, eval_teacher
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    results_sorted = sorted(merged_results.values(), key=lambda r: float(r["val_perplexity"]))
    best = results_sorted[0]
    write_history_csv(
        results_sorted,
        out_path / "pilot_tuning.csv",
        (backup_path / "pilot_tuning.csv") if backup_path else None,
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "6B_pilot_tuning",
        "teacher_repo_id": teacher_repo_id,
        "teacher_revision": teacher_revision,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "packages": _get_package_versions(),
        "compiled": bool(student_compiled_any or teacher_compiled),
        "seed": seed,
        "seqs_per_step": seqs_per_step,
        "tokens_per_step": tokens_per_step,
        "pilot_warmup_steps": warmup_steps,
        "chunk_tokens": chunk_tokens,
        "recommended": {
            "name": best["name"],
            "temperature": best["temperature"],
            "alpha": best["alpha"],
            "val_perplexity": best["val_perplexity"],
        },
        "candidates": results_sorted,
        "total_elapsed_seconds": round(time.perf_counter() - t_all, 2),
    }
    (out_path / "pilot_tuning.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    backup_output_files(out_path, backup_path, ["pilot_tuning.json", "pilot_tuning.csv"])
    return summary


def run_distillation_training(
    model_cfg: Qwen3StudentConfig,
    distill_cfg: dict[str, Any],
    teacher_repo_id: str,
    data_dir: str | Path,
    work_dir: str | Path,
    output_dir: str | Path,
    device: torch.device,
    teacher_revision: str | None = None,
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
    teacher_model: nn.Module | None = None,
    teacher_val_ppl: float | None = None,
    baseline_history_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Phase 6C: Full soft-label + hard-label Knowledge Distillation for Mini-Qwen3 (~80M)."""
    seed = int(distill_cfg.get("seed", 42))
    set_seed(seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    seq_len = int(distill_cfg["seq_len"])
    micro_batch_size = int(distill_cfg["micro_batch_size"])
    grad_accum_steps = int(distill_cfg["grad_accum_steps"])
    seqs_per_step = micro_batch_size * grad_accum_steps
    tokens_per_step = seqs_per_step * seq_len
    max_steps = int(distill_cfg["max_steps"])
    temperature = float(distill_cfg["temperature"])
    alpha = float(distill_cfg["alpha"])
    chunk_tokens = int(distill_cfg.get("chunk_tokens", 1024))
    lr = float(distill_cfg["lr"])
    min_lr = float(distill_cfg["min_lr"])
    warmup_steps = int(distill_cfg["warmup_steps"])
    weight_decay = float(distill_cfg.get("weight_decay", 0.1))
    grad_clip = float(distill_cfg.get("grad_clip", 1.0))
    dtype_name = str(distill_cfg.get("dtype", "bfloat16"))
    log_interval = int(distill_cfg.get("log_interval", 50))
    eval_interval = int(distill_cfg.get("eval_interval", 200))
    eval_bs, eval_batches = _resolve_eval_batch_and_count(distill_cfg, micro_batch_size)
    save_interval = int(distill_cfg.get("save_interval", 500))

    data_path = Path(data_dir)
    work_path = Path(work_dir)
    out_path = Path(output_dir)
    backup_path = Path(backup_dir) if backup_dir is not None else None
    work_path.mkdir(parents=True, exist_ok=True)
    out_path.mkdir(parents=True, exist_ok=True)

    train_ds = MemmapTokenDataset(data_path / "train.bin", seq_len=seq_len)
    val_ds = MemmapTokenDataset(data_path / "val.bin", seq_len=seq_len)
    batcher = DeterministicChunkBatcher(train_ds, seqs_per_step=seqs_per_step, seed=seed)

    # Load and strictly freeze Teacher
    raw_teacher = (
        freeze_teacher_model(teacher_model.to(device))
        if teacher_model is not None
        else load_frozen_teacher(teacher_repo_id, device, teacher_revision=teacher_revision, hf_token=hf_token)
    )
    eval_teacher, teacher_compiled = maybe_compile_model(raw_teacher, compile_model, device, label="teacher")

    # Always keep `raw_student` unwrapped for clean state_dict, grad_norm, and HF export
    raw_student = MiniQwen3ForCausalLM(model_cfg).to(device)
    optimizer = build_adamw_optimizer(raw_student, lr=lr, weight_decay=weight_decay)

    local_last = work_path / "last.pt"
    local_best = work_path / "best.pt"
    backup_last = (backup_path / "last.pt") if backup_path is not None else None
    backup_best = (backup_path / "best.pt") if backup_path is not None else None
    backup_csv = (backup_path / "distill_history.csv") if backup_path is not None else None

    start_step = 0
    best_val_loss = float("inf")
    tokens_seen = 0
    history: list[dict[str, Any]] = []
    resumed_from: str | None = None

    if resume:
        ckpt, ckpt_path = load_latest_checkpoint(local_last, backup_last, map_location="cpu")
        if ckpt is not None:
            raw_student.load_state_dict(ckpt["model_state_dict"], strict=True)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_step = int(ckpt["step"]) + 1
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            tokens_seen = int(ckpt.get("tokens_seen", start_step * tokens_per_step))
            history = filter_history_for_resume(list(ckpt.get("history", [])), resume_step=start_step)
            resumed_from = str(ckpt_path)
            del ckpt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            write_history_csv(history, out_path / "distill_history.csv", backup_csv)
            print(
                f"[resume] Loaded {ckpt_path} -> continuing at step {start_step}/{max_steps} "
                f"(filtered history={len(history)} rows, best_val_loss={best_val_loss:.4f}, "
                f"tokens_seen={tokens_seen:,})"
            )

    train_student, student_compiled = maybe_compile_model(raw_student, compile_model, device, label="student")

    wandb_run = None
    if use_wandb:
        try:
            import wandb

            wandb_run = wandb.init(
                project=wandb_project,
                name=wandb_run_name or f"week06-distill-T{temperature}-a{alpha}-{max_steps}steps",
                config={
                    **model_cfg.to_dict(),
                    **distill_cfg,
                    "teacher_repo_id": teacher_repo_id,
                    "teacher_revision": teacher_revision,
                },
                resume="allow" if resume else None,
            )
        except ImportError:
            print("[WARN] --wandb enabled but `wandb` is not installed; continuing without W&B.")

    t_start = time.perf_counter()
    try:
        train_student.train()
        for step in range(start_step, max_steps):
            step_t0 = time.perf_counter()
            current_lr = get_cosine_lr(step, max_steps, lr, min_lr, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            optimizer.zero_grad(set_to_none=True)
            accum_total = 0.0
            accum_kl = 0.0
            accum_ce = 0.0

            for micro_idx in range(grad_accum_steps):
                x, y = batcher.get_micro_batch(step, micro_idx, micro_batch_size)
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with torch.no_grad(), get_autocast_context(device, dtype_name):
                    if teacher_compiled:
                        try:
                            t_logits = forward_teacher_logits(eval_teacher, x)
                        except Exception as exc:  # noqa: BLE001
                            print(f"[WARN] Compiled teacher forward failed ({exc}); switching to eager teacher.")
                            eval_teacher = raw_teacher
                            teacher_compiled = False
                            t_logits = forward_teacher_logits(eval_teacher, x)
                    else:
                        t_logits = forward_teacher_logits(eval_teacher, x)

                with get_autocast_context(device, dtype_name):
                    s_logits, _ = train_student(x)

                loss, parts = compute_distillation_loss(
                    s_logits,
                    t_logits,
                    y,
                    temperature=temperature,
                    alpha=alpha,
                    chunk_tokens=chunk_tokens,
                    use_checkpoint=True,
                )
                (loss / grad_accum_steps).backward()
                accum_total += parts["total_loss"] / grad_accum_steps
                accum_kl += parts["kl_loss"] / grad_accum_steps
                accum_ce += parts["ce_loss"] / grad_accum_steps
                del s_logits, t_logits, loss, x, y

            if not (math.isfinite(accum_total) and math.isfinite(accum_kl) and math.isfinite(accum_ce)):
                raise RuntimeError(
                    f"Non-finite distillation loss at step {step}: "
                    f"total={accum_total}, kl={accum_kl}, ce={accum_ce}"
                )

            grad_norm_total = float(torch.nn.utils.clip_grad_norm_(raw_student.parameters(), grad_clip).item())
            do_log = (step == start_step) or ((step + 1) % log_interval == 0) or (step == max_steps - 1)
            layer_norms = compute_layer_grad_norms(raw_student) if do_log else {}
            if do_log:
                assert_teacher_frozen(raw_teacher)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            tokens_seen += tokens_per_step
            step_dt = max(1e-6, time.perf_counter() - step_t0)
            tok_per_sec = tokens_per_step / step_dt

            do_eval = ((step + 1) % eval_interval == 0) or (step == max_steps - 1)
            val_metrics: dict[str, float] = {}
            if do_eval:
                val_metrics = evaluate_student_val(
                    raw_student,
                    val_ds,
                    batch_size=eval_bs,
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
                        "temperature": temperature,
                        "alpha": alpha,
                        "teacher_repo_id": teacher_repo_id,
                        "teacher_revision": teacher_revision,
                        "model_config": model_cfg.to_dict(),
                        "model_state_dict": raw_student.state_dict(),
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
                    "train_total_loss": accum_total,
                    "train_kl_loss": accum_kl,
                    "train_ce_loss": accum_ce,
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
                    f"[step {step + 1:5d}/{max_steps}] total={accum_total:.4f} kl={accum_kl:.4f} "
                    f"ce={accum_ce:.4f}{val_str} lr={current_lr:.2e} gnorm={grad_norm_total:.3f} "
                    f"tok/s={tok_per_sec:,.0f}"
                )
                if wandb_run is not None:
                    wb_payload = {
                        "train/total_loss": accum_total,
                        "train/kl_loss": accum_kl,
                        "train/ce_loss": accum_ce,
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
                    "temperature": temperature,
                    "alpha": alpha,
                    "teacher_repo_id": teacher_repo_id,
                    "teacher_revision": teacher_revision,
                    "model_config": model_cfg.to_dict(),
                    "distill_config": distill_cfg,
                    "model_state_dict": raw_student.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "history": history,
                }
                save_atomic_checkpoint(ckpt_state, local_last, backup_last)
                del ckpt_state
                write_history_csv(history, out_path / "distill_history.csv", backup_csv)
    finally:
        train_ds.close()
        val_ds.close()
        if wandb_run is not None:
            wandb_run.finish()

    # Final history CSV & comparison chart
    write_history_csv(history, out_path / "distill_history.csv", backup_csv)
    loss_curve_saved = plot_distill_curves(
        history,
        out_path / "distill_loss_curve.png",
        baseline_history_csv=baseline_history_csv,
        teacher_val_ppl=teacher_val_ppl,
    )

    # Free Teacher, compiled wrapper, and optimizer from GPU before loading best checkpoint & generating
    del raw_teacher, eval_teacher, train_student, optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_payload, best_source = load_best_checkpoint(local_best, backup_best, map_location="cpu")
    raw_student.to("cpu")
    if best_payload is not None:
        raw_student.load_state_dict(best_payload["model_state_dict"], strict=True)
        best_val_loss = float(best_payload["best_val_loss"])
        del best_payload
        gc.collect()

    best_hf_dir = work_path / "best_hf"
    tokenizer = None
    if tokenizer_id:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    raw_student.save_hf_pretrained(best_hf_dir, tokenizer=tokenizer)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Reload verification + generation samples
    generation_samples: list[dict[str, Any]] = []
    if tokenizer is not None and prompts:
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
            commit_message=(
                f"Week 6C distilled Mini-Qwen3 (T={temperature}, alpha={alpha}, "
                f"{tokens_seen:,} tokens, val_ppl={math.exp(min(best_val_loss, 20.0)):.2f})"
            ),
            token=hf_token,
            private=True,
        )
        print(f"[hf] Pushed distilled Student best_hf to {hf_repo_id} @ revision {hf_revision}")

    elapsed = time.perf_counter() - t_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    )

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "6C_distillation",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "packages": _get_package_versions(),
        "dtype": dtype_name,
        "student_compiled": student_compiled,
        "teacher_compiled": teacher_compiled,
        "teacher_repo_id": teacher_repo_id,
        "teacher_revision": teacher_revision,
        "teacher_val_perplexity": teacher_val_ppl,
        "temperature": temperature,
        "alpha": alpha,
        "chunk_tokens": chunk_tokens,
        "seed": seed,
        "resumed_from": resumed_from,
        "best_checkpoint_source": str(best_source) if best_source is not None else "final_weights",
        "max_steps": max_steps,
        "seqs_per_step": seqs_per_step,
        "tokens_per_step": tokens_per_step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "best_val_perplexity": math.exp(min(best_val_loss, 20.0)) if math.isfinite(best_val_loss) else None,
        "parameter_counts": raw_student.count_parameters(),
        "best_hf_dir": str(best_hf_dir),
        "hf_repo_id": hf_repo_id,
        "hf_revision": hf_revision,
        "loss_curve_saved": loss_curve_saved,
        "num_generation_samples": len(generation_samples),
        "elapsed_seconds": round(elapsed, 2),
        "peak_vram_mb": peak_vram_mb,
    }
    (out_path / "distill_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Backup all final artifacts to Google Drive immediately after HF upload
    backed_up = backup_output_files(
        out_path,
        backup_path,
        [
            "distill_summary.json",
            "distill_history.csv",
            "distill_loss_curve.png",
            "generation_samples.json",
        ],
    )
    if backed_up:
        print(f"[drive-backup] Mirrored {backed_up} to {backup_path}")
    return summary


def run_local_distill_sanity(
    sanity_cfg: dict[str, Any],
    output_dir: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    """Quick local sanity check proving finite KD loss, Student updates, and bit-for-bit frozen Teacher."""
    seed = int(sanity_cfg.get("seed", 42))
    set_seed(seed)

    vocab_size = int(sanity_cfg.get("vocab_size", 256))
    t_hidden = int(sanity_cfg.get("teacher_hidden_size", 64))
    s_hidden = int(sanity_cfg.get("student_hidden_size", 32))
    n_layers = int(sanity_cfg.get("num_hidden_layers", 2))
    seq_len = int(sanity_cfg.get("seq_len", 32))
    batch_size = int(sanity_cfg.get("batch_size", 2))
    steps = int(sanity_cfg.get("steps", 6))
    chunk_tokens = int(sanity_cfg.get("chunk_tokens", 16))
    temperature = float(sanity_cfg.get("temperature", 2.0))
    alpha = float(sanity_cfg.get("alpha", 0.5))
    lr = float(sanity_cfg.get("lr", 1e-3))

    teacher_cfg = Qwen3StudentConfig(
        vocab_size=vocab_size,
        hidden_size=t_hidden,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=t_hidden * 2,
        max_position_embeddings=seq_len,
    )
    student_cfg = Qwen3StudentConfig(
        vocab_size=vocab_size,
        hidden_size=s_hidden,
        num_hidden_layers=n_layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=s_hidden * 2,
        max_position_embeddings=seq_len,
    )

    teacher = freeze_teacher_model(MiniQwen3ForCausalLM(teacher_cfg).to(device))
    student = MiniQwen3ForCausalLM(student_cfg).to(device).train()
    optimizer = build_adamw_optimizer(student, lr=lr, weight_decay=0.0)

    teacher_before = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
    student_before = {k: v.detach().clone() for k, v in student.state_dict().items()}

    tokens = torch.randint(0, vocab_size, (batch_size, seq_len + 1), device=device)
    x, y = tokens[:, :-1], tokens[:, 1:]

    trace: list[dict[str, float | int]] = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            t_logits = forward_teacher_logits(teacher, x)
        s_logits, _ = student(x)
        loss, parts = compute_distillation_loss(
            s_logits,
            t_logits,
            y,
            temperature=temperature,
            alpha=alpha,
            chunk_tokens=chunk_tokens,
            use_checkpoint=True,
        )
        loss.backward()
        assert_teacher_frozen(teacher)
        optimizer.step()
        trace.append({"step": step + 1, **parts})

    teacher_unchanged = all(
        torch.equal(teacher_before[k], v.detach()) for k, v in teacher.state_dict().items()
    )
    student_changed = any(
        not torch.equal(student_before[k], v.detach()) for k, v in student.state_dict().items()
    )
    if not teacher_unchanged:
        raise RuntimeError("Sanity check failed: Teacher weights changed!")
    if not student_changed:
        raise RuntimeError("Sanity check failed: Student weights did not change!")

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "sanity",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "temperature": temperature,
        "alpha": alpha,
        "chunk_tokens": chunk_tokens,
        "steps": steps,
        "teacher_unchanged_bit_for_bit": teacher_unchanged,
        "student_weights_updated": student_changed,
        "initial_total_loss": trace[0]["total_loss"],
        "final_total_loss": trace[-1]["total_loss"],
        "trace": trace,
    }
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "distill_sanity_check.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary
