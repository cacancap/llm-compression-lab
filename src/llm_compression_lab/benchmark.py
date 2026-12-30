"""Standardized benchmark suite (Perplexity, Prefill/Decode speed, Disk & VRAM) for Weeks 5 and 7."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import statistics
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import MemmapTokenDataset
from .quantize import get_quant_package_versions, summarize_model_footprint
from .train import set_seed


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def summarize_timing_runs(
    run_seconds: list[float],
    tokens_per_run: int,
) -> dict[str, Any]:
    """Compute mean, std, and median throughput (`tokens/s`) and latency (`ms/token`)."""
    if not run_seconds:
        raise ValueError("run_seconds must be non-empty.")
    if tokens_per_run <= 0:
        raise ValueError(f"tokens_per_run must be positive, got {tokens_per_run}.")

    tok_per_sec = [tokens_per_run / max(1e-9, s) for s in run_seconds]
    ms_per_tok = [(s * 1000.0) / tokens_per_run for s in run_seconds]
    mean_s = statistics.fmean(run_seconds)
    std_s = statistics.stdev(run_seconds) if len(run_seconds) > 1 else 0.0
    mean_tps = statistics.fmean(tok_per_sec)
    std_tps = statistics.stdev(tok_per_sec) if len(tok_per_sec) > 1 else 0.0
    median_tps = statistics.median(tok_per_sec)
    mean_ms = statistics.fmean(ms_per_tok)
    std_ms = statistics.stdev(ms_per_tok) if len(ms_per_tok) > 1 else 0.0

    return {
        "tokens_per_run": int(tokens_per_run),
        "num_runs": len(run_seconds),
        "mean_seconds": round(mean_s, 5),
        "std_seconds": round(std_s, 5),
        "mean_tokens_per_sec": round(mean_tps, 2),
        "std_tokens_per_sec": round(std_tps, 2),
        "median_tokens_per_sec": round(median_tps, 2),
        "mean_ms_per_token": round(mean_ms, 4),
        "std_ms_per_token": round(std_ms, 4),
        "raw_run_seconds": [round(s, 5) for s in run_seconds],
    }


def load_benchmark_model(
    entry: dict[str, Any],
    hf_token: str | None = None,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load one benchmark candidate cleanly with unified `bfloat16` base dtype for fair VRAM comparison."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    _cleanup_cuda()
    repo_id = entry["repo_id"]
    revision = entry.get("revision")
    load_mode = entry["load_mode"]

    local_snapshot = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            token=hf_token,
        )
    )
    tokenizer = AutoTokenizer.from_pretrained(local_snapshot)

    t0 = time.perf_counter()
    embed_dtype_used = "bfloat16"

    if load_mode in ("bf16", "compressed_tensors"):
        model = AutoModelForCausalLM.from_pretrained(
            local_snapshot,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        disk_dir: Path | None = local_snapshot
    elif load_mode == "bnb_int8":
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                local_snapshot,
                quantization_config=bnb_cfg,
                dtype=torch.bfloat16,
                device_map="auto",
            )
        except Exception:  # noqa: BLE001
            embed_dtype_used = "float16"
            model = AutoModelForCausalLM.from_pretrained(
                local_snapshot,
                quantization_config=bnb_cfg,
                dtype=torch.float16,
                device_map="auto",
            )
        disk_dir = None
    elif load_mode == "bnb_nf4":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            local_snapshot,
            quantization_config=bnb_cfg,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        disk_dir = None
    else:
        raise ValueError(f"Unsupported load_mode: {load_mode!r}")

    model.eval()
    load_seconds = round(time.perf_counter() - t0, 2)
    footprint = summarize_model_footprint(model, save_dir=disk_dir)

    # Exact decomposition: unquantized embedding bytes vs quantized/unquantized Transformer body bytes
    embed_weight = model.get_input_embeddings().weight
    embed_bytes = embed_weight.numel() * embed_weight.element_size()
    # Account for untied lm_head if present
    lm_head = model.get_output_embeddings()
    if lm_head is not None and hasattr(lm_head, "weight") and lm_head.weight.data_ptr() != embed_weight.data_ptr():
        embed_bytes += lm_head.weight.numel() * lm_head.weight.element_size()
    embed_param_mb = round(embed_bytes / (1024**2), 2)
    linear_body_mb = round(max(0.0, float(footprint["in_memory_param_mb"]) - embed_param_mb), 2)
    loaded_vram_mb = (
        round(torch.cuda.memory_allocated() / (1024**2), 2) if torch.cuda.is_available() else 0.0
    )

    footprint["embed_param_mb"] = embed_param_mb
    footprint["linear_body_mb"] = linear_body_mb
    footprint["loaded_vram_mb"] = loaded_vram_mb

    load_meta = {
        "local_snapshot": str(local_snapshot),
        "load_seconds": load_seconds,
        "embed_dtype_actual": str(embed_weight.dtype),
        "embed_dtype_requested": embed_dtype_used,
        "footprint": footprint,
    }
    return model, tokenizer, load_meta


@torch.inference_mode()
def measure_perplexity(
    model: nn.Module,
    val_dataset: MemmapTokenDataset,
    batch_size: int,
    max_batches: int,
    device: torch.device,
) -> dict[str, Any]:
    """Compute exact validation cross-entropy loss & perplexity in float32 on fixed `val.bin` chunks."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_chunks = min(len(val_dataset), batch_size * max_batches)
    total_nll = 0.0
    total_tokens = 0

    for start in range(0, total_chunks, batch_size):
        end = min(start + batch_size, total_chunks)
        x, y = val_dataset.get_batch(range(start, end))
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        out = model(x)
        logits = out.logits if hasattr(out, "logits") else out[0]
        nll_sum = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="sum",
        )
        total_nll += float(nll_sum.item())
        total_tokens += int(y.numel())

    avg_loss = total_nll / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    peak_vram_eval_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    )
    return {
        "val_loss": avg_loss,
        "val_perplexity": ppl,
        "val_tokens_evaluated": total_tokens,
        "peak_vram_eval_mb": peak_vram_eval_mb,
    }


@torch.inference_mode()
def measure_prefill_speed(
    model: nn.Module,
    val_dataset: MemmapTokenDataset,
    batch_size: int,
    warmup_runs: int,
    timed_runs: int,
    device: torch.device,
) -> dict[str, Any]:
    """Measure prefill forward pass throughput (`batch_size x seq_len` tokens) with CUDA sync."""
    model.eval()
    actual_bs = min(batch_size, len(val_dataset))
    x, _ = val_dataset.get_batch(range(actual_bs))
    x = x.to(device)
    tokens_per_run = int(x.numel())

    def _call_forward() -> None:
        try:
            model(x, use_cache=False)
        except TypeError:
            model(x)

    for _ in range(warmup_runs):
        _call_forward()
    _sync_cuda(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    run_seconds: list[float] = []
    for _ in range(timed_runs):
        _sync_cuda(device)
        t0 = time.perf_counter()
        _call_forward()
        _sync_cuda(device)
        run_seconds.append(time.perf_counter() - t0)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    )
    stats = summarize_timing_runs(run_seconds, tokens_per_run=tokens_per_run)
    stats["batch_size"] = actual_bs
    stats["seq_len"] = int(x.shape[1])
    stats["peak_vram_prefill_mb"] = peak_vram_mb
    return stats


def _sample_generation_avg_vram(
    model: nn.Module,
    gen_kwargs: dict[str, Any],
    device: torch.device,
) -> tuple[float, float]:
    """Run one dedicated decode pass sampling allocated VRAM at every generated token step."""
    if device.type != "cuda":
        return 0.0, 0.0

    from transformers import LogitsProcessor, LogitsProcessorList

    samples_mb: list[float] = []

    class _VramSampler(LogitsProcessor):
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            samples_mb.append(torch.cuda.memory_allocated(device) / (1024**2))
            return scores

    torch.cuda.reset_peak_memory_stats(device)
    model.generate(**gen_kwargs, logits_processor=LogitsProcessorList([_VramSampler()]))
    _sync_cuda(device)
    peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    avg_mb = round(statistics.fmean(samples_mb), 2) if samples_mb else peak_mb
    return avg_mb, peak_mb


@torch.inference_mode()
def measure_generation_speed(
    model: nn.Module,
    tokenizer: Any,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 128,
    batch_size: int = 1,
    warmup_runs: int = 2,
    timed_runs: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure greedy autoregressive decoding speed + average/peak VRAM across all token steps."""
    model.eval()
    set_seed(seed)

    encoded = tokenizer([prompt] * batch_size, return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    prompt_len = int(input_ids.shape[1])

    gen_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.eos_token_id,
    }

    for _ in range(warmup_runs):
        model.generate(**gen_kwargs)
    _sync_cuda(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    run_seconds: list[float] = []
    actual_new_tokens_list: list[int] = []
    for _ in range(timed_runs):
        _sync_cuda(device)
        t0 = time.perf_counter()
        out_ids = model.generate(**gen_kwargs)
        _sync_cuda(device)
        dt = time.perf_counter() - t0
        run_seconds.append(dt)
        new_per_seq = int(out_ids.shape[1] - prompt_len)
        actual_new_tokens_list.append(new_per_seq * batch_size)

    peak_vram_gen_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    )
    avg_vram_gen_mb, sampled_peak_mb = _sample_generation_avg_vram(model, gen_kwargs, device)
    peak_vram_gen_mb = max(peak_vram_gen_mb, sampled_peak_mb)

    avg_actual_tokens = int(round(statistics.fmean(actual_new_tokens_list)))
    stats = summarize_timing_runs(run_seconds, tokens_per_run=avg_actual_tokens)
    stats["batch_size"] = int(batch_size)
    stats["prompt_tokens"] = prompt_len
    stats["actual_new_tokens_per_seq"] = avg_actual_tokens // batch_size
    stats["avg_vram_gen_mb"] = avg_vram_gen_mb
    stats["peak_vram_gen_mb"] = peak_vram_gen_mb
    return stats


def write_benchmark_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def render_benchmark_charts(rows: list[dict[str, Any]], output_dir: str | Path) -> dict[str, bool]:
    """Generate 3 core charts for primary group + optional scale-effect chart (`80M` vs `0.6B`)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {
        "chart_perplexity": False,
        "chart_speed": False,
        "chart_memory_vs_ppl": False,
        "chart_scale_effect": False,
    }

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[WARN] matplotlib not installed; skipping benchmark PNG charts.")
        return saved

    # Separate primary group (student-80m) from optional scale-reference group (teacher-0.6b)
    primary_rows = [r for r in rows if r.get("group", "student-80m") == "student-80m"] or list(rows)
    teacher_rows = [r for r in rows if r.get("group") == "teacher-0.6b"]

    labels = [r["label"] for r in primary_rows]
    x = np.arange(len(labels))
    ppls = [r["val_perplexity"] for r in primary_rows]
    base_ppl = ppls[0]
    colors = ["#2563eb" if i == 0 else "#0ea5e9" if r["bits"] == 8 else "#f97316" for i, r in enumerate(primary_rows)]

    # 1. Perplexity comparison (primary group)
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    bars = ax.bar(x, ppls, color=colors, width=0.56, edgecolor="#1e293b", linewidth=0.8)
    ax.axhline(base_ppl, color="#1d4ed8", linestyle="--", linewidth=1.2, alpha=0.8, label=f"Baseline ({base_ppl:.3f})")
    top_ppl = max(ppls)
    for bar, r in zip(bars, primary_rows):
        h = bar.get_height()
        delta = r["delta_ppl"]
        delta_txt = "base" if abs(delta) < 1e-6 else f"{delta:+.3f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + top_ppl * 0.018,
            f"{h:.3f}\n({delta_txt})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Validation Perplexity (lower is better)")
    ax.set_title("Perplexity Comparison Before vs. After Quantization (Mini-Qwen3 80M)", pad=12)
    ax.set_ylim(0, top_ppl * 1.28)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "chart_perplexity.png", dpi=150)
    plt.close(fig)
    saved["chart_perplexity"] = True

    # 2. Speed comparison (Decode B=1, B=8 & Prefill)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    b1_tps = [r.get("decode_b1_tok_s", 0.0) or 0.0 for r in primary_rows]
    b1_std = [r.get("decode_b1_std_tok_s", 0.0) or 0.0 for r in primary_rows]
    b8_tps = [r.get("decode_b8_tok_s", 0.0) or 0.0 for r in primary_rows]
    b8_std = [r.get("decode_b8_std_tok_s", 0.0) or 0.0 for r in primary_rows]
    w = 0.36
    bars1 = ax1.bar(x - w / 2, b1_tps, w, yerr=b1_std, capsize=3, label="Decode B=1", color="#3b82f6")
    bars2 = ax1.bar(x + w / 2, b8_tps, w, yerr=b8_std, capsize=3, label="Decode B=8", color="#10b981")
    max_dec = max([v + e for v, e in zip(b1_tps + b8_tps, b1_std + b8_std)] + [1.0])
    for b, err in zip(list(bars1) + list(bars2), b1_std + b8_std):
        h = b.get_height()
        if h > 0:
            ax1.text(
                b.get_x() + b.get_width() / 2,
                h + err + max_dec * 0.018,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.set_ylabel("Tokens / second (higher is better)")
    ax1.set_title("Autoregressive Decode Throughput (128 new tokens)")
    ax1.set_ylim(0, max_dec * 1.18)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right")

    pf_tps = [r.get("prefill_tok_s", 0.0) or 0.0 for r in primary_rows]
    pf_std = [r.get("prefill_std_tok_s", 0.0) or 0.0 for r in primary_rows]
    bars_pf = ax2.bar(x, pf_tps, width=0.55, yerr=pf_std, capsize=3, color="#8b5cf6")
    max_pf = max([v + e for v, e in zip(pf_tps, pf_std)] + [1.0])
    for b, err in zip(bars_pf, pf_std):
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2,
            h + err + max_pf * 0.02,
            f"{h:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, ha="right")
    ax2.set_ylabel("Tokens / second (higher is better)")
    ax2.set_title("Prefill Throughput (batch=8, seq_len=512)")
    ax2.set_ylim(0, max_pf * 1.18)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "chart_speed.png", dpi=150)
    plt.close(fig)
    saved["chart_speed"] = True

    # 3. Stacked Memory Decomposition (Embedding 16-bit vs Quantized Transformer Linear Body) + Avg/Peak VRAM + Scatter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.3))
    embed_mb = [r.get("embed_param_mb") or 0.0 for r in primary_rows]
    body_mb = [r.get("linear_body_mb") or (r.get("in_memory_param_mb") or 0.0) for r in primary_rows]
    param_mb = [r.get("in_memory_param_mb") or 0.0 for r in primary_rows]
    avg_vram_mb = [r.get("avg_vram_gen_b1_mb") or 0.0 for r in primary_rows]
    peak_vram_mb = [r.get("peak_vram_gen_b1_mb") or 0.0 for r in primary_rows]
    base_body = body_mb[0] if body_mb[0] > 0 else 1.0

    w3 = 0.27
    ax1.bar(x - w3, embed_mb, w3, label="Embedding 16-bit (Unquantized)", color="#cbd5e1", edgecolor="#475569", linewidth=0.6)
    b_body = ax1.bar(
        x - w3,
        body_mb,
        w3,
        bottom=embed_mb,
        label="70 Transformer Linears (Quantized)",
        color="#0284c7",
        edgecolor="#0f172a",
        linewidth=0.6,
    )
    b_avg = ax1.bar(x, avg_vram_mb, w3, label="Avg VRAM Gen B=1 (MB)", color="#10b981")
    b_peak = ax1.bar(x + w3, peak_vram_mb, w3, label="Peak VRAM Gen B=1 (MB)", color="#f59e0b")

    max_mem = max(max(peak_vram_mb), max(avg_vram_mb), max(param_mb), 1.0)
    for i, (emb, bod) in enumerate(zip(embed_mb, body_mb)):
        ratio = base_body / max(bod, 1e-6)
        tag = f"{bod:.1f}M" if i == 0 else f"{bod:.1f}M\n({ratio:.1f}x)"
        ax1.text(x[i] - w3, emb + bod + max_mem * 0.015, tag, ha="center", va="bottom", fontsize=7.4, color="#0369a1", fontweight="bold")
    for bars_grp in (b_avg, b_peak):
        for b in bars_grp:
            h = b.get_height()
            if h > 0:
                ax1.text(b.get_x() + b.get_width() / 2, h + max_mem * 0.012, f"{h:.0f}", ha="center", va="bottom", fontsize=7.4)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right")
    ax1.set_ylabel("Megabytes (MB, lower is better)")
    ax1.set_title("Embedding vs. Quantized Linears & Avg/Peak VRAM")
    ax1.set_ylim(0, max_mem * 1.36)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=7.8, loc="upper center", ncol=2, frameon=True)

    ax2.scatter(param_mb, ppls, s=115, c=colors, edgecolors="#0f172a", zorder=3)
    x_min, x_max = min(param_mb), max(param_mb)
    y_min, y_max = min(ppls), max(ppls)
    x_span = max(x_max - x_min, 10.0)
    y_span = max(y_max - y_min, 0.02)
    ax2.set_xlim(x_min - x_span * 0.10, x_max + x_span * 0.16)
    ax2.set_ylim(y_min - y_span * 0.16, y_max + y_span * 0.16)
    x_mid = 0.5 * (x_min + x_max)

    placed: list[tuple[float, float]] = []
    for px, py, lbl in sorted(zip(param_mb, ppls, labels), key=lambda item: (item[0], item[1])):
        ha, ox = ("left", 8) if px <= x_mid else ("right", -8)
        oy = 0
        for prev_x, prev_y in placed:
            if abs(px - prev_x) < x_span * 0.12 and abs(py - prev_y) < y_span * 0.09:
                oy = 11 if py >= prev_y else -11
        placed.append((px, py))
        ax2.annotate(
            lbl,
            (px, py),
            textcoords="offset points",
            xytext=(ox, oy),
            ha=ha,
            va="center",
            fontsize=8.8,
            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.78},
        )
    ax2.set_xlabel("In-Memory Parameter Size (MB, lower is better)")
    ax2.set_ylabel("Validation Perplexity (lower is better)")
    ax2.set_title("Quality vs. Memory Trade-off (Lower-Left is Better)")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "chart_memory_vs_ppl.png", dpi=150)
    plt.close(fig)
    saved["chart_memory_vs_ppl"] = True

    # 4. Scale Effect Chart (80M BF16 vs NF4 alongside 0.6B BF16 vs NF4)
    student_pair = [r for r in primary_rows if r["name"] in ("base-bf16", "bnb-nf4")]
    if len(student_pair) == 2 and len(teacher_rows) >= 2:
        pair_rows = student_pair + teacher_rows[:2]
        p_labels = [r["label"] for r in pair_rows]
        px_arr = np.arange(len(pair_rows))
        p_emb = [r.get("embed_param_mb") or 0.0 for r in pair_rows]
        p_bod = [r.get("linear_body_mb") or 0.0 for r in pair_rows]
        p_tot = [e + b for e, b in zip(p_emb, p_bod)]
        p_loaded = [r.get("loaded_vram_mb") or 0.0 for r in pair_rows]
        p_avg = [r.get("avg_vram_gen_b1_mb") or 0.0 for r in pair_rows]
        p_peak = [r.get("peak_vram_gen_b1_mb") or 0.0 for r in pair_rows]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))
        ax1.bar(px_arr, p_emb, width=0.52, label="Embedding 16-bit (Unquantized)", color="#cbd5e1", edgecolor="#475569")
        ax1.bar(px_arr, p_bod, width=0.52, bottom=p_emb, label="Transformer Linears", color="#f97316", edgecolor="#0f172a")
        max_p = max(p_tot + [1.0])
        for i in range(len(pair_rows)):
            txt = f"{p_tot[i]:.0f} MB"
            if i in (1, 3) and p_tot[i - 1] > 0:
                pct = (1.0 - p_tot[i] / p_tot[i - 1]) * 100.0
                txt = f"{p_tot[i]:.0f} MB\n(-{pct:.1f}%)"
            ax1.text(px_arr[i], p_tot[i] + max_p * 0.02, txt, ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        ax1.set_xticks(px_arr)
        ax1.set_xticklabels(p_labels, rotation=15, ha="right")
        ax1.set_ylabel("In-Memory Parameters (MB)")
        ax1.set_title("Why Scale Matters: 4-bit Compression on 80M vs. 0.6B")
        ax1.set_ylim(0, max_p * 1.22)
        ax1.grid(axis="y", alpha=0.3)
        ax1.legend(loc="upper left")

        w_v = 0.25
        b_ld = ax2.bar(px_arr - w_v, p_loaded, w_v, label="Loaded VRAM (Static)", color="#6366f1")
        b_av = ax2.bar(px_arr, p_avg, w_v, label="Avg VRAM (Gen B=1)", color="#10b981")
        b_pk = ax2.bar(px_arr + w_v, p_peak, w_v, label="Peak VRAM (Gen B=1)", color="#f59e0b")
        max_v = max(p_peak + p_avg + p_loaded + [1.0])
        for grp in (b_ld, b_av, b_pk):
            for b in grp:
                h = b.get_height()
                if h > 0:
                    ax2.text(b.get_x() + b.get_width() / 2, h + max_v * 0.015, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8)
        ax2.set_xticks(px_arr)
        ax2.set_xticklabels(p_labels, rotation=15, ha="right")
        ax2.set_ylabel("GPU VRAM (MB, lower is better)")
        ax2.set_title("Loaded vs. Average vs. Peak VRAM (BF16 -> NF4)")
        ax2.set_ylim(0, max_v * 1.18)
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(loc="upper left")

        fig.tight_layout()
        fig.savefig(out_dir / "chart_scale_effect.png", dpi=150)
        plt.close(fig)
        saved["chart_scale_effect"] = True

    return saved


def apply_quant_overview_revisions(
    config: dict[str, Any],
    overview_path: str | Path,
) -> dict[str, Any]:
    """Return a copy of `config` with `repo_id`/`revision` pinned from a PTQ overview JSON."""
    path = Path(overview_path)
    if not path.exists():
        raise FileNotFoundError(f"Quantization overview file not found: {path}")
    overview = json.loads(path.read_text(encoding="utf-8"))
    by_method = {
        str(row["method"]): row
        for row in overview.get("methods", [])
        if isinstance(row, dict) and row.get("method")
    }

    updated = json.loads(json.dumps(config))
    for entry in updated.get("models", []):
        ref = entry.get("quant_method_ref")
        if not ref or ref not in by_method:
            continue
        src = by_method[ref]
        if src.get("hf_quant_repo_id"):
            entry["repo_id"] = src["hf_quant_repo_id"]
        if src.get("hf_quant_revision"):
            entry["revision"] = src["hf_quant_revision"]
        print(
            f"[quant-overview] Pinned {entry['name']} -> {entry['repo_id']} @ {entry.get('revision')}"
        )
    return updated


def render_week07_combined_charts(
    rows: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, bool]:
    """Render 3 factorial Week 7 charts comparing Base vs. Distilled Students (+ Fine-tuned Teacher)."""
    saved = {
        "chart_week07_ppl_matrix": False,
        "chart_week07_pareto": False,
        "chart_week07_speed_and_teacher": False,
    }
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[WARN] matplotlib not installed; skipping Week 7 combined PNG charts.")
        return saved

    base_rows = [r for r in rows if r.get("group") == "base-student"]
    dist_rows = [r for r in rows if r.get("group") == "distilled-student"]
    teacher_rows = [r for r in rows if r.get("group") == "teacher-0.6b-ft"]
    if not base_rows or not dist_rows:
        return saved

    out_dir.mkdir(parents=True, exist_ok=True)
    method_order = ["bf16", "bnb-int8", "bnb-nf4", "gptq-w4", "awq-w4"]
    method_display = {
        "bf16": "BF16",
        "bnb-int8": "BnB INT8",
        "bnb-nf4": "BnB NF4",
        "gptq-w4": "GPTQ W4",
        "awq-w4": "AWQ W4",
    }

    base_by_key = {str(r.get("method_key") or r["name"]): r for r in base_rows}
    dist_by_key = {str(r.get("method_key") or r["name"]): r for r in dist_rows}
    shared_keys = [k for k in method_order if k in base_by_key and k in dist_by_key]
    if not shared_keys:
        shared_keys = [k for k in base_by_key if k in dist_by_key]

    x = np.arange(len(shared_keys))
    m_labels = [method_display.get(k, k) for k in shared_keys]
    base_ppls = [float(base_by_key[k]["val_perplexity"]) for k in shared_keys]
    dist_ppls = [float(dist_by_key[k]["val_perplexity"]) for k in shared_keys]
    base_bf16_ppl = base_ppls[0]
    teacher_bf16_ppl = float(teacher_rows[0]["val_perplexity"]) if teacher_rows else None

    # 1. Perplexity Matrix + Quantization Degradation Interaction
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))
    w = 0.36
    b1 = ax1.bar(x - w / 2, base_ppls, w, label="Base Student (Week 3)", color="#94a3b8", edgecolor="#1e293b", linewidth=0.8)
    b2 = ax1.bar(x + w / 2, dist_ppls, w, label="Distilled Student (Week 6)", color="#2563eb", edgecolor="#0f172a", linewidth=0.8)
    ax1.axhline(base_bf16_ppl, color="#475569", linestyle="--", linewidth=1.2, alpha=0.85, label=f"Base BF16 ({base_bf16_ppl:.3f})")
    if teacher_bf16_ppl is not None:
        ax1.axhline(teacher_bf16_ppl, color="#dc2626", linestyle="-.", linewidth=1.3, alpha=0.9, label=f"Teacher FT BF16 ({teacher_bf16_ppl:.3f})")

    low_y = min(base_ppls + dist_ppls + ([teacher_bf16_ppl] if teacher_bf16_ppl is not None else []))
    high_y = max(base_ppls + dist_ppls)
    y_span = max(high_y - low_y, 0.25)
    ax1.set_ylim(max(0.0, low_y - y_span * 0.22), high_y + y_span * 0.38)

    for grp_bars in (b1, b2):
        for bar in grp_bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + y_span * 0.014,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.9,
                bbox={"boxstyle": "round,pad=0.10", "fc": "white", "ec": "none", "alpha": 0.72},
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(m_labels, fontsize=9.5)
    ax1.set_ylabel("Validation Perplexity (lower is better)")
    ax1.set_title("Validation Perplexity: Base vs. Distilled Across Precisions")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.2, ncol=2, frameon=True)

    quant_keys = [k for k in shared_keys if k != "bf16"]
    if quant_keys:
        xq = np.arange(len(quant_keys))
        q_labels = [method_display.get(k, k) for k in quant_keys]
        base_deg = [float(base_by_key[k]["delta_ppl"]) for k in quant_keys]
        dist_deg = [float(dist_by_key[k]["delta_ppl"]) for k in quant_keys]
        qb1 = ax2.bar(xq - w / 2, base_deg, w, label="Base Δ PPL (vs Base BF16)", color="#f97316", edgecolor="#1e293b", linewidth=0.8)
        qb2 = ax2.bar(xq + w / 2, dist_deg, w, label="Distilled Δ PPL (vs Distilled BF16)", color="#0ea5e9", edgecolor="#0f172a", linewidth=0.8)
        ax2.axhline(0.0, color="#334155", linewidth=0.9)
        max_deg = max([abs(v) for v in base_deg + dist_deg] + [0.02])
        min_deg = min(base_deg + dist_deg + [0.0])
        ax2.set_ylim(min_deg - max_deg * 0.15, max(base_deg + dist_deg + [0.02]) + max_deg * 0.35)
        for grp_bars in (qb1, qb2):
            for bar in grp_bars:
                h = bar.get_height()
                va = "bottom" if h >= 0 else "top"
                dy = max_deg * 0.03 if h >= 0 else -max_deg * 0.03
                ax2.text(bar.get_x() + bar.get_width() / 2, h + dy, f"{h:+.4f}", ha="center", va=va, fontsize=8.2)
        ax2.set_xticks(xq)
        ax2.set_xticklabels(q_labels, fontsize=9.5)
    ax2.set_ylabel("Quantization Degradation Δ PPL (lower is better)")
    ax2.set_title("Quantization Sensitivity: Base vs. Distilled Student")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "chart_week07_ppl_matrix.png", dpi=150)
    plt.close(fig)
    saved["chart_week07_ppl_matrix"] = True

    # 2. Pareto Frontier: PPL vs In-Memory Param MB & PPL vs Avg VRAM Gen B=1 MB
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))

    def _plot_pareto(ax, x_key: str, x_label: str, title: str) -> None:
        all_pts: list[tuple[float, float, str, str]] = []
        for grp, marker, color, grp_label in (
            (base_rows, "s", "#ea580c", "Base Student"),
            (dist_rows, "o", "#2563eb", "Distilled Student"),
        ):
            xs = [float(r.get(x_key) or 0.0) for r in grp]
            ys = [float(r["val_perplexity"]) for r in grp]
            ax.scatter(xs, ys, s=105, marker=marker, c=color, edgecolors="#0f172a", zorder=4, label=grp_label)
            for r, px, py in zip(grp, xs, ys):
                short = method_display.get(str(r.get("method_key")), r["label"])
                all_pts.append((px, py, short, color))

        ax.axhline(base_bf16_ppl, color="#64748b", linestyle=":", linewidth=1.1, label=f"Base BF16 ({base_bf16_ppl:.3f})")
        xs_all = [p[0] for p in all_pts]
        ys_all = [p[1] for p in all_pts]
        x_min, x_max = min(xs_all), max(xs_all)
        y_min, y_max = min(ys_all), max(ys_all)
        x_sp = max(x_max - x_min, 8.0)
        y_sp = max(y_max - y_min, 0.05)
        ax.set_xlim(x_min - x_sp * 0.14, x_max + x_sp * 0.22)
        ax.set_ylim(y_min - y_sp * 0.18, y_max + y_sp * 0.34)
        x_mid = 0.5 * (x_min + x_max)

        placed: list[tuple[float, float]] = []
        for px, py, lbl, col in sorted(all_pts, key=lambda item: (item[0], item[1])):
            ha, ox = ("left", 8) if px <= x_mid else ("right", -8)
            oy = 0
            for prev_x, prev_y in placed:
                if abs(px - prev_x) < x_sp * 0.14 and abs(py - prev_y) < y_sp * 0.10:
                    oy = 11 if py >= prev_y else -11
            placed.append((px, py))
            ax.annotate(
                lbl,
                (px, py),
                textcoords="offset points",
                xytext=(ox, oy),
                ha=ha,
                va="center",
                fontsize=8.2,
                color=col,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.78},
            )
        ax.set_xlabel(x_label)
        ax.set_ylabel("Validation Perplexity (lower is better)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper center", ncol=3, fontsize=7.9, frameon=True)

    _plot_pareto(ax1, "in_memory_param_mb", "In-Memory Parameter Size (MB, lower is better)", "Pareto Frontier: Quality vs. Parameter Memory")
    _plot_pareto(ax2, "avg_vram_gen_b1_mb", "Average Generation VRAM B=1 (MB, lower is better)", "Pareto Frontier: Quality vs. Runtime Avg VRAM")

    fig.tight_layout()
    fig.savefig(out_dir / "chart_week07_pareto.png", dpi=150)
    plt.close(fig)
    saved["chart_week07_pareto"] = True

    # 3. Decode Speed Parity (Base vs Distilled) + End-to-End Compression vs Fine-tuned Teacher
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2))
    base_b1 = [float(base_by_key[k].get("decode_b1_tok_s") or 0.0) for k in shared_keys]
    dist_b1 = [float(dist_by_key[k].get("decode_b1_tok_s") or 0.0) for k in shared_keys]
    sb1 = ax1.bar(x - w / 2, base_b1, w, label="Base Student (Decode B=1)", color="#94a3b8", edgecolor="#1e293b", linewidth=0.8)
    sb2 = ax1.bar(x + w / 2, dist_b1, w, label="Distilled Student (Decode B=1)", color="#10b981", edgecolor="#0f172a", linewidth=0.8)
    max_spd = max(base_b1 + dist_b1 + [1.0])
    for grp_bars in (sb1, sb2):
        for bar in grp_bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + max_spd * 0.02, f"{h:.1f}", ha="center", va="bottom", fontsize=8.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_labels, fontsize=9.5)
    ax1.set_ylabel("Decode B=1 Throughput (tokens/s, higher is better)")
    ax1.set_title("Inference Speed Parity: Base vs. Distilled (0% KD Overhead)")
    ax1.set_ylim(0, max_spd * 1.22)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    # Right panel: End-to-end compression ladder from Teacher FT -> Distilled 4-bit
    ladder_candidates = []
    for r in teacher_rows:
        ladder_candidates.append(r)
    for k in ("bf16",):
        if k in base_by_key:
            ladder_candidates.append(base_by_key[k])
    for k in ("bf16", "bnb-nf4", "gptq-w4"):
        if k in dist_by_key:
            ladder_candidates.append(dist_by_key[k])

    lx = np.arange(len(ladder_candidates))
    l_labels = [r["label"] for r in ladder_candidates]
    l_mem = [float(r.get("in_memory_param_mb") or 0.0) for r in ladder_candidates]
    l_ppl = [float(r["val_perplexity"]) for r in ladder_candidates]
    t_mem = l_mem[0] if (teacher_rows and l_mem[0] > 0) else max(l_mem + [1.0])

    l_colors = ["#dc2626" if r.get("group") == "teacher-0.6b-ft" else "#64748b" if r.get("group") == "base-student" else "#2563eb" for r in ladder_candidates]
    lbars = ax2.bar(lx, l_mem, width=0.52, color=l_colors, edgecolor="#0f172a", linewidth=0.8, alpha=0.88, label="In-Memory Params (MB)")
    ax2.set_xticks(lx)
    ax2.set_xticklabels(l_labels, rotation=18, ha="right", fontsize=8.6)
    ax2.set_ylabel("In-Memory Parameter Size (MB, lower is better)")
    ax2.set_ylim(0, max(l_mem + [1.0]) * 1.25)
    ax2.grid(axis="y", alpha=0.3)
    for i, (bar, m) in enumerate(zip(lbars, l_mem)):
        ratio = t_mem / max(m, 1e-6)
        txt = f"{m:.0f} MB" if i == 0 else f"{m:.0f} MB\n({ratio:.1f}x)"
        ax2.text(bar.get_x() + bar.get_width() / 2, m + max(l_mem) * 0.02, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2_r = ax2.twinx()
    ax2_r.plot(lx, l_ppl, color="#f59e0b", marker="D", markersize=6.5, linewidth=2.0, label="Val Perplexity (right axis)")
    ax2_r.set_ylabel("Validation Perplexity (lower is better)", color="#b45309")
    ax2_r.tick_params(axis="y", labelcolor="#b45309")
    ax2_r.set_ylim(min(l_ppl) * 0.90, max(l_ppl) * 1.12)
    for px_i, py_i in zip(lx, l_ppl):
        ax2_r.text(
            px_i,
            py_i + (max(l_ppl) - min(l_ppl) + 0.2) * 0.06,
            f"{py_i:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.1,
            color="#92400e",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#f59e0b", "lw": 0.7, "alpha": 0.92},
        )

    ax2.set_title("End-to-End Compression: Teacher 0.6B → Distilled 4-bit")
    h1, lb1 = ax2.get_legend_handles_labels()
    h2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, lb1 + lb2, loc="upper right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "chart_week07_speed_and_teacher.png", dpi=150)
    plt.close(fig)
    saved["chart_week07_speed_and_teacher"] = True

    return saved


def run_benchmark_suite(
    config: dict[str, Any],
    val_bin_path: str | Path,
    output_dir: str | Path,
    hf_token: str | None = None,
) -> dict[str, Any]:
    """Run full benchmark suite across all models listed in `config['models']`."""
    if not torch.cuda.is_available():
        raise RuntimeError("GPU benchmark suite requires a CUDA GPU (run on Colab NVIDIA L4).")

    device = torch.device("cuda")
    eval_cfg = config["evaluation"]
    speed_cfg = config["speed"]
    seq_len = int(eval_cfg["seq_len"])
    eval_bs = int(eval_cfg["eval_batch_size"])
    eval_batches = int(eval_cfg["eval_batches"])
    seed = int(eval_cfg.get("seed", 42))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_results: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    with MemmapTokenDataset(val_bin_path, seq_len=seq_len) as val_ds:
        for entry in config["models"]:
            name = entry["name"]
            group = entry.get("group", "student-80m")
            print(f"\n=== Benchmarking [{group}]: {name} ({entry['label']}) ===")
            model, tokenizer, load_meta = load_benchmark_model(entry, hf_token=hf_token)

            ppl_metrics = measure_perplexity(
                model, val_ds, batch_size=eval_bs, max_batches=eval_batches, device=device
            )
            prefill_metrics = measure_prefill_speed(
                model,
                val_ds,
                batch_size=int(speed_cfg["prefill_batch_size"]),
                warmup_runs=int(speed_cfg["warmup_runs"]),
                timed_runs=int(speed_cfg["timed_runs"]),
                device=device,
            )

            decode_by_bs: dict[str, dict[str, Any]] = {}
            for bs in speed_cfg["decode_batch_sizes"]:
                decode_by_bs[f"b{bs}"] = measure_generation_speed(
                    model,
                    tokenizer=tokenizer,
                    prompt=speed_cfg["prompt"],
                    device=device,
                    max_new_tokens=int(speed_cfg["max_new_tokens"]),
                    batch_size=int(bs),
                    warmup_runs=int(speed_cfg["warmup_runs"]),
                    timed_runs=int(speed_cfg["timed_runs"]),
                    seed=seed,
                )

            fp = load_meta["footprint"]
            raw_entry = {
                "name": name,
                "label": entry["label"],
                "group": group,
                "bits": int(entry["bits"]),
                "load_mode": entry["load_mode"],
                "repo_id": entry["repo_id"],
                "revision": entry.get("revision"),
                "load_meta": load_meta,
                "perplexity": ppl_metrics,
                "prefill": prefill_metrics,
                "decode": decode_by_bs,
            }
            raw_results.append(raw_entry)

            b1 = decode_by_bs.get("b1", {})
            b8 = decode_by_bs.get("b8", {})
            row = {
                "name": name,
                "label": entry["label"],
                "group": group,
                "method_key": entry.get("method_key"),
                "bits": int(entry["bits"]),
                "load_mode": entry["load_mode"],
                "embed_dtype": load_meta["embed_dtype_actual"],
                "val_loss": round(ppl_metrics["val_loss"], 5),
                "val_perplexity": round(ppl_metrics["val_perplexity"], 4),
                "delta_ppl": 0.0,
                "delta_vs_base_bf16": 0.0,
                "val_tokens": int(ppl_metrics["val_tokens_evaluated"]),
                "disk_safetensors_mb": fp.get("safetensors_mb"),
                "in_memory_param_mb": fp.get("in_memory_param_mb"),
                "embed_param_mb": fp.get("embed_param_mb"),
                "linear_body_mb": fp.get("linear_body_mb"),
                "loaded_vram_mb": fp.get("loaded_vram_mb"),
                "quantized_modules": fp.get("quantized_modules_detected"),
                "peak_vram_eval_mb": ppl_metrics["peak_vram_eval_mb"],
                "avg_vram_gen_b1_mb": b1.get("avg_vram_gen_mb"),
                "peak_vram_gen_b1_mb": b1.get("peak_vram_gen_mb"),
                "avg_vram_gen_b8_mb": b8.get("avg_vram_gen_mb"),
                "peak_vram_gen_b8_mb": b8.get("peak_vram_gen_mb"),
                "decode_b1_tok_s": b1.get("mean_tokens_per_sec"),
                "decode_b1_std_tok_s": b1.get("std_tokens_per_sec"),
                "decode_b1_median_tok_s": b1.get("median_tokens_per_sec"),
                "decode_b1_ms_per_tok": b1.get("mean_ms_per_token"),
                "decode_b1_actual_tokens": b1.get("actual_new_tokens_per_seq"),
                "decode_b8_tok_s": b8.get("mean_tokens_per_sec"),
                "decode_b8_std_tok_s": b8.get("std_tokens_per_sec"),
                "prefill_tok_s": prefill_metrics["mean_tokens_per_sec"],
                "prefill_std_tok_s": prefill_metrics["std_tokens_per_sec"],
                "repo_id": entry["repo_id"],
                "revision": entry.get("revision"),
            }
            summary_rows.append(row)
            print(
                f"[{name}] val_ppl={row['val_perplexity']:.4f} | param={row['in_memory_param_mb']} MB "
                f"(emb={row['embed_param_mb']}, lin={row['linear_body_mb']}) | loaded_vram={row['loaded_vram_mb']} MB "
                f"| avg_vram_b1={row['avg_vram_gen_b1_mb']} MB | peak_vram_b1={row['peak_vram_gen_b1_mb']} MB "
                f"| decode_b1={row['decode_b1_tok_s']} tok/s"
            )

            del model
            _cleanup_cuda()

    # Compute intra-group delta_ppl AND global delta_vs_base_bf16
    group_baselines: dict[str, float] = {}
    baseline_name = config.get("baseline_name", "base-bf16")
    global_base_ppl = next(
        (r["val_perplexity"] for r in summary_rows if r["name"] == baseline_name),
        summary_rows[0]["val_perplexity"] if summary_rows else 0.0,
    )
    for row in summary_rows:
        g = row["group"]
        if g not in group_baselines:
            group_baselines[g] = row["val_perplexity"]
        row["delta_ppl"] = round(row["val_perplexity"] - group_baselines[g], 4)
        row["delta_vs_base_bf16"] = round(row["val_perplexity"] - global_base_ppl, 4)

    write_benchmark_csv(summary_rows, out_dir / "benchmark_summary.csv")
    groups_present = {r["group"] for r in summary_rows}
    if {"base-student", "distilled-student"}.issubset(groups_present):
        charts_saved = render_week07_combined_charts(summary_rows, out_dir)
    else:
        charts_saved = render_benchmark_charts(summary_rows, out_dir)

    full_report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_name": config.get("benchmark_name", "benchmark"),
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "cuda_version": torch.version.cuda,
        },
        "packages": get_quant_package_versions(),
        "config": config,
        "charts_saved": charts_saved,
        "summary_rows": summary_rows,
        "raw_results": raw_results,
    }
    (out_dir / "benchmark_raw.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return full_report
