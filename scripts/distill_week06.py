"""CLI entrypoint for Week 6: sanity check, Teacher fine-tune (6A), Pilot (6B), and Full Distillation (6C)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from llm_compression_lab import (  # noqa: E402
    Qwen3StudentConfig,
    prepare_dataset_cache,
    run_distillation_pilot,
    run_distillation_training,
    run_local_distill_sanity,
    run_teacher_finetune,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "week06.json")
    parser.add_argument(
        "--mode",
        choices=("sanity", "finetune-teacher", "pilot", "distill"),
        required=True,
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Local SSD directory for uint32 token cache.")
    parser.add_argument("--drive-cache-dir", type=Path, default=None, help="Google Drive mirror for token cache.")
    parser.add_argument("--work-dir", type=Path, default=None, help="Local SSD dir for last.pt / best.pt / best_hf.")
    parser.add_argument("--drive-backup-dir", type=Path, default=None, help="Google Drive dir for atomic backups.")
    parser.add_argument(
        "--teacher-summary-dir",
        type=Path,
        default=None,
        help="Optional fallback dir (e.g. Drive 6A backup) containing teacher_finetune_summary.json.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for lightweight JSON/CSV/PNG logs.")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda or cpu).")
    parser.add_argument("--micro-batch-size", type=int, default=None, help="Override micro_batch_size.")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Override grad_accum_steps.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps.")
    parser.add_argument("--temperature", type=float, default=None, help="Override distillation temperature T (Phase 6C).")
    parser.add_argument("--alpha", type=float, default=None, help="Override soft-label weight alpha (Phase 6C).")
    parser.add_argument(
        "--use-pilot-best",
        action="store_true",
        help="Automatically pick winning (T, alpha) from pilot_tuning.json if --temperature/--alpha not set.",
    )
    parser.add_argument("--teacher-repo-id", type=str, default=None, help="Fine-tuned Teacher HF repo ID.")
    parser.add_argument("--teacher-revision", type=str, default=None, help="Pinned Teacher HF commit revision.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest atomic checkpoint (local or Drive).")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA (Phase 6B/6C).")
    parser.add_argument(
        "--force-rerun-pilot",
        action="store_true",
        help="Ignore existing pilot_tuning.json/csv on Drive/local and re-run all pilot candidates.",
    )
    parser.add_argument("--wandb", action="store_true", help="Enable optional Weights & Biases logging.")
    parser.add_argument("--wandb-project", type=str, default="llm-compression-lab")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument(
        "--hf-repo-id",
        type=str,
        default=None,
        help="Private HF Hub repo ID, or 'auto' to resolve <whoami>/<suffix>.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push best_hf to private HF Hub repo (auto-resolving username via HF_TOKEN if --hf-repo-id omitted).",
    )
    return parser.parse_args()


def _resolve_hf_repo_id(
    explicit_repo_id: str | None,
    push_to_hub: bool,
    suffix: str,
    hf_token: str | None,
) -> str | None:
    if explicit_repo_id and explicit_repo_id.lower() != "auto":
        return explicit_repo_id
    if not push_to_hub and (not explicit_repo_id or explicit_repo_id.lower() != "auto"):
        return None
    if not hf_token:
        raise RuntimeError("HF_TOKEN environment variable is required to auto-resolve or push to Hugging Face Hub.")
    from huggingface_hub import HfApi

    username = HfApi(token=hf_token).whoami()["name"]
    return f"{username}/{suffix}"


def _load_first_existing_json(paths: list[Path | None]) -> dict[str, Any] | None:
    for p in paths:
        if p is not None and p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def _resolve_teacher_source(
    args: argparse.Namespace,
    cfg: dict[str, Any],
    output_dir: Path,
    hf_token: str | None,
) -> tuple[str, str | None, float | None]:
    summary = _load_first_existing_json(
        [
            output_dir / "teacher_finetune_summary.json",
            (args.teacher_summary_dir / "teacher_finetune_summary.json") if args.teacher_summary_dir else None,
            (args.drive_backup_dir / "teacher_finetune_summary.json") if args.drive_backup_dir else None,
        ]
    )
    teacher_repo = args.teacher_repo_id or (summary.get("hf_repo_id") if summary else None)
    teacher_rev = args.teacher_revision or (summary.get("hf_revision") if summary else None)
    teacher_ppl = summary.get("best_val_perplexity") if summary else None

    if not teacher_repo:
        # Fallback: resolve <whoami>/qwen3-0.6b-teacher-tinystories-v1 if HF_TOKEN is available
        suffix = cfg["teacher_finetune"]["hf_repo_suffix"]
        if hf_token:
            from huggingface_hub import HfApi

            username = HfApi(token=hf_token).whoami()["name"]
            teacher_repo = f"{username}/{suffix}"
            print(f"[teacher] Auto-resolved fine-tuned Teacher repo: {teacher_repo}")
        else:
            raise ValueError(
                "Could not determine fine-tuned Teacher repo ID. Pass --teacher-repo-id or ensure "
                "teacher_finetune_summary.json is present in output-dir / teacher-summary-dir."
            )
    return str(teacher_repo), (str(teacher_rev) if teacher_rev else None), (
        float(teacher_ppl) if teacher_ppl is not None else None
    )


def _ensure_data_cache(cfg: dict[str, Any], data_dir: Path, drive_cache_dir: Path | None) -> None:
    if (data_dir / "train.bin").exists() and (data_dir / "val.bin").exists():
        return
    ds_cfg = cfg["dataset"]
    prepare_dataset_cache(
        dataset_id=ds_cfg["dataset_id"],
        tokenizer_id=ds_cfg["tokenizer_id"],
        cache_dir=data_dir,
        seq_len=int(cfg["distill"]["seq_len"]),
        calib_samples=int(ds_cfg.get("calib_samples", 512)),
        seed=int(cfg["distill"]["seed"]),
        text_column=ds_cfg.get("text_column", "text"),
        train_split=ds_cfg.get("train_split", "train"),
        val_split=ds_cfg.get("val_split", "validation"),
        tokenizer_revision=ds_cfg.get("tokenizer_revision"),
        drive_cache_dir=drive_cache_dir,
    )


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))

    model_cfg = Qwen3StudentConfig.from_json(REPO_ROOT / cfg["model_config_path"])
    requested_device = args.device or cfg.get("device", "cuda")
    device = torch.device("cuda" if requested_device == "cuda" and torch.cuda.is_available() else "cpu")

    data_dir = args.data_dir or (REPO_ROOT / cfg["paths"]["data_dir"])
    output_dir = args.output_dir or (REPO_ROOT / cfg["paths"]["output_dir"])
    hf_token = os.environ.get("HF_TOKEN")

    if args.mode == "sanity":
        summary = run_local_distill_sanity(
            sanity_cfg=cfg["sanity"],
            output_dir=output_dir,
            device=device,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    _ensure_data_cache(cfg, data_dir, args.drive_cache_dir)

    if args.mode == "finetune-teacher":
        t_cfg = dict(cfg["teacher_finetune"])
        orig_seqs = int(t_cfg["micro_batch_size"]) * int(t_cfg["grad_accum_steps"])
        if args.micro_batch_size is not None:
            t_cfg["micro_batch_size"] = args.micro_batch_size
        if args.grad_accum_steps is not None:
            t_cfg["grad_accum_steps"] = args.grad_accum_steps
        if args.max_steps is not None:
            t_cfg["max_steps"] = args.max_steps
        new_seqs = int(t_cfg["micro_batch_size"]) * int(t_cfg["grad_accum_steps"])
        if new_seqs != orig_seqs:
            print(f"[WARN] Teacher seqs_per_step changed from {orig_seqs} to {new_seqs}.")

        work_dir = args.work_dir or (REPO_ROOT / cfg["paths"]["teacher_work_dir"])
        hf_repo_id = _resolve_hf_repo_id(args.hf_repo_id, args.push_to_hub, t_cfg["hf_repo_suffix"], hf_token)
        summary = run_teacher_finetune(
            teacher_cfg=t_cfg,
            data_dir=data_dir,
            work_dir=work_dir,
            output_dir=output_dir,
            device=device,
            backup_dir=args.drive_backup_dir,
            resume=args.resume,
            use_wandb=args.wandb,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
            hf_repo_id=hf_repo_id,
            hf_token=hf_token,
            tokenizer_id=cfg["dataset"]["tokenizer_id"],
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    if args.mode == "pilot":
        p_cfg = dict(cfg["pilot"])
        if args.micro_batch_size is not None:
            p_cfg["micro_batch_size"] = args.micro_batch_size
        if args.grad_accum_steps is not None:
            p_cfg["grad_accum_steps"] = args.grad_accum_steps
        if args.max_steps is not None:
            p_cfg["max_steps"] = args.max_steps

        teacher_repo, teacher_rev, _ = _resolve_teacher_source(args, cfg, output_dir, hf_token)
        summary = run_distillation_pilot(
            model_cfg=model_cfg,
            pilot_cfg=p_cfg,
            teacher_repo_id=teacher_repo,
            teacher_revision=teacher_rev,
            data_dir=data_dir,
            output_dir=output_dir,
            device=device,
            backup_dir=args.drive_backup_dir,
            compile_model=args.compile,
            force_rerun=args.force_rerun_pilot,
            use_wandb=args.wandb,
            wandb_project=args.wandb_project,
            hf_token=hf_token,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    # Phase 6C: Full Distillation
    d_cfg = dict(cfg["distill"])
    orig_seqs = int(d_cfg["micro_batch_size"]) * int(d_cfg["grad_accum_steps"])
    if args.micro_batch_size is not None:
        d_cfg["micro_batch_size"] = args.micro_batch_size
    if args.grad_accum_steps is not None:
        d_cfg["grad_accum_steps"] = args.grad_accum_steps
    if args.max_steps is not None:
        d_cfg["max_steps"] = args.max_steps
    new_seqs = int(d_cfg["micro_batch_size"]) * int(d_cfg["grad_accum_steps"])
    if new_seqs != orig_seqs:
        print(
            f"[WARN] Effective seqs_per_step changed from {orig_seqs} to {new_seqs}. "
            "Keep micro_batch_size * grad_accum_steps == 128 for exact A100 <-> L4 --resume alignment."
        )

    if args.use_pilot_best and (args.temperature is None or args.alpha is None):
        pilot_summary = _load_first_existing_json(
            [
                output_dir / "pilot_tuning.json",
                (args.drive_backup_dir / "pilot_tuning.json") if args.drive_backup_dir else None,
            ]
        )
        if pilot_summary and "recommended" in pilot_summary:
            rec = pilot_summary["recommended"]
            if args.temperature is None:
                d_cfg["temperature"] = float(rec["temperature"])
            if args.alpha is None:
                d_cfg["alpha"] = float(rec["alpha"])
            print(
                f"[pilot-best] Selected T={d_cfg['temperature']}, alpha={d_cfg['alpha']} "
                f"(pilot candidate {rec.get('name')}, val_ppl={rec.get('val_perplexity')})"
            )

    if args.temperature is not None:
        d_cfg["temperature"] = args.temperature
    if args.alpha is not None:
        d_cfg["alpha"] = args.alpha

    teacher_repo, teacher_rev, teacher_ppl = _resolve_teacher_source(args, cfg, output_dir, hf_token)
    work_dir = args.work_dir or (REPO_ROOT / cfg["paths"]["distill_work_dir"])
    hf_repo_id = _resolve_hf_repo_id(args.hf_repo_id, args.push_to_hub, d_cfg["hf_repo_suffix"], hf_token)
    baseline_csv = d_cfg.get("baseline_history_csv")
    baseline_csv_path = (REPO_ROOT / baseline_csv) if baseline_csv else None

    summary = run_distillation_training(
        model_cfg=model_cfg,
        distill_cfg=d_cfg,
        teacher_repo_id=teacher_repo,
        teacher_revision=teacher_rev,
        data_dir=data_dir,
        work_dir=work_dir,
        output_dir=output_dir,
        device=device,
        backup_dir=args.drive_backup_dir,
        resume=args.resume,
        compile_model=args.compile,
        use_wandb=args.wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        hf_repo_id=hf_repo_id,
        hf_token=hf_token,
        tokenizer_id=cfg["dataset"]["tokenizer_id"],
        prompts=cfg.get("eval_prompts", []),
        teacher_val_ppl=teacher_ppl,
        baseline_history_csv=baseline_csv_path,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
