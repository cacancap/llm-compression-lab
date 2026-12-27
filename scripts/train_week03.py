"""CLI entrypoint for Week 3: data cache prep, local overfit check, teacher eval, and full train."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from llm_compression_lab import (  # noqa: E402
    Qwen3StudentConfig,
    evaluate_hf_teacher_perplexity,
    prepare_dataset_cache,
    run_overfit_check,
    run_training,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "week03.json")
    parser.add_argument(
        "--mode",
        choices=("prepare-data", "overfit", "eval-teacher", "train"),
        required=True,
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Local SSD directory for uint32 token cache.")
    parser.add_argument("--drive-cache-dir", type=Path, default=None, help="Google Drive mirror for token cache.")
    parser.add_argument("--work-dir", type=Path, default=None, help="Local SSD dir for last.pt / best.pt / best_hf.")
    parser.add_argument("--drive-backup-dir", type=Path, default=None, help="Google Drive dir for atomic backups.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for lightweight JSON/CSV/PNG logs.")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda or cpu).")
    parser.add_argument("--micro-batch-size", type=int, default=None, help="Override micro_batch_size (A100=16, L4=8).")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Override grad_accum_steps (A100=8, L4=16).")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps.")
    parser.add_argument("--resume", action="store_true", help="Resume training from latest last.pt (local or Drive).")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA (keeps raw_model clean).")
    parser.add_argument("--wandb", action="store_true", help="Enable optional Weights & Biases logging.")
    parser.add_argument("--wandb-project", type=str, default="llm-compression-lab")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--hf-repo-id", type=str, default=None, help="Private Hugging Face Hub repo to upload best_hf.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))

    model_cfg_path = REPO_ROOT / cfg["model_config_path"]
    model_cfg = Qwen3StudentConfig.from_json(model_cfg_path)

    requested_device = args.device or cfg.get("device", "cuda")
    device = torch.device("cuda" if requested_device == "cuda" and torch.cuda.is_available() else "cpu")

    data_dir = args.data_dir or (REPO_ROOT / cfg["paths"]["data_dir"])
    work_dir = args.work_dir or (REPO_ROOT / cfg["paths"]["work_dir"])
    output_dir = args.output_dir or (REPO_ROOT / cfg["paths"]["output_dir"])

    if args.mode == "overfit":
        summary = run_overfit_check(
            model_cfg=model_cfg,
            overfit_cfg=cfg["overfit"],
            output_dir=output_dir,
            device=device,
            seed=int(cfg["training"]["seed"]),
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    ds_cfg = cfg["dataset"]
    if args.mode == "prepare-data":
        meta = prepare_dataset_cache(
            dataset_id=ds_cfg["dataset_id"],
            tokenizer_id=ds_cfg["tokenizer_id"],
            cache_dir=data_dir,
            seq_len=int(cfg["training"]["seq_len"]),
            calib_samples=int(ds_cfg.get("calib_samples", 512)),
            seed=int(cfg["training"]["seed"]),
            text_column=ds_cfg.get("text_column", "text"),
            train_split=ds_cfg.get("train_split", "train"),
            val_split=ds_cfg.get("val_split", "validation"),
            tokenizer_revision=ds_cfg.get("tokenizer_revision"),
            drive_cache_dir=args.drive_cache_dir,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "dataset_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    if args.mode == "eval-teacher":
        val_bin = data_dir / "val.bin"
        if not val_bin.exists():
            prepare_dataset_cache(
                dataset_id=ds_cfg["dataset_id"],
                tokenizer_id=ds_cfg["tokenizer_id"],
                cache_dir=data_dir,
                seq_len=int(cfg["training"]["seq_len"]),
                calib_samples=int(ds_cfg.get("calib_samples", 512)),
                seed=int(cfg["training"]["seed"]),
                drive_cache_dir=args.drive_cache_dir,
            )
        teacher_cfg = cfg["teacher_eval"]
        result = evaluate_hf_teacher_perplexity(
            model_id=teacher_cfg["model_id"],
            val_bin_path=val_bin,
            seq_len=int(cfg["training"]["seq_len"]),
            output_path=output_dir / "teacher_baseline.json",
            batch_size=int(teacher_cfg.get("batch_size", 8)),
            max_batches=int(teacher_cfg.get("max_batches", 50)),
            device=device,
            revision=teacher_cfg.get("revision"),
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    # Full training mode
    if not (data_dir / "train.bin").exists() or not (data_dir / "val.bin").exists():
        meta = prepare_dataset_cache(
            dataset_id=ds_cfg["dataset_id"],
            tokenizer_id=ds_cfg["tokenizer_id"],
            cache_dir=data_dir,
            seq_len=int(cfg["training"]["seq_len"]),
            calib_samples=int(ds_cfg.get("calib_samples", 512)),
            seed=int(cfg["training"]["seed"]),
            drive_cache_dir=args.drive_cache_dir,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "dataset_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    train_cfg = dict(cfg["training"])
    orig_seqs_per_step = int(train_cfg["micro_batch_size"]) * int(train_cfg["grad_accum_steps"])
    if args.micro_batch_size is not None:
        train_cfg["micro_batch_size"] = args.micro_batch_size
    if args.grad_accum_steps is not None:
        train_cfg["grad_accum_steps"] = args.grad_accum_steps
    if args.max_steps is not None:
        train_cfg["max_steps"] = args.max_steps

    new_seqs_per_step = int(train_cfg["micro_batch_size"]) * int(train_cfg["grad_accum_steps"])
    if new_seqs_per_step != orig_seqs_per_step:
        print(
            f"[WARN] Effective seqs_per_step changed from {orig_seqs_per_step} to {new_seqs_per_step}. "
            "To keep --resume sample alignment exact across A100/L4, keep micro_batch_size * grad_accum_steps constant."
        )

    hf_token = os.environ.get("HF_TOKEN")
    summary = run_training(
        model_cfg=model_cfg,
        train_cfg=train_cfg,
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
        hf_repo_id=args.hf_repo_id,
        hf_token=hf_token,
        tokenizer_id=ds_cfg["tokenizer_id"],
        prompts=cfg.get("eval_prompts", []),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
