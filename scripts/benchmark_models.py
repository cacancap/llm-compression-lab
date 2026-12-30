"""Reusable CLI benchmark runner for Week 5 (PTQ) and Week 7 (Distillation + PTQ)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from llm_compression_lab import (  # noqa: E402
    apply_quant_overview_revisions,
    atomic_copy_file,
    run_benchmark_suite,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "week05.json")
    parser.add_argument("--data-dir", type=Path, default=None, help="Local SSD dir containing val.bin.")
    parser.add_argument("--drive-cache-dir", type=Path, default=None, help="Google Drive mirror containing val.bin.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output dir for JSON/CSV/PNG results.")
    parser.add_argument(
        "--quant-overview",
        type=Path,
        default=None,
        help="Optional PTQ overview JSON (e.g. outputs/week07/quant/week07_quant_overview.json) to pin static quant revisions.",
    )
    return parser.parse_args()


def _ensure_val_bin(data_dir: Path, drive_cache_dir: Path | None) -> Path:
    val_bin = data_dir / "val.bin"
    if val_bin.exists():
        return val_bin
    if drive_cache_dir is not None:
        drive_val = drive_cache_dir / "val.bin"
        if drive_val.exists():
            print(f"[cache] Copying val.bin from Drive ({drive_val}) -> {val_bin} ...")
            atomic_copy_file(drive_val, val_bin)
            return val_bin
    raise FileNotFoundError(
        f"val.bin not found in {data_dir} (or drive mirror {drive_cache_dir}). "
        "Make sure TinyStories uint32 cache is available."
    )


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.quant_overview is not None:
        cfg = apply_quant_overview_revisions(cfg, args.quant_overview)

    data_dir = args.data_dir or (REPO_ROOT / cfg["paths"]["data_dir"])
    output_dir = args.output_dir or (REPO_ROOT / cfg["paths"]["output_dir"])
    val_bin = _ensure_val_bin(data_dir, args.drive_cache_dir)

    hf_token = os.environ.get("HF_TOKEN")
    report = run_benchmark_suite(
        config=cfg,
        val_bin_path=val_bin,
        output_dir=output_dir,
        hf_token=hf_token,
    )
    print(f"\nBenchmark complete! Outputs written to: {output_dir}")
    print(json.dumps(report["summary_rows"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
