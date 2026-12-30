"""CLI entrypoint for Week 4 Post-Training Quantization (`bnb-int8`, `bnb-nf4`, `gptq-w4`, `awq-w4`)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from llm_compression_lab import (  # noqa: E402
    load_calibration_samples,
    quantize_bnb,
    quantize_with_llmcompressor,
    sync_cache_from_drive,
)


ALL_METHODS = ("bnb-int8", "bnb-nf4", "gptq-w4", "awq-w4")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "week04.json")
    parser.add_argument(
        "--method",
        choices=(*ALL_METHODS, "all"),
        required=True,
        help="Quantization method to run (or 'all').",
    )
    parser.add_argument("--data-dir", type=Path, default=None, help="Local SSD dir containing train.bin + calib_indices.json.")
    parser.add_argument("--drive-cache-dir", type=Path, default=None, help="Optional Google Drive mirror for token cache.")
    parser.add_argument("--work-dir", type=Path, default=None, help="Local SSD dir for saved quantized checkpoints.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for lightweight JSON summaries/samples.")
    parser.add_argument("--num-calib-samples", type=int, default=None, help="Override calibration sample count.")
    parser.add_argument("--push-hf", action="store_true", help="Push static quantized checkpoints (gptq-w4, awq-w4) to HF Hub Private.")
    parser.add_argument(
        "--hf-repo-prefix",
        type=str,
        default=None,
        help="Optional HF repo prefix (e.g., 'cacancap/mini-qwen3-80m'); auto-resolved via whoami() if omitted.",
    )
    return parser.parse_args()


def _resolve_hf_prefix(explicit_prefix: str | None, hf_token: str | None) -> str:
    if explicit_prefix:
        return explicit_prefix.rstrip("-")
    if not hf_token:
        raise RuntimeError("--push-hf requires HF_TOKEN in environment (or set --hf-repo-prefix with token).")
    from huggingface_hub import HfApi

    username = HfApi(token=hf_token).whoami()["name"]
    return f"{username}/mini-qwen3-80m"


def _write_overview(output_dir: Path, overview_filename: str = "week04_overview.json") -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for method in ALL_METHODS:
        p = output_dir / f"{method}_summary.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        fp = data.get("footprint", {})
        rows.append(
            {
                "method": data["method"],
                "algorithm": data.get("algorithm"),
                "backend": data.get("backend"),
                "bits": data.get("bits"),
                "calib_samples": (data.get("calibration") or {}).get("num_samples", 0),
                "safetensors_mb": fp.get("safetensors_mb"),
                "in_memory_param_mb": fp.get("in_memory_param_mb"),
                "peak_vram_mb": data.get("peak_vram_mb"),
                "quantized_modules_detected": fp.get("quantized_modules_detected"),
                "logits_finite": (data.get("sanity_check") or {}).get("logits_finite"),
                "elapsed_seconds": data.get("elapsed_seconds"),
                "hf_quant_repo_id": data.get("hf_quant_repo_id"),
                "hf_quant_revision": data.get("hf_quant_revision"),
            }
        )
    overview = {"methods": rows}
    (output_dir / overview_filename).write_text(
        json.dumps(overview, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return overview


def main() -> None:
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))

    base_repo = cfg["base_model"]["repo_id"]
    base_rev = cfg["base_model"]["revision"]
    data_dir = args.data_dir or (REPO_ROOT / cfg["paths"]["data_dir"])
    work_dir = args.work_dir or (REPO_ROOT / cfg["paths"]["work_dir"])
    output_dir = args.output_dir or (REPO_ROOT / cfg["paths"]["output_dir"])
    prompts = cfg["eval_prompts"]
    gen_cfg = cfg["generation"]
    hf_token = os.environ.get("HF_TOKEN")

    methods_to_run = (
        tuple(m for m in ALL_METHODS if cfg["methods"].get(m, {}).get("enabled", True))
        if args.method == "all"
        else (args.method,)
    )
    needs_calib = any(cfg["methods"][m].get("needs_calibration", False) for m in methods_to_run)

    calib_data: dict[str, Any] | None = None
    if needs_calib:
        sync_cache_from_drive(data_dir, args.drive_cache_dir)
        calib_cfg = cfg["calibration"]
        num_samples = args.num_calib_samples or int(calib_cfg["num_samples"])
        calib_data = load_calibration_samples(
            data_dir=data_dir,
            num_samples=num_samples,
            seq_len=int(calib_cfg["seq_len"]),
        )
        print(
            f"[calib] Loaded {calib_data['num_samples']} samples (seq_len={calib_data['seq_len']}) "
            f"strictly from {calib_data['source_split']} split."
        )

    hf_prefix: str | None = None
    if args.push_hf and any(m in ("gptq-w4", "awq-w4") for m in methods_to_run):
        hf_prefix = _resolve_hf_prefix(args.hf_repo_prefix, hf_token)

    for method in methods_to_run:
        m_cfg = cfg["methods"][method]
        print(f"\n=== Running Week 4 PTQ: {method} ({m_cfg['algorithm']}) ===")
        if method in ("bnb-int8", "bnb-nf4"):
            summary = quantize_bnb(
                base_repo=base_repo,
                base_revision=base_rev,
                method_name=method,
                method_cfg=m_cfg,
                prompts=prompts,
                gen_cfg=gen_cfg,
                output_dir=output_dir,
                hf_token=hf_token,
            )
        else:
            assert calib_data is not None
            hf_repo_id = f"{hf_prefix}-{m_cfg['hf_repo_suffix']}" if hf_prefix else None
            summary = quantize_with_llmcompressor(
                base_repo=base_repo,
                base_revision=base_rev,
                method_name=method,
                method_cfg=m_cfg,
                calib_data=calib_data,
                save_dir=work_dir / method,
                prompts=prompts,
                gen_cfg=gen_cfg,
                output_dir=output_dir,
                hf_token=hf_token,
                hf_quant_repo_id=hf_repo_id,
            )
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    overview_filename = str(cfg.get("overview_filename", "week04_overview.json"))
    overview = _write_overview(output_dir, overview_filename=overview_filename)
    print(f"\n=== PTQ OVERVIEW ({overview_filename}) ===")
    print(json.dumps(overview, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
