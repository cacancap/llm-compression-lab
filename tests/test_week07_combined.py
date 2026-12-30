"""Unit tests for Week 7 (Combined Knowledge Distillation + Post-Training Quantization)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from llm_compression_lab import (
    apply_quant_overview_revisions,
    render_week07_combined_charts,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWeek07Combined(unittest.TestCase):
    def test_week07_configs_match_frozen_revisions(self) -> None:
        quant_cfg = json.loads((REPO_ROOT / "configs" / "week07_quant.json").read_text(encoding="utf-8"))
        self.assertEqual(quant_cfg["overview_filename"], "week07_quant_overview.json")
        self.assertEqual(quant_cfg["base_model"]["repo_id"], "cacancap/mini-qwen3-80m-student-distilled-v1")
        self.assertEqual(quant_cfg["base_model"]["revision"], "b0c78ca9f8a66f2bb166f963ee35f0da8c5a172b")
        self.assertEqual(quant_cfg["calibration"]["source_split"], "train")
        self.assertEqual(quant_cfg["calibration"]["num_samples"], 256)
        self.assertEqual(quant_cfg["methods"]["gptq-w4"]["hf_repo_suffix"], "student-distilled-gptq-w4")
        self.assertEqual(quant_cfg["methods"]["awq-w4"]["hf_repo_suffix"], "student-distilled-awq-w4")

        bench_cfg = json.loads((REPO_ROOT / "configs" / "week07_benchmark.json").read_text(encoding="utf-8"))
        self.assertEqual(bench_cfg["baseline_name"], "base-bf16")
        models = bench_cfg["models"]
        self.assertEqual(len(models), 12)

        by_group: dict[str, list[dict]] = {}
        for m in models:
            by_group.setdefault(m["group"], []).append(m)
        self.assertEqual(len(by_group["base-student"]), 5)
        self.assertEqual(len(by_group["distilled-student"]), 5)
        self.assertEqual(len(by_group["teacher-0.6b-ft"]), 2)

        by_name = {m["name"]: m for m in models}
        self.assertEqual(by_name["base-bf16"]["revision"], "4d54f659cc157e45a4334ca87c5fabba8beb0b37")
        self.assertEqual(by_name["base-gptq-w4"]["revision"], "02ff9dc1bf03b7bdfb71d201c40c37a9d6d5aaeb")
        self.assertEqual(by_name["base-awq-w4"]["revision"], "c082093a14bff8479394a235da1fc2099ffc0f82")
        self.assertEqual(by_name["distilled-bf16"]["revision"], "b0c78ca9f8a66f2bb166f963ee35f0da8c5a172b")
        self.assertEqual(by_name["teacher-ft-bf16"]["revision"], "e6fdcef7085d29a7daaeb31d392cc64f6fae6c4a")
        self.assertEqual(by_name["distilled-gptq-w4"]["quant_method_ref"], "gptq-w4")
        self.assertEqual(by_name["distilled-awq-w4"]["quant_method_ref"], "awq-w4")

    def test_apply_quant_overview_revisions_pins_static_distilled_models(self) -> None:
        bench_cfg = json.loads((REPO_ROOT / "configs" / "week07_benchmark.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            ov_path = Path(tmp) / "week07_quant_overview.json"
            ov_payload = {
                "methods": [
                    {"method": "bnb-nf4", "hf_quant_repo_id": None, "hf_quant_revision": None},
                    {
                        "method": "gptq-w4",
                        "hf_quant_repo_id": "cacancap/mini-qwen3-80m-student-distilled-gptq-w4",
                        "hf_quant_revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    },
                    {
                        "method": "awq-w4",
                        "hf_quant_repo_id": "cacancap/mini-qwen3-80m-student-distilled-awq-w4",
                        "hf_quant_revision": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                    },
                ]
            }
            ov_path.write_text(json.dumps(ov_payload), encoding="utf-8")

            updated = apply_quant_overview_revisions(bench_cfg, ov_path)
            by_name = {m["name"]: m for m in updated["models"]}
            self.assertEqual(by_name["distilled-gptq-w4"]["revision"], "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
            self.assertEqual(by_name["distilled-awq-w4"]["revision"], "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
            # Original base and teacher revisions untouched
            self.assertEqual(by_name["base-gptq-w4"]["revision"], "02ff9dc1bf03b7bdfb71d201c40c37a9d6d5aaeb")
            self.assertEqual(by_name["teacher-ft-bf16"]["revision"], "e6fdcef7085d29a7daaeb31d392cc64f6fae6c4a")

    def test_render_week07_combined_charts_lazy_safe_and_structure(self) -> None:
        mock_rows = [
            {
                "name": "base-bf16", "label": "Base BF16", "group": "base-student", "method_key": "bf16",
                "bits": 16, "val_perplexity": 4.4318, "delta_ppl": 0.0, "delta_vs_base_bf16": 0.0,
                "in_memory_param_mb": 152.55, "avg_vram_gen_b1_mb": 162.52, "decode_b1_tok_s": 73.96,
            },
            {
                "name": "base-bnb-int8", "label": "Base INT8", "group": "base-student", "method_key": "bnb-int8",
                "bits": 8, "val_perplexity": 4.4337, "delta_ppl": 0.0019, "delta_vs_base_bf16": 0.0019,
                "in_memory_param_mb": 131.92, "avg_vram_gen_b1_mb": 142.06, "decode_b1_tok_s": 25.25,
            },
            {
                "name": "base-bnb-nf4", "label": "Base NF4", "group": "base-student", "method_key": "bnb-nf4",
                "bits": 4, "val_perplexity": 4.4941, "delta_ppl": 0.0623, "delta_vs_base_bf16": 0.0623,
                "in_memory_param_mb": 121.61, "avg_vram_gen_b1_mb": 132.80, "decode_b1_tok_s": 51.22,
            },
            {
                "name": "base-gptq-w4", "label": "Base GPTQ W4", "group": "base-student", "method_key": "gptq-w4",
                "bits": 4, "val_perplexity": 4.4832, "delta_ppl": 0.0514, "delta_vs_base_bf16": 0.0514,
                "in_memory_param_mb": 121.93, "avg_vram_gen_b1_mb": 165.35, "decode_b1_tok_s": 48.20,
            },
            {
                "name": "base-awq-w4", "label": "Base AWQ W4", "group": "base-student", "method_key": "awq-w4",
                "bits": 4, "val_perplexity": 4.5024, "delta_ppl": 0.0706, "delta_vs_base_bf16": 0.0706,
                "in_memory_param_mb": 122.02, "avg_vram_gen_b1_mb": 165.52, "decode_b1_tok_s": 48.22,
            },
            {
                "name": "distilled-bf16", "label": "Distilled BF16", "group": "distilled-student", "method_key": "bf16",
                "bits": 16, "val_perplexity": 4.3220, "delta_ppl": 0.0, "delta_vs_base_bf16": -0.1098,
                "in_memory_param_mb": 152.55, "avg_vram_gen_b1_mb": 162.50, "decode_b1_tok_s": 74.10,
            },
            {
                "name": "distilled-bnb-int8", "label": "Distilled INT8", "group": "distilled-student", "method_key": "bnb-int8",
                "bits": 8, "val_perplexity": 4.3245, "delta_ppl": 0.0025, "delta_vs_base_bf16": -0.1073,
                "in_memory_param_mb": 131.92, "avg_vram_gen_b1_mb": 142.05, "decode_b1_tok_s": 25.30,
            },
            {
                "name": "distilled-bnb-nf4", "label": "Distilled NF4", "group": "distilled-student", "method_key": "bnb-nf4",
                "bits": 4, "val_perplexity": 4.3850, "delta_ppl": 0.0630, "delta_vs_base_bf16": -0.0468,
                "in_memory_param_mb": 121.61, "avg_vram_gen_b1_mb": 132.82, "decode_b1_tok_s": 51.18,
            },
            {
                "name": "distilled-gptq-w4", "label": "Distilled GPTQ W4", "group": "distilled-student", "method_key": "gptq-w4",
                "bits": 4, "val_perplexity": 4.3740, "delta_ppl": 0.0520, "delta_vs_base_bf16": -0.0578,
                "in_memory_param_mb": 121.93, "avg_vram_gen_b1_mb": 165.30, "decode_b1_tok_s": 48.35,
            },
            {
                "name": "distilled-awq-w4", "label": "Distilled AWQ W4", "group": "distilled-student", "method_key": "awq-w4",
                "bits": 4, "val_perplexity": 4.3910, "delta_ppl": 0.0690, "delta_vs_base_bf16": -0.0408,
                "in_memory_param_mb": 122.02, "avg_vram_gen_b1_mb": 165.48, "decode_b1_tok_s": 48.10,
            },
            {
                "name": "teacher-ft-bf16", "label": "Teacher FT (BF16)", "group": "teacher-0.6b-ft", "method_key": "bf16",
                "bits": 16, "val_perplexity": 3.8942, "delta_ppl": 0.0, "delta_vs_base_bf16": -0.5376,
                "in_memory_param_mb": 1136.88, "avg_vram_gen_b1_mb": 1157.29, "decode_b1_tok_s": 26.75,
            },
            {
                "name": "teacher-ft-nf4", "label": "Teacher FT (NF4)", "group": "teacher-0.6b-ft", "method_key": "bnb-nf4",
                "bits": 4, "val_perplexity": 4.0500, "delta_ppl": 0.1558, "delta_vs_base_bf16": -0.3818,
                "in_memory_param_mb": 506.88, "avg_vram_gen_b1_mb": 532.50, "decode_b1_tok_s": 18.63,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            saved = render_week07_combined_charts(mock_rows, out_dir)
            self.assertEqual(
                set(saved.keys()),
                {
                    "chart_week07_ppl_matrix",
                    "chart_week07_pareto",
                    "chart_week07_speed_and_teacher",
                },
            )
            if saved["chart_week07_ppl_matrix"]:
                for fname in (
                    "chart_week07_ppl_matrix.png",
                    "chart_week07_pareto.png",
                    "chart_week07_speed_and_teacher.png",
                ):
                    self.assertTrue((out_dir / fname).exists())


if __name__ == "__main__":
    unittest.main()
