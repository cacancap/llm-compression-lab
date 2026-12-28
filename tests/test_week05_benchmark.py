"""Local unit tests (CPU-safe, 0 CU) for Week 5 benchmark utilities and configuration."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from llm_compression_lab import (
    MemmapTokenDataset,
    MiniQwen3ForCausalLM,
    Qwen3StudentConfig,
    measure_perplexity,
    measure_prefill_speed,
    render_benchmark_charts,
    summarize_timing_runs,
    write_benchmark_csv,
    write_token_bin,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWeek05Benchmark(unittest.TestCase):
    def test_week05_config_matches_frozen_week03_and_week04_revisions(self) -> None:
        w3 = json.loads((REPO_ROOT / "outputs" / "week03" / "run_summary.json").read_text(encoding="utf-8"))
        w4 = json.loads((REPO_ROOT / "outputs" / "week04" / "week04_overview.json").read_text(encoding="utf-8"))
        w5 = json.loads((REPO_ROOT / "configs" / "week05.json").read_text(encoding="utf-8"))

        w4_by_name = {m["method"]: m for m in w4["methods"]}
        models_by_name = {m["name"]: m for m in w5["models"]}

        self.assertEqual(
            set(models_by_name.keys()),
            {
                "base-bf16",
                "bnb-int8",
                "bnb-nf4",
                "gptq-w4",
                "awq-w4",
                "teacher-0.6b-bf16",
                "teacher-0.6b-nf4",
            },
        )
        self.assertEqual(models_by_name["teacher-0.6b-bf16"]["repo_id"], "Qwen/Qwen3-0.6B-Base")
        self.assertEqual(models_by_name["teacher-0.6b-nf4"]["load_mode"], "bnb_nf4")
        for base_user in ("base-bf16", "bnb-int8", "bnb-nf4"):
            self.assertEqual(models_by_name[base_user]["repo_id"], w3["hf_repo_id"])
            self.assertEqual(models_by_name[base_user]["revision"], w3["hf_revision"])
        for static_q in ("gptq-w4", "awq-w4"):
            self.assertEqual(models_by_name[static_q]["repo_id"], w4_by_name[static_q]["hf_quant_repo_id"])
            self.assertEqual(models_by_name[static_q]["revision"], w4_by_name[static_q]["hf_quant_revision"])

    def test_summarize_timing_runs_statistics(self) -> None:
        stats = summarize_timing_runs([0.5, 1.0, 1.0], tokens_per_run=100)
        self.assertEqual(stats["tokens_per_run"], 100)
        self.assertEqual(stats["num_runs"], 3)
        # tok/s values are [200, 100, 100] -> mean=133.33, median=100.0
        self.assertAlmostEqual(stats["mean_tokens_per_sec"], 133.33, places=2)
        self.assertAlmostEqual(stats["median_tokens_per_sec"], 100.0, places=2)
        # ms/tok values are [5.0, 10.0, 10.0] -> mean=8.3333
        self.assertAlmostEqual(stats["mean_ms_per_token"], 8.3333, places=3)

    def test_measure_perplexity_and_prefill_on_tiny_model(self) -> None:
        cfg = Qwen3StudentConfig(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=128,
            max_position_embeddings=64,
            tie_word_embeddings=True,
        )
        torch.manual_seed(42)
        model = MiniQwen3ForCausalLM(cfg).eval()

        with tempfile.TemporaryDirectory() as tmp:
            val_bin = Path(tmp) / "val.bin"
            tokens = np.arange(0, 260, dtype=np.uint32) % 256
            write_token_bin([tokens], val_bin)

            with MemmapTokenDataset(val_bin, seq_len=16) as val_ds:
                ppl_res = measure_perplexity(model, val_ds, batch_size=4, max_batches=2, device=torch.device("cpu"))
                self.assertEqual(ppl_res["val_tokens_evaluated"], 8 * 16)
                self.assertGreater(ppl_res["val_loss"], 0.0)
                self.assertGreater(ppl_res["val_perplexity"], 1.0)

                pf_res = measure_prefill_speed(
                    model, val_ds, batch_size=2, warmup_runs=1, timed_runs=2, device=torch.device("cpu")
                )
                self.assertEqual(pf_res["tokens_per_run"], 32)
                self.assertGreater(pf_res["mean_tokens_per_sec"], 0.0)

    def test_write_benchmark_csv_and_lazy_chart_render(self) -> None:
        rows = [
            {
                "name": "base-bf16",
                "label": "Base (BF16)",
                "group": "student-80m",
                "bits": 16,
                "val_perplexity": 4.43,
                "delta_ppl": 0.0,
                "disk_safetensors_mb": 305.1,
                "in_memory_param_mb": 152.55,
                "embed_param_mb": 111.28,
                "linear_body_mb": 41.27,
                "loaded_vram_mb": 153.0,
                "avg_vram_gen_b1_mb": 158.0,
                "peak_vram_gen_b1_mb": 163.0,
                "decode_b1_tok_s": 72.0,
                "decode_b1_std_tok_s": 1.0,
                "decode_b8_tok_s": 558.0,
                "decode_b8_std_tok_s": 5.0,
                "prefill_tok_s": 176000.0,
                "prefill_std_tok_s": 4000.0,
            },
            {
                "name": "bnb-nf4",
                "label": "BnB NF4 (4-bit)",
                "group": "student-80m",
                "bits": 4,
                "val_perplexity": 4.49,
                "delta_ppl": 0.06,
                "disk_safetensors_mb": None,
                "in_memory_param_mb": 121.61,
                "embed_param_mb": 111.28,
                "linear_body_mb": 10.33,
                "loaded_vram_mb": 122.0,
                "avg_vram_gen_b1_mb": 128.0,
                "peak_vram_gen_b1_mb": 133.0,
                "decode_b1_tok_s": 51.0,
                "decode_b1_std_tok_s": 0.9,
                "decode_b8_tok_s": 403.0,
                "decode_b8_std_tok_s": 3.7,
                "prefill_tok_s": 117000.0,
                "prefill_std_tok_s": 700.0,
            },
            {
                "name": "teacher-0.6b-bf16",
                "label": "Qwen3-0.6B (BF16)",
                "group": "teacher-0.6b",
                "bits": 16,
                "val_perplexity": 6.53,
                "delta_ppl": 0.0,
                "disk_safetensors_mb": 1137.0,
                "in_memory_param_mb": 1137.0,
                "embed_param_mb": 297.0,
                "linear_body_mb": 840.0,
                "loaded_vram_mb": 1140.0,
                "avg_vram_gen_b1_mb": 1160.0,
                "peak_vram_gen_b1_mb": 1190.0,
                "decode_b1_tok_s": 40.0,
                "decode_b1_std_tok_s": 0.5,
                "decode_b8_tok_s": 280.0,
                "decode_b8_std_tok_s": 3.0,
                "prefill_tok_s": 40000.0,
                "prefill_std_tok_s": 500.0,
            },
            {
                "name": "teacher-0.6b-nf4",
                "label": "Qwen3-0.6B (NF4)",
                "group": "teacher-0.6b",
                "bits": 4,
                "val_perplexity": 6.80,
                "delta_ppl": 0.27,
                "disk_safetensors_mb": None,
                "in_memory_param_mb": 510.0,
                "embed_param_mb": 297.0,
                "linear_body_mb": 213.0,
                "loaded_vram_mb": 515.0,
                "avg_vram_gen_b1_mb": 530.0,
                "peak_vram_gen_b1_mb": 555.0,
                "decode_b1_tok_s": 30.0,
                "decode_b1_std_tok_s": 0.5,
                "decode_b8_tok_s": 210.0,
                "decode_b8_std_tok_s": 3.0,
                "prefill_tok_s": 30000.0,
                "prefill_std_tok_s": 400.0,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            csv_path = out_dir / "benchmark_summary.csv"
            write_benchmark_csv(rows, csv_path)
            self.assertTrue(csv_path.exists())
            with csv_path.open("r", encoding="utf-8") as f:
                loaded = list(csv.DictReader(f))
            self.assertEqual(len(loaded), 4)
            self.assertEqual(loaded[1]["name"], "bnb-nf4")

            # Must never raise even if matplotlib is absent on local Conda
            saved = render_benchmark_charts(rows, out_dir)
            self.assertEqual(
                set(saved.keys()),
                {"chart_perplexity", "chart_speed", "chart_memory_vs_ppl", "chart_scale_effect"},
            )


if __name__ == "__main__":
    unittest.main()
