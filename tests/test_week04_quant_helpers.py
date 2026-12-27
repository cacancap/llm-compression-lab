"""Local unit tests (CPU-safe, 0 CU) for Week 4 quantization helpers and configuration."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from llm_compression_lab import (
    MiniQwen3ForCausalLM,
    Qwen3StudentConfig,
    create_calibration_indices,
    load_calibration_samples,
    summarize_model_footprint,
    write_token_bin,
)


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWeek04QuantHelpers(unittest.TestCase):
    def test_week04_config_matches_frozen_week03_baseline(self) -> None:
        w3_summary = json.loads((REPO_ROOT / "outputs" / "week03" / "run_summary.json").read_text(encoding="utf-8"))
        w4_cfg = json.loads((REPO_ROOT / "configs" / "week04.json").read_text(encoding="utf-8"))

        self.assertEqual(w4_cfg["base_model"]["repo_id"], w3_summary["hf_repo_id"])
        self.assertEqual(w4_cfg["base_model"]["revision"], w3_summary["hf_revision"])
        self.assertEqual(set(w4_cfg["methods"].keys()), {"bnb-int8", "bnb-nf4", "gptq-w4", "awq-w4"})
        self.assertEqual(w4_cfg["calibration"]["source_split"], "train")
        self.assertIn("lm_head", w4_cfg["methods"]["gptq-w4"]["ignore"])
        self.assertIn("lm_head", w4_cfg["methods"]["awq-w4"]["ignore"])

    def test_load_calibration_samples_strict_train_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            # High Qwen3 token IDs (> 65535) to verify uint32 preservation
            tokens = np.array([151_935 - (i % 1000) for i in range(400)], dtype=np.uint32)
            write_token_bin([tokens], data_dir / "train.bin")
            create_calibration_indices(
                data_dir / "train.bin",
                seq_len=16,
                num_samples=10,
                seed=42,
                out_path=data_dir / "calib_indices.json",
            )

            calib = load_calibration_samples(data_dir, num_samples=6, seq_len=16)
            self.assertEqual(calib["source_split"], "train")
            self.assertEqual(calib["num_samples"], 6)
            self.assertEqual(len(calib["input_ids"]), 6)
            self.assertEqual(len(calib["input_ids"][0]), 16)
            self.assertEqual(len(calib["attention_mask"][0]), 16)
            self.assertTrue(all(tid > 65535 for tid in calib["input_ids"][0]))

            # Guard against accidental validation/test split leakage
            tampered = json.loads((data_dir / "calib_indices.json").read_text(encoding="utf-8"))
            tampered["source_split"] = "validation"
            (data_dir / "calib_indices.json").write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_calibration_samples(data_dir, num_samples=6, seq_len=16)

    def test_summarize_model_footprint_counts_linear_layers(self) -> None:
        cfg = Qwen3StudentConfig.from_json(REPO_ROOT / "configs" / "week02.json")
        model = MiniQwen3ForCausalLM(cfg)
        fp = summarize_model_footprint(model)

        # 10 layers * 7 linear projections (q, k, v, o, gate, up, down) = 70 transformer Linear layers + 1 lm_head
        self.assertEqual(fp["transformer_linear_layers"], 70)
        self.assertEqual(fp["linear_layers_total"], 71)
        self.assertEqual(fp["embed_params"], 58_343_424)
        self.assertEqual(fp["quantized_modules_detected"], 0)
        self.assertGreater(fp["in_memory_param_mb"], 250.0)


if __name__ == "__main__":
    unittest.main()
