"""Automated unit tests for Week 3 data, checkpointing, SDPA, optimizer, and resume pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import torch

from llm_compression_lab import (
    DeterministicChunkBatcher,
    MemmapTokenDataset,
    MiniQwen3ForCausalLM,
    Qwen3StudentConfig,
    build_adamw_optimizer,
    compute_layer_grad_norms,
    create_calibration_indices,
    load_best_checkpoint,
    load_latest_checkpoint,
    run_training,
    save_atomic_checkpoint,
    write_token_bin,
)


def make_tiny_config() -> Qwen3StudentConfig:
    return Qwen3StudentConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        attention_bias=False,
        tie_word_embeddings=True,
    )


class TestWeek03Pipeline(unittest.TestCase):
    def test_sdpa_matches_eager_attention(self) -> None:
        cfg = make_tiny_config()
        torch.manual_seed(7)
        model = MiniQwen3ForCausalLM(cfg).eval()
        input_ids = torch.randint(0, cfg.vocab_size, (2, 16))

        with torch.inference_mode():
            for layer in model.model.layers:
                layer.self_attn.use_sdpa = True
            sdpa_logits, _ = model(input_ids)

            for layer in model.model.layers:
                layer.self_attn.use_sdpa = False
            eager_logits, _ = model(input_ids)

        max_diff = (sdpa_logits - eager_logits).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"SDPA vs eager mismatch: {max_diff}")

        attn_weights = model.collect_attention_weights(input_ids)
        self.assertEqual(len(attn_weights), cfg.num_hidden_layers)
        for w in attn_weights:
            self.assertEqual(tuple(w.shape), (2, cfg.num_attention_heads, 16, 16))
            upper_sum = torch.triu(w[0, 0], diagonal=1).abs().sum().item()
            self.assertEqual(upper_sum, 0.0)

    def test_uint32_memmap_and_token_shift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "train.bin"
            # Include Qwen3 high token IDs > 65535 to ensure uint32 does not overflow
            raw = np.array([151_935, 100_001, 70_000, 42, 151_900, 12, 99_999, 7, 151_934], dtype=np.uint32)
            total = write_token_bin([raw], bin_path)
            self.assertEqual(total, len(raw))

            with MemmapTokenDataset(bin_path, seq_len=4) as ds:
                self.assertEqual(len(ds), 2)
                x0, y0 = ds[0]
                self.assertEqual(x0.tolist(), [151_935, 100_001, 70_000, 42])
                self.assertEqual(y0.tolist(), [100_001, 70_000, 42, 151_900])
                self.assertEqual(x0[1:].tolist(), y0[:-1].tolist())

    def test_deterministic_batcher_resume_and_gpu_swap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "train.bin"
            tokens = np.arange(0, 500, dtype=np.uint32)
            write_token_bin([tokens], bin_path)
            with MemmapTokenDataset(bin_path, seq_len=8) as ds:
                # A100 layout: micro_batch=8, grad_accum=2 -> seqs_per_step=16
                batcher_a100 = DeterministicChunkBatcher(ds, seqs_per_step=16, seed=42)
                a100_step3 = (
                    batcher_a100.get_chunk_indices(step=3, micro_idx=0, micro_batch_size=8)
                    + batcher_a100.get_chunk_indices(step=3, micro_idx=1, micro_batch_size=8)
                )

                # L4 layout after resume (fresh instance): micro_batch=4, grad_accum=4 -> seqs_per_step=16
                batcher_l4 = DeterministicChunkBatcher(ds, seqs_per_step=16, seed=42)
                l4_step3 = []
                for m in range(4):
                    l4_step3.extend(batcher_l4.get_chunk_indices(step=3, micro_idx=m, micro_batch_size=4))

                self.assertEqual(a100_step3, l4_step3)

    def test_calibration_indices_deterministic_and_in_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "train.bin"
            write_token_bin([np.arange(0, 2000, dtype=np.uint32)], bin_path)
            out_json = Path(tmp) / "calib_indices.json"
            c1 = create_calibration_indices(bin_path, seq_len=16, num_samples=32, seed=42, out_path=out_json)
            c2 = create_calibration_indices(bin_path, seq_len=16, num_samples=32, seed=42)
            self.assertTrue(out_json.exists())
            self.assertEqual(c1["chunk_indices"], c2["chunk_indices"])
            self.assertEqual(len(set(c1["chunk_indices"])), 32)
            self.assertEqual(c1["source_split"], "train")

    def test_adamw_weight_decay_excludes_embed_and_norms(self) -> None:
        cfg = make_tiny_config()
        model = MiniQwen3ForCausalLM(cfg)
        opt = build_adamw_optimizer(model, lr=1e-3, weight_decay=0.1)
        self.assertEqual(len(opt.param_groups), 2)

        decay_ids = {id(p) for p in opt.param_groups[0]["params"]}
        no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.1)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)

        # embed_tokens (tied with lm_head) and all RMSNorms must have weight_decay=0.0
        self.assertIn(id(model.model.embed_tokens.weight), no_decay_ids)
        self.assertNotIn(id(model.model.embed_tokens.weight), decay_ids)
        self.assertIn(id(model.model.norm.weight), no_decay_ids)
        self.assertIn(id(model.model.layers[0].self_attn.q_norm.weight), no_decay_ids)
        # Linear projection weights in layers must be decayed
        self.assertIn(id(model.model.layers[0].self_attn.q_proj.weight), decay_ids)
        self.assertIn(id(model.model.layers[0].mlp.gate_proj.weight), decay_ids)

    def test_atomic_checkpoint_last_and_best_resume_from_backup(self) -> None:
        cfg = make_tiny_config()
        model = MiniQwen3ForCausalLM(cfg)
        opt = build_adamw_optimizer(model, lr=1e-3, weight_decay=0.1)

        with tempfile.TemporaryDirectory() as tmp:
            local_dir = Path(tmp) / "local_work"
            drive_dir = Path(tmp) / "drive_backup"

            save_atomic_checkpoint(
                {
                    "step": 499,
                    "best_val_loss": 3.21,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                },
                local_dir / "last.pt",
                drive_dir / "last.pt",
            )
            save_atomic_checkpoint(
                {
                    "step": 400,
                    "best_val_loss": 3.10,
                    "model_state_dict": model.state_dict(),
                },
                local_dir / "best.pt",
                drive_dir / "best.pt",
            )

            # Simulate fresh Colab runtime wiping /content/work
            shutil.rmtree(local_dir)
            last_ckpt, last_src = load_latest_checkpoint(local_dir / "last.pt", drive_dir / "last.pt")
            best_ckpt, best_src = load_best_checkpoint(local_dir / "best.pt", drive_dir / "best.pt")

            self.assertIsNotNone(last_ckpt)
            self.assertIsNotNone(best_ckpt)
            assert last_ckpt is not None and best_ckpt is not None
            self.assertEqual(last_src, drive_dir / "last.pt")
            self.assertEqual(best_src, drive_dir / "best.pt")
            self.assertEqual(last_ckpt["step"], 499)
            self.assertAlmostEqual(best_ckpt["best_val_loss"], 3.10)
            self.assertFalse(any(k.startswith("_orig_mod.") for k in last_ckpt["model_state_dict"]))

    def test_mini_training_end_to_end_and_resume(self) -> None:
        cfg = make_tiny_config()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            work_dir = root / "work"
            backup_dir = root / "drive_backup"
            out_dir = root / "outputs"

            # Repeating patterned sequence so tiny model easily lowers loss in 12 steps
            pattern = np.tile(np.arange(1, 33, dtype=np.uint32), 64)
            write_token_bin([pattern], data_dir / "train.bin")
            write_token_bin([pattern[:512]], data_dir / "val.bin")

            base_train_cfg = {
                "seq_len": 16,
                "micro_batch_size": 4,
                "grad_accum_steps": 2,
                "max_steps": 6,
                "lr": 5e-3,
                "min_lr": 1e-3,
                "warmup_steps": 2,
                "weight_decay": 0.1,
                "grad_clip": 1.0,
                "dtype": "float32",
                "log_interval": 3,
                "eval_interval": 3,
                "eval_batches": 2,
                "save_interval": 3,
                "seed": 42,
            }
            s1 = run_training(
                model_cfg=cfg,
                train_cfg=base_train_cfg,
                data_dir=data_dir,
                work_dir=work_dir,
                output_dir=out_dir,
                device=torch.device("cpu"),
                backup_dir=backup_dir,
                resume=False,
                compile_model=False,
            )
            self.assertTrue((backup_dir / "last.pt").exists())
            self.assertTrue((backup_dir / "best.pt").exists())
            self.assertTrue((work_dir / "best_hf" / "model.safetensors").exists())

            # Wipe local work_dir and resume to step 12 with swapped micro_batch x grad_accum (2x4 = 8 seqs/step)
            shutil.rmtree(work_dir)
            resumed_cfg = dict(base_train_cfg, max_steps=12, micro_batch_size=2, grad_accum_steps=4)
            s2 = run_training(
                model_cfg=cfg,
                train_cfg=resumed_cfg,
                data_dir=data_dir,
                work_dir=work_dir,
                output_dir=out_dir,
                device=torch.device("cpu"),
                backup_dir=backup_dir,
                resume=True,
                compile_model=False,
            )
            self.assertEqual(s2["resumed_from"], str(backup_dir / "last.pt"))
            self.assertLess(s2["best_val_loss"], s1["best_val_loss"])
            self.assertTrue((out_dir / "train_history.csv").exists())
            self.assertTrue((out_dir / "run_summary.json").exists())
            self.assertTrue((work_dir / "best_hf" / "model.safetensors").exists())
            summary_json = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary_json["tokens_seen"], 12 * 8 * 16)

    def test_layer_grad_norms_non_zero_after_backward(self) -> None:
        cfg = make_tiny_config()
        torch.manual_seed(0)
        model = MiniQwen3ForCausalLM(cfg).train()
        x = torch.randint(0, cfg.vocab_size, (2, 12))
        _, loss = model(x[:, :-1], targets=x[:, 1:])
        assert loss is not None
        loss.backward()
        norms = compute_layer_grad_norms(model)
        self.assertGreater(norms["total"], 0.0)
        self.assertGreater(norms["embed_tokens"], 0.0)
        self.assertGreater(norms["layer_first"], 0.0)
        self.assertGreater(norms["layer_last"], 0.0)


if __name__ == "__main__":
    unittest.main()
