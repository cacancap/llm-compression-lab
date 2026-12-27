"""Automated unit tests for Week 2 Mini-Qwen3 student architecture."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch

from llm_compression_lab import MiniQwen3ForCausalLM, Qwen3StudentConfig


REPO_ROOT = Path(__file__).resolve().parent.parent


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


class TestWeek02MiniQwen3Model(unittest.TestCase):
    def test_config_loads_from_week02_json(self) -> None:
        cfg = Qwen3StudentConfig.from_json(REPO_ROOT / "configs" / "week02.json")
        self.assertEqual(cfg.vocab_size, 151936)
        self.assertEqual(cfg.hidden_size, 384)
        self.assertEqual(cfg.num_hidden_layers, 10)
        self.assertEqual(cfg.num_attention_heads, 6)
        self.assertEqual(cfg.num_key_value_heads, 2)
        self.assertEqual(cfg.head_dim, 64)
        self.assertEqual(cfg.intermediate_size, 1536)
        # All linear dimensions divisible by 128 for GPTQ/AWQ group_size=128 compatibility
        self.assertEqual(cfg.hidden_size % 128, 0)
        self.assertEqual((cfg.num_key_value_heads * cfg.head_dim) % 128, 0)
        self.assertEqual(cfg.intermediate_size % 128, 0)

        model = MiniQwen3ForCausalLM(cfg)
        stats = model.count_parameters()
        self.assertEqual(stats["total_unique_params"], 79_979_648)
        self.assertEqual(stats["embed_params"], 58_343_424)
        self.assertEqual(stats["transformer_body_params"], 21_636_224)

    def test_forward_shape_and_finite(self) -> None:
        cfg = make_tiny_config()
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))

        for device in devices:
            with self.subTest(device=str(device)):
                torch.manual_seed(42)
                model = MiniQwen3ForCausalLM(cfg).to(device).eval()
                input_ids = torch.randint(0, cfg.vocab_size, (2, 16), device=device)
                with torch.inference_mode():
                    logits, loss = model(input_ids)
                self.assertEqual(tuple(logits.shape), (2, 16, cfg.vocab_size))
                self.assertIsNone(loss)
                self.assertTrue(torch.isfinite(logits).all().item())

    def test_causal_mask_invariance(self) -> None:
        cfg = make_tiny_config()
        torch.manual_seed(42)
        model = MiniQwen3ForCausalLM(cfg).eval()
        seq = torch.randint(0, cfg.vocab_size, (2, 16))
        cutoff = 7
        seq_mutated = seq.clone()
        seq_mutated[:, cutoff + 1 :] = (seq_mutated[:, cutoff + 1 :] + 37) % cfg.vocab_size

        with torch.inference_mode():
            logits_orig, _ = model(seq)
            logits_mut, _ = model(seq_mutated)

        max_diff = (logits_orig[:, : cutoff + 1, :] - logits_mut[:, : cutoff + 1, :]).abs().max().item()
        self.assertLess(max_diff, 1e-6, f"Causal mask leaked future tokens: max_diff={max_diff}")

    def test_loss_and_backward_with_non_contiguous_targets(self) -> None:
        cfg = make_tiny_config()
        torch.manual_seed(42)
        model = MiniQwen3ForCausalLM(cfg).train()
        seq = torch.randint(0, cfg.vocab_size, (2, 16))
        input_ids = seq[:, :-1]
        target_ids = seq[:, 1:]  # Intentionally non-contiguous slice
        self.assertFalse(target_ids.is_contiguous())

        logits, loss = model(input_ids, targets=target_ids)
        self.assertEqual(tuple(logits.shape), (2, 15, cfg.vocab_size))
        self.assertIsNotNone(loss)
        assert loss is not None
        self.assertTrue(torch.isfinite(loss).item())

        model.zero_grad(set_to_none=True)
        loss.backward()
        for name, param in model.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
            assert param.grad is not None
            self.assertTrue(torch.isfinite(param.grad).all().item(), f"Non-finite gradient in {name}")

    def test_sequence_length_guard(self) -> None:
        cfg = make_tiny_config()
        model = MiniQwen3ForCausalLM(cfg).eval()
        too_long = torch.randint(0, cfg.vocab_size, (1, cfg.max_position_embeddings + 1))
        with self.assertRaises(ValueError):
            model(too_long)

    def test_weight_tying_and_parameter_count(self) -> None:
        cfg = make_tiny_config()
        model = MiniQwen3ForCausalLM(cfg)
        self.assertIs(model.lm_head.weight, model.model.embed_tokens.weight)
        stats = model.count_parameters()
        self.assertEqual(
            stats["embed_params"] + stats["transformer_body_params"],
            stats["total_unique_params"],
        )

    def test_hf_qwen3_export_and_safetensors_reload_equivalence(self) -> None:
        from transformers import AutoModelForCausalLM

        cfg = make_tiny_config()
        torch.manual_seed(42)
        model = MiniQwen3ForCausalLM(cfg).eval()
        input_ids = torch.randint(0, cfg.vocab_size, (2, 12))

        with tempfile.TemporaryDirectory() as tmp_dir:
            saved_dir = model.save_hf_pretrained(tmp_dir)
            self.assertTrue((saved_dir / "model.safetensors").exists())
            self.assertTrue((saved_dir / "config.json").exists())

            reloaded = AutoModelForCausalLM.from_pretrained(saved_dir).eval()
            with torch.inference_mode():
                my_logits, _ = model(input_ids)
                hf_logits = reloaded(input_ids).logits

        max_diff = (my_logits - hf_logits).abs().max().item()
        self.assertLess(max_diff, 1e-5, f"Logits mismatch vs HF Qwen3ForCausalLM: max_diff={max_diff}")


if __name__ == "__main__":
    unittest.main()
