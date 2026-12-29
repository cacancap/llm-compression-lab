"""Unit tests for Week 6 Knowledge Distillation pipeline."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from llm_compression_lab import (
    MemmapTokenDataset,
    MiniQwen3ForCausalLM,
    Qwen3StudentConfig,
    assert_teacher_frozen,
    compute_chunked_ce_loss,
    compute_distillation_loss,
    filter_history_for_resume,
    forward_teacher_logits,
    freeze_teacher_model,
    run_distillation_pilot,
    run_distillation_training,
    write_token_bin,
)
from llm_compression_lab.distill import evaluate_hf_causal_lm_val


def _tiny_cfg(vocab_size: int = 64, hidden_size: int = 32, seq_len: int = 16) -> Qwen3StudentConfig:
    return Qwen3StudentConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=hidden_size * 2,
        max_position_embeddings=seq_len,
        tie_word_embeddings=True,
    )


class TestWeek06Distillation(unittest.TestCase):
    def test_chunked_ce_loss_matches_standard_forward_and_backward(self) -> None:
        torch.manual_seed(9)
        base_logits = torch.randn(2, 13, 37)
        targets = torch.randint(0, 37, (2, 13))

        s_ref = base_logits.clone().requires_grad_(True)
        loss_ref = F.cross_entropy(s_ref.reshape(-1, 37), targets.reshape(-1))
        loss_ref.backward()

        s_chk = base_logits.clone().requires_grad_(True)
        loss_chk = compute_chunked_ce_loss(s_chk, targets, chunk_tokens=7, use_checkpoint=True)
        loss_chk.backward()

        self.assertAlmostEqual(loss_chk.item(), loss_ref.item(), places=5)
        self.assertIsNotNone(s_chk.grad)
        self.assertLess((s_chk.grad - s_ref.grad).abs().max().item(), 1e-5)

    def test_kd_loss_zero_when_logits_identical(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(2, 10, 32, requires_grad=True)
        targets = torch.randint(0, 32, (2, 10))
        loss, parts = compute_distillation_loss(
            student_logits=logits,
            teacher_logits=logits.detach().clone(),
            targets=targets,
            temperature=2.0,
            alpha=0.5,
            chunk_tokens=6,
            use_checkpoint=True,
        )
        expected_ce = F.cross_entropy(logits.detach().reshape(-1, 32), targets.reshape(-1)).item()
        self.assertLess(abs(parts["kl_loss"]), 1e-6)
        self.assertAlmostEqual(parts["ce_loss"], expected_ce, places=5)
        self.assertAlmostEqual(loss.item(), 0.5 * expected_ce, places=5)

    def test_kd_loss_chunked_checkpoint_matches_unchunked_forward_and_backward(self) -> None:
        torch.manual_seed(123)
        b, seq_len, vocab = 2, 13, 41  # 26 tokens (not divisible by chunk_tokens=7)
        base_s = torch.randn(b, seq_len, vocab)
        base_t = torch.randn(b, seq_len, vocab)
        targets = torch.randint(0, vocab, (b, seq_len))
        temp, alpha = 1.5, 0.7

        # Reference unchunked calculation
        s_ref = base_s.clone().requires_grad_(True)
        t_ref = base_t.clone()
        ce_ref = F.cross_entropy(s_ref.reshape(-1, vocab), targets.reshape(-1))
        kl_ref = (
            F.kl_div(
                F.log_softmax(s_ref.reshape(-1, vocab) / temp, dim=-1),
                F.log_softmax(t_ref.reshape(-1, vocab) / temp, dim=-1),
                log_target=True,
                reduction="batchmean",
            )
            * (temp**2)
        )
        loss_ref = alpha * kl_ref + (1.0 - alpha) * ce_ref
        loss_ref.backward()

        # Chunked + checkpointed calculation (even if teacher_logits accidentally requires_grad)
        s_chk = base_s.clone().requires_grad_(True)
        t_chk = base_t.clone().requires_grad_(True)
        loss_chk, parts = compute_distillation_loss(
            student_logits=s_chk,
            teacher_logits=t_chk,
            targets=targets,
            temperature=temp,
            alpha=alpha,
            chunk_tokens=7,
            use_checkpoint=True,
        )
        loss_chk.backward()

        self.assertAlmostEqual(parts["total_loss"], loss_ref.item(), places=5)
        self.assertAlmostEqual(parts["kl_loss"], kl_ref.item(), places=5)
        self.assertAlmostEqual(parts["ce_loss"], ce_ref.item(), places=5)
        self.assertIsNotNone(s_chk.grad)
        self.assertIsNone(t_chk.grad)
        max_grad_diff = (s_chk.grad - s_ref.grad).abs().max().item()
        self.assertLess(max_grad_diff, 1e-5)

    def test_kd_loss_scaled_backward_fp32_and_bf16(self) -> None:
        """Verify analytical autograd.Function with `(loss / 4).backward()` on fp32 & bf16 across T=1.0, 1.5, 2.0."""
        torch.manual_seed(321)
        b, seq_len, vocab = 2, 13, 41
        targets = torch.randint(0, vocab, (b, seq_len))

        for dtype in (torch.float32, torch.bfloat16):
            base_s = torch.randn(b, seq_len, vocab, dtype=dtype)
            base_t = torch.randn(b, seq_len, vocab, dtype=dtype)
            for temp in (1.0, 1.5, 2.0):
                for alpha in (0.0, 0.5, 0.7, 1.0):
                    # Reference computed in fp32 on the exact same quantized bf16/fp32 inputs
                    s_ref = base_s.float().clone().requires_grad_(True)
                    t_ref = base_t.float().clone()
                    ce_ref = F.cross_entropy(s_ref.reshape(-1, vocab), targets.reshape(-1))
                    kl_ref = (
                        F.kl_div(
                            F.log_softmax(s_ref.reshape(-1, vocab) / temp, dim=-1),
                            F.log_softmax(t_ref.reshape(-1, vocab) / temp, dim=-1),
                            log_target=True,
                            reduction="batchmean",
                        )
                        * (temp**2)
                    )
                    loss_ref = alpha * kl_ref + (1.0 - alpha) * ce_ref
                    (loss_ref / 4.0).backward()

                    # Analytical chunked autograd.Function under `(loss / 4.0).backward()`
                    s_fn = base_s.clone().requires_grad_(True)
                    t_fn = base_t.clone().requires_grad_(True)
                    loss_fn, parts = compute_distillation_loss(
                        student_logits=s_fn,
                        teacher_logits=t_fn,
                        targets=targets,
                        temperature=temp,
                        alpha=alpha,
                        chunk_tokens=7,
                    )
                    (loss_fn / 4.0).backward()

                    self.assertIsNotNone(s_fn.grad)
                    self.assertIsNone(t_fn.grad)
                    self.assertEqual(s_fn.grad.dtype, dtype)
                    self.assertAlmostEqual(parts["total_loss"], loss_ref.item(), places=4)
                    self.assertAlmostEqual(parts["kl_loss"], kl_ref.item(), places=4)
                    self.assertAlmostEqual(parts["ce_loss"], ce_ref.item(), places=4)

                    grad_diff = (s_fn.grad.float() - s_ref.grad).abs().max().item()
                    tol = 1e-5 if dtype == torch.float32 else 5e-4
                    self.assertLess(
                        grad_diff,
                        tol,
                        f"Gradient mismatch for dtype={dtype}, T={temp}, alpha={alpha}: max_diff={grad_diff}",
                    )

        # Also verify non-grad path works cleanly without allocating grad buffer
        with torch.no_grad():
            loss_ng, parts_ng = compute_distillation_loss(
                torch.randn(2, 6, 17, dtype=torch.bfloat16),
                torch.randn(2, 6, 17, dtype=torch.bfloat16),
                torch.randint(0, 17, (2, 6)),
                temperature=1.0,
                alpha=0.5,
                chunk_tokens=5,
            )
            self.assertFalse(loss_ng.requires_grad)
            self.assertTrue(torch.isfinite(loss_ng).item())
            self.assertGreaterEqual(parts_ng["ce_loss"], 0.0)

    def test_kd_loss_alpha_extremes(self) -> None:
        torch.manual_seed(7)
        s = torch.randn(2, 8, 24, requires_grad=True)
        t = torch.randn(2, 8, 24)
        y = torch.randint(0, 24, (2, 8))

        loss_ce_only, parts_0 = compute_distillation_loss(s, t, y, temperature=2.0, alpha=0.0, chunk_tokens=5)
        self.assertAlmostEqual(loss_ce_only.item(), parts_0["ce_loss"], places=5)

        loss_kl_only, parts_1 = compute_distillation_loss(s, t, y, temperature=2.0, alpha=1.0, chunk_tokens=5)
        self.assertAlmostEqual(loss_kl_only.item(), parts_1["kl_loss"], places=5)

    def test_teacher_frozen_and_student_updated(self) -> None:
        torch.manual_seed(42)
        teacher = freeze_teacher_model(MiniQwen3ForCausalLM(_tiny_cfg(vocab_size=48, hidden_size=64, seq_len=12)))
        student = MiniQwen3ForCausalLM(_tiny_cfg(vocab_size=48, hidden_size=32, seq_len=12)).train()
        opt = torch.optim.AdamW(student.parameters(), lr=1e-2)

        t_before = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
        s_before = {k: v.detach().clone() for k, v in student.state_dict().items()}

        seq = torch.randint(0, 48, (2, 13))
        x, y = seq[:, :-1], seq[:, 1:]

        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                t_logits = forward_teacher_logits(teacher, x)
            s_logits, _ = student(x)
            loss, _ = compute_distillation_loss(s_logits, t_logits, y, temperature=2.0, alpha=0.5, chunk_tokens=8)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            assert_teacher_frozen(teacher)
            has_student_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in student.parameters())
            self.assertTrue(has_student_grad)
            opt.step()

        for k, v in teacher.state_dict().items():
            self.assertTrue(torch.equal(t_before[k], v), f"Teacher weight {k} unexpectedly changed!")
        self.assertTrue(any(not torch.equal(s_before[k], v) for k, v in student.state_dict().items()))

    def test_forward_teacher_logits_passes_use_cache_false_for_hf_like_model(self) -> None:
        class DummyHFModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.seen_use_cache: list[bool | None] = []
                self.proj = nn.Embedding(16, 8)

            def forward(self, input_ids: torch.Tensor, use_cache: bool | None = None):
                self.seen_use_cache.append(use_cache)
                return SimpleNamespace(logits=self.proj(input_ids))

        dummy = freeze_teacher_model(DummyHFModel())
        x = torch.randint(0, 16, (2, 5))
        with torch.no_grad():
            logits = forward_teacher_logits(dummy, x)
        self.assertEqual(tuple(logits.shape), (2, 5, 8))
        self.assertEqual(dummy.seen_use_cache, [False])

    def test_evaluate_hf_causal_lm_val_runs_without_grad(self) -> None:
        class GradCheckingHFModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.grad_states: list[bool] = []
                self.training_states: list[bool] = []
                self.emb = nn.Embedding(32, 32)

            def forward(self, input_ids: torch.Tensor, use_cache: bool | None = None):
                self.grad_states.append(torch.is_grad_enabled())
                self.training_states.append(self.training)
                return SimpleNamespace(logits=self.emb(input_ids))

        model = GradCheckingHFModel().train()
        with tempfile.TemporaryDirectory() as tmp:
            val_bin = Path(tmp) / "val.bin"
            rng = np.random.default_rng(7)
            write_token_bin([rng.integers(0, 32, size=256, dtype=np.uint32)], val_bin)
            with MemmapTokenDataset(val_bin, seq_len=16) as val_ds:
                metrics = evaluate_hf_causal_lm_val(
                    model,
                    val_ds,
                    batch_size=4,
                    max_batches=2,
                    device=torch.device("cpu"),
                    dtype_name="float32",
                    max_chunks=10,
                )
        self.assertTrue(len(model.grad_states) > 0)
        self.assertTrue(all(g is False for g in model.grad_states))
        self.assertTrue(all(t is False for t in model.training_states))
        self.assertTrue(model.training)
        self.assertEqual(metrics["val_tokens_evaluated"], 10 * 16)

    def test_filter_history_for_resume_removes_future_and_duplicate_steps(self) -> None:
        raw = [
            {"step": 1, "val": 10.0},
            {"step": 500, "val": 5.0},
            {"step": 500, "val": 4.9},
            {"step": 1000, "val": 3.0},
            {"step": 1200, "val": 2.9},
            {"step": 1350, "val": 2.8},
        ]
        filtered = filter_history_for_resume(raw, resume_step=1000)
        self.assertEqual([r["step"] for r in filtered], [1, 500, 1000])
        self.assertEqual(filtered[1]["val"], 4.9)

    def test_mini_distill_end_to_end_resume_and_drive_backup(self) -> None:
        from transformers import AutoModelForCausalLM

        vocab_size, seq_len = 64, 16
        t_cfg = _tiny_cfg(vocab_size=vocab_size, hidden_size=64, seq_len=seq_len)
        s_cfg = _tiny_cfg(vocab_size=vocab_size, hidden_size=32, seq_len=seq_len)
        teacher = MiniQwen3ForCausalLM(t_cfg)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            work_dir = root / "work"
            out_dir = root / "out"
            drive_dir = root / "drive_backup"

            rng = np.random.default_rng(11)
            write_token_bin([rng.integers(0, vocab_size, size=1024, dtype=np.uint32)], data_dir / "train.bin")
            write_token_bin([rng.integers(0, vocab_size, size=512, dtype=np.uint32)], data_dir / "val.bin")

            distill_cfg_1 = {
                "seq_len": seq_len,
                "micro_batch_size": 2,
                "grad_accum_steps": 2,  # seqs_per_step = 4
                "max_steps": 4,
                "temperature": 2.0,
                "alpha": 0.5,
                "chunk_tokens": 12,
                "lr": 1e-3,
                "min_lr": 1e-4,
                "warmup_steps": 1,
                "weight_decay": 0.01,
                "grad_clip": 1.0,
                "dtype": "float32",
                "log_interval": 2,
                "eval_interval": 2,
                "eval_batches": 2,
                "save_interval": 2,
                "seed": 42,
            }

            s1 = run_distillation_training(
                model_cfg=s_cfg,
                distill_cfg=distill_cfg_1,
                teacher_repo_id="local/tiny-teacher",
                data_dir=data_dir,
                work_dir=work_dir,
                output_dir=out_dir,
                device=torch.device("cpu"),
                backup_dir=drive_dir,
                resume=False,
                compile_model=False,
                teacher_model=teacher,
            )
            self.assertEqual(s1["tokens_seen"], 4 * 4 * seq_len)
            self.assertTrue((drive_dir / "last.pt").exists())
            self.assertTrue((drive_dir / "best.pt").exists())
            self.assertTrue((drive_dir / "distill_summary.json").exists())
            self.assertTrue((drive_dir / "distill_history.csv").exists())

            # Inject a stale future step into last.pt history to verify resume filtering
            ckpt = torch.load(work_dir / "last.pt", map_location="cpu", weights_only=False)
            ckpt["history"].append({"step": 99, "tokens_seen": 999999, "train_total_loss": 9.9})
            torch.save(ckpt, work_dir / "last.pt")
            torch.save(ckpt, drive_dir / "last.pt")

            # Resume across swapped micro_batch_size x grad_accum_steps (2x2 -> 1x4, same seqs_per_step=4)
            distill_cfg_2 = dict(distill_cfg_1)
            distill_cfg_2["micro_batch_size"] = 1
            distill_cfg_2["grad_accum_steps"] = 4
            distill_cfg_2["max_steps"] = 6

            s2 = run_distillation_training(
                model_cfg=s_cfg,
                distill_cfg=distill_cfg_2,
                teacher_repo_id="local/tiny-teacher",
                data_dir=data_dir,
                work_dir=work_dir,
                output_dir=out_dir,
                device=torch.device("cpu"),
                backup_dir=drive_dir,
                resume=True,
                compile_model=False,
                teacher_model=teacher,
            )
            self.assertIsNotNone(s2["resumed_from"])
            self.assertEqual(s2["tokens_seen"], 6 * 4 * seq_len)

            # Verify CSV has no stale step=99 and steps are strictly ascending
            with (out_dir / "distill_history.csv").open("r", encoding="utf-8") as f:
                steps = [int(r["step"]) for r in csv.DictReader(f)]
            self.assertNotIn(99, steps)
            self.assertEqual(steps, sorted(set(steps)))
            self.assertEqual(steps[-1], 6)

            # Verify exported best_hf reloads cleanly as transformers.Qwen3ForCausalLM
            reloaded = AutoModelForCausalLM.from_pretrained(work_dir / "best_hf")
            out = reloaded(torch.randint(0, vocab_size, (1, 8)))
            self.assertEqual(tuple(out.logits.shape), (1, 8, vocab_size))

    def test_mini_pilot_tuning_ranks_candidates_and_backs_up(self) -> None:
        vocab_size, seq_len = 64, 16
        t_cfg = _tiny_cfg(vocab_size=vocab_size, hidden_size=64, seq_len=seq_len)
        s_cfg = _tiny_cfg(vocab_size=vocab_size, hidden_size=32, seq_len=seq_len)
        teacher = MiniQwen3ForCausalLM(t_cfg)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "out"
            drive_dir = root / "drive_backup"

            rng = np.random.default_rng(21)
            write_token_bin([rng.integers(0, vocab_size, size=1024, dtype=np.uint32)], data_dir / "train.bin")
            write_token_bin([rng.integers(0, vocab_size, size=512, dtype=np.uint32)], data_dir / "val.bin")

            pilot_cfg = {
                "seq_len": seq_len,
                "micro_batch_size": 2,
                "grad_accum_steps": 1,
                "max_steps": 2,
                "pilot_warmup_steps": 1,
                "lr": 1e-3,
                "min_lr": 1e-4,
                "weight_decay": 0.01,
                "grad_clip": 1.0,
                "dtype": "float32",
                "chunk_tokens": 12,
                "log_interval": 1,
                "eval_batches": 2,
                "seed": 42,
                "candidates": [
                    {"name": "t1.5_a0.5", "temperature": 1.5, "alpha": 0.5},
                    {"name": "t2.0_a0.7", "temperature": 2.0, "alpha": 0.7},
                ],
            }

            summary = run_distillation_pilot(
                model_cfg=s_cfg,
                pilot_cfg=pilot_cfg,
                teacher_repo_id="local/tiny-teacher",
                data_dir=data_dir,
                output_dir=out_dir,
                device=torch.device("cpu"),
                backup_dir=drive_dir,
                teacher_model=teacher,
            )
            self.assertEqual(len(summary["candidates"]), 2)
            self.assertLessEqual(
                summary["candidates"][0]["val_perplexity"],
                summary["candidates"][1]["val_perplexity"],
            )
            self.assertEqual(summary["pilot_warmup_steps"], 1)
            self.assertFalse(summary["compiled"])
            self.assertTrue((drive_dir / "pilot_tuning.json").exists())
            self.assertTrue((drive_dir / "pilot_tuning.csv").exists())
            saved = json.loads((out_dir / "pilot_tuning.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["recommended"]["name"], summary["candidates"][0]["name"])

    def test_pilot_merges_existing_drive_results_without_overwriting(self) -> None:
        vocab_size, seq_len = 64, 16
        t_cfg = _tiny_cfg(vocab_size=vocab_size, hidden_size=64, seq_len=seq_len)
        s_cfg = _tiny_cfg(vocab_size=vocab_size, hidden_size=32, seq_len=seq_len)
        teacher = MiniQwen3ForCausalLM(t_cfg)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "out"
            drive_dir = root / "drive_backup"
            drive_dir.mkdir(parents=True, exist_ok=True)

            rng = np.random.default_rng(29)
            write_token_bin([rng.integers(0, vocab_size, size=1024, dtype=np.uint32)], data_dir / "train.bin")
            write_token_bin([rng.integers(0, vocab_size, size=512, dtype=np.uint32)], data_dir / "val.bin")

            # Seed Drive backup with 3 previously completed candidates (simulating morning L4 run)
            prior_payload = {
                "phase": "6B_pilot_tuning",
                "candidates": [
                    {
                        "name": "t1.5_a0.5",
                        "temperature": 1.5,
                        "alpha": 0.5,
                        "steps": 200,
                        "val_loss": 3.6044,
                        "val_perplexity": 36.76,
                        "elapsed_seconds": 3527.9,
                    },
                    {
                        "name": "t2.0_a0.5",
                        "temperature": 2.0,
                        "alpha": 0.5,
                        "steps": 200,
                        "val_loss": 3.9141,
                        "val_perplexity": 50.11,
                        "elapsed_seconds": 3521.6,
                    },
                    {
                        "name": "t2.0_a0.7",
                        "temperature": 2.0,
                        "alpha": 0.7,
                        "steps": 200,
                        "val_loss": 4.0913,
                        "val_perplexity": 59.82,
                        "elapsed_seconds": 3508.0,
                    },
                ],
            }
            (drive_dir / "pilot_tuning.json").write_text(json.dumps(prior_payload, indent=2), encoding="utf-8")

            pilot_cfg = {
                "seq_len": seq_len,
                "micro_batch_size": 2,
                "grad_accum_steps": 1,
                "max_steps": 2,
                "pilot_warmup_steps": 1,
                "lr": 1e-3,
                "min_lr": 1e-4,
                "weight_decay": 0.01,
                "grad_clip": 1.0,
                "dtype": "float32",
                "chunk_tokens": 12,
                "log_interval": 1,
                "eval_batches": 2,
                "seed": 42,
                "candidates": [
                    {"name": "t1.0_a0.5", "temperature": 1.0, "alpha": 0.5},
                    {"name": "t1.5_a0.5", "temperature": 1.5, "alpha": 0.5},
                    {"name": "t2.0_a0.5", "temperature": 2.0, "alpha": 0.5},
                    {"name": "t2.0_a0.7", "temperature": 2.0, "alpha": 0.7},
                ],
            }

            summary = run_distillation_pilot(
                model_cfg=s_cfg,
                pilot_cfg=pilot_cfg,
                teacher_repo_id="local/tiny-teacher",
                data_dir=data_dir,
                output_dir=out_dir,
                device=torch.device("cpu"),
                backup_dir=drive_dir,
                teacher_model=teacher,
            )

            by_name = {row["name"]: row for row in summary["candidates"]}
            self.assertEqual(set(by_name.keys()), {"t1.0_a0.5", "t1.5_a0.5", "t2.0_a0.5", "t2.0_a0.7"})
            # Pre-existing 3 candidates must remain untouched
            self.assertEqual(by_name["t1.5_a0.5"]["val_perplexity"], 36.76)
            self.assertEqual(by_name["t2.0_a0.5"]["val_perplexity"], 50.11)
            self.assertEqual(by_name["t2.0_a0.7"]["val_perplexity"], 59.82)
            # Newly computed candidate present and sorted
            self.assertEqual(by_name["t1.0_a0.5"]["steps"], 2)
            ppls = [float(r["val_perplexity"]) for r in summary["candidates"]]
            self.assertEqual(ppls, sorted(ppls))

            # Verify Drive CSV has all 4 rows
            with (drive_dir / "pilot_tuning.csv").open("r", encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 4)


if __name__ == "__main__":
    unittest.main()
