"""Tokenization cache (`uint32` memmap), calibration split, and deterministic batching."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import torch


TOKEN_DTYPE = np.uint32
CACHE_FILES = ("train.bin", "val.bin", "meta.json", "calib_indices.json")


def _atomic_copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return dst


def write_token_bin(token_arrays: Iterable[np.ndarray], out_path: str | Path) -> int:
    """Stream uint32 token arrays to a flat binary file atomically and return total token count."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    total_tokens = 0
    with tmp.open("wb") as f:
        for arr in token_arrays:
            arr_u32 = np.asarray(arr, dtype=TOKEN_DTYPE)
            if arr_u32.size == 0:
                continue
            arr_u32.tofile(f)
            total_tokens += int(arr_u32.size)
    os.replace(tmp, target)
    return total_tokens


def create_calibration_indices(
    train_bin_path: str | Path,
    seq_len: int,
    num_samples: int = 512,
    seed: int = 42,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Deterministically sample non-overlapping calibration chunk indices from `train.bin` only."""
    tokens = np.memmap(train_bin_path, dtype=TOKEN_DTYPE, mode="r")
    try:
        num_tokens = len(tokens)
    finally:
        if getattr(tokens, "_mmap", None) is not None:
            tokens._mmap.close()
    num_chunks = (num_tokens - 1) // seq_len
    if num_chunks <= 0:
        raise ValueError(f"train.bin has too few tokens ({num_tokens}) for seq_len={seq_len}.")

    sample_count = min(num_samples, num_chunks)
    rng = np.random.default_rng(seed)
    chosen = rng.choice(num_chunks, size=sample_count, replace=False)
    chosen_list = [int(i) for i in np.sort(chosen)]
    payload = {
        "source_split": "train",
        "seq_len": int(seq_len),
        "seed": int(seed),
        "num_total_train_chunks": int(num_chunks),
        "num_calibration_samples": int(sample_count),
        "chunk_indices": chosen_list,
    }
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def sync_cache_from_drive(local_cache_dir: str | Path, drive_cache_dir: str | Path | None) -> bool:
    """Copy pre-tokenized binary cache from Drive to local SSD if available and not yet local."""
    local_dir = Path(local_cache_dir)
    if all((local_dir / name).exists() for name in CACHE_FILES):
        return True
    if drive_cache_dir is None:
        return False
    drive_dir = Path(drive_cache_dir)
    if not all((drive_dir / name).exists() for name in CACHE_FILES):
        return False
    local_dir.mkdir(parents=True, exist_ok=True)
    for name in CACHE_FILES:
        _atomic_copy(drive_dir / name, local_dir / name)
    return True


def backup_cache_to_drive(local_cache_dir: str | Path, drive_cache_dir: str | Path | None) -> bool:
    """Copy pre-tokenized binary cache from local SSD to Drive once for fast future resumes."""
    if drive_cache_dir is None:
        return False
    local_dir = Path(local_cache_dir)
    drive_dir = Path(drive_cache_dir)
    if not all((local_dir / name).exists() for name in CACHE_FILES):
        return False
    if all((drive_dir / name).exists() for name in CACHE_FILES):
        return True
    drive_dir.mkdir(parents=True, exist_ok=True)
    for name in CACHE_FILES:
        _atomic_copy(local_dir / name, drive_dir / name)
    return True


def prepare_dataset_cache(
    dataset_id: str,
    tokenizer_id: str,
    cache_dir: str | Path,
    seq_len: int = 512,
    calib_samples: int = 512,
    seed: int = 42,
    tokenize_batch_size: int = 2048,
    text_column: str = "text",
    train_split: str = "train",
    val_split: str = "validation",
    max_train_docs: int | None = None,
    max_val_docs: int | None = None,
    tokenizer_revision: str | None = None,
    drive_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Prepare or restore `uint32` `train.bin`, `val.bin`, `calib_indices.json`, and `meta.json`."""
    local_dir = Path(cache_dir)
    if sync_cache_from_drive(local_dir, drive_cache_dir):
        return json.loads((local_dir / "meta.json").read_text(encoding="utf-8"))

    from datasets import load_dataset
    from transformers import AutoTokenizer

    local_dir.mkdir(parents=True, exist_ok=True)
    tok_kwargs: dict[str, Any] = {}
    if tokenizer_revision:
        tok_kwargs["revision"] = tokenizer_revision
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, **tok_kwargs)
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError(f"Tokenizer {tokenizer_id!r} has no eos_token_id.")

    def _tokenize_split(split_name: str, max_docs: int | None, out_bin: Path) -> tuple[int, int]:
        ds = load_dataset(dataset_id, split=split_name)
        if max_docs is not None:
            ds = ds.select(range(min(max_docs, len(ds))))
        num_docs = len(ds)

        def _gen() -> Iterable[np.ndarray]:
            for start in range(0, num_docs, tokenize_batch_size):
                end = min(start + tokenize_batch_size, num_docs)
                texts = [t for t in ds[start:end][text_column] if isinstance(t, str) and t.strip()]
                if not texts:
                    continue
                encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
                flat: list[int] = []
                for ids in encoded:
                    if ids:
                        flat.extend(ids)
                        flat.append(int(eos_id))
                if flat:
                    yield np.asarray(flat, dtype=TOKEN_DTYPE)

        total_tokens = write_token_bin(_gen(), out_bin)
        return num_docs, total_tokens

    train_docs, train_tokens = _tokenize_split(train_split, max_train_docs, local_dir / "train.bin")
    val_docs, val_tokens = _tokenize_split(val_split, max_val_docs, local_dir / "val.bin")

    calib_info = create_calibration_indices(
        train_bin_path=local_dir / "train.bin",
        seq_len=seq_len,
        num_samples=calib_samples,
        seed=seed,
        out_path=local_dir / "calib_indices.json",
    )

    meta = {
        "dataset_id": dataset_id,
        "train_split": train_split,
        "val_split": val_split,
        "tokenizer_id": tokenizer_id,
        "requested_tokenizer_revision": tokenizer_revision,
        "eos_token_id": int(eos_id),
        "vocab_size": int(len(tokenizer)),
        "token_dtype": "uint32",
        "seq_len": int(seq_len),
        "train_docs": int(train_docs),
        "val_docs": int(val_docs),
        "train_tokens": int(train_tokens),
        "val_tokens": int(val_tokens),
        "calib_samples": int(calib_info["num_calibration_samples"]),
        "seed": int(seed),
    }
    (local_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    backup_cache_to_drive(local_dir, drive_cache_dir)
    return meta


class MemmapTokenDataset:
    """Memory-mapped `uint32` dataset yielding `(x, y)` pairs shifted by 1 token."""

    def __init__(self, bin_path: str | Path, seq_len: int) -> None:
        self.bin_path = Path(bin_path)
        self.seq_len = int(seq_len)
        self._tokens = np.memmap(self.bin_path, dtype=TOKEN_DTYPE, mode="r")
        self.num_tokens = int(len(self._tokens))
        self.num_chunks = (self.num_tokens - 1) // self.seq_len
        if self.num_chunks <= 0:
            raise ValueError(
                f"Binary file {self.bin_path} has only {self.num_tokens} tokens, "
                f"need at least {self.seq_len + 1} for seq_len={self.seq_len}."
            )

    def __len__(self) -> int:
        return self.num_chunks

    def close(self) -> None:
        mmap_obj = getattr(self._tokens, "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.close()

    def __enter__(self) -> MemmapTokenDataset:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __getitem__(self, chunk_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if chunk_idx < 0 or chunk_idx >= self.num_chunks:
            raise IndexError(f"chunk_idx {chunk_idx} out of range [0, {self.num_chunks})")
        start = chunk_idx * self.seq_len
        window = np.asarray(self._tokens[start : start + self.seq_len + 1], dtype=np.int64)
        return torch.from_numpy(window[:-1].copy()), torch.from_numpy(window[1:].copy())

    def get_batch(self, chunk_indices: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((len(chunk_indices), self.seq_len), dtype=np.int64)
        ys = np.empty((len(chunk_indices), self.seq_len), dtype=np.int64)
        for row, idx in enumerate(chunk_indices):
            start = int(idx) * self.seq_len
            window = self._tokens[start : start + self.seq_len + 1]
            xs[row] = window[:-1]
            ys[row] = window[1:]
        return torch.from_numpy(xs), torch.from_numpy(ys)


class DeterministicChunkBatcher:
    """Sequence-offset indexed deterministic batcher for exact `--resume` across GPU swaps.

    Indexing by global sequence offset `step * seqs_per_step + micro_idx * micro_batch_size`
    guarantees identical sample ordering even if `micro_batch_size` / `grad_accum_steps`
    changes between A100 (`16 x 8`) and L4 (`8 x 16`) while keeping `seqs_per_step` constant.
    """

    def __init__(self, dataset: MemmapTokenDataset, seqs_per_step: int, seed: int = 42) -> None:
        self.dataset = dataset
        self.seqs_per_step = int(seqs_per_step)
        self.seed = int(seed)
        self._epoch_perms: dict[int, np.ndarray] = {}

    def _get_perm(self, epoch: int) -> np.ndarray:
        perm = self._epoch_perms.get(epoch)
        if perm is None:
            # Keep only recent epochs in cache to avoid unbounded memory growth
            if len(self._epoch_perms) >= 4:
                self._epoch_perms.clear()
            rng = np.random.default_rng(self.seed + epoch)
            perm = rng.permutation(len(self.dataset))
            self._epoch_perms[epoch] = perm
        return perm

    def get_chunk_indices(self, step: int, micro_idx: int, micro_batch_size: int) -> list[int]:
        if micro_idx * micro_batch_size + micro_batch_size > self.seqs_per_step:
            raise ValueError(
                f"Micro-batch range exceeds seqs_per_step={self.seqs_per_step} "
                f"(micro_idx={micro_idx}, micro_batch_size={micro_batch_size})."
            )
        seq_start = step * self.seqs_per_step + micro_idx * micro_batch_size
        n = len(self.dataset)
        indices: list[int] = []
        for g in range(seq_start, seq_start + micro_batch_size):
            epoch = g // n
            pos = g % n
            indices.append(int(self._get_perm(epoch)[pos]))
        return indices

    def get_micro_batch(
        self,
        step: int,
        micro_idx: int,
        micro_batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chunk_indices = self.get_chunk_indices(step, micro_idx, micro_batch_size)
        return self.dataset.get_batch(chunk_indices)
