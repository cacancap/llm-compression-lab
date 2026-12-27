"""Atomic checkpointing (local SSD + Google Drive backup) and Hugging Face Hub upload."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
from typing import Any

import torch


def atomic_copy_file(src: str | Path, dst: str | Path) -> Path:
    """Atomically copy `src` to `dst` using a `.tmp` staging file + `os.replace`."""
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(dst_path.name + ".tmp")
    shutil.copy2(src_path, tmp_path)
    os.replace(tmp_path, dst_path)
    if hasattr(os, "sync"):
        try:
            os.sync()
        except OSError:
            pass
    return dst_path


def save_atomic_checkpoint(
    state: dict[str, Any],
    local_path: str | Path,
    backup_path: str | Path | None = None,
) -> Path:
    """Save a PyTorch checkpoint atomically to `local_path` and optionally mirror to `backup_path`."""
    local_target = Path(local_path)
    local_target.parent.mkdir(parents=True, exist_ok=True)
    local_tmp = local_target.with_name(local_target.name + ".tmp")
    torch.save(state, local_tmp)
    os.replace(local_tmp, local_target)

    if backup_path is not None:
        atomic_copy_file(local_target, backup_path)
    return local_target


def _safe_load_checkpoint(path: Path, map_location: Any) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
        return payload if isinstance(payload, dict) else None
    except Exception:  # noqa: BLE001
        return None


def load_latest_checkpoint(
    local_path: str | Path,
    backup_path: str | Path | None = None,
    map_location: Any = "cpu",
) -> tuple[dict[str, Any] | None, Path | None]:
    """Load the checkpoint with the highest `step` among `local_path` and `backup_path`."""
    candidates: list[tuple[int, float, dict[str, Any], Path]] = []
    paths = [Path(local_path)]
    if backup_path is not None:
        paths.append(Path(backup_path))

    for path in paths:
        payload = _safe_load_checkpoint(path, map_location=map_location)
        if payload is not None:
            step = int(payload.get("step", -1))
            mtime = path.stat().st_mtime
            candidates.append((step, mtime, payload, path))

    if not candidates:
        return None, None
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, _, best_payload, best_path = candidates[0]
    return best_payload, best_path


def load_best_checkpoint(
    local_best_path: str | Path,
    backup_best_path: str | Path | None = None,
    map_location: Any = "cpu",
) -> tuple[dict[str, Any] | None, Path | None]:
    """Load `best.pt` with the lowest `best_val_loss` among local SSD and Drive backup."""
    candidates: list[tuple[float, dict[str, Any], Path]] = []
    paths = [Path(local_best_path)]
    if backup_best_path is not None:
        paths.append(Path(backup_best_path))

    for path in paths:
        payload = _safe_load_checkpoint(path, map_location=map_location)
        if payload is not None:
            val_loss = float(payload.get("best_val_loss", float("inf")))
            candidates.append((val_loss, payload, path))

    if not candidates:
        return None, None
    candidates.sort(key=lambda item: item[0])
    _, best_payload, best_path = candidates[0]
    return best_payload, best_path


def push_hf_pretrained_to_hub(
    save_dir: str | Path,
    repo_id: str,
    commit_message: str = "Upload Mini-Qwen3 checkpoint",
    token: str | None = None,
    private: bool = True,
) -> str:
    """Push a Hugging Face `save_pretrained` folder to Hub and return its commit SHA (`revision`)."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(save_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    return str(commit_info.oid)
