"""Offline checkpoint loading for the supplementary analyses.

Supply locally available paper checkpoints through ``--ckpt-dir``. These
loaders perform no network downloads.
"""

from __future__ import annotations

from pathlib import Path

import torch

from src.models.net import SPADNet
from src.utils import load_checkpoint, load_config


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def load_mono_model(stem: str, ckpt_dir: Path, device: torch.device) -> SPADNet:
    """Load one of the paper's local monochrome DCN checkpoints."""
    config_path = REPOSITORY_ROOT / "configs" / "mono" / f"{stem}.yaml"
    checkpoint_path = Path(ckpt_dir) / f"{stem}.pth"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing model configuration: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Missing local checkpoint: {checkpoint_path}. "
            "Provide the paper checkpoints with --ckpt-dir."
        )

    config = load_config(str(config_path))["model"]
    model = SPADNet(
        T=config.get("T", 11),
        bc=config.get("base_channels", 32),
        nb=config.get("n_blocks", 2),
        nfpm=config.get("n_fpm", 2),
        mode=config["mode"],
        raft_ckpt=config.get("raft_ckpt", ""),
    ).to(device)
    checkpoint = load_checkpoint(str(checkpoint_path), device)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()
