"""Offline RAFT-Large loading for reference-conditioned diagnostics."""

from __future__ import annotations

from pathlib import Path

import torch
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large


def load_raft_large(raft_ckpt: Path, device: torch.device):
    """Load local RAFT-Large weights and matching preprocessing."""
    raft_ckpt = Path(raft_ckpt)
    if not raft_ckpt.is_file():
        raise FileNotFoundError(
            f"Missing local RAFT-Large checkpoint: {raft_ckpt}. "
            "The offline diagnostics require this external reference model."
        )
    state = torch.load(raft_ckpt, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        state = state.get("state_dict", state.get("model", state))
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported RAFT checkpoint format: {raft_ckpt}")
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}

    model = raft_large(weights=None)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), Raft_Large_Weights.DEFAULT.transforms()
