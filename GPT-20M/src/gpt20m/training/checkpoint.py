"""Saving a model to disk and loading it back."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from gpt20m.model import GPT, GPTConfig


def save_checkpoint(
    path: Path,
    model: GPT,
    *,
    step: int,
    best_val_loss: float,
    optimizer: torch.optim.Optimizer | None = None,
    train_config: dict[str, Any] | None = None,
    scaler: dict[str, Any] | None = None,
) -> None:
    """Write everything needed to use the model or to carry on training."""
    state = {
        "model_config": asdict(model.config),
        "model": model.state_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
        "optimizer": None if optimizer is None else optimizer.state_dict(),
        "train_config": train_config,
        "scaler": scaler,
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write aside, then rename: a crash cannot leave a half-written checkpoint.
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def read_checkpoint(path: Path) -> dict[str, Any]:
    """Load the saved dictionary onto the CPU.

    ``weights_only=True`` refuses to run code hidden in a file.
    """
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    return state


def load_model(path: Path, device: torch.device) -> GPT:
    """Rebuild the model from a checkpoint, ready for inference."""
    state = read_checkpoint(path)
    model = GPT(GPTConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval()
