"""Settings for a training run, and loading them from a JSON file."""

import json
from dataclasses import dataclass, fields
from pathlib import Path

from gpt20m.model import GPTConfig
from gpt20m.validation import require_positive_int


@dataclass(frozen=True)
class TrainConfig:
    """How to train. Saved inside every checkpoint so a run can be repeated.

    Attributes:
        max_steps: Number of weight updates.
        batch_size: Samples per forward pass.
        grad_accum_steps: Forward passes added together before one update. A way
            to act like a bigger batch when GPU memory is small.
        learning_rate: Peak step size, reached after the warm-up.
        min_learning_rate: Step size at the end of the run.
        warmup_steps: Steps spent raising the step size from near zero.
        weight_decay: Gentle pull of weight matrices towards zero.
        grad_clip: Largest allowed overall gradient size.
        eval_interval: Steps between validation checks and checkpoints.
        eval_batches: Validation batches averaged per check.
        seed: Fixes the random choices.
    """

    max_steps: int = 10_000
    batch_size: int = 16
    grad_accum_steps: int = 4
    learning_rate: float = 6e-4
    min_learning_rate: float = 6e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 500
    eval_batches: int = 50
    seed: int = 1337

    def __post_init__(self) -> None:
        for name in (
            "max_steps",
            "batch_size",
            "grad_accum_steps",
            "eval_interval",
            "eval_batches",
        ):
            require_positive_int(name, getattr(self, name))
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be above 0.")


def load_config(path: Path) -> tuple[GPTConfig, TrainConfig]:
    """Read ``{"model": {...}, "training": {...}}``. Missing keys use defaults."""
    data = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(data) - {"model", "training"}
    if unknown:
        raise ValueError(f"Unknown sections in {path}: {sorted(unknown)}.")
    for section, cls in (("model", GPTConfig), ("training", TrainConfig)):
        extra = set(data.get(section, {})) - {f.name for f in fields(cls)}
        if extra:
            raise ValueError(f"Unknown {section} settings: {sorted(extra)}.")
    return GPTConfig(**data.get("model", {})), TrainConfig(**data.get("training", {}))
