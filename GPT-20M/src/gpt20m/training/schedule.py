"""How the learning rate changes during a run."""

import math

from gpt20m.training.config import TrainConfig


def learning_rate(step: int, config: TrainConfig) -> float:
    """Step size for ``step``: rise in a straight line, then fall along a cosine.

    Starting small avoids wild updates while weights are random. Ending small
    lets the model settle.
    """
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    span = max(1, config.max_steps - config.warmup_steps)
    progress = min(1.0, (step - config.warmup_steps) / span)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    low = config.min_learning_rate
    return low + (config.learning_rate - low) * cosine
