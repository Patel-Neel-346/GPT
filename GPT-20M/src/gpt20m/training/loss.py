"""How wrong the model's guesses are."""

import torch
from torch.nn import functional as F


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Average cross-entropy of the right next token.

    Softmax turns the logits into probabilities, and the loss is
    ``-log(probability given to the correct token)``. A perfect guess scores 0.
    Guessing evenly over ``V`` tokens scores ``ln(V)``, about 10.8 for GPT-2.

    Args:
        logits: ``(B, T, V)`` scores from the model.
        targets: ``(B, T)`` correct token IDs.
    """
    if logits.shape[:-1] != targets.shape:
        raise ValueError(
            f"logits {tuple(logits.shape)} do not match targets {tuple(targets.shape)}."
        )
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())
