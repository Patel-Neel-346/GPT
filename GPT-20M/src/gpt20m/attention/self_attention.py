"""Basic self-attention: each token gathers information from the others.

Every token vector is turned into three vectors by learned projections:

- query: what this token is looking for
- key: what this token offers
- value: what this token passes on

A token's query is compared with every key (a dot product). Softmax turns those
scores into weights that add up to 1, and the output is the weighted mix of the
values::

    weights = softmax(Q @ K^T / sqrt(key_dim))
    output  = weights @ V

Shapes, with B = batch size, T = sequence length, D = embedding_dim and
A = attention_dim::

    x          (B, T, D)
    Q, K, V    (B, T, A)
    weights    (B, T, T)   row i says how much token i takes from each token
    output     (B, T, A)

This basic version has no causal mask, so a token can also see the tokens after
it. A GPT must not do that; see ``causal_attention.py``.
"""

import math

import torch
from torch import nn

from gpt20m.validation import require_positive_int


class SelfAttention(nn.Module):
    """Single-head scaled dot-product self-attention.

    Args:
        embedding_dim: Size of each incoming token vector (D).
        attention_dim: Size of the query, key, value and output vectors (A).
    """

    def __init__(self, embedding_dim: int, attention_dim: int) -> None:
        super().__init__()
        require_positive_int("embedding_dim", embedding_dim)
        require_positive_int("attention_dim", attention_dim)
        self.embedding_dim = embedding_dim
        self.attention_dim = attention_dim
        self.query = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.key = nn.Linear(embedding_dim, attention_dim, bias=False)
        self.value = nn.Linear(embedding_dim, attention_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one context vector per token.

        Args:
            x: Float tensor of shape ``(B, T, embedding_dim)``.

        Returns:
            Tensor of shape ``(B, T, attention_dim)``.
        """
        weights = self.attention_weights(x)
        output: torch.Tensor = weights @ self.value(x)
        return output

    def attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """Return how much each token attends to each token.

        Args:
            x: Float tensor of shape ``(B, T, embedding_dim)``.

        Returns:
            Tensor of shape ``(B, T, T)`` whose rows each add up to 1.
        """
        self._check_input(x)
        queries = self.query(x)
        keys = self.key(x)
        # Transpose only the last two dimensions, keeping the batch in place.
        scores = queries @ keys.transpose(-2, -1)
        # Large scores would push softmax towards one-hot and stall learning.
        scores = self._mask_scores(scores / math.sqrt(self.attention_dim))
        return torch.softmax(scores, dim=-1)

    def _mask_scores(self, scores: torch.Tensor) -> torch.Tensor:
        """Hook for subclasses to hide positions. Basic attention hides none."""
        return scores

    def _check_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}.")
        if not x.is_floating_point():
            raise TypeError(f"x must have a floating point dtype, got {x.dtype}.")
        if x.ndim != 3:
            raise ValueError(f"x must be 3D (batch, tokens, dim), got {x.ndim}D.")
        if x.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"x has size {x.shape[-1]} in its last dimension, "
                f"expected embedding_dim={self.embedding_dim}."
            )
        if x.numel() == 0:
            raise ValueError("x must not be empty.")
