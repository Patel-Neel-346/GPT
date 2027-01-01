"""Multi-head causal attention: several attentions side by side.

One head can follow one kind of relationship. With several, each can learn its
own, for example which noun a verb belongs to. Instead of running separate
layers, the ``d_model`` numbers are split into ``n_heads`` slices::

    x                  (B, T, d_model)
    Q, K, V            (B, n_heads, T, head_dim)     head_dim = d_model / n_heads
    weights            (B, n_heads, T, T)
    heads joined       (B, T, d_model)
    output projection  (B, T, d_model)

The final projection lets the heads combine what they found.
"""

import math

import torch
from torch import nn

from gpt20m.attention.causal_attention import causal_mask
from gpt20m.validation import require_positive_int, require_probability


class MultiHeadAttention(nn.Module):
    """Causal self-attention with ``n_heads`` heads.

    Args:
        d_model: Size of each token vector, in and out.
        n_heads: Number of heads. Must divide ``d_model``.
        context_length: Longest sequence the layer accepts.
        dropout: Used on the attention weights and on the output.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        context_length: int,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        require_positive_int("d_model", d_model)
        require_positive_int("n_heads", n_heads)
        require_positive_int("context_length", context_length)
        require_probability("dropout", dropout)
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})."
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.context_length = context_length
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, T, d_model)`` to ``(B, T, d_model)``."""
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"x must have shape (B, T, {self.d_model}), got {tuple(x.shape)}."
            )
        batch, length, _ = x.shape
        if not 1 <= length <= self.context_length:
            raise ValueError(
                f"Sequence length must be in [1, {self.context_length}], got {length}."
            )

        queries = self._split_heads(self.query(x))
        keys = self._split_heads(self.key(x))
        values = self._split_heads(self.value(x))

        scores = queries @ keys.transpose(-2, -1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(causal_mask(length, x.device), float("-inf"))
        weights = self.attention_dropout(torch.softmax(scores, dim=-1))

        joined = (weights @ values).transpose(1, 2).reshape(batch, length, self.d_model)
        output: torch.Tensor = self.output_dropout(self.output(joined))
        return output

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, T, d_model)`` -> ``(B, n_heads, T, head_dim)``."""
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
