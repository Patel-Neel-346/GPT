"""Causal self-attention: a token may only look at itself and earlier tokens.

A GPT learns to predict the next token. If a token could see later ones, it
would be reading the answer. So before softmax, every score for a later position
is set to minus infinity, which softmax turns into a weight of exactly 0::

    scores               weights
    [s  -inf -inf]       [1.0  0    0  ]
    [s   s   -inf]  ->   [0.3  0.7  0  ]
    [s   s    s  ]       [0.2  0.3  0.5]

Dropout then randomly zeroes some weights during training, so the model does not
lean too hard on any single token.
"""

import torch
from torch import nn

from gpt20m.attention.self_attention import SelfAttention
from gpt20m.validation import require_positive_int, require_probability


def causal_mask(length: int, device: torch.device | None = None) -> torch.Tensor:
    """Return a ``(length, length)`` bool tensor, True where looking is forbidden."""
    ones = torch.ones(length, length, dtype=torch.bool, device=device)
    return torch.triu(ones, diagonal=1)


class CausalSelfAttention(SelfAttention):
    """One attention head that cannot see the future.

    Args:
        embedding_dim: Size of each incoming token vector.
        attention_dim: Size of the query, key, value and output vectors.
        context_length: Longest sequence the layer accepts.
        dropout: Share of attention weights zeroed during training.
    """

    def __init__(
        self,
        embedding_dim: int,
        attention_dim: int,
        context_length: int,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__(embedding_dim, attention_dim)
        require_positive_int("context_length", context_length)
        require_probability("dropout", dropout)
        self.context_length = context_length
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, T, embedding_dim)`` to ``(B, T, attention_dim)``."""
        weights = self.dropout(self.attention_weights(x))
        output: torch.Tensor = weights @ self.value(x)
        return output

    def _mask_scores(self, scores: torch.Tensor) -> torch.Tensor:
        length = scores.shape[-1]
        if length > self.context_length:
            raise ValueError(
                f"Sequence length {length} exceeds context_length "
                f"{self.context_length}."
            )
        return scores.masked_fill(causal_mask(length, scores.device), float("-inf"))
