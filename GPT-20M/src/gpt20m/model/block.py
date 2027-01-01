"""One Transformer block: attention, then feed-forward."""

import torch
from torch import nn

from gpt20m.attention import MultiHeadAttention
from gpt20m.model.config import GPTConfig
from gpt20m.model.layers import FeedForward, LayerNorm


class TransformerBlock(nn.Module):
    """The repeating unit of a GPT.

    ::

        x = x + attention(norm(x))
        x = x + feed_forward(norm(x))

    The ``x +`` is a residual (shortcut) connection. Each layer only adds a
    change, and gradients have a direct path back, so deep stacks can train.
    Normalising before each layer ("pre-norm") is what GPT-2 does.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.attention_norm = LayerNorm(config.d_model)
        self.attention = MultiHeadAttention(
            config.d_model,
            config.n_heads,
            config.context_length,
            dropout=config.dropout,
        )
        self.feed_forward_norm = LayerNorm(config.d_model)
        self.feed_forward = FeedForward(config.d_model, config.ffn_dim, config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(B, T, d_model)`` to the same shape."""
        attended: torch.Tensor = x + self.attention(self.attention_norm(x))
        out: torch.Tensor = attended + self.feed_forward(
            self.feed_forward_norm(attended)
        )
        return out
