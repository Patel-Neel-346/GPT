"""The small building blocks used inside a Transformer block.

These are written out by hand to show what they do. Tests check them against
PyTorch's own versions.
"""

import math

import torch
from torch import nn


class LayerNorm(nn.Module):
    """Rescale each token vector to mean 0 and variance 1.

    This keeps values in a steady range through many layers. A learned ``scale``
    and ``shift`` let the model undo it where that helps.
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))
        self.shift = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        variance = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.scale * (x - mean) / torch.sqrt(variance + self.eps) + self.shift


class GELU(nn.Module):
    """A smooth version of ReLU, in the form GPT-2 uses.

    Without a non-linear step like this, stacked linear layers would collapse
    into a single linear layer.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inner = math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))
        return 0.5 * x * (1.0 + torch.tanh(inner))


class FeedForward(nn.Module):
    """Process each token on its own: widen, apply GELU, narrow again.

    Attention moves information between tokens; this layer works on it.
    """

    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(d_model, ffn_dim, bias=False),
            GELU(),
            nn.Linear(ffn_dim, d_model, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output: torch.Tensor = self.layers(x)
        return output
