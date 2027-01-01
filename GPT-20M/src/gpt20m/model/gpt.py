"""The full model: token IDs in, a score for every next token out.

::

    token IDs                          (B, T)
    token + position embeddings        (B, T, d_model)
    n_layers x Transformer block       (B, T, d_model)
    final layer norm                   (B, T, d_model)
    output head                        (B, T, vocab_size)   "logits"

``logits[b, t]`` scores every token as the one that follows position ``t``.
"""

import math

import torch
from torch import nn

from gpt20m.embeddings import GPTInputEmbedding
from gpt20m.model.block import TransformerBlock
from gpt20m.model.config import GPTConfig
from gpt20m.model.layers import LayerNorm


class GPT(nn.Module):
    """A decoder-only Transformer language model."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = GPTInputEmbedding(
            config.vocab_size,
            config.context_length,
            config.d_model,
            dropout=config.dropout,
        )
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layers)
        )
        self.final_norm = LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.apply(self._initialise)
        # Shrink the layers that add into the residual path, so the signal does
        # not grow with depth (the GPT-2 rule).
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        for name, parameter in self.named_parameters():
            if name.endswith(
                ("attention.output.weight", "feed_forward.layers.2.weight")
            ):
                nn.init.normal_(parameter, mean=0.0, std=residual_std)
        if config.tie_weights:
            # Both tables are (vocab_size, d_model): one copy saves 12.9M.
            self.head.weight = self.embedding.token_embedding.embedding.weight

    @staticmethod
    def _initialise(module: nn.Module) -> None:
        """Start weights small. PyTorch's embedding default (std 1) is too large."""
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return logits of shape ``(B, T, vocab_size)`` for ``(B, T)`` IDs."""
        if token_ids.ndim != 2:
            raise ValueError(
                f"token_ids must be (batch, tokens), got {token_ids.ndim}D."
            )
        x = self.embedding(token_ids)
        for block in self.blocks:
            x = block(x)
        logits: torch.Tensor = self.head(self.final_norm(x))
        return logits

    def parameter_count(self) -> int:
        """Number of trainable parameters. Shared tables are counted once."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
