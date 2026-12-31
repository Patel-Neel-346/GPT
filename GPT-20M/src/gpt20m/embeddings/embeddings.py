"""Token and learned absolute positional embeddings using PyTorch nn.Embedding."""

import torch
from torch import nn


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")


class TokenEmbedding(nn.Module):
    """Maps integer token IDs to dense vectors via ``nn.Embedding``."""

    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        _validate_positive_int("vocab_size", vocab_size)
        _validate_positive_int("embedding_dim", embedding_dim)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Look up token embeddings for a 1D or 2D tensor of token IDs.

        Args:
            token_ids: Integer tensor of shape ``(seq_len,)`` or
                ``(batch_size, seq_len)`` with values in ``[0, vocab_size)``.

        Returns:
            Float tensor of shape ``(*token_ids.shape, embedding_dim)``.
        """
        if not isinstance(token_ids, torch.Tensor):
            raise TypeError(
                f"token_ids must be a torch.Tensor, got {type(token_ids).__name__}."
            )
        if token_ids.dtype not in (torch.int64, torch.int32):
            raise TypeError(
                f"token_ids must have integer dtype (int32/int64), "
                f"got {token_ids.dtype}."
            )
        if token_ids.ndim not in (1, 2):
            raise ValueError(
                f"token_ids must be 1D or 2D, got {token_ids.ndim}D tensor."
            )
        if token_ids.numel() == 0:
            raise ValueError("token_ids must not be empty.")
        if token_ids.min().item() < 0 or token_ids.max().item() >= self.vocab_size:
            raise ValueError(f"token_ids values must be in [0, {self.vocab_size}).")

        return self.embedding(token_ids)


class PositionalEmbedding(nn.Module):
    """Learned absolute positional embeddings via ``nn.Embedding``."""

    def __init__(self, context_length: int, embedding_dim: int) -> None:
        super().__init__()
        _validate_positive_int("context_length", context_length)
        _validate_positive_int("embedding_dim", embedding_dim)
        self.context_length = context_length
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(
            num_embeddings=context_length,
            embedding_dim=embedding_dim,
        )

    def forward(self, seq_length: int) -> torch.Tensor:
        """Return positional embeddings for positions ``0 .. seq_length - 1``.

        Args:
            seq_length: Sequence length in ``[1, context_length]``.

        Returns:
            Float tensor of shape ``(seq_length, embedding_dim)``.
        """
        _validate_positive_int("seq_length", seq_length)
        if seq_length > self.context_length:
            raise ValueError(
                f"seq_length ({seq_length}) exceeds context_length "
                f"({self.context_length})."
            )

        positions = torch.arange(
            seq_length,
            device=self.embedding.weight.device,
            dtype=torch.long,
        )
        return self.embedding(positions)


class GPTInputEmbedding(nn.Module):
    """Combines token embeddings and learned absolute positional embeddings.

    Computes ``dropout(token_embedding(token_ids) + positional_embedding(seq_len))``.
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        embedding_dim: int,
        *,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        self.token_embedding = TokenEmbedding(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
        )
        self.positional_embedding = PositionalEmbedding(
            context_length=context_length,
            embedding_dim=embedding_dim,
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Compute combined token and positional embeddings.

        Args:
            token_ids: Integer tensor of shape ``(seq_len,)`` or
                ``(batch_size, seq_len)``.

        Returns:
            Float tensor of shape ``(*token_ids.shape, embedding_dim)``.
        """
        tok_emb = self.token_embedding(token_ids)
        seq_length = token_ids.shape[-1]
        pos_emb = self.positional_embedding(seq_length)
        # pos_emb has shape (seq_length, embedding_dim) and broadcasts cleanly
        # over both 1D (seq_length, D) and 2D (batch_size, seq_length, D) inputs.
        return self.dropout(tok_emb + pos_emb)
