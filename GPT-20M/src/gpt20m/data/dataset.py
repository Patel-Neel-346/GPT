"""Sliding-window dataset for causal next-token prediction."""

from collections.abc import Sequence

import torch
from torch.utils.data import DataLoader, Dataset


class GPTDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Creates input-target token pairs using a sliding window.

    For each window starting at ``start``:
    - ``input_ids``  = ``token_ids[start : start + context_length]``
    - ``target_ids`` = ``token_ids[start + 1 : start + context_length + 1]``

    Every target token is the immediate next token after the corresponding
    input token.
    """

    def __init__(
        self,
        token_ids: Sequence[int],
        context_length: int,
        stride: int | None = None,
    ) -> None:
        if isinstance(context_length, bool) or not isinstance(context_length, int):
            raise TypeError("context_length must be an int.")
        if context_length < 1:
            raise ValueError(f"context_length must be >= 1, got {context_length}.")

        if stride is None:
            stride = context_length
        if isinstance(stride, bool) or not isinstance(stride, int):
            raise TypeError("stride must be an int.")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}.")

        validated_tokens: list[int] = []
        for idx, tok in enumerate(token_ids):
            if isinstance(tok, bool) or not isinstance(tok, int):
                raise TypeError(
                    f"token_ids[{idx}] must be an int, got {type(tok).__name__}."
                )
            validated_tokens.append(tok)

        if len(validated_tokens) < context_length + 1:
            raise ValueError(
                f"Need at least context_length + 1 ({context_length + 1}) tokens, "
                f"got {len(validated_tokens)}."
            )

        self.context_length = context_length
        self.stride = stride
        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []

        # Stop strictly before len(tokens) - context_length so every window has a
        # full target_chunk shifted right by 1 token.
        for start in range(0, len(validated_tokens) - context_length, stride):
            input_chunk = validated_tokens[start : start + context_length]
            target_chunk = validated_tokens[start + 1 : start + context_length + 1]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self) -> int:
        """Return the number of sliding-window samples."""
        return len(self.input_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(input_ids, target_ids)`` for the given sample index."""
        return self.input_ids[index], self.target_ids[index]


def create_dataloader(
    token_ids: Sequence[int],
    *,
    context_length: int,
    stride: int | None = None,
    batch_size: int = 4,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Build a PyTorch ``DataLoader`` over a :class:`GPTDataset`.

    Args:
        token_ids: Flat sequence of integer token IDs.
        context_length: Number of tokens per training sequence.
        stride: Step size between consecutive windows (defaults to ``context_length``).
        batch_size: Number of sequences per batch.
        shuffle: Whether to shuffle samples each epoch.
        drop_last: Whether to drop the final incomplete batch.
        num_workers: Number of worker subprocesses for data loading.

    Returns:
        Configured ``DataLoader`` yielding ``(input_batch, target_batch)`` tensors.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an int.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int):
        raise TypeError("num_workers must be an int.")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}.")

    dataset = GPTDataset(
        token_ids=token_ids,
        context_length=context_length,
        stride=stride,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
