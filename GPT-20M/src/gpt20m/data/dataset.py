"""Training samples for next-token prediction.

A language model learns to guess the next token. Each sample is therefore two
windows over the same token stream, the second shifted one step to the right::

    tokens  : 10 11 12 13 14
    inputs  : 10 11 12 13
    targets :    11 12 13 14

So after seeing ``10`` the model should predict ``11``, after ``10 11`` it should
predict ``12``, and so on.
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from gpt20m.validation import require_positive_int

# Anything that holds a flat run of token IDs.
TokenIds = Sequence[int] | np.ndarray | torch.Tensor


def _as_token_array(token_ids: TokenIds) -> np.ndarray:
    """Return ``token_ids`` as a one-dimensional integer NumPy array.

    Arrays (including memory-mapped files) are used as they are, without a copy,
    so a large tokenized dataset can stay on disk.
    """
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.cpu().numpy()

    if isinstance(token_ids, np.ndarray):
        if not np.issubdtype(token_ids.dtype, np.integer):
            raise TypeError(f"token_ids must hold integers, got {token_ids.dtype}.")
        if token_ids.ndim != 1:
            raise ValueError(f"token_ids must be 1D, got {token_ids.ndim}D.")
        return token_ids

    # Plain Python sequences can mix types, so every element has to be checked.
    for index, token in enumerate(token_ids):
        if isinstance(token, bool) or not isinstance(token, int):
            raise TypeError(
                f"token_ids[{index}] must be an int, got {type(token).__name__}."
            )
    return np.asarray(token_ids, dtype=np.int64)


class GPTDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Sliding-window ``(inputs, targets)`` pairs over one token stream.

    Only the token stream is stored. Each pair is cut out when it is asked for.

    Args:
        token_ids: Flat list, NumPy array or tensor of token IDs.
        context_length: Number of tokens in each input window.
        stride: How far the window moves between samples. Defaults to
            ``context_length``, which gives windows that do not overlap.
    """

    def __init__(
        self,
        token_ids: TokenIds,
        context_length: int,
        stride: int | None = None,
    ) -> None:
        require_positive_int("context_length", context_length)
        stride = context_length if stride is None else stride
        require_positive_int("stride", stride)

        tokens = _as_token_array(token_ids)
        # One extra token is needed to be the target of the last input token.
        if len(tokens) < context_length + 1:
            raise ValueError(
                f"Need at least context_length + 1 ({context_length + 1}) tokens, "
                f"got {len(tokens)}."
            )

        self.context_length = context_length
        self.stride = stride
        self._tokens = tokens
        self._starts = range(0, len(tokens) - context_length, stride)

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self._starts)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(inputs, targets)``, each of shape ``(context_length,)``."""
        start = self._starts[index]
        # np.array copies, so editing a sample cannot change the stored stream.
        window = torch.from_numpy(
            np.array(
                self._tokens[start : start + self.context_length + 1], dtype=np.int64
            )
        )
        return window[:-1], window[1:]


def create_dataloader(
    token_ids: TokenIds,
    *,
    context_length: int,
    stride: int | None = None,
    batch_size: int = 4,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Group :class:`GPTDataset` samples into batches.

    Args:
        token_ids: Flat list, NumPy array or tensor of token IDs.
        context_length: Number of tokens in each input window.
        stride: Step between windows (defaults to ``context_length``).
        batch_size: Number of samples per batch.
        shuffle: Whether to reorder samples each epoch.
        drop_last: Whether to skip a final batch that is not full.
        num_workers: Number of background processes that load data.

    Returns:
        A ``DataLoader`` yielding ``(inputs, targets)``, each of shape
        ``(batch_size, context_length)``.

    Raises:
        ValueError: If the settings would produce no batches at all.
    """
    require_positive_int("batch_size", batch_size)
    if isinstance(num_workers, bool) or not isinstance(num_workers, int):
        raise TypeError("num_workers must be an int.")
    if num_workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {num_workers}.")

    dataset = GPTDataset(token_ids, context_length=context_length, stride=stride)
    if drop_last and len(dataset) < batch_size:
        raise ValueError(
            f"These settings give no batches: {len(dataset)} samples is fewer than "
            f"batch_size={batch_size} and drop_last=True."
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
