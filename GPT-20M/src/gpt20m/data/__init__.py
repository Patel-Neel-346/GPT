"""Dataset and DataLoader utilities for next-token prediction."""

from gpt20m.data.dataset import GPTDataset, create_dataloader

__all__ = ["GPTDataset", "create_dataloader"]
