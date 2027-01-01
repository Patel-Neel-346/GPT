"""Choosing where to run."""

import torch


def pick_device(requested: str = "auto") -> torch.device:
    """Return the requested device, or the best one available for ``"auto"``."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(device: torch.device) -> torch.dtype | None:
    """The 16-bit type to train in, or ``None`` for normal 32-bit.

    Newer NVIDIA GPUs have bfloat16. Older ones, such as the T4 in free Google
    Colab, are only fast with float16.
    """
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16
