"""Small argument checks shared by the GPT-20M modules."""


def require_positive_int(name: str, value: int) -> None:
    """Raise unless ``value`` is an integer of at least 1.

    ``bool`` is rejected explicitly: Python treats ``True`` as the integer 1,
    which would otherwise hide a mistake in the caller.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")


def require_probability(name: str, value: float) -> None:
    """Raise unless ``value`` is at least 0 and below 1."""
    if not 0.0 <= value < 1.0:
        raise ValueError(f"{name} must be in [0.0, 1.0), got {value}.")
