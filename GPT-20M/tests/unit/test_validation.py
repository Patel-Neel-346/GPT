"""Tests for the shared argument checks."""

import pytest

from gpt20m.validation import require_positive_int


@pytest.mark.unit
@pytest.mark.parametrize("value", [1, 2, 50_257])
def test_accepts_positive_integers(value: int) -> None:
    require_positive_int("size", value)


@pytest.mark.unit
@pytest.mark.parametrize("value", [0, -1])
def test_rejects_numbers_below_one(value: int) -> None:
    with pytest.raises(ValueError, match="size must be >= 1"):
        require_positive_int("size", value)


@pytest.mark.unit
@pytest.mark.parametrize("value", [True, 1.5, "3", None], ids=repr)
def test_rejects_non_integers(value: object) -> None:
    with pytest.raises(TypeError, match="size must be an int"):
        require_positive_int("size", value)  # type: ignore[arg-type]
