"""Smoke tests verifying the gpt20m package layout and pytest configuration."""

import re

import pytest

import gpt20m


@pytest.mark.unit
def test_package_imports_and_exposes_version() -> None:
    """The top-level package should import cleanly and expose a semver version."""
    assert isinstance(gpt20m.__version__, str)
    assert re.fullmatch(r"\d+\.\d+\.\d+", gpt20m.__version__)


@pytest.mark.unit
def test_package_all_exports_version() -> None:
    """Public exports should explicitly include __version__."""
    assert "__version__" in gpt20m.__all__
