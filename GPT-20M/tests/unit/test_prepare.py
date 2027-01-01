"""Tests for turning documents into token files."""

import json
from pathlib import Path

import pytest

from gpt20m.data import prepare_dataset
from gpt20m.data.prepare import clean_text, open_tokens
from gpt20m.tokenizer import GPT2Tokenizer

DOCUMENTS = [f"Story number {i} is about a small robot." for i in range(50)]


@pytest.mark.unit
def test_clean_text() -> None:
    assert clean_text("  a\r\nb\x00  ") == "a\nb"


@pytest.mark.unit
def test_removes_empty_and_repeated_documents(tmp_path: Path) -> None:
    stats = prepare_dataset([*DOCUMENTS, DOCUMENTS[0], "   "], tmp_path)

    assert (stats["documents"], stats["duplicates"], stats["empty"]) == (50, 1, 1)
    assert json.loads((tmp_path / "stats.json").read_text()) == stats


@pytest.mark.unit
def test_splits_are_separate_and_repeatable(tmp_path: Path) -> None:
    tokenizer = GPT2Tokenizer()
    prepare_dataset(DOCUMENTS, tmp_path / "a", val_fraction=0.2)
    prepare_dataset(DOCUMENTS[::-1], tmp_path / "b", val_fraction=0.2)

    def stories(folder: str, split: str) -> set[str]:
        ids = open_tokens(tmp_path / folder / f"{split}.bin").tolist()
        return set(tokenizer.decode(ids).split("<|endoftext|>")) - {""}

    train, val = stories("a", "train"), stories("a", "val")
    assert train and val and not train & val
    assert train | val == set(DOCUMENTS)
    assert val == stories("b", "val")  # order of input does not matter


@pytest.mark.unit
def test_open_tokens_rejects_an_empty_file(tmp_path: Path) -> None:
    (tmp_path / "x.bin").touch()

    with pytest.raises(ValueError, match="empty"):
        open_tokens(tmp_path / "x.bin")
