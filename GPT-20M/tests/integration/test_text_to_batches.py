"""Tokenizer and dataset working together on real text."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gpt20m.data import GPTDataset
from gpt20m.tokenizer import GPT2Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.integration
def test_targets_read_as_the_inputs_moved_one_token_ahead() -> None:
    tokenizer = GPT2Tokenizer()
    dataset = GPTDataset(tokenizer.encode("The cat sat on the mat."), context_length=4)

    inputs, targets = dataset[0]

    assert tokenizer.decode(inputs.tolist()) == "The cat sat on"
    assert tokenizer.decode(targets.tolist()) == " cat sat on the"


@pytest.mark.integration
def test_tokens_survive_a_trip_through_a_file(tmp_path: Path) -> None:
    tokenizer = GPT2Tokenizer()
    ids = tokenizer.encode_documents(["First story.", "Second story."])
    path = tmp_path / "tokens.bin"
    # uint16 is enough: every GPT-2 token ID is below 65,536.
    np.array(ids, dtype=np.uint16).tofile(path)

    stored = np.memmap(path, dtype=np.uint16, mode="r")
    dataset = GPTDataset(stored, context_length=len(ids) - 1)
    inputs, targets = dataset[0]

    assert [*inputs.tolist(), targets[-1].item()] == ids


@pytest.mark.integration
def test_demo_script_runs() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/demo_pipeline.py"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert "(2, 4, 256)" in result.stdout
