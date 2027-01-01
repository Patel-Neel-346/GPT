"""The command-line scripts, run the way a person would run them."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def run(script: str, *args: object) -> str:
    result = subprocess.run(
        [sys.executable, f"scripts/{script}", *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.integration
def test_prepare_train_resume_evaluate_generate(tmp_path: Path) -> None:
    text = tmp_path / "text.txt"
    text.write_text("\n\n".join(f"Robot {i} likes to read." for i in range(80)))
    config = {
        "model": {"context_length": 8, "d_model": 16, "n_heads": 2, "n_layers": 1},
        "training": {"max_steps": 2, "batch_size": 2, "eval_batches": 1},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    train = (
        "train.py",
        "--config",
        tmp_path / "config.json",
        "--data",
        tmp_path / "data",
        "--out",
        tmp_path / "run",
        "--device",
        "cpu",
    )

    run("prepare_data.py", "--files", text, "--out", tmp_path / "data")
    assert "parameters on cpu" in run(*train)
    assert "validation loss at step 2" in run(*train, "--resume")
    checkpoint = tmp_path / "run" / "last.pt"
    report = run(
        "evaluate.py", "--checkpoint", checkpoint, "--data", tmp_path / "data/val.bin"
    )
    assert "perplexity" in json.loads(report)
    story = run(
        "generate.py", "--checkpoint", checkpoint, "--max-new-tokens", 5, "Robot"
    )
    assert story.startswith("Robot")
