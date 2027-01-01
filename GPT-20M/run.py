#!/usr/bin/env python3
"""Short commands for this project, like ``npm run``.

    python3 run.py            list the commands
    python3 run.py test       run one (on Windows: python run.py test)

Extra arguments are passed on: ``python3 run.py test -k embedding``.
There is no need to activate ``.venv`` first.
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BIN = "Scripts" if os.name == "nt" else "bin"
PYTHON = ROOT / ".venv" / BIN / ("python.exe" if os.name == "nt" else "python")
CODE = ["src", "tests", "scripts", "run.py"]

# Each command is a list of steps; each step is the arguments given to Python.
COMMANDS: dict[str, tuple[str, list[list[str]]]] = {
    "test": ("Run all tests", [["-m", "pytest"]]),
    "unit": ("Run unit tests only", [["-m", "pytest", "-m", "unit"]]),
    "integration": (
        "Run integration tests only",
        [["-m", "pytest", "-m", "integration"]],
    ),
    "demo": (
        "Show one sentence going through the model",
        [["scripts/demo_pipeline.py"]],
    ),
    "smoke": (
        "Train a tiny model end to end (about a minute)",
        [["scripts/smoke_run.py"]],
    ),
    "prepare": ("Make token files (add --help)", [["scripts/prepare_data.py"]]),
    "train": ("Train a model (add --help)", [["scripts/train.py"]]),
    "generate": ("Write text (add --help)", [["scripts/generate.py"]]),
    "evaluate": ("Score a checkpoint (add --help)", [["scripts/evaluate.py"]]),
    "format": (
        "Tidy the code automatically",
        [["-m", "ruff", "check", "--fix", *CODE], ["-m", "ruff", "format", *CODE]],
    ),
    "check": (
        "Lint, format check, type check and tests (before a commit)",
        [
            ["-m", "ruff", "check", *CODE],
            ["-m", "ruff", "format", "--check", *CODE],
            ["-m", "mypy"],
            ["-m", "pytest"],
        ],
    ),
}


def run(command: list[str]) -> None:
    """Run a command from the project folder and stop if it fails."""
    code = subprocess.run(command, cwd=ROOT).returncode
    if code != 0:
        sys.exit(code)


def setup() -> None:
    """Create ``.venv`` and install PyTorch and the project into it."""
    if not PYTHON.exists():
        run([sys.executable, "-m", "venv", ".venv"])
    pip = [str(PYTHON), "-m", "pip", "install"]
    run([*pip, "--upgrade", "pip"])

    torch = [*pip, "torch"]
    has_nvidia = shutil.which("nvidia-smi") is not None
    if platform.system() != "Darwin" and not has_nvidia:
        torch += ["--index-url", "https://download.pytorch.org/whl/cpu"]
    elif platform.system() == "Windows":
        # The default Windows download has no GPU support.
        torch += ["--index-url", "https://download.pytorch.org/whl/cu124"]
    run(torch)

    run([*pip, "-e", ".[dev]"])
    print("\nSetup done. Try: python3 run.py test")


def show_help() -> None:
    print("Usage: python3 run.py <command>\n")
    print(f"  {'setup':<13}Install everything (first time on a machine)")
    for name, (description, _) in COMMANDS.items():
        print(f"  {name:<13}{description}")


def main() -> None:
    name, *extra = sys.argv[1:] or ["help"]
    if name == "setup":
        setup()
        return
    if name not in COMMANDS:
        show_help()
        sys.exit(0 if name == "help" else 1)
    if not PYTHON.exists():
        sys.exit("No .venv yet. Run this first: python3 run.py setup")

    steps = COMMANDS[name][1]
    for index, step in enumerate(steps):
        # Extra arguments only make sense for a single-step command.
        run([str(PYTHON), *step, *(extra if len(steps) == 1 else [])])
        if len(steps) > 1:
            print(f"-- step {index + 1}/{len(steps)} ok", flush=True)


if __name__ == "__main__":
    main()
