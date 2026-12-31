# GPT-20M

An educational and engineering project to build a GPT-style decoder-only Transformer language model with approximately **20 million trainable parameters** from scratch.

> **Project scope:** This directory is strictly for **GPT-20M**. A separate **GPT-124M** directory will live alongside it in the parent repository after GPT-20M is complete; keep the two projects independent.

## Project Structure

```text
GPT-20M/
├── configs/             # Model and training configuration files (added in later milestones)
├── data/
│   ├── raw/             # Downloaded raw datasets (gitignored)
│   ├── processed/       # Tokenized/processed datasets (gitignored)
│   └── README.md
├── checkpoints/         # Saved model checkpoints (gitignored)
├── logs/                # Training and evaluation logs (gitignored)
├── src/
│   └── gpt20m/
│       └── __init__.py  # Package root; submodules added one milestone at a time
├── tests/
│   ├── unit/            # Fast isolated unit tests
│   ├── integration/     # Cross-component integration tests
│   └── fixtures/        # Small synthetic test fixtures
├── scripts/             # CLI utilities and experiment scripts
├── docs/
│   └── environment.md   # Recorded hardware and toolchain details
├── pyproject.toml       # Project metadata, dependencies, pytest & ruff config
├── requirements.txt     # Flat dependency list mirroring pyproject.toml
├── .gitignore
└── README.md
```

Empty submodule directories under `src/gpt20m/` (`data/`, `tokenizer/`, `embeddings/`, `model/`, `training/`, `generation/`, `evaluation/`) are intentionally deferred until their respective milestones are implemented.

## Environment Setup

See [docs/environment.md](docs/environment.md) for the recorded hardware and software snapshot.

### 1. Activate the virtual environment

**PowerShell (Windows):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Command Prompt (Windows):**

```cmd
.\.venv\Scripts\activate.bat
```

### 2. Install the package and dev tools

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

*(Note: For CUDA-enabled PyTorch on Windows, you may choose the matching wheel index from https://pytorch.org/get-started/locally/ before running the editable install. Code must not assume CUDA is available.)*

## Running Tests & Quality Checks

### Run all tests

```powershell
pytest
```

### Run unit tests only

```powershell
pytest -m unit
```

### Run integration tests only

```powershell
pytest -m integration
```

### Linting and formatting checks

```powershell
ruff check src tests
ruff format --check src tests
```

## Development Roadmap

| Milestone | Component | Status |
| --- | --- | --- |
| 0 | Project initialization | Complete |
| 1 | Tokenizer (`tiktoken` GPT-2, vocab 50,257) | Complete |
| 2 | Dataset pipeline | Complete |
| 3 | Token embeddings | Complete |
| 4 | Positional embeddings | Complete |
| 5 | Attention | Pending |
| 6 | Causal attention | Pending |
| 7 | Multi-head attention | Pending |
| 8 | Transformer blocks | Pending |
| 9 | GPT-20M architecture & parameter count | Pending |
| 10 | Training pipeline | Pending |
| 11 | Pretraining | Pending |
| 12 | Text generation | Pending |
| 13 | Evaluation & checkpoints | Pending |

## Git Workflow

- One logical component per commit.
- Use conventional commit messages (e.g., `chore: initialize GPT-20M project structure`, `feat: add GPT-2 tokenizer integration`).
- All relevant tests and quality checks must pass before committing.
- Never commit datasets, checkpoints, logs, or virtual environments.
