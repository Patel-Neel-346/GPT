# GPT From Scratch

A monorepo containing independent educational and engineering projects for building GPT-style decoder-only Transformer language models from scratch.

Each model lives in its own self-contained folder with its own virtual environment, dependencies, tests, configs, and documentation.

## Projects

| Project | Folder | Status | Description |
| --- | --- | --- | --- |
| **GPT-20M** | [`GPT-20M/`](GPT-20M/) | In progress (Milestones 0–4 complete) | ~20M parameter GPT-style decoder-only Transformer built from scratch using Python, PyTorch, and `tiktoken`. |
| **GPT-124M** | `GPT-124M/` | Planned | Separate ~124M parameter project to be started independently after GPT-20M is complete. |

---

## Repository Layout

```text
GPT/
├── GPT-20M/      # Independent ~20M parameter LLM project
├── GPT-124M/     # (Planned) Independent ~124M parameter LLM project
└── README.md     # Monorepo overview and step-by-step guide
```

Do not mix code, environments, datasets, or checkpoints between projects.

---

## Step-by-Step Guide (For Anyone Reading This Repo)

### 1. Clone the repository

```powershell
git clone https://github.com/Patel-Neel-346/GPT.git
cd GPT
```

### 2. Pick a project and enter its folder

Each project is self-contained. Work inside its directory:

```powershell
cd GPT-20M
```

### 3. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**

```cmd
python -m venv .venv
.\.venv\Scripts\activate.bat
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

> **Note:** For GPU/CUDA support with PyTorch, install the matching PyTorch build from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/). Code in these projects is written to detect available hardware (`cuda`, `mps`, or `cpu`) dynamically and must not assume CUDA is present.

### 5. What this project currently has

**`GPT-20M/`** (Milestones 0–4 complete):

- **Package:** `src/gpt20m/`:
  - `tokenizer/` — `GPT2Tokenizer` wrapping `tiktoken`'s GPT-2 BPE encoding (`vocab_size = 50,257`, `<|endoftext|>` special token handling).
  - `data/` — `GPTDataset` sliding-window input-target pairs and `create_dataloader`.
  - `embeddings/` — `TokenEmbedding`, `PositionalEmbedding`, and `GPTInputEmbedding` using PyTorch `nn.Embedding`.
- **Config & metadata:** `pyproject.toml`, `requirements.txt`, `.gitignore`.
- **Tests:** 25 passing tests across `tests/unit/` (`test_package.py`, `test_tokenizer.py`, `test_dataset.py`, `test_embeddings.py`) and `tests/integration/` (`test_phase2_pipeline.py`).
- **Documentation:** `README.md`, `data/README.md`, and `docs/environment.md`.
- **Installed stack:** Python 3.12, PyTorch `2.6.0+cu124` (CUDA enabled), `tiktoken 0.14.0`, `datasets 5.2.0`, `pytest 9.2.0`, `ruff 0.17.8`.

*(Attention, Transformer blocks, GPT-20M architecture sizing, training loop, and text generation are upcoming milestones.)*

**`GPT-124M/`** (Planned):

- Not started yet. Will be created as an independent project folder after `GPT-20M` is complete.

### 6. How to run the project

Right now, `GPT-20M` is at Milestone 0, so there is no training or text-generation script to run yet. You can verify the package installation and import from inside `GPT-20M/`:

```powershell
python -c "import gpt20m; print(gpt20m.__version__)"
```

Expected output:

```text
0.1.0
```

As milestones are completed (tokenizer, dataset pipeline, pretraining, text generation, evaluation), their exact run commands will be documented here and in [GPT-20M/README.md](GPT-20M/README.md).

### 7. How to test and check code quality

Inside the project folder (e.g., `GPT-20M/`):

```powershell
# All tests (currently 2 smoke tests)
pytest -v

# Unit tests only
pytest -m unit -v

# Integration tests only
pytest -m integration -v

# Linting and formatting checks
ruff check src tests
ruff format --check src tests
```

### 8. Follow the project's own README and docs

- For **GPT-20M**, see [GPT-20M/README.md](GPT-20M/README.md) and [GPT-20M/docs/environment.md](GPT-20M/docs/environment.md).

---

## Development Principles

- Build one logical component at a time.
- Every component includes automated tests covering normal behavior, shapes/types, edge cases, and invalid inputs.
- Keep datasets, checkpoints, logs, and virtual environments out of Git.
- Use one conventional commit per logical component (e.g., `chore: ...`, `feat: ...`, `test: ...`, `docs: ...`).
