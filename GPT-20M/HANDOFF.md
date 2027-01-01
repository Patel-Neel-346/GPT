# GPT-20M Handoff Guide

This document summarizes the exact state of **GPT-20M** as of `2027-01-01` so development can continue seamlessly on another PC or with another AI assistant.

---

## Branch `feat/final-model`

This branch has a full reference implementation of milestones 0 to 13 as code.
No full training has been run. [docs/roadmap.md](docs/roadmap.md) is the current
status; the sections below describe the project up to milestone 5.

---

## 1. Repository & Project Scope

- **GitHub repo:** `https://github.com/Patel-Neel-346/GPT.git`
- **Branch:** `main`
- **Monorepo root:** `GPT/`
  - `GPT-20M/` — current active project (~20M parameter GPT-style decoder-only Transformer from scratch).
  - `GPT-124M/` — planned future project (not started). **Keep both projects completely independent.**
- **Reference book:** *Build a Large Language Model (From Scratch)* by Sebastian Raschka.

---

## 2. What Has Been Completed (Milestones 0–5)

| Milestone | Component | Status | Key Files |
| --- | --- | --- | --- |
| 0 | Project initialization | Complete | `pyproject.toml`, `requirements.txt`, `.gitignore`, `README.md`, `docs/environment.md`, `data/README.md`, `tests/unit/test_package.py` |
| 1 | Tokenizer (`tiktoken` GPT-2, 50,257 vocab) | Complete | `src/gpt20m/tokenizer/gpt2_tokenizer.py`, `tests/unit/test_tokenizer.py` |
| 2 | Sliding-window dataset & DataLoader | Complete | `src/gpt20m/data/dataset.py`, `tests/unit/test_dataset.py` |
| 3 | Token embeddings (`nn.Embedding`) | Complete | `src/gpt20m/embeddings/embeddings.py`, `tests/unit/test_embeddings.py` |
| 4 | Learned absolute positional embeddings + combined input layer | Complete | `src/gpt20m/embeddings/embeddings.py`, `tests/unit/test_embeddings.py`, `tests/integration/test_phase2_pipeline.py` |
| 5 | Basic self-attention (single head, no mask) | Complete | `src/gpt20m/attention/self_attention.py`, `tests/unit/test_self_attention.py` |

### Implemented Public APIs

1. **`gpt20m`** (`src/gpt20m/__init__.py`)
   - `__version__ = "0.1.0"`
2. **`gpt20m.tokenizer`** (`src/gpt20m/tokenizer/gpt2_tokenizer.py`)
   - Constants: `DEFAULT_ENCODING_NAME = "gpt2"`, `ENDOFTEXT_TOKEN = "<|endoftext|>"`, `VOCAB_SIZE = 50_257`
   - `GPT2Tokenizer(encoding_name="gpt2")`:
     - Properties: `encoding_name`, `vocab_size`, `eot_token_id` (`50256`)
     - `encode(text, *, allow_special=False) -> list[int]`
     - `decode(token_ids) -> str`
     - `encode_documents(documents, *, add_eot=True, allow_special=False) -> list[int]` (raises `TypeError` for a single string)
3. **`gpt20m.data`** (`src/gpt20m/data/dataset.py`)
   - `token_ids` may be a list, NumPy array (including memory-mapped) or tensor.
   - `create_dataloader` raises `ValueError` if the settings give no batches.
   - `GPTDataset(token_ids, context_length, stride=None)` — returns `(input_ids, target_ids)` with `dtype=torch.long`, `target_ids` shifted right by 1.
   - `create_dataloader(token_ids, *, context_length, stride=None, batch_size=4, shuffle=True, drop_last=True, num_workers=0)`
4. **`gpt20m.embeddings`** (`src/gpt20m/embeddings/embeddings.py`)
   - `TokenEmbedding(vocab_size, embedding_dim)` — wraps `nn.Embedding`; validates dtype, shape (1D/2D), non-empty, and token ID range `[0, vocab_size)`.
   - `PositionalEmbedding(context_length, embedding_dim)` — learned absolute positions via `nn.Embedding`; returns `(seq_length, embedding_dim)`.
   - `GPTInputEmbedding(vocab_size, context_length, embedding_dim, *, dropout=0.0)` — returns `dropout(token_emb + pos_emb)`. Uses randomly initialized trainable weights (no pretrained embedding model).

5. **`gpt20m.attention`** (`src/gpt20m/attention/self_attention.py`)
   - `SelfAttention(embedding_dim, attention_dim)`: Q, K, V projections without bias; `(B, T, embedding_dim) -> (B, T, attention_dim)`.
   - `attention_weights(x)` returns `(B, T, T)`.

### Current Verification Status

- **Tests:** `82 passed, 0 failed` (`pytest`) — unit tests for package, validation, tokenizer, dataset, embeddings and self-attention, plus integration tests running from text through to self-attention.
- **Lint, format, types:** `ruff check`, `ruff format --check` and `mypy` (strict) are clean.
- **Datasets downloaded:** **None.** Zero `load_dataset(...)` calls exist in the codebase. Only small synthetic text samples are used in tests.

---

## 3. Environment Notes (Original PC)

The office PC (Linux, no GPU) is recorded in [docs/environment.md](docs/environment.md).

- **Python:** `3.12.10`
- **Core packages installed in `.venv`:**
  - `torch 2.6.0+cu124` (note: the 2.5 GB download was the PyTorch CUDA 12.4 wheel, **not** a dataset)
  - `tiktoken 0.14.0`
  - `datasets 5.2.0`
  - `pytest 9.2.0`
  - `ruff 0.17.8`
- **Hardware on original PC:** Intel i5-11400H, 32 GB RAM, NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB VRAM).
- **Known limitation on original PC:** Importing `datasets` raised `ImportError` because Windows Application Control blocked `pyarrow._dataset`'s DLL. This does **not** affect `torch`, `tiktoken`, or any Phase 2 code. On the new PC, test `python -c "import datasets"` to verify.

---

## 4. Setup on the New PC

```bash
git clone https://github.com/Patel-Neel-346/GPT.git
cd GPT/GPT-20M

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate

python -m pip install --upgrade pip
# Install PyTorch matching your GPU (CUDA) or CPU from https://pytorch.org/get-started/locally/
pip install -e ".[dev]"

# Verify setup
pytest -v
ruff check src tests
ruff format --check src tests
```

---

## 5. Git History

See `git log --oneline`.

---

## 6. What Needs To Be Done Next

| Milestone | Component | Notes / Verification |
| --- | --- | --- |
| **6 (Next)** | Causal attention | Future-token causal masking tests (verify no leakage from future positions) |
| 7 | Multi-head attention | Head splitting/merging, projection dimensions, output shapes, gradients |
| 8 | Transformer block | LayerNorm/RMSNorm, MLP/FFN, residual connections, dropout, integration tests |
| 9 | GPT-20M architecture | **Calculate exact parameter count first** before locking in `d_model`, `n_layers`, `n_heads`, `context_length`, `ffn_dim`, bias, and weight tying (~20M trainable params with `vocab_size=50,257`) |
| 10 | Training pipeline | Cross-entropy loss, gradient clipping, optimizer (AdamW), LR schedule, dynamic device detection (`cuda`/`mps`/`cpu`) |
| 11 | Pretraining | Select & download dataset (recommended candidate: `roneneldan/TinyStories`), track train/val loss & metrics |
| 12 | Text generation | Autoregressive decoding (greedy, temperature, top-k) |
| 13 | Evaluation & checkpoints | Save/load checkpoints, validation perplexity, evaluation scripts |

---

## 7. Engineering Rules for Continuing Development

1. **One logical component at a time** — do not generate the entire GPT model in one step.
2. **Do not finalize GPT-20M dimensions arbitrarily** — compute exact parameter count in Milestone 9 first (especially because `50,257 * d_model` dominates the budget).
3. **Comprehensive pytest tests for every component** — normal behavior, shapes/dtypes, boundary cases, invalid inputs, error handling, reproducibility, gradient flow.
4. **Never fabricate test results** — run `pytest` and `ruff` checks before committing.
5. **Clear conventional commits** — one commit per logical component, with a clear title and brief body explaining *what* and *why* (including tensor shapes/math when relevant).
6. **Readable, educational code** — type hints, docstrings, and concise inline comments explaining non-obvious decisions.
7. **Dynamic device detection** — never assume CUDA is available.
8. **Keep artifacts out of Git** — never commit datasets, checkpoints, logs, or `.venv/`.
9. **Keep `GPT-20M/` independent from future `GPT-124M/`.**

---

## 8. Suggested Prompt to Give the Next AI

> Read `GPT-20M/HANDOFF.md` and `GPT-20M/README.md`. Verify the current tests and `ruff` checks pass. Then implement **Milestone 6 (Causal Attention)** following all engineering rules, with clear docstrings/comments, unit tests covering math/shapes/edge cases/gradients, and a focused conventional Git commit. Do not modify or finalize the full GPT-20M architecture dimensions yet.
