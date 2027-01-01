# GPT-20M

A ~20M parameter GPT-style decoder-only Transformer, built from scratch in
PyTorch. The purpose is learning: the owner should be able to read and explain
every line. Reference: Raschka, *Build a Large Language Model (From Scratch)*.

Current state and roadmap: `README.md`. How it works: `docs/how-it-works.md`.

## Commands (from `GPT-20M/`)

`python3 run.py check` runs lint, format check, type check and tests. Run
`python3 run.py` to list the other commands.

## Code

- Readable over clever. Type hints everywhere; docstrings that say why.
- State tensor shapes in docstrings.
- One responsibility per module. Shared argument checks go in `validation.py`.
- Never assume a GPU: pick `cuda`, `mps` or `cpu` at run time.

## Working

- One component at a time, tests first.
- Explain new ideas to the owner in plain words.
- Update the docs in the same change as the code.
- Commit only when the owner has approved. One conventional commit per component.

## Ask before

- Fixing the model's size (`d_model`, layers, heads, context length). This waits
  for milestone 9 and an exact parameter count.
- Adding a dependency, downloading a dataset, or starting a long training run.
- Changing a public API that already has tests.
- Touching anything for GPT-124M.

Never commit datasets, checkpoints, logs or `.venv/`.
