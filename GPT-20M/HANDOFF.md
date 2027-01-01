# GPT-20M handoff

Where to pick up, on another computer or with another assistant.
As of 2027-01-01.

## State

- **Repository:** `https://github.com/Patel-Neel-346/GPT.git`
- **Branch `feat/final-model`:** complete code, from tokenizer to evaluation.
- **Branch `main`:** does not include that work yet.
- **Model:** 20,084,480 parameters. **Not trained yet.**
- **Checks:** 131 tests pass; ruff and mypy are clean (office PC, CPU).
- **Never run:** anything on a GPU, the Colab notebook, the TinyStories download.
- **Separate project:** `GPT-124M/` is planned. Keep the two independent.
- **Reference book:** Raschka, *Build a Large Language Model (From Scratch)*.

## Setup

```bash
git clone https://github.com/Patel-Neel-346/GPT.git
cd GPT/GPT-20M
git switch feat/final-model
python3 run.py setup     # on Windows: python
python3 run.py check
```

On the Windows laptop, `import datasets` was blocked by Application Control. If it
still is, prepare the data elsewhere and copy `train.bin` and `val.bin` over.

## Next steps

1. Trial run on Colab (`notebooks/train_colab.ipynb`): `LIMIT = 100000`,
   `RUN = "trial"`, and `max_steps` 1000 in `configs/gpt20m.json`.
2. Check that the loss falls and checkpoints appear on Drive.
3. Full run with the original settings.
4. Evaluate and read samples.
5. Instruction fine-tuning.

## Rules

- One component at a time, with tests.
- Run `python3 run.py check` before committing.
- Report real results only.
- Never commit datasets, checkpoints, logs or `.venv/`.
- Conventional commit messages.

## Read next

[overview](docs/overview.md), [roadmap](docs/roadmap.md),
[specification](docs/specification.md).
