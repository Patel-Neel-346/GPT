# GPT-20M

A GPT-style decoder-only Transformer of about **20 million parameters**, built
from scratch in PyTorch to learn how each part works. It follows Sebastian
Raschka's *Build a Large Language Model (From Scratch)*.

A separate GPT-124M project is planned. Keep the two independent.

**Current state:** tokenizer, dataset, embeddings and basic self-attention are done. Causal
attention is next.
The model cannot be trained or generate text yet.

## Commands

Run from this folder. Python 3.11 or newer is needed. On Windows, type `python`
instead of `python3`.

```bash
python3 run.py setup          # first time on a machine
python3 run.py test           # all tests
python3 run.py unit           # unit tests only
python3 run.py integration    # integration tests only
python3 run.py demo           # watch a sentence go through the model
python3 run.py check          # lint, format, types and tests (before a commit)
python3 run.py format         # tidy the code
python3 run.py                # list the commands
```

`setup` creates `.venv` and picks the CPU or GPU build of PyTorch for you. The
other commands use `.venv` without activating it. The first tokenizer use
downloads the GPT-2 encoding, so it needs internet once.

## How it works

What happens to a sentence today:

| Step | What happens | Example | Code |
| --- | --- | --- | --- |
| 1 | Input text | `"The cat sat on the mat."` | |
| 2 | Tokenize | `[464, 3797, 3332, 319, 262, 2603, 13]` | `tokenizer/` |
| 3 | Cut into input and target windows | `The cat sat on` → `cat sat on the` | `data/` |
| 4 | Stack into a batch | shape `(batch, tokens)` | `data/` |
| 5 | Look up a vector for each token | `(batch, tokens, dim)` | `embeddings/` |
| 6 | Add a vector for each position | same shape | `embeddings/` |
| 7 | Self-attention (no causal mask yet) | `(batch, tokens, attention_dim)` | `attention/` |

[The full walkthrough](docs/how-it-works.md) follows real numbers through every
step.

## Layout

```text
src/gpt20m/
├── tokenizer/      text <-> token IDs
├── data/           (inputs, targets) batches
├── embeddings/     token + position vectors
├── attention/      tokens gather information from each other
└── validation.py   shared argument checks
tests/unit/         one file per module
tests/integration/  modules working together
run.py              short commands
scripts/            runnable examples
docs/               how it works, machine details
data/ checkpoints/ logs/ configs/   for later milestones (contents not in Git)
```

## Documentation

- [How it works](docs/how-it-works.md): the full walkthrough
- [Environment](docs/environment.md): the machines used
- [Handoff](HANDOFF.md): where to pick up

## Roadmap

| Milestone | Component | Status |
| --- | --- | --- |
| 0 | Project setup | Done |
| 1 | Tokenizer | Done |
| 2 | Dataset pipeline | Done |
| 3 | Token embeddings | Done |
| 4 | Positional embeddings | Done |
| 5 | Self-attention | Done |
| 6 | Causal attention | Next |
| 7 | Multi-head attention | |
| 8 | Transformer block (with feed-forward network) | |
| 9 | Full model and parameter count | |
| 10 | Training loop | |
| 11 | Pretraining | |
| 12 | Text generation | |
| 13 | Evaluation and checkpoints | |
