# GPT-20M

A GPT-style decoder-only Transformer of about **20 million parameters**, built
from scratch in PyTorch to learn how each part works. It follows Sebastian
Raschka's *Build a Large Language Model (From Scratch)*.

A separate GPT-124M project is planned. Keep the two independent.

**Current state:** the model, training, generation and evaluation are written
and tested (20,084,480 parameters). It has **not been trained** yet, which needs
a GPU. See [the roadmap](docs/roadmap.md).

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
python3 run.py smoke          # train a tiny model end to end (about a minute)
python3 run.py                # list the commands
```

`setup` creates `.venv` and picks the CPU or GPU build of PyTorch for you. The
other commands use `.venv` without activating it. The first tokenizer use
downloads the GPT-2 encoding, so it needs internet once.

## Training a real model

On a machine with a GPU. The first command downloads TinyStories, so check its
size and licence first.

```bash
python3 run.py prepare --hf roneneldan/TinyStories --out data/processed/tinystories
python3 run.py train --config configs/gpt20m.json --data data/processed/tinystories --out checkpoints/run1
python3 run.py evaluate --checkpoint checkpoints/run1/best.pt --data data/processed/tinystories/val.bin
python3 run.py generate --checkpoint checkpoints/run1/best.pt "Once upon a time"
```

Add `--resume` to the train command to continue a stopped run.

No GPU? Open [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) in Google
Colab.

## How it works

| Step | What happens | Shape | Code |
| --- | --- | --- | --- |
| 1 | Text to token IDs | `(tokens)` | `tokenizer/` |
| 2 | Input and target batches | `(batch, tokens)` | `data/` |
| 3 | Token and position vectors | `(batch, tokens, 256)` | `embeddings/` |
| 4 | 9 blocks: attention, then feed-forward | `(batch, tokens, 256)` | `model/`, `attention/` |
| 5 | Score every possible next token | `(batch, tokens, 50257)` | `model/` |
| 6 | Measure the error and update weights | one number | `training/` |
| 7 | Pick a token, add it, repeat | | `generation/` |

[The walkthrough](docs/how-it-works.md) follows real numbers through the steps.

## Layout

```text
src/gpt20m/
├── tokenizer/      text <-> token IDs
├── data/           preparing files, (inputs, targets) batches
├── embeddings/     token + position vectors
├── attention/      basic, causal and multi-head
├── model/          layers, Transformer block, GPT
├── training/       loss, optimizer, loop, checkpoints
├── generation/     writing text
├── evaluation/     loss, perplexity, accuracy
└── validation.py   shared argument checks
configs/            model and training settings
scripts/            command-line programs (used by run.py)
tests/              unit/ and integration/
data/ checkpoints/ logs/   local only (contents not in Git)
```

## Documentation

- [Detailed overview](docs/overview.md): every part, what and why (start here)
- [Specification](docs/specification.md): model and training settings
- [How it works](docs/how-it-works.md): walkthrough with real numbers
- [Environment](docs/environment.md): the machines used
- [Handoff](HANDOFF.md): where to pick up

## Roadmap

[docs/roadmap.md](docs/roadmap.md) lists every milestone and its status.
