# GPT From Scratch

A monorepo containing independent educational and engineering projects for building GPT-style decoder-only Transformer language models from scratch.

Each model lives in its own self-contained folder with its own virtual environment, dependencies, tests, configs, and documentation.

## Projects

| Project | Folder | Status | Description |
| --- | --- | --- | --- |
| **GPT-20M** | [`GPT-20M/`](GPT-20M/) | Code complete on `feat/final-model`, not yet trained | ~20M parameter GPT-style decoder-only Transformer built from scratch using Python, PyTorch, and `tiktoken`. |
| **GPT-124M** | `GPT-124M/` | Planned | Separate ~124M parameter project to be started independently after GPT-20M is complete. |

---

## Getting Started

```bash
git clone https://github.com/Patel-Neel-346/GPT.git
cd GPT/GPT-20M
```

The finished code is on the `feat/final-model` branch.

| Read | For |
| --- | --- |
| [Detailed overview](GPT-20M/docs/overview.md) | What everything is and why |
| [GPT-20M README](GPT-20M/README.md) | Setup and commands |
| [How it works](GPT-20M/docs/how-it-works.md) | One sentence followed step by step |
| [Specification](GPT-20M/docs/specification.md) | Model and training settings |
| [Roadmap](GPT-20M/docs/roadmap.md) | What is done and what is not |
| [Handoff](GPT-20M/HANDOFF.md) | Where to pick up |

Each project keeps its own code, environment, datasets and checkpoints.

---

## Development Principles

- Build one logical component at a time.
- Every component includes automated tests covering normal behavior, shapes/types, edge cases, and invalid inputs.
- Keep datasets, checkpoints, logs, and virtual environments out of Git.
- Use one conventional commit per logical component (e.g., `chore: ...`, `feat: ...`, `test: ...`, `docs: ...`).
