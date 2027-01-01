# Roadmap and status

This branch (`feat/final-model`) holds a complete reference implementation, to
compare your own step-by-step work against.

**Done** = code exists and is tested. **Not run** = the code is ready but needs
real data, a GPU or a trained model. **Not done** = nothing built.

## Phase 0: Foundation. Done

Structure, dependencies, lint, format, types, tests and commands (`run.py`).

## Phase 1: Fundamentals. Yours to study

[how-it-works.md](how-it-works.md) explains the pipeline. No code belongs here.

## Phase 2: Tokenizer, data, embeddings. Done

`tokenizer/`, `data/dataset.py`, `embeddings/`

## Phase 3: Transformer. Done

| Milestone | Where |
| --- | --- |
| 3.1 Self-attention | `attention/self_attention.py` |
| 3.2 Causal masking, 3.3 Attention dropout | `attention/causal_attention.py` |
| 3.4, 3.5 Multi-head attention | `attention/multi_head.py` |
| 3.6 Layer norm, 3.7 GELU, 3.8 Feed-forward | `model/layers.py` |
| 3.9 Residual connections, 3.10 Block | `model/block.py` |
| 3.11 Configuration | `model/config.py` |
| 3.12 to 3.15 Full model | `model/gpt.py` |
| 3.16 Parameter count: 20,084,480 | `tests/unit/test_model.py` |
| 3.17 Integration tests | `tests/integration/` |

## Phase 4: Training pipeline. Done (never run on a GPU)

`training/`: loss, AdamW, learning-rate schedule, gradient clipping and
accumulation, validation, logging, device choice, checkpoints and resume.

## Phase 5: Dataset engineering. Partly done

| Milestone | Status |
| --- | --- |
| 5.1 Formats, 5.5 Cleaning, 5.6 Exact duplicates, 5.7 Split, 5.8 Tokenizing | Done (`data/prepare.py`) |
| 5.9 Efficient loading, 5.10 Counts in `stats.json` | Done |
| 5.2 to 5.4 Explore, choose and inspect a dataset | Not done. TinyStories is a candidate |

## Phase 6: Pretraining

| Milestone | Status |
| --- | --- |
| 6.1 Configuration, 6.2 Baseline loss | Done |
| 6.3, 6.4 Small experiment, loss falls | Done on a tiny model (`run.py smoke`) |
| 6.5 to 6.10 Full run and its monitoring | Not run. GPU use is not logged, only peak memory |

## Phase 7: Generation. Done

Greedy, temperature, top-k, top-p, end-of-text, length limit, command line.

## Phase 8: Evaluation

| Milestone | Status |
| --- | --- |
| 8.1 to 8.3 Loss, perplexity, accuracy; 8.6 Repetition measure | Done (`evaluation/`) |
| 8.4, 8.5, 8.7 Prompts, analysis, comparing checkpoints | Not run |
| 8.8 Limitations | See below |

## Phase 9: Optimization and release

| Milestone | Status |
| --- | --- |
| 9.1 Config files, 9.2 Seeds, 9.8 Commands, 9.10 End-to-end tests | Done |
| 9.4 Memory: shared weights, accumulation | Done |
| 9.5 Mixed precision (bfloat16 or float16) | Written, not run (no GPU) |
| 9.3 Profiling, 9.6 Faster inference, 9.7 Packaging, 9.11 Release | Not done |
| 9.9 Documentation | Done for what exists |

## Phase 10: Instruction fine-tuning. Not done

Needed before the model can follow a question-and-answer format: a dataset of
examples, a fine-tuning script and its own checks. Start after Phase 8.

## Limitations

- No trained model yet, so nothing is known about output quality.
- Generation recomputes the whole sequence for each token (no key/value cache).
- Duplicate removal catches identical documents only.
- `batch_size` and other settings for a 4 GB GPU are estimates.
