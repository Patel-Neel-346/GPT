# GPT-20M specification

## Model

| Setting | Value |
| --- | --- |
| Type | Decoder-only Transformer (GPT style) |
| Task | Predict the next token |
| Parameters | 20,084,480 (about 80 MB as 32-bit numbers) |
| Vocabulary | 50,257 (GPT-2 byte pair encoding, from `tiktoken`) |
| Context length | 512 tokens |
| Vector size (`d_model`) | 256 |
| Transformer blocks | 9 |
| Attention heads | 8, each of size 32 |
| Feed-forward size | 1024 |
| Position information | Learned position embeddings |
| Attention | Causal, multi-head |
| Normalization | LayerNorm before each sub-layer, and one at the end |
| Activation | GELU (GPT-2 tanh form) |
| Bias terms | None in linear layers |
| Output layer | Shares weights with the token embedding |
| Dropout | 0.1 |
| Starting weights | Normal, std 0.02; smaller for layers feeding shortcuts |

## Parameters by part

| Part | Parameters |
| --- | --- |
| Token embedding and output layer | 12,865,792 |
| Position embedding | 131,072 |
| 9 blocks x 787,456 | 7,087,104 |
| Final norm | 512 |

## Training (planned, in `configs/gpt20m.json`)

| Setting | Value |
| --- | --- |
| Loss | Cross-entropy |
| Optimizer | AdamW, betas 0.9 and 0.95 |
| Weight decay | 0.1, on weight matrices only |
| Learning rate | Warm up to 0.0006 over 1,000 steps, cosine down to 0.00006 |
| Steps | 20,000 |
| Batch | 8, added over 8 passes (64 in effect) |
| Tokens seen | About 655 million |
| Gradient clipping | 1.0 |
| Validation and checkpoint | Every 500 steps |
| Precision | bfloat16, or float16 on older GPUs such as the T4 |
| Seed | 1337 |
| Dataset | TinyStories (proposed) |

## Built, step by step

| Step | What | Code in `src/gpt20m/` |
| --- | --- | --- |
| 1 | Tokenizer | `tokenizer/` |
| 2 | Data cleaning, duplicates, split, token files | `data/prepare.py` |
| 3 | Input and target windows, batches | `data/dataset.py` |
| 4 | Token and position embeddings | `embeddings/` |
| 5 | Self-attention | `attention/self_attention.py` |
| 6 | Causal mask and attention dropout | `attention/causal_attention.py` |
| 7 | Multi-head attention | `attention/multi_head.py` |
| 8 | LayerNorm, GELU, feed-forward | `model/layers.py` |
| 9 | Transformer block with shortcuts | `model/block.py` |
| 10 | Full model | `model/gpt.py` |
| 11 | Loss, optimizer, training loop, checkpoints | `training/` |
| 12 | Text generation | `generation/` |
| 13 | Loss, perplexity, accuracy, repetition | `evaluation/` |

Steps 5 and 6 are for learning. The model itself uses step 7.

## Generation defaults (`scripts/generate.py`)

| Setting | Value |
| --- | --- |
| New tokens | 100 |
| Temperature | 0.8 |
| Top-k | 50 |
| Top-p | Off |

## Software

Python 3.11 or newer, PyTorch, NumPy, `tiktoken`, Hugging Face `datasets`.
Checks: pytest, ruff, mypy.
