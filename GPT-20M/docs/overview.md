# GPT-20M: detailed overview

Everything in this project: what it is, what it uses, how each part works and
why. For worked numbers see [how-it-works.md](how-it-works.md), for settings see
[specification.md](specification.md), and for status see [roadmap.md](roadmap.md).

## 1. What this is

A small language model of the GPT kind, written from scratch in PyTorch, to learn
how such models work. It has 20,084,480 parameters. GPT-2's smallest version has
about six times as many.

A language model does one job: **given some tokens, predict the next one.**
Writing text is that job repeated.

**Current state:** the code is complete and tested. No full training has been run,
so there is no useful model yet.

**What to expect after training on TinyStories:** simple English that continues a
story you start. It will not answer questions, know facts or write code.

## 2. The whole path

```text
TRAINING
 raw stories -> clean -> token IDs -> files on disk -> (input, target) batches
             -> model -> loss -> gradients -> update weights -> repeat

USING IT
 prompt -> token IDs -> model -> pick next token -> append -> repeat -> text
```

## 3. Inside the model

```text
token IDs                                  (batch, tokens)
token vector + position vector             (batch, tokens, 256)
┌ 9 times ───────────────────────────────┐
│ x = x + attention(norm(x))             │
│ x = x + feed_forward(norm(x))          │
└────────────────────────────────────────┘
final norm                                 (batch, tokens, 256)
output layer                               (batch, tokens, 50257)
```

### Where the Transformer is built in the code

`GPT` in `model/gpt.py` is the whole model. It is assembled from smaller classes:

```text
GPT                                   model/gpt.py
├── embedding    GPTInputEmbedding    embeddings/embeddings.py
│   ├── token_embedding               table 50,257 x 256
│   └── positional_embedding          table 512 x 256
├── blocks       9 x TransformerBlock model/block.py      <- the Transformer
│   ├── attention_norm      LayerNorm          model/layers.py
│   ├── attention           MultiHeadAttention attention/multi_head.py
│   │     query, key, value, output   four 256 x 256 layers
│   ├── feed_forward_norm   LayerNorm          model/layers.py
│   └── feed_forward        FeedForward        model/layers.py
│         256 -> 1024 -> GELU -> 256
├── final_norm   LayerNorm            model/layers.py
└── head         Linear 256 -> 50,257 (same table as token_embedding)
```

| To see | Read |
| --- | --- |
| The blocks being created and run | `GPT.__init__` and `GPT.forward` in `model/gpt.py` |
| One block | `TransformerBlock.forward` in `model/block.py` |
| Attention itself | `MultiHeadAttention.forward` in `attention/multi_head.py` |
| The size settings | `GPTConfig` in `model/config.py` |

### One forward pass

For a batch of 8 sequences of 512 tokens:

| Step | Operation | Shape |
| --- | --- | --- |
| 1 | Token IDs | `(8, 512)` |
| 2 | Token + position vectors | `(8, 512, 256)` |
| 3 | Norm, then make Q, K, V | `(8, 512, 256)` each |
| 4 | Split into heads | `(8, 8, 512, 32)` |
| 5 | Scores, causal mask, softmax | `(8, 8, 512, 512)` |
| 6 | Mix values and join heads | `(8, 512, 256)` |
| 7 | Output layer, add shortcut | `(8, 512, 256)` |
| 8 | Norm, widen, GELU, narrow, add shortcut | `(8, 512, 256)` |
| 9 | Steps 3 to 8, nine times in all | `(8, 512, 256)` |
| 10 | Final norm and output layer | `(8, 512, 50257)` |

### Parameters in one block

| Part | Calculation | Parameters |
| --- | --- | --- |
| Query, key, value, output | 4 x 256 x 256 | 262,144 |
| Feed-forward | 2 x 256 x 1024 | 524,288 |
| Two layer norms | 4 x 256 | 1,024 |
| **One block** | | **787,456** |

## 4. Each part: what, why, where

Paths are inside `src/gpt20m/`.

### Tokenizer (`tokenizer/`)

- **What:** turns text into numbers and back, using GPT-2's byte pair encoding.
- **Why:** models compute with numbers. Word pieces keep the list small (50,257)
  while still covering any text.
- **Note:** `<|endoftext|>` marks the end of a document.

### Data preparation (`data/prepare.py`)

- **What:** cleans text, drops empty and identical documents, splits into training
  and validation, and writes `train.bin`, `val.bin` and `stats.json`.
- **Why:** tokenizing once is far faster than doing it during training. The split
  is decided by a hash of each document, so the two never share one.

### Windows and batches (`data/dataset.py`)

- **What:** cuts the token stream into inputs and targets, the target being one
  step ahead.
- **Why:** the text supplies its own answers, so nobody has to label it.
- **Note:** the file is memory-mapped, so it does not have to fit in memory.

### Embeddings (`embeddings/`)

- **What:** one learned vector per token, plus one per position.
- **Why:** a token ID is only a label, and without positions word order is lost.

### Attention (`attention/`)

- **What:** each token collects information from itself and earlier tokens.
- **How:** each token makes a query (what I look for), a key (what I offer) and a
  value (what I pass on).

```text
weights = softmax(Q @ K^T / sqrt(head_size))     later positions blocked first
output  = weights @ V
```

- **Causal mask:** hides later tokens, which hold the answer.
- **Heads:** 8 run side by side, each free to learn a different relation.
- **Three files:** `self_attention.py` and `causal_attention.py` are learning
  steps. The model uses `multi_head.py`.

### Layer normalization, GELU, feed-forward (`model/layers.py`)

- **Layer norm** rescales each vector so values stay steady through many layers.
- **GELU** is a smooth non-linear function. Without one, stacked layers would act
  like a single layer.
- **Feed-forward** widens each vector to 1024, applies GELU and narrows it again.
  Attention moves information between tokens; this processes it.

### Transformer block (`model/block.py`)

Attention then feed-forward, each with a shortcut (`x + ...`). The shortcut gives
gradients a direct path, so nine blocks can be trained.

### Full model (`model/gpt.py`, `model/config.py`)

Embeddings, 9 blocks, a final norm and an output layer. The output layer reuses
the token table ("weight tying"), which saves 12.9 million parameters.

### Training (`training/`)

| Piece | What it does | Why |
| --- | --- | --- |
| Cross-entropy loss | Scores the guess: `-log(probability of the right token)` | One number to reduce |
| Backpropagation | Finds how each weight affects the loss | Done by PyTorch |
| AdamW | Updates the weights | Standard for Transformers |
| Learning-rate schedule | Rises, then falls along a cosine | Stable start, fine finish |
| Gradient clipping | Limits very large updates | Avoids blow-ups |
| Gradient accumulation | Adds 8 small batches before updating | Acts like a big batch on a small GPU |
| Mixed precision | 16-bit maths on NVIDIA GPUs | Faster, less memory |
| Validation | Loss on text not trained on | Shows real progress |
| Checkpoints | Save `last.pt` and `best.pt` | Resume after a stop |
| Seeds | Fix the random choices | Repeatable runs |

An untrained model scores a loss of about `ln(50257) = 10.8`. It should fall.

### Generation (`generation/`)

The model scores every token for the next position, and one is chosen:

- **Temperature:** 0 always takes the best one. Higher gives more variety.
- **Top-k:** choose among the `k` best.
- **Top-p:** choose among the best whose probabilities add up to `p`.

### Evaluation (`evaluation/`)

- **Loss:** lower is better.
- **Perplexity:** `e^loss`, roughly how many tokens the model hesitates between.
- **Accuracy:** how often its top guess is right.
- **Repetition rate:** shows whether generated text is looping.

## 5. Tools used

| Tool | Used for |
| --- | --- |
| Python 3.11+ | The language |
| PyTorch | Tensors, gradients, GPU |
| NumPy | Token files on disk |
| tiktoken | GPT-2 tokenizer |
| Hugging Face `datasets` | Downloading TinyStories |
| pytest | Tests |
| ruff | Lint and format |
| mypy | Type checks |
| Git and GitHub | Version history |
| Google Colab | Free GPU for training |

## 6. How it is tested

- **Unit tests:** each part alone, including bad input.
- **Reference checks:** our layer norm, GELU and multi-head attention are compared
  with PyTorch's.
- **Behaviour checks:** changing a future token leaves earlier outputs unchanged;
  a tiny model can memorise a pattern; a resumed run matches an unbroken one.
- **End to end:** the scripts prepare, train, resume, evaluate and generate.

```bash
python3 run.py check    # lint, format, types, tests
python3 run.py smoke    # tiny model through the whole pipeline
```

Tests show the code behaves as intended. They do not show that the trained model
will be good. The GPU path has not been run yet.

## 7. How to train

### On Google Colab (recommended)

1. Open [the notebook](../notebooks/train_colab.ipynb) in Colab from GitHub.
2. **Runtime > Change runtime type > T4 GPU**.
3. Run the cells in order:

| Cell | Does | Check |
| --- | --- | --- |
| 1 | Shows the GPU, connects Google Drive | A T4 is listed |
| 2 | Downloads the code and installs it | No errors |
| 3 | Runs the tests | All pass |
| 4 | Downloads and tokenizes TinyStories | Token counts appear |
| 5 | Trains | `val_loss` falls |
| 6 | Evaluates and writes a story | Readable English after the full run |

### Do a trial first

- In cell 4 set `RUN = "trial"` and `LIMIT = 100000`.
- Before cell 5, open `configs/gpt20m.json` in Colab's file panel and set
  `max_steps` to 1000 and `warmup_steps` to 100.

For the full run use `RUN = "run1"`, `LIMIT = None`, `max_steps` 20000 and
`warmup_steps` 1000.

### On your own GPU machine

```bash
python3 run.py setup
python3 run.py prepare --hf roneneldan/TinyStories --out data/processed/tinystories
python3 run.py train --config configs/gpt20m.json \
    --data data/processed/tinystories --out checkpoints/run1
```

### Reading the output

Every 500 steps one line appears, also saved in `metrics.jsonl`:

```text
{'step': 500, 'train_loss': ..., 'val_loss': ..., 'learning_rate': ...}
```

| You see | Meaning |
| --- | --- |
| Both losses falling | Working |
| Loss stays near 10.8 | Not learning |
| `val_loss` rises while `train_loss` falls | Memorising instead of learning |
| `Loss became nan` | Unstable; lower `learning_rate` |

### If something goes wrong

| Problem | Fix |
| --- | --- |
| Session disconnected | Run all cells again; it resumes from `last.pt` |
| GPU out of memory | Halve `batch_size` and double `grad_accum_steps` |
| Start over | Use a new `RUN` name, or a new `--out` folder |

Stopping loses the work since the last save, at most 500 steps. To resume by
hand, add `--resume` to the train command.

## 8. Where we are now

| Stage | State |
| --- | --- |
| Project setup, tokenizer, data code, embeddings | Done |
| Attention, Transformer block, full model | Done |
| Training, generation and evaluation code | Done, tested on CPU |
| Real dataset downloaded and prepared | **Left** |
| Trial run on a GPU | **Left, next step** |
| Full pretraining | **Left** |
| Evaluation of the trained model | **Left** |
| Instruction fine-tuning (question and answer) | **Left, code not written** |
| Faster generation, packaging, release | **Left, code not written** |

In short: **the model is built but has learned nothing yet.** Its weights are
still random.

## 9. Where to train

| Machine | Use |
| --- | --- |
| Office PC (no GPU) | Writing and testing code. A full run would take about 22 days |
| Google Colab (T4) | Full run, roughly a few hours (estimate) |
| Laptop (RTX 3050 Ti, 4 GB) | Possible, roughly most of a day (estimate, untested) |

Use [the Colab notebook](../notebooks/train_colab.ipynb).

## 10. Not built yet

- Instruction fine-tuning, needed for question and answer.
- Key/value cache, which would make generation faster.
- Profiling, model packaging and a release.
- A chat command.

## 11. Toward GPT-124M

The parts stay the same. The settings grow (`d_model` 768, 12 layers, 12 heads,
context 1024), and much more data and GPU time are needed. It gets its own folder.
