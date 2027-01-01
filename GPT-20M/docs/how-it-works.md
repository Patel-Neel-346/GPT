# How GPT-20M works

This explains what has been built so far and why. To see it run:

```bash
python3 run.py demo
```

## The goal

A language model does one thing: given some tokens, predict the next one. To
generate text it predicts a token, appends it, and repeats.

## The pipeline, step by step

```text
text -> token IDs -> windows -> batch -> token vectors + position vectors -> Transformer blocks -> next-token scores
```

The numbers below are real output for one sentence. To keep the tables small,
each vector here has 4 numbers and the random seed is 0. The demo uses 256.

### Step 1. Input text

```text
"The cat sat on the mat."
```

### Step 2. Tokenizer: text to token IDs

Code: `GPT2Tokenizer.encode` in
[`tokenizer/gpt2_tokenizer.py`](../src/gpt20m/tokenizer/gpt2_tokenizer.py)

```text
"The"  " cat"  " sat"  " on"  " the"  " mat"  "."
  464   3797    3332    319    262    2603    13
```

We reuse GPT-2's encoding from `tiktoken`, with 50,257 tokens. The space belongs
to the word that follows it. With several documents, `encode_documents` adds
token 50256 (`<|endoftext|>`) after each one to mark where it ends.

### Step 3. Dataset: cut the sequence into windows

Code: `GPTDataset` in [`data/dataset.py`](../src/gpt20m/data/dataset.py)

`context_length = 4` is how many tokens the model sees at once. `stride = 1` is
how far the window moves. The target is the same window one token later.

```text
sample 0   input [ 464, 3797, 3332,  319]   target [3797, 3332,  319,  262]
sample 1   input [3797, 3332,  319,  262]   target [3332,  319,  262, 2603]
sample 2   input [3332,  319,  262, 2603]   target [ 319,  262, 2603,   13]
```

Sample 0 holds four questions:

| The model sees | It should predict |
| --- | --- |
| The | cat |
| The cat | sat |
| The cat sat | on |
| The cat sat on | the |

Only the token stream is stored, and windows are cut when requested, so a large
dataset can stay on disk.

### Step 4. DataLoader: stack windows into a batch

Code: `create_dataloader` in the same file. With `batch_size = 2`:

```text
inputs  = [[ 464, 3797, 3332, 319],     shape (2, 4) = (batch, tokens)
           [3797, 3332,  319, 262]]
```

The third window is left over. It is skipped because `drop_last=True`.

### Step 5. Token embedding: look up a vector for each ID

Code: `TokenEmbedding` in
[`embeddings/embeddings.py`](../src/gpt20m/embeddings/embeddings.py)

A token ID is only a label. The model has a table with one row per token, and
the ID picks the row. For the first sample:

```text
 464  "The"   [-1.19, -1.29,  0.00, -0.77]
3797  " cat"  [-0.44, -0.06, -0.67, -0.07]
3332  " sat"  [ 0.27, -1.83, -1.28, -1.84]
 319  " on"   [-0.97, -1.89,  0.19,  0.26]
```

### Step 6. Positional embedding: a vector for each place

Code: `PositionalEmbedding`. A second table has one row per position.

```text
position 0    [-0.49,  0.47, -0.02, -1.11]
position 1    [-1.40, -0.13, -0.76, -1.05]
position 2    [ 1.17, -0.22, -0.09,  2.04]
position 3    [ 0.35,  0.32,  0.92, -0.23]
```

Without this, "dog bites man" and "man bites dog" would give the same set of
vectors.

### Step 7. Add them

Code: `GPTInputEmbedding.forward`

```text
"The" token      [-1.19, -1.29,  0.00, -0.77]
position 0     + [-0.49,  0.47, -0.02, -1.11]
               = [-1.68, -0.83, -0.02, -1.88]
```

(The last digit can differ by 0.01 because the values shown are rounded.)

The result has shape `(2, 4, 4)` = (batch, tokens, numbers per token). This is
what the attention layer will receive. Dropout, if set above 0, randomly zeroes
some values during training; it is 0 by default.

Both tables start random. They learn nothing until the training loop exists.

### Step 8. Self-attention: let tokens share information

Code: `SelfAttention` in
[`attention/self_attention.py`](../src/gpt20m/attention/self_attention.py)

So far each token is on its own: " sat" does not know that " cat" came before
it. Self-attention gives every token a new vector mixed from all the tokens.

Each token vector `x` is multiplied by three learned matrices:

| Vector | Formula | Meaning |
| --- | --- | --- |
| Query | `Q = x W_q` | What am I looking for? |
| Key | `K = x W_k` | What do I offer? |
| Value | `V = x W_v` | What do I pass on? |

```text
scores  = Q @ K^T                              every token against every token
weights = softmax(scores / sqrt(key_dim))      each row adds up to 1
output  = weights @ V                          weighted mix of the values
```

Dividing by `sqrt(key_dim)` stops large scores from pushing softmax to give
everything to one token.

```text
x          (batch, tokens, embedding_dim)
Q, K, V    (batch, tokens, attention_dim)
weights    (batch, tokens, tokens)
output     (batch, tokens, attention_dim)
```

A small example with `Q = K = V = x`, for three tokens `[1,0]`, `[0,1]`, `[1,1]`:

```text
weights                  output
[0.40, 0.20, 0.40]       [0.80, 0.60]
[0.20, 0.40, 0.40]       [0.60, 0.80]
[0.25, 0.25, 0.50]       [0.75, 0.75]
```

**There is no causal mask yet, on purpose.** Every token can see the tokens
after it. A model that predicts the next token must not, so this layer is not
ready for training. Dropout and multiple heads also come later.

### Step 9. Causal mask: no looking ahead

The model uses [`multi_head.py`](../src/gpt20m/attention/multi_head.py), where
later positions are blocked before softmax, so each weight for a future token is
0. It runs 8 such heads side by side and joins their results.

### Step 10. Transformer block

Code: [`model/block.py`](../src/gpt20m/model/block.py)

```text
x = x + attention(norm(x))       tokens share information
x = x + feed_forward(norm(x))    each token processes it
```

`norm` keeps values in a steady range. `x +` is a shortcut that lets deep stacks
train. The model repeats the block 9 times.

### Step 11. Scores for the next token

A final norm and a linear layer give 50,257 scores at every position. The layer
reuses the token embedding table.

### Step 12. Training

The loss is `-log(probability of the right next token)`. An untrained model
scores about `ln(50257) = 10.8`. Backpropagation finds how each weight affects
the loss, and AdamW moves the weights to lower it, many thousands of times.

### Step 13. Generating

Take the scores at the last position, pick a token (greedy, or sampled with
temperature, top-k or top-p), append it and run the model again.

## Where the parameters go

| Part | Parameters |
| --- | --- |
| Token table (also the output layer) | 12,865,792 |
| Position table | 131,072 |
| 9 blocks of 787,456 | 7,087,104 |
| Final norm | 512 |
| **Total** | **20,084,480** |
