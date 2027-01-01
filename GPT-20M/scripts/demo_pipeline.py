"""Walk one sentence through everything built so far and print each step.

Run from the GPT-20M folder::

    python scripts/demo_pipeline.py
"""

import torch

from gpt20m.data import create_dataloader
from gpt20m.embeddings import GPTInputEmbedding
from gpt20m.tokenizer import GPT2Tokenizer

TEXT = "The cat sat on the mat. The dog sat on the log."
CONTEXT_LENGTH = 4
BATCH_SIZE = 2
EMBEDDING_DIM = 256  # Only for this demo; the model's size is not decided yet.


def main() -> None:
    torch.manual_seed(0)
    tokenizer = GPT2Tokenizer()

    token_ids = tokenizer.encode(TEXT)
    print(f"1. Text        : {TEXT}")
    print(f"2. Token IDs   : {token_ids}")
    print(f"   Pieces      : {[tokenizer.decode([i]) for i in token_ids]}")

    loader = create_dataloader(
        token_ids,
        context_length=CONTEXT_LENGTH,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    inputs, targets = next(iter(loader))
    print(f"3. Inputs      : {inputs.tolist()}")
    print(f"   Targets     : {targets.tolist()}  (inputs moved one token ahead)")

    input_layer = GPTInputEmbedding(
        vocab_size=tokenizer.vocab_size,
        context_length=CONTEXT_LENGTH,
        embedding_dim=EMBEDDING_DIM,
    )
    vectors = input_layer(inputs)
    parameters = sum(p.numel() for p in input_layer.parameters())
    print(f"4. Vectors     : shape {tuple(vectors.shape)} = (batch, tokens, dim)")
    print(f"   Parameters  : {parameters:,}")


if __name__ == "__main__":
    main()
