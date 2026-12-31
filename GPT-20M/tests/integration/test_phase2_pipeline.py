"""Integration tests verifying the Phase 2 pipeline end-to-end.

Raw text -> GPT2Tokenizer -> GPTDataset / DataLoader -> GPTInputEmbedding.
"""

import pytest
import torch

from gpt20m.data import create_dataloader
from gpt20m.embeddings import GPTInputEmbedding
from gpt20m.tokenizer import GPT2Tokenizer


@pytest.mark.integration
def test_text_to_input_embeddings_pipeline() -> None:
    documents = [
        "Language models learn to predict the next token in a sequence.",
        "Tokenization turns raw text into integer IDs from a fixed vocabulary.",
        "Positional embeddings inject token order into the Transformer input.",
    ]
    context_length = 8
    embedding_dim = 32
    batch_size = 2

    tokenizer = GPT2Tokenizer()
    token_stream = tokenizer.encode_documents(documents, add_eot=True)
    assert len(token_stream) > context_length + batch_size

    loader = create_dataloader(
        token_stream,
        context_length=context_length,
        stride=2,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
    )
    input_batch, target_batch = next(iter(loader))

    assert input_batch.shape == (batch_size, context_length)
    assert target_batch.shape == (batch_size, context_length)
    assert torch.equal(input_batch[:, 1:], target_batch[:, :-1])

    torch.manual_seed(0)
    embedding_layer = GPTInputEmbedding(
        vocab_size=tokenizer.vocab_size,
        context_length=context_length,
        embedding_dim=embedding_dim,
        dropout=0.0,
    )
    embedded = embedding_layer(input_batch)

    assert embedded.shape == (batch_size, context_length, embedding_dim)
    assert torch.isfinite(embedded).all()

    embedded.mean().backward()
    assert embedding_layer.token_embedding.embedding.weight.grad is not None
    assert embedding_layer.positional_embedding.embedding.weight.grad is not None
