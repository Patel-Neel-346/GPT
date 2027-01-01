"""Integration tests verifying the Phase 2 pipeline end-to-end.

Raw text -> GPT2Tokenizer -> GPTDataset / DataLoader -> GPTInputEmbedding.
"""

import pytest
import torch

from gpt20m.attention import SelfAttention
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


@pytest.mark.integration
def test_input_embeddings_flow_into_self_attention() -> None:
    torch.manual_seed(0)
    tokenizer = GPT2Tokenizer()
    loader = create_dataloader(
        tokenizer.encode("The cat sat on the mat. The dog sat on the log."),
        context_length=4,
        batch_size=2,
        shuffle=False,
    )
    inputs, _ = next(iter(loader))
    embedding = GPTInputEmbedding(tokenizer.vocab_size, 4, 16)
    attention = SelfAttention(16, 16)

    output = attention(embedding(inputs))
    output.mean().backward()

    assert output.shape == (2, 4, 16)
    assert embedding.token_embedding.embedding.weight.grad is not None
