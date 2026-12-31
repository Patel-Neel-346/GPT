"""Unit tests for token and learned absolute positional embeddings."""

import pytest
import torch

from gpt20m.embeddings import (
    GPTInputEmbedding,
    PositionalEmbedding,
    TokenEmbedding,
)


@pytest.mark.unit
def test_token_embedding_shapes_lookup_and_param_count() -> None:
    vocab_size, embedding_dim = 100, 32
    layer = TokenEmbedding(vocab_size=vocab_size, embedding_dim=embedding_dim)

    param_count = sum(p.numel() for p in layer.parameters())
    assert param_count == vocab_size * embedding_dim

    batch = torch.tensor([[1, 5, 1], [0, 99, 5]])
    out = layer(batch)
    assert out.shape == (2, 3, embedding_dim)
    assert out.dtype == torch.float32
    # Identical token IDs must yield identical embedding vectors.
    assert torch.equal(out[0, 0], out[0, 2])
    assert torch.equal(out[0, 1], out[1, 2])


@pytest.mark.unit
def test_token_embedding_invalid_inputs() -> None:
    layer = TokenEmbedding(vocab_size=10, embedding_dim=8)

    with pytest.raises(ValueError, match=">= 1"):
        TokenEmbedding(vocab_size=0, embedding_dim=8)

    with pytest.raises(TypeError, match="integer dtype"):
        layer(torch.tensor([1.0, 2.0]))

    with pytest.raises(ValueError, match="1D or 2D"):
        layer(torch.tensor([[[1, 2]]]))

    with pytest.raises(ValueError, match="empty"):
        layer(torch.empty((2, 0), dtype=torch.long))

    with pytest.raises(ValueError, match="in \\[0, 10\\)"):
        layer(torch.tensor([0, 10]))

    with pytest.raises(ValueError, match="in \\[0, 10\\)"):
        layer(torch.tensor([-1, 2]))


@pytest.mark.unit
def test_positional_embedding_shapes_and_boundaries() -> None:
    context_length, embedding_dim = 16, 32
    layer = PositionalEmbedding(
        context_length=context_length,
        embedding_dim=embedding_dim,
    )

    assert sum(p.numel() for p in layer.parameters()) == context_length * embedding_dim

    out = layer(context_length)
    assert out.shape == (context_length, embedding_dim)
    assert not torch.equal(out[0], out[1])

    with pytest.raises(ValueError, match=">= 1"):
        layer(0)

    with pytest.raises(ValueError, match="exceeds context_length"):
        layer(context_length + 1)


@pytest.mark.unit
def test_gpt_input_embedding_combines_token_and_position() -> None:
    torch.manual_seed(42)
    model = GPTInputEmbedding(
        vocab_size=50,
        context_length=8,
        embedding_dim=16,
        dropout=0.0,
    )
    token_ids = torch.tensor([[2, 4, 6, 8], [1, 3, 5, 7]])
    out = model(token_ids)

    expected = model.token_embedding(token_ids) + model.positional_embedding(4)
    assert out.shape == (2, 4, 16)
    assert torch.allclose(out, expected)

    # Verify gradients flow through both token and positional embedding tables.
    out.sum().backward()
    assert model.token_embedding.embedding.weight.grad is not None
    assert model.positional_embedding.embedding.weight.grad is not None


@pytest.mark.unit
def test_gpt_input_embedding_supports_1d_input() -> None:
    model = GPTInputEmbedding(
        vocab_size=50,
        context_length=8,
        embedding_dim=16,
        dropout=0.0,
    )
    out = model(torch.tensor([1, 2, 3]))
    assert out.shape == (3, 16)


@pytest.mark.unit
def test_gpt_input_embedding_dropout_reproducible_and_eval_deterministic() -> None:
    model = GPTInputEmbedding(
        vocab_size=50,
        context_length=8,
        embedding_dim=16,
        dropout=0.5,
    )
    token_ids = torch.tensor([[1, 2, 3, 4]])

    model.eval()
    assert torch.equal(model(token_ids), model(token_ids))

    model.train()
    torch.manual_seed(123)
    out1 = model(token_ids)
    torch.manual_seed(123)
    out2 = model(token_ids)
    assert torch.equal(out1, out2)

    with pytest.raises(ValueError, match="dropout"):
        GPTInputEmbedding(
            vocab_size=50,
            context_length=8,
            embedding_dim=16,
            dropout=1.0,
        )
