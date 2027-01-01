"""Tests for the layers, the Transformer block and the full GPT model."""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gpt20m.model import (
    GELU,
    GPT,
    FeedForward,
    GPTConfig,
    LayerNorm,
    TransformerBlock,
)

TINY = GPTConfig(
    vocab_size=50,
    context_length=8,
    d_model=16,
    n_heads=4,
    n_layers=2,
    ffn_dim=32,
    dropout=0.0,
)


def build(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(TINY)


@pytest.mark.unit
def test_layer_norm_matches_pytorch() -> None:
    x = torch.randn(2, 3, 16) * 7 + 3

    torch.testing.assert_close(LayerNorm(16)(x), nn.LayerNorm(16)(x))


@pytest.mark.unit
def test_gelu_matches_pytorch() -> None:
    x = torch.linspace(-4, 4, 41)

    torch.testing.assert_close(GELU()(x), F.gelu(x, approximate="tanh"))


@pytest.mark.unit
def test_feed_forward_treats_each_token_separately() -> None:
    layer = FeedForward(16, 32)
    x = torch.randn(1, 4, 16)

    torch.testing.assert_close(layer(x)[:, 2], layer(x[:, 2:3])[:, 0])


@pytest.mark.unit
def test_block_with_zeroed_outputs_passes_input_through() -> None:
    # Only the shortcut path is left, which shows the residual connections work.
    block = TransformerBlock(TINY)
    with torch.no_grad():
        block.attention.output.weight.zero_()
        block.feed_forward.layers[2].weight.zero_()
    x = torch.randn(2, 5, 16)

    torch.testing.assert_close(block(x), x)


@pytest.mark.unit
def test_model_returns_a_score_for_every_token() -> None:
    logits = build()(torch.randint(0, 50, (2, 5)))

    assert logits.shape == (2, 5, 50)
    assert torch.isfinite(logits).all()


@pytest.mark.unit
def test_model_cannot_see_the_future() -> None:
    model = build()
    ids = torch.randint(0, 50, (1, 8))
    changed = ids.clone()
    changed[0, -1] = (changed[0, -1] + 1) % 50

    torch.testing.assert_close(model(ids)[:, :-1], model(changed)[:, :-1])


@pytest.mark.unit
def test_untrained_model_is_close_to_guessing() -> None:
    # Guessing uniformly over 50 tokens gives a loss of ln(50).
    model = build()
    ids = torch.randint(0, 50, (4, 8))

    loss = F.cross_entropy(model(ids).flatten(0, 1), ids.flatten())

    assert abs(loss.item() - math.log(50)) < 0.5


@pytest.mark.unit
def test_every_parameter_gets_a_gradient() -> None:
    model = build()

    model(torch.randint(0, 50, (2, 8))).pow(2).mean().backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


@pytest.mark.unit
def test_same_seed_gives_same_model() -> None:
    ids = torch.tensor([[1, 2, 3]])

    assert torch.equal(build(3)(ids), build(3)(ids))
    assert not torch.equal(build(3)(ids), build(4)(ids))


@pytest.mark.unit
def test_default_model_has_the_planned_parameter_count() -> None:
    token_table = 50_257 * 256
    positions = 512 * 256
    block = 4 * 256 * 256 + 2 * 256 * 1024 + 4 * 256
    final_norm = 2 * 256

    with torch.device("meta"):  # count without allocating memory
        model = GPT(GPTConfig())

    assert model.parameter_count() == token_table + positions + 9 * block + final_norm
    assert model.parameter_count() == 20_084_480
    assert model.head.weight is model.embedding.token_embedding.embedding.weight


@pytest.mark.unit
def test_untied_output_adds_a_second_table() -> None:
    untied = GPT(GPTConfig(**{**vars(TINY), "tie_weights": False}))

    assert untied.parameter_count() - build().parameter_count() == 50 * 16


@pytest.mark.unit
@pytest.mark.parametrize(
    "overrides", [{"d_model": 10, "n_heads": 3}, {"n_layers": 0}, {"dropout": 1.0}]
)
def test_config_rejects_bad_values(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        GPTConfig(**overrides)  # type: ignore[arg-type]
