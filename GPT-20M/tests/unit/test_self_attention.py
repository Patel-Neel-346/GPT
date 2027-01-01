"""Tests for basic (non-causal) scaled dot-product self-attention."""

import math

import pytest
import torch

from gpt20m.attention import SelfAttention

EMBEDDING_DIM, ATTENTION_DIM = 8, 6


def build_layer(seed: int = 0) -> SelfAttention:
    torch.manual_seed(seed)
    return SelfAttention(EMBEDDING_DIM, ATTENTION_DIM)


@pytest.mark.unit
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("seq_length", [1, 4, 11])
def test_output_and_weight_shapes(batch_size: int, seq_length: int) -> None:
    layer = build_layer()
    x = torch.randn(batch_size, seq_length, EMBEDDING_DIM)

    output = layer(x)

    assert output.shape == (batch_size, seq_length, ATTENTION_DIM)
    assert output.dtype == x.dtype
    assert layer.attention_weights(x).shape == (batch_size, seq_length, seq_length)


@pytest.mark.unit
def test_projections_are_trainable_and_have_no_bias() -> None:
    layer = build_layer()

    for projection in (layer.query, layer.key, layer.value):
        assert projection.weight.shape == (ATTENTION_DIM, EMBEDDING_DIM)
        assert projection.weight.requires_grad
        assert projection.bias is None
    assert sum(p.numel() for p in layer.parameters()) == 3 * 8 * 6


@pytest.mark.unit
def test_matches_the_formula() -> None:
    layer = build_layer()
    x = torch.randn(2, 5, EMBEDDING_DIM)
    q = x @ layer.query.weight.T
    k = x @ layer.key.weight.T
    v = x @ layer.value.weight.T

    expected = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(6), dim=-1) @ v

    torch.testing.assert_close(layer(x), expected)


@pytest.mark.unit
def test_hand_worked_example() -> None:
    # Identity projections make Q = K = V = x, so this can be done on paper.
    layer = SelfAttention(2, 2)
    with torch.no_grad():
        for projection in (layer.query, layer.key, layer.value):
            projection.weight.copy_(torch.eye(2))
    x = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])

    weights = layer.attention_weights(x)
    output = layer(x)

    expected_weights = [[0.40, 0.20, 0.40], [0.20, 0.40, 0.40], [0.25, 0.25, 0.50]]
    expected_output = [[0.80, 0.60], [0.60, 0.80], [0.75, 0.75]]
    torch.testing.assert_close(
        weights[0], torch.tensor(expected_weights), atol=0.005, rtol=0
    )
    torch.testing.assert_close(
        output[0], torch.tensor(expected_output), atol=0.005, rtol=0
    )


@pytest.mark.unit
def test_weights_sum_to_one_over_the_keys() -> None:
    weights = build_layer().attention_weights(torch.randn(3, 7, EMBEDDING_DIM))

    assert (weights >= 0).all()
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(3, 7))


@pytest.mark.unit
def test_later_tokens_are_visible_because_there_is_no_causal_mask() -> None:
    layer = build_layer()
    x = torch.randn(1, 4, EMBEDDING_DIM)
    changed = x.clone()
    changed[0, -1] += 1.0

    assert not torch.allclose(layer(x)[0, 0], layer(changed)[0, 0])


@pytest.mark.unit
def test_sequences_in_a_batch_do_not_mix() -> None:
    layer = build_layer()
    x = torch.randn(3, 4, EMBEDDING_DIM)

    torch.testing.assert_close(layer(x)[1:2], layer(x[1:2]))


@pytest.mark.unit
def test_large_inputs_stay_finite() -> None:
    output = build_layer()(torch.randn(2, 5, EMBEDDING_DIM) * 1e4)

    assert torch.isfinite(output).all()


@pytest.mark.unit
def test_gradients_reach_input_and_all_projections() -> None:
    layer = build_layer()
    x = torch.randn(2, 5, EMBEDDING_DIM, requires_grad=True)

    layer(x).pow(2).sum().backward()

    for tensor in (x, layer.query.weight, layer.key.weight, layer.value.weight):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum() > 0


@pytest.mark.unit
def test_deterministic_in_eval_mode_and_with_the_same_seed() -> None:
    x = torch.ones(1, 3, EMBEDDING_DIM)
    layer = build_layer(seed=1).eval()

    assert torch.equal(layer(x), layer(x))
    assert torch.equal(layer(x), build_layer(seed=1)(x))
    assert not torch.equal(layer(x), build_layer(seed=2)(x))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("x", "error", "message"),
    [
        ([[[1.0]]], TypeError, "torch.Tensor"),
        (torch.randn(4, EMBEDDING_DIM), ValueError, "3D"),
        (torch.randn(1, 1, 4, EMBEDDING_DIM), ValueError, "3D"),
        (torch.randn(1, 4, EMBEDDING_DIM + 1), ValueError, "embedding_dim"),
        (torch.ones(1, 4, EMBEDDING_DIM, dtype=torch.long), TypeError, "floating"),
        (torch.randn(1, 0, EMBEDDING_DIM), ValueError, "empty"),
        (torch.randn(0, 4, EMBEDDING_DIM), ValueError, "empty"),
    ],
    ids=[
        "not-a-tensor",
        "2d",
        "4d",
        "wrong-embedding-dim",
        "integer-dtype",
        "empty-sequence",
        "empty-batch",
    ],
)
def test_rejects_bad_input(x: object, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        build_layer()(x)  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("embedding_dim", "attention_dim", "error"),
    [(0, 4, ValueError), (4, 0, ValueError), (4.0, 4, TypeError), (4, True, TypeError)],
)
def test_rejects_bad_dimensions(
    embedding_dim: int, attention_dim: int, error: type[Exception]
) -> None:
    with pytest.raises(error, match="_dim"):
        SelfAttention(embedding_dim, attention_dim)
