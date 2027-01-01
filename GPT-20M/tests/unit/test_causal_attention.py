"""Tests for causal and multi-head attention."""

import pytest
import torch
from torch.nn import functional as F

from gpt20m.attention import CausalSelfAttention, MultiHeadAttention, causal_mask


def build(kind: str, dropout: float = 0.0) -> torch.nn.Module:
    torch.manual_seed(0)
    if kind == "single":
        return CausalSelfAttention(8, 8, context_length=6, dropout=dropout)
    return MultiHeadAttention(8, 2, context_length=6, dropout=dropout)


KINDS = ["single", "multi"]


@pytest.mark.unit
def test_mask_forbids_only_later_positions() -> None:
    assert causal_mask(3).tolist() == [
        [False, True, True],
        [False, False, True],
        [False, False, False],
    ]


@pytest.mark.unit
def test_hand_worked_causal_example() -> None:
    layer = CausalSelfAttention(2, 2, context_length=3)
    with torch.no_grad():
        for projection in (layer.query, layer.key, layer.value):
            projection.weight.copy_(torch.eye(2))
    x = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])

    expected = torch.tensor([[1.0, 0.0], [0.33, 0.67], [0.75, 0.75]])

    torch.testing.assert_close(layer(x)[0], expected, atol=0.005, rtol=0)


@pytest.mark.unit
@pytest.mark.parametrize("kind", KINDS)
def test_changing_a_future_token_leaves_earlier_outputs_alone(kind: str) -> None:
    layer = build(kind)
    x = torch.randn(2, 5, 8)
    changed = x.clone()
    changed[:, 3:] += 5.0

    torch.testing.assert_close(layer(x)[:, :3], layer(changed)[:, :3])
    assert not torch.allclose(layer(x)[:, 3:], layer(changed)[:, 3:])


@pytest.mark.unit
@pytest.mark.parametrize("kind", KINDS)
def test_shape_gradients_and_dropout_modes(kind: str) -> None:
    layer = build(kind, dropout=0.5)
    x = torch.randn(3, 6, 8)

    layer(x).pow(2).sum().backward()
    assert layer(x).shape == (3, 6, 8)
    assert not torch.equal(layer(x), layer(x))  # training: dropout is random
    for name, parameter in layer.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name

    layer.eval()
    assert torch.equal(layer(x), layer(x))


@pytest.mark.unit
@pytest.mark.parametrize("kind", KINDS)
def test_rejects_sequences_longer_than_context(kind: str) -> None:
    with pytest.raises(ValueError, match="context_length|Sequence length"):
        build(kind)(torch.randn(1, 7, 8))


@pytest.mark.unit
def test_multi_head_matches_pytorch_reference() -> None:
    layer = build("multi")
    assert isinstance(layer, MultiHeadAttention)
    x = torch.randn(2, 5, 8)

    def heads(t: torch.Tensor) -> torch.Tensor:
        return t.view(2, 5, 2, 4).transpose(1, 2)

    reference = F.scaled_dot_product_attention(
        heads(layer.query(x)),
        heads(layer.key(x)),
        heads(layer.value(x)),
        is_causal=True,
    )
    expected = layer.output(reference.transpose(1, 2).reshape(2, 5, 8))

    torch.testing.assert_close(layer(x), expected)


@pytest.mark.unit
def test_multi_head_rejects_uneven_split() -> None:
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(10, 3, context_length=4)
