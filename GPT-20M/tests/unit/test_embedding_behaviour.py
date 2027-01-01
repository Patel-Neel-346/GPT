"""What the input layer computes, checked value by value."""

import pytest
import torch

from gpt20m.embeddings import GPTInputEmbedding

VOCAB_SIZE, CONTEXT_LENGTH, DIM = 20, 6, 8


def build_layer(dropout: float = 0.0, seed: int = 0) -> GPTInputEmbedding:
    torch.manual_seed(seed)
    return GPTInputEmbedding(VOCAB_SIZE, CONTEXT_LENGTH, DIM, dropout=dropout)


@pytest.mark.unit
def test_output_is_token_vector_plus_position_vector() -> None:
    layer = build_layer()
    token_table = layer.token_embedding.embedding.weight
    position_table = layer.positional_embedding.embedding.weight

    output = layer(torch.tensor([7, 3]))

    assert torch.equal(output[0], token_table[7] + position_table[0])
    assert torch.equal(output[1], token_table[3] + position_table[1])


@pytest.mark.unit
def test_same_token_differs_by_position() -> None:
    output = build_layer()(torch.tensor([5, 5]))

    assert not torch.equal(output[0], output[1])


@pytest.mark.unit
def test_same_seed_gives_same_output() -> None:
    ids = torch.tensor([[1, 2, 3]])

    assert torch.equal(build_layer(seed=1)(ids), build_layer(seed=1)(ids))
    assert not torch.equal(build_layer(seed=1)(ids), build_layer(seed=2)(ids))


@pytest.mark.unit
def test_dropout_acts_only_in_training_mode() -> None:
    layer = build_layer(dropout=0.5)
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])

    layer.train()
    assert (layer(ids) == 0).any()

    layer.eval()
    assert torch.equal(layer(ids), layer(ids))
    assert not (layer(ids) == 0).any()


@pytest.mark.unit
def test_gradient_reaches_only_the_rows_used() -> None:
    layer = build_layer()

    layer(torch.tensor([2, 9])).sum().backward()

    token_grad = layer.token_embedding.embedding.weight.grad
    position_grad = layer.positional_embedding.embedding.weight.grad
    assert token_grad is not None and position_grad is not None
    assert token_grad.abs().sum(dim=1).nonzero().flatten().tolist() == [2, 9]
    assert position_grad.abs().sum(dim=1).nonzero().flatten().tolist() == [0, 1]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("ids", "error"),
    [
        (torch.tensor([VOCAB_SIZE]), ValueError),
        (torch.tensor([-1]), ValueError),
        (torch.zeros(CONTEXT_LENGTH + 1, dtype=torch.long), ValueError),
        (torch.tensor([1.0]), TypeError),
    ],
    ids=["id-too-large", "id-negative", "sequence-too-long", "float-ids"],
)
def test_rejects_bad_input(ids: torch.Tensor, error: type[Exception]) -> None:
    with pytest.raises(error):
        build_layer()(ids)
