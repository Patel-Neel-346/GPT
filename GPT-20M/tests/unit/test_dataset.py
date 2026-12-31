"""Unit tests for the sliding-window GPTDataset and DataLoader helper."""

import pytest
import torch

from gpt20m.data import GPTDataset, create_dataloader


@pytest.mark.unit
def test_dataset_input_target_shift_and_shapes() -> None:
    tokens = list(range(10))
    ds = GPTDataset(tokens, context_length=4, stride=2)

    # Start indices: 0, 2, 4 (since len=10, stop=10-4=6)
    assert len(ds) == 3

    x0, y0 = ds[0]
    assert x0.shape == (4,)
    assert y0.shape == (4,)
    assert x0.dtype == torch.long
    assert y0.dtype == torch.long
    assert torch.equal(x0, torch.tensor([0, 1, 2, 3]))
    assert torch.equal(y0, torch.tensor([1, 2, 3, 4]))

    x2, y2 = ds[2]
    assert torch.equal(x2, torch.tensor([4, 5, 6, 7]))
    assert torch.equal(y2, torch.tensor([5, 6, 7, 8]))


@pytest.mark.unit
def test_dataset_default_stride_is_non_overlapping() -> None:
    tokens = list(range(12))
    ds = GPTDataset(tokens, context_length=4)
    # Start indices: 0, 4 (8 is not < 12 - 4 = 8)
    assert len(ds) == 2


@pytest.mark.unit
def test_dataset_minimum_length_boundary() -> None:
    tokens = [10, 20, 30, 40, 50]
    ds = GPTDataset(tokens, context_length=4, stride=1)
    assert len(ds) == 1
    x, y = ds[0]
    assert torch.equal(x, torch.tensor([10, 20, 30, 40]))
    assert torch.equal(y, torch.tensor([20, 30, 40, 50]))


@pytest.mark.unit
def test_dataset_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="context_length"):
        GPTDataset([1, 2, 3], context_length=0)

    with pytest.raises(ValueError, match="stride"):
        GPTDataset([1, 2, 3], context_length=2, stride=0)

    with pytest.raises(ValueError, match="Need at least"):
        GPTDataset([1, 2, 3, 4], context_length=4)

    with pytest.raises(ValueError, match="Need at least"):
        GPTDataset([], context_length=1)

    with pytest.raises(TypeError, match="int"):
        GPTDataset([1, True, 3, 4], context_length=2)


@pytest.mark.unit
def test_create_dataloader_batch_shapes_and_drop_last() -> None:
    tokens = list(range(25))
    loader = create_dataloader(
        tokens,
        context_length=4,
        stride=2,
        batch_size=3,
        shuffle=False,
        drop_last=True,
    )
    # Dataset length: starts 0,2,4,6,8,10,12,14,16,18,20 -> 11 samples -> 3 full batches
    batches = list(loader)
    assert len(batches) == 3

    inputs, targets = batches[0]
    assert inputs.shape == (3, 4)
    assert targets.shape == (3, 4)
    assert torch.equal(inputs[:, 1:], targets[:, :-1])


@pytest.mark.unit
def test_create_dataloader_invalid_args() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        create_dataloader(list(range(10)), context_length=4, batch_size=0)

    with pytest.raises(ValueError, match="num_workers"):
        create_dataloader(list(range(10)), context_length=4, num_workers=-1)
