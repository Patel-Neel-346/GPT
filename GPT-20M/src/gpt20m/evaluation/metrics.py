"""Measuring how good a model is."""

import math

import torch

from gpt20m.data import GPTDataset, TokenIds
from gpt20m.model import GPT
from gpt20m.training.loss import next_token_loss


@torch.no_grad()
def evaluate(
    model: GPT, tokens: TokenIds, *, batch_size: int = 8, max_batches: int = 100
) -> dict[str, float]:
    """Score a model on text it was not trained on.

    Returns:
        ``loss``; ``perplexity`` (``e^loss``, roughly how many tokens the model is
        choosing between); and ``accuracy`` (share of best guesses that were
        right).
    """
    data = GPTDataset(tokens, model.config.context_length)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    loss_sum, correct, count = 0.0, 0, 0
    for start in range(0, min(len(data), batch_size * max_batches), batch_size):
        samples = [data[i] for i in range(start, min(start + batch_size, len(data)))]
        inputs = torch.stack([s[0] for s in samples]).to(device)
        targets = torch.stack([s[1] for s in samples]).to(device)
        logits = model(inputs)
        loss_sum += next_token_loss(logits, targets).item() * targets.numel()
        correct += int((logits.argmax(dim=-1) == targets).sum())
        count += targets.numel()

    model.train(was_training)
    loss = loss_sum / count
    return {
        "loss": loss,
        "perplexity": math.exp(min(loss, 50.0)),
        "accuracy": correct / count,
    }


def repetition_rate(ids: list[int], n: int = 3) -> float:
    """Share of ``n``-token runs that already appeared. High means looping."""
    runs = [tuple(ids[i : i + n]) for i in range(len(ids) - n + 1)]
    return 1.0 - len(set(runs)) / len(runs) if runs else 0.0
