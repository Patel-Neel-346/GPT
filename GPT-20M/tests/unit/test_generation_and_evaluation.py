"""Tests for token sampling, generation and metrics."""

import math

import pytest
import torch

from gpt20m.evaluation import evaluate, repetition_rate
from gpt20m.generation import choose_token, generate
from gpt20m.model import GPT, GPTConfig

LOGITS = torch.tensor([0.0, 5.0, 4.0, -3.0])


def build() -> GPT:
    torch.manual_seed(0)
    return GPT(
        GPTConfig(
            vocab_size=20,
            context_length=6,
            d_model=16,
            n_heads=2,
            n_layers=1,
            ffn_dim=32,
        )
    )


def sample(**options: float) -> set[int]:
    generator = torch.Generator().manual_seed(0)
    return {
        choose_token(LOGITS, generator=generator, **options)  # type: ignore[arg-type]
        for _ in range(200)
    }


@pytest.mark.unit
def test_greedy_takes_the_best_token() -> None:
    assert sample(temperature=0) == {1}


@pytest.mark.unit
def test_top_k_and_top_p_limit_the_choices() -> None:
    assert sample(top_k=2) == {1, 2}
    assert sample(top_k=1) == {1}
    # Token 1 alone has about 73% of the probability.
    assert sample(top_p=0.5) == {1}
    assert sample(top_p=0.9) == {1, 2}


@pytest.mark.unit
@pytest.mark.parametrize("options", [{"temperature": -1}, {"top_p": 0}, {"top_k": 0}])
def test_bad_sampling_options(options: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        choose_token(LOGITS, **options)  # type: ignore[arg-type]


@pytest.mark.unit
def test_generate_length_seed_and_long_prompts() -> None:
    model = build()

    first = generate(model, [1] * 10, max_new_tokens=8, seed=5)

    assert len(first) == 8
    assert first == generate(model, [1] * 10, max_new_tokens=8, seed=5)
    assert model.training  # the mode is put back
    with pytest.raises(ValueError, match="empty"):
        generate(model, [], max_new_tokens=1)


@pytest.mark.unit
def test_generate_stops_at_the_end_token() -> None:
    model = build()
    first = generate(model, [1, 2], max_new_tokens=1, temperature=0)[0]

    assert generate(model, [1, 2], max_new_tokens=5, temperature=0, eos_id=first) == []


@pytest.mark.unit
def test_evaluate_reports_consistent_numbers() -> None:
    result = evaluate(build(), list(range(20)) * 3)

    assert result["perplexity"] == pytest.approx(math.exp(result["loss"]))
    assert 0.0 <= result["accuracy"] <= 1.0


@pytest.mark.unit
def test_repetition_rate() -> None:
    assert repetition_rate([1, 2, 3, 4, 5]) == 0.0
    assert repetition_rate([7] * 12) == pytest.approx(0.9)
    assert repetition_rate([1]) == 0.0
