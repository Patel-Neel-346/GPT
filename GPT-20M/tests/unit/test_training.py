"""Tests for loss, learning rate, checkpoints and the training loop."""

import json
import math
from pathlib import Path

import pytest
import torch

from gpt20m.model import GPT, GPTConfig
from gpt20m.training import (
    TrainConfig,
    Trainer,
    learning_rate,
    load_config,
    load_model,
    make_optimizer,
    next_token_loss,
    pick_device,
)
from gpt20m.training.device import amp_dtype

MODEL = GPTConfig(
    vocab_size=20,
    context_length=8,
    d_model=32,
    n_heads=4,
    n_layers=2,
    ffn_dim=64,
    dropout=0.1,
)
TOKENS = list(range(20)) * 20


def build_trainer(folder: Path, **overrides: object) -> Trainer:
    settings: dict[str, object] = {
        "max_steps": 6,
        "batch_size": 4,
        "grad_accum_steps": 2,
        "learning_rate": 3e-3,
        "warmup_steps": 2,
        "eval_interval": 3,
        "eval_batches": 2,
        **overrides,
    }
    torch.manual_seed(0)
    return Trainer(
        GPT(MODEL),
        TrainConfig(**settings),  # type: ignore[arg-type]
        TOKENS,
        TOKENS,
        folder,
        torch.device("cpu"),
    )


@pytest.mark.unit
def test_loss_of_even_guessing_is_log_of_vocab_size() -> None:
    loss = next_token_loss(torch.zeros(2, 3, 20), torch.ones(2, 3, dtype=torch.long))

    assert loss.item() == pytest.approx(math.log(20))
    with pytest.raises(ValueError, match="do not match"):
        next_token_loss(torch.zeros(2, 3, 20), torch.ones(3, 2, dtype=torch.long))


@pytest.mark.unit
def test_learning_rate_rises_then_falls() -> None:
    config = TrainConfig(
        max_steps=100, warmup_steps=10, learning_rate=1.0, min_learning_rate=0.1
    )

    assert learning_rate(0, config) == pytest.approx(0.1)
    assert learning_rate(9, config) == pytest.approx(1.0)
    assert learning_rate(55, config) == pytest.approx(0.55)
    assert learning_rate(100, config) == pytest.approx(0.1)


@pytest.mark.unit
def test_weight_decay_skips_norms() -> None:
    groups = make_optimizer(GPT(MODEL), TrainConfig()).param_groups

    assert groups[0]["weight_decay"] > 0
    assert groups[1]["weight_decay"] == 0
    assert all(p.ndim == 1 for p in groups[1]["params"])


@pytest.mark.unit
def test_can_memorise_a_small_pattern(tmp_path: Path) -> None:
    trainer = build_trainer(tmp_path, max_steps=60)
    start = trainer.validation_loss()

    end = trainer.train()

    assert end < 0.3 * start


@pytest.mark.unit
def test_writes_metrics_and_checkpoints(tmp_path: Path) -> None:
    build_trainer(tmp_path).train()

    rows = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(row)["step"] for row in rows] == [3, 6]
    assert (tmp_path / "last.pt").exists() and (tmp_path / "best.pt").exists()


@pytest.mark.unit
def test_resumed_run_equals_an_unbroken_run(tmp_path: Path) -> None:
    unbroken = build_trainer(tmp_path / "a")
    unbroken.train()

    build_trainer(tmp_path / "b").train(stop_at=3)
    resumed = build_trainer(tmp_path / "b")
    resumed.resume(tmp_path / "b" / "last.pt")
    resumed.train()

    for a, b in zip(
        unbroken.model.parameters(), resumed.model.parameters(), strict=True
    ):
        torch.testing.assert_close(a, b)


@pytest.mark.unit
def test_loaded_model_gives_identical_outputs(tmp_path: Path) -> None:
    trainer = build_trainer(tmp_path)
    trainer.train()
    ids = torch.tensor([[1, 2, 3]])

    loaded = load_model(tmp_path / "last.pt", torch.device("cpu"))

    assert torch.equal(loaded(ids), trainer.model.eval()(ids))


@pytest.mark.unit
def test_load_config_reads_json_and_rejects_typos(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text('{"model": {"n_layers": 2}, "training": {"batch_size": 3}}')
    model, training = load_config(path)
    assert (model.n_layers, training.batch_size) == (2, 3)

    path.write_text('{"training": {"batchsize": 3}}')
    with pytest.raises(ValueError, match="batchsize"):
        load_config(path)


@pytest.mark.unit
def test_pick_device_respects_the_request() -> None:
    assert pick_device("cpu").type == "cpu"
    assert pick_device().type in {"cpu", "cuda", "mps"}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("native_bf16", "expected"), [(True, torch.bfloat16), (False, torch.float16)]
)
def test_picks_a_16_bit_type_the_gpu_really_has(
    monkeypatch: pytest.MonkeyPatch, native_bf16: bool, expected: torch.dtype
) -> None:
    # Older GPUs such as the T4 only emulate bfloat16, which is slow.
    def supported(including_emulation: bool = True) -> bool:
        return native_bf16 or including_emulation

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supported)

    assert amp_dtype(torch.device("cuda")) == expected
    assert amp_dtype(torch.device("cpu")) is None
