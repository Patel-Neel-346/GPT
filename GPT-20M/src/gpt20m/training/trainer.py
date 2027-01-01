"""The training loop.

Each step: take a batch, guess the next tokens, measure the error, work out how
to change every weight (backpropagation), and change them a little (AdamW).
"""

import contextlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from gpt20m.data import GPTDataset, TokenIds
from gpt20m.model import GPT
from gpt20m.training.checkpoint import read_checkpoint, save_checkpoint
from gpt20m.training.config import TrainConfig
from gpt20m.training.device import amp_dtype
from gpt20m.training.loss import next_token_loss
from gpt20m.training.schedule import learning_rate


def make_optimizer(model: GPT, config: TrainConfig) -> torch.optim.AdamW:
    """AdamW, with weight decay on weight matrices only (not norms)."""
    matrices = [p for p in model.parameters() if p.ndim >= 2]
    vectors = [p for p in model.parameters() if p.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": matrices, "weight_decay": config.weight_decay},
            {"params": vectors, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=(0.9, 0.95),
    )


class Trainer:
    """Train a model on one token stream and check it on another.

    Writes to ``output_dir``: ``last.pt``, ``best.pt`` (lowest validation loss)
    and ``metrics.jsonl``.
    """

    def __init__(
        self,
        model: GPT,
        config: TrainConfig,
        train_tokens: TokenIds,
        val_tokens: TokenIds,
        output_dir: Path,
        device: torch.device,
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.output_dir = output_dir
        length = model.config.context_length
        self.train_data = GPTDataset(train_tokens, length)
        self.val_data = GPTDataset(val_tokens, length)
        self.optimizer = make_optimizer(model, config)
        self.dtype = amp_dtype(device)
        # float16 cannot hold very small gradients, so the loss is scaled up
        # before backpropagation and back down before the update.
        self.scaler = torch.amp.GradScaler(
            device.type, enabled=self.dtype == torch.float16
        )
        self.step = 0
        self.best_val_loss = float("inf")

    def batch(
        self, data: GPTDataset, indices: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, targets = zip(*(data[i] for i in indices), strict=True)
        return torch.stack(inputs).to(self.device), torch.stack(targets).to(self.device)

    def training_indices(self, step: int, part: int) -> list[int]:
        """Random samples that depend only on seed and step.

        A resumed run therefore sees exactly the batches it would have seen.
        """
        number = step * self.config.grad_accum_steps + part
        generator = torch.Generator().manual_seed(self.config.seed * 1_000_003 + number)
        picks = torch.randint(
            len(self.train_data), (self.config.batch_size,), generator=generator
        )
        return [int(i) for i in picks]

    def _precision(self) -> contextlib.AbstractContextManager[object]:
        """Use 16-bit maths where the GPU supports it: faster and less memory."""
        if self.dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=self.dtype)

    def train_step(self) -> float:
        """Do one weight update and return its average loss."""
        self.model.train()
        rate = learning_rate(self.step, self.config)
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self.optimizer.zero_grad(set_to_none=True)

        total = 0.0
        for part in range(self.config.grad_accum_steps):
            inputs, targets = self.batch(
                self.train_data, self.training_indices(self.step, part)
            )
            with self._precision():
                loss = next_token_loss(self.model(inputs), targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss became {loss.item()} at step {self.step}.")
            scaled = self.scaler.scale(loss / self.config.grad_accum_steps)
            torch.autograd.backward(scaled)
            total += loss.item()

        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        # Skips the update if float16 overflowed, and lowers the scale.
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.step += 1
        return total / self.config.grad_accum_steps

    @torch.no_grad()
    def validation_loss(self) -> float:
        """Average loss over fixed batches spread across the validation data."""
        self.model.eval()
        size = self.config.batch_size
        wanted = min(len(self.val_data), size * self.config.eval_batches)
        indices = [i * len(self.val_data) // wanted for i in range(wanted)]
        total = 0.0
        for start in range(0, wanted, size):
            chunk = indices[start : start + size]
            inputs, targets = self.batch(self.val_data, chunk)
            with self._precision():
                loss = next_token_loss(self.model(inputs), targets)
            total += loss.item() * len(chunk)
        return total / wanted

    def train(self, stop_at: int | None = None) -> float:
        """Train to ``max_steps`` (or ``stop_at``); return the last validation loss."""
        end = self.config.max_steps if stop_at is None else stop_at
        self.output_dir.mkdir(parents=True, exist_ok=True)
        val_loss = float("nan")
        while self.step < end:
            train_loss = self.train_step()
            if self.step % self.config.eval_interval and self.step != end:
                continue
            val_loss = self.validation_loss()
            self._record(train_loss, val_loss)
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save("best.pt")
            self.save("last.pt")
        return val_loss

    def _record(self, train_loss: float, val_loss: float) -> None:
        row = {
            "step": self.step,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "learning_rate": learning_rate(self.step - 1, self.config),
        }
        if self.device.type == "cuda":
            row["gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(row) + "\n")
        print(row, flush=True)

    def save(self, name: str) -> None:
        save_checkpoint(
            self.output_dir / name,
            self.model,
            step=self.step,
            best_val_loss=self.best_val_loss,
            optimizer=self.optimizer,
            train_config=asdict(self.config),
            scaler=self.scaler.state_dict(),
        )

    def resume(self, path: Path) -> None:
        """Carry on from a checkpoint written by :meth:`save`."""
        state = read_checkpoint(path)
        if state["model_config"] != asdict(self.model.config):
            raise ValueError("The checkpoint was made with a different model config.")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"]
        self.best_val_loss = state["best_val_loss"]
        if self.scaler.is_enabled() and state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        if state["cuda_rng"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
