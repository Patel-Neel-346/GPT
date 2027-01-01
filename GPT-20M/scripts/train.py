"""Train the model.

python scripts/train.py --config configs/gpt20m.json \\
    --data data/processed/tinystories --out checkpoints/run1
"""

import argparse
from pathlib import Path

import torch

from gpt20m.data.prepare import open_tokens
from gpt20m.model import GPT
from gpt20m.training import Trainer, load_config, pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GPT-20M.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="continue last.pt")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    model_config, train_config = load_config(args.config)
    if not args.resume and (args.out / "last.pt").exists():
        parser.error(f"{args.out} already has a run. Use --resume or another --out.")
    torch.manual_seed(train_config.seed)
    device = pick_device(args.device)
    model = GPT(model_config)
    trainer = Trainer(
        model,
        train_config,
        open_tokens(args.data / "train.bin"),
        open_tokens(args.data / "val.bin"),
        args.out,
        device,
    )
    if args.resume:
        trainer.resume(args.out / "last.pt")

    print(f"{model.parameter_count():,} parameters on {device}")
    # Baseline: an untrained model should score about ln(vocab_size).
    print(f"validation loss at step {trainer.step}: {trainer.validation_loss():.3f}")
    trainer.train()


if __name__ == "__main__":
    main()
