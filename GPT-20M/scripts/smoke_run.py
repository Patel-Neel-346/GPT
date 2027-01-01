"""Run the whole pipeline on a tiny model, in about a minute on a CPU.

Uses this project's own documents as text, so nothing is downloaded (apart from
the tokenizer on first use). It proves the parts fit together. It does not make
a useful model: there is far too little text.
"""

import tempfile
from pathlib import Path

import torch

from gpt20m.data import prepare_dataset
from gpt20m.data.prepare import open_tokens
from gpt20m.evaluation import evaluate
from gpt20m.generation import generate
from gpt20m.model import GPT
from gpt20m.tokenizer import GPT2Tokenizer
from gpt20m.training import Trainer, load_config, load_model

ROOT = Path(__file__).resolve().parents[1]
PROMPT = "The model"


def main() -> None:
    files = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    documents = [
        block for f in files for block in f.read_text(encoding="utf-8").split("\n\n")
    ]
    model_config, train_config = load_config(ROOT / "configs" / "tiny.json")
    device = torch.device("cpu")
    tokenizer = GPT2Tokenizer()

    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        print("1. data      ", prepare_dataset(documents, work / "data"))
        torch.manual_seed(train_config.seed)
        model = GPT(model_config)
        print(f"2. model      {model.parameter_count():,} parameters")
        train_tokens = open_tokens(work / "data" / "train.bin")
        val_tokens = open_tokens(work / "data" / "val.bin")
        trainer = Trainer(
            model, train_config, train_tokens, val_tokens, work / "run", device
        )
        before = evaluate(model, train_tokens)["loss"]
        print("3. training")
        trainer.train()
        loaded = load_model(work / "run" / "last.pt", device)
        after = evaluate(loaded, train_tokens)["loss"]
        print(f"4. loss on training text: {before:.2f} -> {after:.2f}")
        print("5. on unseen text:", evaluate(loaded, val_tokens))
        new_ids = generate(
            loaded, tokenizer.encode(PROMPT), max_new_tokens=30, top_k=20, seed=0
        )
        print(f"6. generated: {PROMPT}{tokenizer.decode(new_ids)!r}")


if __name__ == "__main__":
    main()
