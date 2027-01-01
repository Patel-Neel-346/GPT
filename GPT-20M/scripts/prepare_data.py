"""Turn text into train.bin and val.bin.

    python scripts/prepare_data.py --files a.txt b.txt --out data/processed/mine
    python scripts/prepare_data.py --hf roneneldan/TinyStories --limit 10000 \\
        --out data/processed/tinystories

``--files`` treats blank-line separated blocks as documents. ``--hf`` downloads
a Hugging Face dataset: check its licence and size first.
"""

import argparse
import itertools
import json
from collections.abc import Iterator
from pathlib import Path

from gpt20m.data import prepare_dataset


def from_files(paths: list[Path]) -> Iterator[str]:
    for path in paths:
        yield from path.read_text(encoding="utf-8").split("\n\n")


def from_hugging_face(name: str, field: str) -> Iterator[str]:
    from datasets import load_dataset  # slow to import, so only when needed

    for row in load_dataset(name, split="train", streaming=True):
        yield row[field]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--files", nargs="+", type=Path)
    source.add_argument("--hf", help="Hugging Face dataset name")
    parser.add_argument("--field", default="text", help="text column for --hf")
    parser.add_argument("--limit", type=int, help="use only this many documents")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    documents = (
        from_files(args.files) if args.files else from_hugging_face(args.hf, args.field)
    )
    stats = prepare_dataset(
        itertools.islice(documents, args.limit),
        args.out,
        val_fraction=args.val_fraction,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
