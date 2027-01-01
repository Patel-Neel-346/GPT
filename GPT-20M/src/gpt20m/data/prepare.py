"""Turn raw documents into token files ready for training.

Steps: clean each document, drop repeats, split into training and validation,
tokenize, and save each split as a flat file of ``uint16`` token IDs (every
GPT-2 ID fits in 16 bits).
"""

import hashlib
import json
import unicodedata
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from gpt20m.tokenizer import GPT2Tokenizer


def clean_text(text: str) -> str:
    """Normalise Unicode and line endings, and trim surrounding space."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n")
    return text.replace("\x00", "").strip()


def prepare_dataset(
    documents: Iterable[str], output_dir: Path, *, val_fraction: float = 0.1
) -> dict[str, int]:
    """Write ``train.bin``, ``val.bin`` and ``stats.json`` to ``output_dir``.

    A document's split is decided by a hash of its text. The same text always
    lands in the same split, so training and validation cannot share documents.

    Returns:
        Counts of documents and tokens.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be between 0 and 1, got {val_fraction}.")
    tokenizer = GPT2Tokenizer()
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = dict.fromkeys(
        ("documents", "empty", "duplicates", "train_tokens", "val_tokens"), 0
    )
    seen: set[bytes] = set()

    with (
        (output_dir / "train.bin").open("wb") as train,
        (output_dir / "val.bin").open("wb") as val,
    ):
        for raw in documents:
            text = clean_text(raw)
            if not text:
                stats["empty"] += 1
                continue
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            if digest in seen:
                stats["duplicates"] += 1
                continue
            seen.add(digest)

            # The marker written inside a document is treated as that marker.
            ids = tokenizer.encode(text, allow_special=True)
            ids.append(tokenizer.eot_token_id)
            share = int.from_bytes(digest[:8], "big") / 2**64
            split, file = ("val", val) if share < val_fraction else ("train", train)
            np.asarray(ids, dtype=np.uint16).tofile(file)
            stats["documents"] += 1
            stats[f"{split}_tokens"] += len(ids)

    text_stats = json.dumps(stats, indent=2) + "\n"
    (output_dir / "stats.json").write_text(text_stats, encoding="utf-8")
    return stats


def open_tokens(path: Path) -> np.ndarray:
    """Memory-map a token file, so it is read from disk as needed."""
    if path.stat().st_size == 0:
        raise ValueError(f"{path} is empty. Use more documents.")
    return np.memmap(path, dtype=np.uint16, mode="r")
