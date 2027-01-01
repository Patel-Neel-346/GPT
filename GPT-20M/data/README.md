# Data

Local datasets. Their contents are not committed to Git.

- `raw/`: source text you add yourself.
- `processed/<name>/`: output of `run.py prepare`.

| File | Contents |
| --- | --- |
| `train.bin` | Training token IDs, 16-bit, one after another |
| `val.bin` | Validation token IDs, never trained on |
| `stats.json` | Counts of documents and tokens |

From your own text files (blank lines separate documents):

```bash
python3 run.py prepare --files data/raw/mine.txt --out data/processed/mine
```

The planned dataset is
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(CDLA-Sharing-1.0, training text about 1.9 GB). It has not been downloaded here:

```bash
python3 run.py prepare --hf roneneldan/TinyStories --out data/processed/tinystories
```
