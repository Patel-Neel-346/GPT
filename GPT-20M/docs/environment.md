# Environment Snapshot

Recorded during **Milestone 0 (Project Initialization)** on `2026-12-31`.

## System & Hardware

- **OS:** Windows
- **CPU:** 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz
- **RAM:** ~32 GB (31.71 GB usable)
- **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU (4,096 MiB VRAM)
- **NVIDIA Driver / CUDA UMD:** Driver 610.74, CUDA UMD Version 13.3

## Software Toolchain

- **Python:** 3.12.10
- **pip:** 26.3.1
- **Git:** 2.52.0.windows.1
- **PyTorch:** `2.6.0+cu124` (`torch.cuda.is_available() == True`)
- **tiktoken:** `0.14.0`
- **datasets:** `5.2.0` *(Note: `pyarrow._dataset` DLL is currently blocked by Windows Application Control on this machine; importing `datasets` fails until allowed or replaced.)*
- **pytest:** `9.2.0`
- **ruff:** `0.17.8`
- **Virtual Environment:** `.venv/` inside `GPT-20M/`

## Hardware Notes

- Code must **not** assume CUDA is always available. Device selection should detect `cuda` / `mps` / `cpu` dynamically at runtime.
- With 4 GB of VRAM on the RTX 3050 Laptop GPU, future training configs should keep batch size, context length, and mixed precision in mind.

---

# Office PC (no GPU)

Recorded on `2027-01-01`. The sections above describe the original laptop.

- **OS:** Linux Mint 22.3
- **CPU:** Intel Core i5-4690 @ 3.50GHz (4 cores)
- **RAM:** ~15 GB
- **GPU:** no CUDA (`torch.cuda.is_available() == False`)
- **Python:** 3.12.3, **pip:** 26.3.1, **Git:** 2.43.0
- **PyTorch:** `2.16.0+cpu`
- **tiktoken:** `0.14.0`, **datasets:** `5.2.0` (imports fine here)
- **pytest:** `9.2.0`, **ruff:** `0.17.8`, **mypy:** `2.5.0`

Use this machine for writing and testing code. Do real training on a GPU.
The laptop had PyTorch 2.6.0, so run the tests again after switching machines.

---

# Google Colab

For training only. Not used yet, so no versions are recorded.

- Choose the **T4 GPU** runtime. It trains in `float16`.
- Colab deletes its disk after a session. The notebook keeps data and checkpoints
  on Google Drive.
- Free sessions can end without warning; run the notebook again to resume.
