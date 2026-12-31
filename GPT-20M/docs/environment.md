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
