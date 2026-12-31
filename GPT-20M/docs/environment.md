# Environment Snapshot

Recorded during **Milestone 0 (Project Initialization)** on `2026-12-31`.

## System & Hardware

- **OS:** Windows
- **CPU:** 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz
- **RAM:** ~32 GB (31.71 GB usable)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM)
- **NVIDIA Driver / CUDA UMD:** Driver 610.74, CUDA UMD Version 13.3

## Software Toolchain

- **Python:** 3.12.10
- **pip:** 25.0.1
- **Git:** 2.52.0.windows.1
- **Virtual Environment:** `.venv/` inside `GPT-20M/`

## Hardware Notes

- Code must **not** assume CUDA is always available. Device selection should detect `cuda` / `mps` / `cpu` dynamically at runtime.
- With 4 GB of VRAM on the RTX 3050 Laptop GPU, future training configs should keep batch size, context length, and mixed precision in mind.
