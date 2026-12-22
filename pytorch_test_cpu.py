#!/usr/bin/env -S uv run
"""pytorch_test_cpu.py

Time matrix multiplication on the CPU with PyTorch and NumPy.

This script runs on any computer and does not need a GPU. With an NVIDIA
GPU, run pytorch_test_cuda.py to compare the CPU with the GPU.
"""

import time

import numpy as np
import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CPU threads used by PyTorch: {torch.get_num_threads()}")

# Quick benchmark: multiply two large matrices with PyTorch
size = 5000
a = torch.randn(size, size)
start = time.perf_counter()
c = a @ a
print(f"Torch (CPU): {time.perf_counter() - start:.3f}s")

# Multiply two matrices of the same size with NumPy
a_np = np.random.randn(size, size).astype(np.float32)
start = time.perf_counter()
np.dot(a_np, a_np)
print(f"NumPy (CPU): {time.perf_counter() - start:.3f}s")
