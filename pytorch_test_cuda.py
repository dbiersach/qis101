#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["cupy-cuda13x", "numpy", "torch==2.15.0"]
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu132", marker = "sys_platform == 'win32'" }]
#
# [[tool.uv.index]]
# name = "pytorch-cu132"
# url = "https://download.pytorch.org/whl/cu132"
# explicit = true
# ///
"""pytorch_test_cuda.py

Time matrix multiplication on the CPU and on an NVIDIA GPU.

Run this script from a terminal with:

    uv run pytorch_test_cuda.py

The block at the top of this file gives the script its own copy of PyTorch
with GPU support. The first run on Windows downloads about 2 GB. Without an
NVIDIA GPU, run pytorch_test_cpu.py instead.
"""

import time

# On Windows, PyTorch must load its CUDA libraries before CuPy loads any, so
# torch is imported first. The isort comments keep Ruff from reordering them
# isort: off
import torch
import cupy as cp
import numpy as np
# isort: on

# Test for NVIDIA GPU and CUDA availability
if not torch.cuda.is_available():
    raise SystemExit(
        "PyTorch cannot use a GPU here.\n"
        "With an NVIDIA GPU, run: uv run pytorch_test_cuda.py\n"
        "Without one, run:        uv run pytorch_test_cpu.py"
    )

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA version: {torch.version.cuda}")

# Quick benchmark: multiply two large matrices on the CPU, then on the GPU
size = 5000
a = torch.randn(size, size)
start = time.perf_counter()
c = a @ a
print(f"Torch (CPU): {time.perf_counter() - start:.3f}s")

# The GPU works in the background, so synchronize() waits for it to finish
# before the clock is read
a_gpu = a.cuda()
torch.cuda.synchronize()
start = time.perf_counter()
c_gpu = a_gpu @ a_gpu
torch.cuda.synchronize()
print(f"Torch (GPU): {time.perf_counter() - start:.3f}s")

# CuPy offers the same functions as NumPy, but runs them on the GPU
a_np = np.random.randn(size, size).astype(np.float32)
a_cp = cp.asarray(a_np)

start = time.perf_counter()
np.dot(a_np, a_np)
print(f"NumPy (CPU): {time.perf_counter() - start:.3f}s")

start = time.perf_counter()
cp.dot(a_cp, a_cp)
cp.cuda.Stream.null.synchronize()
print(f" CuPy (GPU): {time.perf_counter() - start:.3f}s")
