__all__ = [
    "rng",
    "DEFAULT_WARMUP_ITERATIONS",
    "DEFAULT_TIMING_ITERATIONS",
    "BYTES_PER_FLOAT32",
    "vectorized_matmul",
    "fused_gelu",
    "tiled_matmul",
]


import numpy as np

rng = np.random.default_rng(7)

import time
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings

from ..foundation.tensor import Tensor
from ..foundation.layers import Linear, Sequential
from .profiling import Profiler

DEFAULT_WARMUP_ITERATIONS = 2  # Default warmup iterations for timing
DEFAULT_TIMING_ITERATIONS = 5  # Default timing iterations for measurement
BYTES_PER_FLOAT32 = 4  # Standard float32 size in bytes


def vectorized_matmul(a: Tensor, b: Tensor) -> Tensor:
    """
    High-performance matrix multiplication using vectorized operations.

    This implementation leverages optimized BLAS libraries that use:
    - SIMD instructions for parallel computation
    - Cache-blocking for memory efficiency
    - Multi-threading for CPU parallelization
    """

    # Input validation matrice for maultiplication
    if len(a.shape) < 2 or len(b.shape) < 2:
        raise ValueError(
            f"Matrix mutiplication requires 2D+ tensors\n"
            f"Got {len(a.shape)}D and {len(b.shape)}D tensors\n"
            f"Matrix multiplication computes dot product between rows and columns, which requires at least 2D tensors\n"
            f"Add dimensions with reshape: a.reshape(1, {a.shape[-1] if len(a.shape) >=1 else 'n'}) for a row vector"
        )

    if a.shape[-1] != b.shape[-2]:
        raise ValueError(
            f"Matrix multiplication shape mismatch: {a.shape} @ {b.shape}\n"
            f" Inner dimensions don't match: a.shape[-1]={a.shape[-1]} vs b.shape[-2]={b.shape[-2]}\n"
            f" For A @ B, each row of A (length {a.shape[-1]}) must match each column of B (length {b.shape[-2]})\n"
            f" Try: b.reshape({a.shape[-1]}, -1) or a.reshape(-1, {b.shape[-2]})"
        )

    # Use NumPy's highly optimized matrix multiplication
    # This calls BLAS GEMM (General Matrix Multiply), which uses:
    # - SIMD vectorization for parallel arithmetic
    # - Cache blocking for memory efficiency
    # - Multi-threading on multicore systems
    result_data = np.matmul(a.data, b.data)

    return Tensor(result_data)


def fused_gelu(x: Tensor) -> Tensor:
    """
    Fused GELU activation that combines all operations in a single kernel.

    GELU combines the benefits of ReLU and sigmoid:
    - Smooth everywhere (unlike ReLU's discontinuity at 0)
    - Non-saturating for positive values (unlike sigmoid)
    - Probabilistic interpretation: x * P(X ≤ x) where X ~ N(0,1)

    Args:
        x: Input tensor to apply GELU activation

    Returns:
        GELU-activated tensor (same shape as input)
    """

    # Mathematical constant for GELU approximation
    sqrt_2_over_pi = np.sqrt(2.0 / np.pi)

    # Fused GELU computation - all operations in single expression
    # By computing the full expression in a single line, we avoid creating intermediate
    # Tensor objects. Note: NumPy still allocates temporary arrays internally —
    # real kernel fusion requires compiled frameworks like XLA or torch.compile.
    result_data = (
        0.5 * x.data * (1.0 + np.tanh(sqrt_2_over_pi * (x.data + 0.044715 * x.data**3)))
    )

    return Tensor(result_data)


def tiled_matmul(a: Tensor, b: Tensor, tile_size: int = 64) -> Tensor:
    """
    Cache-aware matrix multiplication using tiling/blocking.

    Demonstrates blocking algorithm for cache optimization by breaking
    large matrix multiplications into cache-sized chunks.

    Args:
        a: First matrix (M×K)
        b: Second matrix (K×N)
        tile_size: Block size for cache efficiency (default: 64)

    Returns:
        Result matrix (M×N)
    """

    # Input validation
    if len(a.shape) < 2 or len(b.shape) < 2:
        raise ValueError(
            f"Tiled matrix multiplication requires 2D+ tensors\n"
            f"  ❌ Got shapes {a.shape} and {b.shape} ({len(a.shape)}D and {len(b.shape)}D tensors)\n"
            f"  💡 Tiling partitions matrices into cache-sized blocks, which requires 2D structure\n"
            f"  🔧 Add dimensions with reshape: tensor.reshape(1, -1) for row vector or tensor.reshape(-1, 1) for column"
        )

    if a.shape[-1] != b.shape[-2]:
        raise ValueError(
            f"Tiled matrix multiplication shape mismatch: {a.shape} @ {b.shape}\n"
            f"  ❌ Inner dimensions don't match: a.shape[-1]={a.shape[-1]} vs b.shape[-2]={b.shape[-2]}\n"
            f"  💡 Each tile of A's columns must align with tiles of B's rows for block multiplication\n"
            f"  🔧 Reshape to align: b.reshape({a.shape[-1]}, -1) or transpose if dimensions are swapped"
        )

    # For educational purposes, we use NumPy's matmul which already
    # implements cache-aware tiling via BLAS libraries (MKL, OpenBLAS)
    # These libraries automatically partition large matrices into
    # cache-sized blocks for optimal performance

    c = np.zeros((a.shape[-2], b.shape[-1]))

    # In a full educational implementation, you would write:
    for i_tile in range(0, a.shape[-2], tile_size):
        for j_tile in range(0, b.shape[-1], tile_size):
            for k_tile in range(0, a.shape[-1], tile_size):
                # Multiply tile blocks that fit in cache
                c[i_tile : i_tile + tile_size, j_tile : j_tile + tile_size] += (
                    a.data[i_tile : i_tile + tile_size, k_tile : k_tile + tile_size]
                    @ b.data[k_tile : k_tile + tile_size, j_tile : j_tile + tile_size]
                )

    return Tensor(c)
