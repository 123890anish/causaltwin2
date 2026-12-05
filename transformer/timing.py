"""Timing helper with CUDA synchronization for GPU benchmarking."""

from __future__ import annotations

import time
from typing import Callable, TypeVar

T = TypeVar("T")


def timed(label: str, function: Callable[[], T]) -> T:
    """Measure wall-clock execution time with CUDA synchronization when available."""
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except ImportError:
        torch = None  # type: ignore[assignment]
        has_cuda = False

    if has_cuda and torch is not None:
        torch.cuda.synchronize()

    start = time.perf_counter()
    result = function()

    if has_cuda and torch is not None:
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    print(f"{label}: {elapsed:.2f} seconds")
    return result
