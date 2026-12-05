"""Shared helpers: seeding, device selection, CSV output and GPU-synchronised timing."""

from __future__ import annotations

import csv
import random
import time
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import torch


def set_seed(seed: int | None) -> None:
    """Seed Python, NumPy and PyTorch. ``None`` leaves the generators unseeded."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str | None = None) -> torch.device:
    """Return the requested device, or CUDA when available, else CPU."""
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def synchronize(device: torch.device) -> None:
    """Wait for queued GPU work so that wall-clock timings are accurate."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Timer:
    """Context manager that measures wall-clock seconds, synchronising the GPU at both ends."""

    def __init__(self, device: torch.device):
        self.device = device
        self.seconds = 0.0

    def __enter__(self) -> "Timer":
        synchronize(self.device)
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        synchronize(self.device)
        self.seconds = time.perf_counter() - self._start


def write_csv(rows: Iterable[Mapping], path: str | Path) -> Path:
    """Write a list of dictionaries to CSV, creating parent folders. Returns the path."""
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")
    return path
