"""Per-frame statistics of planar 8-bit YUV 4:2:0 files, read one frame at a time."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Iterator

import numpy as np


def frame_size(width: int, height: int) -> int:
    return width * height * 3 // 2


def count_frames(path: Path, width: int, height: int) -> tuple[int, int]:
    """Whole frames in the file and the bytes left over after them."""
    return divmod(path.stat().st_size, frame_size(width, height))


def _planes(path: Path, width: int, height: int, limit: int | None = None) -> Iterator[list[np.ndarray]]:
    luma, size = width * height, frame_size(width, height)
    whole, _ = count_frames(path, width, height)
    count = whole if limit is None else min(whole, limit)
    with path.open("rb") as handle:
        for _ in range(count):
            frame = np.frombuffer(handle.read(size), dtype=np.uint8)
            yield [frame[:luma], frame[luma: luma + luma // 4], frame[luma + luma // 4:]]


def plane_hashes(path: Path, width: int, height: int) -> list[list[str]]:
    return [[hashlib.sha256(plane.tobytes()).hexdigest() for plane in planes]
            for planes in _planes(path, width, height)]


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.int32) - b.astype(np.int32)) ** 2))
    return math.inf if mse == 0 else 10 * math.log10(255**2 / mse)


def psnr(decoded: Path, source: Path, width: int, height: int) -> list[list[float]]:
    """Per decoded frame, PSNR of Y, U and V against the source frame with the same index."""
    whole, _ = count_frames(decoded, width, height)
    return [[_psnr(d, s) for d, s in zip(dec, src)]
            for dec, src in zip(_planes(decoded, width, height), _planes(source, width, height, whole))]


def max_abs_diff(a: Path, b: Path, width: int, height: int) -> list[int]:
    return [max(int(np.max(np.abs(x.astype(np.int16) - y.astype(np.int16)))) for x, y in zip(pa, pb))
            for pa, pb in zip(_planes(a, width, height), _planes(b, width, height))]
