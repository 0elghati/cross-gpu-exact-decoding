"""Per-unit digests of the UFTR v1 traces written by NVCR's nvcr_dcvcuf_entropy_trace.

Record tags (little-endian): 1 unit begin (u32 unit, u8 frame type, u32 bytes); 2 entropy call
(u8 call 0 z / 1 y, u8 complete, u64 count, count u8 indexes for y only, count i8 symbols);
3 stream end (u8 valid); 4 unit end (u8 ok, u32 frames, u32 code, u32 length, message);
5 trace end (u32 units, u64 frames). A unit's digest covers the raw bytes of its tag-2 and tag-3
records, in order: every y table index, every z and y symbol and the end-of-stream check.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path
from typing import BinaryIO

_CHUNK = 1 << 20


def _read(handle: BinaryIO, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise ValueError(f"truncated trace: wanted {size} bytes, got {len(data)}")
    return data


def _parse(path: Path) -> tuple[list[dict], dict]:
    units: list[dict] = []
    totals: dict | None = None
    current: dict | None = None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        if _read(handle, 8) != b"UFTR" + struct.pack("<I", 1):
            raise ValueError(f"{path}: not a UFTR v1 trace")
        while True:
            tag = handle.read(1)
            if not tag:
                break
            if totals is not None:
                raise ValueError(f"{path}: records after the trace end")
            if tag[0] == 1:
                unit, frame_type, _ = struct.unpack("<IBI", _read(handle, 9))
                current = {"unit": unit, "frame_type": frame_type, "ok": None, "digest": None,
                           "y_decisions": 0, "z_decisions": 0, "end_valid": None}
                digest = hashlib.sha256()
            elif tag[0] == 2:
                if current is None:
                    raise ValueError(f"{path}: entropy record outside a unit")
                header = _read(handle, 10)
                call, _, count = struct.unpack("<BBQ", header)
                digest.update(tag + header)
                remaining = count * (2 if call == 1 else 1)
                while remaining:
                    block = _read(handle, min(remaining, _CHUNK))
                    digest.update(block)
                    remaining -= len(block)
                current["y_decisions" if call == 1 else "z_decisions"] += count
            elif tag[0] == 3:
                if current is None:
                    raise ValueError(f"{path}: stream-end record outside a unit")
                valid = _read(handle, 1)
                digest.update(tag + valid)
                current["end_valid"] = bool(valid[0])
            elif tag[0] == 4:
                if current is None:
                    raise ValueError(f"{path}: unit end without a unit begin")
                ok, _, _, length = struct.unpack("<BIII", _read(handle, 13))
                _read(handle, length)
                current["ok"] = bool(ok)
                current["digest"] = digest.hexdigest()
                units.append(current)
                current = None
            elif tag[0] == 5:
                count, frames = struct.unpack("<IQ", _read(handle, 12))
                totals = {"units": count, "frames": frames}
            else:
                raise ValueError(f"{path}: unknown record tag {tag[0]}")
    if current is not None or totals is None:
        raise ValueError(f"{path}: truncated trace (no trace end)")
    return units, totals


def unit_digests(path: Path) -> list[dict]:
    return _parse(path)[0]


def trace_totals(path: Path) -> dict:
    return _parse(path)[1]
