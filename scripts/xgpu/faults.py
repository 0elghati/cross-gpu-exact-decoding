"""Planted faults F1-F5 (README.md). Each must be caught by the check it
targets; exits 1 if any is not.

  faults.py --run runs/xgpu/smoke/rtx4070 --package ~/nvcr-fx-xgpu/smoke-rtx4070 --out faults.json
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import struct
import tempfile
from pathlib import Path

import compare
import package
import run
import uftrace
import yuv


def _flip(path: Path, offset: int) -> None:
    with path.open("r+b") as handle:
        handle.seek(offset)
        value = handle.read(1)[0]
        handle.seek(offset)
        handle.write(bytes([value ^ 1]))


def record_midpoint(stream: Path, index: int) -> int:
    """Byte offset of the middle of the index-th record of a .nvcr file (NVCS header, u64 length + record)."""
    data = stream.read_bytes()
    position = 8
    for _ in range(index):
        position += 8 + struct.unpack_from("<Q", data, position)[0]
    length = struct.unpack_from("<Q", data, position)[0]
    return position + 8 + length // 2


def first_y_index_offset(trace: Path, unit: int) -> int:
    """Byte offset of the first y table index of a unit in a UFTR v1 trace."""
    data = trace.read_bytes()
    position, current = 8, None
    while position < len(data):
        tag = data[position]
        position += 1
        if tag == 1:
            current = struct.unpack_from("<I", data, position)[0]
            position += 9
        elif tag == 2:
            call, _, count = struct.unpack_from("<BBQ", data, position)
            position += 10
            if call == 1 and current == unit and count:
                return position
            position += count * (2 if call == 1 else 1)
        elif tag == 3:
            position += 1
        elif tag == 4:
            position += 13 + struct.unpack_from("<I", data, position + 9)[0]
        elif tag == 5:
            position += 12
        else:
            raise ValueError(f"unknown tag {tag}")
    raise ValueError(f"unit {unit} has no y indexes")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--nvcr", type=Path, default=run.DEFAULT_NVCR)
    parser.add_argument("--bundles", type=Path, default=run.DEFAULT_BUNDLES)
    args = parser.parse_args()

    streams = {s["id"]: s for s in run.load_jsonl(args.run / "streams.jsonl") if s["encode"]["exit"] == 0}
    refs = {r["stream"]: r for r in run.load_jsonl(args.run / "decodes.jsonl")
            if r["role"] == "reference" and r["repeat"] == 1}
    fx = {codec: next(s for s in streams.values() if s["codec"] == codec and s["numerics"] == "nvcr.fx.v1"
                      and refs.get(s["id"], {}).get("yuv"))
          for codec in ("dcvc-rt", "dcvc-uf")}
    results: dict = {}
    scratch = Path(tempfile.mkdtemp(prefix="xgpu-faults-"))
    try:
        # F1: one byte of frame 0 changed in a copy of a reference decode.
        stream = fx["dcvc-rt"]
        ref = refs[stream["id"]]
        copy_yuv = scratch / "f1.yuv"
        shutil.copyfile(args.run / ref["yuv"], copy_yuv)
        _flip(copy_yuv, 0)
        cross = copy.deepcopy(ref)
        cross["plane_hashes"] = yuv.plane_hashes(copy_yuv, stream["width"], stream["height"])
        reasons = compare.classify_fx(stream, ref, cross)["reasons"]
        results["F1"] = {"caught": "frame 0 plane y differs" in reasons, "by": reasons}

        # F2: one y table index changed in a copy of a DCVC-UF trace.
        stream = fx["dcvc-uf"]
        ref = refs[stream["id"]]
        trace = scratch / "f2.trace"
        shutil.copyfile(args.run / ref["trace"]["path"], trace)
        _flip(trace, first_y_index_offset(trace, 1))
        cross = copy.deepcopy(ref)
        cross["trace"]["units"] = uftrace.unit_digests(trace)
        reasons = compare.classify_fx(stream, ref, cross)["reasons"]
        results["F2"] = {"caught": "unit 1 entropy digest differs" in reasons, "by": reasons}

        # F3: one payload byte flipped in the first P unit / chunk of an fx stream.
        # F4: an fx stream decoded with a bundle stripped of its fx plans and programs.
        results["F3"], results["F4"] = {}, {}
        for codec, stream in fx.items():
            ref = refs[stream["id"]]
            w, h = stream["width"], stream["height"]
            bundle = run.bundle_for(args.bundles, codec, stream["cls"])

            broken = scratch / f"f3-{codec}.nvcr"
            shutil.copyfile(args.run / stream["path"], broken)
            _flip(broken, record_midpoint(broken, 1))
            out = scratch / f"f3-{codec}.yuv"
            code, _, tail = run._run(run.decode_argv(args.nvcr, bundle, codec, broken, out))
            written = yuv.count_frames(out, w, h)[0] if out.exists() else 0
            same = written >= 1 and yuv.plane_hashes(out, w, h)[0] == ref["plane_hashes"][0]
            results["F3"][codec] = {"caught": code != 0 and written == 1 and same,
                                    "by": f"exit {code}, {written} frames written, frame 0 equal: {same}; {tail[-300:]}"}

            stripped = scratch / f"f4-{codec}"
            stripped.mkdir()
            for entry in bundle.iterdir():
                if entry.name != "normative" and ".fx.plan" not in entry.name:
                    (stripped / entry.name).symlink_to(entry.resolve())
            out = scratch / f"f4-{codec}.yuv"
            code, _, tail = run._run(run.decode_argv(args.nvcr, stripped, codec, args.run / stream["path"], out))
            written = yuv.count_frames(out, w, h)[0] if out.exists() else 0
            results["F4"][codec] = {"caught": code != 0 and written == 0,
                                    "by": f"exit {code}, {written} frames written; {tail[-300:]}"}

            # F4b: the bundle's fx plans no longer match its programs (one program description changed):
            # the provider's plan/program binding must refuse before any frame.
            rebound = scratch / f"f4b-{codec}"
            rebound.mkdir()
            for entry in bundle.iterdir():
                if entry.name != "normative":
                    (rebound / entry.name).symlink_to(entry.resolve())
            shutil.copytree(bundle / "normative", rebound / "normative")
            program = sorted((rebound / "normative").glob("*.fxprog.json"))[0]
            program.write_text(program.read_text() + "\n")
            out = scratch / f"f4b-{codec}.yuv"
            code, _, tail = run._run(run.decode_argv(args.nvcr, rebound, codec, args.run / stream["path"], out))
            written = yuv.count_frames(out, w, h)[0] if out.exists() else 0
            results.setdefault("F4b", {})[codec] = {
                "caught": code != 0 and written == 0 and "digest mismatch" in tail,
                "by": f"exit {code}, {written} frames written, changed {program.name}; {tail[-300:]}"}

        # F5: one stream byte changed inside a hard-linked copy of the package (same file system).
        expected = sorted(p.relative_to(args.package).as_posix() for p in (args.package / "streams").rglob("*.nvcr"))[0]
        linked = Path(tempfile.mkdtemp(prefix="xgpu-f5-", dir=args.package.parent))
        try:
            bad = package.verify_package(package.tampered_copy(args.package, linked, expected))
        finally:
            shutil.rmtree(linked, ignore_errors=True)
        results["F5"] = {"caught": bad == [expected], "by": bad,
                         "package_unchanged": package.verify_package(args.package) == []}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    def caught(entry: dict) -> bool:
        return entry["caught"] if "caught" in entry else all(caught(v) for v in entry.values())

    args.out.write_text(json.dumps(results, indent=1) + "\n")
    for name, entry in results.items():
        print(name, "caught" if caught(entry) else "NOT CAUGHT")
    return 0 if all(caught(entry) for entry in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
