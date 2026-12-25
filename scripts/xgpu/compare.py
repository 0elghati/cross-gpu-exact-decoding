"""Pass rules of the cross-GPU campaign (README.md).

  compare.py --streams S.jsonl --reference R.jsonl --cross C.jsonl --out verdicts.jsonl
             [--reference-root DIR --cross-root DIR]   (P-picture statistics from kept decodes)
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path

import yuv

GARBAGE_DB = 5.0
PLANES = ("y", "u", "v")


def _complete(stream: dict, record: dict) -> bool:
    return record["exit"] == 0 and record["frames_written"] == stream["frames"] and record["leftover_bytes"] == 0


def _trace_reasons(ref: dict, cross: dict) -> list[str]:
    reasons = []
    for side, record in (("reference", ref), ("cross", cross)):
        trace = record.get("trace")
        if trace is None:
            reasons.append(f"no entropy trace for the {side} decode")
            continue
        if trace.get("error"):
            reasons.append(f"trace unreadable on the {side} decode: {trace['error']}")
        if trace["exit"] != 0:
            reasons.append(f"trace tool exit {trace['exit']} on the {side} decode")
        if not trace["yuv_matches_cli"]:
            reasons.append(f"trace tool and CLI disagree on the {side} decode")
    if reasons:
        return reasons
    a, b = ref["trace"]["units"], cross["trace"]["units"]
    for unit_a, unit_b in zip(a, b):
        if unit_a["digest"] != unit_b["digest"]:
            return [f"unit {unit_a['unit']} entropy digest differs"]
    if len(a) != len(b):
        return [f"trace unit counts differ ({len(a)} vs {len(b)})"]
    return []


def classify_fx(stream: dict, ref: dict, cross: dict) -> dict:
    """Passes when the cross decode is complete, frame 0 equals the reference's plane by plane, and
    (DCVC-UF) every unit's entropy digest matches. P pictures may differ; they are counted."""
    reasons = []
    if not _complete(stream, ref):
        reasons.append("reference decode incomplete")
    if cross["exit"] != 0:
        reasons.append(f"exit {cross['exit']}")
    if cross["frames_written"] != stream["frames"]:
        reasons.append(f"wrote {cross['frames_written']} of {stream['frames']} frames")
    if cross["leftover_bytes"]:
        reasons.append(f"partial trailing frame ({cross['leftover_bytes']} bytes)")
    if ref["plane_hashes"] and cross["plane_hashes"]:
        for plane, a, b in zip(PLANES, ref["plane_hashes"][0], cross["plane_hashes"][0]):
            if a != b:
                reasons.append(f"frame 0 plane {plane} differs")
    elif not reasons:
        reasons.append("no frame 0")
    if stream["codec"] == "dcvc-uf":
        reasons += _trace_reasons(ref, cross)
    pairs = list(zip(ref["plane_hashes"][1:], cross["plane_hashes"][1:]))
    return {"verdict": "fail" if reasons else "pass", "reasons": reasons,
            "p_frames_identical": sum(a == b for a, b in pairs), "p_frames_total": stream["frames"] - 1}


def _garbage(ref_psnr: float, cross_psnr: float) -> bool:
    if math.isinf(ref_psnr) and math.isinf(cross_psnr):
        return False
    return ref_psnr - cross_psnr > GARBAGE_DB


def classify_native(stream: dict, refs: list[dict], cross: dict) -> dict:
    """C13's rule: bit-exact, completed but not bit-exact, a clean failure (exit 1 with an NVCR error),
    or silent garbage (a written frame more than GARBAGE_DB below the reference's PSNR-Y against the
    source). Also: incomplete_without_error (exit 0, frames missing) and crashed (any other exit). A
    stream whose two own-GPU decodes fail or differ is unstable and kept out of the cross-GPU counts."""
    first, second = refs
    if (not _complete(stream, first) or first["exit"] != second["exit"]
            or first["plane_hashes"] != second["plane_hashes"]):
        return {"category": "unstable_on_own_gpu", "first_bad_frame": None}
    ref = first
    if _complete(stream, cross) and cross["plane_hashes"] == ref["plane_hashes"]:
        return {"category": "bit_exact", "first_bad_frame": None}
    differing = [i for i, (a, b) in enumerate(zip(ref["plane_hashes"], cross["plane_hashes"])) if a != b]
    for index in differing:
        if _garbage(ref["psnr"][index][0], cross["psnr"][index][0]):
            return {"category": "silent_garbage", "first_bad_frame": index}
    first_bad = differing[0] if differing else cross["frames_written"]
    if cross["exit"] == 0:
        complete = _complete(stream, cross)
        return {"category": "completed_not_bit_exact" if complete else "incomplete_without_error",
                "first_bad_frame": first_bad}
    defined_error = cross["exit"] == 1 and "nvcr:" in cross.get("stderr_tail", "")
    return {"category": "clean_failure" if defined_error else "crashed", "first_bad_frame": first_bad}


def p_picture_stats(ref_yuv: Path, cross_yuv: Path, width: int, height: int) -> dict:
    return {"max_abs_diff": max(yuv.max_abs_diff(ref_yuv, cross_yuv, width, height), default=0),
            "psnr_between": yuv.psnr(cross_yuv, ref_yuv, width, height)}


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def pairing_problems(stream: dict, refs: list[dict], cross: dict, allow_same_gpu: bool) -> list[str]:
    """Why these decodes cannot be compared: other stream bytes, a reference not decoded on the encoding
    GPU, or a cross decode on the encoding GPU (allowed only for smoke runs)."""
    problems = []
    for record in refs + [cross]:
        if record.get("stream_sha256") != stream["stream_sha256"]:
            problems.append(f"{record['role']} {record['repeat']} decoded other stream bytes")
    if any(record["gpu"] != stream["encoder_gpu"] for record in refs):
        problems.append("a reference decode was not run on the encoding GPU")
    if cross["gpu"] == stream["encoder_gpu"] and not allow_same_gpu:
        problems.append("the cross decode ran on the encoding GPU")
    return problems


def build_verdicts(streams: list[dict], references: list[dict], crosses: list[dict], allow_same_gpu: bool = False,
                   reference_root: Path | None = None, cross_root: Path | None = None) -> list[dict]:
    """One verdict per stream record, so a stream without results is counted, not dropped."""
    refs = collections.defaultdict(lambda: collections.defaultdict(list))
    for record in references:
        if record["role"] == "reference":
            refs[record["stream"]][record["repeat"]].append(record)
    cross_by_stream = collections.defaultdict(list)
    for record in crosses:
        if record["role"] == "cross":
            cross_by_stream[record["stream"]].append(record)
    verdicts = []
    for stream in streams:
        key = "category" if stream["numerics"] == "native" else "verdict"
        verdict = {"stream": stream["id"], "codec": stream["codec"], "numerics": stream["numerics"],
                   "frames": stream.get("frames"), "encoder_gpu": stream.get("encoder_gpu")}
        verdicts.append(verdict)
        repeats = refs[stream["id"]]
        found = cross_by_stream[stream["id"]]
        needed = (1, 2) if stream["numerics"] == "native" else (1,)
        if stream["encode"]["exit"] != 0:
            verdict[key] = "encode_failed"
        elif len(found) > 1 or any(len(repeats[r]) > 1 for r in needed):
            verdict[key] = "duplicate_records"
        elif not found:
            verdict[key] = "missing"
        elif any(not repeats[r] for r in needed):
            verdict[key] = "missing_reference"
        else:
            cross, ref_list = found[0], [repeats[r][0] for r in needed]
            verdict["cross_gpu"] = cross["gpu"]
            problems = pairing_problems(stream, ref_list, cross, allow_same_gpu)
            if problems:
                verdict.update({key: "invalid_pairing", "reasons": problems})
            elif stream["numerics"] == "native":
                verdict.update(classify_native(stream, ref_list, cross))
            else:
                verdict.update(classify_fx(stream, ref_list[0], cross))
                if reference_root and cross_root and ref_list[0].get("yuv") and cross.get("yuv"):
                    verdict["p_stats"] = p_picture_stats(reference_root / ref_list[0]["yuv"], cross_root / cross["yuv"],
                                                         stream["width"], stream["height"])
    return verdicts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--streams", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--cross", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--cross-root", type=Path)
    parser.add_argument("--allow-same-gpu", action="store_true", help="smoke runs only")
    args = parser.parse_args()

    verdicts = build_verdicts(_load(args.streams), _load(args.reference), _load(args.cross), args.allow_same_gpu,
                              args.reference_root, args.cross_root)
    summary = collections.Counter((v["codec"], v["numerics"], v.get("verdict") or v.get("category"))
                                  for v in verdicts)
    with args.out.open("w") as out:
        for verdict in verdicts:
            out.write(json.dumps(verdict) + "\n")
    for key, count in sorted(summary.items()):
        print(*key, count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
