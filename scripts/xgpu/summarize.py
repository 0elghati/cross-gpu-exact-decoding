"""The campaign's counts, computed from its result files.

  summarize.py --direction 4070-to-5060 STREAMS REFERENCE CROSS VERDICTS \
               --direction 5060-to-4070 STREAMS REFERENCE CROSS VERDICTS --out summary.json

REFERENCE and CROSS are decodes.jsonl files (the encoding GPU's and the other GPU's), VERDICTS is compare.py's output.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
from pathlib import Path

Z95 = 1.959963984540054
QCIF_CIF = ("qcif", "cif")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def wilson(k: int, n: int) -> dict:
    """Wilson score 95 % interval for the proportion k/n."""
    if n == 0:
        return {"k": k, "n": n, "proportion": None, "low": None, "high": None}
    p, z2 = k / n, Z95 * Z95
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return {"k": k, "n": n, "proportion": p, "low": max(0.0, centre - half), "high": min(1.0, centre + half)}


def zero_failure_bound(failures: int, n: int) -> dict:
    """With no failures in n: the design's rule-of-three bound 3/n, and the exact one-sided 95 % bound 1 - 0.05^(1/n)."""
    return {"n": n, "failures": failures,
            "rule_of_three": 3 / n if failures == 0 and n else None,
            "exact_one_sided_95": 1 - 0.05 ** (1 / n) if failures == 0 and n else None}


def error_class(stderr_tail: str) -> str:
    """The last NVCR error line with numbers replaced by N, so failures group by kind."""
    lines = [line for line in stderr_tail.splitlines() if "nvcr:" in line]
    return re.sub(r"\d+", "N", lines[-1].strip())[:240] if lines else "(no nvcr: line)"


def slope_db_per_100(values: list[tuple[int, float]]) -> float | None:
    if len(values) < 2:
        return None
    xs, ys = [x for x, _ in values], [y for _, y in values]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return 100 * sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else None


def p_picture_summary(verdicts: list[dict]) -> dict:
    """P-picture differences at qcif/cif from compare.py's p_stats: max code-value difference, PSNR between the two
    decodes over P frames (finite values; an identical plane is +inf), and drift: per stream, the OLS slope of
    PSNR-Y against frame index and the last-decile minus first-decile mean PSNR-Y."""
    with_stats = [v for v in verdicts if v.get("p_stats")]
    if not with_stats:
        return {"streams": 0}
    diffs = collections.Counter(v["p_stats"]["max_abs_diff"] for v in with_stats)
    finite = {plane: [] for plane in "yuv"}
    identical_y, slopes, decile_deltas = 0, [], []
    for v in with_stats:
        series = []
        for index, planes in enumerate(v["p_stats"]["psnr_between"]):
            if index == 0:
                continue
            for plane, value in zip("yuv", planes):
                if math.isfinite(value):
                    finite[plane].append(value)
            if math.isfinite(planes[0]):
                series.append((index, planes[0]))
            else:
                identical_y += 1
        slope = slope_db_per_100(series)
        if slope is not None:
            slopes.append((slope, v["stream"]))
        tenth = max(1, len(series) // 10)
        if len(series) >= 2 * tenth:
            first = sum(y for _, y in series[:tenth]) / tenth
            last = sum(y for _, y in series[-tenth:]) / tenth
            decile_deltas.append((last - first, v["stream"]))
    return {
        "streams": len(with_stats),
        "max_abs_diff_max": max(diffs),
        "streams_by_max_abs_diff": {str(k): diffs[k] for k in sorted(diffs)},
        "p_frames_with_finite_psnr_y": len(finite["y"]),
        "p_frames_with_identical_y": identical_y,
        "psnr_between_min": {plane: min(values) if values else None for plane, values in finite.items()},
        "psnr_between_max": {plane: max(values) if values else None for plane, values in finite.items()},
        "psnr_between_mean": {plane: sum(values) / len(values) if values else None for plane, values in finite.items()},
        "drift_slope_db_per_100_frames": {"min": min(slopes)[0], "min_stream": min(slopes)[1],
                                          "max": max(slopes)[0], "max_stream": max(slopes)[1]},
        "drift_last_minus_first_decile_db": {"min": min(decile_deltas)[0], "min_stream": min(decile_deltas)[1],
                                             "max": max(decile_deltas)[0], "max_stream": max(decile_deltas)[1]},
    }


def first_divergence(stream: dict, ref: dict | None, cross: dict | None) -> dict:
    """First bad frame under the pass rules (fx: frame 0 differs, or the first frame not written; native: the first
    frame whose hashes differ, or the first not written) and, for DCVC-UF, the first unit whose digest differs."""
    if not ref or not cross:
        return {"frame": None, "unit": None}
    pairs = list(zip(ref["plane_hashes"], cross["plane_hashes"]))
    if stream["numerics"] != "native":
        pairs = pairs[:1]
    frame = next((i for i, (a, b) in enumerate(pairs) if a != b),
                 cross["frames_written"] if cross["frames_written"] < stream["frames"] else None)
    unit = None
    if stream["codec"] == "dcvc-uf" and ref.get("trace") and cross.get("trace"):
        a, b = ref["trace"]["units"], cross["trace"]["units"]
        unit = next((x["unit"] for x, y in zip(a, b) if x["digest"] != y["digest"]),
                    min(len(a), len(b)) if len(a) != len(b) else None)
    return {"frame": frame, "unit": unit}


def cell_summary(streams: list[dict], verdicts: dict, refs: dict, crosses: dict) -> dict:
    codec, numerics = streams[0]["codec"], streams[0]["numerics"]
    rows = [verdicts[s["id"]] for s in streams]
    key = "category" if numerics == "native" else "verdict"
    out = {"streams": len(streams), "frames_encoded": sum(s["frames"] for s in streams),
           "cross_frames_written": sum(crosses[s["id"]]["frames_written"] for s in streams if s["id"] in crosses),
           "outcomes": dict(sorted(collections.Counter(v[key] for v in rows).items()))}
    if numerics != "native":
        passed = [s for s, v in zip(streams, rows) if v[key] == "pass"]
        out["frame0_identical"] = sum(
            1 for s in streams if s["id"] in refs and s["id"] in crosses
            and refs[s["id"]]["plane_hashes"][:1] == crosses[s["id"]]["plane_hashes"][:1]
            and crosses[s["id"]]["plane_hashes"])
        out["p_frames_identical"] = sum(v.get("p_frames_identical", 0) for v in rows)
        out["p_frames_total"] = sum(v.get("p_frames_total", 0) for v in rows)
        out["p_frames_identical_by_class"] = {
            cls: [sum(v.get("p_frames_identical", 0) for s, v in zip(streams, rows) if s["cls"] == cls),
                  sum(v.get("p_frames_total", 0) for s, v in zip(streams, rows) if s["cls"] == cls)]
            for cls in ("qcif", "cif", "720p", "hd")}
        if codec == "dcvc-uf":
            units = y = z = flush = ends = 0
            for s in passed:
                ref_units, cross_units = refs[s["id"]]["trace"]["units"], crosses[s["id"]]["trace"]["units"]
                if [u["digest"] for u in ref_units] != [u["digest"] for u in cross_units]:
                    raise SystemExit(f"{s['id']}: passed, but its unit digests differ from the reference's")
                units += len(cross_units)
                y += sum(u["y_decisions"] for u in cross_units)
                z += sum(u["z_decisions"] for u in cross_units)
                flush += sum(1 for u in cross_units if u["y_decisions"] + u["z_decisions"] == 0)
                ends += sum(1 for u in cross_units if u["end_valid"] is True)
            out["entropy"] = {"streams": len(passed), "units_compared": units, "units_without_entropy_records": flush,
                              "y_symbols_with_index": y, "z_symbols": z, "decisions_compared": y + z,
                              "end_state_checks_true": ends}
        out["p_pictures_qcif_cif"] = p_picture_summary(
            [v for s, v in zip(streams, rows) if s["cls"] in QCIF_CIF])
        out["failures"] = [{"stream": s["id"], "reasons": v.get("reasons"),
                            "first_divergence": first_divergence(s, refs.get(s["id"]), crosses.get(s["id"]))}
                           for s, v in zip(streams, rows) if v[key] != "pass"]
    else:
        stable = [(s, v) for s, v in zip(streams, rows)
                  if v[key] not in ("unstable_on_own_gpu", "missing", "missing_reference", "encode_failed",
                                    "duplicate_records", "invalid_pairing")]
        not_exact = [(s, v) for s, v in stable if v[key] != "bit_exact"]
        out["stable_on_own_gpu"] = len(stable)
        out["not_bit_exact"] = wilson(len(not_exact), len(stable))
        out["first_bad_frame"] = dict(sorted(collections.Counter(str(v.get("first_bad_frame")) for _, v in not_exact)
                                             .items()))
        out["cross_frames_written_by_stream"] = dict(sorted(collections.Counter(
            str(crosses[s["id"]]["frames_written"]) for s, _ in not_exact).items()))
        out["cross_exit"] = dict(sorted(collections.Counter(str(crosses[s["id"]]["exit"]) for s, _ in not_exact)
                                        .items()))
        out["error_classes"] = dict(collections.Counter(error_class(crosses[s["id"]]["stderr_tail"])
                                                        for s, _ in not_exact).most_common())
        # A decode refused for lack of device memory never reached the entropy decoder: it says nothing either way.
        oom = sum(1 for s, _ in not_exact if "resource exhausted" in error_class(crosses[s["id"]]["stderr_tail"]))
        out["entropy_desync"] = sum(1 for s, _ in not_exact if ".rans:" in error_class(crosses[s["id"]]["stderr_tail"]))
        out["out_of_memory"] = oom
        out["not_bit_exact_when_decoded"] = wilson(len(not_exact) - oom, len(stable) - oom)
        if codec == "dcvc-uf":
            out["first_divergent_unit"] = dict(sorted(collections.Counter(
                str(first_divergence(s, refs.get(s["id"]), crosses.get(s["id"]))["unit"])
                for s, _ in not_exact).items()))
    return out


def reference_summary(streams: list[dict], references: list[dict]) -> dict:
    by = collections.defaultdict(list)
    for r in references:
        if r["role"] == "reference":
            by[r["stream"]].append(r)
    complete = sum(1 for s in streams for r in by[s["id"]]
                   if r["exit"] == 0 and r["frames_written"] == s["frames"] and r["leftover_bytes"] == 0)
    native_twice_equal = sum(1 for s in streams if s["numerics"] == "native" and len(by[s["id"]]) == 2
                             and by[s["id"]][0]["plane_hashes"] == by[s["id"]][1]["plane_hashes"])
    traces = [r["trace"] for s in streams for r in by[s["id"]] if s["codec"] == "dcvc-uf"]
    return {"decodes": sum(len(by[s["id"]]) for s in streams), "complete": complete,
            "native_streams": sum(1 for s in streams if s["numerics"] == "native"),
            "native_decoded_twice_identical": native_twice_equal,
            "uf_traces": len(traces), "uf_traces_exit0": sum(1 for t in traces if t and t["exit"] == 0),
            "uf_traces_yuv_matches_cli": sum(1 for t in traces if t and t["yuv_matches_cli"])}


def direction_summary(paths: list[Path]) -> tuple[dict, dict]:
    streams, references, crosses_all, verdict_rows = (load(p) for p in paths)
    verdicts = {v["stream"]: v for v in verdict_rows}
    refs = {r["stream"]: r for r in references if r["role"] == "reference" and r["repeat"] == 1}
    crosses = {r["stream"]: r for r in crosses_all if r["role"] == "cross"}
    cells, by_cell = {}, collections.defaultdict(list)
    for s in streams:
        by_cell[(s["codec"], s["numerics"])].append(s)
    for (codec, numerics), group in sorted(by_cell.items()):
        cells[f"{codec}/{numerics}"] = cell_summary(group, verdicts, refs, crosses)
    gpus = {"encoder_gpu": sorted({s["encoder_gpu"] for s in streams}),
            "cross_gpu": sorted({r["gpu"] for r in crosses.values()})}
    return {"files": [str(p) for p in paths], **gpus, "reference_decodes": reference_summary(streams, references),
            "cells": cells}, {k: v for k, v in cells.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--direction", nargs=5, action="append", required=True,
                        metavar=("NAME", "STREAMS", "REFERENCE", "CROSS", "VERDICTS"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = {"directions": {}, "pooled": {}}
    pooled = collections.defaultdict(lambda: [0, 0])  # (codec/numerics) -> [k, n]
    decoded = collections.defaultdict(lambda: [0, 0])  # native, out-of-memory refusals left out
    for name, *paths in args.direction:
        summary["directions"][name], cells = direction_summary([Path(p) for p in paths])
        for cell, data in cells.items():
            if cell.endswith("native"):
                pooled[cell][0] += data["not_bit_exact"]["k"]
                pooled[cell][1] += data["not_bit_exact"]["n"]
                decoded[cell][0] += data["not_bit_exact_when_decoded"]["k"]
                decoded[cell][1] += data["not_bit_exact_when_decoded"]["n"]
            else:
                pooled[cell][0] += data["streams"] - data["outcomes"].get("pass", 0)
                pooled[cell][1] += data["streams"]
    fx = {c: v for c, v in pooled.items() if not c.endswith("native")}
    native = {c: v for c, v in pooled.items() if c.endswith("native")}
    summary["pooled"] = {
        "fx_failures_per_codec": {c: zero_failure_bound(*v) for c, v in sorted(fx.items())},
        "fx_failures_all": zero_failure_bound(sum(v[0] for v in fx.values()), sum(v[1] for v in fx.values())),
        "native_not_bit_exact_per_codec": {c: wilson(*v) for c, v in sorted(native.items())},
        "native_not_bit_exact_all": wilson(sum(v[0] for v in native.values()), sum(v[1] for v in native.values())),
        "native_not_bit_exact_when_decoded_per_codec": {c: wilson(*v) for c, v in sorted(decoded.items())},
        "native_not_bit_exact_when_decoded_all": wilson(sum(v[0] for v in decoded.values()),
                                                        sum(v[1] for v in decoded.values())),
        "native_entropy_desync_all": sum(c["entropy_desync"] for d in summary["directions"].values()
                                         for name, c in d["cells"].items() if name.endswith("native")),
        "native_out_of_memory_all": sum(c["out_of_memory"] for d in summary["directions"].values()
                                        for name, c in d["cells"].items() if name.endswith("native")),
        "fx_cross_frames_written": sum(c["cross_frames_written"] for d in summary["directions"].values()
                                       for name, c in d["cells"].items() if not name.endswith("native")),
        "uf_fx_units_compared": sum(c["entropy"]["units_compared"] for d in summary["directions"].values()
                                    for c in d["cells"].values() if "entropy" in c),
        "uf_fx_entropy_decisions_compared": sum(c["entropy"]["decisions_compared"]
                                                for d in summary["directions"].values()
                                                for c in d["cells"].values() if "entropy" in c),
    }
    args.out.write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    print(json.dumps(summary["pooled"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
