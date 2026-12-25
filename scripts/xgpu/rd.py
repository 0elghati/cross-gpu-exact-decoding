"""Rate-distortion of the cross-GPU campaign's streams: nvcr.fx.v1 against native, per codec, sequence and encoding
GPU, from the records already in each package (no decoding). Not part of the campaign's pass rule.

Quality is NVCR's contract decoded-yuv420p8-pooled-plane-6-1-1-v1 (per-plane SSE pooled over the sequence, plane
PSNRs weighted 6:1:1), with the per-frame SSE recovered from the per-frame plane PSNR in decodes.jsonl; the mean of
per-frame PSNR-YUV 6:1:1 (what the CLI reports) is computed alongside. Rate is file_bpp: 8 x stream file bytes /
(width x height x frames). BD-rate is NVCR's scripts/measurement_metrics.py bd_rate (PCHIP on log rate, quality
overlap only), imported from --nvcr.

  rd.py --package ~/nvcr-fx-xgpu/from-rtx4070 --package ~/nvcr-fx-xgpu/from-rtx5060 --nvcr ~/NVCR --out rd.json
(run with a Python that has SciPy)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

WEIGHTS = (6, 1, 1)
BLOCK = 64  # frames per block of the PSNR-Y-over-time diagnostic
METRICS = ("pooled_yuv", "mean_frame_yuv", "pooled_y", "pooled_u", "pooled_v")


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def quality(stream: dict, decode: dict) -> dict:
    """Pooled-plane and mean-frame PSNR-YUV 6:1:1 from per-frame plane PSNR (yuv.psnr: 10 log10(255^2 / MSE))."""
    w, h, n = stream["width"], stream["height"], stream["frames"]
    if decode["exit"] != 0 or decode["frames_written"] != n or decode["leftover_bytes"] or len(decode["psnr"]) != n:
        raise SystemExit(f"{stream['id']}: reference decode incomplete")
    samples = (w * h, w * h // 4, w * h // 4)
    sse, residual = [0, 0, 0], 0.0
    for frame in decode["psnr"]:
        for plane, value in enumerate(frame):
            exact = 0.0 if math.isinf(value) else samples[plane] * 255 ** 2 / 10 ** (value / 10)
            residual = max(residual, abs(exact - round(exact)))
            sse[plane] += round(exact)
    pooled = [math.inf if s == 0 else 10 * math.log10(255 ** 2 * samples[p] * n / s) for p, s in enumerate(sse)]
    means = [statistics.fmean(frame[p] for frame in decode["psnr"]) for p in range(3)]
    weigh = lambda v: sum(a * b for a, b in zip(WEIGHTS, v)) / sum(WEIGHTS)
    blocks = [statistics.fmean(frame[0] for frame in decode["psnr"][b:b + BLOCK]) for b in range(0, n, BLOCK)]
    return {"pooled_yuv": weigh(pooled), "pooled_y": pooled[0], "pooled_u": pooled[1], "pooled_v": pooled[2],
            "mean_frame_yuv": weigh(means), "bpp": 8 * stream["bytes"] / (w * h * n),
            "y_block_means": blocks, "sse_recovery_residual": residual}


def curves(packages: list[Path]) -> dict:
    """(encoder_gpu, codec, numerics, sequence) -> points in QP order, each with the stream's class and frames."""
    out = collections.defaultdict(list)
    for package in packages:
        refs = {d["stream"]: d for d in load(package / "decodes.jsonl") if d["role"] == "reference" and d["repeat"] == 1}
        for s in load(package / "streams.jsonl"):
            if s["encode"]["exit"] != 0:
                raise SystemExit(f"{s['id']}: encode failed")
            out[(s["encoder_gpu"], s["codec"], s["numerics"], s["sequence"])].append(
                {"qp": s["qp"], "cls": s["cls"], "frames": s["frames"], **quality(s, refs[s["id"]])})
    for points in out.values():
        points.sort(key=lambda p: p["qp"])
    return out


def bd(bd_rate, reference: list[dict], candidate: list[dict], metric: str) -> dict:
    try:
        result = bd_rate([[p["bpp"], p[metric]] for p in reference], [[p["bpp"], p[metric]] for p in candidate])
    except ValueError as error:  # non-monotonic curve or no overlap: a finding, not repaired
        return {"bd_rate_percent": None, "error": str(error)}
    return {"bd_rate_percent": result["bd_rate_percent"], "quality_bounds": result["quality_bounds"]}


def stats(values: list[float]) -> dict:
    return {"n": len(values), "mean": statistics.fmean(values), "min": min(values), "max": max(values)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, action="append", required=True)
    parser.add_argument("--nvcr", type=Path, required=True, help="NVCR checkout holding scripts/measurement_metrics.py")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    metrics_file = args.nvcr / "scripts" / "measurement_metrics.py"
    sys.path.insert(0, str(metrics_file.parent))
    from measurement_metrics import QUALITY_CONTRACT, bd_rate  # noqa: E402
    import scipy  # noqa: E402

    data = curves(args.package)
    gpus = sorted({k[0] for k in data})
    codecs = sorted({k[1] for k in data})
    comparisons = {}  # name -> codec -> sequence -> metric -> bd
    pairs = [(f"fx_vs_native_{g}", (g, "native"), (g, "nvcr.fx.v1")) for g in gpus]
    if len(gpus) == 2:
        pairs += [(f"{n}_{gpus[1]}_vs_{gpus[0]}", (gpus[0], n), (gpus[1], n)) for n in ("nvcr.fx.v1", "native")]
    for name, (g_ref, n_ref), (g_cand, n_cand) in pairs:
        for codec in codecs:
            rows = {}
            for seq in sorted({k[3] for k in data if k[1] == codec}):
                ref, cand = data[(g_ref, codec, n_ref, seq)], data[(g_cand, codec, n_cand, seq)]
                rows[seq] = {"cls": ref[0]["cls"], "frames": ref[0]["frames"],
                             **{m: bd(bd_rate, ref, cand, m) for m in METRICS},
                             "equal_qp_delta_db": [c["pooled_yuv"] - r["pooled_yuv"] for r, c in zip(ref, cand)],
                             "equal_qp_rate_change_percent": [100 * (c["bpp"] / r["bpp"] - 1) for r, c in zip(ref, cand)],
                             "equal_qp_y_block_delta_db": [[b - a for a, b in zip(r["y_block_means"], c["y_block_means"])]
                                                           for r, c in zip(ref, cand)]}
            summary = {}
            for metric in METRICS:
                values = [r[metric]["bd_rate_percent"] for r in rows.values() if r[metric]["bd_rate_percent"] is not None]
                by_cls = collections.defaultdict(list)
                for r in rows.values():
                    if r[metric]["bd_rate_percent"] is not None:
                        by_cls[r["cls"]].append(r[metric]["bd_rate_percent"])
                summary[metric] = {"all": stats(values), "by_class": {c: stats(v) for c, v in by_cls.items()},
                                   "failed_curves": [s for s, r in rows.items() if r[metric]["bd_rate_percent"] is None]}
            comparisons.setdefault(name, {})[codec] = {"summary": summary, "sequences": rows}
    result = {
        "definition": {"quality_contract": QUALITY_CONTRACT, "also": "mean_frame_yuv (CLI), pooled_y",
                       "rate_definition": "file_bpp", "bd": "NVCR measurement_metrics.bd_rate: PCHIP log-rate, overlap",
                       "metrics_file_sha1_git": hashlib.sha1(b"blob %d\0" % metrics_file.stat().st_size
                                                             + metrics_file.read_bytes()).hexdigest(),
                       "scipy": scipy.__version__, "packages": [str(p) for p in args.package],
                       "qps": sorted({p["qp"] for v in data.values() for p in v})},
        "sse_recovery_residual_max": max(p["sse_recovery_residual"] for v in data.values() for p in v),
        "curves": {"/".join(k): v for k, v in sorted(data.items())},
        "comparisons": comparisons,
    }
    args.out.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    for name, by_codec in comparisons.items():
        for codec, block in by_codec.items():
            s = block["summary"]
            print(f"{name:32s} {codec:8s} pooled mean {s['pooled_yuv']['all']['mean']:+.2f} % "
                  f"[{s['pooled_yuv']['all']['min']:+.2f}, {s['pooled_yuv']['all']['max']:+.2f}]  "
                  f"mean-frame {s['mean_frame_yuv']['all']['mean']:+.2f} %  failed {s['pooled_yuv']['failed_curves']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
