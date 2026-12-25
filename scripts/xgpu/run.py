"""Encodes and decodes the cross-GPU campaign's streams with NVCR's CLI and DCVC-UF trace tool.

  run.py encode --gpu rtx4070 --out runs/xgpu/rtx4070
  run.py decode --gpu rtx4070 --package runs/xgpu/rtx4070 --role reference --out runs/xgpu/rtx4070
  run.py decode --gpu rtx5060 --package <from-rtx4070> --role cross --out <dir>

Records go to <out>/streams.jsonl and <out>/decodes.jsonl. A stream counts as encoded, and a
decode as done, only once its record is there, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import subprocess
import time
from pathlib import Path

import matrix
import uftrace
import yuv
from bundles import file_sha256

HOME = Path.home()
DEFAULT_NVCR = HOME / "NVCR" / "build-xgpu" / "build" / "cli" / "nvcr"
DEFAULT_TRACE = HOME / "NVCR" / "build-xgpu" / "build" / "tests" / "nvcr_dcvcuf_entropy_trace"
DEFAULT_BUNDLES = HOME / "NVCR" / "build-xgpu" / "bundles"
TAIL = 2000


def encode_argv(nvcr: Path, bundle: Path, seq: matrix.Sequence, codec: str, numerics: str, qp: int,
                out: Path) -> list[str]:
    argv = [str(nvcr), "encode", "-i", str(seq.path), "-o", str(out), "-s", f"{seq.width}x{seq.height}",
            "--codec", codec, "--engine-dir", str(bundle), "--frames", str(seq.frames), "--qp", str(qp),
            "--gop-size", str(matrix.GOP_SIZE)]
    if numerics != "native":
        argv += ["--numerics", numerics]
    return argv


def decode_argv(nvcr: Path, bundle: Path, codec: str, stream: Path, out_yuv: Path) -> list[str]:
    return [str(nvcr), "decode", "-i", str(stream), "-o", str(out_yuv), "--codec", codec,
            "--engine-dir", str(bundle)]


def bundle_for(bundles: Path, codec: str, cls: str) -> Path:
    return bundles / f"{codec}-{matrix.PROFILE[cls]}"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()


@functools.lru_cache(maxsize=None)
def source_sha256(path: str) -> str:
    return file_sha256(Path(path))


def gpu_identity() -> dict:
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"],
                                capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return {"nvidia_smi": ""}
    return {"nvidia_smi": result.stdout.strip()}


def record_gpu(out: Path, label: str) -> None:
    """Writes <out>/gpu.json once; refuses an out dir written on another GPU or under another label."""
    identity = {"label": label, **gpu_identity()}
    path = out / "gpu.json"
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise SystemExit(f"{out} was written by {path.read_text().strip()}, not {identity}")
        return
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(identity) + "\n")


def _run(argv: list[str]) -> tuple[int, float, str]:
    started = time.monotonic()
    result = subprocess.run(argv, capture_output=True, text=True, errors="replace")
    return result.returncode, time.monotonic() - started, (result.stdout + result.stderr)[-TAIL:]


def encode_stream(nvcr: Path, bundles: Path, seq: matrix.Sequence, codec: str, numerics: str, qp: int,
                  root: Path, gpu: str) -> dict:
    stream_id = matrix.stream_id(codec, numerics, seq, qp)
    relative = Path("streams") / f"{stream_id}.nvcr"
    out = root / relative
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    code, wall, tail = _run(encode_argv(nvcr, bundle_for(bundles, codec, seq.cls), seq, codec, numerics, qp, out))
    written = out.is_file()
    return {"id": stream_id, "codec": codec, "numerics": numerics, "sequence": seq.name, "cls": seq.cls,
            "width": seq.width, "height": seq.height, "frames": seq.frames, "qp": qp, "gop": matrix.GOP_SIZE,
            "profile": matrix.PROFILE[seq.cls], "source_sha256": source_sha256(str(seq.path)),
            "path": relative.as_posix(), "stream_sha256": file_sha256(out) if written else None,
            "bytes": out.stat().st_size if written else 0,
            "encode": {"exit": code, "wall_seconds": round(wall, 3), "stderr_tail": tail}, "encoder_gpu": gpu}


def run_encodes(nvcr: Path, bundles: Path, cells: list[tuple], root: Path, gpu: str) -> None:
    record_gpu(root, gpu)
    done = {record["id"] for record in load_jsonl(root / "streams.jsonl") if "exit" in record.get("encode", {})}
    for codec, numerics, seq, qp in cells:
        if matrix.stream_id(codec, numerics, seq, qp) in done:
            continue
        matrix.check_source(seq)
        record = encode_stream(nvcr, bundles, seq, codec, numerics, qp, root, gpu)
        append_jsonl(root / "streams.jsonl", record)
        print(f"encode {record['id']}: exit {record['encode']['exit']}, {record['bytes']} B,"
              f" {record['encode']['wall_seconds']} s", flush=True)


def decode_plan(streams: list[dict], role: str) -> list[tuple[dict, int]]:
    """Reference decodes run native streams twice on their own GPU; everything else runs once."""
    plan = []
    for stream in streams:
        repeats = 2 if role == "reference" and stream["numerics"] == "native" else 1
        plan += [(stream, repeat) for repeat in range(1, repeats + 1)]
    return plan


def decode_stream(nvcr: Path, trace_tool: Path, bundles: Path, stream: dict, root: Path, source: Path,
                  work: Path, keep_yuv: bool, gpu: str, role: str, repeat: int) -> dict:
    w, h = stream["width"], stream["height"]
    bundle = bundle_for(bundles, stream["codec"], stream["cls"])
    name = f"{stream['id']}.{role}.{repeat}"
    out_yuv = work / "decodes" / f"{name}.yuv"
    out_yuv.parent.mkdir(parents=True, exist_ok=True)
    out_yuv.unlink(missing_ok=True)
    stream_path = root / stream["path"]
    stream_sha = file_sha256(stream_path) if stream_path.is_file() else None
    code, wall, tail = _run(decode_argv(nvcr, bundle, stream["codec"], stream_path, out_yuv))
    if out_yuv.exists():
        frames_written, leftover = yuv.count_frames(out_yuv, w, h)
        hashes = yuv.plane_hashes(out_yuv, w, h)
        scores = yuv.psnr(out_yuv, source, w, h)
    else:
        frames_written, leftover, hashes, scores = 0, 0, [], []
    trace = None
    if stream["codec"] == "dcvc-uf":
        trace_file = work / "traces" / f"{name}.trace"
        trace_yuv = work / "traces" / f"{name}.yuv"
        trace_file.parent.mkdir(parents=True, exist_ok=True)
        trace_file.unlink(missing_ok=True)  # never read a trace left by an earlier attempt
        trace_yuv.unlink(missing_ok=True)
        trace_code, _, trace_tail = _run([str(trace_tool), str(bundle), str(stream_path),
                                         str(trace_yuv), str(trace_file)])
        trace_hashes = yuv.plane_hashes(trace_yuv, w, h) if trace_yuv.exists() else []
        trace = {"exit": trace_code, "stderr_tail": trace_tail, "path": trace_file.relative_to(work).as_posix(),
                 "units": [], "totals": None, "error": None, "yuv_matches_cli": trace_hashes == hashes}
        try:
            if not trace_file.exists():
                raise ValueError("the trace tool wrote no trace")
            trace.update(units=uftrace.unit_digests(trace_file), totals=uftrace.trace_totals(trace_file))
        except ValueError as error:  # a crashed or killed trace tool leaves a truncated trace
            trace["error"] = str(error)
        trace_yuv.unlink(missing_ok=True)
    kept = None
    if keep_yuv and out_yuv.exists():
        kept = out_yuv.relative_to(work).as_posix()
    else:
        out_yuv.unlink(missing_ok=True)
    return {"stream": stream["id"], "gpu": gpu, "role": role, "repeat": repeat, "stream_sha256": stream_sha,
            "encoder_gpu": stream.get("encoder_gpu"), "exit": code,
            "frames_written": frames_written, "leftover_bytes": leftover, "plane_hashes": hashes, "psnr": scores,
            "wall_seconds": round(wall, 3), "stderr_tail": tail, "yuv": kept, "trace": trace}


def run_decodes(nvcr: Path, trace_tool: Path, bundles: Path, streams: list[dict], root: Path, out: Path,
                gpu: str, role: str, sources: dict[str, Path]) -> None:
    for name in sorted({stream["sequence"] for stream in streams}):
        expected = {stream["source_sha256"] for stream in streams if stream["sequence"] == name}
        actual = source_sha256(str(sources[name]))
        if expected != {actual}:
            raise SystemExit(f"{name}: source {sources[name]} has sha256 {actual}, the streams were encoded from"
                             f" {sorted(expected)}")
    record_gpu(out, gpu)
    done = {(r["stream"], r["role"], r["repeat"], r["gpu"]) for r in load_jsonl(out / "decodes.jsonl")}
    for stream, repeat in decode_plan(streams, role):
        if (stream["id"], role, repeat, gpu) in done:
            continue
        keep = stream["numerics"] != "native" and stream["cls"] in ("qcif", "cif") and repeat == 1
        record = decode_stream(nvcr, trace_tool, bundles, stream, root, sources[stream["sequence"]], out,
                               keep, gpu, role, repeat)
        append_jsonl(out / "decodes.jsonl", record)
        trace = record["trace"]
        print(f"decode {stream['id']} ({role} {repeat}): exit {record['exit']}, {record['frames_written']}"
              f"/{stream['frames']} frames, {record['wall_seconds']} s"
              + (f", trace exit {trace['exit']}" if trace else ""), flush=True)


def _filter(values: str | None, allowed) -> list:
    if values is None:
        return list(allowed)
    wanted = values.split(",")
    unknown = set(wanted) - {str(v) for v in allowed}
    if unknown:
        raise SystemExit(f"unknown values {sorted(unknown)}")
    return [v for v in allowed if str(v) in wanted]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("encode", "decode"))
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--package", type=Path, help="decode: a dir holding streams.jsonl and streams/")
    parser.add_argument("--role", choices=("reference", "cross"))
    parser.add_argument("--nvcr", type=Path, default=DEFAULT_NVCR)
    parser.add_argument("--trace-tool", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--bundles", type=Path, default=DEFAULT_BUNDLES)
    parser.add_argument("--sequences")
    parser.add_argument("--codecs")
    parser.add_argument("--numerics")
    parser.add_argument("--qps")
    parser.add_argument("--frames", type=int, help="override every sequence's frame count (smoke runs)")
    args = parser.parse_args()

    sequences = _filter(args.sequences, [s.name for s in matrix.SEQUENCES])
    seqs = [s for s in matrix.SEQUENCES if s.name in sequences]
    if args.frames:
        seqs = [dataclasses.replace(s, frames=args.frames) for s in seqs]
    codecs, numerics = _filter(args.codecs, matrix.CODECS), _filter(args.numerics, matrix.NUMERICS)
    qps = [int(q) for q in _filter(args.qps, matrix.QPS)]

    if args.command == "encode":
        cells = [(c, n, s, q) for c in codecs for n in numerics for s in seqs for q in qps]
        run_encodes(args.nvcr, args.bundles, cells, args.out, args.gpu)
        return 0
    if args.package is None or args.role is None:
        raise SystemExit("decode needs --package and --role")
    names = {s.name for s in seqs}
    streams = [r for r in load_jsonl(args.package / "streams.jsonl")
               if r["encode"]["exit"] == 0 and r["sequence"] in names and r["codec"] in codecs
               and r["numerics"] in numerics and r["qp"] in qps]
    sources = {s.name: s.path for s in matrix.SEQUENCES}
    run_decodes(args.nvcr, args.trace_tool, args.bundles, streams, args.package, args.out, args.gpu, args.role,
                sources)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
