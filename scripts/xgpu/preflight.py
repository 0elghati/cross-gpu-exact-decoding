"""Checks an existing NVCR build and its bundles on the decoding GPU before the cross decodes (README-5060.md), so a
mismatch shows up here as one line instead of 320 refused decodes. Exits 1 if anything is wrong.

  bundles   <bundles>/<codec>-<profile> for every codec and profile the streams use, each with normative/
            byte-identical to the package's programs/<codec> (otherwise every fx stream is refused before decoding:
            "digest mismatch") and one .fx.plan per program
  trace     the DCVC-UF entropy trace tool completes the package's smallest DCVC-UF fx stream (an unpatched tool
            refuses fx streams, and the DCVC-UF pass rule needs its per-unit entropy digests)
  sources   every source under XGPU_DATASETS has the SHA-256 the streams were encoded from

  preflight.py --package P --bundles B --trace-tool N/tests/nvcr_dcvcuf_entropy_trace
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import bundles as bundles_lib
import matrix
import run

PATCH = "patches/nvcr-dcvcuf-entropy-trace-fx.patch"


def bundle_problems(bundles: Path, programs: Path, streams: list[dict]) -> list[str]:
    problems = []
    for codec, cls in sorted({(s["codec"], s["cls"]) for s in streams}):
        bundle = run.bundle_for(bundles, codec, cls)
        if not (bundle / "engine_manifest.json").is_file():
            problems.append(f"{bundle.name}: no bundle at {bundle}")
            continue
        normative = bundle / "normative"
        if not normative.is_dir() or (bundles_lib.tree_sha256(normative)
                                      != bundles_lib.tree_sha256(programs / codec)):
            problems.append(f"{bundle.name}: normative/ differs from programs/{codec}; every fx stream would be "
                            f"refused (rebuild its fx plans with NVCR's add_fx_plans.py --programs "
                            f"<package>/programs/{codec})")
            continue
        expected = {p.name.replace(".fxprog.json", ".fx.plan") for p in (programs / codec).glob("*.fxprog.json")}
        missing = sorted(name for name in expected if not (bundle / name).is_file())
        if missing:
            problems.append(f"{bundle.name}: no fx plan for {', '.join(missing)}")
    return problems


def trace_problem(trace_tool: Path, bundles: Path, package: Path, streams: list[dict], scratch: Path) -> str | None:
    fx = [s for s in streams if s["codec"] == "dcvc-uf" and s["numerics"] == "nvcr.fx.v1"]
    if not fx:
        return None
    smallest = min(fx, key=lambda s: s["bytes"])
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        done = subprocess.run([str(trace_tool), str(run.bundle_for(bundles, "dcvc-uf", smallest["cls"])),
                               str(package / smallest["path"]), str(scratch / "trace.yuv"),
                               str(scratch / "trace.bin")], capture_output=True, text=True)
    except OSError as error:
        return f"trace tool {trace_tool}: {error}"
    output = (done.stdout + done.stderr).strip()
    if done.returncode != 0 or "COMPLETE" not in output:
        hint = f" (apply {PATCH} and rebuild nvcr_dcvcuf_entropy_trace)" if "nvcr.fx.v1" in output else ""
        return f"trace tool on {smallest['id']}: exit {done.returncode}: {output[-300:]}{hint}"
    return None


def source_problems(streams: list[dict], sources: dict[str, Path]) -> list[str]:
    problems = []
    for name in sorted({s["sequence"] for s in streams}):
        expected = {s["source_sha256"] for s in streams if s["sequence"] == name}
        path = sources[name]
        if not path.is_file():
            problems.append(f"{name}: source missing at {path}")
        elif run.source_sha256(str(path)) not in expected:
            problems.append(f"{name}: {path} has a different SHA-256 from the one the streams were encoded from")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--bundles", type=Path, required=True)
    parser.add_argument("--trace-tool", type=Path, required=True)
    args = parser.parse_args()
    streams = [s for s in run.load_jsonl(args.package / "streams.jsonl") if s["encode"]["exit"] == 0]
    problems = bundle_problems(args.bundles, args.package / "programs", streams)
    scratch = Path(tempfile.mkdtemp(prefix="xgpu-preflight-"))
    try:
        trace = trace_problem(args.trace_tool, args.bundles, args.package, streams, scratch)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    problems += [trace] if trace else []
    problems += source_problems(streams, {seq.name: seq.path for seq in matrix.SEQUENCES})
    for problem in problems:
        print(problem)
    print("ready" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
