"""Builds and verifies the cross-GPU exchange package.

  package.py --run runs/xgpu/rtx4070 --gpu rtx4070 --out ~/nvcr-fx-xgpu/from-rtx4070
             [--bundles-json runs/xgpu/bundles.json] [--cross <dir with this GPU's cross decodes>]
  package.py --verify <package>
"""

from __future__ import annotations

import argparse
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path

import os

from bundles import describe_bundles, file_sha256, tree_sha256

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PATCH = ROOT / "patches" / "nvcr-dcvcuf-entropy-trace-fx.patch"
README = HERE / "README-5060.md"
SUMS = "SHA256SUMS"
CMAKE_KEYS = ("CMAKE_BUILD_TYPE", "CMAKE_CUDA_ARCHITECTURES", "NVCR_ENABLE_TENSORRT", "NVCR_ENABLE_ONNXRUNTIME",
              "NVCR_BUILD_TESTS", "NVCR_TENSORRT_FX_PYTHON", "TensorRT_ROOT")


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _copy_decodes(source_dir: Path, records_name: str, out_dir: Path, target_name: str) -> None:
    records = source_dir / "decodes.jsonl"
    if not records.exists():
        return
    _copy(records, out_dir / target_name)
    for line in records.read_text().splitlines():
        kept = json.loads(line).get("yuv") if line.strip() else None
        if kept:
            prefix = "" if records_name == "decodes" else f"{records_name}/"
            _copy(source_dir / kept, out_dir / prefix / kept)


def write_sums(out_dir: Path) -> None:
    files = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file() and p.name != SUMS)
    (out_dir / SUMS).write_text("".join(f"{file_sha256(out_dir / f)}  {f}\n" for f in files))


def verify_package(out_dir: Path) -> list[str]:
    """Paths whose bytes differ from SHA256SUMS, that are missing, or that are not listed."""
    listed = {}
    for line in (out_dir / SUMS).read_text().splitlines():
        digest, name = line.split("  ", 1)
        listed[name] = digest
    bad = [name for name, digest in listed.items()
           if not (out_dir / name).is_file() or file_sha256(out_dir / name) != digest]
    present = {p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file() and p.name != SUMS}
    return sorted(bad + sorted(present - set(listed)))


def tampered_copy(package_dir: Path, scratch: Path, target: str) -> Path:
    """A copy of the package with one byte of target changed: hard links for every other file (no
    gigabytes copied), a real copy for target so the package itself is untouched."""
    copy = scratch / "tampered"
    for source in package_dir.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(package_dir).as_posix()
        destination = copy / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if relative == target:
            shutil.copy2(source, destination)
            data = bytearray(destination.read_bytes())
            data[len(data) // 2] ^= 1
            destination.write_bytes(bytes(data))
        else:
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
    return copy


def build_package(run_dir: Path, bundles_json: Path | None, out_dir: Path, metadata: dict,
                  cross_dir: Path | None = None, faults: Path | None = None) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} exists and is not empty")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(run_dir / "streams", out_dir / "streams")
    _copy(run_dir / "streams.jsonl", out_dir / "streams.jsonl")
    _copy_decodes(run_dir, "decodes", out_dir, "decodes.jsonl")
    if (run_dir / "gpu.json").exists():
        _copy(run_dir / "gpu.json", out_dir / "gpu.json")
    if cross_dir is not None:
        _copy_decodes(cross_dir, "cross-decodes", out_dir, "cross-decodes.jsonl")
        if (cross_dir / "gpu.json").exists():
            _copy(cross_dir / "gpu.json", out_dir / "cross-gpu.json")
    if faults is not None:
        _copy(faults, out_dir / "faults.json")
    if bundles_json is not None:
        # One copy per codec when every profile's programs are byte-identical, else one per profile.
        by_codec: dict[str, list[dict]] = {}
        for bundle in json.loads(bundles_json.read_text()):
            by_codec.setdefault(bundle["codec"], []).append(bundle)
        for codec, bundles in by_codec.items():
            sources = [Path(b["bundle_dir"]) / "normative" for b in bundles]
            if len({tree_sha256(source) for source in sources}) == 1:
                shutil.copytree(sources[0], out_dir / "programs" / codec)
            else:
                for bundle, source in zip(bundles, sources):
                    shutil.copytree(source, out_dir / "programs" / f"{codec}-{bundle['profile']}")
    for script in sorted(HERE.glob("*.py")) + [README]:
        _copy(script, out_dir / "scripts" / "xgpu" / script.name)
    _copy(PATCH, out_dir / "patches" / PATCH.name)
    _copy(README, out_dir / "README.md")
    (out_dir / "run-metadata.json").write_text(json.dumps(metadata, indent=1) + "\n")
    write_sums(out_dir)


def _output(argv: list[str]) -> str:
    try:
        return subprocess.run(argv, capture_output=True, text=True, check=False).stdout.strip()
    except FileNotFoundError:
        return ""


def collect_metadata(gpu: str, build_dir: Path, nvcr_commit: str, bundles_json: Path | None,
                     bundles_root: Path | None = None) -> dict:
    cache = {}
    cache_file = build_dir / "CMakeCache.txt"
    if cache_file.exists():
        for line in cache_file.read_text().splitlines():
            key = line.split(":", 1)[0]
            if key in CMAKE_KEYS and "=" in line:
                cache[key] = line.split("=", 1)[1]
    triton = ""
    cubins = build_dir / "generated" / "fx_cubins.cpp"
    if cubins.exists():
        triton = next((l for l in cubins.read_text().splitlines() if "kernel_triton_version" in l
                       or "kernel_target[]" in l), "")
    return {
        "gpu": gpu,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "nvidia_smi": _output(["nvidia-smi", "--query-gpu=name,driver_version,compute_cap", "--format=csv,noheader"]),
        "nvcc": _output(["nvcc", "--version"]).splitlines()[-1:] or _output(
            ["/usr/local/cuda-12/bin/nvcc", "--version"]).splitlines()[-1:],
        "tensorrt": _output(["dpkg-query", "-W", "-f=${Version}", "libnvinfer10"]),
        "fx_kernels": triton,
        "nvcr_commit": nvcr_commit,
        "nvcr_patch": {"file": PATCH.name, "sha256": file_sha256(PATCH)},
        "cmake": cache,
        "python": sys.version.split()[0],
        "bundles": (json.loads(bundles_json.read_text()) if bundles_json
                    else describe_bundles(bundles_root) if bundles_root else None),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--cross", type=Path)
    parser.add_argument("--gpu")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bundles-json", type=Path, help="4070: the extracted bundles (programs are shipped)")
    parser.add_argument("--bundles-root", type=Path, help="5060: the bundles built there (digests recorded)")
    parser.add_argument("--faults", type=Path, help="faults.json from faults.py on this GPU")
    parser.add_argument("--build-dir", type=Path, default=Path.home() / "NVCR" / "build-xgpu" / "build")
    parser.add_argument("--nvcr-commit", default="cc9fcc15")
    args = parser.parse_args()
    if args.verify:
        bad = verify_package(args.verify)
        print("\n".join(bad) if bad else "package verified")
        return 1 if bad else 0
    if not (args.run and args.gpu and args.out):
        raise SystemExit("building needs --run, --gpu and --out")
    metadata = collect_metadata(args.gpu, args.build_dir, args.nvcr_commit, args.bundles_json, args.bundles_root)
    build_package(args.run, args.bundles_json, args.out, metadata, args.cross, args.faults)
    bad = verify_package(args.out)
    print(f"{args.out}: {'verified' if not bad else 'MISMATCH ' + ', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
