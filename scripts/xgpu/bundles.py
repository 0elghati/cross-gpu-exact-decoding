"""Extracts NVCR's RTX 4070 engine bundles for the cross-GPU campaign and records their digests."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

DIST = Path.home() / "NVCR" / "dist"
OUT = Path.home() / "NVCR" / "build-xgpu" / "bundles"
RECORD = Path(__file__).resolve().parents[2] / "runs" / "xgpu" / "bundles.json"
PROFILES = ("qcif", "cif", "720p", "1080p")
BUNDLES: dict[tuple[str, str], Path] = {}
for _profile in PROFILES:
    BUNDLES[("dcvc-rt", _profile)] = (
        DIST / "engine-assets-dcvcrt-fx" / f"nvcr-engines-rtx4070-ubuntu2404-dcvcrt-cvpr2025-{_profile}.tar.gz")
    BUNDLES[("dcvc-uf", _profile)] = (
        DIST / "engine-assets-dcvcuf" / f"nvcr-engines-rtx4070-ubuntu2404-dcvcuf-cvpr2026-hts-{_profile}.tar.gz")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(path: Path) -> str:
    """SHA-256 over sorted 'relative/path\\0<file sha256>\\n' lines of every file under path."""
    lines = sorted(f"{item.relative_to(path).as_posix()}\0{file_sha256(item)}\n"
                   for item in path.rglob("*") if item.is_file())
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def extract_bundle(archive: Path, out_dir: Path) -> dict:
    """Checks the archive against its .sha256 sidecar, extracts it, and moves the folder holding
    engine_manifest.json to out_dir."""
    expected = Path(f"{archive}.sha256").read_text().split()[0]
    actual = file_sha256(archive)
    if actual != expected:
        raise ValueError(f"{archive.name}: sha256 {actual} does not match its sidecar {expected}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as scratch:
        with tarfile.open(archive) as tar:
            tar.extractall(scratch, filter="data")
        manifests = list(Path(scratch).rglob("engine_manifest.json"))
        if len(manifests) != 1:
            raise ValueError(f"{archive.name}: expected one engine_manifest.json, found {len(manifests)}")
        shutil.move(str(manifests[0].parent), out_dir)
    return {"archive": str(archive), "archive_sha256": actual, **describe_bundle(out_dir)}


def describe_bundle(bundle_dir: Path) -> dict:
    normative = bundle_dir / "normative"
    plans = sorted(item.name for item in bundle_dir.glob("*.plan"))
    return {
        "name": bundle_dir.name,
        "bundle_dir": str(bundle_dir),
        "engine_manifest_sha256": file_sha256(bundle_dir / "engine_manifest.json"),
        "normative_tree_sha256": tree_sha256(normative) if normative.is_dir() else None,
        "fx_plans": [name for name in plans if name.endswith(".fx.plan")],
        "native_plans": [name for name in plans if not name.endswith(".fx.plan")],
    }


def describe_bundles(root: Path) -> list[dict]:
    """The <codec>-<profile> bundles already built under root (the 5060 builds its own)."""
    records = []
    for bundle_dir in sorted(root.iterdir()):
        if not (bundle_dir / "engine_manifest.json").is_file():
            continue
        codec, _, profile = bundle_dir.name.rpartition("-")
        records.append({"codec": codec, "profile": profile, **describe_bundle(bundle_dir)})
    return records


def main() -> int:
    records = []
    for (codec, profile), archive in BUNDLES.items():
        record = extract_bundle(archive, OUT / f"{codec}-{profile}")
        record.update(codec=codec, profile=profile)
        records.append(record)
        print(f"{record['name']}: {len(record['fx_plans'])} fx plans, {len(record['native_plans'])} native plans,"
              f" normative {record['normative_tree_sha256']}")
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(records, indent=1) + "\n")
    missing = [r["name"] for r in records if not r["fx_plans"] or not r["native_plans"] or not r["normative_tree_sha256"]]
    if missing:
        print(f"bundles without fx plans, native plans or normative programs: {missing}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
