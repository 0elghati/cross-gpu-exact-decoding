"""Builds the kit the RTX 5060 builds its own bundles from (build_5060.sh), so it needs neither torch nor the DCVC
checkouts, and both GPUs compile identical graphs and programs:

  dcvcrt-models/           the DCVC-RT ONNX model folder named by the 4070 DCVC-RT bundles' model manifests
  dcvcuf-export/           the DCVC-UF ONNX export the 4070 DCVC-UF bundles were built from (--from-export)
  dcvcuf-fp16/<profile>/   DCVC-UF's five FP16 graphs, trtexec.json (the arguments NVCR's add_fx_plans.py passed
                           trtexec) and fx.json (the bundle's frame sizes and the shapes it passed nvcr-fx-plans)
  sources/                 (--sources) the 20 sequences, laid out as under XGPU_DATASETS
  kit.json, SHA256SUMS

Run on the RTX 4070 with the Python that built the 4070 bundles (torch, for the FP16 export):
  python kit.py --out ~/nvcr-fx-xgpu/kit-5060 --sources
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import bundles
import matrix
import package
import run
import uf_fx_plans

HOME = Path.home()
NVCR_SRC = HOME / "NVCR" / "build-xgpu" / "src"
NVCR_FX_PLANS = HOME / "NVCR" / "build-xgpu" / "build" / "nvcr-fx-plans"
RT_MODELS = HOME / "NVCR" / "build-fx" / "ort"
UF_EXPORT = HOME / "nvcr-t3-exchange" / "from-rtx4070" / "onnx-export"
UF_REFERENCE = HOME / "NVCR" / "assets" / "dcvc-uf-reference"
UF_CHECKPOINTS = HOME / "dcvc-uf"
TABLES_SHA256 = "9c73455ae61a293956f4d0032f9a8e4cad1ff6a81676edb31cc0853047561616"


def normalize(argv: list[str]) -> list[str]:
    """A recorded trtexec call with its graph and engine paths reduced to file names."""
    if not any(a.startswith("--onnx=") for a in argv) or not any(a.startswith("--saveEngine=") for a in argv):
        raise ValueError(f"trtexec call without --onnx or --saveEngine: {argv}")
    return [f"{a.split('=', 1)[0]}={Path(a.split('=', 1)[1]).name}"
            if a.startswith(("--onnx=", "--saveEngine=")) else a for a in argv]


def link_sources(paths: list[Path], root: Path, out: Path) -> None:
    """Hard links (copies across file systems) of the sources, at their paths relative to the datasets root."""
    for path in paths:
        target = out / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)


def _script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)
    return path


def export_uf_fp16(bundle: Path, out: Path) -> None:
    """Runs NVCR's DCVC-UF add_fx_plans.py on a copy of a 4070 bundle with a trtexec that only records its
    arguments (the copy keeps the 4070 plans) and an nvcr-fx-plans wrapper that keeps the shapes file."""
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        scratch, log, shapes = Path(tmp) / "bundle", Path(tmp) / "trtexec.jsonl", Path(tmp) / "shapes.json"
        shutil.copytree(bundle, scratch)
        trtexec = _script(Path(tmp) / "trtexec", "import json, os, sys\n"
                          "with open(os.environ['XGPU_TRTEXEC_LOG'], 'a') as log:\n"
                          "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n")
        fx_plans = _script(Path(tmp) / "nvcr-fx-plans", "import os, shutil, sys\n"
                           "shutil.copyfile(sys.argv[2], os.environ['XGPU_FX_SHAPES'])\n"
                           f"os.execv({str(NVCR_FX_PLANS)!r}, [{str(NVCR_FX_PLANS)!r}, *sys.argv[1:]])\n")
        env = {**os.environ, "XGPU_TRTEXEC_LOG": str(log), "XGPU_FX_SHAPES": str(shapes)}
        subprocess.run([sys.executable, str(NVCR_SRC / "scripts" / "backends" / "dcvcuf" / "add_fx_plans.py"),
                        "--bundle", str(scratch), "--programs", str(bundle / "normative"),
                        "--dcvcuf-root", str(UF_REFERENCE), "--checkpoints", str(UF_CHECKPOINTS),
                        "--nvcr-fx-plans", str(fx_plans), "--trtexec", str(trtexec), "--onnx-dir", str(out)],
                       check=True, env=env)
        records = [normalize(json.loads(line)) for line in log.read_text().splitlines()]
        (out / "trtexec.json").write_text(json.dumps(records, indent=1) + "\n")
        (out / "fx.json").write_text(json.dumps({
            "frames": uf_fx_plans.frames(json.loads((scratch / "stages.json").read_text())),
            "ranged": json.loads(shapes.read_text())}, indent=1) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profiles", default="qcif,cif,720p,1080p")
    parser.add_argument("--bundles", type=Path, default=run.DEFAULT_BUNDLES)
    parser.add_argument("--sources", action="store_true", help="also hard-link the 20 sequences into sources/")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)

    rt = json.loads((args.bundles / "dcvc-rt-qcif" / "engine_manifest.json").read_text())
    for name, key in (("i_frame_manifest.json", "i_model_manifest_sha256"),
                      ("p_frame_manifest.json", "p_model_manifest_sha256")):
        if bundles.file_sha256(RT_MODELS / name) != rt[key]:
            raise SystemExit(f"{RT_MODELS / name} is not the model the 4070 DCVC-RT bundles name ({key})")
    if bundles.file_sha256(UF_EXPORT / "tables.bin") != TABLES_SHA256:
        raise SystemExit(f"{UF_EXPORT / 'tables.bin'}: unexpected SHA-256")
    shutil.copytree(RT_MODELS, args.out / "dcvcrt-models")
    shutil.copytree(UF_EXPORT, args.out / "dcvcuf-export")
    for profile in args.profiles.split(","):
        export_uf_fp16(args.bundles / f"dcvc-uf-{profile}", args.out / "dcvcuf-fp16" / profile)
        print(f"dcvcuf-fp16/{profile}: exported")
    if args.sources:
        link_sources([seq.path for seq in matrix.SEQUENCES], matrix.DATASETS, args.out / "sources")

    import torch  # the FP16 export's version, for the record
    (args.out / "kit.json").write_text(json.dumps({
        "nvcr_src": f"{NVCR_SRC} (git archive of cc9fcc15 + {package.PATCH.name})",
        "dcvcrt_models": str(RT_MODELS), "dcvcuf_export": str(UF_EXPORT), "dcvcuf_reference": str(UF_REFERENCE),
        "dcvcuf_checkpoints": str(UF_CHECKPOINTS), "torch": torch.__version__, "profiles": args.profiles.split(","),
        "tables_sha256": TABLES_SHA256,
        "note": "the 4070 dcvc-rt-1080p bundle names an older p_frame_manifest.json (without p_encode/p_display "
                "entries); every other entry and every ONNX graph is the same as dcvcrt-models/",
    }, indent=1) + "\n")
    package.write_sums(args.out)
    print(f"{args.out}: verified" if not package.verify_package(args.out) else f"{args.out}: SHA256SUMS mismatch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
