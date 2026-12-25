"""Adds DCVC-UF's nvcr.fx.v1 plans to a DCVC-UF bundle without torch (on the RTX 5060).

NVCR's scripts/backends/dcvcuf/add_fx_plans.py exports five FP16 networks from the pinned model with torch, builds
them with trtexec, then builds the fx plans with fx_bundle.add_fx_plans. kit.py ran it on the RTX 4070 and kept the
five ONNX graphs, the exact trtexec arguments and the fx shapes (kit/dcvcuf-fp16/<profile>/). This builds the same
plans from those files, so both GPUs compile byte-identical graphs and programs.

  uf_fx_plans.py --bundle B --kit-profile KIT/dcvcuf-fp16/qcif --programs PKG/programs/dcvc-uf \
    --nvcr-fx-plans BUILD/nvcr-fx-plans --nvcr-src SRC [--trtexec /usr/src/tensorrt/bin/trtexec]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def frames(stages: dict) -> dict:
    """{min, opt, max: [width, height]} of the bundle's frame profile, as add_fx_plans.py reads it."""
    profile = next(t["profile"] for t in stages["stages"]["i_encoder"] if t["name"] == "frame")
    return {key: [profile[key][3], profile[key][2]] for key in ("min", "opt", "max")}


def plan_commands(records: list[list[str]], onnx_dir: Path, bundle: Path, trtexec: str) -> list[tuple[str, list[str]]]:
    """(plan file name, argv) of each recorded trtexec call, its graph and engine moved to this machine's paths."""
    commands = []
    for record in records:
        onnx = [a for a in record if a.startswith("--onnx=")]
        engine = [a for a in record if a.startswith("--saveEngine=")]
        if len(onnx) != 1 or len(engine) != 1:
            raise ValueError(f"trtexec record needs one --onnx and one --saveEngine: {record}")
        name = engine[0].split("=", 1)[1]
        rest = [a for a in record if a not in (onnx[0], engine[0])]
        commands.append((name, [trtexec, f"--onnx={onnx_dir / onnx[0].split('=', 1)[1]}",
                                f"--saveEngine={bundle / name}", *rest]))
    return commands


def add_uf_fx_plans(bundle: Path, kit_profile: Path, programs: Path, nvcr_fx_plans: Path, nvcr_src: Path,
                    trtexec: str) -> None:
    recorded = json.loads((kit_profile / "fx.json").read_text())
    own = frames(json.loads((bundle / "stages.json").read_text()))
    if own != recorded["frames"]:
        raise SystemExit(f"{bundle}: frame sizes {own} differ from the kit's {recorded['frames']}")
    manifest_path = bundle / "engine_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name, argv in plan_commands(json.loads((kit_profile / "trtexec.json").read_text()), kit_profile, bundle,
                                    trtexec):
        built = subprocess.run(argv, capture_output=True, text=True)
        if built.returncode != 0:
            raise SystemExit(f"{name}: trtexec failed\n" + "\n".join((built.stdout + built.stderr).splitlines()[-15:]))
        manifest["files"][name] = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
        print(f"{name}: built")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    sys.path.insert(0, str(nvcr_src / "scripts" / "backends"))
    from fx_bundle import add_fx_plans
    add_fx_plans(bundle, programs, nvcr_fx_plans, recorded["ranged"])
    print(f"{bundle}: fx stages for {own['min']} to {own['max']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--kit-profile", type=Path, required=True)
    parser.add_argument("--programs", type=Path, required=True)
    parser.add_argument("--nvcr-fx-plans", type=Path, required=True)
    parser.add_argument("--nvcr-src", type=Path, required=True)
    parser.add_argument("--trtexec", default="/usr/src/tensorrt/bin/trtexec")
    args = parser.parse_args()
    add_uf_fx_plans(args.bundle, args.kit_profile, args.programs, args.nvcr_fx_plans, args.nvcr_src, args.trtexec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
