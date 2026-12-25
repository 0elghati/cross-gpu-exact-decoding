#!/usr/bin/env bash
# Builds NVCR (cc9fcc15 + the trace-tool patch) and the campaign's eight engine bundles on this GPU, from the 4070
# package's programs and the kit (kit.py): no torch exports, no DCVC checkouts (NVCR's DCVC-UF bundle builder still
# asks nvidia-smi and torch for the device identity and SM count). A bundle that passed its gates is kept on a rerun;
# anything else is rebuilt.
#
#   NVCR=<nvcr clone holding cc9fcc15> PKG=<from-rtx4070> KIT=<kit-5060> OUT=<work dir> \
#   TRITON_PY=<python with Triton 3.5.1> scripts/xgpu/build_5060.sh
#
# Without an NVCR clone, SRC=<git archive of cc9fcc15 with the patch applied> replaces NVCR.
# Afterwards README-5060.md's N is $OUT/build and B is $OUT/bundles.
# Other GPUs: ARCH (SM, e.g. 87) and TARGET (an NVCR configs/targets id, e.g. orin-nano-l4t3647); JOBS limits
# the compile jobs (default: nproc).
# Rehearsal on a GPU with NVCR already built: SRC=<its source> BUILD=<its build> ARCH=<sm> TARGET=<target profile>.
# Gates per bundle (as NVCR's own fx bundle evidence): normative/ equals the package's programs, nvcr_artifacts.py
# validate, and nvcr_fx_tensorrt_tests (every fx plan against the CPU reference, bit for bit) at the profile's size
# and 64x64.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
: "${PKG:?PKG: the package from the 4070}" "${KIT:?KIT: the kit from the 4070}" "${OUT:?OUT: a work folder}"
ARCH=${ARCH:-120}
TARGET=${TARGET:-rtx5060-laptop-ubuntu2404}
PROFILES=${PROFILES:-qcif cif 720p 1080p}
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
COMMIT=cc9fcc15
TABLES_SHA256=9c73455ae61a293956f4d0032f9a8e4cad1ff6a81676edb31cc0853047561616
SRC=${SRC:-$OUT/src}
BUILD=${BUILD:-$OUT/build}
B=$OUT/bundles
G=$OUT/gates
mkdir -p "$B" "$G"

# 1. NVCR, with the fx kernels compiled for this GPU.
if [[ ! -x $BUILD/cli/nvcr || ! -x $BUILD/nvcr-fx-plans || ! -x $BUILD/tests/nvcr_fx_tensorrt_tests ||
      ! -x $BUILD/tests/nvcr_dcvcuf_entropy_trace ]]; then
    [[ -d $SRC ]] || : "${NVCR:?NVCR: a clone of github.com/0elghati/nvcr holding $COMMIT (or SRC: a patched archive)}"
    : "${TRITON_PY:?TRITON_PY: a Python with Triton 3.5.1}"
    "$TRITON_PY" -c 'import sys, triton; sys.exit(triton.__version__ != "3.5.1")' ||
        { echo "TRITON_PY must have Triton 3.5.1 (pip install triton==3.5.1)" >&2; exit 1; }
    if [[ ! -d $SRC ]]; then
        mkdir -p "$SRC"
        git -C "$NVCR" archive "$COMMIT" | tar -x -C "$SRC"
        patch -d "$SRC" -p1 < "$repo/patches/nvcr-dcvcuf-entropy-trace-fx.patch"
    fi
    # NVCR_TENSORRT_FX_PYTHON must be set on the first configure: without it a stub kernel table is generated and
    # never regenerated.
    [[ -f $BUILD/CMakeCache.txt ]] || cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
        -DNVCR_ENABLE_TENSORRT=ON -DTensorRT_ROOT=/usr -DNVCR_ENABLE_ONNXRUNTIME=OFF -DNVCR_BUILD_TESTS=ON \
        "-DCMAKE_CUDA_ARCHITECTURES=$ARCH" "-DNVCR_TENSORRT_FX_PYTHON=$TRITON_PY"
    cmake --build "$BUILD" --target nvcr_cli nvcr_dcvcuf_entropy_trace nvcr_fx_plans nvcr_fx_tensorrt_tests \
        -j"${JOBS:-$(nproc)}"
fi
grep -q "kernel_target\[\] = \"cuda:$ARCH\"" "$BUILD/generated/fx_cubins.cpp" &&
    ! grep -q "kernel_entry_count = 0;" "$BUILD/generated/fx_cubins.cpp" ||
    { echo "$BUILD has no fx kernels for cuda:$ARCH: delete $BUILD and rerun with TRITON_PY set" >&2; exit 1; }

# 2. Bundles.
gate() {  # codec bundle size
    local name
    name=$(basename "$2")
    python3 - "$PKG/programs/$1" "$2/normative" <<'PY' || { echo "$name: normative/ differs from the package's programs" >&2; return 1; }
import os, sys
from pathlib import Path
sys.path.insert(0, os.environ["XGPU_HERE"])
import bundles
sys.exit(bundles.tree_sha256(Path(sys.argv[1])) != bundles.tree_sha256(Path(sys.argv[2])))
PY
    python3 "$SRC/scripts/nvcr_artifacts.py" validate "$2" --json > "$G/$name.validate.json" ||
        { echo "$name: nvcr_artifacts.py validate failed" >&2; return 1; }
    "$BUILD/tests/nvcr_fx_tensorrt_tests" "$PKG/programs/$1" "$2" "$3" 64x64 > "$G/$name.stages.log" 2>&1 ||
        { echo "$name: nvcr_fx_tensorrt_tests failed; $G/$name.stages.log" >&2; tail -3 "$G/$name.stages.log" >&2; return 1; }
    touch "$G/$name.ok"
    echo "=== $name: gates passed $(date +%T)"
}
export XGPU_HERE=$here

for P in $PROFILES; do
    read -r ws level size < <(python3 - "$SRC/configs/engine-profiles/$P.json" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
print(p["workspace_mib"], p["builder_optimization_level"], "x".join(map(str, p["visible_dimensions"]["maximum"])))
PY
)
    name=dcvc-rt-$P
    if [[ ! -f $G/$name.ok ]]; then
        echo "=== $name $(date +%T)"
        rm -rf "${B:?}/$name"
        bash "$SRC/scripts/backends/dcvcrt/build_tensorrt.sh" --models "$KIT/dcvcrt-models" --engines "$B/$name" \
            --optimization-point "$P" --workspace-mib "$ws" --builder-optimization-level "$level" \
            --target-profile-id "$TARGET" --target-profile-path "$SRC/configs/targets/$TARGET.json" \
            --trtexec "$TRTEXEC" --skip-smoke
        python3 "$SRC/scripts/backends/dcvcrt/add_fx_plans.py" --bundle "$B/$name" \
            --programs "$PKG/programs/dcvc-rt" --nvcr-fx-plans "$BUILD/nvcr-fx-plans"
        gate dcvc-rt "$B/$name" "$size"
    fi

    name=dcvc-uf-$P
    if [[ ! -f $G/$name.ok ]]; then
        echo "=== $name $(date +%T)"
        work=$OUT/work/$name
        rm -rf "${B:?}/$name" "$work"
        python3 "$SRC/scripts/backends/dcvcuf/export_tensorrt_stages.py" --from-export "$KIT/dcvcuf-export" \
            --profile "$P" --builder-optimization-level 5 --target-profile-id "$TARGET" --trtexec "$TRTEXEC" \
            --output-dir "$work"
        python3 "$SRC/scripts/backends/dcvcuf/add_tensorrt_tables.py" --bundle "$work/bundle" \
            --tables "$KIT/dcvcuf-export/tables.bin" --tables-sha256 "$TABLES_SHA256"
        python3 "$here/uf_fx_plans.py" --bundle "$work/bundle" --kit-profile "$KIT/dcvcuf-fp16/$P" \
            --programs "$PKG/programs/dcvc-uf" --nvcr-fx-plans "$BUILD/nvcr-fx-plans" --nvcr-src "$SRC" \
            --trtexec "$TRTEXEC"
        mv "$work/bundle" "$B/$name"
        gate dcvc-uf "$B/$name" "$size"
    fi
done

echo "N=$BUILD"
echo "B=$B"
