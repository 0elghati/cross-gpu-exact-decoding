# nvcr.fx.v1 cross-GPU campaign: package from the RTX 4070

Streams encoded on the RTX 4070 with NVCR under `nvcr.fx.v1` and native numerics, for decoding on the RTX 5060.
Pass rules and planted faults: this repository's `README.md`. What was run here, with which versions:
`run-metadata.json`.

| Path | What |
|---|---|
| `streams/`, `streams.jsonl` | 320 streams (2 codecs x 2 numerics x 20 sequences x QPs 0/21/42/63), one record each |
| `decodes.jsonl` | the 4070's reference decodes: per-frame plane hashes, PSNR against the source, DCVC-UF trace digests; native streams decoded twice |
| `decodes/` | the 4070's decoded YUV of every fx qcif and cif stream (for P-picture differences) |
| `programs/<codec>/` | the 4070 bundles' `normative/` fx programs, one copy per codec (byte-identical for every profile; per-profile folders `programs/<codec>-<profile>/` appear only if they ever differ) |
| `scripts/xgpu/` | the campaign scripts (Python 3 with numpy) |
| `patches/` | the one test-file patch to NVCR (`tests/dcvcuf_entropy_trace.cpp`) |

## Before decoding on the 5060

Run everything from a clone of this repository (`<repo>` below): it has
the same scripts as this package plus `preflight.py`. Work on a Linux file system (inside WSL 2 or the container, not
`/mnt/c`): the runs write about 50 GB and the fault checks use links.

1. Check the package: `sha256sum -c --quiet SHA256SUMS` (no output means every file is OK).
2. The 5060's existing NVCR build (`N` below) must decode `nvcr.fx.v1` on this GPU, and its DCVC-UF entropy trace
   tool must carry the one test-file patch, or it refuses fx streams ("stream requires nvcr.fx.v1 normative stages"):
   in that build's source tree, `patch -p1 < <repo>/patches/nvcr-dcvcuf-entropy-trace-fx.patch`, then
   `cmake --build $N --target nvcr_dcvcuf_entropy_trace`. Note the build's NVCR commit for `package.py --nvcr-commit`.
3. Bundles (`B` below): one folder with one `<codec>-<profile>` subfolder (a symlink is fine) for `dcvc-rt` and
   `dcvc-uf` x `qcif`, `cif`, `720p`, `1080p`. Each bundle's `normative/` must be byte-identical to this package's
   `programs/<codec>/`; a bundle whose fx plans came from other programs refuses every fx stream before decoding
   ("digest mismatch: ... was not compiled from the program the stream requires"; planted fault F4b). If one
   differs, rebuild its fx plans with NVCR's `scripts/backends/<codec>/add_fx_plans.py --programs programs/<codec>`.
4. Put the 20 source sequences in one folder with the layout `qcif/`, `cif/`, `720p/`, `hd/` (file names in
   `scripts/xgpu/matrix.py`) and point `XGPU_DATASETS` at it.
5. `python3 preflight.py --package $P --bundles $B --trace-tool $N/tests/nvcr_dcvcuf_entropy_trace` (from
   `<repo>/scripts/xgpu`) checks 2 to 4 in about a minute and prints `ready`, or one line per problem.

## Runs on the 5060

Disk: about 25 GB for the DCVC-UF traces (they stay on the 5060) plus the streams and kept decodes. Every run below
resumes where it stopped, and refuses an output folder written on another GPU (`gpu.json`) or a source whose SHA-256
differs from the one the streams were encoded from.

```bash
P=<this package>; B=<bundle folder>; N=<nvcr build dir>; C=<its nvcr commit>; X=~/nvcr-fx-xgpu
export XGPU_DATASETS=<sources>
T="--bundles $B --nvcr $N/cli/nvcr --trace-tool $N/tests/nvcr_dcvcuf_entropy_trace"
cd <repo>/scripts/xgpu
python3 preflight.py --package $P --bundles $B --trace-tool $N/tests/nvcr_dcvcuf_entropy_trace   # must print ready

# 1. Smoke: a few of the 4070's streams, and a short run of the 5060's own, then the planted faults.
python3 run.py decode --gpu rtx5060 --package $P --role cross --out $X/smoke-cross --sequences akiyo --qps 21 $T
python3 run.py encode --gpu rtx5060 --out $X/smoke --sequences akiyo --qps 21,42 --frames 33 --bundles $B --nvcr $N/cli/nvcr
python3 run.py decode --gpu rtx5060 --package $X/smoke --role reference --out $X/smoke --sequences akiyo --qps 21,42 $T
python3 package.py --run $X/smoke --gpu rtx5060 --out $X/smoke-package --build-dir $N --nvcr-commit $C --bundles-root $B
python3 faults.py --run $X/smoke --package $X/smoke-package --out $X/faults.json --bundles $B --nvcr $N/cli/nvcr
python3 compare.py --streams $P/streams.jsonl --reference $P/decodes.jsonl --cross $X/smoke-cross/decodes.jsonl \
  --out $X/smoke-verdicts.jsonl
# Expected: faults.py prints every fault "caught"; compare prints "missing" for every stream but akiyo q21, and
# for the akiyo q21 fx streams "pass". Stop and report anything else.

# 2. All of the 4070's streams (the smoke decodes above are reused).
python3 run.py decode --gpu rtx5060 --package $P --role cross --out $X/smoke-cross $T
# 3. The 5060's own streams, decoded on the 5060 as the reference.
python3 run.py encode --gpu rtx5060 --out $X/rtx5060 --bundles $B --nvcr $N/cli/nvcr
python3 run.py decode --gpu rtx5060 --package $X/rtx5060 --role reference --out $X/rtx5060 $T
# 4. The package for the trip back.
python3 package.py --run $X/rtx5060 --cross $X/smoke-cross --gpu rtx5060 --out $X/from-rtx5060 \
  --build-dir $N --nvcr-commit $C --bundles-root $B --faults $X/faults.json
```

Send back `$X/from-rtx5060/` (it carries its own `SHA256SUMS`, `gpu.json`, `cross-gpu.json`, `faults.json` and the
5060 bundles' digests in `run-metadata.json`).
