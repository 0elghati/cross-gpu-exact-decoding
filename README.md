# Exact integer decoding for cross-GPU learned video compression

Omar El Ghati, Hossam Elghati, Othmane Alaoui-Fdili, Nawal Alioua, Walid Bouarifi

This repository contains the research code and the campaign scripts of our paper *Exact integer decoding for cross-GPU
learned video compression*. Learned video codecs often fail to decode on a GPU other than the encoder's, since the two
GPUs round differently and a single probability-table index that differs breaks entropy decoding. We compute in
fixed-point integers every value that can reach an entropy decision or is carried to the next frame, and we keep the
released weights of DCVC-RT and DCVC-UF without retraining.

The runtime we evaluate in the paper is [NVCR](https://github.com/0elghati/nvcr), where this integer loop is the
`nvcr.fx.v1` profile. The code here is the PyTorch implementation that the DCVC-RT programs of NVCR were exported from,
and the scripts that ran and checked the cross-GPU campaign.

## Contents

| Path | What it is |
|---|---|
| `exactrt/` | The exact integer loop in PyTorch with Triton kernels, for DCVC-RT (`intra.py`, `inter.py`, `loop.py`) and DCVC-UF (`uf.py`) |
| `tables/` | Probability tables, index edges and lookup tables, built once and loaded unchanged on every device, and the input shift of each layer (`policies/`) |
| `scripts/xloop.py`, `scripts/cmp_video.py` | The ablation: entropy model alone against the whole loop |
| `scripts/xdev.py`, `scripts/cmp.py` | The plain FP32 test of upstream DCVC-RT on 2 devices |
| `scripts/fx_parity.py`, `scripts/fx_parity_uf.py`, `scripts/fx_run.cpp` | Stage-by-stage comparison of NVCR's integer programs with this implementation |
| `scripts/xgpu/` | The cross-GPU campaign: encoding, decoding, pass rules, planted faults, BD-rate and decoding speed, with their tests |
| `patches/` | The test patch that makes NVCR 1.7.0 record DCVC-UF entropy traces, and a binding for DCVC-UF's display network |

The results themselves (verdicts, per-frame SHA-256 and PSNR, trace digests, rate and speed records) are in our data
package on Zenodo, doi:[10.5281/zenodo.25635458](https://doi.org/10.5281/zenodo.25635458).

## Requirements

- Python 3.12, PyTorch 2.6.0 with CUDA 12.6 and Triton 3.5.1 are the versions we used on the RTX 4070.
- [microsoft/DCVC](https://github.com/microsoft/DCVC), with its `DCVC-RT` folder copied or linked to `DCVC-RT/` at the
  root of this repository and the released checkpoints in `DCVC-RT/checkpoints/`. We used commit `cbdae87` for the plain
  FP32 test and for DCVC-UF. `build_ext.sh` builds its C++ and CUDA extensions.
- BasketballDrive (HEVC Class B, 1920x1080) as `data/BasketballDrive_1920x1080_50.yuv` for the ablation.
- The campaign scripts need only Python 3 with NumPy (SciPy for `rd.py`), an NVCR build and its engine bundles.

## Ablation

Each stream is encoded once in FP16 on the GPU, then decoded in GPU FP16, GPU FP32 and CPU FP32.

```
python scripts/xloop.py enc --design entropy --dev cuda --dtype fp16 --bin runs/entropy/g16.bin --log runs/entropy/enc_g16.json
python scripts/xloop.py dec --design entropy --dev cuda --dtype fp16 --bin runs/entropy/g16.bin --log runs/entropy/dec_g16_g16.json
python scripts/xloop.py dec --design entropy --dev cuda --dtype fp32 --bin runs/entropy/g16.bin --log runs/entropy/dec_g16_g32.json
python scripts/xloop.py dec --design entropy --dev cpu --dtype fp32 --bin runs/entropy/g16.bin --log runs/entropy/dec_g16_c32.json
python scripts/cmp_video.py runs/entropy runs/upstream_out.json
```

With `--design loop`, the whole loop is exact. `runs/upstream_out.json` is the output of upstream's `test_video.py` for
the same clip and QPs, which `cmp_video.py` uses as the reference of its BD-rate. The entropy-only run in the paper used
this version of the code. The full-loop run is older and used an earlier version of it.

## Plain FP32 test

```
python scripts/xdev.py enc --plain --dtype fp32 --code DCVC-RT --src crew_cif.yuv --w 352 --h 288 --qp 21 --bin crew.bin --log enc.npz
python scripts/xdev.py dec --plain --dtype fp32 --code DCVC-RT --src crew_cif.yuv --w 352 --h 288 --qp 21 --bin crew.bin --log dec.npz
python scripts/cmp.py enc.npz dec.npz
```

The second command runs on the other device (`--dev cpu` for a CPU). A stream fails if any table index or skip flag of
the decoder differs from the encoder's.

## Cross-GPU campaign

We encoded 20 sequences at QP 0, 21, 42 and 63 with 2 codecs in 2 numerics (`nvcr.fx.v1` and native FP16), which gives
320 streams per encoding GPU, and decoded them on the other GPUs. `scripts/xgpu/README-5060.md` gives the commands as
they were sent with the streams to the second GPU.

A stream in `nvcr.fx.v1` passes when:

1. the decoder exits without error, writes as many frames as were encoded and leaves no bytes unread, with the
   range-coder end state checked on every frame,
2. frame 0 is byte-identical to the reference decode in every plane,
3. for DCVC-UF, the digest of every table index and every decoded symbol equals the reference's, unit by unit.

P pictures are computed in FP16, so their differences are reported and are not part of the rule. A native stream is
classified as bit-exact, completed but not bit-exact, clean failure, or silent garbage (a written frame more than 5 dB
below the reference decode in PSNR-Y).

`faults.py` plants 6 faults, and each must be caught:

| Fault | Planted change |
|---|---|
| F1 | a changed byte in frame 0 of a reference decode |
| F2 | a changed table index in a DCVC-UF trace |
| F3 | a flipped payload byte after the I frame |
| F4 | an engine bundle without its integer plans |
| F4b | an engine bundle whose integer plans do not match its programs |
| F5 | a changed stream byte in the package |

`speed_run.py` measures the decoding speed at 1080p with NVCR 1.9.3. Its rules are at the top of the file.

The tests need no GPU:

```
cd scripts/xgpu && python -m unittest discover -p "test_*.py"
```

## Limits

We tested NVIDIA GPUs only (RTX 4070, RTX 5060 Laptop and Jetson Orin Nano Super). The claim covers the entropy decisions
and the state carried by the decoder. The displayed P pictures stay in floating point and are not identical across GPUs.

## Citation and licence

Please cite the paper (see `CITATION.cff`). Our code is under the MIT licence (`LICENSE`). Parts of it follow the
structure of Microsoft's DCVC code, and the files in `tables/` are built from its released checkpoints. DCVC is also
under the MIT licence, and its notice is in `licenses/`.
