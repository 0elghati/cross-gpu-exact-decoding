"""The cross-GPU campaign's matrix: 20 sequences from ~/datasets, four QPs, two codecs, two numerics."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import yuv

DATASETS = Path(os.environ.get("XGPU_DATASETS", Path.home() / "datasets"))
QPS = (0, 21, 42, 63)
CODECS = ("dcvc-rt", "dcvc-uf")
NUMERICS = ("nvcr.fx.v1", "native")
GOP_SIZE = 65528  # one I-frame per stream (upstream's intra_period -1); DCVC-UF needs a multiple of 8
PROFILE = {"qcif": "qcif", "cif": "cif", "720p": "720p", "hd": "1080p"}
SIZE = {"qcif": (176, 144), "cif": (352, 288), "720p": (1280, 720), "hd": (1920, 1080)}


@dataclasses.dataclass(frozen=True)
class Sequence:
    name: str
    cls: str
    path: Path
    width: int
    height: int
    frames: int


_TABLE = (
    ("akiyo", "qcif", "akiyo_qcif.yuv", 300),
    ("bowing", "qcif", "bowing_qcif.yuv", 300),
    ("carphone", "qcif", "carphone_qcif.yuv", 382),
    ("coastguard", "qcif", "coastguard_qcif.yuv", 300),
    ("foreman", "qcif", "foreman_qcif.yuv", 300),
    ("crew", "cif", "crew_cif.yuv", 300),
    ("flower", "cif", "flower_cif.yuv", 250),
    ("mother_daughter", "cif", "mother_daughter_cif.yuv", 300),
    ("paris", "cif", "paris_cif.yuv", 266),  # the file holds 266.25 frames
    ("waterfall", "cif", "waterfall_cif.yuv", 260),
    ("fourpeople", "720p", "FourPeople_1280x720_60.yuv", 600),  # the file holds 601; upstream uses 600
    ("johnny", "720p", "Johnny_1280x720_60.yuv", 600),
    ("in_to_tree", "720p", "in_to_tree_420_720p50.yuv", 500),
    ("old_town_cross", "720p", "old_town_cross_420_720p50.yuv", 500),
    ("park_joy", "720p", "park_joy_420_720p50.yuv", 500),
    ("basketballdrive", "hd", "BasketballDrive_1920x1080_50.yuv", 500),
    ("honeybee", "hd", "HoneyBee_1920x1080_120fps_420_8bit_YUV.yuv", 600),
    ("jockey", "hd", "Jockey_1920x1080_120fps_420_8bit_YUV.yuv", 600),
    ("kimono", "hd", "Kimono_1920x1080_24.yuv", 240),
    ("readysteadygo", "hd", "ReadySteadyGo_1920x1080_120fps_420_8bit_YUV.yuv", 600),
)

SEQUENCES = tuple(Sequence(name, cls, DATASETS / cls / file, *SIZE[cls], frames)
                  for name, cls, file, frames in _TABLE)


def stream_id(codec: str, numerics: str, seq: Sequence, qp: int) -> str:
    return f"{codec}/{numerics}/{seq.name}_q{qp:02d}"


def check_source(seq: Sequence) -> None:
    if not seq.path.is_file():
        raise ValueError(f"{seq.name}: source {seq.path} is missing")
    whole, _ = yuv.count_frames(seq.path, seq.width, seq.height)
    if whole < seq.frames:
        raise ValueError(f"{seq.name}: {seq.path} holds {whole} frames, {seq.frames} needed")
