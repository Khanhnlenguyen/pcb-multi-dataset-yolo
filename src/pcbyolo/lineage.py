"""Truy nguồn: ảnh nào trong các bộ dữ liệu thực ra xuất phát từ cùng một bo mạch."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from .yolo_io import by_origin

_BOARD = re.compile(r"^(\d+)_([a-z_]+)_(\d+)_jpg$", re.IGNORECASE)
_TILE = re.compile(r"^([a-z_]+?)(\d+)_y(\d+)_x(\d+)_jpg$", re.IGNORECASE)


def board_of_hripcb(name: str) -> str:
    """'04_short_05_jpg' -> '04'"""
    m = _BOARD.match(name)
    if not m:
        raise ValueError(f"Không phải tên ảnh HRIPCB: {name}")
    return m[1]


def tile_index(hrip_origins: list[str]) -> dict[tuple[str, int], str]:
    """Ánh xạ (lớp, số thứ tự) của PCB-Defect-Detection-2 sang ảnh gốc HRIPCB.

    Bộ này đánh số ảnh từ 1 trong từng lớp, theo đúng thứ tự (bo, số ảnh) của HRIPCB.
    """
    per_class: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for name in hrip_origins:
        m = _BOARD.match(name)
        if m:
            per_class[m[2].lower()].append((int(m[1]), int(m[3]), name))
    return {(c, i): n for c, v in per_class.items() for i, (_, _, n) in enumerate(sorted(v), 1)}


def board_of_tile(name: str, index: dict[tuple[str, int], str]) -> str:
    m = _TILE.match(name)
    if not m:
        raise ValueError(f"Không phải tên ảnh cắt: {name}")
    return board_of_hripcb(index[(m[1].lower(), int(m[2]))])


def board_of_deeppcb(name: str) -> str:
    """'12000123_test_jpg' -> '12000' (nhóm bo mà ảnh được cắt ra)"""
    return name[:5]


def leakage(split_of_image: dict[str, tuple[str, str]]) -> dict[str, float]:
    """Tỉ lệ ảnh valid/test có ảnh cùng gốc nằm trong train.

    ``split_of_image``: mã ảnh -> (tập, ảnh gốc).
    """
    train = {o for s, o in split_of_image.values() if s == "train"}
    out = {}
    for split in ("valid", "test"):
        rows = [o for s, o in split_of_image.values() if s == split]
        out[split] = sum(o in train for o in rows) / max(len(rows), 1)
    return out


def boards(raw: Path) -> dict[str, dict[str, str]]:
    """Ảnh gốc -> mã bo, cho ba miền dữ liệu dùng để huấn luyện."""
    hrip = by_origin(raw / "HRIPCB-3")
    index = tile_index(list(hrip))
    return {
        "boards": {k: board_of_hripcb(k) for k in hrip},
        "tiles": {k: board_of_tile(k, index) for k in by_origin(raw / "PCB-Defect-Detection-2")},
        "deeppcb": {k: board_of_deeppcb(k) for k in by_origin(raw / "DeepPCB-5")},
    }
