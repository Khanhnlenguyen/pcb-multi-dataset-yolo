"""Đọc, ghi nhãn YOLO và gom các ảnh sinh ra từ cùng một ảnh gốc."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

SPLITS = ("train", "valid", "test")
_COPY = re.compile(r"^bal_\d+_\d+_")
_ROBOFLOW = re.compile(r"\.rf\.[0-9a-f]+$")


def origin(name: str) -> str:
    """Tên ảnh gốc: bỏ tiền tố nhân bản ``bal_`` và mã băm mà Roboflow gắn vào.

    >>> origin("bal_0_12_04_short_05_jpg.rf.0a1b.jpg")
    '04_short_05_jpg'
    """
    stem = _COPY.sub("", Path(name).stem)
    return _ROBOFLOW.sub("", stem)


def label_path(image: Path) -> Path:
    return image.parent.parent / "labels" / f"{image.stem}.txt"


def read_labels(path: Path) -> np.ndarray:
    """Trả về mảng (n, 5): lớp, x tâm, y tâm, rộng, cao."""
    if not path.exists():
        return np.zeros((0, 5))
    rows = [[float(v) for v in line.split()[:5]] for line in path.read_text().splitlines() if line.strip()]
    return np.array(rows, dtype=float).reshape(-1, 5)


def write_labels(path: Path, labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{int(r[0])} " + " ".join(f"{v:.6f}" for v in r[1:]) + "\n" for r in labels))


def images(root: Path) -> list[Path]:
    return sorted(p for s in SPLITS for p in (root / s / "images").glob("*.jpg"))


def by_origin(root: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in images(root):
        groups[origin(p.name)].append(p)
    return dict(groups)
