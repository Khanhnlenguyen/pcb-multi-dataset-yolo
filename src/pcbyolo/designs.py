"""Gom ảnh PCB_Defect_Mendeley theo mẫu bo.

Bộ này chụp mỗi mẫu bo vài lần với lỗi khác nhau, có khi xoay 90° hoặc 180°, rồi chia tập ngẫu nhiên.
So hình đường mạch đồng ở tám hướng cho biết hai ảnh có cùng mẫu bo hay không.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

SIZE = 96
SAME = 0.6  # tương quan của hai ảnh cùng mẫu; giữa 0,51 và 0,60 không có cặp nào
RELATED = 0.44  # các bản đi dây khác của cùng một mạch, cũng phải nằm chung một tập


def copper(image: np.ndarray) -> np.ndarray:
    """Hình đường mạch, cắt sát mép mạch và đưa về ``SIZE`` × ``SIZE``."""
    s = 900 / max(image.shape[:2])
    im = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    a = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 1], (5, 5), 0)
    _, m = cv2.threshold(a, 0, 255, cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.where(m)
    x0, x1 = np.percentile(xs, [0.3, 99.7]).astype(int)
    y0, y1 = np.percentile(ys, [0.3, 99.7]).astype(int)
    small = cv2.resize(m[y0:y1 + 1, x0:x1 + 1], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small.astype(np.float32), (0, 0), 1.6)


def similarity(shapes: list[np.ndarray]) -> np.ndarray:
    """Tương quan lớn nhất giữa từng cặp hình qua bốn góc xoay và phép lật gương."""
    def unit(v: np.ndarray) -> np.ndarray:
        v = v - v.mean()
        return (v / np.linalg.norm(v)).ravel()

    base, best = np.stack([unit(v) for v in shapes]), np.full((len(shapes),) * 2, -1.0)
    for k in range(8):
        turned = [np.rot90(v, k % 4) for v in shapes]
        best = np.maximum(best, base @ np.stack([unit(v[:, ::-1] if k > 3 else v) for v in turned]).T)
    return best


def groups(sim: np.ndarray, threshold: float) -> list[list[int]]:
    parent = list(range(len(sim)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in np.argwhere(np.triu(sim, 1) >= threshold):
        parent[find(int(i))] = find(int(j))
    out: dict[int, list[int]] = {}
    for i in range(len(sim)):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def split_designs(root: Path, test: float = 0.2, valid: float = 0.08, seed: int = 0) -> tuple[dict[str, list[Path]], dict]:
    """Chia lại bộ ngoài theo mẫu bo. Trả về ảnh của từng tập và số liệu về cách chia gốc."""
    files = sorted(root.glob("*/images/*.jpg"), key=lambda p: p.name)
    sim = similarity([copper(cv2.imread(str(f))) for f in files])
    origin = [f.parent.parent.name for f in files]
    designs = groups(sim, SAME)
    leaked = sum(origin[i] == "test" and any(origin[k] == "train" for k in g) for g in designs for i in g)
    families = groups(sim, RELATED)
    random.Random(seed).shuffle(families)
    parts: dict[str, list[Path]] = {"test": [], "valid": [], "train": []}
    for fam in families:
        part = next((p for p, share in (("test", test), ("valid", valid)) if len(parts[p]) < share * len(files)), "train")
        parts[part] += [files[i] for i in fam]
    stats = {"images": len(files), "designs": len(designs), "original_test": origin.count("test"), "original_test_leaked": leaked,
             "split": {p: len(v) for p, v in parts.items()}, "test_images": sorted(f.stem for f in parts["test"])}
    return parts, stats
