"""Chọn ngưỡng tin cậy riêng cho từng loại lỗi, trên tập valid.

Mô hình tự tin với lỗi này hơn lỗi khác, nên một ngưỡng chung luôn thiệt cho lớp nào đó. Với mỗi lớp, ngưỡng được chọn
để F1 trung bình trên bốn loại ảnh là cao nhất. ``detector.calibrate`` sau đó co giãn điểm để ngưỡng này rơi vào 0,5.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .classes import NAMES
from .dataset import split_designs
from .evaluate import folder, match, predict, whole_boards
from .yolo_io import label_path

GRID = np.arange(0.06, 0.8, 0.01)


def valid_items(clean: Path, raw: Path, fixed: Path) -> dict[str, tuple[list[tuple[str, str]], str]]:
    external = split_designs(raw / "PCB_Defect_Mendeley")[0]["valid"]
    return {"boards": (whole_boards(raw, fixed, "valid"), "board"), "tiles": (folder(clean / "tiles", "valid"), "closeup"),
            "deeppcb": (folder(clean / "deeppcb", "valid"), "closeup"), "external": ([(str(f), str(label_path(f))) for f in external], "board")}


def f1_curves(rows: list) -> np.ndarray:
    """F1 của từng lớp (hàng) ở từng ngưỡng trong ``GRID`` (cột); lớp không xuất hiện thì là NaN."""
    out = np.full((len(NAMES), len(GRID)), np.nan)
    for c in range(len(NAMES)):
        n = sum(int((t[:, 0] == c).sum()) for _, t in rows)
        if n == 0:
            continue
        hit = np.concatenate([match(p[p[:, 0] == c][:, 2:], t[t[:, 0] == c][:, 1:])[:, 0] for p, t in rows])
        score = np.concatenate([p[p[:, 0] == c][:, 1] for p, _ in rows])
        for i, g in enumerate(GRID):
            k = score >= g
            out[c, i] = 2 * hit[k].sum() / max(k.sum() + n, 1)
    return out


def calibrate_model(model: Path, clean: Path, raw: Path, fixed: Path) -> dict[str, list[float]]:
    items, chosen = valid_items(clean, raw, fixed), {}
    for name, careful in (("fast", False), ("careful", True)):
        curves = np.stack([f1_curves(predict(model, rows, mode, careful, raw=True)) for rows, mode in items.values()])
        mean = np.nanmean(curves, 0)
        smooth = np.stack([np.convolve(np.pad(m, 2, mode="edge"), np.ones(5) / 5, "valid") for m in mean])
        chosen[name] = [round(float(GRID[i]), 2) for i in smooth.argmax(1)]
        print(name, dict(zip(NAMES, chosen[name])), "F1 trung bình", round(float(mean[range(len(NAMES)), smooth.argmax(1)].mean()), 3), flush=True)
    return chosen
