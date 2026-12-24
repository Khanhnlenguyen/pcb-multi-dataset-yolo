"""Chấm điểm mô hình ONNX: AP theo từng lớp, và ma trận đánh giá chéo giữa các miền dữ liệu."""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from .classes import NAMES
from .dataset import board_ids, split_of
from .detector import Detector
from .yolo_io import by_origin, read_labels

IOUS = np.arange(0.5, 1.0, 0.05)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def match(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Dự đoán nào đúng ở từng ngưỡng IoU. pred: (n, 4) đã xếp theo điểm giảm dần."""
    hit = np.zeros((len(pred), len(IOUS)), bool)
    if len(pred) and len(truth):
        M = iou_matrix(pred, truth)
        for t, thr in enumerate(IOUS):
            used = np.zeros(len(truth), bool)
            for i in range(len(pred)):
                row = np.where(used, 0, M[i])
                j = int(row.argmax())
                if row[j] >= thr:
                    used[j], hit[i, t] = True, True
    return hit


def average_precision(hit: np.ndarray, scores: np.ndarray, n_truth: int) -> float:
    """AP nội suy 101 điểm, như COCO."""
    if n_truth == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(hit[order])
    recall, precision = tp / n_truth, tp / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1] if len(tp) else precision
    i = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.where(i < len(precision), np.append(precision, 0)[np.minimum(i, len(precision))], 0).mean())


_det: Detector | None = None


def _init(model: str, raw: bool = False) -> None:
    global _det
    _det = Detector(model, threads=1)
    if raw:
        _det.thresholds = {}


def _one(job: tuple[str, str, str, bool]) -> tuple[np.ndarray, np.ndarray]:
    image, label, mode, careful = job
    im = Image.open(image)
    W, H = im.size
    t = read_labels(Path(label))
    truth = np.column_stack([t[:, 0], (t[:, 1] - t[:, 3] / 2) * W, (t[:, 2] - t[:, 4] / 2) * H,
                             (t[:, 1] + t[:, 3] / 2) * W, (t[:, 2] + t[:, 4] / 2) * H])
    found = _det(im, 0.01, mode, careful)
    return np.array([[d.cls, d.score, *d.box] for d in found]).reshape(-1, 6), truth


def predict(model: Path, items: list[tuple[str, str]], mode: str, careful: bool = False, raw: bool = False, workers: int = 2) -> list:
    """Dự đoán và nhãn thật của từng ảnh. ``raw``: giữ điểm gốc của mô hình, chưa hiệu chỉnh."""
    with Pool(workers, _init, (str(model), raw)) as pool:
        return pool.map(_one, [(a, b, mode, careful) for a, b in items], chunksize=4)


def evaluate(model: Path, items: list[tuple[str, str]], mode: str, conf: float = 0.25, careful: bool = False) -> dict:
    """``items``: các cặp (ảnh, nhãn). Precision và recall tính ở ngưỡng ``conf``, IoU 0,5."""
    rows = predict(model, items, mode, careful)
    per = {}
    for c, name in enumerate(NAMES):
        hits, scores, n = [], [], 0
        for pred, truth in rows:
            p, t = pred[pred[:, 0] == c], truth[truth[:, 0] == c]
            n += len(t)
            hits.append(match(p[:, 2:], t[:, 1:]))
            scores.append(p[:, 1])
        hit, score = np.concatenate(hits), np.concatenate(scores)
        if n == 0:
            continue
        ap = [average_precision(hit[:, i], score, n) for i in range(len(IOUS))]
        k = score >= conf
        tp = int(hit[k, 0].sum())
        per[name] = {"n": n, "ap50": ap[0], "ap": float(np.mean(ap)), "precision": tp / max(int(k.sum()), 1), "recall": tp / n}
    mean = {m: float(np.mean([v[m] for v in per.values()])) for m in ("ap50", "ap", "precision", "recall")}
    return {"images": len(items), "defects": sum(v["n"] for v in per.values()), **mean, "classes": per}


def folder(root: Path, split: str = "test") -> list[tuple[str, str]]:
    return [(str(p), str(root / split / "labels" / f"{p.stem}.txt")) for p in sorted((root / split / "images").glob("*.jpg"))]


def whole_boards(raw: Path, fixed: Path, split: str) -> list[tuple[str, str]]:
    """Ảnh nguyên bo của HRIPCB-3 thuộc một tập, kèm nhãn đã sửa. Đây là cách mô hình được dùng trên web."""
    ids = board_ids(raw)["boards"]
    return [(str(f), str(fixed / "HRIPCB-3" / f.parent.parent.name / "labels" / f"{f.stem}.txt"))
            for o, files in sorted(by_origin(raw / "HRIPCB-3").items()) if split_of("boards", ids[o]) == split for f in files]


def main() -> None:
    ap = argparse.ArgumentParser(description="Đánh giá mô hình trên một thư mục ảnh")
    ap.add_argument("model", type=Path)
    ap.add_argument("root", type=Path, help="thư mục có test/images và test/labels")
    ap.add_argument("--mode", choices=["board", "closeup"], default="closeup")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    print(json.dumps(evaluate(a.model, folder(a.root, a.split), a.mode), indent=2))


if __name__ == "__main__":
    main()
