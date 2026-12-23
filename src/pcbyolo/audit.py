"""Kiểm toán bộ dữ liệu gộp của bài giữa kỳ: rò rỉ giữa các tập và nhãn đặt sai chỗ.

Ảnh trong FINAL_DATASET đã bị đổi tên, nên được nối lại với ảnh nguồn bằng mã MD5.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .evaluate import iou_matrix
from .lineage import _TILE, leakage, tile_index
from .yolo_io import SPLITS, label_path, origin, read_labels

SOURCES = ("DeepPCB-5", "HRIPCB-3", "PCB-Defect-Detection-2", "PKU_Dataset")


def corners(labels: np.ndarray) -> np.ndarray:
    x, y, w, h = labels[:, 1], labels[:, 2], labels[:, 3], labels[:, 4]
    return np.column_stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


def misplaced(given: np.ndarray, right: np.ndarray, iou: float = 0.5) -> int:
    """Số khung gốc mà một dự đoán đúng hoàn toàn vẫn không khớp được (IoU dưới ngưỡng)."""
    if len(given) == 0 or len(right) == 0:
        return len(given)
    m = iou_matrix(corners(given), corners(right))
    m[given[:, 0][:, None] != right[:, 0][None]] = 0
    return int((m.max(1) < iou).sum())


def photo(dataset: str, name: str, index: dict[tuple[str, int], str]) -> str:
    """Tấm ảnh chụp gốc: HRIPCB, PKU và PCB-Defect-Detection-2 dùng chung 693 tấm."""
    o = origin(name)
    if dataset == "PCB-Defect-Detection-2":
        m = _TILE.match(o)
        return "pku/" + index[(m[1].lower(), int(m[2]))]
    return ("deeppcb/" if dataset == "DeepPCB-5" else "pku/") + o


def audit(final: Path, raw: Path, fixed: Path) -> dict:
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
    source = {md5(p): (ds, s, p) for ds in SOURCES for s in SPLITS for p in sorted((raw / ds / s / "images").glob("*.jpg"))}
    index = tile_index(sorted({origin(p.name) for ds, _, p in source.values() if ds == "HRIPCB-3"}))
    same_file, same_origin, same_photo = {}, {}, {}
    count: dict[str, Counter] = defaultdict(Counter)
    for split in SPLITS:
        for p in (final / split / "images").glob("*.jpg"):
            key = md5(p)
            ds, s, src = source[key]
            same_file[str(p)] = (split, key)
            same_origin[str(p)] = (split, f"{ds}/{origin(src.name)}")
            same_photo[str(p)] = (split, photo(ds, src.name, index))
            given = read_labels(label_path(p))
            count[split]["labels"] += len(given)
            fixed_label = fixed / ds / s / "labels" / f"{src.stem}.txt"
            if fixed_label.exists():
                count[split]["misplaced"] += misplaced(given, read_labels(fixed_label))
    return {
        "merged": {s: {**count[s], "misplaced_ratio": round(count[s]["misplaced"] / count[s]["labels"], 4)} for s in SPLITS},
        "leakage": {"identical_file": leakage(same_file), "same_origin": leakage(same_origin), "same_photo": leakage(same_photo)},
        "repair": json.loads((fixed / "repair_report.json").read_text()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Kiểm toán FINAL_DATASET của bài giữa kỳ")
    ap.add_argument("--final", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--fixed", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/audit.json"))
    a = ap.parse_args()
    out = audit(a.final, a.raw, a.fixed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
