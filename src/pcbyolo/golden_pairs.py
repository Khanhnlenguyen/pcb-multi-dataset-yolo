"""Chuẩn bị các cặp (bo chuẩn, bo cần soi) để đo ``web/golden.mjs``; xem ``tools/golden_eval.mjs``.

- Bo xanh HRIPCB: bo chuẩn là trung vị của 41 ảnh chụp thẳng cùng một bo, mỗi ảnh có lỗi ở chỗ khác nhau.
  Bo cần soi là các ảnh bị xoay. Lỗi được ghép vào cùng một tấm ảnh gốc, nên phần này dễ hơn thực tế.
- Bo vàng Mendeley: mỗi ảnh là một tấm bo thật khác nhau của cùng một mẫu thiết kế, nên giống ngoài xưởng hơn.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

from .designs import SAME, copper, groups, similarity, split_designs
from .repair import repair_group
from .yolo_io import by_origin, label_path, read_labels

SIDE = 1000


def main() -> None:
    ap = argparse.ArgumentParser(description="Chuẩn bị dữ liệu đo cách so với bo chuẩn")
    ap.add_argument("--raw", type=Path, required=True, help="thư mục PCB_DATASET_YOLO")
    ap.add_argument("--out", type=Path, default=Path("data/golden"))
    ap.add_argument("--per-board", type=int, default=24)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng, rows = random.Random(0), []

    def dump(im: np.ndarray, name: str) -> list[int]:
        cv2.cvtColor(im, cv2.COLOR_BGR2RGBA).tofile(a.out / f"{name}.bin")
        return [im.shape[1], im.shape[0]]

    hrip = by_origin(a.raw / "HRIPCB-3")
    for board in ("05", "12"):
        upright, turned = [], []
        for origin, files in hrip.items():
            if origin.startswith(f"{board}_"):
                for r in repair_group(files, []):
                    (turned if (r.shift_px or 0) > 5 else upright).append((r.image, r.labels))
        clean = np.median(np.stack([cv2.imread(str(f)) for f, _ in rng.sample(upright, 41)]), 0).astype(np.uint8)
        size = dump(clean, f"golden_{board}")
        for k, (f, labels) in enumerate(rng.sample(turned, min(a.per_board, len(turned)))):
            name = f"t{board}_{k}"
            rows.append({"set": "green", "ref": f"golden_{board}", "ref_size": size, "img": name, "size": dump(cv2.imread(str(f)), name),
                         "file": f.stem, "labels": labels.tolist()})

    files = split_designs(a.raw / "PCB_Defect_Mendeley")[0]["test"]
    for q, members in enumerate(groups(similarity([copper(cv2.imread(str(f))) for f in files]), SAME)):
        for i in members if len(members) >= 4 else []:
            im = cv2.imread(str(files[i]))
            im = cv2.resize(im, None, fx=SIDE / max(im.shape), fy=SIDE / max(im.shape), interpolation=cv2.INTER_AREA)
            name = f"y{files[i].stem[-3:]}"
            rows.append({"set": "yellow", "group": q, "img": name, "size": dump(im, name), "file": files[i].stem,
                         "labels": read_labels(label_path(files[i])).tolist()})
    (a.out / "pairs.json").write_text(json.dumps(rows))
    print({s: sum(r["set"] == s for r in rows) for s in ("green", "yellow")})


if __name__ == "__main__":
    main()
