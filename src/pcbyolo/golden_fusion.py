"""Đo việc kiểm tra chéo: chỉ giữ cảnh báo của mô hình ở những chỗ bo đang soi thật sự khác bo chuẩn.

Chạy sau ``tools/golden_eval.mjs``. Kết quả được ghi thêm vào ``results/golden.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .detector import Detector
from .evaluate import iou_matrix


def main() -> None:
    ap = argparse.ArgumentParser(description="Đo mô hình có và không có bo chuẩn")
    ap.add_argument("--pairs", type=Path, default=Path("data/golden"))
    ap.add_argument("--model", type=Path, default=Path("web/models/final.onnx"))
    ap.add_argument("--report", type=Path, default=Path("results/golden.json"))
    a = ap.parse_args()
    report, detector = json.loads(a.report.read_text()), Detector(a.model)
    count = {s: {"alone": np.zeros(3, int), "checked": np.zeros(3, int)} for s in report}  # đúng, số cảnh báo, số lỗi thật
    for row in json.loads((a.pairs / "found.json").read_text()):
        w, h = row["size"]
        im = Image.fromarray(np.fromfile(a.pairs / f"{row['img']}.bin", np.uint8).reshape(h, w, 4)[..., :3])
        xyxy = lambda b, w=w, h=h: [b["x1"] * w, b["y1"] * h, b["x2"] * w, b["y2"] * h]
        truth, spots = np.array([xyxy(t) for t in row["truth"]]), np.array([xyxy(s) for s in row["spots"]]).reshape(-1, 4)
        cls = np.array([int(t["cls"]) for t in row["truth"]])
        found = detector(im, 0.35, "board")
        differs = [bool(len(spots)) and iou_matrix(np.array([d.box]), spots).max() > 0 for d in found]
        for name, kept in (("alone", [d for d in found if d.score >= 0.5]), ("checked", [d for d, ok in zip(found, differs) if ok])):
            used, good = np.zeros(len(truth), bool), 0
            for d in kept:
                m = np.where(used | (cls != d.cls), 0, iou_matrix(np.array([d.box]), truth)[0])
                if m.max() >= 0.5:
                    used[m.argmax()], good = True, good + 1
            count[row["set"]][name] += (good, len(kept), len(truth))
    for s, v in count.items():
        report[s]["model"] = {k: {"right": int(n[0]), "alarms": int(n[1]), "defects": int(n[2])} for k, n in v.items()}
        print(s, {k: f"cảnh báo đúng {n[0] / n[1]:.1%}, tìm được {n[0] / n[2]:.1%}" for k, n in v.items()})
    a.report.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
