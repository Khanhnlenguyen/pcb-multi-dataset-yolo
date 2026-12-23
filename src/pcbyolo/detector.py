"""Nhận dạng lỗi bằng mô hình ONNX, không cần PyTorch.

Lỗi PCB rất nhỏ so với cả bo, nên ảnh lớn được quét bằng các ô 320 px chồng nhau.
Bản JavaScript trong ``web/detector.mjs`` làm đúng các bước này; ``tests`` kiểm tra hai bản khớp nhau.

    python -m pcbyolo.detector anh.jpg --model web/models/merged.onnx --out ket_qua.jpg
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .classes import NAMES, NAMES_VI

WINDOW, OVERLAP, PAD = 320, 80, 114
SMALL_BOARD, LARGE_BOARD = 800, 1400  # cạnh dài sau khi đổi cỡ, cho ảnh cả bo


@dataclass
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 theo pixel của ảnh gốc
    score: float
    cls: int

    @property
    def name(self) -> str:
        return NAMES[self.cls]


def target_size(width: int, height: int, mode: str) -> tuple[int, int]:
    """Cỡ ảnh trước khi quét. ``closeup``: vừa một ô. ``board``: phóng để lỗi đủ lớn."""
    longest = max(width, height)
    goal = WINDOW if mode == "closeup" else SMALL_BOARD if longest <= SMALL_BOARD else LARGE_BOARD
    s = goal / longest
    return max(1, round(width * s)), max(1, round(height * s))


def window_starts(length: int) -> list[int]:
    """Vị trí các ô dọc một cạnh; ô cuối luôn sát mép ảnh."""
    if length <= WINDOW:
        return [0]
    step = WINDOW - OVERLAP
    starts = list(range(0, length - WINDOW, step))
    return starts + [length - WINDOW]


def nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou: float = 0.5, inside: float = 0.7) -> list[int]:
    """NMS theo từng lớp. ``inside`` bỏ mảnh khung bị cắt ở mép ô, nằm lọt trong khung lớn hơn."""
    order = np.argsort(-scores, kind="stable")
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    dead, keep = np.zeros(len(boxes), bool), []
    for i in order:
        if dead[i]:
            continue
        keep.append(int(i))
        w = np.minimum(boxes[i, 2], boxes[:, 2]) - np.maximum(boxes[i, 0], boxes[:, 0])
        h = np.minimum(boxes[i, 3], boxes[:, 3]) - np.maximum(boxes[i, 1], boxes[:, 1])
        inter = np.clip(w, 0, None) * np.clip(h, 0, None)
        overlap = (inter / (area[i] + area - inter + 1e-9) > iou) | (inter / (np.minimum(area[i], area) + 1e-9) > inside)
        dead |= overlap & (classes == classes[i])
    return keep


class Detector:
    def __init__(self, model: str | Path, threads: int = 0):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def __call__(self, image: Image.Image, conf: float = 0.25, mode: str = "board") -> list[Detection]:
        image = image.convert("RGB")
        W, H = image.size
        w, h = target_size(W, H, mode)
        scaled = np.asarray(image.resize((w, h), Image.BILINEAR if w > W else Image.BOX), dtype=np.float32) / 255
        found = []
        for y in window_starts(h):
            for x in window_starts(w):
                tile = np.full((WINDOW, WINDOW, 3), PAD / 255, np.float32)
                part = scaled[y:y + WINDOW, x:x + WINDOW]
                tile[: part.shape[0], : part.shape[1]] = part
                out = self.session.run(None, {self.input: tile.transpose(2, 0, 1)[None]})[0][0]  # (4 + lớp, số khung)
                cls = out[4:].argmax(0)
                score = out[4:].max(0)
                k = score > conf
                cx, cy, bw, bh = out[:4, k]
                found.append(np.stack([cx - bw / 2 + x, cy - bh / 2 + y, cx + bw / 2 + x, cy + bh / 2 + y, score[k], cls[k]], 1))
        d = np.concatenate(found)
        d[:, [0, 2]] = d[:, [0, 2]].clip(0, w) * (W / w)
        d[:, [1, 3]] = d[:, [1, 3]].clip(0, h) * (H / h)
        return [Detection(tuple(map(float, d[i, :4])), float(d[i, 4]), int(d[i, 5])) for i in nms(d[:, :4], d[:, 4], d[:, 5])]


COLORS = ["#ffb000", "#00c2ff", "#ff4d6d", "#b388ff", "#5ce65c", "#ff8a3d"]


def draw(image: Image.Image, detections: list[Detection]) -> Image.Image:
    out = image.convert("RGB").copy()
    d, lw = ImageDraw.Draw(out), max(2, max(out.size) // 400)
    for r in detections:
        x1, y1, x2, y2 = r.box
        d.rectangle([x1 - lw, y1 - lw, x2 + lw, y2 + lw], outline=COLORS[r.cls], width=lw)
        d.text((x1, max(0, y1 - 14)), f"{r.name} {r.score:.0%}", fill=COLORS[r.cls])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Tìm lỗi trên ảnh PCB")
    ap.add_argument("image", type=Path)
    ap.add_argument("--model", type=Path, default=Path("web/models/adapted.onnx"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--mode", choices=["board", "closeup"], default="board", help="ảnh cả bo hay cận cảnh")
    ap.add_argument("--out", type=Path, help="lưu ảnh có khung lỗi")
    a = ap.parse_args()
    im = Image.open(a.image)
    found = Detector(a.model)(im, a.conf, a.mode)
    print(json.dumps([{"loi": NAMES_VI[d.cls], "class": d.name, "score": round(d.score, 3), "box": [round(v) for v in d.box]}
                      for d in found], ensure_ascii=False, indent=2))
    if a.out:
        draw(im, found).save(a.out)


if __name__ == "__main__":
    main()
