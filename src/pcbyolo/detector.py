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
BASE = 0.1  # ngưỡng quét; web quét một lần ở mức này, thanh trượt chỉ lọc lại
EDGE = 4  # khung cách mép ô dưới 4 px được coi là bị cắt
FLIPS = [(False, False), (True, False), (False, True), (True, True)]  # bốn chiều nhìn của chế độ soi kỹ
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


def stitch(boxes: np.ndarray, cut: np.ndarray, gap: float = 4.0) -> np.ndarray:
    """Nối các mảnh của cùng một lỗi bị hai ô kề nhau cắt đôi.

    boxes: (n, 6) gồm x1, y1, x2, y2, điểm, lớp. cut: (n, 4) cho biết khung chạm mép trong của ô ở cạnh
    trái, trên, phải, dưới hay không.
    """
    n = len(boxes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            i = parent[i]
        return i

    for i in range(n):
        for j in range(n):
            if i == j or boxes[i, 5] != boxes[j, 5]:
                continue
            for along, across, end, start in ((0, 1, 2, 0), (1, 0, 3, 1)):  # nối ngang rồi nối dọc: i đứng trước j
                if not (cut[i, end] and cut[j, start]) or boxes[i, along] >= boxes[j, along + 2]:
                    continue
                if boxes[j, along] > boxes[i, along + 2] + gap or boxes[j, along] < boxes[i, along]:
                    continue
                shared = min(boxes[i, across + 2], boxes[j, across + 2]) - max(boxes[i, across], boxes[j, across])
                if shared > 0.5 * min(boxes[i, across + 2] - boxes[i, across], boxes[j, across + 2] - boxes[j, across]):
                    parent[find(j)] = find(i)
    out = {}
    for i in range(n):
        r = find(i)
        if r not in out:
            out[r] = boxes[i].copy()
        else:
            o = out[r]
            o[:2], o[2:4], o[4] = np.minimum(o[:2], boxes[i, :2]), np.maximum(o[2:4], boxes[i, 2:4]), max(o[4], boxes[i, 4])
    return np.array(list(out.values())).reshape(-1, 6)


def fuse(passes: list[np.ndarray], iou: float = 0.5) -> np.ndarray:
    """Bỏ phiếu giữa các lượt nhìn: khung trùng nhau được lấy trung bình, lỗi chỉ thấy ở ít lượt bị trừ điểm."""
    rows = np.concatenate(passes)
    clusters: list[list] = []  # [khung trung bình, tổng điểm, lớp]
    for r in rows[np.argsort(-rows[:, 4], kind="stable")]:
        best, at = iou, None
        for k in clusters:
            if k[2] != r[5]:
                continue
            c = k[0]
            w, h = min(c[2], r[2]) - max(c[0], r[0]), min(c[3], r[3]) - max(c[1], r[1])
            if w <= 0 or h <= 0:
                continue
            v = w * h / ((c[2] - c[0]) * (c[3] - c[1]) + (r[2] - r[0]) * (r[3] - r[1]) - w * h + 1e-9)
            if v > best:
                best, at = v, k
        if at is None:
            clusters.append([r[:4].copy(), r[4], r[5]])
        else:
            at[0] = (at[0] * at[1] + r[:4] * r[4]) / (at[1] + r[4])
            at[1] += r[4]
    return np.array([[*c, min(s / len(passes), 1), k] for c, s, k in clusters]).reshape(-1, 6)


def calibrate(score: np.ndarray, cls: np.ndarray, thresholds: list[float] | None) -> np.ndarray:
    """Co giãn điểm từng lớp để ngưỡng tốt nhất của lớp đó rơi đúng 0,5."""
    if not thresholds:
        return score
    t = np.asarray(thresholds)[cls.astype(int)]
    return np.where(score < t, score / t / 2, 0.5 + (score - t) / (1 - t) / 2)


class Detector:
    """``careful=True`` nhìn ảnh ở bốn chiều lật rồi bỏ phiếu: chậm gấp bốn, chính xác hơn."""

    def __init__(self, model: str | Path, threads: int = 0):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        table = Path(model).with_name("calibration.json")
        self.thresholds = json.loads(table.read_text()).get(Path(model).stem, {}) if table.exists() else {}

    def _scan(self, scaled: np.ndarray, conf: float) -> np.ndarray:
        h, w = scaled.shape[:2]
        boxes, cuts = [], []
        for y in window_starts(h):
            for x in window_starts(w):
                tile = np.full((WINDOW, WINDOW, 3), PAD / 255, np.float32)
                part = scaled[y:y + WINDOW, x:x + WINDOW]
                tile[: part.shape[0], : part.shape[1]] = part
                out = self.session.run(None, {self.input: tile.transpose(2, 0, 1)[None]})[0][0]  # (4 + lớp, số khung)
                cls, score = out[4:].argmax(0), out[4:].max(0)
                k = score > conf
                cx, cy, bw, bh = out[:4, k]
                d = np.stack([cx - bw / 2 + x, cy - bh / 2 + y, cx + bw / 2 + x, cy + bh / 2 + y, score[k], cls[k]], 1).astype(float)
                d[:, [0, 2]], d[:, [1, 3]] = d[:, [0, 2]].clip(0, w), d[:, [1, 3]].clip(0, h)
                d = d[nms(d[:, :4], d[:, 4], d[:, 5])]
                boxes.append(d)
                cuts.append(np.stack([(d[:, 0] - x < EDGE) & (x > 0), (d[:, 1] - y < EDGE) & (y > 0),
                                      (x + WINDOW - d[:, 2] < EDGE) & (x + WINDOW < w), (y + WINDOW - d[:, 3] < EDGE) & (y + WINDOW < h)], 1))
        d = stitch(np.concatenate(boxes), np.concatenate(cuts))
        return d[nms(d[:, :4], d[:, 4], d[:, 5])]

    def __call__(self, image: Image.Image, conf: float = 0.5, mode: str = "board", careful: bool = False) -> list[Detection]:
        image = image.convert("RGB")
        W, H = image.size
        w, h = target_size(W, H, mode)
        scaled = np.asarray(image.resize((w, h), Image.BILINEAR if w > W else Image.BOX), dtype=np.float32) / 255
        thresholds = self.thresholds.get("careful" if careful else "fast")
        base = min(conf, BASE)  # luôn quét ở ngưỡng thấp rồi mới lọc, để đổi ngưỡng không đổi cách ghép khung
        floor = min(2 * base * t for t in thresholds) if thresholds else base
        if careful:
            passes = []
            for fx, fy in FLIPS:
                d = self._scan(scaled[:: -1 if fy else 1, :: -1 if fx else 1], floor * 0.4)
                if fx:
                    d[:, [0, 2]] = w - d[:, [2, 0]]
                if fy:
                    d[:, [1, 3]] = h - d[:, [3, 1]]
                passes.append(d)
            d = fuse(passes)
            d = d[nms(d[:, :4], d[:, 4], d[:, 5])]
        else:
            d = self._scan(scaled, floor)
        d[:, 4] = calibrate(d[:, 4], d[:, 5], thresholds)
        d = d[d[:, 4] > conf]
        d = d[np.argsort(-d[:, 4], kind="stable")]
        return [Detection((b[0] * W / w, b[1] * H / h, b[2] * W / w, b[3] * H / h), float(b[4]), int(b[5])) for b in d]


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
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--careful", action="store_true", help="soi kỹ: chậm gấp bốn, chính xác hơn")
    ap.add_argument("--mode", choices=["board", "closeup"], default="board", help="ảnh cả bo hay cận cảnh")
    ap.add_argument("--out", type=Path, help="lưu ảnh có khung lỗi")
    a = ap.parse_args()
    im = Image.open(a.image)
    found = Detector(a.model)(im, a.conf, a.mode, a.careful)
    print(json.dumps([{"loi": NAMES_VI[d.cls], "class": d.name, "score": round(d.score, 3), "box": [round(v) for v in d.box]}
                      for d in found], ensure_ascii=False, indent=2))
    if a.out:
        draw(im, found).save(a.out)


if __name__ == "__main__":
    main()
