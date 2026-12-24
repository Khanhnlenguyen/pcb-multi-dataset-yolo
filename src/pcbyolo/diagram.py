"""Sơ đồ phương pháp cho README: sáu bước vẽ phối cảnh, mặt mỗi tấm là ảnh thật của bước đó.

    python -m pcbyolo.diagram --raw PCB_DATASET_YOLO --weights weights/final.pt
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .detector import WINDOW, Detector, target_size, window_starts
from .isometric import DARK, LIGHT, Font, Scene, Steps

FONTS = Path(__file__).parents[2] / "docs" / "fonts"
TEST, VALID = {"05", "12"}, {"09"}
BOARD = "bo-gai-dong"  # bo dùng cho ba bước sau
MISSED = "open_circuit109_y1620_x1080_jpg_0"  # chiều nhìn thứ ba bỏ sót vết đứt này


def crop_square(im: Image.Image, size: int) -> Image.Image:
    s = min(im.size)
    x, y = (im.width - s) // 2, (im.height - s) // 2
    return im.convert("RGB").crop((x, y, x + s, y + s)).resize((size, size), Image.LANCZOS)


def activations(weights: Path, im: Image.Image, layers=(2, 4, 6), low="#0f2050", mid="#3f6fe8", high="#ffd766") -> list[Image.Image]:
    """Bản đồ kích hoạt của vài tầng, trung bình theo kênh, từ nông đến sâu."""
    import torch
    from matplotlib.colors import LinearSegmentedColormap
    from ultralytics import YOLO

    net = YOLO(weights).model.float().eval()
    seen: dict[int, torch.Tensor] = {}
    hooks = [net.model[i].register_forward_hook(lambda _m, _x, y, i=i: seen.__setitem__(i, y)) for i in layers]
    x = torch.from_numpy(np.array(im.convert("RGB").resize((320, 320)))).permute(2, 0, 1)[None].float() / 255
    with torch.no_grad():
        net(x)
    for h in hooks:
        h.remove()
    cmap = LinearSegmentedColormap.from_list("act", [low, mid, high])
    out = []
    for i in layers:
        a = seen[i][0]
        a = (a - a.mean((1, 2), keepdim=True)).abs().mean(0).numpy()
        a = np.clip((a - np.quantile(a, 0.02)) / (np.quantile(a, 0.995) - np.quantile(a, 0.02) + 1e-9), 0, 1)
        out.append(Image.fromarray((cmap(a)[..., :3] * 255).astype(np.uint8)).resize((240, 240), Image.NEAREST))
    return out


def boxes_of(rows: list[dict]) -> list[tuple[float, float, float, float]]:
    return [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in rows]


def grow(b, d: float):
    """Nới khung ra một chút để nhìn rõ ở cỡ nhỏ."""
    return max(b[0] - d, 0), max(b[1] - d, 0), min(b[2] + d, 1), min(b[3] + d, 1)


def method(raw: Path, web: Path, weights: Path, out: Path) -> None:
    data = json.loads((web / "data" / "samples.json").read_text())
    audit = json.loads((web / "data" / "results.json").read_text())["audit"]["repair"]
    sample = lambda n, s=300: crop_square(Image.open(web / "samples" / f"{n}.jpg"), s)
    pct = lambda k: f"{audit[k]['wrong'] / audit[k]['images']:.0%}"

    sources = [sample(n, 170) for n in ("bo-thieu-lo", "can-canh-1", "nhi-phan-1", "ngoai-2")]
    rep = data["repair"][0]
    tilted = sample(rep["id"], 380)
    boards: dict[str, Image.Image] = {}
    for f in sorted((raw / "HRIPCB-3" / "train" / "images").glob("*")):
        key = re.match(r"\d+", f.name)[0]
        if key not in boards:
            boards[key] = crop_square(Image.open(f), 110)
    big = Image.open(web / "samples" / f"{BOARD}.jpg").convert("RGB")
    whole = crop_square(big, 400)
    side = target_size(*big.size, "board")[0]  # các ô đúng như lúc mô hình quét
    windows = [(x / side, y / side, (x + WINDOW) / side, (y + WINDOW) / side) for y in window_starts(side) for x in window_starts(side)]
    win = windows[len(windows) // 2]
    tile = big.crop(tuple(round(v * big.width) for v in win)).resize((280, 280), Image.LANCZOS)
    maps = activations(weights, tile)
    found = [d for d in Detector(web / "models" / "final.onnx")(big, 0.5, "board", careful=True)]

    regular, bold = Font(FONTS / "Archivo_400Regular.ttf"), Font(FONTS / "Archivo_700Bold.ttf")
    for suffix, theme in (("", LIGHT), ("-dark", DARK)):
        s = Scene(960, 700, theme, regular, bold, "Sáu bước của dự án",
                  "Gộp bốn bộ dữ liệu, xoay khung nhãn về đúng lỗi, chia tập theo bo mạch, cắt ảnh thành ô 320 pixel, huấn luyện YOLO11n, rồi gộp kết quả các ô và chỉ ra lỗi.")
        g = Steps(s)
        c = g.HALF
        g.connect(6, 1)

        o = g.origin(0)
        for im, (x, y), z in zip(sources, ((0, 0), (0.53, 0), (0, 0.53), (0.53, 0.53)), (30, 14, 20, 4)):
            s.plate(o, c, im, (x, y, x + 0.47, y + 0.47), z=z)
        g.label(0, "Gộp bốn bộ dữ liệu", ["Cả bo, cận cảnh, ảnh quét", "đen trắng và bo nền vàng"])

        o = g.origin(1)
        s.plate(o, c, tilted, edge="accent", width=2)
        s.drop(o, c, ((0, 1), (1, 1), (1, 0)), 0, 56)
        for b in boxes_of(rep["before"]):
            m = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            low, high = s.at(o, c, *m), s.at(o, c, *m, 56)
            s.add("path", d=f"M{high[0]:.1f} {high[1]:.1f}V{low[1]:.1f}", stroke=theme["bad"], stroke_width=1.1, stroke_dasharray="2 2.5")
            s.add("circle", cx=f"{low[0]:.1f}", cy=f"{low[1]:.1f}", r=2.4, fill=theme["bad"], stroke="#fff", stroke_width=0.8)
        for b in boxes_of(rep["after"]):
            s.frame(o, c, grow(b, 0.012), color="good", width=2)
        s.plate(o, c, None, z=56, thick=0, opacity=0.18)
        s.poly([s.at(o, c, *p, 56) for p in ((0, 0), (1, 0), (1, 1), (0, 1))], fill="none", stroke=theme["bad"], stroke_width=1.2, stroke_dasharray="5 4")
        for b in boxes_of(rep["before"]):
            s.frame(o, c, grow(b, 0.012), z=56, color="bad", width=2)
        g.label(1, "Sửa nhãn lệch", ["Khung đỏ là nhãn gốc, khung xanh đã", f"xoay về lỗi. Sai ở {pct('PKU_Dataset')} ảnh PKU"], focal=True)

        o = g.origin(2)
        keep = [k for k in boards if k not in TEST | VALID] + sorted(VALID)  # hai hàng sau: bảy bo học và một bo chọn mô hình
        for i, key in enumerate(keep):
            x, y = i % 4 * 0.255, i // 4 * 0.255
            s.plate(o, c, boards[key], (x, y, x + 0.235, y + 0.235), thick=5, edge="good" if key in VALID else "hair", width=1.8 if key in VALID else 1)
        for i, key in enumerate(sorted(TEST)):  # tách hẳn ra phía trước: hai bo kiểm tra
            s.plate(o, c, boards[key], (0.12 + i * 0.4, 0.66, 0.48 + i * 0.4, 1.02), thick=8, edge="ink", width=1.4)
        g.label(2, "Chia theo bo mạch", ["Bảy bo để học, bo viền xanh để chọn,", "hai bo phía trước chỉ để kiểm tra"])

        o = g.origin(3)
        s.plate(o, c, whole)
        for x1, y1, x2, y2 in windows:
            s.poly([s.at(o, c, *q) for q in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))], fill="none", stroke="#fff", stroke_width=0.9, stroke_dasharray="4 3", opacity=0.9)
        s.frame(o, c, win, color="good", width=1.6)
        s.drop(o, c, ((win[0], win[3]), (win[2], win[3]), (win[2], win[1])), 0, 60)
        s.plate(o, c, tile, win, z=60, thick=5, edge="good", width=1.6)
        g.label(3, "Cắt ô 320 px", ["Lỗi rất nhỏ so với cả bo, nên ảnh", "được quét bằng các ô chồng nhau"])

        o = g.origin(4)
        for k, (im, r) in enumerate(zip([tile, *maps], (0.0, 0.1, 0.2, 0.3))):
            box = (r, r, 1 - r, 1 - r)
            if k:
                q = r
                s.drop(o, c, ((q, 1 - q), (1 - q, 1 - q), (1 - q, q)), (k - 1) * 30, k * 30)
            s.plate(o, c, im, box, z=k * 30, thick=5)
        g.label(4, "Huấn luyện YOLO11n", ["2,6 triệu tham số. Ba lớp trên là", "phản ứng thật của ba tầng mạng"])

        o = g.origin(5)
        s.plate(o, c, whole)
        for d in sorted(found, key=lambda d: d.box[0] + d.box[1]):
            b = [v / big.width for v in d.box]
            s.column(o, c, grow(b, 0.012), 0, 16 + 44 * d.score, "bad")
        g.label(5, "Gộp ô, chỉ ra lỗi", ["Mỗi cột là một chỗ mô hình báo lỗi,", "càng cao thì càng chắc chắn"])
        (out / f"method{suffix}.svg").write_text(s.svg())


def inference(clean: Path, web: Path, out: Path) -> None:
    """Ba việc khi soi một bo: quét ô chồng nhau, nối lỗi bị cắt đôi, nhìn bốn chiều rồi bỏ phiếu."""
    det = Detector(web / "models" / "final.onnx")
    board = Image.open(web / "samples" / "ngoai-1.jpg").convert("RGB")
    pad, long = (max(board.size) - board.height) / 2 / max(board.size), max(board.size)
    w, h = target_size(*board.size, "board")
    windows = [(x / long, y / long + pad, (x + WINDOW) / long, (y + WINDOW) / long + pad) for y in window_starts(h) for x in window_starts(w)]

    # một vết đồng dư nằm vắt qua hai ô kề nhau
    left, tops = 1080, (0, 240)
    pair = [board.crop((left, y, left + WINDOW, y + WINDOW)) for y in tops]
    halves = [max(det(t, 0.5, "closeup"), key=lambda d: d.score).box for t in pair]
    joined = next(d for d in det(board, 0.5, "board") if d.name == "spurious_copper").box
    strip = board.crop((left, 0, left + WINDOW, tops[1] + WINDOW))

    # một vết đứt mà một chiều nhìn bỏ sót
    tile = Image.open(clean / "tiles" / "test" / "images" / f"{MISSED}.jpg").convert("RGB")
    views = [tile, ImageOps.mirror(tile), ImageOps.flip(tile), ImageOps.flip(ImageOps.mirror(tile))]
    seen = [det(v, 0.5, "closeup") for v in views]
    final = det(tile, 0.5, "closeup", careful=True)
    hit = sum(bool(v) for v in seen)
    b, room = final[0].box, 50  # chỉ vẽ phần quanh lỗi cho dễ nhìn
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    crop = tile.crop((round(cx - room), round(cy - room), round(cx + room), round(cy + room)))
    views = [crop, ImageOps.mirror(crop), ImageOps.flip(crop), ImageOps.flip(ImageOps.mirror(crop))]
    near = [(b[k + 2] - b[k]) / 2 / (2 * room) * 0.47 + 0.012 for k in (0, 1)]

    regular, bold = Font(FONTS / "Archivo_400Regular.ttf"), Font(FONTS / "Archivo_700Bold.ttf")
    for suffix, theme in (("", LIGHT), ("-dark", DARK)):
        s = Scene(960, 344, theme, regular, bold, "Cách mô hình soi một bo mạch",
                  "Ảnh được quét bằng các ô chồng nhau, lỗi bị hai ô cắt đôi được nối lại, và ở chế độ soi kỹ mỗi ô được nhìn từ bốn chiều rồi bỏ phiếu.")
        g = Steps(s)
        g.TOP = 100
        c = g.HALF
        g.connect(3, 2)

        o = g.origin(0)
        s.plate(o, c, board.resize((420, round(420 * board.height / board.width)), Image.LANCZOS), (0, pad, 1, 1 - pad))
        for x1, y1, x2, y2 in windows:
            s.poly([s.at(o, c, *q) for q in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))], fill="none", stroke="#fff", stroke_width=0.8, stroke_dasharray="4 3")
        for k, z in ((0, 34), (len(windows) // 2, 50), (len(windows) - 1, 34)):
            b = windows[k]
            y0 = pad * long
            cut = board.crop((round(b[0] * long), round(b[1] * long - y0), round(b[2] * long), round(b[3] * long - y0)))
            s.frame(o, c, b, color="good", width=1.4)
            s.drop(o, c, ((b[0], b[3]), (b[2], b[3]), (b[2], b[1])), 0, z)
            s.plate(o, c, cut.resize((150, 150), Image.LANCZOS), b, z=z, thick=5, edge="good", width=1.4)
        g.label(0, "Quét ô chồng nhau", [f"Bo này được quét bằng {len(windows)} ô,", "ô kề nhau chồng lên 80 px"])

        o = g.origin(1)
        tall = tops[1] + WINDOW
        half = WINDOW / tall / 2
        s.plate(o, c, strip.resize((220, 385), Image.LANCZOS), (0.5 - half, 0, 0.5 + half, 1))
        place = lambda b, y=0, e=0.5 - half, t=tall: (e + b[0] / t, (b[1] + y) / t, e + b[2] / t, (b[3] + y) / t)
        s.frame(o, c, grow(place((joined[0] - left, joined[1], joined[2] - left, joined[3])), 0.012), color="good", width=2.2)
        for y, im, b, z in zip(tops, pair, halves, (84, 42)):
            box = place((0, 0, WINDOW, WINDOW), y)
            s.drop(o, c, ((box[0], box[3]), (box[2], box[3]), (box[2], box[1])), 0, z)
            s.plate(o, c, im.resize((220, 220), Image.LANCZOS), box, z=z, thick=5)
            s.frame(o, c, grow(place(b, y), 0.008), z=z, color="bad", width=1.8)
        g.label(1, "Nối lỗi bị cắt đôi", ["Mỗi ô chỉ thấy một nửa (khung đỏ),", "ghép lại thành một lỗi (khung xanh)"])

        o = g.origin(2)
        for im, found, (x, y) in zip(views, seen, ((0, 0), (0.53, 0), (0, 0.53), (0.53, 0.53))):
            box = (x, y, x + 0.47, y + 0.47)
            s.plate(o, c, im.resize((220, 220), Image.BICUBIC), box, z=0, thick=7)
            if found:
                s.frame(o, c, (x + 0.235 - near[0], y + 0.235 - near[1], x + 0.235 + near[0], y + 0.235 + near[1]), color="good", width=2.2)
        words = ["không", "một", "hai", "ba", "bốn"]
        g.label(2, "Bốn chiều nhìn, bỏ phiếu", [f"Lật ảnh: {words[4 - hit]} chiều bỏ sót, {words[hit]} chiều", f"thấy, nên lỗi được giữ ({final[0].score:.0%})"], focal=True)
        (out / f"inference{suffix}.svg").write_text(s.svg())


def main() -> None:
    ap = argparse.ArgumentParser(description="Vẽ sơ đồ phương pháp")
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--clean", type=Path, default=Path("data/clean"))
    ap.add_argument("--web", type=Path, default=Path("web"))
    ap.add_argument("--weights", type=Path, default=Path("weights/final.pt"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    method(a.raw, a.web, a.weights, a.out)
    inference(a.clean, a.web, a.out)


if __name__ == "__main__":
    main()
