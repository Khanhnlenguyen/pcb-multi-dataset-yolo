"""Các hình minh họa của README: bảng lỗi, so với bo chuẩn, bản đồ dữ liệu, điểm từng lớp, quá trình học.

    python -m pcbyolo.showcase --clean data/clean
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from matplotlib import patheffects
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw, ImageFont

from .classes import NAMES, NAMES_VI
from .detector import Detector
from .figures import BLUE, DOMAIN_VI, GRID, INK, MODEL_VI, SEQ, SOFT, frame, vn
from .report import DOMAINS, MODELS
from .yolo_io import read_labels

ROOT = Path(__file__).parents[2]
FONT = str(ROOT / "docs" / "fonts" / "Archivo_{}.ttf")
WHAT = ("Lỗ ở chân hàn\nthiếu hoặc hỏng", "Cạnh đường mạch\nbị khuyết", "Đường mạch\nbị ngắt", "Hai đường mạch\ndính nhau",
        "Đồng nhô ra\nthành gai", "Mảnh đồng thừa\ntrên nền")


# ---------- bảng lỗi ----------
def pick_crop(folder: Path, cls: int, skip: int, zoom: float, seed: int = 4) -> tuple[Image.Image, dict]:
    """Ảnh cắt quanh một lỗi cỡ trung bình, không sát mép ảnh."""
    rows = []
    for f in sorted((folder / "labels").glob("*.txt")):
        for r in read_labels(f):
            c, x, y, w, h = int(r[0]), *map(float, r[1:5])
            room = max(w, h) * zoom * 0.62
            if c == cls and room < x < 1 - room and room < y < 1 - room and max(w, h) < 3 * min(w, h):
                rows.append((max(w, h), f.stem, x, y, w, h))
    rows.sort()
    rows = rows[len(rows) // 3:len(rows) * 3 // 4]
    random.Random(seed).shuffle(rows)
    _, stem, x, y, w, h = rows[skip]
    im = Image.open(next((folder / "images").glob(stem + ".*"))).convert("RGB")
    bw, bh = w * im.width, h * im.height
    half = max(bw, bh) * zoom / 2
    cx, cy = x * im.width, y * im.height
    cut = im.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half))).resize((260, 260), Image.BICUBIC)
    a, b = bw / half / 4, bh / half / 4
    return cut, {"x1": 0.5 - a, "x2": 0.5 + a, "y1": 0.5 - b, "y2": 0.5 + b}


def defect_figure(clean: Path, out: Path, skips: dict[tuple[int, int], int]) -> None:
    fig, axes = plt.subplots(4, 6, figsize=(12.4, 8.5), gridspec_kw={"wspace": 0.05, "hspace": 0.05})
    for r, (d, zoom) in enumerate(zip(DOMAINS, (4.6, 3.6, 4.2, 4.6))):
        for c in range(6):
            ax = axes[r, c]
            im, b = pick_crop(clean / d / "test", c, skips.get((r, c), 0), zoom)
            ax.imshow(im)
            frame(ax, b, *im.size, BLUE, pad=7, lw=1.8)
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_visible(False)
        axes[r, 0].set_ylabel(DOMAIN_VI[d].split("\n")[0], fontsize=12.5, weight="bold", color=INK, labelpad=10)
    for ax, name, what in zip(axes[0], NAMES_VI, WHAT):
        ax.text(0, 1.38, name, transform=ax.transAxes, fontsize=13.5, weight="bold", va="bottom")
        ax.text(0, 1.34, what, transform=ax.transAxes, fontsize=10.5, color=SOFT, va="top", linespacing=1.3)
    fig.savefig(out / "defects.jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


# ---------- so với bo chuẩn ----------
def project(m, x, y):
    w = m[6] * x + m[7] * y + m[8]
    return (m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w


def golden_figure(web: Path, out: Path, pair: int = 0) -> None:
    s = json.loads((web / "data" / "samples.json").read_text())["golden"][pair]
    ref, img = (Image.open(web / "samples" / f"{s[k]}.jpg").convert("RGB") for k in ("ref", "img"))
    with tempfile.TemporaryDirectory() as tmp:
        for name, im in (("a", ref), ("b", img)):
            Path(tmp, name).write_bytes(im.convert("RGBA").tobytes())
        call = ["node", str(ROOT / "tools" / "golden_sample.mjs"), f"{tmp}/a", *map(str, ref.size), f"{tmp}/b", *map(str, img.size)]
        found = json.loads(subprocess.run(call, capture_output=True, text=True, check=True).stdout)
    m = np.array(found["m"], float).ravel()
    m = np.append(m, 1.0)[:9] / (m[8] if len(m) > 8 else 1)
    w, h = img.size
    moved = ref.transform((w, h), Image.PERSPECTIVE, tuple(m[:8]), Image.BICUBIC, fillcolor=(255, 255, 255))  # m đưa điểm trên ảnh cần soi về bo chuẩn

    touch = lambda b, t: min(b["x2"], t["x2"]) > max(b["x1"], t["x1"]) and min(b["y2"], t["y2"]) > max(b["y1"], t["y1"])
    spots = sorted(found["spots"], key=lambda b: b["x1"])
    hits = sum(any(touch(b, t) for b in spots) for t in s["truth"])
    fig = plt.figure(figsize=(14, 5.75))
    rows = fig.add_gridspec(2, 1, height_ratios=[3.4, 1.35], hspace=0.13)
    top = rows[0].subgridspec(1, 4, wspace=0.05)
    steps = (("1. Bo chuẩn", "Một tấm biết chắc là tốt", ref), ("2. Bo cần soi", "Cùng mẫu, đặt lệch và có lỗi", img),
             ("3. Tự khớp", "Bo chuẩn được xoay về cùng tư thế", moved), ("4. Chỗ khác nhau", f"Chỉ ra {len(spots)} chỗ, trúng {hits} trên {len(s['truth'])} lỗi", img))
    for i, (title, note, im) in enumerate(steps):
        ax = fig.add_subplot(top[i])
        ax.imshow(im)
        ax.axis("off")
        ax.set_title(title, fontsize=13.5, weight="bold", loc="left", pad=22)
        ax.text(0, 1.022, note, transform=ax.transAxes, fontsize=10.8, color=SOFT)
    for i, b in enumerate(spots):
        frame(ax, b, w, h, BLUE, pad=9, lw=2)
        ax.text(b["x2"] * w + 14, b["y1"] * h - 6, str(i + 1), color="white", weight="bold", fontsize=11, va="center",
                path_effects=[patheffects.withStroke(linewidth=3.5, foreground=BLUE)])
    low = rows[1].subgridspec(1, len(spots), wspace=0.14)
    for i, b in enumerate(spots):
        cx, cy = (b["x1"] + b["x2"]) / 2 * w, (b["y1"] + b["y2"]) / 2 * h
        half = max((b["x2"] - b["x1"]) * w, (b["y2"] - b["y1"]) * h, 14) * 1.35
        pair = Image.new("RGB", (408, 200), "white")
        for k, im in enumerate((moved, img)):
            pair.paste(im.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half))).resize((200, 200), Image.BICUBIC), (k * 208, 0))
        ax = fig.add_subplot(low[i])
        ax.imshow(pair)
        ax.axis("off")
        ax.set_title(f"{i + 1}. Bo chuẩn và bo cần soi" if i == 0 else f"{i + 1}.", fontsize=11, weight="bold", loc="left", pad=5)
    print("bo chuẩn:", s["title"], "chỗ khác", len(spots), "trúng", hits, "/", len(s["truth"]))
    fig.savefig(out / "golden.jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


# ---------- bản đồ dữ liệu ----------
def map_figure(web: Path, out: Path) -> None:
    data = json.loads((web / "data" / "map.json").read_text())
    atlas, t, cols = Image.open(web / "data" / "map.jpg").convert("RGB"), data["thumb"], data["columns"]
    W, H, side = 1700, 840, 54
    board = Image.new("RGB", (W, H), "#142e78")
    pts = np.array(data["points"])
    xy = pts[:, :2]
    lo, hi = xy.min(0), xy.max(0)
    xy = (xy - lo) / (hi - lo)
    xy = np.c_[70 + xy[:, 0] * (W - 140), 130 + xy[:, 1] * (H - 190)]
    pen = ImageDraw.Draw(board)
    for i in np.argsort(xy[:, 1]):
        x, y = xy[i]
        cut = atlas.crop((i % cols * t, i // cols * t, i % cols * t + t, i // cols * t + t)).resize((side, side), Image.LANCZOS)
        board.paste(cut, (round(x - side / 2), round(y - side / 2)))
        pen.rectangle((x - side / 2, y - side / 2, x + side / 2, y + side / 2), outline="#0b1b4a")
    font = ImageFont.truetype(FONT.format("700Bold"), 34)
    for k, name in enumerate(("Ảnh cả bo", "Ảnh cận cảnh", "Ảnh quét đen trắng", "Bo nền vàng")):
        p = xy[pts[:, 2] == k]
        w = pen.textlength(name, font)
        x = float(np.clip(p[:, 0].mean(), w / 2 + 40, W - w / 2 - 40))
        pen.text((x, p[:, 1].min() - side / 2 - 18), name, "#ffffff", font, anchor="mb")
    board.save(out / "datamap.jpg", quality=84)


# ---------- điểm theo lớp ----------
def class_figure(res: dict, out: Path) -> None:
    cols = [(DOMAIN_VI[d].replace("\n(bộ ngoài)", ""), res["careful"][d]) for d in DOMAINS]
    order = sorted(range(6), key=lambda c: -np.mean([v["classes"][NAMES[c]]["ap50"] for _, v in cols]))
    grid = np.array([[v["classes"][NAMES[c]]["ap50"] for _, v in cols] for c in order])
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.imshow(grid, cmap=SEQ, vmin=0.3, vmax=1, aspect="auto")
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j, i, vn(v), ha="center", va="center", weight="bold", fontsize=13.5, color="white" if v > 0.72 else INK)
    ax.set_xticks(range(4), [n for n, _ in cols], color=INK, fontsize=11.5)
    ax.set_yticks(range(6), [NAMES_VI[c] for c in order], fontsize=11.5)
    ax.set_xticks([x - 0.5 for x in range(1, 4)], minor=True)
    ax.set_yticks([x - 0.5 for x in range(1, 6)], minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="both", length=0)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(out / "classes.png")
    plt.close(fig)


# ---------- quá trình học ----------
def training_figure(res: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 6, figsize=(14, 2.9), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, m in zip(axes, MODELS):
        y = res["training"][m]
        x = range(1, len(y) + 1)
        ax.plot(x, y, color=BLUE, lw=2.2)
        ax.plot(len(y), y[-1], "o", color=BLUE, ms=6, mec="white", mew=1.2)
        ax.annotate(vn(y[-1]), (len(y), y[-1]), xytext=(0, 9), textcoords="offset points", ha="right", weight="bold", color=INK, fontsize=12)
        ax.set(xlim=(0.6, 10.4), ylim=(0, 1.02), xticks=[1, len(y)])
        ax.set_title(MODEL_VI[m].replace("\n", " ") if "\n" not in MODEL_VI[m] else MODEL_VI[m], loc="left", fontsize=11.5, weight="bold")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("Epoch", fontsize=10)
    axes[0].set_yticks([0, 0.5, 1], ["0", "0,5", "1"], color=SOFT)
    fig.savefig(out / "training.png")
    plt.close(fig)


# ---------- cả bo ----------
def board_figure(web: Path, out: Path) -> None:
    """Một bo cỡ lớn với kết quả soi kỹ, và từng lỗi được phóng to bên cạnh."""
    s = next(v for v in json.loads((web / "data" / "samples.json").read_text())["lab"] if v["id"] == "ngoai-1")
    im = Image.open(web / "samples" / "ngoai-1.jpg").convert("RGB")
    w, h = im.size
    found = sorted(Detector(web / "models" / "final.onnx")(im, 0.5, "board", careful=True), key=lambda d: (d.box[1] > h / 2, d.box[0]))[:8]
    fig = plt.figure(figsize=(14.6, 5.3))
    left, right = fig.add_gridspec(1, 2, width_ratios=[1.32, 1.1], wspace=0.03)
    big = fig.add_subplot(left)
    big.imshow(im)
    big.axis("off")
    cells = right.subgridspec(2, 4, wspace=0.07, hspace=0.02)
    for i, d in enumerate(found):
        b = {"x1": d.box[0] / w, "y1": d.box[1] / h, "x2": d.box[2] / w, "y2": d.box[3] / h}
        frame(big, b, w, h, BLUE, pad=5, lw=2)
        big.text(d.box[2] + 12, d.box[1] - 6, str(i + 1), color="white", weight="bold", fontsize=13, va="center",
                 path_effects=[patheffects.withStroke(linewidth=4, foreground=BLUE)])
        ax = fig.add_subplot(cells[i // 4, i % 4])
        half = max(d.box[2] - d.box[0], d.box[3] - d.box[1]) * 0.95
        cx, cy = (float(np.clip((d.box[k] + d.box[k + 2]) / 2, half, size - half)) for k, size in ((0, w), (1, h)))
        ax.imshow(im.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half))).resize((260, 260), Image.BICUBIC))
        ax.axis("off")
        ax.set_title(f"{i + 1}. {NAMES_VI[d.cls]}\nChắc {d.score:.0%}", loc="left", fontsize=10.2, weight="bold", linespacing=1.35)
    print("cả bo:", len(found), "phát hiện,", len(s["truth"]), "lỗi thật")
    fig.savefig(out / "board.jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


# Vài ô trong bảng lỗi mặc định rơi vào ảnh khó nhìn, nên chọn ảnh kế tiếp. Khóa là (hàng, cột).
SKIPS: dict[tuple[int, int], int] = {}


def main() -> None:
    ap = argparse.ArgumentParser(description="Vẽ hình minh họa cho README")
    ap.add_argument("--clean", type=Path, default=Path("data/clean"))
    ap.add_argument("--web", type=Path, default=Path("web"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = json.loads((a.web / "data" / "results.json").read_text())
    defect_figure(a.clean, a.out, SKIPS)
    golden_figure(a.web, a.out)
    map_figure(a.web, a.out)
    class_figure(res, a.out)
    training_figure(res, a.out)
    board_figure(a.web, a.out)


if __name__ == "__main__":
    main()
