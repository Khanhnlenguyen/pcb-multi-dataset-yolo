"""Vẽ các hình trong docs/figures từ web/data/results.json và ảnh mẫu của web."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as Curve
from PIL import Image

from .classes import NAMES, NAMES_VI
from .detector import Detector
from .evaluate import iou_matrix
from .report import DOMAINS, MODELS

BLUE, RED, INK, SOFT, GRID = "#1f54e0", "#d92b26", "#131d3d", "#535d7e", "#dfe4f0"
SEQ = LinearSegmentedColormap.from_list("mask", ["#e9eefa", "#142e78"])
MODEL_VI = {"boards": "Ảnh cả bo", "tiles": "Ảnh cận cảnh", "deeppcb": "Ảnh đen trắng", "merged": "Cả ba loại ảnh",
            "adapted": "Cả ba loại,\nthêm bo nền vàng"}
DOMAIN_VI = {"boards": "Ảnh cả bo", "tiles": "Ảnh cận cảnh", "deeppcb": "Ảnh đen trắng", "external": "Bo nền vàng\n(bộ ngoài)"}
for ttf in (Path(__file__).parents[2] / "docs" / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(ttf))
plt.rcParams.update({"font.family": ["Archivo", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": GRID, "figure.dpi": 100, "savefig.dpi": 170,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def vn(v: float, d: int = 2) -> str:
    return f"{v:.{d}f}".replace(".", ",")


def frame(ax, b, w, h, color, pad=4, style="-", lw=2.0):
    xy, ww, hh = (b["x1"] * w - pad, b["y1"] * h - pad), (b["x2"] - b["x1"]) * w + 2 * pad, (b["y2"] - b["y1"]) * h + 2 * pad
    ax.add_patch(Rectangle(xy, ww, hh, fill=False, ec="white", lw=lw * 2.1))
    ax.add_patch(Rectangle(xy, ww, hh, fill=False, ec=color, lw=lw, ls=style))


def repair_figure(web: Path, out: Path) -> None:
    rows = json.loads((web / "data" / "samples.json").read_text())["repair"][:3]
    fig, axes = plt.subplots(3, 6, figsize=(10.4, 8.7), gridspec_kw={"width_ratios": [2.05, 1, 1, 1, 1, 1], "wspace": 0.05, "hspace": 0.05})
    for r, s in zip(axes, rows):
        im = Image.open(web / "samples" / f"{s['id']}.jpg")
        w, h = im.size
        r[0].imshow(im)
        for a, b in zip(s["before"], s["after"]):
            frame(r[0], a, w, h, RED, lw=1.5)
            frame(r[0], b, w, h, BLUE, lw=1.5)
        for ax, a, b in zip(r[1:6], s["before"], s["after"]):
            tiles = [im.crop((int(cx - 30), int(cy - 30), int(cx + 30), int(cy + 30))).resize((240, 240), Image.BICUBIC)
                     for cx, cy in (((v["x1"] + v["x2"]) / 2 * w, (v["y1"] + v["y2"]) / 2 * h) for v in (a, b))]
            pair = Image.new("RGB", (240, 492), "white")
            pair.paste(tiles[0], (0, 0))
            pair.paste(tiles[1], (0, 252))
            ax.imshow(pair)
            for y, c in ((60, RED), (312, BLUE)):
                ax.add_patch(Rectangle((60, y), 120, 120, fill=False, ec="white", lw=3.4))
                ax.add_patch(Rectangle((60, y), 120, 120, fill=False, ec=c, lw=1.7))
        for ax in r:
            ax.axis("off")
    axes[0, 0].set_title("Bo mạch bị xoay", loc="left", weight="bold")
    axes[0, 1].set_title("Hàng trên: nhãn gốc", loc="left", color=RED, weight="bold")
    axes[0, 3].set_title("Hàng dưới: nhãn đã sửa", loc="left", color=BLUE, weight="bold")
    fig.savefig(out / "label_repair.jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


def ceiling_figure(res: dict, out: Path) -> None:
    y, top = res["midterm"]["recall_by_epoch"], res["midterm"]["ceiling"]
    fig, ax = plt.subplots(figsize=(8.4, 4))
    ax.grid(axis="y", color=GRID)
    ax.axhline(top * 100, color=RED, lw=2)
    ax.plot(range(1, len(y) + 1), [v * 100 for v in y], color="#1c3f9f", lw=2.2)
    ax.plot(len(y), y[-1] * 100, "o", color="#1c3f9f", ms=7)
    ax.text(56.4, top * 100, f"Trần {vn(top * 100, 1)}%\ndo nhãn lệch", va="center", weight="bold", color=INK)
    ax.text(56.4, y[-1] * 100, f"YOLO26m\n{vn(y[-1] * 100, 1)}%", va="center", weight="bold", color=INK)
    ax.set(xlim=(0, 56), ylim=(55, 81), xlabel="Epoch", ylabel="Recall trên tập validation cũ (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(out / "recall_ceiling.png")
    plt.close(fig)


def ablation_figure(res: dict, out: Path) -> None:
    a, b = res["ablation"]["original"], res["ablation"]["repaired"]
    rows = [("Trung bình", a["ap50"], b["ap50"])] + [(v, a["classes"][k]["ap50"], b["classes"][k]["ap50"]) for k, v in zip(NAMES, NAMES_VI)]
    fig, ax = plt.subplots(figsize=(8.4, 3.9))
    ax.grid(axis="x", color=GRID)
    for i, (_, p, q) in enumerate(rows):
        ax.plot([p, q], [i, i], color="#9aa6c6", lw=3, zorder=2)
        ax.plot(p, i, "o", color=RED, ms=9, mec="white", mew=1.5, zorder=3, label="Học nhãn gốc" if i == 0 else None)
        ax.plot(q, i, "o", color=BLUE, ms=9, mec="white", mew=1.5, zorder=3, label="Học nhãn đã sửa" if i == 0 else None)
        ax.text(min(p, q) - 0.018, i, vn(min(p, q)), ha="right", va="center", fontsize=10)
        ax.text(max(p, q) + 0.018, i, vn(max(p, q)), ha="left", va="center", fontsize=10)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.get_yticklabels()[0].set_weight("bold")
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.04), xlabel="mAP@50 trên hai bo để dành")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0,25", "0,5", "0,75", "1"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False)
    fig.savefig(out / "ablation.png")
    plt.close(fig)


def cross_figure(res: dict, out: Path) -> None:
    M = [[res["cross"][m][d]["ap50"] for d in DOMAINS] for m in MODELS]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(M):
        for j, v in enumerate(row):
            ax.text(j, i, vn(v), ha="center", va="center", weight="bold", fontsize=14, color="white" if v > 0.45 else INK)
    ax.set_xticks(range(4), [DOMAIN_VI[d] for d in DOMAINS], color=INK)
    ax.set_yticks(range(len(MODELS)), [MODEL_VI[m] for m in MODELS])
    ax.set_xticks([x - 0.5 for x in range(1, 4)], minor=True)
    ax.set_yticks([x - 0.5 for x in range(1, len(MODELS))], minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="both", length=0)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Kiểm tra trên", labelpad=10)
    ax.set_ylabel("Học từ", labelpad=10)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(out / "cross_matrix.png")
    plt.close(fig)


def prediction_figure(web: Path, out: Path) -> None:
    det = Detector(web / "models" / "adapted.onnx")
    lab = {s["id"]: s for s in json.loads((web / "data" / "samples.json").read_text())["lab"]}
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.3), gridspec_kw={"wspace": 0.04})
    for ax, key in zip(axes, ("bo-thieu-lo", "can-canh-1", "nhi-phan-1", "ngoai-2")):
        s, im = lab[key], Image.open(web / "samples" / f"{key}.jpg")
        w, h = im.size
        found = det(im, 0.25, s["mode"])
        ax.imshow(im)
        for t in s["truth"]:
            frame(ax, t, w, h, "black", pad=w * 0.012, style=(0, (3, 2)), lw=1.3)
        for d in found:
            frame(ax, {"x1": d.box[0] / w, "y1": d.box[1] / h, "x2": d.box[2] / w, "y2": d.box[3] / h}, w, h, BLUE, pad=w * 0.002, lw=1.6)
        ax.set_title(s["title"], fontsize=12, weight="bold", loc="left")
        ax.axis("off")
    fig.text(0.126, 0.06, "Khung xanh: mô hình phát hiện ở ngưỡng 25%.  Khung đen nét đứt: nhãn thật.", color=SOFT)
    fig.savefig(out / "predictions.jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


def adaptation_figure(web: Path, out: Path) -> None:
    """Cùng một bo nền vàng, trước và sau khi mô hình được học thêm loại bo đó."""
    s = next(v for v in json.loads((web / "data" / "samples.json").read_text())["lab"] if v["id"] == "ngoai-1")
    im = Image.open(web / "samples" / "ngoai-1.jpg")
    w, h = im.size
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"wspace": 0.04})
    for ax, model, title in zip(axes, ("merged", "adapted"), ("Chưa từng thấy loại bo này", "Sau khi học thêm loại bo này")):
        ax.imshow(im)
        for t in s["truth"]:
            frame(ax, t, w, h, "black", pad=w * 0.012, style=(0, (3, 2)), lw=1.4)
        for d in Detector(web / "models" / f"{model}.onnx")(im, 0.25, "board"):
            b = {"x1": d.box[0] / w, "y1": d.box[1] / h, "x2": d.box[2] / w, "y2": d.box[3] / h}
            same = [[t["x1"] * w, t["y1"] * h, t["x2"] * w, t["y2"] * h] for t in s["truth"] if t["cls"] == d.cls]
            ok = bool(same) and iou_matrix(np.array([d.box]), np.array(same)).max() >= 0.5
            frame(ax, b, w, h, BLUE if ok else RED, pad=w * 0.002, lw=1.7)
        ax.set_title(title, fontsize=13, weight="bold", loc="left")
        ax.axis("off")
    fig.text(0.126, 0.05, "Xanh: báo đúng.  Đỏ: báo sai loại, hoặc khung khớp chưa đủ (IoU dưới 0,5).  Đen nét đứt: lỗi thật.", color=SOFT)
    fig.savefig(out / "adaptation.jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


THEMES = {  # GitHub hiện bản sáng hoặc tối theo giao diện của người xem
    "": {"ink": INK, "soft": SOFT, "good": "#3d63cf", "bad": RED, "flow": 0.34},
    "-dark": {"ink": "#eef2ff", "soft": "#a9b4d6", "good": "#7f9ff5", "bad": "#ff6b61", "flow": 0.42},
}


def lineage_figure(res: dict, out: Path) -> None:
    """Dòng ảnh từ hai nguồn gốc qua bốn bộ dữ liệu tới bộ gộp; phần đỏ là ảnh có nhãn lệch."""
    rep = res["audit"]["repair"]
    sets = [("HRIPCB-3", 1386, rep["HRIPCB-3"]["wrong"], ""),
            ("PKU_Dataset", 3326, rep["PKU_Dataset"]["wrong"], ""),
            ("PCB-Defect-Detection-2", 4877, 0, "cắt cận cảnh từ ảnh gốc"),
            ("DeepPCB-5", 6105, 0, "ảnh quét đen trắng")]
    total, wrong = sum(s[1] for s in sets), sum(s[2] for s in sets)
    gap, unit = 1150, 1.0
    x = {"src": 0.0, "set": 4.3, "all": 7.6}
    w = 0.13
    for suffix, t in THEMES.items():
        fig, ax = plt.subplots(figsize=(11, 5.6))

        def band(xa, ya, xb, yb, h, color, ax=ax, t=t):
            m = (xa + xb) / 2
            c = Curve([(xa, ya), (m, ya), (m, yb), (xb, yb), (xb, yb - h), (m, yb - h), (m, ya - h), (xa, ya - h), (xa, ya)],
                      [Curve.MOVETO, Curve.CURVE4, Curve.CURVE4, Curve.CURVE4, Curve.LINETO, Curve.CURVE4, Curve.CURVE4, Curve.CURVE4, Curve.CLOSEPOLY])
            ax.add_patch(PathPatch(c, fc=color, ec="none", alpha=t["flow"]))

        tops, y = [], 0.0
        for _, n, _, _ in sets:
            tops.append(y)
            y -= n * unit + gap
        bottom = y + gap
        pku_h, deep_h = sum(s[1] for s in sets[:3]), sets[3][1]
        src = [(tops[0] + (tops[2] - sets[2][1] - tops[0]) / 2 + pku_h / 2, pku_h), (tops[3], deep_h)]
        all_top = bottom / 2 + total / 2
        ys, good_y, bad_y = src[0][0], all_top, all_top - (total - wrong)
        for i, (name, n, bad, note) in enumerate(sets):
            y0 = src[1][0] if i == 3 else ys
            band(x["src"] + w, y0, x["set"], tops[i], n, t["soft"])
            ys -= n if i < 3 else 0
            ax.add_patch(Rectangle((x["set"], tops[i] - (n - bad)), w, n - bad, fc=t["good"], ec="none"))
            ax.add_patch(Rectangle((x["set"], tops[i] - n), w, bad, fc=t["bad"], ec="none"))
            band(x["set"] + w, tops[i], x["all"], good_y, n - bad, t["good"])
            band(x["set"] + w, tops[i] - (n - bad), x["all"], bad_y, bad, t["bad"])
            good_y -= n - bad
            bad_y -= bad
            mid = tops[i] - n / 2
            ax.text(x["set"] - 0.14, mid + 60, name, weight="bold", ha="right", va="bottom", color=t["ink"], fontsize=12)
            count = f"{n:,}".replace(",", ".") + " ảnh" + (f", {bad / n:.0%} lệch nhãn" if bad else "")
            ax.text(x["set"] - 0.14, mid - 60, f"{count}\n{note}" if note else count, ha="right", va="top", color=t["soft"], fontsize=10.5, linespacing=1.3)
        for (top, h), (a, b) in zip(src, (("693 tấm ảnh", "10 bo mạch của\nĐại học Bắc Kinh"), ("1.500 tấm ảnh", "DeepPCB"))):
            ax.add_patch(Rectangle((x["src"], top - h), w, h, fc=t["ink"], ec="none"))
            ax.text(x["src"] - 0.12, top - h / 2 + 60, a, ha="right", va="bottom", weight="bold", color=t["ink"], fontsize=12)
            ax.text(x["src"] - 0.12, top - h / 2 - 60, b, ha="right", va="top", color=t["soft"], fontsize=10.5, linespacing=1.3)
        ax.add_patch(Rectangle((x["all"], all_top - (total - wrong)), w, total - wrong, fc=t["good"], ec="none"))
        ax.add_patch(Rectangle((x["all"], all_top - total), w, wrong, fc=t["bad"], ec="none"))
        ax.text(x["all"] + 0.27, all_top - (total - wrong) / 2, f"Bộ gộp cũ\n{total:,} ảnh".replace(",", "."), va="center", weight="bold",
                color=t["ink"], fontsize=12, linespacing=1.35)
        ax.text(x["all"] + 0.27, all_top - total + wrong / 2, f"{wrong:,} ảnh\nlệch nhãn".replace(",", "."), va="center", weight="bold",
                color=t["bad"], fontsize=12, linespacing=1.35)
        ax.set(xlim=(-1.75, 9.1), ylim=(bottom - 150, 150))
        ax.axis("off")
        fig.savefig(out / f"lineage{suffix}.svg", transparent=True, facecolor="none")
        plt.close(fig)


def pipeline_figure(web: Path, out: Path) -> None:
    """Sáu bước của quy trình, mỗi bước kèm hình lấy từ dữ liệu thật."""
    data = json.loads((web / "data" / "samples.json").read_text())
    res = json.loads((web / "data" / "results.json").read_text())
    sample = lambda n: Image.open(web / "samples" / f"{n}.jpg").convert("RGB")

    def square(im: Image.Image) -> Image.Image:
        s = min(im.size)
        return im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2)).resize((360, 360), Image.LANCZOS)

    quad = Image.new("RGB", (360, 360), "white")
    for i, n in enumerate(("bo-thieu-lo", "can-canh-1", "nhi-phan-1", "ngoai-2")):
        quad.paste(square(sample(n)).resize((177, 177), Image.LANCZOS), ((i % 2) * 183, (i // 2) * 183))
    rep = data["repair"][0]
    tilted = sample(rep["id"])
    steps = [("Truy nguồn", "Bốn bộ dữ liệu,\nhai nguồn ảnh"), ("Sửa nhãn", "Khớp ảnh bằng SIFT,\nxoay khung theo"),
             ("Chia theo bo", "Bo 05 và 12 chỉ\ndùng để kiểm tra"), ("Huấn luyện", "Năm mô hình\nYOLO11n"),
             ("Đánh giá chéo", "Năm mô hình trên\nbốn loại ảnh"), ("Web demo", "ONNX chạy trong\ntrình duyệt")]
    for suffix, t in THEMES.items():
        fig, axes = plt.subplots(1, 6, figsize=(13, 3.3), gridspec_kw={"wspace": 0.16})
        axes[0].imshow(quad)
        axes[1].imshow(tilted)
        for a, b in zip(rep["before"], rep["after"]):
            frame(axes[1], a, *tilted.size, RED, pad=9, lw=1.3)
            frame(axes[1], b, *tilted.size, BLUE, pad=9, lw=1.3)
        axes[2].imshow(square(sample("bo-dut-mach")))
        y = res["training"]["merged"]
        axes[3].plot(range(1, len(y) + 1), y, color=t["good"], lw=2.6)
        axes[3].plot(len(y), y[-1], "o", color=t["good"], ms=7)
        axes[3].set(xlim=(0.5, len(y) + 0.5), ylim=(min(y) - 0.13, max(y) + 0.04))
        axes[3].set_box_aspect(1)
        axes[3].text(0.97, 0.06, "mAP@50 theo epoch", transform=axes[3].transAxes, ha="right", color=t["soft"], fontsize=9.5)
        axes[4].imshow([[res["cross"][m][d]["ap50"] for d in DOMAINS] for m in MODELS], cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        axes[4].set_box_aspect(1)
        im = sample("can-canh-1")
        axes[5].imshow(im)
        for d in Detector(web / "models" / "adapted.onnx")(im, 0.25, "closeup"):
            b = dict(zip(("x1", "y1", "x2", "y2"), (d.box[0] / im.width, d.box[1] / im.height, d.box[2] / im.width, d.box[3] / im.height)))
            frame(axes[5], b, *im.size, BLUE, pad=9, lw=1.8)
        for ax, (title, note) in zip(axes, steps):
            ax.set(xticks=[], yticks=[])
            for e in ax.spines.values():
                e.set(visible=ax is axes[3], color=t["soft"], linewidth=0.8)
            ax.text(0, -0.07, title, transform=ax.transAxes, va="top", weight="bold", fontsize=13, color=t["ink"])
            ax.text(0, -0.21, note, transform=ax.transAxes, va="top", fontsize=10.5, color=t["soft"], linespacing=1.3)
            ax.patch.set_alpha(0)
        fig.savefig(out / f"pipeline{suffix}.png", transparent=True, facecolor="none", dpi=150)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Vẽ hình cho README")
    ap.add_argument("--web", type=Path, default=Path("web"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = json.loads((a.web / "data" / "results.json").read_text())
    repair_figure(a.web, a.out)
    lineage_figure(res, a.out)
    ceiling_figure(res, a.out)
    ablation_figure(res, a.out)
    cross_figure(res, a.out)
    prediction_figure(a.web, a.out)
    adaptation_figure(a.web, a.out)
    pipeline_figure(a.web, a.out)


if __name__ == "__main__":
    main()
