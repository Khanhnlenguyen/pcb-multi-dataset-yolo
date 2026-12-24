"""Bản đồ dữ liệu: mô hình nhìn bốn loại ảnh gần hay xa nhau tới đâu.

Mỗi ảnh được đưa qua phần trích đặc trưng của mô hình, lấy trung bình thành một vectơ rồi chiếu xuống mặt phẳng
bằng t-SNE. Ảnh nằm gần nhau là những ảnh mô hình thấy giống nhau.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

DOMAINS = ("boards", "tiles", "deeppcb", "external")
THUMB, COLUMNS = 64, 24


def features(weights: Path, files: list[Path]) -> np.ndarray:
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights)).model.eval()
    kept: list[np.ndarray] = []
    layer = next(m for m in model.model if type(m).__name__ == "SPPF")
    handle = layer.register_forward_hook(lambda _m, _i, out: kept.append(out.mean((2, 3)).numpy()))
    with torch.no_grad():
        for i in range(0, len(files), 16):
            batch = np.stack([np.asarray(Image.open(f).convert("RGB").resize((320, 320))) for f in files[i:i + 16]])
            model(torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255)
    handle.remove()
    return np.concatenate(kept)


def main() -> None:
    from sklearn.manifold import TSNE

    ap = argparse.ArgumentParser(description="Vẽ bản đồ dữ liệu cho web")
    ap.add_argument("--clean", type=Path, default=Path("data/clean"))
    ap.add_argument("--weights", type=Path, default=Path("weights/merged.pt"))
    ap.add_argument("--web", type=Path, default=Path("web"))
    ap.add_argument("--per-domain", type=int, default=150)
    a = ap.parse_args()

    rng, files, kinds = random.Random(0), [], []
    for k, d in enumerate(DOMAINS):
        folder = a.clean / d / ("train" if d == "external" else "test") / "images"  # ảnh cả bo và bo vàng dùng ô cắt 320 px
        chosen = rng.sample(sorted(folder.glob("*.jpg")), a.per_domain)
        files, kinds = files + chosen, kinds + [k] * len(chosen)
    f = features(a.weights, files)
    f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    xy = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(f)
    xy = (xy - xy.min(0)) / np.ptp(xy, 0).max()
    xy += (1 - xy.max(0)) / 2

    near = np.argsort(((f[:, None] - f[None]) ** 2).sum(-1), 1)[:, 1:11]
    k = np.array(kinds)
    same = {d: round(float((k[near[k == i]] == i).mean()), 3) for i, d in enumerate(DOMAINS)}
    atlas = Image.new("RGB", (COLUMNS * THUMB, -(-len(files) // COLUMNS) * THUMB))
    for i, p in enumerate(files):
        atlas.paste(Image.open(p).convert("RGB").resize((THUMB, THUMB), Image.LANCZOS), (i % COLUMNS * THUMB, i // COLUMNS * THUMB))
    atlas.save(a.web / "data" / "map.jpg", quality=80)
    points = [[round(float(x), 4), round(float(y), 4), c] for (x, y), c in zip(xy, kinds)]
    (a.web / "data" / "map.json").write_text(json.dumps({"domains": DOMAINS, "columns": COLUMNS, "thumb": THUMB, "neighbours": same, "points": points}))
    print(len(files), "ảnh; tỉ lệ 10 ảnh gần nhất cùng loại:", same)


if __name__ == "__main__":
    main()
