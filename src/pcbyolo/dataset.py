"""Dựng bộ dữ liệu sạch, chia theo bo mạch.

Ba miền ảnh:
  deeppcb  ảnh nhị phân đen trắng của DeepPCB, thu về 320 px
  boards   ảnh chụp cả bo (HRIPCB 640 px), cắt thành 9 ô 256 px rồi phóng lên 320 px
  tiles    ảnh cận cảnh cắt từ ảnh gốc độ phân giải cao, thu về 320 px
Miền thứ tư dùng để thử trên loại bo hoàn toàn mới, rồi để mô hình học thêm loại bo đó:
  external ảnh cả bo của PCB_Defect_Mendeley, chia theo mẫu bo
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from .classes import NAMES
from .designs import split_designs
from .detector import WINDOW, target_size, window_starts
from .lineage import boards as board_ids
from .yolo_io import by_origin, label_path, read_labels, write_labels

SIZE = 320
CROP, STRIDE = 256, 192

# Bo để dành: mô hình không thấy bất kỳ ảnh nào của các bo này khi huấn luyện.
HOLDOUT = {
    "boards": {"test": {"05", "12"}, "valid": {"09"}},
    "tiles": {"test": {"05", "12"}, "valid": {"09"}},
    "deeppcb": {"test": {"44000", "90100", "77000"}, "valid": {"50600", "12000"}},
}


def split_of(domain: str, board: str) -> str:
    for split, ids in HOLDOUT[domain].items():
        if board in ids:
            return split
    return "train"


LONG = 5  # đồng dư thường là dải dài: còn thấy một mẩu thì vẫn là đồng dư


def crop_labels(labels: np.ndarray, x0: int, y0: int, crop: int, size: int, min_visible: float = 0.6,
                min_visible_long: float | None = None) -> np.ndarray:
    """Nhãn trong ô cắt; bỏ khung bị cắt mất quá nhiều. ``min_visible_long`` là ngưỡng riêng cho đồng dư."""
    out = []
    for c, x, y, w, h in labels:
        ax, ay, bx, by = (x - w / 2) * size, (y - h / 2) * size, (x + w / 2) * size, (y + h / 2) * size
        need = min_visible if min_visible_long is None or int(c) != LONG else min_visible_long
        ix0, iy0, ix1, iy1 = max(ax, x0), max(ay, y0), min(bx, x0 + crop), min(by, y0 + crop)
        if ix1 <= ix0 or iy1 <= iy0 or (ix1 - ix0) * (iy1 - iy0) < need * (bx - ax) * (by - ay):
            continue
        out.append([c, ((ix0 + ix1) / 2 - x0) / crop, ((iy0 + iy1) / 2 - y0) / crop, (ix1 - ix0) / crop, (iy1 - iy0) / crop])
    return np.array(out, dtype=float).reshape(-1, 5)


def _save(out: Path, split: str, name: str, im: np.ndarray, labels: np.ndarray) -> None:
    p = out / split / "images" / f"{name}.jpg"
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    write_labels(out / split / "labels" / f"{name}.txt", labels)


def _yaml(root: Path, name: str, parts: list[str]) -> None:
    def dirs(split):
        return [f"{p}/{split}/images" for p in parts]

    cfg = {"path": str(root.resolve()), "train": dirs("train"), "val": dirs("valid"), "test": dirs("test"),
           "names": dict(enumerate(NAMES))}
    (root / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


def build(raw: Path, fixed: Path, out: Path, caps: dict[str, int], seed: int = 0) -> dict:
    rng = random.Random(seed)
    ids = board_ids(raw)
    counts: dict[str, dict[str, int]] = {}

    for domain, folder, variants in (("deeppcb", "DeepPCB-5", 2), ("tiles", "PCB-Defect-Detection-2", 1)):
        jobs = {"train": [], "valid": [], "test": []}
        for o, files in by_origin(raw / folder).items():
            split = split_of(domain, ids[domain][o])
            jobs[split] += [(o, i, f) for i, f in enumerate(files[: variants if split == "train" else 1])]
        rng.shuffle(jobs["train"])
        jobs["train"] = jobs["train"][: caps[domain]]
        for split, rows in jobs.items():
            for o, i, f in rows:
                im = cv2.resize(cv2.imread(str(f)), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                _save(out / domain, split, f"{o}_{i}", im, read_labels(label_path(f)))
        counts[domain] = {s: len(v) for s, v in jobs.items()}

    # Ảnh cả bo: hai phiên bản cùng ảnh, cùng ô cắt, chỉ khác nhãn (gốc và đã sửa).
    counts["boards"] = {"train": 0, "valid": 0, "test": 0}
    train = []
    for o, files in by_origin(raw / "HRIPCB-3").items():
        split = split_of("boards", ids["boards"][o])
        for i, f in enumerate(files):
            good = read_labels(fixed / "HRIPCB-3" / f.parent.parent.name / "labels" / f"{f.stem}.txt")
            given = read_labels(label_path(f))
            for y0 in (0, STRIDE, 2 * STRIDE):
                for x0 in (0, STRIDE, 2 * STRIDE):
                    a, b = crop_labels(good, x0, y0, CROP, 640), crop_labels(given, x0, y0, CROP, 640)
                    row = (f, f"{o}_{i}_{y0}_{x0}", x0, y0, a, b, split)
                    if split != "train":
                        if split == "test" or len(a):
                            _tile(out, *row)
                            counts["boards"][split] += 1
                    elif len(a) or len(b) or rng.random() < 0.08:
                        train.append(row)
    rng.shuffle(train)
    for row in train[: caps["boards"]]:
        _tile(out, *row)
    counts["boards"]["train"] = min(len(train), caps["boards"])

    for name, parts in {
        "deeppcb": ["deeppcb"], "tiles": ["tiles"], "boards": ["boards"], "boards_original_labels": ["boards_original_labels"],
        "merged": ["deeppcb", "boards", "tiles"],
    }.items():
        _yaml(out, name, parts)
    (out / "counts.json").write_text(json.dumps(counts, indent=2))
    return counts


def build_external(raw: Path, out: Path, cap: int = 1100, replay: int = 500, seed: int = 0) -> dict:
    """Dữ liệu để mô hình gộp làm quen với loại bo mới (PCB_Defect_Mendeley).

    Ảnh được thu về đúng cỡ và cắt đúng cách như lúc suy luận. Mỗi miền cũ góp thêm ``replay``
    ảnh ngẫu nhiên, để mô hình không quên những gì đã học.
    """
    rng, train, counts = random.Random(seed), [], {}
    parts, stats = split_designs(raw / "PCB_Defect_Mendeley")
    for split in ("train", "valid"):
        rows = []
        for f in parts[split]:
            im, labels = cv2.imread(str(f)), read_labels(label_path(f))
            w, h = target_size(im.shape[1], im.shape[0], "board")
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            px = labels * [1, w, h, w, h]
            for y0 in window_starts(h):
                for x0 in window_starts(w):
                    tile = crop_labels(px, x0, y0, WINDOW, 1)
                    if len(tile) or rng.random() < 0.05:
                        rows.append((f"{f.stem}_{y0}_{x0}", im[y0:y0 + WINDOW, x0:x0 + WINDOW], tile))
        rng.shuffle(rows)
        for name, tile, lab in rows[: cap if split == "train" else None]:
            _save(out / "external", split, name, tile, lab)
            if split == "train":
                train.append(out / "external" / "train" / "images" / f"{name}.jpg")
        counts[split] = min(len(rows), cap) if split == "train" else len(rows)
    for domain in ("deeppcb", "boards", "tiles"):
        files = sorted((out / domain / "train" / "images").glob("*.jpg"))
        train += rng.sample(files, min(replay, len(files)))
    (out / "adapted_train.txt").write_text("".join(f"{p.resolve()}\n" for p in train))
    cfg = {"path": str(out.resolve()), "train": "adapted_train.txt",
           "val": [f"{d}/valid/images" for d in ("external", "deeppcb", "tiles")], "names": dict(enumerate(NAMES))}
    (out / "adapted.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    for f in parts["test"]:  # ảnh kiểm tra giữ nguyên cả bo
        for src, kind in ((f, "images"), (label_path(f), "labels")):
            dst = out / "external" / "test" / kind / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
    counts["test"] = len(parts["test"])
    return {"external": counts, "adapted": {"train": len(train)}, "external_source": stats}


def build_final(raw: Path, fixed: Path, out: Path, miner: Path, seed: int = 0) -> dict:
    """Bộ huấn luyện của mô hình cuối: mọi ảnh train của bốn miền, thêm các mẫu khó.

    Khác các bộ trước ở ba điểm: mẩu đồng dư ở mép ô vẫn được gắn nhãn, ảnh bo vàng được cắt thêm ở lưới lệch nửa ô
    và xoay 90°, và các ô không có lỗi mà mô hình ``miner`` báo nhầm được đưa vào để học lại.
    """
    from .detector import Detector

    rng, detector, root = random.Random(seed), Detector(miner, threads=2), out / "final"
    ids, counts = board_ids(raw), {}
    shutil.rmtree(root, ignore_errors=True)

    def fooled(tile: np.ndarray) -> bool:
        return len(detector(Image.fromarray(tile[..., ::-1]), 0.25, "closeup")) > 0

    def keep(domain: str, rows: list, hard: int, easy: int) -> None:
        """rows: (tên, hàm đọc ô, nhãn, có sạch hoàn toàn không). Giữ mọi ô có lỗi, thêm ô sạch khó và ô sạch thường."""
        clean = [r for r in rows if r[3]]
        rng.shuffle(clean)
        found: dict[bool, list] = {True: [], False: []}
        for r in clean:
            if len(found[True]) >= hard and len(found[False]) >= easy:
                break
            tile = r[1]()
            found[fooled(tile)].append((r[0], tile, r[2]))
        chosen = [(n, load(), lab) for n, load, lab, _ in rows if len(lab)] + found[True][:hard] + found[False][:easy]
        for name, tile, lab in chosen:
            _save(root, "train", f"{domain}_{name}", tile, lab)
        counts[domain] = {"defect": sum(len(r[2]) > 0 for r in rows), "hard": len(found[True][:hard]), "easy": len(found[False][:easy])}

    for domain, folder, variants in (("deeppcb", "DeepPCB-5", 2), ("tiles", "PCB-Defect-Detection-2", 2)):
        rows = []
        for o, files in by_origin(raw / folder).items():
            if split_of(domain, ids[domain][o]) == "train":
                for i, f in enumerate(files[:variants]):
                    if domain == "tiles" and i and rng.random() > 0.5:
                        continue
                    rows.append((f"{o}_{i}", lambda f=f: cv2.resize(cv2.imread(str(f)), (SIZE, SIZE), interpolation=cv2.INTER_AREA),
                                 read_labels(label_path(f)), False))
        keep(domain, rows, 0, 0)

    rows = []
    for o, files in by_origin(raw / "HRIPCB-3").items():
        if split_of("boards", ids["boards"][o]) != "train":
            continue
        for i, f in enumerate(files):
            labels = read_labels(fixed / "HRIPCB-3" / f.parent.parent.name / "labels" / f"{f.stem}.txt")
            for y0 in (0, STRIDE, 2 * STRIDE):
                for x0 in (0, STRIDE, 2 * STRIDE):
                    def load(f=f, x0=x0, y0=y0):
                        return cv2.resize(cv2.imread(str(f))[y0:y0 + CROP, x0:x0 + CROP], (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
                    rows.append((f"{o}_{i}_{y0}_{x0}", load, crop_labels(labels, x0, y0, CROP, 640, 0.4, 0.15),
                                 not len(crop_labels(labels, x0, y0, CROP, 640, 0.0))))
    keep("boards", rows, 900, 300)

    parts, _ = split_designs(raw / "PCB_Defect_Mendeley")
    for split in ("train", "valid"):
        rows = []
        for f in parts[split]:
            im, labels = cv2.imread(str(f)), read_labels(label_path(f))
            w, h = target_size(im.shape[1], im.shape[0], "board")
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            for turned in (False, True) if split == "train" else (False,):
                if turned:  # chuyển vị ảnh: cùng bo, đường ngang thành đường dọc, lưới cắt lệch nửa ô
                    im, labels, w, h = im.transpose(1, 0, 2).copy(), labels[:, [0, 2, 1, 4, 3]], h, w
                px, shift = labels * [1, w, h, w, h], WINDOW // 2 - 40 if turned else 0
                for y0 in window_starts(h - shift):
                    for x0 in window_starts(w - shift):
                        x, y = x0 + shift, y0 + shift
                        rows.append((f"{f.stem}_{int(turned)}_{y}_{x}", lambda im=im, x=x, y=y: im[y:y + WINDOW, x:x + WINDOW],
                                     crop_labels(px, x, y, WINDOW, 1, 0.4, 0.15), not len(crop_labels(px, x, y, WINDOW, 1, 0.0))))
        if split == "train":
            keep("external", rows, 600, 200)
        else:
            for name, load, lab, _ in rows:
                if len(lab) or rng.random() < 0.2:
                    _save(root, "valid", f"external_{name}", load(), lab)
    val = ["final/valid/images", "deeppcb/valid/images", "tiles/valid/images", "boards/valid/images"]
    cfg = {"path": str(out.resolve()), "train": "final/train/images", "val": val, "names": dict(enumerate(NAMES))}
    (out / "final.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    counts["train"] = len(list((root / "train" / "images").glob("*.jpg")))
    return {"final": counts}


def _tile(out: Path, f: Path, name: str, x0: int, y0: int, good: np.ndarray, given: np.ndarray, split: str) -> None:
    im = cv2.resize(cv2.imread(str(f))[y0:y0 + CROP, x0:x0 + CROP], (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    _save(out / "boards", split, name, im, good)
    # Tập kiểm tra của bản "nhãn gốc" vẫn dùng nhãn đã sửa, để hai mô hình được chấm bằng cùng một thước.
    _save(out / "boards_original_labels", split, name, im, given if split == "train" else good)


def main() -> None:
    ap = argparse.ArgumentParser(description="Dựng bộ dữ liệu sạch chia theo bo mạch")
    ap.add_argument("--raw", type=Path, required=True, help="thư mục PCB_DATASET_YOLO")
    ap.add_argument("--fixed", type=Path, required=True, help="kết quả của pcbyolo.repair")
    ap.add_argument("--out", type=Path, default=Path("data/clean"))
    ap.add_argument("--deeppcb", type=int, default=100000, help="số ảnh train tối đa")
    ap.add_argument("--boards", type=int, default=100000)
    ap.add_argument("--tiles", type=int, default=100000)
    ap.add_argument("--miner", type=Path, help="mô hình ONNX để tìm mẫu khó; nếu có thì chỉ dựng bộ của mô hình cuối")
    a = ap.parse_args()
    if a.miner:
        counts = json.loads((a.out / "counts.json").read_text()) | build_final(a.raw, a.fixed, a.out, a.miner)
        (a.out / "counts.json").write_text(json.dumps(counts, indent=2))
        print(json.dumps(counts["final"], indent=2))
        return
    counts = build(a.raw, a.fixed, a.out, {"deeppcb": a.deeppcb, "boards": a.boards, "tiles": a.tiles})
    counts |= build_external(a.raw, a.out)
    (a.out / "counts.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
