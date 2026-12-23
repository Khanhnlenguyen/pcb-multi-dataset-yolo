"""Phát hiện và sửa nhãn lệch trong HRIPCB và PKU.

Mỗi ảnh gốc của HRIPCB xuất hiện hai lần: một ảnh chụp thẳng và một ảnh bị xoay
vài độ. Nhãn của ảnh xoay lại dùng tọa độ của ảnh thẳng, nên khung nằm lệch khỏi lỗi.
PKU là các bản biến đổi tiếp (lật, xoay 90°, đổi màu, thêm nhiễu) của cùng những ảnh đó.

Cách sửa: tìm phép biến đổi affine đưa ảnh thẳng về từng ảnh còn lại bằng đặc trưng SIFT,
rồi đưa nhãn của ảnh thẳng qua đúng phép biến đổi đó.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from .yolo_io import by_origin, label_path, read_labels, write_labels

MIN_INLIERS = 25
BAD_SHIFT_PX = 5.0


@dataclass
class Repair:
    image: Path
    inliers: int
    shift_px: float | None  # độ lệch trung vị giữa nhãn gốc và nhãn đúng; None nếu khác số khung
    labels: np.ndarray | None

    @property
    def wrong(self) -> bool:
        return self.labels is not None and (self.shift_px is None or self.shift_px > BAD_SHIFT_PX)


def tilt(gray: np.ndarray) -> float:
    """Góc nghiêng của bo (độ, trong khoảng ±45) ước lượng từ các cạnh thẳng dài."""
    edges = cv2.Canny(gray, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, 60, minLineLength=60, maxLineGap=4)
    if lines is None:
        return 90.0
    d = lines.reshape(-1, 4).astype(float)
    dx, dy = d[:, 2] - d[:, 0], d[:, 3] - d[:, 1]
    angle = (np.degrees(np.arctan2(dy, dx)) + 45) % 90 - 45
    hist, bins = np.histogram(angle, bins=np.arange(-45, 45.5, 0.5), weights=np.hypot(dx, dy))
    i = int(np.convolve(hist, np.ones(3), "same").argmax())
    return float((bins[i] + bins[i + 1]) / 2)


def features(gray: np.ndarray):
    return cv2.SIFT_create(1500).detectAndCompute(gray, None)


def register(src, dst) -> tuple[np.ndarray | None, int]:
    """Phép affine đưa ``src`` về ``dst`` và số cặp điểm khớp."""
    (ks, ds), (kd, dd) = src, dst
    if ds is None or dd is None or min(len(ks), len(kd)) < 10:
        return None, 0
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(ds, dd, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 10:
        return None, 0
    a = np.float32([ks[m.queryIdx].pt for m in good])
    b = np.float32([kd[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffine2D(a, b, ransacReprojThreshold=2.5, maxIters=4000)
    return M, 0 if inl is None else int(inl.sum())


def warp_labels(M: np.ndarray, labels: np.ndarray, size: int) -> np.ndarray:
    """Đưa khung nhãn qua phép affine, bỏ khung có tâm nằm ngoài ảnh."""
    out = []
    for c, x, y, w, h in labels:
        corners = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 + [x, y]
        q = corners * size @ M[:, :2].T + M[:, 2]
        # Khung bao của hình bị xoay luôn to hơn lỗi, nên thu lại đôi chút.
        bw, bh = np.ptp(q[:, 0]) * 0.93, np.ptp(q[:, 1]) * 0.93
        cx, cy = q.mean(0)
        if 0 < cx < size and 0 < cy < size:
            out.append([c, cx / size, cy / size, bw / size, bh / size])
    return np.array(out, dtype=float).reshape(-1, 5)


def shift(true: np.ndarray, given: np.ndarray, size: int) -> float | None:
    if len(true) != len(given):
        return None
    if len(true) == 0:
        return 0.0
    d = []
    for t in true:
        same = given[given[:, 0] == t[0]]
        d.append(np.hypot(*(same[:, 1:3] - t[1:3]).T).min() * size if len(same) else 999.0)
    return float(np.median(d))


def repair_group(pair: list[Path], others: list[Path]) -> list[Repair]:
    """Sửa nhãn cho mọi ảnh cùng gốc, lấy ảnh thẳng nhất trong ``pair`` làm chuẩn."""
    cv2.setNumThreads(1)
    gray = {p: cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in pair + others}
    upright = min(pair, key=lambda p: abs(tilt(gray[p])))
    base, size = read_labels(label_path(upright)), gray[upright].shape[1]
    straight = features(gray[upright])
    mirrored = features(cv2.flip(gray[upright], 1))
    flip = np.array([[-1, 0, size - 1], [0, 1, 0]], float)

    out = []
    for p in pair + others:
        im = gray[p] if p in pair else cv2.medianBlur(gray[p], 3)  # lọc nhiễu muối tiêu của PKU
        f = features(im)
        M, n = register(straight, f)
        Mf, nf = register(mirrored, f)
        if nf > n:
            M = np.hstack([Mf[:, :2] @ flip[:, :2], (Mf[:, :2] @ flip[:, 2] + Mf[:, 2])[:, None]])
            n = nf
        if M is None or n < MIN_INLIERS:
            out.append(Repair(p, n, None, None))
            continue
        fixed = warp_labels(M, base, size)
        out.append(Repair(p, n, shift(fixed, read_labels(label_path(p)), size), fixed))
    return out


def repair_all(raw: Path, workers: int = 2) -> list[Repair]:
    hrip, pku = by_origin(raw / "HRIPCB-3"), by_origin(raw / "PKU_Dataset")
    jobs = [(hrip[k], pku.get(k, [])) for k in sorted(hrip)]
    with Pool(workers) as pool:
        return [r for group in pool.starmap(repair_group, jobs, chunksize=4) for r in group]


def summarize(results: list[Repair]) -> dict:
    out = {}
    for ds in ("HRIPCB-3", "PKU_Dataset"):
        rows = [r for r in results if ds in r.image.parts]
        wrong = [r for r in rows if r.wrong]
        px = [r.shift_px for r in wrong if r.shift_px is not None]
        out[ds] = {
            "images": len(rows),
            "wrong": len(wrong),
            "wrong_ratio": round(len(wrong) / max(len(rows), 1), 4),
            "median_shift_px_of_wrong": round(float(np.median(px)), 1) if px else None,
            "by_split": {
                s: round(float(np.mean([r.wrong for r in rows if s in r.image.parts])), 4)
                for s in ("train", "valid", "test")
            },
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Sửa nhãn lệch của HRIPCB và PKU")
    ap.add_argument("--raw", type=Path, required=True, help="thư mục PCB_DATASET_YOLO")
    ap.add_argument("--out", type=Path, required=True, help="nơi ghi nhãn đã sửa")
    ap.add_argument("--copy-images", action="store_true", help="chép kèm ảnh")
    a = ap.parse_args()
    results = repair_all(a.raw)
    for r in results:
        rel = r.image.relative_to(a.raw)
        dst = a.out / rel.parent.parent / "labels" / f"{r.image.stem}.txt"
        write_labels(dst, r.labels if r.labels is not None else read_labels(label_path(r.image)))
        if a.copy_images:
            (a.out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(r.image, a.out / rel)
    report = summarize(results)
    (a.out / "repair_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
