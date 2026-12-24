"""Chuẩn bị ảnh mẫu cho web demo: ảnh thử mô hình và các cặp nhãn trước, sau khi sửa."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .repair import repair_group
from .yolo_io import by_origin, label_path, read_labels

# (mã, bộ dữ liệu, ảnh gốc, chế độ quét, tên hiển thị). Mọi ảnh đều thuộc bo để dành cho kiểm tra.
LAB = [
    ("bo-thieu-lo", "HRIPCB-3", "12_missing_hole_03_jpg", "board", "Cả bo, thiếu lỗ"),
    ("bo-dut-mach", "HRIPCB-3", "05_open_circuit_04_jpg", "board", "Cả bo, đứt mạch"),
    ("bo-gai-dong", "HRIPCB-3", "12_spur_05_jpg", "board", "Cả bo, gai đồng"),
    ("can-canh-1", "PCB-Defect-Detection-2", "short111_y1080_x1620_jpg", "closeup", "Cận cảnh, chập mạch"),
    ("can-canh-2", "PCB-Defect-Detection-2", "mouse_bite106_y1080_x540_jpg", "closeup", "Cận cảnh, mẻ cạnh"),
    ("nhi-phan-1", "DeepPCB-5", "90100068_test_jpg", "closeup", "Ảnh đen trắng"),
    ("nhi-phan-2", "DeepPCB-5", "77000084_test_jpg", "closeup", "Ảnh đen trắng, bo khác"),
    ("ngoai-1", "PCB_Defect_Mendeley", "pcb_defect_072", "board", "Bo nền vàng"),
    ("ngoai-2", "PCB_Defect_Mendeley", "pcb_defect_213", "board", "Bo nền vàng, mạch dày"),
]
GOLDEN = [("t05_0", "Bo xanh số 5, bị xoay"), ("t12_0", "Bo xanh số 12, bị xoay"), ("y225", "Hai tấm bo vàng cùng mẫu")]
REPAIR = ["05_missing_hole_07_jpg", "12_missing_hole_10_jpg", "07_missing_hole_04_jpg", "11_spur_07_jpg"]


def boxes(labels) -> list[dict]:
    return [{"cls": int(c), "x1": round(x - w / 2, 5), "y1": round(y - h / 2, 5), "x2": round(x + w / 2, 5), "y2": round(y + h / 2, 5)}
            for c, x, y, w, h in labels.tolist()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Tạo ảnh mẫu cho web")
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--fixed", type=Path, required=True)
    ap.add_argument("--golden", type=Path, help="thư mục đã chạy tools/golden_eval.mjs")
    ap.add_argument("--web", type=Path, default=Path("web"))
    a = ap.parse_args()
    (a.web / "samples").mkdir(parents=True, exist_ok=True)
    (a.web / "data").mkdir(parents=True, exist_ok=True)

    lab = []
    for key, ds, name, mode, title in LAB:
        f = by_origin(a.raw / ds)[name][0]
        lp = a.fixed / ds / f.parent.parent.name / "labels" / f"{f.stem}.txt" if ds == "HRIPCB-3" else label_path(f)
        im = Image.open(f).convert("RGB")
        im.thumbnail((1400, 1400), Image.LANCZOS)
        im.save(a.web / "samples" / f"{key}.jpg", quality=88)
        lab.append({"id": key, "title": title, "source": ds, "mode": mode, "width": im.width, "height": im.height,
                    "truth": boxes(read_labels(lp))})

    hrip, repair = by_origin(a.raw / "HRIPCB-3"), []
    for i, name in enumerate(REPAIR):
        r = max(repair_group(hrip[name], []), key=lambda v: v.shift_px or 0)
        given, right = read_labels(label_path(r.image)), r.labels
        Image.open(r.image).convert("RGB").save(a.web / "samples" / f"lech-{i + 1}.jpg", quality=90)
        upright = min(repair_group(hrip[name], []), key=lambda v: v.shift_px or 0)
        Image.open(upright.image).convert("RGB").save(a.web / "samples" / f"thang-{i + 1}.jpg", quality=92)
        repair.append({"id": f"lech-{i + 1}", "shift": round(r.shift_px, 1), "before": boxes(given), "after": boxes(right),
                       "upright": f"thang-{i + 1}", "truth": boxes(upright.labels)})

    golden = json.loads((a.web / "data" / "samples.json").read_text()).get("golden", []) if (a.web / "data" / "samples.json").exists() else []
    if a.golden:
        rows, golden = {r["img"]: r for r in json.loads((a.golden / "found.json").read_text())}, []
        for i, (key, title) in enumerate(GOLDEN):
            for name, (w, h), out in ((rows[key]["ref"], rows[key]["ref_size"], "chuan"), (key, rows[key]["size"], "soi")):
                px = np.fromfile(a.golden / f"{name}.bin", np.uint8).reshape(h, w, 4)[..., :3]
                Image.fromarray(px).save(a.web / "samples" / f"{out}-{i + 1}.jpg", quality=90)
            golden.append({"ref": f"chuan-{i + 1}", "img": f"soi-{i + 1}", "title": title, "truth": rows[key]["truth"]})

    (a.web / "data" / "samples.json").write_text(json.dumps({"lab": lab, "repair": repair, "golden": golden}, ensure_ascii=False, indent=1))
    print(len(lab), "ảnh thử,", len(repair), "cặp sửa nhãn")


if __name__ == "__main__":
    main()
