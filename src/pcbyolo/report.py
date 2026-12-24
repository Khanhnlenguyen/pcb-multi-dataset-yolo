"""Xuất ONNX, chấm mọi mô hình trên mọi miền ảnh và ghi results.json cho README, biểu đồ và web."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from .calibrate import calibrate_model
from .evaluate import evaluate, folder, whole_boards

MODELS = ["boards", "tiles", "deeppcb", "merged", "adapted", "final"]
DOMAINS = ["boards", "tiles", "deeppcb", "external"]

# YOLO26m của bài giữa kỳ, đọc từ log trong notebooks/yolov26.ipynb (55 epoch, tập valid của bộ gộp cũ).
YOLO26M_RECALL = [
    .576, .584, .599, .607, .614, .639, .637, .636, .610, .629, .638, .658, .661, .643, .656, .658, .665, .658, .669, .682,
    .681, .683, .685, .689, .687, .684, .690, .698, .706, .718, .719, .717, .719, .725, .725, .727, .725, .727, .727, .725,
    .729, .729, .731, .732, .731, .730, .732, .733, .731, .733, .733, .732, .732, .734, .734,
]


def export(best: Path, out: Path) -> Path:
    from ultralytics import YOLO

    out.parent.mkdir(parents=True, exist_ok=True)
    made = YOLO(str(best)).export(format="onnx", imgsz=320, opset=17, simplify=True, dynamic=False)
    return Path(shutil.move(made, out))


def curve(results_csv: Path) -> list[float]:
    """mAP@50 trên tập valid sau từng epoch."""
    with results_csv.open() as f:
        return [round(float(row["metrics/mAP50(B)"]), 4) for row in csv.DictReader(f)]


def items(domain: str, clean: Path) -> tuple[list[tuple[str, str]], str]:
    return folder(clean / domain), "board" if domain == "external" else "closeup"


def main() -> None:
    ap = argparse.ArgumentParser(description="Xuất mô hình và đánh giá chéo")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--clean", type=Path, default=Path("data/clean"))
    ap.add_argument("--audit", type=Path, required=True, help="kết quả của pcbyolo.audit")
    ap.add_argument("--raw", type=Path, required=True, help="thư mục PCB_DATASET_YOLO")
    ap.add_argument("--fixed", type=Path, required=True, help="kết quả của pcbyolo.repair")
    ap.add_argument("--web", type=Path, default=Path("web"))
    ap.add_argument("--weights", type=Path, default=Path("weights"))
    a = ap.parse_args()

    a.weights.mkdir(parents=True, exist_ok=True)
    onnx = {}
    for m in [*MODELS, "boards_original_labels"]:
        best = a.runs / m / "weights" / "best.pt"
        shutil.copy(best, a.weights / f"{m}.pt")
        onnx[m] = export(best, a.web / "models" / f"{m}.onnx" if m in MODELS else a.runs / f"{m}.onnx")

    # ngưỡng của mô hình cuối được chọn trên tập valid, trước khi nhìn vào tập test
    thresholds = {"final": calibrate_model(onnx["final"], a.clean, a.raw, a.fixed)}
    (a.web / "models" / "calibration.json").write_text(json.dumps(thresholds, indent=1))

    cross = {}
    for m in MODELS:
        cross[m] = {}
        for d in DOMAINS:
            cross[m][d] = evaluate(onnx[m], *items(d, a.clean), conf=0.5 if m == "final" else 0.25)
            print(f"{m:8s} trên {d:9s} mAP50 {cross[m][d]['ap50']:.3f}", flush=True)
    original = evaluate(onnx["boards_original_labels"], *items("boards", a.clean))
    careful = {d: evaluate(onnx["final"], *items(d, a.clean), conf=0.5, careful=True) for d in DOMAINS}
    boards = whole_boards(a.raw, a.fixed, "test")
    whole = {"adapted": evaluate(onnx["adapted"], boards, "board"), "final": evaluate(onnx["final"], boards, "board", 0.5),
             "careful": evaluate(onnx["final"], boards, "board", 0.5, True)}
    audit = json.loads(a.audit.read_text())
    out = {
        "audit": audit,
        "midterm": {"recall_by_epoch": YOLO26M_RECALL, "ceiling": 1 - audit["merged"]["valid"]["misplaced_ratio"]},
        "ablation": {"original": original, "repaired": cross["boards"]["boards"]},
        "cross": cross,
        "careful": careful,
        "whole_boards": whole,
        "thresholds": thresholds["final"],
        "external_source": json.loads((a.clean / "counts.json").read_text())["external_source"],
        "training": {m: curve(a.runs / m / "results.csv") for m in MODELS},
    }
    (a.web / "data").mkdir(parents=True, exist_ok=True)
    (a.web / "data" / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
