"""Tạo lại tests/fixtures sau khi đổi mô hình: điểm ảnh đã thu phóng và kết quả của bản Python ở cả hai chế độ."""

import gzip
import json
import sys
from pathlib import Path

from PIL import Image

from pcbyolo.detector import Detector, target_size

ROOT = Path(__file__).parents[1]


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else "final"
    image = Image.open(ROOT / "web" / "samples" / "bo-thieu-lo.jpg").convert("RGB").crop((0, 384, 640, 640))
    w, h = target_size(*image.size, "board")
    detector = Detector(ROOT / "web" / "models" / f"{model}.onnx", threads=1)
    sx, sy, runs = w / image.width, h / image.height, {}
    for name, careful in (("fast", False), ("careful", True)):
        found = detector(image, 0.1, "board", careful)
        runs[name] = {"thresholds": detector.thresholds.get(name), "boxes": [
            [d.box[0] * sx, d.box[1] * sy, d.box[2] * sx, d.box[3] * sy, d.score, d.cls] for d in found]}
    out = ROOT / "tests" / "fixtures"
    out.mkdir(exist_ok=True)
    (out / "parity.json").write_text(json.dumps({"model": model, "width": w, "height": h, **runs}, indent=1))
    pixels = image.resize((w, h), Image.BILINEAR if w > image.width else Image.BOX).convert("RGBA").tobytes()
    (out / "parity.rgba.gz").write_bytes(gzip.compress(pixels, mtime=0))
    print(w, h, {k: len(v["boxes"]) for k, v in runs.items()})


if __name__ == "__main__":
    main()
