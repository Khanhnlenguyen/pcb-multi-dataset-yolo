"""Tạo lại tests/fixtures sau khi đổi mô hình: điểm ảnh đã thu phóng và kết quả của bản Python."""

import gzip
import json
from pathlib import Path

from PIL import Image

from pcbyolo.detector import Detector, target_size

ROOT = Path(__file__).parents[1]


def main() -> None:
    image = Image.open(ROOT / "web" / "samples" / "bo-thieu-lo.jpg").convert("RGB").crop((0, 384, 640, 640))
    w, h = target_size(*image.size, "board")
    found = Detector(ROOT / "web" / "models" / "adapted.onnx", threads=1)(image, 0.25, "board")
    sx, sy = w / image.width, h / image.height
    boxes = [[d.box[0] * sx, d.box[1] * sy, d.box[2] * sx, d.box[3] * sy, d.score, d.cls] for d in sorted(found, key=lambda d: -d.score)]
    out = ROOT / "tests" / "fixtures"
    out.mkdir(exist_ok=True)
    (out / "parity.json").write_text(json.dumps({"width": w, "height": h, "boxes": boxes}, indent=1))
    pixels = image.resize((w, h), Image.BILINEAR if w > image.width else Image.BOX).convert("RGBA").tobytes()
    (out / "parity.rgba.gz").write_bytes(gzip.compress(pixels, mtime=0))
    print(w, h, len(boxes), "khung")


if __name__ == "__main__":
    main()
