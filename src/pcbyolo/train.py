"""Huấn luyện một mô hình YOLO trên một miền dữ liệu hoặc trên bộ gộp."""

from __future__ import annotations

import argparse
from pathlib import Path


def _fast_cpu_trainer():
    """Trainer chạy lan truyền xuôi bằng bfloat16 và channels_last.

    Trên CPU có AMX, cách này nhanh hơn khoảng 2 lần; phần tính loss vẫn dùng float32.
    """
    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer

    def to_float(o):
        if torch.is_tensor(o):
            return o.float() if o.is_floating_point() else o
        if isinstance(o, dict):
            return {k: to_float(v) for k, v in o.items()}
        return type(o)(to_float(v) for v in o) if isinstance(o, (list, tuple)) else o

    class FastCPUTrainer(DetectionTrainer):
        def get_model(self, *args, **kwargs):
            model = super().get_model(*args, **kwargs).to(memory_format=torch.channels_last)
            cls = type(model)
            if not getattr(cls, "_fast_cpu", False):
                original = cls.predict

                def predict(self, x, *a, **k):
                    if not self.training:
                        return original(self, x, *a, **k)
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        out = original(self, x.contiguous(memory_format=torch.channels_last), *a, **k)
                    return to_float(out)

                cls.predict, cls._fast_cpu = predict, True
            return model

    return FastCPUTrainer


def train(data: Path, name: str, weights: str = "yolo11n.pt", epochs: int = 14, imgsz: int = 320, batch: int = 16,
          project: Path = Path("runs"), device: str | None = None, workers: int = 2, cos_lr: bool = False) -> Path:
    """Huấn luyện, tự chạy tiếp nếu lần trước bị ngắt. Trả về đường dẫn best.pt."""
    from ultralytics import YOLO

    kw = {"trainer": _fast_cpu_trainer()} if device == "cpu" else {}
    run = project.resolve() / name
    last, done = run / "weights" / "last.pt", run / "DONE"
    if done.exists():
        return run / "weights" / "best.pt"
    if last.exists():
        YOLO(str(last)).train(resume=True, **kw)
    else:
        YOLO(weights).train(
            data=str(data), name=name, project=str(project.resolve()), exist_ok=True, epochs=epochs, imgsz=imgsz,
            batch=batch, device=device, workers=workers, seed=0, cache="ram", flipud=0.5, fliplr=0.5, degrees=0.0,
            scale=0.4, cos_lr=cos_lr, hsv_h=0.03, hsv_s=0.6, hsv_v=0.4, mosaic=1.0, close_mosaic=2, plots=True, **kw,
        )
    done.touch()
    return run / "weights" / "best.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description="Huấn luyện YOLO cho lỗi PCB")
    ap.add_argument("--data", type=Path, required=True, help="tệp .yaml do pcbyolo.dataset tạo ra")
    ap.add_argument("--name", required=True)
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--project", type=Path, default=Path("runs"))
    ap.add_argument("--device")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cos-lr", action="store_true", help="giảm tốc độ học theo cosine")
    print(train(**vars(ap.parse_args())))


if __name__ == "__main__":
    main()
