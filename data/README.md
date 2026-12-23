# Dữ liệu

Ảnh không nằm trong repo vì nặng khoảng 1,6 GB.

**Tải tại Kaggle:** [pcb-detection-final](https://www.kaggle.com/datasets/20c4a011570a7ab3c67879d361832d2eb299e0bc4f520c5abf4431f361a87656), hoặc tải từng bộ theo bảng nguồn bên dưới.

```text
PCB_DATASET_YOLO/              # từng bộ nguồn, nhãn đã đưa về 6 lớp
├── DeepPCB-5/
├── HRIPCB-3/
├── PCB-Defect-Detection-2/
├── PCB_Defect_Mendeley/
└── PKU_Dataset/
FINAL_DATASET/                 # bộ gộp của bài giữa kỳ, chỉ dùng để kiểm toán
```

## Nhãn đã sửa

[`repaired_labels.zip`](repaired_labels.zip) chứa nhãn YOLO đúng vị trí cho toàn bộ 1.386 ảnh HRIPCB-3 và 3.326 ảnh PKU_Dataset. Tên tệp và thư mục giữ nguyên như bản gốc, chỉ cần giải nén đè lên `PCB_DATASET_YOLO/`. Nên giữ lại một bản nhãn gốc nếu muốn chạy `pcbyolo.audit`.

Vì sao phải sửa: xem [`docs/KIEM_TOAN_DU_LIEU.md`](../docs/KIEM_TOAN_DU_LIEU.md).

## Nguồn gốc và giấy phép

| Bộ dữ liệu | Tải từ | Giấy phép ghi tại nguồn |
|---|---|---|
| PKU_Dataset | [pcb-defects-detection-anddl](https://universe.roboflow.com/jr-mqqnk/pcb-defects-detection-anddl) (v1) | Public Domain |
| HRIPCB-3 | [hripcb](https://universe.roboflow.com/ma007/hripcb) (v3) | CC BY 4.0 |
| PCB-Defect-Detection-2 | [pcb-defect-detection-kckiu](https://universe.roboflow.com/medo-xz5ai/pcb-defect-detection-kckiu) (v2) | MIT |
| DeepPCB-5 | [deeppcb-4dhir](https://universe.roboflow.com/tack-hwa-wong-zak5u/deeppcb-4dhir) (v5) | CC BY 4.0 |
| PCB_Defect_Mendeley | [PCB-defect, Data in Brief 2025](https://doi.org/10.1016/j.dib.2025.112296) | Xem tại nguồn |

Ba bộ đầu cùng lấy từ 693 ảnh của mười bo mạch do Đại học Bắc Kinh công bố.
