# Dữ liệu

Bộ dữ liệu nặng khoảng 1,6 GB (vượt giới hạn 100 MB mỗi tệp của GitHub) nên không nằm trong repo.

**Tải tại Kaggle:** [pcb-detection-final](https://www.kaggle.com/datasets/20c4a011570a7ab3c67879d361832d2eb299e0bc4f520c5abf4431f361a87656)

## Cấu trúc sau khi giải nén

```text
FINAL_DATASET/                 # Bộ gộp, dùng để huấn luyện chính
├── train/{images,labels}      # 10.985 ảnh
├── valid/{images,labels}      #  3.138 ảnh
├── test/{images,labels}       #  1.571 ảnh
└── data.yaml
PCB_DATASET_YOLO/              # Từng bộ nguồn, nhãn đã chuẩn hóa về 6 lớp
├── DeepPCB-5/
├── HRIPCB-3/
├── PCB-Defect-Detection-2/
├── PCB_Defect_Mendeley/
└── PKU_Dataset/
```

## Nguồn gốc và giấy phép

| Bộ dữ liệu | Nguồn | Giấy phép ghi tại nguồn |
|---|---|---|
| PKU_Dataset | [pcb-defects-detection-anddl](https://universe.roboflow.com/jr-mqqnk/pcb-defects-detection-anddl) (v1) | Public Domain |
| DeepPCB-5 | [deeppcb-4dhir](https://universe.roboflow.com/tack-hwa-wong-zak5u/deeppcb-4dhir) (v5) | CC BY 4.0 |
| HRIPCB-3 | [hripcb](https://universe.roboflow.com/ma007/hripcb) (v3) | CC BY 4.0 |
| PCB-Defect-Detection-2 | [pcb-defect-detection-kckiu](https://universe.roboflow.com/medo-xz5ai/pcb-defect-detection-kckiu) (v2) | MIT |
| PCB_Defect_Mendeley | Mendeley Data, tải thủ công | Xem tại nguồn |

## Định dạng nhãn YOLO

Mỗi ảnh có một tệp `.txt` cùng tên, mỗi dòng là một lỗi, tọa độ chuẩn hóa về khoảng 0–1:

```text
<class_id> <x_center> <y_center> <width> <height>
```
