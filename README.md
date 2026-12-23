<div align="center">

# 🔍 Nhận dạng lỗi trên bảng mạch điện tử (PCB) bằng YOLO

**Phát hiện và phân loại 6 loại lỗi PCB trên dữ liệu đa nguồn với YOLOv8, YOLO11 và YOLO26**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.32+-0B23A9)
![Kaggle](https://img.shields.io/badge/Kaggle-Tesla_T4-20BEFF?logo=kaggle&logoColor=white)
![Images](https://img.shields.io/badge/D%E1%BB%AF_li%E1%BB%87u-15.694_%E1%BA%A3nh-2EA44F)

Báo cáo giữa kỳ môn **Học sâu** · Nhóm 8 · Lớp DHKHMT19A<br>
Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp TP. Hồ Chí Minh (IUH)

[Kết quả](#-kết-quả) · [Dữ liệu](#-dữ-liệu) · [Cách chạy](#-cách-chạy) · [Báo cáo PDF](report/Nhom8_BaoCaoGiuaKy.pdf)

</div>

<table>
  <tr>
    <td width="50%"><img src="assets/deeppcb_ground_truth.jpg" alt="Nhãn gốc trên ảnh DeepPCB"></td>
    <td width="50%"><img src="assets/deeppcb_predictions.jpg" alt="Dự đoán của mô hình trên cùng các ảnh"></td>
  </tr>
  <tr>
    <td align="center"><b>Nhãn gốc</b></td>
    <td align="center"><b>Mô hình dự đoán</b> (kèm độ tin cậy)</td>
  </tr>
</table>

<p align="center"><i>Ảnh minh họa lấy từ lần huấn luyện riêng trên DeepPCB-5.</i></p>

## 📖 Giới thiệu

Lỗi phát sinh khi sản xuất bo mạch in như thiếu lỗ, đứt mạch hay chập mạch ảnh hưởng trực tiếp đến hoạt động của thiết bị. Kiểm tra bằng mắt thì tốn thời gian và phụ thuộc vào kinh nghiệm. Dự án xây dựng mô hình phát hiện đối tượng: đầu vào là ảnh PCB, đầu ra là **vị trí** (bounding box) và **loại lỗi**.

Nhóm gộp bốn bộ dữ liệu công khai, chuẩn hóa về cùng 6 lớp, rồi so sánh ba thế hệ YOLO khi huấn luyện trên từng bộ và trên bộ gộp.

**Kết quả chính:** YOLO26m đạt **mAP@50 = 0,800** trên tập validation của bộ gộp, cao nhất trong ba mô hình và cũng có ít tham số nhất (20,4 triệu).

### Sáu loại lỗi

| ID | Lớp | Ý nghĩa |
|:--:|---|---|
| 0 | `missing_hole` | Thiếu lỗ |
| 1 | `mouse_bite` | Răng cưa (mép đường mạch bị khuyết) |
| 2 | `open_circuit` | Đứt mạch |
| 3 | `short` | Chập mạch |
| 4 | `spur` | Gai nhọn |
| 5 | `spurious_copper` | Đồng dư |

## 🔄 Quy trình

```mermaid
flowchart LR
    A[4 bộ dữ liệu<br>từ Roboflow] --> B[Chuẩn hóa nhãn<br>về 6 lớp]
    B --> C[Làm sạch<br>bỏ 381 ảnh nhãn rỗng]
    C --> D[Cân bằng và tăng cường<br>DeepPCB-5: 3.600 → 6.105 ảnh]
    D --> E[Gộp và chia<br>70 / 20 / 10]
    E --> F[Huấn luyện<br>YOLOv8m · YOLO11x · YOLO26m]
    F --> G[Đánh giá<br>P · R · mAP]
```

## 📊 Kết quả

### So sánh ba mô hình trên bộ gộp

Tập validation gồm 3.138 ảnh, 13.456 lỗi:

| Mô hình | Precision | Recall | mAP@50 | mAP@50-95 | Tham số | GFLOPs |
|---|:--:|:--:|:--:|:--:|:--:|:--:|
| YOLOv8m | – | – | 0,786 | – | 25,8 M | 78,7 |
| YOLO11x | 0,851 | 0,701 | 0,750 | 0,445 | 56,8 M | 194,4 |
| 🏆 **YOLO26m** | **0,918** | **0,734** | **0,800** | **0,496** | **20,4 M** | **67,9** |

Trên tập test (1.571 ảnh, 6.823 lỗi), YOLO11x đạt P = 0,868, R = 0,709, mAP@50 = 0,758 và mAP@50-95 = 0,451.

> Dấu "–" là chỉ số không được lưu lại. Kết quả trên tập test của YOLOv8m và YOLO26m cũng chưa được lưu. Ba mô hình dùng cấu hình huấn luyện khác nhau (xem [bảng cấu hình](#cấu-hình-huấn-luyện)), nên bảng này so sánh ba lần huấn luyện cụ thể, không phải so sánh thuần kiến trúc.

### YOLO26m theo từng lớp

| Lớp | Precision | Recall | mAP@50 | mAP@50-95 |
|---|:--:|:--:|:--:|:--:|
| `missing_hole` | 0,900 | 0,702 | 0,769 | 0,493 |
| `mouse_bite` | 0,927 | 0,753 | 0,821 | 0,495 |
| `open_circuit` | 0,936 | 0,775 | 0,819 | 0,491 |
| `short` | 0,899 | 0,747 | 0,820 | 0,483 |
| `spur` | 0,924 | 0,716 | 0,779 | 0,479 |
| `spurious_copper` | 0,924 | 0,711 | 0,790 | 0,538 |

<table>
  <tr>
    <td width="50%"><img src="assets/yolo26_pr_curve.png" alt="Đường cong Precision-Recall của YOLO26m"></td>
    <td width="50%"><img src="assets/yolo26_confusion_matrix.png" alt="Ma trận nhầm lẫn của YOLO26m"></td>
  </tr>
  <tr>
    <td align="center">Đường cong Precision–Recall</td>
    <td align="center">Ma trận nhầm lẫn</td>
  </tr>
</table>

Mô hình hiếm khi nhầm loại lỗi này với loại khác. Sai sót chủ yếu là **bỏ sót**: lỗi thật bị xem là nền (hàng `background`), khớp với việc recall thấp hơn precision. F1 cao nhất là 0,82 tại ngưỡng tin cậy khoảng 0,29.

<details>
<summary><b>Quá trình huấn luyện YOLO26m (55 epoch)</b></summary>
<br>
<img src="assets/yolo26_training_curves.png" alt="Loss và chỉ số theo epoch của YOLO26m">
</details>

<details>
<summary><b>Biểu đồ của YOLOv8m</b></summary>
<br>
<img src="assets/yolov8_training_curves.png" alt="Loss và chỉ số theo epoch của YOLOv8m">
<img src="assets/yolov8_pr_curve.png" alt="Đường cong Precision-Recall của YOLOv8m">
<img src="assets/yolov8_confusion_matrix.png" alt="Ma trận nhầm lẫn của YOLOv8m">
</details>

### Huấn luyện riêng trên từng bộ

mAP@50 trên tập validation của chính bộ đó (tối đa 30 epoch; riêng DeepPCB-5 là 6 epoch với YOLOv8m và 20 epoch với YOLO26m):

| Bộ dữ liệu | YOLOv8m | YOLO26m |
|---|:--:|:--:|
| PCB-Defect-Detection-2 | 0,992 | **0,993** |
| DeepPCB-5 | 0,935 | **0,985** |
| HRIPCB-3 | **0,586** | 0,569 |
| PKU_Dataset | **0,037** | 0,031 |

<p align="center"><img src="assets/yolo26_per_dataset_map50.png" width="75%" alt="mAP50 theo epoch trên bốn bộ dữ liệu"></p>

Độ khó giữa các bộ chênh lệch rất lớn: hai bộ gần như đạt tối đa, HRIPCB-3 dừng ở khoảng 0,57–0,59, còn PKU_Dataset hầu như không học được.

## 🗂 Dữ liệu

| Bộ dữ liệu | Ảnh gốc | Xử lý | Ảnh đưa vào bộ gộp |
|---|--:|---|--:|
| PKU_Dataset | 3.326 | – | 3.326 |
| DeepPCB-5 | 3.600 | Nhân bản 1.269 ảnh để cân bằng lớp, tăng cường thêm 1.236 | 6.105 |
| HRIPCB-3 | 1.386 | – | 1.386 |
| PCB-Defect-Detection-2 | 5.258 | Bỏ 381 ảnh nhãn rỗng | 4.877 |
| **Tổng** | **13.570** | | **15.694** |

PCB_Defect_Mendeley (230 ảnh) được giữ riêng, không đưa vào bộ gộp.

| Tập | Ảnh | Số lỗi |
|---|--:|--:|
| Train | 10.985 | 47.260 |
| Validation | 3.138 | 13.456 |
| Test | 1.571 | 6.823 |
| **Tổng** | **15.694** | **67.539** |

<p align="center"><img src="assets/class_distribution.png" width="80%" alt="Phân bố số lỗi theo lớp ở ba tập train, validation và test"></p>

<details>
<summary><b>Xem ảnh mẫu của bốn bộ dữ liệu</b></summary>
<br>
<img src="assets/data_samples.jpg" alt="Ảnh mẫu kèm bounding box của bốn bộ dữ liệu">
</details>

**Tăng cường dữ liệu:** sau bước nhân bản để cân bằng, DeepPCB-5 được bổ sung ảnh cho hai lớp ít mẫu (`missing_hole`, `spurious_copper`) bằng Albumentations: lật ngang, xoay ±10°, đổi độ sáng và tương phản. Khi huấn luyện, Ultralytics áp dụng thêm mosaic, HSV, scale, translate và lật ngang.

👉 **Tải dữ liệu:** [Kaggle – pcb-detection-final](https://www.kaggle.com/datasets/20c4a011570a7ab3c67879d361832d2eb299e0bc4f520c5abf4431f361a87656) (khoảng 1,6 GB). Nguồn gốc và giấy phép từng bộ nằm trong [`data/README.md`](data/README.md).

## 🚀 Cách chạy

### Trên Kaggle (môi trường nhóm đã dùng)

1. Tạo notebook mới, bật GPU T4 và thêm bộ dữ liệu ở trên vào phần *Input*.
2. Tải lên một notebook trong [`notebooks/`](notebooks).
3. Sửa đường dẫn dữ liệu (`CFG.ROOT` hoặc `target_yaml`) cho khớp với thư mục `FINAL_DATASET` trong `/kaggle/input`.
4. Chạy lần lượt các cell.

### Trên máy cá nhân

```bash
pip install -r requirements.txt
```

Giải nén dữ liệu, sửa `path` trong [`data/data.yaml`](data/data.yaml), rồi huấn luyện:

```python
from ultralytics import YOLO

model = YOLO("yolo26m.pt")
model.train(data="data/data.yaml", epochs=55, imgsz=512, batch=8, seed=42, patience=25)
model.val(data="data/data.yaml", split="test", imgsz=512)
```

Dự đoán trên ảnh mới, thay đường dẫn bằng tệp `best.pt` vừa huấn luyện:

```python
model = YOLO("duong/dan/toi/best.pt")
model.predict("anh_pcb.jpg", conf=0.29, save=True)
```

Trọng số đã huấn luyện không kèm trong repo.

### Khóa API

`Download_Data.ipynb` cần khóa Roboflow và Kaggle. Notebook đọc từ biến môi trường `ROBOFLOW_API_KEY` và `KAGGLE_API_TOKEN`; nếu chưa có, notebook sẽ hỏi khi chạy.

### Cấu hình huấn luyện

| | YOLOv8m | YOLO11x | YOLO26m |
|---|:--:|:--:|:--:|
| Trọng số khởi tạo | `yolov8m.pt` | `yolo11x.pt` | `yolo26m.pt` |
| Epoch | 50 | 50 | 55 |
| Kích thước ảnh | 640 | 640 | 512 |
| Batch | 16 | 8 | 8 |
| Notebook | [`yolov8.ipynb`](notebooks/yolov8.ipynb) | [`yolov11.ipynb`](notebooks/yolov11.ipynb) | [`yolov26.ipynb`](notebooks/yolov26.ipynb) |

Tất cả chạy trên một GPU Tesla T4 16 GB. YOLO26m mất khoảng 5,7 giờ cho 55 epoch.

## 📁 Cấu trúc thư mục

```text
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── Download_Data.ipynb        # Tải dữ liệu, chuẩn hóa nhãn
│   ├── Check_Data.ipynb           # Kiểm tra, làm sạch, tăng cường, gộp và chia tập
│   ├── yolov8.ipynb               # Huấn luyện YOLOv8m
│   ├── yolov11.ipynb              # Huấn luyện YOLO11x và huấn luyện riêng từng bộ
│   └── yolov26.ipynb              # Huấn luyện YOLO26m
├── data/                          # Cấu hình và hướng dẫn tải dữ liệu
├── results/                       # Log và biểu đồ gốc của từng mô hình
├── report/                        # Báo cáo (PDF, DOCX)
└── assets/                        # Hình dùng trong README
```

> `results/results_yolov11.csv` và các biểu đồ trong `results/results_yolov11.docx` thuộc lần huấn luyện riêng trên DeepPCB-5 (13 epoch), không phải trên bộ gộp. Kết quả của YOLO11x trên bộ gộp nằm trong `notebooks/yolov11.ipynb`.

## ⚠️ Hạn chế và hướng phát triển

- **Bỏ sót lỗi nhỏ.** Recall trên bộ gộp cao nhất mới đạt 0,734. Hướng thử tiếp: tăng độ phân giải đầu vào, huấn luyện đa tỷ lệ.
- **Chia tập sau khi tăng cường.** Ảnh được nhân bản, tăng cường và gộp trước rồi mới chia ngẫu nhiên, nên các bản sao hoặc biến thể của cùng một ảnh gốc có thể nằm ở cả train lẫn validation/test. Chỉ số trên bộ gộp vì vậy có thể cao hơn thực tế. Cần chia theo ảnh gốc trước khi tăng cường.
- **PKU_Dataset.** mAP@50 dưới 0,04 ngay trên tập validation của chính nó là bất thường, cần kiểm tra lại ảnh và nhãn của bộ này.
- **Chưa kiểm thử chéo và độc lập.** Nhóm chưa có số liệu khi huấn luyện trên bộ này rồi đánh giá trên bộ khác, cũng như trên PCB_Defect_Mendeley.

## 👥 Nhóm thực hiện

| Thành viên |
|---|
| Huỳnh Quốc Anh |
| Trần Quang Hưng |
| Nguyễn Lê Nguyên Khánh |

**Giảng viên hướng dẫn:** TS. Đặng Thị Phúc

## 📚 Tài liệu tham khảo

1. J. Redmon, S. Divvala, R. Girshick, A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection", CVPR, 2016.
2. Ultralytics, [YOLO Documentation](https://docs.ultralytics.com).
3. S. Tang và cộng sự, [DeepPCB](https://github.com/tangsanli5201/DeepPCB), GitHub.
