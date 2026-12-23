<div align="center">

# Nhận dạng lỗi PCB trên dữ liệu đa nguồn

**Bốn bộ dữ liệu, ba thế hệ YOLO, và lỗi nhãn đã giữ chân tất cả**

[![Web demo](https://img.shields.io/badge/Web_demo-pcb--multi--dataset.netlify.app-1c3f9f)](https://pcb-multi-dataset.netlify.app)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11n-0B23A9)
![ONNX](https://img.shields.io/badge/ONNX_Runtime-Web-005CED?logo=onnx&logoColor=white)
![Tests](https://img.shields.io/badge/Ki%E1%BB%83m_th%E1%BB%AD-43_%C4%91%E1%BA%A1t-2EA44F)

[**Mở web demo**](https://pcb-multi-dataset.netlify.app) · [Kết quả](#kết-quả) · [Kiểm toán dữ liệu](docs/KIEM_TOAN_DU_LIEU.md) · [Chạy lại](#chạy-lại) · [Bài giữa kỳ](docs/BAI_GIUA_KY.md)

</div>

![Nhãn gốc lệch khỏi lỗi, nhãn đã sửa nằm đúng chỗ](docs/figures/label_repair.jpg)

Dự án phát hiện và phân loại sáu loại lỗi trên ảnh bo mạch in (PCB). Bài giữa kỳ môn Học sâu đã gộp bốn bộ dữ liệu, huấn luyện YOLOv8m, YOLO11x và YOLO26m, và dừng ở mAP@50 = 0,80. Phiên bản này tìm ra vì sao, sửa nguyên nhân, rồi đưa kết quả lên web.

## Ba phát hiện

1. **Nhãn nằm sai chỗ.** 91% ảnh của PKU_Dataset và 44% ảnh của HRIPCB-3 có khung lệch khỏi lỗi: ảnh bị xoay mà nhãn không xoay theo. 22% khung trong tập validation cũ bị như vậy, nên các dự đoán đúng chỉ có thể đạt recall tối đa 78%. YOLO26m đã đạt 73,4%.
2. **Bốn bộ dữ liệu chỉ có hai nguồn ảnh.** HRIPCB-3, PKU_Dataset và PCB-Defect-Detection-2 cùng lấy từ 693 tấm ảnh của mười bo mạch. Chia tập ngẫu nhiên khiến 89% ảnh validation có ảnh cùng gốc trong tập huấn luyện.
3. **Mô hình chỉ dùng được trên loại ảnh nó từng học.** Học từ ảnh cả bo rồi thử trên ảnh đen trắng, mAP@50 gần bằng 0. Trên bo nền vàng của một bộ dữ liệu ngoài, cả bốn mô hình đầu đều trượt. Học thêm từ 161 ảnh của loại bo đó đưa mAP@50 từ 0,00 lên 0,62.

Cách kiểm chứng từng điều nằm trong [báo cáo kiểm toán dữ liệu](docs/KIEM_TOAN_DU_LIEU.md).

## Kết quả

### Sửa nhãn

Hai mô hình YOLO11n giống hệt nhau, học trên cùng 2.200 ảnh, chỉ khác nhãn. Cả hai được chấm trên 2.160 ảnh cắt từ hai bo mạch chưa từng thấy, với nhãn đã sửa.

| Học từ | Precision | Recall | mAP@50 | mAP@50-95 |
|---|:--:|:--:|:--:|:--:|
| Nhãn gốc | 0,758 | 0,429 | 0,514 | 0,189 |
| **Nhãn đã sửa** | **0,621** | **0,831** | **0,794** | **0,336** |

Recall gần gấp đôi, còn precision ở ngưỡng 25% lại giảm: mô hình học nhãn đúng báo nhiều hơn hẳn, và phần báo thêm có cả báo nhầm. Tính trên mọi ngưỡng, mAP vẫn cao hơn ở cả sáu lớp.

![mAP@50 từng lớp trước và sau khi sửa nhãn](docs/figures/ablation.png)

### Đánh giá chéo

Mỗi hàng là một mô hình, mỗi cột là một loại ảnh kiểm tra. Bo dùng để kiểm tra không xuất hiện lúc học. Cột cuối là bo nền vàng của PCB_Defect_Mendeley, loại bo mà ba bộ kia không có.

![Ma trận đánh giá chéo](docs/figures/cross_matrix.png)

So với từng mô hình chuyên, mô hình học cả ba loại ảnh thua 0,03 trên ảnh cả bo, thua 0,05 trên ảnh cận cảnh và hơn 0,04 trên ảnh đen trắng.

![Dự đoán của mô hình trên bốn loại ảnh](docs/figures/predictions.jpg)

### Gặp loại bo lạ

PCB_Defect_Mendeley chụp bo nền vàng, mạch đồng để trần, khác hẳn dữ liệu đã học. Cả bốn mô hình đầu gần như không tìm được lỗi nào: mô hình học ba loại ảnh đạt 0,000.

Cho mô hình đó học thêm 6 epoch, gồm 161 ảnh bo vàng (cắt thành 1.100 ô) trộn với 1.500 ảnh cũ để không quên bài, mất 17 phút trên 2 nhân CPU. mAP@50 trên bo vàng lên **0,616**, còn điểm trên ba loại ảnh cũ giảm nhiều nhất 0,03. Các mẫu bo dùng để kiểm tra không có trong tập huấn luyện.

Một lớp vẫn yếu là đồng dư, chỉ đạt 0,12. Trên bộ này, đồng dư là những dải dài và mảnh (dài gấp 7 lần bề rộng), và mô hình bỏ sót 33 trên 53 dải.

![Cùng một bo nền vàng, trước và sau khi học thêm](docs/figures/adaptation.jpg)

<details>
<summary><b>Mô hình <code>adapted</code> theo từng lớp</b></summary>

mAP@50 trên từng loại ảnh kiểm tra:

| Lớp | Ảnh cả bo | Ảnh cận cảnh | Ảnh đen trắng | Bo nền vàng |
|---|:--:|:--:|:--:|:--:|
| `missing_hole` | 0,914 | 1,000 | 0,881 | 0,748 |
| `mouse_bite` | 0,753 | 0,933 | 0,655 | 0,580 |
| `open_circuit` | 0,848 | 0,959 | 0,768 | 0,833 |
| `short` | 0,833 | 0,453 | 0,700 | 0,737 |
| `spur` | 0,792 | 0,865 | 0,621 | 0,679 |
| `spurious_copper` | 0,330 | 0,865 | 0,850 | 0,120 |

</details>

> Precision và recall tính ở ngưỡng tin cậy 25%, IoU 0,5. Các số này **không so trực tiếp được** với bảng của bài giữa kỳ: tập kiểm tra, nhãn và cách chia đều đã khác.

## Web demo

**https://pcb-multi-dataset.netlify.app**

- Xem khung nhãn lệch chạy về đúng chỗ trên bốn bo mạch thật.
- Soi lỗi trên ảnh mẫu hoặc ảnh của bạn. Mô hình chạy ngay trong trình duyệt bằng ONNX Runtime Web, ảnh không gửi đi đâu.
- So năm mô hình trên cùng một ảnh để thấy mỗi mô hình chỉ giỏi loại ảnh nó từng học.
- Đọc ma trận đánh giá chéo và biểu đồ tương tác.

Chạy trên máy: `python -m http.server -d web 8000`, rồi mở http://localhost:8000.

## Chạy lại

**Chỉ nhận dạng**, không cần PyTorch:

```bash
pip install -e .
python -m pcbyolo.detector web/samples/bo-thieu-lo.jpg --out ket_qua.jpg
```

```python
from PIL import Image
from pcbyolo.detector import Detector

detector = Detector("web/models/adapted.onnx")
for d in detector(Image.open("anh_pcb.jpg"), conf=0.25, mode="board"):   # "closeup" nếu ảnh chụp cận cảnh
    print(d.name, round(d.score, 2), d.box)
```

**Toàn bộ quy trình.** Tải dữ liệu theo [`data/README.md`](data/README.md), rồi:

```bash
pip install -e ".[train,figures]"
python -m pcbyolo.repair  --raw PCB_DATASET_YOLO --out data/fixed                       # sửa nhãn
python -m pcbyolo.audit   --final FINAL_DATASET --raw PCB_DATASET_YOLO --fixed data/fixed
python -m pcbyolo.dataset --raw PCB_DATASET_YOLO --fixed data/fixed --out data/clean    # chia theo bo mạch
python -m pcbyolo.train   --data data/clean/boards.yaml --name boards --epochs 10       # lặp lại cho từng .yaml
python -m pcbyolo.report  --clean data/clean --audit results/audit.json                 # xuất ONNX, đánh giá chéo
python -m pcbyolo.figures
```

Mô hình `merged` được khởi tạo từ `boards`, còn `adapted` từ `merged`: thêm `--weights runs/<tên>/weights/best.pt`. Số epoch từng mô hình có trong bảng bên dưới. Có GPU thì nên thử `--weights yolo26m.pt --imgsz 640`. Các mô hình trong repo được huấn luyện trên 2 nhân CPU.

**Kiểm thử**

```bash
pip install -e ".[test]" && pytest
npm install --no-save onnxruntime-web && node --test tests/detector.test.mjs
```

## Cách làm

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/pipeline-dark.png">
  <img src="docs/figures/pipeline.png" alt="Sáu bước: truy nguồn, sửa nhãn, chia theo bo, huấn luyện, đánh giá chéo, web demo">
</picture>

| Mô hình | Học từ | Ảnh | Epoch |
|---|---|--:|--:|
| `adapted` | Cả ba loại, thêm bo nền vàng | 2.600 | 6 |
| `merged` | Cả ba loại ảnh | 6.057 | 10 |
| `boards` | Ảnh cả bo | 2.200 | 10 |
| `tiles` | Ảnh cận cảnh | 1.957 | 7 |
| `deeppcb` | Ảnh đen trắng | 1.900 | 7 |
| `boards_original_labels` | Ảnh cả bo, nhãn gốc (đối chứng) | 2.200 | 10 |

Mọi mô hình là YOLO11n (2,6 triệu tham số), ảnh vào 320 px. Lỗi PCB rất nhỏ so với cả bo, nên ảnh cả bo được quét bằng các ô chồng nhau rồi gộp bằng NMS. Chi tiết trong [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

## Cấu trúc

```text
├── src/pcbyolo/
│   ├── repair.py       # phát hiện và sửa nhãn lệch
│   ├── lineage.py      # truy ảnh về bo mạch gốc
│   ├── audit.py        # đo rò rỉ và nhãn sai trong bộ gộp cũ
│   ├── designs.py      # gom ảnh theo mẫu bo
│   ├── dataset.py      # dựng dữ liệu sạch, chia theo bo
│   ├── train.py        # huấn luyện
│   ├── detector.py     # suy luận ONNX, quét từng ô
│   ├── evaluate.py     # AP, precision, recall
│   ├── report.py       # xuất mô hình, đánh giá chéo
│   ├── figures.py      # hình trong docs/figures
│   └── webassets.py    # ảnh mẫu cho web
├── web/                # web demo và 5 mô hình ONNX
├── weights/            # trọng số PyTorch
├── tests/              # kiểm thử Python và JavaScript
├── data/               # hướng dẫn tải dữ liệu, nhãn đã sửa
├── docs/               # kiểm toán dữ liệu, thẻ mô hình, bài giữa kỳ
├── notebooks/          # notebook gốc của bài giữa kỳ
├── results/            # log và biểu đồ gốc, kết quả kiểm toán
├── report/             # báo cáo giữa kỳ (PDF, DOCX)
└── requirements.txt    # thư viện cho các notebook giữa kỳ
```

## Hạn chế

- Mô hình là bản nhỏ nhất (YOLO11n), ảnh 320 px, 6–10 epoch trên CPU. Chưa huấn luyện lại YOLO26m trên dữ liệu đã sửa, nên chưa biết mức cao nhất đạt được.
- Ảnh cả bo chỉ được kiểm tra trên 2 trong 10 bo mạch. Kết quả trên bo khác có thể lệch đi.
- Trên bo nền vàng, khoảng một nửa cảnh báo ở ngưỡng 25% là báo nhầm. Lớp đồng dư yếu trên cả ảnh cả bo (0,47 với mô hình `boards`) lẫn bo vàng (0,12).
- Trên ảnh cận cảnh, lớp chập mạch chỉ đạt 0,45 với mô hình `adapted` vì báo nhầm nhiều. 87% số báo nhầm đó nằm sát mép ảnh, nơi chân linh kiện bị cắt ngang nên trông như cầu nối giữa hai đường mạch.
- Mô hình `merged` khởi tạo từ `boards`, còn `adapted` khởi tạo từ `merged`, nên hai mô hình này được học lâu hơn các mô hình chuyên. Bảng đánh giá chéo cho biết mô hình nào dùng được ở đâu, không phải so sánh trong điều kiện như nhau.
- Gặp loại bo khác nữa thì vẫn cần học thêm, như đã thấy với bo nền vàng.

## Nhóm thực hiện

Nhóm 8, lớp DHKHMT19A, Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp TP. Hồ Chí Minh (IUH): Huỳnh Quốc Anh, Trần Quang Hưng, Nguyễn Lê Nguyên Khánh. Giảng viên hướng dẫn: TS. Đặng Thị Phúc.

## Dữ liệu và giấy phép

Ảnh thuộc về tác giả từng bộ dữ liệu, xem [`data/README.md`](data/README.md). Ultralytics YOLO dùng giấy phép AGPL-3.0, áp dụng cho cả trọng số huấn luyện từ đó. ONNX Runtime Web dùng giấy phép MIT, phông Archivo dùng SIL OFL 1.1.

1. W. Huang, P. Wei, "A PCB Dataset for Defects Detection and Classification", [arXiv:1901.08204](https://arxiv.org/abs/1901.08204), 2019 (HRIPCB).
2. S. Tang, F. He, X. Huang, J. Yang, "Online PCB Defect Detector On A New PCB Defect Dataset", [arXiv:1902.06197](https://arxiv.org/abs/1902.06197), 2019 (DeepPCB).
3. "PCB-defect: An annotated dataset for surface defect detection in printed circuit boards", *Data in Brief*, 2025, [doi:10.1016/j.dib.2025.112296](https://doi.org/10.1016/j.dib.2025.112296) (PCB_Defect_Mendeley).
4. Ultralytics, [YOLO Documentation](https://docs.ultralytics.com).
