<div align="center">

# Nhận dạng lỗi PCB trên dữ liệu đa nguồn

**Tìm lỗi bo mạch in ngay trong trình duyệt, và câu chuyện về lỗi nhãn đã giữ chân ba thế hệ YOLO**

[![Web demo](https://img.shields.io/badge/Web_demo-m%E1%BB%9F_ngay-1c3f9f)](https://khanhnlenguyen.github.io/pcb-multi-dataset-yolo/web/)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11n-0B23A9)
![ONNX](https://img.shields.io/badge/ONNX_Runtime-Web-005CED?logo=onnx&logoColor=white)
![Tests](https://img.shields.io/badge/Ki%E1%BB%83m_th%E1%BB%AD-63_%C4%91%E1%BA%A1t-2EA44F)
[![Giấy phép AGPL-3.0](https://img.shields.io/badge/Gi%E1%BA%A5y_ph%C3%A9p-AGPL--3.0-6E40C9)](LICENSE)

[**Mở web demo**](https://khanhnlenguyen.github.io/pcb-multi-dataset-yolo/web/) · [Cách làm](#cách-làm) · [Kết quả](#kết-quả) · [Kiểm toán dữ liệu](docs/KIEM_TOAN_DU_LIEU.md) · [Chạy lại](#chạy-lại) · [Bài giữa kỳ](docs/BAI_GIUA_KY.md)

</div>

[![Bàn kiểm tra trên web: quét bo mạch, phóng tới từng lỗi, so với bo chuẩn](docs/figures/demo.webp)](https://khanhnlenguyen.github.io/pcb-multi-dataset-yolo/web/)

Dự án phát hiện và phân loại sáu loại lỗi trên ảnh bo mạch in (PCB). Bài giữa kỳ môn Học sâu đã gộp bốn bộ dữ liệu, huấn luyện YOLOv8m, YOLO11x và YOLO26m, và dừng ở mAP@50 = 0,80. Phiên bản này tìm ra vì sao, sửa nguyên nhân, rồi đưa kết quả lên web.

## Cách làm

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/method-dark.svg">
  <img src="docs/figures/method.svg" alt="Sáu bước: gộp bốn bộ dữ liệu, sửa nhãn lệch, chia theo bo mạch, cắt ô 320 pixel, huấn luyện YOLO11n, gộp ô và chỉ ra lỗi" width="100%">
</picture>

Mọi hình trong sơ đồ lấy từ dữ liệu và mô hình của dự án: khung đỏ là nhãn gốc đã tải về, ba lớp xanh là phản ứng của mạng với đúng ô ảnh bên dưới, cột đỏ là kết quả mô hình trả ra.

## Sáu loại lỗi, bốn loại ảnh

![Mỗi cột là một loại lỗi, mỗi hàng là một loại ảnh](docs/figures/defects.jpg)

Cùng một loại lỗi nhưng trông rất khác nhau trên bốn loại ảnh. Đây là lý do mô hình học ở bộ này thường trượt ở bộ kia.

## Ba phát hiện

![Nhãn gốc lệch khỏi lỗi, nhãn đã sửa nằm đúng chỗ](docs/figures/label_repair.jpg)

1. **Nhãn nằm sai chỗ.** 91% ảnh của PKU_Dataset và 44% ảnh của HRIPCB-3 có khung lệch khỏi lỗi: ảnh bị xoay mà nhãn không xoay theo. 22% khung trong tập validation cũ bị như vậy, nên các dự đoán đúng chỉ có thể đạt recall tối đa 78%. YOLO26m đã đạt 73,4%.
2. **Bốn bộ dữ liệu chỉ có hai nguồn ảnh.** HRIPCB-3, PKU_Dataset và PCB-Defect-Detection-2 cùng lấy từ 693 tấm ảnh của mười bo mạch. Chia tập ngẫu nhiên khiến 89% ảnh validation có ảnh cùng gốc trong tập huấn luyện.
3. **Mô hình chỉ dùng được trên loại ảnh nó từng học.** Học từ ảnh cả bo rồi thử trên ảnh đen trắng, mAP@50 gần bằng 0. Trên bo nền vàng của một bộ dữ liệu ngoài, cả bốn mô hình đầu đều trượt. Học thêm từ 161 ảnh của loại bo đó đưa mAP@50 từ 0,00 lên 0,61.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/lineage-dark.svg">
  <img src="docs/figures/lineage.svg" alt="Dòng ảnh từ hai nguồn gốc qua bốn bộ dữ liệu, phần đỏ là ảnh có nhãn lệch" width="100%">
</picture>

Ảnh nào mô hình thấy giống nhau thì nằm gần nhau trong hình dưới. 600 ảnh tách thành bốn đảo riêng, đúng theo bốn loại ảnh:

![600 ảnh xếp theo cách mô hình nhìn chúng](docs/figures/datamap.jpg)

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

Cho mô hình đó học thêm 6 epoch, gồm 161 ảnh bo vàng (cắt thành 1.100 ô) trộn với 1.500 ảnh cũ để không quên bài, mất 17 phút trên 2 nhân CPU. mAP@50 trên bo vàng lên **0,614**, còn điểm trên ba loại ảnh cũ giảm nhiều nhất 0,03. Các mẫu bo dùng để kiểm tra không có trong tập huấn luyện.

Lớp đồng dư vẫn rất yếu, chỉ đạt 0,11. Mô hình cuối bên dưới nâng lớp này lên 0,65.

![Sáu mô hình cùng soi một bo nền vàng](docs/figures/web_six.jpg)

Khung xanh là báo đúng, đỏ là báo nhầm, nét đứt là lỗi bị bỏ sót.

### Bản cuối

Mô hình `final` học từ cả bốn loại ảnh, khoảng 2 giờ trên 2 nhân CPU. Có bốn thay đổi so với bản trước:

- **Sửa lỗi khi cắt ảnh.** 273 trên 549 mảnh đồng dư nhìn thấy được trong dữ liệu bo vàng đã bị bỏ nhãn, nên mô hình bị dạy là lờ chúng đi.
- **Học lại chỗ hay nhầm.** 717 ô không có lỗi mà bản trước báo nhầm được đưa vào tập huấn luyện.
- **Nối khung và ngưỡng riêng.** Lỗi bị hai ô quét cắt đôi được nối lại; mỗi loại lỗi có ngưỡng riêng, chọn trên tập valid.
- **Soi kỹ.** Nhìn ảnh ở bốn chiều lật rồi bỏ phiếu, chậm gấp bốn.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/inference-dark.svg">
  <img src="docs/figures/inference.svg" alt="Quét ô chồng nhau, nối lỗi bị cắt đôi, nhìn bốn chiều rồi bỏ phiếu" width="100%">
</picture>

| mAP@50 trên | Bản trước (`adapted`) | `final` | `final`, soi kỹ |
|---|:--:|:--:|:--:|
| Ảnh cả bo | 0,745 | 0,776 | **0,849** |
| Ảnh cận cảnh | 0,846 | 0,869 | **0,896** |
| Ảnh đen trắng | 0,746 | 0,784 | **0,831** |
| Bo nền vàng | 0,614 | 0,782 | **0,814** |

![Một bo nền vàng chưa từng thấy lúc học, mô hình tìm được cả bảy lỗi](docs/figures/board.jpg)

Bo này thuộc tập kiểm tra và là một ca làm tốt: tìm được cả bảy lỗi, không báo nhầm. Mức trung bình nằm trong các bảng.

Khi dùng như trên web, tức là soi nguyên 240 tấm ảnh cả bo có 1.124 lỗi (trung bình sáu loại lỗi):

| Ảnh nguyên bo HRIPCB | Lỗi tìm được | Cảnh báo đúng | mAP@50 |
|---|:--:|:--:|:--:|
| Bản trước, ngưỡng chung 25% | 82% | 68% | 0,757 |
| `final`, ngưỡng riêng | 83% | 81% | 0,786 |
| `final`, soi kỹ | 86% | 84% | 0,843 |

**Loại lỗi nào còn yếu?** mAP@50 ở chế độ soi kỹ:

<img src="docs/figures/classes.png" alt="mAP@50 từng loại lỗi trên bốn loại ảnh" width="640">

Hai ô nhạt nhất là hai điểm yếu rõ nhất: đồng dư trên ảnh cả bo và chập mạch trên ảnh cận cảnh. Nguyên nhân có trong phần [Hạn chế](#hạn-chế).

<details>
<summary><b>Quá trình học của sáu mô hình</b></summary>

![mAP@50 trên tập valid theo từng epoch](docs/figures/training.png)

mAP@50 trên tập valid của từng mô hình. Mỗi mô hình có tập valid riêng nên chỉ xem được đà học, không so độ cao giữa các ô. Ba mô hình sau học tiếp từ mô hình trước nên bắt đầu ở mức cao.

</details>

<details>
<summary><b>Bảng số của mô hình <code>final</code>, quét nhanh</b></summary>

mAP@50 trên từng loại ảnh kiểm tra:

| Lớp | Ảnh cả bo | Ảnh cận cảnh | Ảnh đen trắng | Bo nền vàng |
|---|:--:|:--:|:--:|:--:|
| `missing_hole` | 0,943 | 1,000 | 0,885 | 0,872 |
| `mouse_bite` | 0,818 | 0,956 | 0,715 | 0,621 |
| `open_circuit` | 0,902 | 0,970 | 0,782 | 0,906 |
| `short` | 0,848 | 0,491 | 0,750 | 0,946 |
| `spur` | 0,810 | 0,882 | 0,719 | 0,822 |
| `spurious_copper` | 0,338 | 0,913 | 0,855 | 0,522 |

</details>

> Precision và recall tính ở IoU 0,5, ngưỡng tin cậy 25% (riêng `final` dùng ngưỡng đã hiệu chỉnh). Các số này **không so trực tiếp được** với bảng của bài giữa kỳ: tập kiểm tra, nhãn và cách chia đều đã khác.

### So với bo chuẩn

Máy kiểm tra quang học ngoài xưởng thường so từng bo với một bo tốt. [`web/golden.mjs`](web/golden.mjs) làm việc đó ngay trong trình duyệt, không cần huấn luyện: khớp hai ảnh kể cả khi bị xoay, chọn kênh màu thấy rõ đường mạch nhất, rồi đánh dấu chỗ khác nhau.

![Khớp hai ảnh, so đường mạch, rồi kiểm tra chéo với mô hình](docs/figures/golden.jpg)

| | Ảnh | Số lỗi tìm được | Chỗ báo thừa mỗi ảnh |
|---|:--:|:--:|:--:|
| Bo xanh HRIPCB bị xoay | 48 | 195 trên 221 | 0,1 |
| Bo vàng thật, mỗi ảnh một tấm bo | 14 | 85 trên 97 | 24,9 |

Kiểm tra chéo rất có ích khi hai ảnh khớp sạch: trên bo xanh, chỉ giữ cảnh báo của mô hình ở chỗ khác bo chuẩn thì tỉ lệ cảnh báo đúng tăng từ 67% lên 94%, đổi lại số lỗi tìm được giảm từ 82% xuống 77%. Lỗi của bộ này được ghép vào cùng một tấm ảnh gốc, nên ngoài thực tế sẽ khó hơn.

Trên bo vàng, mỗi ảnh là một tấm bo thật ăn mòn hơi khác nhau. So ảnh vẫn thấy 85 trên 97 lỗi nhưng báo thừa nhiều, và kiểm tra chéo không giúp mô hình tốt lên.

## Web demo

**https://khanhnlenguyen.github.io/pcb-multi-dataset-yolo/web/**

| Chế độ | Làm được gì |
|---|---|
| **Soi một ảnh** | Tải ảnh lên hoặc chụp bằng máy ảnh. Từng ô được quét ngay trước mắt, bấm vào lỗi để phóng tới và đọc nguyên nhân. In được phiếu kiểm tra, lưu ảnh và bảng CSV |
| **So với bo chuẩn** | Đưa vào một bo tốt và một bo cần soi, trang tự khớp hai ảnh rồi chỉ ra chỗ khác nhau, có kiểm tra chéo với mô hình |
| **Soi cả lô** | Nhiều ảnh một lượt, ra bảng đạt hay cần xem lại |
| **Thi với mô hình** | Năm vòng tìm lỗi tính giờ, bạn và mô hình làm cùng một bài |

<table>
<tr>
<td width="33%"><img src="docs/figures/web_pair.jpg" alt="So bo cần soi với bo chuẩn"></td>
<td width="33%"><img src="docs/figures/web_batch.jpg" alt="Bảng kết quả khi soi cả lô"></td>
<td width="33%"><img src="docs/figures/web_game.jpg" alt="Trò thi tìm lỗi với mô hình"></td>
</tr>
<tr><td align="center">So với bo chuẩn</td><td align="center">Soi cả lô</td><td align="center">Thi với mô hình</td></tr>
</table>

Bên dưới bàn kiểm tra là câu chuyện dữ liệu: xoay bo để thấy nhãn trượt khỏi lỗi, dòng ảnh từ hai nguồn, bản đồ 600 ảnh theo cách mô hình nhìn chúng, và bảng chấm chéo sáu mô hình.

Mọi thứ chạy trong trình duyệt bằng ONNX Runtime Web, ảnh không gửi đi đâu. Mở một lần rồi thì dùng được cả khi mất mạng.

Chạy trên máy: `python -m http.server -d web 8000`, rồi mở http://localhost:8000.

Trang đặt trên GitHub Pages và tự cập nhật mỗi khi nhánh `main` thay đổi.

## Chạy lại

**Chỉ nhận dạng**, không cần PyTorch:

```bash
pip install -e .
python -m pcbyolo.detector web/samples/bo-thieu-lo.jpg --out ket_qua.jpg
```

```python
from PIL import Image
from pcbyolo.detector import Detector

detector = Detector("web/models/final.onnx")
for d in detector(Image.open("anh_pcb.jpg"), mode="board", careful=True):   # mode="closeup" nếu ảnh chụp cận cảnh
    print(d.name, round(d.score, 2), d.box)
```

**Toàn bộ quy trình.** Tải dữ liệu theo [`data/README.md`](data/README.md), rồi:

```bash
pip install -e ".[train,figures]"
python -m pcbyolo.repair  --raw PCB_DATASET_YOLO --out data/fixed                       # sửa nhãn
python -m pcbyolo.audit   --final FINAL_DATASET --raw PCB_DATASET_YOLO --fixed data/fixed
python -m pcbyolo.dataset --raw PCB_DATASET_YOLO --fixed data/fixed --out data/clean    # chia theo bo mạch
python -m pcbyolo.train   --data data/clean/boards.yaml --name boards --epochs 10       # lặp lại cho từng .yaml
python -m pcbyolo.dataset --raw PCB_DATASET_YOLO --fixed data/fixed --out data/clean --miner web/models/adapted.onnx  # bộ của mô hình cuối
python -m pcbyolo.report  --raw PCB_DATASET_YOLO --fixed data/fixed --audit results/audit.json   # xuất ONNX, hiệu chỉnh, đánh giá
python -m pcbyolo.golden_pairs --raw PCB_DATASET_YOLO && node tools/golden_eval.mjs data/golden  # đo cách so với bo chuẩn
python -m pcbyolo.golden_fusion                                                         # kiểm tra chéo với mô hình
python -m pcbyolo.figures && python -m pcbyolo.showcase                                 # biểu đồ và hình minh họa
python -m pcbyolo.diagram --raw PCB_DATASET_YOLO                                        # hai sơ đồ phối cảnh
```

Mô hình `merged` được khởi tạo từ `boards`, `adapted` từ `merged`, `final` từ `adapted`: thêm `--weights runs/<tên>/weights/best.pt`. Số epoch từng mô hình có trong bảng bên dưới. Có GPU thì nên thử `--weights yolo26m.pt --imgsz 640`. Các mô hình trong repo được huấn luyện trên 2 nhân CPU.

**Kiểm thử**

```bash
pip install -e ".[test]" && pytest
npm install --no-save onnxruntime-web && node --test tests/*.test.mjs
```

## Các mô hình

| Mô hình | Học từ | Ảnh | Epoch |
|---|---|--:|--:|
| `final` | Cả bốn loại ảnh, dữ liệu đầy đủ và mẫu khó | 14.041 | 7 |
| `adapted` | Cả ba loại, thêm bo nền vàng | 2.600 | 6 |
| `merged` | Cả ba loại ảnh | 6.057 | 10 |
| `boards` | Ảnh cả bo | 2.200 | 10 |
| `tiles` | Ảnh cận cảnh | 1.957 | 7 |
| `deeppcb` | Ảnh đen trắng | 1.900 | 7 |
| `boards_original_labels` | Ảnh cả bo, nhãn gốc (đối chứng) | 2.200 | 10 |

Mọi mô hình là YOLO11n (2,6 triệu tham số), ảnh vào 320 px. Lỗi PCB rất nhỏ so với cả bo, nên ảnh cả bo được quét bằng các ô chồng nhau rồi gộp lại. Chi tiết trong [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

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
│   ├── calibrate.py    # chọn ngưỡng riêng cho từng loại lỗi
│   ├── report.py       # xuất mô hình, đánh giá chéo
│   ├── golden_pairs.py # dữ liệu đo cách so với bo chuẩn
│   ├── datamap.py      # bản đồ 600 ảnh
│   ├── golden_fusion.py  # kiểm tra chéo mô hình với bo chuẩn
│   ├── figures.py      # biểu đồ kết quả
│   ├── showcase.py     # hình minh họa
│   ├── isometric.py    # bộ vẽ phối cảnh, xuất SVG
│   ├── diagram.py      # sơ đồ phương pháp và sơ đồ soi bo
│   └── webassets.py    # ảnh mẫu cho web
├── web/                # web demo và 6 mô hình ONNX; golden.mjs là phần so với bo chuẩn
├── weights/            # trọng số PyTorch
├── tests/              # kiểm thử Python và JavaScript
├── tools/              # đo cách so với bo chuẩn bằng Node
├── data/               # hướng dẫn tải dữ liệu, nhãn đã sửa
├── docs/               # kiểm toán dữ liệu, thẻ mô hình, bài giữa kỳ
├── notebooks/          # notebook gốc của bài giữa kỳ
├── results/            # log và biểu đồ gốc, kết quả kiểm toán
├── report/             # báo cáo giữa kỳ, bản đính chính 12/2026 (PDF, DOCX)
├── requirements.txt    # thư viện cho các notebook giữa kỳ
├── index.html          # chuyển thẳng tới web demo trên GitHub Pages
└── LICENSE             # AGPL-3.0
```

## Hạn chế

- Mô hình là bản nhỏ nhất (YOLO11n), ảnh 320 px, 6–10 epoch mỗi lượt trên CPU. Chưa huấn luyện lại YOLO26m trên dữ liệu đã sửa, nên chưa biết mức cao nhất đạt được.
- Ảnh cả bo chỉ được kiểm tra trên 2 trong 10 bo mạch, bo nền vàng trên 47 ảnh. Kết quả trên bo khác có thể lệch đi.
- Trên bo xanh, lớp đồng dư hay báo nhầm: ở chế độ soi kỹ chỉ 38% cảnh báo loại này là đúng. Năm lớp còn lại đạt 87–98%.
- Trên ảnh cận cảnh, lớp chập mạch chỉ đạt mAP@50 0,56, vì chân linh kiện bị cắt ngang ở mép ảnh trông như cầu nối giữa hai đường mạch.
- Các mô hình được khởi tạo nối tiếp nhau (`boards` → `merged` → `adapted` → `final`), nên mô hình sau học lâu hơn. Bảng đánh giá chéo cho biết mô hình nào dùng được ở đâu, không phải so sánh trong điều kiện như nhau.
- Gặp loại bo khác nữa thì vẫn cần học thêm, hoặc dùng cách so với bo chuẩn.

## Nhóm thực hiện

Nhóm 8, lớp DHKHMT19A, Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp TP. Hồ Chí Minh (IUH): Huỳnh Quốc Anh, Trần Quang Hưng, Nguyễn Lê Nguyên Khánh. Giảng viên hướng dẫn: TS. Đặng Thị Phúc.

## Dữ liệu và giấy phép

Mã nguồn và trọng số mô hình phát hành theo [AGPL-3.0](LICENSE), cùng giấy phép với Ultralytics YOLO mà dự án dựa vào. Bạn được dùng, sửa và chia sẻ lại, miễn là giữ nguyên giấy phép này và công bố mã nguồn bản bạn đã sửa, kể cả khi chỉ chạy nó thành dịch vụ web.

Giấy phép trên không áp dụng cho phần của người khác:

- Ảnh thuộc về tác giả từng bộ dữ liệu, xem [`data/README.md`](data/README.md).
- ONNX Runtime Web dùng giấy phép MIT.
- Phông Archivo dùng SIL OFL 1.1.

1. W. Huang, P. Wei, "A PCB Dataset for Defects Detection and Classification", [arXiv:1901.08204](https://arxiv.org/abs/1901.08204), 2019 (HRIPCB).
2. S. Tang, F. He, X. Huang, J. Yang, "Online PCB Defect Detector On A New PCB Defect Dataset", [arXiv:1902.06197](https://arxiv.org/abs/1902.06197), 2019 (DeepPCB).
3. "PCB-defect: An annotated dataset for surface defect detection in printed circuit boards", *Data in Brief*, 2025, [doi:10.1016/j.dib.2025.112296](https://doi.org/10.1016/j.dib.2025.112296) (PCB_Defect_Mendeley).
4. Ultralytics, [YOLO Documentation](https://docs.ultralytics.com).
