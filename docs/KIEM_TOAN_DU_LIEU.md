# Kiểm toán dữ liệu

Bài giữa kỳ ghi nhận ba điều khó hiểu:

- PKU_Dataset chỉ đạt mAP@50 khoảng 0,03, ngay trên tập validation của chính nó.
- HRIPCB-3 dừng ở 0,57–0,59 với recall khoảng 0,49–0,51, dù dùng mô hình nào.
- Trên bộ gộp, đường Precision–Recall của YOLOv8m và YOLO26m đều giữ precision gần 1 rồi rơi thẳng ở cùng một chỗ, quanh recall 0,75–0,80.

Báo cáo nộp tháng 4/2026 giải thích bằng "domain shift" (đã sửa trong [bản đính chính](../report/Nhom8_BaoCaoGiuaKy.pdf)). Cách giải thích đó không ổn, vì ở hai trường hợp đầu, ảnh huấn luyện và ảnh kiểm tra cùng một nguồn. Tài liệu này trình bày nguyên nhân thật và cách kiểm chứng.

## 1. Nhãn nằm sai chỗ

![Nhãn gốc và nhãn đã sửa](figures/label_repair.jpg)

HRIPCB-3 có 693 tấm ảnh, mỗi tấm xuất hiện hai lần: một bản chụp thẳng và một bản bị xoay vài độ. Nhãn của bản xoay lại dùng tọa độ của bản thẳng. PKU_Dataset là các bản lật, xoay 90°, đổi màu và thêm nhiễu của cùng 693 tấm đó, và mang theo cùng lỗi nhãn.

Bài báo gốc của bộ dữ liệu [1] cho biết lý do có ảnh xoay: 693 ảnh được xoay thủ công để mô phỏng bo đặt lệch trên dây chuyền, dùng cho bài toán căn chỉnh ảnh, và góc xoay được ghi trong tệp riêng. Bản trên Roboflow gộp cả hai nửa cho bài toán phát hiện lỗi mà không xoay nhãn theo.

**Cách phát hiện** ([`repair.py`](../src/pcbyolo/repair.py)):

1. Trong mỗi cặp ảnh cùng gốc, tìm bản thẳng bằng góc của các cạnh dài (biến đổi Hough).
2. Khớp đặc trưng SIFT giữa bản thẳng và từng ảnh còn lại, kể cả bản lật gương, rồi ước lượng phép biến đổi affine bằng RANSAC.
3. Đưa nhãn của bản thẳng qua phép biến đổi đó. Kết quả là vị trí đúng của lỗi trên ảnh kia.
4. So vị trí đúng với nhãn có sẵn. Lệch trung vị trên 5 pixel (ảnh rộng 640 pixel) thì tính là sai.

| Bộ dữ liệu | Ảnh | Ảnh có nhãn lệch | Độ lệch trung vị của các ảnh đó |
|---|--:|--:|--:|
| HRIPCB-3 | 1.386 | 608 (44%) | 22,6 px |
| PKU_Dataset | 3.326 | 3.013 (91%) | 28,8 px |

Mọi ảnh đều khớp được, không ảnh nào phải bỏ. Khung lỗi trên HRIPCB có cạnh dài trung vị chỉ khoảng 20 pixel, nên lệch vài pixel là khung đã trượt khỏi lỗi.

## 2. Nhãn sai đặt ra trần cho recall

Một dự đoán đúng hoàn toàn vẫn bị chấm là sai nếu nhãn nằm lệch chỗ (IoU dưới 0,5). Đếm số khung như vậy cho ra mức recall cao nhất mà một mô hình hoàn hảo có thể đạt:

| Tập validation | Khung nhãn sai chỗ | Trần recall | Recall nhóm đo được |
|---|--:|--:|--:|
| Bộ gộp | 22,1% | **77,9%** | 73,4% (YOLO26m), 70,1% (YOLO11x) |
| HRIPCB-3 riêng | 45,0% | 55,0% | 48,7–50,8% |
| PKU_Dataset riêng | 90,3% | 9,7% | 5,8–6,1% |

![YOLO26m tiến sát trần recall](figures/recall_ceiling.png)

Trần tính được khớp với cả ba kết quả. Mô hình giữa kỳ không kém; nó bị chấm bằng đáp án sai.

> Đây là trần cho các dự đoán đúng. Muốn vượt qua, mô hình phải đoán vào chỗ không có lỗi, nên phần đuôi của đường Precision–Recall kéo dài thêm nhưng precision tụt rất nhanh.

## 3. Bốn bộ dữ liệu chỉ có hai nguồn ảnh

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/lineage-dark.svg">
  <img src="figures/lineage.svg" alt="Dòng ảnh từ hai nguồn gốc qua bốn bộ dữ liệu tới bộ gộp">
</picture>

Số ảnh trong hình tính theo bộ gộp cũ: PCB-Defect-Detection-2 đã bỏ ảnh không có nhãn, DeepPCB-5 đã được nhân bản và tăng cường từ 3.600 lên 6.105 ảnh.

- **HRIPCB-3 và PKU_Dataset** có đúng cùng 693 tên ảnh gốc.
- **PCB-Defect-Detection-2** đánh số ảnh riêng, nhưng số ảnh lớn nhất của sáu lớp là 115, 115, 116, 116, 115, 116, trùng khít số ảnh từng lớp của HRIPCB. Xếp tương ứng theo thứ tự rồi so tọa độ, 4.836 trên 4.877 ảnh có nhãn (99,2%) đặt lỗi đúng vị trí trên bo HRIPCB tương ứng, sai số dưới 1% kích thước bo, sau khi tính đến các bản lật và xoay. Đây là ảnh cắt 640×640 từ bản độ phân giải gốc.

## 4. Rò rỉ giữa các tập

Bộ gộp cũ được nhân bản, tăng cường rồi mới chia ngẫu nhiên. Tỉ lệ ảnh có "anh em" nằm trong tập huấn luyện:

| | Validation | Test |
|---|--:|--:|
| Trùng tệp hoàn toàn (cùng MD5) | 12% | 12% |
| Cùng ảnh gốc trong một bộ | 72% | 73% |
| Cùng tấm ảnh chụp, xét mọi bộ | 89% | 88% |

Phiên bản này chia theo **bo mạch**. Bo 05 và 12 chỉ dùng để kiểm tra, bo 09 để chọn mô hình, và ba nhóm bo của DeepPCB cũng được để riêng. Ảnh cả bo và ảnh cận cảnh chụp cùng mười bo nên dùng chung danh sách để dành.

## 5. Bộ ngoài cũng rò rỉ mẫu bo

PCB_Defect_Mendeley được dùng để thử mô hình trên loại bo hoàn toàn mới. Cách chia tập có sẵn của bộ này cũng cần kiểm tra trước khi cho mô hình học thêm: so hình đường mạch đồng của mọi cặp ảnh ở tám hướng ([`designs.py`](../src/pcbyolo/designs.py)).

230 ảnh chỉ chụp 94 mẫu bo, mỗi mẫu xuất hiện vài lần với lỗi khác nhau. **21 trên 23 ảnh test có sẵn cùng mẫu với một ảnh train.** Vì vậy bộ này được chia lại theo mẫu bo: 161 ảnh để học, 22 để chọn mô hình, 47 để kiểm tra.

## Chạy lại

```bash
python -m pcbyolo.repair --raw PCB_DATASET_YOLO --out data/fixed
python -m pcbyolo.audit --final FINAL_DATASET --raw PCB_DATASET_YOLO --fixed data/fixed
```

Nhãn đã sửa có sẵn trong [`data/repaired_labels.zip`](../data/repaired_labels.zip).

## Tài liệu tham khảo

1. W. Huang, P. Wei, "A PCB Dataset for Defects Detection and Classification", [arXiv:1901.08204](https://arxiv.org/abs/1901.08204), 2019.
2. S. Tang, F. He, X. Huang, J. Yang, "Online PCB Defect Detector On A New PCB Defect Dataset", [arXiv:1902.06197](https://arxiv.org/abs/1902.06197), 2019.
