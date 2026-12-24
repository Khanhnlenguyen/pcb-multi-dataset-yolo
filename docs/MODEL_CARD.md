# Thẻ mô hình

## Tổng quan

Sáu mô hình YOLO11n phát hiện sáu loại lỗi PCB: `missing_hole`, `mouse_bite`, `open_circuit`, `short`, `spur`, `spurious_copper`. Mỗi mô hình có 2,6 triệu tham số, nhận ảnh 320×320 và nặng khoảng 10 MB ở dạng ONNX.

| Tệp | Học từ |
|---|---|
| `final` | Cả bốn loại ảnh, toàn bộ dữ liệu train và các mẫu khó. Đây là mô hình mặc định của web |
| `adapted` | `merged` học thêm bo nền vàng của PCB_Defect_Mendeley |
| `merged` | Cả ba loại ảnh dưới đây |
| `boards` | Ảnh chụp cả bo của HRIPCB, đã sửa nhãn, cắt thành ô 256 px rồi phóng lên 320 px |
| `tiles` | Ảnh cận cảnh của PCB-Defect-Detection-2 |
| `deeppcb` | Ảnh quét đen trắng của DeepPCB |

`weights/boards_original_labels.pt` là bản đối chứng, học trên nhãn gốc bị lệch. Đừng dùng bản này để nhận dạng.

## Huấn luyện

| Mô hình | Ảnh train | Epoch | Khởi tạo từ |
|---|--:|--:|---|
| `final` | 14.041 | 7 | `adapted` |
| `adapted` | 2.600 | 6 | `merged` |
| `merged` | 6.057 | 10 | `boards` (đã học trên ảnh cả bo) |
| `boards` | 2.200 | 10 | `yolo11n.pt` (COCO) |
| `tiles` | 1.957 | 7 | `yolo11n.pt` (COCO) |
| `deeppcb` | 1.900 | 7 | `yolo11n.pt` (COCO) |
| `boards_original_labels` | 2.200 | 10 | `yolo11n.pt` (COCO) |

- Ultralytics 8.4.254, 2 nhân CPU, batch 16, ảnh 320 px, seed 0, `optimizer=auto`.
- Tăng cường: mosaic (tắt ở 2 epoch cuối), lật hai trục, đổi tỉ lệ ±40%, đổi màu và độ sáng.
- `--device cpu` chạy lan truyền xuôi bằng bfloat16, nhanh gấp khoảng 2 lần trên CPU có AMX.

## Mô hình cuối khác gì

- **Sửa một lỗi khi cắt ô.** Trước đây dải đồng dư bị cắt mất hơn 40% thì bị bỏ nhãn dù vẫn nhìn thấy, nên 273 trên 549 mảnh trong bộ bo vàng bị dạy là "không có gì". Giờ chỉ cần thấy 15% là được gắn nhãn.
- **Dùng hết dữ liệu train**, thêm ô cắt lệch và chuyển vị cho bo vàng, tổng cộng 14.041 ô.
- **Mẫu khó.** 717 ô không có lỗi mà mô hình `adapted` báo nhầm được đưa vào học lại.
- **Nối khung.** Lỗi dài bị hai ô quét cắt đôi được nối lại thành một.
- **Ngưỡng riêng cho từng loại lỗi**, chọn trên tập valid để F1 trung bình cao nhất, rồi co giãn điểm để ngưỡng đó rơi vào 50%. Bảng ngưỡng nằm trong `web/models/calibration.json`.
- **Soi kỹ** (`careful=True`). Nhìn ảnh ở bốn chiều lật rồi bỏ phiếu: khung được nhiều lượt thấy thì giữ điểm, chỉ một lượt thấy thì bị trừ. Chậm gấp bốn.

## Dữ liệu kiểm tra

| Loại ảnh | Để dành | Ảnh | Lỗi |
|---|---|--:|--:|
| Ảnh cả bo | Bo 05 và 12, mỗi ảnh cắt thành 9 ô | 2.160 | 1.875 |
| Ảnh cận cảnh | Bo 05 và 12 | 568 | 648 |
| Ảnh đen trắng | Nhóm 44000, 77000, 90100 | 281 | 1.776 |
| Bo nền vàng | Các mẫu bo của PCB_Defect_Mendeley không có trong tập huấn luyện | 47 | 361 |

## Kết quả đầy đủ

mAP@50, mAP@50-95, và precision, recall ở ngưỡng 25% (riêng `final` ở ngưỡng đã hiệu chỉnh):

| Mô hình | Kiểm tra trên | mAP@50 | mAP@50-95 | Precision | Recall |
|---|---|:--:|:--:|:--:|:--:|
| `final` | Ảnh cả bo | 0,776 | 0,345 | 0,804 | 0,836 |
| `final` | Ảnh cận cảnh | 0,869 | 0,432 | 0,828 | 0,925 |
| `final` | Ảnh đen trắng | 0,784 | 0,405 | 0,886 | 0,681 |
| `final` | Bo nền vàng | 0,782 | 0,359 | 0,807 | 0,763 |
| `adapted` | Ảnh cả bo | 0,745 | 0,287 | 0,689 | 0,809 |
| `adapted` | Ảnh cận cảnh | 0,846 | 0,413 | 0,714 | 0,928 |
| `adapted` | Ảnh đen trắng | 0,746 | 0,393 | 0,769 | 0,739 |
| `adapted` | Bo nền vàng | 0,614 | 0,278 | 0,498 | 0,662 |
| `merged` | Ảnh cả bo | 0,767 | 0,340 | 0,697 | 0,877 |
| `merged` | Ảnh cận cảnh | 0,842 | 0,411 | 0,673 | 0,938 |
| `merged` | Ảnh đen trắng | 0,773 | 0,404 | 0,789 | 0,773 |
| `merged` | Bo nền vàng | 0,000 | 0,000 | 0,000 | 0,000 |
| `boards` | Ảnh cả bo | 0,794 | 0,336 | 0,621 | 0,831 |
| `boards` | Ảnh cận cảnh | 0,447 | 0,127 | 0,617 | 0,488 |
| `boards` | Ảnh đen trắng | 0,001 | 0,000 | 0,010 | 0,002 |
| `boards` | Bo nền vàng | 0,000 | 0,000 | 0,000 | 0,000 |
| `tiles` | Ảnh cả bo | 0,629 | 0,244 | 0,774 | 0,542 |
| `tiles` | Ảnh cận cảnh | 0,889 | 0,468 | 0,734 | 0,913 |
| `tiles` | Ảnh đen trắng | 0,000 | 0,000 | 0,000 | 0,000 |
| `tiles` | Bo nền vàng | 0,000 | 0,000 | 0,000 | 0,000 |
| `deeppcb` | Ảnh cả bo | 0,000 | 0,000 | 0,000 | 0,000 |
| `deeppcb` | Ảnh cận cảnh | 0,000 | 0,000 | 0,000 | 0,000 |
| `deeppcb` | Ảnh đen trắng | 0,737 | 0,399 | 0,780 | 0,719 |
| `deeppcb` | Bo nền vàng | 0,001 | 0,000 | 0,024 | 0,003 |
| `boards_original_labels` | Ảnh cả bo | 0,514 | 0,189 | 0,758 | 0,429 |

## Nên và không nên dùng

- **Nên:** học tập, minh họa, làm điểm xuất phát để fine-tune trên ảnh bo mạch của bạn.
- **Không nên:** nghiệm thu bo mạch thật, hoặc tin vào kết quả trên loại bo khác hẳn dữ liệu huấn luyện. Trên bo nền vàng, `merged` đạt 0,000 trước khi được học thêm.
- Lỗi trong HRIPCB là lỗi nhân tạo, thêm vào ảnh chụp bo mạch tốt, nên chưa chắc giống lỗi sản xuất thật.
