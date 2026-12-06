# FinPFN-MC

Mã nguồn, cấu hình khóa, nhật ký và kết quả cho bài báo:

> **FinPFN-MC: Xếp chồng trong ngữ cảnh và trung bình phân hoạch cho xếp hạng lợi suất cổ phiếu theo mặt cắt, chuyển giao sang VN-100 với mô hình lõi giữ nguyên trọng số.**
> Nguyễn Tường Nam, Trường Đại học Khoa học, Đại học Huế.

FinPFN-MC (*FinPFN with multi-signal context*, FinPFN với ngữ cảnh đa tín hiệu) mở rộng FinPFN (Wang & Lera, 2026) bằng ba thành phần: (1) đưa hạng dự báo ngoài mẫu của Ridge và LightGBM vào ngữ cảnh như biến đồng hành, (2) lấy trung bình dự báo qua K = 20 phân hoạch ngẫu nhiên của mặt cắt, (3) tinh chỉnh với cỡ nhóm thay đổi. M1 là FinPFN tinh chỉnh lại trên cùng bộ đặc trưng và quy trình.

## Môi trường

- Python 3.13, PyTorch 2.7.1 (CUDA 12.6), tabpfn 2.0.8, schedulefree 1.4.1, LightGBM 4.7.0, scikit-learn 1.6.1, pandas 2.3.3, NumPy 2.5.4.
- GPU dùng trong bài: NVIDIA GTX 1060 6 GB.
- Cài đặt: `pip install -r requirements.txt`

## Cấu trúc thư mục

```
code/      mọi script, đánh số theo thứ tự thực hiện; module dùng chung: dac_trung.py, mo_hinh_nen.py, finpfn_mc.py, finpfn_utils.py
Data/      dữ liệu đầu vào nhỏ (thành phần chỉ số CSI, lịch sử chuyển sàn và nhật ký làm sạch VN-100)
Ketqua/    cấu hình khóa, nhật ký và kết quả của mọi lần chạy
```

Mọi script chạy **từ thư mục `code/`** (`cd code`) và dùng đường dẫn tương đối `../Data/`, `../Ketqua/`.

## Chuẩn bị dữ liệu

Dữ liệu giá thô và các tệp dẫn xuất lớn không được đưa lên kho; dựng lại như sau.

1. **VN-100:** tải bộ dữ liệu của Nguyen (2025), Mendeley Data, https://doi.org/10.17632/72gw2nmfd5.1, lưu thành `Data/vn100_2017_2024.csv`.
   Làm sạch (quy tắc R1–R7): `python 22_lam_sach_vn100.py`. Tạo đặc trưng: `python 23_dac_trung_vn100.py`.
2. **CSI 500 / CSI 300 (Baostock):** đặt 4 tệp `thanh_phan_csi500.csv`, `thanh_phan_csi300.csv`, `thanh_vien_csi500.csv`, `thanh_vien_csi300.csv` trong `Data/baostock/`.
   Tải giá: `python 12_tai_gia_baostock.py tat_ca`. Tạo đặc trưng: `python 25_dac_trung_csi.py`.
3. **Dự báo của mô hình phụ trợ (Ridge, LightGBM):** `python 29_tao_du_bao_nen.py`.
4. **Mã nguồn và tệp dữ liệu của FinPFN gốc** (chỉ cần cho phần tái lập, script 01–07): tải từ kho của Wang & Lera, đặt mã nguồn tại `code/FinPFN/` và tệp `30features_csi500.parquet` tại `Data/`.

## Cấu hình khóa và mô hình

- `Ketqua/cau_hinh_khoa.json`: cấu hình, đối chứng, quy trình kiểm định và mã băm SHA-256 của 2 mô hình, 6 tệp dữ liệu, 3 tệp mã (`finpfn_mc.py`, `dac_trung.py`, `mo_hinh_nen.py`). Mọi script đánh giá đối chiếu mã băm trước khi chạy.
- Kiểm tra mã băm: `certutil -hashfile <tệp> SHA256` (Windows) hoặc `sha256sum <tệp>` (Linux).
- Tinh chỉnh: `python 32_tinh_chinh.py m1` và `python 32_tinh_chinh.py mc` (khoảng 17 giờ mỗi mô hình trên GTX 1060); `python 32_tinh_chinh.py m1v` (khoảng 7 giờ, sau khóa, cho Bảng 7). Hai mô hình đã tinh chỉnh (`m1_best.ckpt`, `mc_best.ckpt`) được cung cấp theo yêu cầu.
- Dữ liệu dựng lại có thể lệch mã băm do LightGBM chạy đa luồng; kết quả trong bài dùng đúng các tệp có mã băm trong `cau_hinh_khoa.json`.

## Bảng và hình trong bài ← script ← nhật ký

| Trong bài | Script | Nhật ký / kết quả |
|---|---|---|
| Tái lập FinPFN (Mục 3.1) | `01`, `06` | `Ketqua/ket_qua_06_tai_lap.csv`; `Ketqua/chan_doan_P1_P3.txt` |
| Bảng 1: chẩn đoán P1–P4 | `05`, `06`, `07`, `23`, `25` | `Ketqua/chan_doan_P1_P3.txt` (P1–P3, 301 phiên); `ket_qua_06_tai_lap.csv` |
| Bảng 2 và Bảng C1: dữ liệu và đặc trưng | `09`, `11`, `12`, `22`, `23`, `25`; `dac_trung.py` | `Data/nhat_ky_lam_sach.csv`, `Ketqua/ket_qua_21_vuot_bien_do.csv` |
| Tinh chỉnh (Mục 4.5) | `32` (`m1`, `mc`, `m1v`) | `Ketqua/tinh_chinh/m1_nhat_ky.txt`, `mc_nhat_ky.txt`, `m1v_nhat_ky.txt`, `*_lich_su.csv` |
| Vòng thử và chọn K (Mục 4.5) | `33` | `Ketqua/vong_thu_2021/nhat_ky_vong_thu.txt` |
| Khóa cấu hình | `36` | `Ketqua/cau_hinh_khoa.json` |
| Bảng 4, 5: kết quả chính, H1, S1 (CSI) | `37` (`csi500`, `csi300`) | `Ketqua/kiem_tra_csi500/nhat_ky.txt`, `Ketqua/kiem_tra_csi300/nhat_ky.txt` |
| Bảng 5: S2 (CSI) | `38` | `Ketqua/ket_qua_H1c.txt` |
| Bảng 4, 5: kết quả chính, H2, S2 (VN-100) | `39` | `Ketqua/kiem_tra_vn100/nhat_ky.txt` |
| Bảng 6: phân tích loại trừ từng phần | `33`, `37`, `39`; dòng †: `51` | các nhật ký trên; `Ketqua/phan_tich_bo_sung.txt` |
| Bảng 7: phân tích loại trừ đầy đủ (M1 → +K → +cỡ nhóm thay đổi → +xếp chồng) | `44` | `Ketqua/bo_tro/bac_thang.txt` |
| Bảng 8: độ bền và phân tích bổ sung | `42`, `43`; dòng †: `51` | `Ketqua/bo_tro/bo_tro_1.txt`, `bo_tro_2.txt`; `Ketqua/phan_tich_bo_sung.txt` |
| Bảng 9: danh mục (H3) | `40`; danh mục bình quân đều: `46` | `Ketqua/kiem_tra_vn100/nhat_ky_H3.txt`, `Ketqua/kiem_tra_fillna.txt` |
| Hình 1 | `hinh1_so_do_finpfn_mc.py` | `Ketqua/hinh/` |
| Hình 2, Hình 3 | `50` (`python 50_ve_hinh.py`; nhãn tiếng Anh: `python 50_ve_hinh.py en`) | `Ketqua/hinh/` |
| Phụ lục A: độ bền theo độ trễ Newey–West | `47` | `Ketqua/do_ben_newey_west.txt` |
| Phụ lục A: mức phụ thuộc vào phân hoạch | `49` | `Ketqua/do_nhay_phan_hoach.txt` |
| Chi phí tính toán (Mục 6.3) | `45` | `Ketqua/thoi_gian_suy_luan.txt` |

Các dòng đánh dấu † trong bài là phân tích sau kiểm định, tính từ các tệp kết quả đã lưu của lần chạy đã khóa (script `51`, không cần GPU).

## Script thăm dò (không dùng trong kết luận của bài)

`26`, `27`, `28`, `30` (thử xếp chồng và ngữ cảnh lớn trên CSI 2020), `31` (chạy thử tinh chỉnh), `34` (kiểm tra cơ chế có cổng cho biến thể MC-v2). Kết quả lưu trong `Ketqua/ket_qua_26_*` đến `ket_qua_28_*` và `Ketqua/kiem_gate/`.

M1v (M1 tinh chỉnh với cỡ nhóm thay đổi 30–60, không xếp chồng) được tinh chỉnh **sau khi khóa cấu hình** (`python 32_tinh_chinh.py m1v`) chỉ để dựng Bảng 7; M1v không có mã băm trong `cau_hinh_khoa.json` và không dùng cho kiểm định H1–H3.

## Giấy phép

Mã nguồn: giấy phép MIT (xem `LICENSE`). Dữ liệu VN-100 thuộc điều khoản của bộ dữ liệu gốc trên Mendeley Data; dữ liệu CSI thuộc điều khoản sử dụng của Baostock.
