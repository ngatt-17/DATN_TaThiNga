# Chương 3: Ví dụ số minh họa thuật toán

Thư mục này chứa mã nguồn Python cho các thực nghiệm số trong Chương 3, 
minh họa sự hội tụ của Thuật toán 1, Thuật toán 2 và Thuật toán 3 trên bài toán NSFP--MOS.

---

## Cấu trúc tệp
```
nsfp_experiments.py       # Mô-đun lõi: xây dựng bài toán, hàm sinh, các thuật toán
TN1_3_experiments.py      # Thực nghiệm 1 và Thực nghiệm 3
TN1_seed_experiments.py   # Thực nghiệm 1 
TN2_experiments.py        # Thực nghiệm 2 
TN4_experiments.py        # Thực nghiệm 4
```
---
## Yêu cầu

- Python 3.9 trở lên
- Các gói: `numpy`, `scipy`, `matplotlib`

Cài đặt nhanh:
```bash
pip install numpy scipy matplotlib
```
---

## Mô-đun lõi: `nsfp_experiments.py`

Tệp này được các thực nghiệm khác nhập vào (`import`). Không chạy độc lập
để sinh kết quả thực nghiệm, nhưng có thể chạy để kiểm tra tính đúng đắn:

```bash
python nsfp_experiments.py
```
---

## Thực nghiệm 1 và Thực nghiệm 3: `TN1_3_experiments.py`

**Thực nghiệm 1** so sánh Thuật toán 1 và Thuật toán 2 trên ba hàm sinh
(Euclid, Mahalanobis, KL).

**Thực nghiệm 3** chạy Thuật toán 3 với hai điểm neo `y1`, `y2` khác nhau
và khảo sát sự phụ thuộc của giới hạn vào điểm neo.

```bash
python TN1_3_experiments.py
```
---

## Thực nghiệm 1 (ổn định theo seed): `TN1_seed_experiments.py`

Chạy Thuật toán 1 trên 8 seed độc lập để kiểm tra tính ổn định của kết quả.

```bash
python TN1_seed_experiments.py
```
---

## Thực nghiệm 2: `TN2_experiments.py`

So sánh Thuật toán 1 với các phương pháp MM của Xu et al. (2017):
MM-Euclid (Thuật toán 1, Xu17) và MM-Bregman (Thuật toán 2, Xu17) trên cả ba hàm sinh.

```bash
python TN2_experiments.py
```
---

## Thực nghiệm 4: `TN4_experiments.py`

Phân tích độ nhạy của Thuật toán 1, 2, 3 theo các tham số.

```bash
python TN4_experiments.py
```
---

## Thứ tự chạy đề xuất

```bash
python nsfp_experiments.py          # Kiểm tra tính đúng đắn
python TN1_3_experiments.py         # Thực nghiệm 1 và 3
python TN1_seed_experiments.py      # Thực nghiệm 1 (nhiều seed)
python TN2_experiments.py           # Thực nghiệm 2
python TN4_experiments.py           # Thực nghiệm 4
```

Mỗi tệp chạy độc lập. Các tệp PDF kết quả được lưu vào thư mục hiện tại.