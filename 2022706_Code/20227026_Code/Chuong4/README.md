# Chương 4: Ứng dụng trong học máy

---

## Cấu trúc file

```
.
├── 1_svm_classification.py       # Ứng dụng 1: SVM phân loại nhị phân (Iris)
├── 2_svm_multiclass_ova.py       # Ứng dụng 1: SVM phân loại đa lớp OvA (Iris)
├── 3_lr_sparse_classification.py # Ứng dụng 2: Hồi quy logistic thưa (Breast Cancer)
├── signal_recovery.py            # Ứng dụng 3: Phục hồi tín hiệu thưa (1 seed)
└── signal_recovery_20seed.py     # Ứng dụng 3: Phục hồi tín hiệu thưa (20 seeds)
```
---

## Yêu cầu môi trường

**Python:** 3.9 trở lên

**Cài thư viện:**

```bash
pip install numpy scipy scikit-learn matplotlib
```

---

## Ứng dụng 1 — SVM Phân Loại Nhị Phân

**File:** `1_svm_classification.py`

**Chạy:**

```bash
python 1_svm_classification.py
```

---

## Ứng dụng 1 — SVM Phân Loại Đa Lớp (One-vs-All)

**File:** `2_svm_multiclass_ova.py`

**Chạy:**

```bash
python 2_svm_multiclass_ova.py
```


---

## Ứng dụng 2 — Hồi Quy Logistic Thưa

**File:** `3_lr_sparse_classification.py`

**Chạy:**

```bash
python 3_lr_sparse_classification.py
```
---

## Ứng dụng 3 — Phục Hồi Tín Hiệu Thưa Không Âm

### 1 seed

**File:** `signal_recovery.py`

**Chạy:**

```bash
python signal_recovery.py
```


### 20 seeds 

**File:** `signal_recovery_20seed.py`  
**Phụ thuộc:** `signal_recovery.py` phải nằm cùng thư mục.

**Chạy mặc định (20 seeds):**

```bash
python signal_recovery_20seed.py
```

**Các tùy chọn dòng lệnh:**

```bash
# Chạy với 10 seeds đầu tiên
python signal_recovery_20seed.py --nseeds 10

# Kết hợp
python signal_recovery_20seed.py --nseeds 15 --no_jitter --out my_plot.pdf
```
---

