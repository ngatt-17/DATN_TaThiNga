"""
Ứng dụng 2: Phân loại nhị phân (Iris: Versicolor vs Virginica) bằng SVM
thông qua bài toán khả thi NSFP-MOS với Bregman Hyperplane Projection.

Tham khảo:
  - Thang-Trung-Hoai [Split, Ex. 7.4-7.5]

Bài toán SVM soft-margin dưới dạng tập khả thi:
    Tìm (s, xi) sao cho:
        y_i <x_i, s> >= 1 - xi_i   (phân loại đúng với lề)
        xi_i >= 0                   (biến bù dương)
    tương đương: C z <= b,  z = (s, xi),  tập đích D = {w <= b}

Hình học được hỗ trợ:
  - 'euclid' : Euclidean
  - 'mahal'  : Mahalanobis (preconditioning theo năng lượng đặc trưng)

Biến thể ánh xạ T:
  - 'linear'  : T(z) = Cz  (mặc định)
  - 'softmax' : smooth-max trong các khối theo cặp (tùy chọn mở rộng)
"""

import time
import json
import numpy as np
from sklearn.datasets import load_iris

SEED = 2024

# ─────────────────── Bregman half-space projections ──────────────────────────

def half_euc(w, a, b):
    """Chiếu Euclidean lên nửa không gian {x : a'x <= b}."""
    s = a @ w - b
    return w if s <= 0 else w - (s / (a @ a)) * a


def half_mahal(w, a, b, alpha):
    """Chiếu Mahalanobis lên nửa không gian {x : a'x <= b}.
    alpha: vector trọng số dương (preconditioning diagonal).
    """
    s = a @ w - b
    return w if s <= 0 else w - (s / np.sum(a * a / alpha)) * (a / alpha)


# ─────────────────── Chuẩn bị dữ liệu Iris ───────────────────────────────────

def iris_instance():
    """Tải và chuẩn hoá dữ liệu Iris (Versicolor vs Virginica).

    Returns
    -------
    X : ndarray, shape (100, 5)  – đặc trưng đã chuẩn hoá + cột bias
    b : ndarray, shape (100,)    – nhãn {-1, +1}
                                   Versicolor → -1, Virginica → +1
    """
    d    = load_iris()
    X, t = d.data, d.target
    mask = (t == 1) | (t == 2)         # lọc hai lớp
    X    = X[mask]
    lab  = t[mask]
    b    = np.where(lab == 1, -1.0, 1.0)   # Versicolor=-1, Virginica=+1
    X    = (X - X.mean(0)) / X.std(0)      # chuẩn hoá từng đặc trưng
    X    = np.hstack([X, np.ones((X.shape[0], 1))])  # thêm cột bias
    return X, b


# ─────────────────── Xây dựng hệ bất phương trình SVM ────────────────────────

def build_svm_sfp(X, b):
    """Xây dựng ma trận ràng buộc Cz <= bvec cho SVM soft-margin.

    Hệ gồm 2m ràng buộc:
      (1)  -diag(b) X s - xi <= -1   (phân loại đúng)
      (2)  -xi <= 0                   (xi không âm)

    Parameters
    ----------
    X : ndarray (m, d)  – dữ liệu (đã có bias)
    b : ndarray (m,)    – nhãn {-1, +1}

    Returns
    -------
    C    : ndarray (2m, d+m)
    bvec : ndarray (2m,)
    d    : int – số đặc trưng (kể cả bias)
    m    : int – số mẫu
    """
    m, d = X.shape
    C1   = np.hstack([-(b[:, None] * X), -np.eye(m)])  # -diag(b)X, -I
    C2   = np.hstack([np.zeros((m, d)), -np.eye(m)])    # 0, -I
    C    = np.vstack([C1, C2])                          # (2m, d+m)
    bvec = np.concatenate([-np.ones(m), np.zeros(m)])
    return C, bvec, d, m


# ─────────────────── Thuật toán chính ────────────────────────────────────────

def run_ml(geom, X, b, mapping='linear', maxit=4000, theta=0.5, omega=50.0):
    """Chạy Bregman Hyperplane Projection để giải bài toán SVM-feasibility.

    Parameters
    ----------
    geom    : str   – 'euclid' | 'mahal'
    X       : ndarray (m, d)
    b       : ndarray (m,) – nhãn {-1, +1}
    mapping : str   – 'linear' (mặc định) hoặc 'softmax'
    maxit   : int   – số vòng lặp tối đa
    theta   : float – tham số quán tính
    omega   : float – biên tìm kiếm cho s (|s_i| <= omega)

    Returns
    -------
    dict: z, s (hyperplane), hist (merit), accs (accuracy), iters, time, acc, final_phi
    """
    C, bvec, d, m = build_svm_sfp(X, b)
    n = d + m

    def mg(z):
        """Hàm merit phi(z) = 0.5 ||[Cz - b]_+||^2 và gradient."""
        res = np.maximum(C @ z - bvec, 0.0)
        return 0.5 * res @ res, C.T @ res

    # Tập ràng buộc hộp: s in [-omega, omega], xi >= 0
    lo    = np.concatenate([-omega * np.ones(d), np.zeros(m)])
    hi    = omega * np.ones(n)
    projC = lambda v: np.minimum(np.maximum(v, lo), hi)

    # Chiếu half-space theo hình học
    if geom == 'euclid':
        half = half_euc
    elif geom == 'mahal':
        alpha = np.sum(C * C, axis=0) + 1e-12   # preconditioning diagonal
        half  = lambda w, a, bb: half_mahal(w, a, bb, alpha)
    else:
        raise ValueError(f"Hình học không hợp lệ: {geom}")

    z0 = np.zeros(n)
    z1 = np.zeros(n)
    zprev, z = z0.copy(), z1.copy()
    hist = []
    accs = []
    t0   = time.perf_counter()

    for k in range(1, maxit + 1):
        eps  = 1.0 / (k + 1) ** 2
        dd   = z - zprev
        nd   = np.linalg.norm(dd)
        beta = theta if nd == 0 else min(theta, eps / nd)

        w       = z + beta * dd
        Phi, a  = mg(w)

        if np.linalg.norm(a) <= 1e-15:
            znew = projC(w)
        else:
            znew = projC(half(w, a, a @ w - Phi))

        s   = znew[:d]
        acc = float(np.mean(np.sign(X @ s) == b))
        hist.append(Phi)
        accs.append(acc)
        zprev, z = z, znew

        if Phi < 1e-8:
            break

    s = z[:d]
    return dict(
        z=z,
        s=s,
        hist=np.array(hist),
        accs=np.array(accs),
        iters=k,
        time=time.perf_counter() - t0,
        acc=float(np.mean(np.sign(X @ s) == b)),
        final_phi=hist[-1],
    )


# ─────────────────── Driver & Vẽ đồ thị ─────────────────────────────────────

if __name__ == '__main__':
    print("=" * 70)
    print("PHÂN LOẠI NHỊ PHÂN: Iris (Versicolor vs Virginica) — SVM Feasibility")
    print("Bài toán: Tìm z=(s,xi) sao cho Cz <= b  (NSFP-MOS)")
    print("=" * 70)

    X, b   = iris_instance()
    ml_out = {}

    for g in ('euclid', 'mahal'):
        r_res    = run_ml(g, X, b)
        ml_out[g] = r_res
        print(
            f"  {g:6s}:  "
            f"iter(Phi<1e-8)={r_res['iters']:4d}  "
            f"Phi={r_res['final_phi']:.2e}  "
            f"độ chính xác train={r_res['acc']*100:.2f}%  "
            f"t={r_res['time']:.2f}s"
        )

    # ── Vẽ đồ thị ──
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.5))

    styles = [
        ('euclid', '-',  '#1f77b4', 'Euclidean'),
        ('mahal',  '--', '#d62728', 'Mahalanobis'),
    ]

    for g, ls, col, lbl in styles:
        iters = np.arange(1, len(ml_out[g]['hist']) + 1)
        ax[0].semilogy(iters, ml_out[g]['hist'] + 1e-16, ls, color=col, lw=1.8, label=lbl)
        ax[1].plot(iters, 100 * ml_out[g]['accs'],       ls, color=col, lw=1.8, label=lbl)

    ax[0].set_title(r'Iris: merit $\Phi(z^k)$')
    ax[0].set_xlabel('vòng lặp k')
    ax[0].set_ylabel(r'$\Phi$')
    ax[0].grid(True, which='both', ls=':', alpha=.4)
    ax[0].legend(fontsize=8)

    ax[1].set_title('Iris: độ chính xác training')
    ax[1].set_xlabel('vòng lặp k')
    ax[1].set_ylabel('accuracy (%)')
    ax[1].grid(True, ls=':', alpha=.4)
    ax[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig('ml_iris.pdf', bbox_inches='tight')
    print("\nĐã lưu: ml_iris.pdf")

    # ── Xuất JSON ──
    out = {
        g: {
            'iters':     ml_out[g]['iters'],
            'acc':       ml_out[g]['acc'],
            'final_phi': ml_out[g]['final_phi'],
        }
        for g in ('euclid', 'mahal')
    }
    json.dump(out, open('results_ml.json', 'w'), indent=2, default=float)
    print("Đã lưu: results_ml.json")
