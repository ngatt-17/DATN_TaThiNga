"""
Ứng dụng: Phân loại ĐA LỚP (Iris: Setosa, Versicolor, Virginica) bằng SVM
One-vs-All (OvA) thông qua bài toán khả thi NSFP-MOS với Bregman Hyperplane
Projection (B-iHPM).

Chiến lược One-vs-All:
  Với K = 3 lớp, giải K bài toán SVM nhị phân độc lập (lớp c vs còn lại),
  mỗi bài toán cho một cặp (s_c, xi_c) — ký hiệu giống svm_classification.py
  và svm_softmax_classification.py.
  Dự đoán: argmax_c <x, s_c>

Biến thể ánh xạ T:
  - 'linear'  : T(z) = Cz  (chiều đầu ra 2m) — như run_ml_linear()
  - 'softmax' : T(z) = [µ(C1 z), µ(C2 z)]^T (chiều đầu ra 2) — như run_ml_softmax()

Hình học: 'euclid' | 'mahal'

Quy ước ký hiệu thống nhất với file nhị phân:
  X      : (m, d) — đặc trưng đã chuẩn hoá + cột bias
  b_c    : (m,)   — nhãn nhị phân {-1, +1} cho bài toán con thứ c
  z = (s, xi) : biến tối ưu, s ∈ R^d (siêu phẳng), xi ∈ R^m (slack)
  C1     : (m, d+m) — ràng buộc phân loại   -diag(b_c) X s - xi <= -1
  C2     : (m, d+m) — ràng buộc slack        -xi <= 0
  C      : (2m, d+m) = vstack(C1, C2)
  bvec   : (2m,)  = [-1,...,-1, 0,...,0]
  Phi    : hàm merit = 0.5 ||[Cz - bvec]_+||^2  (linear)
           hoặc       0.5([µ(C1 z)+1]_+^2 + [µ(C2 z)]_+^2)  (softmax)
  a      : gradient ∇Phi(w)
  beta_k : tham số quán tính
  eps_k  : = 1/(k+1)^2  (summable)
  theta  : ngưỡng quán tính tối đa
  omega  : biên hộp cho s, tức C = {(s,xi): ||s||_inf <= omega, xi >= 0}
"""

import time
import json
import numpy as np
from sklearn.datasets import load_iris

SEED = 2024

# ─────────────────── Bregman half-space projections ──────────────────────────
# (giống hệt svm_classification.py và svm_softmax_classification.py)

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


# ─────────────────── Chuẩn bị dữ liệu Iris (3 lớp) ───────────────────────────

def iris_instance():
    """Tải và chuẩn hoá toàn bộ dữ liệu Iris (3 lớp).

    Returns
    -------
    X      : ndarray, shape (150, 5)  – đặc trưng đã chuẩn hoá + cột bias
    labels : ndarray, shape (150,)    – nhãn gốc {0, 1, 2}
                                         0 = Setosa, 1 = Versicolor, 2 = Virginica
    """
    d = load_iris()
    X, labels = d.data, d.target
    X = (X - X.mean(0)) / X.std(0)               # chuẩn hoá z-score
    X = np.hstack([X, np.ones((X.shape[0], 1))])  # thêm cột bias
    return X, labels


# ─────────────────── Xây dựng hệ bất phương trình SVM ────────────────────────
# (giống build_svm_sfp() trong svm_softmax_classification.py — trả về C1, C2, C, bvec)

def build_svm_sfp(X, b):
    """Xây dựng ma trận ràng buộc Cz <= bvec cho SVM soft-margin.

    Hệ gồm 2m ràng buộc:
      C1 (m, d+m): -diag(b) X s - xi <= -1   (phân loại đúng với lề)
      C2 (m, d+m): -xi <= 0                   (biến slack không âm)

    Parameters
    ----------
    X : ndarray (m, d)  – dữ liệu (đã có bias)
    b : ndarray (m,)    – nhãn {-1, +1}

    Returns
    -------
    C1   : ndarray (m, d+m)
    C2   : ndarray (m, d+m)
    C    : ndarray (2m, d+m)
    bvec : ndarray (2m,)
    d    : int – số chiều đặc trưng (kể cả bias)
    m    : int – số mẫu
    """
    m, d = X.shape
    C1   = np.hstack([-(b[:, None] * X), -np.eye(m)])  # -diag(b)X | -I
    C2   = np.hstack([np.zeros((m, d)), -np.eye(m)])    #     0     | -I
    C    = np.vstack([C1, C2])                          # (2m, d+m)
    bvec = np.concatenate([-np.ones(m), np.zeros(m)])
    return C1, C2, C, bvec, d, m


# ─────────────────── Softmax (log-sum-exp) và gradient ───────────────────────
# (giống hệt svm_softmax_classification.py)

def softmax_val(x, gamma):
    """µ(x) = (1/γ) log Σ exp(γ x_i)  — tính ổn định theo max trick."""
    c = x.max()
    return c + np.log(np.sum(np.exp(gamma * (x - c)))) / gamma


def softmax_grad(x, gamma):
    """∇_x µ(x) = softmax(γ x)  — phân phối xác suất."""
    c = x.max()
    e = np.exp(gamma * (x - c))
    return e / e.sum()


def merit_softmax(z, C1, C2, gamma):
    """Φ^γ(z) = 0.5 * [µ(C1 z) + 1]_+^2 + 0.5 * [µ(C2 z)]_+^2

    T(z) = [µ(C1 z), µ(C2 z)]^T ∈ R^2
    B    = { y ∈ R^2 : y <= (-1, 0)^T }

    Trả về: Phi (scalar), grad (vector chiều d+m)
    """
    v1 = softmax_val(C1 @ z, gamma)
    v2 = softmax_val(C2 @ z, gamma)

    r1 = max(v1 - (-1.0), 0.0)   # vi phạm: µ(C1 z) <= -1
    r2 = max(v2 -   0.0,  0.0)   # vi phạm: µ(C2 z) <=  0

    Phi  = 0.5 * (r1**2 + r2**2)
    g1   = softmax_grad(C1 @ z, gamma)
    g2   = softmax_grad(C2 @ z, gamma)
    grad = r1 * (C1.T @ g1) + r2 * (C2.T @ g2)
    return Phi, grad


# ─────────────────── B-iHPM cho một bài toán nhị phân — T TUYẾN TÍNH ─────────
# Tương đương run_ml_linear() trong svm_softmax_classification.py,
# nhưng trả về thêm gradnorms để vẽ đồ thị như file OvA cũ.

def run_ml_linear(geom, X, b, maxit=4000, theta=0.5, omega=50.0):
    """B-iHPM với T(z) = Cz tuyến tính (chiều đầu ra 2m).

    Parameters
    ----------
    geom  : 'euclid' | 'mahal'
    X     : ndarray (m, d)
    b     : ndarray (m,) — nhãn {-1, +1}
    maxit : int
    theta : float — ngưỡng quán tính
    omega : float — biên hộp cho s

    Returns
    -------
    dict: s, hist, accs, gradnorms, iters, time, acc, final_phi
    """
    C1, C2, C, bvec, d, m = build_svm_sfp(X, b)
    n = d + m

    def mg(z):
        """Phi(z) = 0.5 ||[Cz - bvec]_+||^2,  ∇Phi = C^T [Cz - bvec]_+."""
        res = np.maximum(C @ z - bvec, 0.0)
        return 0.5 * res @ res, C.T @ res

    lo    = np.concatenate([-omega * np.ones(d), np.zeros(m)])
    hi    = omega * np.ones(n)
    projC = lambda v: np.minimum(np.maximum(v, lo), hi)

    if geom == 'euclid':
        half = half_euc
    elif geom == 'mahal':
        #alpha = np.sum(C * C, axis=0) + 1e-12
        ##raw   = np.sum(C * C, axis=0) + 1e-12
        ##alpha = np.full(n, raw.mean())
        raw   = np.sum(C * C, axis=0) + 1e-12
        alpha = raw.copy()
        ratio = raw[:d].mean() / raw[d:].mean()  # ≈ 150/2 = 75
        alpha[d:] *= ratio   # xi block: 2 × 75 = 150 ≈ alpha_s
        half  = lambda w, a, bb: half_mahal(w, a, bb, alpha)
    else:
        raise ValueError(f"Hình học không hợp lệ: {geom}")

    zprev, z = np.zeros(n), np.zeros(n)
    hist      = []
    accs      = []
    gradnorms = []
    t0        = time.perf_counter()

    for k in range(1, maxit + 1):
        eps  = 1.0 / (k + 1) ** 2
        dd   = z - zprev
        nd   = np.linalg.norm(dd)
        beta = theta if nd == 0 else min(theta, eps / nd)

        w      = z + beta * dd
        Phi, a = mg(w)
        gradnorms.append(np.linalg.norm(a))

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
        s=s,
        hist=np.array(hist),
        accs=np.array(accs),
        gradnorms=np.array(gradnorms),
        iters=k,
        time=time.perf_counter() - t0,
        acc=float(np.mean(np.sign(X @ s) == b)),
        final_phi=hist[-1],
    )


# ─────────────────── B-iHPM cho một bài toán nhị phân — T SOFTMAX ─────────────
# Tương đương run_ml_softmax() trong svm_softmax_classification.py.

def run_ml_softmax(geom, X, b,
                   gamma_scheme='log', gamma_fixed=10.0,
                   maxit=4000, theta=0.5, omega=50.0):
    """B-iHPM với T^γ(z) = [µ_γ(C1 z), µ_γ(C2 z)]^T phi tuyến (chiều đầu ra 2).

    Parameters
    ----------
    geom         : 'euclid' | 'mahal'
    X            : ndarray (m, d)
    b            : ndarray (m,) — nhãn {-1, +1}
    gamma_scheme : 'log' | 'exp' | 'fixed'
                   'log'   → γ_k = ln(k+1)  + 1e-6
                   'exp'   → γ_k = exp(0.01 k)
                   'fixed' → γ_k = gamma_fixed
    gamma_fixed  : float — chỉ dùng khi gamma_scheme='fixed'
    maxit        : int
    theta        : float — ngưỡng quán tính
    omega        : float — biên hộp cho s

    Returns
    -------
    dict: s, hist, accs, gradnorms, gammas, iters, time, acc, final_phi
    """
    C1, C2, C, bvec, d, m = build_svm_sfp(X, b)
    n = d + m

    def mg(z, k):
        if gamma_scheme == 'log':
            gamma = np.log(k + 1) + 1e-6
        elif gamma_scheme == 'exp':
            gamma = np.exp(0.01 * k)
        else:
            gamma = gamma_fixed
        return merit_softmax(z, C1, C2, gamma), gamma

    lo    = np.concatenate([-omega * np.ones(d), np.zeros(m)])
    hi    = omega * np.ones(n)
    projC = lambda v: np.minimum(np.maximum(v, lo), hi)

    if geom == 'euclid':
        half = half_euc
    elif geom == 'mahal':
        #alpha = np.sum(C * C, axis=0) + 1e-12
        #alpha = np.sum(C1 * C1, axis=0) + np.sum(C2 * C2, axis=0) + 1e-12
        ##raw   = np.sum(C * C, axis=0) + 1e-12
        ##alpha = np.full(n, raw.mean())
        ###raw   = np.sum(C * C, axis=0) + 1e-12
        ###alpha = raw.copy()
        ###ratio = raw[:d].mean() / raw[d:].mean()  # ≈ 150/2 = 75
        ###alpha[d:] *= ratio   # xi block: 2 × 75 = 150 ≈ alpha_s
        alpha1 = np.max(C1 * C1, axis=0)   # (d+m,) — năng lượng nhóm 1 (phân loại+margin)
        alpha2 = np.max(C2 * C2, axis=0)   # (d+m,) — năng lượng nhóm 2 (slack >=0)
        alpha  = alpha1 + alpha2 + 1e-12
        half  = lambda w, a, bb: half_mahal(w, a, bb, alpha)
    else:
        raise ValueError(f"Hình học không hợp lệ: {geom}")

    zprev, z  = np.zeros(n), np.zeros(n)
    hist      = []
    accs      = []
    gradnorms = []
    gammas    = []
    t0        = time.perf_counter()

    for k in range(1, maxit + 1):
        eps  = 1.0 / (k + 1) ** 2
        dd   = z - zprev
        nd   = np.linalg.norm(dd)
        beta = theta if nd == 0 else min(theta, eps / nd)

        w             = z + beta * dd
        (Phi, a), gamma = mg(w, k)
        gradnorms.append(np.linalg.norm(a))
        gammas.append(gamma)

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
        #linear_phi = 0.5 * np.sum(np.maximum(C @ znew - bvec, 0.0)**2)
        #if Phi < 1e-8 and linear_phi < 1e-4:
          #break

    s = z[:d]
    return dict(
        s=s,
        hist=np.array(hist),
        accs=np.array(accs),
        gradnorms=np.array(gradnorms),
        gammas=np.array(gammas),
        iters=k,
        time=time.perf_counter() - t0,
        acc=float(np.mean(np.sign(X @ s) == b)),
        final_phi=hist[-1],
    )


# ─────────────────── One-vs-All: gọi K bài toán nhị phân con ─────────────────

CLASS_NAMES = ['Setosa', 'Versicolor', 'Virginica']


def run_one_vs_all(X, labels, geom, mapping='linear', **kwargs):
    """Giải K = 3 bài toán SVM nhị phân (One-vs-All) và đánh giá accuracy.

    Với mỗi lớp c ∈ {0,1,2}, đặt:
        b_c[i] = +1 nếu labels[i] == c, -1 nếu không

    rồi gọi run_ml_linear() hoặc run_ml_softmax() — đúng như svm_classification.py
    và svm_softmax_classification.py làm cho bài toán nhị phân.

    Dự đoán cuối: argmax_c <x, s_c>

    Parameters
    ----------
    X       : ndarray (m_total, d)
    labels  : ndarray (m_total,) — nhãn {0, 1, 2}
    geom    : 'euclid' | 'mahal'
    mapping : 'linear' | 'softmax'
    **kwargs: truyền thẳng sang run_ml_linear / run_ml_softmax
              (ví dụ: gamma_scheme='log', maxit=4000, theta=0.5, omega=50.0)

    Returns
    -------
    dict:
      s_list        : list[ndarray]  — K vector siêu phẳng s_c
      iters_list    : list[int]      — số vòng lặp mỗi bài toán con
      hist_list     : list[ndarray]  — lịch sử Phi mỗi bài toán con
      accs_list     : list[ndarray]  — lịch sử acc nhị phân mỗi bài toán con
      gradnorms_list: list[ndarray]  — ||∇Phi(w^k)|| mỗi bài toán con
      gammas_list   : list[ndarray]  — lịch sử γ_k (chỉ có khi mapping='softmax')
      acc_ova       : float          — accuracy đa lớp One-vs-All (training)
      time          : float          — tổng thời gian (giây)
    """
    K  = len(CLASS_NAMES)
    s_list         = []
    iters_list     = []
    hist_list      = []
    accs_list      = []
    gradnorms_list = []
    gammas_list    = []
    t0             = time.perf_counter()

    for c in range(K):
        # Bài toán nhị phân: lớp c là +1, còn lại là -1  (giống svm_classification.py)
        b_c = np.where(labels == c, 1.0, -1.0)

        if mapping == 'linear':
            r = run_ml_linear(geom, X, b_c, **kwargs)
        elif mapping == 'softmax':
            r = run_ml_softmax(geom, X, b_c, **kwargs)
        else:
            raise ValueError(f"mapping không hợp lệ: {mapping}")

        s_list.append(r['s'])
        iters_list.append(r['iters'])
        hist_list.append(r['hist'])
        accs_list.append(r['accs'])
        gradnorms_list.append(r['gradnorms'])
        if mapping == 'softmax':
            gammas_list.append(r['gammas'])

    # Dự đoán đa lớp: argmax_c <x, s_c>
    scores   = X @ np.array(s_list).T    # (m_total, K)
    preds    = np.argmax(scores, axis=1)
    acc_ova  = float(np.mean(preds == labels))

    out = dict(
        s_list=s_list,
        iters_list=iters_list,
        hist_list=hist_list,
        accs_list=accs_list,
        gradnorms_list=gradnorms_list,
        acc_ova=acc_ova,
        time=time.perf_counter() - t0,
    )
    if mapping == 'softmax':
        out['gammas_list'] = gammas_list
    return out


# ─────────────────── Driver & Vẽ đồ thị ─────────────────────────────────────

if __name__ == '__main__':
    print("=" * 72)
    print("PHÂN LOẠI ĐA LỚP: Iris (Setosa / Versicolor / Virginica) — One-vs-All")
    print("K = 3 bài toán NSFP-MOS nhị phân độc lập, mỗi lớp một cặp (s_c, xi_c)")
    print("=" * 72)

    X, labels = iris_instance()
    m_total, d = X.shape
    print(f"m = {m_total} mẫu,  d = {d} chiều (kể bias),  K = 3 lớp")

    results = {}

    # ── [A] T tuyến tính ──────────────────────────────────────────────────────
    print("\n[A] T TUYẾN TÍNH  (chiều đầu ra mỗi bài toán con: 2m)")
    for g in ('euclid', 'mahal'):
        r = run_one_vs_all(X, labels, geom=g, mapping='linear')
        results[f'linear_{g}'] = r
        print(f"  {g:6s}:  iters/lớp = {r['iters_list']}"
              f"  |  acc OvA = {r['acc_ova']*100:.2f}%"
              f"  |  t = {r['time']:.4f}s")

    # ── [B] T phi tuyến softmax, γ_k = ln(k+1) ───────────────────────────────
    print("\n[B] T PHI TUYẾN softmax  (chiều đầu ra: 2)   γ_k = ln(k+1)")
    for g in ('euclid', 'mahal'):
        r = run_one_vs_all(X, labels, geom=g, mapping='softmax', gamma_scheme='log')
        results[f'softmax_log_{g}'] = r
        gf = [r['gammas_list'][c][-1] for c in range(3)]
        print(f"  {g:6s}:  iters/lớp = {r['iters_list']}"
              f"  |  acc OvA = {r['acc_ova']*100:.2f}%"
              f"  |  γ_final = {[f'{v:.3f}' for v in gf]}"
              f"  |  t = {r['time']:.4f}s")

    # ── [C] T phi tuyến softmax, γ_k = exp(0.01k) ────────────────────────────
    print("\n[C] T PHI TUYẾN softmax  (chiều đầu ra: 2)   γ_k = exp(0.01k)")
    for g in ('euclid', 'mahal'):
        r = run_one_vs_all(X, labels, geom=g, mapping='softmax', gamma_scheme='exp')
        results[f'softmax_exp_{g}'] = r
        gf = [r['gammas_list'][c][-1] for c in range(3)]
        print(f"  {g:6s}:  iters/lớp = {r['iters_list']}"
              f"  |  acc OvA = {r['acc_ova']*100:.2f}%"
              f"  |  γ_final = {[f'{v:.3f}' for v in gf]}"
              f"  |  t = {r['time']:.4f}s")

    # ─── Vẽ đồ thị: ||∇Phi(w^k)|| theo vòng lặp ─────────────────────────────
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    #fig.suptitle(
       # "Iris One-vs-All — So sánh T tuyến tính vs T phi tuyến (softmax)\n"
        #r"Mỗi panel: $\|\nabla\Phi(w^k)\|$ cho 3 bộ phân loại nhị phân con",
       # fontsize=12,
    #)

    method_panels = [
        ('linear_euclid',       r'Tuyến tính / Euclid',                   axes[0, 0]),
        ('linear_mahal',        r'Tuyến tính / Mahal',                    axes[1, 0]),
        ('softmax_log_euclid',  r'Phi tuyến $\gamma_k=\ln(k+1)$ / Euclid',        axes[0, 1]),
        ('softmax_log_mahal',   r'Phi tuyến $\gamma_k=\ln(k+1)$ / Mahal',         axes[1, 1]),
        ('softmax_exp_euclid',  r'Phi tuyến $\gamma_k=e^{0.01k}$ / Euclid',       axes[0, 2]),
        ('softmax_exp_mahal',   r'Phi tuyến $\gamma_k=e^{0.01k}$ / Mahal',        axes[1, 2]),
    ]

    colors = ['#1f77b4', '#d62728', '#2ca02c']  # Setosa, Versicolor, Virginica

    for key, title, ax in method_panels:
        r = results[key]
        for c in range(3):
            gn    = r['gradnorms_list'][c]
            iters = np.arange(1, len(gn) + 1)
            ax.semilogy(iters, gn + 1e-16, color=colors[c], lw=1.6,
                        label=f'{CLASS_NAMES[c]} vs Rest')
        acc_str = f"acc = {r['acc_ova']*100:.1f}%"
        ax.set_title(f"{title}\n{acc_str}", fontsize=9)
        ax.set_xlabel('Vòng lặp k')
        ax.set_ylabel(r'$\|\nabla\Phi(w^k)\|$')
        ax.grid(True, which='both', ls=':', alpha=0.4)
        ax.legend(fontsize=7)

    plt.tight_layout()
    fig.savefig('ml_iris_ova.pdf', bbox_inches='tight')
    print("\nĐã lưu: ml_iris_ova.pdf")

    # ── Xuất JSON ──────────────────────────────────────────────────────────────
    out_json = {
        k: {
            'iters_list': results[k]['iters_list'],
            'acc_ova':    results[k]['acc_ova'],
            'time':       results[k]['time'],
        }
        for k in results
    }
    json.dump(out_json,
              open('results_iris_ova.json', 'w'),
              indent=2, default=float)
    print("Đã lưu: results_iris_ova.json")

    # ── Bảng tổng hợp ─────────────────────────────────────────────────────────
    labels_map = {
        'linear_euclid':       'Linear / Euclid',
        'linear_mahal':        'Linear / Mahal',
        'softmax_log_euclid':  'Softmax γ=ln(k+1) / Euclid',
        'softmax_log_mahal':   'Softmax γ=ln(k+1) / Mahal',
        'softmax_exp_euclid':  'Softmax γ=exp(0.01k) / Euclid',
        'softmax_exp_mahal':   'Softmax γ=exp(0.01k) / Mahal',
    }
    print("\n" + "─" * 78)
    print(f"{'Phương pháp':<32} {'Iters (3 lớp)':>20} {'Acc OvA %':>10} {'Time(s)':>8}")
    print("─" * 78)
    for k, lbl in labels_map.items():
        r = results[k]
        print(f"  {lbl:<30} {str(r['iters_list']):>20}"
              f" {r['acc_ova']*100:>9.2f}% {r['time']:>8.4f}s")
    print("─" * 78)