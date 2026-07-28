"""
Ứng dụng: Phân loại nhị phân (Iris: Versicolor vs Virginica) bằng SVM
thông qua bài toán khả thi NSFP-MOS với Bregman Hyperplane Projection.

Phiên bản mở rộng: T PHI TUYẾN với xấp xỉ Softmax (Định nghĩa 4.5)

Thay vì xử lý từng ràng buộc riêng lẻ (Cu <= d, chiều 2m),
ràng buộc được nhóm lại thành 2 nhóm và xấp xỉ bằng softmax:

    T(u) = [ µ(C1 u),  µ(C2 u) ]^T  ∈ R^2

    tập đích B = { y ∈ R^2 : y <= (-1, 0)^T }

trong đó µ(x) = (1/γ) log( Σ exp(γ x_i) ) là hàm log-sum-exp (softmax).

Tham khảo: Định nghĩa 4.5, Chương 4 — tài liệu đính kèm.

Hình học được hỗ trợ:
  - 'euclid' : Euclidean
  - 'mahal'  : Mahalanobis (preconditioning theo năng lượng đặc trưng)

Biến thể gamma:
  - 'exp'    : γ_k = exp(0.01 k)
  - 'log'    : γ_k = ln(k + 1)   (mặc định, ổn định hơn)
  - 'fixed'  : γ cố định (truyền vào scalar)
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
    """
    d    = load_iris()
    X, t = d.data, d.target
    mask = (t == 1) | (t == 2)
    X    = X[mask]
    lab  = t[mask]
    b    = np.where(lab == 1, -1.0, 1.0)
    X    = (X - X.mean(0)) / X.std(0)
    X    = np.hstack([X, np.ones((X.shape[0], 1))])
    return X, b


# ─────────────────── Xây dựng hệ bất phương trình SVM ────────────────────────

def build_svm_sfp(X, b):
    """Xây dựng ma trận ràng buộc Cz <= bvec cho SVM soft-margin.

    Hệ gồm 2m ràng buộc:
      C1 (m x (d+m)): -diag(b) X s - xi <= -1   (phân loại đúng)
      C2 (m x (d+m)): -xi <= 0                   (xi không âm)

    Returns
    -------
    C1   : ndarray (m, d+m)
    C2   : ndarray (m, d+m)
    C    : ndarray (2m, d+m)  — tuyến tính baseline (nếu cần)
    bvec : ndarray (2m,)
    d    : int
    m    : int
    """
    m, d = X.shape
    C1   = np.hstack([-(b[:, None] * X), -np.eye(m)])
    C2   = np.hstack([np.zeros((m, d)), -np.eye(m)])
    C    = np.vstack([C1, C2])
    bvec = np.concatenate([-np.ones(m), np.zeros(m)])
    return C1, C2, C, bvec, d, m


# ─────────────────── Softmax (log-sum-exp) và gradient ───────────────────────

def softmax_val(x, gamma):
    """µ(x) = (1/γ) log Σ exp(γ x_i)  — tính ổn định theo max trick."""
    c = x.max()
    return c + np.log(np.sum(np.exp(gamma * (x - c)))) / gamma


def softmax_grad(x, gamma):
    """∇_x µ(x) = softmax(γ x)  —  phân phối xác suất."""
    c  = x.max()
    e  = np.exp(gamma * (x - c))
    return e / e.sum()


# ─────────────────── Hàm merit & gradient cho T PHI TUYẾN ─────────────────────

def merit_softmax(z, C1, C2, gamma):
    """Φ(z) = 0.5 * [µ(C1 z) - (-1)]_+^2 + 0.5 * [µ(C2 z) - 0]_+^2

    T(z) = [µ(C1 z), µ(C2 z)]^T ∈ R^2
    B    = { y ∈ R^2 : y <= (-1, 0)^T }

    Trả về: Phi (scalar), grad (vector chiều n = d+m)
    """
    v1 = softmax_val(C1 @ z, gamma)
    v2 = softmax_val(C2 @ z, gamma)

    r1 = max(v1 - (-1.0), 0.0)   # vi phạm ràng buộc 1: µ(C1 z) <= -1
    r2 = max(v2 -   0.0,  0.0)   # vi phạm ràng buộc 2: µ(C2 z) <=  0

    Phi = 0.5 * (r1**2 + r2**2)

    # gradient theo z:
    # ∂Φ/∂z = r1 * (∂µ(C1 z)/∂z) + r2 * (∂µ(C2 z)/∂z)
    #        = r1 * C1^T ∇_x µ(C1 z) + r2 * C2^T ∇_x µ(C2 z)
    g1 = softmax_grad(C1 @ z, gamma)
    g2 = softmax_grad(C2 @ z, gamma)

    grad = r1 * (C1.T @ g1) + r2 * (C2.T @ g2)
    return Phi, grad


# ─────────────────── Thuật toán chính — SOFTMAX ──────────────────────────────

def run_ml_softmax(geom, X, b,
                   gamma_scheme='log', gamma_fixed=10.0,
                   maxit=4000, theta=0.5, omega=50.0):
    """Chạy Bregman Hyperplane Projection với T phi tuyến (softmax).

    Parameters
    ----------
    geom         : 'euclid' | 'mahal'
    X            : ndarray (m, d)
    b            : ndarray (m,)
    gamma_scheme : 'exp' | 'log' | 'fixed'
    gamma_fixed  : float – chỉ dùng khi gamma_scheme='fixed'
    maxit        : int
    theta        : float – tham số quán tính
    omega        : float – biên hộp cho s

    Returns
    -------
    dict: z, s, hist, accs, iters, time, acc, final_phi, gammas
    """
    C1, C2, C, bvec, d, m = build_svm_sfp(X, b)
    n = d + m

    # Hàm merit phi tuyến dùng softmax
    def mg(z, k):
        if gamma_scheme == 'exp':
            gamma = np.exp(0.01 * k)
        elif gamma_scheme == 'log':
            gamma = np.log(k + 1) + 1e-6   # +eps tránh log(1)=0
        else:
            gamma = gamma_fixed
        return merit_softmax(z, C1, C2, gamma), gamma

    # Tập ràng buộc hộp: s ∈ [-omega, omega], xi >= 0
    lo    = np.concatenate([-omega * np.ones(d), np.zeros(m)])
    hi    = omega * np.ones(n)
    projC = lambda v: np.minimum(np.maximum(v, lo), hi)

    # Chiếu half-space theo hình học
    if geom == 'euclid':
        half = half_euc
    elif geom == 'mahal':
        # Preconditioning: dùng cả C1 và C2
        alpha = np.sum(C * C, axis=0) + 1e-12
        half  = lambda w, a, bb: half_mahal(w, a, bb, alpha)
    else:
        raise ValueError(f"Hình học không hợp lệ: {geom}")

    z0 = np.zeros(n)
    z1 = np.zeros(n)
    zprev, z = z0.copy(), z1.copy()
    hist   = []
    accs   = []
    gammas = []
    t0     = time.perf_counter()

    for k in range(1, maxit + 1):
        eps  = 1.0 / (k + 1) ** 2
        dd   = z - zprev
        nd   = np.linalg.norm(dd)
        beta = theta if nd == 0 else min(theta, eps / nd)

        w = z + beta * dd
        (Phi, a), gamma = mg(w, k)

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
        gammas=np.array(gammas),
    )


# ─────────────────── Baseline tuyến tính (so sánh) ───────────────────────────

def run_ml_linear(geom, X, b, maxit=4000, theta=0.5, omega=50.0):
    """Baseline: T tuyến tính T(z) = Cz, chiều 2m (từ code gốc)."""
    C1, C2, C, bvec, d, m = build_svm_sfp(X, b)
    n = d + m

    def mg(z):
        res = np.maximum(C @ z - bvec, 0.0)
        return 0.5 * res @ res, C.T @ res

    lo    = np.concatenate([-omega * np.ones(d), np.zeros(m)])
    hi    = omega * np.ones(n)
    projC = lambda v: np.minimum(np.maximum(v, lo), hi)

    if geom == 'euclid':
        half = half_euc
    elif geom == 'mahal':
        alpha = np.sum(C * C, axis=0) + 1e-12
        half  = lambda w, a, bb: half_mahal(w, a, bb, alpha)

    zprev, z = np.zeros(n), np.zeros(n)
    hist = []; accs = []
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
        hist.append(Phi); accs.append(acc)
        zprev, z = z, znew
        if Phi < 1e-8:
            break

    s = z[:d]
    return dict(z=z, s=s, hist=np.array(hist), accs=np.array(accs),
                iters=k, time=time.perf_counter()-t0,
                acc=float(np.mean(np.sign(X@s)==b)), final_phi=hist[-1])


# ─────────────────── Driver & Vẽ đồ thị ─────────────────────────────────────

if __name__ == '__main__':
    print("=" * 72)
    print("PHÂN LOẠI NHỊ PHÂN: Iris (Versicolor vs Virginica)")
    print("Bài toán NSFP-MOS — T PHI TUYẾN qua xấp xỉ Softmax (Định nghĩa 4.5)")
    print("=" * 72)

    X, b = iris_instance()

    results = {}

    # ── Tuyến tính (baseline) ──
    print("\n[A] T TUYẾN TÍNH  (chiều đầu ra: 2m)")
    for g in ('euclid', 'mahal'):
        r = run_ml_linear(g, X, b)
        results[f'linear_{g}'] = r
        print(f"  {g:6s}:  iter={r['iters']:4d}  Phi={r['final_phi']:.2e}"
              f"  acc={r['acc']*100:.2f}%  t={r['time']:.2f}s")

    # ── Phi tuyến softmax: γ_k = ln(k+1) ──
    print("\n[B] T PHI TUYẾN  (chiều đầu ra: 2)   γ_k = ln(k+1)")
    for g in ('euclid', 'mahal'):
        r = run_ml_softmax(g, X, b, gamma_scheme='log')
        results[f'softmax_log_{g}'] = r
        print(f"  {g:6s}:  iter={r['iters']:4d}  Phi={r['final_phi']:.2e}"
              f"  acc={r['acc']*100:.2f}%  t={r['time']:.2f}s"
              f"  γ_final={r['gammas'][-1]:.3f}")

    # ── Phi tuyến softmax: γ_k = exp(0.01k) ──
    print("\n[C] T PHI TUYẾN  (chiều đầu ra: 2)   γ_k = exp(0.01k)")
    for g in ('euclid', 'mahal'):
        r = run_ml_softmax(g, X, b, gamma_scheme='exp')
        results[f'softmax_exp_{g}'] = r
        print(f"  {g:6s}:  iter={r['iters']:4d}  Phi={r['final_phi']:.2e}"
              f"  acc={r['acc']*100:.2f}%  t={r['time']:.2f}s"
              f"  γ_final={r['gammas'][-1]:.3f}")

    # ─── Vẽ đồ thị ───────────────────────────────────────────────────────────
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    #fig.suptitle(
        #"Iris SVM — So sánh T tuyến tính vs T phi tuyến (softmax)\n"
        #r"$T(u)=Cu$ (chiều $2m$) vs $T(u)=[\mu(\mathbf{C}_1 u),\mu(\mathbf{C}_2 u)]^\top$ (chiều 2)",
        #fontsize=12)

    color_map = {
        'linear_euclid':      ('#1f77b4', '-',  'Linear / Euclid'),
        'linear_mahal':       ('#aec7e8', '--', 'Linear / Mahal'),
        'softmax_log_euclid': ('#d62728', '-',  r'Softmax $\gamma_k=\ln(k+1)$ / Euclid'),
        'softmax_log_mahal':  ('#ff9896', '--', r'Softmax $\gamma_k=\ln(k+1)$ / Mahal'),
        'softmax_exp_euclid': ('#2ca02c', '-',  r'Softmax $\gamma_k=e^{0.01k}$ / Euclid'),
        'softmax_exp_mahal':  ('#98df8a', '--', r'Softmax $\gamma_k=e^{0.01k}$ / Mahal'),
    }

    # Row 0: Merit phi (log scale), Row 1: Accuracy
    for key, (col, ls, lbl) in color_map.items():
        r = results[key]
        iters = np.arange(1, len(r['hist']) + 1)
        axes[0, 0].semilogy(iters, r['hist'] + 1e-16, ls, color=col, lw=1.6, label=lbl)
        #axes[1, 0].plot(iters, 100 * r['accs'],        ls, color=col, lw=1.6)
        axes[1, 0].plot(iters, 100 * r['accs'], ls, color=col, lw=1.6, label=lbl)

    #axes[0, 0].set_title(r'Tất cả phương pháp — Merit $\Phi(z^k)$')
    axes[0, 0].set_xlabel('Vòng lặp k')
    axes[0, 0].set_ylabel(r'$\Phi$')
    axes[0, 0].grid(True, which='both', ls=':', alpha=.4)
    axes[0, 0].legend(fontsize=6)

    #axes[1, 0].set_title('Tất cả phương pháp — Accuracy (%)')
    axes[1, 0].set_xlabel('Vòng lặp k')
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].grid(True, ls=':', alpha=.4)
    axes[1, 0].legend(fontsize=6)
    
    # Subplot chi tiết: Linear vs Softmax-log (Euclid)
    ax_phi  = axes[0, 1]
    ax_acc  = axes[1, 1]
    for key in ('linear_euclid', 'softmax_log_euclid', 'softmax_exp_euclid'):
        col, ls, lbl = color_map[key]
        r = results[key]; iters = np.arange(1, len(r['hist']) + 1)
        ax_phi.semilogy(iters, r['hist'] + 1e-16, ls, color=col, lw=1.8, label=lbl)
        ax_acc.plot(iters, 100 * r['accs'], ls, color=col, lw=1.8, label=lbl)

    #ax_phi.set_title('So sánh — Euclid')
    ax_phi.set_xlabel('Vòng lặp k')
    ax_phi.set_ylabel(r'$\Phi$')
    ax_phi.grid(True, which='both', ls=':', alpha=.4)
    ax_phi.legend(fontsize=7)

    #ax_acc.set_title('So sánh — Euclid: Accuracy')
    ax_acc.set_xlabel('Vòng lặp k')
    ax_acc.set_ylabel('Accuracy (%)')
    ax_acc.grid(True, ls=':', alpha=.4)
    ax_acc.legend(fontsize=7)

    # Subplot chi tiết: Mahal
    ax_phi2 = axes[0, 2]
    ax_acc2 = axes[1, 2]
    for key in ('linear_mahal', 'softmax_log_mahal', 'softmax_exp_mahal'):
        col, ls, lbl = color_map[key]
        r = results[key]; iters = np.arange(1, len(r['hist']) + 1)
        ax_phi2.semilogy(iters, r['hist'] + 1e-16, ls, color=col, lw=1.8, label=lbl)
        ax_acc2.plot(iters, 100 * r['accs'], ls, color=col, lw=1.8, label=lbl)

    #ax_phi2.set_title('So sánh — Mahal')
    ax_phi2.set_xlabel('Vòng lặp k')
    ax_phi2.set_ylabel(r'$\Phi$')
    ax_phi2.grid(True, which='both', ls=':', alpha=.4)
    ax_phi2.legend(fontsize=7)

    #ax_acc2.set_title('So sánh — Mahal: Accuracy')
    ax_acc2.set_xlabel('Vòng lặp k')
    ax_acc2.set_ylabel('Accuracy (%)')
    ax_acc2.grid(True, ls=':', alpha=.4)
    ax_acc2.legend(fontsize=7)

    plt.tight_layout()
    fig.savefig('ml_iris_softmax.pdf', bbox_inches='tight')
    print("\nĐã lưu: ml_iris_softmax.pdf")

    # ── Xuất JSON ──
    out = {
        k: {
            'iters':     results[k]['iters'],
            'acc':       results[k]['acc'],
            'final_phi': results[k]['final_phi'],
        }
        for k in results
    }
    json.dump(out, open('results_softmax.json', 'w'),
              indent=2, default=float)
    print("Đã lưu: results_softmax.json")

    # ── In bảng tổng hợp ──
    print("\n" + "─" * 72)
    print(f"{'Phương pháp':<38} {'Iters':>6} {'Phi_final':>12} {'Acc %':>8} {'Time(s)':>8}")
    print("─" * 72)
    labels = {
        'linear_euclid':      'Linear / Euclid',
        'linear_mahal':       'Linear / Mahal',
        'softmax_log_euclid': 'Softmax γ=ln(k+1) / Euclid',
        'softmax_log_mahal':  'Softmax γ=ln(k+1) / Mahal',
        'softmax_exp_euclid': 'Softmax γ=exp(0.01k) / Euclid',
        'softmax_exp_mahal':  'Softmax γ=exp(0.01k) / Mahal',
    }
    for k, lbl in labels.items():
        r = results[k]
        print(f"  {lbl:<36} {r['iters']:>6d} {r['final_phi']:>12.4e}"
              f" {r['acc']*100:>7.2f}% {r['time']:>8.2f}s")
    print("─" * 72)
