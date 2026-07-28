"""
Ứng dụng 1: Phục hồi tín hiệu thưa không âm (Nonnegative Compressed Sensing)
bằng phương pháp Bregman Hyperplane Projection.

Tham khảo:
  - Thang-Anh-Trung [InertialBregman]: compressed sensing với quán tính
  - Thang-Trung-Hoai [Split]: thí nghiệm tín hiệu thưa

Bài toán: Tìm x >= 0, ||x||_1 <= r sao cho F x = y
  - Noiseless: tập nghiệm S != rỗng → lý thuyết hội tụ áp dụng được
  - Mục tiêu: phục hồi chính xác tín hiệu gốc x*

Hình học được hỗ trợ:
  - 'euclid': Euclidean / Landweber-CQ (cộng tính)
  - 'kl'    : KL-divergence / Entropic (nhân tính, bảo toàn dấu dương)
  - 'mahal' : Mahalanobis (preconditioning theo cột của F)
"""

import time
import json
import numpy as np
from scipy.optimize import brentq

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


def half_kl(w, a, b):
    """Chiếu KL-Bregman lên nửa không gian {x : a'x <= b}.

    Yêu cầu w > 0. Tìm lambda* > 0 duy nhất thoả
        psi(lambda) := sum_i a_i w_i exp(-lambda a_i) - b = 0
    bằng phương pháp Brent (Lemma 2.4(ii) trong paper).

    Ghi chú về tính đúng đắn:
      - psi(0) = <a,w> - b = Phi(w) > 0  (do s > 0)
      - psi(lambda) -> -b < 0 khi lambda -> +inf
        (các số hạng a_i < 0 làm exp(-lambda a_i) -> +inf nhưng bị clip tại 700,
         còn các số hạng a_i > 0 thì exp -> 0; tổng hợp lại psi -> -b < 0)
      => nghiệm tồn tại và duy nhất (psi đơn điệu giảm nghiêm ngặt).
    """
    s = a @ w - b
    if s <= 0:
        return w

    ex  = lambda lam: np.exp(np.clip(-lam * a, -700.0, 700.0))
    psi = lambda lam: float(np.sum(a * w * ex(lam))) - b

    # --- FIX: tìm cận trên hi sao cho psi(hi) < 0 ---
    hi = 1.0
    while psi(hi) > 0:
        hi *= 2.0
        if hi > 1e12:
            # Lý thuyết đảm bảo nghiệm tồn tại; nếu đến đây thì có lỗi số học
            raise ValueError(
                f"half_kl: không tìm được cận trên cho Brent "
                f"(psi(1e12)={psi(hi):.3e}, b={b:.3e}). "
                "Kiểm tra lại w > 0 và b = <a,w> - Phi(w)."
            )

    lam = brentq(psi, 0.0, hi, xtol=1e-13, rtol=1e-13, maxiter=200)
    return w * ex(lam)


# ─────────────────── Tạo dữ liệu Compressed Sensing ─────────────────────────

def cs_instance(L=1024, K=512, m=30, seed=SEED):
    """Tạo một bài toán CS ngẫu nhiên.

    Parameters
    ----------
    L : int  – chiều tín hiệu
    K : int  – số phép đo (K < L)
    m : int  – số spike (độ thưa)
    seed : int

    Returns
    -------
    dict với các khoá: F, y, x (nghiệm chuẩn), r (||x*||_1), L, K, m, idx
    """
    rng = np.random.default_rng(seed)
    x = np.zeros(L)
    idx = rng.choice(L, m, replace=False)
    x[idx] = rng.uniform(0.5, 2.0, m)          # spike không âm
    F = rng.standard_normal((K, L)) / np.sqrt(K)
    y = F @ x                                   # noiseless
    return dict(F=F, y=y, x=x, r=float(x.sum()), L=L, K=K, m=m, idx=idx)


# ─────────────────── Chiếu lên tập ràng buộc C ───────────────────────────────

def projC_euc(v, r):
    """Chiếu Euclidean lên {x >= 0, sum(x) <= r} (simplex mở rộng)."""
    x = np.maximum(v, 0.0)
    if x.sum() <= r:
        return x
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - r
    ind = np.arange(1, len(u) + 1)
    rho = ind[u - css / ind > 0][-1]
    theta = css[rho - 1] / rho
    return np.maximum(v - theta, 0.0)


def projC_kl(v, r):
    """Chiếu KL lên {x > 0, sum(x) <= r} (tỉ lệ đơn giản)."""
    s = v.sum()
    return v if s <= r else r * v / s


def projC_mahal(v, r, alpha):
    """Chiếu Mahalanobis lên {x >= 0, sum(x) <= r}."""
    vp = np.maximum(v, 0.0)
    if vp.sum() <= r:
        return vp
    f = lambda nu: float(np.sum(np.maximum(v - nu / alpha, 0.0))) - r
    hi = 1.0
    while f(hi) > 0 and hi < 1e15:
        hi *= 2.0
    nu = brentq(f, 0.0, hi, xtol=1e-12, maxiter=200)
    return np.maximum(v - nu / alpha, 0.0)


# ─────────────────── Thuật toán chính ────────────────────────────────────────

def run_cs(geom, inst, maxit=6000, theta=0.3):
    """Chạy Bregman Hyperplane Projection để phục hồi tín hiệu.

    Parameters
    ----------
    geom  : str   – 'euclid' | 'kl' | 'mahal'
    inst  : dict  – kết quả từ cs_instance()
    maxit : int   – số vòng lặp tối đa
    theta : float – tham số quán tính

    Returns
    -------
    dict: x (nghiệm), mse (lịch sử), iters, it_mse4, time, final_mse

    Ghi chú: điều kiện dừng dùng MSE < 1e-10 (biết x*, chỉ cho thực nghiệm).
    Paper dùng Phi(u^k) <= 1e-10.
    """
    F, y, xstar, r, L = inst['F'], inst['y'], inst['x'], inst['r'], inst['L']

    # Gradient của hàm merit f(x) = 0.5 ||Fx - y||^2
    mg = lambda x: (0.5 * np.dot(F @ x - y, F @ x - y), F.T @ (F @ x - y))

    # Khởi tạo theo hình học
    if geom == 'euclid':
        half  = half_euc
        projC = lambda v: projC_euc(v, r)
        prep  = lambda v: v
        u0    = np.zeros(L)
    elif geom == 'kl':
        half  = half_kl
        projC = lambda v: projC_kl(v, r)
        prep  = lambda v: np.maximum(v, 1e-12)
        u0    = projC(np.full(L, r / L))
    elif geom == 'mahal':
        alpha = np.sum(F * F, axis=0)
        half  = lambda w, a, b: half_mahal(w, a, b, alpha)
        projC = lambda v: projC_mahal(v, r, alpha)
        prep  = lambda v: v
        u0    = np.zeros(L)
    else:
        raise ValueError(f"Hình học không hợp lệ: {geom}")

    u1 = projC(np.full(L, r / L))
    uprev, u = u0.copy(), u1.copy()
    mse = []
    t0  = time.perf_counter()
    it4 = None

    for k in range(1, maxit + 1):
        eps  = 1.0 / (k + 1) ** 2
        dd   = u - uprev
        nd   = np.linalg.norm(dd)
        beta = theta if nd == 0 else min(theta, eps / nd)

        w = prep(u + beta * dd)
        Phi, a = mg(w)

        if np.linalg.norm(a) <= 1e-15:
            unew = projC(w)
        else:
            unew = projC(half(w, a, a @ w - Phi))

        m_ = float(np.sum((unew - xstar) ** 2) / L)
        mse.append(m_)
        uprev, u = u, unew

        if it4 is None and m_ < 1e-4:
            it4 = k
        if m_ < 1e-10:
            break

    return dict(
        x=u,
        mse=np.array(mse),
        iters=k,
        it_mse4=it4,
        time=time.perf_counter() - t0,
        final_mse=mse[-1],
    )


# ─────────────────── Driver & Vẽ đồ thị ─────────────────────────────────────

if __name__ == '__main__':
    print("=" * 70)
    print("PHỤC HỒI TÍN HIỆU THƯA KHÔNG ÂM (L=1024, K=512)")
    print("Bài toán: Tìm x >= 0, ||x||_1 <= r  sao cho  Fx = y")
    print("=" * 70)

    cs_out = {}
    for m in (10, 20, 30):
        inst = cs_instance(m=m)
        row  = {}
        for g in ('euclid', 'kl'):
            r_res    = run_cs(g, inst)
            row[g]   = r_res
            print(
                f"  m={m:2d}  {g:6s}:  "
                f"it(MSE<1e-4)={str(r_res['it_mse4']):>5}  "
                f"MSE cuối={r_res['final_mse']:.2e}  "
                f"iter={r_res['iters']:4d}  "
                f"t={r_res['time']:.2f}s"
            )
        cs_out[m] = (inst, row)

    # ── Vẽ đồ thị ──
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    inst30, row30 = cs_out[30]
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.5))

    # Tín hiệu phục hồi
    # Vẽ Euclid và KL trước để nằm phía dưới stem
    ax[0].plot(row30['euclid']['x'], '.', color='#1f77b4', ms=3,
               label='Euclid', zorder=3)
    ax[0].plot(row30['kl']['x'],     's', color='#2ca02c', ms=3,
               label='KL (entropic)', zorder=3)
    # Vẽ x* thực lên trên cùng
    ax[0].stem(
        inst30['x'], linefmt='k-', markerfmt='ko',
        basefmt=' ', label='x* thực'
    )
    ax[0].set_title('Tín hiệu phục hồi (m=30)')
    ax[0].set_xlabel('Chỉ số')
    # Đặt legend theo thứ tự cố định: Euclid, KL, x*
    handles, labels = ax[0].get_legend_handles_labels()
    order = [labels.index('Euclid'), labels.index('KL (entropic)'),
             labels.index('x* thực')]
    ax[0].legend([handles[i] for i in order],
                 [labels[i]  for i in order], fontsize=8)

    # Đường cong MSE
    for g, ls, col, lbl in [
        ('euclid', '-',  '#1f77b4', 'Euclid'),
        ('kl',     ':',  '#2ca02c', 'KL (entropic)'),
    ]:
        h = row30[g]['mse']
        ax[1].semilogy(np.arange(1, len(h) + 1), h, ls, color=col, lw=1.8, label=lbl)

    ax[1].set_title('MSE phục hồi (m=30)')
    ax[1].set_xlabel('Vòng lặp k')
    ax[1].set_ylabel('MSE')
    ax[1].legend(fontsize=8)
    # Chú thích: KL dừng ở ~1e-8 là đúng lý thuyết (interior-point, không về đúng 0)
    ax[1].annotate('KL: interior-point,\noff-support → ~1e-8\n(đúng lý thuyết)',
                   xy=(5500, row30['kl']['mse'][-1]),
                   xytext=(3500, row30['kl']['mse'][-1] * 30),
                   fontsize=7, color='#2ca02c',
                   arrowprops=dict(arrowstyle='->', color='#2ca02c', lw=0.8))

    plt.tight_layout()
    fig.savefig('signal_recovery.pdf', bbox_inches='tight')
    print("\nĐã lưu: signal_recovery.pdf")

    # ── Xuất JSON ──
    out = {
        m: {
            g: {
                'it_mse4':   cs_out[m][1][g]['it_mse4'],
                'final_mse': cs_out[m][1][g]['final_mse'],
                'iters':     cs_out[m][1][g]['iters'],
            }
            for g in ('euclid', 'kl')
        }
        for m in (10, 20, 30)
    }
    json.dump(out, open('results_signal.json', 'w'), indent=2, default=float)
    print("Đã lưu: results_signal.json")