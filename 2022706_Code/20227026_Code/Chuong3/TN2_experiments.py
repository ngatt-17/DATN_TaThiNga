"""
Thực nghiệm 2
"""

import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nsfp_experiments import build_instance, merit, make_geometry, b_ihpm, SEED


# ======================================================================
# Các hàm phụ trợ
# ======================================================================

def _jacobian(A_j, c_j, u):
    """
    Jacobian J_j(u) in R^{p x n}:
      T_j(u)_i = (A_j u)_i + 0.5 c_ji ||u||^2
      dT_j/du  = A_j + outer(c_j, u)          shape (p, n)
    """
    return A_j + np.outer(c_j, u)   # (p, n)


def _anchors(inst, x):
    """
    Tính điểm neo z_j = P_{D_j}^{Euclid}(T_j(x)) cho từng ánh xạ j.
    """
    uu = x @ x   # ||u||^2
    return [np.minimum(A @ x + 0.5 * c * uu, b)
            for A, c, b in zip(inst['A'], inst['c'], inst['b'])]


def _hessian_approx(inst, x, d2phi_diag, reg=1e-6):
    """
    Xấp xỉ Gauss-Newton của Hessian MM
    """
    n = inst['n']
    H = np.diag(d2phi_diag) + reg * np.eye(n)
    for A, c in zip(inst['A'], inst['c']):
        J  = _jacobian(A, c, x)   # (p, n)
        H += J.T @ J              # (n, n)
    return H


def _gradient_range(inst, x, z_list):
    """
    Gradient của hàm proximity (chỉ số hạng range term):
      grad f(x) = sum_j J_j(x)^T (T_j(x) - z_j)
    """
    uu = x @ x
    g  = np.zeros(inst['n'])
    for A, c, z in zip(inst['A'], inst['c'], z_list):
        T  = A @ x + 0.5 * c * uu   # T_j(x), shape (p,)
        J  = _jacobian(A, c, x)     # (p, n)
        g += J.T @ (T - z)          # (n,)
    return g


# ======================================================================
# MM-EUCLID (Thuật toán 1, Xu et al. 2017)
# ======================================================================

def mm_euclid(inst, tol=1e-10, maxit=5000, reg=1e-6, armijo_c=0.01, armijo_s=0.5):
    n  = inst['n']
    l, w = inst['l'], inst['w']
    d2phi = np.ones(n)   # d2phi = I
    x = np.clip(np.full(n, 2.0), l, w)
    hist = []
    t0   = time.perf_counter()

    for k in range(1, maxit + 1):
        z  = _anchors(inst, x)
        gf = _gradient_range(inst, x, z)
        H  = _hessian_approx(inst, x, d2phi, reg)

        try:
            step = np.linalg.solve(H, gf)   # H_k^{-1} grad f
        except np.linalg.LinAlgError:
            step = gf

        v  = np.clip(x - step, l, w) - x   
        dv = float(gf @ v)                  

        if dv >= -1e-20:   
            v  = np.clip(x - gf, l, w) - x
            dv = float(gf @ v)
            if dv >= -1e-20:
                hist.append(merit(inst, x)[0])
                break

        # Armijo backtracking
        f0  = merit(inst, x)[0]
        eta = 1.0
        for _ in range(60):
            xn = np.clip(x + eta * v, l, w)
            if merit(inst, xn)[0] <= f0 + armijo_c * eta * dv:
                break
            eta *= armijo_s

        x     = np.clip(x + eta * v, l, w)
        Phi_k = merit(inst, x)[0]
        hist.append(Phi_k)
        if Phi_k < tol:
            break

    return dict(u=x, iters=k, time=time.perf_counter()-t0,
                hist=np.array(hist), Phi=float(hist[-1]))


# ======================================================================
# MM-BREGMAN MAHAL (Thuật toán 2, Xu et al. 2017)
# ======================================================================

def mm_bregman_mahal(inst, tol=1e-10, maxit=5000, reg=1e-6, armijo_c=0.01, armijo_s=0.5):
    n  = inst['n']
    l, w = inst['l'], inst['w']
    al = inst['alpha']   # diag(alpha), shape (n,)
    x  = np.clip(np.full(n, 2.0), l, w)
    hist = []
    t0   = time.perf_counter()

    for k in range(1, maxit + 1):
        z  = _anchors(inst, x)
        gf = _gradient_range(inst, x, z)
        H  = _hessian_approx(inst, x, al, reg)

        try:
            step = np.linalg.solve(H, gf)
        except np.linalg.LinAlgError:
            step = gf

        v  = np.clip(x - step, l, w) - x
        dv = float(gf @ v)

        if dv >= -1e-20:
            v  = np.clip(x - gf, l, w) - x
            dv = float(gf @ v)
            if dv >= -1e-20:
                hist.append(merit(inst, x)[0])
                break

        f0  = merit(inst, x)[0]
        eta = 1.0
        for _ in range(60):
            xn = np.clip(x + eta * v, l, w)
            if merit(inst, xn)[0] <= f0 + armijo_c * eta * dv:
                break
            eta *= armijo_s

        x     = np.clip(x + eta * v, l, w)
        Phi_k = merit(inst, x)[0]
        hist.append(Phi_k)
        if Phi_k < tol:
            break

    return dict(u=x, iters=k, time=time.perf_counter()-t0,
                hist=np.array(hist), Phi=float(hist[-1]))


# ======================================================================
# MM-BREGMAN KL (Thuật toán 2, Xu et al. 2017)
# ======================================================================

def mm_bregman_kl(inst, tol=1e-10, maxit=5000, reg=1e-6, armijo_c=0.01, armijo_s=0.5):
    """
    Cập nhật: cộng tính (Thuật toán 2 gốc của Xu et al.)
        v       = P_C(x_k - H_k^{-1} grad f~) - x_k
        x_{k+1} = P_C(x_k + eta * v)
    Độ dốc Armijo: dv = gf^T v  (đạo hàm theo hướng, cần < 0)
    Sử dụng cập nhật cộng tính đúng theo Thuật toán 2 của Xu et al. 2017. 
    Vì l = 0.05 > 0, phép chiếu lên [l, w] đảm bảo x luôn dương.
    """
    n  = inst['n']
    l, w = inst['l'], inst['w']
    # x0 = 2.0 trong [l,w], dam bao x > 0
    x  = np.clip(np.full(n, 2.0), l, w)
    hist = []
    t0   = time.perf_counter()

    for k in range(1, maxit + 1):
        # d2phi(x_k) = diag(1/x_k), clamp de tranh chia cho 0
        d2phi = 1.0 / np.maximum(x, 1e-10)

        z  = _anchors(inst, x)
        gf = _gradient_range(inst, x, z)
        H  = _hessian_approx(inst, x, d2phi, reg)

        try:
            step = np.linalg.solve(H, gf)   # H_k^{-1} grad f~
        except np.linalg.LinAlgError:
            step = gf

        v  = np.clip(x - step, l, w) - x
        dv = float(gf @ v)   

        if dv >= -1e-20:   
            v  = np.clip(x - gf, l, w) - x
            dv = float(gf @ v)
            if dv >= -1e-20:
                hist.append(merit(inst, x)[0])
                break

        # --- Armijo backtracking ---
        f0  = merit(inst, x)[0]
        eta = 1.0
        for _ in range(60):
            xn = np.clip(x + eta * v, l, w)   # clip giu x > 0
            if merit(inst, xn)[0] <= f0 + armijo_c * eta * dv:
                break
            eta *= armijo_s

        x     = np.clip(x + eta * v, l, w)
        Phi_k = merit(inst, x)[0]
        hist.append(Phi_k)
        if Phi_k < tol:
            break

    return dict(u=x, iters=k, time=time.perf_counter()-t0,
                hist=np.array(hist), Phi=float(hist[-1]))


# ======================================================================
# So sánh
# ======================================================================

def run_full_comparison(inst=None, tol=1e-10, maxit=5000):
    if inst is None:
        inst = build_instance()

    print("=" * 80)
    print(f"So sánh MM (Thuật toán 1 & 2, Xu et al. 2017) với Thuật toán 1  (tol={tol:.0e}, maxit={maxit})")
    print(f"  n={inst['n']}, m={inst['m']}, p={inst['p']}, "
          f"cond(alpha)={inst['alpha'].max()/inst['alpha'].min():.0f}")
    print("=" * 80)

    groups = [
        ("-------------",       None,              None,                                  None),
        ("MM-Euclid [Alg.1, Xu17]",         mm_euclid,         {},                                    "euclid"),
        ("Thuat toan 1(Euclid)",        b_ihpm,            {"geom": make_geometry("euclid", inst)}, "euclid"),
        ("-------------",           None,              None,                                  None),
        ("MM-Bregman(Mahalanobis) [Alg.2]",       mm_bregman_mahal,  {},                                    "mahal"),
        ("Thuat toan 1(Mahalanobis)",         b_ihpm,            {"geom": make_geometry("mahal", inst)},  "mahal"),
        ("-------------",              None,              None,                                  None),
        ("MM-Bregman(KL) [Alg.2]",          mm_bregman_kl,     {},                                    "kl"),
        ("Thuat toan 1(KL)",            b_ihpm,            {"geom": make_geometry("kl", inst)},     "kl"),
    ]

    results = {}
    fmt_hdr = f"{'Thuat toan':>38} | {'Iter':>6} | {'Time(s)':>8} | {'Phi_final':>11} | Line search"
    print(fmt_hdr)
    print("-" * 80)

    for label, fn, kw, geom_tag in groups:
        if fn is None:
            print(f"\n{label}")
            continue

        kw2 = dict(tol=tol, maxit=maxit)
        if "geom" in kw:
            kw2["geom"] = kw["geom"]
            r = fn(inst, **kw2)
            ls_tag = "Khong"
        else:
            r = fn(inst, **kw2)
            ls_tag = "Co (Armijo)"

        results[label] = r
        print(f"  {label:>36} | {r['iters']:>6d} | {r['time']:>8.4f} | "
              f"{r['Phi']:>11.2e} | {ls_tag}")

    print("=" * 80)
    return results


# ======================================================================
# Vẽ biểu đồ
# ======================================================================

def plot_by_geometry(results, tol=1e-10, savepath='mm_bregman_vs_bihpm.pdf'):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    colors = {
        0: ("#e377c2", "#1f77b4"),
        1: ("#8c564b", "#d62728"),
        2: ("#bcbd22", "#2ca02c"),
    }
    key_groups = [
        ("Euclid", "MM-Euclid [Alg.1, Xu17]",   "Thuat toan 1(Euclid)"),
        ("Mahalanobis",     "MM-Bregman(Mahalanobis) [Alg.2]",  "Thuat toan 1(Mahalanobis)"),
        ("KL",        "MM-Bregman(KL) [Alg.2]",     "Thuat toan 1(KL)"),
    ]

    for idx, (ax, (gname, mm_key, bi_key)) in enumerate(zip(axes, key_groups)):
        c_mm, c_bi = colors[idx]
        for key, col, ls, lw, tag in [
            (mm_key, c_mm, "--", 2.2, "Thuật toán MM"),
            (bi_key, c_bi, "-",  2.0, "Thuật toán 1"),
        ]:
            if key not in results:
                continue
            h = results[key]['hist']
            ax.semilogy(np.arange(1, len(h)+1), h,
                        ls, color=col, lw=lw,
                        label=f"{tag}  ({results[key]['iters']})")

        ax.axhline(tol, color='gray', ls=':', lw=1.0, label=f"tol={tol:.0e}")
        ax.set_title(f"Hàm sinh {gname}", fontsize=11, fontweight='bold')
        ax.set_xlabel(r"Số vòng lặp $k$")
        ax.set_ylabel(r"$\Phi(u^k)$")
        #ax.grid(True, which='both', ls=':', alpha=0.4)
        ax.legend(fontsize=9, loc='upper right')

    plt.tight_layout()
    fig.savefig(savepath, bbox_inches='tight', dpi=150)
    print(f"Đã lưu: {savepath}")
    plt.close(fig)


# ======================================================================
# Bảng tóm tắt
# ======================================================================

def print_summary_table(results):
    print("\n" + "=" * 80)
    print("BANG TOM TAT")
    print("=" * 80)
    print(f"{'Geometry':>10} | {'Thuat toan':>30} | {'Iter':>6} | {'Time(s)':>8} | Line search")
    print("-" * 80)

    pairs = [
        ("Euclid", "MM-Euclid [Alg.1, Xu17]",   "Thuat toan 1(Euclid)"),
        ("Mahal",  "MM-Bregman(Mahalanobis) [Alg.2]",  "Thuat toan 1(Mahalanobis)"),
        ("KL",     "MM-Bregman(KL) [Alg.2]",     "Thuat toan 1(KL)"),
    ]

    for gname, mm_key, bi_key in pairs:
        for key, ls_tag in [(mm_key, "Co (Armijo)"), (bi_key, "Khong")]:
            if key not in results:
                continue
            r = results[key]
            short = "MM" if "MM" in key else "Thuat toan 1"
            print(f"  {gname:>8} | {short + ' (' + gname + ')':>30} | "
                  f"{r['iters']:>6d} | {r['time']:>8.4f} | {ls_tag}")
        print()

    print("=" * 80)


# ======================================================================
# MAIN
# ======================================================================

if __name__ == '__main__':
    inst    = build_instance()
    results = run_full_comparison(inst, tol=1e-10, maxit=5000)
    print_summary_table(results)
    plot_by_geometry(results, tol=1e-10, savepath='mm_bregman_vs_bihpm.pdf')
