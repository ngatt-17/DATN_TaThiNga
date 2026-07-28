"""
mm_bregman_comparison_fixed.py
----------------------------------------------
So sánh trực tiếp:
  - MM-Euclid   (Algorithm 1, Xu et al. 2017)
  - MM-Bregman  (Algorithm 2, Xu et al. 2017)
      * mahal : phi(x) = 1/2 x^T diag(alpha) x  =>  d2phi(x) = diag(alpha)
      * kl    : phi(x) = sum x_i log x_i         =>  d2phi(x) = diag(1/x_i)
  - B-iHPM [de xuat] : Bregman projection, khong line search

Bai toan: NSFP-MOS
  U = R^n  (n=100),  m=3 mapping,  p=25
  C = [l, w]^n  (box constraint, l=0.05, w=20)
  D_j = {y : y <= b_j}  (half-space box)
  T_j(u)_i = (A_j u)_i + 0.5 c_ji ||u||^2

Formulation proximity function (Xu et al. eq.1 / eq.7):
  f(x)  = 1/2 sum_j w_j ||T_j(x) - P_{D_j}(T_j(x))||^2   [Euclid]
  f~(x) = sum_j w_j D_phi(P^phi_{D_j}(T_j(x)), T_j(x))   [Bregman]

Domain term: C enforce qua clip sau moi buoc. Trong formulation nay
  C duoc xu ly nhu mot rang buoc cung (hard constraint) bang phep chieu P_C,
  khong phai mot soft term co trong so v_i.
  => Domain Bregman penalty term = 0 trong gradient.
  => Gradient chi co range term.

THAY DOI SO VOI FILE CU (mm_bregman_comparison.py):
  1. [CHINH] mm_bregman_kl: DOI SANG ADDITIVE UPDATE (Algorithm 2 goc)
     - Bo multiplicative exp(-eta*step)
     - Dung v = clip(x-step, l, w) - x  (projected additive direction)
     - Armijo slope: dv = gf^T v  (khong phai -gf^T (x*step))
  2. [GIU NGUYEN] _gradient dung range-only (khong co domain Bregman penalty)
     vi C la hard constraint xu ly bang clip
  3. [GIU NGUYEN] _hessian: J.T @ J da dung tu file cu
  4. [GIU NGUYEN] mm_euclid, mm_bregman_mahal: logic additive khong doi
  5. Lam ro comment ve tung cong thuc va nguon goc
"""

import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nsfp_experiments import build_instance, merit, make_geometry, b_ihpm, SEED


# ======================================================================
# PRIMITIVES
# ======================================================================

def _jacobian(A_j, c_j, u):
    """
    Jacobian J_j(u) in R^{p x n}:
      T_j(u)_i = (A_j u)_i + 0.5 c_ji ||u||^2
      dT_j/du  = A_j + outer(c_j, u)          shape (p, n)

    Ref: bai toan NSFP-MOS, eq. T_j
    """
    return A_j + np.outer(c_j, u)   # (p, n)


def _anchors(inst, x):
    """
    z_j = P_{D_j}^{Euclid}(T_j(x))
    D_j = {y : y <= b_j}  =>  P_{D_j}(y) = min(y, b_j)  (element-wise)

    Dung cho ca 3 geometry. Ly do: trong surrogate g~(x|x_k) cua Xu et al.
    (Section 3), anchor z^j_k = P^zeta_{D_j}(T_j(x_k)) la Bregman projection.
    Tuy nhien voi D_j la half-space don gian va zeta = phi, Bregman projection
    thuong khong co dang closed-form don gian (can giai 1D Newton).
    Xu et al. trong IMRT case study dung Euclidean anchor lam xap xi --
    day la lua chon thuc hanh chuan trong literature.

    Ref: Xu et al. 2017, Section 3 va Section 6
    """
    uu = x @ x   # ||u||^2
    return [np.minimum(A @ x + 0.5 * c * uu, b)
            for A, c, b in zip(inst['A'], inst['c'], inst['b'])]


def _hessian_approx(inst, x, d2phi_diag, reg=1e-6):
    """
    Gauss-Newton Hessian cho MM surrogate:

      Euclid:  H_k = v*I + w * sum_j J_j^T J_j + reg*I
      Bregman: H_k = v*d2phi(x_k) + w * sum_j J_j^T J_j + reg*I
             (xap xi: bo cac term chua residual T_j - z^j_k, xem eq.(8))

    d2phi_diag : vector diag(d2phi(x_k)), shape (n,)
      - Euclid: ones(n)
      - Mahal : alpha  (hang so)
      - KL    : 1/x    (phu thuoc x_k)

    J shape (p, n)  =>  J.T @ J shape (n, n)  [DUNG: khong phai J @ J.T]

    Ref: Xu et al. 2017, eq. (5) va eq. (8)
    """
    n = inst['n']
    H = np.diag(d2phi_diag) + reg * np.eye(n)
    for A, c in zip(inst['A'], inst['c']):
        J  = _jacobian(A, c, x)   # (p, n)
        H += J.T @ J              # (n, n)
    return H


def _gradient_range(inst, x, z_list):
    """
    Gradient cua proximity function (range term):
      grad f(x) = sum_j J_j(x)^T (T_j(x) - z_j)

    Dung cho ca Euclid va Bregman (voi xap xi d2zeta = I trong range term,
    huong nhat quan voi Hessian Gauss-Newton).

    Domain term = 0 vi C la hard constraint xu ly bang clip,
    khong co Bregman penalty v_i D_phi(P^phi_{C_i}(x), x) trong formulation.

    Ref: Xu et al. 2017, eq. (3) (Euclid) va text truoc Algorithm 2 (Bregman)
    """
    uu = x @ x
    g  = np.zeros(inst['n'])
    for A, c, z in zip(inst['A'], inst['c'], z_list):
        T  = A @ x + 0.5 * c * uu   # T_j(x), shape (p,)
        J  = _jacobian(A, c, x)     # (p, n)
        g += J.T @ (T - z)          # (n,)
    return g


# ======================================================================
# MM-EUCLID (Algorithm 1, Xu et al. 2017)
# d2phi = I  =>  H_k = I + sum_j J_j^T J_j + reg*I
# ======================================================================

def mm_euclid(inst, tol=1e-10, maxit=5000, reg=1e-6,
               armijo_c=0.01, armijo_s=0.5):
    """
    MM + Gauss-Newton (Euclidean) + Armijo line search.
    Ref: Xu et al. 2017, Algorithm 1.

    Update:
      v        = P_C(x_k - H_k^{-1} grad f) - x_k    [projected direction]
      x_{k+1}  = P_C(x_k + eta * v)
    """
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

        v  = np.clip(x - step, l, w) - x   # projected direction
        dv = float(gf @ v)                  # directional derivative

        if dv >= -1e-20:   # fallback: projected gradient step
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
# MM-BREGMAN MAHAL (Algorithm 2, Xu et al. 2017)
# phi(x) = 1/2 x^T diag(alpha) x  =>  d2phi(x) = diag(alpha) (hang so)
# ======================================================================

def mm_bregman_mahal(inst, tol=1e-10, maxit=5000, reg=1e-6,
                      armijo_c=0.01, armijo_s=0.5):
    """
    MM + Gauss-Newton (Mahalanobis Bregman) + Armijo line search.
    Ref: Xu et al. 2017, Algorithm 2 voi phi(x) = 1/2 x^T diag(alpha) x.

    d2phi(x) = diag(alpha) -- HANG SO, khong phu thuoc x
    H_k = diag(alpha) + sum_j J_j^T J_j + reg*I

    Update: additive (Algorithm 2 goc, Mahal khong yeu cau x > 0)
      v       = P_C(x_k - H_k^{-1} grad f~) - x_k
      x_{k+1} = P_C(x_k + eta * v)
    """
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
# MM-BREGMAN KL (Algorithm 2, Xu et al. 2017)
# phi(x) = sum_i x_i log x_i  =>  d2phi(x) = diag(1/x_i)
# ======================================================================

def mm_bregman_kl(inst, tol=1e-10, maxit=5000, reg=1e-6,
                   armijo_c=0.01, armijo_s=0.5):
    """
    MM + Gauss-Newton (KL Bregman) + Armijo line search.
    Ref: Xu et al. 2017, Algorithm 2 voi phi(x) = sum_i x_i log x_i.

    d2phi(x_k) = diag(1/x_k)   -- phu thuoc x_k, yeu cau x_k > 0
    H_k = diag(1/x_k) + sum_j J_j^T J_j + reg*I

    Update: ADDITIVE (Algorithm 2 goc cua Xu et al.)
      v       = P_C(x_k - H_k^{-1} grad f~) - x_k
      x_{k+1} = P_C(x_k + eta * v)

    Armijo slope: dv = gf^T v   (directional derivative, can < 0)

    NOTE: File cu dung multiplicative exp(-eta*step) -- do la mirror descent,
    KHAC voi Algorithm 2 cua Xu et al. File nay sua lai dung additive
    dung nhu paper goc. Vi l = 0.05 > 0, clip dam bao x luon duong.

    THAY DOI CHINH so voi file cu:
      - Bo:   x * exp(clip(-eta*step, -500, 500))
      - Bo:   dv = -gf^T (x * step)
      - Them: v  = clip(x - step, l, w) - x    [additive projected]
      - Them: dv = gf^T v                       [slope dung cho Armijo]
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

        # --- ADDITIVE projected direction (Algorithm 2 goc) ---
        v  = np.clip(x - step, l, w) - x
        dv = float(gf @ v)   # directional derivative, phai < 0

        if dv >= -1e-20:   # fallback: projected gradient
            v  = np.clip(x - gf, l, w) - x
            dv = float(gf @ v)
            if dv >= -1e-20:
                hist.append(merit(inst, x)[0])
                break

        # --- Armijo backtracking (additive) ---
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
# CHAY SO SANH DAY DU
# ======================================================================

def run_full_comparison(inst=None, tol=1e-10, maxit=5000):
    if inst is None:
        inst = build_instance()

    print("=" * 80)
    print(f"So sanh MM (Alg.1 & Alg.2) voi Thuat toan 1  (tol={tol:.0e}, maxit={maxit})")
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
# VE BIEU DO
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
            (mm_key, c_mm, "--", 2.2, "MM"),
            (bi_key, c_bi, "-",  2.0, "Thuat toan 1"),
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
        ax.grid(True, which='both', ls=':', alpha=0.4)
        ax.legend(fontsize=9, loc='upper right')

    #fig.suptitle(
    #    "MM (Alg.1 & Alg.2, Xu et al. 2017)  vs  B-iHPM [de xuat]\n"
     #   "MM-KL: additive update (Algorithm 2 goc); B-iHPM: Bregman projection (closed-form)",
    #    fontsize=10
   # )
    plt.tight_layout()
    fig.savefig(savepath, bbox_inches='tight', dpi=150)
    print(f"Da luu: {savepath}")
    plt.close(fig)


# ======================================================================
# IN BANG TOM TAT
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
