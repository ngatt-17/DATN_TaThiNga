"""
Sparse Logistic Regression via Bregman Hyperplane Projection Methods
====================================================================
Implements BiHPM and BRiHPM (Algorithms 1 & 2) with:
  - Euclidean geometry  : g(u) = 0.5 ||u||^2
  - Mahalanobis geometry: g(u) = 0.5 u^T A u  (A = diagonal feature precision)

Problem — NSFP-MOS formulation:
  Variables  z = (xi, x)  in  R^N x R^d
  Constraint C = { z : xi >= 0,  sum(xi) + gamma*||x||_1 <= R }
             where R = alpha + N*M
  Operators  T_i(z) = f_i(x) - xi_i,   f_i(x) = M + log(1 + exp(-b_i <a_i,x>))
  Output     D_i = R_-  (free-disposal cone K_i = R_+)
  Merit      Phi(z) = 0.5 * sum_i  max(T_i(z), 0)^2

Fixes vs original:
  1. bproj_H_mahalanobis: removed meaningless dummy N line; use explicit n_xi param.
  2. proj_Ck (BRiHPM): subgradient of c(z) = sum(xi_i) + gamma*||x||_1 - R
     is (1_N, gamma*sign(x)) — valid for the linearised half-space around wk
     (no spurious (.)_+ on xi since wk is always kept in C after first proj).

Iteration settings (this revision):
  3. theta = 0.5 : inertia upper bound (must be in [0,1), see Algorithm 1).
  4. tol   = 5e-3: stopping tolerance on the merit Phi(u^k).
  5. ALL max_iter caps set to 4000 (BiHPM and BRiHPM alike); this is purely
     a safety ceiling now.
  6. Each run in `run()` uses the default patience/min_delta plateau check
     together with the tol check: it stops as soon as EITHER Phi(u^k) <= tol
     or progress has plateaued for `patience` iterations — whichever comes
     first — instead of being forced to use all 4000 iterations.
"""

from matplotlib import ticker
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time


# ─────────────────────────────────────────────────────────────────
#  DATA
# ─────────────────────────────────────────────────────────────────
def load_data(seed=42, test_size=0.2):
    data = load_breast_cancer()
    X, y_raw = data.data, data.target
    b = 2 * y_raw - 1                          # labels in {-1, +1}
    X_tr, X_te, b_tr, b_te = train_test_split(
        X, b, test_size=test_size, random_state=seed, stratify=b)
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)
    return X_tr, X_te, b_tr, b_te, data.feature_names


# ─────────────────────────────────────────────────────────────────
#  MERIT FUNCTION AND GRADIENT
#
#  Phi(z) = 0.5 * sum_i (T_i(z))_+^2
#  T_i(z) = f_i(x) - xi_i
#  f_i(x) = M + log(1 + exp(-b_i <a_i, x>))
#
#  grad_{xi_i} T_i = -1
#  grad_x      T_i = grad_x f_i = -b_i a_i / (1 + exp(b_i <a_i, x>))
#
#  grad_z Phi = sum_i (T_i)_+ * grad_z T_i
#             = ( -(T_i)_+ ,  sum_i (T_i)_+ * grad_x f_i )
# ─────────────────────────────────────────────────────────────────
def merit_and_grad(z, A_data, b_labels, M, N):
    xi = z[:N]
    x  = z[N:]

    scores = b_labels * (A_data @ x)          # b_i <a_i, x>,  shape (N,)
    fi     = M + np.log1p(np.exp(-scores))    # f_i(x) > 0,    shape (N,)
    Ti     = fi - xi                           # T_i(z),        shape (N,)
    res    = np.maximum(Ti, 0.0)              # (T_i)_+,       shape (N,)

    Phi = 0.5 * np.dot(res, res)

    # grad_x f_i = -b_i a_i / (1 + exp(b_i <a_i, x>))
    denom  = 1.0 + np.exp(scores)            # shape (N,)
    gx_fi  = -(b_labels[:, None] * A_data) / denom[:, None]   # (N, d)

    g_xi = -res                              # shape (N,)
    g_x  = res @ gx_fi                      # shape (d,)  = sum_i res_i * gx_fi_i
    grad = np.concatenate([g_xi, g_x])

    return Phi, grad


# ─────────────────────────────────────────────────────────────────
#  EUCLIDEAN PROJECTION ONTO C
#
#  C = { (xi, x) : xi >= 0,  sum(xi) + gamma*||x||_1 <= R }
#
#  KKT (Lagrange mult. mu >= 0):
#    xi_i* = (z_xi_i - mu)_+
#    x_j*  = sign(z_xj) * max(|z_xj| - mu*gamma, 0)
#  Find mu >= 0 s.t. h(mu) = sum(xi*) + gamma*||x*||_1 = R  (bisection).
# ─────────────────────────────────────────────────────────────────
def proj_C_euclidean(z, N, gamma, R):
    z_xi = z[:N]
    z_x  = z[N:]

    # Clip xi to nonneg first; if already feasible, return immediately.
    xi0 = np.maximum(z_xi, 0.0)
    if np.sum(xi0) + gamma * np.sum(np.abs(z_x)) <= R + 1e-12:
        return np.concatenate([xi0, z_x])

    def h(mu):
        xi_mu = np.maximum(z_xi - mu, 0.0)
        x_mu  = np.sign(z_x) * np.maximum(np.abs(z_x) - mu * gamma, 0.0)
        return np.sum(xi_mu) + gamma * np.sum(np.abs(x_mu)) - R

    lo, hi = 0.0, max(np.max(np.abs(z_xi)), np.max(np.abs(z_x))) + 1.0
    while h(hi) > 0:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if h(mid) > 0:
            lo = mid
        else:
            hi = mid
    mu     = 0.5 * (lo + hi)
    xi_out = np.maximum(z_xi - mu, 0.0)
    x_out  = np.sign(z_x) * np.maximum(np.abs(z_x) - mu * gamma, 0.0)
    return np.concatenate([xi_out, x_out])


# ─────────────────────────────────────────────────────────────────
#  MAHALANOBIS PROJECTION ONTO C
#
#  Full metric A_full = diag(I_N, A_x),  A_x = diag(a_diag).
#  A_full^{-1} = diag(I_N, A_x^{-1}) = diag(1_N, a_inv_diag).
#
#  KKT with Mahalanobis inner product:
#    xi_i* = (z_xi_i - mu)_+
#    x_j*  = sign(z_xj) * max(|z_xj| - mu*gamma*a_inv_diag_j, 0)
#  (The xi block has identity metric, so it behaves as Euclidean.)
# ─────────────────────────────────────────────────────────────────
def proj_C_mahalanobis(z, N, gamma, R, a_inv_diag):
    """
    a_inv_diag : shape (d,) — diagonal of A_x^{-1} (feature block only).
    """
    z_xi = z[:N]
    z_x  = z[N:]

    xi0 = np.maximum(z_xi, 0.0)
    if np.sum(xi0) + gamma * np.sum(np.abs(z_x)) <= R + 1e-12:
        return np.concatenate([xi0, z_x])

    def h(mu):
        xi_mu = np.maximum(z_xi - mu, 0.0)
        x_mu  = np.sign(z_x) * np.maximum(
                    np.abs(z_x) - mu * gamma * a_inv_diag, 0.0)
        return np.sum(xi_mu) + gamma * np.sum(np.abs(x_mu)) - R

    lo, hi = 0.0, max(np.max(np.abs(z_xi)),
                      np.max(np.abs(z_x) / (a_inv_diag + 1e-30))) + 1.0
    while h(hi) > 0:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if h(mid) > 0:
            lo = mid
        else:
            hi = mid
    mu     = 0.5 * (lo + hi)
    xi_out = np.maximum(z_xi - mu, 0.0)
    x_out  = np.sign(z_x) * np.maximum(
                 np.abs(z_x) - mu * gamma * a_inv_diag, 0.0)
    return np.concatenate([xi_out, x_out])


# ─────────────────────────────────────────────────────────────────
#  BREGMAN PROJECTION ONTO HALF-SPACE  H = { u : <a, u> <= b_val }
#
#  Euclidean:
#    bproj_H(w) = w - (<a,w> - b_val) / ||a||^2 * a
#
#  Mahalanobis  (A_full = diag(I_N, A_x)):
#    bproj_H(w) = w - (<a,w> - b_val) / <a, A_full^{-1} a> * A_full^{-1} a
#    A_full^{-1} a = (a[:N],  a_inv_diag * a[N:])
# ─────────────────────────────────────────────────────────────────
def bproj_H_euclidean(w, a, b_val):
    resid = np.dot(a, w) - b_val
    if resid <= 1e-15:
        return w.copy()
    return w - (resid / np.dot(a, a)) * a


def bproj_H_mahalanobis(w, a, b_val, n_xi, a_inv_diag):
    """
    Parameters
    ----------
    w          : current point, shape (N+d,)
    a          : half-space normal, shape (N+d,)
    b_val      : half-space RHS
    n_xi       : number of slack variables (= N, xi block size)
    a_inv_diag : diagonal of A_x^{-1}, shape (d,)
    """
    resid = np.dot(a, w) - b_val
    if resid <= 1e-15:
        return w.copy()

    # A_full^{-1} a :  identity on xi block, A_x^{-1} on x block
    Ainv_a = np.concatenate([a[:n_xi],
                              a_inv_diag * a[n_xi:]])
    denom = np.dot(a, Ainv_a)
    lam   = resid / denom
    return w - lam * Ainv_a


# ─────────────────────────────────────────────────────────────────
#  ACCURACY HELPER
# ─────────────────────────────────────────────────────────────────
def accuracy(x, A, b):
    preds = np.sign(A @ x)
    preds[preds == 0] = 1
    return np.mean(preds == b)


# ─────────────────────────────────────────────────────────────────
#  BiHPM  (Algorithm 1 — inertial Bregman hyperplane projection)
#
#  Step k:
#    w^k = u^k + beta_k (u^k - u^{k-1})          (inertia)
#    u^{k+1} = P_C( bproj_H(w^k, grad Phi(w^k), <grad,w^k> - Phi(w^k)) )
# ─────────────────────────────────────────────────────────────────
def BiHPM(z0, A_data, b_labels, M, N, d, gamma, R,
          geometry='euclidean', a_inv_diag=None,
          theta=0.5, max_iter=4000, tol=5e-3,
          patience=50, min_delta=1e-8,
          verbose=True):
    """
    Parameters
    ----------
    theta     : inertia upper bound (0 < theta < 1). Higher = faster descent.
    max_iter  : hard ceiling on iterations (safety only).
    tol       : stop when Phi(z^k) <= tol.
    patience  : plateau window — stop if Phi doesn't improve by min_delta
                for this many consecutive iterations. Set patience >= max_iter
                to effectively disable early stopping and run to convergence
                (tol) or to the max_iter cap, whichever comes first.
    min_delta : minimum Phi improvement to reset plateau counter.
    """
    def proj_C(z):
        if geometry == 'euclid':
            return proj_C_euclidean(z, N, gamma, R)
        else:
            return proj_C_mahalanobis(z, N, gamma, R, a_inv_diag)

    def bproj_H(w, a, b_val):
        if geometry == 'euclid':
            return bproj_H_euclidean(w, a, b_val)
        else:
            return bproj_H_mahalanobis(w, a, b_val, N, a_inv_diag)

    uk_prev = proj_C(z0.copy())
    uk      = uk_prev.copy()

    merits, accs, times = [], [], []
    t0 = time.perf_counter()
    Phi0, _ = merit_and_grad(uk, A_data, b_labels, M, N)
    merits.append(Phi0)
    accs.append(accuracy(uk[N:], A_data, b_labels))
    times.append(0.0)

    best_phi     = Phi0
    plateau_cnt  = 0

    for k in range(1, max_iter + 1):
        eps_k  = 1.0 / (k + 1) ** 2
        diff   = uk - uk_prev
        nd     = np.linalg.norm(diff)
        beta_k = min(theta, eps_k / nd) if nd > 1e-15 else theta
        wk     = uk + beta_k * diff

        Phi_w, g_w = merit_and_grad(wk, A_data, b_labels, M, N)
        ng = np.linalg.norm(g_w)

        if Phi_w < 1e-15 or ng < 1e-15:
            uk_new = proj_C(wk)
        else:
            b_val  = np.dot(g_w, wk) - Phi_w
            u_tild = bproj_H(wk, g_w, b_val)
            uk_new = proj_C(u_tild)

        uk_prev = uk
        uk      = uk_new

        Phi_k, _ = merit_and_grad(uk, A_data, b_labels, M, N)
        merits.append(Phi_k)
        accs.append(accuracy(uk[N:], A_data, b_labels))
        times.append(time.perf_counter() - t0)

        # ── Plateau detection ──────────────────────────────────────
        if best_phi - Phi_k > min_delta:
            best_phi    = Phi_k
            plateau_cnt = 0
        else:
            plateau_cnt += 1

        if verbose and k % 200 == 0:
            print(f"    k={k:5d}  Phi={Phi_k:.4e}  acc={accs[-1]:.1%}")

        if Phi_k <= tol:
            if verbose:
                print(f"    Converged (tol) at k={k}  Phi={Phi_k:.4e}")
            break
        if plateau_cnt >= patience:
            if verbose:
                print(f"    Early stop (plateau) at k={k}  Phi={Phi_k:.4e}")
            break

    return uk, np.array(merits), np.array(accs), np.array(times)


# ─────────────────────────────────────────────────────────────────
#  BRiHPM  (Algorithm 2 — relaxed, single half-space Bregman proj)
#
#  Linearised set C_k at w^k:
#    c(z) = sum(xi_i) + gamma*||x||_1 - R   (constraint function of C)
#    Subgradient of c at wk:  sg = (1_N,  gamma * sign(x_w))
#    C_k = { z : <sg, z> <= <sg, wk> - c(wk) }
#
#  Step k:
#    w^k  = inertia step (same as BiHPM)
#    u~   = bproj_H(w^k, grad Phi(w^k), ...)    (image-space half-space)
#    u^{k+1} = bproj_{C_k}(u~)                  (linearised C half-space)
# ─────────────────────────────────────────────────────────────────
def BRiHPM(z0, A_data, b_labels, M, N, d, gamma, R,
           geometry='euclid', a_inv_diag=None,
           theta=0.5, max_iter=4000, tol=5e-3,
           patience=100, min_delta=1e-8,
           verbose=True):
    """
    theta     : inertia upper bound (0 < theta < 1).
    max_iter  : hard ceiling (safety only).
    tol       : stop when Phi(z^k) <= tol.
    patience  : plateau window. Set patience >= max_iter to effectively
                disable early stopping and run to convergence (tol) or to
                the max_iter cap, whichever comes first.
    min_delta : minimum Phi improvement to reset plateau counter.
    """
    def bproj_H(w, a, b_val):
        if geometry == 'euclid':
            return bproj_H_euclidean(w, a, b_val)
        else:
            return bproj_H_mahalanobis(w, a, b_val, N, a_inv_diag)

    def proj_Ck(z_q, wk):
        """
        Project z_q onto the linearised half-space of C at wk.

        c(z) = sum(xi_i) + gamma*||x||_1 - R
        Subgradient of c at wk:
          d/d(xi_i) sum(xi_i) = 1   for all i    (xi block)
          d/d(x_j)  gamma*||x||_1 = gamma*sign(x_j)   (x block)
        So sg = (1_N,  gamma * sign(x_w)).

        C_k = { z : <sg, z> <= <sg, wk> - c(wk) }
            = { z : <sg, z> <= sum(xi_w) + gamma*||x_w||_1 - c(wk) }
            = { z : <sg, z> <= R }   (tautology, but c(wk) may be > 0)

        Equivalently:
          RHS = <sg, wk> - c(wk)
              = sum(xi_w)*1 + gamma*<sign(x_w),x_w>
                - (sum(xi_w) + gamma*||x_w||_1 - R)
              = gamma*||x_w||_1 - gamma*||x_w||_1 + R   when xi_w>=0
              = R
        So the linearised half-space always has RHS = R when wk in C.
        We keep the general formula to handle wk slightly outside C.
        """
        xi_w = wk[:N]
        x_w  = wk[N:]

        # Subgradient of c at wk
        sg_xi = np.ones(N)                         # d/d(xi) sum(xi) = 1
        sg_x  = gamma * np.sign(x_w)              # d/d(x) gamma*||x||_1
        sg    = np.concatenate([sg_xi, sg_x])

        # c(wk) = sum(xi_w) + gamma*||x_w||_1 - R
        c_wk  = np.sum(xi_w) + gamma * np.sum(np.abs(x_w)) - R

        b_val = np.dot(sg, wk) - c_wk             # = R  when wk in C
        return bproj_H(z_q, sg, b_val)

    # Initialise: project z0 onto C
    if geometry == 'euclid':
        uk = proj_C_euclidean(z0.copy(), N, gamma, R)
    else:
        uk = proj_C_mahalanobis(z0.copy(), N, gamma, R, a_inv_diag)
    uk_prev = uk.copy()

    merits, accs, times = [], [], []
    t0 = time.perf_counter()
    Phi0, _ = merit_and_grad(uk, A_data, b_labels, M, N)
    merits.append(Phi0)
    accs.append(accuracy(uk[N:], A_data, b_labels))
    times.append(0.0)

    best_phi    = Phi0
    plateau_cnt = 0

    for k in range(1, max_iter + 1):
        eps_k  = 1.0 / (k + 1) ** 2
        diff   = uk - uk_prev
        nd     = np.linalg.norm(diff)
        beta_k = min(theta, eps_k / nd) if nd > 1e-15 else theta
        wk     = uk + beta_k * diff

        Phi_w, g_w = merit_and_grad(wk, A_data, b_labels, M, N)
        ng = np.linalg.norm(g_w)

        if Phi_w < 1e-15 or ng < 1e-15:
            u_tild = wk.copy()
        else:
            b_val  = np.dot(g_w, wk) - Phi_w
            u_tild = bproj_H(wk, g_w, b_val)

        uk_new  = proj_Ck(u_tild, wk)
        uk_prev = uk
        uk      = uk_new

        Phi_k, _ = merit_and_grad(uk, A_data, b_labels, M, N)
        merits.append(Phi_k)
        accs.append(accuracy(uk[N:], A_data, b_labels))
        times.append(time.perf_counter() - t0)

        # ── Plateau detection ──────────────────────────────────
        if best_phi - Phi_k > min_delta:
            best_phi    = Phi_k
            plateau_cnt = 0
        else:
            plateau_cnt += 1

        if verbose and k % 500 == 0:
            print(f"    k={k:5d}  Phi={Phi_k:.4e}  acc={accs[-1]:.1%}")
        if Phi_k <= tol:
            if verbose:
                print(f"    Converged (tol) at k={k}  Phi={Phi_k:.4e}")
            break
        if plateau_cnt >= patience:
            if verbose:
                print(f"    Early stop (plateau) at k={k}  Phi={Phi_k:.4e}")
            break

    return uk, np.array(merits), np.array(accs), np.array(times)


# ─────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────
def run():
    np.random.seed(42)
    print("=" * 68)
    print("  Sparse Logistic Regression via Bregman Hyperplane Projection")
    print("  Dataset: Breast Cancer Wisconsin (569 samples, 30 features)")
    print("=" * 68)

    X_tr, X_te, b_tr, b_te, feat_names = load_data()
    N, d = X_tr.shape

    M         = 1.0
    gamma_hat = 0.05

    # ── L-BFGS reference solution ────────────────────────────────
    def obj(x):
        s = b_tr * (X_tr @ x)
        return np.sum(np.log1p(np.exp(-s))) + gamma_hat * np.linalg.norm(x, 1)

    def gobj(x):
        s = b_tr * (X_tr @ x)
        return X_tr.T @ (-b_tr / (1.0 + np.exp(s))) + gamma_hat * np.sign(x)

    res_lbfgs = minimize(obj, np.zeros(d), jac=gobj, method='L-BFGS-B',
                         options={'maxiter': 4000, 'ftol': 1e-14})
    x_opt = res_lbfgs.x
    L_opt = np.sum(np.log1p(np.exp(-b_tr * (X_tr @ x_opt))))
    l1_opt = np.linalg.norm(x_opt, 1)
    alpha  = res_lbfgs.fun + 0.5      # slightly above optimal => nonempty sol set
    R      = alpha + N * M

    print(f"\n  N={N}, d={d}")
    print(f"  M={M},  gamma_hat={gamma_hat}")
    print(f"  L-BFGS obj = {res_lbfgs.fun:.4f}  "
          f"(loss={L_opt:.3f}, L1={l1_opt:.3f})")
    print(f"  alpha={alpha:.4f}  =>  R = alpha + N*M = {R:.2f}")
    print(f"  L-BFGS  train={accuracy(x_opt, X_tr, b_tr):.1%}  "
          f"test={accuracy(x_opt, X_te, b_te):.1%}")

    # ── Mahalanobis preconditioner: A_x = diag(1/var_j) ─────────
    feat_var   = np.var(X_tr, axis=0) + 1e-6
    a_inv_diag = feat_var                    # A_x^{-1} diagonal (shape d,)

    # ── Initial point ────────────────────────────────────────────
    z0 = np.zeros(N + d)

    tol   = 5e-3
    # 4000 is just a safety ceiling now. Each run stops on its own as soon
    # as it satisfies EITHER stopping condition: Phi(u^k) <= tol (true
    # convergence), or the plateau check (no real progress for `patience`
    # consecutive iterations) — whichever happens first. No run is forced
    # to use all 4000 iterations if it has already converged/plateaued.
    #
    # NOTE: Phi(u^k) is NOT monotonically decreasing iteration-by-iteration
    # (only the Bregman distance to the solution provably decreases) — it
    # can drift up for a stretch before resuming its descent. The default
    # patience (50 for BiHPM, 100 for BRiHPM) is too short for that and
    # triggers false-positive "plateau" stops well before real convergence.
    # We widen the window so it only fires on a genuine, sustained stall.
    max_b, patience_b = 4000, 600
    max_r, patience_r = 4000, 1000

    configs = [
        ('Thuật toán 1',  'euclid',    None),
        ('Thuật toán 1',  'mahalanobis',  a_inv_diag),
        ('Thuật toán 2', 'euclid',    None),
        ('Thuật toán 2', 'mahalanobis',  a_inv_diag),
    ]

    results = {}
    for alg, geo, ainv in configs:
        name = f"{alg}-{geo.capitalize()}"
        print(f"\n── {name} ──")
        if alg == 'BiHPM':
            z, phi, acc, ts = BiHPM(
                z0.copy(), X_tr, b_tr, M, N, d, gamma_hat, R,
                geometry=geo, a_inv_diag=ainv,
                max_iter=max_b, tol=tol, patience=patience_b, verbose=True)
        else:
            z, phi, acc, ts = BRiHPM(
                z0.copy(), X_tr, b_tr, M, N, d, gamma_hat, R,
                geometry=geo, a_inv_diag=ainv,
                max_iter=max_r, tol=tol, patience=patience_r, verbose=True)
        results[name] = dict(z=z, merits=phi, accs=acc, times=ts)

    # ── Summary table ────────────────────────────────────────────
    print("\n" + "=" * 68)
    print(f"  {'Method':<26}  {'Iter':>6}  {'Time':>7}  "
          f"{'Train':>7}  {'Test':>7}  {'nnz':>5}  {'Phi_final':>10}")
    print("  " + "-" * 66)
    for name, res in results.items():
        x   = res['z'][N:]
        itr = len(res['merits']) - 1
        cpu = res['times'][-1]
        tr  = accuracy(x, X_tr, b_tr)
        te  = accuracy(x, X_te, b_te)
        nnz = np.sum(np.abs(x) > 1e-3)
        phi_f = res['merits'][-1]
        print(f"  {name:<26}  {itr:>6d}  {cpu:>6.2f}s  "
              f"{tr:>6.1%}  {te:>6.1%}  {nnz:>5d}  {phi_f:>10.4e}")
    print(f"\n  L-BFGS reference:  "
          f"train={accuracy(x_opt, X_tr, b_tr):.1%}  "
          f"test={accuracy(x_opt, X_te, b_te):.1%}")
    print("=" * 68)

    # ── Plots ────────────────────────────────────────────────────
    colors = {
        'Thuật toán 1-Euclid':       ('#2563EB', '-',   2.5),
        'Thuật toán 1-Mahalanobis':  ('#DC2626', '-',   2.5),
        'Thuật toán 2-Euclid':       ('#16A34A', '-',   1.5),
        'Thuật toán 2-Mahalanobis':  ('#9333EA', '-',   1.5),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    #fig.suptitle(
        #"Sparse Logistic Regression — Breast Cancer\n"
        #"B-iHPM & B-RiHPM  (Euclidean vs Mahalanobis)",
        #fontsize=13, fontweight='bold')
    """""
    # Plot 1: Merit vs Iteration
    ax = axes[0]
    for name, res in results.items():
        c, ls, lw = colors[name]
        phis  = res['merits']
        k_arr = np.arange(len(phis))
        s = max(1, len(k_arr) // 400)
        ax.semilogy(k_arr[::s], phis[::s],
                    color=c, ls=ls, lw=lw, label=name)
    ax.axhline(tol, color='gray', ls=':', lw=1, label=f'tol={tol}')
    ax.set_xlabel("Vòng lặp $k$", fontsize=11)
    ax.set_ylabel(r"$\Phi(z^k)$", fontsize=11)
    #ax.set_title("Merit vs Iteration")
    ax.legend(fontsize=8)
    ax.grid(True, which='both', alpha=0.3)

    # Plot 2: Merit vs CPU time
    
    # Plot 3: Training accuracy vs Iteration
    ax = axes[1]
    for name, res in results.items():
        c, ls, lw = colors[name]
        acc_arr = res['accs']
        k_arr   = np.arange(len(acc_arr))
        s = max(1, len(k_arr) // 400)
        ax.plot(k_arr[::s], acc_arr[::s] * 100,
                color=c, ls=ls, lw=lw, label=name)
    ax.axhline(accuracy(x_opt, X_tr, b_tr) * 100,
               color='k', ls='--', lw=1.2, label='L-BFGS ref')
    ax.set_xlabel("Vòng lặp $k$", fontsize=11)
    ax.set_ylabel("Độ chính xác huấn luyện (%)", fontsize=11)
    #ax.set_title("Train accuracy vs Iteration")
    ax.legend(fontsize=8)
    ax.set_ylim([85, 102])
    ax.grid(True, alpha=0.3)
    
    # Plot 1: Merit vs Iteration
    ax = axes[0]
    for name, res in results.items():
        c, ls, lw = colors[name]
        phis  = res['merits']
        k_arr = np.arange(len(phis))
        ax.semilogy(k_arr, phis, color=c, ls=ls, lw=lw, label=name)
    ax.axhline(tol, color='gray', ls=':', lw=1, label=f'tol={tol}')
    ax.set_xlabel("Vòng lặp $k$", fontsize=11)
    ax.set_ylabel(r"$\Phi(z^k)$", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, which='both', alpha=0.3)

    # Plot 2: Training accuracy vs Iteration
    ax = axes[1]
    for name, res in results.items():
        c, ls, lw = colors[name]
        acc_arr = res['accs']
        k_arr   = np.arange(len(acc_arr))
        ax.plot(k_arr, acc_arr * 100, color=c, ls=ls, lw=lw, label=name)
    ax.axhline(accuracy(x_opt, X_tr, b_tr) * 100,
               color='k', ls='--', lw=1.2, label='L-BFGS ref')
    ax.set_xlabel("Vòng lặp $k$", fontsize=11)
    ax.set_ylabel("Độ chính xác huấn luyện (%)", fontsize=11)
    ax.legend(fontsize=8)
    ax.set_ylim([85, 102])
    ax.grid(True, alpha=0.3)
    
    
    plt.tight_layout()
    out1 = 'sparse_logit_convergence.png'
    plt.savefig(out1, dpi=150, bbox_inches='tight')
    print(f"\n  Saved: {out1}")
    """
    
        # ── Cấu hình phong cách ─────────────────────────────────────
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'axes.spines.top': False,
        'axes.spines.right': False,
    })

    # ── Màu sắc & style ─────────────────────────────────────────
    # Dùng linestyle + marker để phân biệt ngay cả khi overlap
    styles = {
        'Thuật toán 1-Euclid':       dict(color='#2563EB', ls='-',  lw=2.0, zorder=4),
        'Thuật toán 1-Mahalanobis':  dict(color='#DC2626', ls='--', lw=2.0, zorder=3),
        'Thuật toán 2-Euclid':       dict(color='#16A34A', ls='-.',  lw=2.0, zorder=2),
        'Thuật toán 2-Mahalanobis':  dict(color='#9333EA', ls=':',  lw=2.5, zorder=1),
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('white')

    # ── Hàm tỉa điểm thông minh (giữ lại điểm thay đổi nhanh) ──
    def smart_downsample(arr, n_target=600):
        """Giữ nhiều điểm ở vùng thay đổi nhanh, ít hơn ở vùng phẳng."""
        if len(arr) <= n_target:
            return np.arange(len(arr))
        # Tính gradient (độ thay đổi)
        grad = np.abs(np.gradient(arr))
        # Chọn điểm theo trọng số gradient
        prob = grad / (grad.sum() + 1e-12)
        # Luôn giữ đầu và cuối
        indices = set([0, len(arr)-1])
        # Thêm điểm theo trọng số
        extra = np.random.choice(len(arr), size=min(n_target-2, len(arr)-2),
                                replace=False, p=prob)
        indices.update(extra)
        return np.array(sorted(indices))

    # ══════════════════════════════════════════════════════════════
    # BIỂU ĐỒ 1: Merit Φ(z^k) theo vòng lặp
    # ══════════════════════════════════════════════════════════════
    ax = axes[0]
    ax.set_facecolor('#FAFAFA')

    for name, res in results.items():
        st = styles[name]
        phis  = np.array(res['merits'])
        k_arr = np.arange(len(phis))
        
        # Tỉa thông minh: giữ nhiều điểm ở phase hội tụ nhanh
        idx = smart_downsample(np.log10(phis + 1e-15))
        
        ax.semilogy(k_arr[idx], phis[idx],
                    color=st['color'], ls=st['ls'], lw=st['lw'],
                    zorder=st['zorder'], label=name, alpha=0.9)

    # Đường tol
    ax.axhline(tol, color='#6B7280', ls=':', lw=1.2,
            label=f'tol = {tol}', zorder=5)

    # Tô vùng "đã hội tụ"
    ax.axhspan(0, tol, alpha=0.06, color='#16A34A', zorder=0)
    ax.text(0.98, tol * 1.3, 'tolerance', transform=ax.get_yaxis_transform(),
            ha='right', va='bottom', fontsize=8, color='#6B7280')

    ax.set_xlabel("Vòng lặp $k$", fontsize=11)
    ax.set_ylabel(r"$\Phi(z^k)$", fontsize=11)
    ax.legend(fontsize=9, framealpha=0.9, loc='upper right',
            handlelength=2.5)  # handlelength dài hơn để thấy rõ linestyle
    ax.grid(True, which='major', alpha=0.3, lw=0.7)
    ax.grid(True, which='minor', alpha=0.12, lw=0.4)
    ax.set_title("Hàm mục tiêu qua các vòng lặp", fontsize=11, pad=8,
                fontweight='semibold')

    # ══════════════════════════════════════════════════════════════
    # BIỂU ĐỒ 2: Độ chính xác huấn luyện
    # ══════════════════════════════════════════════════════════════
    ax = axes[1]
    ax.set_facecolor('#FAFAFA')

    ref_acc = accuracy(x_opt, X_tr, b_tr) * 100

    for name, res in results.items():
        st = styles[name]
        acc_arr = np.array(res['accs']) * 100
        k_arr   = np.arange(len(acc_arr))
        
        # Không cần tỉa nhiều vì accuracy thường phẳng
        idx = smart_downsample(acc_arr)
        
        ax.plot(k_arr[idx], acc_arr[idx],
                color=st['color'], ls=st['ls'], lw=st['lw'],
                zorder=st['zorder'], label=name, alpha=0.9)

    # Đường L-BFGS tham chiếu
    ax.axhline(ref_acc, color='#1F2937', ls='--', lw=1.5,
            label='L-BFGS ref', zorder=5)
    ax.text(0.01, ref_acc + 0.15, f'L-BFGS ({ref_acc:.1f}%)',
            transform=ax.get_yaxis_transform(),
            ha='left', va='bottom', fontsize=8, color='#1F2937')

    # Tô vùng gần reference
    ax.axhspan(ref_acc - 0.5, ref_acc + 0.5, alpha=0.06,
            color='#1F2937', zorder=0)

    ax.set_xlabel("Vòng lặp $k$", fontsize=11)
    ax.set_ylabel("Độ chính xác huấn luyện (%)", fontsize=11)
    ax.legend(fontsize=9, framealpha=0.9, loc='lower right',
            handlelength=2.5)
    ax.set_ylim([85, 102])
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.0f%%'))
    ax.grid(True, alpha=0.3, lw=0.7)
    ax.set_title("Độ chính xác qua các vòng lặp", fontsize=11, pad=8,
                fontweight='semibold')

    # ── Lưu file ────────────────────────────────────────────────
    plt.tight_layout(pad=2.0)
    out1 = 'sparse_logit_convergence.png'
    plt.savefig(out1, dpi=200, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"Saved: {out1}")
    
    feat_short = [f[:18] for f in feat_names]
    # ── Weight comparison: each method vs L-BFGS-B ───────────────
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 8))

    for ax2, (name, res) in zip(axes2.flat, results.items()):
        c, _, _ = colors[name]
        x_vec = res['z'][N:]
        tr    = accuracy(x_vec, X_tr, b_tr)
        te    = accuracy(x_vec, X_te, b_te)
        phi_f = res['merits'][-1]

        x_idx = np.arange(d)
        width = 0.4

        ax2.bar(x_idx - width/2, x_opt, width=width,
                color='black', alpha=0.5, label='L-BFGS-B', edgecolor='none')
        ax2.bar(x_idx + width/2, x_vec, width=width,
                color=c, alpha=0.75, label=name, edgecolor='none')

        ax2.axhline(0, color='k', lw=0.8)
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels(feat_short, fontsize=5.5,
                             rotation=80, ha='right')
        ax2.set_ylabel("Weight")
        ax2.set_title(
            f"{name}  vs  L-BFGS-B\n"
            f"train {tr:.1%}  test {te:.1%}  Φ={phi_f:.2e}",
            fontsize=9)
        ax2.legend(fontsize=8)
        ax2.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    out2 = 'sparse_logit_weights.png'
    plt.savefig(out2, dpi=150, bbox_inches='tight')
    print(f"  Saved: {out2}")
    
    return results


if __name__ == '__main__':
    run()
