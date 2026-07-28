"""
Reproducible numerical experiments for the Bregman hyperplane projection method
(NSFP-MOS).  Three domain geometries g:
    euclid  : g(u) = 1/2 ||u||^2
    mahal   : g(u) = 1/2 <u, A u>,  A = diag(alpha) SPD  (oblique / preconditioned)
    kl      : g(u) = sum_i (u_i log u_i - u_i)  on R^n_{>0}  (multiplicative)
Algorithms: B-iHPM (Alg.1), B-RiHPM (Alg.2, fully closed-form relaxed),
            B-HHPM (Alg.3, Halpern -> Bregman projection of anchor onto S).

Test problem (nonlinear, K_j-convex):  find u in C = [l,w]^n with T_j(u) <= b_j,
   T_j(u)_i = (A_j u)_i + 0.5 c_{ji} ||u||^2,        c_{ji} >= 0  (componentwise convex)
   D_j = { y : y <= b_j }  (free disposal w.r.t. K_j = R^p_+);  P_{D_j}(z) = min(z,b_j).
A strictly positive solution u_star is planted, so S != empty and S subset int dom g.
"""
import time, numpy as np
from scipy.optimize import brentq

SEED = 20240607
L_BOX, U_BOX = 0.05, 20.0

# ----------------------------------------------------------------------
# instance
# ----------------------------------------------------------------------
def build_instance(n=100, m=3, p=25, kappa=40.0, seed=SEED):
    rng = np.random.default_rng(seed)
    # anisotropic column scaling -> natural metric diag(d^2)
    d = kappa ** np.linspace(0.0, 1.0, n)            # d_k in [1, kappa]
    A_list, c_list, b_list = [], [], []
    u_star = rng.uniform(1.0, 3.0, size=n)           # interior, strictly positive
    for _ in range(m):
        B = rng.standard_normal((p, n)) / np.sqrt(n)
        A = B * d[None, :]                           # columns scaled by d_k
        c = rng.uniform(0.0, 0.05, size=p)           # nonneg -> componentwise convex
        Tstar = A @ u_star + 0.5 * c * (u_star @ u_star)
        b = Tstar + 0.5                              # +slack  => u_star strictly feasible
        A_list.append(A); c_list.append(c); b_list.append(b)
    return dict(n=n, m=m, p=p, d=d, alpha=d**2, A=A_list, c=c_list, b=b_list,
                l=L_BOX, w=U_BOX, u_star=u_star)

def merit(inst, u):
    """Phi(u)=1/2 sum ||(T_j u - b_j)_+||^2 ; returns Phi, gradPhi."""
    Phi = 0.0; g = np.zeros(inst['n'])
    uu = u @ u
    for A, c, b in zip(inst['A'], inst['c'], inst['b']):
        T = A @ u + 0.5 * c * uu
        r = np.maximum(T - b, 0.0)                   # residual = (I-P_{D_j})(T_j u) in K_j
        Phi += 0.5 * (r @ r)
        # (grad T_j(u))^T r = A_j^T r + (c_j . r) u
        g += A.T @ r + (c @ r) * u
    return Phi, g

# ----------------------------------------------------------------------
# geometries  (each: grad_g, grad_gstar, breg, proj_box, proj_halfspace, prep)
# ----------------------------------------------------------------------
def make_geometry(name, inst):
    l, w = inst['l'], inst['w']
    if name == 'euclid':
        gg  = lambda u: u
        ggs = lambda x: x
        breg= lambda x, y: 0.5 * np.sum((x - y) ** 2)
        def proj_half(wpt, a, b):
            s = a @ wpt - b
            if s <= 0: return wpt.copy(), 0.0
            lam = s / (a @ a)
            return wpt - lam * a, lam
        prep = lambda u: u
    elif name == 'mahal':
        al = inst['alpha']
        gg  = lambda u: al * u
        ggs = lambda x: x / al
        breg= lambda x, y: 0.5 * np.sum(al * (x - y) ** 2)
        def proj_half(wpt, a, b):
            s = a @ wpt - b
            if s <= 0: return wpt.copy(), 0.0
            lam = s / np.sum(a * a / al)             # / <a, A^{-1} a>
            return wpt - lam * (a / al), lam         # w - lam A^{-1} a
        prep = lambda u: u
    elif name == 'kl':
        gg  = lambda u: np.log(u)
        ggs = lambda x: np.exp(x)
        def breg(x, y):
            return float(np.sum(x * np.log(x / y) - x + y))
        def proj_half(wpt, a, b):
            s = a @ wpt - b
            if s <= 0: return wpt.copy(), 0.0
            ex = lambda lam: np.exp(np.clip(-lam * a, -700.0, 700.0))
            psi = lambda lam: float(np.sum(a * wpt * ex(lam))) - b           # decreasing
            hi = 1.0
            while psi(hi) > 0 and hi < 1e12: hi *= 2.0
            lam = brentq(psi, 0.0, hi, xtol=1e-14, rtol=1e-14, maxiter=200)
            return wpt * ex(lam), lam
        prep = lambda u: np.clip(u, l, w)            # keep inertial point in box subset of int dom g
    else:
        raise ValueError(name)
    proj_box = lambda y: np.clip(y, l, w)            # backward Bregman proj onto [l,w]^n (separable -> clip)
    return dict(name=name, gg=gg, ggs=ggs, breg=breg, proj_box=proj_box,
                proj_half=proj_half, prep=prep)

# ----------------------------------------------------------------------
# B-iHPM  (Algorithm 1)
# ----------------------------------------------------------------------
def b_ihpm(inst, geom, theta=0.3, tol=1e-10, maxit=20000, eps_c=1.0):
    n = inst['n']; pb = geom['proj_box']; ph = geom['proj_half']; prep = geom['prep']
    u0 = prep(np.full(n, 1.0)); u1 = prep(inst['u_star'] * 0.0 + 2.0)  # u0,u1 in C
    uprev, u = u0.copy(), u1.copy()
    hist = []
    t0 = time.perf_counter()
    for k in range(1, maxit + 1):
        eps_k = eps_c / (k + 1.0) ** 2
        diff = u - uprev
        nd = np.linalg.norm(diff)
        beta = theta if nd == 0 else min(theta, eps_k / nd)
        wk = prep(u + beta * diff)
        Phi_w, a = merit(inst, wk)
        if np.linalg.norm(a) <= 1e-15:
            unew = pb(wk)
        else:
            b = a @ wk - Phi_w
            ut, _ = ph(wk, a, b)
            unew = pb(ut)
        Phi_new, _ = merit(inst, unew)
        hist.append(Phi_new)
        uprev, u = u, unew
        if Phi_new < tol:
            break
    return dict(u=u, iters=k, time=time.perf_counter() - t0, hist=np.array(hist), Phi=hist[-1])

# ----------------------------------------------------------------------
# B-RiHPM  (Algorithm 2): C and D_j relaxed to single half-spaces
#   c(u)  = max_i max(l - u_i, u_i - w)    (signed distance to box C)
#   d_j(y)= max_i (y_i - b_{j,i})           (signed distance to D_j = {y <= b_j})
#
# Linearised sets at w^k (Algorithm 2 / Section 5 of the paper):
#   C_k     = { u : c(w^k) + <xi^k, u - w^k> <= 0 }
#             where xi^k in subdiff c(w^k)  [a single signed unit vector]
#   D_{j,k} = { y : d_j(T_j w^k) + <zeta_j^k, y - T_j w^k> <= 0 }
#             where zeta_j^k = e_{i*}  (unit vector at most-violated index)
#
# FIXED bugs vs. original:
#   1. beta_j (the RHS defining D_{j,k}) was set to b[i], which ignores the
#      constant term d_j(T_j w^k).  Correct formula:
#         D_{j,k} = { y : <e_{i*}, y> <= <e_{i*}, T_j w^k> - d_j(T_j w^k) }
#                 = { y : y_{i*} <= T_{i*} - (T_{i*} - b_{i*}) }
#                 = { y : y_{i*} <= b_{i*} }
#      This coincides with b[i] only when d_j(T_j w^k) > 0 (i.e. the
#      constraint is violated); when it is satisfied (d_j <= 0) the
#      half-space D_{j,k} should be all of R^p (unconstrained), so we
#      must skip that constraint in the relaxed merit.
#   2. Added explicit skip when d_j(T_j w^k) <= 0 so that a satisfied
#      constraint does not generate a spurious hyperplane.
# ----------------------------------------------------------------------
def relaxed_merit(inst, u, planes):
    """
    Compute the relaxed merit Phi_k and its gradient at u.

    planes[j] = (zeta_j, beta_j, active) where
        D_{j,k} = { y : <zeta_j, y> <= beta_j }
        active  = True  iff constraint j is actually violated at w^k
                        (only active planes generate a nonzero residual)
    """
    Phi = 0.0; g = np.zeros(inst['n']); uu = u @ u
    for A, c, (zeta, beta_j, active) in zip(inst['A'], inst['c'], planes):
        if not active:
            continue                                 # d_j(T_j w^k) <= 0: skip
        T = A @ u + 0.5 * c * uu
        s = (zeta @ T) - beta_j                     # signed distance of T_j u to D_{j,k}
        if s > 0:
            r = (s / (zeta @ zeta)) * zeta          # (I - P_{D_{j,k}})(T_j u)
        else:
            r = np.zeros_like(T)
        Phi += 0.5 * (r @ r)
        g += A.T @ r + (c @ r) * u
    return Phi, g

def subgrad_c(inst, u):
    """
    Returns (xi, c_val) where xi in subdiff c(u), c_val = c(u).
    c(u) = max_i max(l - u_i, u_i - w).
    """
    l, w = inst['l'], inst['w']
    lo = l - u; hi = u - w
    vals = np.concatenate([lo, hi]); i = int(np.argmax(vals))
    xi = np.zeros(inst['n'])
    if i < inst['n']:
        xi[i] = -1.0; val = lo[i]               # active: l - u_i
    else:
        xi[i - inst['n']] = 1.0; val = hi[i - inst['n']]  # active: u_i - w
    return xi, float(val)                        # c(u) = val at the active coordinate

def b_rihpm(inst, geom, theta=0.3, tol=1e-10, maxit=20000, eps_c=1.0):
    """
    B-RiHPM (Algorithm 2): fully closed-form relaxed inertial Bregman HPM.

    Each iteration projects onto:
      - H_k  : separating hyperplane built from the *relaxed* merit Phi_k
      - C_k  : linearised half-space of C at w^k

    Both projections use the Bregman half-space formula (geom['proj_half']).
    """
    n = inst['n']; ph = geom['proj_half']; prep = geom['prep']
    u0 = prep(np.full(n, 1.0)); u1 = prep(np.full(n, 2.0))
    uprev, u = u0.copy(), u1.copy()
    hist = []; t0 = time.perf_counter()

    for k in range(1, maxit + 1):
        eps_k = eps_c / (k + 1.0) ** 2
        diff = u - uprev; nd = np.linalg.norm(diff)
        beta_k = theta if nd == 0 else min(theta, eps_k / nd)
        wk = prep(u + beta_k * diff)
        uu_wk = wk @ wk

        # ------------------------------------------------------------------
        # Build linearised image half-spaces D_{j,k}  (FIXED)
        # D_{j,k} = { y : <zeta_j^k, y> <= beta_j }
        #   zeta_j^k = e_{i*}  (unit vector at most-violated component)
        #   beta_j   = b_{j, i*}  (the bound at that component)
        #   active   = True iff d_j(T_j w^k) = max_i(T_i - b_i) > 0
        # When d_j(T_j w^k) <= 0 the image constraint is satisfied and we
        # skip it (setting active=False); the half-space would be all of
        # R^p, contributing nothing to the residual.
        # ------------------------------------------------------------------
        planes = []
        for Aj, cj, bj in zip(inst['A'], inst['c'], inst['b']):
            Twk = Aj @ wk + 0.5 * cj * uu_wk
            resid = Twk - bj                         # componentwise violation
            i_star = int(np.argmax(resid))
            dj_wk  = float(resid[i_star])            # d_j(T_j w^k)
            if dj_wk > 0:
                zeta = np.zeros(inst['p']); zeta[i_star] = 1.0
                beta_j = bj[i_star]                  # <e_{i*}, T_j w^k> - d_j = b_{i*}
                planes.append((zeta, beta_j, True))
            else:
                # constraint already satisfied; no half-space needed
                planes.append((None, None, False))

        # ------------------------------------------------------------------
        # Relaxed merit Phi_k and its gradient at w^k
        # ------------------------------------------------------------------
        Phi_w, a = relaxed_merit(inst, wk, planes)

        # ------------------------------------------------------------------
        # Build linearised feasible half-space C_k
        # C_k = { u : c(w^k) + <xi^k, u - w^k> <= 0 }
        #     = { u : <xi^k, u> <= <xi^k, w^k> - c(w^k) }
        # ------------------------------------------------------------------
        xi, c_wk = subgrad_c(inst, wk)
        beta_c   = float(xi @ wk) - c_wk            # RHS of C_k half-space

        # ------------------------------------------------------------------
        # Projection step  (Algorithm 2 / Alg. biHPM with Phi -> Phi_k, C -> C_k)
        # Case 1: grad Phi_k(w^k) = 0  =>  u^{k+1} = Pi^g_{C_k}(w^k)
        # Case 2: otherwise            =>  u^{k+1} = Pi^g_{C_k}(Pi^g_{H_k}(w^k))
        # ------------------------------------------------------------------
        if np.linalg.norm(a) <= 1e-15:
            # Phi_k(w^k) = 0; u^{k+1} = Pi^g_{C_k}(w^k)
            # (proj_half is a no-op if w^k already satisfies C_k)
            unew, _ = ph(wk, xi, beta_c)
        else:
            b_hk = float(a @ wk) - Phi_w            # RHS of H_k
            ut, _ = ph(wk, a, b_hk)                 # tilde u^k = Pi^g_{H_k}(w^k)
            # u^{k+1} = Pi^g_{C_k}(tilde u^k)
            # (proj_half is a no-op if tilde u^k already satisfies C_k;
            #  NOTE: tilde u^k may leave C_k even if w^k was in C_k, so this
            #  projection must NOT be skipped based on c(w^k).)
            unew, _ = ph(ut, xi, beta_c)

        Phi_new, _ = merit(inst, unew)               # report TRUE merit
        hist.append(Phi_new)
        uprev, u = u, unew
        if Phi_new < tol:
            break

    return dict(u=u, iters=k, time=time.perf_counter() - t0, hist=np.array(hist), Phi=hist[-1])

# ----------------------------------------------------------------------
# B-HHPM  (Algorithm 3, Halpern in the mirror map)
#
# Strong convergence to u† = Pi^g_S(y*), the Bregman projection of the
# anchor y* onto the solution set S.
#
# The algorithm has NO merit-based stopping rule by design: Halpern
# iterates converge strongly but may not decrease Phi monotonically.
# We add an *asymptotic regularity* stopping criterion:
#   stop when  ||u^{k+1} - u^k|| < tol_ar  AND  Phi(u^k) < tol_phi
# which avoids burning through all maxit when the iterates have settled.
# (Paper runs a fixed number of steps for the experiment; both modes
#  are supported via the 'tol_phi' and 'tol_ar' parameters.)
# ----------------------------------------------------------------------
def b_hhpm(inst, geom, anchor, theta=0.3, maxit=4000, eps_c=1.0,
           tol_phi=1e-10, tol_ar=1e-10, gamma_exp=1.0):
    """
    B-HHPM (Algorithm 3): Bregman Halpern hyperplane projection method.

    Parameters
    ----------
    tol_phi : float
        Stop early if Phi(u^k) < tol_phi  AND  ||u^{k+1}-u^k|| < tol_ar.
        Set tol_phi=0 (or tol_ar=0) to run the full maxit steps.
    tol_ar  : float
        Asymptotic regularity threshold (see above).
    gamma_exp : float
        Halpern schedule gamma_k = (k+1)^{-gamma_exp}.  The default 1.0
        reproduces the paper's choice gamma_k=(k+1)^{-1} (gamma_k -> 0,
        sum gamma_k = infinity, eps_k = o(gamma_k)).  Condition (eq:gamma)
        of Theorem 9 (strong convergence) requires:
          - gamma_k -> 0                : holds for any gamma_exp > 0
          - sum_k gamma_k = infinity    : holds iff gamma_exp <= 1
          - eps_k = o(gamma_k)          : holds iff gamma_exp < 2
        so gamma_exp in (0,1] is theoretically valid; gamma_exp > 1
        violates sum_k gamma_k = infinity (and gamma_exp >= 2 additionally
        violates eps_k = o(gamma_k)), which the sensitivity study uses to
        illustrate what happens when assumption (eq:gamma) fails.
    """
    n = inst['n']; pb = geom['proj_box']; ph = geom['proj_half']
    prep = geom['prep']; gg = geom['gg']; ggs = geom['ggs']
    ystar = anchor.copy(); gy = gg(ystar)
    uprev, u = np.full(n, 1.0), np.full(n, 2.0)
    uprev, u = prep(uprev), prep(u)
    hist = []; iterates = []; t0 = time.perf_counter()
    for k in range(1, maxit + 1):
        eps_k = eps_c / (k + 1.0) ** 2
        gamma = (k + 1.0) ** (-gamma_exp)             # ->0; sum=inf iff gamma_exp<=1
        diff = u - uprev; nd = np.linalg.norm(diff)
        beta = theta if nd == 0 else min(theta, eps_k / nd)
        wk = prep(u + beta * diff)
        Phi_w, a = merit(inst, wk)
        if np.linalg.norm(a) <= 1e-15:
            vk = pb(wk)
        else:
            b = a @ wk - Phi_w
            ut, _ = ph(wk, a, b); vk = pb(ut)
        unew = ggs(gamma * gy + (1.0 - gamma) * gg(vk))   # mirror Halpern
        Phi_new, _ = merit(inst, unew)
        hist.append(Phi_new); iterates.append(unew.copy())
        # asymptotic regularity stopping: iterates have settled AND feasible
        ar = np.linalg.norm(unew - u)
        uprev, u = u, unew
        if tol_phi > 0 and tol_ar > 0 and Phi_new < tol_phi and ar < tol_ar:
            break
    return dict(u=u, iters=k, time=time.perf_counter() - t0,
                hist=np.array(hist), Phi=hist[-1], iterates=iterates)

# ----------------------------------------------------------------------
# sanity checks
# ----------------------------------------------------------------------
def sanity(inst):
    rng = np.random.default_rng(1)
    u = rng.uniform(0.1, 5.0, inst['n'])
    Phi, g = merit(inst, u)
    e = 1e-6; gnum = np.zeros(inst['n'])
    for i in range(inst['n']):
        du = np.zeros(inst['n']); du[i] = e
        gnum[i] = (merit(inst, u + du)[0] - merit(inst, u - du)[0]) / (2 * e)
    grad_err = np.linalg.norm(g - gnum) / (np.linalg.norm(gnum) + 1e-30)
    Phi_star, _ = merit(inst, inst['u_star'])
    # half-space projection check (KL): <a, proj> == b and proj > 0
    geom = make_geometry('kl', inst)
    a = rng.standard_normal(inst['n']); wpt = rng.uniform(0.1, 5.0, inst['n'])
    b = a @ wpt - 1.0
    proj, lam = geom['proj_half'](wpt, a, b)
    kkt = abs(a @ proj - b)
    return dict(grad_err=grad_err, Phi_star=Phi_star, kl_kkt=kkt,
                kl_pos=float(proj.min()), kl_lam=lam)

if __name__ == '__main__':
    inst = build_instance()
    s = sanity(inst)
    print("SANITY")
    print(f"  rel grad error (FD)      : {s['grad_err']:.2e}")
    print(f"  Phi(u_star) (should ~0)  : {s['Phi_star']:.2e}")
    print(f"  KL half-space KKT |<a,x>-b|: {s['kl_kkt']:.2e}  lam>0={s['kl_lam']:.3f}  min coord={s['kl_pos']:.3f}")
    print(f"  cond(A_mahal)=kappa^2     : {(inst['alpha'].max()/inst['alpha'].min()):.1f}")
