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
#   c(u)=max_i max(l-u_i, u_i-w) ; d_j(y)=max_i (y_i-b_{j,i})
# ----------------------------------------------------------------------
def relaxed_merit(inst, u, planes):
    """planes[j] = (zeta_j, beta_j) defining D_{j,k}={<zeta_j,y><=beta_j}; Euclidean residual."""
    Phi = 0.0; g = np.zeros(inst['n']); uu = u @ u
    for A, c, (zeta, beta) in zip(inst['A'], inst['c'], planes):
        T = A @ u + 0.5 * c * uu
        s = (zeta @ T) - beta
        if s > 0:
            r = (s / (zeta @ zeta)) * zeta          # (I - P_{D_{j,k}})(T_j u)
        else:
            r = np.zeros_like(T)
        Phi += 0.5 * (r @ r)
        g += A.T @ r + (c @ r) * u
    return Phi, g

def subgrad_c(inst, u):
    l, w = inst['l'], inst['w']
    lo = l - u; hi = u - w
    vals = np.concatenate([lo, hi]); i = int(np.argmax(vals))
    xi = np.zeros(inst['n'])
    if i < inst['n']: xi[i] = -1.0; val = lo[i]
    else: xi[i - inst['n']] = 1.0; val = hi[i - inst['n']]
    return xi, val   # c(u) approx val at active coord

def b_rihpm(inst, geom, theta=0.3, tol=1e-10, maxit=20000, eps_c=1.0):
    n = inst['n']; ph = geom['proj_half']; prep = geom['prep']
    u0 = prep(np.full(n, 1.0)); u1 = prep(np.full(n, 2.0))
    uprev, u = u0.copy(), u1.copy()
    hist = []; t0 = time.perf_counter()
    for k in range(1, maxit + 1):
        eps_k = eps_c / (k + 1.0) ** 2
        diff = u - uprev; nd = np.linalg.norm(diff)
        beta = theta if nd == 0 else min(theta, eps_k / nd)
        wk = prep(u + beta * diff)
        uu = wk @ wk
        # relaxed image half-spaces D_{j,k} at wk
        planes = []
        for A, c, b in zip(inst['A'], inst['c'], inst['b']):
            T = A @ wk + 0.5 * c * uu
            i = int(np.argmax(T - b)); zeta = np.zeros(inst['p']); zeta[i] = 1.0
            beta_j = b[i] - 0.0                       # d_j(Tw)+<e_i,y-Tw><=0  => y_i<=b_i
            planes.append((zeta, beta_j))
        Phi_w, a = relaxed_merit(inst, wk, planes)
        # relaxed feasible half-space C_k
        xi, cval = subgrad_c(inst, wk); beta_c = (xi @ wk) - cval
        if np.linalg.norm(a) <= 1e-15:
            unew, _ = ph(wk, xi, beta_c)
        else:
            b = a @ wk - Phi_w
            ut, _ = ph(wk, a, b)
            unew, _ = ph(ut, xi, beta_c)
        Phi_new, _ = merit(inst, unew)               # report TRUE merit
        hist.append(Phi_new)
        uprev, u = u, unew
        if Phi_new < tol:
            break
    return dict(u=u, iters=k, time=time.perf_counter() - t0, hist=np.array(hist), Phi=hist[-1])

# ----------------------------------------------------------------------
# B-HHPM  (Algorithm 3, Halpern in the mirror map)
# ----------------------------------------------------------------------
def b_hhpm(inst, geom, anchor, theta=0.3, maxit=4000, eps_c=1.0):
    n = inst['n']; pb = geom['proj_box']; ph = geom['proj_half']
    prep = geom['prep']; gg = geom['gg']; ggs = geom['ggs']
    ystar = anchor.copy(); gy = gg(ystar)
    uprev, u = np.full(n, 1.0), np.full(n, 2.0)
    uprev, u = prep(uprev), prep(u)
    hist = []; iterates = []; t0 = time.perf_counter()
    for k in range(1, maxit + 1):
        eps_k = eps_c / (k + 1.0) ** 2
        gamma = 1.0 / (k + 1.0)                       # ->0, sum=inf, eps_k=o(gamma)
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
        uprev, u = u, unew
    return dict(u=u, iters=maxit, time=time.perf_counter() - t0,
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
