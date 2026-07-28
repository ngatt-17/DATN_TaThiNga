"""
Thí nghiệm số cho phương pháp chiếu siêu phẳng Bregman (NSFP-MOS). 
Các thuật toán: Thuật toán 1, Thuật toán 2, Thuật toán 3.

Bài toán: tìm u trong C = [l,w]^n sao cho T_j(u) <= b_j,
   T_j(u)_i = (A_j u)_i + 0.5 c_{ji} ||u||^2,        c_{ji} >= 0  (lồi theo từng thành phần)
   D_j = { y : y <= b_j };  P_{D_j}(z) = min(z,b_j).
Một nghiệm dương u_star được cho trước, nên S != empty và S subset int dom g.
"""
import time, numpy as np
from scipy.optimize import brentq

SEED = 20240607
L_BOX, U_BOX = 0.05, 20.0

# ----------------------------------------------------------------------
# Tham số bài toán
# ----------------------------------------------------------------------
def build_instance(n=100, m=3, p=25, kappa=40.0, seed=SEED):
    rng = np.random.default_rng(seed)
    # Co giãn cột không đẳng hướng -> hệ số đo tự nhiên diag(d^2)
    # d_k = kappa^{(k-1)/(n-1)} nên d_1=1, d_n=kappa
    d = kappa ** np.linspace(0.0, 1.0, n)            # d_k in [1, kappa]
    A_list, c_list, b_list = [], [], []
    u_star = rng.uniform(1.0, 3.0, size=n)           
    for _ in range(m):
        B = rng.standard_normal((p, n)) / np.sqrt(n)
        A = B * d[None, :]                           # các cột được co giãn bởi d_k
        c = rng.uniform(0.0, 0.05, size=p)           # c_{ji} >= 0 đảm bảo tính lồi theo từng thành phần
        Tstar = A @ u_star + 0.5 * c * (u_star @ u_star)
        b = Tstar + 0.5                              
        A_list.append(A); c_list.append(c); b_list.append(b)
    return dict(n=n, m=m, p=p, d=d, alpha=d**2, A=A_list, c=c_list, b=b_list,
                l=L_BOX, w=U_BOX, u_star=u_star)

def merit(inst, u):
    """Hàm mục tiêu :Phi(u)=1/2 sum ||(T_j u - b_j)_+||^2 và graPhi."""
    Phi = 0.0; g = np.zeros(inst['n'])
    uu = u @ u
    for A, c, b in zip(inst['A'], inst['c'], inst['b']):
        T = A @ u + 0.5 * c * uu
        r = np.maximum(T - b, 0.0)                   # phần dư  = (I-P_{D_j})(T_j u) in K_j
        Phi += 0.5 * (r @ r)
        # (grad T_j(u))^T r = A_j^T r + (c_j . r) u
        g += A.T @ r + (c @ r) * u
    return Phi, g

# ----------------------------------------------------------------------
# Hàm sinh và các phép toán liên quan
#  grad_g, grad_g*, khoảng cách Bregman, chiếu Bregman lên hộp, 
#  chiếu Bregman lên nửa không gian
# ----------------------------------------------------------------------
def make_geometry(name, inst):
    l, w = inst['l'], inst['w']
    if name == 'euclid':
        # g(u) = 1/2 ||u||^2;  grad g = id,  grad g* = id
        # D_g(x, y) = 1/2 ||x - y||^2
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
        # g(u) = 1/2 u^T diag(alpha) u;  grad g = diag(alpha) u,  grad g* = diag(alpha)^{-1} x
        # D_g(x, y) = 1/2 (x-y)^T diag(alpha) (x-y)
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
        # g(u) = sum_i (u_i log u_i - u_i)  trên R^n_{>0}
        # grad g = log(u),  grad g* = exp(x)
        # D_g(x, y) = sum_i (x_i log(x_i/y_i) - x_i + y_i)
        gg  = lambda u: np.log(u)
        ggs = lambda x: np.exp(x)
        def breg(x, y):
            return float(np.sum(x * np.log(x / y) - x + y))
        def proj_half(wpt, a, b):
            s = a @ wpt - b
            if s <= 0: return wpt.copy(), 0.0
            ex = lambda lam: np.exp(np.clip(-lam * a, -700.0, 700.0))
            psi = lambda lam: float(np.sum(a * wpt * ex(lam))) - b           # hàm giảm theo lam
            hi = 1.0
            while psi(hi) > 0 and hi < 1e12: hi *= 2.0
            lam = brentq(psi, 0.0, hi, xtol=1e-14, rtol=1e-14, maxiter=200)
            return wpt * ex(lam), lam
        prep = lambda u: np.clip(u, l, w)            # Với hàm sinh KL, điểm quán tính cần nằm trong int dom g = R^n_{>0}
        # => clip vào [l, w] trước khi sử dụng
    else:
        raise ValueError(name)
    proj_box = lambda y: np.clip(y, l, w)            # Chiếu Bregman lên C = [l, w]^n: do g tách biệt, chiếu = clip thành phần
    return dict(name=name, gg=gg, ggs=ggs, breg=breg, proj_box=proj_box,
                proj_half=proj_half, prep=prep)

# ----------------------------------------------------------------------
# Thuật toán 1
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
# Thuật toán 2
# ----------------------------------------------------------------------
# Thay C và D_j bằng các nửa không gian tuyến tính hoá tại w^k:
#   C_k  = { u : c(w^k) + <xi^k, u - w^k> <= 0 }    (tuyến tính hoá C tại w^k)
#   D_{j,k} = { y : <e_{i*}, y> <= b_{j,i*} }        (tuyến tính hoá D_j tại T_j(w^k))
#
#   - Với j thoả d_j(T_j(w^k)) <= 0 (ràng buộc j đã thoả), D_{j,k} = R^p
#     => không sinh ra phần dư => bỏ qua (active=False).
#   - xi^k là một subgradient của c tại w^k: xi^k = ±e_{i*}
#     với i* = argmax_i max(l - w^k_i, w^k_i - w).
# ----------------------------------------------------------------------
def relaxed_merit(inst, u, planes):
    """
    Hàm mục tiêu nới lỏng Phi_k(u) = 1/2 sum_j ||(I - P_{D_{j,k}})(T_j u)||^2 và grad Phi_k.
    """
    Phi = 0.0; g = np.zeros(inst['n']); uu = u @ u
    for A, c, (zeta, beta_j, active) in zip(inst['A'], inst['c'], planes):
        if not active:
            continue                                 
        T = A @ u + 0.5 * c * uu
        s = (zeta @ T) - beta_j                    
        if s > 0:
            r = (s / (zeta @ zeta)) * zeta          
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
    if i < inst['n']:
        xi[i] = -1.0; val = lo[i]               
    else:
        xi[i - inst['n']] = 1.0; val = hi[i - inst['n']]  
    return xi, float(val)                       

def b_rihpm(inst, geom, theta=0.3, tol=1e-10, maxit=20000, eps_c=1.0):
    """
    Thuật toán 2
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

        planes = []
        for Aj, cj, bj in zip(inst['A'], inst['c'], inst['b']):
            Twk = Aj @ wk + 0.5 * cj * uu_wk
            resid = Twk - bj                         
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
        # Hàm mục tiêu nới lỏng Phi_k và gradient tại w^k
        # ------------------------------------------------------------------
        Phi_w, a = relaxed_merit(inst, wk, planes)

        # ------------------------------------------------------------------
        # C_k = { u : c(w^k) + <xi^k, u - w^k> <= 0 }
        #     = { u : <xi^k, u> <= <xi^k, w^k> - c(w^k) }
        # ------------------------------------------------------------------
        xi, c_wk = subgrad_c(inst, wk)
        beta_c   = float(xi @ wk) - c_wk            

        # ------------------------------------------------------------------
        # Bước chiếu
        # TH1: grad Phi_k(w^k) = 0  =>  u^{k+1} = Pi^g_{C_k}(w^k)
        # TH2: ngược lại          =>  u^{k+1} = Pi^g_{C_k}(Pi^g_{H_k}(w^k))
        # ------------------------------------------------------------------
        if np.linalg.norm(a) <= 1e-15:
            unew, _ = ph(wk, xi, beta_c)
        else:
            b_hk = float(a @ wk) - Phi_w            
            ut, _ = ph(wk, a, b_hk)                 
            unew, _ = ph(ut, xi, beta_c)

        Phi_new, _ = merit(inst, unew)              
        hist.append(Phi_new)
        uprev, u = u, unew
        if Phi_new < tol:
            break

    return dict(u=u, iters=k, time=time.perf_counter() - t0, hist=np.array(hist), Phi=hist[-1])

# ----------------------------------------------------------------------
# Thuật toán 3
# ----------------------------------------------------------------------
def b_hhpm(inst, geom, anchor, theta=0.3, maxit=4000, eps_c=1.0,
           tol_phi=1e-10, tol_ar=1e-10, gamma_exp=1.0):
    n = inst['n']; pb = geom['proj_box']; ph = geom['proj_half']
    prep = geom['prep']; gg = geom['gg']; ggs = geom['ggs']
    ystar = anchor.copy(); gy = gg(ystar)
    uprev, u = np.full(n, 1.0), np.full(n, 2.0)
    uprev, u = prep(uprev), prep(u)
    hist = []; iterates = []; t0 = time.perf_counter()
    for k in range(1, maxit + 1):
        eps_k = eps_c / (k + 1.0) ** 2
        gamma = (k + 1.0) ** (-gamma_exp)            
        diff = u - uprev; nd = np.linalg.norm(diff)
        beta = theta if nd == 0 else min(theta, eps_k / nd)
        wk = prep(u + beta * diff)
        Phi_w, a = merit(inst, wk)
        if np.linalg.norm(a) <= 1e-15:
            vk = pb(wk)
        else:
            b = a @ wk - Phi_w
            ut, _ = ph(wk, a, b); vk = pb(ut)
        # Bước Halpern
        unew = ggs(gamma * gy + (1.0 - gamma) * gg(vk))   
        Phi_new, _ = merit(inst, unew)
        hist.append(Phi_new); iterates.append(unew.copy())
       
        ar = np.linalg.norm(unew - u)
        uprev, u = u, unew
        if tol_phi > 0 and tol_ar > 0 and Phi_new < tol_phi and ar < tol_ar:
            break
    return dict(u=u, iters=k, time=time.perf_counter() - t0,
                hist=np.array(hist), Phi=hist[-1], iterates=iterates)

# ----------------------------------------------------------------------
# Kiểm tra tính đúng đắn
# ----------------------------------------------------------------------
def sanity(inst):
    rng = np.random.default_rng(1)
    u = rng.uniform(0.1, 5.0, inst['n'])
    Phi, g = merit(inst, u)
    e = 1e-6; gnum = np.zeros(inst['n'])
    for i in range(inst['n']):
        du = np.zeros(inst['n']); du[i] = e
        gnum[i] = (merit(inst, u + du)[0] - merit(inst, u - du)[0]) / (2 * e)
    # Sai số tương đối gradient
    grad_err = np.linalg.norm(g - gnum) / (np.linalg.norm(gnum) + 1e-30)
    Phi_star, _ = merit(inst, inst['u_star'])
    # Kiểm tra chiếu Bregman KL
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
    print(f"  Sai số tương đối gradient      : {s['grad_err']:.2e}")
    print(f"  Phi(u_star)  : {s['Phi_star']:.2e}")
    print(f"  KL nửa kgian KKT |<a,x>-b|: {s['kl_kkt']:.2e}  lam>0={s['kl_lam']:.3f}  min coord={s['kl_pos']:.3f}")
    print(f"  cond(A_mahal)=kappa^2     : {(inst['alpha'].max()/inst['alpha'].min()):.1f}")
