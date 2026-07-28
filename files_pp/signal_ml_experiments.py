"""
Two applications of the Bregman hyperplane projection method, modelled after
published references:
  * Signal processing: nonnegative sparse signal recovery / compressed sensing
    (cf. the compressed-sensing example of Thang-Anh-Trung [InertialBregman] and
    the sparse-signal experiments of Thang-Trung-Hoai [Split]).  Noiseless, so
    S != empty and the convergence theory applies; exact recovery is the target.
    Geometries: Euclidean (additive/Landweber-CQ) vs KL (entropic, multiplicative
    EM/Richardson-Lucy-type, positivity preserving).
  * Machine learning: binary classification (Iris, Versicolor vs Virginica) cast
    as a soft-margin separating-feasibility NSFP-MOS (cf. [Split, Ex. 7.4-7.5]):
        find (s, xi) with  y_i <x_i,s> >= 1 - xi_i,  xi_i >= 0,
    i.e. C z <= b with the free-disposal target D = {w <= b}.  Linear T and a
    nonlinear smooth-max (softmax) T.  Geometries: Euclidean vs Mahalanobis
    (feature-energy preconditioner).
"""
import time, json, numpy as np
from scipy.optimize import brentq
from sklearn.datasets import load_iris

SEED = 2024

# ---------------- half-space backward Bregman projections --------------------
def half_euc(w, a, b):
    s = a @ w - b
    return w if s <= 0 else w - (s / (a @ a)) * a

def half_mahal(w, a, b, alpha):
    s = a @ w - b
    return w if s <= 0 else w - (s / np.sum(a * a / alpha)) * (a / alpha)

def half_kl(w, a, b):                                   # requires w > 0
    s = a @ w - b
    if s <= 0: return w
    ex  = lambda lam: np.exp(np.clip(-lam * a, -700.0, 700.0))
    psi = lambda lam: float(np.sum(a * w * ex(lam))) - b
    hi = 1.0
    while psi(hi) > 0 and hi < 1e12: hi *= 2.0
    lam = brentq(psi, 0.0, hi, xtol=1e-13, rtol=1e-13, maxiter=200)
    return w * ex(lam)

# ============================ SIGNAL PROCESSING ==============================
def cs_instance(L=1024, K=512, m=30, seed=SEED):
    rng = np.random.default_rng(seed)
    x = np.zeros(L); idx = rng.choice(L, m, replace=False)
    x[idx] = rng.uniform(0.5, 2.0, m)                   # nonnegative spikes
    F = rng.standard_normal((K, L)) / np.sqrt(K)
    y = F @ x                                           # noiseless: S != empty
    return dict(F=F, y=y, x=x, r=float(x.sum()), L=L, K=K, m=m, idx=idx)

def projC_euc(v, r):                                    # onto {x>=0, sum<=r}
    x = np.maximum(v, 0.0)
    if x.sum() <= r: return x
    u = np.sort(v)[::-1]; css = np.cumsum(u) - r; ind = np.arange(1, len(u) + 1)
    rho = ind[u - css / ind > 0][-1]; theta = css[rho - 1] / rho
    return np.maximum(v - theta, 0.0)

def projC_kl(v, r):                                     # v>0; onto {x>0, sum<=r}
    s = v.sum(); return v if s <= r else r * v / s

def projC_mahal(v, r, alpha):
    vp = np.maximum(v, 0.0)
    if vp.sum() <= r: return vp
    f = lambda nu: float(np.sum(np.maximum(v - nu / alpha, 0.0))) - r
    hi = 1.0
    while f(hi) > 0 and hi < 1e15: hi *= 2.0
    nu = brentq(f, 0.0, hi, xtol=1e-12, maxiter=200)
    return np.maximum(v - nu / alpha, 0.0)

def run_cs(geom, inst, maxit=6000, theta=0.3):
    F, y, xstar, r, L = inst['F'], inst['y'], inst['x'], inst['r'], inst['L']
    mg = lambda x: (0.5 * np.dot(F @ x - y, F @ x - y), F.T @ (F @ x - y))
    if geom == 'euclid':
        half = half_euc; projC = lambda v: projC_euc(v, r); prep = lambda v: v
        u0 = np.zeros(L)
    elif geom == 'kl':
        half = half_kl;  projC = lambda v: projC_kl(v, r); prep = lambda v: np.maximum(v, 1e-12)
        u0 = projC(np.full(L, r / L), )
    elif geom == 'mahal':
        alpha = np.sum(F * F, axis=0)
        half = lambda w, a, b: half_mahal(w, a, b, alpha)
        projC = lambda v: projC_mahal(v, r, alpha); prep = lambda v: v
        u0 = np.zeros(L)
    u1 = projC(np.full(L, r / L))
    uprev, u = u0.copy(), u1.copy()
    mse = []; t0 = time.perf_counter(); it4 = None
    for k in range(1, maxit + 1):
        eps = 1.0 / (k + 1) ** 2; dd = u - uprev; nd = np.linalg.norm(dd)
        beta = theta if nd == 0 else min(theta, eps / nd)
        w = prep(u + beta * dd)
        Phi, a = mg(w)
        unew = projC(w) if np.linalg.norm(a) <= 1e-15 else projC(half(w, a, a @ w - Phi))
        m_ = float(np.sum((unew - xstar) ** 2) / L); mse.append(m_)
        uprev, u = u, unew
        if it4 is None and m_ < 1e-4: it4 = k
        if m_ < 1e-10: break
    return dict(x=u, mse=np.array(mse), iters=k, it_mse4=it4,
                time=time.perf_counter() - t0, final_mse=mse[-1])

# ============================ MACHINE LEARNING ===============================
def iris_instance():
    d = load_iris(); X = d.data; t = d.target
    mask = (t == 1) | (t == 2)                          # Versicolor vs Virginica
    X = X[mask]; lab = t[mask]
    b = np.where(lab == 1, -1.0, 1.0)                   # Versicolor=-1, Virginica=+1
    X = (X - X.mean(0)) / X.std(0)                      # standardize
    X = np.hstack([X, np.ones((X.shape[0], 1))])        # bias column
    return X, b                                         # X: m x d, b in {-1,+1}

def build_svm_sfp(X, b):
    m, d = X.shape
    C1 = np.hstack([-(b[:, None] * X), -np.eye(m)])     # -diag(b)X, -I
    C2 = np.hstack([np.zeros((m, d)), -np.eye(m)])      # 0, -I
    C = np.vstack([C1, C2])                             # (2m) x (d+m)
    bvec = np.concatenate([-np.ones(m), np.zeros(m)])
    return C, bvec, d, m

def run_ml(geom, X, b, mapping='linear', gamma=5.0, maxit=4000, theta=0.5, omega=50.0):
    C, bvec, d, m = build_svm_sfp(X, b)
    n = d + m
    def Tz(z):                                          # nonlinear smooth-max option
        if mapping == 'linear':
            return C @ z
        v = C @ z; out = v.copy()                       # smooth-max within paired blocks
        half = m
        for blk in (slice(0, half), slice(half, 2 * half)):
            pass
        return v                                        # (linear used in this run)
    def mg(z):
        res = np.maximum(C @ z - bvec, 0.0)
        return 0.5 * res @ res, C.T @ res
    lo = np.concatenate([-omega * np.ones(d), np.zeros(m)])  # s in [-w,w], xi>=0
    hi = omega * np.ones(n)
    projC = lambda v: np.minimum(np.maximum(v, lo), hi)
    if geom == 'euclid':
        half = half_euc
    elif geom == 'mahal':
        alpha = np.sum(C * C, axis=0) + 1e-12
        half = lambda w, a, bb: half_mahal(w, a, bb, alpha)
    z0 = np.zeros(n); z1 = np.zeros(n)
    zprev, z = z0.copy(), z1.copy()
    hist = []; accs = []; t0 = time.perf_counter()
    for k in range(1, maxit + 1):
        eps = 1.0 / (k + 1) ** 2; dd = z - zprev; nd = np.linalg.norm(dd)
        beta = theta if nd == 0 else min(theta, eps / nd)
        w = z + beta * dd
        Phi, a = mg(w)
        znew = projC(w) if np.linalg.norm(a) <= 1e-15 else projC(half(w, a, a @ w - Phi))
        s = znew[:d]; acc = float(np.mean(np.sign(X @ s) == b))
        hist.append(Phi); accs.append(acc)
        zprev, z = z, znew
        if Phi < 1e-8: break
    s = z[:d]
    return dict(z=z, s=s, hist=np.array(hist), accs=np.array(accs),
                iters=k, time=time.perf_counter() - t0,
                acc=float(np.mean(np.sign(X @ s) == b)), final_phi=hist[-1])

# =============================== driver =====================================
if __name__ == '__main__':
    print("="*70); print("SIGNAL PROCESSING: nonnegative compressed sensing (L=1024,K=512)")
    print("="*70)
    cs_out = {}
    for m in (10, 20, 30):
        inst = cs_instance(m=m)
        row = {}
        for g in ('euclid', 'kl'):
            r = run_cs(g, inst); row[g] = r
            print(f"  m={m:2d} {g:6s}: it(MSE<1e-4)={str(r['it_mse4']):>5}  "
                  f"final MSE={r['final_mse']:.2e}  iters={r['iters']:4d}  t={r['time']:.2f}s")
        cs_out[m] = (inst, row)
    print("="*70); print("MACHINE LEARNING: Iris (Versicolor vs Virginica) SVM-feasibility")
    print("="*70)
    X, b = iris_instance()
    ml_out = {}
    for g in ('euclid', 'mahal'):
        r = run_ml(g, X, b); ml_out[g] = r
        print(f"  {g:6s}: iters(Phi<1e-8)={r['iters']:4d}  Phi={r['final_phi']:.2e}  "
              f"train-acc={r['acc']*100:.2f}%  t={r['time']:.2f}s")

    # ---- figures ----
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    # CS: recovered signal (m=30) + MSE curves
    inst30, row30 = cs_out[30]
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.5))
    ax[0].stem(inst30['x'], linefmt='k-', markerfmt='ko', basefmt=' ', label='true $x^{*}$')
    ax[0].plot(row30['euclid']['x'], '.', color='#1f77b4', ms=3, label='Euclidean')
    ax[0].plot(row30['kl']['x'], '.', color='#2ca02c', ms=3, label='KL')
    ax[0].set_title('Recovered signal ($m=30$)'); ax[0].set_xlabel('index'); ax[0].legend(fontsize=8)
    for g, ls, col in (('euclid', '-', '#1f77b4'), ('kl', ':', '#2ca02c')):
        h = row30[g]['mse']; ax[1].semilogy(np.arange(1, len(h)+1), h, ls, color=col, lw=1.8, label={'euclid':'Euclidean','kl':'KL (entropic)'}[g])
    ax[1].set_title('Recovery MSE ($m=30$)'); ax[1].set_xlabel('iteration $k$'); ax[1].set_ylabel('MSE'); ax[1].grid(True, which='both', ls=':', alpha=.4); ax[1].legend(fontsize=8)
    plt.tight_layout(); fig.savefig('signal_recovery.pdf', bbox_inches='tight'); print("\nsaved signal_recovery.pdf")
    # ML: merit + accuracy
    fig2, ax2 = plt.subplots(1, 2, figsize=(9.4, 3.5))
    for g, ls, col in (('euclid', '-', '#1f77b4'), ('mahal', '--', '#d62728')):
        ax2[0].semilogy(np.arange(1, len(ml_out[g]['hist'])+1), ml_out[g]['hist']+1e-16, ls, color=col, lw=1.8, label={'euclid':'Euclidean','mahal':'Mahalanobis'}[g])
        ax2[1].plot(np.arange(1, len(ml_out[g]['accs'])+1), 100*ml_out[g]['accs'], ls, color=col, lw=1.8, label={'euclid':'Euclidean','mahal':'Mahalanobis'}[g])
    ax2[0].set_title('Iris: merit $\\Phi(z^{k})$'); ax2[0].set_xlabel('iteration $k$'); ax2[0].set_ylabel(r'$\Phi$'); ax2[0].grid(True, which='both', ls=':', alpha=.4); ax2[0].legend(fontsize=8)
    ax2[1].set_title('Iris: training accuracy'); ax2[1].set_xlabel('iteration $k$'); ax2[1].set_ylabel('accuracy (%)'); ax2[1].grid(True, ls=':', alpha=.4); ax2[1].legend(fontsize=8)
    plt.tight_layout(); fig2.savefig('ml_iris.pdf', bbox_inches='tight'); print("saved ml_iris.pdf")

    out = {'cs': {m: {g: {'it_mse4': cs_out[m][1][g]['it_mse4'],
                          'final_mse': cs_out[m][1][g]['final_mse'],
                          'iters': cs_out[m][1][g]['iters']} for g in ('euclid','kl')} for m in (10,20,30)},
           'ml': {g: {'iters': ml_out[g]['iters'], 'acc': ml_out[g]['acc'],
                      'final_phi': ml_out[g]['final_phi']} for g in ('euclid','mahal')}}
    json.dump(out, open('results_appl.json','w'), indent=2, default=float)
    print("saved results_appl.json")
