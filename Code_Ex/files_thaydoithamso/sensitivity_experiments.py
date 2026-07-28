"""
Parameter-sensitivity studies for the synthetic NSFP-MOS instance
(Chapter 3 numerical illustration of the Bregman hyperplane projection
methods B-iHPM / B-RiHPM / B-HHPM).

Four studies, all built on the same `build_instance` / `make_geometry`
machinery as `nsfp_experiments.py` / `run_experiments_fixed.py`:

  (A) kappa  -- condition number of the Mahalanobis metric A = diag(d^2),
                d_k = kappa^{(k-1)/(n-1)}.  Shows how the Mahalanobis
                speed-up of B-iHPM (Algorithm 1) over the Euclidean and
                entropic geometries grows with ill-conditioning.

  (B) theta  -- inertial parameter theta in [0,1) of Step 1 (B-iHPM).
                Shows how the inertial extrapolation affects the
                iteration count, for fixed kappa=40.

  (C) gamma_k -- Halpern schedule exponent p in gamma_k=(k+1)^{-p} of
                B-HHPM (Algorithm 3).  Condition (eq:gamma) in the paper
                requires gamma_k->0, sum_k gamma_k=infinity and
                eps_k=o(gamma_k); for gamma_k=(k+1)^{-p} this means
                p in (0,1] is valid (paper uses p=1) while p>1 violates
                sum_k gamma_k=infinity (and p>=2 additionally violates
                eps_k=o(gamma_k)).  We track convergence of u^k to a
                reference point u_ref (a long run with the paper's
                schedule p=1) to illustrate that only p in (0,1]
                reproduces the Bregman projection u^dagger=Pi^g_S(y*),
                while p>1 instead drifts towards an *arbitrary* point of
                S selected by the B-iHPM dynamics (small Phi, but wrong
                selection).

  (D) n      -- problem dimension (m=3, p=25, kappa=40 fixed).  Shows how
                the iteration counts of B-iHPM and B-RiHPM, and their
                wall-clock times, scale with n.

Outputs
-------
  sensitivity_kappa_theta_n.pdf  -- 1x3 figure for studies (A),(B),(D)
  sensitivity_gamma.pdf          -- 1x3 figure for study (C)
  sensitivity_results.json       -- all numbers, for the LaTeX tables
"""
import json
import time
import warnings
from matplotlib.ticker import ScalarFormatter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from nsfp_experiments import build_instance, make_geometry, b_ihpm, b_rihpm, b_hhpm, SEED

# the KL half-space projection can overflow exp() at very large kappa;
# this is harmless (np.clip already bounds the exponent) and only emits
# RuntimeWarnings, so we silence them for a clean log.
warnings.filterwarnings('ignore', category=RuntimeWarning)

GEOMS = ['euclid', 'mahal', 'kl']
LABEL = {'euclid': 'Euclid', 'mahal': 'Mahalanobis', 'kl': 'KL (entropic)'}
STYLE = {'euclid': ('-', 'o', '#1f77b4'),
         'mahal': ('--', 's', '#d62728'),
         'kl': (':', '^', '#2ca02c')}
TOL = 1e-10


# ----------------------------------------------------------------------
# (A) kappa sensitivity:  B-iHPM iteration count vs. condition number
# ----------------------------------------------------------------------
def study_kappa(kappas, n=100, m=3, p=25, theta=0.3, maxit=20000):
    print("=" * 72)
    print("STUDY A: B-iHPM vs. condition number kappa  (n=%d, m=%d, p=%d, theta=%.2f)" % (n, m, p, theta))
    print("=" * 72)
    rows = {g: [] for g in GEOMS}
    for kap in kappas:
        inst = build_instance(n=n, m=m, p=p, kappa=kap, seed=SEED)
        line = f"  kappa={kap:6.1f} (cond={kap**2:8.1f}) | "
        for g in GEOMS:
            geom = make_geometry(g, inst)
            r = b_ihpm(inst, geom, theta=theta, tol=TOL, maxit=maxit)
            rows[g].append(dict(kappa=kap, iters=int(r['iters']), time=r['time'], Phi=r['Phi']))
            line += f"{LABEL[g]:>12}: it={r['iters']:5d}  "
        print(line)
    print("-" * 72)
    for kap, eu, ma in zip(kappas, rows['euclid'], rows['mahal']):
        red = 100.0 * (eu['iters'] - ma['iters']) / eu['iters']
        print(f"  kappa={kap:6.1f} | Mahalanobis reduction over Euclidean: {red:6.1f}%")
    return rows


# ----------------------------------------------------------------------
# (B) theta sensitivity:  B-iHPM iteration count vs. inertial parameter
# ----------------------------------------------------------------------
def study_theta(thetas, kappa=40.0, n=100, m=3, p=25, maxit=20000):
    print("=" * 72)
    print("STUDY B: B-iHPM vs. inertial parameter theta  (n=%d, m=%d, p=%d, kappa=%.1f)" % (n, m, p, kappa))
    print("=" * 72)
    inst = build_instance(n=n, m=m, p=p, kappa=kappa, seed=SEED)
    rows = {g: [] for g in GEOMS}
    for th in thetas:
        line = f"  theta={th:.2f} | "
        for g in GEOMS:
            geom = make_geometry(g, inst)
            r = b_ihpm(inst, geom, theta=th, tol=TOL, maxit=maxit)
            rows[g].append(dict(theta=th, iters=int(r['iters']), time=r['time'], Phi=r['Phi']))
            line += f"{LABEL[g]:>12}: it={r['iters']:5d}  "
        print(line)
    return rows


# ----------------------------------------------------------------------
# (C) gamma_k schedule sensitivity:  B-HHPM selection of u^dagger
# ----------------------------------------------------------------------
def study_gamma(gamma_exps, ref_exp=1.0, kappa=40.0, n=100, m=3, p=25,
                maxit=6000, ref_maxit=20000):
    print("=" * 72)
    print("STUDY C: B-HHPM vs. Halpern schedule gamma_k=(k+1)^(-p)  "
          "(n=%d, m=%d, p=%d, kappa=%.1f, anchor y*=0.5*1)" % (n, m, p, kappa))
    print("=" * 72)
    inst = build_instance(n=n, m=m, p=p, kappa=kappa, seed=SEED)
    anchor = np.full(n, 0.5)
    out = {}
    for g in GEOMS:
        geom = make_geometry(g, inst)
        t0 = time.perf_counter()
        ref = b_hhpm(inst, geom, anchor, maxit=ref_maxit, tol_phi=0, tol_ar=0, gamma_exp=ref_exp)
        u_ref = ref['u']
        print(f"\n  {LABEL[g]}  (reference run p={ref_exp}, {ref_maxit} iters, "
              f"Phi={ref['Phi']:.2e}, t={time.perf_counter()-t0:.2f}s)")
        curves = {}
        for pexp in gamma_exps:
            r = b_hhpm(inst, geom, anchor, maxit=maxit, tol_phi=0, tol_ar=0, gamma_exp=pexp)
            its = r['iterates']
            dist = np.array([np.linalg.norm(u - u_ref) for u in its])
            vi = float((geom['gg'](anchor) - geom['gg'](r['u'])) @ (inst['u_star'] - r['u']))
            valid_sum = (pexp <= 1.0)
            valid_eps = (pexp < 2.0)
            tag = "valid (eq:gamma holds)" if (valid_sum and valid_eps) else \
                  "INVALID: sum gamma_k < inf" if not valid_sum and valid_eps else \
                  "INVALID: sum gamma_k<inf AND eps_k != o(gamma_k)"
            curves[pexp] = dict(dist=dist.tolist(), Phi=float(r['Phi']),
                                 final_dist=float(dist[-1]), vi=vi, tag=tag)
            print(f"    p={pexp:4.2f}  Phi(u^K)={r['Phi']:9.2e}  "
                  f"||u^K-u_ref||={dist[-1]:8.4f}  VI={vi:+10.3e}   {tag}")
        out[g] = dict(u_ref=u_ref.tolist(), ref_Phi=float(ref['Phi']), curves=curves)
    return out


# ----------------------------------------------------------------------
# (D) n sensitivity:  B-iHPM / B-RiHPM iteration counts & timing vs. n
# ----------------------------------------------------------------------
def study_n(ns, kappa=40.0, m=3, p=25, maxit=20000):
    print("=" * 72)
    print("STUDY D: B-iHPM / B-RiHPM vs. problem size n  (m=%d, p=%d, kappa=%.1f)" % (m, p, kappa))
    print("=" * 72)
    rows = {g: {'ihpm': [], 'rihpm': []} for g in GEOMS}
    for n in ns:
        inst = build_instance(n=n, m=m, p=p, kappa=kappa, seed=SEED)
        line = f"  n={n:4d} | "
        for g in GEOMS:
            geom = make_geometry(g, inst)
            ri = b_ihpm(inst, geom, tol=TOL, maxit=maxit)
            rr = b_rihpm(inst, geom, tol=TOL, maxit=maxit)
            rows[g]['ihpm'].append(dict(n=n, iters=int(ri['iters']), time=ri['time'], Phi=ri['Phi']))
            rows[g]['rihpm'].append(dict(n=n, iters=int(rr['iters']), time=rr['time'], Phi=rr['Phi']))
            line += f"{LABEL[g]:>12}: iHPM={ri['iters']:5d} ({ri['time']*1e3:5.1f}ms)  RiHPM={rr['iters']:5d} ({rr['time']*1e3:5.1f}ms)  "
        print(line)
    return rows


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
import matplotlib.pyplot as plt

def plot_kappa_theta_n_separated(res_kappa, kappas, res_theta, thetas, res_n, ns):
    
    # ---------------------------------------------------------
    # (A) Số vòng lặp theo kappa, log-log
    # ---------------------------------------------------------
    figA, axA = plt.subplots(figsize=(5, 4))
    for g in GEOMS:
        ls, mk, col = STYLE[g]
        it = [r['iters'] for r in res_kappa[g]]
        axA.loglog(kappas, it, ls, marker=mk, color=col, lw=1.6, ms=4, label=LABEL[g])
    
    axA.set_xlabel(r'$\kappa$')
    axA.set_ylabel('Số vòng lặp (Thuật toán 1)')
    axA.set_title(r'Số vòng lặp theo $\kappa$')
    
    # --- CHỈNH TRỤC X ---
    axA.set_xticks(kappas)  
    axA.set_xticklabels([str(k) for k in kappas])  
    
    # --- CHỈNH TRỤC Y ---
    # Thêm các mốc trung gian để lấp đầy khoảng trống, giúp dễ đọc số liệu hơn
    mocs_y = [5, 10, 20, 50, 100, 200, 500, 1000]
    axA.set_yticks(mocs_y)
    axA.set_yticklabels([str(y) for y in mocs_y])
    
    # Tắt các vạch chia phụ li ti cho thoáng đồ thị
    axA.minorticks_off()
    
    axA.grid(True, which='both', ls=':', alpha=0.4)
    axA.legend(fontsize=8)
    
    figA.tight_layout()
    figA.savefig('sensitivity_kappa.pdf', bbox_inches='tight')
    plt.close(figA)
    print("Đã lưu sensitivity_kappa.pdf")

    # ---------------------------------------------------------
    # (B) Số vòng lặp theo theta
    # ---------------------------------------------------------
    figB, axB = plt.subplots(figsize=(5, 4))
    for g in GEOMS:
        ls, mk, col = STYLE[g]
        it = [r['iters'] for r in res_theta[g]]
        axB.plot(thetas, it, ls, marker=mk, color=col, lw=1.6, ms=4, label=LABEL[g])
        
    axB.set_xlabel(r'$\theta$')
    axB.set_ylabel('Số vòng lặp (Thuật toán 1)')
    axB.set_title(r'Số vòng lặp theo quán tính $\theta$ ($\kappa=40$)')
    axB.grid(True, ls=':', alpha=0.4)
    axB.legend(fontsize=8)
    
    figB.tight_layout()
    figB.savefig('sensitivity_theta.pdf', bbox_inches='tight')
    plt.close(figB)
    print("Đã lưu sensitivity_theta.pdf")

    # ---------------------------------------------------------
    # (D) Số vòng lặp theo n (Thuật toán 1 nét liền, B-RiHPM nét đứt, log-y)
    # ---------------------------------------------------------
    figD, axD = plt.subplots(figsize=(5, 4))
    for g in GEOMS:
        ls, mk, col = STYLE[g]
        it_i = [r['iters'] for r in res_n[g]['ihpm']]
        it_r = [r['iters'] for r in res_n[g]['rihpm']]
        
        axD.semilogy(ns, it_i, '-', marker=mk, color=col, lw=1.6, ms=4, label=f'{LABEL[g]} (Thuật toán 1)')
        axD.semilogy(ns, it_r, '--', marker=mk, color=col, lw=1.2, ms=4, alpha=0.6, label=f'{LABEL[g]} (Thuật toán 2)')
        
    axD.set_xlabel(r'$n$')
    axD.set_ylabel('Số vòng lặp')
    axD.set_title(r'Số vòng lặp theo $n$ ($\kappa=40$)')
    axD.grid(True, which='both', ls=':', alpha=0.4)
    axD.legend(fontsize=7, ncol=1)
    
    figD.tight_layout()
    figD.savefig('sensitivity_n.pdf', bbox_inches='tight')
    plt.close(figD)
    print("Đã lưu sensitivity_n.pdf\nToàn bộ biểu đồ đã được lưu thành công!")

def plot_gamma(res_gamma, gamma_exps):
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6))
    cmap = plt.cm.viridis(np.linspace(0.1, 0.9, len(gamma_exps)))
    for j, g in enumerate(GEOMS):
        for pexp, col in zip(gamma_exps, cmap):
            dist = np.array(res_gamma[g]['curves'][pexp]['dist'])
            ls = '-' if pexp <= 1.0 else '--'
            ax[j].semilogy(np.arange(1, len(dist) + 1), dist, ls, color=col, lw=1.6,
                           label=rf'$p={pexp:g}$')
        ax[j].set_xlabel(r'Số lần lặp $k$')
        ax[j].set_ylabel(r'$\|u^{k}-u_{\mathrm{ref}}\|$')
        ax[j].set_title(LABEL[g])
        ax[j].grid(True, which='both', ls=':', alpha=0.4)
        ax[j].legend(fontsize=7, ncol=2)
    #fig.suptitle(r'B-HHPM: distance to $u_{\mathrm{ref}} \approx u^{\dagger}$ for '
                  #r'$\gamma_k=(k{+}1)^{-p}$  (solid $p \leq 1$: valid; dashed $p>1$: violates '
                  #r'$\sum_k \gamma_k=\infty$)', fontsize=9)
    plt.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig('sensitivity_gamma.pdf', bbox_inches='tight')
    print("saved sensitivity_gamma.pdf")


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
if __name__ == '__main__':
    kappas = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    thetas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    gamma_exps = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    ns = [25, 50, 100, 200, 400]

    res_kappa = study_kappa(kappas)
    res_theta = study_theta(thetas)
    res_gamma = study_gamma(gamma_exps)
    res_n = study_n(ns)

    with open('sensitivity_results.json', 'w') as f:
        json.dump(dict(seed=SEED,
                        kappa=dict(values=kappas, res=res_kappa),
                        theta=dict(values=thetas, res=res_theta),
                        gamma=dict(values=gamma_exps, res=res_gamma),
                        n=dict(values=ns, res=res_n)),
                  f, indent=2, default=float)
    print("\nsaved sensitivity_results.json")

    #plot_kappa_theta_n(res_kappa, kappas, res_theta, thetas, res_n, ns)
    plot_kappa_theta_n_separated(res_kappa, kappas, res_theta, thetas, res_n, ns)
    plot_gamma(res_gamma, gamma_exps)
