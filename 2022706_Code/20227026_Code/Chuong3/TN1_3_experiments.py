"""
Hai thực nghiệm:
  Thực nghiệm 1:
      Chạy Thuật toán 1 và Thuật toán 2 với ba hàm sinh (Euclid, Mahalanobis, KL).
  Thực nghiệm 3:
      Chạy Thuật toán 3 với hai điểm neo khác nhau y1, y2.
"""

import time, numpy as np, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from nsfp_experiments import (build_instance, make_geometry, merit,
                                    b_ihpm, b_rihpm, b_hhpm, SEED)

inst = build_instance()
GEOMS = ['euclid', 'mahal', 'kl']
LABEL = {'euclid': 'Euclid', 'mahal': 'Mahalanobis', 'kl': 'KL (entropic)'}
TOL = 1e-10

# -----------------------------------------------------------------------
# Thực nghiệm 1
# -----------------------------------------------------------------------
print("="*72)
print("Thực nghiệm 1: tol Phi <", TOL, ")")
print("="*72)
res1 = {}
for name in GEOMS:
    geom = make_geometry(name, inst)
    ri = b_ihpm(inst, geom, tol=TOL, maxit=30000)
    rr = b_rihpm(inst, geom, tol=TOL, maxit=30000)
    res1[name] = dict(ihpm=ri, rihpm=rr)
    print(f"{LABEL[name]:>14} | B-iHPM : it={ri['iters']:6d}  t={ri['time']:6.2f}s  Phi={ri['Phi']:.2e}"
          f"   || B-RiHPM: it={rr['iters']:6d}  t={rr['time']:6.2f}s  Phi={rr['Phi']:.2e}")

# -----------------------------------------------------------------------
# Thực nghiệm 3
# -----------------------------------------------------------------------
print("="*72)
print("Thực nghiệm 3: tol Phi <", TOL, ")")
print("="*72)

anchors = {'y1': np.full(inst['n'], 0.5),
           'y2': np.linspace(0.2, 6.0, inst['n'])}
res2 = {}
for name in GEOMS:
    geom = make_geometry(name, inst)
    out = {}
    for an, yv in anchors.items():
        rh = b_hhpm(inst, geom, yv, maxit=6000)
        uK = rh['u']
        # Phần dư biến phân tại u^K:
        # VI_{y*}(u^K) = <grad g(y*) - grad g(u^K), u_star - u^K>
        # Nếu u^K -> Pi^g_S(y*) thì VI_{y*}(u^K) <= 0 (điều kiện tối ưu Bregman).
        # Dùng u_star (nghiệm trồng) làm điểm kiểm tra p thuộc S.
        vi = float((geom['gg'](yv) - geom['gg'](uK)) @ (inst['u_star'] - uK))
        out[an] = dict(uK=uK, Phi=rh['Phi'], hist=rh['hist'], vi=vi,
                       feas=merit(inst, uK)[0],
                       iterates=rh['iterates'])   # lưu iterates để dùng lại bên dưới
    # Khoảng cách giữa hai giới hạn: nếu > 0 thì giới hạn phụ thuộc vào điểm neo
    sep = np.linalg.norm(out['y1']['uK'] - out['y2']['uK'])
    res2[name] = dict(out=out, sep=sep)
    print(f"{LABEL[name]:>14} | Phi(u_y1)={out['y1']['Phi']:.1e}  Phi(u_y2)={out['y2']['Phi']:.1e}"
          f"  VI_y1={out['y1']['vi']:+.2e}  ||u_y1-u_y2||={sep:.3f}")
# Tốc độ hội tụ
# Dùng lại iterates đã lưu từ vòng trên, không chạy lại Thuật toán 3
print("-"*72)
for name in GEOMS:
    its = res2[name]['out']['y1']['iterates']
    uK = its[-1]
    # ||u^k - u^K|| decay
    dk = [np.linalg.norm(its[k] - uK) for k in range(0, len(its), max(1, len(its)//6))]
    print(f"{LABEL[name]:>14} | ||u^k-u^K|| tại các k lấy mẫu: " + "  ".join(f"{x:.2e}" for x in dk))

# ---------------- Thực nghiệm 1 -------------------------
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5))
styles = {'euclid': ('-', '#1f77b4'), 'mahal': ('--', '#d62728'), 'kl': (':', '#2ca02c')}
for name in GEOMS:
    h = res1[name]['ihpm']['hist']; ls, col = styles[name]
    ax[0].semilogy(np.arange(1, len(h)+1), h, ls, color=col, lw=1.8, label=LABEL[name])
    hr = res1[name]['rihpm']['hist']
    ax[1].semilogy(np.arange(1, len(hr)+1), hr, ls, color=col, lw=1.8, label=LABEL[name])
for a, ttl in zip(ax, ['Thuật toán 1', 'Thuật toán 2']):
    a.set_xlabel('Số lần lặp $k$'); a.set_ylabel(r'$\Phi(u^{k})$')
    a.set_title(ttl) #a.grid(True, which='both', ls=':', alpha=0.4); a.legend(fontsize=8)
plt.tight_layout()
fig.savefig('convergence.pdf', bbox_inches='tight')
print("\n Đã lưu convergence.pdf")
