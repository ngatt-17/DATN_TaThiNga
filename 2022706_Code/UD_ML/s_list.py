import numpy as np
from sklearn.datasets import load_iris
import importlib, sys
sys.path.insert(0, '/home/claude')
import svm_multiclass_ova_v1 as M

CLASS_NAMES = M.CLASS_NAMES
X, labels = M.iris_instance()

# ---- Old alpha version of run_ml_softmax (sum(C*C) + ratio) ----
def run_ml_softmax_old(geom, X, b, gamma_scheme='log', gamma_fixed=10.0,
                        maxit=4000, theta=0.5, omega=50.0):
    C1, C2, C, bvec, d, m = M.build_svm_sfp(X, b)
    n = d + m

    def mg(z, k):
        if gamma_scheme == 'log':
            gamma = np.log(k + 1) + 1e-6
        elif gamma_scheme == 'exp':
            gamma = np.exp(0.01 * k)
        else:
            gamma = gamma_fixed
        return M.merit_softmax(z, C1, C2, gamma), gamma

    lo = np.concatenate([-omega * np.ones(d), np.zeros(m)])
    hi = omega * np.ones(n)
    projC = lambda v: np.minimum(np.maximum(v, lo), hi)

    if geom == 'euclid':
        half = M.half_euc
    elif geom == 'mahal':
        raw = np.sum(C * C, axis=0) + 1e-12
        alpha = raw.copy()
        ratio = raw[:d].mean() / raw[d:].mean()
        alpha[d:] *= ratio
        half = lambda w, a, bb: M.half_mahal(w, a, bb, alpha)
    else:
        raise ValueError(geom)

    zprev, z = np.zeros(n), np.zeros(n)
    for k in range(1, maxit + 1):
        eps = 1.0 / (k + 1) ** 2
        dd = z - zprev
        nd = np.linalg.norm(dd)
        beta = theta if nd == 0 else min(theta, eps / nd)
        w = z + beta * dd
        (Phi, a), gamma = mg(w, k)
        if np.linalg.norm(a) <= 1e-15:
            znew = projC(w)
        else:
            znew = projC(half(w, a, a @ w - Phi))
        zprev, z = z, znew
        if Phi < 1e-8:
            break
    return dict(s=z[:d], iters=k)


def run_one_vs_all_old(X, labels, geom, **kwargs):
    s_list, iters_list = [], []
    for c in range(3):
        b_c = np.where(labels == c, 1.0, -1.0)
        r = run_ml_softmax_old(geom, X, b_c, **kwargs)
        s_list.append(r['s'])
        iters_list.append(r['iters'])
    scores = X @ np.array(s_list).T
    preds = np.argmax(scores, axis=1)
    acc_ova = float(np.mean(preds == labels))
    return s_list, iters_list, preds, acc_ova


# ---- Run old vs new for softmax/exp/mahal ----
s_old, it_old, pred_old, acc_old = run_one_vs_all_old(X, labels, 'mahal', gamma_scheme='exp')
r_new = M.run_one_vs_all(X, labels, geom='mahal', mapping='softmax', gamma_scheme='exp')
s_new, it_new, pred_new, acc_new = r_new['s_list'], r_new['iters_list'], None, r_new['acc_ova']
scores_new = X @ np.array(s_new).T
pred_new = np.argmax(scores_new, axis=1)

print("="*70)
print("γ=exp(0.01k) / Mahal — so sánh OLD alpha vs NEW alpha (alpha1+alpha2)")
print("="*70)

for c in range(3):
    print(f"\n-- Lớp {c} ({CLASS_NAMES[c]} vs Rest) --")
    print(f"  iters: old={it_old[c]:4d}   new={it_new[c]:4d}")
    print(f"  s_old = {np.round(s_old[c], 5)}")
    print(f"  s_new = {np.round(s_new[c], 5)}")
    print(f"  diff  = {np.round(s_new[c]-s_old[c], 5)}")
    print(f"  ||diff|| = {np.linalg.norm(s_new[c]-s_old[c]):.6f}")

print(f"\nacc OvA: old={acc_old*100:.2f}%   new={acc_new*100:.2f}%")

flips = np.where(pred_old != pred_new)[0]
print(f"\nSố mẫu đổi nhãn dự đoán: {len(flips)}")
for i in flips:
    print(f"  idx={i:3d}  true={labels[i]} ({CLASS_NAMES[labels[i]]})"
          f"  pred_old={pred_old[i]} ({CLASS_NAMES[pred_old[i]]})"
          f"  pred_new={pred_new[i]} ({CLASS_NAMES[pred_new[i]]})"
          f"  scores_new={np.round(scores_new[i],4)}")