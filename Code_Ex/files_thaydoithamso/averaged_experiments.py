"""
averaged_experiments.py
-----------------------
Chạy Thuật toán 1 trên 8 seeds độc lập và tính kết quả trung bình,
bổ sung cho run_experiments_fixed.py (seed cố định 20240607).

Seeds: 11, 23, 42, 77, 101, 202, 303, 404
Ba hình học: Euclid, Mahalanobis, KL (entropic)

Kết quả in ra:
  - Bảng trung bình/min/max số vòng lặp theo hình học
  - Phần trăm giảm số vòng lặp của Mahalanobis so với Euclid
  - File averaged_results.json lưu toàn bộ số liệu thô để dùng trong LaTeX

Cách dùng:
    python averaged_experiments.py
(Cần nsfp_experiments.py nằm cùng thư mục)
"""

import json
import numpy as np
from nsfp_experiments import build_instance, make_geometry, b_ihpm

# -----------------------------------------------------------------------
# Tham số
# -----------------------------------------------------------------------
SEEDS = [11, 23, 42, 77, 101, 202, 303, 404]
GEOMS = ['euclid', 'mahal', 'kl']
LABEL = {'euclid': 'Euclid', 'mahal': 'Mahalanobis', 'kl': 'KL (entropic)'}
TOL   = 1e-10
THETA = 0.3
MAXIT = 30_000

# Tham số bài toán (giống run_experiments_fixed.py)
N, M, P, KAPPA = 100, 3, 25, 40.0


# -----------------------------------------------------------------------
# Chạy thực nghiệm
# -----------------------------------------------------------------------
def run_averaged():
    # raw_data[geom] = list of dict per seed
    raw_data = {g: [] for g in GEOMS}

    print("=" * 72)
    print(f"AVERAGED B-iHPM  ({len(SEEDS)} seeds: {SEEDS})")
    print(f"  n={N}, m={M}, p={P}, kappa={KAPPA}, theta={THETA}, tol={TOL:.0e}")
    print("=" * 72)
    print(f"{'Seed':>6}  {'Euclid':>10}  {'Mahalanobis':>13}  {'KL (entrop.)':>14}")
    print("-" * 50)

    for seed in SEEDS:
        inst = build_instance(n=N, m=M, p=P, kappa=KAPPA, seed=seed)
        row = {}
        for g in GEOMS:
            geom = make_geometry(g, inst)
            r = b_ihpm(inst, geom, theta=THETA, tol=TOL, maxit=MAXIT)
            row[g] = dict(iters=int(r['iters']), time=float(r['time']), Phi=float(r['Phi']))
            raw_data[g].append(row[g])

        eu_it = row['euclid']['iters']
        ma_it = row['mahal']['iters']
        kl_it = row['kl']['iters']
        red   = 100.0 * (eu_it - ma_it) / eu_it
        print(f"  {seed:>6}  {eu_it:>10d}  {ma_it:>13d}  {kl_it:>14d}   "
              f"[Mahal -{red:.1f}% vs Euclid]")

    # -----------------------------------------------------------------------
    # Tổng hợp thống kê
    # -----------------------------------------------------------------------
    print("=" * 72)
    print("THỐNG KÊ TỔNG HỢP")
    print("=" * 72)

    stats = {}
    for g in GEOMS:
        its   = np.array([d['iters'] for d in raw_data[g]], dtype=float)
        times = np.array([d['time']  for d in raw_data[g]])
        stats[g] = dict(
            mean_iters = float(np.mean(its)),
            std_iters  = float(np.std(its, ddof=1)),
            min_iters  = int(np.min(its)),
            max_iters  = int(np.max(its)),
            mean_time  = float(np.mean(times)),
        )
        print(f"  {LABEL[g]:>14}: "
              f"trung bình = {stats[g]['mean_iters']:6.1f} vòng lặp  "
              f"(min={stats[g]['min_iters']}, max={stats[g]['max_iters']}, "
              f"std={stats[g]['std_iters']:.1f})")

    # Phần trăm giảm Mahalanobis so với Euclid (theo từng seed rồi lấy trung bình)
    reductions = []
    for d_eu, d_ma in zip(raw_data['euclid'], raw_data['mahal']):
        reductions.append(100.0 * (d_eu['iters'] - d_ma['iters']) / d_eu['iters'])
    reductions = np.array(reductions)

    print()
    print("  Mahalanobis giảm số vòng lặp so với Euclid:")
    print(f"    Trung bình : {reductions.mean():.1f}%")
    print(f"    Khoảng     : [{reductions.min():.1f}%, {reductions.max():.1f}%]")

    # -----------------------------------------------------------------------
    # So sánh với seed cố định của paper (20240607)
    # -----------------------------------------------------------------------
    print()
    print("  So sánh với seed cố định 20240607 (run_experiments_fixed.py):")
    inst_main = build_instance(n=N, m=M, p=P, kappa=KAPPA, seed=20240607)
    print(f"  {'Hình học':>14}  {'Seed 20240607':>14}  {'TB 8 seeds':>12}")
    print("  " + "-" * 44)
    for g in GEOMS:
        geom = make_geometry(g, inst_main)
        r_main = b_ihpm(inst_main, geom, theta=THETA, tol=TOL, maxit=MAXIT)
        print(f"  {LABEL[g]:>14}  {r_main['iters']:>14d}  {stats[g]['mean_iters']:>12.1f}")

    # -----------------------------------------------------------------------
    # Lưu JSON để dùng trong LaTeX
    # -----------------------------------------------------------------------
    output = dict(
        seeds       = SEEDS,
        params      = dict(n=N, m=M, p=P, kappa=KAPPA, theta=THETA, tol=TOL),
        raw_data    = raw_data,
        stats       = stats,
        mahal_vs_euclid_reduction_pct = dict(
            mean = float(reductions.mean()),
            min  = float(reductions.min()),
            max  = float(reductions.max()),
            per_seed = reductions.tolist(),
        ),
    )
    with open('averaged_results.json', 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print()
    print("  Đã lưu: averaged_results.json")
    print("=" * 72)

    return output


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
if __name__ == '__main__':
    output = run_averaged()
    
