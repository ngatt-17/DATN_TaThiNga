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
  - File boxplot_iterations.pdf: biểu đồ hộp + histogram số vòng lặp theo hình học

Cách dùng:
    python averaged_experiments.py
(Cần nsfp_experiments.py nằm cùng thư mục)
"""

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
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

    # -----------------------------------------------------------------------
    # Vẽ biểu đồ hộp + histogram
    # -----------------------------------------------------------------------
    plot_boxplot_histogram(raw_data)

    return output


# -----------------------------------------------------------------------
# Hàm vẽ biểu đồ hộp + histogram số vòng lặp
# -----------------------------------------------------------------------
def plot_boxplot_histogram(raw_data):
    """
    Vẽ 2 hàng biểu đồ:
      - Hàng trên: boxplot số vòng lặp của 3 hình học trên 8 seeds
      - Hàng dưới: histogram (bar chart per seed) để thấy biến động từng seed

    Lưu ra file: boxplot_iterations.pdf
    """
    COLORS  = {'euclid': '#2a78d6', 'mahal': '#1baf7a', 'kl': '#eda100'}
    LABELS  = {'euclid': 'Euclid', 'mahal': 'Mahalanobis', 'kl': 'KL (entropic)'}
    GEOMS   = ['euclid', 'mahal', 'kl']
    n_seeds = len(raw_data['euclid'])
    seeds   = SEEDS

    iters = {g: np.array([d['iters'] for d in raw_data[g]], dtype=float)
             for g in GEOMS}

    fig = plt.figure(figsize=(11, 8))
    gs  = gridspec.GridSpec(2, 2, figure=fig,
                            left=0.09, right=0.97,
                            top=0.91, bottom=0.10,
                            hspace=0.48, wspace=0.32)

    # ── Hàng trên trái: boxplot cạnh nhau ─────────────────────────────────
    ax_box = fig.add_subplot(gs[0, 0])
    bp = ax_box.boxplot(
        [iters[g] for g in GEOMS],
        patch_artist=True,
        widths=0.45,
        medianprops=dict(color='white', linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker='o', markersize=5, linestyle='none'),
    )
    for patch, g in zip(bp['boxes'], GEOMS):
        patch.set_facecolor(COLORS[g])
        patch.set_alpha(0.85)
    for flier, g in zip(bp['fliers'], GEOMS):
        flier.set_markerfacecolor(COLORS[g])
        flier.set_markeredgecolor(COLORS[g])

    ax_box.set_xticks([1, 2, 3])
    ax_box.set_xticklabels([LABELS[g] for g in GEOMS], fontsize=9)
    ax_box.set_ylabel('Số vòng lặp', fontsize=9)
    ax_box.set_title('Boxplot số vòng lặp\n(8 seeds)', fontsize=10, fontweight='bold')
    #ax_box.yaxis.grid(True, linestyle='--', linewidth=0.6, alpha=0.6)
    ax_box.set_axisbelow(True)

    # Thêm nhãn min/max/mean nhỏ bên cạnh mỗi hộp
    for idx, g in enumerate(GEOMS, start=1):
        ax_box.text(idx + 0.28, iters[g].mean(),
                    f'μ={iters[g].mean():.0f}',
                    va='center', fontsize=7, color=COLORS[g])

    # ── Hàng trên phải: strip plot (mỗi điểm = 1 seed) ───────────────────
    ax_strip = fig.add_subplot(gs[0, 1])
    for idx, g in enumerate(GEOMS):
        x = np.full(n_seeds, idx + 1) + np.random.default_rng(0).uniform(-0.12, 0.12, n_seeds)
        ax_strip.scatter(x, iters[g], color=COLORS[g], s=38, zorder=3,
                         alpha=0.85, label=LABELS[g])
        ax_strip.hlines(iters[g].mean(), idx + 0.65, idx + 1.35,
                        colors=COLORS[g], linewidth=2.0, zorder=4)

    ax_strip.set_xticks([1, 2, 3])
    ax_strip.set_xticklabels([LABELS[g] for g in GEOMS], fontsize=9)
    ax_strip.set_ylabel('Số vòng lặp', fontsize=9)
    ax_strip.set_title('Phân tán theo seed\n', fontsize=10, fontweight='bold')
    #ax_strip.yaxis.grid(True, linestyle='--', linewidth=0.6, alpha=0.6)
    ax_strip.set_axisbelow(True)

    # ── Hàng dưới: grouped bar chart (số vòng lặp theo từng seed) ─────────
    ax_bar = fig.add_subplot(gs[1, :])
    x     = np.arange(n_seeds)
    width = 0.26
    offsets = [-width, 0, width]
    for g, off in zip(GEOMS, offsets):
        bars = ax_bar.bar(x + off, iters[g], width, label=LABELS[g],
                          color=COLORS[g], alpha=0.85, zorder=3)
        # nhãn số vòng lặp trên đầu thanh (chỉ hiển thị nếu đủ chỗ)
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + ax_bar.get_ylim()[1] * 0.005,
                        f'{int(h)}', ha='center', va='bottom', fontsize=6.5, color='#444')

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f'seed={s}' for s in seeds], rotation=30, ha='right', fontsize=8)
    ax_bar.set_ylabel('Số vòng lặp', fontsize=9)
    ax_bar.set_title('Số vòng lặp theo từng seed và hàm sinh', fontsize=10, fontweight='bold')
    #ax_bar.yaxis.grid(True, linestyle='--', linewidth=0.6, alpha=0.6)
    ax_bar.set_axisbelow(True)
    ax_bar.legend(fontsize=9, loc='upper right', framealpha=0.8)

    # Tiêu đề tổng
    #fig.suptitle(
     #   f'B-iHPM: phân phối số vòng lặp trên {n_seeds} seeds  '
     #   f'(n={N}, m={M}, p={P}, κ={KAPPA}, θ={THETA}, tol={TOL:.0e})',
     #   fontsize=11, fontweight='bold', y=0.98,
    #)

    out_path = 'boxplot_iterationsv2.pdf'
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Đã lưu: {out_path}")
    print("=" * 72)


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
if __name__ == '__main__':
    output = run_averaged()
    
