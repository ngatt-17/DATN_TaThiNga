"""
Ứng dụng: phục hồi tín hiệu thưa không âm (20 seed)
"""

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from signal_recovery import cs_instance, run_cs

MSE_REPORT = 1e-6   # ngưỡng MSE mặc định

# ── Cấu hình ─────────────────────────────────────────────────────────────────

DEFAULT_SEEDS = [
    2026, 11, 23, 42, 77, 101, 202, 303, 404, 505,
    606, 707, 808, 909, 1001, 1111, 1234, 2025, 31415, 9999,
]
M_VALUES = (10, 20, 30)
GEOMS    = ('euclid', 'kl')
LABEL    = {'euclid': 'Euclid', 'kl': 'KL (entropic)'}
COLOR    = {'euclid': '#1f77b4',   'kl': '#2ca02c'}


# ── Thu thập dữ liệu ─────────────────────────────────────────────────────────

def collect(seeds, mse_thresh):
    """Trả về raw[m][g] = list số vòng lặp theo từng seed."""
    raw   = {m: {g: [] for g in GEOMS} for m in M_VALUES}
    total = len(M_VALUES) * len(seeds) * len(GEOMS)
    done  = 0
    for m in M_VALUES:
        for seed in seeds:
            inst = cs_instance(m=m, seed=seed)
            for g in GEOMS:
                r = run_cs(g, inst)
                raw[m][g].append(r['it_mse4'])   # None nếu không hội tụ
                done += 1
                print(f"  [{done:>3}/{total}] m={m}  seed={seed:<6}  {g}: "
                      f"{r['it_mse4']}")
    return raw


# ── In bảng chi tiết ─────────────────────────────────────────────────────────

def print_table(raw, seeds, mse_thresh):
    exp = int(round(np.log10(mse_thresh)))
    W   = 16   # độ rộng mỗi cột geometry

    print(f"\n{'='*72}")
    print(f"  SỐ VÒNG LẶP ĐẠT MSE < 10^{exp}  —  {len(seeds)} SEEDS")
    print(f"{'='*72}")

    for m in M_VALUES:
        print(f"\n  ── m = {m} ──")
        # Header
        print(f"  {'seed':>6}", end='')
        for g in GEOMS:
            print(f"  {LABEL[g]:>{W}}", end='')
        print()
        print(f"  {'─'*6}", end='')
        for _ in GEOMS:
            print(f"  {'─'*W}", end='')
        print()

        # Từng seed
        for i, seed in enumerate(seeds):
            print(f"  {seed:>6}", end='')
            for g in GEOMS:
                v = raw[m][g][i]
                print(f"  {str(v) if v is not None else 'FAIL':>{W}}", end='')
            print()

        # Thống kê
        print(f"  {'─'*6}", end='')
        for _ in GEOMS:
            print(f"  {'─'*W}", end='')
        print()

        stats_rows = [
            ('mean±std', lambda arr: f"{arr.mean():.1f} ± {arr.std(ddof=1):.1f}"),
            ('median',   lambda arr: f"{np.median(arr):.1f}"),
            ('Q1 / Q3',  lambda arr: f"{np.percentile(arr,25):.1f} / {np.percentile(arr,75):.1f}"),
            ('min',      lambda arr: f"{int(arr.min())}"),
            ('max',      lambda arr: f"{int(arr.max())}"),
            ('n_ok',     lambda arr: f"{len(arr)}/{len(seeds)}"),
        ]
        for label, fmt in stats_rows:
            print(f"  {label:>6}", end='')
            for g in GEOMS:
                vals = [v for v in raw[m][g] if v is not None]
                arr  = np.array(vals, dtype=float)
                print(f"  {fmt(arr):>{W}}", end='')
            print()

    print(f"\n{'='*72}\n")


# ── Vẽ ───────────────────────────────────────────────────────────────────────

def plot(raw, mse_thresh, seeds, show_jitter=True, out='boxplot_separate.pdf'):
    exp    = int(round(np.log10(mse_thresh)))
    n_seed = len(seeds)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    fig.patch.set_facecolor('#ffffff')

    for ax, g in zip(axes, GEOMS):
        data = [raw[m][g] for m in M_VALUES]
        col  = COLOR[g]

        bp = ax.boxplot(
            data,
            tick_labels=[f'm = {m}' for m in M_VALUES],
            patch_artist=True,
            widths=0.45,
            showfliers=True,
            medianprops=dict(color='black', lw=2.2),
            whiskerprops=dict(color=col, lw=1.6),
            capprops=dict(color=col, lw=1.6),
            flierprops=dict(
                marker='o', markersize=5,
                markerfacecolor=col, markeredgecolor='white',
                markeredgewidth=0.5, alpha=0.7, linestyle='none'
            ),
        )
        for patch in bp['boxes']:
            patch.set_facecolor(col)
            patch.set_alpha(0.45)

        # Jitter: mỗi chấm là một seed
        if show_jitter:
            rng = np.random.default_rng(42)
            for i, vals in enumerate(data, start=1):
                jitter = rng.uniform(-0.13, 0.13, len(vals))
                ax.scatter(
                    np.full(len(vals), i) + jitter, vals,
                    color=col, s=28, alpha=0.75, zorder=4,
                    edgecolors='white', linewidths=0.5,
                )

        ax.set_title(LABEL[g], fontsize=12, fontweight='bold', color='black', pad=8)
        ax.set_xlabel('Độ thưa m', fontsize=10)
        ax.set_ylabel('Số vòng lặp', fontsize=10)
        ax.tick_params(labelsize=9)
        #ax.grid(axis='y', ls=':', alpha=0.45, color='#aaaaaa')
        ax.set_facecolor('#ffffff')
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
            spine.set_color("#000000")

    plt.tight_layout()
    fig.savefig(out, bbox_inches='tight', dpi=150)
    print(f"Đã lưu: {out}")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--nseeds', type=int, default=20,
                        help='Số seed (tối đa 20). Mặc định: 20.')
    parser.add_argument('--no_jitter', action='store_true',
                        help='Bỏ các chấm jitter, chỉ hiện boxplot thuần.')
    parser.add_argument('--out', type=str, default='boxplot_separate.pdf',
                        help='Tên file PDF đầu ra.')
    args = parser.parse_args()

    thresh = MSE_REPORT
    seeds  = DEFAULT_SEEDS[:args.nseeds]

    print(f"Seeds: {seeds}")
    print(f"Ngưỡng MSE: {thresh:.0e}\n")

    # 1. Thu thập
    raw = collect(seeds, thresh)

    # 2. In bảng chi tiết (tất cả seeds + thống kê)
    print_table(raw, seeds, thresh)

    # 3. Vẽ boxplot
    plot(raw, thresh, seeds, show_jitter=not args.no_jitter, out=args.out)

    # 4. Lưu raw data
    json.dump(
        {str(m): {g: raw[m][g] for g in GEOMS} for m in M_VALUES},
        open('raw_iterations.json', 'w'), indent=2
    )
    print("Đã lưu: raw_iterations.json")