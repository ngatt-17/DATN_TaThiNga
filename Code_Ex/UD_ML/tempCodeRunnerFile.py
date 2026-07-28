# ── Vẽ đồ thị ──
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.5))

    styles = [
        ('euclid', '-',  '#1f77b4', 'Euclidean'),
        ('mahal',  '--', '#d62728', 'Mahalanobis'),
    ]

    for g, ls, col, lbl in styles:
        iters = np.arange(1, len(ml_out[g]['hist']) + 1)
        ax[0].semilogy(iters, ml_out[g]['hist'] + 1e-16, ls, color=col, lw=1.8, label=lbl)
        ax[1].plot(iters, 100 * ml_out[g]['accs'],       ls, color=col, lw=1.8, label=lbl)

    ax[0].set_title(r'Iris: merit $\Phi(z^k)$')
    ax[0].set_xlabel('vòng lặp k')
    ax[0].set_ylabel(r'$\Phi$')
    ax[0].grid(True, which='both', ls=':', alpha=.4)
    ax[0].legend(fontsize=8)

    ax[1].set_title('Iris: độ chính xác training')
    ax[1].set_xlabel('vòng lặp k')
    ax[1].set_ylabel('accuracy (%)')
    ax[1].grid(True, ls=':', alpha=.4)
    ax[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig('ml_iris.pdf', bbox_inches='tight')
    print("\nĐã lưu: ml_iris.pdf")