"""Free-carrier fraction against poly grain size (Seto trapping, N_t = 1e12).
Usage: python3 poly_trapping_figure.py out.svg"""
import sys
import numpy as np

from semiconductor_lib.plotting import apply_style, COLORS, full_minify_pipeline
from semiconductor_lib.polysilicon import critical_doping

if __name__ == "__main__":
    apply_style()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = sys.argv[1] if len(sys.argv) > 1 else "poly_trapping.svg"
    Nt = 1e12
    L = np.logspace(0, 3, 400)                     # nm
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for N, c, lab, xt in ((2e18, "blue", "2$\\times$10$^{18}$ cm$^{-3}$", 6.0),
                          (5e17, "red", "5$\\times$10$^{17}$ cm$^{-3}$", 46)):
        f = np.maximum(1 - Nt / (N * L * 1e-7), 0)
        ax.semilogx(L, f, color=COLORS[c], lw=2.2)
        Lc = Nt / N * 1e7
        assert abs(critical_doping(Nt, Lc * 1e-7) / N - 1) < 1e-9
        ax.plot([Lc, 10 * Lc], [0, 0.9], "o", color=COLORS[c], ms=5)
        ax.text(xt, 0.62 if c == "blue" else 0.38, lab, color=COLORS[c],
                ha="right" if c == "blue" else "left", fontsize=10)
    ax.axhline(0.9, color="#999", ls=":", lw=1)
    ax.text(1.1, 0.92, "90% of carriers free", fontsize=9, color="#555")
    ax.set(xlabel="Grain size (nm)", ylabel="Free-carrier fraction", ylim=(-0.03, 1.05),
           xlim=(1, 1000), title="Carrier trapping at grain boundaries (Seto model)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("/tmp/_p.svg")
    fig.savefig(out.replace(".svg", ".png"), dpi=100)
    print(full_minify_pipeline("/tmp/_p.svg", out))
