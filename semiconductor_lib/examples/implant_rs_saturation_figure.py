"""Rs(dose) split into active-hole and mobility factors, carried to electrical
saturation with a hard active-boron cap (illustrative; the real limit depends
on anneal). Writes boron_rs_saturation.png to the current directory.
    Rs = 1/(q Q_active mu),  Q_active = integral(min(N, cap) dx)"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from semiconductor_lib import implant_mobility as im

E0, CAP, BAND = 100.0, 1e20, (5e19, 2e20)
D = np.logspace(11.95, 16.55, 461)
x, c1 = im.implant_profile(E0, 1.0, n=4000)


def factors(cap):
    n = np.minimum(D[:, None] * c1, cap)
    q = im._trapz(n, x, axis=1) * 1e-7
    mu = im._trapz(n * im.mobility_masetti(n), x, axis=1) / (q * 1e7)
    return 1 / (im.Q_E * q), mu, 1 / (im.Q_E * q * mu)


sl = lambda y: np.gradient(np.log(y), np.log(D))
main, free, lo, hi = factors(CAP), factors(np.inf), factors(BAND[0]), factors(BAND[1])
onset = CAP / c1.max()
INK, MUT = "#0b0b0b", "#52514e"
rows = [("1. Holes only: Rs × mobility", "ohm/sq × cm²/V·s", (3e2, 1e7), "#1baf7a"),
        ("2. Mobility", "cm²/V·s", (40, 600), "#eb6834"),
        ("3. Rs: the two combined", "ohm/sq", (5, 2.5e4), "#2a78d6")]
plt.rcParams.update({"font.size": 14, "text.color": INK, "axes.labelcolor": MUT, "xtick.color": MUT,
                     "ytick.color": MUT, "axes.edgecolor": "#c3c2b7", "axes.spines.top": False,
                     "axes.spines.right": False})
f, a = plt.subplots(3, 2, figsize=(10.5, 13), sharex=True, layout="constrained")
for i, (t, u, lim, c) in enumerate(rows):
    for ax, g in ((a[i, 0], lambda y: y), (a[i, 1], sl)):
        ax.axvspan(onset, 3e16, color="#f0efec", lw=0, zorder=0)
        ax.fill_between(D, g(lo[i]), g(hi[i]), color=c, alpha=.2, lw=0, label="Limit from 5e19 to 2e20")
        ax.plot(D, g(free[i]), color=MUT, lw=1.6, ls="--", label="No limit (every atom active)")
        ax.plot(D, g(main[i]), color=c, lw=2.8, label="Active limit 1e20 /cm³")
        ax.set_xscale("log"); ax.set_xlim(1e12, 3e16); ax.set_xticks([1e12, 1e13, 1e14, 1e15, 1e16])
        ax.grid(color="#e1e0d9", lw=.8); ax.set_axisbelow(True); ax.minorticks_off()
    a[i, 0].set(yscale="log", ylim=lim, ylabel=u); a[i, 0].minorticks_off()
    a[i, 0].set_title(t, loc="left", fontweight="bold", fontsize=14)
    a[i, 1].set(ylim=(-1.1, .1), ylabel="% change")
    a[i, 1].set_yticks([0, -.25, -.5, -.75, -1])
    a[i, 1].set_title("Change per 1% more dose", loc="left", fontweight="bold", fontsize=14)
a[1, 0].set_yticks([50, 100, 200, 400], ["50", "100", "200", "400"])
a[0, 0].text(onset * 1.15, 4.5e6, "peak over\nlimit", fontsize=12, color=MUT, va="center")
for ax in a[2]:
    ax.set_xlabel("Dose (/cm²)")
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
f.legend([Line2D([], [], color=INK, lw=2.8), Line2D([], [], color=MUT, lw=1.6, ls="--"), Patch(fc="#898781", alpha=.35)],
         ["Active limit 1e20 /cm³", "No limit", "Limit anywhere from 5e19 to 2e20"],
         loc="outside lower center", ncol=3, frameon=False, fontsize=12)
f.suptitle("100 keV boron, off-channel. Model: hard activation limit, no diffusion or damage",
           fontsize=12.5, color=MUT)
if __name__ == "__main__":
    f.savefig("boron_rs_saturation.png", dpi=130)
    print("onset %.2e  (band %.1e-%.1e)" % (onset, BAND[0] / c1.max(), BAND[1] / c1.max()))
    k = lambda z, d: np.interp(np.log(d), np.log(D), z)
    for d in (3e13, 1e15, 2e15, 3e15, 5e15, 1e16, 3e16):
        print("%.0e" % d, "mu %.0f Rs %.1f (free %.1f) active %.2f | %.2f %.2f %.2f" % (k(main[1], d), k(main[2], d), k(free[2], d),
              1 / (im.Q_E * k(main[0], d)) / d, *[k(sl(y), d) for y in main]))
