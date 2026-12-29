"""Rs(dose) split into its dose-only and mobility factors at one energy, with
log-slopes. Writes boron_rs_decomposition.png to the current directory.
    Rs = (1/(q D)) / mu   ->   slope(Rs) = -1 - slope(mu)"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from semiconductor_lib import implant_mobility as im

E0, MARK = 100.0, 3e13
D = np.logspace(11.95, 15.05, 156)
mu = im.mobility_map([E0], D)[:, 0]
only = 1 / (im.Q_E * D)            # = Rs * mu
Rs = only / mu
sl = lambda y: np.gradient(np.log(y), np.log(D))
rows = [("1. Dose only: Rs × mobility = 1/(q × dose)", only, "ohm/sq × cm²/V·s", (4e3, 1e7), "#1baf7a"),
        ("2. Mobility", mu, "cm²/V·s", (40, 600), "#eb6834"),
        ("3. Rs: the two combined", Rs, "ohm/sq", (70, 2.5e4), "#2a78d6")]
INK, MUT = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 14, "text.color": INK, "axes.labelcolor": MUT, "xtick.color": MUT,
                     "ytick.color": MUT, "axes.edgecolor": "#c3c2b7", "axes.spines.top": False,
                     "axes.spines.right": False})
f, a = plt.subplots(3, 2, figsize=(10.5, 12.5), sharex=True, layout="constrained")
for i, (t, y, u, lim, c) in enumerate(rows):
    s = sl(y)
    for ax, z in ((a[i, 0], y), (a[i, 1], s)):
        ax.axvline(MARK, color="#898781", lw=1, ls=":")
        ax.plot(D, z, color=c, lw=2.6)
        v = np.interp(np.log(MARK), np.log(D), z)
        ax.plot(MARK, v, "o", ms=9, color=c, mec="white", mew=2)
        txt = f"{v:+.2f}%".replace("-", "\u2212") if ax is a[i, 1] else (f"{v:,.0f}" if v < 1e5 else "")
        ax.annotate(txt, (MARK, v), xytext=(9, 9), textcoords="offset points", fontsize=14)
        ax.set_xscale("log"); ax.set_xlim(1e12, 1e15); ax.grid(color="#e1e0d9", lw=.8); ax.set_axisbelow(True)
        ax.minorticks_off()
    a[i, 0].set(yscale="log", ylim=lim, ylabel=u); a[i, 0].minorticks_off()
    a[i, 0].set_title(t, loc="left", fontweight="bold", fontsize=14)
    a[i, 1].set(ylim=(-1.1, .05), ylabel="% change")
    a[i, 1].set_yticks([0, -.25, -.5, -.75, -1])
    a[i, 1].set_title("Change per 1% more dose", loc="left", fontweight="bold", fontsize=14)
a[1, 0].set_yticks([50, 100, 200, 400], ["50", "100", "200", "400"])
for ax in a[2]:
    ax.set_xlabel("Dose (/cm²)")
f.supxlabel("100 keV boron, dots at 3e13. Same model as the maps: full activation, no diffusion, no channeling.",
            fontsize=11.5, color=MUT)
if __name__ == "__main__":
    f.savefig("boron_rs_decomposition.png", dpi=130)
    for d in (1e12, 1e13, 3e13, 1e14, 1e15):
        k = lambda z: np.interp(np.log(d), np.log(D), z)
        print("%.0e" % d, "only %.3g mu %.0f Rs %.0f | slopes %.3f %.3f %.3f" % (k(only), k(mu), k(Rs), k(sl(only)), k(sl(mu)), k(sl(Rs))))
