"""Energy-dose maps of dose-averaged boron-implant hole mobility and its
local sensitivities, plus the sheet-resistance versions. Writes
boron_mobility_map.png, boron_mobility_sensitivity.png, boron_rs_map.png and
boron_rs_sensitivity.png to the current directory."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Patch
from semiconductor_lib import implant_mobility as im

e, d = np.linspace(1, 3, 81), np.linspace(12, 15, 121)
E, D = 10**e, 10**d
maps = {k: im.mobility_map(E, D, k) for k in im.MOBILITY_MODELS}
M = maps["masetti"]
peak = np.array([im.implant_profile(x, 1.0)[1].max() for x in E])   # per unit dose
dD, dE = -np.gradient(M, d, axis=0), np.gradient(M, e, axis=1)
expo = im.dose_exponent(M, D)


def ridge_band(kind):
    """Lowest/highest steepest dose over the three mobility fits, smoothed."""
    r = []
    for k, m in maps.items():
        if kind == "pct":
            y = np.log10(im.steepest_dose(E, k))
        else:
            y = d[(-np.gradient(m, d, axis=0)).argmax(0)]
        r.append(np.polyval(np.polyfit(e, y, 3), e))
    return 10**np.min(r, 0), 10**np.max(r, 0)


INK, MUT = "#0b0b0b", "#52514e"
CM = LinearSegmentedColormap.from_list("b", ["#eaf2fd", "#86b6ef", "#2a78d6", "#0d366b"])
plt.rcParams.update({"font.size": 13, "text.color": INK, "axes.labelcolor": MUT,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.edgecolor": "#c3c2b7"})


def panel(ax, Z, title, unit, levels, fmt="%g", band=None, lab_E=250, norm=None):
    q = ax.pcolormesh(E, D, Z, cmap=CM, shading="gouraud", rasterized=True, norm=norm)
    c = ax.contour(E, D, Z, levels=levels, colors=INK, linewidths=.8, alpha=.65)
    # one label per contour branch, at a common energy (falls back leftward)
    pos = []
    for lv in levels:
        for x0 in (lab_E, 60, 14):
            z = Z[:, np.argmin(abs(E - x0))] - lv
            i = np.nonzero(z[:-1] * z[1:] < 0)[0]
            i = [k for k in i if 12.06 < d[k] < 14.94]
            if len(i):
                pos += [(x0, 10**np.interp(0, sorted((z[k], z[k+1])),
                         [d[k], d[k+1]] if z[k] < z[k+1] else [d[k+1], d[k]])) for k in i]
                break
    t = ax.clabel(c, fmt=fmt, fontsize=11, colors=INK, manual=pos, inline=False)
    for k in t:
        k.set_bbox(dict(fc="white", ec="none", alpha=.85, pad=1))
    hand = []
    if band is not None:
        ax.fill_between(E, *band, fc="#eb6834", alpha=.45, lw=0)
        for b in band:
            ax.plot(E, b, color="#eb6834", lw=1.5)
        hand.append(Patch(fc="#eb6834", alpha=.6, label="Steepest dose (spread of 3 mobility fits)"))
    lim = 1e20 / peak
    if (lim < 1e15).any():
        with plt.rc_context({"hatch.color": "#898781", "hatch.linewidth": .8}):
            ax.fill_between(E, np.minimum(lim, 1e15), 1e15, fc="none", hatch="///",
                            ec="#898781", lw=0)
        hand.append(Patch(fc="white", ec="#898781", hatch="///",
                          label="Peak > 1e20 /cm³: not fully active"))
    ax.legend(handles=hand, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, fontsize=10, frameon=False)
    ax.set(xscale="log", yscale="log", xlim=(10, 1000), ylim=(1e12, 1e15),
           xlabel="Boron energy (keV)", ylabel="Dose (/cm²)")
    ax.set_xticks([10, 20, 50, 100, 200, 500, 1000], ["10", "20", "50", "100", "200", "500", "1000"])
    ax.minorticks_off()
    ax.set_title(title, loc="left", fontsize=14.5, fontweight="bold", pad=10)
    b = plt.colorbar(q, ax=ax, pad=.02); b.set_label(unit); b.outline.set_visible(False)


NOTE = ("Model: skewed (Pearson IV) as-implanted profile, Masetti mobility, "
        "100% activation,\nno diffusion, no channeling")
if __name__ == "__main__":
    f, a = plt.subplots(figsize=(8, 7), layout="constrained")
    panel(a, M, "Average hole mobility", "cm²/V·s", [50, 75, 100, 150, 200, 250, 300, 350])
    f.supxlabel(NOTE, fontsize=9.5, color=MUT); f.savefig("boron_mobility_map.png", dpi=160)

    f, a = plt.subplots(3, 1, figsize=(8, 19), layout="constrained")
    panel(a[0], dD, "Mobility slope with dose (loss)", "cm²/V·s per decade of dose, local slope",
          [25, 50, 75, 100, 125, 150], band=ridge_band("abs"))
    panel(a[1], dE, "Mobility slope with energy (gain)", "cm²/V·s per decade of energy, local slope",
          [10, 20, 30, 40, 60, 80, 100, 120], lab_E=80)
    panel(a[2], expo, "Percent mobility lost per 1% more dose", "Mobility drop (%), for a 1% increase",
          [.10, .15, .20, .25, .30], fmt="%.2f%%", band=ridge_band("pct"))
    f.supxlabel(NOTE, fontsize=9.5, color=MUT); f.savefig("boron_mobility_sensitivity.png", dpi=130)
    lo, hi = ridge_band("pct"); la, ha = ridge_band("abs")
    for x in (10, 30, 100, 200, 500, 1000):
        j = np.argmin(abs(E - x)); print(x, "pct %.1e-%.1e  abs %.1e-%.1e" % (lo[j], hi[j], la[j], ha[j]))

    S = im.rs_sensitivities(E, D)
    Rs = 1 / (im.Q_E * D[:, None] * M)
    f, a = plt.subplots(figsize=(8, 7), layout="constrained")
    panel(a, Rs, "Sheet resistance", "ohm/sq (log scale)",
          [200, 500, 1000, 2000, 5000, 10000], norm=LogNorm())
    f.supxlabel(NOTE, fontsize=9.5, color=MUT); f.savefig("boron_rs_map.png", dpi=160)

    f, a = plt.subplots(3, 1, figsize=(8, 19), layout="constrained")
    panel(a[0], S["dose"], "Percent Rs drop per 1% more dose", "Rs drop (%), for a 1% increase",
          [.70, .75, .80, .85, .90], fmt="%.2f%%")
    panel(a[1], S["energy"], "Percent Rs drop per 1% more energy", "Rs drop (%), for a 1% increase",
          [.05, .10, .15, .20, .25], fmt="%.2f%%", lab_E=60)
    panel(a[2], S["width"], "Percent Rs drop per 1% wider profile (fixed dose)", "Rs drop (%), for a 1% increase",
          [.10, .15, .20, .25, .30], fmt="%.2f%%", band=(lo, hi))
    f.supxlabel(NOTE + "\n0.70% means Rs falls by seven tenths of one percent, e.g. 2750 to 2731 ohm/sq", fontsize=9.5, color=MUT); f.savefig("boron_rs_sensitivity.png", dpi=130)
