"""Figures for Semiconductor Notes: (1) laser-anneal stitch versus peak
temperature and passes per point; (2) Fresnel reflectance of silicon and
thin-film sensitivity at normal incidence versus Brewster incidence.
All curves are model calculations, not measurements.
Run: python stitch_recipe_brewster_figures.py OUTDIR"""
import sys, os
import numpy as np
from semiconductor_lib.plotting import apply_style, COLORS, full_minify_pipeline
apply_style()
import matplotlib
matplotlib.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                            "legend.fontsize": 7, "axes.spines.top": False})
import matplotlib.pyplot as plt
from semiconductor_lib import laser_stitching as lsm, stitch_recipe as ls, fresnel as o

OUT = sys.argv[1] if len(sys.argv) > 1 else "figs"
os.makedirs(OUT, exist_ok=True)
B, R, G, GR, PU, OR = (COLORS[k] for k in ["blue", "red", "green", "gray", "purple", "orange"])


def save(fig, name):
    raw = os.path.join(OUT, name + "_raw.svg")
    fig.savefig(raw, bbox_inches="tight")
    full_minify_pipeline(raw, os.path.join(OUT, name + ".svg"))
    os.remove(raw)
    if os.environ.get("PNG"):
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---- Figure 1: stitch vs peak temperature and passes per point
dT = np.arange(-50, 101, 10)
pp, rms, sens = [], [], []
for d in dT:
    x1 = ls.x1_for_peak_shift(d)
    a, b = ls.stitch_pp_rms(x1=x1, dx=0.01)
    pp.append(a); rms.append(b)
    sens.append(-100 * lsm.rs_temperature_sensitivity(T_peak=1300 + d, x1=x1))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.7))
ax1.plot(dT, pp, "o-", color=B, ms=3, label="stitch peak-to-peak")
ax1.plot(dT, rms, "s-", color=PU, ms=3, label="stitch RMS")
ax1.set_xlabel("Peak-temperature shift from 1300 °C (K)")
ax1.set_ylabel("Rs stitch (% of mean)")
axr = ax1.twinx()
axr.plot(dT, sens, "--", color=OR)
axr.set_ylabel("|d ln Rs / dT| (%/K)", color=OR)
axr.tick_params(axis="y", colors=OR)
axr.spines["top"].set_visible(False)
ax1.legend(loc="upper right", frameon=False)
ax1.set_title("(a) Cooler: larger stitch; hotter: monitor saturates")
npass = [2, 3, 4]
for g, c, m in [(0.15, B, "o"), (0.30, R, "s")]:
    v = [ls.stitch_pp_rms(pitch=7.6 / n, n_periods=40 * n, gamma=g, dx=0.01)[0] for n in npass]
    ax2.plot(npass, v, m + "-", color=c, ms=4, label=f"γ = {g:.2f}")
ax2.set_xticks(npass)
ax2.set_xticklabels(["2\n(step W/2)", "3\n(step W/3)", "4\n(step W/4)"])
ax2.set_xlabel("Passes per point")
ax2.set_ylabel("Rs stitch peak-to-peak (%)")
ax2.set_ylim(0, None)
ax2.legend(frameon=False)
ax2.set_title("(b) More overlap: smaller, shorter-period stitch")
fig.tight_layout()
save(fig, "stitch_temperature_overlap")

# ---- Figure 2: Fresnel reflectance and thin-film sensitivity
th = np.radians(np.linspace(0, 89.9, 900))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
Rs, Rp = o.fresnel_reflectance(3.42 + 1e-4j, th)
ax1.plot(np.degrees(th), Rs, color=B, label="Si, 10.6 µm, s")
ax1.plot(np.degrees(th), Rp, color=R, label="Si, 10.6 µm, p")
Rs2, Rp2 = o.fresnel_reflectance(3.5 + 1.0j, th)
ax1.plot(np.degrees(th), Rp2, "--", color=GR, label="strong absorber (n=3.5, k=1), p")
tb = o.brewster_angle_deg(3.42)
ax1.axvline(tb, color=GR, lw=0.6, ls=":")
ax1.text(tb - 1, 0.92, f"θB = {tb:.1f}°", ha="right", fontsize=7)
ax1.set_xlabel("Angle of incidence (deg from normal)")
ax1.set_ylabel("Reflectance")
ax1.set_xlim(0, 90); ax1.set_ylim(0, 1)
ax1.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.9))
ax1.set_title("(a) p-polarized reflection vanishes at Brewster")
d = np.linspace(0, 0.5, 501)
cases = [(10.6, 3.42 + 1e-4j, B, "10.6 µm"), (0.85, 3.65 + 0.0046j, R, "0.85 µm")]
for lam, ns, c, lab in cases:
    A0 = 1 - o.film_reflectance(2.0, d, ns, lam, 0.0, "s")
    Ab = 1 - o.film_reflectance(2.0, d, ns, lam, np.radians(o.brewster_angle_deg(ns)), "p")
    ax2.plot(d * 1000, A0, "--", color=c, label=f"{lab}, normal")
    ax2.plot(d * 1000, Ab, "-", color=c, label=f"{lab}, Brewster, p")
ax2.set_xlabel("Film thickness, n = 2.0 lossless (nm)")
ax2.set_ylabel("Fraction coupled into Si (1 − R)")
ax2.set_ylim(0.6, 1.02)
ax2.legend(frameon=False, loc="lower left", ncol=2)
ax2.set_title("(b) Film-stack sensitivity")
fig.tight_layout()
save(fig, "si_fresnel_brewster_films")
