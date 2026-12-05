"""Figures for the threshold-voltage extraction / Y-function topic page.

Analytic illustrative model from semiconductor_lib.vt_extraction (not measured
data): W = 1 um, C_ox = 1.57 uF/cm^2, mu_0 = 300 cm^2/Vs, V_T = 0.40 V,
n = 1.3, V_DS = 50 mV (25 mV for the theta-beta array), R_s = R_d.
Usage: python vt_extraction_figures.py OUTDIR
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from semiconductor_lib.plotting import apply_style, COLORS, full_minify_pipeline
from semiconductor_lib.vt_extraction import (
    id_linear, gm_numeric, vt_max_gm, vt_constant_current, y_function,
    y_function_extract, separate_theta,
)

VT, MU, COX, W = 0.40, 300.0, 1.57e-6, 1e-4
VG = np.linspace(0.0, 1.2, 241)


def beta_of(L_nm):
    return MU * COX * W / (L_nm * 1e-7)


def cases(L_nm=100):
    b = beta_of(L_nm)
    return [
        ("no degradation", dict(theta0=0.0), COLORS["gray"]),
        (r"$\theta_0$ = 0.3 V$^{-1}$", dict(theta0=0.3), COLORS["blue"]),
        (r"$\theta_0$ = 0.3 V$^{-1}$ + $R_{sd}$ = 250 $\Omega$",
         dict(theta0=0.3, R_s=125.0, R_d=125.0), COLORS["red"]),
    ], b


def fig_gm(out):
    cs, b = cases()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for lab, kw, c in cs:
        I = id_linear(VG, 0.05, VT, b, **kw)
        gm = gm_numeric(VG, I)
        a1.plot(VG, I * 1e6, color=c, label=lab)
        a2.plot(VG, gm * 1e6, color=c, label=lab)
        if kw.get("theta0", 0) > 0:
            vt, gmax, vpk = vt_max_gm(VG, I, 0.05, subtract_half_vds=False)
            xs = np.array([vt, 1.2])
            a1.plot(xs, gmax * (xs - vt) * 1e6, "--", color=c, lw=1)
            a2.plot([vpk], [gmax * 1e6], "o", color=c, ms=4)
            a1.annotate(f"{vt:.3f} V", (vt, 0), xytext=(vt - 0.28, 25 if c == COLORS["blue"] else 8),
                        color=c, fontsize=8, arrowprops=dict(arrowstyle="-", color=c, lw=0.6))
    for a in (a1, a2):
        a.axvline(VT, color="k", lw=0.6, ls=":")
        a.set_xlabel(r"$V_{GS}$ (V)")
    a1.set_ylabel(r"$I_D$ ($\mu$A)")
    a2.set_ylabel(r"$g_m$ ($\mu$S)")
    a1.set_ylim(0, None); a2.set_ylim(0, None)
    a1.set_title(r"(a) $I_D$–$V_{GS}$ and max-$g_m$ tangents", fontsize=9)
    a2.set_title(r"(b) $g_m$: plateau without degradation, peak with it", fontsize=9)
    a2.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_y(out):
    cs, b = cases()
    fig, (a1, a3) = plt.subplots(1, 2, figsize=(9.0, 3.5))
    fig2, a2 = plt.subplots(1, 1, figsize=(5.0, 3.5))
    for lab, kw, c in cs:
        I = id_linear(VG, 0.05, VT, b, **kw)
        Y = y_function(VG, I)
        m = VG > 0.2
        a1.plot(VG[m], Y[m] * 1e3, color=c, label=lab)
    a1.axvline(VT, color="k", lw=0.6, ls=":")
    a1.set_xlabel(r"$V_{GS}$ (V)")
    a1.set_ylabel(r"$Y$ (mA$^{1/2}$V$^{1/2}$)")
    a1.set_title(r"(a) $Y = I_D\,/\,g_m^{1/2}$: one line for all three", fontsize=9)
    a1.legend(fontsize=6.5, loc="upper left")

    Ls = np.array([1000, 500, 300, 200, 150, 100, 80, 60, 50, 40])
    elr, ccv, yv, th, be = [], [], [], [], []
    for L in Ls:
        bb = beta_of(L)
        I = id_linear(VG, 0.05, VT, bb, 0.3, 125.0, 125.0)
        elr.append(vt_max_gm(VG, I, 0.05, False)[0])
        ccv.append(vt_constant_current(VG, I, 1e-7 / (L * 1e-3)))
        yv.append(y_function_extract(VG, I, 0.05, (0.7, 1.2))["V_T"])
        I2 = id_linear(VG, 0.025, VT, bb, 0.3, 125.0, 125.0)
        r = y_function_extract(VG, I2, 0.025, (0.7, 1.2))
        th.append(r["theta"]); be.append(r["beta"])
    Lum = Ls * 1e-3
    a2.semilogx(Lum, np.array(elr), "o-", color=COLORS["blue"], ms=3, label="max-$g_m$ extrapolation")
    a2.semilogx(Lum, np.array(yv), "s-", color=COLORS["green"], ms=3, label="Y-function")
    a2.semilogx(Lum, np.array(ccv), "^-", color=COLORS["purple"], ms=3, label=r"constant current (100 nA$\cdot W/L$)")
    a2.axhline(VT, color="k", lw=0.6, ls=":", label="model $V_T$ (same at every L)")
    a2.set_xlabel(r"gate length $L$ ($\mu$m)")
    a2.set_ylabel(r"extracted $V_T$ (V)")
    a2.set_title(r"Apparent $V_T$ roll-off from $R_{sd}$ alone", fontsize=9)
    a2.legend(fontsize=6.5, loc="center right")
    a2.set_ylim(0.32, 0.41)

    th0, rsd, res = separate_theta(be, th)
    be = np.array(be); th = np.array(th)
    a3.plot(be * 1e3, th, "o", color=COLORS["red"], ms=4, label="Y-function $\\theta_{eff}$")
    xx = np.linspace(0, be.max() * 1.05, 10)
    a3.plot(xx * 1e3, th0 + rsd * xx, "--", color="k", lw=1,
            label=f"fit: $R_{{sd}}$ = {rsd:.0f} Ω, $\\theta_0$ = {th0:.2f} V$^{{-1}}$")
    a3.set_xlabel(r"$\beta$ from Y-function (mA/V$^2$)")
    a3.set_ylabel(r"$\theta_{eff}$ (V$^{-1}$)")
    a3.set_title(r"(b) $\theta_{eff}=\theta_0+\beta R_{sd}$ (true: 250 Ω, 0.30)", fontsize=9)
    a3.legend(fontsize=6.5, loc="upper left")
    a3.set_xlim(0, None); a3.set_ylim(0, None)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    fig2.tight_layout()
    fig2.savefig(out.replace("vt_yfunction", "vt_rolloff"))
    plt.close(fig2)
    return dict(L=Ls, elr=elr, cc=ccv, y=yv, theta=th, beta=be, th0=th0, rsd=rsd, res=res)


_LONG_FONT = ("font-family=\"'Inter', 'DejaVu Sans', 'Bitstream Vera Sans', "
              "'Computer Modern Sans Serif', 'Lucida Grande', 'Verdana', 'Geneva', "
              "'Lucid', 'Arial', 'Helvetica', 'Avant Garde', sans-serif\"")


def shrink(path):
    """Shorten the font fallback list and drop empty tspans (size only)."""
    import re
    s = open(path).read().replace(_LONG_FONT, "font-family=\"'Inter',sans-serif\"")
    s = re.sub(r'<tspan x="[-0-9.]+" y="[-0-9.]+" font-family="\'Inter\'"( font-size="[0-9.]+px")?></tspan>', "", s)
    open(path, "w").write(s)


if __name__ == "__main__":
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    apply_style()
    for name, fn in (("vt_gm_peak", fig_gm), ("vt_yfunction", fig_y)):
        raw = os.path.join(outdir, name + "_raw.svg")
        r = fn(raw)
        full_minify_pipeline(raw, os.path.join(outdir, name + ".svg"))
        shrink(os.path.join(outdir, name + ".svg"))
        if name == "vt_yfunction":
            raw2 = os.path.join(outdir, "vt_rolloff_raw.svg")
            full_minify_pipeline(raw2, os.path.join(outdir, "vt_rolloff.svg"))
            shrink(os.path.join(outdir, "vt_rolloff.svg"))
        if r:
            for k, v in r.items():
                print(k, np.round(v, 4))
