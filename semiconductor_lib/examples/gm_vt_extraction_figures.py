"""
Figures for Semiconductor Notes pages "MOSFET Transconductance (g_m)" and
"Threshold-Voltage Extraction".

  gm_regimes.svg        (a) linear-region g_m vs V_GS at V_DS = 50 mV: ideal
                        charge sheet, + mobility degradation, + series
                        resistance; (b) saturation g_m/I_D vs V_GS with the
                        weak-inversion limit 1/(m phi_t) and square-law 2/V_ov.
  vt_extraction.svg     (a) max-g_m linear extrapolation on a linear axis;
                        (b) constant-current criterion on a log axis.

Long-channel nFET model (charge sheet + theta + R_s), not measured data:
tox = 2 nm, N_A = 3e17 cm^-3, V_FB = -1.0 V, mu0 = 400 cm^2/Vs, W = 10 um,
L = 1 um, theta = 0.5 /V, R_s = 25 ohm per side (250 ohm*um).

Verified results: g_m,max = 0.230 mS at V_GS = 0.39 V with theta only, 0.211 mS
at 0.34 V with R_s added; g_m(1.5 V)/g_m,max = 0.55 and 0.39. Saturation
g_m/I_D = 35 /V (1/(m kT/q), m = 1.10) in weak inversion, 14.9 /V at V_T,
6.3 /V at V_ov = 0.2 V, 3.1 /V at 0.5 V. Square-law V_T = 0.232 V; max-g_m
V_T = 0.245 (ideal), 0.139 (theta), 0.130 / 0.124 / 0.116 V (R_s = 250 /
500 / 1000 ohm*um); constant-current V_T (0.1 uA * W/L) = 0.094 V in all cases.
"""
import sys
import numpy as np
from semiconductor_lib.plotting import apply_style, COLORS, full_minify_pipeline
apply_style()
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
from semiconductor_lib.vt_extraction import (id_linear_nonideal, gm_numeric,
                                             vt_max_gm, vt_constant_current)
from semiconductor_lib.mosfet import cox_from_tox, vt_uniform, bulk_charge_factor_m
from semiconductor_lib.constants import thermal_voltage

out = sys.argv[1] if len(sys.argv) > 1 else "."
NA, Cox, VFB, mu0, W, L = 3e17, cox_from_tox(2e-7), -1.0, 400.0, 10e-4, 1e-4
th, Rs = 0.5, 25.0
VG = np.linspace(-0.2, 1.5, 171)
VT = vt_uniform(NA, Cox, V_FB=VFB, n_phit=6.0)
m = bulk_charge_factor_m(NA, Cox)
pt = thermal_voltage()


def save(fig, name):
    raw = f"{out}/_raw_{name}"
    fig.savefig(raw, format="svg", bbox_inches="tight")
    b, a = full_minify_pipeline(raw, f"{out}/{name}")
    print(name, b, "->", a, "bytes")


# ---------------- Figure 1: g_m regimes ----------------
cases = [("ideal (constant μ, no R$_s$)", 0.0, 0.0, COLORS["gray"], "--"),
         ("+ mobility degradation (θ = 0.5 V⁻¹)", th, 0.0, COLORS["blue"], "-"),
         ("+ series resistance (250 Ω·µm per side)", th, Rs, COLORS["red"], "-")]
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
for lab, t, r, c, ls in cases:
    I = id_linear_nonideal(VG, 0.05, NA, Cox, mu0, W, L, V_FB=VFB, theta=t, R_s=r)
    g = gm_numeric(VG, I)
    ax[0].plot(VG, g * 1e3, ls, color=c, lw=1.4, label=lab)
    k = np.argmax(g)
    if t > 0:
        ax[0].plot(VG[k], g[k] * 1e3, "o", color=c, ms=4)
        print(f"{lab}: gm,max = {g[k]*1e3:.3f} mS at VGS = {VG[k]:.2f} V; "
              f"gm(1.5 V)/gm,max = {g[-1]/g[k]:.2f}")
ax[0].axvline(VT, color="k", lw=0.6, ls=":")
ax[0].text(VT + 0.02, 0.33, "V$_T$", fontsize=7)
ax[0].set(xlabel="V$_{GS}$ (V)", ylabel="g$_m$ (mS)", xlim=(-0.2, 1.5), ylim=(0, None),
          title="(a) Linear region, V$_{DS}$ = 50 mV")
ax[0].legend(fontsize=6.3, loc="lower right", frameon=False)

vgs = np.linspace(-0.35, 1.5, 186)
Is = id_linear_nonideal(vgs, 1.0, NA, Cox, mu0, W, L, V_FB=VFB, theta=th)
gmid = gm_numeric(vgs, Is) / Is
ax[1].plot(vgs[2:-2], gmid[2:-2], color=COLORS["purple"], lw=1.4, label="charge-sheet model, V$_{DS}$ = 1 V")
ax[1].axhline(1 / (m * pt), color=COLORS["gray"], ls="--", lw=0.9,
              label=f"weak-inversion limit 1/(m·kT/q) = {1/(m*pt):.0f} V⁻¹")
vov = np.linspace(0.08, 1.5 - VT, 50)
ax[1].plot(vov + VT, 2 / vov, ":", color=COLORS["green"], lw=1.2, label="square law 2/V$_{ov}$")
ax[1].axvline(VT, color="k", lw=0.6, ls=":")
ax[1].set(xlabel="V$_{GS}$ (V)", ylabel="g$_m$/I$_D$ (V⁻¹)", ylim=(0, 50), xlim=(-0.35, 1.5),
          title="(b) Saturation: g$_m$ per unit current")
ax[1].legend(fontsize=6.3, loc="upper right", frameon=False)
for vg_ in (VT - 0.1, VT, VT + 0.2, VT + 0.5):
    print(f"gm/ID at VGS-VT = {vg_-VT:+.1f} V: {np.interp(vg_, vgs, gmid):.1f} /V")
fig.tight_layout()
save(fig, "gm_regimes.svg")

# ---------------- Figure 2: V_T extraction ----------------
VGf = np.linspace(-0.2, 1.5, 341)
I = id_linear_nonideal(VGf, 0.05, NA, Cox, mu0, W, L, V_FB=VFB, theta=th, R_s=Rs)
g = gm_numeric(VGf, I)
vte, gpk, vpk = vt_max_gm(VGf, I, 0.05)
ipk = np.interp(vpk, VGf, I)
vcc = vt_constant_current(VGf, I, 1e-7 * W / L)
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
a = ax[0]
a.plot(VGf, I * 1e6, color=COLORS["blue"], lw=1.5, label="I$_D$")
xt = np.linspace(vte + 0.025, 1.0, 10)
a.plot(xt, (ipk + gpk * (xt - vpk)) * 1e6, "--", color=COLORS["red"], lw=1,
       label="tangent at max g$_m$")
a.plot(vpk, ipk * 1e6, "o", color=COLORS["red"], ms=4)
a.plot(vte + 0.025, 0, "s", color=COLORS["red"], ms=4, clip_on=False)
a.annotate(f"intercept − V$_{{DS}}$/2\n= {vte:.3f} V", (vte + 0.025, 2), (0.45, 60),
           fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6))
a.set(xlabel="V$_{GS}$ (V)", ylabel="I$_D$ (µA)", xlim=(-0.2, 1.5), ylim=(0, None),
      title="(a) Max-g$_m$ linear extrapolation")
b2 = a.twinx()
b2.plot(VGf, g * 1e3, color=COLORS["gray"], lw=1, ls=":", label="g$_m$")
b2.set_ylabel("g$_m$ (mS)", color=COLORS["gray"]); b2.set_ylim(0, None)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = b2.get_legend_handles_labels()
a.legend(h1 + h2, l1 + l2, fontsize=6.5, loc="upper left", frameon=False)
a = ax[1]
a.semilogy(VGf, I, color=COLORS["blue"], lw=1.5)
a.axhline(1e-7 * W / L, color=COLORS["green"], ls="--", lw=1,
          label="I$_{crit}$·W/L = 0.1 µA × 10 = 1 µA")
a.plot(vcc, 1e-7 * W / L, "o", color=COLORS["green"], ms=4)
a.axvline(vcc, color=COLORS["green"], lw=0.6, ls=":")
a.axvline(vte, color=COLORS["red"], lw=0.6, ls=":")
a.text(vcc - 0.03, 1e-11, f"V$_{{T,cc}}$ = {vcc:.3f} V", rotation=90, fontsize=7,
       ha="right", color=COLORS["green"])
a.text(vte + 0.03, 1e-11, f"V$_{{T,gm}}$ = {vte:.3f} V", rotation=90, fontsize=7,
       color=COLORS["red"])
a.set(xlabel="V$_{GS}$ (V)", ylabel="I$_D$ (A)", xlim=(-0.2, 1.5), ylim=(1e-12, 1e-3),
      title="(b) Constant-current criterion")
a.legend(fontsize=6.5, loc="lower right", frameon=False)
fig.tight_layout()
save(fig, "vt_extraction.svg")
print(f"VT square-law (phi0 = 2phiF+6phit) = {VT:.3f} V; max-gm VT = {vte:.3f} V at "
      f"VGS,peak = {vpk:.2f} V; constant-current VT = {vcc:.3f} V")
for t, r in [(0, 0), (th, 0), (th, Rs), (th, 2 * Rs), (th, 4 * Rs)]:
    Ix = id_linear_nonideal(VGf, 0.05, NA, Cox, mu0, W, L, V_FB=VFB, theta=t, R_s=r)
    print(f"theta={t}, Rs={r*W*1e4:.0f} ohm*um: VT,gm={vt_max_gm(VGf, Ix, 0.05)[0]:.3f}, "
          f"VT,cc={vt_constant_current(VGf, Ix, 1e-7 * W / L):.4f}")
