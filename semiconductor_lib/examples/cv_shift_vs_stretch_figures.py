"""
Figure for the Semiconductor Notes page on compact-model MOS-capacitor C-V
and model-versus-measurement diagnosis: translation versus stretch.

(a) BSIM4 (ngspice) MOS capacitor with S/D/B tied: a DC bias on the tied
    node translates the C-V along V_G by exactly that bias (no body effect).
(b) CV-only fit parameters NOFF and MOIN stretch the depletion-to-inversion
    rise without moving the plateau.
(c) Distributed channel RC (semiconductor_lib.geometry_cv) for a 10 um
    channel contacted at both ends: at RF the apparent inversion capacitance
    creeps toward C_ox over volts of overdrive because tau ~ L^2/(12 mu V_ov).

Verified numbers (2026-12-03, ngspice-42): translation exact to machine
precision; 95% transition point 0.50 V (defaults), 1.17 V (NOFF=10),
0.67 V (MOIN=5); channel-RC C/C_ox at V_G = 1.8 V and 4 V is 0.98/1.00 at
0.1 GHz, 0.43/0.79 at 1 GHz, 0.21/0.38 at 3 GHz (V_T = 0.4 V, mu = 300 cm2/Vs).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from semiconductor_lib.plotting import apply_style, full_minify_pipeline
from semiconductor_lib.geometry_cv import channel_rc_capacitance
from semiconductor_lib.spice_cv import bsim4_moscap_cv

apply_style()
W = L = 10e-6
cox = 3.9 * 8.854e-12 / 2e-9          # F/m^2, matches the BSIM4 card
C0 = cox * W * L
vg = np.linspace(-2.0, 3.0, 61)

c_base = bsim4_moscap_cv(vg)
c_vb = bsim4_moscap_cv(vg, vb=1.0)
c_noff = bsim4_moscap_cv(vg, extra="noff=10")
c_moin = bsim4_moscap_cv(vg, extra="moin=5")

fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4))
a = ax[0]
a.plot(vg, c_base / C0, label="tied node at 0 V")
a.plot(vg, c_vb / C0, label="tied node at +1 V")
a.plot(vg - 1.0, c_vb / C0, ls=":", color="k", lw=1.2, label="+1 V curve vs $V_G-V_B$")
a.set_xlabel("$V_G$ (V)"); a.set_ylabel("$C/(C_{ox}A)$")
a.set_title("(a) Bias on tied S/D/B: translation")
a.legend(fontsize=8, loc="lower left"); a.set_ylim(0.3, 1.05); a.set_xlim(-2, 3)

a = ax[1]
a.plot(vg, c_base / C0, label="BSIM4 defaults")
a.plot(vg, c_noff / C0, label="NOFF = 10")
a.plot(vg, c_moin / C0, label="MOIN = 5")
a.set_xlabel("$V_G$ (V)"); a.set_title("(b) C-V fit parameters: stretch")
a.legend(fontsize=8, loc="lower right"); a.set_ylim(0.3, 1.05)

a = ax[2]
VT, mu = 0.4, 300e-4
vgr = np.linspace(VT + 0.05, 4.0, 200)
for f in [1e8, 1e9, 3e9]:
    cr = np.array([channel_rc_capacitance(f, L, W, cox, mu, x - VT) for x in vgr]) / C0
    a.plot(vgr, cr, label=f"{f/1e9:g} GHz")
a.set_xlabel("$V_G$ (V)"); a.set_title("(c) Channel RC at RF, L = 10 µm")
a.legend(fontsize=8, loc="lower right"); a.set_ylim(0, 1.05)

fig.tight_layout()
fig.savefig("_raw.svg")
full_minify_pipeline("_raw.svg", "cv_shift_vs_stretch.svg")
