"""Figures for the MOS varactor and DLTS notes.

Varactor: quasi-static C-V of an n-well device (N_D = 1e18 cm^-3, 3 nm oxide,
n+ gate). The equilibrium curve includes the inversion layer; the other two
use the majority-carrier response only.
DLTS: one majority-carrier trap, Ea = 0.45 eV, sigma = 1e-15 cm^2, signal
S = C(t1) - C(t2), which is negative for a majority-carrier trap.

Usage: python3 varactor_dlts_figures.py OUTDIR
"""
import sys
import numpy as np

from semiconductor_lib.constants import eps_ox, ni300, thermal_voltage
from semiconductor_lib.electrostatics import semiconductor_charge_n
from semiconductor_lib.lifetime import dlts_emission_rate, dlts_arrhenius_extract
from semiconductor_lib.plotting import apply_style, COLORS, full_minify_pipeline


def varactor_cv(N_D=1e18, tox=3e-7):
    """Returns Vg, C/Cox in equilibrium and with the inversion charge frozen."""
    Cox = eps_ox / tox
    Vt = thermal_voltage()
    phi_n = Vt * np.log(N_D / ni300)
    V_FB = 0.56 - phi_n                      # n+ gate on n-type body
    psi = np.linspace(-2 * phi_n - 0.16, 0.16, 6000)
    psi = psi[np.abs(psi) > 1e-4]
    Q = semiconductor_charge_n(psi, N_D)
    Vg = V_FB + psi - Q / Cox
    C_eq = np.abs(np.gradient(Q, psi))
    Qm = semiconductor_charge_n(psi, N_D, majority_only=True)
    C_maj = np.abs(np.gradient(Qm, psi))
    # signal too fast for generation: depletion width fixed once inverted
    C_hf = np.where(psi < -2 * phi_n, np.interp(-2 * phi_n, psi, C_maj), C_maj)
    return Vg, 1 / (1 + Cox / C_eq), 1 / (1 + Cox / C_hf), V_FB, -2 * phi_n


def fig_varactor(plt, out):
    Vg, ceq, chf, V_FB, _ = varactor_cv()
    sel = (Vg > -2.2) & (Vg < 1.6)
    acc = sel & (Vg > -1.0)
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.plot(Vg[sel], ceq[sel], color=COLORS["blue"], lw=2.2)
    ax.plot(Vg[sel & (Vg < -0.9)], chf[sel & (Vg < -0.9)], color=COLORS["red"], lw=2.2)
    ax.plot(Vg[acc], chf[acc], "--", color=COLORS["green"], lw=2.2)
    ax.text(-1.25, 0.93, "junctions supply holes:\nDC, and GHz if the gate is short",
            color=COLORS["blue"], va="top", fontsize=9)
    ax.text(-2.15, chf[sel].min() - 0.03, "no source/drain, or gate too long",
            color=COLORS["red"], va="top", fontsize=9)
    ax.text(0.45, 0.62, "AMOS: electrons only,\nsame curve at DC and GHz",
            color=COLORS["green"], va="top", fontsize=9)
    ax.set(xlabel="Gate voltage (V)", ylabel="C / C$_{ox}$", ylim=(0, 1.05), xlim=(-2.2, 1.6))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, out)


def fig_dlts(plt, out):
    Ea, sig, t1, t2 = 0.45, 1e-15, 1e-3, 1e-2
    en_w = np.log(t2 / t1) / (t2 - t1)
    T = np.linspace(180, 300, 600)
    en = dlts_emission_rate(T, Ea, sig)
    # majority trap: C = C_final - dC exp(-e t); dC = 1
    S = -(np.exp(-en * t1) - np.exp(-en * t2))
    Tpk = T[np.argmin(S)]
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.4))
    t = np.linspace(0, 15e-3, 300)
    for Ti, c in zip((Tpk - 24, Tpk - 8, Tpk, Tpk + 24), ("gray", "purple", "blue", "orange")):
        ax[0].plot(t * 1e3, -np.exp(-dlts_emission_rate(Ti, Ea, sig) * t), color=COLORS[c],
                   lw=1.8, label=f"{Ti:.0f} K")
    for tt, n in ((t1, "t$_1$"), (t2, "t$_2$")):
        ax[0].axvline(tt * 1e3, color="#999", ls=":", lw=1)
        ax[0].text(tt * 1e3 + .2, 0.05, n, fontsize=9)
    ax[0].set(xlabel="Time after pulse (ms)", ylabel="C $-$ C$_{final}$ (normalized)",
              ylim=(-1.05, 0.15), xlim=(-0.5, 22),
              title="Capacitance rises")
    ax[0].legend(frameon=False, fontsize=8, loc="lower right", borderpad=0)
    ax[1].plot(T, S, color=COLORS["blue"], lw=2)
    ax[1].axvline(Tpk, color="#999", ls=":", lw=1)
    ax[1].text(Tpk + 4, -0.08, f"{Tpk:.0f} K", fontsize=9)
    ax[1].set(xlabel="Temperature (K)", ylabel="S = C(t$_1$) $-$ C(t$_2$)", title="Negative peak")
    Ts = np.linspace(210, 270, 7)
    es = dlts_emission_rate(Ts, Ea, sig)
    E, s = dlts_arrhenius_extract(Ts, es)
    ax[2].plot(1000 / Ts, np.log(es / Ts**2), "o", color=COLORS["red"], ms=5)
    ax[2].plot(1000 / Ts, np.polyval(np.polyfit(1000 / Ts, np.log(es / Ts**2), 1), 1000 / Ts),
               color=COLORS["gray"], lw=1)
    ax[2].set(xlabel="1000 / T (1/K)", ylabel="ln(e$_n$ / T$^2$)", title="Slope gives E$_a$")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    print("rate window e_n = %.1f /s, peak %.1f K, S_min %.3f, fit Ea %.4f eV sigma %.3g"
          % (en_w, Tpk, S.min(), E, s))
    save(fig, out)


def save(fig, out):
    fig.savefig("/tmp/_v.svg")
    fig.savefig(out.replace(".svg", ".png"), dpi=100)
    print(out, full_minify_pipeline("/tmp/_v.svg", out))


if __name__ == "__main__":
    apply_style()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    fig_varactor(plt, d + "/varactor_cv.svg")
    fig_dlts(plt, d + "/dlts_majority.svg")
