"""Figures for the LC Oscillators and Phase Noise page: the limit cycle
(periodic orbit), the response to a charge impulse, and the ISF extracted by
impulse injection. Usage: python oscillator_orbit_figures.py OUTDIR"""
import os
import sys
import numpy as np
from semiconductor_lib.plotting import apply_style, COLORS, full_minify_pipeline

apply_style()
import matplotlib.pyplot as plt  # noqa: E402
from semiconductor_lib import oscillator_orbit as oo  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)


def save(fig, name):
    raw = os.path.join(out, name + "_raw.svg")
    fin = os.path.join(out, name + ".svg")
    fig.savefig(raw, bbox_inches="tight")
    plt.close(fig)
    b, a = full_minify_pipeline(raw, fin)
    os.remove(raw)
    print(name, b, "->", a, "bytes")


# ------------------------------------------------ figure 1: orbit + kick
eps = 1.0
T, x, z, t = oo.limit_cycle(eps, n_points=300)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0),
                               gridspec_kw={"width_ratios": [1, 1.45]})
# transients converging onto the orbit from inside and outside
for s0, col in [([0.1, 0.0], COLORS["gray"]), ([3.2, 0.0], COLORS["gray"])]:
    tr = oo._integrate(eps, s0, 3 * T, n_out=500)
    ax1.plot(tr.y[0], tr.y[1], color=col, lw=0.8, alpha=0.7)
ax1.plot(x, z, color=COLORS["blue"], lw=2.2, label="limit cycle (orbit)")
# kick points: peak (kick normal to orbit) and zero crossing (kick tangential)
i_pk = int(np.argmax(x))
i_zc = int(np.argmin(np.abs(x) + (z < 0) * 10))  # downward crossing, z > 0
for i, col, lab in [(i_pk, COLORS["green"], "kick at voltage peak"),
                    (i_zc, COLORS["red"], "kick at zero crossing")]:
    ax1.annotate("", xy=(x[i] + 0.6, z[i]), xytext=(x[i], z[i]),
                 arrowprops=dict(arrowstyle="->", color=col, lw=2))
    ax1.plot(x[i], z[i], "o", color=col, ms=5, label=lab)
ax1.set_xlabel("capacitor voltage  x  (norm.)")
ax1.set_ylabel("inductor current  z  (norm.)")
ax1.set_title("(a) state space, ε = 1", fontsize=10)
ax1.set_aspect("equal")
ax1.set_ylim(-3.6, 2.7)
ax1.legend(fontsize=7.5, loc="lower center", ncol=1, frameon=False)

# time domain: big kick at the zero crossing, amplitude returns, phase does not
kick = 0.35 * x[i_pk]
ref_s = np.array([x[i_zc], z[i_zc]])
tt = np.linspace(0, 6 * T, 900)
ref = oo._integrate(eps, ref_s, 6 * T, n_out=900)
pert_s = ref_s + np.array([kick, 0.0])
per = oo._integrate(eps, pert_s, 6 * T, n_out=900)
ax2.plot(tt / T, ref.y[0], "--", color=COLORS["gray"], lw=1.2, label="unperturbed")
ax2.plot(tt / T, per.y[0], color=COLORS["red"], lw=1.6,
         label="after charge kick at t = 0")
ax2.set_xlabel("time (periods)")
ax2.set_ylabel("x (norm.)")
ax2.set_title("(b) amplitude recovers, phase shift persists", fontsize=10)
ax2.set_ylim(-3.0, 2.4)
ax2.legend(fontsize=7.5, loc="lower center", ncol=2, frameon=False)
ax2.set_xlim(0, 6)
fig.tight_layout()
save(fig, "fig_oscillator_orbit_kick")

# ------------------------------------------------ figure 2: ISF
fig, ax = plt.subplots(figsize=(6.4, 3.8))
th = np.linspace(0, 2 * np.pi, 200)
ax.plot(th / (2 * np.pi), -np.sin(th), ":", color=COLORS["gray"], lw=1.5,
        label="ideal sinusoid: −sin(ω₀τ)")
for e, col in [(0.05, COLORS["blue"]), (1.0, COLORS["purple"]), (3.0, COLORS["orange"])]:
    ph, g, xm, Tp = oo.isf_by_impulse(e, n_phase=64)
    r, d = oo.isf_stats(g)
    ax.plot(np.append(ph, 2 * np.pi) / (2 * np.pi), np.append(g, g[0]), color=col,
            lw=1.6, label=f"ε = {e:g}:  Γ_rms = {r:.3f}, Γ_dc = {d:+.3f}")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("injection time τ (fraction of period, 0 = voltage peak)")
ax.set_ylabel("ISF  Γ  (rad per Δq/q_max)")
ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
ax.set_xlim(0, 1)
fig.tight_layout()
save(fig, "fig_isf_vs_nonlinearity")
