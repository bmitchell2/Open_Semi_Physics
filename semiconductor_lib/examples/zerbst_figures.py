"""Zerbst C-t transient and Zerbst plot for the Semiconductor Notes page.

Example: p-type Si, N_A = 1e15 cm^-3, 100 nm oxide, 10 V across silicon plus
oxide (V_G - V_FB), tau_g = 0.1 ms, s0 = 0.5 cm/s, fixed gate voltage.
Usage: python3 zerbst_figures.py out.svg
"""
import sys
import numpy as np

from semiconductor_lib.constants import eps_ox, eps_si, q, ni300, thermal_voltage
from semiconductor_lib.lifetime import zerbst_transient, zerbst_extract
from semiconductor_lib.plotting import apply_style, COLORS, full_minify_pipeline

N_A, TOX, V_DROP, TAU, S0 = 1e15, 100e-7, 10.0, 1e-4, 0.5


def example():
    Cox = eps_ox / TOX
    a, b = q * N_A / (2 * eps_si), q * N_A / Cox
    W0 = (-b + np.sqrt(b * b + 4 * a * V_DROP)) / (2 * a)
    W_eq = np.sqrt(4 * eps_si * thermal_voltage() * np.log(N_A / ni300) / (q * N_A))
    t = np.linspace(0, 200, 8000)
    C = zerbst_transient(t, N_A, Cox, W_eq, W0, TAU, S0)
    return t, C, Cox, W0, W_eq


def main(out):
    apply_style()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, C, Cox, W0, W_eq = example()
    tau, s0 = zerbst_extract(t, C, N_A, Cox)
    y = Cox / C
    z = -np.gradient(y ** 2, t)
    x = y - 1
    x_eq = x[-1]
    t_end = t[np.argmax(x - x_eq < 1e-3 * (x[0] - x_eq))]
    print(f"W0={W0*1e4:.2f} um  W_eq={W_eq*1e4:.2f} um  Cox/C: {y[0]:.2f} -> {y[-1]:.2f}  "
          f"settled at {t_end:.0f} s  tau={tau*1e3:.4f} ms  s0={s0:.4f} cm/s")
    # lifetime from the same data if the Cox/C factor is left out
    sel = (x - x_eq > .05 * (x[0] - x_eq)) & (x - x_eq < .95 * (x[0] - x_eq))
    k, _ = np.polyfit(x[sel] - x_eq, z[sel] / y[sel], 1)
    print(f"ignoring fixed V_G (dividing by Cox/C): tau = {2*ni300/N_A/k*1e3:.3f} ms")

    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4))
    ax[0].plot(t[::20], C[::20] / Cox, color=COLORS["blue"], lw=2)
    ax[0].set(xlabel="Time after pulse (s)", ylabel="C / C$_{ox}$", xlim=(0, 200),
              title="Capacitance recovers")
    ax[1].plot(x[sel][::20], z[sel][::20], color=COLORS["blue"], lw=3, label="from the transient")
    pref = 2 * ni300 / N_A
    xs = np.array([x_eq, x[0]])
    ax[1].plot(xs, pref * ((xs - x_eq) / tau + Cox * s0 / eps_si), "--",
               color=COLORS["red"], lw=1.5, label="straight-line fit")
    ax[1].set(xlabel="C$_{ox}$/C $-$ 1", ylabel="$-$d(C$_{ox}$/C)$^2$/dt (1/s)",
              title="Zerbst plot", ylim=(0, None))
    ax[1].legend(frameon=False)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("/tmp/_z.svg")
    fig.savefig(out.replace(".svg", ".png"), dpi=110)
    print(full_minify_pipeline("/tmp/_z.svg", out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "zerbst.svg")
