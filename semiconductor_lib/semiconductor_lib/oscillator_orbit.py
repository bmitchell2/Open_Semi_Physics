"""Oscillator limit cycles (periodic orbits), impulse sensitivity function and
orbit-based phase-noise relations.

Model oscillator
----------------
A parallel LC tank with a cubic negative-resistance (van der Pol) element,
written in Lienard (circuit) coordinates and normalized so that the small-signal
resonance is omega0 = 1 rad per unit time and C = L = 1:

    dx/dt = -z + eps * (x - x**3 / 3)      x : capacitor voltage
    dz/dt =  x                             z : inductor current

eps is the ratio of excess small-signal negative conductance to the tank
admittance sqrt(C/L). Small eps gives a near-sinusoidal LC oscillator with
amplitude 2; large eps gives a relaxation oscillator.

A charge impulse Dq into the capacitor is a jump Dx = Dq / C at fixed z, which
is exactly the perturbation assumed by Hajimiri and Lee's impulse sensitivity
function (ISF):

    Dphi = Gamma(omega0 * tau) * Dq / q_max,   q_max = C * V_max.

Verification (tests/test_oscillator_orbit.py):
  * eps -> 0: extracted ISF matches -sin(theta) (x = A cos theta), Gamma_rms
    -> 1/sqrt(2), Gamma_dc -> 0.
  * Small-signal amplitude relaxation rate equals eps (from the averaged
    amplitude equation dA/dt = (eps/2) A (1 - A^2/4) linearized at A = 2).
  * For an ideal LC tank whose only noise is its parallel loss resistance,
    the Hajimiri-Lee 1/f^2 phase noise equals Leeson's with F = 1 exactly.
"""
import numpy as np
from scipy.integrate import solve_ivp

K_B = 1.380649e-23


# ---------------------------------------------------------------- dynamics
def lienard_vdp_rhs(eps):
    """Right-hand side of the normalized van der Pol LC oscillator."""
    def f(t, s):
        x, z = s
        return [-z + eps * (x - x ** 3 / 3.0), x]
    return f


def _integrate(eps, s0, t_end, n_out=None, rtol=1e-10, atol=1e-12):
    t_eval = None if n_out is None else np.linspace(0, t_end, n_out)
    sol = solve_ivp(lienard_vdp_rhs(eps), (0, t_end), s0, method="DOP853",
                    t_eval=t_eval, rtol=rtol, atol=atol, dense_output=True)
    return sol


def _upward_crossings(sol, t0, t1, n=200000):
    """Times where x crosses zero going upward (dx/dt > 0), linear refinement."""
    t = np.linspace(t0, t1, n)
    x = sol.sol(t)[0]
    idx = np.where((x[:-1] < 0) & (x[1:] >= 0))[0]
    return t[idx] - x[idx] * (t[idx + 1] - t[idx]) / (x[idx + 1] - x[idx])


def limit_cycle(eps, n_points=400, settle_periods=60):
    """Return (T, x, z, t) for one period of the settled orbit, starting at an
    upward zero crossing of x (theta = -pi/2 for the cosine convention)."""
    sol = _integrate(eps, [0.5, 0.0], settle_periods * 2 * np.pi * (1 + eps))
    tend = sol.t[-1]
    tc = _upward_crossings(sol, 0.5 * tend, tend)
    T = float(np.mean(np.diff(tc[-6:])))
    s_start = sol.sol(tc[-2])
    one = _integrate(eps, s_start, T, n_out=n_points)
    return T, one.y[0], one.y[1], one.t


# --------------------------------------------------------------------- ISF
def isf_by_impulse(eps, n_phase=64, dx_rel=1e-4, n_periods_after=None):
    """Extract the ISF of the normalized oscillator by impulse injection.

    For each phase point a small jump dx = dx_rel * x_max is applied to the
    capacitor voltage on the settled orbit, the trajectory is integrated until
    the amplitude has relaxed, and the permanent shift of the zero crossings is
    converted to excess phase. Returns (phase_rad, Gamma, x_max, T) with phase
    measured from the voltage peak (x = x_max) so that phase = omega0*tau for a
    cosine waveform; Gamma > 0 means the kick advances the oscillation.
    """
    T, x, z, t = limit_cycle(eps, n_points=4000)
    x_max = float(np.max(x))
    i_peak = int(np.argmax(x))
    if n_periods_after is None:
        # amplitude relaxes at roughly rate eps (weak) or within a few cycles (strong)
        n_periods_after = int(np.clip(np.ceil(12.0 / (eps * T) + 6), 10, 400))
    ref_state0 = np.array([x[i_peak], z[i_peak]])
    t_run = n_periods_after * T
    ref = _integrate(eps, ref_state0, t_run + T)
    t_ref_c = _upward_crossings(ref, t_run - T, t_run + T)[0]
    phases, gam = [], []
    for k in range(n_phase):
        tau = k * T / n_phase
        s = ref.sol(tau).copy()
        s[0] += dx_rel * x_max
        pert = _integrate(eps, s, t_run + T - tau)
        tc = _upward_crossings(pert, t_run - T - tau, t_run + T - tau)
        # crossing (in absolute time) nearest the reference crossing
        tc_abs = tc + tau
        t_p = tc_abs[np.argmin(np.abs(tc_abs - t_ref_c))]
        dphi = 2 * np.pi * (t_ref_c - t_p) / T
        phases.append(2 * np.pi * tau / T)
        gam.append(dphi / dx_rel)
    return np.array(phases), np.array(gam), x_max, T


def isf_stats(gamma):
    """Gamma_rms and Gamma_dc (= c0/2) of uniformly sampled ISF values."""
    g = np.asarray(gamma, float)
    return float(np.sqrt(np.mean(g ** 2))), float(np.mean(g))


def amplitude_relaxation_rate(eps, kick=0.05):
    """Measured small-signal decay rate of an amplitude perturbation, in units
    of omega0 (expected ~eps for small eps)."""
    T, x, z, t = limit_cycle(eps, n_points=2000)
    i = int(np.argmax(x))
    s = np.array([x[i] * (1 + kick), z[i]])
    sol = _integrate(eps, s, 40.0 / max(eps, 1e-3) + 20 * T)
    tt = np.linspace(0, sol.t[-1], 400000)
    xx = sol.sol(tt)[0]
    pk = np.where((xx[1:-1] > xx[:-2]) & (xx[1:-1] > xx[2:]))[0] + 1
    dev = np.abs(xx[pk] - x[i])
    tp = tt[pk]
    sel = (dev > 1e-6) & (dev < 0.5 * kick * x[i])
    p = np.polyfit(tp[sel], np.log(dev[sel]), 1)
    return float(-p[0])


# ---------------------------------------------------- phase-noise relations
def hajimiri_lee_phase_noise(df, gamma_rms, in2_per_hz, q_max):
    """1/f^2 phase noise (dBc/Hz) from the ISF for one white current source.

    L(df) = 10 log10[ Gamma_rms^2 * (in2/Hz) / (2 q_max^2 (2 pi df)^2) ]
    in2_per_hz : one-sided current noise PSD (A^2/Hz) injected into the node
    q_max      : maximum charge swing on that node, C * V_max (C)
    """
    dw = 2 * np.pi * np.asarray(df, float)
    return 10 * np.log10(gamma_rms ** 2 * in2_per_hz / (2 * q_max ** 2 * dw ** 2))


def isf_flicker_corner(f_flicker_device, gamma_dc, gamma_rms):
    """1/f^3 phase-noise corner from the device 1/f corner (Hajimiri-Lee):
    f_1/f3 = f_1/f * (Gamma_dc / Gamma_rms)^2."""
    return f_flicker_device * (gamma_dc / gamma_rms) ** 2


def phase_diffusion_from_L(L_dbc, df, f0):
    """Demir's phase-diffusion constant c (s) from a 1/f^2-region point:
    far from the carrier L ~ f0^2 c / df^2."""
    return 10 ** (L_dbc / 10.0) * df ** 2 / f0 ** 2


def demir_lorentzian_L(df, f0, c):
    """Single-sideband phase noise (dBc/Hz) of the first harmonic for white
    noise sources (Demir-Mehrotra-Roychowdhury): a Lorentzian line
    L(df) = f0^2 c / (pi^2 f0^4 c^2 + df^2). Finite at df -> 0; total power
    conserved; reduces to f0^2 c / df^2 for df >> pi f0^2 c."""
    df = np.asarray(df, float)
    return 10 * np.log10(f0 ** 2 * c / (np.pi ** 2 * f0 ** 4 * c ** 2 + df ** 2))


def lorentzian_half_width(f0, c):
    """Half-width at half-maximum of the oscillator line (Hz): pi f0^2 c."""
    return np.pi * f0 ** 2 * c
