"""
Generation-recombination lifetime models: SRH doping dependence, Zerbst
transient analysis, and DLTS (Arrhenius trap-energy extraction).

Physics checks these functions have been validated against (see
tests/test_lifetime.py):
  - SRH doping-dependence log-log slope approaches -1 above N_ref
    (matches literature Si/Ge lifetime studies).
  - Zerbst transient agrees with an independent calculation that tracks
    inversion charge and solves the gate-voltage balance for W at every
    step, and the extraction recovers tau_g and s0 from that independent
    transient.
  - DLTS Arrhenius fit recovers input E_a and sigma to < 0.01% when
    fit against its own simulated transient.

These are illustrative/phenomenological models for teaching and
figure-generation, calibrated to reproduce literature-reported
qualitative behavior -- not fits to specific measured process data.
"""
import numpy as np
from scipy.integrate import odeint
from scipy.optimize import curve_fit

from .constants import q, k_B, ni300


def srh_lifetime(N, tau0=1e-3, N_ref=7e15):
    """Phenomenological SRH generation lifetime vs. doping N (cm^-3).
    tau_g = tau0 / (1 + N/N_ref). Constant (defect-limited) at low doping,
    falls off close to 1/N above N_ref (literature onset ~7e15 cm^-3 for Si)."""
    return tau0 / (1.0 + N / N_ref)


def zerbst_transient(t, N_A, Cox, W_eq, W_dd0, tau_g, s0):
    """Simulate the Zerbst C-t relaxation after a deep-depletion pulse, with
    the gate voltage held fixed. Returns C(t) (F/cm^2).

    Generation supplies inversion charge Q_n at the rate
        dQ_n/dt = q n_i [(W - W_eq)/tau_g + s0].
    The gate voltage V_G - V_FB = psi_s + (q N_A W + Q_n)/Cox, with
    psi_s = q N_A W^2/(2 eps_si), does not change, so
        dQ_n = -q N_A (1 + Cox W/eps_si) dW = -q N_A (Cox/C) dW
    and therefore
        dW/dt = -(n_i/N_A) (C/Cox) [(W - W_eq)/tau_g + s0].
    The factor C/Cox matters: each electron added to the inversion layer
    removes less than one acceptor ion from the depletion layer, because
    part of the gate-voltage budget moves between silicon and oxide.

    The s0 term is constant, as in the classic Zerbst model, so it does not
    fade out near equilibrium; the model is stopped at W = W_eq. In a real
    capacitor the inversion layer screens the surface and s0 falls, so the
    last part of a transient should not be fitted."""
    from .constants import eps_si

    def dWdt(dW, _t):
        dW = np.asarray(dW, dtype=float)
        C_over_Cox = 1.0 / (1.0 + Cox * (np.maximum(dW, 0.0) + W_eq) / eps_si)
        rate = -(ni300 / N_A) * C_over_Cox * (dW / tau_g + s0)
        return np.where(dW > 0, rate, 0.0)

    dW0 = W_dd0 - W_eq
    dW_t = odeint(dWdt, dW0, t, hmax=max(t) / 500).flatten()
    dW_t = np.clip(dW_t, 0, None)
    W_t = dW_t + W_eq
    return 1.0 / (1.0 / Cox + W_t / eps_si)


def zerbst_extract(t, C_t, N_A, Cox, W_eq=None, window=(0.05, 0.95)):
    """Extract tau_g and s0 from a C-t transient with the Zerbst relation
        -d(Cox/C)^2/dt = 2 (n_i/N_A) [(x - x_eq)/tau_g + Cox s0/eps_si],
    x = Cox/C - 1, which is a straight line in x. The (Cox/C) from
    differentiating the square cancels the C/Cox in dW/dt (see
    zerbst_transient), so no quadratic term is left.

    The straight line is fitted where x lies inside `window`, given as
    fractions of the way from x_eq up to the largest x. The two ends are
    left out because the numerical derivative is poor there and, in real
    data, s0 fades near equilibrium.

    x_eq is taken from the data's own late-time asymptote, not recomputed
    from W_eq: a small mismatch between the two shifts s0 directly. The
    record must therefore extend until the capacitance has settled. W_eq is
    accepted for API compatibility but unused.

    Returns (tau_g, s0). s0 is the fitted intercept and can come out
    slightly negative on noisy data."""
    from .constants import eps_si

    y_C = Cox / C_t
    x = y_C - 1.0
    x_eq = np.median(x[int(0.9 * len(t)):])
    zerbst_y = -np.gradient(y_C ** 2, t)

    frac = (x - x_eq) / (np.max(x) - x_eq)
    sel = (frac > window[0]) & (frac < window[1])
    slope, intercept = np.polyfit(x[sel] - x_eq, zerbst_y[sel], 1)
    pref = 2.0 * ni300 / N_A
    return np.array([pref / slope, intercept / pref * eps_si / Cox])


def dlts_emission_rate(T, Ea, sigma, gamma=2.5e21):
    """SRH/DLTS emission-rate law: e_n(T) = gamma * sigma * T^2 * exp(-Ea/kT).
    gamma is the standard v_th * Nc prefactor combination for silicon."""
    return gamma * sigma * T ** 2 * np.exp(-Ea * q / (k_B * T))


def dlts_arrhenius_extract(T_scan, en_scan):
    """Fit ln(e_n/T^2) vs 1/T to recover trap activation energy Ea (eV)
    and apparent capture cross-section sigma (cm^2)."""
    x = 1.0 / T_scan
    y = np.log(en_scan / T_scan ** 2)

    def line(invT, Ea, ln_prefactor):
        return ln_prefactor - Ea * q / k_B * invT

    popt, _ = curve_fit(line, x, y, p0=[0.3, 45])
    Ea_fit, lnA_fit = popt
    sigma_fit = np.exp(lnA_fit) / 2.5e21
    return Ea_fit, sigma_fit
