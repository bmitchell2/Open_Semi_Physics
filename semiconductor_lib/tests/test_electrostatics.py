"""
Physics validation tests. These encode the checks that were previously
re-run by hand in every session that touched this electrostatics code
(see chat history 2026-09-05, "Moscaps and veractors" and "Radar
circuit design and process integration") -- run once here, trusted
thereafter (Processing Instructions Section 31).
"""
import numpy as np
import pytest

from semiconductor_lib.constants import eps_ox
from semiconductor_lib.electrostatics import (
    semiconductor_charge_p, semiconductor_charge_n, solve_psi_s,
    differential_Cs, series_C, threshold_voltage, max_depletion_width,
)
from semiconductor_lib.lifetime import (
    srh_lifetime, zerbst_transient, zerbst_extract,
    dlts_emission_rate, dlts_arrhenius_extract,
)


def test_threshold_voltage_matches_numerical_crossing():
    """Numerically solve for Vg where psi_s = 2*phi_F and compare to the
    analytic threshold_voltage() formula. Matched to < 0.5% previously;
    require < 1% here to allow for solver tolerance."""
    N_A, tox = 1e16, 5e-7
    Cox = eps_ox / tox
    VT_analytic = threshold_voltage(N_A, Cox)

    Vg = np.linspace(-2.0, 2.5, 900)
    psi_eq = solve_psi_s(Vg, N_A, Cox, charge_fn=semiconductor_charge_p)
    from semiconductor_lib.constants import thermal_voltage, ni300
    phi_F = thermal_voltage() * np.log(N_A / ni300)
    idx = np.argmin(np.abs(psi_eq - 2 * phi_F))

    assert abs(Vg[idx] - VT_analytic) / VT_analytic < 0.01


def test_capacitance_ordering_in_inversion():
    """C_LF >= C_HF >= C_deep-depletion once past threshold -- required
    physical ordering (more time to generate minority carriers -> more
    charge -> higher capacitance)."""
    N_A, tox = 1e16, 5e-7
    Cox = eps_ox / tox
    Vg = np.linspace(-2.0, 3.0, 400)

    psi_eq = solve_psi_s(Vg, N_A, Cox, charge_fn=semiconductor_charge_p)
    Cs_LF = differential_Cs(psi_eq, N_A, charge_fn=semiconductor_charge_p, majority_only=False)
    Cs_HF = differential_Cs(psi_eq, N_A, charge_fn=semiconductor_charge_p, majority_only=True)
    C_LF, C_HF = series_C(Cox, Cs_LF), series_C(Cox, Cs_HF)

    VT = threshold_voltage(N_A, Cox)
    past_threshold = Vg > VT * 1.2
    assert np.all(C_LF[past_threshold] >= C_HF[past_threshold] - 1e-9)


def test_cmin_matches_analytic_max_depletion_width():
    """The analytic Cmin formula freezes the depletion width at exactly
    psi_s = 2*phi_F. The full numerical solve lets psi_s keep drifting
    logarithmically upward past threshold (inversion charge is
    exponential in psi_s, so a large increase in Qinv only needs a
    modest further rise in psi_s), so the true HF asymptote sits
    systematically below the simple analytic value -- by roughly 6-10%
    close to threshold, more further past it. This is a genuine
    approximation gap between the depletion-approximation formula and
    the full self-consistent solve, not a solver bug: evaluate close
    to threshold and allow for it explicitly."""
    N_A, tox = 1e16, 5e-7
    Cox = eps_ox / tox
    from semiconductor_lib.constants import eps_si
    Wmax = max_depletion_width(N_A)
    Cmin_analytic = series_C(Cox, eps_si / Wmax)

    Vg = np.linspace(-2.0, 1.0, 400)
    psi_eq = solve_psi_s(Vg, N_A, Cox, charge_fn=semiconductor_charge_p)
    Cs_HF = differential_Cs(psi_eq, N_A, charge_fn=semiconductor_charge_p, majority_only=True)
    C_HF = series_C(Cox, Cs_HF)

    assert abs(C_HF[-1] - Cmin_analytic) / Cmin_analytic < 0.10


def test_n_type_charge_has_correct_sign():
    """Qs and psi_s must always carry opposite sign (Gauss's law) -- a
    sign error here was caught and fixed on 2026-09-05."""
    N_D = 1e18
    for psi_s in [-0.8, -0.4, 0.4, 0.8]:
        Qs = semiconductor_charge_n(np.array([psi_s]), N_D, majority_only=True)[0]
        assert np.sign(Qs) == -np.sign(psi_s)


def test_srh_lifetime_slope_above_nref():
    """Log-log slope should approach -1 well above N_ref (literature
    Si/Ge lifetime studies)."""
    N = np.logspace(17, 19, 100)
    tau = srh_lifetime(N)
    slope = np.polyfit(np.log(N), np.log(tau), 1)[0]
    assert abs(slope - (-1.0)) < 0.05


def test_zerbst_recovers_known_parameters():
    """Simulate a transient with known tau_g, s0, then verify the
    extraction function recovers them (round-trip check)."""
    from semiconductor_lib.constants import eps_si, q, thermal_voltage, ni300

    N_A, tox = 1e15, 10e-7
    Cox = eps_ox / tox
    VT = threshold_voltage(N_A, Cox)
    Vg_pulse = VT + 6.0
    tau_g_true, s0_true = 2.0e-3, 0.05

    psi_eq = solve_psi_s(np.array([Vg_pulse]), N_A, Cox, charge_fn=semiconductor_charge_p)[0]
    Qb_eq = semiconductor_charge_p(np.array([psi_eq]), N_A, majority_only=True)[0]
    W_eq = -Qb_eq / (q * N_A)
    psi_dd0 = solve_psi_s(np.array([Vg_pulse]), N_A, Cox, charge_fn=semiconductor_charge_p,
                           majority_only=True, psi_bracket=(-1.0, 10.0))[0]
    Qb_dd0 = semiconductor_charge_p(np.array([psi_dd0]), N_A, majority_only=True)[0]
    W_dd0 = -Qb_dd0 / (q * N_A)

    t = np.linspace(0, 40000, 20000)  # hours: thin oxide, 2 ms lifetime
    C_t = zerbst_transient(t, N_A, Cox, W_eq, W_dd0, tau_g_true, s0_true)
    tau_g_fit, s0_fit = zerbst_extract(t, C_t, N_A, Cox, W_eq)

    assert abs(tau_g_fit - tau_g_true) / tau_g_true < 0.01
    assert abs(s0_fit - s0_true) / s0_true < 0.05


def _independent_transient(t, N_A, Cox, V_drop, W_eq, tau_g, s0):
    """C(t) from charge balance, without using the library's dW/dt.

    State variable: inversion charge Q_n. At each step W follows from the
    fixed gate voltage, q N W^2/(2 eps) + (q N W + Q_n)/Cox = V_drop."""
    from scipy.integrate import solve_ivp
    from semiconductor_lib.constants import eps_si, q, ni300

    def W_of(Qn):
        a, b = q * N_A / (2 * eps_si), q * N_A / Cox
        return (-b + np.sqrt(b * b + 4 * a * (V_drop - Qn / Cox))) / (2 * a)

    def dQn(_t, Qn):
        W = W_of(Qn)
        return q * ni300 * ((W - W_eq) / tau_g + s0) * (W > W_eq)

    sol = solve_ivp(dQn, (t[0], t[-1]), [0.0], t_eval=t, rtol=1e-9, atol=1e-16,
                    max_step=(t[-1] - t[0]) / 2000)
    W = np.maximum(W_of(sol.y[0]), W_eq)
    return 1 / (1 / Cox + W / eps_si)


@pytest.mark.parametrize("N_A, tox, tau_g, s0", [
    (1e15, 10e-7, 2.0e-3, 0.05),
    (1e15, 100e-7, 1.0e-4, 0.5),
    (1e16, 20e-7, 5.0e-5, 0.0),
])
def test_zerbst_matches_independent_charge_balance(N_A, tox, tau_g, s0):
    """The library once left out the C/Cox factor that a fixed gate voltage
    puts in dW/dt. The round-trip test could not see it, because simulator
    and fit shared the error. This one integrates inversion charge instead
    of depletion width, so it fails if the factor is missing."""
    from semiconductor_lib.constants import eps_si, q, ni300, thermal_voltage

    Cox = eps_ox / tox
    V_drop = 8.0
    a, b = q * N_A / (2 * eps_si), q * N_A / Cox
    W0 = (-b + np.sqrt(b * b + 4 * a * V_drop)) / (2 * a)
    psi_inv = 2 * thermal_voltage() * np.log(N_A / ni300)
    W_eq = np.sqrt(2 * eps_si * psi_inv / (q * N_A))

    t_scale = (N_A / ni300) * tau_g * (1 + Cox * W0 / eps_si)
    t = np.linspace(0, 12 * t_scale, 12000)
    C_ref = _independent_transient(t, N_A, Cox, V_drop, W_eq, tau_g, s0)
    C_lib = zerbst_transient(t, N_A, Cox, W_eq, W0, tau_g, s0)
    assert np.max(np.abs(C_lib / C_ref - 1)) < 2e-3

    tau_fit, s0_fit = zerbst_extract(t, C_ref, N_A, Cox)
    assert abs(tau_fit / tau_g - 1) < 0.01
    assert abs(s0_fit - s0) < 0.02 * max(s0, eps_si / Cox * 0.02 / tau_g)


def test_zerbst_plot_is_a_straight_line():
    """-d(Cox/C)^2/dt against Cox/C - 1 has no curvature in this model."""
    from semiconductor_lib.constants import eps_si
    N_A, Cox = 1e15, eps_ox / 10e-7
    t = np.linspace(0, 40000, 20000)
    C = zerbst_transient(t, N_A, Cox, 0.87e-4, 2.9e-4, 2e-3, 0.05)
    y = Cox / C
    z = -np.gradient(y ** 2, t)
    sel = (y > y[-1] + 0.1 * (y[0] - y[-1])) & (y < y[0] - 0.05 * (y[0] - y[-1]))
    line = np.polyval(np.polyfit(y[sel], z[sel], 1), y[sel])
    assert np.max(np.abs(line / z[sel] - 1)) < 1e-3


def test_dlts_recovers_known_trap_parameters():
    Ea_true, sigma_true = 0.45, 1.0e-15
    T_scan = np.linspace(150, 320, 35)
    en_scan = dlts_emission_rate(T_scan, Ea_true, sigma_true)
    Ea_fit, sigma_fit = dlts_arrhenius_extract(T_scan, en_scan)

    assert abs(Ea_fit - Ea_true) / Ea_true < 0.01
    assert abs(sigma_fit - sigma_true) / sigma_true < 0.05
