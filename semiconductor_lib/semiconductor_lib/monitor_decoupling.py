"""Separating implant dose errors from anneal temperature errors using
several implanted sheet-resistance monitors.

Linearized sensitivity model (small errors), for monitor i:

    d ln Rs_i = -zeta_i * (dD/D) + beta_i * dT

zeta_i : dose sensitivity, -d ln Rs / d ln D (dimensionless, ~0.8-1 for a
         fully activated mid-dose monitor, near 0 for a solubility-limited one)
beta_i : temperature sensitivity, d ln Rs / dT (1/K, negative: hotter anneal
         gives lower Rs)

With two or more monitors whose (zeta, beta) ratios differ, the observed Rs
shifts determine both the dose error and the temperature error. The quality
of the separation is set by how different the monitors' sensitivity ratios
are, which shows up as the condition number of the sensitivity matrix and
in the propagated uncertainty.
"""
import numpy as np


def sensitivity_matrix(zetas, betas):
    """Rows [-zeta_i, beta_i]; unknowns x = [dD/D, dT]."""
    zetas = np.atleast_1d(np.asarray(zetas, float))
    betas = np.atleast_1d(np.asarray(betas, float))
    return np.column_stack([-zetas, betas])


def rs_shifts(dose_err, dT, zetas, betas):
    """Fractional Rs shifts (d ln Rs) predicted for a dose error dose_err
    (fraction) and temperature error dT (K)."""
    A = sensitivity_matrix(zetas, betas)
    return A @ np.array([dose_err, dT])


def decouple(dlnRs, zetas, betas, sigma_rs=None):
    """Least-squares estimate of (dose_err, dT) from observed d ln Rs.

    sigma_rs: per-monitor 1-sigma repeatability of ln Rs (fraction); if
    given, returns the propagated 1-sigma uncertainties as well.

    Returns dict with dose_err, dT, sigma_dose, sigma_T, cond.
    """
    A = sensitivity_matrix(zetas, betas)
    y = np.asarray(dlnRs, float)
    if sigma_rs is None:
        w = np.ones_like(y)
    else:
        w = 1.0 / np.broadcast_to(np.asarray(sigma_rs, float), y.shape)
    Aw = A * w[:, None]
    yw = y * w
    x, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    out = {"dose_err": x[0], "dT": x[1], "cond": np.linalg.cond(A)}
    if sigma_rs is not None:
        cov = np.linalg.inv(Aw.T @ Aw)
        out["sigma_dose"] = float(np.sqrt(cov[0, 0]))
        out["sigma_T"] = float(np.sqrt(cov[1, 1]))
    return out


def solubility_beta(Ea_eV, T_C):
    """Temperature sensitivity d ln Rs/dT (1/K) of a solubility-limited
    monitor whose active concentration follows C ~ exp(-Ea/kT), ignoring
    mobility and junction-depth changes: beta = -Ea / (k T^2)."""
    k = 8.617333262e-5
    T = T_C + 273.15
    return -Ea_eV / (k * T * T)
