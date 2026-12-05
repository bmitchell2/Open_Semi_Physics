"""
Transconductance and threshold-voltage extraction from I_D-V_GS curves.

Units: V, A, cm, F/cm^2, ohm. n-channel device, p-type body.

Contents
--------
- id_linear_nonideal: Brews charge-sheet current (drift + diffusion, valid from
  weak through strong inversion) with vertical-field mobility degradation
  mu = mu0 / (1 + theta * max(V_GS,int - V_T, 0)) and source/drain series
  resistance R_s per side, solved self-consistently
  (V_GS,int = V_GS - I R_s, V_DS,int = V_DS - 2 I R_s).
- gm_numeric: dI_D/dV_GS by central differences.
- vt_max_gm: linear extrapolation at the max-g_m point (ELR); intercept minus
  V_DS/2 for a linear-region sweep.
- vt_constant_current: V_GS where I_D = I_crit * W / L (log interpolation).
- gm_over_id_ekv: EKV / inversion-coefficient interpolation
  g_m/I_D = 2 / (n phi_t (1 + sqrt(1 + 4 IC))).

Verified (tests/test_vt_extraction.py): with theta = 0 and R_s = 0 the
max-g_m V_T agrees with the square-law V_T (phi_0 = 2 phi_F + 6 phi_t) within
30 mV; mobility degradation and R_s both lower peak g_m and pull the max-g_m V_T
down (theta = 0.5/V: -106 mV; adding 250 ohm*um per side: a further -9 mV) while the
constant-current V_T moves < 2 mV; g_m/I_D from the charge-sheet model in
weak inversion is within 8 % of 1/(m phi_t); the EKV expression tends to
1/(n phi_t) at IC -> 0 and to 1/(n phi_t sqrt(IC)) at IC >> 1.
"""
import numpy as np
from scipy.optimize import brentq

from .constants import thermal_voltage
from .mosfet import id_charge_sheet, vt_uniform


def id_linear_nonideal(V_GS, V_DS, N_A, Cox, mu0, W, L, V_FB=0.0,
                       theta=0.0, R_s=0.0, T=300.0):
    """Drain current (A) for each V_GS (array) at fixed V_DS, including
    mobility degradation theta (1/V) and series resistance R_s (ohm per side)."""
    VT = vt_uniform(N_A, Cox, V_FB=V_FB, T=T, n_phit=6.0)
    b0 = mu0 * Cox * W / L

    def ideal(vg, vd):
        if vd <= 0:
            return 0.0
        beta = b0 / (1.0 + theta * max(vg - VT, 0.0))
        return id_charge_sheet(vg, vd, N_A, Cox, beta, V_FB=V_FB, T=T)

    out = []
    for vg in np.atleast_1d(np.asarray(V_GS, float)):
        if R_s == 0.0:
            out.append(ideal(vg, V_DS))
            continue
        imax = V_DS / (2 * R_s) * (1 - 1e-12)
        f = lambda i: ideal(vg - i * R_s, V_DS - 2 * i * R_s) - i
        out.append(0.0 if f(0.0) <= 0 else brentq(f, 0.0, imax, xtol=1e-18,
                                                 rtol=1e-12))
    return np.array(out)


def gm_numeric(V_GS, I_D):
    """Transconductance dI_D/dV_GS (S) by central differences."""
    return np.gradient(np.asarray(I_D, float), np.asarray(V_GS, float))


def vt_max_gm(V_GS, I_D, V_DS=0.0):
    """Linear-extrapolation threshold at the max-g_m point.
    Returns (V_T, V_GS at max g_m, g_m,max). V_T = intercept - V_DS/2."""
    V_GS = np.asarray(V_GS, float)
    I_D = np.asarray(I_D, float)
    gm = gm_numeric(V_GS, I_D)
    k = int(np.argmax(gm))
    vint = V_GS[k] - I_D[k] / gm[k]
    return vint - 0.5 * V_DS, V_GS[k], gm[k]


def vt_constant_current(V_GS, I_D, W, L, I_crit=1e-7):
    """Constant-current threshold: V_GS where I_D = I_crit * W / L
    (log-linear interpolation). I_crit is commonly 0.1 uA (sometimes 1 uA)."""
    V_GS = np.asarray(V_GS, float)
    I_D = np.asarray(I_D, float)
    target = I_crit * W / L
    lg = np.log(np.maximum(I_D, 1e-30))
    k = np.where(np.diff(np.sign(lg - np.log(target))) > 0)[0]
    if len(k) == 0:
        return np.nan
    k = k[0]
    return V_GS[k] + (np.log(target) - lg[k]) * (V_GS[k + 1] - V_GS[k]) / (lg[k + 1] - lg[k])


def gm_over_id_ekv(IC, n, T=300.0):
    """EKV/inversion-coefficient g_m/I_D (1/V) in saturation.
    IC = I_D / I_spec, I_spec = 2 n mu Cox (W/L) phi_t^2."""
    IC = np.asarray(IC, float)
    return 2.0 / (n * thermal_voltage(T) * (1.0 + np.sqrt(1.0 + 4.0 * IC)))
