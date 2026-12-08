"""Linear-region threshold-voltage and mobility-parameter extraction.

Implements the methods used on a measured I_D-V_GS sweep at small V_DS:

* constant-current (CC) threshold,
* maximum-transconductance linear extrapolation (ELR / "max-gm"),
* the Y-function method (Ghibaudo, Electron. Lett. 24, 543, 1988),
* recovery of the effective mobility-attenuation factor theta,
* separation of theta into intrinsic mobility degradation and series
  resistance across a gate-length array: theta_eff = theta_0 + beta * R_sd.

Device model (``id_linear``)
----------------------------
Strong-inversion linear-region law with mobility attenuation and lumped
source/drain resistance, made continuous through threshold by a smooth
(soft-plus) inversion charge so that g_m has a realistic turn-on:

    I_D = beta * q(V_GS,int) * V_DS,int / (1 + theta_0 * q(V_GS,int))
    q(V)      = n*phi_t*ln(1 + exp((V - V_T)/(n*phi_t)))   -> V - V_T above V_T
    V_GS,int  = V_GS - I_D * R_s
    V_DS,int  = V_DS - I_D * (R_s + R_d)

beta = mu_0 C_ox W / L (A/V^2), theta_0 in 1/V, resistances in ohm.
The V_DS/2 term is omitted (V_DS << V_GS - V_T); the extraction routines
take V_DS so it can be put back when needed. Illustrative analytic model,
not measured data.

Key identity used by the Y-function: for I_D = beta V_gt V_DS/(1+theta V_gt),
g_m = beta V_DS/(1+theta V_gt)^2, so I_D^2/g_m = beta V_DS V_gt^2 and

    Y = I_D / sqrt(g_m) = sqrt(beta V_DS) * (V_GS - V_T)

independent of theta. To first order in small V_DS, lumped series
resistance enters exactly like mobility attenuation with
theta_eff = theta_0 + beta * (R_s + R_d).

Physics-based companions (added for the Transconductance page)
--------------------------------------------------------------
* id_linear_nonideal: Brews charge-sheet current (drift + diffusion, weak
  through strong inversion, from mosfet.id_charge_sheet) with
  mu = mu0/(1 + theta*max(V_GS,int - V_T, 0)) and self-consistent R_s per
  side; usable in linear and saturation.
* gm_over_id_ekv: EKV inversion-coefficient interpolation
  g_m/I_D = 2/(n phi_t (1 + sqrt(1 + 4 IC))).
Verified: weak-inversion g_m/I_D of the charge-sheet model within 8 % of
1/(m phi_t); ideal max-g_m V_T within 30 mV of the square-law V_T
(phi_0 = 2 phi_F + 6 phi_t); theta and R_s pull the max-g_m V_T down
(theta = 0.5/V: -106 mV; + 250 ohm*um per side: a further -9 mV) while the
constant-current V_T moves < 2 mV and the Y-function V_T stays within 8 mV.
"""
import numpy as np
from scipy.optimize import brentq

K_B_OVER_Q = 8.617333262e-5  # V/K


def inversion_drive(V_GS, V_T, n=1.3, T=300.0):
    """Smooth gate drive q (V): -> V_GS - V_T in strong inversion, exp tail below."""
    nphi = n * K_B_OVER_Q * T
    x = (np.asarray(V_GS, dtype=float) - V_T) / nphi
    return nphi * np.logaddexp(0.0, x)


def id_linear(V_GS, V_DS, V_T, beta, theta0=0.0, R_s=0.0, R_d=0.0, n=1.3, T=300.0):
    """Linear-region drain current (A) with mobility attenuation and series R.

    Solves the internal-node equations self-consistently at each bias point.
    """
    V_GS = np.atleast_1d(np.asarray(V_GS, dtype=float))
    out = np.empty_like(V_GS)

    def f_int(I, vg):
        q = inversion_drive(vg - I * R_s, V_T, n, T)
        return beta * q * (V_DS - I * (R_s + R_d)) / (1.0 + theta0 * q)

    i_max = V_DS / max(R_s + R_d, 1e-30) if (R_s + R_d) > 0 else None
    for k, vg in enumerate(V_GS):
        i0 = f_int(0.0, vg)
        if R_s == 0.0 and R_d == 0.0:
            out[k] = i0
            continue
        hi = min(i0, i_max) if i_max is not None else i0
        if hi <= 0.0:
            out[k] = 0.0
            continue
        out[k] = brentq(lambda I: I - f_int(I, vg), 0.0, hi, xtol=1e-18, rtol=1e-12)
    return out


def gm_numeric(V_GS, I_D):
    """Transconductance dI_D/dV_GS (S) by second-order finite differences."""
    return np.gradient(np.asarray(I_D, float), np.asarray(V_GS, float), edge_order=2)


def vt_constant_current(V_GS, I_D, I_crit):
    """Gate voltage where I_D crosses I_crit (log-linear interpolation).

    I_crit is usually a normalized target, e.g. 100 nA * W/L.
    """
    V_GS = np.asarray(V_GS, float)
    logI = np.log(np.clip(np.asarray(I_D, float), 1e-300, None))
    target = np.log(I_crit)
    idx = np.where((logI[:-1] < target) & (logI[1:] >= target))[0]
    if idx.size == 0:
        raise ValueError("I_crit not crossed in the sweep")
    i = idx[0]
    return V_GS[i] + (target - logI[i]) * (V_GS[i + 1] - V_GS[i]) / (logI[i + 1] - logI[i])


def vt_max_gm(V_GS, I_D, V_DS=0.0, subtract_half_vds=True):
    """Maximum-transconductance linear extrapolation (ELR).

    Returns (V_T, gm_max, V_GS_at_peak). The tangent at the g_m peak is
    extrapolated to I_D = 0; V_DS/2 is subtracted by convention when the
    linear-region law with the V_DS/2 term is assumed.
    """
    V_GS = np.asarray(V_GS, float)
    I_D = np.asarray(I_D, float)
    gm = gm_numeric(V_GS, I_D)
    k = int(np.argmax(gm))
    v_int = V_GS[k] - I_D[k] / gm[k]
    if subtract_half_vds:
        v_int -= 0.5 * V_DS
    return v_int, gm[k], V_GS[k]


def y_function(V_GS, I_D):
    """Y = I_D / sqrt(g_m) (A^0.5 V^0.5); NaN where g_m <= 0."""
    gm = gm_numeric(V_GS, I_D)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(gm > 0, np.asarray(I_D, float) / np.sqrt(gm), np.nan)


def y_function_extract(V_GS, I_D, V_DS, window):
    """Y-function extraction over a strong-inversion window (V_lo, V_hi).

    Fits Y = sqrt(beta V_DS)(V_GS - V_T) by least squares, then recovers
    theta by regressing beta V_DS V_gt / I_D = 1 + theta V_gt.
    Returns dict with V_T, beta, theta, slope, residual_rms (of Y fit).
    """
    V_GS = np.asarray(V_GS, float)
    I_D = np.asarray(I_D, float)
    Y = y_function(V_GS, I_D)
    m = (V_GS >= window[0]) & (V_GS <= window[1]) & np.isfinite(Y)
    slope, icpt = np.polyfit(V_GS[m], Y[m], 1)
    resid = Y[m] - (slope * V_GS[m] + icpt)
    V_T = -icpt / slope
    beta = slope**2 / V_DS
    V_gt = V_GS[m] - V_T
    lhs = beta * V_DS * V_gt / I_D[m]
    theta, c0 = np.polyfit(V_gt, lhs, 1)
    return {"V_T": V_T, "beta": beta, "theta": theta, "theta_fit_intercept": c0,
            "slope": slope, "residual_rms": float(np.sqrt(np.mean(resid**2)))}


def separate_theta(beta, theta_eff):
    """Split theta_eff = theta_0 + beta * R_sd over a gate-length array.

    Returns (theta_0 [1/V], R_sd [ohm], residual_rms).
    """
    beta = np.asarray(beta, float)
    theta_eff = np.asarray(theta_eff, float)
    R_sd, theta0 = np.polyfit(beta, theta_eff, 1)
    resid = theta_eff - (R_sd * beta + theta0)
    return theta0, R_sd, float(np.sqrt(np.mean(resid**2)))


# --------------------------------------------------------------------------
# Physics-based current model and g_m/I_D interpolation
# --------------------------------------------------------------------------
def id_linear_nonideal(V_GS, V_DS, N_A, Cox, mu0, W, L, V_FB=0.0,
                       theta=0.0, R_s=0.0, T=300.0):
    """Charge-sheet drain current (A) for each V_GS at fixed V_DS, with
    mobility degradation theta (1/V) and series resistance R_s (ohm per side),
    solved self-consistently (V_GS,int = V_GS - I R_s, V_DS,int = V_DS - 2 I R_s).
    Units: cm, F/cm^2, cm^2/Vs. Valid in weak, moderate and strong inversion,
    linear and saturation (no velocity saturation or short-channel effects)."""
    from .mosfet import id_charge_sheet, vt_uniform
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


def gm_over_id_ekv(IC, n, T=300.0):
    """EKV/inversion-coefficient g_m/I_D (1/V) in saturation.
    IC = I_D / I_spec, I_spec = 2 n mu Cox (W/L) phi_t^2."""
    IC = np.asarray(IC, float)
    phi_t = 8.617333262e-5 * T
    return 2.0 / (n * phi_t * (1.0 + np.sqrt(1.0 + 4.0 * IC)))
