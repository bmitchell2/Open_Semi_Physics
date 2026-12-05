"""
Device-to-circuit relations for analog building blocks: square-law
sensitivity of drain current to threshold shift, current-mirror copy
errors (systematic V_DS mismatch and random V_T mismatch), and intrinsic
gain. Long-channel square law throughout; see the Current Mirrors and
Channel-Length Modulation pages in Semiconductor Notes.
"""
import math


def square_law_current_ratio(vov, dvt):
    """I(V_T + dvt) / I(V_T) at fixed V_GS in the square law:
    ((vov - dvt) / vov)**2. vov = V_GS - V_T (V), dvt (V).
    Returns 0 if the shifted device is below threshold."""
    if vov <= 0:
        raise ValueError("overdrive must be positive")
    return max(vov - dvt, 0.0) ** 2 / vov ** 2


def mirror_ratio_clm(lam, v_out, v_gs, wl_ratio=1.0):
    """Simple-mirror I_OUT/I_REF with channel-length modulation:
    wl_ratio * (1 + lam*V_OUT) / (1 + lam*V_GS). lam in 1/V; the
    diode-connected reference device sits at V_DS = V_GS."""
    return wl_ratio * (1.0 + lam * v_out) / (1.0 + lam * v_gs)


def pelgrom_sigma_dvt(avt_mv_um, w_um, l_um):
    """Pair threshold mismatch sigma(dV_T) = A_VT / sqrt(W L), in mV."""
    return avt_mv_um / math.sqrt(w_um * l_um)


def mirror_current_mismatch_sigma(avt_mv_um, w_um, l_um, vov):
    """Relative copy-error sigma(dI/I) from V_T mismatch only, strong
    inversion: (g_m/I_D) * sigma(dV_T) with g_m/I_D = 2/vov. Returns a
    fraction (0.015 = 1.5%). Beta mismatch is neglected."""
    return (2.0 / vov) * pelgrom_sigma_dvt(avt_mv_um, w_um, l_um) * 1e-3


def intrinsic_gain(gm, gds):
    """A_i = g_m / g_ds = g_m * r_o (dimensionless)."""
    return gm / gds
