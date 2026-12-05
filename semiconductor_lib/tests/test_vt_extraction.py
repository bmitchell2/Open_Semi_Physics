import numpy as np
from semiconductor_lib.vt_extraction import (
    id_linear_nonideal, gm_numeric, vt_max_gm, vt_constant_current, gm_over_id_ekv)
from semiconductor_lib.mosfet import cox_from_tox, vt_uniform, bulk_charge_factor_m
from semiconductor_lib.constants import thermal_voltage

NA, Cox, VFB, mu0, W, L = 3e17, cox_from_tox(2e-7), -1.0, 400.0, 10e-4, 1e-4
VG = np.linspace(-0.2, 1.5, 341)


def test_max_gm_matches_square_law_vt_ideal():
    I = id_linear_nonideal(VG, 0.05, NA, Cox, mu0, W, L, V_FB=VFB)
    vt, _, _ = vt_max_gm(VG, I, 0.05)
    assert abs(vt - vt_uniform(NA, Cox, V_FB=VFB, n_phit=6.0)) < 0.03


def test_series_resistance_shifts_elr_not_cc():
    I0 = id_linear_nonideal(VG, 0.05, NA, Cox, mu0, W, L, V_FB=VFB, theta=0.5)
    I1 = id_linear_nonideal(VG, 0.05, NA, Cox, mu0, W, L, V_FB=VFB, theta=0.5, R_s=50.0)
    v0, _, g0 = vt_max_gm(VG, I0, 0.05)
    v1, _, g1 = vt_max_gm(VG, I1, 0.05)
    # R_s acts as extra mobility degradation: sharper, earlier g_m peak and a
    # tangent that extrapolates to a LOWER V_T
    assert v1 < v0 - 0.005 and g1 < g0
    c0 = vt_constant_current(VG, I0, W, L)
    c1 = vt_constant_current(VG, I1, W, L)
    assert abs(c1 - c0) < 0.002


def test_mobility_degradation_creates_gm_peak():
    I = id_linear_nonideal(VG, 0.05, NA, Cox, mu0, W, L, V_FB=VFB, theta=0.8)
    gm = gm_numeric(VG, I)
    k = np.argmax(gm)
    assert 0 < k < len(VG) - 5 and gm[-1] < 0.8 * gm[k]


def test_weak_inversion_gm_over_id():
    vg = np.linspace(-0.3, 0.0, 61)
    I = id_linear_nonideal(vg, 1.0, NA, Cox, mu0, W, L, V_FB=VFB)
    gmid = gm_numeric(vg, I) / I
    m = bulk_charge_factor_m(NA, Cox)
    ref = 1 / (m * thermal_voltage())
    assert abs(np.median(gmid[5:-5]) / ref - 1) < 0.08


def test_ekv_limits():
    n, pt = 1.3, thermal_voltage()
    assert abs(gm_over_id_ekv(1e-6, n) * n * pt - 1) < 1e-3
    assert abs(gm_over_id_ekv(1e4, n) * n * pt * np.sqrt(1e4) - 1) < 0.02
