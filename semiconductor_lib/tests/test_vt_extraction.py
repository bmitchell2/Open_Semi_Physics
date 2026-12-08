import numpy as np
import pytest

from semiconductor_lib.vt_extraction import (
    id_linear, gm_numeric, vt_constant_current, vt_max_gm,
    y_function_extract, separate_theta,
)

VG = np.linspace(0.0, 1.2, 241)
VT, MU, COX, W = 0.40, 300.0, 1.57e-6, 1e-4   # V, cm2/Vs, F/cm2, cm (1 um)


def beta_of(L_nm):
    return MU * COX * W / (L_nm * 1e-7)


def test_y_function_cancels_theta():
    b = beta_of(100)
    I = id_linear(VG, 0.05, VT, b, theta0=0.5)
    r = y_function_extract(VG, I, 0.05, (0.7, 1.2))
    assert r["V_T"] == pytest.approx(VT, abs=1e-3)
    assert r["beta"] == pytest.approx(b, rel=5e-3)
    assert r["theta"] == pytest.approx(0.5, rel=2e-2)


def test_theta_eff_equals_theta0_plus_beta_rsd():
    b = beta_of(40)
    I = id_linear(VG, 0.025, VT, b, theta0=0.3, R_s=125.0, R_d=125.0)
    r = y_function_extract(VG, I, 0.025, (0.7, 1.2))
    assert r["theta"] == pytest.approx(0.3 + b * 250.0, rel=5e-2)
    assert r["V_T"] == pytest.approx(VT, abs=5e-3)


def test_no_degradation_gives_plateau_not_peak():
    I = id_linear(VG, 0.05, VT, beta_of(1000), theta0=0.0)
    gm = gm_numeric(VG, I)
    assert np.argmax(gm) >= len(VG) - 2          # no interior peak
    vt, _, _ = vt_max_gm(VG, I, 0.05, subtract_half_vds=False)
    assert vt == pytest.approx(VT, abs=2e-3)


def test_elr_error_grows_with_theta():
    b = beta_of(100)
    vts = [vt_max_gm(VG, id_linear(VG, 0.05, VT, b, theta0=t), 0.05, False)[0]
           for t in (0.1, 0.3, 1.0, 3.0)]
    assert all(np.diff(vts) < 0)                 # underestimate, growing
    assert vts[-1] < VT - 0.02


def test_constant_current_insensitive_to_rsd():
    b = beta_of(40)
    icrit = 1e-7 * 1.0 / 0.04                    # 100 nA * W/L
    v0 = vt_constant_current(VG, id_linear(VG, 0.05, VT, b, 0.3), icrit)
    v1 = vt_constant_current(VG, id_linear(VG, 0.05, VT, b, 0.3, 125.0, 125.0), icrit)
    assert abs(v1 - v0) < 2e-3


def test_separate_theta_recovers_rsd():
    L = np.array([1000, 300, 150, 80, 50, 40])
    betas, thetas = [], []
    for Ln in L:
        I = id_linear(VG, 0.025, VT, beta_of(Ln), 0.3, 125.0, 125.0)
        r = y_function_extract(VG, I, 0.025, (0.7, 1.2))
        betas.append(r["beta"]); thetas.append(r["theta"])
    th0, rsd, res = separate_theta(betas, thetas)
    assert rsd == pytest.approx(250.0, rel=6e-2)
    assert th0 == pytest.approx(0.3, abs=0.05)


# ---- charge-sheet model, g_m/I_D and method comparison ----
from semiconductor_lib.vt_extraction import id_linear_nonideal, gm_over_id_ekv, y_function_extract
from semiconductor_lib.mosfet import cox_from_tox, vt_uniform, bulk_charge_factor_m
from semiconductor_lib.constants import thermal_voltage

_NA, _COX, _VFB, _MU0, _W, _L = 3e17, cox_from_tox(2e-7), -1.0, 400.0, 10e-4, 1e-4
_VG = np.linspace(-0.2, 1.5, 341)


def test_cs_max_gm_matches_square_law_vt_ideal():
    I = id_linear_nonideal(_VG, 0.05, _NA, _COX, _MU0, _W, _L, V_FB=_VFB)
    vt = vt_max_gm(_VG, I, 0.05)[0]
    assert abs(vt - vt_uniform(_NA, _COX, V_FB=_VFB, n_phit=6.0)) < 0.03


def test_cs_rs_pulls_elr_down_cc_and_y_stable():
    I0 = id_linear_nonideal(_VG, 0.05, _NA, _COX, _MU0, _W, _L, V_FB=_VFB, theta=0.5)
    I1 = id_linear_nonideal(_VG, 0.05, _NA, _COX, _MU0, _W, _L, V_FB=_VFB, theta=0.5, R_s=50.0)
    v0, g0, _ = vt_max_gm(_VG, I0, 0.05)
    v1, g1, _ = vt_max_gm(_VG, I1, 0.05)
    assert v1 < v0 - 0.005 and g1 < g0
    ic = 1e-7 * _W / _L
    assert abs(vt_constant_current(_VG, I1, ic) - vt_constant_current(_VG, I0, ic)) < 0.002
    y0 = y_function_extract(_VG, I0, 0.05, (0.6, 1.3))["V_T"]
    y1 = y_function_extract(_VG, I1, 0.05, (0.6, 1.3))["V_T"]
    assert abs(y1 - y0) < 0.01


def test_cs_mobility_degradation_creates_gm_peak():
    I = id_linear_nonideal(_VG, 0.05, _NA, _COX, _MU0, _W, _L, V_FB=_VFB, theta=0.8)
    gm = gm_numeric(_VG, I)
    k = np.argmax(gm)
    assert 0 < k < len(_VG) - 5 and gm[-1] < 0.8 * gm[k]


def test_cs_weak_inversion_gm_over_id():
    vg = np.linspace(-0.3, 0.0, 61)
    I = id_linear_nonideal(vg, 1.0, _NA, _COX, _MU0, _W, _L, V_FB=_VFB)
    gmid = gm_numeric(vg, I) / I
    ref = 1 / (bulk_charge_factor_m(_NA, _COX) * thermal_voltage())
    assert abs(np.median(gmid[5:-5]) / ref - 1) < 0.08


def test_ekv_limits():
    n, pt = 1.3, thermal_voltage()
    assert abs(gm_over_id_ekv(1e-6, n) * n * pt - 1) < 1e-3
    assert abs(gm_over_id_ekv(1e4, n) * n * pt * np.sqrt(1e4) - 1) < 0.02
