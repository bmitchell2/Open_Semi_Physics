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
