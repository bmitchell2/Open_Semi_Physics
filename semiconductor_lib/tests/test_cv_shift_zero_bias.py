import numpy as np
import pytest

from semiconductor_lib.mos_zero_bias import zero_bias_point, body_bias_for_vt_shift
from semiconductor_lib import spice_cv


def test_zero_bias_is_weak_inversion_1e17_5nm():
    r = zero_bias_point(1e17, 5e-7)
    assert r["VFB"] == pytest.approx(-0.977, abs=5e-3)
    assert r["VT"] == pytest.approx(0.098, abs=5e-3)
    assert r["psi_s"] == pytest.approx(0.752, abs=5e-3)
    assert r["regime"] == "weak inversion"
    # potentials add up to the contact potential
    assert r["psi_s"] + r["V_ox"] == pytest.approx(-r["VFB"], rel=1e-9)
    # gate charge balances depletion charge (inversion charge negligible)
    assert r["Q_gate"] == pytest.approx(r["Q_dep"], rel=0.03)
    assert 0.9 < r["W"] / r["W_dmax"] < 1.0


def test_zero_bias_1e18_2nm():
    r = zero_bias_point(1e18, 2e-7)
    assert r["VT"] == pytest.approx(0.242, abs=5e-3)
    assert r["E_ox"] / 1e6 == pytest.approx(1.42, abs=0.03)  # MV/cm
    assert r["decades_below_VT"] == pytest.approx(3.4, abs=0.2)
    assert r["regime"] == "weak inversion"


def test_lighter_doping_gives_depletion_mode():
    # at 1e16 the same n+ poly stack is already inverted past VT at 0 V
    r = zero_bias_point(1e16, 5e-7)
    assert r["VT"] < 0


def test_body_bias_for_large_vt_shift_is_implausible():
    vsb = body_bias_for_vt_shift(3.5, 0.5, 0.9)
    assert vsb == pytest.approx(62.3, abs=0.2)
    assert body_bias_for_vt_shift(0.0, 0.5, 0.9) == pytest.approx(0.0, abs=1e-12)


needs_ngspice = pytest.mark.skipif(not spice_cv.ngspice_available(),
                                   reason="ngspice not installed")


@needs_ngspice
def test_tied_node_bias_is_pure_translation():
    vg = np.linspace(-1.0, 2.0, 16)
    c0 = spice_cv.bsim4_moscap_cv(vg - 1.0, vb=0.0)
    c1 = spice_cv.bsim4_moscap_cv(vg, vb=1.0)
    assert np.max(np.abs(c1 / c0 - 1)) < 1e-6


@needs_ngspice
def test_noff_stretches_but_does_not_shift_plateau():
    vg = np.linspace(-2.0, 3.0, 51)
    cb = spice_cv.bsim4_moscap_cv(vg)
    cn = spice_cv.bsim4_moscap_cv(vg, extra="noff=10")
    vb_ = spice_cv.transition_voltage(vg, cb)
    vn_ = spice_cv.transition_voltage(vg, cn)
    assert vn_ - vb_ > 0.4          # transition clearly stretched
    assert vn_ - vb_ < 1.5          # but by under ~1 V, not several volts
    assert cn[-1] == pytest.approx(cb[-1], rel=0.01)   # same plateau
    # plateau is close to Cox*A (no overlap caps in this card)
    cox_area = 3.9 * 8.854e-12 / 2e-9 * 1e-10
    assert 0.9 < cb[-1] / cox_area < 1.0
