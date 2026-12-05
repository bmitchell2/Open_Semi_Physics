import math
import pytest
from semiconductor_lib import analog


def test_square_law_vt_shift_example():
    # 200 mV overdrive, V_T 30 mV high -> 0.7225 (27.75% drop)
    r = analog.square_law_current_ratio(0.2, 0.03)
    assert r == pytest.approx(0.7225)
    assert analog.square_law_current_ratio(0.2, 0.0) == 1.0
    assert analog.square_law_current_ratio(0.2, 0.3) == 0.0
    # negative shift raises current
    assert analog.square_law_current_ratio(0.2, -0.03) > 1.0


def test_mirror_clm_error():
    r = analog.mirror_ratio_clm(0.05, 1.5, 0.7)
    assert r == pytest.approx(1.075 / 1.035)
    # equal drain voltages -> exact copy; ratio scales with W/L
    assert analog.mirror_ratio_clm(0.05, 0.7, 0.7) == pytest.approx(1.0)
    assert analog.mirror_ratio_clm(0.05, 0.7, 0.7, 2.0) == pytest.approx(2.0)
    assert analog.mirror_ratio_clm(0.0, 3.0, 0.7) == pytest.approx(1.0)


def test_pelgrom_and_mirror_mismatch():
    assert analog.pelgrom_sigma_dvt(3.0, 2, 2) == pytest.approx(1.5)
    s4 = analog.mirror_current_mismatch_sigma(3.0, 2, 2, 0.2)
    s16 = analog.mirror_current_mismatch_sigma(3.0, 4, 4, 0.2)
    assert s4 == pytest.approx(0.015)
    assert s16 == pytest.approx(s4 / 2)          # 4x area halves error
    # higher overdrive lowers g_m/I_D and the copy error
    assert analog.mirror_current_mismatch_sigma(3.0, 2, 2, 0.4) == pytest.approx(s4 / 2)


def test_intrinsic_gain():
    assert analog.intrinsic_gain(1e-3, 1 / 100e3) == pytest.approx(100)
    assert analog.intrinsic_gain(1e-3, 2 / 100e3) == pytest.approx(50)
