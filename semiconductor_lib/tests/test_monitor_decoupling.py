import numpy as np
from semiconductor_lib import monitor_decoupling as md

Z = [0.9, 0.1]
B = [-0.001, -0.005]   # 1/K


def test_roundtrip_exact():
    y = md.rs_shifts(0.01, 3.0, Z, B)
    r = md.decouple(y, Z, B)
    assert np.isclose(r["dose_err"], 0.01)
    assert np.isclose(r["dT"], 3.0)


def test_signs():
    # more dose -> lower Rs; hotter -> lower Rs
    y = md.rs_shifts(0.01, 0.0, Z, B)
    assert np.all(y < 0)
    y = md.rs_shifts(0.0, 2.0, Z, B)
    assert np.all(y < 0)


def test_similar_monitors_ill_conditioned():
    good = md.decouple([0, 0], Z, B, sigma_rs=0.003)
    bad = md.decouple([0, 0], [0.9, 0.85], [-0.001, -0.0012], sigma_rs=0.003)
    assert bad["cond"] > 5 * good["cond"]
    assert bad["sigma_dose"] > 3 * good["sigma_dose"]
    assert bad["sigma_T"] > 3 * good["sigma_T"]


def test_third_monitor_reduces_uncertainty():
    two = md.decouple([0, 0], Z, B, sigma_rs=0.003)
    three = md.decouple([0, 0, 0], Z + [0.85], B + [-0.0015], sigma_rs=0.003)
    assert three["sigma_dose"] <= two["sigma_dose"]
    assert three["sigma_T"] <= two["sigma_T"]


def test_solubility_beta_magnitude():
    b = md.solubility_beta(0.45, 1050)
    assert b < 0
    assert 0.002 < -b < 0.004   # ~0.3 %/K
