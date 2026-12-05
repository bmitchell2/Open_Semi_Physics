"""Physics checks for kp_strain: Luttinger-Kohn/Bir-Pikus holes, Delta-valley
shifts and shear masses, stress-to-strain conversion, valley quantization."""
import numpy as np
import pytest

from semiconductor_lib import kp_strain as kp


def test_unstrained_hole_masses_match_luttinger_analytic():
    ref = kp.luttinger_masses()
    for d in ("100", "110", "111"):
        for band in (0, 1):
            m = kp.hole_mass(kp.DIRECTIONS[d], band, dE=1e-4)
            assert m == pytest.approx(ref[d][band], rel=2e-3)
    # textbook magnitudes: heavy 0.28 / 0.57 / 0.72, light 0.20 / 0.15 / 0.14
    assert ref["100"][0] == pytest.approx(0.277, abs=0.002)
    assert ref["111"][0] == pytest.approx(0.718, abs=0.002)
    assert ref["111"][1] == pytest.approx(0.139, abs=0.002)


def test_cubic_symmetry_and_degeneracy_at_gamma():
    e1 = kp.hole_bands(1.0, 0, 0)[0]
    assert e1 == pytest.approx(kp.hole_bands(0, 0, 1.0)[0])
    assert e1 == pytest.approx(kp.hole_bands(0, -1.0, 0)[0])
    top, second = kp.hole_bands(0, 0, 0)
    assert top == pytest.approx(second, abs=1e-12)
    # both bands curve downward (holes have positive mass)
    assert kp.hole_bands(0.5, 0.2, 0.1)[0] < 0


def test_stress_to_strain_and_poisson_ratio():
    e = kp.strain_tensor("biax001", 1.0)
    assert e["zz"] / e["xx"] == pytest.approx(-2 * 63.9 / 165.7, rel=0.02)  # -2 c12/c11
    e = kp.strain_tensor("110", 1.0)
    assert e["xy"] == pytest.approx(kp.S44 / 4)
    assert e["xx"] == pytest.approx(e["yy"])
    assert kp.strain_tensor("100", 1.0)["xy"] == 0.0


def test_sige_valley_splitting_magnitude():
    # Si on relaxed Si0.8Ge0.2: Delta2 below Delta4 by ~0.12-0.13 eV (~0.6 eV per unit x)
    v = kp.valleys(kp.biaxial_strain_on_sige(0.2))
    split = v[0]["E"] - v[2]["E"]
    assert 0.11 < split < 0.14
    assert v[0]["E"] == pytest.approx(v[1]["E"])
    # biaxial tension puts a light-hole-like band on top (HH fraction ~0)
    dE, hh = kp.gamma_splitting(kp.biaxial_strain_on_sige(0.2))
    assert hh == pytest.approx(0.0, abs=1e-9)
    assert dE > 0.05


def test_uniaxial_110_signs():
    # tension lowers the out-of-plane [001] valley; compression raises it
    vt = kp.valleys(kp.strain_tensor("110", 1.0))
    vc = kp.valleys(kp.strain_tensor("110", -1.0))
    assert vt[2]["E"] < vt[0]["E"]
    assert vc[2]["E"] > vc[0]["E"]
    # tension: [001] valley lighter along [110], heavier along [-110] (Sverdlov eqs. 11-12)
    m110, m1m10 = kp.transverse_masses_110(kp.strain_tensor("110", 1.0))
    assert m110 < kp.MT < m1m10
    eta = kp.valleys(kp.strain_tensor("110", 1.0))[2]["eta"]
    assert m110 == pytest.approx(kp.MT / (1 + eta * kp.MT * kp.MINV), rel=1e-9)
    assert 0.16 < m110 < 0.18      # ~10% drop at 1 GPa


def test_pmos_stress_makes_top_band_light_along_110():
    eps = kp.strain_tensor("110", -1.5)
    m_along = kp.hole_mass(kp.DIRECTIONS["110"], 0, 0.025, eps)
    m_across = kp.hole_mass(kp.DIRECTIONS["-110"], 0, 0.025, eps)
    m_unstr = kp.hole_mass(kp.DIRECTIONS["110"], 0, 0.025)
    assert m_along < 0.6 * m_unstr
    assert m_across > 2 * m_along
    # sign check: tension along [110] does the opposite (heavy along [110])
    eps_t = kp.strain_tensor("110", +1.5)
    assert kp.hole_mass(kp.DIRECTIONS["110"], 0, 0.025, eps_t) > m_along


def test_gamma_splitting_linear_in_small_stress():
    a = kp.gamma_splitting(kp.strain_tensor("110", -0.2))[0]
    b = kp.gamma_splitting(kp.strain_tensor("110", -0.4))[0]
    assert b == pytest.approx(2 * a, rel=1e-9)


def test_quantization_masses_stern_howard():
    assert sorted(kp.quantization_masses("001")) == pytest.approx([0.19, 0.19, 0.916], abs=1e-3)
    assert sorted(kp.quantization_masses("110")) == pytest.approx([0.19, 0.315, 0.315], abs=2e-3)
    assert kp.quantization_masses("111") == pytest.approx([0.258] * 3, abs=2e-3)


def test_inversion_layer_trends():
    bulk = kp.inversion_layer(kp.ZERO, "001", (1, 0, 0), F_MVcm=0)
    assert bulk["m_transport"] == pytest.approx(3 / (1 / kp.ML + 2 / kp.MT), rel=1e-6)
    inv = kp.inversion_layer(kp.ZERO, "001", (1, 1, 0), F_MVcm=0.5)
    pops = [r["pop"] for r in inv["rows"]]
    assert pops[2] > 0.7                       # Delta2 dominates on (001)
    assert inv["m_transport"] < bulk["m_transport"]
    t = kp.inversion_layer(kp.strain_tensor("110", 1.0), "001", (1, 1, 0), F_MVcm=0.5)
    assert t["m_transport"] < inv["m_transport"]
    # first-subband energy magnitude: ~0.1 eV for mz = 0.916 at 0.5 MV/cm
    assert 0.08 < inv["rows"][2]["E0"] < 0.13
    with pytest.raises(ValueError):
        kp.inversion_layer(kp.ZERO, "001", (0, 0, 1))
