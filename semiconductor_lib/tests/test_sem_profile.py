import numpy as np
import pytest

from semiconductor_lib import sem_profile as sp


def test_vertical_wall_geometry():
    # Vertical wall: no footprint offset, projected width = H sin(phi)
    assert sp.footprint_offset(1000.0, 90.0) == pytest.approx(0.0, abs=1e-9)
    assert sp.projected_sidewall_width(1000.0, 90.0, 10.0) == pytest.approx(1000 * np.sin(np.radians(10)))
    assert sp.projected_sidewall_width(1000.0, 90.0, 0.0) == pytest.approx(0.0, abs=1e-9)


def test_signs_tapered_vs_reentrant():
    # Tapered: base wider (positive offset); re-entrant: base narrower (negative)
    assert sp.footprint_offset(1000.0, 85.0) > 0
    assert sp.footprint_offset(1000.0, 95.0) < 0
    assert sp.bottom_cd(400.0, 1000.0, 95.0) < 400.0
    # Top-down, a tapered wall is visible and a re-entrant wall is hidden
    assert sp.projected_sidewall_width(1000.0, 85.0, 0.0) > 0
    assert sp.projected_sidewall_width(1000.0, 95.0, 0.0) < 0


def test_visibility_threshold():
    # Re-entrant wall becomes visible exactly when tilt exceeds alpha - 90
    for swa in (92.0, 95.0, 100.0):
        phi_min = sp.min_tilt_to_see_sidewall(swa)
        assert phi_min == pytest.approx(swa - 90.0)
        assert sp.projected_sidewall_width(1.0, swa, phi_min) == pytest.approx(0.0, abs=1e-12)
        assert sp.projected_sidewall_width(1.0, swa, phi_min + 1) > 0
        assert sp.projected_sidewall_width(1.0, swa, phi_min - 1) < 0
    assert sp.min_tilt_to_see_sidewall(85.0) == 0.0


def test_width_monotonic_in_tilt():
    phis = np.linspace(0, 15, 31)
    w = sp.projected_sidewall_width(1000.0, 93.0, phis)
    assert np.all(np.diff(w) > 0)


def test_two_tilt_reconstruction_roundtrip():
    for H, swa in [(1200.0, 93.0), (80.0, 87.5), (500.0, 90.0)]:
        p1, p2 = 8.0, 15.0
        w1 = sp.projected_sidewall_width(H, swa, p1)
        w2 = sp.projected_sidewall_width(H, swa, p2)
        H_r, swa_r = sp.reconstruct_from_two_tilts(w1, p1, w2, p2)
        assert H_r == pytest.approx(H, rel=1e-9)
        assert swa_r == pytest.approx(swa, abs=1e-9)


def test_kanaya_okayama_silicon_reference():
    # KO range in Si at 10 keV is ~1.5 um (standard textbook value)
    r = sp.kanaya_okayama_range_um(10.0, 28.09, 14, 2.33)
    assert r == pytest.approx(1.5, rel=0.05)
    # Scaling exponent 1.67
    r2 = sp.kanaya_okayama_range_um(20.0, 28.09, 14, 2.33)
    assert r2 / r == pytest.approx(2 ** 1.67, rel=1e-9)


def test_resist_range_and_inverse():
    # Low-voltage CD-SEM (~0.5-1 keV) penetrates only tens of nm of resist
    assert sp.resist_range_um(1.0) < 0.1
    for t in (0.2, 1.2, 3.0):
        e = sp.energy_for_range_keV(t)
        assert sp.resist_range_um(e) == pytest.approx(t, rel=1e-9)
    # Resist (light, low density) has a longer range than Si at equal energy
    assert sp.resist_range_um(10.0) > sp.kanaya_okayama_range_um(10.0, 28.09, 14, 2.33)


def test_base_stress_amplification():
    assert sp.base_stress_amplification(400.0, 400.0) == pytest.approx(1.0)
    assert sp.base_stress_amplification(400.0, 200.0) == pytest.approx(4.0)
