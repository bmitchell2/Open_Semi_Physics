"""Fresnel / thin-film reflectance and recipe-level stitch trends."""
import numpy as np
import pytest
from semiconductor_lib import fresnel as o
from semiconductor_lib import stitch_recipe as ls


def test_normal_incidence_reflectance():
    Rs, Rp = o.fresnel_reflectance(3.42, 0.0)
    assert Rs == pytest.approx(((3.42 - 1) / 4.42) ** 2, rel=1e-12)
    assert Rp == pytest.approx(Rs, rel=1e-12)


def test_brewster_zero_for_real_index_and_rs_positive():
    n = 3.42
    tb = np.radians(o.brewster_angle_deg(n))
    Rs, Rp = o.fresnel_reflectance(n, tb)
    assert Rp < 1e-20
    assert Rs > 0.7          # s-light still reflects strongly (~71 %)
    # reflected and refracted rays are perpendicular at Brewster
    tt = np.arcsin(np.sin(tb) / n)
    assert np.degrees(tb + tt) == pytest.approx(90.0, abs=1e-9)


def test_absorbing_medium_has_nonzero_minimum():
    th = np.radians(np.linspace(60, 85, 5001))
    Rp_weak = o.fresnel_reflectance(3.65 + 0.0046j, th)[1].min()
    Rp_strong = o.fresnel_reflectance(3.5 + 1.0j, th)[1].min()
    assert Rp_weak < 1e-5            # Si at 850 nm: still essentially zero
    assert 0.01 < Rp_strong < 0.03   # k = 1: shallow minimum


def test_energy_conservation_lossless_interface():
    th = np.radians(40)
    rs, rp, ts, tp = o.fresnel_coefficients(1.0, 2.0, th)
    tt = np.arcsin(np.sin(th) / 2.0)
    f = 2.0 * np.cos(tt) / np.cos(th)
    assert abs(rs) ** 2 + f * abs(ts) ** 2 == pytest.approx(1.0, rel=1e-12)
    assert abs(rp) ** 2 + f * abs(tp) ** 2 == pytest.approx(1.0, rel=1e-12)


def test_film_limits_and_quarter_wave_ar():
    ns, lam = 3.42, 10.6
    assert o.film_reflectance(2.0, 0.0, ns, lam, 0.3, "s") == pytest.approx(
        o.fresnel_reflectance(ns, 0.3)[0], rel=1e-12)
    nf = np.sqrt(ns)
    d = lam / (4 * nf)
    assert o.film_reflectance(nf, d, ns, lam, 0.0, "s") < 1e-20
    # lossless film on lossless substrate: R between 0 and 1
    R = o.film_reflectance(2.0, np.linspace(0, 3, 300), ns, lam, 1.2, "p")
    assert np.all((R >= 0) & (R <= 1))


def test_photon_energy():
    assert o.photon_energy_ev(10.6) == pytest.approx(0.117, abs=1e-3)
    assert o.photon_energy_ev(0.85) == pytest.approx(1.459, abs=2e-3)


def test_stitch_grows_as_peak_drops_and_falls_with_more_passes():
    pp_cold, _ = ls.stitch_pp_rms(x1=ls.x1_for_peak_shift(-10))
    pp_ref, _ = ls.stitch_pp_rms()
    pp_hot, _ = ls.stitch_pp_rms(x1=ls.x1_for_peak_shift(+100))
    assert pp_cold > pp_ref > pp_hot
    assert 1.05 < pp_cold / pp_ref < 1.15    # ~10 % for a 10 K drop
    pp = [ls.stitch_pp_rms(pitch=7.6 / n, n_periods=40 * n)[0] for n in (2, 3, 4)]
    assert pp[0] > pp[1] > pp[2] > 0


def test_narrow_beam_widens_strip_wide_beam_fills_it():
    pp_n, rms_n = ls.stitch_pp_rms(W=7.2)
    pp_0, rms_0 = ls.stitch_pp_rms(W=7.6)
    pp_w, rms_w = ls.stitch_pp_rms(W=8.0)
    assert pp_n == pytest.approx(pp_0, rel=0.02)   # depth unchanged
    assert rms_n > rms_0 > rms_w                   # area of the strip
    assert pp_w < pp_0
