import numpy as np
import pytest
from semiconductor_lib import implant_bca as bca
from semiconductor_lib import implant_mobility as im
from semiconductor_lib.scattering import caughey_thomas, CT_HOLES


def test_range_table_against_trim_100keV():
    # TRIM-95: Rp ~ 306 nm, dRp ~ 66.7 nm (quoted in US 6,346,458)
    r, s, _, _ = im.boron_moments(100)
    assert r == pytest.approx(306, rel=0.03)
    assert s == pytest.approx(66.7, rel=0.08)


def test_mobility_fits_agree():
    N = np.logspace(15, 20, 40)
    ref = im.mobility_masetti(N)
    assert np.all(abs(caughey_thomas(N, 300.0, CT_HOLES) / ref - 1) < 0.06)
    assert np.all(abs(im.mobility_nist(N) / ref - 1) < 0.12)
    assert np.all(abs(im.mobility_arora(N) / ref - 1) < 0.14)


@pytest.mark.parametrize("shape", ["pearson", "gaussian"])
def test_dose_conserved(shape):
    for E in (10, 100, 1000):
        x, c = im.implant_profile(E, 3e13, shape)
        assert im._trapz(c, x) * 1e-7 == pytest.approx(3e13, rel=1e-6)


def test_gaussian_collapses_on_dose_over_straggle():
    s20 = im.boron_moments(20)[1]
    mu = [im.average_mobility(E, 1e13 * im.boron_moments(E)[1] / s20,
                              shape="gaussian") for E in (20, 100, 1000)]
    assert np.ptp(mu) / np.mean(mu) < 0.02


@pytest.mark.parametrize("E", [50, 500])
def test_pearson_matches_monte_carlo_shape(E):
    # Monte Carlo depths rescaled to the tabulated straggle
    z = bca.run(5, 11.009, E * 1e3, [(None, bca.SI)], n=5000, tilt_deg=7)
    z = z[~np.isnan(z)]
    q = (z - z.mean()) / z.std() * im.boron_moments(E)[1]
    h, ed = np.histogram(q, bins=40, density=True)
    for D in (1e13, 1e14):
        n = D * h * 1e7
        w = n * np.diff(ed)
        mc = np.sum(w * im.mobility_masetti(n)) / np.sum(w)
        assert im.average_mobility(E, D) == pytest.approx(mc, rel=0.03)


def test_map_matches_scalar_and_rs():
    M = im.mobility_map([30, 300], [1e13, 1e14])
    assert M[1, 0] == pytest.approx(im.average_mobility(30, 1e14), rel=1e-9)
    assert im.sheet_resistance(100, 1e14) == pytest.approx(600, rel=0.03)


def test_sensitivity_and_ridge():
    D = np.logspace(12, 15, 121)
    m = im.dose_exponent(im.mobility_map([100.0], D), D)[:, 0]
    assert 0.34 < m.max() < 0.38
    # a real 10x step loses ~55%, not the ~83% of the log-slope per decade
    loss = [1 - im.average_mobility(100, d * 10 ** .5)
            / im.average_mobility(100, d / 10 ** .5) for d in np.logspace(13, 14, 11)]
    assert 0.50 < max(loss) < 0.58
    ridge = [im.steepest_dose([100.0], k)[0] for k in im.MOBILITY_MODELS]
    assert 2.0e13 < min(ridge) and max(ridge) < 4.2e13


def test_rs_sensitivities_match_direct_differences():
    E, D = np.logspace(1, 3, 81), np.logspace(12, 15, 121)
    S = im.rs_sensitivities(E, D)
    h = 0.01
    for i, j in ((60, 40), (80, 20), (30, 60)):
        e, d = E[j], D[i]
        rs = lambda a, b: np.log(im.sheet_resistance(a, b))
        dose = -(rs(e, d * (1 + h)) - rs(e, d * (1 - h))) / (2 * h)
        en = -(rs(e * (1 + h), d) - rs(e * (1 - h), d)) / (2 * h)
        assert S["dose"][i, j] == pytest.approx(dose, abs=0.004)
        assert S["energy"][i, j] == pytest.approx(en, abs=0.004)
        # stretch the profile about its peak at fixed dose
        x, c = im.implant_profile(e, d)
        ln = lambda k: -np.log(im._trapz(c * im.mobility_masetti(c / k), x))
        assert S["width"][i, j] == pytest.approx(-(ln(1 + h) - ln(1 - h)) / (2 * h), abs=0.004)
