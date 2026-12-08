import math

import numpy as np

from semiconductor_lib import implant_beam_stability as bs


def test_footprint_transfer_matches_direct_simulation():
    sigma_y, v, a = 0.2, 10.0, 0.05  # 2 mm footprint, 10 cm/s
    y = np.linspace(2.0, 8.0, 241)
    for f in (2.0, 5.0, 10.0):
        d = bs.simulate_single_pass_dose(f, a, sigma_y, v, y)
        ripple = 0.5 * (d.max() - d.min())
        expected = a * float(bs.footprint_transfer(f, sigma_y, v))
        assert abs(ripple - expected) < 0.03 * a + 0.02 * expected


def test_stripe_period_from_simulation():
    sigma_y, v, f = 0.2, 10.0, 5.0
    y = np.linspace(0.0, 10.0, 1001)
    d = bs.simulate_single_pass_dose(f, 0.05, sigma_y, v, y)
    spec = np.abs(np.fft.rfft(d - d.mean()))
    k = np.fft.rfftfreq(len(y), y[1] - y[0])
    assert abs(1.0 / k[np.argmax(spec)] - bs.stripe_period(v, f)) < 0.1


def test_limits():
    assert float(bs.footprint_transfer(0.0, 0.2, 10.0)) == 1.0
    assert float(bs.loop_residual(1e-6, 1.0)) < 1e-5      # slow drift corrected
    assert float(bs.loop_residual(1e3, 1.0)) > 0.999      # fast change not
    assert float(bs.loop_residual(5.0, 0.0)) == 1.0       # no feedback
    assert bs.pass_averaging(16) == 0.25
    assert bs.pass_averaging(16, coherent=True) == 1.0
    fc = bs.footprint_cutoff_hz(0.2, 10.0)
    assert abs(float(bs.footprint_transfer(fc, 0.2, 10.0)) - math.exp(-0.5)) < 1e-12


def test_ripple_has_band_maximum_with_feedback():
    f = np.logspace(-2, 2, 400)
    r = bs.dose_ripple(f, 0.02, 0.2, 10.0, f_c_hz=0.5)
    i = int(np.argmax(r))
    assert 0 < i < len(f) - 1
    assert 0.5 < f[i] < 10.0


def test_unseen_mean_error_formula_and_monte_carlo():
    s, tau = 0.02, 0.2
    assert abs(bs.unseen_mean_error_sigma(s, tau, 1e4) - s * math.sqrt(2 * tau / 1e4)) < 1e-6
    assert abs(bs.unseen_mean_error_sigma(s, tau, 1e-4) - s) < 1e-3 * s
    for T in (1.0, 10.0):
        mc = bs.simulate_unseen_mean_error(s, tau, T, n_wafers=3000)
        an = bs.unseen_mean_error_sigma(s, tau, T)
        assert abs(mc - an) / an < 0.08


def test_glitch_and_reciprocal_bias():
    assert bs.allowed_single_pass_dip(0.02, 10) == 0.2
    assert abs(bs.reciprocal_mean_bias(0.02) - 4e-4) < 1e-12
    rng = np.random.default_rng(1)
    d = 1.0 + 0.02 * rng.standard_normal(200000)
    assert abs(np.mean(1.0 / d) - 1.0 - 4e-4) < 1.5e-4
