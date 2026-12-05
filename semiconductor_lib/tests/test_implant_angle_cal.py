import numpy as np
import pytest
from semiconductor_lib import implant_angle_cal as c


def test_parabola_sigma_matches_monte_carlo():
    # pure parabola data: analytic vertex sigma should match MC within 10%
    rng = np.random.default_rng(0)
    t = np.linspace(-1, 1, 9)
    a, sig, x0 = 0.05, 0.0025, 0.05
    est = []
    for _ in range(4000):
        y = 1 + a * (t - x0) ** 2 + sig * rng.standard_normal(t.size)
        est.append(c.fit_quadratic_center(t, y)[0])
    sd = np.std(est)
    an = c.parabola_center_sigma(sig, a, t)
    assert abs(sd / an - 1) < 0.10
    assert abs(np.mean(est) - x0) < 0.2 * an


def test_fit_quadratic_reported_sigma_consistent():
    t = np.linspace(-1, 1, 9)
    y = 1 + 0.05 * (t - 0.1) ** 2
    x0, s = c.fit_quadratic_center(t, y, sigma=0.0025)
    assert x0 == pytest.approx(0.1, abs=1e-9)
    assert s == pytest.approx(c.parabola_center_sigma(0.0025, 0.05, t), rel=0.15)


def test_gaussian_fit_recovers_center():
    t = np.linspace(-2, 2, 9)
    y = c.vcurve_gaussian(t, 0.07)
    x0, _, p = c.fit_gaussian_center(t, y)
    assert x0 == pytest.approx(0.07, abs=1e-6)


def test_slope_peaks_at_w_and_vanishes_at_bottom():
    w = 0.5
    th = np.linspace(-3, 3, 6001)
    s = c.vcurve_slope(th, w=w)
    assert th[np.argmax(s)] == pytest.approx(w, abs=2e-3)
    assert s.max() == pytest.approx(c.max_slope(w=w), rel=1e-6)
    assert c.vcurve_slope(0.0, w=w) == 0.0
    # far from the channel (random orientation) the curve is flat
    assert abs(c.vcurve_slope(7.0, w=w)) < 1e-30


def test_shoulder_pair_recovers_offset_and_cancels_dose():
    S = c.max_slope()
    for true in (-0.05, 0.0, 0.08):
        rm, rp = c.vcurve_gaussian([-0.5, 0.5], true)
        assert c.shoulder_pair_offset(rm, rp, S) == pytest.approx(true, abs=2e-3)
        # 1% common dose drift changes the estimate by ~1%, not by the
        # full 1% of Rs divided by the slope
        est = c.shoulder_pair_offset(1.01 * rm, 1.01 * rp, S)
        assert est == pytest.approx(true, abs=2e-3 + 0.02 * abs(true))


def test_rotation_split():
    tool, miscut = 0.12, -0.3
    assert c.rotation_pair_split(tool + miscut, tool - miscut) == pytest.approx((tool, miscut))


def test_ordered_drift_biases_and_randomization_removes_it():
    rng = np.random.default_rng(3)
    t = np.linspace(-0.5, 0.5, 9)
    ordered, rand = [], []
    for _ in range(1500):
        y = c.simulate_sweep(t, 0.0, 0.0025, drift_total=0.01, rng=rng)
        ordered.append(c.fit_quadratic_center(t, y)[0])
        y = c.simulate_sweep(t, 0.0, 0.0025, drift_total=0.01,
                             order=rng.permutation(9), rng=rng)
        rand.append(c.fit_quadratic_center(t, y)[0])
    assert abs(np.mean(ordered)) > 0.04          # drift masquerades as offset
    assert abs(np.mean(rand)) < 0.01
