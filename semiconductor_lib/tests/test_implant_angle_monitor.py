import numpy as np
import pytest
from semiconductor_lib import implant_angle_cal as c


def test_pair_response_linear_small_and_cubic_error():
    w = 0.5
    inf, depth = c.pair_response(0.0, 0.5, 0.06, w)
    assert inf == pytest.approx(0.0, abs=1e-12)
    assert depth == pytest.approx(np.exp(-0.5), rel=1e-9)
    for t in (0.05, 0.1, 0.2):
        inf, _ = c.pair_response(t, 0.5, 0.06, w)
        rel = inf / t - 1
        assert rel == pytest.approx(-t * t / (3 * w * w), abs=0.25 * t * t / (3 * w * w) + 1e-4)
    # odd in theta0
    assert c.pair_response(-0.2)[0] == pytest.approx(-c.pair_response(0.2)[0])


def test_pair_folds_back_and_depth_flags_it():
    t = np.linspace(0, 2.5, 2501)
    inf, depth = c.pair_response(t)
    k = np.argmax(inf)
    assert 0.55 < t[k] < 0.7 and 0.34 < inf[k] < 0.37   # saturates near w
    big = c.pair_response(1.5)
    assert big[0] < 0.072          # inside 1-pair 3-sigma limits: looks in control
    assert big[1] < 0.15           # but the mean depth has collapsed
    assert np.all(np.diff(depth[t > 0.3]) < 0)   # depth falls monotonically


def test_reference_does_not_add_offset_noise_but_sets_depth_noise():
    rng = np.random.default_rng(1)
    S = c.max_slope()
    N, n = 20000, 2
    off_ref, off_raw, dep_ref, dep_raw = [], [], [], []
    for _ in range(N):
        run = 1 + 0.01 * rng.standard_normal()
        rm = c.vcurve_gaussian(np.full(n, -0.5)) * run * (1 + 0.0025 * rng.standard_normal(n))
        rp = c.vcurve_gaussian(np.full(n, 0.5)) * run * (1 + 0.0025 * rng.standard_normal(n))
        ref = run * (1 + 0.0025 * rng.standard_normal())
        off_ref.append(np.mean(c.shoulder_pair_offset(rm / ref, rp / ref, S)))
        off_raw.append(np.mean(c.shoulder_pair_offset(rm, rp, S)))
        dep_ref.append(1 - np.mean(np.r_[rm, rp]) / ref)
        dep_raw.append(1 - np.mean(np.r_[rm, rp]))
    a = c.monitor_noise(n_pairs=n, with_reference=True)
    b = c.monitor_noise(n_pairs=n, with_reference=False)
    assert np.std(off_ref) == pytest.approx(a['offset_sigma'], rel=0.05)
    assert np.std(off_raw) == pytest.approx(a['offset_sigma'], rel=0.05)
    assert np.std(dep_ref) == pytest.approx(a['depth_sigma'], rel=0.05)
    assert np.std(dep_raw) == pytest.approx(b['depth_sigma'], rel=0.05)
    assert np.mean(dep_ref) == pytest.approx(a['depth_signal'], rel=0.02)


def test_balanced_order_cancels_linear_drift():
    S = c.max_slope()
    seq = c.balanced_pair_order(4)
    assert len(seq) == 9 and seq[4] == (None, 0)
    g = 0.002  # fractional Rs drift per run position
    rs = {}
    for pos, (k, s) in enumerate(seq):
        if k is None:
            continue
        rs[(k, s)] = c.vcurve_gaussian(0.5 * s, 0.0) * (1 + g * pos)
    est = np.mean([c.shoulder_pair_offset(rs[(k, -1)], rs[(k, 1)], S) for k in range(4)])
    assert abs(est) < 1e-4
    # angle-ordered run (all + first, then all -) is biased by the same drift
    rs2 = {(k, 1): c.vcurve_gaussian(0.5, 0.0) * (1 + g * k) for k in range(4)}
    rs2.update({(k, -1): c.vcurve_gaussian(-0.5, 0.0) * (1 + g * (4 + k)) for k in range(4)})
    est2 = np.mean([c.shoulder_pair_offset(rs2[(k, -1)], rs2[(k, 1)], S) for k in range(4)])
    assert abs(est2) > 0.02


def test_per_wafer_miscut_correction():
    # each wafer's channel sits at tool error + its own in-plane miscut
    S = c.max_slope()
    tool = 0.06
    m_minus, m_plus = 0.08, -0.05
    # fixed +/-0.5 deg recipes: wafer angle from its own axis is theta - tool - m
    rm = c.vcurve_gaussian(-0.5, tool + m_minus)
    rp = c.vcurve_gaussian(+0.5, tool + m_plus)
    naive = c.shoulder_pair_offset(rm, rp, S)
    corr = c.pair_offset_corrected(rm, rp, S, r_minus=-m_minus, r_plus=-m_plus)
    assert abs(naive - tool) > 0.01
    assert corr == pytest.approx(tool, abs=2e-3)
    # compensated recipes: command +/-0.5 + m, residual r = 0
    rm = c.vcurve_gaussian(-0.5 + m_minus, tool + m_minus)
    rp = c.vcurve_gaussian(0.5 + m_plus, tool + m_plus)
    assert c.shoulder_pair_offset(rm, rp, S) == pytest.approx(tool, abs=2e-3)


def test_orthogonal_offset_reduces_depth():
    assert c.orthogonal_depth_factor(0.0) == 1.0
    assert c.orthogonal_depth_factor(0.2) == pytest.approx(np.exp(-0.08))
