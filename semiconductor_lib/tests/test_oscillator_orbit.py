import numpy as np
from semiconductor_lib import oscillator_orbit as oo
from semiconductor_lib import rf


def test_weakly_nonlinear_orbit_is_lc_circle():
    T, x, z, _ = oo.limit_cycle(0.05)
    assert abs(T - 2 * np.pi) / (2 * np.pi) < 2e-3      # omega0 = 1
    assert abs(np.max(x) - 2.0) < 5e-3                    # vdP amplitude 2
    assert abs(np.max(z) - 2.0) < 5e-3


def test_isf_sinusoidal_limit():
    ph, g, xm, T = oo.isf_by_impulse(0.05, n_phase=32)
    assert np.max(np.abs(g + np.sin(ph))) < 0.05          # Gamma = -sin(w0 tau)
    rms, dc = oo.isf_stats(g)
    assert abs(rms - 1 / np.sqrt(2)) < 5e-3
    assert abs(dc) < 5e-3                                 # odd-symmetric waveform


def test_isf_nonzero_at_peak_for_strong_nonlinearity():
    # at the voltage peak the kick is exactly normal to the orbit, yet the
    # phase still shifts: the phase projection is the Floquet adjoint (PPV),
    # not the orthogonal one
    ph, g, xm, T = oo.isf_by_impulse(1.0, n_phase=16)
    assert g[0] > 0.15


def test_amplitude_relaxation_rate_equals_eps():
    for eps in (0.05, 0.1, 0.2):
        assert abs(oo.amplitude_relaxation_rate(eps) - eps) / eps < 0.03


def test_hajimiri_lee_equals_leeson_F1_for_ideal_tank():
    kB, T = 1.380649e-23, 300.0
    f0, L, Q, V0 = 5e9, 1e-9, 15, 1.0
    C = 1 / ((2 * np.pi * f0) ** 2 * L)
    Rp = rf.tank_parallel_resistance(Q, f0, L)
    hl = oo.hajimiri_lee_phase_noise(1e6, 1 / np.sqrt(2), 4 * kB * T / Rp, C * V0)
    le = rf.leeson_phase_noise(1e6, f0, Q, V0 ** 2 / (2 * Rp), F=1, T=T)
    assert abs(hl - le) < 0.01
    assert abs(hl + 126.64) < 0.05


def test_lorentzian_limits():
    f0, c = 5e9, 8.67e-21
    far = oo.demir_lorentzian_L(1e6, f0, c)
    assert abs(far - 10 * np.log10(f0 ** 2 * c / 1e12)) < 1e-6
    # finite peak at the carrier, 1/(pi f0^2 c) in linear units
    peak = oo.demir_lorentzian_L(0.0, f0, c)
    assert abs(peak - 10 * np.log10(1 / (np.pi ** 2 * f0 ** 2 * c))) < 1e-9
    assert abs(oo.lorentzian_half_width(f0, c) - 0.681) < 0.01


def test_flicker_corner_scaling():
    assert abs(oo.isf_flicker_corner(1e6, 0.1, 1 / np.sqrt(2)) - 2e4) < 1e-6
    assert oo.isf_flicker_corner(1e6, 0.0, 0.7) == 0.0
