"""
Beam-current stability and scan-dose coupling in scanned ion implanters.

How a time-varying beam current I(t) = I0 [1 + a(t)] becomes a dose pattern
on the wafer in a hybrid (beam fast-scan, wafer slow-scan) or ribbon-beam
implanter, and how much of it the dose-control loop and multiple passes
remove.

Model (illustrative, 1-D along the slow-scan direction y):

* The beam footprint in y is Gaussian with standard deviation sigma_y (cm),
  and the wafer moves under it at slow-scan velocity v (cm/s). A point on the
  wafer is exposed for a Gaussian time window of width sigma_t = sigma_y / v,
  so a sinusoidal current modulation at frequency f reaches the dose with
  amplitude factor  H_fp(f) = exp(-(2 pi f sigma_t)^2 / 2).
  The pattern appears as stripes with spatial period  lambda = v / f.
* A dose controller that measures the same current the wafer sees and
  adjusts scan speed with first-order bandwidth f_c leaves a high-pass
  residual  H_loop(f) = f / sqrt(f^2 + f_c^2).  With no feedback H_loop = 1.
* N passes whose modulation phase is uncorrelated from pass to pass reduce
  the RMS ripple by 1/sqrt(N). A modulation phase-locked to the scan adds
  coherently and is not reduced.

Wafer-mean error from fluctuations the dosimetry never sees (for example,
current changes while the beam is on the wafer that are not sampled at the
Faraday) is modelled as an Ornstein-Uhlenbeck process with RMS sigma_I and
correlation time tau_c, averaged over an implant time T.
"""
import math

import numpy as np


def stripe_period(v_cm_s, f_hz):
    """Spatial period (cm) of the stripe written by a modulation at f_hz."""
    return v_cm_s / f_hz


def footprint_transfer(f_hz, sigma_y_cm, v_cm_s):
    """Fraction of a current modulation at f_hz that survives the Gaussian
    exposure window sigma_t = sigma_y / v (single pass, no feedback)."""
    sigma_t = sigma_y_cm / v_cm_s
    f = np.asarray(f_hz, dtype=float)
    return np.exp(-0.5 * (2.0 * np.pi * f * sigma_t) ** 2)


def footprint_cutoff_hz(sigma_y_cm, v_cm_s):
    """Frequency at which footprint_transfer falls to exp(-1/2) (~0.61):
    f = 1 / (2 pi sigma_t)."""
    return v_cm_s / (2.0 * np.pi * sigma_y_cm)


def loop_residual(f_hz, f_c_hz):
    """Residual fraction left by a first-order dose-control loop of bandwidth
    f_c_hz. f_c_hz = 0 means no feedback (residual 1 at all f)."""
    f = np.asarray(f_hz, dtype=float)
    if f_c_hz <= 0:
        return np.ones_like(f)
    return f / np.sqrt(f ** 2 + f_c_hz ** 2)


def pass_averaging(n_passes, coherent=False):
    """RMS reduction from n_passes: 1/sqrt(N) for phase-random modulation,
    1 for modulation phase-locked to the scan."""
    return 1.0 if coherent else 1.0 / math.sqrt(n_passes)


def dose_ripple(f_hz, a, sigma_y_cm, v_cm_s, f_c_hz=0.0, n_passes=1,
                coherent=False):
    """Relative dose-ripple amplitude written into the wafer by a sinusoidal
    current modulation of relative amplitude a at f_hz."""
    return (a * footprint_transfer(f_hz, sigma_y_cm, v_cm_s)
            * loop_residual(f_hz, f_c_hz)
            * pass_averaging(n_passes, coherent))


def simulate_single_pass_dose(f_hz, a, sigma_y_cm, v_cm_s, y_cm, dt=None,
                              phase=0.0):
    """Direct numerical check: move a Gaussian footprint at constant v across
    positions y_cm with I(t) = 1 + a sin(2 pi f t + phase), integrate the
    dose at each y, and return dose normalised to its mean. The relative
    ripple amplitude should match footprint_transfer * a."""
    y = np.asarray(y_cm, dtype=float)
    sigma_t = sigma_y_cm / v_cm_s
    if dt is None:
        dt = min(sigma_t / 40.0, 1.0 / (40.0 * max(f_hz, 1e-9)))
    span = 6.0 * sigma_y_cm
    t = np.arange((y.min() - span) / v_cm_s, (y.max() + span) / v_cm_s, dt)
    current = 1.0 + a * np.sin(2.0 * np.pi * f_hz * t + phase)
    beam_y = v_cm_s * t
    dose = np.empty_like(y)
    for i, yi in enumerate(y):
        g = np.exp(-0.5 * ((yi - beam_y) / sigma_y_cm) ** 2)
        dose[i] = np.sum(current * g) * dt
    return dose / dose.mean()


def unseen_mean_error_sigma(sigma_I, tau_c_s, T_s):
    """RMS fractional error of the wafer-mean dose from an unmeasured
    fluctuation (Ornstein-Uhlenbeck, RMS sigma_I, correlation time tau_c)
    averaged over implant time T:
        sigma_I * sqrt( 2 (tau/T) [1 - (tau/T)(1 - exp(-T/tau))] ).
    Tends to sigma_I * sqrt(2 tau / T) for T >> tau and to sigma_I for
    T << tau."""
    r = tau_c_s / T_s
    return sigma_I * math.sqrt(2.0 * r * (1.0 - r * (1.0 - math.exp(-1.0 / r))))


def simulate_unseen_mean_error(sigma_I, tau_c_s, T_s, n_wafers=4000, dt=None,
                               seed=0):
    """Monte Carlo of unseen_mean_error_sigma: exact OU updates, returns the
    sample standard deviation of the per-wafer time-averaged fluctuation."""
    rng = np.random.default_rng(seed)
    if dt is None:
        dt = tau_c_s / 20.0
    n = int(round(T_s / dt))
    rho = math.exp(-dt / tau_c_s)
    s = math.sqrt(1.0 - rho ** 2)
    x = rng.standard_normal(n_wafers) * sigma_I
    acc = np.zeros(n_wafers)
    for _ in range(n):
        acc += x
        x = rho * x + s * sigma_I * rng.standard_normal(n_wafers)
    return float(np.std(acc / n))


def allowed_single_pass_dip(total_dip_limit, n_passes):
    """A transient (glitch) in one of N passes is diluted by N in the final
    dose, so the allowed single-pass dip is N times the total limit
    (Axcelis US 8,227,773 B2 logic)."""
    return total_dip_limit * n_passes


def reciprocal_mean_bias(sigma_rel):
    """Second-order bias of a 1/D quantity (sheet resistance) from a dose
    spread sigma_rel around a correct mean: E[1/D]/(1/D0) - 1 ~ sigma^2."""
    return sigma_rel ** 2
