"""
Implanter beam-angle calibration from channeling V-curves.

Backs the Semiconductor Notes page "Implant Beam-Angle Calibration with
Channeling V-Curves".

A V-curve is sheet resistance (or thermal-wave signal) measured on bare
crystalline monitors implanted at a series of tilts around a known
channel. Its minimum marks true beam-to-crystal alignment. This module
gives:

* ``vcurve_gaussian`` - an illustrative symmetric dip model,
      Rs(theta) = R_r * (1 - D * exp(-(theta - theta0)^2 / (2 w^2)))
  It is a shape model for designing experiments, not a physical
  channeling calculation; real curves can be non-Gaussian or W-shaped.
* ``fit_quadratic_center`` - least-squares parabola fit and the standard
  error of its vertex (covariance propagation).
* ``fit_gaussian_center`` - least-squares fit of the dip model.
* ``parabola_center_sigma`` - analytic standard error of the vertex for a
  sweep centred on the minimum:
      sigma_theta0 ~= sigma_R / (2 a sqrt(sum (theta_i - theta_bar)^2))
  where Rs = a (theta - theta0)^2 + c near the bottom. Valid when the
  offset is small compared with the sweep span.
* ``shoulder_pair_offset`` - two-wafer differential estimate from
  implants at commanded +theta_s and -theta_s on the steep flanks:
      theta0 = (Rs(-theta_s) - Rs(+theta_s)) / (2 S)
  with S = dRs/dtheta on the right-hand flank (positive). The standard
  error is sqrt(2) sigma_R / (2 S). Dose drift common to both wafers
  cancels to first order.
* ``rotation_pair_split`` - separates tool angle error from wafer miscut
  using V-curve centres measured at wafer rotations 0 and 180 degrees:
      tool = (c0 + c180) / 2,   miscut = (c0 - c180) / 2.

Verified (tests/test_implant_angle_cal.py): analytic vertex sigma agrees
with Monte Carlo within 10%; shoulder-pair estimate recovers a known
offset; rotation split recovers tool error and miscut exactly; a
monotonic run-order drift biases an ordered sweep and randomizing the
order removes the bias on average.
"""
import numpy as np
from scipy.optimize import curve_fit


def vcurve_gaussian(theta, theta0=0.0, R_r=1.0, D=0.06, w=0.5):
    """Illustrative V-curve: random-orientation value R_r, fractional dip
    depth D at the channel, Gaussian half-width w (degrees)."""
    theta = np.asarray(theta, float)
    return R_r * (1.0 - D * np.exp(-((theta - theta0) ** 2) / (2.0 * w * w)))


def vcurve_slope(theta, theta0=0.0, R_r=1.0, D=0.06, w=0.5):
    """dRs/dtheta of ``vcurve_gaussian`` (Rs units per degree)."""
    x = np.asarray(theta, float) - theta0
    return R_r * D * x / (w * w) * np.exp(-x * x / (2.0 * w * w))


def max_slope(R_r=1.0, D=0.06, w=0.5):
    """Largest |dRs/dtheta| of the Gaussian dip; reached at |theta-theta0| = w."""
    return R_r * D / w * np.exp(-0.5)


def bottom_curvature(R_r=1.0, D=0.06, w=0.5):
    """Coefficient a of Rs ~ a (theta-theta0)^2 + c at the bottom of the dip."""
    return R_r * D / (2.0 * w * w)


def fit_quadratic_center(theta, Rs, sigma=None):
    """Fit Rs = c2 theta^2 + c1 theta + c0. Returns (theta0, sigma_theta0)
    from the vertex -c1/(2 c2) and the fit covariance."""
    theta = np.asarray(theta, float)
    Rs = np.asarray(Rs, float)
    A = np.vstack([theta ** 2, theta, np.ones_like(theta)]).T
    coef, res, *_ = np.linalg.lstsq(A, Rs, rcond=None)
    dof = max(len(theta) - 3, 1)
    if sigma is None:
        s2 = float(np.sum((A @ coef - Rs) ** 2)) / dof
    else:
        s2 = float(sigma) ** 2
    cov = s2 * np.linalg.inv(A.T @ A)
    c2, c1 = coef[0], coef[1]
    x0 = -c1 / (2.0 * c2)
    g = np.array([c1 / (2.0 * c2 ** 2), -1.0 / (2.0 * c2), 0.0])
    return x0, float(np.sqrt(g @ cov @ g))


def fit_gaussian_center(theta, Rs, p0=(0.0, 1.0, 0.06, 0.5)):
    """Fit ``vcurve_gaussian``. Returns (theta0, sigma_theta0, params)."""
    p, cov = curve_fit(vcurve_gaussian, np.asarray(theta, float),
                       np.asarray(Rs, float), p0=p0, maxfev=20000)
    return p[0], float(np.sqrt(cov[0, 0])), p


def parabola_center_sigma(sigma_R, a, thetas):
    """Analytic standard error of the parabola vertex for a sweep that is
    roughly centred on the minimum (sigma_R and a in the same Rs units)."""
    t = np.asarray(thetas, float)
    return sigma_R / (2.0 * a * np.sqrt(np.sum((t - t.mean()) ** 2)))


def shoulder_pair_offset(Rs_minus, Rs_plus, S):
    """Offset of the channel from commanded zero (degrees) from wafers at
    commanded -theta_s and +theta_s; S is the flank slope (positive)."""
    return (np.asarray(Rs_minus, float) - np.asarray(Rs_plus, float)) / (2.0 * S)


def shoulder_pair_sigma(sigma_R, S, n_pairs=1):
    """Standard error of ``shoulder_pair_offset`` averaged over n_pairs."""
    return np.sqrt(2.0) * sigma_R / (2.0 * S) / np.sqrt(n_pairs)


def rotation_pair_split(center_0, center_180):
    """Split V-curve centres measured at wafer rotation 0 and 180 degrees
    into (tool_angle_error, wafer_miscut). The tool error is fixed in the
    beam frame; the miscut reverses sign when the wafer is rotated."""
    return 0.5 * (center_0 + center_180), 0.5 * (center_0 - center_180)


def simulate_sweep(thetas, theta0=0.0, sigma_rel=0.0025, drift_total=0.0,
                   order=None, rng=None, **shape):
    """Synthetic V-curve wafers. ``drift_total`` is a fractional Rs drift
    that grows linearly with run order (e.g. anneal or probe drift);
    ``order`` gives the run position of each angle (default: as listed)."""
    rng = np.random.default_rng(rng)
    thetas = np.asarray(thetas, float)
    n = len(thetas)
    order = np.arange(n) if order is None else np.asarray(order)
    drift = drift_total * order / max(n - 1, 1)
    clean = vcurve_gaussian(thetas, theta0, **shape)
    return clean * (1.0 + drift) * (1.0 + sigma_rel * rng.standard_normal(n))


# ---------------------------------------------------------------------------
# Flank-pair monitor design (added 2026-12): large-offset response, mean-depth
# guard chart, reference-wafer noise budget, balanced run order and
# per-wafer miscut correction.
# ---------------------------------------------------------------------------

def pair_response(theta0, theta_s=0.5, D=0.06, w=0.5):
    """Exact (Gaussian-dip) response of a +/-theta_s flank pair to a true
    channel offset theta0 (degrees), with Rs normalized to the random value.

    Returns (inferred_offset, mean_depth_fraction):
      inferred_offset - what ``shoulder_pair_offset`` reports when S is the
          slope at theta_s. Linear for small theta0, saturates near
          theta0 ~ w, then folds back to zero once both wafers are off the
          channel (a large error can read as in control).
      mean_depth_fraction - average dip depth of the two wafers as a
          fraction of the full dip D. exp(-1/2) = 0.607 at theta0 = 0 when
          theta_s = w; falls to 0 off-channel. Basis of the guard chart.
    The difference is odd in theta0, so the linearization error is
    third order: relative error ~ -theta0^2 / (3 w^2) at theta_s = w.
    """
    th = np.asarray(theta0, float)
    rm = vcurve_gaussian(-theta_s, th, 1.0, D, w)
    rp = vcurve_gaussian(+theta_s, th, 1.0, D, w)
    S = np.abs(vcurve_slope(theta_s, 0.0, 1.0, D, w))
    inferred = (rm - rp) / (2.0 * S)
    depth = (1.0 - 0.5 * (rm + rp)) / D
    return inferred, depth


def orthogonal_depth_factor(m_perp, w=0.5):
    """Fractional loss of dip depth (and flank slope) when the beam is off
    the channel by m_perp in the plane the pair does not scan (orthogonal
    tool angle error or orthogonal miscut component). For a circular
    Gaussian dip the factor is exp(-m_perp^2 / (2 w^2))."""
    m = np.asarray(m_perp, float)
    return np.exp(-m * m / (2.0 * w * w))


def pair_offset_corrected(Rs_minus, Rs_plus, S, r_minus=0.0, r_plus=0.0):
    """Flank-pair offset when each wafer's actual tilt relative to its own
    crystal axis differs from the intended -/+theta_s by r_minus / r_plus
    (degrees). With fixed +/-theta_s recipes and per-wafer XRD data,
    r = -m_par (the in-plane miscut projection, sign per tool convention);
    with miscut-compensated recipes, r is the tilt rounding residual.
        theta0 = (Rs(-) - Rs(+)) / (2 S) + (r_minus + r_plus) / 2
    """
    return shoulder_pair_offset(Rs_minus, Rs_plus, S) + 0.5 * (
        np.asarray(r_minus, float) + np.asarray(r_plus, float))


def monitor_noise(sigma_rel=0.0025, S=None, n_pairs=1, with_reference=True,
                  sigma_run=0.01, D=0.06, w=0.5, theta_s=None):
    """Random-error budget of an n-pair flank monitor.

    sigma_rel - wafer-to-wafer Rs repeatability within a run (fraction)
    sigma_run - run-to-run Rs reproducibility common to a whole run
                (dose, anneal, probe), removed by a same-run reference
    Returns dict:
      offset_sigma - 1 sigma of the averaged offset (deg). The reference
          barely affects it: common run shifts cancel in the difference.
      depth_sigma  - 1 sigma of the normalized mean depth (fraction of Rs)
      depth_signal - expected mean depth at zero offset (fraction of Rs)
    """
    if S is None:
        S = max_slope(1.0, D, w)
    ts = w if theta_s is None else theta_s
    off = shoulder_pair_sigma(sigma_rel, S, n_pairs)
    pair_mean = sigma_rel / np.sqrt(2.0 * n_pairs)
    common = sigma_rel if with_reference else sigma_run
    depth_sigma = float(np.hypot(pair_mean, common))
    signal = D * float(np.exp(-ts * ts / (2.0 * w * w)))
    return dict(offset_sigma=float(off), depth_sigma=depth_sigma,
                depth_signal=signal)


def balanced_pair_order(n_pairs=4, reference=True):
    """Run order for n flank pairs (+ an optional random-orientation
    reference in the middle) such that a linear drift in run position
    cancels in the average offset: pairs alternate (+,-) and (-,+).
    Returns a list of (pair_index, sign) with sign in {+1, -1, 0 (ref)};
    n_pairs must be even for exact cancellation."""
    seq = []
    for k in range(n_pairs):
        seq += [(k, +1), (k, -1)] if k % 2 == 0 else [(k, -1), (k, +1)]
    if reference:
        seq.insert(len(seq) // 2, (None, 0))
    return seq
