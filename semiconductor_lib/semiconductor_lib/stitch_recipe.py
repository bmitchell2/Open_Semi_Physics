"""Recipe-level summaries of the laser-anneal stitch model in
laser_stitching: how the true Rs stitch changes with a peak-temperature
shift (through single-pass activation) and with the overlap fraction.

Model notes: laser_stitching.simulate_rs references each pass's Arrhenius
budget to T_peak, so shifting T_peak alone leaves the pattern unchanged.
A real peak shift dT changes how activated a single pass is; that is
represented by scaling x1 by exp(-Ea/k (1/(T+dT) - 1/T)).
Verified (tests/test_fresnel_stitch_recipe.py): a 10 K drop raises the
stitch peak-to-peak by about 10 %; +100 K nearly saturates it away; more
passes per point (step W/3, W/4) shrink it; a beam narrower than 2p leaves
the peak-to-peak unchanged but widens the single-pass strip (RMS rises),
a wider beam fills it in.
"""
import numpy as np
from .laser_stitching import simulate_rs, K_B_EV


def x1_for_peak_shift(dT, T_peak=1300.0, Ea=2.0, x1=1.6):
    """Single-pass activation parameter x1 after a peak shift dT (K)."""
    Tk = T_peak + 273.15
    return x1 * np.exp(-Ea / K_B_EV * (1.0 / (Tk + dT) - 1.0 / Tk))


def stitch_pp_rms(pitch=3.8, W=7.6, n_periods=80, dx=0.005, **kw):
    """Peak-to-peak and RMS of the true Rs stitch, in percent of the mean,
    away from the scan ends. Extra keywords go to simulate_rs."""
    L = n_periods * pitch
    x = np.arange(0.0, L, dx)
    rs = simulate_rs(x, pitch=pitch, W=W, **kw)
    m = (x > 4 * W) & (x < L - 4 * W)
    r = rs[m]
    return 100 * (r.max() - r.min()) / r.mean(), 100 * r.std() / r.mean()
