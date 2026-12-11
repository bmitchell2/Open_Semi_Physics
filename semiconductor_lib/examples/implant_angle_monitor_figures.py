"""Figure for the Semiconductor Notes page "Implant Beam-Angle Calibration
with Channeling V-Curves": flank-pair monitor response to large offsets.
Run from the semiconductor_lib/ folder; writes /tmp/pair_monitor.svg.

Illustrative Gaussian dip (6% depth, w = 0.5 deg), pair at +/-0.5 deg,
0.25% (1 sigma) wafer repeatability, 1% run-to-run Rs reproducibility.
(a) Offset reported by the pair vs true tilt-plane offset: linear, then
    saturating near w and folding back toward zero (large errors read in
    control). 3-sigma SPC limits for 1 and 4 pairs.
(b) Mean dip depth of the pair (normalized to a same-run random reference,
    or raw) vs offset in the tilt plane and in the orthogonal plane, with
    3-sigma lower limits for 1 pair with and without the reference.
"""
import sys; sys.path.insert(0, '.')
from semiconductor_lib.plotting import apply_style, COLORS, minify_svg
apply_style()
import numpy as np, matplotlib.pyplot as plt
from semiconductor_lib import implant_angle_cal as c
C = COLORS
t = np.linspace(0, 2.2, 221)
inf, dep = c.pair_response(t)
fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.8))
ax[0].plot(t, t, color=C['gray'], ls=':', lw=1, label='ideal (reading = true)')
ax[0].plot(t, inf, color=C['blue'], lw=2, label='flank-pair reading')
for n, col in ((1, C['red']), (4, C['purple'])):
    L = 3 * c.monitor_noise(n_pairs=n)['offset_sigma']
    ax[0].axhline(L, color=col, ls='--', lw=1, label=f'+3σ limit, {n} pair{"s" if n > 1 else ""} ({L:.3f}°)')
ax[0].axvspan(1.43, 2.2, color=C['red'], alpha=0.08)
ax[0].text(1.47, 0.42, 'large error\nreads "in\ncontrol"', fontsize=8, color=C['red'])
ax[0].set_xlim(0, 2.2); ax[0].set_ylim(0, 0.8)
ax[0].set_xlabel('True channel offset in tilt plane (°)'); ax[0].set_ylabel('Offset reported by pair (°)')
ax[0].set_title('(a) Pair reading folds back at large offset', fontsize=10)
ax[0].legend(fontsize=7.5, loc='upper left')

D = 0.06
ax[1].plot(t, 100 * D * dep, color=C['blue'], lw=2, label='offset in tilt plane')
ax[1].plot(t, 100 * D * np.exp(-0.5) * c.orthogonal_depth_factor(t), color=C['green'], lw=2, ls='-.', label='offset in orthogonal plane')
for ref, col, lab in ((True, C['red'], 'with reference'), (False, C['orange'], 'no reference (1% run-to-run)')):
    m = c.monitor_noise(n_pairs=1, with_reference=ref)
    ax[1].axhline(100 * (m['depth_signal'] - 3 * m['depth_sigma']), color=col, ls='--', lw=1, label=f'−3σ limit, 1 pair, {lab}')
ax[1].set_xlim(0, 2.2); ax[1].set_ylim(0, 4.2)
ax[1].set_xlabel('True channel offset (°)'); ax[1].set_ylabel('Mean dip depth of pair (% of Rs)')
ax[1].set_title('(b) Mean-depth guard chart', fontsize=10)
ax[1].legend(fontsize=7.5, loc='upper right')
fig.tight_layout(); fig.savefig('/tmp/pair_raw.svg'); fig.savefig('/tmp/pair_preview.png', dpi=90); plt.close(fig)
print(minify_svg('/tmp/pair_raw.svg', '/tmp/pair_monitor.svg'))
