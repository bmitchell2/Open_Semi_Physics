"""Figure for the Semiconductor Notes page "Implant Beam-Angle Calibration
with Channeling V-Curves". Run from the semiconductor_lib/ folder; writes
/tmp/vcurve_design.svg (minified).

(a) Illustrative Gaussian V-curve (6% dip, w = 0.5 deg) and its slope:
    zero sensitivity at the bottom and far from the channel (random /
    production tilt), maximum on the flanks at +/- w.
(b) Monte Carlo of the fitted channel position, nine wafers per design,
    0.25% (1 sigma) Rs noise, true offset 0.07 deg: mean bias and 1-sigma
    scatter for several sweep designs and for a 1% run-order drift.
"""
import sys; sys.path.insert(0, '.')
from semiconductor_lib.plotting import apply_style, COLORS, minify_svg
apply_style()
import numpy as np, matplotlib.pyplot as plt
from semiconductor_lib import implant_angle_cal as c
C = COLORS
sh = dict(R_r=1.0, D=0.06, w=0.5); sig = 0.0025; true = 0.07
rng = np.random.default_rng(7)

fig, ax = plt.subplots(1, 2, figsize=(9.8, 3.9))
th = np.linspace(-3, 3, 241)
ax[0].plot(th, 100 * (c.vcurve_gaussian(th, **sh) - 1), color=C['blue'], lw=2, label='Rs change (%)')
a2 = ax[0].twinx()
a2.plot(th, 100 * np.abs(c.vcurve_slope(th, **sh)), color=C['red'], ls='--', label='|dRs/dθ| (%/°)')
for x in (-0.5, 0.5):
    ax[0].axvline(x, color=C['gray'], lw=0.8, ls=':')
ax[0].text(0.75, -4.6, 'flanks:\nmax slope', fontsize=8, color=C['gray'])
ax[0].text(0.25, -6.5, 'bottom: zero slope', fontsize=8, color=C['gray'])
ax[0].text(1.5, -2.0, 'far off-channel:\nflat (random)', fontsize=8, color=C['gray'])
ax[0].set_xlabel('Tilt from channel (°)'); ax[0].set_ylabel('Rs change from random (%)', color=C['blue'])
a2.set_ylabel('|dRs/dθ| (% per °)', color=C['red']); ax[0].set_ylim(-6.8, 0.6); a2.set_ylim(0, 8)
ax[0].set_title('(a) Illustrative V-curve and its sensitivity', fontsize=10)

designs = [
    ('9 wafers within ±0.25°\n(bottom only), parabola', np.linspace(-.25, .25, 9), 'q', 0, False),
    ('9 within ±0.5°, parabola', np.linspace(-.5, .5, 9), 'q', 0, False),
    ('9 across ±2°, dip fit', np.linspace(-2, 2, 9), 'g', 0, False),
    ('9 flank-weighted, dip fit', np.array([-2, -1, -.75, -.5, 0, .5, .75, 1, 2]), 'g', 0, False),
    ('4 flank pairs at ±0.5°\n(8 wafers, differential)', None, 'p', 0, False),
    ('±0.5° parabola, 1% drift,\nrun in angle order', np.linspace(-.5, .5, 9), 'q', 0.01, False),
    ('same, run order randomized', np.linspace(-.5, .5, 9), 'q', 0.01, True),
]
N = 2000; S = c.max_slope(**sh)
labels, bias, sd = [], [], []
for lab, t, m, dr, rnd in designs:
    est = []
    for _ in range(N):
        if m == 'p':
            e = []
            for _ in range(4):   # four ±0.5° pairs = 8 wafers
                y = c.simulate_sweep(np.array([-.5, .5]), true, sig, rng=rng, **sh)
                e.append(c.shoulder_pair_offset(y[0], y[1], S))
            est.append(np.mean(e))
            continue
        o = rng.permutation(len(t)) if rnd else None
        y = c.simulate_sweep(t, true, sig, drift_total=dr, order=o, rng=rng, **sh)
        est.append(c.fit_gaussian_center(t, y)[0] if m == 'g' else c.fit_quadratic_center(t, y)[0])
    est = np.array(est)
    labels.append(lab); bias.append(est.mean() - true); sd.append(est.std())
    print(f'{lab!r:50s} bias {bias[-1]:+.4f}  sd {sd[-1]:.4f}')
y = np.arange(len(labels))[::-1]
ax[1].errorbar(np.clip(bias, -0.2, 0.2), y, xerr=np.minimum(sd, 0.2), fmt='o', color=C['purple'], capsize=3)
ax[1].axvline(0, color=C['gray'], lw=0.8)
for v in (-0.1, 0.1):
    ax[1].axvline(v, color=C['red'], lw=0.8, ls=':')
ax[1].set_yticks(y); ax[1].set_yticklabels(labels, fontsize=7.5)
ax[1].set_xlim(-0.22, 0.22); ax[1].set_ylim(y[-1] - 0.8, y[0] + 0.6); ax[1].set_xlabel('Fitted minus true channel position (°), mean ± 1σ')
ax[1].text(0.105, y[-1] - 0.55, '±0.1° target', color=C['red'], fontsize=7.5)
ax[1].annotate('σ > 0.2° (off scale)', xy=(0.2, y[0]), xytext=(0.03, y[0] - 0.45), fontsize=7.5, color=C['gray'])
ax[1].set_title('(b) Monte Carlo: sweep design and drift (0.25% Rs noise)', fontsize=10)
fig.tight_layout(); fig.savefig('/tmp/vcurve_raw.svg'); fig.savefig('/tmp/vcurve_preview.png', dpi=90); plt.close(fig)
print(minify_svg('/tmp/vcurve_raw.svg', '/tmp/vcurve_design.svg'))
