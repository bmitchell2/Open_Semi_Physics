import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from semiconductor_lib.plotting import apply_style, full_minify_pipeline
from semiconductor_lib import implant_beam_stability as bs
apply_style()
sy, v, a, fc = 0.2, 10.0, 0.02, 0.5
f = np.logspace(-2, 2, 160)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.loglog(f, 100*bs.dose_ripple(f, a, sy, v), label="No feedback, 1 pass")
ax.loglog(f, 100*bs.dose_ripple(f, a, sy, v, f_c_hz=fc), label=f"Dose loop $f_c$={fc} Hz, 1 pass (or phase-locked)")
ax.loglog(f, 100*bs.dose_ripple(f, a, sy, v, f_c_hz=fc, n_passes=8), label="Dose loop + 8 random-phase passes")
fcut = bs.footprint_cutoff_hz(sy, v)
ax.axvspan(fc, 2*fcut, color="0.85", zorder=0)
ax.text(np.sqrt(fc*2*fcut), 0.15, "loop too slow,\nfootprint too short\nto average", ha="center", fontsize=8)
ax.set_xlim(1e-2, 1e2); ax.set_ylim(5e-3, 3)
ax.set_xlabel("Beam-current fluctuation frequency $f$ (Hz)")
ax.set_ylabel("Dose ripple on wafer (%)")
ax.set_title("2% current modulation, $\\sigma_y$=2 mm, $v$=10 cm/s (illustrative model)", fontsize=10)
top = ax.secondary_xaxis("top", functions=(lambda x: v/np.maximum(x,1e-9), lambda l: v/np.maximum(l,1e-9)))
top.set_xlabel("Stripe period $\\lambda=v/f$ (cm)")
ax.legend(fontsize=7.5, loc="lower right")
fig.tight_layout(); fig.savefig("./f1_raw.svg"); plt.close(fig)
full_minify_pipeline("./f1_raw.svg", "./lfv_transfer.svg")

s, tau = 0.02, 0.2
T = np.logspace(-0.7, 2, 60)
an = [100*bs.unseen_mean_error_sigma(s, tau, t) for t in T]
Tm = np.array([0.5, 1, 2, 5, 10, 30])
mc = [100*bs.simulate_unseen_mean_error(s, tau, t, n_wafers=2000, seed=3) for t in Tm]
fig, ax = plt.subplots(figsize=(6.0, 3.8))
ax.loglog(T, an, label="Analytic (OU average)")
ax.loglog(Tm, mc, "o", label="Monte Carlo, 2000 wafers")
ax.loglog(T, 100*s*np.sqrt(2*tau/T), "--", lw=1, label="$\\sigma_I\\sqrt{2\\tau_c/T}$ asymptote")
ax.set_xlabel("Implant time per wafer $T$ (s)")
ax.set_ylabel("Wafer-to-wafer mean dose error, 1$\\sigma$ (%)")
ax.set_title("Unmeasured fluctuation: $\\sigma_I$=2%, $\\tau_c$=0.2 s (illustrative)", fontsize=10)
from matplotlib.ticker import FuncFormatter, NullFormatter
ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_: f"{y:g}")); ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_yticks([0.2,0.5,1,2])
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("./f2_raw.svg"); plt.close(fig)
full_minify_pipeline("./f2_raw.svg", "./lfv_mean_error.svg")
for t in (2, 10): print("T", t, round(100*bs.unseen_mean_error_sigma(s,tau,t),3), "%")
print("cutoff Hz", fcut, "period at 3Hz", bs.stripe_period(v,3))
print("ripple@3Hz fb", 100*float(bs.dose_ripple(3,a,sy,v,f_c_hz=fc)), "8p", 100*float(bs.dose_ripple(3,a,sy,v,f_c_hz=fc,n_passes=8)))
print("ripple@0.05 fb", 100*float(bs.dose_ripple(0.05,a,sy,v,f_c_hz=fc)), "@30", 100*float(bs.dose_ripple(30,a,sy,v,f_c_hz=fc)))
