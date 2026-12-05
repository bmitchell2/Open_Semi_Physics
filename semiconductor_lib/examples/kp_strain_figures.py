"""
Figures for the k-space / strain pages, from semiconductor_lib.kp_strain.

  bz_valleys        first Brillouin zone with the six Delta valleys and the
                    heavy-hole surface at Gamma (Band Structure page)
  hole_warping      unstrained HH/LH constant-energy contours in the (001) plane
                    and E-k along [100], [110], [111] (Effective Mass page)
  hole_stress       top hole band under [110] compression: contours and E-k
                    (Strain-Enhanced Mobility page)
  stress_sweep      Delta-valley shifts, Gamma splitting and [001]-valley
                    transverse masses versus [110] stress (Strain page)

Run: python kp_strain_figures.py OUTDIR
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

from semiconductor_lib import kp_strain as kp
from semiconductor_lib.figures import notes_style, save_figure, PALETTE as C

HH, LH = C["red"], C["green"]


def _ek(direction, eps, kmax=1.4, n=40):
    u = kp.unit(direction)
    k = np.linspace(0, kmax, n)
    E0 = kp.hole_bands(0, 0, 0, eps)[0]
    t, s = kp.hole_bands(k * u[0], k * u[1], k * u[2], eps)
    return k, 1000 * (t - E0), 1000 * (s - E0)


def fig_bz_valleys(out):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: F401
    fig = plt.figure(figsize=(4.6, 4.4))
    ax = fig.add_subplot(projection="3d")
    ax.set_proj_type("ortho")
    # truncated-octahedron edges, in units of 2 pi / a
    W = set()
    for p in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        for sa in (1, -1):
            for sb in (1, -1):
                v = [0.0, 0.0, 0.0]
                v[p[0]], v[p[1]] = 1.0 * sa, 0.5 * sb
                W.add(tuple(v))
    W = list(W)
    for i in range(len(W)):
        for j in range(i + 1, len(W)):
            if abs(np.linalg.norm(np.subtract(W[i], W[j])) - np.sqrt(0.5)) < 1e-6:
                xs, ys, zs = zip(W[i], W[j])
                ax.plot(xs, ys, zs, color=C["gray"], lw=0.7)
    for a in np.eye(3):
        ax.plot(*zip(-a, a), color=C["gray"], lw=0.5, ls=":")
    # valleys: ellipsoids at 0.85 X, drawn at 40 meV above the band edge, x2.5 scale
    dE, ex = 0.040, 2.5
    th, ph = np.meshgrid(np.linspace(0, np.pi, 7), np.linspace(0, 2 * np.pi, 11))
    for v in kp.valleys():
        semi = [np.sqrt(dE / (kp.HB / m)) / kp.KX * ex for m in (kp.MT, kp.MT, kp.ML)]
        for sg in (1, -1):
            c = np.zeros(3)
            c[v["axis"]] = sg * kp.VALLEY_POS
            local = [semi[0] * np.sin(th) * np.cos(ph), semi[1] * np.sin(th) * np.sin(ph), semi[2] * np.cos(th)]
            order = [(v["axis"] + 1) % 3, (v["axis"] + 2) % 3, v["axis"]]
            X = [None] * 3
            for li, gi in enumerate(order):
                X[gi] = local[li] + c[gi]
            ax.plot_surface(*X, color=C["blue"], alpha=0.55, linewidth=0, shade=True)
    # heavy-hole surface at 40 meV
    thh, phh = np.meshgrid(np.linspace(0, np.pi, 10), np.linspace(0, 2 * np.pi, 15))
    R = np.zeros_like(thh)
    for i in range(thh.shape[0]):
        for j in range(thh.shape[1]):
            d = (np.sin(thh[i, j]) * np.cos(phh[i, j]), np.sin(thh[i, j]) * np.sin(phh[i, j]), np.cos(thh[i, j]))
            R[i, j] = kp.hole_k_at_energy(d, 0, dE) / kp.KX * ex
    ax.plot_surface(R * np.sin(thh) * np.cos(phh), R * np.sin(thh) * np.sin(phh), R * np.cos(thh),
                    color=HH, alpha=0.8, linewidth=0, shade=True)
    lab = dict(fontsize=8, color=C["dark"])
    ax.text(1.18, 0, 0, "X [100]", **lab)
    ax.text(0, 1.12, 0, "X [010]", **lab)
    ax.text(0, 0, 1.1, "X [001]", **lab)
    ax.text(0.55, 0.55, 0.55, "L", **lab)
    ax.text(0.78, 0.78, 0.0, "K", **lab)
    ax.text(0.0, 0.0, -0.32, "Γ", **lab)
    ax.view_init(elev=18, azim=28)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    return save_figure(fig, f"{out}/bz_valleys")


def fig_hole_warping(out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    for band, col, lab in ((0, HH, "heavy hole"), (1, LH, "light hole")):
        ku, kv = kp.hole_contour((1, 0, 0), (0, 1, 0), band, 0.025, n=96)
        a1.plot(ku, kv, color=col, label=lab)
        a1.fill(ku, kv, color=col, alpha=0.12)
    L = 0.62
    for ang, t in ((0, "[100]"), (45, "[110]"), (90, "[010]")):
        r = np.radians(ang)
        a1.plot([0, L * np.cos(r)], [0, L * np.sin(r)], color=C["gray"], lw=0.5, ls=":")
        a1.text(1.05 * L * np.cos(r), 1.05 * L * np.sin(r), t, fontsize=7, color=C["gray"], ha="center")
    a1.set_aspect("equal"); a1.set_xlim(-0.75, 0.75); a1.set_ylim(-0.75, 0.78)
    a1.set_xlabel("k along [100] (nm⁻¹)"); a1.set_ylabel("k along [010] (nm⁻¹)")
    a1.set_title("(a) 25 meV below the band top, (001) plane", fontsize=8)
    a1.legend(fontsize=7, loc="lower left", frameon=False)
    for d, ls in (("100", "-"), ("110", "--"), ("111", ":")):
        k, t, s = _ek(kp.DIRECTIONS[d], kp.ZERO, kmax=1.2)
        a2.plot(k, t, color=HH, ls=ls, label=f"[{d}]")
        a2.plot(k, s, color=LH, ls=ls)
    a2.set_xlabel("|k| (nm⁻¹)"); a2.set_ylabel("E − E_v (meV)")
    a2.set_ylim(-120, 2)
    a2.set_title("(b) Heavy (red) and light (green) bands", fontsize=8)
    a2.legend(fontsize=7, frameon=False, title="direction", title_fontsize=7)
    fig.tight_layout()
    return save_figure(fig, f"{out}/hole_warping")


def fig_hole_stress(out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw=dict(width_ratios=[1, 1.15]))
    u, v = kp.unit((1, 1, 0)), kp.unit((-1, 1, 0))
    for sig, col in ((0.0, C["gray"]), (-0.5, C["orange"]), (-1.5, C["red"])):
        ku, kv = kp.hole_contour(u, v, 0, 0.025, kp.strain_tensor("110", sig), n=96)
        a1.plot(ku, kv, color=col, label=(f"{sig:+.1f} GPa".replace("-", "−")) if sig else "unstressed")
    a1.set_aspect("equal"); a1.set_xlim(-0.8, 0.8); a1.set_ylim(-0.8, 0.8)
    a1.set_xlabel("k along [110], the stress axis (nm⁻¹)"); a1.set_ylabel("k along [−110] (nm⁻¹)")
    a1.set_title("(a) Top band, 25 meV below its maximum", fontsize=8)
    a1.legend(fontsize=7, frameon=False, loc="lower left")
    eps = kp.strain_tensor("110", -1.5)
    for d, ls, lab in (("110", "-", "along [110]"), ("-110", "--", "along [−110]")):
        k, t, s = _ek(kp.DIRECTIONS[d], eps, kmax=1.2)
        a2.plot(k, t, color=HH, ls=ls, label="top band " + lab)
        a2.plot(k, s, color=LH, ls=ls, label="second band " + lab)
    a2.set_xlabel("|k| (nm⁻¹)"); a2.set_ylabel("E − E_top (meV)"); a2.set_ylim(-140, 2)
    a2.set_title("(b) −1.5 GPa along [110]", fontsize=8)
    a2.legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    return save_figure(fig, f"{out}/hole_stress")


def fig_stress_sweep(out):
    s = np.linspace(-2, 2, 21)
    Exy, Ez, split, m1, m2 = [], [], [], [], []
    for sig in s:
        e = kp.strain_tensor("110", sig)
        v = kp.valleys(e)
        Exy.append(1000 * v[0]["E"]); Ez.append(1000 * v[2]["E"])
        split.append(1000 * kp.gamma_splitting(e)[0])
        a, b = kp.transverse_masses_110(e)
        m1.append(a); m2.append(b)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    a1.plot(s, Ez, color=C["blue"], label="Δ valleys along [001] (2)")
    a1.plot(s, Exy, color=C["orange"], label="Δ valleys along [100], [010] (4)")
    a1.plot(s, split, color=HH, ls="--", label="hole-band splitting at Γ")
    a1.axvline(0, color=C["gray"], lw=0.5)
    a1.set_xlabel("uniaxial stress along [110] (GPa, + tensile)"); a1.set_ylabel("energy shift / splitting (meV)")
    a1.set_title("(a) Band-edge shifts", fontsize=8)
    a1.legend(fontsize=6.5, frameon=False)
    a2.plot(s, m1, color=C["blue"], label="along [110]")
    a2.plot(s, m2, color=C["purple"], ls="--", label="along [−110]")
    a2.axhline(kp.MT, color=C["gray"], lw=0.5, ls=":")
    a2.set_xlabel("uniaxial stress along [110] (GPa, + tensile)"); a2.set_ylabel("transverse mass (m₀)")
    a2.set_title("(b) [001]-valley transverse mass (shear)", fontsize=8)
    a2.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return save_figure(fig, f"{out}/stress_sweep")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    notes_style()
    for f in (fig_bz_valleys, fig_hole_warping, fig_hole_stress, fig_stress_sweep):
        print(f(out))
