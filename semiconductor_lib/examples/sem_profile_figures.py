"""Figures for the 'SEM Profile Metrology of Resist Lines' topic page.

1. sem_reentrant_geometry.svg: cross-section of a re-entrant resist line,
   showing the footprint a top-down beam cannot see and how a tilted beam
   exposes the sidewall facing it.
2. sem_tilt_edge_width.svg: projected sidewall width versus beam tilt for
   tapered, vertical and re-entrant walls (geometric model, H = 1.2 um).

Usage: python sem_profile_figures.py OUTDIR
"""
import os
import sys

from semiconductor_lib import plotting
plotting.apply_style()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from semiconductor_lib import sem_profile as sp

C = plotting.COLORS


def geometry_figure(path):
    H, top, swa = 1.0, 0.70, 96.0
    d = float(sp.footprint_offset(H, swa))          # negative: undercut
    xl_t, xr_t = -top / 2, top / 2
    xl_b, xr_b = xl_t - d, xr_t + d                 # base tucked in
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, tilt, title in ((axes[0], 0.0, "Top-down beam"),
                            (axes[1], 12.0, "Beam tilted 12° toward right wall")):
        ax.axhspan(-0.25, 0, color="#d0d7de")
        ax.add_patch(Polygon([(xl_b, 0), (xr_b, 0), (xr_t, H), (xl_t, H)],
                             closed=True, fc="#f2cc8f", ec="k", lw=1))
        # rays at top-edge x positions and at the base edge
        t = np.radians(tilt)
        for x0, col, ls in ((xr_t, C["gray"], "--"), (xr_b, C["red"], "-")):
            # ray that passes the point (x0, z0) where z0 = H for top edge, 0 for base
            z0 = H if x0 == xr_t else 0.0
            ztop = 1.45
            xs = x0 + (ztop - z0) * np.tan(t)
            if x0 == xr_b:
                # does the ray to the base edge clear the overhang?
                blocked = tilt < swa - 90.0
                col = C["red"] if blocked else C["green"]
                ls = ":" if blocked else "-"
            ax.plot([x0, xs], [z0, ztop], color=col, ls=ls, lw=1.3)
        # hidden band on the right (between base edge and top edge, plan view)
        ax.plot([xr_t, xr_t], [0, H], color="k", lw=0.6, ls=(0, (2, 2)))
        ax.plot([xr_b, xr_t], [0.03, 0.03], color=C["purple"], lw=3, solid_capstyle="butt")
        ax.text(xr_t + 0.03, 0.06, "undercut\n(hidden footprint)", color=C["purple"], fontsize=7.5, va="bottom")
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-0.75, 0.95)
        ax.set_ylim(-0.25, 1.5)
        ax.set_aspect("equal")
        ax.axis("off")
    axes[0].text(0.50, 0.75, "ray to base edge\nblocked by top", color=C["red"], fontsize=8)
    axes[1].text(0.55, 0.75, "base edge\nnow in view", color=C["green"], fontsize=8)
    axes[0].text(0, 0.45, "resist", ha="center", fontsize=9)
    axes[1].text(0, 0.45, "resist", ha="center", fontsize=9)
    fig.tight_layout()
    raw = path + ".raw.svg"
    fig.savefig(raw)
    plt.close(fig)
    plotting.full_minify_pipeline(raw, path)
    os.unlink(raw)


def tilt_width_figure(path):
    H = 1200.0
    phis = np.linspace(0, 15, 601)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for swa, col in ((85, C["green"]), (90, C["gray"]), (93, C["blue"]), (96, C["red"])):
        w = sp.projected_sidewall_width(H, swa, phis)
        vis = w >= 0
        ax.plot(phis[vis], w[vis], color=col, lw=1.6, label=f"α = {swa}°")
        if (~vis).any():
            ax.plot(phis[~vis], w[~vis], color=col, lw=1.2, ls=":")
    ax.axhspan(-150, 0, color="#eaeef2", zorder=0)
    ax.axhline(0, color="k", lw=0.8)
    ax.text(7.2, -125, "sidewall hidden behind top edge", fontsize=8, color=C["gray"])
    ax.set_xlabel("Beam tilt toward the wall φ (deg)")
    ax.set_ylabel("Projected sidewall width (nm)")
    ax.set_xlim(0, 15)
    ax.set_ylim(-150, 450)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Resist line height 1.2 µm (geometric model)", fontsize=9)
    fig.tight_layout()
    raw = path + ".raw.svg"
    fig.savefig(raw)
    plt.close(fig)
    plotting.full_minify_pipeline(raw, path)
    os.unlink(raw)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    geometry_figure(os.path.join(out, "sem_reentrant_geometry.svg"))
    tilt_width_figure(os.path.join(out, "sem_tilt_edge_width.svg"))
