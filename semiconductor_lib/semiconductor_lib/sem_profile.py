"""SEM profile metrology of resist (and etched) lines.

Geometry of top-down and tilted-beam CD-SEM on a trapezoidal line, dual-tilt
(stereo) reconstruction of height and sidewall angle, the Kanaya-Okayama
electron range used to judge whether a beam can image a base hidden under
resist, and the base-stress amplification an undercut adds to capillary
collapse.

Conventions
-----------
* Sidewall angle ``swa_deg`` is measured from the substrate surface, inside
  the line: 90 deg is vertical, < 90 deg is tapered (footed, base wider than
  top), > 90 deg is re-entrant (undercut, base narrower than top).
* Beam tilt ``tilt_deg`` is the angle of the beam from the wafer normal,
  positive when the beam leans so that it looks at the sidewall in question
  (the sidewall "faces" the beam).
* Lengths can be in any consistent unit; the range function returns micrometres.
"""

import numpy as np


def footprint_offset(height, swa_deg):
    """Horizontal offset of the base edge beyond the top edge, per side:
        d = H cot(alpha)
    Positive for a tapered (footed) wall, negative for a re-entrant one
    (the base is tucked under the top by |d|)."""
    return height / np.tan(np.radians(swa_deg))


def bottom_cd(top_cd, height, swa_deg):
    """Bottom CD of a symmetric trapezoidal line from its top CD:
        CD_bot = CD_top + 2 H cot(alpha)."""
    return top_cd + 2.0 * footprint_offset(height, swa_deg)


def projected_sidewall_width(height, swa_deg, tilt_deg):
    """Width of one sidewall as projected in an image taken with the beam
    tilted by ``tilt_deg`` toward that sidewall:
        w = H [cot(alpha) cos(phi) + sin(phi)] = H cos(alpha - phi) / sin(alpha)
    A negative value means the sidewall is hidden behind the top edge
    (it is not imaged at all; the top edge alone is seen)."""
    a = np.radians(swa_deg)
    p = np.radians(tilt_deg)
    return height * (np.cos(a) * np.cos(p) / np.sin(a) + np.sin(p))


def min_tilt_to_see_sidewall(swa_deg):
    """Smallest beam tilt (deg) at which a sidewall facing the beam becomes
    visible: phi > alpha - 90 deg. Zero for tapered or vertical walls."""
    return np.maximum(0.0, np.asarray(swa_deg, dtype=float) - 90.0)


def reconstruct_from_two_tilts(w1, tilt1_deg, w2, tilt2_deg):
    """Recover feature height and sidewall angle from the projected width of
    the same sidewall measured at two tilts (both large enough that the wall
    is visible). Solves w = A cos(phi) + B sin(phi) with B = H and
    A = H cot(alpha).

    Returns (height, swa_deg)."""
    p1, p2 = np.radians(tilt1_deg), np.radians(tilt2_deg)
    m = np.array([[np.cos(p1), np.sin(p1)], [np.cos(p2), np.sin(p2)]])
    a_coef, b_coef = np.linalg.solve(m, np.array([w1, w2], dtype=float))
    height = b_coef
    swa = np.degrees(np.arctan2(b_coef, a_coef))
    return height, swa


def kanaya_okayama_range_um(energy_keV, A, Z, density_g_cm3):
    """Kanaya-Okayama total electron range (micrometres):
        R = 0.0276 A E^1.67 / (Z^0.889 rho)
    E in keV, A in g/mol, rho in g/cm^3 (J. Phys. D 5, 43 (1972)).
    Valid roughly 1 to 1000 keV; an estimate of the depth at which the
    primary electrons are fully stopped, not of the imaging resolution."""
    return 0.0276 * A * np.asarray(energy_keV, dtype=float) ** 1.67 / (Z ** 0.889 * density_g_cm3)


# Rough effective composition for an organic (methacrylate / phenolic) resist,
# treated as carbon-like: adequate for order-of-magnitude range estimates.
RESIST_A = 12.0
RESIST_Z = 6.0
RESIST_RHO = 1.2


def resist_range_um(energy_keV):
    """Kanaya-Okayama range in a carbon-like resist (rho = 1.2 g/cm^3)."""
    return kanaya_okayama_range_um(energy_keV, RESIST_A, RESIST_Z, RESIST_RHO)


def energy_for_range_keV(range_um, A=RESIST_A, Z=RESIST_Z, density_g_cm3=RESIST_RHO):
    """Inverse of the Kanaya-Okayama range: beam energy (keV) whose total
    range equals ``range_um``."""
    return (np.asarray(range_um, dtype=float) * Z ** 0.889 * density_g_cm3 / (0.0276 * A)) ** (1.0 / 1.67)


def base_stress_amplification(top_width, bottom_width):
    """Factor by which a narrowed base raises the peak bending stress of a
    resist line under a given capillary load, relative to a straight line
    of the top width: (W_top / W_bottom)^2. The bending moment at the base
    is set by the meniscus force and height and is unchanged, while the
    section modulus of the base scales as W_bottom^2."""
    return (np.asarray(top_width, dtype=float) / np.asarray(bottom_width, dtype=float)) ** 2
