"""Reflection and transmission at planar interfaces (Fresnel equations),
Brewster angle, single-film (Airy) reflectance, and photon energy.

Complex refractive indices n + ik are allowed, so absorbing media are
included. Angles are in radians from the surface normal unless a name says
_deg. Wavelengths in um. Convention: r_p is defined so that r_s = r_p at
normal incidence (both (n1 - n2)/(n1 + n2)).

Used by the Semiconductor Notes page on reflection, refraction and the
Brewster angle, and for laser-anneal coupling estimates (CO2 10.6 um and
near-infrared beams on silicon with oxide or nitride films).
"""
import numpy as np

H = 6.62607015e-34       # J s
C0 = 2.99792458e8        # m/s
Q = 1.602176634e-19      # C


def fresnel_coefficients(n1, n2, theta1):
    """Amplitude coefficients (r_s, r_p, t_s, t_p) for light going from
    medium n1 into medium n2 at incidence angle theta1."""
    n1 = np.asarray(n1, dtype=complex)
    n2 = np.asarray(n2, dtype=complex)
    s1 = np.sin(theta1)
    c1 = np.cos(theta1)
    c2 = np.sqrt(1 - (n1 * s1 / n2) ** 2 + 0j)
    rs = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2)
    rp = (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2)
    ts = 2 * n1 * c1 / (n1 * c1 + n2 * c2)
    tp = 2 * n1 * c1 / (n2 * c1 + n1 * c2)
    return rs, rp, ts, tp


def fresnel_reflectance(n2, theta1, n1=1.0):
    """Power reflectances (R_s, R_p) from ambient n1 onto a half-space n2."""
    rs, rp, _, _ = fresnel_coefficients(n1, n2, theta1)
    return np.abs(rs) ** 2, np.abs(rp) ** 2


def brewster_angle_deg(n2, n1=1.0):
    """Brewster angle, tan(theta_B) = n2/n1 (real parts), in degrees.
    Exact zero of R_p only for non-absorbing media."""
    return np.degrees(np.arctan(np.real(n2) / np.real(n1)))


def film_reflectance(n_film, d_um, n_sub, lam_um, theta0, pol="p", n0=1.0):
    """Reflectance of one homogeneous film (thickness d_um) on a
    semi-infinite substrate: coherent (Airy) sum of internal reflections.
    pol is 's' or 'p'. For an opaque or thick absorbing substrate the
    fraction coupled into it is 1 - R (lossless film)."""
    k = 0 if pol == "s" else 1
    nf = complex(n_film)
    r01 = fresnel_coefficients(n0, nf, theta0)[k]
    sin_f = n0 * np.sin(theta0) / nf
    theta_f = np.arcsin(sin_f + 0j)
    r12 = fresnel_coefficients(nf, n_sub, theta_f)[k]
    cos_f = np.sqrt(1 - sin_f ** 2 + 0j)
    beta = 2 * np.pi * nf * np.asarray(d_um, float) * cos_f / lam_um
    ph = np.exp(2j * beta)
    r = (r01 + r12 * ph) / (1 + r01 * r12 * ph)
    return np.abs(r) ** 2


def photon_energy_ev(lam_um):
    """Photon energy E = hc/lambda in eV (lambda in um)."""
    return H * C0 / (np.asarray(lam_um, float) * 1e-6) / Q
