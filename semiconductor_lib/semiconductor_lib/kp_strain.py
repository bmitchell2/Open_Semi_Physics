"""
k.p band models of strained silicon: hole bands at Gamma (4x4 Luttinger-Kohn
with Bir-Pikus strain), Delta conduction valleys with shear-induced mass change,
stress-to-strain conversion, and inversion-layer valley quantization by surface
orientation.

Backs the Semiconductor Notes pages "Strain-Enhanced Mobility in Silicon",
"Effective Mass", "Band Structure (Energy Bands in Silicon)" and "Crystal
Planes, Miller Indices, and Wafer Orientation", and the interactive
"Silicon in k-space" explorer (same equations, same parameters).

Units: k in nm^-1, energy in eV, stress in GPa (positive tensile), masses in m0.
Axes are the cubic crystal axes x=[100], y=[010], z=[001].

Parameters
  Luttinger gamma1, gamma2, gamma3 = 4.285, 0.339, 1.446
      (Lawaetz, Phys. Rev. B 4, 3460 (1971); consistent with the stressed-crystal
      cyclotron resonance of Hensel & Feher, Phys. Rev. 129, 1041 (1963)).
  Shear deformation potentials b = -2.10 eV, d = -4.85 eV
      (Laude, Pollak & Cardona, Phys. Rev. B 3, 2623 (1971)).
  Conduction-band uniaxial deformation potential Xi_u = 9.3 eV (EPM value,
      Ungersboeck et al., J. Comput. Electron. 6, 55 (2007); LPC measured 8.6).
  Shear model for the Delta valleys: D = 14 eV, Delta_BC = 0.53 eV, 1/M = 1/mt - 1
      (Ungersboeck et al., IEEE TED 54, 2183 (2007); Sverdlov et al. 2007).
  ml = 0.916, mt = 0.190 (TU Wien values, used with the shear model).
  Compliances S11, S12, S44 = 7.68, -2.14, 12.56 (1e-3 /GPa) (Wortman & Evans 1965).

Limits: the split-off band (44 meV below the top in Si) is left out, so hole
masses more than ~30 meV below the band top, or splittings from stresses above
~1.5 GPa, are qualitative. Hydrostatic shifts are omitted (they move bands but
do not split them). Valley quantization uses a triangular well, lowest subband
only, Boltzmann statistics, no self-consistency.
"""
import numpy as np

HB = 0.0380998            # hbar^2 / 2 m0, eV nm^2
A_SI = 0.54310            # lattice constant, nm
KX = 2 * np.pi / A_SI     # Gamma-X distance, nm^-1
KT300 = 0.025852          # kT at 300 K, eV

G1, G2, G3 = 4.285, 0.339, 1.446
B_DP, D_DP = -2.10, -4.85
XI_U = 9.3
ML, MT = 0.916, 0.190
D_SHEAR, DELTA_BC = 14.0, 0.53
MINV = 1.0 / MT - 1.0     # 1/M, from M = mt / (1 - mt)
S11, S12, S44 = 7.68e-3, -2.14e-3, 12.56e-3
VALLEY_POS = 0.85         # valley minimum as a fraction of Gamma-X
_SQ3 = np.sqrt(3.0)

DIRECTIONS = {"100": (1, 0, 0), "010": (0, 1, 0), "001": (0, 0, 1),
              "110": (1, 1, 0), "-110": (-1, 1, 0), "111": (1, 1, 1)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- strain
def strain_tensor(kind, sigma_GPa):
    """Strain components {xx, yy, zz, xy, yz, xz} (tensor shear, not engineering)
    for a stress state. kind: 'none', 'biax001' (equal in-plane stress in (001)),
    or a uniaxial direction key from DIRECTIONS ('100', '110', '111', ...)."""
    s = np.zeros((3, 3))
    if kind == "biax001":
        s[0, 0] = s[1, 1] = sigma_GPa
    elif kind in DIRECTIONS:
        n = unit(DIRECTIONS[kind])
        s = sigma_GPa * np.outer(n, n)
    elif kind != "none":
        raise ValueError(kind)
    return {
        "xx": S11 * s[0, 0] + S12 * (s[1, 1] + s[2, 2]),
        "yy": S11 * s[1, 1] + S12 * (s[0, 0] + s[2, 2]),
        "zz": S11 * s[2, 2] + S12 * (s[0, 0] + s[1, 1]),
        "xy": S44 * s[0, 1] / 2, "yz": S44 * s[1, 2] / 2, "xz": S44 * s[0, 2] / 2,
    }


def biaxial_strain_on_sige(x_ge):
    """In-plane strain of Si grown pseudomorphically on relaxed Si(1-x)Ge(x)
    (Vegard's law with the Dismukes bowing term), returned as a strain dict."""
    a_sige = 0.5431 + 0.01992 * x_ge + 0.002733 * x_ge ** 2
    e_par = a_sige / A_SI - 1.0
    e_zz = 2 * S12 / (S11 + S12) * e_par      # = -2 c12/c11 e_par
    return {"xx": e_par, "yy": e_par, "zz": e_zz, "xy": 0.0, "yz": 0.0, "xz": 0.0}


ZERO = strain_tensor("none", 0.0)


# ---------------------------------------------------------------- holes
def hole_bands(kx, ky, kz, eps=ZERO):
    """Top two valence bands (each doubly degenerate) of the 4x4 Luttinger-Kohn
    + Bir-Pikus Hamiltonian, as (E_top, E_second) in eV, electron energies
    (holes sit near the top of the valence band, so E falls away from Gamma).
    Accepts numpy arrays. Hydrostatic shift omitted."""
    kx, ky, kz = (np.asarray(a, float) for a in (kx, ky, kz))
    k2 = kx * kx + ky * ky + kz * kz
    P = HB * G1 * k2
    Q = HB * G2 * (kx * kx + ky * ky - 2 * kz * kz) - (B_DP / 2) * (eps["xx"] + eps["yy"] - 2 * eps["zz"])
    Rr = -HB * _SQ3 * G2 * (kx * kx - ky * ky) + (_SQ3 / 2) * B_DP * (eps["xx"] - eps["yy"])
    Ri = HB * _SQ3 * 2 * G3 * kx * ky - D_DP * eps["xy"]
    Sr = HB * 2 * _SQ3 * G3 * kx * kz - D_DP * eps["xz"]
    Si = -HB * 2 * _SQ3 * G3 * ky * kz + D_DP * eps["yz"]
    r = np.sqrt(Q * Q + Rr * Rr + Ri * Ri + Sr * Sr + Si * Si)
    return -P + r, -P - r


def gamma_splitting(eps):
    """Splitting of the top two valence bands at k = 0 (eV) and the heavy-hole
    (|3/2,+-3/2> about [001]) fraction of the top band (None when degenerate)."""
    Q = -(B_DP / 2) * (eps["xx"] + eps["yy"] - 2 * eps["zz"])
    R2 = ((_SQ3 / 2) * B_DP * (eps["xx"] - eps["yy"])) ** 2 + (D_DP * eps["xy"]) ** 2
    S2 = (D_DP * eps["xz"]) ** 2 + (D_DP * eps["yz"]) ** 2
    r = np.sqrt(Q * Q + R2 + S2)
    return 2 * r, (None if r < 1e-12 else (1 - Q / r) / 2)


def hole_k_at_energy(direction, band, dE, eps=ZERO, kmax=4.0):
    """|k| (nm^-1) along a direction where band (0 = top, 1 = second) lies dE (eV)
    below the top of the valence band at Gamma. None if that band never reaches
    that energy along this direction (it starts below it)."""
    n = unit(direction)
    E_top = hole_bands(0, 0, 0, eps)[0]
    f = lambda k: hole_bands(*(k * n), eps)[band] - (E_top - dE)
    if f(0.0) <= 0:
        return None
    ks = np.linspace(0, kmax, 129)
    vals = np.array([f(k) for k in ks])
    i = np.argmax(vals <= 0)
    if vals[i] > 0:
        return kmax
    lo, hi = ks[i - 1], ks[i]
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def hole_mass(direction, band=0, dE=0.001, eps=ZERO):
    """Energy-averaged ('secant') hole mass along a direction, hbar^2 k^2 / (2 m0 dE),
    in m0, at depth dE below the band top. Tends to the band-edge curvature mass
    as dE -> 0 for unstrained Si. None if the band does not reach dE."""
    k = hole_k_at_energy(direction, band, dE, eps)
    return None if k is None else HB * k * k / dE


def luttinger_masses():
    """Analytic unstrained band-edge masses along [100], [110], [111] from the
    Luttinger parameters (heavy, light), in m0."""
    hh100, lh100 = 1 / (G1 - 2 * G2), 1 / (G1 + 2 * G2)
    hh111, lh111 = 1 / (G1 - 2 * G3), 1 / (G1 + 2 * G3)
    g110 = np.sqrt(G2 ** 2 + 3 * G3 ** 2)
    hh110, lh110 = 1 / (G1 - g110), 1 / (G1 + g110)
    return {"100": (hh100, lh100), "110": (hh110, lh110), "111": (hh111, lh111)}


def hole_contour(plane_u, plane_v, band, dE, eps=ZERO, n=180):
    """Constant-energy contour of a hole band in the plane spanned by unit vectors
    plane_u, plane_v through Gamma. Returns (ku, kv) arrays in nm^-1, or None."""
    u, v = unit(plane_u), unit(plane_v)
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = []
    for t in th:
        k = hole_k_at_energy(np.cos(t) * u + np.sin(t) * v, band, dE, eps)
        if k is None:
            return None
        r.append(k)
    r = np.array(r)
    return np.append(r * np.cos(th), r[0]), np.append(r * np.sin(th), 0.0)


# ---------------------------------------------------------------- electrons
def valleys(eps=ZERO):
    """The three Delta-valley pairs (axis 0 = [100], 1 = [010], 2 = [001]) under strain.
    Each entry: E (band-edge shift, eV, relative; Xi_u eps_ii plus the shear term
    -eta^2 Delta_BC / 4), eta (dimensionless shear), and the inverse-mass tensor w
    (1/m0 units) in crystal axes: ml(eta) = ml/(1-eta^2) along the valley axis and
    1/mt +- eta/M along the two in-plane <110> diagonals."""
    diag = [eps["xx"], eps["yy"], eps["zz"]]
    shear = [eps["yz"], eps["xz"], eps["xy"]]
    pairs = [(1, 2), (2, 0), (0, 1)]
    out = []
    for ax in range(3):
        eta = float(np.clip(2 * D_SHEAR * shear[ax] / DELTA_BC, -0.95, 0.95))
        E = XI_U * diag[ax] - eta * eta * DELTA_BC / 4
        w = np.zeros((3, 3))
        i, j = pairs[ax]
        w[ax, ax] = (1 - eta * eta) / ML
        w[i, i] = w[j, j] = 1 / MT
        w[i, j] = w[j, i] = eta * MINV
        out.append({"axis": ax, "E": E, "eta": eta, "w": w})
    return out


def transverse_masses_110(eps):
    """Transverse masses of the [001] valley along [110] and [-110] (m0), for
    checking against Ungersboeck/Sverdlov: mt/(1 +- eta mt/M)."""
    w = valleys(eps)[2]["w"]
    n1, n2 = unit((1, 1, 0)), unit((-1, 1, 0))
    return 1 / (n1 @ w @ n1), 1 / (n2 @ w @ n2)


SURFACES = {"001": (0, 0, 1), "110": (1, 1, 0), "111": (1, 1, 1)}


def quantization_masses(surface):
    """Confinement mass m_z = 1 / (n . w . n) of each valley pair for a surface
    normal (unstrained). Reproduces Stern & Howard: (001) 0.916 / 0.19,
    (110) 0.315 / 0.19, (111) 0.258 for all."""
    n = unit(SURFACES[surface])
    return [1 / (n @ v["w"] @ n) for v in valleys(ZERO)]


def inversion_layer(eps, surface, channel, F_MVcm=0.5, T=300.0):
    """Lowest-subband occupancy of the three valley pairs in an inversion layer.

    Triangular-well first subband E0 = (hbar^2/2 m_z)^(1/3) (9 pi q F / 8)^(2/3)
    (Airy zero approximation), 2D DOS mass from the in-plane inverse-mass block
    after folding out the surface normal, Boltzmann occupancy. F_MVcm = 0 gives
    bulk (3D) weighting instead. Returns a dict with per-valley rows and the
    population-weighted transport mass along `channel`."""
    n = unit(SURFACES[surface])
    u = unit(channel)
    if abs(u @ n) > 1e-9:
        raise ValueError("channel must lie in the surface plane")
    v = np.cross(n, u)
    R = np.array([u, v, n])
    kT = KT300 * T / 300.0
    rows = []
    for val in valleys(eps):
        w = R @ val["w"] @ R.T
        if F_MVcm > 0:
            mz = 1 / w[2, 2]
            E0 = (HB / mz) ** (1 / 3) * (9 * np.pi * 0.1 * F_MVcm / 8) ** (2 / 3)
            w2 = w[:2, :2] - np.outer(w[:2, 2], w[:2, 2]) / w[2, 2]
            mdos = 1 / np.sqrt(np.linalg.det(w2))
            weight = 2 * mdos * np.exp(-(val["E"] + E0) / kT)
        else:
            mz, E0, w2 = 1 / w[2, 2], 0.0, w[:2, :2]
            mdos = np.linalg.det(w) ** (-1 / 3)
            weight = 2 * mdos ** 1.5 * np.exp(-val["E"] / kT)
        rows.append({"axis": val["axis"], "mz": mz, "E_strain": val["E"], "E0": E0,
                     "m_channel": 1 / w2[0, 0], "mdos": mdos, "weight": weight})
    tot = sum(r["weight"] for r in rows)
    for r in rows:
        r["pop"] = r["weight"] / tot
    m_eff = 1 / sum(r["pop"] / r["m_channel"] for r in rows)
    return {"rows": rows, "m_transport": m_eff}
