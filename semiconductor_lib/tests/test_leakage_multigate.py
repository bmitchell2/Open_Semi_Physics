import numpy as np
from semiconductor_lib import leakage, multigate
from semiconductor_lib.constants import q, eps_si


def test_neff_limits():
    assert np.isclose(leakage.n_eff(1e16, 1e20), 1e16, rtol=1e-3)
    assert np.isclose(leakage.n_eff(1e18, 1e18), 5e17)


def test_peak_field_matches_depletion_approx():
    # symmetric check against E = 2 V / W
    NA, ND, VR = 1e16, 5e16, 2.5
    Vbi = leakage.built_in_potential(NA, ND)
    W = np.sqrt(2 * eps_si / q * (1/NA + 1/ND) * (Vbi + VR))
    assert np.isclose(leakage.peak_field(NA, ND, VR), 2 * (Vbi + VR) / W, rtol=1e-9)
    # value in the PN Junction Electrostatics worked example: 91.6 kV/cm
    assert abs(leakage.peak_field(NA, ND, VR) - 91.6e3) / 91.6e3 < 0.01


def test_btbt_constant_and_monotonic():
    B = leakage.btbt_B(0.2, 1.12)
    assert 3.5e7 < B < 3.7e7
    E = np.logspace(5.5, 6.5, 20)
    J = leakage.btbt_current_density(E, 1.0)
    assert np.all(np.diff(J) > 0)
    # ~1 A/cm^2 near 2 MV/cm for m* = 0.2 m0 (Taur & Ning magnitude)
    J2 = leakage.btbt_current_density(2e6, 1.0)
    assert 0.1 < J2 < 10


def test_btbt_rises_with_pocket_doping():
    Np = np.array([1e18, 3e18, 1e19])
    E = leakage.peak_field(Np, 1e20, 1.2)
    J = leakage.btbt_current_density(E, 1.2, B_override=2.0e7)
    assert np.all(np.diff(J) > 0)
    assert J[-1] / J[0] > 1e3


def test_gidl_surface_field():
    # 2 nm oxide, V_DG = 2.4 V: (2.4-1.2)/(3 x 2e-7) = 2 MV/cm
    Es = leakage.gidl_surface_field(2.4, 2e-7, eps_ratio=3.0)
    assert np.isclose(Es, 2.0e6)
    assert leakage.gidl_surface_field(1.0, 2e-7) == 0.0


def test_natural_length():
    # DG, t_si = 10 nm, t_ox = 1 nm: sqrt(3*10*1/2) = 3.87 nm
    lam = multigate.natural_length(10e-7, 1e-7, 2) / 1e-7
    assert abs(lam - np.sqrt(3.0 * 10 / 2)) < 0.02
    # more gates -> shorter lambda; thinner body -> shorter lambda
    assert multigate.natural_length(10e-7, 1e-7, 3) < multigate.natural_length(10e-7, 1e-7, 2)
    assert multigate.natural_length(5e-7, 1e-7, 2) < multigate.natural_length(10e-7, 1e-7, 2)
    assert np.isclose(multigate.min_gate_length(10e-7, 1e-7, 2),
                      5 * multigate.natural_length(10e-7, 1e-7, 2))


def test_equivalent_gates_against_laplace():
    """N = t P / A against a 2-D Laplace eigenvalue solution of the
    cross-section (silicon in a 1 nm oxide shell, gate at zero potential)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla

    def lam2d(t, w, trigate, tox=1.0, d=0.25):
        bot = 0.0 if trigate else tox
        nx, ny = int(round((t + 2 * tox) / d)), int(round((w + tox + bot) / d))
        x, y = (np.arange(nx) + .5) * d - tox, (np.arange(ny) + .5) * d - bot
        si = ((x > 0) & (x < t))[:, None] & ((y > 0) & (y < w))[None, :]
        e = np.where(si, 11.7, 3.9)
        idx = np.arange(nx * ny).reshape(nx, ny)
        A = sp.lil_matrix((nx * ny, nx * ny))
        for i in range(nx):
            for j in range(ny):
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    a, b = i + di, j + dj
                    if 0 <= a < nx and 0 <= b < ny:
                        g = 2 * e[i, j] * e[a, b] / (e[i, j] + e[a, b])
                        A[idx[i, j], idx[a, b]] -= g
                    elif trigate and b < 0:
                        g = 0.0                      # no gate under the fin
                    else:
                        g = 2 * e[i, j]
                    A[idx[i, j], idx[i, j]] += g
        k2 = sla.eigsh((A / d ** 2).tocsc(), k=1, M=sp.diags(e.ravel()).tocsc(),
                       sigma=0, which="LM")[0][0]
        return 1 / np.sqrt(k2)

    eg = multigate.equivalent_gates
    assert eg(5, 5) == 4 and eg(5, 5, "trigate") == 3 and eg(5, 1e9) < 2.001
    lam = lambda t, N: multigate.natural_length(t * 1e-7, 1e-7, N) / 1e-7
    sheet, fin = lam(5, eg(5, 30)), lam(6, eg(6, 50, "trigate"))
    # the formula is 15-25 % short in absolute terms but ranks shapes correctly
    n_sheet, n_fin = lam2d(5, 30, False), lam2d(6, 50, True)
    assert 1.1 < n_sheet / sheet < 1.3 and 1.1 < n_fin / fin < 1.3
    assert abs((sheet / fin) / (n_sheet / n_fin) - 1) < 0.03
