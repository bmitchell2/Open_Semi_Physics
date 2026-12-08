"""
Zero-gate-bias operating point of an n+ poly / SiO2 / p-Si MOS stack.

With the gate shorted to the body (V_G = 0) the contact potential
-phi_ms = E_g/2q + phi_F is not "applied bias": it is the equilibrium
built-in potential between the n+ gate and the p body, exactly like the
built-in voltage of an n+/p junction. It divides between the oxide and
the silicon so that the gate charge C_ox*V_ox balances the depletion
charge q*N_A*W.

Verified (2026-12-03) against semiconductor_lib.electrostatics:
  N_A = 1e17, t_ox = 5 nm : V_FB = -0.977 V, V_T = +0.098 V,
      psi_s(0) = 0.752 V (90% of 2 phi_F = 0.833 V), V_ox = 0.225 V,
      W = 98.6 nm (95% of W_dmax = 103.8 nm), about 1.4 decades below V_T.
  N_A = 1e18, t_ox = 2 nm : V_FB = -1.036 V, V_T = +0.242 V,
      psi_s(0) = 0.752 V (79% of 2 phi_F = 0.952 V), V_ox = 0.284 V
      (1.4 MV/cm), W = 31.2 nm (89% of W_dmax), about 3.4 decades below V_T.
  Gate charge and depletion charge agree to within 2% (depletion
  approximation for W).
In both cases the surface sits in weak inversion (phi_F < psi_s < 2 phi_F):
the subthreshold "off" state of an enhancement NMOS.
"""
import numpy as np

from . import constants as K
from . import electrostatics as es

E_G_SI = 1.12  # eV, 300 K


def zero_bias_point(N_A, t_ox, T=300.0, Q_ox=0.0):
    """Electrostatic state at V_G = 0 for an n+ poly gate on p-type Si.

    N_A : acceptor doping (cm^-3). t_ox : oxide thickness (cm).
    Q_ox : effective oxide sheet charge (C/cm^2), positive makes V_FB more
    negative. Returns a dict of potentials (V), widths (cm), charges
    (C/cm^2), subthreshold swing (mV/dec) and decades of current below V_T.
    """
    Cox = K.eps_ox / t_ox
    phiF = es.fermi_potential_p(N_A, T)
    VFB = -(E_G_SI / 2 + phiF) - Q_ox / Cox
    VT = VFB + es.threshold_voltage(N_A, Cox, T)
    psi = float(es.solve_psi_s(np.array([-VFB]), N_A, Cox, T)[0])
    Vox = -VFB - psi
    W = np.sqrt(2 * K.eps_si * psi / (K.q * N_A))
    Wmax = es.max_depletion_width(N_A, T)
    Vt = K.thermal_voltage(T)
    S = 1000 * Vt * np.log(10) * (1 + (K.eps_si / Wmax) / Cox)
    if psi <= 0:
        regime = "accumulation" if psi < 0 else "flat band"
    elif psi < phiF:
        regime = "depletion"
    elif psi < 2 * phiF:
        regime = "weak inversion"
    else:
        regime = "strong inversion"
    return {
        "Cox": Cox, "phiF": phiF, "VFB": VFB, "VT": VT,
        "psi_s": psi, "V_ox": Vox, "E_ox": Vox / t_ox,
        "W": W, "W_dmax": Wmax,
        "Q_gate": Cox * Vox, "Q_dep": K.q * N_A * W,
        "S_mV_per_dec": S, "decades_below_VT": VT * 1000 / S,
        "regime": regime,
    }


def body_bias_for_vt_shift(delta_VT, gamma, two_phiF):
    """Source-to-body reverse bias (V) needed to raise V_T by delta_VT
    through the body effect, Delta V_T = gamma (sqrt(2phiF + V_SB) - sqrt(2phiF))."""
    return (np.sqrt(two_phiF) + delta_VT / gamma) ** 2 - two_phiF
