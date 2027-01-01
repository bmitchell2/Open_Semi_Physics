"""
Short-channel electrostatic scale length ("natural length") for planar and
multigate MOSFETs.

Backs the Semiconductor Notes page "FinFET (Multigate MOSFET Electrostatics)".

Model
-----
lambda = sqrt( eps_si * t_si * t_ox / (N * eps_ox) )
(Colinge, Solid-State Electron. 48, 897 (2004); Ferain, Colinge & Colinge,
Nature 479, 310 (2011)). N is the "equivalent number of gates": 1 for a
single gate and 2 for a double gate (FinFET sidewalls). When the gate wraps
further, N depends on the cross-section: N = t_si P / A, with P the gated
perimeter and A the area (see equivalent_gates). The often-quoted 3 for
tri-gate and 4 for gate-all-around hold only for square cross-sections; a
tall fin or a wide sheet is close to 2. For a planar bulk device t_si is replaced by
the maximum depletion depth (Yan, Ourmazd & Lee, IEEE TED 39, 1704, 1992).
Short-channel effects are small when L_g exceeds roughly 5-10 lambda.
This is a first-order parabolic-potential result; it omits quantum
confinement, fringing through spacers, and the (1 + eps_ox t_si/4 eps_si t_ox)
correction of the more exact double-gate forms, which make lambda about 14 to
21 % longer for 5 to 8 nm bodies at 1 nm EOT.

Units: cm.
"""
import numpy as np

from .constants import eps_si, eps_ox


def equivalent_gates(t_si, width, shape="gaa"):
    """Equivalent number of gates N = t_si P / A for a rectangular body.

    t_si  : the thickness used in natural_length (sheet thickness or fin width)
    width : the other dimension (sheet width or fin height), same unit
    shape : "gaa" (all four sides gated), "trigate" (three sides, the bottom
            of the fin ungated) or "double" (the two large sides only)"""
    t, w = float(t_si), float(width)
    if shape == "gaa":
        return 2.0 * (1.0 + t / w)
    if shape == "trigate":
        return 2.0 + t / w
    if shape == "double":
        return 2.0
    raise ValueError("shape must be 'gaa', 'trigate' or 'double'")


def natural_length(t_si, t_ox, n_gates=1.0, eps_s=eps_si, eps_i=eps_ox):
    """Scale length lambda (cm). t_si: body thickness / fin width or bulk
    depletion depth (cm); t_ox: (equivalent) oxide thickness (cm)."""
    return np.sqrt(eps_s * np.asarray(t_si, float) * np.asarray(t_ox, float)
                   / (n_gates * eps_i))


def min_gate_length(t_si, t_ox, n_gates=1.0, ratio=5.0):
    """Gate length (cm) at which L/lambda equals `ratio` (default 5)."""
    return ratio * natural_length(t_si, t_ox, n_gates)
