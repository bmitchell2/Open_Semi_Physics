"""
MOS-capacitor C-V from a BSIM4 compact model in ngspice.

The device is an NMOS with source, drain and body tied to one node (the
usual MOS-capacitor connection). An optional DC bias on that tied node is
supported. The gate is swept, and Cgg is extracted at each bias from the
AC small-signal admittance, Cgg = Im(Y)/(2 pi f), all points in one
ngspice batch run (internal op-point capacitances such as @m1[cgg] are not
exposed in ngspice-42).

The default card is BSIM4 (level 54, version 4.8) with its built-in
parameter defaults plus TOXE/TOXP/TOXM = 2 nm, NDEP = 1e18 cm^-3,
VTH0 = 0.35 V, capMod = 2 and all overlap/fringe capacitances set to zero,
so that Cgg is the intrinsic capacitance only. It is a self-consistent
illustrative device, not a calibrated process.

Verified (2026-12-03, ngspice-42):
  * A DC bias V_B on the tied S/D/B node reproduces the V_B = 0 curve
    translated by exactly V_B along the gate axis (max relative
    difference 0.0 on a 31-point grid): with S/D/B tied the device only
    sees V_GB, so there is no body effect and no change of shape.
  * NOFF stretches the depletion-to-inversion transition: the gate
    voltage at which C reaches 95% of its plateau moves from 0.50 V
    (defaults) to 1.17 V at NOFF = 10. MOIN = 5 moves it to 0.67 V.
    Neither shifts the plateau. CV-fit parameters therefore produce
    stretches of a few hundred mV to about a volt, not several volts.
"""
import re
import shutil
import subprocess
import tempfile
import os

import numpy as np

BSIM4_BASE = ("level=54 version=4.8 toxe=2e-9 toxp=2e-9 toxm=2e-9 ndep=1e18 "
              "vth0=0.35 capmod=2 cgso=0 cgdo=0 cgbo=0 cf=0")


def ngspice_available():
    return shutil.which("ngspice") is not None


def bsim4_moscap_cv(vg, extra="", vb=0.0, f=1e6, W=10e-6, L=10e-6,
                    base=BSIM4_BASE):
    """Gate capacitance Cgg (F) of an S/D/B-tied NMOS versus gate voltage.

    vg : array of absolute gate voltages (V).
    extra : additional model-card parameters, e.g. "noff=10".
    vb : DC voltage on the tied source/drain/body node (V).
    f : small-signal frequency (Hz). The default model is quasi-static,
        so f does not change the result unless an NQS flag is set.
    W, L : gate width and length (m).
    """
    vg = np.asarray(vg, dtype=float)
    pts = " ".join(f"{v:.6f}" for v in vg)
    net = f"""moscap cv
.model NM nmos {base} {extra}
M1 sdb g sdb sdb NM L={L} W={W}
Vb sdb 0 DC {vb}
Vg g 0 DC 0 AC 1
.control
set noaskquit
foreach v {pts}
 alter Vg dc = $v
 ac lin 1 {f} {f}
 print imag(vg#branch)
end
.endc
.end
"""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "cv.cir")
        with open(path, "w") as fh:
            fh.write(net)
        out = subprocess.run(["ngspice", "-b", path], capture_output=True,
                             text=True).stdout
    vals = [abs(float(x)) for x in
            re.findall(r"imag\(vg#branch\)\s*=\s*([\-0-9.eE+]+)", out)]
    if len(vals) != len(vg):
        raise RuntimeError("ngspice output could not be parsed:\n" + out[-2000:])
    return np.array(vals) / (2 * np.pi * f)


def transition_voltage(vg, c, fraction=0.95):
    """Gate voltage, past the C-V minimum, where C first reaches
    `fraction` of its maximum. A simple measure of how stretched the
    depletion-to-inversion rise is."""
    vg = np.asarray(vg, dtype=float)
    c = np.asarray(c, dtype=float)
    i = int(np.argmin(c))
    target = fraction * c.max()
    j = i + int(np.argmax(c[i:] >= target))
    return float(vg[j])
