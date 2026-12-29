"""
Dose-averaged hole mobility of a boron implant versus energy and dose.

The sheet conductance of an implanted layer is q * integral(p mu(p) dx), so
the mobility that sets sheet resistance is the dose-weighted mean

    mu_avg = integral(N mu(N) dx) / integral(N dx),   Rs = 1/(q Q mu_avg).

For a fixed profile shape mu_avg depends only on Q/dRp (the peak
concentration), so an energy-dose map is the bulk mu(N) curve stretched by
the energy dependence of the straggle.

Assumptions: 100% activation, no diffusion, no channeling, whole dose in the
silicon, no surface or junction depletion. Not valid where the peak exceeds
the electrically active boron limit (roughly 1e20 cm^-3; e.g. 10 keV, 1e15).

Mobility fits (300 K / 23 C, cm^2/Vs versus boron density in cm^-3)
- masetti : Masetti, Severi, Solmi, IEEE T-ED 30, 764 (1983). Its
  44.9 / 470.5 / 0.719 constants are the NBS SP 400-64 (Thurber 1981) fit.
- nist    : Thurber/ASTM F723 resistivity fit, rho(N), at 23 C. It is per
  boron ATOM, so incomplete ionization is included.
- arora   : Arora, Hauser, Roulston, IEEE T-ED 29, 292 (1982), 300 K.
  Masetti and Arora constants are as commonly quoted, not re-read from the
  original papers; the NBS constants were checked against SP 400-64.

Range data: RANGE_* is an approximate SRIM/LSS-type table (100 keV checked
against a TRIM-95 value of 306 / 66.7 nm). Skewness and kurtosis are from
implant_bca (amorphous Si, 7 deg tilt). Kurtosis is raised to just above
the Pearson IV bound where the Monte Carlo value falls below it.

Units: energy keV, dose cm^-2, depth nm, concentration cm^-3.
"""
import numpy as np
from .implant_profiles import pearson4_profile, pearson4_beta_min

Q_E = 1.602177e-19
_trapz = getattr(np, "trapezoid", None) or np.trapz

RANGE_E = np.array([5, 10, 20, 30, 50, 100, 150, 200, 300, 500, 1000.])
RANGE_RP = np.array([20, 38, 72, 106, 170, 307, 430, 535, 725, 1050, 1760.])
RANGE_DRP = np.array([11, 18, 30, 39, 52, 71, 83, 92, 106, 125, 150.])
_CR = np.polyfit(np.log(RANGE_E), np.log(RANGE_RP), 3)
_CS = np.polyfit(np.log(RANGE_E), np.log(RANGE_DRP), 3)

MOMENT_E = np.array([10, 20, 50, 100, 200, 500, 1000.])
MOMENT_SKEW = np.array([0.07, -0.16, -0.55, -0.95, -1.35, -1.87, -2.39])
MOMENT_KURT = np.array([2.46, 2.54, 3.03, 4.06, 5.89, 9.24, 14.47])

# smooth fits in ln(E), so energy derivatives have no kinks
_CG = np.polyfit(np.log(MOMENT_E), MOMENT_SKEW, 3)
_CB = np.polyfit(np.log(MOMENT_E), np.log(MOMENT_KURT), 3)


def boron_moments(E_keV):
    """(Rp nm, dRp nm, skewness, kurtosis) of boron in Si, 10-1000 keV."""
    l = np.log(E_keV)
    g = np.polyval(_CG, l)
    b = np.exp(np.polyval(_CB, l))
    b = max(b, 1.02 * pearson4_beta_min(g))
    return np.exp(np.polyval(_CR, l)), np.exp(np.polyval(_CS, l)), g, b


def mobility_masetti(N):
    N = np.maximum(np.asarray(N, float), 1e10)
    return (44.9 * np.exp(-9.23e16 / N) + 470.5 / (1 + (N / 2.23e17) ** 0.719)
            - 29.0 / (1 + (6.1e20 / N) ** 2))


def mobility_nist(N):
    N = np.maximum(np.asarray(N, float), 1e10)
    qrhoN = 1.602e-19 * (1.305e16 + 1.133e17 / (1 + (2.58e-19 * N) ** -0.737))
    return 1 / qrhoN


def mobility_arora(N):
    N = np.maximum(np.asarray(N, float), 1e10)
    return 54.3 + 406.9 / (1 + (N / 2.35e17) ** 0.88)


MOBILITY_MODELS = {"masetti": mobility_masetti, "nist": mobility_nist,
                   "arora": mobility_arora}


def implant_profile(E_keV, dose_cm2, shape="pearson", n=1500):
    """Depth grid (nm) and concentration (cm^-3); shape 'pearson'|'gaussian'."""
    r, s, g, b = boron_moments(E_keV)
    x = np.linspace(0, r + 7 * s, n)
    if shape == "gaussian":
        g, b = 0.0, 3.0
    elif shape != "pearson":
        raise ValueError("shape must be 'pearson' or 'gaussian'")
    return x, pearson4_profile(x, dose_cm2, r, s, g, b)


def average_mobility(E_keV, dose_cm2, model="masetti", shape="pearson"):
    """Dose-weighted mean hole mobility (cm^2/Vs)."""
    x, c = implant_profile(E_keV, dose_cm2, shape)
    return _trapz(c * MOBILITY_MODELS[model](c), x) / _trapz(c, x)


def sheet_resistance(E_keV, dose_cm2, **kw):
    """Ideal sheet resistance (ohm/sq), fully activated."""
    return 1 / (Q_E * dose_cm2 * average_mobility(E_keV, dose_cm2, **kw))


def mobility_map(E_keV, dose_cm2, model="masetti", shape="pearson"):
    """mu_avg[dose, energy] on 1-D energy and dose axes."""
    D = np.asarray(dose_cm2, float)
    out = np.empty((D.size, len(E_keV)))
    f = MOBILITY_MODELS[model]
    for j, E in enumerate(E_keV):
        x, c1 = implant_profile(E, 1.0, shape)
        c = D[:, None] * c1
        out[:, j] = _trapz(c * f(c), x, axis=1) / _trapz(c, x, axis=1)
    return out


def dose_exponent(M, dose_cm2):
    """m = -d ln(mu)/d ln(dose): % mobility lost per 1% more dose (local)."""
    return -np.gradient(np.log(M), np.log(dose_cm2), axis=0)


def steepest_dose(E_keV, model="masetti", shape="pearson"):
    """Dose (cm^-2) where dose_exponent peaks at each energy (parabolic
    refinement of the grid maximum)."""
    D = np.logspace(12, 15, 121)
    S = dose_exponent(mobility_map(E_keV, D, model, shape), D)[1:-1]
    l = np.log10(D)[1:-1]
    i = np.clip(S.argmax(0), 1, len(l) - 2)
    k = np.arange(S.shape[1])
    a, b, c = S[i - 1, k], S[i, k], S[i + 1, k]
    return 10 ** (l[i] + 0.5 * (a - c) / (a - 2 * b + c) * (l[1] - l[0]))


def rs_sensitivities(E_keV, dose_cm2, model="masetti", shape="pearson"):
    """Local log-sensitivities of ideal Rs = 1/(q Q mu), as positive
    '% Rs drop per 1% increase' maps [dose, energy].

    Returns dict with
    dose   : 1 - m. More dose adds holes (1) but costs mobility (m).
    energy : d ln(mu)/d ln(E). Dose is fixed, so only mobility moves.
    width  : m. Stretching the profile at fixed dose dilutes it exactly as
             lowering the dose does, since mu depends only on dose/width.
    with m = dose_exponent.
    """
    M = mobility_map(E_keV, dose_cm2, model, shape)
    m = dose_exponent(M, np.asarray(dose_cm2, float))
    return {"dose": 1 - m, "width": m,
            "energy": np.gradient(np.log(M), np.log(E_keV), axis=1)}
