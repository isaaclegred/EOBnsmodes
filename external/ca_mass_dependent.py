"""
ca_mass_dependent.py

Builds a mass-dependent C_a(M) for the l=|m|=2 f-mode from:

  - A TOV sequence file built around a specific EOS: tov_sequence.dat
      # eps_c [erg/cm^3]               M [Msun]   R [km]
      eps_c (central energy density)   M_sun      R_km
      ...
      This sequence in turn generates an R(M) relationship

  - Universal relations:
      * (1) Zhao & Lattimer 2022 for the non-rotating f-mode dimensionless Omega_f (then converted to dimensional σ0(M,R)): https://arxiv.org/abs/2204.03037 (eq. 27)
      * (2) Haensel et al. 2009 for the Kepler frequency Ω_K(M,R): https://arxiv.org/abs/0901.1268 (eq. 6)
      * (3) Krüger & Kokkotas 2020 for the linear spin coefficient b1: https://arxiv.org/abs/1910.08370 (eq. 5)

  - Tidal EOB model
      * (4) Yu & Lau (2025): https://arxiv.org/abs/2501.13064 (eq. 11)

By combining the linear term in eq. 5 from (3) and eq. 11 from (4) - both in the NS comoving frame - we then construct:
    C_a(M,R) = (σ0 / (m * Ω_K)) * b1

and along the TOV sequence we treat C_a as a function of M alone (using the R(M) relationship emerging from the TOV sequence built with a specific EOS),
C_a(M) ≡ C_a(M, R(M)), and build an interpolant in M named PCHIP (Piecewise Cubic Hermite Interpolating Polynomial: https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html).

Public API:
    - get_pipeline(branch="stable")
    - Ca_of_M(M_sun, pipeline=None, branch="stable")

This file lives in:

    I-Love_tidal-EOB-model/
      eobnsmodes/
        ca_mass_dependent.py
        ca_override.py
        run_waveforms.py
        src/
          waveform.py
        data/
          tov_sequence.dat
"""

from __future__ import annotations
import os
import numpy as np
from scipy.interpolate import PchipInterpolator

# ============================================================
# 0. Physical constants (SI units)
# ============================================================
G_SI    = 6.67430e-11       # m^3 kg^-1 s^-2
c_SI    = 2.99792458e8      # m s^-1
Msun_SI = 1.98847e30        # kg
km_to_m = 1.0e3             # m / km

# Compactness prefactor GM_sun/c^2 in km
R_SUN_GM_OVER_C2_KM = 1.47662504  # km


# ================================================================
# 1. Helpers: compactness and f-mode from Zhao & Lattimer (2022)
# ================================================================

def compactness_beta(M_sun, R_km):
    """
    Dimensionless compactness β = GM / (c^2 R)
    using M in solar masses and R in km.

    β = (GM_sun/c^2) * (M/M_sun) / R
      = (1.47662504 km) * (M_sun) / R_km
    """
    M_sun = np.asarray(M_sun, dtype=float)
    R_km  = np.asarray(R_km,  dtype=float)
    return (R_SUN_GM_OVER_C2_KM * M_sun) / R_km


def omega_fmode_ZL(M_sun, R_km, a_ZL=0.714, p_ZL=1.25):
    """
    Non-rotating l = |m| = 2 f-mode angular frequency σ0(M,R) in rad/s,
    using a Zhao & Lattimer–style universal relation.

    Zhao & Lattimer define a dimensionless f-mode frequency:
        Ω_f ≡ G M σ0 / c^3  (dimensionless),

    and find (for hadronic/hybrid NS EOS) an approximate power-law
    relation in compactness β = GM/(c^2 R):
        Ω_f ≈ a_ZL * β^p_ZL.

    Given M and R, we compute:
        β = GM/(c^2 R) (compactness),
        Ω_f(β) = a_ZL * β^p_ZL (eq. 27 of (1)),
        σ0 = Ω_f c^3 / (G M)  (rad/s).

    a_ZL = 0.714 +/- 0.056 for hadronic NSs (default), 0.711 +/- 0.072 for hybrid stars
    p_ZL = 5/4 = 1.25 for hadronic and hybrid stars (default), 3/2 = 1.5 for pure quark stars (Newtonian trend)


    M_sun : float or array
        Gravitational mass in solar masses.
    R_km : float or array
        Circumferential radius in km.
    """
    M_sun = np.asarray(M_sun, dtype=float)
    R_km  = np.asarray(R_km,  dtype=float)

    M_kg = M_sun * Msun_SI
    beta = compactness_beta(M_sun, R_km)

    Omega_f = a_ZL * beta**p_ZL           # Omega_f = M_geom * sigma0 (dimensionless) and M_geom = G_SI * M_kg / c_SI^3 (in s)
    sigma0  = Omega_f * c_SI**3 / (G_SI * M_kg)    # in rad/s
    return sigma0


def f_fmode_ZL_kHz(M_sun, R_km, a_ZL=0.714, p_ZL=1.25):
    """
    Convenience wrapper: non-rotating f-mode frequency in kHz.
    """
    sigma0 = omega_fmode_ZL(M_sun, R_km, a_ZL=a_ZL, p_ZL=p_ZL)
    f_Hz = sigma0 / (2.0 * np.pi)
    return f_Hz * 1.0e-3


# ============================================================
# 2. Kepler (mass-shedding) frequency Ω_K(M,R)
#    Haensel–Zdunik–Bejger–Lattimer (2009) universal fit:
#
#      f_K ≈ C_NS * (M/M_sun)^{1/2} (R/10 km)^{-3/2}  [kHz] (eq. 6 of (2)),
#
#    with C_NS ≈ 1.08 kHz for realistic hadronic EOS.
# ============================================================

def fK_HZBL_Hz(M_sun, R_km, C_NS_kHz=1.08):
    """
    Kepler/mass-shedding frequency f_K(M,R) in Hz,
    using the Haensel et al. universal relation:

        f_K ≈ C_NS_kHz * (M/M_sun)^{1/2} (R/10 km)^{-3/2} kHz (eq. 6 of (2)).
    """
    M_sun = np.asarray(M_sun, dtype=float)
    R_km  = np.asarray(R_km,  dtype=float)

    f_kHz = C_NS_kHz * (M_sun**0.5) * (10.0 / R_km)**1.5
    return f_kHz * 1.0e3  # Hz


def OmegaK_HZBL(M_sun, R_km, C_NS_kHz=1.08):
    """
    Kepler angular frequency Ω_K(M,R) in rad/s.
    """
    f_K_Hz = fK_HZBL_Hz(M_sun, R_km, C_NS_kHz=C_NS_kHz)
    return 2.0 * np.pi * f_K_Hz


# ============================================================
# 3. Linear-in-spin coefficient C_a from Krüger & Kokkotas 2020
#
#    Krüger & Kokkotas (KK) comoving-frame fit (schematic):
#
#       σ_c / σ0 = 1 + b1 (Ω/Ω_K) + b2 (Ω/Ω_K)^2 (eq. 5 of (3)).
#
#    To leading order in Ω (slow rotation),
#
#       σ_c ≈ σ0 (1 + b1 Ω/Ω_K).
#
#    Yu & Lau’s EOB notation:
#
#       σ_c ≈ σ0 + m_a C_a Ω,
#
#    so we identify:
#
#       m_a C_a Ω = σ0 b1 Ω/Ω_K  ⇒  C_a = (σ0 b1) / (m_a Ω_K).
#
#    We use b1 for the l=|m|=2 f-mode from KK's universal fits:
#
#      - Stable (co-rotating) branch:   b1 ≈ -0.235
#      - Unstable (counter-rotating):   b1 ≈  0.517
# ============================================================

def Ca_from_KK(
    M_sun,
    R_km,
    branch="stable",
    l=2,
    m=2,
    a_ZL=0.714,
    p_ZL=1.25,
    C_NS_kHz=1.08
):
    """
    Compute the linear-in-Ω spin coefficient C_a(M,R) for the l=|m|=2 f-mode.

    Formula:
        C_a = (σ0 / (m Ω_K)) * b1,

    where:
      - σ0(M,R) is extracted from Zhao & Lattimer 2022 (relativistic non-rotating star),
      - Ω_K(M,R) is extracted from Haensel et al. 2009 (mass-shedding),
      - b1 is the linear-in-spin splitting coefficient in KK's comoving-frame fit.

    Returns
    -------
    Ca : float or array
        Dimensionless linear-in-spin coefficient C_a.
    sigma0 : float or array
        Non-rotating f-mode angular frequency σ0 [rad/s].
    OmegaK : float or array
        Kepler angular frequency Ω_K [rad/s].
    """
    M_sun = np.asarray(M_sun, dtype=float)
    R_km  = np.asarray(R_km,  dtype=float)

    if branch.lower().startswith("st"):
        b1 = -0.235  # stable co-rotating branch
    elif branch.lower().startswith("un"):
        b1 = 0.517   # unstable counter-rotating branch
    else:
        raise ValueError("branch must be 'stable' or 'unstable'")

    sigma0 = omega_fmode_ZL(M_sun, R_km, a_ZL=a_ZL, p_ZL=p_ZL)
    OmegaK = OmegaK_HZBL(M_sun, R_km, C_NS_kHz=C_NS_kHz)

    Ca = b1 * sigma0 / (m * OmegaK)
    return Ca, sigma0, OmegaK


# ============================================================
# 4. Pipeline builder from TOV sequence
# ============================================================

def _build_pipeline_from_tov(
    tov_filename: str,
    branch: str = "stable",
    a_ZL: float = 0.714,
    p_ZL: float = 1.25,
    C_NS_kHz: float = 1.08,
    M_min: float | None = None,
    M_max: float | None = None,
):
    """
    Build an EOB-ready pipeline from a TOV sequence file from a specific EoS (SLy).

    Input file format (tov_sequence.dat):
        # eps_c [erg/cm^3]   M [Msun]   R [km]
        eps_c   M_sun   R_km

    Returns
    -------
    pipeline : dict
        {
          "eps_c": eps_c_array,
          "M_sun": M_array,
          "R_km":  R_array,
          "sigma0": sigma0_array,
          "OmegaK": OmegaK_array,
          "Ca": Ca_array,
          "f0_kHz": f0_kHz_array,

          "sigma0_of_M": PchipInterpolator,
          "OmegaK_of_M": PchipInterpolator,
          "Ca_of_M": PchipInterpolator,
        }
    """
    data = np.loadtxt(tov_filename, comments="#")
    eps_c = data[:, 0]
    M_sun = data[:, 1]
    R_km  = data[:, 2]

    # Optional mass cuts
    mask = np.ones_like(M_sun, dtype=bool)
    if M_min is not None:
        mask &= (M_sun >= M_min)
    if M_max is not None:
        mask &= (M_sun <= M_max)

    eps_c = eps_c[mask]
    M_sun = M_sun[mask]
    R_km  = R_km[mask]

    # Compute C_a, σ0, Ω_K along the sequence
    Ca, sigma0, OmegaK = Ca_from_KK(
        M_sun,
        R_km,
        branch=branch,
        l=2,
        m=2,
        a_ZL=a_ZL,
        p_ZL=p_ZL,
        C_NS_kHz=C_NS_kHz
    )
    f0_kHz = sigma0 / (2.0 * np.pi) * 1.0e-3

    # Sort by mass for interpolation
    idx = np.argsort(M_sun)
    eps_c  = eps_c[idx]
    M_sun  = M_sun[idx]
    R_km   = R_km[idx]
    Ca     = Ca[idx]
    sigma0 = sigma0[idx]
    OmegaK = OmegaK[idx]
    f0_kHz = f0_kHz[idx]

    # Monotone cubic (PCHIP) interpolators in M
    sigma0_of_M = PchipInterpolator(M_sun, sigma0)
    OmegaK_of_M = PchipInterpolator(M_sun, OmegaK)
    Ca_of_M_int = PchipInterpolator(M_sun, Ca)

    pipeline = {
        "eps_c": eps_c,
        "M_sun": M_sun,
        "R_km":  R_km,
        "sigma0": sigma0,
        "OmegaK": OmegaK,
        "Ca": Ca,
        "f0_kHz": f0_kHz,
        "sigma0_of_M": sigma0_of_M,
        "OmegaK_of_M": OmegaK_of_M,
        "Ca_of_M": Ca_of_M_int,
    }
    return pipeline


# ============================================================
# 5. Public API: cached, mass-dependent C_a(M)
#
# This section provides a lightweight public interface on top of
# the pipeline constructed in Section 4.
#
# No new physics is introduced here. In particular:
#   - The definition of C_a follows directly from Secs. 2–3.
#   - All EOS and mass dependence is computed once in Section 4
#     using a TOV sequence and universal relations.
#
# Section 5 only:
#   - Lazily builds the pipeline on first use,
#   - Caches it to avoid repeated expensive recomputation,
#   - Exposes safe, mass-only accessors (e.g. C_a(M)) suitable
#     for repeated evaluation inside EOB waveform generation.
# ============================================================

# Simple cache so we only build the pipeline once per branch / path
_PIPELINE_CACHE: dict[tuple[str, str], dict] = {}


def get_pipeline(
    branch: str = "stable",
    tov_filename: str | None = None,
) -> dict:
    """
    Load (or reuse) the mass-dependent C_a(M) pipeline.

    Parameters
    ----------
    branch : {"stable", "unstable"}
        Krüger & Kokkotas 2020 f-mode branch used for b1.
    tov_filename : str or None
        Path to 'tov_sequence.dat'. If None, we infer:

            tov_filename = <this file>/data/tov_sequence.dat

    Returns
    -------
    pipeline : dict
        See _build_pipeline_from_tov() for structure.
    """
    # Default path: <this file>/data/tov_sequence.dat
    if tov_filename is None:
        this_dir = os.path.dirname(os.path.abspath(__file__))
        tov_filename = os.path.join(this_dir, "data", "tov_sequence.dat")

    tov_filename = os.environ.get("EOBNSMODES_TOV_FILE", tov_filename)

    key = (branch, os.path.abspath(tov_filename))

    if key in _PIPELINE_CACHE:
        return _PIPELINE_CACHE[key]

    if not os.path.exists(tov_filename):
        raise FileNotFoundError(
            f"[ca_mass_dependent] Could not find TOV file '{tov_filename}'. "
            "Make sure tov_sequence.dat is in your project root or pass an "
            "explicit path to get_pipeline()."
        )

    print(f"[ca_mass_dependent] Building C_a(M) pipeline from '{tov_filename}' "
          f"(branch='{branch}')...")
    pipeline = _build_pipeline_from_tov(tov_filename=tov_filename, branch=branch)

    print(f"[ca_mass_dependent]  -> {len(pipeline['M_sun'])} models in mass range "
          f"{pipeline['M_sun'][0]:.3f}–{pipeline['M_sun'][-1]:.3f} Msun")

    _PIPELINE_CACHE[key] = pipeline
    return pipeline


def Ca_of_M(
    M_sun: float,
    pipeline: dict | None = None,
    branch: str = "stable",
    tov_filename: str | None = None,
) -> float:
    """
    Evaluate C_a(M) for the l=|m|=2 f-mode at a given mass.

    Parameters
    ----------
    M_sun : float
        Mass in solar masses.
    pipeline : dict or None
        Pre-built pipeline from get_pipeline(). If None, we call
        get_pipeline(branch, tov_filename).
    branch : str
        Only used if pipeline is None.
    tov_filename : str or None
        Only used if pipeline is None.

    Returns
    -------
    Ca : float
        Dimensionless C_a(M) for the given mass.
    """
    if pipeline is None:
        pipeline = get_pipeline(branch=branch, tov_filename=tov_filename)

    Ca_interp = pipeline["Ca_of_M"]
    M_grid = pipeline["M_sun"]

    M_min = float(M_grid[0])
    M_max = float(M_grid[-1])

    # Clamp mass to interpolation domain to avoid crazy extrapolations
    M_eval = float(M_sun)
    if M_eval < M_min:
        M_eval = M_min
    elif M_eval > M_max:
        M_eval = M_max

    return float(Ca_interp(M_eval))
