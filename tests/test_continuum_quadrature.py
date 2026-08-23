# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Accuracy + equivalence test for the continuum-DOS defect quadrature (plan-5).

For a continuum of gap states (``E=None``) the grain-boundary charge and
recombination source terms are integrals over the band gap, evaluated at every
Newton step and site. Plan-5 replaced the per-site adaptive ``scipy.integrate.quad``
loop with a fixed-order Gauss-Legendre rule vectorized over (sites x energy
nodes), selected by ``sesame.defects.INTEGRATION_METHOD`` ('gauss' default, 'quad'
retained as the reference path). This module validates that default.

Method. The energy integral is over the *dimensionless* variable E/kT; the gap
``[-Eg/2, +Eg/2]`` is ~58 wide at Eg=1.5 eV (~93 at 2.4 eV), and the source-term
features are O(1) wide inside it. We check the eight integrated quantities
(``rho``, ``r`` and their six derivatives) against an INDEPENDENT dense composite
-Simpson reference -- a different quadrature rule on a fine uniform grid, which
cannot share a Gauss-specific artifact -- across six physical corners:

  1. mid-gap, uniform (float) DOS
  2. edge-peaked exponential (callable) DOS
  3. asymmetric capture, sigma_e = 100 sigma_h
  4. depleted, n << p (np < ni^2)
  5. inverted, n >> p
  6. heterojunction: per-site band gap varies along the defect line

Gauss (K=256) must match the dense reference to <= 1e-9 in every corner. The
retained 'quad' path is also exercised (it must run and return finite arrays of
the right shape). A final test pins the plan-5 finding that quad -- not gauss --
is the inaccurate method: on a wide gap it under-resolves the integrand and
deviates from the dense reference far more than gauss, while falsely reporting
convergence.

Nothing here solves anything: the defect source terms depend only on the carrier
densities (n, p) passed to ``defectsF``/``defectsJ``, so each corner sets n and p
directly at the defect sites to hit its regime. Fast and deterministic.
"""
import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.constants import m_e, epsilon_0

import sesame
import sesame.defects as D
from sesame.defects import defectsF, defectsJ


# Number of points in the dense composite-Simpson reference grid (odd -> even
# number of intervals). At this resolution the reference is converged well below
# the 1e-9 gate: h ~ 58/8e4 ~ 7e-4 dimensionless, Simpson error ~ h^4 ~ 1e-13.
_DENSE_M = 80001

# Order of the eight arrays exactly as defectsJ / defectsF produce them, with the
# sign each is stored with (defectsJ does -= on the two 'defp' derivatives).
_KEYS = ("rho", "r", "drho_dv", "drho_defn", "drho_defp", "dr_defn", "dr_defp", "dr_dv")


# --------------------------------------------------------------------------- #
# System / state construction
# --------------------------------------------------------------------------- #
_LX, _LY = 3e-4, 3e-4
_GB_P1 = (0.3e-4, 1.5e-4)
_GB_P2 = (2.7e-4, 1.5e-4)

# Distinct effective masses (ve != vh) so the charge integrand is not an odd
# function of E in the symmetric n=p / sigma_e=sigma_h corners -- otherwise rho
# and dr_dv would be exact structural zeros, and a relative comparison against a
# true zero is meaningless. Combined with n != p states below, every one of the
# eight integrated quantities is genuinely non-degenerate in every corner.
_MAT = {'Nc': 8e17, 'Nv': 1.8e19, 'Eg': 1.5, 'epsilon': 9.4, 'Et': 0,
        'mass_e': 0.25, 'mass_h': 0.5,
        'mu_e': 320, 'mu_h': 40, 'tau_e': 10e-9, 'tau_h': 10e-9}


def _base_builder():
    x = np.linspace(0, _LX, 30)
    y = np.linspace(0, _LY, 20)
    return sesame.Builder(x, y)


def build_system(Eg=1.5, dos=1e14, sigma_e=1e-15, sigma_h=None, hetero=False):
    """A small 2D system with a continuum grain boundary matching the corner."""
    sys = _base_builder()
    if hetero:
        # Two gaps split at x = Lx/2, so the defect line (y = 1.5 um, x from 0.3
        # to 2.7 um) straddles both -> sys.Eg varies per defect site.
        left = dict(_MAT); left['Eg'] = 1.2
        right = dict(_MAT); right['Eg'] = 1.8
        sys.add_material(left, lambda pos: pos[0] < _LX / 2)
        sys.add_material(right, lambda pos: pos[0] >= _LX / 2)
    else:
        mat = dict(_MAT); mat['Eg'] = Eg
        sys.add_material(mat)
    sys.add_donor(1e17, lambda pos: pos[0] < 1e-4)
    sys.add_acceptor(1e15, lambda pos: pos[0] >= 1e-4)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 1e7, 1e7, 1e7)
    sys.add_defects([_GB_P1, _GB_P2], dos, sigma_e, sigma_h=sigma_h,
                    E=None, transition=(1, -1))
    return sys


def gb_sites(sys):
    return np.asarray(sys.defects_list[0].sites, dtype=int)


def set_state(sys, rn, rp):
    """Full-length (n, p) with the defect sites forced to n = rn*ni, p = rp*ni.

    Only n[sites], p[sites] are read by the defect source terms; rn*rp != 1 keeps
    the recombination term (np - ni^2) non-degenerate. ni is the per-site
    intrinsic density (matches sys.ni and the code's ni2 = sys.ni**2 exactly)."""
    ni = np.sqrt(sys.Nc * sys.Nv) * np.exp(-sys.Eg / 2)
    n = ni.copy()
    p = ni.copy()
    s = gb_sites(sys)
    n[s] = rn * ni[s]
    p[s] = rp * ni[s]
    return n, p


# --------------------------------------------------------------------------- #
# The two implementations we compare
# --------------------------------------------------------------------------- #
def code_arrays(sys, n, p, method):
    """Run the production kernels under INTEGRATION_METHOD=method; return the
    eight defect arrays on the grain-boundary sites (with their stored signs)."""
    N = sys.nx * sys.ny
    s = gb_sites(sys)
    old = D.INTEGRATION_METHOD
    D.INTEGRATION_METHOD = method
    try:
        rho = np.zeros(N); r = np.zeros(N)
        defectsF(sys, sys.defects_list, n, p, rho, r)
        d = {k: np.zeros(N) for k in ("drho_dv", "drho_defn", "drho_defp",
                                      "dr_defn", "dr_defp", "dr_dv")}
        defectsJ(sys, sys.defects_list, n, p,
                 d["drho_dv"], d["drho_defn"], d["drho_defp"],
                 d["dr_defn"], d["dr_defp"], d["dr_dv"])
    finally:
        D.INTEGRATION_METHOD = old
    out = {"rho": rho[s], "r": r[s]}
    out.update({k: d[k][s] for k in d})
    return out


def dense_reference(sys, n, p, M=_DENSE_M):
    """Independent dense composite-Simpson evaluation of the same eight integrals.

    Transcribes the scalar integrands of sesame/defects.py (the 'quad' branch)
    onto a fine uniform grid and integrates with Simpson's rule -- a rule
    independent of Gauss-Legendre. Vectorized over (sites x energy). Per-site
    gaps (heterojunction) are handled by scaling the unit-spacing Simpson sum by
    the per-site step (Simpson is linear in the step)."""
    defect = sys.defects_list[0]
    s = gb_sites(sys)
    a, b = max(defect.transition), min(defect.transition)

    # thermal velocities -- identical expression to defects.py
    if sys.input_length == 'm':
        ct = np.sqrt(epsilon_0 / sys.scaling.density) / sys.scaling.mobility
    else:
        ct = 100 * np.sqrt(epsilon_0 * 1e-2 / sys.scaling.density) / sys.scaling.mobility
    ve = (ct * np.sqrt(3 / (sys.mass_e[s] * m_e)))[:, None]
    vh = (ct * np.sqrt(3 / (sys.mass_h[s] * m_e)))[:, None]
    se, sh = defect.sigma_e, defect.sigma_h
    Ndos, dl = defect.dos, defect.perp_dl[:, None]

    # per-site constants
    _n = n[s][:, None]
    _p = p[s][:, None]
    ni2 = (sys.ni[s] ** 2)[:, None]
    _np = _n * _p
    Eg_s = sys.Eg[s][:, None]
    sqrtNcNv = np.sqrt(sys.Nc[s] * sys.Nv[s])[:, None]

    # dense energy grid, per-site interval [-Eg/2, +Eg/2]
    u = np.linspace(-1.0, 1.0, M)[None, :]
    E = 0.5 * Eg_s * u                                   # (m, M) dimensionless
    step = Eg_s[:, 0] / (M - 1)                          # (m,) per-site Simpson step
    _n1 = sqrtNcNv * np.exp(-Eg_s / 2 + E)
    _p1 = sqrtNcNv * np.exp(-Eg_s / 2 - E)
    Nfac = Ndos(E) if callable(Ndos) else Ndos
    NoverDl = Nfac / dl

    def integ(y):
        # integral over E of y(E), vectorized per site
        return simpson(y, dx=1.0, axis=1) * step

    # --- rho, r (mirror defectsF continuum) ---
    f = (se * ve * _n + sh * vh * _p1) / (se * ve * (_n + _n1) + sh * vh * (_p + _p1))
    rho = integ((a + (b - a) * f) * NoverDl)

    Q = (_n + _n1) / (sh * vh) + (_p + _p1) / (se * ve)
    r = integ((_np - ni2) / Q * NoverDl)

    # --- rho derivatives (mirror defectsJ 'drho'); shared squared denominator ---
    Drho = (se * ve * (_n + _n1) + sh * vh * (_p + _p1)) ** 2
    drho_dv = integ((b - a) * ((se * ve) ** 2 * _n * _n1
                               + 2 * (sh * vh) * (se * ve) * _np
                               + (sh * vh) ** 2 * _p * _p1) / Drho * NoverDl)
    drho_defn = integ((b - a) * se * ve * _n * (se * ve * _n1 + sh * vh * _p)
                      / Drho * NoverDl)
    # defectsJ stores this with -=
    drho_defp = -integ((b - a) * (se * ve * _n + sh * vh * _p1) * sh * vh * _p
                       / Drho * NoverDl)

    # --- recombination derivatives (mirror defectsJ 'dr'); shared denominator ---
    Q2 = Q ** 2
    dr_defn = integ((_np * Q - (_np - ni2) * _n / (sh * vh)) / Q2 * NoverDl)
    # defectsJ stores this with -=
    dr_defp = -integ((-_np * Q - (_np - ni2) * _p / (se * ve)) / Q2 * NoverDl)
    dr_dv = integ((_np - ni2) * (_p / (se * ve) - _n / (sh * vh)) / Q2 * NoverDl)

    return {"rho": rho, "r": r, "drho_dv": drho_dv, "drho_defn": drho_defn,
            "drho_defp": drho_defp, "dr_defn": dr_defn, "dr_defp": dr_defp,
            "dr_dv": dr_dv}


# --------------------------------------------------------------------------- #
# Comparison helper
# --------------------------------------------------------------------------- #
def max_reldev(actual, reference):
    """max|actual - reference| / max|reference|, with a tiny absolute floor so a
    quantity that happens to be near zero cannot divide by ~0."""
    actual = np.asarray(actual, float)
    reference = np.asarray(reference, float)
    scale = np.max(np.abs(reference))
    return np.max(np.abs(actual - reference)) / (scale + 1e-300)


def worst_reldev(got, ref):
    return max((max_reldev(got[k], ref[k]), k) for k in _KEYS)


# --------------------------------------------------------------------------- #
# The six corners
# --------------------------------------------------------------------------- #
def _corner(name):
    if name == "mid_gap_uniform":
        sys = build_system(Eg=1.5, dos=1e14)
        n, p = set_state(sys, 1.7, 0.8)           # near mid-gap, n != p
    elif name == "edge_peaked_dos":
        # exponential DOS peaked at both band edges (+-Eg/2 = +-0.75 eV),
        # width 0.2 eV, plus a small floor -- exercises the callable DOS path.
        dos = lambda E: 1e14 * (np.exp((E - 0.75) / 0.2)
                                + np.exp(-(E + 0.75) / 0.2)) + 1e12
        sys = build_system(Eg=1.5, dos=dos)
        n, p = set_state(sys, 1.6, 0.9)
    elif name == "asym_sigma":
        sys = build_system(Eg=1.5, dos=1e14, sigma_e=1e-13, sigma_h=1e-15)
        n, p = set_state(sys, 1.5, 0.85)
    elif name == "depleted_n_ll_p":
        sys = build_system(Eg=1.5, dos=1e14)
        n, p = set_state(sys, 0.05, 6.0)          # n << p, np = 0.3 ni^2
    elif name == "inverted_n_gg_p":
        sys = build_system(Eg=1.5, dos=1e14)
        n, p = set_state(sys, 6.0, 0.05)          # n >> p
    elif name == "heterojunction":
        sys = build_system(hetero=True, dos=1e14)
        n, p = set_state(sys, 1.7, 0.8)
    else:
        raise ValueError(name)
    return sys, n, p


CORNERS = ["mid_gap_uniform", "edge_peaked_dos", "asym_sigma",
           "depleted_n_ll_p", "inverted_n_gg_p", "heterojunction"]


@pytest.mark.parametrize("corner", CORNERS)
def test_gauss_matches_dense_reference(corner):
    """Default Gauss-Legendre path == dense-Simpson reference to <= 1e-9."""
    sys, n, p = _corner(corner)
    ref = dense_reference(sys, n, p)
    got = code_arrays(sys, n, p, "gauss")

    for k in _KEYS:
        dev = max_reldev(got[k], ref[k])
        assert dev <= 1e-9, (
            "%s: gauss vs dense-Simpson reldev %.3e > 1e-9 on %r -- the "
            "continuum quadrature (K=%d) does not reproduce the integral."
            % (corner, dev, k, D._GL_ORDER))


@pytest.mark.parametrize("corner", CORNERS)
def test_quad_path_runs(corner):
    """The retained 'quad' reference path still runs and returns finite arrays of
    the expected shape (kept exercised even though it is not the default)."""
    sys, n, p = _corner(corner)
    m = len(gb_sites(sys))
    got = code_arrays(sys, n, p, "quad")
    for k in _KEYS:
        assert got[k].shape == (m,), "%s: %s wrong shape" % (corner, k)
        assert np.all(np.isfinite(got[k])), "%s: %s non-finite" % (corner, k)


def test_quad_underresolves_wide_gap():
    """Plan-5 finding, pinned: on a wide gap the adaptive 'quad' path is the
    inaccurate one. gauss matches the dense reference to <= 1e-9 while quad
    deviates from it by orders of magnitude more (it under-samples the O(1)-wide
    features in the ~93-wide dimensionless interval and mis-reports convergence).
    Guards against silently swapping the default back to quad."""
    sys = build_system(Eg=2.4, dos=1e14)
    n, p = set_state(sys, 7.0, 5.0)               # strong splitting: np = 35 ni^2
    ref = dense_reference(sys, n, p)
    gauss = code_arrays(sys, n, p, "gauss")
    quad = code_arrays(sys, n, p, "quad")

    g_dev, g_key = worst_reldev(gauss, ref)
    q_dev, q_key = worst_reldev(quad, ref)

    # gauss is essentially exact...
    assert g_dev <= 1e-9, "gauss unexpectedly inaccurate: %.3e on %r" % (g_dev, g_key)
    # ...while quad is materially wrong on at least one quantity...
    assert q_dev >= 1e-5, (
        "quad unexpectedly accurate here (%.3e on %r); the wide-gap "
        "under-resolution this test documents may have changed." % (q_dev, q_key))
    # ...and gauss beats quad by a wide margin.
    assert q_dev > 1e3 * g_dev
