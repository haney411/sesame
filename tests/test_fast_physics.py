# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Fast physics regression tier.

Coarse, quick analogues of the eight golden cases (plus two continuum-DOS
grain-boundary cases the golden tier never exercises). Each case builds a small
system, applies generation, and sweeps three bias points (0, mid, high) with a
persistent Solver -- the equilibrium is solved once and reused, exactly as a
user driving a manual sweep would do.

These are *regression* references, not physics-accuracy references: the expected
currents in ``REFERENCE`` below were produced by running this file once on the
commit named in ``REFERENCE_SHA`` and frozen. They answer "did the numbers
move?" at 1e-6 relative tolerance. (The physics-accuracy check against COMSOL /
frozen sesame references is the separate slow golden tier.) A later plan that
deliberately changes the numerics (plan-4 solver backend, plan-5 continuum
defects) regenerates these -- run ``python tests/test_fast_physics.py`` and
paste the printed dict -- and says so in its commit.

To regenerate:  python tests/test_fast_physics.py   (prints a ready-to-paste dict)
"""
import numpy as np
import pytest

import sesame
from sesame.solvers import Solver

# git SHA whose numerics produced the REFERENCE values below (pre plan-4/5/6).
REFERENCE_SHA = "774490b"   # feat/continuum-defects: plan-5 gauss continuum default
# Relative tolerance for the frozen currents. These solves are deterministic, so
# on the same platform the match is exact. Across platforms (different BLAS /
# SuperLU / libm) a converged current can drift slightly; if a CI leg flakes
# here, relax to 1e-4 (still a meaningful regression guard) and note it -- do NOT
# regenerate the references to chase another platform's numbers.
REL_TOL = 1e-6


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
# Applied-bias step size for the ramp. Going from the dark equilibrium to a
# biased, illuminated steady state is a large, stiff transition; it must be
# reached by walking the applied voltage up in small, warm-started increments,
# never by jumping straight to the target bias. 0.1 V is the same spacing the
# golden TEST files and the tutorials use, and it is proven to converge for
# these systems.
_DV = 0.1


# Fraction of full generation at each step of the light ramp. Turning the
# generation on all at once (dark equilibrium -> fully illuminated) is a big,
# stiff jump; ramp it up in warm-started steps like a light-intensity sweep.
_GEN_RAMP = (0.25, 0.5, 0.75, 1.0)


def _sweep(sys, record_voltages, maxiter=200):
    """The standard sesame sweep: dark equilibrium, ramp light, then ramp bias.

    Every stiff transition is walked, never jumped:
      1. Solve the dark equilibrium electrostatic potential (Poisson).
      2. One full drift-diffusion-Poisson solve at V=0 in the dark (quasi-Fermi
         levels flat) -- a gentle step off equilibrium.
      3. If the system is illuminated, ramp the generation rate from 0 up to
         its full value in small warm-started steps.
      4. Walk the applied voltage from 0 up to max(record_voltages) in small
         (_DV) warm-started steps, each solve seeded by the previous solution.

    The dimensionless full current is recorded at each requested bias, but every
    target is reached by stepping. One persistent Solver is used, so the dark
    equilibrium is computed once and reused throughout.
    """
    solver = Solver()
    sol = solver.solve(sys, compute='Poisson', verbose=False)          # (1)
    veq = np.copy(sol['v'])

    # (2) gentle step off equilibrium: full solve at V=0, in the dark.
    g_full = np.copy(sys.g)
    sys.g = np.zeros_like(g_full)
    sol = solver.solve(sys, guess=sol, maxiter=maxiter, verbose=False)

    # (3) ramp the light on.
    if np.any(g_full != 0.0):
        for scale in _GEN_RAMP:
            sys.g = scale * g_full
            sol = solver.solve(sys, guess=sol, maxiter=maxiter, verbose=False)
    sys.g = g_full  # leave the system fully illuminated

    nx = sys.nx
    contact = [nx - 1 + j * nx for j in range(sys.ny)]
    q = 1 if sys.rho[nx - 1] < 0 else -1

    # (4) monotone ladder from 0 that lands exactly on every requested target.
    targets = np.round(np.asarray(record_voltages, dtype=float), 6)
    ladder = np.round(np.arange(0.0, targets.max() + _DV / 2, _DV), 6)
    ladder = np.union1d(ladder, targets)
    target_set = set(targets.tolist())

    result = sol
    recorded = {}
    for vphys in ladder:
        result['v'][contact] = veq[contact] + q * (vphys / sys.scaling.energy)
        result = solver.solve(sys, guess=result, maxiter=maxiter, verbose=False)
        if float(vphys) in target_set:
            recorded[float(vphys)] = float(sesame.Analyzer(sys, result).full_current())
    return np.asarray([recorded[float(v)] for v in targets])


def _two_material_1d(eps1, eps2, Eg1, Eg2, aff1, aff2):
    """A coarse (~70-node) 1D two-region homojunction/heterojunction."""
    L = 3e-4
    x = np.concatenate((np.linspace(0, 1e-4, 30, endpoint=False),
                        np.linspace(1e-4, L, 40)))
    sys = sesame.Builder(x, input_length='cm')
    junction = 1e-4
    r1 = lambda pos: pos < junction
    r2 = lambda pos: pos >= junction
    mat1 = {'Nc': 8e17, 'Nv': 1.8e19, 'Eg': Eg1, 'epsilon': eps1, 'Et': 0,
            'mu_e': 320, 'mu_h': 40, 'tau_e': 1e-8, 'tau_h': 1e-8, 'affinity': aff1}
    mat2 = {'Nc': 8e17, 'Nv': 1.8e19, 'Eg': Eg2, 'epsilon': eps2, 'Et': 0,
            'mu_e': 320, 'mu_h': 40, 'tau_e': 1e-8, 'tau_h': 1e-8, 'affinity': aff2}
    sys.add_material(mat1, r1)
    sys.add_material(mat2, r2)
    sys.add_donor(1e17, r1)
    sys.add_acceptor(1e15, r2)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 1e7, 1e7, 1e7)
    sys.generation(lambda x: 1e18)
    return sys


def _gb_2d(periodic):
    """Coarse (~30x20) 2D homojunction with a single-level grain boundary."""
    Lx = Ly = 3e-4
    x = np.concatenate((np.linspace(0, 1e-4, 12, endpoint=False),
                        np.linspace(1e-4, Lx, 18)))
    y = np.linspace(0, Ly, 20)
    sys = sesame.Builder(x, y, periodic=periodic)
    junction = 1e-4
    sys.add_donor(1e17, lambda pos: pos[0] < junction)
    sys.add_acceptor(1e15, lambda pos: pos[0] >= junction)
    mat = {'Nc': 8e17, 'Nv': 1.8e19, 'Eg': 1.5, 'epsilon': 9.4, 'Et': 0,
           'mu_e': 320, 'mu_h': 40, 'tau_e': 10e-9, 'tau_h': 10e-9}
    sys.add_material(mat)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 1e7, 1e7, 1e7)
    # single-level grain boundary across the middle, strictly interior
    p1, p2 = (0.3e-4, 1.5e-4), (2.7e-4, 1.5e-4)
    sys.add_defects([p1, p2], 1e13, 1e-15, E=0.4, transition=(1, 0))
    sys.generation(lambda x, y: 1e18)   # moderate uniform illumination
    return sys


def _eps_2d(periodic):
    """Coarse (~30x20) 2D variable-permittivity junction."""
    Lx, Ly = 4e-4, 2e-4
    x = np.concatenate((np.linspace(0, 2e-4, 15, endpoint=False),
                        np.linspace(2e-4, Lx, 15)))
    y = np.linspace(0, Ly, 20)
    sys = sesame.Builder(x, y, periodic=periodic)
    junction = 2e-4
    r1 = lambda pos: pos[0] < junction
    r2 = lambda pos: pos[0] >= junction
    mat1 = {'Nc': 2.2e18, 'Nv': 2.2e18, 'Eg': 1.5, 'epsilon': 100, 'Et': 0,
            'mu_e': 100, 'mu_h': 40, 'tau_e': 1e-8, 'tau_h': 1e-8, 'affinity': 4.05}
    mat2 = {'Nc': 2.2e18, 'Nv': 2.2e18, 'Eg': 1.5, 'epsilon': 1000, 'Et': 0,
            'mu_e': 100, 'mu_h': 40, 'tau_e': 1e-8, 'tau_h': 1e-8, 'affinity': 4.05}
    sys.add_material(mat1, r1)
    sys.add_material(mat2, r2)
    sys.add_donor(1e15, r1)
    sys.add_acceptor(1e15, r2)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 1e7, 1e7, 1e7)
    sys.generation(lambda x, y: 1e18)
    return sys


def _pillars_2d(periodic):
    """Coarse (~30x20) 2D variable-gap 'pillars' geometry."""
    L, Ly = 4e-4, 2e-4
    x = np.concatenate((np.linspace(0, 1e-4, 8, endpoint=False),
                        np.linspace(1e-4, 3e-4, 14, endpoint=False),
                        np.linspace(3e-4, L, 8)))
    y = np.concatenate((np.linspace(0, 1e-4, 10, endpoint=False),
                        np.linspace(1e-4, Ly, 10)))
    sys = sesame.Builder(x, y, periodic=periodic)
    mat1 = {'Nc': 1e17, 'Nv': 1e18, 'Eg': 1.0, 'epsilon': 10, 'Et': 0,
            'mu_e': 100, 'mu_h': 40, 'tau_e': 1e-8, 'tau_h': 1e-8, 'affinity': 4.15}
    mat2 = {'Nc': 1e17, 'Nv': 1e18, 'Eg': 1.1, 'epsilon': 100, 'Et': 0,
            'mu_e': 100, 'mu_h': 40, 'tau_e': 1e-8, 'tau_h': 1e-8, 'affinity': 4.05}
    r1 = lambda pos: pos[0] <= 1e-4
    r2 = lambda pos: (pos[0] > 1e-4) & (pos[0] < 3e-4) & (pos[1] >= 1e-4)
    r3 = lambda pos: (pos[0] > 1e-4) & (pos[0] < 3e-4) & (pos[1] < 1e-4)
    r4 = lambda pos: pos[0] >= 3e-4
    sys.add_material(mat1, r1)
    sys.add_material(mat1, r2)
    sys.add_material(mat2, r3)
    sys.add_material(mat2, r4)
    sys.add_donor(1e15, r1)
    sys.add_donor(1e15, r2)
    sys.add_acceptor(1e15, r3)
    sys.add_acceptor(1e15, r4)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 1e7, 1e7, 1e7)
    sys.generation(lambda x, y: 1e18)
    return sys


def _cont_2d():
    """Small (25x20) 2D grain boundary with a continuum DOS (E=None), callable N.

    This is the only test that drives the continuum-defect code path
    (``E=None``, per-site scipy.integrate.quad) with a *callable* density of
    states -- the branch plan-5 will refactor. Point-defect surfaces (a float
    location) would be the 1D analogue, but ``add_defects(float, ...)`` is
    broken upstream (``get_point_defects_sites`` unpacks 3 values from
    ``get_indices``, which returns 2); see the plan-3 report.
    """
    Lx = Ly = 3e-4
    x = np.concatenate((np.linspace(0, 1e-4, 10, endpoint=False),
                        np.linspace(1e-4, Lx, 15)))
    y = np.linspace(0, Ly, 20)
    sys = sesame.Builder(x, y)
    junction = 1e-4
    sys.add_donor(1e17, lambda pos: pos[0] < junction)
    sys.add_acceptor(1e15, lambda pos: pos[0] >= junction)
    mat = {'Nc': 8e17, 'Nv': 1.8e19, 'Eg': 1.5, 'epsilon': 9.4, 'Et': 0,
           'mu_e': 320, 'mu_h': 40, 'tau_e': 10e-9, 'tau_h': 10e-9}
    sys.add_material(mat)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 1e7, 1e7, 1e7)
    p1, p2 = (0.3e-4, 1.5e-4), (2.7e-4, 1.5e-4)
    # Small donor-like continuum DOS: the quad-per-site continuum code runs on
    # every Newton step regardless of magnitude, so a light DOS keeps full
    # coverage of that path while staying an easy, fast solve.
    sys.add_defects([p1, p2], lambda E: 1e9, 1e-15, E=None, transition=(1, 0))
    # Dark: forward bias alone injects carriers and drives the continuum
    # recombination/charge at the grain boundary, without the extra stiffness of
    # ramping strong illumination through the quad-per-site continuum path.
    return sys


# name -> (builder, voltages). Order mirrors the eight golden cases, then the
# two continuum-DOS cases the golden tier never covers.
CASES = {
    "fast1_1d_variable_EDOS_gap":       (lambda: _two_material_1d(10, 10, 2.4, 1.5, 4.15, 4.05), [0.0, 0.4, 0.8]),
    "fast2_1d_variable_epsilon":        (lambda: _two_material_1d(100, 1000, 1.5, 1.5, 4.05, 4.05), [0.0, 0.4, 0.8]),
    "fast3_2d_singleGB_periodic":       (lambda: _gb_2d(periodic=True),  [0.0, 0.3, 0.6]),
    "fast4_2d_singleGB_abrupt":         (lambda: _gb_2d(periodic=False), [0.0, 0.3, 0.6]),
    "fast5_2d_variable_epsilon_abrupt": (lambda: _eps_2d(periodic=False), [0.0, 0.3, 0.6]),
    "fast6_2d_variable_epsilon_periodic": (lambda: _eps_2d(periodic=True), [0.0, 0.3, 0.6]),
    "fast7_2d_variable_gap_pillars_abrupt": (lambda: _pillars_2d(periodic=False), [0.0, 0.3, 0.6]),
    "fast8_2d_variable_gap_pillars_periodic": (lambda: _pillars_2d(periodic=True), [0.0, 0.3, 0.6]),
    "fast_cont_2d_grain_boundary":      (_cont_2d, [0.2, 0.4]),
}


def _run(name):
    builder, voltages = CASES[name]
    return _sweep(builder(), voltages)


# --------------------------------------------------------------------------- #
# Frozen regression references (generated on REFERENCE_SHA). See module docstring.
# --------------------------------------------------------------------------- #
# generated on git 774490b (feat/continuum-defects: plan-5 gauss continuum default).
# Only fast_cont_2d_grain_boundary changed vs 0aef23a (quad -> gauss continuum
# default, ~4e-7 relative, below REL_TOL); the other eight are byte-identical.
REFERENCE = {
    'fast1_1d_variable_EDOS_gap': np.array([2.908623086771387e-11, 2.7262905012647477e-11, -6.871942248101818e-10]),
    'fast2_1d_variable_epsilon': np.array([3.669079299668469e-11, 3.4679264514287027e-11, -3.3736451474510276e-09]),
    'fast3_2d_singleGB_periodic': np.array([2.647765782252028e-07, 2.5740998948439595e-07, 1.2388112320117503e-07]),
    'fast4_2d_singleGB_abrupt': np.array([2.627504016765733e-07, 2.5582087700968463e-07, 1.2244410427721743e-07]),
    'fast5_2d_variable_epsilon_abrupt': np.array([2.484308960283739e-07, 2.3607073025902455e-07, 1.5393994364288183e-07]),
    'fast6_2d_variable_epsilon_periodic': np.array([2.484308960283739e-07, 2.3607073026182442e-07, 1.5393994361719621e-07]),
    'fast7_2d_variable_gap_pillars_abrupt': np.array([2.412746297917448e-07, -7.010517986481342e-08, -0.0003927179136940296]),
    'fast8_2d_variable_gap_pillars_periodic': np.array([2.5150351245769116e-07, -1.8293750617699593e-07, -0.00043253832565462924]),
    'fast_cont_2d_grain_boundary': np.array([-2.1161516882352397e-11, -7.648477737039088e-10]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_fast_regression(name):
    if name not in REFERENCE:
        pytest.skip("no frozen reference for %s yet" % name)
    j = _run(name)
    ref = np.asarray(REFERENCE[name], dtype=float)
    assert j.shape == ref.shape, "%s: shape %r != %r" % (name, j.shape, ref.shape)
    assert np.all(np.isfinite(j)), "%s: non-finite currents %r" % (name, j)
    scale = np.max(np.abs(ref))
    if scale == 0.0:
        scale = 1.0
    rel = np.max(np.abs(j - ref)) / scale
    assert rel < REL_TOL, "%s: max relative current change %.3e >= %.0e (numbers " \
        "moved). If a numerics change is intended, regenerate the references " \
        "(python tests/test_fast_physics.py) and note it." % (name, rel, REL_TOL)


if __name__ == "__main__":
    # Print a ready-to-paste REFERENCE dict from the current numerics.
    print("# generated on git " + REFERENCE_SHA)
    print("REFERENCE = {")
    for nm in CASES:
        vals = _run(nm)
        inner = ", ".join(repr(float(v)) for v in vals)
        print("    %r: np.array([%s])," % (nm, inner))
    print("}")
