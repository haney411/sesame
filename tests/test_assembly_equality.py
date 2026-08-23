# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Assembly-equality gate for the plan-4 solver-performance work.

Plan-4 modernizes how the residual and Jacobian are assembled -- the mesh
geometry is now precomputed once in ``Builder._inner_geometry`` (A.1) and the
sparse triplets are built with NumPy instead of Python lists (A.2). This is a
pure refactor: it changes *how* numbers are put into the matrix, never *which*
numbers. Physics correctness (and, critically, the grain-boundary
delta-function source term) must be untouched.

This test enforces that to the bit. For four representative systems --

  (a) 2D single-level grain boundary, periodic transverse BC
  (b) 2D single-level grain boundary, abrupt ("hardwall") transverse BC
      (exercises the ``np.inf`` dybar patch)
  (c) 1D homojunction (exercises the ``%`` self-wrap that makes duplicate
      (row,col) entries scipy must sum)
  (d) 2D continuum-DOS grain boundary (E=None; the scipy.quad-per-site path)

-- it compares the new assembly against a verbatim copy of the pre-plan-4
list-based implementation (``tests/assembly_legacy.py``) on:

  * the full-system Jacobian ``getJ`` (assembled to CSR),
  * the equilibrium ``getFandJ_eq`` matrix *and* residual vector, and
  * the full-system residual ``getF``.

Equality is exact (``np.array_equal``, 0 ulp) on the assembled CSR
``indptr``/``indices``/``data`` and on the residual vectors. The entry order of
the new triplet blocks was deliberately kept identical to the old code so that
scipy sums duplicate entries in the same order -- hence exact, not merely
``rtol``-close.
"""
import numpy as np
import pytest
from scipy.sparse import csr_matrix

import sesame
from sesame.getFandJ_eq import getFandJ_eq
from sesame.getF import getF
from sesame.jacobian import getJ

from assembly_legacy import getJ_legacy, getFandJ_eq_legacy, getF_legacy
from test_gb_delta import (build_single_level_system, build_continuum_system,
                           _base_system, MATERIAL, _GB_P1, _GB_P2)


# --------------------------------------------------------------------------- #
# System builders for the four cases
# --------------------------------------------------------------------------- #
def build_abrupt_system():
    """2D single-level GB with abrupt (non-periodic) transverse BC.

    ``periodic=False`` appends ``np.inf`` to ``dy``; this is the case whose
    ``dybar`` needs the inf-patch, so it guards that the cached geometry
    reproduces the old inline patch exactly.
    """
    x = np.linspace(0, 3e-4, 30)
    y = np.linspace(0, 3e-4, 20)
    sys = sesame.Builder(x, y, periodic=False)
    sys.add_material(dict(MATERIAL))
    sys.add_donor(1e17, lambda pos: pos[0] < 1e-4)
    sys.add_acceptor(1e15, lambda pos: pos[0] >= 1e-4)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 1e7, 1e7, 1e7)
    sys.add_defects([_GB_P1, _GB_P2], 1e14, 1e-15, E=0.4, transition=(1, -1))
    return sys


def build_1d_system():
    """1D homojunction (ny=1). The y-neighbour %-indexing wraps each site to
    itself, producing duplicate (row,col) triplets that scipy sums."""
    x = np.linspace(0, 3e-4, 40)
    sys = sesame.Builder(x)
    sys.add_material(dict(MATERIAL))
    sys.add_donor(1e17, lambda pos: pos[0] < 1e-4)
    sys.add_acceptor(1e15, lambda pos: pos[0] >= 1e-4)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 1e7, 1e7, 1e7)
    return sys


CASES = {
    "2d_gb_periodic": build_single_level_system,
    "2d_gb_abrupt": build_abrupt_system,
    "1d": build_1d_system,
    "2d_continuum_gb": build_continuum_system,
}


def smooth_state(sys):
    """A deterministic (efn, efp, v) state -- no solve, 1D-safe.

    A smooth ramp placing sites near mid-gap with a quasi-Fermi splitting so n,
    p and the recombination terms are all non-degenerate (the assembly is then
    sensitive to every arithmetic step)."""
    nx, ny = sys.nx, sys.ny
    X = (sys.xpts - sys.xpts[0]) / (sys.xpts[-1] - sys.xpts[0])
    if ny > 1:
        Y = (sys.ypts - sys.ypts[0]) / (sys.ypts[-1] - sys.ypts[0])
    else:
        Y = np.zeros(1)
    Xg, Yg = np.meshgrid(X, Y)
    Xf, Yf = Xg.flatten(), Yg.flatten()
    v = -0.5 * sys.Eg - sys.bl + (0.8 * Xf + 0.5 * Yf - 0.3)
    efn = 0.4 * Xf - 0.2 * Yf + 0.3
    efp = -0.3 * Xf + 0.5 * Yf - 0.4
    return efn, efp, v


def canonical(rows, cols, data, ndof):
    """Assemble triplets to a canonical CSR (duplicates summed, indices
    sorted) so two assemblies are comparable component-by-component."""
    M = csr_matrix((data, (rows, cols)), shape=(ndof, ndof), dtype=np.float64)
    M.sum_duplicates()
    M.sort_indices()
    return M


def assert_matrix_identical(new, legacy, ndof, label):
    A = canonical(*new, ndof=ndof)
    B = canonical(*legacy, ndof=ndof)
    assert A.shape == B.shape, label
    assert np.array_equal(A.indptr, B.indptr), label + " indptr"
    assert np.array_equal(A.indices, B.indices), label + " indices"
    assert np.array_equal(A.data, B.data), label + " data"


@pytest.fixture(params=list(CASES), ids=list(CASES))
def case(request):
    sys = CASES[request.param]()
    efn, efp, v = smooth_state(sys)
    return request.param, sys, efn, efp, v


def test_full_jacobian_identical(case):
    name, sys, efn, efp, v = case
    N = sys.nx * sys.ny
    new = getJ(sys, v, efn, efp)
    legacy = getJ_legacy(sys, v, efn, efp)
    assert_matrix_identical(new, legacy, 3 * N, "getJ/" + name)


def test_full_residual_identical(case):
    name, sys, efn, efp, v = case
    veq = v.copy()
    f_new = getF(sys, v, efn, efp, veq)
    f_legacy = getF_legacy(sys, v, efn, efp, veq)
    assert np.array_equal(f_new, f_legacy), "getF/" + name


def test_equilibrium_matrix_and_residual_identical(case):
    name, sys, efn, efp, v = case
    N = sys.nx * sys.ny
    vec_new, r, c, d = getFandJ_eq(sys, v)
    vec_leg, rL, cL, dL = getFandJ_eq_legacy(sys, v)
    assert np.array_equal(vec_new, vec_leg), "getFandJ_eq residual/" + name
    assert_matrix_identical((r, c, d), (rL, cL, dL), N,
                            "getFandJ_eq matrix/" + name)
