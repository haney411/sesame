# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Linear-solver backend infrastructure (plan-4 Part B).

Exercises ``sesame.linalg``: backend auto-selection and explicit selection, the
deprecated ``use_mumps`` mapping, and -- since no MUMPS/UMFPACK/PARDISO build is
reachable on the dev machine -- the per-step reuse contract and the
Solver-to-backend integration via a *mocked* MUMPS context whose ``solve``
delegates to scipy (so it is numerically identical to SuperLU). This is the
plan's stated fallback when a real MUMPS-class backend is unavailable locally.
"""
import sys
import types
import warnings

import numpy as np
import pytest
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve

import sesame
from sesame.linalg import (get_backend, SuperLUBackend, MumpsBackend,
                           UmfpackBackend, PardisoBackend)
from sesame.solvers import Solver


# --------------------------------------------------------------------------- #
# get_backend / selection
# --------------------------------------------------------------------------- #
def test_superlu_always_available():
    assert SuperLUBackend.is_available()


def test_get_backend_auto_returns_usable_backend():
    b = get_backend(None)
    assert isinstance(b.name, str)
    assert callable(b.solve) and callable(b.reset)


def test_get_backend_explicit_superlu_case_insensitive():
    assert isinstance(get_backend('superlu'), SuperLUBackend)
    assert isinstance(get_backend('SuperLU'), SuperLUBackend)


def test_get_backend_unknown_name_raises():
    with pytest.raises(ValueError) as exc:
        get_backend('bogus')
    assert 'bogus' in str(exc.value)


def test_get_backend_unavailable_named_raises_with_hint():
    # pypardiso is Intel-MKL/x86 and not importable on this arm dev machine.
    if PardisoBackend.is_available():
        pytest.skip("pypardiso is installed in this environment")
    with pytest.raises(ValueError) as exc:
        get_backend('pardiso')
    assert 'pypardiso' in str(exc.value)


def test_superlu_solves_small_system():
    A = csc_matrix(np.array([[4., 1., 0.], [1., 3., 1.], [0., 1., 2.]]))
    b = np.array([1., 2., 3.])
    x = get_backend('superlu').solve(A, b)
    assert np.allclose(A.dot(x), b)


# --------------------------------------------------------------------------- #
# use_mumps deprecation mapping
# --------------------------------------------------------------------------- #
def test_default_solver_emits_no_deprecation():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        Solver()  # backend=None, use_mumps=None -> silent


def test_use_mumps_true_maps_to_auto_and_warns():
    with pytest.warns(DeprecationWarning):
        s = Solver(use_mumps=True)
    assert s.backend is None


def test_use_mumps_false_maps_to_superlu_and_warns():
    with pytest.warns(DeprecationWarning):
        s = Solver(use_mumps=False)
    assert s.backend == 'superlu'


# --------------------------------------------------------------------------- #
# Mocked MUMPS context: reuse contract + Solver integration
# --------------------------------------------------------------------------- #
class _FakeContext:
    """Stand-in for ``mumps.Context``.

    Records the analyze/factor/solve call sequence and solves with scipy on a
    CSR matrix, i.e. bit-identical to SuperLUBackend, so a cross-check against
    SuperLU is exact.
    """
    def __init__(self, log):
        self._log = log
        self._A = None

    def analyze(self, A):
        self._log.append('analyze')

    def factor(self, A):
        self._log.append('factor')
        self._A = A.tocsc()

    def solve(self, b):
        self._log.append('solve')
        return spsolve(self._A.tocsr(), b)


def _install_fake_mumps(monkeypatch):
    log = []
    mod = types.ModuleType('mumps')
    mod.Context = lambda: _FakeContext(log)
    monkeypatch.setitem(sys.modules, 'mumps', mod)
    return log


def test_mumps_backend_reuse_contract(monkeypatch):
    log = _install_fake_mumps(monkeypatch)
    assert MumpsBackend.is_available()
    be = MumpsBackend()
    A = csc_matrix(np.array([[4., 1., 0.], [1., 3., 1.], [0., 1., 2.]]))
    b = np.array([1., 2., 3.])

    be.reset()
    x1 = be.solve(A, b)                 # analyze once, then factor+solve
    x2 = be.solve(A, b)                 # reuse analysis: factor+solve only
    assert log == ['analyze', 'factor', 'solve', 'factor', 'solve']
    assert np.allclose(A.dot(x1), b) and np.allclose(A.dot(x2), b)

    # reset drops the analysis; the next solve re-analyzes (new pattern).
    log.clear()
    be.reset()
    be.solve(A, b)
    assert log == ['analyze', 'factor', 'solve']


# --------------------------------------------------------------------------- #
# Backend cross-check (validation gate #4): the solution must not depend on the
# backend. Locally only SuperLU is real, so we compare it against (a) every
# other importable backend and (b) the mocked MUMPS driven through the full
# Solver (which also proves the per-step reuse wiring end to end).
# --------------------------------------------------------------------------- #
def _small_gb_system():
    x = np.linspace(0, 3e-4, 24)
    y = np.linspace(0, 3e-4, 16)
    sys_ = sesame.Builder(x, y)
    sys_.add_material({'Nc': 8e17, 'Nv': 1.8e19, 'Eg': 1.5, 'epsilon': 9.4,
                       'Et': 0, 'mu_e': 320, 'mu_h': 40,
                       'tau_e': 10e-9, 'tau_h': 10e-9})
    sys_.add_donor(1e17, lambda pos: pos[0] < 1e-4)
    sys_.add_acceptor(1e15, lambda pos: pos[0] >= 1e-4)
    sys_.contact_type('Ohmic', 'Ohmic')
    sys_.contact_S(1e7, 0, 0, 1e7)
    sys_.add_defects([(0.3e-4, 1.5e-4), (2.7e-4, 1.5e-4)], 1e13, 1e-15,
                     E=0.4, transition=(1, 0))
    return sys_


def _solve_one_bias(backend):
    sys_ = _small_gb_system()
    solver = Solver(backend=backend)
    eq = solver.solve(sys_, 'Poisson', verbose=False)
    sys_.generation(lambda x, y: 1e19 * np.exp(-2.3e4 * x))
    sol = solver.solve(sys_, guess=eq, verbose=False)
    assert sol is not None
    j = float(sesame.Analyzer(sys_, sol).full_current())
    return sol, j


def test_cross_check_superlu_vs_other_available_backends():
    ref, jref = _solve_one_bias('superlu')
    # Every real alternative backend importable in this environment must give
    # the same solution as SuperLU. Locally that set is usually empty; the
    # Linux CI leg that installs python-mumps exercises the real MUMPS adapter
    # here. (The mocked-MUMPS cross-check below always runs.)
    others = [name for name, cls in (('mumps', MumpsBackend),
                                     ('umfpack', UmfpackBackend),
                                     ('pardiso', PardisoBackend))
              if cls.is_available()]
    for name in others:
        sol, j = _solve_one_bias(name)
        assert np.max(np.abs(sol['v'] - ref['v'])) < 1e-8, name
        assert np.max(np.abs(sol['efn'] - ref['efn'])) < 1e-8, name
        assert np.max(np.abs(sol['efp'] - ref['efp'])) < 1e-8, name
        assert abs(j - jref) <= 1e-8 * abs(jref), name


def test_cross_check_superlu_vs_mocked_mumps(monkeypatch):
    ref, jref = _solve_one_bias('superlu')
    log = _install_fake_mumps(monkeypatch)
    sol, j = _solve_one_bias('mumps')
    assert np.max(np.abs(sol['v'] - ref['v'])) < 1e-8
    assert np.max(np.abs(sol['efn'] - ref['efn'])) < 1e-8
    assert np.max(np.abs(sol['efp'] - ref['efp'])) < 1e-8
    assert abs(j - jref) <= 1e-8 * abs(jref)
    # Per-step reuse actually happened: more numeric factorizations than
    # symbolic analyses (analysis is re-done once per Newton solve, at reset).
    assert log.count('analyze') >= 1
    assert log.count('factor') > log.count('analyze')


def test_solver_bad_backend_raises_at_solve():
    sys_ = _small_gb_system()
    solver = Solver(backend='nope')
    with pytest.raises(ValueError):
        solver.solve(sys_, 'Poisson', verbose=False)
