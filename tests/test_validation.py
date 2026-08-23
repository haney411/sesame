# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Fast tests for the input validation and failure-mode contract (plan 2).

All tests here run in well under a second; they build tiny 1D systems and, at
most, solve a small equilibrium/one-bias problem. Plan-3 folds these into the
project test-suite layout.
"""
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import sesame


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
MATERIAL = {'Nc': 8e17, 'Nv': 1.8e19, 'Eg': 1.5, 'affinity': 3.9,
            'epsilon': 9.4, 'mu_e': 100, 'mu_h': 100, 'tau_e': 10e-9,
            'tau_h': 10e-9, 'Et': 0}


def make_sys(n1=30, n2=20, nA=1e15, add_contacts=True, add_material=True):
    """A tiny 1D p-n homojunction that solves in a few milliseconds."""
    L = 3e-4
    x = np.concatenate((np.linspace(0, 1.2e-4, n1, endpoint=False),
                        np.linspace(1.2e-4, L, n2)))
    sys = sesame.Builder(x)
    if add_material:
        sys.add_material(dict(MATERIAL))
        j = 50e-7
        sys.add_donor(1e17, lambda pos: pos < j)
        sys.add_acceptor(nA, lambda pos: pos >= j)
    if add_contacts:
        sys.contact_type('Ohmic', 'Ohmic')
        sys.contact_S(1e7, 0, 0, 1e7)
    return sys


# --------------------------------------------------------------------------- #
# 2.1 material / defect / contact validation
# --------------------------------------------------------------------------- #
def test_unknown_material_key_raises_with_did_you_mean():
    sys = sesame.Builder(np.linspace(0, 3e-4, 40))
    bad = dict(MATERIAL)
    del bad['mu_e']
    bad['mue'] = 100  # typo
    with pytest.raises(ValueError) as exc:
        sys.add_material(bad)
    msg = str(exc.value)
    assert "mue" in msg
    assert "mu_e" in msg  # did-you-mean suggestion
    assert "Valid parameters" in msg


def test_negative_tau_raises_naming_tau_e():
    sys = sesame.Builder(np.linspace(0, 3e-4, 40))
    bad = dict(MATERIAL)
    bad['tau_e'] = -1e-9
    with pytest.raises(ValueError) as exc:
        sys.add_material(bad)
    assert "tau_e" in str(exc.value)


def test_zero_epsilon_raises():
    sys = sesame.Builder(np.linspace(0, 3e-4, 40))
    bad = dict(MATERIAL)
    bad['epsilon'] = 0
    with pytest.raises(ValueError) as exc:
        sys.add_material(bad)
    assert "epsilon" in str(exc.value)


def test_invalid_contact_type_string_raises():
    sys = sesame.Builder(np.linspace(0, 3e-4, 40))
    sys.add_material(dict(MATERIAL))
    with pytest.raises(ValueError) as exc:
        sys.contact_type('Omic', 'Ohmic')  # typo
    msg = str(exc.value)
    assert "Omic" in msg
    assert "Ohmic" in msg  # suggestion / valid list


def test_schottky_without_wf_raises_and_spelling_fixed():
    sys = sesame.Builder(np.linspace(0, 3e-4, 40))
    sys.add_material(dict(MATERIAL))
    with pytest.raises(ValueError) as exc:
        sys.contact_type('Schottky', 'Ohmic')
    # regression for the old "Shcottky" typo (B17)
    assert "Schottky" in str(exc.value)
    assert "Shcottky" not in str(exc.value)


def test_defect_transition_validation():
    sys = make_sys()
    with pytest.raises(ValueError) as exc:
        sys.add_defects([(0, 0), (3e-4, 0)], 1e14, 1e-15, transition=(0, 1))
    assert "transition" in str(exc.value)


def test_defect_sigma_must_be_positive():
    sys = make_sys()
    with pytest.raises(ValueError) as exc:
        sys.add_defects([(0, 0), (3e-4, 0)], 1e14, -1e-15)
    assert "sigma_e" in str(exc.value)


def test_defect_level_outside_gap_warns():
    sys = make_sys()
    # Eg = 1.5 eV, so a level at 5 eV from the intrinsic level is unphysical.
    with pytest.warns(UserWarning, match="outside the band gap"):
        sys.add_defects([(0, 0), (3e-4, 0)], 1e14, 1e-15, E=5.0)


# --------------------------------------------------------------------------- #
# 2.2 pre-solve validation
# --------------------------------------------------------------------------- #
def test_missing_contact_type_raises_friendly():
    sys = make_sys(add_contacts=False)
    with pytest.raises(sesame.ValidationError) as exc:
        sesame.solve(sys, 'Poisson', verbose=False)
    assert "contact_type" in str(exc.value)


def test_missing_contact_S_raises_for_full_solve():
    sys = make_sys(add_contacts=False)
    sys.contact_type('Ohmic', 'Ohmic')  # but no contact_S
    with pytest.raises(sesame.ValidationError) as exc:
        sesame.solve(sys, 'all', verbose=False)
    assert "contact_S" in str(exc.value)


def test_non_monotonic_mesh_raises():
    x = np.array([0.0, 1e-4, 0.5e-4, 2e-4, 3e-4])  # decreases at index 2
    sys = sesame.Builder(x)
    sys.add_material(dict(MATERIAL))
    sys.add_donor(1e17, lambda pos: True)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 0, 0, 1e7)
    with pytest.raises(sesame.ValidationError) as exc:
        sesame.solve(sys, 'Poisson', verbose=False)
    assert "increasing" in str(exc.value)


def test_duplicate_mesh_node_raises():
    x = np.array([0.0, 1e-4, 1e-4, 2e-4, 3e-4])  # duplicate at index 2
    sys = sesame.Builder(x)
    sys.add_material(dict(MATERIAL))
    sys.add_donor(1e17, lambda pos: True)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 0, 0, 1e7)
    with pytest.raises(sesame.ValidationError) as exc:
        sesame.solve(sys, 'Poisson', verbose=False)
    assert "duplicate" in str(exc.value)


def test_uncovered_sites_detected():
    # Two materials with a gap in the middle -> some sites have Nc==0.
    x = np.linspace(0, 3e-4, 60)
    sys = sesame.Builder(x)
    sys.add_material(dict(MATERIAL), lambda pos: pos < 1e-4)
    sys.add_material(dict(MATERIAL), lambda pos: pos > 2e-4)
    sys.add_donor(1e17, lambda pos: True)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 0, 0, 1e7)
    with pytest.raises(sesame.ValidationError) as exc:
        sesame.solve(sys, 'Poisson', verbose=False)
    msg = str(exc.value)
    assert "not covered by any material" in msg
    assert "cm" in msg  # coordinates reported in physical units


# --------------------------------------------------------------------------- #
# 2.4 defuse the singleton (B7)
# --------------------------------------------------------------------------- #
def test_sesame_solve_different_mesh_sizes_ok():
    # With the old module-level singleton this crashed on the second call with
    # a broadcast error; a fresh Solver per call must make it work.
    sysA = make_sys(n1=30, n2=20)
    rA = sesame.solve(sysA, 'Poisson', verbose=False)
    sysB = make_sys(n1=40, n2=30)  # different mesh size
    rB = sesame.solve(sysB, 'Poisson', verbose=False)
    assert rA['v'].shape[0] == sysA.nx
    assert rB['v'].shape[0] == sysB.nx
    assert np.all(np.isfinite(rA['v']))
    assert np.all(np.isfinite(rB['v']))


def test_reused_solver_recomputes_on_different_doping():
    from sesame.solvers import Solver
    solver = Solver()
    sysA = make_sys(nA=1e15)
    solver.solve(sysA, 'Poisson', verbose=False)
    eqA = np.copy(solver.equilibrium)
    sysB = make_sys(nA=1e17)  # same mesh size, different doping
    solver.solve(sysB, 'Poisson', verbose=False)
    eqB = np.copy(solver.equilibrium)
    assert eqA.shape == eqB.shape
    # fingerprint mismatch must force a recompute -> different equilibrium
    assert not np.allclose(eqA, eqB)


# --------------------------------------------------------------------------- #
# 2.3 failure contract
# --------------------------------------------------------------------------- #
def test_maxiter_forced_failure_raises_convergence_error():
    sys = make_sys()
    with pytest.raises(sesame.ConvergenceError) as exc:
        sesame.solve(sys, 'Poisson', maxiter=1, verbose=False)
    err = exc.value
    assert err.iterations == 1
    assert len(err.error_history) == 1
    assert np.isfinite(err.final_error)
    assert err.worst_equation in ('fn', 'fp', 'fv')
    assert err.worst_site is not None
    assert err.worst_position is not None and len(err.worst_position) == 2


def test_errors_ignore_returns_none():
    sys = make_sys()
    r = sesame.solve(sys, 'Poisson', maxiter=1, verbose=False, errors='ignore')
    assert r is None


def test_bad_errors_kwarg_raises():
    sys = make_sys()
    with pytest.raises(ValueError):
        sesame.solve(sys, 'Poisson', verbose=False, errors='bogus')


# --------------------------------------------------------------------------- #
# 2.3 / 2.4 IVcurve robustness
# --------------------------------------------------------------------------- #
def test_ivcurve_continues_past_unreachable_voltage(tmp_path):
    sys = make_sys()
    guess = sesame.solve(sys, guess=sesame.solve(sys, 'Poisson', verbose=False),
                         verbose=False)
    voltages = [0.0, 5.0, 0.1]  # 5 V is unreachable for this device in one step
    # Disable plan-6 adaptive subdivision so this pins the plan-2
    # continue-past-failure contract directly: a bias that fails must be
    # recorded as NaN without aborting the sweep. (With subdivision enabled --
    # the default -- 5 V is actually reached; that is covered separately in
    # test_convergence.py.)
    J = sesame.IVcurve(sys, voltages, str(tmp_path / "iv"),
                       guess=guess, verbose=False, max_subdivisions=0)
    assert J.shape == (3,)
    assert np.isnan(J[1])           # middle point failed
    assert np.isfinite(J[0])        # first point ok
    assert np.isfinite(J[2])        # sweep continued past the failure


def test_ivcurve_does_not_mutate_guess(tmp_path):
    sys = make_sys()
    guess = sesame.solve(sys, guess=sesame.solve(sys, 'Poisson', verbose=False),
                         verbose=False)
    snapshot = {k: np.copy(v) for k, v in guess.items()}
    sesame.IVcurve(sys, [0.0, 0.1], str(tmp_path / "iv"),
                   guess=guess, verbose=False)
    for k in snapshot:
        assert np.array_equal(snapshot[k], guess[k]), \
            "IVcurve mutated the caller's guess array %r" % k


# --------------------------------------------------------------------------- #
# 2.5 import-time side effects
# --------------------------------------------------------------------------- #
def test_import_leaves_root_logger_untouched():
    code = textwrap.dedent("""
        import logging
        assert len(logging.getLogger().handlers) == 0, 'root handlers before'
        import sesame
        root = logging.getLogger()
        assert len(root.handlers) == 0, 'import sesame added a root handler'
        # the sesame logger only carries a NullHandler
        h = logging.getLogger('sesame').handlers
        assert all(isinstance(x, logging.NullHandler) for x in h), h
        print('OK')
    """)
    out = subprocess.run([sys.executable, '-c', code],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == 'OK'
    # a bare import must be completely silent
    quiet = subprocess.run([sys.executable, '-c', 'import sesame'],
                           capture_output=True, text=True)
    assert quiet.stdout == ''
    assert quiet.stderr == ''
