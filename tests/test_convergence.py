# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Plan-6 convergence-robustness tests.

Covers:
- 6.1 adaptive voltage subdivision in ``IVcurve`` (a giant bias step that fails
      directly is reached by bisecting the step; intermediates are not saved).
- 6.2 residual-based convergence guard -- verified non-binding on healthy runs
      (the linesearch=False A/B reproduces the frozen legacy currents exactly).
- 6.3 backtracking line search -- exercised via a counter, a no-op on healthy
      runs, and bit-identical to the legacy trajectory when disabled.
- 6.4 failure diagnostics in physical units (coordinates + named equation).
- signature guard: the new solver kwargs are keyword-only so the GUI /
      test_suite positional call sites (see plan-6 risks) keep working.
"""
import inspect
import os

import numpy as np
import pytest

import sesame
from sesame.solvers import Solver, ConvergenceError


# --------------------------------------------------------------------------- #
# builders / helpers
# --------------------------------------------------------------------------- #
def _dark_diode():
    """A coarse 1D p-n homojunction in the dark (no generation).

    Forward bias is the stiff transition here, so a large voltage jump is what
    tests the adaptive stepping -- no light ramp to confound it.
    """
    L = 3e-4
    x = np.concatenate((np.linspace(0, 1.2e-4, 60, endpoint=False),
                        np.linspace(1.2e-4, L, 30)))
    sys = sesame.Builder(x)
    sys.add_material({'Nc': 8e17, 'Nv': 1.8e19, 'Eg': 1.5, 'affinity': 3.9,
                      'epsilon': 9.4, 'mu_e': 100, 'mu_h': 100,
                      'tau_e': 10e-9, 'tau_h': 10e-9, 'Et': 0})
    sys.add_donor(1e17, lambda pos: pos < 50e-7)
    sys.add_acceptor(1e15, lambda pos: pos >= 50e-7)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 0, 0, 1e7)
    return sys


def _apply_bias(solver, sys, result, v_volts):
    """Return a copy of ``result`` with the right contact held at ``v_volts``."""
    nx = sys.nx
    s = [nx - 1 + j * nx for j in range(sys.ny)]
    q = 1 if sys.rho[nx - 1] < 0 else -1
    result = {k: np.copy(v) for k, v in result.items()}
    result['v'][s] = solver.equilibrium[s] + q * (v_volts / sys.scaling.energy)
    return result


# --------------------------------------------------------------------------- #
# 6.1 adaptive voltage subdivision
# --------------------------------------------------------------------------- #
def test_ivcurve_subdivides_giant_step(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sys = _dark_diode()
    voltages = [0.0, 0.9]

    # maxiter=30 is too small for a *direct* 0 -> 0.9 V jump. With subdivision
    # disabled the 0.9 V point cannot converge and is recorded as NaN...
    J0 = Solver().IVcurve(sys, voltages, "nodiv", maxiter=30, verbose=False,
                          max_subdivisions=0)
    assert np.isfinite(J0[0]) and np.isnan(J0[1]), \
        "control run should fail at 0.9 V without subdivision: %r" % J0

    # ...and with subdivision enabled the same step is reached by bisection.
    J = Solver().IVcurve(sys, voltages, "iv", maxiter=30, verbose=False,
                         max_subdivisions=6)
    assert J.shape == (2,)
    assert np.all(np.isfinite(J)), \
        "subdivision failed to reach every requested voltage: %r" % J

    # Only the two REQUESTED biases wrote files; the intermediate bisection
    # biases were used purely as warm-start guesses and left no files behind.
    gz = sorted(f for f in os.listdir(tmp_path)
                if f.startswith("iv_") and f.endswith(".gzip"))
    assert gz == ["iv_0.gzip", "iv_1.gzip"], gz


def test_ivcurve_subdivision_logs_intermediate_bias(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    sys = _dark_diode()
    with caplog.at_level("INFO", logger="sesame.solvers"):
        Solver().IVcurve(sys, [0.0, 0.9], "iv", maxiter=30, verbose=True,
                         max_subdivisions=6)
    msgs = [r.getMessage() for r in caplog.records]
    assert any("inserting intermediate bias" in m for m in msgs), \
        "expected an INFO line announcing the inserted intermediate bias"


# --------------------------------------------------------------------------- #
# 6.3 backtracking line search
# --------------------------------------------------------------------------- #
def test_linesearch_backtracking_is_exercised():
    # Even a healthy solve trips the backtracking safeguard: the first damped
    # Newton step routinely increases the residual before it falls. The counter
    # confirms the line search code path is live.
    solver = Solver()
    solver.solve(_dark_diode(), compute='Poisson', verbose=False)
    assert solver.linesearch_backtracks >= 1


def test_linesearch_is_noop_on_healthy_runs():
    # On a healthy run the line search must not move the converged solution: it
    # only replaces the damped step when a shorter step beats the residual, and
    # then still converges to the same root. The converged efn/efp/v arrays with
    # the line search on vs off must agree to within the solver tolerance.
    sys = _dark_diode()

    def run(ls):
        s = Solver()
        s.solve(sys, compute='Poisson', verbose=False, linesearch=ls)
        r = {'efn': np.zeros(sys.nx), 'efp': np.zeros(sys.nx),
             'v': np.copy(s.equilibrium)}
        r = _apply_bias(s, sys, r, 0.4)
        return s.solve(sys, guess=r, verbose=False, linesearch=ls)

    sol_on, sol_off = run(True), run(False)
    for k in ('efn', 'efp', 'v'):
        assert np.allclose(sol_on[k], sol_off[k], rtol=1e-6, atol=1e-8), \
            "line search moved the converged %r beyond solver tolerance" % k


@pytest.mark.parametrize("name", ["fast1_1d_variable_EDOS_gap",
                                  "fast3_2d_singleGB_periodic"])
def test_linesearch_false_reproduces_legacy(name, monkeypatch):
    # Contract: with the line search OFF the Newton trajectory is bit-identical
    # to the pre-plan-6 (legacy) numerics. The frozen fast-tier REFERENCE
    # currents were generated on that legacy code, so linesearch=False must
    # reproduce them exactly here. This also proves the residual guard (6.2) is
    # non-binding: had it ever fired, the currents would differ.
    #
    # Cross-platform note (mirrors test_fast_physics): a different BLAS/SuperLU
    # can introduce ULP drift; if a CI leg flakes, relax to REL_TOL rather than
    # regenerating references.
    import test_fast_physics as tfp
    orig = Solver.solve

    def solve_no_ls(self, *a, **kw):
        kw.setdefault('linesearch', False)
        return orig(self, *a, **kw)

    monkeypatch.setattr(Solver, "solve", solve_no_ls)
    j = tfp._run(name)
    ref = np.asarray(tfp.REFERENCE[name], dtype=float)
    assert np.array_equal(j, ref), \
        "linesearch=False drifted from the legacy reference:\n %r\n vs\n %r" % (j, ref)


# --------------------------------------------------------------------------- #
# 6.4 failure diagnostics
# --------------------------------------------------------------------------- #
def test_failure_diagnostics_report_physical_location():
    sys = _dark_diode()
    solver = Solver()
    solver.solve(sys, compute='Poisson', verbose=False)
    r = {'efn': np.zeros(sys.nx), 'efp': np.zeros(sys.nx),
         'v': np.copy(solver.equilibrium)}
    r = _apply_bias(solver, sys, r, 0.9)

    # A two-iteration budget cannot converge a 0.9 V jump -> forced failure.
    with pytest.raises(ConvergenceError) as ei:
        solver.solve(sys, guess=r, maxiter=2, verbose=False)
    err = ei.value
    msg = str(err)

    # Physical coordinate and a named equation, not a bare row index.
    assert "cm" in msg, msg
    assert any(n in msg for n in
               ("electron continuity", "hole continuity", "Poisson")), msg
    assert "history" in msg, msg
    # Structured attributes populated (plan-2 fields + plan-6 position).
    assert err.worst_equation in ("fn", "fp", "fv")
    assert err.worst_position is not None and len(err.worst_position) == 2
    assert np.isfinite(err.worst_position[0])
    assert len(err.error_history) >= 1


# --------------------------------------------------------------------------- #
# signature guard (plan-6 risks: GUI / test_suite call solve/IVcurve
# positionally; new kwargs must not shift positions -> keyword-only)
# --------------------------------------------------------------------------- #
def test_solve_new_kwargs_are_keyword_only():
    params = inspect.signature(Solver.solve).parameters
    positional = [n for n, p in params.items()
                  if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    assert positional == ['self', 'system', 'compute', 'guess', 'tol',
                          'periodic_bcs', 'maxiter', 'verbose', 'htp']
    for kw in ('errors', 'linesearch', 'res_tol'):
        assert params[kw].kind is inspect.Parameter.KEYWORD_ONLY


def test_ivcurve_new_kwargs_are_keyword_only():
    params = inspect.signature(Solver.IVcurve).parameters
    positional = [n for n, p in params.items()
                  if p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD]
    assert positional == ['self', 'system', 'voltages', 'file_name', 'guess',
                          'tol', 'periodic_bcs', 'maxiter', 'verbose', 'htp',
                          'fmt']
    for kw in ('max_subdivisions', 'linesearch', 'res_tol'):
        assert params[kw].kind is inspect.Parameter.KEYWORD_ONLY


def test_gui_positional_solve_call_still_works():
    # Exactly ui/sim.py's call shape: 8 positional args (system..htp) then
    # errors as a keyword. Must not raise a TypeError from a shifted signature.
    sys = _dark_diode()
    solver = Solver()
    guess = solver.make_guess(sys)
    out = solver.solve(sys, 'Poisson', guess, 1e-6, True, 300, False, 1,
                       errors='ignore')
    assert out is not None and 'v' in out
