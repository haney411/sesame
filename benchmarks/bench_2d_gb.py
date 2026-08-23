#!/usr/bin/env python3
"""Benchmark the flagship 2D grain-boundary solve (tutorial 3).

Times three workloads on the tutorial-3 system (170x150 = 25,500 sites,
76,500 dof):

  1. equilibrium (Poisson) solve
  2. one out-of-equilibrium bias solve (short-circuit, with generation)
  3. the full 11-point IV sweep (equilibrium + Jsc + 10 bias points)

and prints a per-Newton-step breakdown (assembly vs linear solve) obtained
with cProfile.  Not part of the test suite -- run it by hand:

    .venv/bin/python benchmarks/bench_2d_gb.py               # scipy/auto backend
    .venv/bin/python benchmarks/bench_2d_gb.py --backend superlu
    .venv/bin/python benchmarks/bench_2d_gb.py --quick       # skip the full IV

The harness is deliberately backend-agnostic: it passes ``backend=`` to
``sesame.solve``/``IVcurve`` only when the installed sesame accepts it, so the
same committed script measures both the pre- and post-plan-4 code.
"""
import argparse
import cProfile
import inspect
import platform
import pstats
import tempfile
import time

import numpy as np
import scipy

import sesame


def build_system():
    """The tutorial-3 homojunction-with-GB system, without generation."""
    Lx = 3e-4  # [cm]
    Ly = 3e-4  # [cm]
    x = np.concatenate((np.linspace(0, .2e-4, 30, endpoint=False),
                        np.linspace(0.2e-4, 1.4e-4, 50, endpoint=False),
                        np.linspace(1.4e-4, 2.7e-4, 50, endpoint=False),
                        np.linspace(2.7e-4, 2.98e-4, 30, endpoint=False),
                        np.linspace(2.98e-4, Lx, 10)))
    y = np.concatenate((np.linspace(0, 1.25e-4, 50, endpoint=False),
                        np.linspace(1.25e-4, 1.75e-4, 50, endpoint=False),
                        np.linspace(1.75e-4, Ly, 50)))
    sys = sesame.Builder(x, y)
    mat = {'Nc': 8e17, 'Nv': 1.8e19, 'Eg': 1.5, 'epsilon': 9.4, 'Et': 0,
           'mu_e': 320, 'mu_h': 40, 'tau_e': 10 * 1e-9, 'tau_h': 10 * 1e-9}
    sys.add_material(mat)

    junction = .1e-4  # [cm]
    sys.add_donor(1e17, lambda pos: pos[0] < junction)
    sys.add_acceptor(1e15, lambda pos: pos[0] >= junction)

    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 0, 0, 1e7)

    rho_GB, S_GB, E_GB = 1e14, 1e-14, 0.4
    p1 = (.1e-4, 1.5 * 1e-4)
    p2 = (2.9e-4, 1.5 * 1e-4)
    sys.add_defects([p1, p2], rho_GB, S_GB, E=E_GB, transition=(1, 0))
    sys.add_defects([p1, p2], rho_GB, S_GB, E=E_GB, transition=(0, -1))
    return sys


def _kw(func, backend):
    """backend=... only if this sesame build's signature accepts it."""
    if backend is not None and 'backend' in inspect.signature(func).parameters:
        return {'backend': backend}
    return {}


def timed(label, fn):
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    print("  {0:<34s} {1:8.2f} s".format(label, dt))
    return out, dt


def profile_one_bias(backend):
    """cProfile a single bias solve; return (stats, n_newton_full)."""
    sys = build_system()
    eq = sesame.solve(sys, 'Poisson', verbose=False, **_kw(sesame.solve, backend))
    sys.generation(lambda x, y: 2.3e21 * np.exp(-2.3e4 * x))
    pr = cProfile.Profile()
    pr.enable()
    sesame.solve(sys, guess=eq, verbose=False, **_kw(sesame.solve, backend))
    pr.disable()
    st = pstats.Stats(pr)
    return st


def _stat(st, needles):
    """Total cumulative time over functions whose name contains any needle,
    plus the max primitive call count among them."""
    tot = 0.0
    ncalls = 0
    for (fn_file, _, fn_name), value in st.stats.items():
        cc, nc, tt, ct = value[0], value[1], value[2], value[3]
        label = "{0}:{1}".format(fn_file, fn_name)
        if any(nd in label for nd in needles):
            tot += ct
            ncalls = max(ncalls, cc)
    return tot, ncalls


def print_breakdown(st):
    # number of full-system assemblies == Newton steps of the bias solve
    _, n_getF = _stat(st, ['getF.py:getF'])
    _, n_getJ = _stat(st, ['jacobian.py:getJ'])
    n_steps = max(n_getF, n_getJ, 1)

    t_getF, _ = _stat(st, ['getF.py:getF'])
    t_getJ, _ = _stat(st, ['jacobian.py:getJ'])
    t_defF, _ = _stat(st, ['defects.py:defectsF'])
    t_defJ, _ = _stat(st, ['defects.py:defectsJ'])
    t_matrix, _ = _stat(st, ['_get_system'])
    t_lin, _ = _stat(st, ['_sparse_solver'])

    assembly = t_getF + t_getJ  # residual + Jacobian triplet building
    print("\n  --- per-Newton-step breakdown (one bias solve, "
          "{0} steps) ---".format(n_steps))
    print("  {0:<34s} {1:8.4f} s".format("assembly getF (residual)",
                                         t_getF / n_steps))
    print("  {0:<34s} {1:8.4f} s".format("assembly getJ (jacobian)",
                                         t_getJ / n_steps))
    print("  {0:<34s} {1:8.4f} s".format("  of which defectsF",
                                         t_defF / n_steps))
    print("  {0:<34s} {1:8.4f} s".format("  of which defectsJ",
                                         t_defJ / n_steps))
    print("  {0:<34s} {1:8.4f} s".format("assembly total (getF+getJ)",
                                         assembly / n_steps))
    print("  {0:<34s} {1:8.4f} s".format("_get_system total (asm+matrix build)",
                                         t_matrix / n_steps))
    print("  {0:<34s} {1:8.4f} s".format("linear solve (_sparse_solver)",
                                         t_lin / n_steps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', default=None,
                    help="linear-solver backend "
                         "(mumps|umfpack|pardiso|superlu); default = auto")
    ap.add_argument('--quick', action='store_true',
                    help="skip the full IV sweep")
    args = ap.parse_args()

    sesame.set_verbosity('error')
    print("machine : {0} {1} / Python {2}".format(
        platform.system(), platform.machine(), platform.python_version()))
    print("numpy {0} / scipy {1} / sesame {2}".format(
        np.__version__, scipy.__version__, sesame.__version__))
    print("backend request: {0}\n".format(args.backend or 'auto'))

    sys = build_system()
    print("system  : {0}x{1} = {2} sites, {3} dof".format(
        sys.nx, sys.ny, sys.nx * sys.ny, 3 * sys.nx * sys.ny))

    eq, t_eq = timed("equilibrium (Poisson) solve",
                     lambda: sesame.solve(sys, 'Poisson', verbose=False,
                                          **_kw(sesame.solve, args.backend)))
    sys.generation(lambda x, y: 2.3e21 * np.exp(-2.3e4 * x))
    sc, t_bias = timed("one bias solve (short circuit)",
                       lambda: sesame.solve(sys, guess=eq, verbose=False,
                                            **_kw(sesame.solve, args.backend)))

    if not args.quick:
        voltages = np.linspace(0, .9, 10)
        with tempfile.TemporaryDirectory() as td:
            prefix = td + "/bench_iv"
            _, t_iv = timed(
                "full 11-point IV sweep",
                lambda: sesame.IVcurve(sys, voltages, prefix, guess=sc,
                                       verbose=False,
                                       **_kw(sesame.IVcurve, args.backend)))

    print_breakdown(profile_one_bias(args.backend))


if __name__ == '__main__':
    main()
