#!/usr/bin/env python3
"""Benchmark the continuum-DOS grain-boundary source terms (plan-5).

Sibling of ``bench_2d_gb.py``. Where that script measures a full solve (whose
cost is dominated by the linear solver), this one isolates the piece plan-5
changed: the per-Newton-step evaluation of the continuum-defect charge and
recombination integrals, ``defectsF`` + ``defectsJ``, on a continuum (``E=None``)
grain boundary. It times the two integration methods

    quad   -- the original per-site adaptive scipy.integrate.quad loop
    gauss  -- the fixed-order Gauss-Legendre rule vectorized over
              (sites x energy nodes), the plan-5 default

on the tutorial-3 mesh (~138 grain-boundary sites) in a realistic post-
equilibrium state, and reports ms per Newton step and the speedup.

Not part of the test suite -- run it by hand:

    .venv/bin/python benchmarks/bench_continuum.py
    .venv/bin/python benchmarks/bench_continuum.py --dos callable
    .venv/bin/python benchmarks/bench_continuum.py --reps 100
"""
import argparse
import platform
import time

import numpy as np
import scipy

import sesame
import sesame.defects as D


def build_system(dos):
    """Tutorial-3 homojunction mesh with a *continuum* grain boundary.

    ``dos`` selects the defect density of states: a float (uniform) or a callable
    (the wrapped-user-function path, which _eval_dos evaluates on the energy grid).
    """
    Lx = Ly = 3e-4  # [cm]
    x = np.concatenate((np.linspace(0, .2e-4, 30, endpoint=False),
                        np.linspace(0.2e-4, 1.4e-4, 50, endpoint=False),
                        np.linspace(1.4e-4, 2.7e-4, 50, endpoint=False),
                        np.linspace(2.7e-4, 2.98e-4, 30, endpoint=False),
                        np.linspace(2.98e-4, Lx, 10)))
    y = np.concatenate((np.linspace(0, 1.25e-4, 50, endpoint=False),
                        np.linspace(1.25e-4, 1.75e-4, 50, endpoint=False),
                        np.linspace(1.75e-4, Ly, 50)))
    sys = sesame.Builder(x, y)
    sys.add_material({'Nc': 8e17, 'Nv': 1.8e19, 'Eg': 1.5, 'epsilon': 9.4,
                      'Et': 0, 'mu_e': 320, 'mu_h': 40,
                      'tau_e': 10e-9, 'tau_h': 10e-9})
    sys.add_donor(1e17, lambda pos: pos[0] < .1e-4)
    sys.add_acceptor(1e15, lambda pos: pos[0] >= .1e-4)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(1e7, 0, 0, 1e7)

    p1, p2 = (.1e-4, 1.5e-4), (2.9e-4, 1.5e-4)
    N = (1e14) if dos == 'float' else (lambda E: 1e14)
    sys.add_defects([p1, p2], N, 1e-15, E=None, transition=(1, -1))
    return sys


def realistic_state(sys):
    """(n, p) from the equilibrium (Poisson) solution -- a physical state."""
    eq = sesame.solve(sys, 'Poisson', verbose=False)
    v = eq['v']
    efn = np.zeros_like(v)
    efp = np.zeros_like(v)
    n = sys.Nc * np.exp(+sys.bl + efn + v)
    p = sys.Nv * np.exp(-sys.Eg - sys.bl - efp - v)
    return n, p


def one_step(sys, n, p):
    """One Newton step's worth of continuum-defect work: defectsF + defectsJ."""
    N = sys.nx * sys.ny
    rho = np.zeros(N)
    r = np.zeros(N)
    D.defectsF(sys, sys.defects_list, n, p, rho, r)
    d = [np.zeros(N) for _ in range(6)]
    D.defectsJ(sys, sys.defects_list, n, p, *d)


def timed_method(sys, n, p, method, reps):
    D.INTEGRATION_METHOD = method
    one_step(sys, n, p)                      # warm up
    t0 = time.perf_counter()
    for _ in range(reps):
        one_step(sys, n, p)
    return (time.perf_counter() - t0) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dos', choices=('float', 'callable'), default='float',
                    help="defect DOS: uniform float (default) or a callable")
    ap.add_argument('--reps', type=int, default=None,
                    help="repetitions per method (default: quad 5, gauss 50)")
    args = ap.parse_args()

    sesame.set_verbosity('error')
    print("machine : {0} {1} / Python {2}".format(
        platform.system(), platform.machine(), platform.python_version()))
    print("numpy {0} / scipy {1} / sesame {2}".format(
        np.__version__, scipy.__version__, sesame.__version__))

    sys = build_system(args.dos)
    n, p = realistic_state(sys)
    m = len(np.asarray(sys.defects_list[0].sites, int))
    print("system  : {0}x{1} = {2} sites, continuum GB with {3} defect sites"
          .format(sys.nx, sys.ny, sys.nx * sys.ny, m))
    print("DOS     : {0}   Gauss-Legendre order K = {1}\n".format(args.dos, D._GL_ORDER))

    results = {}
    for method, default_reps in (('quad', 5), ('gauss', 50)):
        reps = args.reps or default_reps
        dt = timed_method(sys, n, p, method, reps)
        results[method] = dt
        print("  {0:<6s} : {1:9.3f} ms/step   ({2} reps)"
              .format(method, dt * 1000, reps))

    speedup = results['quad'] / results['gauss']
    print("\n  speedup (quad / gauss) : {0:.0f}x".format(speedup))
    print("  gauss ms/step          : {0:.3f}  (target <= 10 ms/step, >= 20x)"
          .format(results['gauss'] * 1000))


if __name__ == '__main__':
    main()
