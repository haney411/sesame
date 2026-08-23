#!/usr/bin/env python3
"""Benchmark the plan-6 convergence-robustness overhead on the healthy path.

The line search (default on) costs one extra residual evaluation (getF) per
accepted Newton step. On a healthy run it is otherwise a no-op -- it converges
to the same solution as the legacy damped iteration -- so the only thing to
measure is that extra per-step cost. This times the flagship tutorial-3 grain-
boundary full IV sweep with the line search off (legacy) vs on (new default).

    .venv/bin/python benchmarks/bench_convergence.py            # 10-point IV
    .venv/bin/python benchmarks/bench_convergence.py --points 5 # cheaper

Not part of the test suite. See benchmarks/RESULTS.md for recorded numbers.
"""
import argparse
import platform
import tempfile
import time

import numpy as np
import scipy

import sesame
from bench_2d_gb import build_system


def timed_iv(sys, guess, voltages, linesearch):
    with tempfile.TemporaryDirectory() as td:
        t0 = time.perf_counter()
        j = sesame.IVcurve(sys, voltages, td + "/iv", guess=guess,
                           verbose=False, linesearch=linesearch)
        dt = time.perf_counter() - t0
    return j, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--points', type=int, default=10,
                    help="number of bias points from 0 to 0.9 V (default 10)")
    args = ap.parse_args()

    sesame.set_verbosity('error')
    print("machine : {0} {1} / Python {2}".format(
        platform.system(), platform.machine(), platform.python_version()))
    print("numpy {0} / scipy {1} / sesame {2}".format(
        np.__version__, scipy.__version__, sesame.__version__))

    sys = build_system()
    sys.generation(lambda x, y: 2.3e21 * np.exp(-2.3e4 * x))
    print("system  : {0}x{1} = {2} sites, {3} dof\n".format(
        sys.nx, sys.ny, sys.nx * sys.ny, 3 * sys.nx * sys.ny))

    voltages = np.linspace(0, 0.9, args.points)
    eq = sesame.solve(sys, 'Poisson', verbose=False)

    # legacy path first (bit-identical to master), then the new default.
    j_off, t_off = timed_iv(sys, eq, voltages, linesearch=False)
    j_on, t_on = timed_iv(sys, eq, voltages, linesearch=True)

    scale = max(np.nanmax(np.abs(j_off)), 1e-300)
    max_dev = np.nanmax(np.abs(j_on - j_off)) / scale
    overhead = 100.0 * (t_on - t_off) / t_off

    print("  {0:<32s} {1:8.2f} s".format(
        "full %d-point IV, linesearch=False" % args.points, t_off))
    print("  {0:<32s} {1:8.2f} s".format(
        "full %d-point IV, linesearch=True" % args.points, t_on))
    print("  {0:<32s} {1:8.1f} %".format("line-search overhead", overhead))
    print("  {0:<32s} {1:.2e}".format("max relative current deviation", max_dev))


if __name__ == '__main__':
    main()
