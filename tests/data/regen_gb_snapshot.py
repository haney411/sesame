#!/usr/bin/env python
# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Regenerate the grain-boundary delta-function snapshot -- OWNER SIGN-OFF REQUIRED.

    ##################################################################
    #  STOP. Regenerating this snapshot REDEFINES the grain-boundary #
    #  delta-function physics baseline that this project promised    #
    #  NOT to move. Do not run this to "make the test pass".         #
    ##################################################################

``tests/test_gb_delta.py`` compares the planar-defect (grain-boundary) source
terms and their derivatives -- the delta-function discretization that is
sesame's defining, non-standard physics -- against the arrays stored in
``tests/data/gb_delta_snapshot.npz``. That file is the frozen ground truth.

Overwriting it silences the tripwire. Only do so when the change to the
grain-boundary source term is *intended and reviewed*, with the project owner's
explicit sign-off, and record in the commit message exactly which numerical
result changed and why. In normal work -- new solver backend, continuum-defect
refactor (plan-5), convergence work, hygiene -- these numbers must NOT change,
and a failing test means you changed them by accident.

Usage (only with sign-off):

    python tests/data/regen_gb_snapshot.py

It rebuilds the exact same systems and state as the test (it imports the
builders from ``tests/test_gb_delta.py``, so the two can never drift) and writes
``gb_delta_snapshot.npz`` next to this script.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.abspath(os.path.join(HERE, os.pardir))
# Import the shared builders from the test module (single source of truth).
sys.path.insert(0, TESTS)

import numpy as np

import test_gb_delta as gb


def main():
    data = gb.compute_all_snapshots()
    out = os.path.join(HERE, "gb_delta_snapshot.npz")
    np.savez(out, **data)
    print("Wrote %s with %d arrays:" % (out, len(data)))
    for k in sorted(data):
        arr = np.asarray(data[k])
        print("  %-14s shape=%-8s  max|.|=%.6e" % (k, arr.shape, np.max(np.abs(arr))))


if __name__ == "__main__":
    main()
