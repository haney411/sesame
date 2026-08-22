# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Shared pytest fixtures and path setup for the sesame test suite.

The layout (plan 3):

- ``test_validation.py``   -- input validation / failure-mode contract (plan 2)
- ``test_fast_physics.py`` -- coarse, fast regression analogues of the 8 golden
                              cases plus a continuum-DOS grain-boundary case
- ``test_gb_delta.py``     -- bit-level tripwire on the grain-boundary
                              delta-function source term (protects the core,
                              non-standard physics through all later work)
- ``test_analytic.py``     -- small textbook sanity checks
- ``test_golden_slow.py``  -- the original 8 full-physics simulations, wrapped
                              in assertions and marked ``slow`` (opt-in)

Nothing here imports PyQt5 or any other GUI dependency; the suite must run in a
headless, GUI-free environment.
"""
import os
import sys

import numpy as np
import pytest

# The eight golden ``TESTn`` modules live in ``test_suite/`` (a sibling of
# ``tests/``), where they have always been imported by bare module name. Put
# that directory on ``sys.path`` so ``test_golden_slow.py`` can import them
# without copying or renaming anything.
_HERE = os.path.dirname(os.path.abspath(__file__))
_TEST_SUITE = os.path.abspath(os.path.join(_HERE, os.pardir, "test_suite"))
if _TEST_SUITE not in sys.path:
    sys.path.insert(0, _TEST_SUITE)

# Directory holding committed reference snapshots (GB delta-function tripwire).
DATA_DIR = os.path.join(_HERE, "data")


@pytest.fixture
def chdir_tmp(tmp_path):
    """Run a test with the CWD set to a fresh temporary directory.

    Several sesame entry points (``IVcurve``, ``save_sim``) write files to the
    current directory; this keeps that clutter out of the checkout.
    """
    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        yield tmp_path
    finally:
        os.chdir(old)


@pytest.fixture
def si_material():
    """A generic silicon-like material dictionary (physical units)."""
    return {'Nc': 8e17, 'Nv': 1.8e19, 'Eg': 1.5, 'affinity': 3.9,
            'epsilon': 9.4, 'mu_e': 320, 'mu_h': 40,
            'tau_e': 10e-9, 'tau_h': 10e-9, 'Et': 0}
