# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Golden physics tier: the original 8 full-physics simulations, asserted.

These are the ground-truth validation cases. Each ``runTestN`` builds a fine
mesh, sweeps many bias points, and returns ``(j, j_ref)`` where ``j_ref`` is the
hard-coded reference current array (COMSOL or a frozen sesame result) that has
shipped with the suite for years. The meshes, voltages, tolerances and
reference numbers are the ground truth and are NOT modified here -- this module
only wraps the existing functions in assertions.

They are minutes each, so they are marked ``slow`` and excluded from a bare
``pytest`` (see ``addopts`` in pyproject.toml). Run them explicitly with
``pytest -m slow`` -- this is what the weekly ``slow-tests.yml`` CI job does.
Do NOT run the whole tier locally on a whim.

The success criterion is the historical one: the relative current error against
the reference stays below 1% at every bias point.
"""
import numpy as np
import pytest

# Imported by bare module name; ``tests/conftest.py`` puts ``test_suite/`` on
# sys.path. Import failures here would be a real regression, so they are not
# guarded.
from TEST1_variable_EDOS_variable_gap_1d import runTest1
from TEST2_variable_epsilon_1d import runTest2
from TEST3_singleGB_homojunction_2d_periodic import runTest3
from TEST4_singleGB_homojunction_2d_abrupt import runTest4
from TEST5_variable_epsilon_2d_abrupt import runTest5
from TEST6_variable_epsilon_2d_periodic import runTest6
from TEST7_variable_gap_2d_pillars_abrupt import runTest7
from TEST8_variable_gap_2d_pillars_periodic import runTest8

pytestmark = pytest.mark.slow

GOLDEN_CASES = [
    ("test1_1d_variable_EDOS_variable_gap", runTest1),
    ("test2_1d_variable_epsilon", runTest2),
    ("test3_2d_singleGB_periodic", runTest3),
    ("test4_2d_singleGB_abrupt", runTest4),
    ("test5_2d_variable_epsilon_abrupt", runTest5),
    ("test6_2d_variable_epsilon_periodic", runTest6),
    ("test7_2d_variable_gap_pillars_abrupt", runTest7),
    ("test8_2d_variable_gap_pillars_periodic", runTest8),
]


@pytest.mark.parametrize("name,runner", GOLDEN_CASES,
                         ids=[c[0] for c in GOLDEN_CASES])
def test_golden(name, runner):
    j, j_ref = runner()
    j = np.asarray(j, dtype=float)
    j_ref = np.asarray(j_ref, dtype=float)
    assert j.shape == j_ref.shape
    assert np.all(np.isfinite(j)), f"{name}: non-finite currents {j}"
    # Historical symmetric-relative-error metric, asserted at every bias point.
    error = np.max(np.abs((j_ref - j) / (0.5 * (j_ref + j))))
    assert error < 0.01, f"{name}: max relative current error {error:.3e} >= 0.01"
