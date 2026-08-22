"""Legacy entry point for the 8 full-physics golden simulations.

Historically run from inside ``test_suite/`` as ``python run_test_suite.py``;
that still works and prints ``error = ...`` for each case (kept for muscle
memory). The same eight functions are now also driven, with real assertions,
by ``tests/test_golden_slow.py`` (``pytest -m slow``). Importing this module is
side-effect free -- the sweeps only run when it is executed as a script -- so
tooling can import it without triggering the hours-long suite.

WARNING: running this executes all eight simulations serially and takes far
too long for routine use. Prefer ``pytest`` (the fast tier) for day-to-day
checks, or ``pytest -m slow`` (weekly CI) for the full golden run.
"""
from TEST1_variable_EDOS_variable_gap_1d import runTest1
from TEST2_variable_epsilon_1d import runTest2
from TEST3_singleGB_homojunction_2d_periodic import runTest3
from TEST4_singleGB_homojunction_2d_abrupt import runTest4
from TEST5_variable_epsilon_2d_abrupt import runTest5
from TEST6_variable_epsilon_2d_periodic import runTest6
from TEST7_variable_gap_2d_pillars_abrupt import runTest7
from TEST8_variable_gap_2d_pillars_periodic import runTest8


def main():
    print("\nrunning test suite: error should be less than 0.01 for all sims")
    print("\n----------------------------------------------------------------")

    print("\nrunning test 1: 1d variable electronic structure")
    runTest1()

    print("\nrunning test 2: 1d variable epsilon")
    runTest2()

    print("\nrunning test 3: 2d single GB periodic b.c.")
    runTest3()

    print("\nrunning test 4: 2d single GB abrupt b.c.")
    runTest4()

    print("\nrunning test 5: 2d variable epsilon abrupt b.c.")
    runTest5()

    print("\nrunning test 6: 2d variable epsilon periodic b.c.")
    runTest6()

    print("\nrunning test 7: 2d variable electronic structure abrupt b.c.")
    runTest7()

    print("\nrunning test 8: 2d variable electronic structure periodic b.c.")
    runTest8()


if __name__ == '__main__':
    main()
