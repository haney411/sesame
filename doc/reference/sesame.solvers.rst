.. _solvers_doc:

:mod:`sesame.solvers` -- Equilibrium and nonequilibrium solvers
===============================================================

Sesame offers several solvers to address quickly specific problems (equilibrium
potential, IV curve) without having to manage a cumbersome machinery to get to
the solution.

Convenience functions
---------------------

The functions below are re-exported at the top level as `sesame.solve` and
`sesame.IVcurve`, so the solver is transparent for the user. They are backed by
a single module-level :class:`~sesame.solvers.Solver` instance, which stores the
equilibrium potential of the system as soon as it has been computed and reuses
it across a manual bias sweep on the same system (the system is fingerprinted so
a stale equilibrium is never reused for a different system).

.. module:: sesame.solvers

.. autosummary::
   :toctree: generated/

   solve
   IVcurve
   set_verbosity


Exceptions
----------

The solver raises typed exceptions on failure (see :meth:`Solver.solve`); all
subclass :class:`SesameError`.

.. autosummary::
   :toctree: generated/

   SesameError
   ConvergenceError
   LinearSolverError
   ValidationError


Creating  another solver
------------------------

Making another solver is done by creating an instance of the
:class:`sesame.solvers.Solver` class. This is the place to pin a particular
linear-solver ``backend`` (``'mumps'``, ``'umfpack'``, ``'pardiso'`` or
``'superlu'``) instead of the default auto-selection.

.. toctree::
   :maxdepth: 1

   sesame.solvers.solver

