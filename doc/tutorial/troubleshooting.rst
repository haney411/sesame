.. _troubleshooting:

Convergence troubleshooting
===========================

Sesame solves the drift-diffusion-Poisson equations with a damped Newton
iteration. Most non-convergence is caused by a poor starting point, too large a
voltage step, or an under-resolved mesh -- not by a bug. This page explains what
the solver tells you when it fails and how to fix it.

What happens when a solve fails
-------------------------------

By default :func:`~sesame.solvers.solve` and
:func:`~sesame.solvers.IVcurve` **raise** a
:class:`~sesame.solvers.ConvergenceError` when the Newton iteration does not
converge (the ``errors='raise'`` default). Pass ``errors='ignore'`` to restore
the old behavior of returning ``None`` instead::

    result = sesame.solve(sys, errors='ignore')
    if result is None:
        ...  # handle the failure yourself

Reading a ConvergenceError
--------------------------

The exception message names the equation and the physical location of the
largest residual, and prints the tail of the update-norm history. A typical
message (here from a deliberately bad initial guess) reads:

.. code-block:: text

   Newton-Raphson reached the maximum number of iterations (2) after 2
   iteration(s); final update-norm max|dx| = 1.341e+06. Largest residual:
   Poisson (fv) at x=4.8e-06 cm, y=0 cm (site 4). Update-norm history (last 2):
   4.09e+14, 1.34e+06. Try a finer grid, a better initial guess, or more
   homotopy steps (htp). Pass errors='ignore' to solve() to receive None
   instead of this exception.

The same information is available as attributes for programmatic use:

.. code-block:: python

   try:
       sesame.solve(sys)
   except sesame.ConvergenceError as e:
       print(e.worst_equation)   # 'fv' (Poisson), 'fn' (electron), 'fp' (hole)
       print(e.worst_position)   # (x, y) in cm
       print(e.worst_residual)   # magnitude of the largest residual
       print(e.iterations)       # Newton steps taken
       print(e.error_history)    # max|dx| for every step

What the diagnostics mean:

* **Which equation** (``worst_equation``): ``fv`` is the Poisson equation
  (electrostatics), ``fn`` the electron continuity equation, ``fp`` the hole
  continuity equation. A residual dominated by ``fv`` usually points at charge
  or doping/units problems; ``fn``/``fp`` point at transport/recombination or
  contact conditions.
* **Where** (``worst_position``): the physical coordinate of the worst site. If
  it sits on a grain-boundary line, the message adds a hint to refine the mesh
  across the grain boundary or reduce the voltage step.
* **The update-norm history**: a sequence that *explodes* (each ``max|dx|``
  larger than the last) usually means a units/sign error, wrong doping, or an
  uncovered region of the mesh; a sequence that *oscillates* means the step is
  too large -- take a smaller voltage step and keep the line search on.

Fixing non-convergence
----------------------

Meshing
^^^^^^^

* **Refine across junctions and grain-boundary lines.** Put more nodes where
  the potential and carrier densities change quickly (the space-charge region,
  and any defect line). The tutorial meshes concatenate a fine
  ``np.linspace`` near the junction with a coarser one in the bulk.
* **Keep adjacent spacings similar.** Avoid abrupt jumps in cell size; a ratio
  above roughly 5x between neighboring segments hurts convergence and accuracy.
  The GUI prints a live meshing summary (node count, minimum spacing, and a
  warning when the adjacent-segment ratio exceeds 5x).
* **Use enough nodes.** The solver requires at least four nodes per axis and a
  strictly increasing mesh with no duplicate points (a duplicate gives a
  zero-width cell and a division by zero); it validates this up front with a
  clear error.

Voltage stepping
^^^^^^^^^^^^^^^^

:func:`~sesame.solvers.IVcurve` now **subdivides the applied-bias step
automatically**. When a direct step to a requested voltage fails, it bisects the
interval toward the last converged bias and walks up in smaller steps, using each
intermediate solution only as a warm-start guess (intermediates are never written
to files and never added to the returned current array). This is controlled by
the keyword-only ``max_subdivisions`` argument (default 6, i.e. a smallest step
of :math:`\Delta V / 2^6`); set it to 0 to recover the old direct-step behavior.

If you drive the sweep manually with :func:`~sesame.solvers.solve`, step the bias
in smaller increments and warm-start each solve from the previous solution.

Homotopy and the generation ramp
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* **Newton homotopy** (``htp``): performs several Newton loops that gradually
  turn on the full nonlinearity. Increase ``htp`` (e.g. to 2-3) for a stiff
  system that fails on the first loop.
* **Line search** (``linesearch``, default ``True``): a backtracking line search
  on the residual turns many otherwise-diverging runs into slower-but-successful
  ones. Leave it on; ``linesearch=False`` only exists to reproduce the exact
  legacy iteration.
* **Generation ramp (GUI):** in the Simulation tab's *Algorithm settings*, the
  *Generation ramp* value :math:`k` first solves the dark problem, then turns the
  generation rate on in :math:`k` decade steps (:math:`G/10^{k} \to G`). Use it
  when a solve converges in the dark but not under illumination.

"Largest residual on a grain-boundary site"
-------------------------------------------

When the worst residual sits on a defect line, the exception says so explicitly.
Grain boundaries carry a delta-function charge and recombination term spread over
the transverse cell width, so they are the stiffest part of a 2D problem. The
remedies, in order:

1. refine the mesh across the grain boundary (more nodes perpendicular to the
   defect line);
2. reduce the voltage step (or raise ``max_subdivisions``);
3. keep the line search on and, if needed, raise ``htp``.

A worked failure: tutorial-3 with a coarse voltage list
-------------------------------------------------------

The 2D grain-boundary cell of :doc:`2d_system` (25,500 sites, under
illumination) does not converge if you jump straight to the higher biases. With
adaptive stepping disabled it fails; with the default it succeeds. Requesting
``[0, 0.45, 0.9] V`` (``maxiter=100``):

.. code-block:: python

   # direct steps only -- reproduces the old behavior
   J = sesame.IVcurve(sys, [0, 0.45, 0.9], 'gb', max_subdivisions=0)
   # J = [0.00010707       nan       nan]   -> 0.45 V and 0.9 V both fail

   # default: adaptive subdivision
   J = sesame.IVcurve(sys, [0, 0.45, 0.9], 'gb')   # max_subdivisions=6
   # J = [0.00010707  0.00010672 -0.00095856]      -> all three converge

With ``verbose=True`` the log shows the intermediate biases being inserted and
walked up (none of which are saved or added to ``J``):

.. code-block:: text

   INFO: V=0.9 V did not converge directly; inserting intermediate bias 0.45 V
   INFO: V=0.45 V did not converge directly; inserting intermediate bias 0.225 V
   ...

The fix required no change to the model: the same requested voltages converge
once the solver is allowed to reach them in smaller steps.

.. seealso::

   :doc:`../physics/units` for the input units (a units mistake is a common
   cause of an *exploding* residual), and :class:`sesame.solvers.Solver` for the
   full list of solver keyword arguments.
