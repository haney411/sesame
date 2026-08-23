# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.

from __future__ import annotations

from typing import TYPE_CHECKING
import numpy as np
from . import analyzer

if TYPE_CHECKING:
    from .builder import Builder
from .utils import save_sim

from .analyzer import Analyzer

from scipy.sparse import csc_matrix
from .getFandJ_eq import getFandJ_eq
from .getF import getF
from .jacobian import getJ
from .linalg import get_backend, SuperLUBackend

import hashlib
import warnings
import logging
logger = logging.getLogger(__name__)

__all__ = ['solve', 'IVcurve', 'set_verbosity', 'SesameError',
           'ConvergenceError', 'LinearSolverError', 'ValidationError']


class SesameError(Exception):
    """Base class for all Sesame-specific errors."""
    pass


class ConvergenceError(SesameError):
    """Raised when the Newton-Raphson solver fails to converge.

    Attributes
    ----------
    iterations: int
        Number of Newton steps taken before giving up.
    final_error: float
        The last update-norm (max|dx|) reached.
    error_history: list of float
        max|dx| for every Newton step taken.
    worst_site: int or None
        Flattened mesh index of the largest residual in the last iteration.
    worst_equation: str or None
        Which equation dominated the residual: 'fn', 'fp' or 'fv'.
    worst_residual: float or None
        Value of the largest residual.
    worst_position: tuple or None
        (x, y) coordinates [cm] of worst_site.
    """
    pass


class LinearSolverError(SesameError):
    """Raised when the sparse linear solve inside a Newton step fails."""
    pass


class ValidationError(SesameError, ValueError):
    """Raised when a system is not ready or valid to be solved.

    Subclasses ValueError so existing ``except ValueError`` handlers keep
    working.
    """
    pass


# Backwards-compatible aliases: these names were technically public.
NewtonError = ConvergenceError
SparseSolverError = LinearSolverError


class BCsError(ValidationError):
    """Deprecated alias kept for backwards compatibility. Raised for unknown
    contact boundary conditions (contact strings are now validated in
    Builder.contact_type)."""
    def __init__(self, BCs):
        super().__init__(
            "Unknown contact boundary conditions {0!r}: must be 'Ohmic', "
            "'Schottky' or 'Neutral'.".format(BCs))


def set_verbosity(level='info'):
    """Print Sesame solver progress messages on the console.

    Attaches a ``StreamHandler`` to the ``"sesame"`` logger (idempotent) so
    that solver progress lines appear. This never touches the root logger, so
    it does not change logging for the rest of the program.

    Parameters
    ----------
    level: str or int
        A level name ('debug', 'info', 'warning', 'error') or a logging level
        integer. Default 'info'.
    """
    if isinstance(level, str):
        lvl = getattr(logging, level.upper(), logging.INFO)
    else:
        lvl = level
    sesame_logger = logging.getLogger('sesame')
    sesame_logger.setLevel(lvl)
    for h in sesame_logger.handlers:
        if getattr(h, '_sesame_console', False):
            h.setLevel(lvl)
            return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
    handler.setLevel(lvl)
    handler._sesame_console = True
    sesame_logger.addHandler(handler)


def _sesame_has_real_handler():
    # Does the 'sesame' logger reach any non-null handler (its own or an
    # ancestor's, e.g. the GUI's root handler)?
    lg = logging.getLogger('sesame')
    while lg is not None:
        for h in lg.handlers:
            if not isinstance(h, logging.NullHandler):
                return True
        if not lg.propagate:
            break
        lg = lg.parent
    return False


def _maybe_enable_console_logging():
    # Preserve today's UX: if the user asked for verbose output but hasn't
    # configured any logging, print progress to the console. Never touches the
    # root logger.
    if not _sesame_has_real_handler():
        set_verbosity('info')


class Solver():
    """
    An object that creates an interface for the equilibrium and nonequilibrium
    solvers of Sesame, and stores the equilibrium electrostatic potential once
    computed.

    Parameters
    ----------
    backend: str or None
        Linear-solver backend: ``'mumps'``, ``'umfpack'``, ``'pardiso'``,
        ``'superlu'``, or ``None`` (default) to auto-select the fastest one
        available (MUMPS > UMFPACK > PARDISO > SuperLU). SuperLU (scipy) is
        always available. Selection is lazy, at the first solve.
    use_mumps: boolean, optional
        Deprecated. ``True`` maps to ``backend=None`` (auto, which prefers
        MUMPS), ``False`` maps to ``backend='superlu'``. Use ``backend``
        instead.

    Attributes
    ----------
    equilibrium: numpy array of floats
        Electrostatic potential computed at thermal equilibrium.
    """

    def __init__(self, use_mumps=None, backend=None):
        self.equilibrium = None
        # fingerprint of the system the cached equilibrium belongs to (B7)
        self._eq_fingerprint = None
        # Count of Newton steps on which the line search had to shorten (or try
        # to shorten) the damped step because it increased the residual.
        # Accumulates across solves; useful as a robustness diagnostic and in
        # tests. Reset it yourself if you want a per-solve count.
        self.linesearch_backtracks = 0
        # Linear-solver backend: preference string (or None=auto) plus the lazily
        # instantiated backend object (selected at first solve).
        self.backend = None
        self._backend_obj = None
        self.set_backend_preference(backend=backend, use_mumps=use_mumps)

    def set_backend_preference(self, backend=None, use_mumps=None):
        """Set the linear-solver backend preference (see :class:`Solver`).

        ``use_mumps`` is accepted for backward compatibility and emits a
        ``DeprecationWarning``. Changing the preference invalidates the cached
        backend so the next solve re-selects.
        """
        if use_mumps is not None:
            warnings.warn(
                "Solver's use_mumps argument is deprecated; use "
                "backend='mumps'|'umfpack'|'pardiso'|'superlu'|None instead.",
                DeprecationWarning, stacklevel=2)
            if backend is None:
                backend = None if use_mumps else 'superlu'
        if backend != self.backend:
            self.backend = backend
            self._backend_obj = None  # force re-selection at next solve

    def _ensure_backend(self, ndof):
        # Lazily select the linear-solver backend (once per Solver, or again if
        # the preference changed). Kept out of import time so a bare
        # ``import sesame`` never probes optional dependencies.
        if self._backend_obj is None:
            self._backend_obj = get_backend(self.backend)
            logger.info("linear solver backend: %s", self._backend_obj.name)
            if (self.backend is None
                    and isinstance(self._backend_obj, SuperLUBackend)
                    and ndof >= 50000):
                # Auto fell back to SuperLU because nothing faster was
                # importable; on a big system that leaves a large speedup on
                # the table. (Replaces the old silent bare-except MUMPS probe.)
                logger.info("install python-mumps (conda-forge) for a "
                            "~3-5x speedup on large 2D systems")
        return self._backend_obj

    def _system_fingerprint(self, system):
        # Cheap content hash of the quantities that determine the equilibrium
        # potential. Used to detect when a reused Solver is handed a different
        # system so we recompute instead of silently reusing a stale result.
        h = hashlib.sha1()
        for arr in (system.rho, system.Eg, system.Nc, system.Nv,
                    system.bl, system.epsilon,
                    np.asarray(system.xpts, dtype=float),
                    np.asarray(system.ypts, dtype=float)):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        h.update(repr(getattr(system, 'contacts_bcs', None)).encode())
        h.update(repr(getattr(system, 'contacts_WF', None)).encode())
        return h.digest()

    def _check_mesh(self, pts, name):
        pts = np.asarray(pts, dtype=float)
        if pts.ndim != 1 or pts.size < 4:
            raise ValidationError(
                "Mesh '{0}' must have at least 4 nodes (got {1}). Refine the "
                "grid.".format(name, pts.size))
        d = np.diff(pts)
        if np.any(d == 0):
            k = int(np.argmax(d == 0))
            raise ValidationError(
                "Mesh '{0}' has a duplicate node at index {1} (value {2:.6g} "
                "cm); duplicate points give a zero cell width and a "
                "division by zero during assembly.".format(name, k, float(pts[k])))
        if np.any(d < 0):
            k = int(np.argmax(d < 0))
            raise ValidationError(
                "Mesh '{0}' is not strictly increasing (it decreases at index "
                "{1}: {2:.6g} -> {3:.6g} cm). Provide monotonically increasing "
                "coordinates.".format(name, k + 1, float(pts[k]), float(pts[k + 1])))

    def _validate(self, system, compute='all'):
        # Contact boundary conditions are needed for every solve.
        if getattr(system, 'contacts_bcs', None) is None:
            raise ValidationError(
                "No contact boundary conditions set. Call "
                "sys.contact_type('Ohmic', 'Ohmic') (or 'Schottky'/'Neutral') "
                "before solving.")
        # Surface recombination velocities are only needed out of equilibrium.
        if compute == 'all' and not (hasattr(system, 'Scn') and
                                     hasattr(system, 'Scp')):
            raise ValidationError(
                "No contact recombination velocities set. Call "
                "sys.contact_S(Scn_left, Scp_left, Scn_right, Scp_right) [cm/s] "
                "before solving the full drift-diffusion-Poisson problem.")
        # Mesh sanity.
        self._check_mesh(system.xpts, 'xpts')
        if system.ny > 1:
            self._check_mesh(system.ypts, 'ypts')
        # Material coverage: every site needs Nc, Nv, Eg and epsilon.
        uncovered = (system.Nc == 0) | (system.Nv == 0) | \
                    (system.Eg == 0) | (system.epsilon == 0)
        if np.any(uncovered):
            n_bad = int(np.count_nonzero(uncovered))
            s0 = int(np.argmax(uncovered))
            i, j = s0 % system.nx, s0 // system.nx
            x0 = float(system.xpts[i])
            y0 = float(system.ypts[j]) if system.ny > 1 else 0.0
            raise ValidationError(
                "{0} mesh site(s) are not covered by any material (first at "
                "x={1:.4g} cm, y={2:.4g} cm). Every site needs Nc, Nv, Eg and "
                "epsilon; check the location functions passed to "
                "add_material().".format(n_bad, x0, y0))


    def make_guess(self, system):
        # Make a linear assumption based on Dirichlet contacts
        nx = system.nx
        # determine what the potential on the left might be
        if system.contacts_bcs[0] == 'Ohmic' or\
           system.contacts_bcs[0] == 'Neutral':
            if system.rho[0] < 0: # p-doped
                v_left = -system.Eg[0]\
                         - np.log(abs(system.rho[0])/system.Nv[0]) - system.bl[0]
            else: # n-doped
                v_left = np.log(system.rho[0]/system.Nc[0]) - system.bl[0]
        if system.contacts_bcs[0] == 'Schottky':
            v_left = -system.contacts_WF[0] / system.scaling.energy

        # determine what the potential on the right might be
        if system.contacts_bcs[1] == 'Ohmic' or\
           system.contacts_bcs[1] == 'Neutral':
            if system.rho[nx-1] < 0:
                v_right = -system.Eg[nx-1] - np.log(abs(system.rho[nx-1])/system.Nv[nx-1]) - system.bl[nx-1]
            else:
                v_right = np.log(system.rho[nx-1]/system.Nc[nx-1]) - system.bl[nx-1]
        if system.contacts_bcs[1] == 'Schottky':
            v_right = -system.contacts_WF[1] / system.scaling.energy


        # Make a linear guess for the equilibrium potential
        v = np.linspace(v_left, v_right, system.nx)
        if system.dimension == 2:
            # replicate the guess in the y-direction
            v = np.tile(v, system.ny) 


        return v

    def solve(self, system: Builder, compute: str = 'all', guess: dict | None = None,
              tol: float = 1e-6, periodic_bcs: bool = True, maxiter: int = 300,
              verbose: bool = True, htp: int = 1, *, errors: str = 'raise',
              linesearch: bool = True, res_tol: float = 1e-6) -> dict | None:
        """
        Solve the drift diffusion Poisson equation on a given discretized
        system out of equilibrium. If the equilibrium electrostatic potential is
        not yet computed, the routine will compute it and save it for further
        computations.

        Parameters
        ----------
        system: Builder
            The discretized system.
        compute: string
            Set to 'all' to solve the full drift-diffusion-Poisson equations, or
            to 'Poisson' to only solve the Poisson equation. Default is set to
            'all'.
        guess: dictionary of numpy arrays of floats
            Contains the one-dimensional arrays of the initial guesses for the
            electron quasi-Fermi level, the hole quasi-Fermi level and the
            electrostatic potential. Keys should be 'efn', 'efp' and 'v'.
        tol: float
            Accepted error made by the Newton-Raphson scheme.
        periodic_bcs: boolean
            Defines the choice of boundary conditions in the y-direction. True
            (False) corresponds to periodic (abrupt) boundary conditions.
        maxiter: integer
            Maximum number of steps taken by the Newton-Raphson scheme.
        verbose: boolean
            The solver returns the step number and the associated error at every
            step if set to True (default).
        htp: integer
            Number of homotopic Newton loops to perform.
        errors: string
            What to do when the solver fails to converge. 'raise' (default)
            raises a :class:`ConvergenceError`; 'ignore' restores the old
            behavior of returning ``None``. Keyword-only.
        linesearch: boolean
            Enable the backtracking line search on the residual infinity-norm
            (default ``True``). It turns many otherwise-diverging Newton runs
            into slower-but-successful ones at the cost of one extra residual
            evaluation per accepted step. Pass ``False`` to recover the exact
            legacy damped-Newton iteration (used for A/B comparisons).
            Keyword-only.
        res_tol: float
            Relative floor for the residual-based convergence guard (default
            ``1e-6``). Convergence additionally requires the unpreconditioned
            residual ``max|F|`` to fall below ``res_tol * max(1, res_0)`` (where
            ``res_0`` is the residual at the first Newton step), which stops a
            *false* convergence where damping shrinks the update while the
            residual stays large. Calibrated to be non-binding on healthy runs.
            Keyword-only.

        Returns
        -------

        solution: dictionary with  numpy arrays of floats
            Dictionary containing the one-dimensional arrays of the solution. The
            keys are the same as the ones for the guess. With ``errors='raise'``
            (the default) a :class:`ConvergenceError` is raised if no solution
            could be found; with ``errors='ignore'`` ``None`` is returned.
        """
        if errors not in ('raise', 'ignore'):
            raise ValueError("solve(errors=...) must be 'raise' or 'ignore', "
                             "got {0!r}.".format(errors))

        self._validate(system, compute)
        if verbose:
            _maybe_enable_console_logging()

        try:
            # Check if we only want the electrostatic potential
            if compute == 'Poisson': # Only Poisson is solved
                self.equilibrium = None # delete it to force its computation
            # Discard a cached equilibrium that belongs to a different system
            # (B7): a reused Solver must not silently reuse a stale result.
            elif self.equilibrium is not None and \
                    self._eq_fingerprint != self._system_fingerprint(system):
                self.equilibrium = None

            if self.equilibrium is None:
                if verbose == True:
                    logger.info("Solving for the equilibrium electrostatic potential")

                # Do not overwrite ``guess`` here: the full problem below still
                # needs the efn/efp/v dict when one was supplied.
                if guess is None:
                    eq_guess = self.make_guess(system)
                elif type(guess) is dict:
                    eq_guess = guess['v']
                else:
                    eq_guess = guess

                # Compute the potential (Newton returns an array)
                self.equilibrium = self._newton(system, eq_guess, tol=tol,\
                                  periodic_bcs=periodic_bcs,\
                                  maxiter=maxiter, verbose=verbose, htp=htp,\
                                  linesearch=linesearch, res_tol=res_tol)
                self._eq_fingerprint = self._system_fingerprint(system)

            # Return now if the electrostatic potential is all we wanted
            if compute == 'Poisson':
                efn = np.zeros_like(self.equilibrium)
                efp = np.zeros_like(self.equilibrium)
                return {'efn': efn, 'efp':efp, 'v':np.copy(self.equilibrium)}

            # Otherwise, keep going with the full problem
            if compute == 'all':
                # array to pass to Newton routine
                x = np.zeros((3*system.nx*system.ny,), dtype=np.float64)
                if guess is None: # I will try with equilibrium
                    x[2::3] = np.copy(self.equilibrium)
                else:
                    x[0::3] = guess['efn']
                    x[1::3] = guess['efp']
                    x[2::3] = guess['v']

                # Compute solution (Newton returns an array)
                x = self._newton(system, x, tol=tol, periodic_bcs=periodic_bcs,\
                                 maxiter=maxiter, verbose=verbose, htp=htp,\
                                 linesearch=linesearch, res_tol=res_tol)

                return {'efn': x[0::3], 'efp': x[1::3], 'v': x[2::3]}

        except (ConvergenceError, LinearSolverError):
            if errors == 'ignore':
                return None
            raise


    def _damping(self, dx):
        # This damping procedure is inspired from Solid-State Electronics, vol. 19,
        # pp. 991-992 (1976).

        b = np.abs(dx) > 1
        dx[b] = np.log(1+np.abs(dx[b])*1.72)*np.sign(dx[b])


    def _sparse_solver(self, J, f):
        # Delegate to the selected backend. Any numerical failure (e.g. a
        # singular Jacobian raised by the factorization) becomes a
        # LinearSolverError so the failure contract (errors='ignore' -> None,
        # IVcurve continues the sweep) is preserved regardless of backend.
        try:
            return self._backend_obj.solve(J, f)
        except LinearSolverError:
            raise
        except Exception as e:
            raise LinearSolverError(
                "The linear system could not be solved with the {0} backend "
                "({1}: {2}). The Jacobian may be singular. Pass errors='ignore' "
                "to solve() to receive None instead of this exception.".format(
                    self._backend_obj.name, type(e).__name__, e)) from e


    def _get_system(self, x, system, periodic_bcs):
        # Compute the residual f and Jacobian J of J * dx = -f. The Jacobian is
        # assembled directly into CSC (what SuperLU/UMFPACK want; the MUMPS
        # adapter converts). Duplicate (row,col) triplets from the periodic
        # %-indexing are summed by scipy.
        if self.equilibrium is None:
            size = system.nx * system.ny
            f, rows, columns, data = getFandJ_eq(system, x)
        else:
            size = 3 * system.nx * system.ny
            f = getF(system, x[2::3], x[0::3], x[1::3], self.equilibrium)
            rows, columns, data = getJ(system, x[2::3], x[0::3], x[1::3])

        J = csc_matrix((data, (rows, columns)), shape=(size, size),
                       dtype=np.float64)
        return f, J


    def _residual_only(self, x, system, periodic_bcs):
        # Just the residual vector f (no Jacobian), for the line search's trial
        # points. Mirrors the branch in _get_system. At equilibrium the eq
        # assembly also builds Jacobian triplets we discard, but the equilibrium
        # system is small and its line-search evaluations are cheap.
        if self.equilibrium is None:
            f = getFandJ_eq(system, x)[0]
        else:
            f = getF(system, x[2::3], x[0::3], x[1::3], self.equilibrium)
        return f


    # Human-readable names for the three equations of the full DDP system.
    _EQ_NAMES = {'fn': 'electron continuity', 'fp': 'hole continuity',
                 'fv': 'Poisson'}

    def _make_convergence_error(self, system, f, error_history, iterations, reason):
        # Build a ConvergenceError populated with diagnostics from the last
        # residual vector f. Everything reported to the user is in physical
        # units (cm); thresholds stay dimensionless internally.
        msg = ("Newton-Raphson {0} after {1} iteration(s); final update-norm "
               "max|dx| = {2:.3e}.".format(reason, iterations,
                error_history[-1] if error_history else float('nan')))
        # 1 unknown per site at equilibrium (v only), 3 for the full problem.
        neq = 1 if self.equilibrium is None else 3
        worst_site = worst_equation = worst_residual = worst_position = None
        hints = []
        if f is not None and len(f) > 0:
            row = int(np.argmax(np.abs(f)))
            if neq == 3:
                worst_site = row // 3
                worst_equation = {0: 'fn', 1: 'fp', 2: 'fv'}[row % 3]
            else:
                worst_site = row
                worst_equation = 'fv'
            worst_residual = float(f[row])
            i, j = worst_site % system.nx, worst_site // system.nx
            xc = float(system.xpts[i])
            yc = float(system.ypts[j]) if system.ny > 1 else 0.0
            worst_position = (xc, yc)
            msg += (" Largest residual: {0} ({1}) at x={2:.4g} cm, y={3:.4g} cm "
                    "(site {4}).".format(
                        self._EQ_NAMES[worst_equation], worst_equation,
                        xc, yc, worst_site))
            # Does the worst site sit on a planar defect (grain boundary)?
            on_defect = any(
                worst_site in np.asarray(d.sites)
                for d in getattr(system, 'defects_list', []))
            if on_defect:
                hints.append(
                    "the residual peaks on a grain-boundary site; consider "
                    "refining the mesh across the grain boundary or reducing "
                    "the voltage step")
        # Classify the tail of the update-norm history as exploding vs
        # oscillating and map that to concrete, non-expert advice.
        tail = [e for e in error_history[-5:] if np.isfinite(e)]
        trend = None
        if len(tail) >= 3:
            diffs = np.diff(tail)
            if np.all(diffs > 0):
                trend = 'exploding'
            elif np.any(diffs[:-1] * diffs[1:] < 0):
                trend = 'oscillating'
        if trend == 'exploding':
            hints.append(
                "the update norm grew every step (exploding from the start "
                "usually means a units mistake, a wrong doping sign, or an "
                "uncovered region -- re-check the inputs)")
        elif trend == 'oscillating':
            hints.append(
                "the update norm is oscillating -- take a smaller voltage step "
                "(IVcurve subdivides automatically) or keep the line search on")
        if tail:
            msg += " Update-norm history (last {0}): {1}.".format(
                len(tail), ", ".join("{0:.2e}".format(e) for e in tail))
        if hints:
            msg += " Hint: " + "; ".join(hints) + "."
        msg += (" Try a finer grid, a better initial guess, or more homotopy "
                "steps (htp). Pass errors='ignore' to solve() to receive None "
                "instead of this exception.")
        err = ConvergenceError(msg)
        err.iterations = iterations
        err.error_history = list(error_history)
        err.final_error = error_history[-1] if error_history else float('nan')
        err.worst_site = worst_site
        err.worst_equation = worst_equation
        err.worst_residual = worst_residual
        err.worst_position = worst_position
        return err

    def _homotopy_residual(self, x, system, periodic_bcs, gamma, f0):
        # The residual the Newton loop is actually driving to zero: the raw
        # residual minus the frozen homotopy offset (the offset is only nonzero
        # for gamma < 1).
        f = self._residual_only(x, system, periodic_bcs)
        if f0 is not None:
            f = f - (1.0 - gamma) * f0
        return f

    def _line_search(self, system, x, dx, f_base, periodic_bcs, gamma, f0):
        # Backtracking safeguard on the residual infinity-norm. ``f_base`` is
        # the (homotopy-adjusted) residual at the current ``x``; ``base_norm``
        # is the value the full damped step is measured against. Returns
        # ``(new_x, increased)`` where ``increased`` is True only when the step
        # we accept still leaves the residual above ``base_norm``.
        #
        # Why not require a strict decrease: the existing log-damping is itself
        # a globalization, and a damped step is often NOT a descent direction
        # for ||F|| -- on healthy runs the residual routinely ticks up on the
        # first damped step and then falls (measured: at most one such step in
        # a row). So the full damped step is trusted whenever backtracking can't
        # find something strictly better; the search only *replaces* the step
        # when a shorter step along the same direction genuinely beats the
        # current residual (the case that rescues an otherwise-diverging run),
        # which keeps healthy trajectories identical to the damped scheme.
        base_norm = np.max(np.abs(f_base))
        x_full = x + dx
        full_norm = np.max(np.abs(
            self._homotopy_residual(x_full, system, periodic_bcs, gamma, f0)))
        if not np.isfinite(full_norm):
            # F blew up along the full step: hand back the un-stepped point so
            # the shorter tries below get a chance; if all fail we still return
            # x_full and the divergence checks upstream catch it.
            full_norm = np.inf
        if full_norm <= base_norm:
            return x_full, False        # residual did not increase: trust it
        # Residual increased: look for a shorter step that beats base_norm.
        self.linesearch_backtracks += 1
        scale = 1.0
        for _ in range(4):
            scale *= 0.5
            x_try = x + scale * dx
            n_try = np.max(np.abs(
                self._homotopy_residual(x_try, system, periodic_bcs, gamma, f0)))
            if n_try < base_norm:
                return x_try, False     # a shorter step rescued the residual
        # Nothing beat base_norm: keep the full damped step (its update-norm
        # progress) and report the residual as increased for the caller's cap.
        return x_full, True

    def _newton(self, system, x, tol=1e-6, periodic_bcs=True, maxiter=300,
                verbose=True, htp=1, linesearch=True, res_tol=1e-6):

        # Select the linear-solver backend (lazy, once) and start a fresh
        # factorization context for this solve: the sparsity pattern is fixed
        # across the Newton iterations below, so a stateful backend analyzes it
        # once and only refactorizes numerically each step (B.2).
        backend = self._ensure_backend(len(x))
        backend.reset()

        htpy = np.linspace(1./htp, 1, htp)
        error_history = []
        # The full problem stacks three unknowns per site (efn, efp, v); the
        # equilibrium problem carries v only. Used for the per-variable DEBUG
        # breakdown of the update norm below.
        full = self.equilibrium is not None

        for gdx, gamma in enumerate(htpy):
            if verbose:
                logger.info("Newton loop {0}/{1}".format(gdx+1, htp))

            if gamma < 1:
                htol = 1
            else:
                htol = tol

            cc = 0
            converged = False
            nonmono = 0        # consecutive non-monotone line-search steps
            res_0 = None       # residual max|F| at the first step (gamma == 1)
            if gamma != 1:
                f0, _ = self._get_system(x, system, periodic_bcs)
            while not converged:
                cc = cc + 1

                # solve linear system
                f, J = self._get_system(x, system, periodic_bcs)
                if gamma != 1:
                    f -= (1-gamma)*f0

                dx = self._sparse_solver(J, -f)
                if dx is None:
                    raise LinearSolverError(
                        "The linear system could not be solved (singular "
                        "Jacobian?). Pass errors='ignore' to solve() to "
                        "receive None instead of this exception.")
                dx.transpose()
                # compute error (update infinity-norm) -- identical to legacy.
                error = max(np.abs(dx))
                error_history.append(float(error))
                # Per-variable breakdown of the update norm at DEBUG. The three
                # components share one tolerance because all are dimensionless
                # (kT units), so max over them equals ``error``; the split just
                # shows which variable dominates. Only computed when DEBUG is on.
                if full and logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "step %d update norms: efn=%.3e efp=%.3e v=%.3e", cc,
                        np.max(np.abs(dx[0::3])), np.max(np.abs(dx[1::3])),
                        np.max(np.abs(dx[2::3])))
                if np.isnan(error) or error > 1e30:
                    raise self._make_convergence_error(
                        system, f, error_history, cc, "diverged")

                # Residual-based convergence guard (final homotopy loop only).
                # ``max|F|`` is the unpreconditioned residual; requiring it to
                # be small *as well as* the update stops a false convergence in
                # which damping shrinks dx while F stays large. Calibrated to be
                # non-binding on healthy runs: res_tol * max(1, res_0) sits far
                # above the residual any healthy solve carries at convergence
                # (measured worst case ~7e-9 vs a 1e-6 floor).
                res = None
                if gamma == 1:
                    res = float(np.max(np.abs(f)))
                    if res_0 is None:
                        res_0 = res
                if error < htol:
                    if res is not None and res >= res_tol * max(1.0, res_0):
                        # Update tiny but residual still large: not truly
                        # converged. Fall through and keep iterating; the run
                        # ends at maxiter with full diagnostics rather than
                        # returning a silent, wrong "solution".
                        logger.debug(
                            "step %d: update norm %.3e < tol but residual %.3e "
                            ">= %.3e; continuing (possible false convergence)",
                            cc, error, res, res_tol * max(1.0, res_0))
                    else:
                        converged = True
                        if verbose:
                            logger.info('step {0}, error = {1}'.format(cc, error))
                        break
                # damping and new value of x
                self._damping(dx)
                if linesearch:
                    x, increased = self._line_search(
                        system, x, dx, f, periodic_bcs, gamma,
                        f0 if gamma != 1 else None)
                    # Genuine divergence shows up as the residual climbing every
                    # step; a healthy damped run ticks up at most once before
                    # falling. Bail only after several increases in a row (the
                    # explosion check above catches the fast blow-ups).
                    if increased:
                        nonmono += 1
                        if nonmono >= 5:
                            raise self._make_convergence_error(
                                system,
                                self._homotopy_residual(
                                    x, system, periodic_bcs, gamma,
                                    f0 if gamma != 1 else None),
                                error_history, cc,
                                "diverged (the residual increased on 5 "
                                "consecutive steps despite backtracking)")
                    else:
                        nonmono = 0
                else:
                    # Exact legacy update: keep bit-identical to master when the
                    # line search is disabled.
                    x += dx
                # print status of solution procedure
                if verbose:
                    logger.info('step {0}, error = {1}'.format(cc, error))
                # give up after maxiter steps without convergence
                if cc >= maxiter:
                    raise self._make_convergence_error(
                        system, f, error_history, cc,
                        "reached the maximum number of iterations ({0})".format(maxiter))

        return x

    def _solve_at_bias(self, system, result, v_volts, q, s, tol, periodic_bcs,
                       maxiter, verbose, htp, linesearch, res_tol):
        # Solve the full DDP problem with the right contact held at ``v_volts``
        # (physical volts), warm-started from ``result``. ``result`` is copied
        # so the caller keeps its last converged solution if this attempt fails
        # (only the contact row of the copy is overwritten). Raises on failure.
        trial = {k: np.copy(val) for k, val in result.items()}
        trial['v'][s] = self.equilibrium[s] + q * (v_volts / system.scaling.energy)
        return self.solve(system, guess=trial, tol=tol, periodic_bcs=periodic_bcs,
                          maxiter=maxiter, verbose=verbose, htp=htp,
                          errors='raise', linesearch=linesearch, res_tol=res_tol)

    def _adaptive_bias(self, system, result, V_prev, V_target, q, s, tol,
                       periodic_bcs, maxiter, verbose, htp, linesearch, res_tol,
                       max_subdivisions):
        # Reach the applied bias ``V_target`` (volts) starting from ``V_prev``
        # (volts, the bias ``result`` is converged at). A direct step is tried
        # first; on failure the interval [V_prev, V_target] is bisected toward
        # the last converged bias, iteratively, down to ΔV/2**max_subdivisions.
        # Returns ``(result, V_reached, deepest_dv)``; ``V_reached == V_target``
        # on full success (with ``deepest_dv`` None), otherwise the deepest bias
        # that did converge (>= V_prev) and the smallest ΔV that was attempted.
        full_step = V_target - V_prev
        if full_step == 0.0 or max_subdivisions <= 0:
            # Nothing to bisect (repeated bias, or adaptive stepping disabled):
            # a single direct attempt.
            try:
                result = self._solve_at_bias(
                    system, result, V_target, q, s, tol, periodic_bcs, maxiter,
                    verbose, htp, linesearch, res_tol)
                return result, V_target, None
            except (ConvergenceError, LinearSolverError):
                return result, V_prev, abs(full_step)

        min_step = abs(full_step) / (2 ** max_subdivisions)
        pending = [V_target]        # stack of biases to reach; top tried next
        v_now = V_prev              # deepest converged bias so far
        deepest = abs(full_step)    # smallest ΔV attempted (for the give-up log)
        while pending:
            v_next = pending[-1]
            try:
                result = self._solve_at_bias(
                    system, result, v_next, q, s, tol, periodic_bcs, maxiter,
                    verbose, htp, linesearch, res_tol)
            except (ConvergenceError, LinearSolverError):
                seg = abs(v_next - v_now)
                deepest = min(deepest, seg)
                if seg <= min_step * (1 + 1e-9):
                    # Already at the finest allowed step and still failing.
                    return result, v_now, deepest
                v_mid = 0.5 * (v_now + v_next)
                if verbose:
                    logger.info(
                        "V={0:g} V did not converge directly; inserting "
                        "intermediate bias {1:g} V".format(v_next, v_mid))
                pending.append(v_mid)
                continue
            # converged at v_next: it becomes the new warm start / V_prev
            v_now = v_next
            pending.pop()
        return result, v_now, None

    def IVcurve(self, system: Builder, voltages: np.ndarray, file_name: str,
                guess: dict | None = None, tol: float = 1e-6,
                periodic_bcs: bool = True, maxiter: int = 300, verbose: bool = True,
                htp: int = 1, fmt: str = 'npz',
                *, max_subdivisions: int = 6, linesearch: bool = True,
                res_tol: float = 1e-6) -> np.ndarray:
        """
        Solve the Drift Diffusion Poisson equations for the voltages provided. The
        results are stored in files with ``.npz`` format by default (See below for
        saving in Matlab format). The steady state current is computed at the
        end of the voltage loop and returned. Note that the
        potential is always applied on the right contact.

        Parameters
        ----------
        system: Builder
            The discretized system.
        voltages: array-like
            List of voltages for which the current should be computed.
        file_name: string
            Name of the file to write the data to. The file name will be appended
            the index of the voltage list, e.g. ``file_name_0.npz``.
        guess: dictionary of numpy arrays of floats (optional)
            Starting point of the solver. Keys of the dictionary must be 'efn',
            'efp', 'v' for the electron and quasi-Fermi levels, and the
            electrostatic potential respectively.
        tol: float
            Accepted error made by the Newton-Raphson scheme.
        periodic_bcs: boolean
            Defines the choice of boundary conditions in the y-direction. True
            (False) corresponds to periodic (abrupt) boundary conditions.
        maxiter: integer
            Maximum number of steps taken by the Newton-Raphson scheme.
        verbose: boolean
            The solver returns the step number and the associated error at every
            step, and this function prints the current applied voltage if set to True (default).
        htp: integer
            Number of homotopic Newton loops to perform.
        fmt: string
            Format string for the data files. Use ``mat`` to save the data in a
            Matlab format (version 5 and above).
        max_subdivisions: integer
            Maximum number of times the applied-bias step between two requested
            voltages may be bisected when a direct step fails to converge
            (default 6, i.e. a smallest step of ``ΔV / 2**6``). Keyword-only.
            Intermediate biases are used only as warm-start guesses: they are
            not written to files and not added to the returned current array.
            Set to 0 to disable adaptive stepping.
        linesearch: boolean
            Passed through to :meth:`solve` (default ``True``). Keyword-only.
        res_tol: float
            Passed through to :meth:`solve` (default ``1e-6``). Keyword-only.

        Returns
        -------
        J: numpy array of floats
            Steady state current computed for each voltage value.

        Notes
        -----
        The data files can be loaded and used as follows:

        >>> results = np.load('file.npz')
        >>> efn = results['efn']
        >>> efp = results['efp']
        >>> v = results['v']
        """
        # create a dictionary 'result' with efn and efp
        if guess is None:
            result = self.solve(system, compute='Poisson', tol=tol,
                                periodic_bcs=periodic_bcs, maxiter=maxiter,
                                verbose=verbose, htp=htp, linesearch=linesearch,
                                res_tol=res_tol)
        else:
            # Deep-copy the caller's guess arrays (B15): we mutate the boundary
            # values below and must not clobber the user's arrays.
            result = {k: np.copy(v) for k, v in guess.items()}

        # sites of the right contact
        nx = system.nx
        s = [nx-1 + j*nx for j in range(system.ny)]

        # sign of the voltage to apply
        if system.rho[nx-1] < 0:
            q = 1
        else:
            q = -1

        # Solving equilibrium potential first. Reuse a cached equilibrium only
        # when it provably belongs to *this* system (B7); otherwise recompute,
        # so a reused Solver never applies a stale equilibrium from a different
        # system.
        if self.equilibrium is not None and \
                self._eq_fingerprint == self._system_fingerprint(system):
            if verbose:
                logger.info("Equilibrium potential already computed. Moving on.")
        else:
            self.solve(system, compute='Poisson', tol=tol,
                       periodic_bcs=periodic_bcs, maxiter=maxiter,
                       verbose=verbose, htp=htp, linesearch=linesearch,
                       res_tol=res_tol)

        # Array of the steady state current
        J = np.zeros((len(voltages),))
        J[:] = np.nan
        failed = []  # voltages whose bias point did not converge

        # Applied bias of the current ``result``. All biases are measured from
        # the dark equilibrium (result carries efn=efp=0, v=equilibrium here),
        # so the last converged bias starts at 0 V.
        V_prev = 0.0

        for idx, v_target in enumerate(voltages):

            if verbose:
                logger.info("Applied voltage: {0} V".format(v_target))

            # Reach the requested bias, subdividing the step adaptively if a
            # direct jump fails to converge. Intermediate biases are warm-start
            # guesses only -- never saved, never added to J.
            result, v_reached, deepest_dv = self._adaptive_bias(
                system, result, V_prev, float(v_target), q, s, tol,
                periodic_bcs, maxiter, verbose, htp, linesearch, res_tol,
                max_subdivisions)

            if v_reached != float(v_target):
                # Could not reach this bias even after subdividing: record NaN,
                # keep the last converged solution as the guess, and move on.
                logger.warning(
                    "IVcurve: the applied voltage {0} V (index {1}) did not "
                    "converge even after subdividing down to ΔV={2:.3g} V (last "
                    "converged bias {3:g} V); recording NaN and continuing the "
                    "sweep.".format(v_target, idx, deepest_dv, v_reached))
                failed.append(v_target)
                V_prev = v_reached
                continue

            V_prev = float(v_target)
            # 1. Save efn, efp, v (keyed to the REQUESTED voltage index).
            name = file_name + "_{0}".format(idx)
            if fmt == 'mat':
                save_sim(system, result, name, fmt='mat')
            else:
                filename = "%s.gzip" % name
                save_sim(system, result, filename)
            # 2. Compute the steady state current
            try:
                az = Analyzer(system, result)
                J[idx] = az.full_current()
            except Exception:
               logger.info("Could not compute the current for the applied voltage"\
                + " {0} V (index {1}).".format(v_target, idx))

        if failed:
            logger.warning("IVcurve: {0} of {1} bias point(s) failed to "
                "converge: {2} V. Their current is reported as NaN.".format(
                    len(failed), len(voltages), failed))
        return J


# A single module-level Solver backs the convenience wrappers. This lets the
# equilibrium potential -- computed once (typically by a ``compute='Poisson'``
# call) -- persist across a manually driven bias sweep, which is the documented
# idiom used by the tutorials and the test suite:
#
#     veq = sesame.solve(sys, 'Poisson')['v']
#     for vapp in voltages:
#         guess['v'][right_contact] = veq[right_contact] + q*vapp
#         guess = sesame.solve(sys, guess=guess)
#
# A fresh Solver per call would have no cached equilibrium and would instead
# recompute it from ``guess['v']`` -- whose contact values already carry the
# applied bias -- yielding a *biased* "equilibrium" and a frozen current (the
# contact reference densities n_eq/p_eq would match the injected densities).
# Reusing one Solver is safe because Solver.solve/IVcurve fingerprint the system
# (B7) and recompute the equilibrium whenever handed a different system, so no
# stale state leaks between unrelated solves.
_default_solver = Solver()


def solve(system: Builder, compute: str = 'all', guess: dict | None = None,
          tol: float = 1e-6, periodic_bcs: bool = True, maxiter: int = 300,
          verbose: bool = True, htp: int = 1, errors: str = 'raise',
          backend: str | None = None, use_mumps: bool | None = None,
          *, linesearch: bool = True, res_tol: float = 1e-6) -> dict | None:
    """Module-level convenience wrapper around :meth:`Solver.solve`.

    Backed by a shared module-level :class:`Solver` so that the equilibrium
    potential persists across a manual bias sweep on the same system; the
    system fingerprint (B7) forces a recompute whenever a different system is
    passed. See :meth:`Solver.solve` for the parameters and return value. The
    ``backend`` argument selects the linear-solver backend (``use_mumps`` is
    deprecated; see :class:`Solver`); ``linesearch`` and ``res_tol`` tune the
    convergence robustness (see :meth:`Solver.solve`).
    """
    _default_solver.set_backend_preference(backend=backend, use_mumps=use_mumps)
    return _default_solver.solve(
        system, compute=compute, guess=guess, tol=tol, periodic_bcs=periodic_bcs,
        maxiter=maxiter, verbose=verbose, htp=htp, errors=errors,
        linesearch=linesearch, res_tol=res_tol)


def IVcurve(system: Builder, voltages: np.ndarray, file_name: str,
            guess: dict | None = None, tol: float = 1e-6, periodic_bcs: bool = True,
            maxiter: int = 300, verbose: bool = True, htp: int = 1, fmt: str = 'npz',
            backend: str | None = None, use_mumps: bool | None = None,
            *, max_subdivisions: int = 6, linesearch: bool = True,
            res_tol: float = 1e-6) -> np.ndarray:
    """Module-level convenience wrapper around :meth:`Solver.IVcurve`.

    Backed by the same shared module-level :class:`Solver` as :func:`solve`
    (the system fingerprint keeps a stale equilibrium from a different system
    from being reused, B7). See :meth:`Solver.IVcurve` for the parameters and
    return value. The ``backend`` argument selects the linear-solver backend
    (``use_mumps`` is deprecated; see :class:`Solver`); ``max_subdivisions``,
    ``linesearch`` and ``res_tol`` tune the convergence robustness.
    """
    _default_solver.set_backend_preference(backend=backend, use_mumps=use_mumps)
    return _default_solver.IVcurve(
        system, voltages, file_name, guess=guess, tol=tol,
        periodic_bcs=periodic_bcs, maxiter=maxiter, verbose=verbose, htp=htp,
        fmt=fmt, max_subdivisions=max_subdivisions, linesearch=linesearch,
        res_tol=res_tol)
