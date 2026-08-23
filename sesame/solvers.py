# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.

import numpy as np
from scipy.io import savemat
from . import analyzer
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

    def solve(self, system,  compute='all', guess=None, tol=1e-6, periodic_bcs=True,\
              maxiter=300, verbose=True, htp=1, errors='raise'):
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
            behavior of returning ``None``.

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
                                  maxiter=maxiter, verbose=verbose, htp=htp)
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
                                 maxiter=maxiter, verbose=verbose, htp=htp)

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


    def _make_convergence_error(self, system, f, error_history, iterations, reason):
        # Build a ConvergenceError populated with diagnostics from the last
        # residual vector f (groundwork for plan-6). Coordinates are physical.
        msg = ("Newton-Raphson {0} after {1} iteration(s); final update-norm "
               "max|dx| = {2:.3e}.".format(reason, iterations,
                error_history[-1] if error_history else float('nan')))
        # 1 unknown per site at equilibrium (v only), 3 for the full problem.
        neq = 1 if self.equilibrium is None else 3
        worst_site = worst_equation = worst_residual = worst_position = None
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
            msg += (" Largest residual in equation '{0}' at site {1} "
                    "(x={2:.4g} cm, y={3:.4g} cm).".format(
                        worst_equation, worst_site, xc, yc))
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

    def _newton(self, system, x, tol=1e-6, periodic_bcs=True, maxiter=300, verbose=True, htp=1):

        # Select the linear-solver backend (lazy, once) and start a fresh
        # factorization context for this solve: the sparsity pattern is fixed
        # across the Newton iterations below, so a stateful backend analyzes it
        # once and only refactorizes numerically each step (B.2).
        backend = self._ensure_backend(len(x))
        backend.reset()

        htpy = np.linspace(1./htp, 1, htp)
        error_history = []

        for gdx, gamma in enumerate(htpy):
            if verbose:
                logger.info("Newton loop {0}/{1}".format(gdx+1, htp))

            if gamma < 1:
                htol = 1
            else:
                htol = tol

            cc = 0
            converged = False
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
                # compute error
                error = max(np.abs(dx))
                error_history.append(float(error))
                if np.isnan(error) or error > 1e30:
                    raise self._make_convergence_error(
                        system, f, error_history, cc, "diverged")
                if error < htol:
                    converged = True
                    if verbose:
                        logger.info('step {0}, error = {1}'.format(cc, error))
                    break
                # damping and new value of x
                self._damping(dx)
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

    def IVcurve(self, system, voltages, file_name, guess=None, tol=1e-6, 
                periodic_bcs=True, maxiter=300, verbose=True, htp=1, fmt='npz'):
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
                                verbose=verbose, htp=htp)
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
                       verbose=verbose, htp=htp)

        # Applied potentials made dimensionless
        Vapp = [i / system.scaling.energy for i in voltages]
        # Array of the steady state current
        J = np.zeros((len(Vapp),))
        J[:] = np.nan
        failed = []  # voltages whose bias point did not converge

        for idx, vapp in enumerate(Vapp):

            if verbose:
                logger.info("Applied voltage: {0} V".format(voltages[idx]))

            # Apply the voltage on the right contact
            result['v'][s] = self.equilibrium[s] + q*vapp

            # Call the Drift Diffusion Poisson solver. A failure at one bias
            # point must not abort the whole sweep: record NaN and keep the
            # last good solution as the guess for the next bias.
            try:
                new_result = self.solve(system, guess=result, tol=tol,
                                        periodic_bcs=periodic_bcs, maxiter=maxiter,
                                        verbose=verbose, htp=htp, errors='raise')
            except (ConvergenceError, LinearSolverError) as e:
                logger.warning("The solver failed to converge for the applied "
                    "voltage {0} V (index {1}): {2} Continuing the sweep with "
                    "the last good solution as guess.".format(
                        voltages[idx], idx, e))
                failed.append(voltages[idx])
                continue

            result = new_result
            # 1. Save efn, efp, v
            name = file_name + "_{0}".format(idx)
            # add some system settings to the saved results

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
                + " {0} V (index {1}).".format(voltages[idx], idx))

        if failed:
            logger.warning("IVcurve: {0} of {1} bias point(s) failed to "
                "converge: {2} V. Their current is reported as NaN.".format(
                    len(failed), len(Vapp), failed))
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


def solve(system, compute='all', guess=None, tol=1e-6, periodic_bcs=True,
          maxiter=300, verbose=True, htp=1, errors='raise', backend=None,
          use_mumps=None):
    """Module-level convenience wrapper around :meth:`Solver.solve`.

    Backed by a shared module-level :class:`Solver` so that the equilibrium
    potential persists across a manual bias sweep on the same system; the
    system fingerprint (B7) forces a recompute whenever a different system is
    passed. See :meth:`Solver.solve` for the parameters and return value. The
    ``backend`` argument selects the linear-solver backend (``use_mumps`` is
    deprecated; see :class:`Solver`).
    """
    _default_solver.set_backend_preference(backend=backend, use_mumps=use_mumps)
    return _default_solver.solve(
        system, compute=compute, guess=guess, tol=tol, periodic_bcs=periodic_bcs,
        maxiter=maxiter, verbose=verbose, htp=htp, errors=errors)


def IVcurve(system, voltages, file_name, guess=None, tol=1e-6, periodic_bcs=True,
            maxiter=300, verbose=True, htp=1, fmt='npz', backend=None,
            use_mumps=None):
    """Module-level convenience wrapper around :meth:`Solver.IVcurve`.

    Backed by the same shared module-level :class:`Solver` as :func:`solve`
    (the system fingerprint keeps a stale equilibrium from a different system
    from being reused, B7). See :meth:`Solver.IVcurve` for the parameters and
    return value. The ``backend`` argument selects the linear-solver backend
    (``use_mumps`` is deprecated; see :class:`Solver`).
    """
    _default_solver.set_backend_preference(backend=backend, use_mumps=use_mumps)
    return _default_solver.IVcurve(
        system, voltages, file_name, guess=guess, tol=tol,
        periodic_bcs=periodic_bcs, maxiter=maxiter, verbose=verbose, htp=htp,
        fmt=fmt)
