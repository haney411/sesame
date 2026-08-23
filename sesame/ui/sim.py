# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.

import re
import numpy as np
from PyQt5.QtCore import *
from PyQt5 import QtCore
import logging

import sesame
from ..solvers import Solver
from .. utils import save_sim
from .common import SAFE_EVAL_NAMES
from scipy.io import savemat


# Plain-language names for the residual equations reported by plan-6's
# ConvergenceError (used in the failure summary shown to the user).
_EQ_WORDS = {"fn": "electron continuity", "fp": "hole continuity",
             "fv": "Poisson"}


class _StepStatusHandler(logging.Handler):
    """Turn the solver's 'step N, error = X' INFO logs into a live status line.

    The solver already logs each Newton step; rather than adding a callback to
    the solver (out of plan-7 scope), we listen for those records and re-emit a
    structured status string for the current bias, e.g. "V = 0.45 V - step 12,
    error 3.2e-4".
    """
    _re = re.compile(r"step (\d+), error = (\S+)")

    def __init__(self, worker):
        super().__init__()
        self.worker = worker

    def emit(self, record):
        try:
            m = self._re.search(record.getMessage())
            if m:
                label = self.worker._bias_label
                prefix = (label + " - ") if label else ""
                self.worker.status.emit("{0}step {1}, error {2}".format(
                    prefix, m.group(1), m.group(2)))
        except Exception:
            pass


class SimulationWorker(QObject):

    simuDone = pyqtSignal()
    newFile = pyqtSignal(str)
    # (completed_bias_count, total_bias_count) for the progress bar.
    progress = pyqtSignal(int, int)
    # human-readable status line ("V = 0.45 V - step 12, error 3.2e-4").
    status = pyqtSignal(str)
    # (short_summary, full_details) when a solve does not converge.
    failed = pyqtSignal(str, str)

    def __init__(self, loop, system, solverSettings,\
                       use_manual_g, generation, paramName, parent=None):
        super(SimulationWorker, self).__init__()

        self.parent = parent

        self.loop = loop
        self.system = system
        self.solverSettings = solverSettings
        self.generation = generation
        self.paramName = paramName
        self.use_manual_g = use_manual_g

        self.logger = logging.getLogger(__name__)
        self.abort = False
        self._bias_label = ""
        self._last_error = None

    @pyqtSlot()
    def abortSim(self):
        self.abort = True

    def _solve(self, solver, system, *args):
        """solve() that returns None on non-convergence but keeps the error.

        Restores the None-based control flow this worker relies on while still
        capturing plan-6's ConvergenceError (with its diagnostics) for the
        failure dialog. Other solver errors propagate to the validation handler.
        """
        self._last_error = None
        try:
            return solver.solve(system, *args)
        except (sesame.ConvergenceError, sesame.LinearSolverError) as e:
            self._last_error = e
            return None

    def _report_failure(self, context):
        """Log and emit a plain-language non-convergence report (plan-6 hints)."""
        err = self._last_error
        details = str(err) if err is not None else \
            "The solver did not converge for {0}.".format(context)
        summary = "The simulation did not converge for {0}.".format(context)
        eq = getattr(err, "worst_equation", None)
        pos = getattr(err, "worst_position", None)
        if eq and pos:
            summary += ("\nLargest residual: {0} near x={1:.3g} cm, y={2:.3g} cm."
                        .format(_EQ_WORDS.get(eq, eq), pos[0], pos[1]))
        self.logger.error(details)
        self.failed.emit(summary, details)

    @pyqtSlot()
    def run(self):
        # A step-status log handler gives a live per-Newton-step status line for
        # the duration of the run; always detach it afterwards.
        self._bias_label = ""
        handler = _StepStatusHandler(self)
        logging.getLogger('sesame').addHandler(handler)
        try:
            self._run()
        finally:
            logging.getLogger('sesame').removeHandler(handler)

    def _run(self):
        loop = self.loop
        system = self.system
        solverSettings = self.solverSettings
        generation = self.generation
        paramName = self.paramName

        # Solver settings
        loopValues, simName, fmt, BCs, contacts_bcs, contacts_WF, Sc,\
        tol, maxiter, useMumps, iterative, ramp, iterPrec, htpy = solverSettings

        # Give contact type and add contacts surface recombination velocities
        left_type, right_type = contacts_bcs
        left_wf, right_wf = contacts_WF

        #===========================================================
        # Equilibrium potential
        #===========================================================
        nx = system.nx

        # Validation errors (bad contacts, uncovered sites, ...) must surface in
        # the simulation-log pane, not crash the worker thread.
        try:
            system.contact_type(left_type, right_type, left_wf, right_wf)
            system.contact_S(*Sc)

            # Create a Solver instance, I don't use the one already present
            solver = Solver(use_mumps=useMumps)

            # Equilibrium guess
            guess = solver.make_guess(system)
            # Solve Poisson equation
            self._bias_label = "Equilibrium"
            self._solve(solver, system, 'Poisson', guess, tol, BCs, maxiter,
                        True, htpy)
        except (sesame.SesameError, ValueError) as e:
            self.logger.error(str(e))
            self.simuDone.emit()
            return

        if solver.equilibrium is not None:
            self.logger.info("Equilibrium electrostatic potential obtained")
            # Construct the solution dictionary
            efn = np.zeros_like(solver.equilibrium)
            efp = np.zeros_like(solver.equilibrium)
            v = np.copy(solver.equilibrium)
            solution = {'efn': efn, 'efp': efp, 'v': v}
        else:
            self._report_failure("the equilibrium electrostatic potential")
            self.simuDone.emit()
            return

        if self.abort:
            self.simuDone.emit()
            return

        #===========================================================
        # Loop over voltages
        #===========================================================
        if loop == "voltage":
            self.logger.info("Nonequilibrium calculation starting now")

            if generation != "" and self.use_manual_g is True:
                # create callable. Restricted namespace (no builtins): a UX
                # guardrail for a clear error on a typo, not a security sandbox.
                # SAFE_EVAL_NAMES must go in the lambda's globals so its body can
                # resolve np/exp/... (eval locals are not visible inside a lambda).
                _env = {"__builtins__": {}}
                _env.update(SAFE_EVAL_NAMES)
                if system.dimension == 1:
                    f = eval('lambda x:' + generation, _env)
                elif system.dimension == 2:
                    f = eval('lambda x, y:' + generation, _env)
                # update generation rate of the system
                try:
                    system.generation(f)
                    has_generation = True
                except Exception:
                    msg = "**  The generation rate could not be interpreted  **"
                    self.logger.error(msg)
                    self.simuDone.emit()
                    return

            if self.use_manual_g is False and system.g.any():
                has_generation = True
            else:
                has_generation = False

            if has_generation is True:
                # Loop at zero bias with increasing defect density of states
                if ramp >  0:
                    self.logger.info("A generation rate is used with a non-zero ramp.")
                system.g /= 10**ramp
                for a in range(ramp):
                    self.logger.info("Amplitude divided by {0}"\
                                                .format(10**(ramp-a)))
                    self._bias_label = "Generation ramp {0}/{1}".format(a + 1, ramp)
                    solution = self._solve(solver, system, 'all', solution,
                                           tol, BCs, maxiter, True, htpy)
                    system.g *= 10 # the last one will be computed as part of
                                   # the voltage loop
                    if solution is None:
                        self._report_failure("the generation ramp")
                        self.simuDone.emit()
                        return
                    if self.abort:
                        self.simuDone.emit()
                        return
            
            # Loop over voltages
            # sites of the right contact
            nx = system.nx
            s = [nx-1 + j*nx  for j in range(system.ny)]

            # sign of the voltage to apply
            if system.rho[nx-1] < 0:
                q = 1
            else:
                q = -1

            # Loop over the applied potentials made dimensionless
            self.logger.info("Voltage loop starts now")
            Vapp = [i / system.scaling.energy for i in loopValues]
            ntot = len(Vapp)
            self.progress.emit(0, ntot)
            for idx, vapp in enumerate(Vapp):
                self._bias_label = "V = {0:.4g} V ({1}/{2})".format(
                    loopValues[idx], idx + 1, ntot)
                self.logger.info("Applied voltage: {0} V".format(loopValues[idx]))
                self.status.emit(self._bias_label)

                # Apply the voltage on the right contact
                solution['v'][s] = solver.equilibrium[s] + q*vapp

                # Call the Drift Diffusion Poisson solver
                solution = self._solve(solver, system, 'all', solution,
                                       tol, BCs, maxiter, True, htpy)
                if self.abort:
                    self.simuDone.emit()
                    return

                if solution is not None:
                    name = simName + "_{0}".format(idx)

                    if fmt == '.mat':
                        save_sim(system, solution, name, fmt='mat')
                    else:
                        filename = "%s.gzip" % name
                        save_sim(system, solution, filename)
                        # signal a new file has been created to the main thread
                        self.newFile.emit(name + '.gzip')
                    self.progress.emit(idx + 1, ntot)
                else:
                    self.logger.info("Aborting now.")
                    self._report_failure(
                        "applied voltage {0} V (index {1})".format(
                            loopValues[idx], idx))
                    self.simuDone.emit()
                    return

            if solution is not None:
                msg = "** Calculations completed successfully **"
                self.logger.info(msg)

        #===========================================================
        # Loop over generation rates
        #===========================================================
        if loop == 'generation':
            self.logger.info("Generation rate loop starting now")
            ntot = len(loopValues)
            self.progress.emit(0, ntot)
            for idx, p in enumerate(loopValues):
                # give the named parameter its value
                self._bias_label = "{0} = {1} ({2}/{3})".format(
                    paramName, p, idx + 1, ntot)
                self.logger.info("Parameter value: {0} = {1}".format(paramName, p))
                self.status.emit(self._bias_label)
                # create callable (restricted namespace, see the voltage loop)
                _env = {"__builtins__": {}}
                _env.update(SAFE_EVAL_NAMES)
                if system.dimension == 1:
                    f = eval('lambda x, {0}:'.format(paramName) + generation, _env)
                elif system.dimension == 2:
                    f = eval('lambda x, y, {0}:'.format(paramName) + generation, _env)
                # update generation rate of the system
                try:
                    system.generation(f, args=(p,))
                except Exception:
                    msg = "**  The generation rate could not be interpreted  **"
                    self.logger.error(msg)
                    self.simuDone.emit()
                    return

                system.g /= 10**ramp
                for a in range(ramp+1):
                    self.logger.info("Amplitude divided by {0}"\
                                                .format(10**(ramp-a)))
                    solution = self._solve(solver, system, 'all', solution, tol,
                                           BCs, maxiter, True, htpy)
                    system.g *= 10
                    if solution is None:
                        self._report_failure(
                            "{0} = {1}".format(paramName, p))
                        self.simuDone.emit()
                        return
                    if self.abort:
                        self.simuDone.emit()
                        return
 
                if solution is not None:
                    name = simName + "_{0}".format(idx)
                    # add some system settings to the saved results
                    solution.update({'x': system.xpts, 'y': system.ypts,\
                                     'affinity': system.bl,\
                                     'Eg': system.Eg, 'Nc': system.Nc,\
                                     'Nv': system.Nv, 'epsilon': system.epsilon})

                    if self.abort:
                        return
                    if fmt == '.mat':
                        save_sim(system, solution, name, fmt='mat')
                    else:
                        filename = "%s.gzip" % name
                        save_sim(system, solution, filename)
                        # signal a new file has been created to the main thread
                        self.newFile.emit(name + '.gzip')
                    self.progress.emit(idx + 1, ntot)
                else:
                    self._report_failure(
                        "{0} = {1} (index {2})".format(paramName, p, idx))
                    self.logger.info("Aborting now.")
                    self.simuDone.emit()
                    return
            if solution is not None:
                msg = "** Calculations completed successfully **"
                self.logger.info(msg)

        # tell main thread to quit this thread
        self.simuDone.emit()
