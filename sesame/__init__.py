# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.

from ._version import __version__

# Attach a NullHandler to the package logger so importing sesame has no logging
# side effects and never touches the root logger (B5). Verbose solver output is
# opt-in via sesame.set_verbosity() / Solver(verbose=True).
import logging as _logging
_logging.getLogger('sesame').addHandler(_logging.NullHandler())
del _logging

# Public API is assembled with plain, explicit imports (no exec/loops -- B20) so
# that ``import sesame`` is greppable and static analysers can follow it.
from .builder import Scaling, Builder
from .solvers import (solve, IVcurve, Solver, set_verbosity, SesameError,
                      ConvergenceError, LinearSolverError, ValidationError)
from .analyzer import Analyzer
from .utils import save_sim, load_sim

__all__ = [
    # submodules kept importable via ``from sesame import *`` for backwards compat
    'builder', 'analyzer',
    # construction and scaling
    'Scaling', 'Builder',
    # solving
    'solve', 'IVcurve', 'Solver', 'set_verbosity',
    # error hierarchy (plan-2)
    'SesameError', 'ConvergenceError', 'LinearSolverError', 'ValidationError',
    # analysis and I/O
    'Analyzer', 'save_sim', 'load_sim',
]

# Plotting helpers pull in matplotlib. A headless install without matplotlib can
# still build systems and solve -- only plotting is unavailable -- so import them
# optionally. The guard is narrowed to ImportError (was a bare bare-except, B20)
# so a real bug inside plotter surfaces instead of being silently swallowed.
try:
    from . import plotter
    from .plotter import plot, plot_line_defects
except ImportError:
    pass
else:
    __all__ += ['plotter', 'plot', 'plot_line_defects']
