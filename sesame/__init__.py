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

__all__ = ['builder', 'analyzer']
for module in __all__:
    exec('from . import {0}'.format(module))

available = [('builder', ['Scaling', 'Builder']),
             ('solvers', ['solve', 'IVcurve', 'set_verbosity', 'SesameError',
                          'ConvergenceError', 'LinearSolverError',
                          'ValidationError']),
             ('analyzer', ['Analyzer'])]
for module, names in available:
    exec('from .{0} import {1}'.format(module, ', '.join(names)))
    __all__.extend(names)

try:
    from . import plotter
    from .plotter import plot_line_defects, plot
    from . import utils
    from .utils import save_sim, load_sim
except:
    pass
else:
    __all__.extend(['plotter', 'plot_line_defects', 'plot'])

