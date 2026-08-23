# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Pluggable sparse linear-solver backends for the Newton solver.

The drift-diffusion Newton loop spends most of its time factorizing the
Jacobian. SuperLU (scipy's default) refactorizes from scratch every step; a
MUMPS-class backend can analyze the sparsity pattern *once* and then only redo
the cheap numeric factorization each step, which is a large win on the big 2D
grain-boundary systems.

A backend is a small duck-typed object -- no ABC ceremony -- with:

    name : str                      human-readable label (logged once per solve)
    reset(self)                     called at the start of each Newton solve;
                                    the sparsity pattern may have changed, so a
                                    stateful backend must drop its analysis
    solve(self, A, b) -> x          solve ``A x = b``. Between calls within one
                                    Newton solve the *values* of A change but
                                    its sparsity *pattern* does not, so a
                                    backend may reuse a symbolic analysis across
                                    calls and only refactor numerically.

``get_backend(preference)`` returns the requested backend, or -- when
``preference is None`` -- the fastest one importable in this environment, in
the order MUMPS > UMFPACK > PARDISO > SuperLU. SuperLU is always available.

Nothing here is imported or probed at ``import sesame`` time: backend selection
is lazy (first solve), so a bare import never touches an optional dependency.
"""
import importlib
import logging

logger = logging.getLogger(__name__)


class SuperLUBackend:
    """scipy's built-in SuperLU, via ``scipy.sparse.linalg.spsolve``.

    Always available, and the default before this backend abstraction existed.
    SuperLU exposes no reusable symbolic-analysis object, so it refactorizes
    from scratch every call -- ``reset`` is a no-op and there is no per-step
    reuse win (``splu`` measured identical to ``spsolve``).

    We call ``spsolve`` on a **CSR** matrix, which is exactly what the old
    ``_sparse_solver`` did. ``spsolve`` hands the CSR/CSC arrays to SuperLU with
    a format flag rather than converting between them, so CSR and CSC take
    slightly different (1-ulp) code paths; routing through CSR keeps this
    backend bit-for-bit identical to the pre-plan-4 solver (see the plan-4
    report). The Jacobian is assembled as CSC for the reuse-capable backends;
    the ``.tocsr()`` here is a cheap format flip.
    """
    name = "SuperLU (scipy)"

    @staticmethod
    def is_available():
        return True

    def reset(self):
        pass

    def solve(self, A, b):
        from scipy.sparse.linalg import spsolve
        return spsolve(A.tocsr(), b)


class MumpsBackend:
    """MUMPS via the ``python-mumps`` package (kwant project).

    Analyzes the sparsity pattern once per Newton solve, then does numeric-only
    factorization each step -- this is where the speedup beyond raw backend
    throughput comes from. Install from conda-forge (``conda install -c
    conda-forge python-mumps``) or, on Linux, pip after ``apt install
    libmumps-seq-dev``.
    """
    name = "MUMPS (python-mumps)"

    @staticmethod
    def is_available():
        try:
            importlib.import_module('mumps')
            return True
        except Exception:
            return False

    def __init__(self):
        self._mumps = importlib.import_module('mumps')
        self._ctx = None

    def reset(self):
        # Drop the symbolic analysis; the next solve re-analyzes for whatever
        # pattern it is handed (equilibrium N-dof vs full 3N-dof differ).
        self._ctx = None

    def solve(self, A, b):
        import numpy as np
        A = A.tocsc()
        if self._ctx is None:
            self._ctx = self._mumps.Context()
            self._ctx.analyze(A)          # symbolic: once per pattern
        self._ctx.factor(A)               # numeric: every step (values change)
        return self._ctx.solve(np.asarray(b))


class UmfpackBackend:
    """UMFPACK via ``scikit-umfpack`` (needs SuiteSparse present).

    Reuses the symbolic factorization across steps through ``UmfpackContext``
    when that two-stage API is available; otherwise falls back to a plain
    per-call ``scipy.sparse.linalg.spsolve(..., use_umfpack=True)``.
    """
    name = "UMFPACK (scikit-umfpack)"

    @staticmethod
    def is_available():
        try:
            importlib.import_module('scikits.umfpack')
            return True
        except Exception:
            return False

    def __init__(self):
        self._umf = importlib.import_module('scikits.umfpack')
        self._ctx = None
        self._two_stage = hasattr(self._umf, 'UmfpackContext')

    def reset(self):
        self._ctx = None

    def solve(self, A, b):
        import numpy as np
        A = A.tocsc().astype(np.float64)
        A.sort_indices()
        b = np.asarray(b, dtype=np.float64)
        if not self._two_stage:
            from scipy.sparse.linalg import spsolve
            return spsolve(A, b, use_umfpack=True)
        try:
            if self._ctx is None:
                self._ctx = self._umf.UmfpackContext()
                self._ctx.symbolic(A)          # once per pattern
            self._ctx.numeric(A)               # every step
            return self._ctx.solve(self._umf.UMFPACK_A, A, b,
                                   autoTranspose=True)
        except Exception:
            # Any incompatibility in the two-stage API: fall back for good to
            # the simple, always-correct per-call path.
            self._two_stage = False
            self._ctx = None
            from scipy.sparse.linalg import spsolve
            return spsolve(A, b, use_umfpack=True)


class PardisoBackend:
    """Intel MKL PARDISO via ``pypardiso`` (x86 platforms with MKL)."""
    name = "PARDISO (pypardiso)"

    @staticmethod
    def is_available():
        try:
            importlib.import_module('pypardiso')
            return True
        except Exception:
            return False

    def __init__(self):
        self._pypardiso = importlib.import_module('pypardiso')

    def reset(self):
        pass

    def solve(self, A, b):
        return self._pypardiso.spsolve(A.tocsr(), b)


# Auto-selection order: fastest first. SuperLU is the always-available anchor.
_BACKENDS = [('mumps', MumpsBackend),
             ('umfpack', UmfpackBackend),
             ('pardiso', PardisoBackend),
             ('superlu', SuperLUBackend)]

_INSTALL_HINTS = {
    'mumps': "Install python-mumps (conda-forge: 'conda install -c "
             "conda-forge python-mumps').",
    'umfpack': "Install scikit-umfpack (needs SuiteSparse).",
    'pardiso': "Install pypardiso (Intel MKL; x86 only).",
    'superlu': "",
}


def get_backend(preference=None):
    """Return a linear-solver backend.

    Parameters
    ----------
    preference : str or None
        One of ``'mumps'``, ``'umfpack'``, ``'pardiso'``, ``'superlu'`` to force
        a specific backend, or ``None`` to auto-select the fastest importable
        one (MUMPS > UMFPACK > PARDISO > SuperLU).

    Raises
    ------
    ValueError
        If a named backend is unknown or is not available in this environment.
    """
    table = dict(_BACKENDS)
    if preference is not None:
        key = str(preference).lower()
        if key not in table:
            raise ValueError(
                "Unknown linear-solver backend {0!r}; choose one of {1} or "
                "None (auto).".format(preference, [k for k, _ in _BACKENDS]))
        cls = table[key]
        if not cls.is_available():
            raise ValueError(
                "Linear-solver backend {0!r} is not available in this "
                "environment. {1}".format(preference, _INSTALL_HINTS[key]))
        return cls()

    for key, cls in _BACKENDS:
        if cls.is_available():
            return cls()
    # unreachable: SuperLU.is_available() is always True
    return SuperLUBackend()
