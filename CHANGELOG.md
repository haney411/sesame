# Changelog

Notable, user-visible changes. Dates are ISO (YYYY-MM-DD). This file is the
source for the release notes; internal-only refactors are omitted unless they
change behavior.

## [Unreleased] — 2.1

Sesame 2.1 is a modernization release. It installs and runs on the current
scientific-Python stack, fails loudly instead of silently, ships a real test
suite and CI, adds an optional fast linear-solver backend, and gives the GUI a
usability pass. The public API (`sesame.Builder`, `sesame.solve`,
`sesame.IVcurve`, `sesame.Analyzer`, `sesame.save_sim`/`load_sim`,
`sesame.plot`) is unchanged except where noted under *Deprecated* / *Removed*.

### Added
- PEP 621 `pyproject.toml` packaging with declared runtime dependencies
  (numpy, scipy, matplotlib) and optional extras `[gui]`, `[docs]`, `[test]`,
  so a plain `pip install` pulls in what Sesame needs.
- Explicit exception hierarchy — `SesameError` with `ConvergenceError`,
  `LinearSolverError`, `ValidationError` (all importable from `sesame`).
  Solver and validation failures now raise these instead of returning `None`
  or silently discarding bad input.
- Pre-solve input validation in `Builder`: unknown material keys, malformed
  defects/contacts and invalid contact types are rejected with clear messages
  aimed at non-expert users.
- A pytest test suite: a fast regression tier (plain `pytest`) plus an opt-in
  slow golden tier (`pytest -m slow`), a grain-boundary delta-function
  tripwire, and analytic sanity checks. GitHub Actions CI runs the fast tier
  on every push, with a weekly slow-tier workflow.
- A pluggable linear-solver backend, selectable with `Solver(backend=...)` /
  `solve(backend=...)`: MUMPS (via the external `python-mumps`), UMFPACK,
  PARDISO, or SuperLU. When unset, the fastest available is auto-selected in
  that order; SuperLU (SciPy) is always available.
- Convergence robustness: adaptive applied-bias stepping, an optional line
  search, and a residual-based convergence guard, with a detailed
  `ConvergenceError` (per-equation residuals, step history) on failure.
- GUI usability: fields validated with red-flag feedback as you type,
  one-click J–V / recombination outcomes in the Analysis tab, and live run
  progress with failure diagnostics in the log pane.
- Documentation: new Install, Units, Troubleshooting and Data-formats pages, a
  scope/limitations box on the front page, refreshed GUI screenshots, a
  rewritten README install section, and a CI badge.
- `set_verbosity()` (and `Solver(verbose=True)`) to opt into solver logging.
- Type hints on the public API (`Builder`, `Solver.solve`/`IVcurve`,
  `sesame.solve`/`IVcurve`, and the core `Analyzer` data methods).

### Changed
- `sesame.solve` and `sesame.IVcurve` are module-level functions again, with no
  shared `Solver` singleton: a second solve in one session no longer reuses a
  different system's cached equilibrium.
- `IVcurve` no longer mutates the caller's `guess` dictionary or arrays.
- `import sesame` is now silent and side-effect-free: it no longer forces the
  matplotlib backend to `Qt5Agg` or reconfigures the root logger, so it never
  hijacks your plotting backend or floods stdout with debug logs.
- `sesame/__init__.py` assembles the public API with explicit imports and a
  static `__all__` instead of `exec()`.
- Continuum density-of-states defects (`E=None`) integrate over energy with
  vectorized Gauss–Legendre quadrature instead of a per-site
  `scipy.integrate.quad`. This is faster; currents move by ~1e-7 relative,
  below the regression tolerance.
- The residual/Jacobian assembly was modernized (module-level `global` state
  removed). Results are bit-identical to the previous implementation.

### Deprecated
- `Solver(use_mumps=...)` and `solve(use_mumps=...)`. Use
  `backend='mumps'|'umfpack'|'pardiso'|'superlu'|None` instead. The old
  argument still works and maps onto the new backend selection.

### Removed
- The vendored `sesame/mumps/` C wrapper (a PyMUMPS-derived, BSD-licensed
  source) has been deleted. **Migration:** MUMPS support is now provided by the
  external `python-mumps` package — install it (`conda install -c conda-forge
  python-mumps`, or `pip install python-mumps` after a system MUMPS library)
  and Sesame selects it automatically. No `sesame.mumps` build step is needed.
- The vestigial z-axis field in the GUI grid form (Sesame solves in 1D and 2D
  only). Existing `.ini` files still load and round-trip unchanged.
- Committed CPython `.pyc` bytecode and other build artifacts; `.gitignore`
  tightened accordingly.
- Dead code removed in a hygiene pass: unreachable returns/branches, an unused
  recombination-derivative helper, and unused imports (no behavior change).

### Fixed
- GUI no longer crashes on import with matplotlib ≥ 3.9 (removed
  `matplotlib.cm.get_cmap`).
- Current-map plotting works again: the removed `scipy.interpolate.interp2d`
  was replaced with `RegularGridInterpolator`.
- Fragile PyQt4-era `sip` setup and a deprecated `qtconsole` import in the GUI
  were repaired.
- Bare `except:` clauses across the package were narrowed to specific
  exceptions so real errors surface instead of being swallowed.
- Spelling fixes in docstrings, comments, docs, and user-facing error
  messages (including a misspelled Schottky-contact error and a GUI
  "Parameter name" label).
