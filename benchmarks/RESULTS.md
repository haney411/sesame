# Benchmark results — 2D grain-boundary solve (tutorial 3)

Workload: `benchmarks/bench_2d_gb.py`, the tutorial-3 homojunction-with-GB
system (170×150 = 25,500 sites, 76,500 dof, single-level GB defect).
Times are wall-clock (`time.perf_counter`); the per-step breakdown is from
`cProfile` over one bias solve, divided by the number of Newton steps.

## Machine / versions

| | |
|---|---|
| OS / arch | macOS (Darwin) / arm64 |
| Python | 3.14.4 |
| NumPy | 2.5.2 |
| SciPy | 1.18.1 |
| MUMPS backend | **not available** (`python-mumps` does not pip-install on macOS/arm without system libdmumps; conda-forge binaries not used in this venv) |

## Baseline — `feat/test-suite` (before plan-4), SciPy/SuperLU

Command: `.venv/bin/python benchmarks/bench_2d_gb.py`

| Workload | Time |
|---|---|
| equilibrium (Poisson) solve | 2.34 s |
| one bias solve (short circuit, 8 Newton steps) | 11.73 s |
| **full 11-point IV sweep** | **101.20 s** |

Per-Newton-step breakdown (one bias solve, 8 steps):

| Component | s/step | notes |
|---|---|---|
| assembly `getF` (residual) | 0.0164 | |
| assembly `getJ` (Jacobian triplets) | 0.1183 | Python-list `zip`/`chain`/`.tolist()` |
| assembly total (`getF`+`getJ`) | 0.1347 | |
| `_get_system` total (assembly + matrix build) | 0.3067 | matrix build ≈ 0.172 s (`csr_matrix` from Python lists) |
| **linear solve** (`_sparse_solver`, SuperLU) | **1.1506** | **≈ 79 % of a Newton step** |

Observations driving the plan-4 work:

- The **linear solve dominates** at ~1.15 s/step. SuperLU refactors from
  scratch each Newton step; scipy exposes no symbolic-reuse path, and the
  assessment already measured CSC `spsolve`/`splu`/`MMD_AT_PLUS_A` as no
  faster. **A different backend (MUMPS-class) is the only lever on this term.**
- `_get_system` costs 0.31 s/step, of which ~0.17 s is building the sparse
  matrix from Python lists and ~0.13 s is the triplet assembly itself. This is
  the part plan-4 Part A modernizes; target < 0.1 s/step.
- defect (`defectsF`/`defectsJ`) cost is negligible here (single-level GB,
  ~0.0005 s/step total) — the continuum path (plan-5) is the expensive one.

## Post-plan-4 numbers

_Appended below after the assembly modernization (Part A) and backend
infrastructure (Part B) land._
