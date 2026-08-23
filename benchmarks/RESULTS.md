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

## Post-plan-4 — `feat/solver-performance`, SciPy/SuperLU (auto backend)

Command: `.venv/bin/python benchmarks/bench_2d_gb.py`

| Workload | Baseline | Post-plan-4 | Change |
|---|---|---|---|
| equilibrium (Poisson) solve | 2.34 s | 1.42 s | −39 % |
| one bias solve (8 Newton steps) | 11.73 s | 9.71 s | −17 % |
| **full 11-point IV sweep** | **101.20 s** | **87.28 s** | **−14 %** |

Per-Newton-step breakdown (one bias solve, 8 steps):

| Component | Baseline s/step | Post-plan-4 s/step |
|---|---|---|
| assembly `getF` (residual) | 0.0164 | 0.0158 |
| assembly `getJ` (Jacobian triplets) | 0.1183 | 0.0520 |
| **`_get_system` total (assembly + matrix build)** | **0.3067** | **0.0738** |
| linear solve (`_sparse_solver`, SuperLU) | 1.1506 | 1.1161 |

**Assembly target met:** `_get_system` is **0.074 s/step < 0.1 s/step**. The
old ~0.17 s/step spent building the sparse matrix from Python lists is
essentially gone (constructing CSC from NumPy arrays), and `getJ` triplet
building dropped 0.118 → 0.052 s.

**SciPy-only IV target (≤ 60 s) NOT met on this hardware — 87 s.** With SciPy
the Newton step is dominated by the SuperLU factorization (1.12 s/step ≈ 94 %
of the post-plan-4 step; the assessment already measured CSC `spsolve`/`splu`/
`MMD_AT_PLUS_A` as no faster). Assembly was never more than ~0.3 s/step, so
even driving it to zero cannot reach 60 s: at ~78 Newton steps × ~1.12 s of
factorization, the sweep is factorization-bound at ~87 s. The only lever on
this term is a MUMPS-class backend — which is what Part B adds but which does
not install on this macOS/arm machine. This is a limitation of the objective vs
the measured facts (the plan itself notes SuperLU has "no free win"), not of
the delivered code. See the plan-4 execution report.

## MUMPS-class backend (≤ 35 s target)

Not measurable on this machine (`python-mumps`/`scikit-umfpack`/`pypardiso` do
not build here — no system MUMPS/SuiteSparse, arm not x86-MKL). The backend
code paths are merged and unit-tested with a mocked context
(`tests/test_linalg_backends.py`), including a full `Solver` cross-check proving
the solution is backend-independent to < 1e-8 and that per-step numeric-only
factorization reuse is wired correctly. **The ≤ 35 s target must be confirmed
on a MUMPS-capable environment (a conda-forge `python-mumps` env, or the Linux
CI leg that `apt install`s `libmumps-seq-dev`).**

Projection (not a measurement): if MUMPS reuses its symbolic analysis and cuts
the numeric factorization to ~0.2–0.4 s/step (its stated target), a Newton step
falls to ~0.27–0.47 s and the full IV to roughly **20–35 s**, i.e. within the
≤ 35 s target.

# Benchmark results — continuum-DOS grain-boundary source terms (plan-5)

Workload: `benchmarks/bench_continuum.py`, the same tutorial-3 mesh but with a
**continuum** (`E=None`) grain boundary (138 defect sites). Unlike the
single-level GB above — whose defect cost is ~0.0005 s/step, negligible against
the linear solve — a continuum GB integrates the charge and recombination source
terms over the band gap **per site, every Newton step**. Times are the mean of
`defectsF` + `defectsJ` over many repetitions in a realistic post-equilibrium
state (same machine/versions as above).

| Integration method | float DOS | callable DOS |
|---|---|---|
| `quad` (per-site adaptive `scipy.integrate.quad`, original) | 491.7 ms/step | 521.5 ms/step |
| **`gauss`** (fixed-order Gauss-Legendre K=256, vectorized, **plan-5 default**) | **1.67 ms/step** | **1.70 ms/step** |
| **speedup** | **295×** | **306×** |

Both meet the plan-5 gate (≥ 20× and ≤ 10 ms/step). The old adaptive loop makes
`O(sites)` Python calls to `quad`, each of which makes tens of Python calls to
the integrand; the `gauss` path is a single vectorized NumPy expression over the
`(sites × K)` grid.

# Benchmark results — convergence-robustness line search (plan-6)

Workload: `benchmarks/bench_convergence.py`, the same tutorial-3 grain-boundary
system with generation, full 10-point IV sweep (0 → 0.9 V). Measures the cost of
the backtracking line search (default on) vs the legacy damped iteration
(`linesearch=False`) on the **healthy** path — the line search is otherwise a
no-op there (it converges to the same solution), so the only thing it adds is
one extra `getF` (residual) evaluation per accepted Newton step.

| Full 10-point IV sweep | Time |
|---|---|
| `linesearch=False` (legacy damped iteration) | 96.85 s |
| `linesearch=True` (**plan-6 default**) | 101.73 s |
| **overhead** | **+5.0 %** |
| max relative current deviation (on vs off) | 4.27e-10 |

Meets the plan-6 gate (**≤ 10 %**, expected ~5 %). The currents are unchanged to
~4e-10 — the line search does not move a healthy converged solution; it only
replaces the damped step when a shorter step along the same direction beats the
residual, which converges to the same root. `linesearch=False` reproduces the
pre-plan-6 numerics bit-for-bit (see `tests/test_convergence.py` and the plan-6
execution report). The primary robustness win — adaptive **voltage** subdivision
in `IVcurve` — costs nothing on runs that converge directly (it only engages
after a `ConvergenceError`).

**Accuracy is not traded for the speed — it improves.** The energy integral is
over the *dimensionless* variable E/kT, so the gap `[-Eg/2, +Eg/2]` is ~58 wide
at Eg=1.5 eV (~93 at 2.4 eV) with O(1)-wide features. scipy's adaptive
Gauss–Kronrod under-samples that interval and *mis-reports convergence*: measured
against an independent dense composite-Simpson reference (`tests/test_continuum_quadrature.py`),
`quad` is wrong by up to **3.2×10⁻⁴** on the recombination-derivative integrands
at Eg=2.4, while `gauss` (K=256) reproduces the reference to **~3×10⁻¹⁴**. See
`plans/plan-5-execution-report.md`.
