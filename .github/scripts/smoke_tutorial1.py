"""CI smoke test: run tutorial 1 end-to-end and validate its IV output.

Runs ``examples/tutorial1/1d_homojunction.py`` (the workflow sets
``MPLBACKEND=Agg`` so ``plt.show()`` is a harmless no-op) and asserts it produces
``IV_values.npy`` with 10 finite currents whose first value is within 20% of the
0.0155 dimensionless short-circuit-current baseline (see the measured baseline in
plans/00-shared-context.md).
"""
import os
import runpy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, os.pardir, os.pardir))
TUTORIAL = os.path.join(REPO, "examples", "tutorial1", "1d_homojunction.py")

# Run in a scratch dir so the generated data files don't clutter the checkout.
work = os.path.join(REPO, "_smoke_tutorial1")
os.makedirs(work, exist_ok=True)
os.chdir(work)

runpy.run_path(TUTORIAL, run_name="__main__")

data = np.load("IV_values.npy", allow_pickle=True).item()
j = np.asarray(data["j"], dtype=float)

assert j.size == 10, f"expected 10 current points, got {j.size}"
assert np.all(np.isfinite(j)), f"non-finite currents: {j}"

baseline = 0.0155
rel = abs(j[0] - baseline) / baseline
assert rel < 0.20, f"j[0]={j[0]!r} not within 20% of {baseline} (rel={rel:.3f})"

print(f"OK: 10 finite currents; j[0]={j[0]:.6f} (within {rel * 100:.1f}% of {baseline})")
