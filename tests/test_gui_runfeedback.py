# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Run-feedback tests for the GUI worker (plan 7, Phase D).

Marked ``gui`` and skipped without PyQt5. The SimulationWorker is driven
directly (no QThread) on a small 1D cell so the signals fire synchronously:

- a healthy voltage sweep emits per-bias ``progress`` and ``status`` and writes
  one file per bias;
- a forced non-convergence emits ``failed(summary, details)`` carrying plan-6's
  diagnostics (worst equation + physical location);
- the tab's ``updateProgress`` / ``showFailure`` slots run without blocking.
"""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytestmark = pytest.mark.gui

pytest.importorskip("PyQt5")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from PyQt5.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _system():
    import sesame
    x = np.linspace(0, 3e-4, 80)
    system = sesame.Builder(x)
    system.add_material({'Nc': 8e17, 'Nv': 1.8e19, 'Eg': 1.5, 'epsilon': 9.4,
                         'Et': 0, 'mu_e': 320, 'mu_h': 40,
                         'tau_e': 1e-8, 'tau_h': 1e-8})
    system.add_donor(1e17, lambda pos: pos[0] < 1e-4)
    system.add_acceptor(1e15, lambda pos: pos[0] >= 1e-4)
    system.generation(lambda x: 1e21 * np.exp(-2.3e4 * x))
    return system


def _run(qapp, loop_values, maxiter, tmp):
    from sesame.ui.sim import SimulationWorker
    settings = [loop_values, os.path.join(str(tmp), "v"), ".gzip", True,
                ['Ohmic', 'Ohmic'], ['', ''], [1e7, 0, 0, 1e7], 1e-6, maxiter,
                False, False, 0, 1e-6, 1]
    w = SimulationWorker("voltage", _system(), settings, False, "", "")
    rec = {"prog": [], "stat": [], "failed": [], "done": []}
    w.progress.connect(lambda d, t: rec["prog"].append((d, t)))
    w.status.connect(lambda s: rec["stat"].append(s))
    w.failed.connect(lambda s, d: rec["failed"].append((s, d)))
    w.simuDone.connect(lambda: rec["done"].append(1))
    w.run()
    return rec


def test_worker_emits_progress_and_status(qapp, tmp_path):
    rec = _run(qapp, [0.0, 0.2, 0.4], 100, tmp_path)
    assert rec["done"]
    # progress reaches (3, 3); totals are always 3.
    assert rec["prog"][0] == (0, 3)
    assert rec["prog"][-1] == (3, 3)
    assert all(t == 3 for _, t in rec["prog"])
    # one status line per bias, naming the applied voltage.
    assert any("V = 0 V" in s for s in rec["stat"])
    assert any("V = 0.2 V" in s for s in rec["stat"])
    # one output file per requested bias.
    files = [f for f in os.listdir(tmp_path) if f.endswith(".gzip")]
    assert len(files) == 3


def test_worker_reports_convergence_failure(qapp, tmp_path):
    # A tiny iteration budget forces non-convergence on the illuminated solve.
    rec = _run(qapp, [0.0, 5.0], 2, tmp_path)
    assert rec["failed"], "expected a failure report"
    summary, details = rec["failed"][0]
    assert "did not converge" in summary.lower()
    assert "Largest residual" in summary          # plan-6 worst-equation/location
    # Full details carry the plan-6 diagnostic paragraph.
    assert "residual" in details.lower() or "Newton" in details


def test_tab_feedback_slots(qapp, monkeypatch):
    from sesame.ui import mainwindow
    from PyQt5.QtWidgets import QMessageBox

    win = mainwindow.Window()
    try:
        sim = win.table.simulation
        sim.updateProgress(2, 5)
        assert sim.progressBar.maximum() == 5
        assert sim.progressBar.value() == 2
        # showFailure must not block: stub the modal exec.
        monkeypatch.setattr(QMessageBox, "exec_", lambda self: None)
        sim.showFailure("did not converge", "full diagnostic details")
    finally:
        win.close()
