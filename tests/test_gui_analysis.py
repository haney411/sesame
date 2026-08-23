# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Analysis-tab one-click preset tests (plan 7, Phase C).

Marked ``gui`` and skipped without PyQt5. Covers:
- the J-V figures-of-merit maths (``jv_metrics``) on an analytic diode and on the
  committed tutorial-3 reference sweep (Jsc/Voc/FF match the values verified from
  ``examples/tutorial3``);
- the wiring: selecting "J-V curve" auto-selects loop mode and populates the loop
  values; selecting "Band diagram" auto-selects position mode with a full-width
  mid-height default line; CSV export requires a computed curve.

The full GUI J-V flow on real tutorial-3 ``2dGB_V_*.gzip`` output (Jsc matching
the tutorial's printed value) is verified manually in the execution report; a 2D
grain-boundary sweep is too slow for the fast tier.
"""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytestmark = pytest.mark.gui

pytest.importorskip("PyQt5")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("QtAgg")

from PyQt5.QtWidgets import QApplication, QFileDialog  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
TUT3_INI = os.path.join(_REPO, "examples", "tutorial3",
                        "2d_homojunction_withGB.ini")
JV_REF = os.path.join(_HERE, "data", "tut3_jv_reference.txt")


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _load(win, path):
    orig = QFileDialog.getOpenFileName
    QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (path, "(*.ini)"))
    try:
        win.openConfig()
    finally:
        QFileDialog.getOpenFileName = orig


def test_jv_metrics_ideal_diode(qapp):
    from sesame.ui.common import jv_metrics

    # Illuminated ideal-diode-like sweep: J(V) = Jsc - J0*(exp(V/Vt)-1), chosen so
    # the zero crossing (Voc) and fill factor are well defined and positive.
    Jsc = 25.0            # mA/cm^2
    V = np.linspace(0.0, 0.7, 71)
    J = Jsc - 1e-9 * (np.exp(V / 0.02585) - 1.0)
    m = jv_metrics(V, J, Pin=100.0)
    assert m["Jsc"] == pytest.approx(Jsc, rel=1e-6)
    # J crosses zero where J0*(exp(V/Vt)-1) == Jsc.
    assert 0.55 < m["Voc"] < 0.65
    assert 0.0 < m["FF"] < 1.0
    # efficiency = Pmax / Pin, and Pmax <= Jsc*Voc so efficiency < Jsc*Voc/Pin.
    assert 0.0 < m["efficiency"] < (Jsc * m["Voc"] / 100.0)


def test_jv_metrics_matches_tutorial3_reference(qapp):
    from sesame.ui.common import jv_metrics

    data = np.loadtxt(JV_REF)
    V, J = data[:, 0], data[:, 1]
    m = jv_metrics(V, J, Pin=None)          # 2D: J is per-length, omit efficiency
    assert m["Jsc"] == pytest.approx(0.004434915719, rel=1e-6)
    assert m["Voc"] == pytest.approx(0.7524, abs=2e-3)
    assert m["FF"] == pytest.approx(0.765, abs=5e-3)
    assert m["efficiency"] is None


def test_jv_curve_selection_autoselects_loop_mode(qapp):
    from sesame.ui import mainwindow

    win = mainwindow.Window()
    try:
        _load(win, TUT3_INI)
        an = win.table.analysis
        assert "J-V curve" in [an.quantity2.itemText(i)
                               for i in range(an.quantity2.count())]
        an.quantity2.setCurrentText("J-V curve")
        qapp.processEvents()
        assert an.radioLoop.isChecked()
        assert an.Xdata.text() == win.table.simulation.loopValues.text()
    finally:
        win.close()


def test_band_diagram_selection_autoselects_position(qapp):
    from sesame.ui import mainwindow

    win = mainwindow.Window()
    try:
        _load(win, TUT3_INI)
        an = win.table.analysis
        an.quantity2.setCurrentText("Band diagram")
        qapp.processEvents()
        assert an.radioPos.isChecked()
        # Default 2D line spans the full width at mid-height (two tuples).
        pts = eval(an.Xdata.text())          # noqa: S307 - test-controlled text
        assert len(pts) == 2 and pts[0][0] == 0
        assert pts[0][1] == pts[1][1]        # same y -> horizontal line
    finally:
        win.close()


def test_export_jv_without_curve_is_guarded(qapp, monkeypatch):
    from sesame.ui import mainwindow
    from PyQt5.QtWidgets import QMessageBox

    win = mainwindow.Window()
    try:
        an = win.table.analysis
        assert an._last_jv is None
        # Should show an info dialog and not raise; stub exec_ so it never blocks.
        monkeypatch.setattr(QMessageBox, "exec_", lambda self: None)
        an.exportJV()
    finally:
        win.close()
