# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Offscreen smoke test for the PyQt5 GUI (plan 7, Phase A).

Marked ``gui`` and skipped when PyQt5 (or a usable Qt platform) is unavailable,
so the headless, GUI-free fast tier keeps running everywhere; where PyQt5 is
installed (the CI ``gui,test`` leg, run under ``QT_QPA_PLATFORM=offscreen``) it
asserts that:

- the main window constructs without raising;
- a real, non-trivial 2D grain-boundary ``.ini`` loads through the same path
  ``openConfig`` uses;
- the System-tab "View system" plot actually draws;
- all three tabs switch at 1280x800 and 1920x1080 with no exceptions.

Screenshots of each tab/size are written to ``$SESAME_GUI_SHOTS`` (falling back
to the pytest tmp dir) for upload as CI artifacts and human review; automated
pixel-diffing is intentionally not attempted.
"""
import os

import pytest

# A Qt platform must be chosen before QtGui is imported; default to offscreen so
# the test never needs a display server.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytestmark = pytest.mark.gui

# Skip cleanly on environments without the GUI stack.
pytest.importorskip("PyQt5")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("QtAgg")

from PyQt5.QtWidgets import QApplication, QFileDialog  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
TUT3_INI = os.path.join(_REPO, "examples", "tutorial3",
                        "2d_homojunction_withGB.ini")


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def load_ini(win, path):
    """Drive Window.openConfig() without a file dialog."""
    orig = QFileDialog.getOpenFileName
    QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (path, "(*.ini)"))
    try:
        win.openConfig()
    finally:
        QFileDialog.getOpenFileName = orig


def test_gui_smoke(qapp, tmp_path):
    from sesame.ui import mainwindow

    assert os.path.exists(TUT3_INI), TUT3_INI
    win = mainwindow.Window()
    try:
        load_ini(win, TUT3_INI)

        build = win.table.build
        # The tutorial-3 config has two materials and one grain boundary.
        assert len(build.materials_list) == 2
        assert len(build.defects_list) == 1
        # The System-tab plot drew something (plotSystem swallows exceptions, so
        # an empty axes here would flag a silent rendering regression).
        assert build.Fig.ax.has_data()

        shots = os.environ.get("SESAME_GUI_SHOTS", str(tmp_path))
        os.makedirs(shots, exist_ok=True)
        tabs = win.table.tabs
        names = ["system", "simulation", "analysis"]
        for w, h in [(1280, 800), (1920, 1080)]:
            win.showNormal()          # drop the maximized state so resize() sticks
            win.resize(w, h)
            qapp.processEvents()
            for i, nm in enumerate(names):
                tabs.setCurrentIndex(i)
                qapp.processEvents()
                assert tabs.currentIndex() == i
                path = os.path.join(shots, "{0}_{1}x{2}.png".format(nm, w, h))
                assert win.grab().save(path), path
    finally:
        win.close()
