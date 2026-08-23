# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""GUI input-validation / safer-parsing tests (plan 7, Phase B).

Marked ``gui`` and skipped without PyQt5. Covers the Phase B acceptance:
- a tutorial-3 ``.ini`` still round-trips (load -> save -> load, dicts equal);
- garbage in a numeric field is flagged at entry (red border);
- a typo'd location expression raises a plain ``ValueError`` (so the Run path
  surfaces it in the log pane instead of a traceback dialog);
- expressions evaluate in a restricted namespace (no builtins);
- the grid meshing summary counts nodes and warns on sharp spacing jumps.
"""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytestmark = pytest.mark.gui

pytest.importorskip("PyQt5")
matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("QtAgg")

from PyQt5.QtWidgets import QApplication, QFileDialog, QLineEdit  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
TUT3_INI = os.path.join(_REPO, "examples", "tutorial3",
                        "2d_homojunction_withGB.ini")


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


def test_ini_roundtrip(qapp, tmp_path):
    from sesame.ui import mainwindow

    win = mainwindow.Window()
    _load(win, TUT3_INI)
    mats1 = [dict(m) for m in win.table.build.materials_list]
    defs1 = [dict(d) for d in win.table.build.defects_list]

    out = str(tmp_path / "roundtrip.ini")
    win.cfgFile = out
    win.saveConfig()

    win2 = mainwindow.Window()
    _load(win2, out)
    mats2 = [dict(m) for m in win2.table.build.materials_list]
    defs2 = [dict(d) for d in win2.table.build.defects_list]

    assert mats1 == mats2
    assert defs1 == defs2
    win.close()
    win2.close()


def test_restricted_eval_blocks_builtins(qapp):
    from sesame.ui import common

    assert common.restricted_eval("x < 1e-4", {"x": 5e-5}) is True
    # exp/np are available; builtins are not.
    assert common.restricted_eval("exp(0)", {}) == 1.0
    with pytest.raises(NameError):
        common.restricted_eval("__import__('os')", {})


def test_bad_location_raises_plain_valueerror(qapp):
    from sesame.ui import common

    f = common.parseLocation("zz < 1e-4", 2)
    with pytest.raises(ValueError) as exc:
        f((1e-5, 1e-5))
    # Plain, actionable message -- not a bare NameError.
    assert "location expression" in str(exc.value).lower()


def test_number_validator_flags_garbage(qapp):
    from sesame.ui import common

    le = QLineEdit()
    common.attach_number_validator(le, allow_empty=True, bottom=0.0)
    le.setText("2e-5")
    assert le.styleSheet() == ""            # valid -> no red border
    le.setText("-5")                        # below bottom=0 -> flagged
    assert "red" in le.styleSheet()


def test_expression_syntax_check(qapp):
    from sesame.ui import common

    assert common.is_valid_expression("2.3e21*exp(-2.3e4*x)")
    assert common.is_valid_expression("")   # empty == no restriction
    assert not common.is_valid_expression("x <")


def test_grid_axis_stats_and_warning(qapp):
    from sesame.ui.system_tab import grid_axis_stats

    xgrid = ("(0,.2e-4, 30),(0.2e-4, 1.4e-4, 50),(1.4e-4, 2.7e-4, 50),"
             "(2.7e-4, 2.98e-4, 30),(2.98e-4, 3e-4, 10)")
    s = grid_axis_stats(xgrid)
    assert s["nodes"] == 170
    assert s["min_spacing"] > 0
    assert s["max_ratio"] <= 5              # tutorial mesh is well-graded

    # A sharp cell-size jump between adjacent segments is flagged (>5x).
    s2 = grid_axis_stats("(0, 1e-4, 100),(1e-4, 2e-4, 5)")
    assert s2["max_ratio"] > 5

    assert grid_axis_stats("") is None      # empty -> nothing to summarize
