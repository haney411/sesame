#!/usr/bin/env python3
# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.

"""Graphical user interface entry point for Sesame.

The ``sesame-gui`` console script and the top-level ``app.py`` wrapper both call
:func:`main`.  Backend selection lives here (the GUI entry point) rather than in
the library, so that ``import sesame`` never hijacks a user's matplotlib backend.
"""

import sys
import ctypes
import traceback

# Select a Qt matplotlib backend before anything pulls in pyplot / a backend
# (importing mainwindow -> plotbox imports a matplotlib backend). 'QtAgg' is the
# mpl >= 3.5 name; 'Qt5Agg' also still works with PyQt5. Guarded so a missing or
# older matplotlib does not stop the GUI from launching.
try:
    import matplotlib
    matplotlib.use('QtAgg')
except Exception:
    pass

from PyQt5.QtWidgets import QApplication, QMessageBox, qApp
from PyQt5 import QtCore

from sesame.ui import mainwindow


_STYLESHEET = """
QGroupBox {
    border: 1px solid gray;
    border-radius: 9px;
    margin-top: 0.5em;
    font-weight: bold;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 3px 0 3px;
}
"""


def _exception_handler(type_, value, traceback_):
    if qApp.thread() is QtCore.QThread.currentThread():
        p = traceback.format_exception(type_, value, traceback_)
        log = ''.join(p)
        msg = QMessageBox()
        msg.setWindowTitle("Sesame error")
        msg.setIcon(QMessageBox.Critical)
        msg.setText("An error occurred. More information in the following log.")
        msg.setDetailedText(log)
        msg.setEscapeButton(QMessageBox.Ok)
        msg.exec_()


def main():
    """Launch the Sesame GUI."""
    sys.excepthook = _exception_handler

    if sys.platform == 'win32':
        appID = 'sesameGUI'
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(appID)

    # Crisp text and icons on HiDPI/Retina displays. Must be set before the
    # QApplication is created. (No-ops / always-on under Qt6, harmless here.)
    for attr in ('AA_EnableHighDpiScaling', 'AA_UseHighDpiPixmaps'):
        if hasattr(QtCore.Qt, attr):
            QApplication.setAttribute(getattr(QtCore.Qt, attr))

    app = QApplication(sys.argv)
    app.setStyleSheet(_STYLESHEET)

    window = mainwindow.Window()

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
