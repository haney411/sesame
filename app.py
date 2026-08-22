#!/usr/bin/env python3
# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.

"""Thin wrapper around the GUI entry point.

Kept so that ``python app.py`` and the PyInstaller build (``app.spec``) keep
working; the real entry point lives in :func:`sesame.ui.app.main`.
"""

from sesame.ui.app import main

if __name__ == '__main__':
    main()
