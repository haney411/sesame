#!/usr/bin/env python3

# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.

# All build/packaging configuration now lives in pyproject.toml (PEP 621).
# This shim remains only so that legacy `python setup.py` invocations still hand
# off to setuptools, which reads the metadata from pyproject.toml.
from setuptools import setup

setup()
