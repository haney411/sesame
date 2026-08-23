Sesame
======

.. image:: https://github.com/usnistgov/sesame/actions/workflows/ci.yml/badge.svg
   :target: https://github.com/usnistgov/sesame/actions/workflows/ci.yml
   :alt: CI status

.. image:: https://readthedocs.org/projects/sesame/badge/?version=latest
   :target: https://sesame.readthedocs.io/en/latest/
   :alt: Documentation status


About
-----

Sesame is a Python3 package for solving the drift diffusion Poisson equations for multi-dimensional systems using finite differences.

The software computes the steady state of a semiconductor between two contacts, and subject to voltage bias and/or illumination. It was developed to study polycrystalline solar cells containing charged interfaces (grain boundaries, sample surface). Sesame handles single charged states and continuum of defect states alike.

Sesame includes modules that can be used in Python code as well as a standalone GUI (launched with the ``sesame-gui`` command).  Example scripts and GUI input files can be found in the ``examples`` directories.  The documentation includes tutorials describing example scripts.  Online documentation can be found `here <https://sesame.readthedocs.io/en/latest/>`_ .

Support for this project comes from the U.S. National Institute of
Standards and Technology and the University of Maryland.


Installation
------------

Sesame is a pure-Python package (Python 3.10 or newer) and installs with ``pip``;
its NumPy and SciPy dependencies are pulled in automatically. On PyPI the project
is named ``nist-sesame`` (the import name is still ``sesame``)::

    pip install nist-sesame          # solver only
    pip install nist-sesame[gui]     # solver + graphical interface

To install from a source checkout in editable mode::

    git clone https://github.com/usnistgov/sesame
    cd sesame
    pip install -e .[gui]

Then run an example script, or launch the GUI::

    python examples/tutorial1/1d_homojunction.py
    sesame-gui

See the `installation guide
<https://sesame.readthedocs.io/en/latest/pre/install.html>`_ for the full extras
table (``[plot]``, ``[gui]``, ``[test]``, ``[docs]``), the supported
Python/OS matrix, and the optional MUMPS backend.


Citing Sesame
-------------

We provide Sesame as free software to the research community. If you have used
Sesame for a publication, we ask that you mention the software explicitly by
name in the main text, and cite the introduction paper:

   B. Gaury, Y. Sun, P. Bermel, P. M. Haney, *Sesame: A 2-dimensional solar cell
   modeling tool*, `Sol. Energ. Mat. Sol. Cells 198, 53-62 (2019)
   <https://doi.org/10.1016/j.solmat.2019.03.037>`_
