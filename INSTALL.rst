Installation instructions
-------------------------

Sesame is a pure-Python package. On a modern Python (3.10-3.14) it installs with
``pip`` and pulls in its dependencies automatically -- no compiler, no
BLAS/LAPACK, and no other system libraries are required.

.. note::

   On PyPI the project is named ``nist-sesame`` (the name ``sesame`` is taken by
   an unrelated package). The *import* name is unchanged -- you still write
   ``import sesame`` in your scripts.

Quick install
.............

Install the core solver, or the full graphical interface, with one command::

    pip install nist-sesame            # solver only
    pip install nist-sesame[gui]       # solver + graphical interface

Requirements
............

 * `Python <https://python.org>`_ 3.10 or newer,
 * `NumPy <https://numpy.org>`_ 1.23 or newer *(installed automatically)*,
 * `SciPy <https://scipy.org>`_ 1.8 or newer *(installed automatically)*.

Optional features are grouped into *extras* that you request in square brackets:

.. list-table:: Installation extras
   :header-rows: 1
   :widths: 12 40 48

   * - Extra
     - Command
     - What it adds
   * - *(none)*
     - ``pip install nist-sesame``
     - The solver and analysis API (NumPy + SciPy only).
   * - ``[plot]``
     - ``pip install nist-sesame[plot]``
     - Matplotlib, for the :mod:`sesame.plotter` routines and
       :class:`~sesame.analyzer.Analyzer` figures.
   * - ``[gui]``
     - ``pip install nist-sesame[gui]``
     - The full graphical interface: Matplotlib, `PyQt5
       <https://riverbankcomputing.com/software/pyqt/intro>`_, ``qtconsole`` and
       ``ipython`` (launched with the ``sesame-gui`` command).
   * - ``[test]``
     - ``pip install nist-sesame[test]``
     - ``pytest`` and ``pytest-timeout``, to run the test suite.
   * - ``[docs]``
     - ``pip install nist-sesame[docs]``
     - Sphinx and ``numpydoc``, to build this documentation.

Extras combine, e.g. ``pip install nist-sesame[gui,test]``.

Supported platforms
...................

Every push is tested in continuous integration on the following matrix, which
defines the officially supported combinations:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Operating system
     - Python
   * - Linux (Ubuntu)
     - 3.10, 3.14
   * - macOS
     - 3.10, 3.14
   * - Windows
     - 3.10, 3.14

Intermediate versions (3.11, 3.12, 3.13) are expected to work and are declared
supported in the package metadata.

Installing from source
......................

Clone the repository and install it in editable ("development") mode::

    git clone https://github.com/usnistgov/sesame
    cd sesame
    pip install -e .[gui]

Drop the ``[gui]`` extra if you only need the solver, or use ``[plot]`` for the
plotting routines without the graphical interface.

Using conda / Anaconda
......................

Sesame is not distributed on conda-forge. If you use conda, create or activate an
environment and install Sesame into it with ``pip``::

    conda create -n sesame python=3.12
    conda activate sesame
    pip install nist-sesame[gui]

.. _mumps_backend:

Faster linear solves (optional MUMPS backend)
.............................................

By default Sesame solves each Newton step with SciPy's built-in sparse solver
(SuperLU), which is always available and needs nothing extra. For large 2D
problems a faster sparse backend can cut the run time substantially. Sesame will
automatically use `MUMPS <https://mumps-solver.org>`_ if the ``python-mumps``
package is importable; the easiest way to get it is conda-forge::

    conda install -c conda-forge python-mumps

Alternatively, install a system MUMPS library and then ``pip install
python-mumps`` (``python-mumps`` on PyPI is a source distribution and needs a
MUMPS library to build). Once installed it is picked up automatically -- see
:class:`sesame.solvers.Solver` for how to select a backend explicitly. No MUMPS
install is required to use Sesame.

Running Sesame
..............

The tutorial example scripts live in the ``examples`` directory of the source
tree. Run any of them directly, for example::

    python examples/tutorial1/1d_homojunction.py

If you installed the ``[gui]`` extra, launch the graphical interface with the
``sesame-gui`` command::

    sesame-gui

Building the documentation
..........................

Install the documentation toolchain and build the HTML from the ``doc``
sub-directory::

    pip install -e .[plot,docs]
    make -C doc html

The output is written under ``doc/build/html``. Math is rendered client-side with
MathJax, so no LaTeX installation is needed for the HTML build.
