Installation instructions
-------------------------

Sesame is a pure-Python package. On a modern Python (3.10-3.14) it installs with
``pip`` and pulls in its dependencies automatically -- no compiler, no
BLAS/LAPACK, and no other system libraries are required.

Requirements
............

 * `Python <https://python.org>`_ 3.10 or newer,
 * `NumPy <https://numpy.org>`_ 1.23 or newer *(installed automatically)*,
 * `SciPy <https://scipy.org>`_ 1.8 or newer *(installed automatically)*.

The plotting routines and the graphical user interface need a few extra
packages, which are pulled in by the ``[plot]`` and ``[gui]`` extras:

 * ``[plot]``: `Matplotlib <https://matplotlib.org>`_ 3.5 or newer,
 * ``[gui]``: Matplotlib, `PyQt5
   <https://riverbankcomputing.com/software/pyqt/intro>`_, ``qtconsole`` and
   ``ipython``.

Installing from PyPI
....................

.. note::

   On PyPI the project is named ``nist-sesame`` (the name ``sesame`` is taken by
   an unrelated package). The *import* name is unchanged -- you still write
   ``import sesame`` in your scripts.

Install the core solver::

    pip install nist-sesame

Install with the plotting routines, or with the full graphical interface::

    pip install nist-sesame[plot]
    pip install nist-sesame[gui]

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

Building the HTML/PDF documentation requires the `Sphinx
<https://www.sphinx-doc.org>`_ documentation generator with the ``numpydoc``
extension. From the ``doc`` sub-directory run ``make html`` (or ``make latexpdf``
for the PDF); the output is written under ``doc/build``.
