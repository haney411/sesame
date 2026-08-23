.. _data_formats:

Data formats
============

Sesame writes simulation results in two on-disk formats: a compressed Python
pickle (the default) and a MATLAB ``.mat`` file. This page documents what each
one contains, how to read it back, and which one to use for long-term archival.

How results get written
-----------------------

* :func:`~sesame.solvers.IVcurve` writes **one file per requested voltage**,
  named ``<file_name>_<index>``. By default it writes the gzip-pickle format with
  a ``.gzip`` extension (``<file_name>_<index>.gzip``); with ``fmt='mat'`` it
  writes MATLAB files instead. Voltages that fail to converge are recorded as
  ``NaN`` in the returned current array and produce no file.
* :func:`~sesame.utils.save_sim` writes a single file to **exactly** the name you
  pass (no extension is added for you), in the gzip-pickle format by default or
  MATLAB with ``fmt='mat'``.

.. note::

   The ``fmt='npz'`` default of :func:`~sesame.solvers.IVcurve` is a historical
   misnomer: the files it writes are gzip-pickled, not NumPy ``.npz`` archives.
   Read them back with :func:`~sesame.utils.load_sim` (see below), not
   ``numpy.load``.

The gzip-pickle format (default)
--------------------------------

The default file is a gzip-compressed pickle of the tuple ``(Builder, result)``:
the entire :class:`~sesame.builder.Builder` system object plus the solution
dictionary (keys ``'v'``, ``'efn'``, ``'efp'``). Read it back with
:func:`~sesame.utils.load_sim`::

    sys, result = sesame.load_sim('1dhomo_V_0.gzip')
    v, efn, efp = result['v'], result['efn'], result['efp']

.. warning:: Not stable across versions

   Because this format pickles the ``Builder`` **class instance**, it can only be
   loaded by a compatible combination of Sesame, NumPy and Python. A file written
   today may fail to load after upgrading any of them (or on another machine with
   a different stack). Use the gzip format for short-term reuse within one
   environment; **for archival, prefer MATLAB** ``.mat`` **or save the raw arrays
   yourself** (below), which do not depend on the Sesame class definitions.

The MATLAB format (``fmt='mat'``)
---------------------------------

With ``fmt='mat'`` the file is a MATLAB v5 file (readable by MATLAB and by
:func:`scipy.io.loadmat`) containing two structures:

* ``sys`` -- the mesh, material and doping arrays, each reshaped to ``(ny, nx)``
  (for example ``Eg``, ``Nc``, ``Nv``, ``epsilon``, ``mu_e``, ``mu_h``, ``rho``,
  ``xpts``, ``ypts``, the generation ``g``, ...);
* ``results`` -- the solution arrays ``v``, ``efn`` and ``efp``, reshaped to
  ``(ny, nx)``.

.. code-block:: python

   from scipy.io import loadmat
   data = loadmat('mysim')            # the exact name passed to save_sim/IVcurve
   v = data['results']['v'][0, 0]     # (ny, nx) array
   Eg = data['sys']['Eg'][0, 0]

This format stores plain arrays, so it is self-describing and portable; it does
not carry the callable material definitions or the full ``Builder`` state.

Saving raw arrays yourself
--------------------------

For a version-independent archive of just the solution, save the arrays directly
with NumPy, as the tutorials do for the I-V data::

    import numpy as np
    np.savez('solution.npz', v=result['v'], efn=result['efn'],
             efp=result['efp'], x=sys.xpts, y=sys.ypts)
    # later, in any environment:
    d = np.load('solution.npz')
    v = d['v']

Because ``.npz`` holds only NumPy arrays, it loads without the Sesame class
definitions and is a good choice for long-term storage or sharing.

.. seealso::

   :doc:`../tutorial/analysis` for a worked example of saving, loading and
   analyzing a simulation, and :func:`~sesame.utils.save_sim` /
   :func:`~sesame.utils.load_sim` in the API reference.
