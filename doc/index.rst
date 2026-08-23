.. Sesame documentation master file, created by
   sphinx-quickstart on Fri Nov 18 22:33:44 2016.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

==================================
Sesame |version| documentation
==================================


.. topic:: About Sesame

   Sesame is a Python3 package for solving the drift diffusion Poisson equations
   for multi-dimensional systems using finite differences.

   Support for this project comes from the U.S. National Institute of
   Standards and Technology and the University of Maryland.

.. admonition:: Scope and limitations
   :class: note

   Sesame is designed for one clear job -- steady-state drift-diffusion-Poisson
   modeling of planar defects in 1D and 2D. It solves:

   * **Steady state only.** No transient/time-domain simulation; for
     small-signal or transient response use a time-domain device solver.
   * **Boltzmann statistics only.** Carrier densities use Boltzmann (non-
     degenerate) statistics, so results are not quantitatively reliable for
     degenerately doped or strongly confined regions where Fermi-Dirac
     statistics matter.
   * **1D and 2D.** No 3D geometries.
   * **Isothermal.** A single, spatially uniform temperature; no self-heating or
     coupled thermal transport.
   * **No tunneling models.** No band-to-band or trap-assisted tunneling; ideal
     Schottky contacts only (no thermionic-field emission).

   Its distinctive strength is charged **planar defects** (grain boundaries,
   surfaces) represented as line/point defects carrying a delta-function charge
   and recombination term -- see :doc:`physics/intro`.

.. sidebar:: Summary

   :Version: |version|
   :Date: |today|
   :Authors: Benoit H. Gaury, Paul M. Haney




.. toctree::
   :maxdepth: 2
   :numbered: 3

   pre/index
   physics/index
   tutorial/index
   gui/index
   reference/index


* :ref:`genindex`


.. topic:: Disclaimer

   The full description of the procedures used in this documentation requires the identification of certain commercial products.  The inclusion of such information should in no way be construed as indicating that such products are endorsed by NIST or are recommended by NIST or that they are necessarily the best software for the purposes described.