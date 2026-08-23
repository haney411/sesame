Analysis Tab
----------------

After successful completion of the simulation, the ``Analysis tab`` provides tools to plot and analyze the solution.  



.. image:: analysis.*
   :align: center

**Import data**
The upper-left frame lets the user specify the output files to analyze.  This list of files will be automatically populated by the output files of a successful simulation specified in the ``Simulation tab``.   

**Surface plot**
For plots of quantities in 2-dimensions, select an outputfile, and in the ``surface plot``, select a quantity to plot.  Clicking ``Plot`` will give the spatially resolved color contour plot of the given quantity.  

**Linear plot**
For 1-d plots, two options are available for the X data: "Loop values" and "Position".  For "Loop values", a single scalar quantity (e.g. current density, total recombination) is plotted against the values of the looped parameter.  For "Position", a quantity is plotted versus position: for a 2-d simulation the position is given by the two endpoints of a line (the endpoint coordinates are in units of [cm]), specified by the user in the "X data" field; for a 1-d simulation the "X data" field is automatically set to the entire 1-d grid.

**One-click presets**
Two Y-data choices are one-click presets that configure the X data for you:

* **J-V curve** -- selecting it automatically switches to "Loop values", loads
  all output files, computes the current for each applied bias, and plots the
  J-V curve.  The figures of merit (short-circuit current :math:`J_{sc}`,
  open-circuit voltage :math:`V_{oc}`, fill factor, and -- for a 1-d one-sun
  cell -- efficiency) are reported next to the plot.  Use the **Export J-V CSV**
  button below the plot to write the curve to a ``.csv`` file.
* **Band diagram** -- selecting it switches to "Position", defaults to a
  full-width line at mid-height, and plots the conduction/valence band edges and
  the electron/hole quasi-Fermi levels.

