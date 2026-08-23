.. _units:

Units and normalizations
========================

Every quantity you pass to :class:`~sesame.builder.Builder` is given in **physical
units** and is converted internally to a dimensionless value by dividing it by a
*scale*. The scales are computed once by :class:`~sesame.builder.Scaling` from the
temperature and the chosen length unit. This page lists, for each input context,
the parameter, its symbol, the expected unit, a typical range, and the internal
scale it is divided by.

.. warning:: The two most common mistakes

   1. **Lengths are in centimeters, not micrometers or nanometers** (with the
      default ``input_length='cm'``). A mesh point written as ``3e-4`` is
      :math:`3\times10^{-4}\ \mathrm{cm} = 3\ \mu\mathrm{m}`, and ``5e-7`` is
      5 nm. If your device comes out a thousand or a million times too thick,
      this is why. Pass ``input_length='m'`` to :class:`~sesame.builder.Builder`
      to work in meters instead.

   2. **Defect and trap energies are measured from the intrinsic Fermi level**
      :math:`E_i` (the mid-gap reference), not from a band edge, and are signed:
      positive is above :math:`E_i`, negative below. A level given relative to
      the conduction- or valence-band edge will sit in the wrong place. Sesame
      warns when a single defect level falls outside :math:`\pm E_g/2` of
      :math:`E_i`, because that is almost always a units or sign error.

The scales
----------

Default scales at :math:`T = 300\ \mathrm{K}` with ``input_length='cm'``. All are
attributes of :class:`~sesame.builder.Scaling` (``sys.scaling.<name>``); see
``builder.py`` for the exact definitions. :math:`N` is the density scale,
:math:`\lambda` the length scale, :math:`k_BT/q` the thermal voltage.

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Scale
     - Value (300 K, cm)
     - Definition
   * - density :math:`N`
     - :math:`10^{19}\ \mathrm{cm^{-3}}`
     - fixed reference density
   * - energy :math:`k_BT/q`
     - :math:`0.02585\ \mathrm{V}`
     - thermal voltage
   * - mobility
     - :math:`1\ \mathrm{cm^2/(V\,s)}`
     - fixed reference mobility
   * - length :math:`\lambda`
     - :math:`3.78\times10^{-8}\ \mathrm{cm}`
     - :math:`\sqrt{\epsilon_0 k_BT/(q^2 N)}` (Debye length)
   * - time
     - :math:`5.53\times10^{-14}\ \mathrm{s}`
     - :math:`\epsilon_0/(q\,\mu N)`
   * - velocity
     - :math:`6.84\times10^{5}\ \mathrm{cm/s}`
     - :math:`\lambda/\mathrm{time}`
   * - generation
     - :math:`1.81\times10^{32}\ \mathrm{cm^{-3}s^{-1}}`
     - :math:`N\mu\,(k_BT/q)/\lambda^2`
   * - current
     - :math:`1.10\times10^{6}\ \mathrm{A/cm^2}`
     - :math:`k_BT\mu N/\lambda`

.. note::

   These scales are only a bookkeeping device: you always supply and read back
   physical units. The solver stores dimensionless arrays; multiply a returned
   current by ``sys.scaling.current`` to get :math:`\mathrm{A/cm^2}`, as the
   tutorials do.

Mesh
----

The mesh is passed to :class:`~sesame.builder.Builder` as 1D coordinate arrays.

.. list-table::
   :header-rows: 1
   :widths: 18 12 20 25 25

   * - Parameter
     - Symbol
     - Unit
     - Typical range
     - Divided by
   * - ``xpts``, ``ypts``
     - :math:`x, y`
     - cm
     - :math:`10^{-7}`–:math:`10^{-3}` cm (nm–tens of µm)
     - length :math:`\lambda`

Material dictionary
-------------------

Passed to :meth:`Builder.add_material <sesame.builder.Builder.add_material>`. Each
value may be a scalar or a callable of position. Units below assume
``input_length='cm'``.

.. list-table::
   :header-rows: 1
   :widths: 14 12 22 26 26

   * - Parameter
     - Symbol
     - Unit
     - Typical range
     - Divided by
   * - ``Nc``, ``Nv``
     - :math:`N_C, N_V`
     - cm\ :sup:`-3`
     - :math:`10^{17}`–:math:`10^{19}`
     - density :math:`N`
   * - ``Eg``
     - :math:`E_g`
     - eV
     - 0.5–3
     - energy :math:`k_BT/q`
   * - ``affinity``
     - :math:`\chi`
     - eV
     - 3–5
     - energy :math:`k_BT/q`
   * - ``epsilon``
     - :math:`\epsilon`
     - relative permittivity
     - 5–15
     - *(none; already dimensionless)*
   * - ``mu_e``, ``mu_h``
     - :math:`\mu_{n}, \mu_{p}`
     - cm\ :sup:`2`/(V·s)
     - 1–1000
     - mobility
   * - ``tau_e``, ``tau_h``
     - :math:`\tau_{n}, \tau_{p}`
     - s
     - :math:`10^{-9}`–:math:`10^{-6}`
     - time
   * - ``Et``
     - :math:`E_T`
     - eV **from** :math:`E_i`
     - :math:`-E_g/2`…:math:`+E_g/2`
     - energy :math:`k_BT/q`
   * - ``B``
     - :math:`B`
     - cm\ :sup:`3`/s
     - :math:`10^{-11}`–:math:`10^{-9}`
     - :math:`1/(N\cdot\mathrm{time})`
   * - ``Cn``, ``Cp``
     - :math:`C_n, C_p`
     - cm\ :sup:`6`/s
     - :math:`10^{-31}`–:math:`10^{-28}`
     - :math:`1/(N^2\cdot\mathrm{time})`
   * - ``mass_e``, ``mass_h``
     - :math:`m_{n}, m_{p}`
     - relative to :math:`m_0`
     - 0.05–1
     - *(none; sets thermal velocity)*

.. note::

   Unknown material keys are rejected with a "Did you mean …?" hint, so a typo
   like ``'mue'`` no longer silently leaves the default in place. All of ``Nc``,
   ``Nv``, ``Eg``, ``epsilon``, ``mu_e``, ``mu_h``, ``tau_e`` and ``tau_h`` must
   be strictly positive.

Doping
------

Passed to :meth:`Builder.add_donor <sesame.builder.Builder.add_donor>` and
:meth:`Builder.add_acceptor <sesame.builder.Builder.add_acceptor>`.

.. list-table::
   :header-rows: 1
   :widths: 18 12 20 25 25

   * - Parameter
     - Symbol
     - Unit
     - Typical range
     - Divided by
   * - ``density``
     - :math:`N_D, N_A`
     - cm\ :sup:`-3`
     - :math:`10^{14}`–:math:`10^{19}`
     - density :math:`N`

Defects (grain boundaries, surfaces)
------------------------------------

Passed to :meth:`Builder.add_defects <sesame.builder.Builder.add_defects>`. This
is the core planar-defect feature: the density of states is a **surface** density
(per unit area) that the solver spreads across the transverse cell width.

.. list-table::
   :header-rows: 1
   :widths: 14 12 24 24 26

   * - Parameter
     - Symbol
     - Unit
     - Typical range
     - Divided by
   * - ``N`` (density of states)
     - :math:`\rho_d`
     - cm\ :sup:`-2` (delta) or cm\ :sup:`-2`\ eV\ :sup:`-1` (continuum, per-energy)
     - :math:`10^{11}`–:math:`10^{14}`
     - density × length
   * - ``sigma_e``, ``sigma_h``
     - :math:`\sigma_{n}, \sigma_{p}`
     - cm\ :sup:`2`
     - :math:`10^{-16}`–:math:`10^{-14}`
     - 1/(density × length)
   * - ``E``
     - :math:`E_d`
     - eV **from** :math:`E_i`
     - :math:`-E_g/2`…:math:`+E_g/2`
     - energy :math:`k_BT/q`
   * - ``transition``
     - :math:`(p, q)`
     - charge states in :math:`\{-1,0,1\}`, :math:`p \ge q`
     - e.g. ``(1,0)``, ``(0,-1)``, ``(1,-1)``
     - *(none)*

For a continuum of states, pass a callable ``N(E)`` that takes an energy in eV
and returns a per-energy surface density; set ``E=None`` (the default). The
location is one coordinate (point defect) or two end points ``[(x1, y1),
(x2, y2)]`` (line defect), in cm.

Contacts
--------

Contact type is set with :meth:`Builder.contact_type
<sesame.builder.Builder.contact_type>`; the out-of-equilibrium surface
recombination velocities with :meth:`Builder.contact_S
<sesame.builder.Builder.contact_S>`.

.. list-table::
   :header-rows: 1
   :widths: 22 12 20 22 24

   * - Parameter
     - Symbol
     - Unit
     - Typical range
     - Divided by
   * - ``Scn_*``, ``Scp_*``
     - :math:`S_{c_n}, S_{c_p}`
     - cm/s
     - :math:`10^{2}`–:math:`10^{7}`
     - velocity
   * - ``left_wf``, ``right_wf`` (Schottky)
     - :math:`\Phi_M`
     - eV
     - 3–6
     - energy :math:`k_BT/q`

Valid contact types are ``'Ohmic'``, ``'Schottky'`` and ``'Neutral'``; Schottky
contacts require a work function.

Generation
----------

Passed to :meth:`Builder.generation <sesame.builder.Builder.generation>` as a
scalar array or a callable returning the local generation **rate**.

.. list-table::
   :header-rows: 1
   :widths: 18 12 22 24 24

   * - Parameter
     - Symbol
     - Unit
     - Typical range
     - Divided by
   * - generation rate ``f``
     - :math:`G`
     - cm\ :sup:`-3` s\ :sup:`-1`
     - :math:`10^{19}`–:math:`10^{22}`
     - generation

A common idiom is :math:`G(x) = \Phi\,\alpha\,e^{-\alpha x}` with photon flux
:math:`\Phi` in cm\ :sup:`-2` s\ :sup:`-1` and absorption coefficient
:math:`\alpha` in cm\ :sup:`-1`; the product already has units of
cm\ :sup:`-3` s\ :sup:`-1`.

Temperature
-----------

:class:`~sesame.builder.Builder` (and :class:`~sesame.builder.Scaling`) take
``T`` in kelvin (default 300 K). Temperature sets the thermal voltage
:math:`k_BT/q` and, through it, several of the scales above.

A worked example
----------------

The lines below are lifted from ``examples/tutorial1/1d_homojunction.py`` and
show every unit in one place (all lengths in cm):

.. code-block:: python

   import sesame
   import numpy as np

   L = 3e-4  # 3 micrometers, written in cm
   x = np.concatenate((np.linspace(0, 1.2e-4, 100, endpoint=False),
                       np.linspace(1.2e-4, L, 50)))
   sys = sesame.Builder(x)                       # default input_length='cm', T=300

   sys.add_material({'Nc': 8e17, 'Nv': 1.8e19,  # cm^-3
                     'Eg': 1.5, 'affinity': 3.9, # eV
                     'epsilon': 9.4,             # relative permittivity
                     'mu_e': 100, 'mu_h': 100,   # cm^2/(V s)
                     'tau_e': 10e-9, 'tau_h': 10e-9,  # s
                     'Et': 0})                   # eV from the intrinsic level

   sys.add_donor(1e17, lambda x: x < 50e-7)      # 1e17 cm^-3 in the first 50 nm
   sys.add_acceptor(1e15, lambda x: x >= 50e-7)  # 1e15 cm^-3

   sys.contact_type('Ohmic', 'Ohmic')
   sys.contact_S(1e7, 0, 0, 1e7)                 # cm/s

.. seealso::

   :doc:`../tutorial/index` for full worked examples, and
   :doc:`../tutorial/troubleshooting` when a solve does not converge.
