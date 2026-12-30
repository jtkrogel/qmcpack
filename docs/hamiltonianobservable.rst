.. _hamiltobs:

Hamiltonian and Observables
===========================

QMCPACK is capable of the simultaneous measurement of the Hamiltonian and many other quantum operators.  The Hamiltonian attains a special status among the available operators (also referred to as observables) because it ultimately generates all available information regarding the quantum system.  This is evident from an algorithmic standpoint as well since the Hamiltonian (embodied in the projector) generates the imaginary time dynamics of the walkers in DMC and reptation Monte Carlo (RMC).

This section covers how the Hamiltonian can be specified, component by component, by the user in the XML format native to QMCPACK. It also covers the input structure of statistical estimators corresponding to quantum observables such as the density, static structure factor, and forces.

The Hamiltonian
---------------

The many-body Hamiltonian in Hartree units is given by

.. math::
  :label: eq28

  \hat{H} = -\sum_i\frac{1}{2m_i}\nabla_i^2 + \sum_iv^{ext}(r_i) + \sum_{i<j}v^{qq}(r_i,r_j)   + \sum_{i\ell}v^{qc}(r_i,r_\ell)   + \sum_{\ell<m}v^{cc}(r_\ell,r_m)\:.

Here, the sums indexed by :math:`i/j` are over quantum particles, while
:math:`\ell/m` are reserved for classical particles. Often the quantum
particles are electrons, and the classical particles are ions, though is
not limited in this way. The mass of each quantum particle is denoted
:math:`m_i`, :math:`v^{qq}/v^{qc}/v^{cc}` are pair potentials between
quantum-quantum/quantum-classical/classical-classical particles, and
:math:`v^{ext}` denotes a purely external potential.

QMCPACK is designed modularly so that any potential can be supported with
minimal additions to the code base. Potentials currently supported
include Coulomb interactions in open and periodic boundary conditions,
the MPC potential, nonlocal pseudopotentials, helium pair potentials,
and various model potentials such as hard sphere, Gaussian, and modified
Poschl-Teller.

Reference information and examples for the ``<hamiltonian/>`` XML
element are provided subsequently. Detailed descriptions of the input
for individual potentials is given in the sections that follow.

``hamiltonian`` element:

  +------------------+----------------------------------------------------+
  | parent elements: | ``simulation, qmcsystem``                          |
  +------------------+----------------------------------------------------+
  | child elements:  | ``pairpot extpot estimator constant`` (deprecated) |
  +------------------+----------------------------------------------------+

attributes:

  +----------------------------+--------------+-----------------------+-------------+------------------------------------------+
  | **Name**                   | **Datatype** | **Values**            | **Default** | **Description**                          |
  +============================+==============+=======================+=============+==========================================+
  | ``name/id``:math:`^o`      | text         | *anything*            | h0          | Unique id for this Hamiltonian instance  |
  +----------------------------+--------------+-----------------------+-------------+------------------------------------------+
  | ``target``:math:`^o`       | text         | ``particleset.name``  | e           | Identify quantum ``particleset``         |
  +----------------------------+--------------+-----------------------+-------------+------------------------------------------+
  | ``wavefunction``:math:`^o` | text         | ``wavefunction.name`` | ""          | Identify ``wavefunction``                |
  +----------------------------+--------------+-----------------------+-------------+------------------------------------------+
  | ``default``:math:`^o`      | boolean      | yes/no                | yes         | Include kinetic energy term implicitly   |
  +----------------------------+--------------+-----------------------+-------------+------------------------------------------+

Additional information:

-  **target** Must be set to the name of the quantum ``particleset``.
   The default value is typically sufficient. In normal usage, no other
   attributes are provided.

-  **wavefunction** is only required when there are more than one ``wavefunction`` xml node and at least
   one hamiltonian component or observable requires the detailed knowledge of the wavefunction that it operates on.
   If the specified value is not an empty string, it must match the ``name`` attribute of a ``wavefunction`` xml node.

.. code-block:: xml
  :caption: All electron Hamiltonian XML element.
  :name: Listing 14

  <hamiltonian target="e">
    <pairpot name="ElecElec" type="coulomb" source="e" target="e"/>
    <pairpot name="ElecIon"  type="coulomb" source="i" target="e"/>
    <pairpot name="IonIon"   type="coulomb" source="i" target="i"/>
  </hamiltonian>


.. code-block:: xml
  :caption: Pseudopotential Hamiltonian XML element.
  :name: Listing 15

  <hamiltonian target="e" wavefunction="psi0">
    <pairpot name="ElecElec"  type="coulomb" source="e" target="e"/>
    <pairpot name="PseudoPot" type="pseudo"  source="i" format="xml">
      <pseudo elementType="Li" href="Li.xml"/>
      <pseudo elementType="H" href="H.xml"/>
    </pairpot>
    <pairpot name="IonIon"    type="coulomb" source="i" target="i"/>
  </hamiltonian>

Pair potentials
---------------

Many pair potentials are supported.  Though only the most commonly used pair potentials are covered in detail in this section, all currently available potentials are listed subsequently.  If a potential you desire is not listed, or is not present at all, feel free to contact the developers.

``pairpot`` factory element:

  +------------------+--------------------+
  | parent elements: | ``hamiltonian``    |
  +------------------+--------------------+
  | child elements:  | ``type`` attribute |
  +------------------+--------------------+

  +------------------+---------+-----------------------------------------------+
  | **type options** | coulomb | Coulomb/Ewald potential                       |
  +------------------+---------+-----------------------------------------------+
  |                  | pseudo  | Semilocal pseudopotential                     |
  +------------------+---------+-----------------------------------------------+
  |                  | mpc     | Model periodic Coulomb interaction/correction |
  +------------------+---------+-----------------------------------------------+
  |                  | skpot   | *Unknown*                                     |
  +------------------+---------+-----------------------------------------------+

shared attributes:

  +-----------------------+--------------+----------------------+------------------------+---------------------------------+
  | **Name**              | **Datatype** | **Values**           | **Default**            | **Description**                 |
  +=======================+==============+======================+========================+=================================+
  | ``type``:math:`^r`    | text         | *See above*          | 0                      | Select pairpot type             |
  +-----------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``name``:math:`^r`    | text         | *Anything*           | any                    | Unique name for this pairpot    |
  +-----------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``source``:math:`^r`  | text         | ``particleset.name`` | ``hamiltonian.target`` | Identify interacting particles  |
  +-----------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``target``:math:`^r`  | text         | ``particleset.name`` | ``hamiltonian.target`` | Identify interacting particles  |
  +-----------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``units``:math:`^o`   | text         |                      | hartree                | *No current function*           |
  +-----------------------+--------------+----------------------+------------------------+---------------------------------+

Additional information:

-  **type:** Used to select the desired pair potential. Must be selected
   from the list of type options.

-  **name:** A unique name used to identify this pair potential. Block
   averaged output data will appear under this name in ``scalar.dat``
   and/or ``stat.h5`` files.

-  **source/target:** These specify the particles involved in a pair
   interaction. If an interaction is between classical (e.g., ions) and
   quantum (e.g., electrons), ``source``/``target`` should be the name
   of the classical/quantum ``particleset``.

-  Only ``Coulomb, pseudo``, and ``mpc`` are described in detail in the
   following subsections. The older or less-used types (``skpot``)
   are not covered.

-  Available only if ``OHMMS_DIM==3``: ``mpc, vhxc, pseudo``.

Coulomb potentials
~~~~~~~~~~~~~~~~~~

The bare Coulomb potential is used in open boundary conditions:

.. math::
  :label: eq29

  V_c^{open} = \sum_{i<j}\frac{q_iq_j}{\left|{r_i-r_j}\right|}\:.

When periodic boundary conditions are selected, Ewald summation is used automatically:

.. math::
  :label: eq30

  V_c^{pbc} = \sum_{i<j}\frac{q_iq_j}{\left|{r_i-r_j}\right|} + \frac{1}{2}\sum_{L\ne0}\sum_{i,j}\frac{q_iq_j}{\left|{r_i-r_j+L}\right|}\:.

The sum indexed by :math:`L` is over all nonzero simulation cell lattice vectors.  In practice, the Ewald sum is broken into short- and long-range parts in a manner optimized for efficiency (see :cite:`Natoli1995`) for details.

For information on how to set the boundary conditions, consult :ref:`simulationcell`.

``pairpot type=coulomb`` element:

  +------------------+-----------------+
  | parent elements: | ``hamiltonian`` |
  +------------------+-----------------+
  | child elements:  | *None*          |
  +------------------+-----------------+

attributes:

  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | **Name**                | **Datatype** | **Values**           | **Default**            | **Description**                 |
  +=========================+==============+======================+========================+=================================+
  | ``type``:math:`^r`      | text         | **coulomb**          |                        | Must be coulomb                 |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``name/id``:math:`^r`   | text         | *anything*           | ElecElec               | Unique name for interaction     |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``source``:math:`^r`    | text         | ``particleset.name`` | ``hamiltonian.target`` | Identify interacting particles  |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``target``:math:`^r`    | text         | ``particleset.name`` | ``hamiltonian.target`` | Identify interacting particles  |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``pbc``:math:`^o`       | boolean      | yes/no               | yes                    | Use Ewald summation             |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``physical``:math:`^o`  | boolean      | yes/no               | yes                    | Hamiltonian(yes)/Observable(no) |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``gpu``                 | boolean      | yes/no               | depend                 | Offload computation to GPU      |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``offload_dist_rows``   | integer      | > 0                  | 64                     | AA offload distance row chunk   |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``forces``              | boolean      | yes/no               | no                     | *Deprecated*                    |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+

Additional information:

-  **type/source/target:** See description for the previous generic
   ``pairpot`` factory element.

-  **name:** Traditional user-specified names for electron-electron,
   electron-ion, and ion-ion terms are ``ElecElec``, ``ElecIon``, and
   ``IonIon``, respectively. Although any choice can be used, the data
   analysis tools expect to find columns in ``*.scalar.dat`` with these
   names.

-  **pbc**: Ewald summation will not be performed if
   ``simulationcell.bconds== n n n``, regardless of the value of
   ``pbc``. Similarly, the ``pbc`` attribute can only be used to turn
   off Ewald summation if ``simulationcell.bconds!= n n n``. The default
   value is recommended.

-  **physical**: If ``physical==yes``, this pair potential is included
   in the Hamiltonian and will factor into the ``LocalEnergy`` reported
   by QMCPACK and also in the DMC branching weight. If ``physical==no``,
   then the pair potential is treated as a passive observable but not as
   part of the Hamiltonian itself. As such it does not contribute to the
   outputted ``LocalEnergy``. Regardless of the value of ``physical``
   output data will appear in ``scalar.dat`` in a column headed by
   ``name``.

-  **gpu**: When not specified, use the ``gpu`` attribute of ``particleset``.

-  **offload_dist_rows**: Number of particle rows of the AA distance
   table evaluated per chunk during OpenMP offload short-range Ewald
   summation (used only for periodic AA interactions with ``gpu=yes``).
   Larger values reduce kernel launch overhead at the cost of more
   temporary device memory.

.. code-block:: xml
  :caption: QMCPXML element for Coulomb interaction between electrons.
  :name: Listing 16

  <pairpot name="ElecElec" type="coulomb" source="e" target="e"/>

.. code-block:: xml
  :caption: QMCPXML element for Coulomb interaction between electrons and ions (all-electron only).
  :name: Listing 17

  <pairpot name="ElecIon"  type="coulomb" source="i" target="e"/>

.. code-block:: xml
  :caption: QMCPXML element for Coulomb interaction between ions.
  :name: Listing 18

  <pairpot name="IonIon"   type="coulomb" source="i" target="i"/>

.. _nlpp:

Pseudopotentials
~~~~~~~~~~~~~~~~

QMCPACK supports pseudopotentials in semilocal form, which is local in the
radial coordinate and nonlocal in angular coordinates. When all angular
momentum channels above a certain threshold (:math:`\ell_{max}`) are
well approximated by the same potential
(:math:`V_{\bar{\ell}}\equiv V_{loc}`), the pseudopotential separates
into a fully local channel and an angularly nonlocal component:

.. math::
  :label: eq31

  V^{PP} = \sum_{ij}\Big(V_{\bar{\ell}}(\left|{r_i-\tilde{r}_j}\right|) + \sum_{\ell\ne\bar{\ell}}^{\ell_{max}}\sum_{m=-\ell}^\ell |{Y_{\ell m}}\rangle{\big[V_\ell(\left|{r_i-\tilde{r}_j}\right|) - V_{\bar{\ell}}(\left|{r_i-\tilde{r}_j}\right|) \big]}\langle{Y_{\ell m}}| \Big)\:.

Here the electron/ion index is :math:`i/j`, and only one type of ion is
shown for simplicity.

Evaluation of the localized pseudopotential energy
:math:`\Psi_T^{-1}V^{PP}\Psi_T` requires additional angular integrals.
These integrals are evaluated on a randomly shifted angular grid. The
size of this grid is determined by :math:`\ell_{max}`. See
:cite:`Mitas1991` for further detail.

uses the FSAtom pseudopotential file format associated with the “Free
Software Project for Atomic-scale Simulations” initiated in 2002. See
http://www.tddft.org/fsatom/manifest.php for more information. The
FSAtom format uses XML for structured data. Files in this format do not
use a specific identifying file extension; instead they are simply
suffixed with “``.xml``.” The tabular data format of CASINO is also
supported.

In addition to the semilocal pseudopotential above, spin-orbit
interactions can also be included through the use of spin-orbit
pseudopotentials. The spin-orbit contribution can be written as

.. math::
  :label: eqn32

  V^{\rm SO} = \sum_{ij} \left(\sum_{\ell = 1}^{\ell_{max}-1} \frac{2}{2\ell+1} V^{\rm SO}_\ell \left( \left|r_i - \tilde{r}_j \right| \right) \sum_{m,m'=-\ell}^{\ell} | Y_{\ell m} \rangle  \langle Y_{\ell m} | \vec{\ell} \cdot \vec{s} | Y_{\ell m'}\rangle\langle Y_{\ell m'}|\right)\:.

Here, :math:`\vec{s}` is the spin operator. For each atom with a spin-orbit contribution,
the radial functions :math:`V_{\ell}^{\rm SO}` can be included in the pseudopotential
“``.xml``” file.

``pairpot type=pseudo`` element:

  +------------------+-----------------+
  | parent elements: | ``hamiltonian`` |
  +------------------+-----------------+
  | child elements:  | ``pseudo``      |
  +------------------+-----------------+

attributes:

  +------------------------------+--------------+-----------------------+------------------------+--------------------------------------------------+
  | **Name**                     | **Datatype** | **Values**            | **Default**            | **Description**                                  |
  +==============================+==============+=======================+========================+==================================================+
  | ``type``:math:`^r`           | text         | **pseudo**            |                        | Must be pseudo                                   |
  +------------------------------+--------------+-----------------------+------------------------+--------------------------------------------------+
  | ``name/id``:math:`^r`        | text         | *anything*            | PseudoPot              | *No current function*                            |
  +------------------------------+--------------+-----------------------+------------------------+--------------------------------------------------+
  | ``source``:math:`^r`         | text         | ``particleset.name``  | i                      | Ion ``particleset`` name                         |
  +------------------------------+--------------+-----------------------+------------------------+--------------------------------------------------+
  | ``target``:math:`^r`         | text         | ``particleset.name``  | ``hamiltonian.target`` | Electron ``particleset`` name                    |
  +------------------------------+--------------+-----------------------+------------------------+--------------------------------------------------+
  | ``pbc``:math:`^o`            | boolean      | yes/no                | yes*                   | Use Ewald summation                              |
  +------------------------------+--------------+-----------------------+------------------------+--------------------------------------------------+
  | ``forces``                   | boolean      | yes/no                | no                     | *Deprecated*                                     |
  +------------------------------+--------------+-----------------------+------------------------+--------------------------------------------------+
  | ``format``:math:`^r`         | text         | xml/table             | table                  | Select file format                               |
  +------------------------------+--------------+-----------------------+------------------------+--------------------------------------------------+
  | ``algorithm``:math:`^o`      | text         | batched/non-batched   | batched                | Choose NLPP algorithm                            |
  +------------------------------+--------------+-----------------------+------------------------+--------------------------------------------------+
  | ``DLA``:math:`^o`            | text         | yes/no                | no                     | Use determinant localization approximation       |
  +------------------------------+--------------+-----------------------+------------------------+--------------------------------------------------+
  | ``physicalSO``:math:`^o`     | boolean      | yes/no                | yes                    | Include the SO contribution in the local energy  |
  +------------------------------+--------------+-----------------------+------------------------+--------------------------------------------------+
  | ``spin_integrator``:math:`^o`| text         | exact / simpson       | exact                  | Choose which spin integration technique to use   |
  +------------------------------+--------------+-----------------------+------------------------+--------------------------------------------------+

Additional information:

-  **type/source/target** See description for the generic ``pairpot``
   factory element.

-  **name:** Ignored. Instead, default names will be present in
   ``*scalar.dat`` output files when pseudopotentials are used. The
   field ``LocalECP`` refers to the local part of the pseudopotential.
   If nonlocal channels are present, a ``NonLocalECP`` field will be
   added that contains the nonlocal energy summed over all angular
   momentum channels.

-  **pbc:** Ewald summation will not be performed if
   ``simulationcell.bconds== n n n``, regardless of the value of
   ``pbc``. Similarly, the ``pbc`` attribute can only be used to turn
   off Ewald summation if ``simulationcell.bconds!= n n n``.

-  **format:** If ``format``\ ==table, QMCPACK looks for ``*.psf`` files
   containing pseudopotential data in a tabular format. The files must
   be named after the ionic species provided in ``particleset`` (e.g.,
   ``Li.psf`` and ``H.psf``). If ``format``\ ==xml, additional
   ``pseudo`` child XML elements must be provided (see the following).
   These elements specify individual file names and formats (both the
   FSAtom XML and CASINO tabular data formats are supported).

-  **algorithm** The ``non-batched`` algorithm evaluates the ratios of
   wavefunction components together for each quadrature point and then
   one point after another. The ``batched`` algorithm evaluates the ratios
   of quadrature points together for each wavefunction component and
   then one component after another. Internally, it uses
   ``VirtualParticleSet`` for quadrature points. Hybrid orbital
   representation has an extra optimization enabled when using the
   batched algorithm. When OpenMP offload build is enabled, the default
   value is ``batched``. Otherwise, ``non-batched`` is the default.

-  **DLA** Determinant localization approximation
   (DLA) :cite:`Zen2019DLA` uses only the fermionic part of
   the wavefunction when calculating NLPP.

-  **physicalSO** If the spin-orbit components are included in the
   ``.xml`` file, this flag allows control over whether the SO contribution
   is included in the local energy.

-  **spin_integrator** Selects which spin integration technique to use.
   ``simpson`` uses a numerical integration scheme
   which can be inefficient but was previously the default. The ``exact`` method exploits
   the structure of the Slater-Jastrow wave function in order to analytically
   perform the spin integral.

.. code-block:: xml
  :caption: QMCPXML element for pseudopotential electron-ion interaction (psf files).
  :name: Listing 19

    <pairpot name="PseudoPot" type="pseudo"  source="i" format="psf"/>

.. code-block:: xml
  :caption: QMCPXML element for pseudopotential electron-ion interaction (xml files). If SOC terms present in xml, they are added to local energy
  :name: Listing 20

    <pairpot name="PseudoPot" type="pseudo"  source="i" format="xml">
      <pseudo elementType="Li" href="Li.xml"/>
      <pseudo elementType="H" href="H.xml"/>
    </pairpot>

.. code-block:: xml
  :caption: QMCPXML element for pseudopotential to accumulate the spin-orbit energy, but do not include in local energy
  :name: Listing 21

    <pairpot name="PseudoPot" type="pseudo" source="i" format="xml" physicalSO="no">
      <pseudo elementType="Pb" href="Pb.xml"/>
    </pairpot>

Details of ``<pseudo/>`` input elements are shown in the following. It
is possible to include (or construct) a full pseudopotential directly in
the input file without providing an external file via ``href``. The full
XML format for pseudopotentials is not yet covered.

``pseudo`` element:

  +------------------+-----------------------------+
  | parent elements: | ``pairpot type=pseudo``     |
  +------------------+-----------------------------+
  | child elements:  | ``header local grid``       |
  +------------------+-----------------------------+

attributes:

  +-----------------------------------+--------------+-----------------+-------------+---------------------------+
  | **Name**                          | **Datatype** | **Values**      | **Default** | **Description**           |
  +===================================+==============+=================+=============+===========================+
  | ``elementType/symbol``:math:`^r`  | text         | ``groupe.name`` | none        | Identify ionic species    |
  +-----------------------------------+--------------+-----------------+-------------+---------------------------+
  | ``href``:math:`^r`                | text         | *filepath*      | none        | Pseudopotential file path |
  +-----------------------------------+--------------+-----------------+-------------+---------------------------+
  | ``format``:math:`^r`              | text         | xml/casino      | xml         | Specify file format       |
  +-----------------------------------+--------------+-----------------+-------------+---------------------------+
  | ``cutoff``:math:`^o`              | real         |                 |             | Nonlocal cutoff radius    |
  +-----------------------------------+--------------+-----------------+-------------+---------------------------+
  | ``lmax``:math:`^o`                | integer      |                 |             | Largest angular momentum  |
  +-----------------------------------+--------------+-----------------+-------------+---------------------------+
  | ``nrule``:math:`^o`               | integer      |                 |             | Integration grid order    |
  +-----------------------------------+--------------+-----------------+-------------+---------------------------+
  | ``l-local``:math:`^o`             | integer      |                 |             | Override local channel    |
  +-----------------------------------+--------------+-----------------+-------------+---------------------------+

.. code-block:: xml
  :caption: QMCPXML element for pseudopotential of single ionic species.
  :name: Listing 21b

    <pseudo elementType="Li" href="Li.xml"/>

MPC Interaction/correction
~~~~~~~~~~~~~~~~~~~~~~~~~~

The MPC interaction is an alternative to direct Ewald summation. The MPC
corrects the exchange correlation hole to more closely match its
thermodynamic limit. Because of this, the MPC exhibits smaller
finite-size errors than the bare Ewald interaction, though a few
alternative and competitive finite-size correction schemes now exist.
The MPC is itself often used just as a finite-size correction in
post-processing (set ``physical=false`` in the input).

``pairpot type=mpc`` element:

  +------------------+-----------------+
  | parent elements: | ``hamiltonian`` |
  +------------------+-----------------+
  | child elements:  | *None*          |
  +------------------+-----------------+

attributes:

  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | **Name**                | **Datatype** | **Values**           | **Default**            | **Description**                 |
  +=========================+==============+======================+========================+=================================+
  | ``type``:math:`^r`      | text         | **mpc**              |                        | Must be MPC                     |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``name/id``:math:`^r`   | text         | *anything*           | MPC                    | Unique name for interaction     |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``source``:math:`^r`    | text         | ``particleset.name`` | ``hamiltonian.target`` | Identify interacting particles  |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``target``:math:`^r`    | text         | ``particleset.name`` | ``hamiltonian.target`` | Identify interacting particles  |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``physical``:math:`^o`  | boolean      | yes/no               | no                     | Hamiltonian(yes)/observable(no) |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+
  | ``cutoff``              | real         | :math:`>0`           | 30.0                   | Kinetic energy cutoff           |
  +-------------------------+--------------+----------------------+------------------------+---------------------------------+

Remarks:

-  ``physical``: Typically set to ``no``, meaning the standard Ewald
   interaction will be used during sampling and MPC will be measured as
   an observable for finite-size post-correction. If ``physical`` is
   ``yes``, the MPC interaction will be used during sampling. In this
   case an electron-electron Coulomb ``pairpot`` element should not be
   supplied.

-  **Developer note:** Currently the ``name`` attribute for the MPC
   interaction is ignored. The name is always reset to ``MPC``.

.. code-block:: xml
  :caption: MPC for finite-size postcorrection.
  :name: Listing 22

    <pairpot type="MPC" name="MPC" source="e" target="e" ecut="60.0" physical="no"/>

General estimators
------------------

A broad range of estimators for physical observables are available in
QMCPACK. At the moment the "legacy" i.e. serial only deprecated
drivers and batched i.e. currently supported drivers support slightly
different sets of estimators.

The following sections contain input details for the total number
density (``density``) (legacy only), number density resolved by particle spin
(``spindensity``), spherically averaged pair correlation function
(``gofr``), static structure factor (``sk``), static structure factor
(``skall``), energy density (``energydensity``), one body reduced
density matrix (``dm1b``), :math:`S(k)` based kinetic energy correction
(``chiesa``), and force
(``Force``) estimators. Other estimators are not yet covered.

For all batched VMC and DMC ``<qmc>`` sections, place modern
estimator input in an ``<estimators>`` container.  A single global
container may appear inside either ``<simulation>`` or ``<qmcsystem>`` and
supplies estimators to every QMC section.  A container inside a ``<qmc>``
section supplies estimators only to that section.  QMCPACK combines global
and local estimators containers for each qmc section at runtimne; a
local estimator does not override a global estimator
with the same name.  Such duplicate same-name global and local metadata is
ambiguous and is not supported by ``qdens``; use distinct estimator names.
The legacy practice of placing ``<estimator>`` sections in the
``<hamiltonian>`` node still operates but is deprecated and will not
be supported indefinitely, new inputs should use an ``<estimators>``
container at either global or qmc section scope.  Bare ``<estimator>`` children of a
``<qmc>`` scope are deprecated as well.

Batched CPU estimators form block means as ``sum(weight * observable) / sum(weight)``.
Walker weights must be finite and nonnegative, matching the batched VMC/DMC
population contract. Individual zero weights are valid and do not require a
wavefunction or local-energy evaluation by the estimator. EnergyDensity still
consumes their listener reports and includes them in its integer measurement
count. A measured walker outside a partial grid contributes its weight to the
normalization denominator. A block with zero total weight is an error on every
rank. Skipping zero-weight sampling can change the RNG sequence relative to older
versions; checkpoint restart preserves physical walker state rather than promising
bitwise continuation across implementation changes.

Estimators are generally not accumulated during wavefunction optimization sections. If

``estimator`` factory element:

  +------------------+----------------------+
  | parent elements: | ``estimators`` |
  +------------------+----------------------+
  | type selector:   | ``type`` attribute   |
  +------------------+----------------------+

  +------------------+------------------+-----------------------------------------------------------+
  | **type options** | density          | Density on a grid                                         |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | spindensity      | Spin density on a grid                                    |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | gofr             | Pair correlation function (quantum species)               |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | sk               | Static structure factor                                   |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | SkAll            | Static structure factor needed for finite size correction |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | structurefactor  | Species resolved structure factor                         |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | species kinetic  | Species resolved kinetic energy                           |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | latticedeviation | Spatial deviation between two particlesets                |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | momentum         | Momentum distribution                                     |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | energydensity    | Energy density on uniform or Voronoi grid                 |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | dm1b             | One body density matrix in arbitrary basis                |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | chiesa           | Chiesa-Ceperley-Martin-Holzmann kinetic energy correction |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | Force            | Family of "force" estimators (see :ref:`ccz-force-est`)   |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | orbitalimages    | Create image files for orbitals, then exit                |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | flux             | Checks sampling of kinetic energy                         |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | localmoment      | Atomic spin polarization within cutoff radius             |
  +------------------+------------------+-----------------------------------------------------------+
  |                  | Pressure         | *No current function*                                     |
  +------------------+------------------+-----------------------------------------------------------+

shared attributes:

  +---------------------+--------------+-------------+-------------+--------------------------------+
  | **Name**            | **Datatype** | **Values**  | **Default** | **Description**                |
  +=====================+==============+=============+=============+================================+
  | ``type``:math:`^r`  | text         | *See above* | 0           | Select estimator type          |
  +---------------------+--------------+-------------+-------------+--------------------------------+
  | ``name``:math:`^r`  | text         | *anything*  | any         | Unique name for this estimator |
  +---------------------+--------------+-------------+-------------+--------------------------------+

Chiesa-Ceperley-Martin-Holzmann kinetic energy correction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This estimator calculates a finite-size correction to the kinetic energy following the formalism laid out in :cite:`Chiesa2006`.  The total energy can be corrected for finite-size effects by using this estimator in conjunction with the MPC correction.

``estimator type=chiesa`` element:

  +------------------+----------------------+
  | parent elements: | ``hamiltonian, qmc`` |
  +------------------+----------------------+
  | child elements:  | *None*               |
  +------------------+----------------------+

attributes:

  +-----------------------+--------------+------------------------+-------------+----------------------------+
  | **Name**              | **Datatype** | **Values**             | **Default** | **Description**            |
  +=======================+==============+========================+=============+============================+
  | ``type``:math:`^r`    | text         | **chiesa**             |             | Must be chiesa             |
  +-----------------------+--------------+------------------------+-------------+----------------------------+
  | ``name``:math:`^o`    | text         | *anything*             | KEcorr      | Always reset to KEcorr     |
  +-----------------------+--------------+------------------------+-------------+----------------------------+
  | ``source``:math:`^o`  | text         | ``particleset.name``   | e           | Identify quantum particles |
  +-----------------------+--------------+------------------------+-------------+----------------------------+

.. code-block:: xml
  :caption: "Chiesa" kinetic energy finite-size postcorrection.
  :name: Listing 23

     <estimator name="KEcorr" type="chiesa" source="e"/>

Density estimator
~~~~~~~~~~~~~~~~~

The particle number density operator is given by

.. math::
  :label: eq32

  \hat{n}_r = \sum_i\delta(r-r_i)\:.

The ``density`` estimator accumulates the number density on a uniform
histogram grid over the simulation cell. The value obtained for a grid
cell :math:`c` with volume :math:`\Omega_c` is then the average number
of particles in that cell:

.. math::
  :label: eq33

  n_c = \int dR \left|{\Psi}\right|^2 \int_{\Omega_c}dr \sum_i\delta(r-r_i)\:.

``estimator type=density`` element:

  +------------------+----------------------+
  | parent elements: | ``hamiltonian, qmc`` |
  +------------------+----------------------+
  | child elements:  | *None*               |
  +------------------+----------------------+

attributes:

  +--------------------------+---------------+-------------------------------------------+------------------------------------------+------------------------------------------+
  | **Name**                 | **Datatype**  | **Values**                                | **Default**                              | **Description**                          |
  +==========================+===============+===========================================+==========================================+==========================================+
  | ``type``:math:`^r`       | text          | **density**                               |                                          | Must be density                          |
  +--------------------------+---------------+-------------------------------------------+------------------------------------------+------------------------------------------+
  | ``name``:math:`^r`       | text          | *anything*                                | any                                      | Unique name for estimator                |
  +--------------------------+---------------+-------------------------------------------+------------------------------------------+------------------------------------------+
  | ``delta``:math:`^o`      | real array(3) | :math:`0\le v_i \le 1`                    | 0.1 0.1 0.1                              | Grid cell spacing, unit coords           |
  +--------------------------+---------------+-------------------------------------------+------------------------------------------+------------------------------------------+
  | ``x_min``:math:`^o`      | real          | :math:`>0`                                | 0                                        | Grid starting point in x (Bohr)          |
  +--------------------------+---------------+-------------------------------------------+------------------------------------------+------------------------------------------+
  | ``x_max``:math:`^o`      | real          | :math:`>0`                                | :math:`|` ``lattice[0]`` :math:`|`       | Grid ending point in x (Bohr)            |
  +--------------------------+---------------+-------------------------------------------+------------------------------------------+------------------------------------------+
  | ``y_min``:math:`^o`      | real          | :math:`>0`                                | 0                                        | Grid starting point in y (Bohr)          |
  +--------------------------+---------------+-------------------------------------------+------------------------------------------+------------------------------------------+
  | ``y_max``:math:`^o`      | real          | :math:`>0`                                | :math:`|` ``lattice[1]`` :math:`|`       | Grid ending point in y (Bohr)            |
  +--------------------------+---------------+-------------------------------------------+------------------------------------------+------------------------------------------+
  | ``z_min``:math:`^o`      | real          | :math:`>0`                                | 0                                        | Grid starting point in z (Bohr)          |
  +--------------------------+---------------+-------------------------------------------+------------------------------------------+------------------------------------------+
  | ``z_max``:math:`^o`      | real          | :math:`>0`                                | :math:`|` ``lattice[2]`` :math:`|`       | Grid ending point in z (Bohr)            |
  +--------------------------+---------------+-------------------------------------------+------------------------------------------+------------------------------------------+
  | ``potential``:math:`^o`  | boolean       | yes/no                                    | no                                       | Accumulate local potential, *deprecated* |
  +--------------------------+---------------+-------------------------------------------+------------------------------------------+------------------------------------------+
  | ``debug``:math:`^o`      | boolean       | yes/no                                    | no                                       | *No current function*                    |
  +--------------------------+---------------+-------------------------------------------+------------------------------------------+------------------------------------------+

Additional information:

-  ``name``: The name provided will be used as a label in the
   ``stat.h5`` file for the blocked output data. Postprocessing tools
   expect ``name="Density."``

-  ``delta``: This sets the histogram grid size used to accumulate the
   density:
   ``delta="0.1 0.1 0.05"``\ :math:`\rightarrow 10\times 10\times 20`
   grid,
   ``delta="0.01 0.01 0.01"``\ :math:`\rightarrow 100\times 100\times 100`
   grid. The density grid is written to a ``stat.h5`` file at the end of
   each MC block. If you request many :math:`blocks` in a ``<qmc/>``
   element, or select a large grid, the resulting ``stat.h5`` file could
   be many gigabytes in size.

-  ``*_min/*_max``: Can be used to select a subset of the simulation
   cell for the density histogram grid. For example if a (cubic)
   simulation cell is 20 Bohr on a side, setting ``*_min=5.0`` and
   ``*_max=15.0`` will result in a density histogram grid spanning a
   :math:`10\times 10\times 10` Bohr cube about the center of the box.
   Use of ``x_min, x_max, y_min, y_max, z_min, z_max`` is only
   appropriate for orthorhombic simulation cells with open boundary
   conditions.

-  When open boundary conditions are used, a ``<simulationcell/>``
   element must be explicitly provided as the first subelement of
   ``<qmcsystem/>`` for the density estimator to work. In this case the
   molecule should be centered around the middle of the simulation cell
   (:math:`L/2`) and not the origin (:math:`0` since the space within
   the cell, and hence the density grid, is defined from :math:`0` to
   :math:`L`).

.. code-block:: xml
  :caption: QMCPXML,caption=Density estimator (uniform grid).
  :name: Listing 24

     <estimator name="Density" type="density" delta="0.05 0.05 0.05"/>

Spin density estimator
~~~~~~~~~~~~~~~~~~~~~~

The spin density is similar to the total density described previously.  In this case, the sum over particles is performed independently for each spin component.

For the CPU batched driver, each voxel stores the weighted mean particle count
for its species. The denominator includes measured walkers with all particles
outside a partial measurement cell. Summing a full-coverage species grid gives
that species population. ``save_memory="yes"`` uses integer sparse crowd queues
and switches a queue to a dense histogram when sparse storage would be larger.
The two strategies have the same normalization.

Batched geometry uses ``grid`` or positive finite ``dr``, and optionally ``cell``
with ``corner`` or ``center``. An explicit nonfolded cell is fixed in Cartesian
space. Implicit cells, and explicit commensurate folded cells, follow simulation
cell changes in reduced coordinates. Implicit grids wrap only periodic axes;
open axes have finite half-open reduced bounds. Fully open simulations require
an explicit cell. Folding sums extensive supercell populations into the folded
domain, without dividing by cell multiplicity. Voxel intervals are half open;
classify the actual stored particle coordinates against the double-precision
cell, without an epsilon-width band that wraps interior points onto a face.
For example, in a mixed-precision run ``float(0.7)`` lies just below a cell face
specified as double-precision ``0.7``. It remains on that side of the face.
Commensurability tolerances account for double-precision cell arithmetic rather
than the precision used to store particle coordinates.
Ambiguous image translations retain the original stored position and integer
image offsets when classifying a face. Transform-error bounds account for skew
cells; a cell or coordinate range that prevents reliable image enumeration
receives an explicit diagnostic.

HDF output retains ``name/species/value`` block datasets and records grid shape,
normalization, populations, ``coordinate_frame`` and ``geometry_role``. ``cell``
and ``corner`` are the reference geometry when the output file is registered.
For a reduced-coordinate grid spanning lattice changes, they describe its
reference visualization frame, rather than a single instantaneous Cartesian
geometry for every sample.



.. code-block:: xml

   <qmcsystem>
     <estimators>
       <estimator name="GlobalSpinDensity" type="spindensity">
         <parameter name="grid">40 40 40</parameter>
       </estimator>
     </estimators>
   </qmcsystem>
   <qmc method="vmc_batch" move="pbyp">
     <estimators>
       <estimator name="SpinDensity" type="spindensity">
         <parameter name="grid">80 80 80</parameter>
       </estimator>
     </estimators>
   </qmc>

``estimator type=spindensity`` element:

  +------------------+----------------------+
  | parent elements: | ``estimators``       |
  +------------------+----------------------+
  | child elements:  | *None*               |
  +------------------+----------------------+

attributes:

  +-----------------------+--------------+-----------------+-------------+-------------------------------+
  | **Name**              | **Datatype** | **Values**      | **Default** | **Description**               |
  +=======================+==============+=================+=============+===============================+
  | ``type``:math:`^r`    | text         | **spindensity** |             | Must be spindensity           |
  +-----------------------+--------------+-----------------+-------------+-------------------------------+
  | ``name``:math:`^r`    | text         | *anything*      | any         | Unique name for estimator     |
  +-----------------------+--------------+-----------------+-------------+-------------------------------+
  | ``report``:math:`^o`  | boolean      | yes/no          | no          | Write setup details to stdout |
  +-----------------------+--------------+-----------------+-------------+-------------------------------+

parameters:

  +----------------------------+------------------+----------------------+-------------+----------------------------------+
  | **Name**                   | **Datatype**     | **Values**           | **Default** | **Description**                  |
  +============================+==================+======================+=============+==================================+
  | ``grid``:math:`^o`         | integer array(3) | :math:`v_i>`         |             | Grid cell count                  |
  +----------------------------+------------------+----------------------+-------------+----------------------------------+
  | ``dr``:math:`^o`           | real array(3)    | :math:`v_i>`         |             | Grid cell spacing (Bohr)         |
  +----------------------------+------------------+----------------------+-------------+----------------------------------+
  | ``cell``:math:`^o`         | real array(3,3)  | *anything*           |             | Volume grid exists in            |
  +----------------------------+------------------+----------------------+-------------+----------------------------------+
  | ``folding``:math:`^o`      | boolean          | yes/no               | no          | Fold periodic copies into cell   |
  +----------------------------+------------------+----------------------+-------------+----------------------------------+
  | ``corner``:math:`^o`       | real array(3)    | *anything*           |             | Volume corner location           |
  +----------------------------+------------------+----------------------+-------------+----------------------------------+
  | ``center``:math:`^o`       | real array (3)   | *anything*           |             | Volume center/origin location    |
  +----------------------------+------------------+----------------------+-------------+----------------------------------+
  | ``voronoi``:math:`^o`      | text             | ``particleset.name`` |             | *Under development*              |
  +----------------------------+------------------+----------------------+-------------+----------------------------------+
  | ``test_moves``:math:`^o`   | integer          | :math:`>=0`          | 0           | Test estimator with random moves |
  +----------------------------+------------------+----------------------+-------------+----------------------------------+

Additional information:

-  ``name``: The name provided will be used as a label in the
   ``stat.h5`` file for the blocked output data. Postprocessing tools
   expect ``name="SpinDensity."``

-  ``grid``: The grid sets the dimension of the histogram grid. Input
   like ``<parameter name="grid"> 40 40 40 </parameter>`` requests a
   :math:`40 \times 40\times 40` grid. The shape of individual grid
   cells is commensurate with the supercell shape.

-  ``dr``: The ``dr`` sets the real-space dimensions of grid cell edges
   (Bohr units). Input like
   ``<parameter name="dr"> 0.5 0.5 0.5 </parameter>`` in a supercell
   with axes of length 10 Bohr each (but of arbitrary shape) will
   produce a :math:`20\times 20\times 20` grid. The inputted ``dr``
   values are rounded to produce an integer number of grid cells along
   each supercell axis. Either ``grid`` or ``dr`` must be provided, but
   not both.

-  ``cell``: When ``cell`` is provided, a user-defined grid volume is
   used instead of the global supercell. This must be provided if open
   boundary conditions are used. Additionally, if ``cell`` is provided,
   the user must specify where the volume is located in space in
   addition to its size/shape (``cell``) using either the ``corner`` or
   ``center`` parameters.

-  ``folding``: When ``yes``, particle positions are folded modulo the
   explicitly provided ``cell`` before binning. This is useful when the
   initial simulation cell is an integer supercell of the measurement cell.
   Folding requires fully periodic boundary conditions and a nonsingular integer
   transformation from the measurement cell to the initial simulation cell. The
   measurement-cell corner and axes co-move with subsequent simulation-lattice
   changes. Every particle in the simulation cell contributes once, so the
   folded grid integrates to the simulation-cell particle count.

-  ``corner``: The grid volume is defined as
   :math:`corner+\sum_{d=1}^3u_dcell_d` with :math:`0<u_d<1` (“cell”
   refers to either the supercell or user-provided cell).

-  ``center``: The grid volume is defined as
   :math:`center+\sum_{d=1}^3u_dcell_d` with :math:`-1/2<u_d<1/2`
   (“cell” refers to either the supercell or user-provided cell).
   ``corner/center`` can be used to shift the grid even if ``cell`` is
   not specified. Simultaneous use of ``corner`` and ``center`` will
   cause QMCPACK to abort.

.. code-block:: xml
  :caption: Spin density estimator (uniform grid).
  :name: Listing 25

  <estimator type="spindensity" name="SpinDensity" report="yes">
    <parameter name="grid"> 40 40 40 </parameter>
  </estimator>

.. code-block:: xml
  :caption: Spin density estimator (uniform grid centered about origin).
  :name: Listing 26

  <estimator type="spindensity" name="SpinDensity" report="yes">
    <parameter name="grid">
      20 20 20
    </parameter>
    <parameter name="center">
      0.0 0.0 0.0
    </parameter>
    <parameter name="cell">
      10.0  0.0  0.0
       0.0 10.0  0.0
       0.0  0.0 10.0
    </parameter>
  </estimator>

Magnetization density estimator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
**NOTE: This is only compatible with Spin-Orbit QMC with the batched QMC drivers.  See "Spin-Orbit Calculations in QMC" for more information.**

The magnetization density computes the vectorial spin per unit volume
on a grid in real space.  This is used with spinor-type wave functions
where the spin expectation value is not exclusively aligned along the
z-direction.

The formula that is implemented is the following:

.. math::
  :label: eq34

  \mathbf{m}_c = \int d\mathbf{X} \left|{\Psi(\mathbf{X})}\right|^2 \int_{\Omega_c}d\mathbf{r} \sum_i\delta(\mathbf{r}-\hat{\mathbf{r}}_i)\int_0^{2\pi} \frac{ds'_i}{2\pi} \frac{\Psi(\ldots \mathbf{r}_i s'_i \ldots )}{\Psi(\ldots \mathbf{r}_i s_i \ldots)}\langle s_i | \hat{\sigma} | s'_i \rangle\:.

Here, :math:`\hat{\sigma}` is the vector of Pauli matrices.

``estimator type=magnetizationdensity`` element:

  +------------------+----------------------+
  | parent elements: | ``hamiltonian, qmc`` |
  +------------------+----------------------+
  | child elements:  | *None*               |
  +------------------+----------------------+

attributes:

  +-----------------------+--------------+--------------------------+-------------+-------------------------------+
  | **Name**              | **Datatype** | **Values**               | **Default** | **Description**               |
  +=======================+==============+==========================+=============+===============================+
  | ``type``:math:`^r`    | text         | **magnetizationdensity** |             | Must be magnetizationdensity  |
  +-----------------------+--------------+--------------------------+-------------+-------------------------------+
  | ``name``:math:`^r`    | text         | *anything*               | any         | Unique name for estimator     |
  +-----------------------+--------------+--------------------------+-------------+-------------------------------+
  | ``report``:math:`^o`  | boolean      | yes/no                   | no          | Write setup details to stdout |
  +-----------------------+--------------+--------------------------+-------------+-------------------------------+

parameters:

  +----------------------------+------------------+----------------------+-------------+------------------------------------+
  | **Name**                   | **Datatype**     | **Values**           | **Default** | **Description**                    |
  +============================+==================+======================+=============+====================================+
  | ``grid``:math:`^o`         | integer array(3) | :math:`v_i>`         |             | Grid cell count                    |
  +----------------------------+------------------+----------------------+-------------+------------------------------------+
  | ``dr``:math:`^o`           | real array(3)    | :math:`v_i>`         |             | Grid cell spacing (Bohr)           |
  +----------------------------+------------------+----------------------+-------------+------------------------------------+
  | ``corner``:math:`^o`       | real array(3)    | *anything*           |             | Volume corner location             |
  +----------------------------+------------------+----------------------+-------------+------------------------------------+
  | ``center``:math:`^o`       | real array (3)   | *anything*           |             | Volume center/origin location      |
  +----------------------------+------------------+----------------------+-------------+------------------------------------+
  | ``integrator``:math:`^o`   | string           | simpsons/montecarlo  | simpsons    | Method to evaluate spin integral   |
  +----------------------------+------------------+----------------------+-------------+------------------------------------+
  | ``samples``:math:`^o`      | integer          | *anything*           |   9         | Number of points for spin integral |
  +----------------------------+------------------+----------------------+-------------+------------------------------------+

Additional information:

-  ``name``: The name provided will be used as a label in the
   ``stat.h5`` file for the blocked output data. Postprocessing tools
   expect ``name="MagnetizationDensity."``

-  ``grid``: The grid sets the dimension of the histogram grid. Input
   like ``<parameter name="grid"> 40 40 40 </parameter>`` requests a
   :math:`40 \times 40\times 40` grid. The shape of individual grid
   cells is commensurate with the supercell shape.

-  ``dr``: The ``dr`` sets the real-space dimensions of grid cell edges
   (Bohr units). Input like
   ``<parameter name="dr"> 0.5 0.5 0.5 </parameter>`` in a supercell
   with axes of length 10 Bohr each (but of arbitrary shape) will
   produce a :math:`20\times 20\times 20` grid. The inputted ``dr``
   values are rounded to produce an integer number of grid cells along
   each supercell axis. Either ``grid`` or ``dr`` must be provided, but
   not both.

-  ``corner``: The grid volume is defined as
   :math:`corner+\sum_{d=1}^3u_dcell_d` with :math:`0<u_d<1` (“cell”
   refers to either the supercell or user-provided cell).

-  ``center``: The grid volume is defined as
   :math:`center+\sum_{d=1}^3u_dcell_d` with :math:`-1/2<u_d<1/2`
   (“cell” refers to either the supercell or user-provided cell).
   ``corner/center`` can be used to shift the grid even if ``cell`` is
   not specified. Simultaneous use of ``corner`` and ``center`` will
   cause QMCPACK to abort.

-  ``integrator``: How the spin-integral is performed.  By default,
   this is done deterministically with Simpson's rule.  However,
   one can also Monte-Carlo sample this integral.  Simpson's is preferred,
   but Monte-Carlo sampling might be more efficient for large systems.

-  ``samples``: How many points are used to perform the spin integral.
   For Simpson's integration, this is just the number of quadrature points.
   For Monte-Carlo, this is literally the number of MC samples.

-  All information is dumped to hdf5.  Each grid point has 3 real
   numbers associated with it, one for
   :math:`\langle \hat{\sigma_x} \rangle`,
   :math:`\langle \hat{\sigma_y} \rangle`, and
   :math:`\langle \hat{\sigma_z} \rangle` respectively.
   Post-processing tools are provided in Nexus.


.. code-block:: xml
  :caption: Magnetization density estimator (uniform grid).
  :name: Listing 27

  <estimator type="MagnetizationDensity" name="magdensity">
    <parameter name="integrator"   >  simpsons       </parameter>
    <parameter name="samples"      >  9             </parameter>
    <parameter name="center"       >  0.0 0.0 0.0    </parameter>
    <parameter name="grid"         >  10 10 10          </parameter>
  </estimator>


Pair correlation function, :math:`g(r)`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The functional form of the species-resolved radial pair correlation function operator is

.. math::
  :label: eq35

  g_{ss'}(r) = \frac{V}{4\pi r^2N_sN_{s'}}\sum_{i_s=1}^{N_s}\sum_{j_{s'}=1}^{N_{s'}}\delta(r-|r_{i_s}-r_{j_{s'}}|)\:,

where :math:`N_s` is the number of particles of species :math:`s` and
:math:`V` is the supercell volume. If :math:`s=s'`, then the sum is
restricted so that :math:`i_s\ne j_s`.

In QMCPACK, an estimate of :math:`g_{ss'}(r)` is obtained as a radial
histogram with a set of :math:`N_b` uniform bins of width
:math:`\delta r`. This can be expressed analytically as

.. math::
  :label: eq36

  \tilde{g}_{ss'}(r) = \frac{V}{4\pi r^2N_sN_{s'}}\sum_{i=1}^{N_s}\sum_{j=1}^{N_{s'}}\frac{1}{\delta r}\int_{r-\delta r/2}^{r+\delta r/2}dr'\delta(r'-|r_{si}-r_{s'j}|)\:,

where the radial coordinate :math:`r` is restricted to reside at the bin
centers, :math:`\delta r/2, 3 \delta r/2, 5 \delta r/2, \ldots`.

``estimator type=gofr`` element:

  +------------------+----------------------+
  | parent elements: | ``hamiltonian, qmc`` |
  +------------------+----------------------+
  | child elements:  | *None*               |
  +------------------+----------------------+

attributes:

  +-------------------------------+--------------+----------------------+------------------------+-------------------------+
  | **Name**                      | **Datatype** | **Values**           | **Default**            | **Description**         |
  +===============================+==============+======================+========================+=========================+
  | ``type``:math:`^r`            | text         | **gofr**             |                        | Must be gofr            |
  +-------------------------------+--------------+----------------------+------------------------+-------------------------+
  | ``name``:math:`^o`            | text         | *anything*           | any                    | *No current function*   |
  +-------------------------------+--------------+----------------------+------------------------+-------------------------+
  | ``num_bin``:math:`^r`         | integer      | :math:`>1`           | 20                     | # of histogram bins     |
  +-------------------------------+--------------+----------------------+------------------------+-------------------------+
  | ``rmax``:math:`^o`            | real         | :math:`>0`           | 10                     | Histogram extent (Bohr) |
  +-------------------------------+--------------+----------------------+------------------------+-------------------------+
  | ``dr``:math:`^o`              | real         | :math:`0`            | 0.5                    | *No current function*   |
  +-------------------------------+--------------+----------------------+------------------------+-------------------------+
  | ``debug``:math:`^o`           | boolean      | yes/no               | no                     | *No current function*   |
  +-------------------------------+--------------+----------------------+------------------------+-------------------------+
  | ``target``:math:`^o`          | text         | ``particleset.name`` | ``hamiltonian.target`` | Quantum particles       |
  +-------------------------------+--------------+----------------------+------------------------+-------------------------+
  | ``source/sources``:math:`^o`  | text array   | ``particleset.name`` | ``hamiltonian.target`` | Classical particles     |
  +-------------------------------+--------------+----------------------+------------------------+-------------------------+

Additional information:

-  ``num_bin:`` This is the number of bins in each species pair radial
   histogram.

-  ``rmax:`` This is the maximum pair distance included in the
   histogram. The uniform bin width is
   :math:`\delta r=\texttt{rmax/num\_bin}`. If periodic boundary
   conditions are used for any dimension of the simulation cell, then
   the default value of ``rmax`` is the simulation cell radius instead
   of 10 Bohr. For open boundary conditions, the volume (:math:`V`) used
   is 1.0 Bohr\ :math:`^3`.

-  ``source/sources:`` If unspecified, only pair correlations between
   each species of quantum particle will be measured. For each classical
   particleset specified by ``source/sources``, additional pair
   correlations between each quantum and classical species will be
   measured. Typically there is only one classical particleset (e.g.,
   ``source="ion0"``), but there can be several in principle (e.g.,
   ``sources="ion0 ion1 ion2"``).

-  ``target:`` The default value is the preferred usage (i.e.,
   ``target`` does not need to be provided).

-  Data is output to the ``stat.h5`` for each QMC subrun. Individual
   histograms are named according to the quantum particleset and index
   of the pair. For example, if the quantum particleset is named “e" and
   there are two species (up and down electrons, say), then there will
   be three sets of histogram data in each ``stat.h5`` file named
   ``gofr_e_0_0``, ``gofr_e_0_1``, and ``gofr_e_1_1`` for up-up,
   up-down, and down-down correlations, respectively.

.. code-block:: xml
  :caption: Pair correlation function estimator element.
  :name: Listing 28

  <estimator type="gofr" name="gofr" num_bin="200" rmax="3.0" />

.. code-block:: xml
  :caption: Pair correlation function estimator element with additional electron-ion correlations.
  :name: Listing 29

  <estimator type="gofr" name="gofr" num_bin="200" rmax="3.0" source="ion0" />


Batched Driver: Pair correlation function, :math:`g(r)`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a radial bin with edges :math:`r_b,r_{b+1}`, the batched estimator reports

.. math::

  g_{ab,b} = \frac{V_{\rm norm}}{P_{ab}\,\Delta V_b}
  \frac{\sum_w w\,C_{ab,b}(w)}{\sum_w w},
  \qquad \Delta V_b=\frac{4\pi}{3}(r_{b+1}^3-r_b^3).

:math:`C_{ab,b}` counts distinct pairs in the bin, with the upper edge
excluded. Like-species AA channels count each pair once and use
:math:`P_{aa}=N_a(N_a-1)/2`; unlike species use
:math:`P_{ab}=N_aN_b`. This retains the deliberate finite-population convention:
an ideal uniform gas gives one where the full spherical shell is accessible.
Channels with no contributing pairs are zero. Source-target AB channels
aggregate all target species and use :math:`P=N_{\rm target}N_{\rm source,b}`.

:math:`V_{\rm norm}` is the simulation-cell volume when any axis is periodic;
for open systems it is the fixed convention of 1 Bohr\ :math:`^3`. Open-system
values are radial pair densities under that convention. Standard spherical-shell
normalization does not correct for finite boundaries or inaccessible shell
regions beyond the periodic cell's Wigner-Seitz radius. Every measured walker
contributes its full weight, including walkers with no pairs inside the cutoff.

``estimator type=PairCorrelation`` element:

  +------------------+----------------------+
  | parent elements: | ``estimators``       |
  +------------------+----------------------+
  | child elements:  | *None*               |
  +------------------+----------------------+

attributes:

  +-----------------------+--------------+----------------------+-----------------+-----------------------------------+
  | **Name**              | **Datatype** | **Values**           | **Default**     | **Description**                   |
  +=======================+==============+======================+=================+===================================+
  | ``type``:math:`^r`    | text         | ``PairCorrelation``  |                 | historically ``gofr``             |
  +-----------------------+--------------+----------------------+-----------------+-----------------------------------+
  | ``name``:math:`^o`    | text         | HDF group name       | PairCorrelation | provides group name in HDF output |
  +-----------------------+--------------+----------------------+-----------------+-----------------------------------+
  | ``num_bin``:math:`^o` | integer      | :math:`\geq 1`       | 20              | number of histogram bins          |
  +-----------------------+--------------+----------------------+-----------------+-----------------------------------+
  | ``rmax``:math:`^o`    | real         | :math:`>0`           | see below       | histogram extent (Bohr)           |
  +-----------------------+--------------+----------------------+-----------------+-----------------------------------+
  | ``dr``:math:`^o`      | real         | :math:`>0`           | derived         | radial bin spacing (Bohr)         |
  +-----------------------+--------------+----------------------+-----------------+-----------------------------------+
  | ``sources``:math:`^o` | text array   | ``particleset.name`` | none            | additional particle sets          |
  +-----------------------+--------------+----------------------+-----------------+-----------------------------------+

Additional information:

-  ``num_bin:`` This is the number of bins in each species pair radial
   histogram.

-  ``rmax:`` This is the maximum pair distance included in the
   histogram. The uniform bin width is
   :math:`\delta r=\texttt{rmax/num\_bin}`. If periodic boundary
   conditions are used for any dimension of the simulation cell, then
   the default value of ``rmax`` is the simulation cell radius instead
   of 10 Bohr. For open boundary conditions, the volume (:math:`V`) used
   is 1.0 Bohr\ :math:`^3`.

-  ``sources:`` If unspecified, only pair correlations between
   each species of the configured target are measured, regardless of its name.
   An explicit target name in ``sources`` is redundant. Each additional source
   contributes one AB histogram per source species, aggregating all target
   species. Typically there is only one classical particleset (e.g.,
   ``sources="ion0"``), but there can be several in principle (e.g.,
   ``sources="ion0 ion1 ion2"``).

-  Data is output to the ``stat.h5`` for each QMC subrun. It appears in an hdf group
   determined by the name attribute.
   histograms are named according to the quantum particleset and index
   of the pair. For example, if the quantum particleset is named “e" and
   there are two species (up and down electrons, say), then there will
   be three sets of histogram data in each ``stat.h5`` file named
   ``gofr_e_0_0``, ``gofr_e_0_1``, and ``gofr_e_1_1`` for up-up,
   up-down, and down-down correlations, respectively.

With ``dr`` and no explicit bin count, the estimator uses the smallest number
of equal-width bins covering the cutoff with width at most ``dr``. For example,
a cutoff of 3 Bohr and ``dr="0.4"`` give eight bins of width 0.375 Bohr.
Bin edges and exact shell volumes are recorded in the output metadata.
Explicit bins, spacing and cutoff must agree. Existing histogram paths and
``values[blocks,bins]`` remain. Each channel also records its particle-set and
species names, populations, pair population, normalization volume and formula.
The block denominator is the sum of measured walker weights. Batched inputs with
changed target/source populations, particle identities, table layout or target
cell require reconstruction and are diagnosed before block sums change.
AA row storage is reused independently by each crowd; full AA-table storage is
not requested solely for this estimator.

.. code-block:: xml
  :caption: Pair correlation function estimator element.
  :name: Listing PCorr 1

  <estimator type="PairCorrelation" name="gofr_ee" num_bin="200" rmax="3.0" />

.. code-block:: xml
  :caption: Pair correlation function estimator element with additional electron-ion correlations.
  :name: Listing PCorr 2

  <estimator type="PairCorrelation" name="gofr_ei" num_bin="200" rmax="3.0" sources="ion0" />


Static structure factor, :math:`S(k)`
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let
:math:`\rho^e_{\mathbf{k}}=\sum_j e^{i \mathbf{k}\cdot\mathbf{r}_j^e}`
be the Fourier space electron density, with :math:`\mathbf{r}^e_j` being
the coordinate of the j-th electron. :math:`\mathbf{k}` is a wavevector
commensurate with the simulation cell. QMCPACK allows the user to
accumulate the static electron structure factor :math:`S(\mathbf{k})` at
all commensurate :math:`\mathbf{k}` such that
:math:`|\mathbf{k}| \leq (LR\_DIM\_CUTOFF) r_c`. :math:`N^e` is the
number of electrons, ``LR_DIM_CUTOFF`` is the optimized breakup
parameter, and :math:`r_c` is the Wigner-Seitz radius. It is defined as
follows:

.. math::
  :label: eq37

  S(\mathbf{k}) = \frac{1}{N^e}\langle \rho^e_{-\mathbf{k}} \rho^e_{\mathbf{k}} \rangle\:.

``estimator type=sk`` element:

  +------------------+----------------------+
  | parent elements: | ``hamiltonian, qmc`` |
  +------------------+----------------------+
  | child elements:  | *None*               |
  +------------------+----------------------+

attributes:

  +---------------------+--------------+------------+-------------+-----------------------------------------------------+
  | **Name**            | **Datatype** | **Values** | **Default** | **Description**                                     |
  +=====================+==============+============+=============+=====================================================+
  | ``type``:math:`^r`  | text         | sk         |             | Must sk                                             |
  +---------------------+--------------+------------+-------------+-----------------------------------------------------+
  | ``name``:math:`^r`  | text         | *anything* | any         | Unique name for estimator                           |
  +---------------------+--------------+------------+-------------+-----------------------------------------------------+
  | ``hdf5``:math:`^o`  | boolean      | yes/no     | no          |  Output to ``stat.h5`` (yes) or ``scalar.dat`` (no) |
  +---------------------+--------------+------------+-------------+-----------------------------------------------------+

Additional information:

-  ``name:`` This is the unique name for estimator instance. A data
   structure of the same name will appear in ``stat.h5`` output files.

-  ``hdf5:`` If ``hdf5==yes``, output data for :math:`S(k)` is directed
   to the ``stat.h5`` file (recommended usage). If ``hdf5==no``, the
   data is instead routed to the ``scalar.dat`` file, resulting in many
   columns of data with headings prefixed by ``name`` and postfixed by
   the k-point index (e.g., ``sk_0 sk_1 …sk_1037 …``).

-  This estimator only works in periodic boundary conditions. Its
   presence in the input file is ignored otherwise.

-  This is not a species-resolved structure factor. Additionally, for
   :math:`\mathbf{k}` vectors commensurate with the unit cell,
   :math:`S(\mathbf{k})` will include contributions from the static
   electronic density, thus meaning it will not accurately measure the
   electron-electron density response.

.. code-block:: xml
  :caption: Static structure factor estimator element.
  :name: Listing 30

    <estimator type="sk" name="sk" hdf5="yes"/>

CPU batched structure factor
----------------------------

For the batched driver, ``type="StructureFactor"`` measures electron density
Fourier moments. ``target`` defaults to ``e``. An ion source is required only
when ``writeionion="yes"`` requests static ion moments. HDF5 output is enabled
by default; explicitly disabling it is unsupported by the batched estimator.

An estimator-owned reciprocal grid can be selected independently of the
Hamiltonian long-range cutoff::

  <estimator type="StructureFactor" name="sk_measure"
             writerho="yes">
    <parameter name="kmax">6.0</parameter>
    <parameter name="include_k0">no</parameter>
  </estimator>

``kmax`` is a Cartesian reciprocal radius in inverse Bohr. Alternatively,
``kpoints`` accepts a whitespace-separated list of integer reciprocal triples;
it preserves the supplied order, includes an explicitly listed zero, and
rejects duplicates. The two specifications are mutually exclusive. Generated
lists order vectors by squared norm and then integer components. Omitting both
retains the Hamiltonian's existing grid and ordering. Explicit grids do not
change the Hamiltonian cutoff. Structure-factor vectors are transfers ``G``
without the wavefunction twist. Only periodic directions can have nonzero
reciprocal indices. Set ``kmax`` or ``kpoints`` if the inherited grid includes
an open-axis reciprocal component. A cutoff selecting no vectors is rejected.

For ``rho_i(G) = sum(p in species i) exp(+i*G.r_p)``, the block histories are
``species/i/j/value``, with ``i <= j``. A diagonal history has shape
``[block,k]``. A cross-species history has shape ``[block,k,2]`` and contains
the real and imaginary parts of ``mean(conj(rho_i)*rho_j)``. The reverse pair
is its complex conjugate. Recover the total power by adding the diagonals and
twice the real parts of the cross moments. Divide by particle count for
per-particle ``S(G)``. Connected correlations subtract products of ensemble
density means from the second moments.

With ``writerho="yes"``, ``rho/species/i/value[block,k,2]`` contains the first
moment of the corresponding density. With ``writeionion="yes"``, the fixed
source has ``fixed_species/i/rho/value[k,2]`` without a block axis. Charge
structure factors can use the species charges recorded with these channels.
The same number-density definition applies to a whole spinor state.

The ``output_metadata`` group contains ``kpoints`` in ``1/Bohr``,
``kpoints_integer``, and the cell used to define the reciprocal grid.
Species identities are indexed under ``output_metadata/species`` and
``output_metadata/fixed_species``. Nexus also reads earlier StructureFactor
layouts.

Static structure factor, ``SkAll``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In order to compute the finite size correction to the potential energy,
records of :math:`\rho(\mathbf{k})` is required. What sets ``SkAll``
apart from ``sk`` is that ``SkAll`` records :math:`\rho(\mathbf{k})` in
addition to :math:`s(\mathbf{k})`.

``estimator type=SkAll`` element:

  +------------------+----------------------+
  | parent elements: | ``hamiltonian, qmc`` |
  +------------------+----------------------+
  | child elements:  | *None*               |
  +------------------+----------------------+

attributes:

  +----------------------------+--------------+---------------------------+-------------+-------------------------------------------------------------------------------------------------+
  | **Name**                   | **Datatype** | **Values**                | **Default** | **Description**                                                                                 |
  +============================+==============+===========================+=============+=================================================================================================+
  | ``type``:math:`^r`         | text         | sk                        |             | Must be sk                                                                                      |
  +----------------------------+--------------+---------------------------+-------------+-------------------------------------------------------------------------------------------------+
  | ``name``:math:`^r`         | text         | *anything*                | any         | Unique name for estimator                                                                       |
  +----------------------------+--------------+---------------------------+-------------+-------------------------------------------------------------------------------------------------+
  | ``source``:math:`^r`       | text         | Ion ParticleSet name      | None        | `-`                                                                                             |
  +----------------------------+--------------+---------------------------+-------------+-------------------------------------------------------------------------------------------------+
  | ``target``:math:`^r`       | text         | Electron ParticleSet name | None        | `-`                                                                                             |
  +----------------------------+--------------+---------------------------+-------------+-------------------------------------------------------------------------------------------------+
  | ``hdf5``:math:`^o`         | boolean      | yes/no                    | no          | Output to ``stat.h5`` (yes) or ``scalar.dat`` (no)                                              |
  +----------------------------+--------------+---------------------------+-------------+-------------------------------------------------------------------------------------------------+
  | ``writeionion``:math:`^o`  | boolean      | yes/no                    | no          | Writes file rhok_IonIon.dat containing :math:`s(\mathbf{k})` for the ions                       |
  +----------------------------+--------------+---------------------------+-------------+-------------------------------------------------------------------------------------------------+

Additional information:

-  ``name:`` This is the unique name for estimator instance. A data
   structure of the same name will appear in ``stat.h5`` output files.

-  ``hdf5:`` If ``hdf5==yes``, output data is directed to the
   ``stat.h5`` file (recommended usage). If ``hdf5==no``, the data is
   instead routed to the ``scalar.dat`` file, resulting in many columns
   of data with headings prefixed by ``rhok`` and postfixed by the
   k-point index.

-  This estimator only works in periodic boundary conditions. Its
   presence in the input file is ignored otherwise.

-  This is not a species-resolved structure factor. Additionally, for
   :math:`\mathbf{k}` vectors commensurate with the unit cell,
   :math:`S(\mathbf{k})` will include contributions from the static
   electronic density, thus meaning it wil not accurately measure the
   electron-electron density response.

.. code-block:: xml
  :caption: SkAll estimator element.
  :name: Listing 31

    <estimator type="skall" name="SkAll" source="ion0" target="e" hdf5="yes"/>

Species kinetic energy
~~~~~~~~~~~~~~~~~~~~~~

Record species-resolved kinetic energy instead of the total kinetic
energy in the ``Kinetic`` column of scalar.dat. ``SpeciesKineticEnergy``
is arguably the simplest estimator in QMCPACK. The implementation of
this estimator is detailed in
``manual/estimator/estimator_implementation.pdf``.

``estimator type=specieskinetic`` element:

  +------------------+----------------------+
  | parent elements: | ``hamiltonian, qmc`` |
  +------------------+----------------------+
  | child elements:  | *None*               |
  +------------------+----------------------+

attributes:

  +---------------------+--------------+----------------+-------------+-----------------------------+
  | **Name**            | **Datatype** | **Values**     | **Default** | **Description**             |
  +=====================+==============+================+=============+=============================+
  | ``type``:math:`^r`  | text         | specieskinetic |             | Must be specieskinetic      |
  +---------------------+--------------+----------------+-------------+-----------------------------+
  | ``name``:math:`^r`  | text         | *anything*     | any         | Unique name for estimator   |
  +---------------------+--------------+----------------+-------------+-----------------------------+
  | ``hdf5``:math:`^o`  | boolean      | yes/no         | no          | Output to ``stat.h5`` (yes) |
  +---------------------+--------------+----------------+-------------+-----------------------------+

.. code-block:: xml
  :caption: Species kinetic energy estimator element.
  :name: Listing 32

    <estimator type="specieskinetic" name="skinetic" hdf5="no"/>

Lattice deviation estimator
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Record deviation of a group of particles in one particle set (target) from a group of particles in another particle set (source).

``estimator type=latticedeviation`` element:

  +------------------+----------------------+
  | parent elements: | ``hamiltonian, qmc`` |
  +------------------+----------------------+
  | child elements:  | *None*               |
  +------------------+----------------------+

attributes:

  +-------------------------+--------------+------------------+-------------+------------------------------+
  | **Name**                | **Datatype** | **Values**       | **Default** | **Description**              |
  +=========================+==============+==================+=============+==============================+
  | ``type``:math:`^r`      | text         | latticedeviation |             | Must be latticedeviation     |
  +-------------------------+--------------+------------------+-------------+------------------------------+
  | ``name``:math:`^r`      | text         | *anything*       | any         | Unique name for estimator    |
  +-------------------------+--------------+------------------+-------------+------------------------------+
  | ``hdf5``:math:`^o`      | boolean      | yes/no           | no          | Output to ``stat.h5`` (yes)  |
  +-------------------------+--------------+------------------+-------------+------------------------------+
  | ``per_xyz``:math:`^o`   | boolean      | yes/no           | no          | Directionally resolved (yes) |
  +-------------------------+--------------+------------------+-------------+------------------------------+
  | ``source``:math:`^r`    | text         | e/ion0/...       | no          | source particleset           |
  +-------------------------+--------------+------------------+-------------+------------------------------+
  | ``sgroup``:math:`^r`    | text         | u/d/...          | no          | source particle group        |
  +-------------------------+--------------+------------------+-------------+------------------------------+
  | ``target``:math:`^r`    | text         | e/ion0/...       | no          | target particleset           |
  +-------------------------+--------------+------------------+-------------+------------------------------+
  | ``tgroup``:math:`^r`    | text         | u/d/...          | no          | target particle group        |
  +-------------------------+--------------+------------------+-------------+------------------------------+

Additional information:

-  ``source``: The “reference” particleset to measure distances from;
   actual reference points are determined together with ``sgroup``.

-  ``sgroup``: The “reference” particle group to measure distances from.

-  ``source``: The “target” particleset to measure distances to.

-  ``sgroup``: The “target” particle group to measure distances to. For
   example, in :ref:`Listing 33 <Listing 33>` the distance from the up
   electron (“u”) to the origin of the coordinate system is recorded.

-  ``per_xyz``: Used to record direction-resolved distance. In
   :ref:`Listing 33 <Listing 33>`, the x,y,z coordinates of the up electron
   will be recorded separately if ``per_xyz=yes``.

-  ``hdf5``: Used to record particle-resolved distances in the h5 file
   if ``gdf5=yes``.

.. code-block:: xml
  :caption: Lattice deviation estimator element.
  :name: Listing 33

  <particleset name="e" random="yes">
    <group name="u" size="1" mass="1.0">
       <parameter name="charge"              >    -1                    </parameter>
       <parameter name="mass"                >    1.0                   </parameter>
    </group>
    <group name="d" size="1" mass="1.0">
       <parameter name="charge"              >    -1                    </parameter>
       <parameter name="mass"                >    1.0                   </parameter>
    </group>
  </particleset>

  <particleset name="wf_center">
    <group name="origin" size="1">
      <attrib name="position" datatype="posArray" condition="0">
               0.00000000        0.00000000        0.00000000
      </attrib>
    </group>
  </particleset>

  <estimator type="latticedeviation" name="latdev" hdf5="yes" per_xyz="yes"
    source="wf_center" sgroup="origin" target="e" tgroup="u"/>

CPU batched rectilinear energy density
--------------------------------------

The CPU batched ``EnergyDensity`` estimator accepts direct uniform measurement
cells using the same geometry as ``SpinDensity``::

  <estimator type="EnergyDensity" name="energy_grid" dynamic="e" static="ion0">
    <parameter name="grid">40 40 40</parameter>
    <parameter name="cell">10 0 0 0 10 0 0 0 10</parameter>
    <parameter name="corner">0 0 0</parameter>
  </estimator>

``dr`` can replace ``grid``, and ``center`` can replace ``corner``. An implicit
cell follows the simulation lattice, with finite bounds on open axes. Fully
open simulations require an explicit cell. A nonfolded explicit cell is fixed
in Cartesian space. Explicit commensurate folding requires fully periodic
boundary conditions and retains extensive supercell count and energy.

Each estimator instance uses one grid. Its input places the geometry parameters
directly under the estimator element. A ``spacegrid``, a ``measurement_grid``
child, and the old ``ion_points`` setting are invalid for the batched estimator.

For each dynamic species ``i``, the three fields ``weight``, ``kinetic`` and
``potential`` store the weighted mean particle count, kinetic energy and
potential energy. Each field has two histories. The voxel integrals occupy
``species/i/<field>/value[block,voxel]`` and contributions outside the grid
occupy ``outside/species/i/<field>/value[block,1]``. The denominator includes
every measured walker. Under ``output_metadata/<field>``, ``value_units`` gives
the units of the stored integrals and ``density_units`` gives the units after
division by the voxel volume.

With a fixed set, ``fixed_species/i/potential/value[block,particle]``
stores the potential energy in ``Ha`` of
each fixed particle. ``output_metadata/fixed_species/i`` holds its positions,
original particle indices, and grid indices, with ``-1`` for positions outside.

The allocation follows the Hamiltonian's per-particle listeners. Pair
interactions divide between their participants, one-body contributions stay
with their particle, and fixed-site listener shares go to the fixed histories.
The indexed ``output_metadata/hamiltonian_terms`` entries identify contributing
terms and the dynamic or fixed listener fields they supplied. Exact walker
measurement counts are stored as unsigned 64-bit integers in
``variables/nsamples``.

The Nexus analyzer integrates each block before estimating errors to retain
voxel and species covariance. Summing each dynamic inside and outside channel
and all fixed energies recovers the measured Hamiltonian terms. Each voxel
contains an integral. Divide by its volume to obtain a density for fixed
geometry.

Batched momentum distribution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The CPU batched estimator measures occupations on an independently specified
reciprocal grid::

  <estimator type="MomentumDistribution" name="momentum" samples="40" kmax="4.0"/>

``samples`` must be positive. ``kmax`` is a Cartesian sphere radius in inverse
Bohr. ``kmax0``, ``kmax1``, and ``kmax2`` instead bound the coefficients along
the reciprocal cell vectors: ``abs(n_d+twist_d)*abs(b_d) <= kmax_d``.
When sphere and directional cutoffs are both supplied, their union is used.
Without a cutoff the radius is twice the polarized free-electron Fermi wavevector.
The full simulation cell must be periodic. Empty requested grids are errors.
The integer list includes zero when it satisfies the requested cutoff, and the
wavefunction twist shifts every Cartesian point by the twist wavevector.

Each species writes ``species/i/value[block,k]`` in the ParticleSet group
order, with occupations per k point. The integrand is
``Re[exp(+i*k.(r_i-r'))*Psi_i(r')/Psi]``, sampled uniformly over the simulation
cell. A spinor measurement holds the electron spin fixed during each spatial
ratio and reports the occupation of the whole spinor species. The reciprocal
points, integer indices, twist and species identities are in
``output_metadata``.

Nexus ``MomentumDistributionQMC.read_stat_h5(...,name='momentum')`` selects an
instance by type and name. It reads older ``nofk`` files and reconstructs the
summed occupation from the species histories. For up and down channels, it
forms the blockwise difference before estimating the polarization error.

Production-orbital phase validation is available in
``tests/estimator/momentum_phase_validation.py``. Its generated CPU inputs use
known HEG and spline plane-wave occupations and the analytic Fourier transform
of a periodic Gaussian. Nonzero asymmetric twists, independent seeds, block
errors, empty momentum channels, physical labels, and Nexus reader output are
checked independently of the estimator's contraction kernels. The script also
supports real Gamma states, full polarization, and complex spline spinors.
A finite momentum cutoff need not contain all occupation weight; its sum must
not be identified with particle number without a complete reference.

Batched magnetization density
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``MagnetizationDensity`` requires a complex spinor calculation. It measures
voxel integrals of the Pauli x, y and z operators, with auxiliary-spin measure
``ds/(2*pi)``. No angular-momentum factor of one half or magnetic-moment
conversion is applied. ``species/0/value[block,voxel,3]`` uses the same voxel
order as SpinDensity. The component axis is ordered x, y, z. The quadrature and
geometry are recorded in ``output_metadata``.

``integrator=simpsons`` uses an odd number of points, at least three (default
nine), including both spin-interval endpoints. Even point counts are rejected
instead of applying an invalid Simpson rule. Resolution must still be sufficient
for the supported wavefunction. ``integrator=montecarlo`` accepts any positive
sample count and draws uniform spin angles from the supplied crowd RNG; the
normalization is their arithmetic mean. Both methods retain the same Pauli signs
and factors and support weighted, repeated blocks.

Spatial ``grid``/``dr``, ``cell``, ``corner``/``center`` and ``folding`` have the
same direct geometry as SpinDensity. Periodic axes wrap and open axes have finite
bounds. Fully open simulations require an explicit measurement cell. Walkers
outside the measured region remain in the block denominator. Explicit nonfolded
cells stay fixed in Cartesian coordinates; implicit/folded cells co-move in
reduced coordinates. ``save_memory=yes`` is an explicit unsupported-mode error.

The CPU kernel precomputes Simpson nodes, weights and trigonometric constants,
reuses crowd scratch, and reuses virtual particles within one physical walker's
particle loop. It does not retain virtual distance-table sources across walkers.
No analytic spin-integration shortcut is assumed for arbitrary wavefunction
components. Monte Carlo comparisons must account for their statistical error.

Batched one-body density matrices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A shared ``parameter name="basis"`` remains supported. Collinear states can
instead specify orbital lists by the actual ParticleSet species names::

  <estimator type="OneBodyDensityMatrices" name="rdm">
    <basis species="u" sposets="spo_up spo_up_virtual"/>
    <basis species="d" sposets="spo_down"/>
    <parameter name="integrator">uniform_grid</parameter>
    <parameter name="points">8</parameter>
  </estimator>

Each nonempty species needs a basis; empty species may omit it. Shared and
species definitions cannot be mixed, and unknown/duplicate species or SPO names
are errors. Different lists can contain different orbital counts. A shared
sampled basis is reused across species only when its SPOs explicitly guarantee
independence of the representative particle at the same position and spin.
Unknown or context-sensitive SPOs retain separate species representatives.
Ordinary localized atomic/molecular orbitals can reuse their sampled values
across species; identical explicit up/down orbital lists are eligible too.
Cusp-corrected and unverified variants keep the conservative behavior. Different
orbital lists keep their own sampled bases and matrix dimensions. All writable
basis and matrix workspaces belong to their crowd.

The matrix evaluator is the sole production path; the old ``loop`` spelling is
an alias. Sample tiles bound ratio and sampled-basis storage while retaining
full-precision accumulation and matrix products. Wavefunction ratios are shared
across collinear species at each sample. Spinor states retain the shared spinor
basis and density integrator; no separate noncollinear up/down basis mode is
implied by the collinear input.

For PBC, all three integrators cover the full simulation cell. For OBC,
density sampling covers all space, while uniform/grid integration requires
an explicitly defined finite window. ``scale`` and ``center``/``corner`` define
that finite OBC window. Deprecated PBC cropping requests emit a warning and use
the full cell. Uniform/grid weights are
``V/M``. The PBC density integrator uses
``q=(1-a)/V+a*average_species(average_basis(abs(phi)^2))``,
where ``a`` is ``density_fraction`` (default ``0.95``). Every nonempty species
has equal positive weight. The fraction must be finite and in ``[0,1]``;
``0`` selects a uniform target and ``1`` selects pure orbital density. For example::

  <parameter name="integrator">density</parameter>
  <parameter name="density_fraction">0.9</parameter>

Its drift is ``timestep*grad(log(q))/2`` and its integration weight is
``1/(M*q)``. Proposals outside the finite cell are rejected; value,
spatial/spin drift, forward/reverse Gaussian acceptance, and weights use this
same proposal. For all-space OBC, ``a=1`` and the uniform component is absent;
the inner sampler's support is independent of the main driver's move bounds.
For PBC, a nonzero uniform component supplies density at orbital nodes.
For pure orbital density, zero-density proposals are rejected and initialization
must find positive support within 128 attempts. No alternate orbital weighting
or envelope proposal is selected by this parameter.
The proposal uses a fixed configured particle reference, broadcast from rank 0
before numerical normalization. This keeps its target and normalization identical
across MPI ranks even when their physical walkers differ. Measured orbitals and
wavefunction ratios always use the actual walker. Warmup occurs once when a
crowd's chain starts. ``warmup=0`` is supported; clones own separate initialized
reference sets and chains, and block resets retain the chain. Source particle
sets and orbital parameters must remain fixed during a run; reconstruct the
estimator after changing them. Changes to known source geometry, spins, species
attributes, twist or boundary axes are diagnosed. Arbitrary SPO implementations
must obey the same fixed-parameter contract.

Source/construction information determines orbital normalization by default,
without spatial norm integration or user assertions. Set
``normalization=numerical`` to replace the source factors, or
``check_normalization=yes`` to check them independently. Numerical operations
require an explicitly defined cell; see "Batched 1RDM orbital normalization"
below for convergence controls and finite-window limitations. The old
``normalized`` and ``volume_normed`` controls are deprecated and soon to be
removed; they do not impose an additional volume scale. Spinors use the
normalized spin measure ``ds/(2*pi)``.

Dense output uses ``species/i/value[block,row,column]``. Complex measurements
add a final axis of length two, including cases that use a real trial build and
a complex measurement basis. A requested ``species_summed=yes`` writes the
shared-basis matrix under ``sum/value``. In ``output_metadata``,
``matrix_convention="direct"`` identifies the stored row ``a`` and column ``b``
accumulator ``conj(phi_a(x))*(Psi_i(x)/Psi)*weight(x)*phi_b(r_i)``.

Metadata records the SPO lists and normalization factors per channel. The
integration domain, measure, and sampling type (``integrator``) are common to
the instance. Density sampling also records its proposal and the fixed
rank-zero target/source reference configuration in ``proposal_reference``.
Continuation assumes the selected basis is unchanged. An incompatible output
shape, version or matrix convention requires a new series.

Nexus inputs use ``onebodydensitymatrices(...,species_bases=[
density_matrix_basis(species='u',sposets='spo_up'),
density_matrix_basis(species='d',sposets='spo_down')])`` for the native child
form. A shared ``basis=['spo_up','spo_virtual']`` remains supported. Batched
generation preserves supplied SPO names and named instances, while an SPO
object can still request construction of an additional basis set. For batched EnergyDensity, use ``energydensity(...,grid=[20,20,20])`` or
supply ``dr`` and the applicable cell geometry. Generated native XML is round-trip tested against the C++ parsers.

Energy density estimator
~~~~~~~~~~~~~~~~~~~~~~~~

An energy density operator, :math:`\hat{\mathcal{E}}_r`, satisfies

.. math::
  :label: eq38

  \int dr \hat{\mathcal{E}}_r = \hat{H},

where the integral is over all space and :math:`\hat{H}` is the
Hamiltonian. In QMCPACK, the energy density is split into kinetic and potential
components

.. math::
  :label: eq39

  \hat{\mathcal{E}}_r = \hat{\mathcal{T}}_r + \hat{\mathcal{V}}_r\:,

with each component given by

.. math::
  :label: eq40

  \begin{aligned}
      \hat{\mathcal{T}}_r &=  \frac{1}{2}\sum_i\delta(r-r_i)\hat{p}_i^2 \\
      \hat{\mathcal{V}}_r &=  \sum_{i<j}\frac{\delta(r-r_i)+\delta(r-r_j)}{2}\hat{v}^{ee}(r_i,r_j)
                 + \sum_{i\ell}\frac{\delta(r-r_i)+\delta(r-\tilde{r}_\ell)}{2}\hat{v}^{eI}(r_i,\tilde{r}_\ell) \nonumber\\
       &\qquad   + \sum_{\ell< m}\frac{\delta(r-\tilde{r}_\ell)+\delta(r-\tilde{r}_m)}{2}\hat{v}^{II}(\tilde{r}_\ell,\tilde{r}_m)\:.\nonumber\end{aligned}

Here, :math:`r_i` and :math:`\tilde{r}_\ell` represent electron and ion
positions, respectively; :math:`\hat{p}_i` is a single electron momentum
operator; and :math:`\hat{v}^{ee}(r_i,r_j)`,
:math:`\hat{v}^{eI}(r_i,\tilde{r}_\ell)`, and
:math:`\hat{v}^{II}(\tilde{r}_\ell,\tilde{r}_m)` are the
electron-electron, electron-ion, and ion-ion pair potential operators
(including nonlocal pseudopotentials, if present). This form of the
energy density is size consistent; that is, the partially integrated
energy density operators of well-separated atoms gives the isolated
Hamiltonians of the respective atoms. For periodic systems with
twist-averaged boundary conditions, the energy density is formally
correct only for either a set of supercell k-points that correspond to
real-valued wavefunctions or a k-point set that has inversion symmetry
around a k-point having a real-valued wavefunction. For more information
about the energy density, see :cite:`Krogel2013`.

In QMCPACK, the energy density can be accumulated on piecewise uniform 3D grids in generalized Cartesian, cylindrical, or spherical coordinates.  The energy density integrated within Voronoi volumes centered on ion positions is also available.  The total particle number density is also accumulated on the same grids by the energy density estimator for convenience so that related quantities, such as the regional energy per particle, can be computed easily.

``estimator type=EnergyDensity`` element:

  +------------------+---------------------------------+
  | parent elements: | ``hamiltonian, qmc``            |
  +------------------+---------------------------------+
  | child elements:  | ``reference_points, spacegrid`` |
  +------------------+---------------------------------+

attributes:

  +----------------------------+--------------+----------------------+-------------+----------------------------------------------+
  | **Name**                   | **Datatype** | **Values**           | **Default** | **Description**                              |
  +============================+==============+======================+=============+==============================================+
  | ``type``:math:`^r`         | text         | **EnergyDensity**    |             | Must be EnergyDensity                        |
  +----------------------------+--------------+----------------------+-------------+----------------------------------------------+
  | ``name``:math:`^r`         | text         | *anything*           |             | Unique name for estimator                    |
  +----------------------------+--------------+----------------------+-------------+----------------------------------------------+
  | ``dynamic``:math:`^r`      | text         | ``particleset.name`` |             | Identify electrons                           |
  +----------------------------+--------------+----------------------+-------------+----------------------------------------------+
  | ``static``:math:`^o`       | text         | ``particleset.name`` |             | Identify ions                                |
  +----------------------------+--------------+----------------------+-------------+----------------------------------------------+
  | ``ion_points``:math:`^o`   | text         | yes/no               |  no         | Separate ion energy density onto point field |
  +----------------------------+--------------+----------------------+-------------+----------------------------------------------+

Additional information:

-  ``name:`` Must be unique. A dataset with blocked statistical data for
   the energy density will appear in the ``stat.h5`` files labeled as
   ``name``.
- **Important:** in order for the estimator to work, a traces XML input element (<traces array="yes" write="no"/>) must appear following the <qmcsystem/> element and prior to any <qmc/> element.

.. code-block:: xml
  :caption: Energy density estimator accumulated on a :math:`20 \times  10 \times 10` grid over the simulation cell.
  :name: Listing 34

  <estimator type="EnergyDensity" name="EDcell" dynamic="e" static="ion0">
     <spacegrid coord="cartesian">
       <origin p1="zero"/>
       <axis p1="a1" scale=".5" label="x" grid="-1 (.05) 1"/>
       <axis p1="a2" scale=".5" label="y" grid="-1 (.1) 1"/>
       <axis p1="a3" scale=".5" label="z" grid="-1 (.1) 1"/>
     </spacegrid>
  </estimator>

.. code-block:: xml
  :caption: Energy density estimator accumulated within spheres of radius 6.9 Bohr centered on the first and second atoms in the ion0 particleset.
  :name: Listing 35

  <estimator type="EnergyDensity" name="EDatom" dynamic="e" static="ion0">
    <reference_points coord="cartesian">
      r1 1 0 0
      r2 0 1 0
      r3 0 0 1
    </reference_points>
    <spacegrid coord="spherical">
      <origin p1="ion01"/>
      <axis p1="r1" scale="6.9" label="r"     grid="0 1"/>
      <axis p1="r2" scale="6.9" label="phi"   grid="0 1"/>
      <axis p1="r3" scale="6.9" label="theta" grid="0 1"/>
    </spacegrid>
    <spacegrid coord="spherical">
      <origin p1="ion02"/>
      <axis p1="r1" scale="6.9" label="r"     grid="0 1"/>
      <axis p1="r2" scale="6.9" label="phi"   grid="0 1"/>
      <axis p1="r3" scale="6.9" label="theta" grid="0 1"/>
    </spacegrid>
  </estimator>

.. code-block:: xml
  :caption: Energy density estimator accumulated within Voronoi polyhedra centered on the ions.
  :name: Listing 36

  <estimator type="EnergyDensity" name="EDvoronoi" dynamic="e" static="ion0">
    <spacegrid coord="voronoi"/>
  </estimator>

The ``<reference_points/>`` element provides a set of points for later
use in specifying the origin and coordinate axes needed to construct a
spatial histogramming grid. Several reference points on the surface of
the simulation cell (see :numref:`table8`), as well as the
positions of the ions (see the ``energydensity.static`` attribute), are
made available by default. The reference points can be used, for
example, to construct a cylindrical grid along a bond with the origin on
the bond center.

  ``reference_points`` element:

    +------------------+---------------------------------+
    | parent elements: | ``estimator type=EnergyDensity``|
    +------------------+---------------------------------+
    | child elements:  | *None*                          |
    +------------------+---------------------------------+

  attributes:

    +----------------------+--------------+----------------+-------------+---------------------------+
    | **Name**             | **Datatype** | **Values**     | **Default** | **Description**           |
    +======================+==============+================+=============+===========================+
    | ``coord``:math:`^r`  | text         | Cartesian/cell |             | Specify coordinate system |
    +----------------------+--------------+----------------+-------------+---------------------------+

  body text: The body text is a line formatted list of points with labels

Additional information:

-  ``coord:`` If ``coord=cartesian``, labeled points are in Cartesian
   (x,y,z) format in units of Bohr. If ``coord=cell``, then labeled
   points are in units of the simulation cell axes.

-  ``body text:`` The list of points provided in the body text are line
   formatted, with four entries per line (*label* *coor1* *coor2*
   *coor3*). A set of points referenced to the simulation cell is
   available by default (see :numref:`table8`). If
   ``energydensity.static`` is provided, the location of each individual
   ion is also available (e.g., if ``energydensity.static=ion0``, then
   the location of the first atom is available with label ion01, the
   second with ion02, etc.). All points can be used by label when
   constructing spatial histogramming grids (see the following
   ``spacegrid`` element) used to collect energy densities.

.. _table8:
.. table::

     ========= ======================== =================
     ``label`` ``point``                ``description``
     ========= ======================== =================
     ``zero``  0 0 0                    Cell center
     ``a1``    :math:`a_1`              Cell axis 1
     ``a2``    :math:`a_2`              Cell axis 2
     ``a3``    :math:`a_3`              Cell axis 3
     ``f1p``   :math:`a_1`/2            Cell face 1+
     ``f1m``   -:math:`a_1`/2           Cell face 1-
     ``f2p``   :math:`a_2`/2            Cell face 2+
     ``f2m``   -:math:`a_2`/2           Cell face 2-
     ``f3p``   :math:`a_3`/2            Cell face 3+
     ``f3m``   -:math:`a_3`/2           Cell face 3-
     ``cppp``  :math:`(a_1+a_2+a_3)/2`  Cell corner +,+,+
     ``cppm``  :math:`(a_1+a_2-a_3)/2`  Cell corner +,+,-
     ``cpmp``  :math:`(a_1-a_2+a_3)/2`  Cell corner +,-,+
     ``cmpp``  :math:`(-a_1+a_2+a_3)/2` Cell corner -,+,+
     ``cpmm``  :math:`(a_1-a_2-a_3)/2`  Cell corner +,-,-
     ``cmpm``  :math:`(-a_1+a_2-a_3)/2` Cell corner -,+,-
     ``cmmp``  :math:`(-a_1-a_2+a_3)/2` Cell corner -,-,+
     ``cmmm``  :math:`(-a_1-a_2-a_3)/2` Cell corner -,-,-
     ========= ======================== =================

.. centered:: Table 8 Reference points available by default. Vectors :math:`a_1`, :math:`a_2`, and :math:`a_3` refer to the simulation cell axes. The representation of the cell is centered around ``zero``.

The ``<spacegrid/>`` element is used to specify a spatial histogramming
grid for the energy density. Grids are constructed based on a set of,
potentially nonorthogonal, user-provided coordinate axes. The axes are
based on information available from ``reference_points``. Voronoi grids
are based only on nearest neighbor distances between electrons and ions.
Any number of space grids can be provided to a single energy density
estimator.

``spacegrid`` element:

  +------------------+---------------------------------+
  | parent elements: | ``estimator type=EnergyDensity``|
  +------------------+---------------------------------+
  | child elements:  | ``origin, axis``                |
  +------------------+---------------------------------+

attributes:

  +----------------------+--------------+--------------+-------------+---------------------------+
  | **Name**             | **Datatype** | **Values**   | **Default** | **Description**           |
  +======================+==============+==============+=============+===========================+
  | ``coord``:math:`^r`  | text         | Cartesian    |             | Specify coordinate system |
  +----------------------+--------------+--------------+-------------+---------------------------+
  |                      |              | cylindrical  |             |                           |
  +----------------------+--------------+--------------+-------------+---------------------------+
  |                      |              | spherical    |             |                           |
  +----------------------+--------------+--------------+-------------+---------------------------+
  |                      |              | Voronoi      |             |                           |
  +----------------------+--------------+--------------+-------------+---------------------------+

The ``<origin/>`` element gives the location of the origin for a
non-Voronoi grid.

Additional information:

-  ``p1/p2/fraction:`` The location of the origin is set to
   ``p1+fraction*(p2-p1)``. If only ``p1`` is provided, the origin is at
   ``p1``.

``origin`` element:

  +------------------+---------------------------------+
  | parent elements: | ``spacegrid``                   |
  +------------------+---------------------------------+
  | child elements:  | *None*                          |
  +------------------+---------------------------------+

attributes:

  +-------------------------+--------------+----------------------------+-------------+------------------------+
  | **Name**                | **Datatype** | **Values**                 | **Default** | **Description**        |
  +=========================+==============+============================+=============+========================+
  | ``p1``:math:`^r`        | text         | ``reference_point.label``  |             | Select end point       |
  +-------------------------+--------------+----------------------------+-------------+------------------------+
  | ``p2``:math:`^o`        | text         | ``reference_point.label``  |             | Select end point       |
  +-------------------------+--------------+----------------------------+-------------+------------------------+
  | ``fraction``:math:`^o`  | real         |                            | 0           | Interpolation fraction |
  +-------------------------+--------------+----------------------------+-------------+------------------------+

The ``<axis/>`` element represents a coordinate axis used to construct the, possibly curved, coordinate system for the histogramming grid.  Three ``<axis/>`` elements must be provided to a non-Voronoi ``<spacegrid/>`` element.

``axis`` element:

  +------------------+---------------------------------+
  | parent elements: | ``spacegrid``                   |
  +------------------+---------------------------------+
  | child elements:  | *None*                          |
  +------------------+---------------------------------+

attributes:

  +----------------------+--------------+----------------------------+-------------+------------------------+
  | **Name**             | **Datatype** | **Values**                 | **Default** | **Description**        |
  +======================+==============+============================+=============+========================+
  | ``label``:math:`^r`  | text         | *See below*                |             | Axis/dimension label   |
  +----------------------+--------------+----------------------------+-------------+------------------------+
  | ``grid``:math:`^r`   | text         |                            | "0 1"       | Grid ranges/intervals  |
  +----------------------+--------------+----------------------------+-------------+------------------------+
  | ``p1``:math:`^r`     | text         | ``reference_point.label``  |             | Select end point       |
  +----------------------+--------------+----------------------------+-------------+------------------------+
  | ``p2``:math:`^o`     | text         | ``reference_point.label``  |             | Select end point       |
  +----------------------+--------------+----------------------------+-------------+------------------------+
  | ``scale``:math:`^o`  | real         |                            |             | Interpolation fraction |
  +----------------------+--------------+----------------------------+-------------+------------------------+

Additional information:

-  ``label:`` The allowed set of axis labels depends on the coordinate
   system (i.e., ``spacegrid.coord``). Labels are ``x/y/z`` for
   ``coord=cartesian``, ``r/phi/z`` for ``coord=cylindrical``,
   ``r/phi/theta`` for ``coord=spherical``.

-  ``p1/p2/scale:`` The axis vector is set to ``p1+scale*(p2-p1)``. If
   only ``p1`` is provided, the axis vector is ``p1``.

-  ``grid:`` The grid specifies the histogram grid along the direction
   specified by ``label``. The allowed grid points fall in the range
   [-1,1] for ``label=x/y/z`` or [0,1] for ``r/phi/theta``. A grid of 10
   evenly spaced points between 0 and 1 can be requested equivalently by
   ``grid="0 (0.1) 1"`` or ``grid="0 (10) 1."`` Piecewise uniform grids
   covering portions of the range are supported, e.g.,
   ``grid="-0.7 (10) 0.0 (20) 0.5."``

-  Note that ``grid`` specifies the histogram grid along the (curved)
   coordinate given by ``label``. The axis specified by ``p1/p2/scale``
   does not correspond one-to-one with ``label`` unless ``label=x/y/z``,
   but the full set of axes provided defines the (sheared) space on top
   of which the curved (e.g., spherical) coordinate system is built.

One body density matrix
~~~~~~~~~~~~~~~~~~~~~~~

The N-body density matrix in DMC is
:math:`\hat{\rho}_N=\left|{\Psi_{T}}\rangle{}\langle{\Psi_{FN}}\right|` (for VMC,
substitute :math:`\Psi_T` for :math:`\Psi_{FN}`). The one body reduced
density matrix (1RDM) is obtained by tracing out all particle
coordinates but one:

.. math::
  :label: eq41

  \hat{n}_1 = \sum_nTr_{R_n}\left|{\Psi_{T}}\rangle{}\langle{\Psi_{FN}}\right|

In this formula, the sum is over all electron indices and
:math:`Tr_{R_n}(*)\equiv\int dR_n\langle{R_n}\left|{*}\right|{R_n}\rangle` with
:math:`R_n=[r_1,...,r_{n-1},r_{n+1},...,r_N]`. When the sum is
restricted over spin-up or spin-down electrons, one obtains a density
matrix for each spin species. The 1RDM computed by is partitioned in
this way.

In real space, the matrix elements of the 1RDM are

.. math::
  :label: eq42

  \begin{aligned}
     n_1(r,r') &= \langle{r}\left|{\hat{n}_1}\right|{r'}\rangle = \sum_n\int dR_n \Psi_T(r,R_n)\Psi_{FN}^*(r',R_n)\:. \end{aligned}

A more efficient and compact representation of the 1RDM is obtained by
expanding in the SPOs obtained from a Hartree-Fock or DFT calculation,
:math:`\{\phi_i\}`:

.. math::
  :label: eq43

  n_1(i,j) &= \langle{\phi_i}\left|{\hat{n}_1}\right|{\phi_j}\rangle \nonumber \\
           &= \int dR \Psi_{FN}^*(R)\Psi_{T}(R) \sum_n\int dr'_n \frac{\Psi_T(r_n',R_n)}{\Psi_T(r_n,R_n)}\phi_i(r_n')^* \phi_j(r_n)\:.

The integration over :math:`r'` in :eq:`eq43` is inefficient when one is also interested in obtaining matrices involving energetic quantities, such as the energy density matrix of :cite:`Krogel2014` or the related (and more well known) generalized Fock matrix.  For this reason, an approximation is introduced as follows:

.. math::
  :label: eq44

  \begin{aligned}
      n_1(i,j) \approx \int dR \Psi_{FN}(R)^*\Psi_T(R)  \sum_n \int dr_n' \frac{\Psi_T(r_n',R_n)^*}{\Psi_T(r_n,R_n)^*}\phi_i(r_n)^* \phi_j(r_n')\:. \end{aligned}

For VMC, FN-DMC, FP-DMC, and RN-DMC this formula represents an exact
sampling of the 1RDM corresponding to :math:`\hat{\rho}_N^\dagger` (see
appendix A of :cite:`Krogel2014` for more detail).

``estimtor type=dm1b`` element:

  +------------------+----------------------+
  | parent elements: | ``hamiltonian, qmc`` |
  +------------------+----------------------+
  | child elements:  | *None*               |
  +------------------+----------------------+

attributes:

  +---------------------+--------------+------------+-------------+---------------------------+
  | **Name**            | **Datatype** | **Values** | **Default** | **Description**           |
  +=====================+==============+============+=============+===========================+
  | ``type``:math:`^r`  | text         | **dm1b**   |             | Must be dm1b              |
  +---------------------+--------------+------------+-------------+---------------------------+
  | ``name``:math:`^r`  | text         | *anything* |             | Unique name for estimator |
  +---------------------+--------------+------------+-------------+---------------------------+

parameters:

  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | **Name**                          | **Datatype**  | **Values**                    | **Default**   | **Description**           |
  +===================================+===============+===============================+===============+===========================+
  | ``basis``:math:`^r`               | text array    | sposet.name(s)                |               | Orbital basis             |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``integrator``:math:`^o`          | text          | uniform_grid uniform density  | uniform_grid  | Integration method        |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``evaluator``:math:`^o`           | text          | loop/matrix                   | loop          | Evaluation method         |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``scale``:math:`^o`               | real          | :math:`0<scale<1`             | 1.0           | Scale integration cell    |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``center``:math:`^o`              | real array(3) | *any point*                   |               | Center of cell            |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``points``:math:`^o`              | integer       | :math:`>0`                    | 10            | Grid points in each dim   |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``samples``:math:`^o`             | integer       | :math:`>0`                    | 10            | MC samples                |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``warmup``:math:`^o`              | integer       | :math:`>0`                    | 30            | MC warmup                 |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``timestep``:math:`^o`            | real          | :math:`>0`                    | 0.5           | MC time step              |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``use_drift``:math:`^o`           | boolean       | yes/no                        | no            | Use drift in VMC          |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``check_overlap``:math:`^o`       | boolean       | yes/no                        | no            | Print overlap matrix      |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``check_derivatives``:math:`^o`   | boolean       | yes/no                        | no            | Check density derivatives |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``acceptance_ratio``:math:`^o`    | boolean       | yes/no                        | no            | Print accept ratio        |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``rstats``:math:`^o`              | boolean       | yes/no                        | no            | Print spatial stats       |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``normalized``:math:`^o`          | boolean       | yes/no                        | yes           | ``basis`` comes norm'ed   |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``volume_normed``:math:`^o`       | boolean       | yes/no                        | yes           | ``basis`` norm is volume  |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+
  | ``energy_matrix``:math:`^o`       | boolean       | yes/no                        | no            | Energy density matrix     |
  +-----------------------------------+---------------+-------------------------------+---------------+---------------------------+

Additional information:

-  ``name:`` Density matrix results appear in ``stat.h5`` files labeled
   according to ``name``.

-  ``basis:`` List ``sposet.name``\ ’s. The total set of orbitals
   contained in all ``sposet``\ ’s comprises the basis (subspace) onto
   which the one body density matrix is projected. This set of orbitals
   generally includes many virtual orbitals that are not occupied in a
   single reference Slater determinant.

-  ``integrator:`` Select the method used to perform the additional
   single particle integration. Options are ``uniform_grid`` (uniform
   grid of points over the cell), ``uniform`` (uniform random sampling
   over the cell), and ``density`` (Metropolis sampling of approximate
   density, :math:`\sum_{b\in \texttt{basis}}\left|{\phi_b}\right|^2`, is not
   well tested, please check results carefully!). Depending on the
   integrator selected, different subsets of the other input parameters
   are active.

-  ``evaluator:`` Select for-loop or matrix multiply implementations.
   Matrix is preferred for speed. Both implementations should give the
   same results, but please check as this has not been exhaustively
   tested.

-  ``scale:`` Resize the simulation cell by scale for use as an
   integration volume (active for ``integrator=uniform/uniform_grid``).

-  ``center:`` Translate the integration volume to center at this point
   (active for ``integrator=uniform/ uniform_grid``). If ``center`` is
   not provided, the scaled simulation cell is used as is.

-  ``points:`` Number of grid points in each dimension for
   ``integrator=uniform_grid``. For example, ``points=10`` results in a
   uniform :math:`10 \times 10 \times 10` grid over the cell.

-  ``samples:`` Sets the number of MC samples collected for each step
   (active for ``integrator=uniform/ density``).

-  ``warmup:`` Number of warmup Metropolis steps at the start of the run
   before data collection (active for ``integrator=density``).

-  ``timestep:`` Drift-diffusion time step used in Metropolis sampling
   (active for ``integrator=density``).

-  ``use_drift:`` Enable drift in Metropolis sampling (active for
   ``integrator=density``).

-  ``check_overlap:`` Print the overlap matrix (computed via simple
   Riemann sums) to the log, then abort. Note that subsequent analysis
   based on the 1RDM is simplest if the input orbitals are orthogonal.

-  ``check_derivatives:`` Print analytic and numerical derivatives of
   the approximate (sampled) density for several sample points, then
   abort.

-  ``acceptance_ratio:`` Print the acceptance ratio of the density
   sampling to the log for each step.

-  ``rstats:`` Print statistical information about the spatial motion of
   the sampled points to the log for each step.

-  ``normalized:`` Declare whether the inputted orbitals are normalized
   or not. If ``normalized=no``, direct Riemann integration over a
   :math:`200 \times 200 \times 200` grid will be used to compute the
   normalizations before use.

-  ``volume_normed:`` Declare whether the inputted orbitals are
   normalized to the cell volume (default) or not (a norm of 1.0 is
   assumed in this case). Currently, B-spline orbitals coming from QE
   and HEG planewave orbitals native to QMCPACK are known to be volume
   normalized.

-  ``energy_matrix:`` Accumulate the one body reduced energy density
   matrix, and write it to ``stat.h5``. This matrix is not covered in
   any detail here; the interested reader is referred to
   :cite:`Krogel2014`.

.. code-block:: xml
  :caption: One body density matrix with uniform grid integration.
  :name: Listing 37

  <estimator type="dm1b" name="DensityMatrices">
    <parameter name="basis"        >  spo_u spo_uv  </parameter>
    <parameter name="evaluator"    >  matrix        </parameter>
    <parameter name="integrator"   >  uniform_grid  </parameter>
    <parameter name="points"       >  4             </parameter>
    <parameter name="scale"        >  1.0           </parameter>
    <parameter name="center"       >  0 0 0         </parameter>
  </estimator>

.. code-block:: xml
  :caption: One body density matrix with uniform sampling.
  :name: Listing 38

  <estimator type="dm1b" name="DensityMatrices">
    <parameter name="basis"        >  spo_u spo_uv  </parameter>
    <parameter name="evaluator"    >  matrix        </parameter>
    <parameter name="integrator"   >  uniform       </parameter>
    <parameter name="samples"      >  64            </parameter>
    <parameter name="scale"        >  1.0           </parameter>
    <parameter name="center"       >  0 0 0         </parameter>
  </estimator>

.. code-block:: xml
  :caption: One body density matrix with density sampling.
  :name: Listing 39

  <estimator type="dm1b" name="DensityMatrices">
    <parameter name="basis"        >  spo_u spo_uv  </parameter>
    <parameter name="evaluator"    >  matrix        </parameter>
    <parameter name="integrator"   >  density       </parameter>
    <parameter name="samples"      >  64            </parameter>
    <parameter name="timestep"     >  0.5           </parameter>
    <parameter name="use_drift"    >  no            </parameter>
  </estimator>

.. code-block:: xml
  :caption: Example ``sposet`` initialization for density matrix use.  Occupied and virtual orbital sets are created separately, then joined (``basis="spo_u spo_uv"``).
  :name: Listing 40

  <sposet_builder type="bspline" href="../dft/pwscf_output/pwscf.pwscf.h5" tilematrix="1 0 0 0 1 0 0 0 1" meshfactor="1.0" gpu="no" precision="single">
    <sposet type="bspline" name="spo_u"  group="0" size="4"/>
    <sposet type="bspline" name="spo_d"  group="0" size="2"/>
    <sposet type="bspline" name="spo_uv" group="0" index_min="4" index_max="10"/>
  </sposet_builder>

.. code-block:: xml
  :caption: Example ``sposet`` initialization for density matrix use. Density matrix orbital basis created separately (``basis="dm_basis"``).
  :name: Listing 41

  <sposet_builder type="bspline" href="../dft/pwscf_output/pwscf.pwscf.h5" tilematrix="1 0 0 0 1 0 0 0 1" meshfactor="1.0" gpu="no" precision="single">
    <sposet type="bspline" name="spo_u"  group="0" size="4"/>
    <sposet type="bspline" name="spo_d"  group="0" size="2"/>
    <sposet type="bspline" name="dm_basis" size="50" spindataset="0"/>
  </sposet_builder>

.. _ccz-force-est:

Chiesa-Ceperley-Zhang Force Estimators
--------------------------------------
All force estimators implemented in QMCPACK are invoked with ``type="Force"``.
The ``mode`` determines the specific estimator to be used.  Currently,
QMCPACK supports Chiesa-Ceperley-Zhang (CCZ) all-electron and
Assaraf-Caffarel Zero-Variance Zero-Bias (AC) force estimators.  We'll discuss
the CCZ estimator in this section, and the AC estimator in the following section.

Without loss of generality, the CCZ estimator for the z-component of the
force on an ion centered at the origin is given by the following
expression:

.. math::
  :label: eq45

  F_z = -Z \sum_{i=1}^{N_e}\frac{z_i}{r_i^3}[\theta(r_i-\mathcal{R}) + \theta(\mathcal{R}-r_i)\sum_{\ell=1}^{M}c_\ell r_i^\ell]\:.

Z is the ionic charge, :math:`M` is the degree of the smoothing
polynomial, :math:`\mathcal{R}` is a real-space cutoff of the sphere
within which the bare-force estimator is smoothed, and :math:`c_\ell`
are predetermined coefficients. These coefficients are chosen to
minimize the weighted mean square error between the bare force estimate
and the s-wave filtered estimator. Specifically,

.. math::
  :label: eq46

  \chi^2 = \int_0^\mathcal{R}dr\,r^m\,[f_z(r) - \tilde{f}_z(r)]^2\:.

Here, :math:`m` is the weighting exponent, :math:`f_z(r)` is the
unfiltered radial force density for the z force component, and
:math:`\tilde{f}_z(r)` is the smoothed polynomial function for the same
force density.

Currently, open and periodic boundary conditions are
supported but for all-electron calculations only.

The reader is invited to refer to the original paper for
a more thorough explanation of the methodology, but with the notation in
hand, QMCPACK takes the following parameters.

``estimator type=Force`` element:

  +------------------+----------------------+
  | parent elements: | ``hamiltonian, qmc`` |
  +------------------+----------------------+
  | child elements:  | ``parameter``        |
  +------------------+----------------------+

  attributes:

    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | **Name**                 | **Datatype** | **Values**      | **Default** | **Description**                                              |
    +==========================+==============+=================+=============+==============================================================+
    | ``mode``:math:`^o`       | text         | *See above*     | bare        | Select estimator type                                        |
    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``lrmethod``:math:`^o`   | text         | ewald or srcoul | ewald       | Select long-range potential breakup method                   |
    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``type``:math:`^r`       | text         | Force           |             | Must be "Force"                                              |
    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``name``:math:`^o`       | text         | *Anything*      | ForceBase   | Unique name for this estimator                               |
    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``pbc``:math:`^o`        | boolean      | yes/no          | yes         | Using periodic BCs or not                                    |
    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``addionion``:math:`^o`  | boolean      | yes/no          | no          | Add the ion-ion force contribution to output force estimate  |
    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+

  parameters:

    +--------------------------+--------------+------------+-------------+----------------------------------------------------------+
    | **Name**                 | **Datatype** | **Values** | **Default** | **Description**                                          |
    +==========================+==============+============+=============+==========================================================+
    | ``rcut``:math:`^o`       | real         | :math:`>0` | 1.0         | Real-space cutoff :math:`\mathcal{R}` in bohr            |
    +--------------------------+--------------+------------+-------------+----------------------------------------------------------+
    | ``nbasis``:math:`^o`     | integer      | :math:`>0` | 2           | Degree of smoothing polynomial :math:`M`                 |
    +--------------------------+--------------+------------+-------------+----------------------------------------------------------+
    | ``weightexp``:math:`^o`  | integer      | :math:`>0` | 2           | :math:`\chi^2` weighting exponent :math`m`               |
    +--------------------------+--------------+------------+-------------+----------------------------------------------------------+

Additional information:

-  **Naming Convention**: The unique identifier ``name`` is appended
   with ``name_X_Y`` in the ``scalar.dat`` file, where ``X`` is the ion
   ID number and ``Y`` is the component ID (an integer with x=0, y=1,
   z=2). All force components for all ions are computed and dumped to
   the ``scalar.dat`` file.

-  **Long-range breakup**: With periodic boundary conditions, it is
   important to converge the lattice sum when calculating Coulomb
   contribution to the forces. As a quick test, increase the
   ``LR_dim_cutoff`` parameter until ion-ion forces are converged. The
   Ewald method converges more slowly than optimized method, but the
   optimized method can break down in edge cases, e.g., too large
   ``LR_dim_cutoff``.

-  **Miscellaneous**: Usually, the default choice of ``weightexp`` is
   sufficient. Different combinations of ``rcut`` and ``nbasis`` should
   be tested though to minimize variance and bias. There is, of course,
   a tradeoff, with larger ``nbasis`` and smaller ``rcut`` leading to
   smaller biases and larger variances.

The following is an example use case.

.. code-block:: xml

  <simulationcell>
    ...
    <parameter name="LR_handler">  opt_breakup_original  </parameter>
    <parameter name="LR_dim_cutoff">  20  </parameter>
  </simulationcell>
  <hamiltonian>
    <estimator name="F" type="Force" mode="cep" addionion="yes">
      <parameter name="rcut">0.1</parameter>
      <parameter name="nbasis">4</parameter>
      <parameter name="weightexp">2</parameter>
    </estimator>
  </hamiltonian>

.. _ac-force-est:

Assaraf-Caffarel Force Estimators
---------------------------------
***WARNING:  The following estimator formally has infinite variance.  You MUST do something
to mitigate this in postprocessing or during the run before publishing.***


QMCPACK has an implementation of force estimation using the Assaraf-Caffarel
Zero-Variance Zero-Bias method :cite:`Tiihonen2021`.  This has the desirable
property that as the trial wave function and trial wave function derivative
become exact, the estimator itself becomes an exact estimate of the force
and the variance of the estimator goes to zero -- much like the local energy.
In practice, the estimator is usually significantly more accurate and has much
lower variance than the bare Hellman-Feynman estimator.

Currently, this is the only recommended way
to estimate forces for systems with non-local pseudopotentials.


The zero-variance, zero-bias force estimator is given by the following
expression:

.. math::
  :label: eq 47

  \mathbf{F}^{ZVZB}_I = \mathbf{F}^{ZV}_I+\mathbf{F}^{ZB}_I = -\nabla_I E_L(\mathbf{R}) - 2 \left( E_L(\mathbf{R})-\langle E_L \rangle \right) \nabla_I \ln \Psi_T \:.

The first term is the zero-variance force estimator, given by the following.

.. math::
  :label: eq 48

  \mathbf{F}^{ZV}_I = -\nabla_I E_L(\mathbf{R}) = \frac{-\left(\nabla_I \hat{H}\right) \Psi_T}{\Psi_T} - \frac{\left(\hat{H} - E_L\right)\nabla_I \Psi_T}{\Psi_T}\:.

The first term is the bare "Hellman-Feynman" term (denoted "hf" in output), and the second is
a fluctuation cancelling zero-variance term (called "pulay" in output).  This splitting allows the
user to investigate the individual contributions to the force estimator, but we recommend always
adding "hf" and "pulay" terms unless there is a compelling reason to do otherwise.


The second term is the "zero-bias" term:

.. math::
  :label: eq 49

  \mathbf{F}^{ZB}_I = - 2 \left( E_L(\mathbf{R})-\langle E_L \rangle \right) \nabla_I \ln \Psi_T \:.

Because knowledge of :math:`\langle E_L \rangle` is needed to compute the zero-bias term, QMCPACK returns
:math:`E_L(\mathbf{R}) \ln \Psi_T` (called "Ewfngrad" in output), and :math:`\ln \Psi_T`
(called "wfngrad" in output), which in conjunction with the local energy, allows one to construct the
zero-bias term in post-processing.

There is an initial implementation of space-warp variance reduction that is accessible to the
end-user, subject to the caveat that evaluation of these terms is currently slow (derivatives of local
energy are computed with finite differences, rather than analytically).  If the space-warp option
is enabled, the following term is added to the zero-variance force estimator:

.. math::
  :label: eq 50

  \mathbf{F}^{ZV-SW}_I = - \sum_{i=1}^{N_e} \omega_I(\mathbf{r}_i) \nabla_i E_L \:.

The variance reduction with this term is observed to be rather large.  A faster, more efficient
implementation of this term will be available in a future QMCPACK release.

The following term is added to the wave function gradient:

.. math::
  :label: eq 51

  [\nabla_I \ln \Psi_T ]_{SW} = \sum_{i=1}^{N_e} \omega_I(\mathbf{r}_i) \nabla_i \ln \Psi_T + \frac{1}{2} \nabla_i\omega_I(\mathbf{r}_i) \:.

Currently, there is only one choice for damping function :math:`\omega_I(\mathbf{r})`.  This is given by:

.. math::
  :label: eq 52

  \omega_I(\mathbf{r}) = \frac{F(|\mathbf{r}-\mathbf{R}_I|)}{\sum_I F(|\mathbf{r}-\mathbf{R}_I|)} \:.

We use :math:`F(r)=r^{-4}` for the real space damping.

Finally, the estimator provides two methods to evaluate the necessary derivatives of the wave function and Hamiltonian.
The first is a straightforward analytic differentiation of all required terms.  While mathematically transparent,
this algorithm has poor scaling with system size.  The second utilizes the fast-derivative algorithm of Assaraf, Moroni,
and Filippi :cite:`Filippi2016`, which has a smaller computational prefactor and at least an O(N) speed-up over the legacy implementation.
Both of these methods are accessible with appropriate flags.

``estimator type=Force`` element:

  +------------------+----------------------+
  | parent elements: | ``hamiltonian, qmc`` |
  +------------------+----------------------+
  | child elements:  |  none                |
  +------------------+----------------------+

  attributes:

    +--------------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | **Name**                       | **Datatype** | **Values**      | **Default** | **Description**                                              |
    +================================+==============+=================+=============+==============================================================+
    | ``mode``:math:`^o`             | text         | acforce         |             | Required to use ACForce estimator                            |
    +--------------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``type``:math:`^r`             | text         | Force           |             | Must be "Force"                                              |
    +--------------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``name``:math:`^o`             | text         | *Anything*      | ForceBase   | Unique name for this estimator                               |
    +--------------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``epsilon``:math:`^o`          | real         | :math:`>=0`     | 0           | Epsilon parameter for Pathak-Wagner regularizer.             |
    +--------------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``spacewarp``:math:`^o`        | text         | yes/no          | no          | Add space-warp variance reduction terms                      |
    +--------------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``fast_derivatives``:math:`^o` | text         | yes/no          | no          | Use Filippi fast derivative algorithm                        |
    +--------------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+


Additional information:

-  **Naming Convention**: The unique identifier ``name`` is appended
   with a term label ( ``hf``, ``pulay``, ``Ewfngrad``, or ``wfgrad``)
   ``name_term_X_Y`` in the ``scalar.dat`` file, where ``X`` is the ion
   ID number and ``Y`` is the component ID (an integer with x=0, y=1,
   z=2). All force components for all ions are computed and dumped to
   the ``scalar.dat`` file.

-  **Note**: The fast force algorithm returns the total derivative of the
   local energy, and does not make the split between "Hellman-Feynman" and
   zero-variance terms like the legacy force implementation does.  As such,
   expect ``name_pulay_X_Y`` to be zero if ``fast_derivatives="yes"``.
   However, this will be identical to the sum of Hellman-Feynman and
   zero-variance terms in the legacy implementation.


The following is an example use case.

.. code-block:: xml

  <hamiltonian>
    <estimator name="F" type="Force" mode="acforce" fast_derivatives="yes" spacewarp="no"/>
  </hamiltonian>

.. _ac-stress-est:

Assaraf-Caffarel Stress Estimator
---------------------------------
***WARNING:  Like the Assaraf-Caffarel force estimator, the following estimator formally has infinite variance
when the wave function has nodes.  Use the regularization below, or mitigate this in postprocessing, before publishing.***

QMCPACK can estimate the strain derivative of the total energy, and hence the stress tensor, with the
Assaraf-Caffarel Zero-Variance Zero-Bias (ZVZB) method :cite:`Tiihonen2021`, in the same way that the
:ref:`force estimator <ac-force-est>` estimates ionic forces.  For a homogeneous strain
:math:`\epsilon_{\mu\nu}` of the simulation cell, with all electron and ion positions strained with it, the
estimator is

.. math::
  :label: eq ac-stress

  \frac{dE}{d\epsilon_{\mu\nu}} = \left\langle \frac{d E_L}{d\epsilon_{\mu\nu}} \right\rangle
  + 2 \left( \left\langle E_L \frac{d \ln \Psi_T}{d\epsilon_{\mu\nu}} \right\rangle
  - \langle E_L \rangle \left\langle \frac{d \ln \Psi_T}{d\epsilon_{\mu\nu}} \right\rangle \right) \:.

.. math::
  :label: eq ac-stress-tensor

  \sigma_{\mu\nu} = -\frac{1}{\Omega} \frac{dE}{d\epsilon_{\mu\nu}} \:,

where :math:`\Omega` is the cell volume.

Strain convention: component :math:`(\mu,\nu)` maps every position as :math:`r'_\nu = r_\nu + \epsilon\, r_\mu`.  The
orbitals are strained with the cell (:math:`\phi_\epsilon(\mathbf{r}') = \phi(\mathbf{r})`, so the explicit strain
derivative of an orbital value vanishes and its gradient transforms as
:math:`\partial_\epsilon (\partial_\lambda \phi) = -\delta_{\lambda\mu}\partial_\nu \phi`); the Jastrow factors keep
their functional form in absolute distances.  The estimator does not enforce orbital normalization under strain.

``estimator type=Force`` element:

  +------------------+----------------------+
  | parent elements: | ``hamiltonian``      |
  +------------------+----------------------+
  | child elements:  |  none                |
  +------------------+----------------------+

  attributes:

    +--------------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | **Name**                       | **Datatype** | **Values**      | **Default** | **Description**                                              |
    +================================+==============+=================+=============+==============================================================+
    | ``mode``:math:`^r`             | text         | acstress        |             | Required to use the ACStress estimator                       |
    +--------------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``type``:math:`^r`             | text         | Force           |             | Must be "Force"                                              |
    +--------------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``name``:math:`^o`             | text         | *Anything*      |             | Unique name for this estimator                               |
    +--------------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``epsilon``:math:`^o`          | real         | :math:`>=0`     | 0           | Epsilon parameter for the Pathak-Wagner regularizer.         |
    +--------------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+

Additional information:

-  **Requirements**: The estimator uses the fast-derivative algorithm only.  It requires

   * a periodic system with the Ewald long-range handler, ``<parameter name="LR_handler">ewald</parameter>`` in
     ``simulationcell`` (the default optimized breakup does not support derivatives),
   * a wave function made of one Slater determinant per spin and Jastrow factors with strain derivatives
     (one-body and two-body B-spline Jastrow factors and the polynomial three-body ``eeI`` Jastrow factor); other
     Jastrow types and multideterminant wave functions are not supported,
   * non-local pseudopotentials with ``algorithm="batched"``.

   It has been validated in builds with complex wave functions (``QMC_COMPLEX=ON``) and full precision.

-  **Regularization**: ``epsilon`` multiplies all reported quantities by the Pathak-Wagner regularization function
   evaluated with :math:`|\nabla \ln \Psi_T|`, exactly as for the force estimator.  The default of 0 disables it.

-  **Output**: Four columns are written to ``scalar.dat`` for each of the six independent components
   :math:`(\mu,\nu) \in \{(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)\}` (x=0, y=1, z=2), the unsymmetrized tensors being
   symmetrized before output:

   * ``ACStress_hf_X_Y``: the strain derivative of the local energy (first term of :eq:`eq ac-stress`),
   * ``ACStress_pulay_X_Y``: always zero; the fast algorithm returns the total derivative of the local energy in the
     ``hf`` column (as the fast force estimator does),
   * ``ACStress_Ewfgrad_X_Y``: :math:`E_L \, d\ln\Psi_T/d\epsilon_{\mu\nu}`,
   * ``ACStress_wfgrad_X_Y``: :math:`d\ln\Psi_T/d\epsilon_{\mu\nu}`.

   The estimate of :math:`dE/d\epsilon_{\mu\nu}` is ``hf + 2 (Ewfgrad - E_L wfgrad)``, with every term averaged over the
   run and :math:`E_L` the average local energy, with its statistical error obtained by propagating the errors of the
   individual terms (for example with ``qmca``).

-  **Limitations**: The strain terms are evaluated walker by walker on the host; there is no multi-walker
   implementation of this estimator yet, although the rest of a batched run (including offloaded orbital evaluation)
   is unaffected.

The following is an example use case.

.. code-block:: xml

  <simulationcell>
    <parameter name="bconds">p p p</parameter>
    <parameter name="LR_handler">ewald</parameter>
  </simulationcell>
  ...
  <hamiltonian name="h0" type="generic" target="e">
    <pairpot type="coulomb" name="ElecElec" source="e" target="e"/>
    <pairpot type="coulomb" name="IonIon" source="ion0" target="ion0"/>
    <pairpot type="pseudo" name="PseudoPot" source="ion0" wavefunction="psi0" format="xml" algorithm="batched">
      <pseudo elementType="C" href="C.ccECP.xml"/>
    </pairpot>
    <estimator type="Force" name="acs" mode="acstress"/>
  </hamiltonian>

.. _stress-est:

Stress estimators
------------------

QMCPACK takes the following parameters.

  +------------------+----------------------+
  | parent elements: | ``hamiltonian``      |
  +------------------+----------------------+

  attributes:

    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | **Name**                 | **Datatype** | **Values**      | **Default** | **Description**                                              |
    +==========================+==============+=================+=============+==============================================================+
    | ``mode``:math:`^r`       | text         | stress          | bare        | Must be "stress"                                             |
    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``type``:math:`^r`       | text         | Force           |             | Must be "Force"                                              |
    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``source``:math:`^r`     | text         | ion0            |             | Name of ion particleset                                      |
    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``name``:math:`^o`       | text         | *Anything*      | ForceBase   | Unique name for this estimator                               |
    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+
    | ``addionion``:math:`^o`  | boolean      | yes/no          | no          | Add the ion-ion stress contribution to output                |
    +--------------------------+--------------+-----------------+-------------+--------------------------------------------------------------+

Additional information:

-  **Naming Convention**: The unique identifier ``name`` is appended
   with ``name_X_Y`` in the ``scalar.dat`` file, where ``X`` and ``Y``
   are the component IDs (an integer with x=0, y=1, z=2).

-  **Long-range breakup**: With periodic boundary conditions, it is
   important to converge the lattice sum when calculating Coulomb
   contribution to the forces. As a quick test, increase the
   ``LR_dim_cutoff`` parameter until ion-ion stresses are converged.
   Check using QE "Ewald contribution", for example. The stress
   estimator is implemented only with the Ewald method.

The following is an example use case.

.. code-block:: xml

  <simulationcell>
    ...
    <parameter name="LR_handler">  ewald  </parameter>
    <parameter name="LR_dim_cutoff">  45  </parameter>
  </simulationcell>
  <hamiltonian>
    <estimator name="S" type="Force" mode="stress" source="ion0"/>
  </hamiltonian>


CPU batched self-healing overlaps
---------------------------------

``type="SelfHealingOverlap"`` supports a CI determinant expansion with exactly
one multideterminant wavefunction component. Single-determinant orbital rotation,
parameter-derivative and CSF modes are rejected at setup. The estimator uses the
existing determinant-ratio API, with no change to determinant evaluation.

For ``Psi = J * Phi`` and ``Phi = sum_i c_i D_i``, the weighted block observable
is ``conj(D_i / Phi) / abs(J)^2``. Current correlation-component amplitudes are
read for each measured walker. A fully polarized one-species expansion is
supported. ``value[block,determinant]`` adds a final real/imaginary component
axis in complex builds.

The default instance name is ``sh_coeff``. ``output_metadata/coefficient_indices``
identifies the retained CI expansion order. For HDF5 input,
``source_file``, ``source_group`` and ``source_indices`` identify the
occupation file, the ``/MultiDet`` group, and the zero-based input determinant
rows retained after the CI cutoff. An inline expansion records
``source_kind="inline"``. Analysis commands can select a named instance with
``check_stats.py -q sh_coeff,name``.

Batched 1RDM orbital normalization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``OneBodyDensityMatrices`` accepts ``normalization=source|numerical`` as a
parameter; the default is ``source``. Construction information and coefficient
metrics determine source factors without spatial norm integration. Unsupported
or missing source normalization is diagnosed rather than silently replaced by
numerical integration. Factors apply to both matrix arguments and the density
proposal. A selected orbital rotation is retained.

Gaussian source factors use the analytic AO overlap metric of the actual MO
coefficients. In periodic cells this is the Bloch metric, including intercell
AO overlaps with the positive Cartesian phase ``exp(+i*k*T)``. The estimator
uses equivalent reduced lattice vectors and keeps source-center Bloch phases;
equivalent cell bases leave the metric unchanged, while translating one AO
retains the required Bloch phase in its metric elements. Image-overlap sums use bounded,
empirical convergence checks, not spatial normalization quadrature.

These Gaussian factors normalize the analytic source functions before native
radial interpolation, cutoffs and finite image sums. Those approximations must
be sufficiently converged for the intended accuracy. A source factor alone
does not certify their error; use ``check_normalization`` to test the evaluated
functions, or explicitly select numerical replacement when needed. The current
native interpolated radial builder uses a hard-coded 1001-point logarithmic
grid. An XML radial grid does not currently change that interpolation grid.
Image phases and displacement frames are checked against the simulation cell.
Missing or inconsistent construction information is rejected. Native real
non-Gamma Gaussian construction is currently rejected because
its nearest-image Bloch correction is not represented correctly; this estimator
path does not change orbital evaluation. Numerical normalization does not
bypass known image-phase or cell-frame errors.

``normalization=numerical`` explicitly requests finite-cell norm replacement.
``check_normalization=yes`` requests an independent check of the effective
factors; its default is ``no``. Both numerical operations require an explicitly
defined simulation cell. The numerical grid starts at ``normalization_points``
(default 16 per axis), refines with noncommensurate sizes, and stops if the norms
do not converge within ``normalization_tolerance`` (default ``1e-4``) or the work
bound is reached. The grid bound is 511 points per axis and the work bound is
100 million orbital-value contributions over all measured bases. Input starting
grids larger than 255 are rejected. A requested check uses an additional grid
with symmetric shifted points and stops on failure. These are empirical
finite-cell convergence tests. For open boundaries they do not certify that
omitted tails are negligible. The output records the effective factors, numerical
norms when computed, grid size and observed error.

``normalized`` and ``volume_normed`` are deprecated and will soon be removed.
Supplying either emits a deprecation warning. Explicit ``normalization`` takes
precedence, with an inconsistency warning when it contradicts ``normalized``.
Without a new mode, ``normalized=no`` selects numerical replacement;
``normalized=yes`` or omission selects source handling. ``volume_normed`` never
imposes an independent scale. Periodic measurements use the full cell;
deprecated scale cropping emits a warning and resolves to ``scale=1``.

Batched 1RDM and wavefunction optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The batched wavefunction optimization driver ignores global and local estimator
input, with warnings when it is supplied. Its VMC sampling engine uses the main
LocalEnergy estimator only. In particular, it does not construct, normalize or
accumulate a requested 1RDM. Hamiltonian component columns written by that main
energy estimator are retained. Use a subsequent production VMC/DMC section for
1RDM measurements. The exclusion follows the driver phase; an optimizable or
explicitly rotated SPO remains a valid measurement basis in production.

Batched 1RDM open boundaries
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For fully open boundaries the default integrator is ``density``. It samples
all of R^3 using the equal-orbital, equal-nonempty-species density proposal.
The default ``density_fraction`` resolves to one; explicitly supplied values
below one are rejected because an all-space uniform component is unavailable.
Envelopes and independent global proposal moves are deferred. Local moves and
optional drift are retained. Initialization uses the configured reference
electron positions and bounded local perturbations, rejecting zero-density
proposals. A bookkeeping cell does not restrict these samples. Measurement
orbitals must have an established finite all-space norm; changing boundary
flags does not make periodic Bloch functions square-integrable. Local chains can
remain in one region when orbitals are localized on well separated
fragments. A small blocking error within a trapped chain can miss this
bias. Compare independent measurement histories when assessing mixing.

Explicit OBC ``uniform``/``uniform_grid`` integration requires a defined cell.
``scale``, ``center`` and ``corner`` then define a finite measurement window.
With OBC density sampling those parameters only affect an explicitly requested
finite-cell numerical normalization/check, not the sampling domain. Numerical
measurement factors remain separate from the all-space source factors used to
normalize the proposal. When established source norms show omitted weight,
the output records the effective all-space norms; a requested check fails,
and unchecked finite-cell replacement emits an inconsistency warning.

HDF output records ``integration_domain`` and ``proposal_basis_factors``.
All-space measurements do not label the bookkeeping cell as a measurement
window; ``normalization_cell``/``normalization_corner`` are stored when used.
``effective_all_space_squared_norms`` and ``full_space_normalization_error``
describe the effective measurement basis. Unsupported mixed periodic/open
boundaries are rejected. PBC retains the full-cell proposal with configurable
``density_fraction`` (default 0.95).

Batched estimator HDF5 schema
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each named instance has an ``input`` group for typed estimator XML settings
and an ``output_metadata`` group for the measurement layout and resolved
context. The input provenance records whether settings were supplied and
preserves the requested value when the implementation applies a different
effective value. Booleans are stored as HDF5 false/true enum values.
``output_metadata`` contains ``type``, ``name``, ``representation`` and the
estimator's integer ``schema_version``, starting at zero. A missing version
identifies earlier output. Multiple instances require distinct names.

``species/i`` identifies a dynamic particle species and ``fixed_species/i``
identifies a species in the estimator's optional fixed set. Their names and
populations are recorded at corresponding paths under ``output_metadata``.
This group also identifies the selected particle set, wavefunction,
Hamiltonian, simulation cell and boundary conditions, when available.
Periodic simulations record the reduced simulation-cell twist. Full- and
mixed-precision builds store twists as ``float64``, including 1RDM
proposal reference twists. When a
primitive cell can be identified from the orbitals, ``tile_matrix``
relates it to the simulation cell. For an appended VMC/DMC history,
``qmc_sections`` records half-open scalar-series block ranges for each
method. Start a new series when continuing an incompatible layout.

SpinDensity reports ``species/i/value[block,voxel]``. It requires a
collinear particle set. PairCorrelation uses ``species/i/j/value[block,bin]``
for dynamic pairs with ``i <= j``. It optionally writes
``fixed_species/i/j/value[block,bin]`` with the fixed species index first.
The population in the corresponding metadata counts the available distinct
pairs, ``N_i*(N_i-1)/2`` for a same-species dynamic pair and ``N_i*N_j``
for different species or sets. These populations give the weights for
reconstructing a combined radial distribution. Spinor pair measurements use
the same spatial distances with one spinor species.

SpinDensity, MagnetizationDensity and EnergyDensity use
``representation="cartesian_histogram"``. The cell vectors are rows in
``cell``, the corner and lattice lengths are in ``Bohr``, and voxels are
flattened in C order. ``bin_edges/0``, ``bin_edges/1`` and ``bin_edges/2``
are fractional cell coordinates including the endpoints zero and one.
Compute bin centers from adjacent edge averages. ``boundary_conditions``
describes whether each grid edge wraps or clips. It is separate from
``simulation_boundary_conditions``.

Whole-spinor measurements use the single ``species/0`` channel for the
applicable spatial observables. The optional ``species_summed=yes`` setting
applies to the collinear 1RDM and requires an explicitly shared ``basis``.
The default writes separate species matrices. Omit this option for whole-spinor
1RDM measurements. Batched estimator inputs reject the former
``spin_resolved`` option.

Batched 1RDM k-point blocks and readers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``kpoint_resolved=yes/no`` defaults to ``no``. With ``no``, measure the full
matrix of the selected basis. For example, request separate translation blocks
with::

  <estimator type="OneBodyDensityMatrices" name="rdm" kpoint_resolved="yes">
    <parameter name="basis">measurement_spo</parameter>
    <parameter name="integrator">density</parameter>
  </estimator>

The parameter form is accepted too. Blocking requires three periodic axes,
reliable orbital translation sectors in a compatible defining cell, and at
least one measured matrix containing distinct sectors. Different sectors only
between separate spin channels do not qualify. The defining cell need not be
the smallest crystallographic primitive cell. Setting ``yes`` asserts that the
sampled state has the corresponding translation symmetry; do not use it to
discard physical cross-sector coherence in a symmetry-broken state. Missing or
incompatible sector information is an error. Blocking leaves the full spatial
sampling domain unchanged.

The estimator allocates and contracts the actual sector matrices with total
extent ``sum_k B_k^2``, rather than computing a full matrix and masking it.
Sampled basis vectors and wavefunction ratios are shared across sectors where
possible; those costs need not shrink with matrix storage. Unequal block sizes
are stored separately::

  /rdm/output_metadata/species/0/kpoints                        [N_sectors,3]
  /rdm/output_metadata/species/0/kpoint_cell                    [3,3]
  /rdm/output_metadata/species/0/block_0/orbital_indices        [B_0]
  /rdm/output_metadata/species/0/block_0/matrix_axis_indices    [B_0]
  /rdm/species/0/block_0/value                                 [MC_blocks,B_0,B_0,(2)]
  /rdm/species/0/block_1/value                                 [MC_blocks,B_1,B_1,(2)]

Row ``i`` in ``kpoints`` identifies ``block_i``. The ``kpoint_cell`` lattice
vectors are rows in Bohr. K-vectors use reduced reciprocal coordinates,
with translation phase ``exp(+i*2*pi*dot(kpoint,n))``. Each channel has its
own sector list. ``matrix_axis_indices`` selects axes from its basis manifest.
``orbital_indices`` gives the zero-based order in the original source file for
each axis, independent of blocking or selection. ES-HDF indices are ordered
by k-point, spin, then band. Gaussian coefficient indices use the row of the
identified dataset. An axis without a unique source orbital is recorded as
``-1`` and identified by its full manifest expansion. Dense channels record
both mappings directly under the channel metadata. Complex histories add
a final axis containing the real and imaginary parts in that order.

Nexus ``estimator_hdf.read_density_matrices(path, name='rdm')`` returns an
instance record with ``channels``. Each channel contains a ``blocks`` list;
a dense channel has one entry. A block exposes actual-sized complex or real
``values[MC_block,row,column]``, ``orbital_indices``, ``axes`` and, for resolved
output, ``kpoint``. Axis records identify the selected SPO, local index,
source expansion, construction role and normalization. The saved matrix already
uses that basis: do not apply the manifest transformation again. Legacy files
without a manifest expose ``axes=None``. This reader exposes native values and
the instance's ``matrix_convention``. The density-matrix analyzer uses its
established adjoint convention for statistics and reports it in
``info.matrix_convention``. The file metadata remains available under
``info.metadata``. The analyzer keeps
sector units separate (for example ``u/block_0``) and preserves the retained
source-row mapping when applying its existing occupation filtering. Eigenvector
rows refer to those retained basis axes; occupation ordering labels eigenvector
columns rather than changing the source basis.

Selected real spline pairs and orbital identification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A complete independent real/imaginary pair constructed from one complex ES-HDF
band is measured as the source orbital and its derived conjugate. The conjugate
references that same exported band and is not identified with an independently
exported minus-k band. The construction phase and normalization are included
before matrix contraction. Real trial builds write complex matrix histories
when these measurement functions require them.

At Gamma and other self-conjugate sectors, analytic source norm and square
moments distinguish a real orbital with a global complex phase from two
independent real components. A single sufficient contributor reconstructs the
input phase and remains one matrix axis; no duplicate conjugate is introduced.
Single-component eligibility is checked against the source coefficient
conjugation relation. Nearly equal norm and square moments alone can hide
small independent components. A periodic-part spline with a nonzero Bloch phase
also retains its available second component when needed between mesh nodes.

When a native CPU R2R set requires an independent imaginary component,
the estimator reopens the accessible source coefficients and constructs only
that missing channel at the original FFT mesh and phase. Its private spline
coefficients are shared across crowd clones; evaluation scratch is private.
For CPU C2R sets, both components are already stored. A private measurement
view uses that existing coefficient table and evaluates it once, preserving the
selected native channels and appending the necessary imaginary contributors.
Recovered contributors have ``measurement_auxiliary=true`` and local index
``-1`` in the manifest, rather than a fictitious input SPO index. They do not
add reported matrix axes. Other unavailable independent constructions receive
an explicit diagnostic. Direct complex splines also retain the input phase by
removing only the reader's construction phase. The source moments are recorded
in the manifest.

If a selected native CPU C2R SPO subset omits the imaginary partner of its final
complex band, the estimator evaluates the already-stored partner in private
scratch. A single requested source orbital still has a 1-by-1 matrix. No extra
trial orbital is added. Equality of the two contributor norms is derived from
their non-self-conjugate translation sector in a checked commensurate cell.
Unsupported or incomplete constructions are diagnosed.

``<instance>/output_metadata/orbital_manifest`` has its own version.
``transformation_applied=true`` identifies the transformation already used in
the measured basis. Each ``basis_i`` records
source file/dataset/band references, both real contributors, normalization
domains and derivations, selected native indices, measured-axis roles, and a
sparse contributor-to-axis transformation. Coefficients have real/imaginary
columns. The ``matrix_axes/requested_sposets`` and
``matrix_axes/requested_local_indices`` datasets identify the SPO names
selected in the estimator input and their zero-based local axes, including
rotated SPO aliases. The separate contributor entries identify the native
functions used in construction. Row offsets and contributor indices are
zero-based. Raw coefficients
act on native values before the effective output factors; normalized
coefficients act on individually normalized contributors and already include
those output factors. Each matrix channel stores its absolute ``basis_manifest``
path. This metadata identifies the calculation basis; it does not export an
orbital grid or compare basis contents across restarts.

For an explicitly selected rotated SPO set, the manifest describes the
current coefficient rotation. A source expansion can include
``cartesian_phase_shifts``, one three-vector per term in inverse Bohr. The
term includes the factor ``exp(+i*phase_shift.r)``. This records the change
of Bloch phase when a complex spline rotation mixes periodic parts from
different k-points. Terms in manifests without this array have zero phase shift.

Gaussian entries give the actual coefficient dataset and its zero-based row.
If the file stores imaginary coefficients separately, the corresponding
dataset is recorded as ``imaginary_dataset``. A shared ``gaussian_bases``
table records the AO basis definition, the ion species and centers in Bohr,
and the periodic image counts. A real Gaussian reader may supply only the
real coefficient row. For supported scalar bases, the 1RDM evaluates a
private imaginary contributor when the source row needs it and reports
the complex source orbital on a single matrix axis.

The default source-normalization routes depend on the selected SPO
construction and boundary domain.

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - Selected SPO construction
     - Source normalization
     - Applicability
   * - Native free-electron orbitals
     - Analytic cell integrals of the plane waves or real sine/cosine pairs
     - Fully periodic cell. Real free orbitals require Gamma.
   * - CPU ES-HDF B-splines
     - Fourier coefficients and the cubic spline interpolation grid
     - Fully periodic with a supported source construction. A real build
       can report complex 1RDM values when the measured source orbitals
       require them.
   * - Molecular Gaussian orbitals
     - Analytic atomic-orbital overlap contracted with the selected MO rows
     - Localized, square-integrable orbitals in the all-space domain.
   * - Periodized Gaussian orbitals
     - Analytic Bloch Gaussian overlap at the native twist
     - Fully periodic with Gaussian image sums configured. Real evaluation
       with a nonzero Gaussian twist is rejected.
   * - Whole spinors
     - Sum of the supported component norms with spin measure ``ds/(2*pi)``
     - Complex wavefunction build. All spin coordinates are integrated.

If the selected construction cannot supply a norm for the measurement
domain, source normalization reports an error. The explicit numerical
option uses a defined integration cell and the restrictions above for
finite windows. With periodic Gaussian inputs, use the wavefunction's
``PBCimages`` settings to specify the native image sums. The Gaussian source
metric describes the underlying Gaussian construction before radial
interpolation and the native finite radial or image cutoffs. The optional
numerical check can test the resulting evaluated functions in a cell.

For a trial containing one occupied normalized orbital ``psi``, the raw
VMC estimator approaches ``N_ab = c_a * conj(c_b)`` with
``c_a = <phi_a|psi>`` in the normalized measurement basis. A truncated
measurement basis need not contain the full particle number.

Electron-ion Coulomb and ECP contributions, including spin-orbit terms, use
equal electron/ion listener shares. Purely electronic one-body terms stay on
their electron. Adding electron and ion fields counts each interaction once.
