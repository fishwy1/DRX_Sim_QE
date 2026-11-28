"""Quantum ESPRESSO workflow for the Ga-substituted DRX project (ga_project).

Runs the DFT part of the scaled research plan (General Goals 2 and 3) with
Quantum ESPRESSO on the ready-made structures in ``ga_project/structures``:

* ``drxqe.ga_structures``  reads the POSCAR + meta.json folders
* ``drxqe.qe_inputs``      pw.x inputs and the hand-off between stages
* ``drxqe.qe_outputs``     pw.out parsing
* ``drxqe.outputs``        Mn oxidation labels, charge-balance and site checks, summary
* ``drxqe.convergence``    k-point and reliability tests
* ``drxqe.ga_gate``        Ga site preference, reaction energies, go/no-go report
* ``drxqe.slurm``          SLURM job scripts

The code is the Quantum ESPRESSO path of https://github.com/fishwy1/DRX,
adapted to this repository. Every setting taken from the research plan lives
in ``drxqe.constants``.
"""

__version__ = "0.1.0"
