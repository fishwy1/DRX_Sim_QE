"""Fake pw.x output files, so the workflow can be tested without running
Quantum ESPRESSO. The text mimics the pw.out lines drxqe.qe_outputs reads."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from drxqe.structure import read_structure_dir


def nominal_moments(species: list) -> list:
    table = {"Mn2+": 4.55, "Mn3+": 3.85, "Mn4+": 3.02}
    return [table.get(s, 0.0) for s in species]


RY = 13.605693122994
BOHR = 0.529177210903


def pw_out_text(structure, energy_ev: float, moments: list, relax: bool,
                converged: bool = True, finished: bool = True,
                smear_ry: float = -0.0002) -> str:
    """Text in the format pw.x writes (the lines drxqe.qe_outputs reads)."""
    alat = np.linalg.norm(structure.lattice[0]) / BOHR
    lines = ["     Program PWSCF v.7.3 starts on 27Nov2026 (fake)", "",
             f"     lattice parameter (alat)  =  {alat:12.4f}  a.u.",
             f"     unit-cell volume          =  {structure.volume / BOHR ** 3:14.4f} (a.u.)^3",
             f"     number of atoms/cell      =  {len(structure):12d}", ""]
    f_ry = energy_ev / RY + 0.5 * smear_ry   # F, chosen so F + TS/2 = energy_ev (smear = -TS)

    def scf_block():
        out = [f"!    total energy              =  {f_ry:18.8f} Ry",
               f"     smearing contrib. (-TS)   =  {smear_ry:18.8f} Ry", "",
               "     Magnetic moment per site  (integrated on atomic sphere of radius R)"]
        out += [f"     atom {i:4d} (R=0.183)  charge=  2.3212  magn= {m:8.4f}  constr=  0.0000"
                for i, m in enumerate(moments, 1)]
        return out + [""]

    lines += scf_block()
    if relax:
        lines += ["CELL_PARAMETERS (alat= %.8f)" % alat]
        lines += ["  " + " ".join(f"{x / (alat * BOHR):14.9f}" for x in row)
                  for row in structure.lattice]
        lines += ["", "ATOMIC_POSITIONS (crystal)"]
        lines += [f"{s.replace('+', ''):4s} " + " ".join(f"{x:16.10f}" for x in f)
                  for s, f in zip(structure.species, structure.frac)]
        lines.append("")
        if converged:
            lines += ["     bfgs converged in  12 scf cycles and  11 bfgs steps", "",
                      "Begin final coordinates",
                      f"     new unit-cell volume = {structure.volume / BOHR ** 3:12.5f} a.u.^3"
                      f" ( {structure.volume:10.5f} Ang^3 )", "",
                      "CELL_PARAMETERS (alat= %.8f)" % alat]
            lines += ["  " + " ".join(f"{x / (alat * BOHR):14.9f}" for x in row)
                      for row in structure.lattice]
            lines += ["", "ATOMIC_POSITIONS (crystal)"]
            lines += [f"{s.replace('+', ''):4s} " + " ".join(f"{x:16.10f}" for x in f)
                      for s, f in zip(structure.species, structure.frac)]
            lines += ["End final coordinates", ""]
            lines += scf_block()
        else:
            lines.append("     The maximum number of steps has been reached.")
    if finished:
        lines.append("     JOB DONE.")
    return "\n".join(lines) + "\n"


def fake_qe_run(calc_dir: Path, energy: float, moments: list | None = None,
                displace: dict | None = None, strain: float = 0.01) -> None:
    """Pretend the QE job ran, using the real stage hand-off
    (drx.qe_inputs.prepare_stage) between stages."""
    from drxqe.qe_inputs import prepare_stage

    calc_dir = Path(calc_dir)
    s = read_structure_dir(calc_dir)
    relaxed = s.copy()
    relaxed.lattice = s.lattice * (1 + strain)
    if displace:
        inv = np.linalg.inv(relaxed.lattice)
        for i, vec in displace.items():
            relaxed.frac[i] = relaxed.frac[i] + np.asarray(vec) @ inv
    moments = nominal_moments(s.species) if moments is None else moments
    stages = [st for st in ("relax1", "relax2", "static") if (calc_dir / st).is_dir()]
    prev = None
    for stage in stages:
        if prev:
            prepare_stage(calc_dir, prev, stage)
        is_relax = stage != "static"
        (calc_dir / stage / "pw.out").write_text(
            pw_out_text(relaxed if is_relax else s, energy, moments, relax=is_relax))
        prev = stage
    (calc_dir / "stage_times.txt").write_text(
        "".join(f"{st} 1 64 3600\n" for st in stages))
