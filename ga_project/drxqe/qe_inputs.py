"""Quantum ESPRESSO (pw.x) inputs for every DFT stage.

The directory layout and stages are the same as for VASP::

    <calc>/POSCAR, structure.json   starting structure and labels
    <calc>/relax1/                  vc-relax, pass 1
    <calc>/relax2/                  vc-relax, pass 2, from relax1's final structure
    <calc>/static/                  scf energy on relax2's final structure
    <calc>/job.slurm

Each stage folder holds ``qe_stage.json``: every setting needed to write
that stage's ``pw.in``. The first stage also gets ``pw.in`` straight away.
For later stages, the job script runs ``python -m drxqe qe-prepare-stage``,
which reads the previous ``pw.out``, writes the previous stage's ``CONTCAR``
and the next stage's ``POSCAR`` (POSCAR format, so the structures can be
opened in VESTA and read by the checks), and writes the next ``pw.in``.

Plan settings are converted to QE units:

* 520 eV cutoff -> ``ecutwfc``/``ecutrho`` from config/qe.yaml (pseudopotential
  dependent; checked by the reliability test at 600/520 times the cutoffs)
* EDIFF 1e-6 eV -> ``conv_thr`` 7.35e-8 Ry
* EDIFFG 0.02 eV/A -> ``forc_conv_thr`` 7.78e-4 Ry/bohr
* Gaussian smearing 0.05 eV -> ``degauss`` 3.67e-3 Ry
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import yaml

from . import constants as C
from .compositions import element_of
import numpy as np

from .structure import Structure, read_poscar

RY_TO_EV = 13.605693122994
BOHR_TO_ANG = 0.529177210903
EV_PER_ANG_TO_RY_PER_BOHR = BOHR_TO_ANG / RY_TO_EV

DEFAULT_QE = Path(__file__).resolve().parent.parent / "config" / "qe.yaml"

WORKFLOWS = {
    "full": ("relax1", "relax2", "static"),
    "static": ("static",),
}

_CALCULATION = {"relax1": "vc-relax", "relax2": "vc-relax", "static": "scf"}


def load_qe_settings(path: str | Path | None = None) -> dict:
    with open(Path(path) if path else DEFAULT_QE) as fh:
        settings = yaml.safe_load(fh)
    env = os.environ.get("DRX_PSEUDO_DIR")
    if env:
        settings["pseudo_dir"] = env
    return settings


def mesh_from_length(lattice: np.ndarray, rk: float) -> tuple:
    """Gamma mesh with n_i = max(1, round(rk * |b_i|)), where b_i are the
    reciprocal vectors without the 2*pi factor (used for reference compounds)."""
    recip = np.linalg.inv(lattice).T
    return tuple(max(1, int(round(rk * np.linalg.norm(b)))) for b in recip)


def qe_label(species: str) -> str:
    """QE species label: 'Mn3+' -> 'Mn3'. Mn3+ and Mn4+ are separate QE
    species so they can start with different magnetic moments."""
    return species.replace("+", "")


def z_valence(element: str, settings: dict) -> float:
    """Valence electrons of the pseudopotential: read from the UPF file if it
    exists, otherwise taken from settings['z_valence']."""
    fname = settings["pseudopotentials"][element]
    path = Path(settings.get("pseudo_dir") or ".") / fname
    if path.exists():
        head = path.read_text(errors="replace")[:20000]
        m = re.search(r'z_valence\s*=\s*"\s*([-+0-9.Ee]+)', head)
        if m:
            return float(m.group(1))
        m = re.search(r"([-+0-9.Ee]+)\s+Z valence", head)
        if m:
            return float(m.group(1))
    return float(settings["z_valence"][element])


def species_table(structure: Structure, settings: dict) -> dict:
    """{qe_label: {element, mass, pseudo, starting_magnetization}} in order
    of first appearance in the structure."""
    table: dict = {}
    for s in structure.species:
        lab = qe_label(s)
        if lab in table:
            continue
        el = element_of(s)
        moment = C.INITIAL_MAGMOM.get(s, C.INITIAL_MAGMOM.get(el, 0.0))
        frac = max(-1.0, min(1.0, moment / z_valence(el, settings)))
        table[lab] = {"element": el, "mass": C.ATOMIC_MASS[el],
                      "pseudo": settings["pseudopotentials"][el],
                      "starting_magnetization": round(frac, 6)}
    return table


def stage_settings(structure: Structure, stage: str, settings: dict,
                   kpoints: tuple, ecut_scale: float = 1.0) -> dict:
    """Everything needed to write one stage's pw.in, as a JSON-ready dict."""
    if stage not in _CALCULATION:
        raise KeyError(f"unknown stage '{stage}'")
    calc = _CALCULATION[stage]
    control = {
        "calculation": calc,
        "prefix": "drx",
        "outdir": "./tmp",
        "pseudo_dir": str(settings.get("pseudo_dir") or "."),
        "tprnfor": True,
        "tstress": True,
        "verbosity": "high",        # prints the per-site magnetic moments
        "disk_io": "low",
    }
    if calc == "vc-relax":
        control.update({
            "nstep": 200,
            "etot_conv_thr": 1e-5,
            "forc_conv_thr": abs(C.EDIFFG) * EV_PER_ANG_TO_RY_PER_BOHR,
        })
    system = {
        "ibrav": 0,
        "ecutwfc": round(settings["ecutwfc"] * ecut_scale, 3),
        "ecutrho": round(settings["ecutrho"] * ecut_scale, 3),
        "occupations": "smearing",
        "smearing": "gaussian",
        "degauss": 0.05 / RY_TO_EV,
        "nspin": 2,
    }
    electrons = {
        "conv_thr": C.EDIFF / RY_TO_EV,
        "electron_maxstep": 200,
        "mixing_beta": 0.3,
        # 'cg' unless the settings say otherwise: the default Davidson solver
        # stopped at cycle 2 on the 160-atom cells (error code 1547)
        "diagonalization": settings.get("diagonalization") or "cg",
    }
    out = {
        "stage": stage,
        "namelists": {"control": control, "system": system, "electrons": electrons},
        "species": species_table(structure, settings),
        "kpoints": [int(k) for k in kpoints],
        "hubbard": None,
        "mn_moment_nominal": settings.get("mn_moment_nominal"),
    }
    if calc == "vc-relax":
        out["namelists"]["ions"] = {"ion_dynamics": "bfgs"}
        out["namelists"]["cell"] = {"cell_dynamics": "bfgs", "cell_dofree": "all",
                                    "press_conv_thr": 0.5}
    hub = settings.get("hubbard_u") or {}
    lines = [f"U {lab}-3d {hub[v['element']]:g}" for lab, v in out["species"].items()
             if v["element"] in hub]
    if lines:
        out["hubbard"] = {"projector": settings.get("hubbard_projector", "atomic"),
                          "lines": lines}
    return out


def _value(v) -> str:
    if isinstance(v, bool):
        return ".true." if v else ".false."
    if isinstance(v, str):
        return f"'{v}'"
    if isinstance(v, float):
        return f"{v:.10g}"
    return str(v)


def pw_input(structure: Structure, stage: dict, title: str = "drx") -> str:
    """Text of a pw.x input file for ``structure`` with settings ``stage``."""
    species = stage["species"]
    labels = list(species)
    lines = []
    for name in ("control", "system", "electrons", "ions", "cell"):
        nl = stage["namelists"].get(name)
        if nl is None:
            continue
        nl = dict(nl)
        if name == "control":
            nl["title"] = title
        if name == "system":
            nl["nat"] = len(structure)
            nl["ntyp"] = len(labels)
        lines.append(f"&{name.upper()}")
        lines += [f"  {k} = {_value(v)}" for k, v in nl.items()]
        if name == "system":
            for i, lab in enumerate(labels, 1):
                lines.append(f"  starting_magnetization({i}) = "
                             f"{species[lab]['starting_magnetization']:g}")
        lines.append("/")
    lines.append("ATOMIC_SPECIES")
    for lab in labels:
        lines.append(f"  {lab:4s} {species[lab]['mass']:.4f} {species[lab]['pseudo']}")
    lines.append("CELL_PARAMETERS angstrom")
    lines += ["  " + " ".join(f"{x:16.10f}" for x in row) for row in structure.lattice]
    lines.append("ATOMIC_POSITIONS crystal")
    for s, f in zip(structure.species, structure.frac):
        lines.append(f"  {qe_label(s):4s} " + " ".join(f"{x:14.10f}" for x in f))
    k = stage["kpoints"]
    if tuple(k) == (1, 1, 1):
        lines.append("K_POINTS gamma")
    else:
        lines += ["K_POINTS automatic", f"  {k[0]} {k[1]} {k[2]} 0 0 0"]
    if stage.get("hubbard"):
        lines.append(f"HUBBARD ({stage['hubbard']['projector']})")
        lines += ["  " + ln for ln in stage["hubbard"]["lines"]]
    return "\n".join(lines) + "\n"


def write_calculation(calc_dir: Path, structure: Structure, *,
                      kpoints: tuple = C.KPOINT_BASELINE,
                      workflow: str = "full",
                      ecut_scale: float = 1.0,
                      settings: dict | None = None,
                      title: str | None = None) -> list:
    """Write stage folders for one QE calculation. Returns the stage names."""
    calc_dir = Path(calc_dir)
    settings = settings or load_qe_settings()
    title = title or calc_dir.name
    stages = WORKFLOWS[workflow]
    for i, stage in enumerate(stages):
        sdir = calc_dir / stage
        sdir.mkdir(parents=True, exist_ok=True)
        st = stage_settings(structure, stage, settings, kpoints, ecut_scale)
        (sdir / "qe_stage.json").write_text(json.dumps(st, indent=1))
        if i == 0:
            (sdir / "POSCAR").write_text(structure.to_poscar(f"{title} {stage}"))
            (sdir / "pw.in").write_text(pw_input(structure, st, f"{title} {stage}"))
    return list(stages)


def prepare_stage(calc_dir: Path, prev: str, nxt: str) -> Path:
    """Carry the final structure of stage ``prev`` into stage ``nxt``.

    Writes ``prev/CONTCAR`` and ``nxt/POSCAR`` (POSCAR format, same atom
    order) and ``nxt/pw.in``. Run by job.slurm between stages.
    """
    from .qe_outputs import parse_pw_output

    calc_dir = Path(calc_dir)
    meta = json.loads((calc_dir / "structure.json").read_text())
    start = read_poscar(calc_dir / prev / "POSCAR", meta["species"], meta["site_ids"])
    res = parse_pw_output(calc_dir / prev / "pw.out")
    final = start.copy()
    if res["final_lattice"] is not None:
        final.lattice = res["final_lattice"]
    if res["final_frac"] is not None:
        if len(res["final_frac"]) != len(final):
            raise ValueError("atom count in pw.out does not match the structure")
        final.frac = res["final_frac"]
    (calc_dir / prev / "CONTCAR").write_text(final.to_poscar(f"{calc_dir.name} {prev} final"))
    st = json.loads((calc_dir / nxt / "qe_stage.json").read_text())
    (calc_dir / nxt / "POSCAR").write_text(final.to_poscar(f"{calc_dir.name} {nxt}"))
    (calc_dir / nxt / "pw.in").write_text(pw_input(final, st, f"{calc_dir.name} {nxt}"))
    return calc_dir / nxt / "pw.in"
