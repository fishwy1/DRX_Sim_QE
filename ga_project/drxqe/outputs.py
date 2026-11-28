"""Procedure 3 post-processing: read finished pw.x runs and apply the checks.

For every calculation this records the energy, relaxed volume, Mn oxidation
labels from magnetic moments, and the largest cation displacement, then
applies the plan's two checks:

* charge balance: the number of Mn2+/Mn3+/Mn4+ found must match the counts
  the structure was built with;
* site check: no cation may move more than 0.9 A from its starting site.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import constants as C
from .compositions import element_of
from .structure import minimum_image_vectors, read_poscar


# ---------------------------------------------------------------------------
# Mn oxidation labels
# ---------------------------------------------------------------------------
def label_mn(moment: float, nominal: dict | None = None) -> tuple:
    """(label, ambiguous) for one Mn moment.

    The label is the nominal state (5, 4, 3 mu_B) nearest to |moment|. A
    moment within MAGMOM_AMBIGUITY_WINDOW of a midpoint is flagged.
    ``nominal`` replaces the 5/4/3 values (used for QE, whose sphere-integrated
    moments run lower; see config/qe.yaml).
    """
    m = abs(moment)
    nominal = nominal or C.MN_MOMENT_NOMINAL
    label = min(nominal, key=lambda k: abs(nominal[k] - m))
    values = sorted(nominal.values())
    midpoints = [(a + b) / 2 for a, b in zip(values, values[1:])]
    ambiguous = any(abs(m - mp) < C.MAGMOM_AMBIGUITY_WINDOW for mp in midpoints)
    return label, ambiguous


def mn_labels(species: list, moments: list, nominal: dict | None = None) -> dict:
    """Label every Mn and compare counts with the starting labels."""
    if len(species) != len(moments):
        raise ValueError("moment list length does not match the structure")
    expected: dict = {}
    found: dict = {}
    changed, ambiguous = 0, []
    for i, (s, m) in enumerate(zip(species, moments)):
        if element_of(s) != "Mn":
            continue
        lab, amb = label_mn(m, nominal)
        expected[s] = expected.get(s, 0) + 1
        found[lab] = found.get(lab, 0) + 1
        if lab != s:
            changed += 1
        if amb:
            ambiguous.append(i)
    keys = sorted(set(expected) | set(found))
    balanced = all(expected.get(k, 0) == found.get(k, 0) for k in keys)
    return {
        "expected": expected,
        "found": found,
        "charge_balance_ok": balanced,
        "n_mn_label_changed": changed,   # charge may sit on different Mn sites
        "ambiguous_atoms": ambiguous,
    }


# ---------------------------------------------------------------------------
# Site check
# ---------------------------------------------------------------------------
def cation_displacements(initial_frac: np.ndarray, final_frac: np.ndarray,
                         final_lattice: np.ndarray, species: list) -> np.ndarray:
    """Displacement (A) of every atom from its starting site.

    Starting fractional coordinates are placed in the relaxed cell, so a
    uniform change of cell size or shape is not counted as displacement.
    The mean displacement of all atoms (rigid drift) is removed.
    Non-cation entries are set to NaN.
    """
    vecs = minimum_image_vectors(initial_frac, final_frac, final_lattice)
    vecs = vecs - vecs.mean(axis=0)
    disp = np.linalg.norm(vecs, axis=1)
    disp[[element_of(s) == "O" for s in species]] = np.nan
    return disp


# ---------------------------------------------------------------------------
# Collecting a calculation
# ---------------------------------------------------------------------------
def stage_code(stage_dir: Path) -> str:
    """'qe' for a Quantum ESPRESSO stage folder; 'vasp' if VASP files are
    found instead (this package cannot read those)."""
    stage_dir = Path(stage_dir)
    if (stage_dir / "qe_stage.json").exists() or (stage_dir / "pw.out").exists():
        return "qe"
    if (stage_dir / "INCAR").exists() or (stage_dir / "OUTCAR").exists():
        return "vasp"
    return "qe"


def parse_stage(stage_dir: Path):
    """Parsed pw.out of one stage, or None if it has not run."""
    stage_dir = Path(stage_dir)
    if stage_code(stage_dir) == "vasp":
        raise ValueError(f"{stage_dir} holds VASP files; this package reads Quantum "
                         "ESPRESSO runs only (use the drx package for VASP)")
    if not (stage_dir / "pw.out").exists():
        return None
    from .qe_outputs import parse_pw_output
    return parse_pw_output(stage_dir / "pw.out")


def stage_status(stage_dir: Path) -> str:
    info = parse_stage(stage_dir)
    if info is None:
        return "not_run"
    return "finished" if info["finished"] else "incomplete"


def core_hours(calc_dir: Path) -> float:
    """Core-hours from stage_times.txt written by job.slurm."""
    p = Path(calc_dir) / "stage_times.txt"
    if not p.exists():
        return 0.0
    total = 0.0
    for ln in p.read_text().splitlines():
        parts = ln.split()
        if len(parts) == 4:
            total += int(parts[2]) * int(parts[3]) / 3600
    return total


def collect_calculation(calc_dir: Path) -> dict:
    """One summary record for a calculation directory."""
    calc_dir = Path(calc_dir)
    meta = json.loads((calc_dir / "structure.json").read_text())
    species = meta["species"]
    rec = {
        "calc_id": calc_dir.name,
        "path": str(calc_dir),
        "composition": meta.get("composition", ""),
        "role": meta.get("role", ""),
        "n_atoms": len(species),
        "status": "not_run",
    }
    stages = [d for d in ("relax1", "relax2", "static") if (calc_dir / d).is_dir()]
    statuses = {s: stage_status(calc_dir / s) for s in stages}
    rec.update({f"{s}_status": v for s, v in statuses.items()})
    rec["core_hours"] = round(core_hours(calc_dir), 2)
    final_stage = stages[-1] if stages else None
    rec["code"] = stage_code(calc_dir / final_stage) if final_stage else ""
    if not final_stage or statuses[final_stage] != "finished":
        if any(v != "not_run" for v in statuses.values()):
            rec["status"] = "in_progress"
        return rec

    static = parse_stage(calc_dir / final_stage)
    rec["energy_eV"] = static["energy_sigma0"]
    rec["energy_eV_per_atom"] = static["energy_sigma0"] / len(species)

    # Relaxed geometry: the static stage runs on relax2/CONTCAR, which is
    # also the static POSCAR. Fall back to the static CONTCAR.
    geom_file = calc_dir / final_stage / "POSCAR"
    if not geom_file.exists():
        geom_file = calc_dir / final_stage / "CONTCAR"
    relaxed = read_poscar(geom_file, species, meta["site_ids"])
    rec["volume_A3"] = relaxed.volume
    rec["volume_A3_per_atom"] = relaxed.volume / len(species)
    if "relax2" in statuses:
        r2 = parse_stage(calc_dir / "relax2")
        rec["relax_converged"] = r2["relax_converged"]

    if static["magnetization"] is not None:
        nominal = None
        qe_json = calc_dir / final_stage / "qe_stage.json"
        if qe_json.exists():
            nominal = json.loads(qe_json.read_text()).get("mn_moment_nominal")
        mn = mn_labels(species, static["magnetization"], nominal)
        rec["mn_expected"] = json.dumps(mn["expected"], sort_keys=True)
        rec["mn_found"] = json.dumps(mn["found"], sort_keys=True)
        rec["charge_balance_ok"] = mn["charge_balance_ok"]
        rec["n_mn_label_changed"] = mn["n_mn_label_changed"]
        rec["n_mn_ambiguous"] = len(mn["ambiguous_atoms"])
    else:
        rec["charge_balance_ok"] = None

    disp = cation_displacements(np.array(meta["initial_frac"]), relaxed.frac,
                                relaxed.lattice, species)
    imax = int(np.nanargmax(disp))
    rec["max_cation_displacement_A"] = float(disp[imax])
    rec["max_displacement_species"] = species[imax]
    rec["max_displacement_site_id"] = meta["site_ids"][imax]
    rec["site_check_ok"] = bool(disp[imax] <= C.MAX_CATION_DISPLACEMENT)

    ok = rec.get("charge_balance_ok") and rec["site_check_ok"] \
        and rec.get("relax_converged", True)
    rec["status"] = "accepted" if ok else "flagged"
    return rec


def find_calculations(root: Path) -> list:
    """Every directory under ``root`` that holds a structure.json."""
    return sorted(p.parent for p in Path(root).rglob("structure.json"))


SUMMARY_FIELDS = [
    "calc_id", "composition", "role", "code", "status", "energy_eV", "energy_eV_per_atom",
    "volume_A3", "volume_A3_per_atom", "relax_converged", "charge_balance_ok",
    "mn_expected", "mn_found", "n_mn_label_changed", "n_mn_ambiguous",
    "max_cation_displacement_A", "max_displacement_species",
    "max_displacement_site_id", "site_check_ok", "core_hours",
    "relax1_status", "relax2_status", "static_status", "n_atoms", "path",
]


def write_summary(records: list, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)


def read_summary(path: Path) -> list:
    with open(path) as fh:
        return list(csv.DictReader(fh))
