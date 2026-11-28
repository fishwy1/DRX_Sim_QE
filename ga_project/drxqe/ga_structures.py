"""Read the ready-made structures in ``ga_project/structures``.

``build_structures.py`` writes one folder per structure::

    structures/<composition>/sNNN/POSCAR      VASP 5 format, atoms grouped Li, Mn, Ti, Ga, O
    structures/<composition>/sNNN/meta.json   site_labels (80 cation labels in site order),
                                              mn_start_moments, counts, composition
    structures/manifest.json                  list of all structures

The rest of this package needs, for every atom, its oxidation-state label
(``Mn3+``/``Mn4+``) and the id of the lattice site it sits on. This module
recovers both by matching each POSCAR position to the ideal lattice, then
checks the result against ``meta.json``. Anything inconsistent raises an
error instead of producing a wrong calculation.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from . import constants as C
from .compositions import element_of, get_composition
from .structure import Structure, ideal_supercell, read_poscar

PROJECT_DIR = Path(__file__).resolve().parent.parent
STRUCTURES_DIR = PROJECT_DIR / "structures"

# meta.json labels -> labels used in this package
LABELS = {"Li": "Li", "Mn3": "Mn3+", "Mn4": "Mn4+", "Mn2": "Mn2+",
          "Ti": "Ti", "Ga": "Ga", "Nb": "Nb"}


def list_structures(root: Path = STRUCTURES_DIR, compositions=None) -> list:
    """[(composition, structure_id, folder), ...] in manifest order."""
    root = Path(root)
    manifest = root / "manifest.json"
    if manifest.exists():
        entries = [(e["composition"], e["id"]) for e in json.loads(manifest.read_text())]
    else:
        entries = [(p.parent.name, p.name) for p in sorted(root.glob("*/s*")) if p.is_dir()]
    out = []
    for comp, sid in entries:
        if compositions and comp not in compositions:
            continue
        out.append((comp, sid, root / comp / sid))
    return out


def _site_index(frac: np.ndarray, sites: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    """Index of the ideal site under each position (fractional coordinates)."""
    d = frac[:, None, :] - sites[None, :, :]
    d -= np.round(d)
    dist = np.abs(d).max(axis=2)
    idx = dist.argmin(axis=1)
    if np.any(dist[np.arange(len(frac)), idx] > tol):
        raise ValueError("a POSCAR position is not on the ideal rocksalt lattice "
                         "(this reader is for unrelaxed ga_project structures)")
    return idx


def read_ga_structure(folder: Path) -> tuple:
    """(Structure, meta) for one ga_project structure folder.

    Atom order is kept exactly as in the POSCAR. Species labels and site ids
    come from matching positions to the ideal lattice and reading
    ``meta.json``.
    """
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    s = read_poscar(folder / "POSCAR")
    lattice, cfrac, ofrac = ideal_supercell()
    if not np.allclose(s.lattice, lattice, atol=1e-6):
        raise ValueError(f"{folder}: cell differs from the 4x4x5 rocksalt cell (a = {C.LATTICE_CONSTANT} A)")
    labels = meta["site_labels"]
    if len(labels) != C.N_CATION_SITES:
        raise ValueError(f"{folder}: meta.json has {len(labels)} site labels, expected 80")

    is_o = np.array([el == "O" for el in s.elements])
    cat_idx = _site_index(s.frac[~is_o], cfrac)
    o_idx = _site_index(s.frac[is_o], ofrac)
    if len(set(cat_idx)) != C.N_CATION_SITES or len(set(o_idx)) != C.N_OXYGEN:
        raise ValueError(f"{folder}: two atoms share a site, or a site is empty")

    species, site_ids = [], []
    ci = oi = 0
    for el in s.elements:
        if el == "O":
            species.append("O")
            site_ids.append(C.N_CATION_SITES + int(o_idx[oi]))
            oi += 1
        else:
            site = int(cat_idx[ci])
            lab = LABELS[labels[site]]
            if element_of(lab) != el:
                raise ValueError(f"{folder}: POSCAR has {el} on site {site}, meta.json says {labels[site]}")
            species.append(lab)
            site_ids.append(site)
            ci += 1

    # Mn starting moments in meta.json follow the POSCAR Mn order
    mn = [sp for sp in species if element_of(sp) == "Mn"]
    want = [C.INITIAL_MAGMOM[sp] for sp in mn]
    if "mn_start_moments" in meta and [float(x) for x in meta["mn_start_moments"]] != want:
        raise ValueError(f"{folder}: mn_start_moments do not match the Mn3+/Mn4+ labels")

    comp = get_composition(meta["composition"])
    counts = {}
    for sp in species:
        counts[sp] = counts.get(sp, 0) + 1
    if counts != comp.counts:
        raise ValueError(f"{folder}: atom counts {counts} differ from {comp.name} {comp.counts}")
    return Structure(s.lattice, s.frac, species, site_ids), meta


def prepare_calculation(folder: Path, dst: Path, extra: dict | None = None) -> Structure:
    """Make a calculation folder from a ga_project structure.

    Copies the POSCAR unchanged and writes ``structure.json`` (labels, site
    ids, starting coordinates), which the input writers and checks read.
    """
    folder, dst = Path(folder), Path(dst)
    s, meta = read_ga_structure(folder)
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(folder / "POSCAR", dst / "POSCAR")
    info = {"species": s.species, "site_ids": s.site_ids,
            "initial_frac": s.frac.tolist(), "initial_lattice": s.lattice.tolist(),
            "composition": meta["composition"], "source": str(folder)}
    if extra:
        info.update(extra)
    (dst / "structure.json").write_text(json.dumps(info, indent=1))
    return s
