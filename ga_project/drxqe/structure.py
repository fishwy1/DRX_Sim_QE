"""Procedure 2: rocksalt supercells, cation arrangements and POSCAR files.

A small numpy-only structure class is used so the code runs without
pymatgen or ASE. POSCAR files written here can be opened in VESTA, ASE or
pymatgen for inspection.

Conventions
-----------
* Lattice vectors are the *rows* of a 3x3 array, in Angstrom.
* ``frac`` holds fractional coordinates, one row per atom.
* ``species`` holds labels such as ``"Li"``, ``"Mn3+"``, ``"Mn4+"``, ``"Ti"``,
  ``"Ga"`` and ``"O"``. VASP only sees the element, so the oxidation-state
  label is kept in a JSON sidecar file next to each POSCAR.
* ``site_ids`` ties each atom to a site of the ideal lattice: 0-79 are cation
  sites and 80-159 are oxygen sites. An atom moved to an interstitial
  (tetrahedral) position keeps the id of the octahedral site it came from.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import constants as C
from .compositions import Composition, element_of

# Order of oxidation-state labels inside the Mn block of a POSCAR
_SPECIES_SORT = {s: i for i, s in enumerate(
    ["Li", "Mn2+", "Mn3+", "Mn4+", "Ti", "Ga", "Nb", "O"])}


# ---------------------------------------------------------------------------
# Structure container
# ---------------------------------------------------------------------------
@dataclass
class Structure:
    lattice: np.ndarray
    frac: np.ndarray
    species: list
    site_ids: list = field(default_factory=list)

    def __post_init__(self):
        self.lattice = np.asarray(self.lattice, dtype=float).reshape(3, 3)
        self.frac = np.asarray(self.frac, dtype=float).reshape(-1, 3)
        self.species = list(self.species)
        if not self.site_ids:
            self.site_ids = list(range(len(self.species)))
        if not (len(self.species) == len(self.frac) == len(self.site_ids)):
            raise ValueError("species, frac and site_ids must have equal length")

    # ----- basic properties ------------------------------------------------
    def __len__(self) -> int:
        return len(self.species)

    @property
    def elements(self) -> list:
        return [element_of(s) for s in self.species]

    @property
    def cart(self) -> np.ndarray:
        return self.frac @ self.lattice

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.lattice)))

    def copy(self) -> "Structure":
        return Structure(self.lattice.copy(), self.frac.copy(),
                         list(self.species), list(self.site_ids))

    def species_counts(self) -> dict:
        out: dict = {}
        for s in self.species:
            out[s] = out.get(s, 0) + 1
        return out

    def index_of_site(self, site_id: int) -> int:
        return self.site_ids.index(site_id)

    # ----- ordering --------------------------------------------------------
    def sorted_for_poscar(self) -> "Structure":
        """Group atoms by element (constants.ELEMENT_ORDER), then by label,
        then by site id. Every POSCAR in the project uses this order."""
        order = sorted(range(len(self)), key=lambda i: (
            C.ELEMENT_ORDER.index(self.elements[i]),
            _SPECIES_SORT.get(self.species[i], 99),
            self.site_ids[i]))
        return Structure(self.lattice, self.frac[order],
                         [self.species[i] for i in order],
                         [self.site_ids[i] for i in order])

    # ----- POSCAR I/O ------------------------------------------------------
    def element_blocks(self) -> list:
        """[(element, count), ...] in file order. Requires grouped atoms."""
        blocks: list = []
        for el in self.elements:
            if blocks and blocks[-1][0] == el:
                blocks[-1][1] += 1
            else:
                if any(b[0] == el for b in blocks):
                    raise ValueError("atoms are not grouped by element; "
                                     "call sorted_for_poscar() first")
                blocks.append([el, 1])
        return [tuple(b) for b in blocks]

    def to_poscar(self, comment: str = "DRX structure") -> str:
        blocks = self.element_blocks()
        lines = [comment, "1.0"]
        lines += ["  " + " ".join(f"{x:16.10f}" for x in row) for row in self.lattice]
        lines.append("  " + " ".join(f"{el:>4s}" for el, _ in blocks))
        lines.append("  " + " ".join(f"{n:>4d}" for _, n in blocks))
        lines.append("Direct")
        lines += ["  " + " ".join(f"{x:14.10f}" for x in row) for row in self.frac]
        return "\n".join(lines) + "\n"

    def metadata(self) -> dict:
        return {"species": self.species, "site_ids": self.site_ids}

    def write(self, directory: Path, comment: str = "DRX structure",
              extra_metadata: dict | None = None) -> None:
        """Write POSCAR plus ``structure.json`` (labels, site ids, extras)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        s = self.sorted_for_poscar()
        (directory / "POSCAR").write_text(s.to_poscar(comment))
        meta = s.metadata()
        meta["initial_frac"] = s.frac.tolist()
        meta["initial_lattice"] = s.lattice.tolist()
        if extra_metadata:
            meta.update(extra_metadata)
        (directory / "structure.json").write_text(json.dumps(meta, indent=1))


def read_poscar(path_or_text, species: list | None = None,
                site_ids: list | None = None) -> Structure:
    """Read a VASP 5 POSCAR/CONTCAR.

    ``species`` and ``site_ids`` (for example from ``structure.json``)
    replace the plain element labels when given. VASP keeps atom order, so
    the labels of a POSCAR also apply to its CONTCAR.
    """
    text = Path(path_or_text).read_text() if _is_path(path_or_text) else str(path_or_text)
    lines = [ln for ln in text.splitlines()]
    scale = float(lines[1].split()[0])
    lattice = np.array([[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)])
    if scale < 0:  # negative scale = target volume
        lattice *= (-scale / abs(np.linalg.det(lattice))) ** (1 / 3)
    else:
        lattice *= scale
    elements = lines[5].split()
    if not elements[0].isalpha():
        raise ValueError("POSCAR has no element line (VASP 4 format is not supported)")
    counts = [int(x) for x in lines[6].split()]
    i = 7
    if lines[i].strip()[0] in "sS":  # selective dynamics
        i += 1
    cartesian = lines[i].strip()[0] in "cCkK"
    n = sum(counts)
    coords = np.array([[float(x) for x in lines[i + 1 + k].split()[:3]] for k in range(n)])
    if cartesian:
        coords = coords * (scale if scale > 0 else 1.0)
        frac = coords @ np.linalg.inv(lattice)
    else:
        frac = coords
    els = [el for el, c in zip(elements, counts) for _ in range(c)]
    if species is not None:
        if [element_of(s) for s in species] != els:
            raise ValueError("species labels do not match the POSCAR elements")
        els = list(species)
    return Structure(lattice, frac, els, list(site_ids) if site_ids else [])


def read_structure_dir(directory: Path, filename: str = "POSCAR") -> Structure:
    """Read ``filename`` from a structure directory with its labels."""
    directory = Path(directory)
    meta = json.loads((directory / "structure.json").read_text())
    return read_poscar(directory / filename, meta["species"], meta["site_ids"])


def _is_path(x) -> bool:
    if isinstance(x, Path):
        return True
    return isinstance(x, str) and "\n" not in x and len(x) < 4096 and Path(x).exists()


# ---------------------------------------------------------------------------
# Lattice geometry
# ---------------------------------------------------------------------------
def primitive_rocksalt_lattice(a: float = C.LATTICE_CONSTANT) -> np.ndarray:
    """Primitive FCC vectors a/2 (0,1,1), (1,0,1), (1,1,0)."""
    return 0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float)


def ideal_supercell(a: float = C.LATTICE_CONSTANT,
                    diag: tuple = C.SUPERCELL_DIAGONAL):
    """Return (lattice, cation_frac, oxygen_frac) for the ideal supercell.

    Cations sit at the primitive-cell origin and O at (1/2, 1/2, 1/2) of the
    primitive cell, which is the (a/2, a/2, a/2) anion site of rocksalt.
    Cation site k and oxygen site k come from the same primitive cell.
    """
    prim = primitive_rocksalt_lattice(a)
    d = np.array(diag, dtype=float)
    lattice = prim * d[:, None]
    cells = np.array(list(itertools.product(*(range(n) for n in diag))), dtype=float)
    cation_frac = cells / d
    oxygen_frac = (cells + 0.5) / d
    return lattice, cation_frac, oxygen_frac


def lattice_points_within(lattice: np.ndarray, n: int = 3) -> np.ndarray:
    """Integer combinations of lattice vectors with coefficients in [-n, n]."""
    rng = range(-n, n + 1)
    ijk = np.array([v for v in itertools.product(rng, rng, rng) if any(v)], dtype=float)
    return ijk @ lattice


def shortest_periodic_distance(lattice: np.ndarray) -> float:
    """Distance from an atom to its nearest periodic copy (Angstrom)."""
    return float(np.min(np.linalg.norm(lattice_points_within(lattice), axis=1)))


def minimum_image_vectors(frac_from: np.ndarray, frac_to: np.ndarray,
                          lattice: np.ndarray) -> np.ndarray:
    """Shortest Cartesian vectors from each ``frac_from`` row to ``frac_to``.

    Checks the 27 neighbouring images, which is exact for the nearly cubic
    supercells used here.
    """
    frac_from = np.atleast_2d(frac_from)
    frac_to = np.atleast_2d(frac_to)
    d = frac_to - frac_from
    d -= np.round(d)
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)
    cand = (d[:, None, :] + shifts[None, :, :]) @ lattice  # (N, 27, 3)
    best = np.argmin(np.linalg.norm(cand, axis=2), axis=1)
    return cand[np.arange(len(d)), best]


def octahedral_to_tetrahedral_distance(a: float = C.LATTICE_CONSTANT) -> float:
    return a * np.sqrt(3) / 4


# ---------------------------------------------------------------------------
# Building cation arrangements
# ---------------------------------------------------------------------------
def build_structure(cation_species: list, a: float = C.LATTICE_CONSTANT,
                    diag: tuple = C.SUPERCELL_DIAGONAL) -> Structure:
    """Place ``cation_species[k]`` on cation site k and O on every anion site."""
    lattice, cfrac, ofrac = ideal_supercell(a, diag)
    if len(cation_species) != len(cfrac):
        raise ValueError(f"need {len(cfrac)} cation labels, got {len(cation_species)}")
    n = len(cfrac)
    frac = np.vstack([cfrac, ofrac])
    species = list(cation_species) + ["O"] * len(ofrac)
    return Structure(lattice, frac, species, list(range(n + len(ofrac))))


def random_arrangement(comp: Composition, rng: np.random.Generator) -> list:
    """Cation labels for the 80 sites, randomly permuted."""
    labels = np.array(comp.cation_species_list(), dtype=object)
    return list(labels[rng.permutation(len(labels))])


def random_structures(comp: Composition, n: int, seed: int,
                      a: float = C.LATTICE_CONSTANT) -> list:
    """``n`` distinct random arrangements of ``comp`` (round 1 of Procedure 2)."""
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    attempts = 0
    while len(out) < n:
        attempts += 1
        if attempts > 100 * n:
            raise RuntimeError("could not generate enough distinct arrangements")
        arr = random_arrangement(comp, rng)
        key = tuple(arr)
        if key in seen:
            continue
        seen.add(key)
        out.append(build_structure(arr, a))
    return out


def swap_partner(structure: Structure, rng: np.random.Generator,
                 a_label: str = "Ga", b_label: str = "Ti") -> tuple:
    """Copy of ``structure`` with one random ``a_label`` and one random
    ``b_label`` exchanged (dopant-signal test pairs, Procedure 5).

    Returns (new_structure, site_id_of_a, site_id_of_b) using the site ids
    of the original positions.
    """
    ia = [i for i, s in enumerate(structure.species) if s == a_label]
    ib = [i for i, s in enumerate(structure.species) if s == b_label]
    if not ia or not ib:
        raise ValueError(f"structure needs at least one {a_label} and one {b_label}")
    i, j = int(rng.choice(ia)), int(rng.choice(ib))
    new = structure.copy()
    new.species[i], new.species[j] = new.species[j], new.species[i]
    return new, structure.site_ids[i], structure.site_ids[j]


# ---------------------------------------------------------------------------
# Tetrahedral sites (used by the Ga site check)
# ---------------------------------------------------------------------------
_TET_DIRECTIONS = np.array(list(itertools.product((-1, 1), repeat=3)), dtype=float)


def tetrahedra_around_site(site_id: int, a: float = C.LATTICE_CONSTANT,
                           diag: tuple = C.SUPERCELL_DIAGONAL) -> list:
    """The 8 tetrahedral sites that share a corner with cation ``site_id``.

    Returns a list of dicts with the ideal Cartesian offset of the
    tetrahedron centre from the cation and the site ids of its 4 cation
    corners (``site_id`` first). Ids refer to the ideal supercell.
    """
    lattice, cfrac, _ = ideal_supercell(a, diag)
    centre = cfrac[site_id]
    out = []
    for direction in _TET_DIRECTIONS:
        offset = 0.25 * a * direction
        tet_frac = centre + offset @ np.linalg.inv(lattice)
        vecs = minimum_image_vectors(np.repeat(tet_frac[None], len(cfrac), 0), cfrac, lattice)
        dist = np.linalg.norm(vecs, axis=1)
        corners = [int(k) for k in np.argsort(dist)[:4]]
        target = octahedral_to_tetrahedral_distance(a)
        if not np.allclose(dist[corners], target, atol=1e-6):
            raise RuntimeError("tetrahedron corners not found; check the lattice")
        corners.remove(site_id)
        out.append({"direction": direction.astype(int).tolist(),
                    "corner_site_ids": [site_id] + sorted(corners)})
    return out
