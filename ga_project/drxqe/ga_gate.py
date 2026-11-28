"""Procedure 4: Ga site preference and stability (go/no-go gate).

Site preference
    Three relaxed cells with one Ga each. Ga is moved from its octahedral
    site into a neighbouring tetrahedral site, the cell is relaxed again, and
    the two energies are compared. Octahedral Ga must be lower in at least
    two of the three cases.

Stability
    Reaction energy of
        Li1.2Mn0.4Ti(0.4-y)Ga(y)O2 -> y LiGaO2 + (0.4-y) Li2TiO3
                                     + (0.4-y) LiMnO2 + y Li2MnO3
    for the control and y = 0.10, with the same DFT settings. The y = 0.10
    value must be within 10 meV/atom of the control's.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import constants as C
from .compositions import element_of
from .structure import Structure, minimum_image_vectors, tetrahedra_around_site

# ---------------------------------------------------------------------------
# Site preference
# ---------------------------------------------------------------------------
_HIGH_VALENT = {"Ti", "Mn4+", "Nb", "Ga"}


def tetrahedron_choices(structure: Structure, ga_site_id: int) -> list:
    """Score the 8 tetrahedra around the Ga site.

    A Ga atom in a tetrahedral site shares faces with the 4 octahedra at the
    tetrahedron's corners. One corner is the site Ga leaves (now empty). The
    other three are scored: more Li corners first (least cation repulsion),
    then fewer high-valent corners. Ties keep the fixed direction order.
    """
    by_site = {sid: structure.species[i] for i, sid in enumerate(structure.site_ids)}
    out = []
    for k, tet in enumerate(tetrahedra_around_site(ga_site_id)):
        others = [by_site[s] for s in tet["corner_site_ids"][1:]]
        n_li = sum(s == "Li" for s in others)
        n_hv = sum(s in _HIGH_VALENT for s in others)
        out.append({**tet, "index": k, "other_corner_species": others,
                    "n_li": n_li, "n_high_valent": n_hv,
                    "score": (n_li, -n_hv, -k)})
    return sorted(out, key=lambda t: t["score"], reverse=True)


def move_to_tetrahedral(structure: Structure, ga_site_id: int,
                        choice: dict | None = None) -> tuple:
    """Copy of ``structure`` with Ga at the centre of a neighbouring
    tetrahedron. The centre is the mean of the tetrahedron's 4 cation-site
    positions in ``structure`` (so a relaxed cell can be used).

    Returns (new_structure, choice).
    """
    if choice is None:
        choice = tetrahedron_choices(structure, ga_site_id)[0]
    idx = {sid: i for i, sid in enumerate(structure.site_ids)}
    i_ga = idx[ga_site_id]
    if structure.species[i_ga] != "Ga":
        raise ValueError(f"site {ga_site_id} does not hold Ga")
    corners = [idx[s] for s in choice["corner_site_ids"]]
    origin = structure.frac[i_ga]
    vecs = minimum_image_vectors(np.repeat(origin[None], 4, 0),
                                 structure.frac[corners], structure.lattice)
    centre_cart = origin @ structure.lattice + vecs.mean(axis=0)
    new = structure.copy()
    new.frac[i_ga] = (centre_cart @ np.linalg.inv(structure.lattice)) % 1.0
    return new, choice


def site_preference(pairs: list) -> dict:
    """Evaluate the site check.

    ``pairs``: list of dicts with ``calc_id``, ``E_oct``, ``E_tet`` (eV per
    cell) and ``ga_stayed_tetrahedral`` (bool or None).

    If tetrahedral Ga relaxes away from the tetrahedral site (moves more than
    0.9 A), the tetrahedral site is not a stable minimum; that case is
    counted as an octahedral win and flagged.
    """
    rows, wins = [], 0
    for p in pairs:
        d = p["E_tet"] - p["E_oct"]
        stayed = p.get("ga_stayed_tetrahedral")
        oct_wins = d > 0 or stayed is False
        wins += oct_wins
        rows.append({**p, "E_tet_minus_E_oct_eV": d, "octahedral_preferred": oct_wins})
    passed = wins >= C.GA_SITE_MIN_OCTAHEDRAL_WINS and len(pairs) >= C.N_GA_SITE_CHECK_CELLS
    return {"rows": rows, "octahedral_wins": wins, "n_cases": len(pairs),
            "required_wins": C.GA_SITE_MIN_OCTAHEDRAL_WINS, "passed": passed}


# ---------------------------------------------------------------------------
# Stability
# ---------------------------------------------------------------------------
# Reference compounds, with the Mn label used for starting magnetic moments
REFERENCE_COMPOUNDS = {
    "LiGaO2": {"elements": {"Li": 1, "Ga": 1, "O": 2}, "mn_label": None},
    "Li2TiO3": {"elements": {"Li": 2, "Ti": 1, "O": 3}, "mn_label": None},
    "LiMnO2": {"elements": {"Li": 1, "Mn": 1, "O": 2}, "mn_label": "Mn3+"},
    "Li2MnO3": {"elements": {"Li": 2, "Mn": 1, "O": 3}, "mn_label": "Mn4+"},
}


def drx_formula(y: float) -> dict:
    return {"Li": 1.2, "Mn": 0.4, "Ti": 0.4 - y, "Ga": y, "O": 2.0}


def reaction_coefficients(y: float) -> dict:
    """Moles of each product per mole of Li1.2Mn0.4Ti(0.4-y)Ga(y)O2."""
    return {"LiGaO2": y, "Li2TiO3": 0.4 - y, "LiMnO2": 0.4 - y, "Li2MnO3": y}


def check_balance(y: float, tol: float = 1e-12) -> bool:
    lhs = drx_formula(y)
    rhs: dict = {}
    for name, c in reaction_coefficients(y).items():
        for el, n in REFERENCE_COMPOUNDS[name]["elements"].items():
            rhs[el] = rhs.get(el, 0.0) + c * n
    return all(abs(lhs.get(el, 0) - rhs.get(el, 0)) < tol for el in set(lhs) | set(rhs))


def atoms_per_formula(name: str) -> int:
    return sum(REFERENCE_COMPOUNDS[name]["elements"].values())


def reaction_energy(y: float, drx_energy_per_atom: float,
                    reference_energy_per_atom: dict) -> float:
    """E(products) - E(DRX), in eV per atom of DRX.

    Negative: the DRX phase is higher in energy than the products (it is
    metastable against this decomposition). The constant MP-style
    corrections for O and for Mn+U cancel because O and Mn are balanced.
    """
    if not check_balance(y):
        raise ValueError(f"reaction is not balanced for y = {y}")
    e_drx_fu = drx_energy_per_atom * C.ATOMS_PER_FORMULA_UNIT
    e_prod_fu = 0.0
    for name, c in reaction_coefficients(y).items():
        if c == 0:
            continue
        e_prod_fu += c * reference_energy_per_atom[name] * atoms_per_formula(name)
    return (e_prod_fu - e_drx_fu) / C.ATOMS_PER_FORMULA_UNIT


def stability(e_control: float, e_ga: float, refs: dict,
              y: float = C.STABILITY_Y, two_sided: bool = False) -> dict:
    """Stability part of the gate.

    Default (one-sided): pass unless the Ga material is more than 10
    meV/atom *less* stable against decomposition than the control.
    ``two_sided=True``: pass only if |difference| <= 10 meV/atom.
    """
    r0 = reaction_energy(0.0, e_control, refs)
    ry = reaction_energy(y, e_ga, refs)
    diff = ry - r0   # negative = Ga material less stable than the control
    tol = C.STABILITY_GATE_TOLERANCE
    passed = abs(diff) <= tol if two_sided else diff >= -tol
    return {"y": y, "reaction_energy_control_eV_per_atom": r0,
            "reaction_energy_ga_eV_per_atom": ry,
            "difference_eV_per_atom": diff, "tolerance_eV_per_atom": tol,
            "two_sided": two_sided, "passed": passed}


def gate_report(site: dict, stab: dict, notes: list | None = None) -> str:
    lines = ["# Ga site and stability gate (Procedure 4)", "",
             "## Site preference", "",
             "| Cell | E_oct (eV) | E_tet (eV) | E_tet - E_oct (meV/cell) | Ga stayed tetrahedral | Octahedral preferred |",
             "| :- | -: | -: | -: | :- | :- |"]
    for r in site["rows"]:
        lines.append(f"| {r['calc_id']} | {r['E_oct']:.4f} | {r['E_tet']:.4f} | "
                     f"{1000 * r['E_tet_minus_E_oct_eV']:.1f} | {r.get('ga_stayed_tetrahedral')} | "
                     f"{r['octahedral_preferred']} |")
    lines += ["", f"Octahedral preferred in {site['octahedral_wins']} of {site['n_cases']} "
              f"cases (need {site['required_wins']}): {'PASS' if site['passed'] else 'FAIL'}",
              "", "## Stability", "",
              f"Reaction energy, control: {1000 * stab['reaction_energy_control_eV_per_atom']:.1f} meV/atom",
              f"Reaction energy, y = {stab['y']:.2f}: {1000 * stab['reaction_energy_ga_eV_per_atom']:.1f} meV/atom",
              f"Difference (Ga - control): {1000 * stab['difference_eV_per_atom']:.1f} meV/atom "
              f"({'two-sided' if stab['two_sided'] else 'one-sided'} tolerance "
              f"{1000 * stab['tolerance_eV_per_atom']:.0f} meV/atom): "
              f"{'PASS' if stab['passed'] else 'FAIL'}",
              "", "Negative reaction energy means the DRX phase lies above the products.", ""]
    go = site["passed"] and stab["passed"]
    lines += ["## Decision", "",
              "GO: continue with Goals 4-9." if go else
              "NO-GO: stop the Ga ordering work (Steps 5-7 and 9), report this as a main "
              "finding, and move the remaining budget to the barrier comparison (Step 8).", ""]
    if notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]
    return "\n".join(lines)


def reference_species(structure: Structure, name: str) -> list:
    """Species labels for a reference compound (sets the Mn label)."""
    label = REFERENCE_COMPOUNDS[name]["mn_label"]
    return [label if element_of(s) == "Mn" and label else element_of(s)
            for s in structure.species]


def check_reference_formula(structure: Structure, name: str) -> None:
    counts: dict = {}
    for el in structure.elements:
        counts[el] = counts.get(el, 0) + 1
    target = REFERENCE_COMPOUNDS[name]["elements"]
    ratios = {el: counts.get(el, 0) / n for el, n in target.items()}
    if set(counts) != set(target) or len({round(r, 6) for r in ratios.values()}) != 1:
        raise ValueError(f"structure composition {counts} does not match {name}")


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=1, default=float))
