"""Download the four reference compounds for the stability check from the
Materials Project and save them as POSCARs in references/.

Needs the optional packages:  pip install mp-api pymatgen
and a Materials Project API key (https://next-gen.materialsproject.org/api)
in the MP_API_KEY environment variable.

For each formula the lowest-energy entry (smallest energy above hull) is
taken. Check the chosen polymorphs before running (for example, LiGaO2
should be the beta-NaFeO2-type Pna2_1 structure) and keep
references/sources.csv with the results so the choice is documented.

Usage:
    MP_API_KEY=... python scripts/fetch_reference_structures.py [--out references]
"""

import argparse
import csv
import os
import sys
from pathlib import Path

FORMULAS = ["LiGaO2", "Li2TiO3", "LiMnO2", "Li2MnO3"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="references")
    args = ap.parse_args()
    try:
        from mp_api.client import MPRester
    except ImportError:
        sys.exit("mp-api is not installed: pip install mp-api pymatgen")
    key = os.environ.get("MP_API_KEY")
    if not key:
        sys.exit("set MP_API_KEY to your Materials Project API key")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with MPRester(key) as mpr:
        for formula in FORMULAS:
            docs = mpr.materials.summary.search(
                formula=formula,
                fields=["material_id", "structure", "energy_above_hull", "symmetry"])
            if not docs:
                print(f"{formula}: no entries found")
                continue
            best = min(docs, key=lambda d: d.energy_above_hull)
            path = out / f"{formula}.vasp"
            best.structure.to(filename=str(path), fmt="poscar")
            sg = best.symmetry.symbol if best.symmetry else ""
            rows.append({"formula": formula, "material_id": str(best.material_id),
                         "space_group": sg, "energy_above_hull_eV": best.energy_above_hull,
                         "n_atoms": len(best.structure), "n_candidates": len(docs)})
            print(f"{formula}: {best.material_id} ({sg}), "
                  f"E_hull = {best.energy_above_hull:.3f} eV/atom, {len(best.structure)} atoms")
    with open(out / "sources.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out / 'sources.csv'}")


if __name__ == "__main__":
    main()
