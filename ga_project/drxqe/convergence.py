"""Procedure 3 convergence tests.

* k-point test: five structures relaxed with a 1x1x1 (Gamma) mesh and with
  the 2x2x2 baseline. Gamma is adopted only if energy differences between
  the structures change by less than 1 meV/atom.
* Reliability test: the same five relaxed structures recalculated (energy
  only) at 600 eV and a 3x3x3 mesh. Settings are accepted if energy
  differences change by less than 2 meV/atom.

Both tests compare *differences between structures*, which is what the
cluster expansion uses, not absolute energies.
"""

from __future__ import annotations

import itertools


def pairwise_difference_change(energies_a: dict, energies_b: dict) -> dict:
    """Largest change in E_i - E_j (eV/atom) between two settings.

    ``energies_a`` and ``energies_b`` map structure id -> energy per atom.
    Only ids present in both are used.
    """
    ids = sorted(set(energies_a) & set(energies_b))
    if len(ids) < 2:
        raise ValueError("need at least two structures present in both settings")
    worst, worst_pair = 0.0, None
    rows = []
    for i, j in itertools.combinations(ids, 2):
        da = energies_a[i] - energies_a[j]
        db = energies_b[i] - energies_b[j]
        change = abs(da - db)
        rows.append({"pair": f"{i} - {j}", "diff_a": da, "diff_b": db, "change": change})
        if change > worst:
            worst, worst_pair = change, (i, j)
    return {"ids": ids, "max_change_eV_per_atom": worst, "worst_pair": worst_pair,
            "pairs": rows}


def evaluate(energies_a: dict, energies_b: dict, tolerance: float) -> dict:
    res = pairwise_difference_change(energies_a, energies_b)
    res["tolerance_eV_per_atom"] = tolerance
    res["passed"] = res["max_change_eV_per_atom"] < tolerance
    return res


def format_report(title: str, res: dict, label_a: str, label_b: str) -> str:
    lines = [f"# {title}", "",
             f"Structures: {', '.join(res['ids'])}",
             f"Setting A: {label_a}", f"Setting B: {label_b}", "",
             "| Pair | dE (A), meV/atom | dE (B), meV/atom | Change, meV/atom |",
             "| :- | -: | -: | -: |"]
    for r in res["pairs"]:
        lines.append(f"| {r['pair']} | {1000 * r['diff_a']:.2f} | "
                     f"{1000 * r['diff_b']:.2f} | {1000 * r['change']:.2f} |")
    lines += ["",
              f"Largest change: {1000 * res['max_change_eV_per_atom']:.2f} meV/atom "
              f"(tolerance {1000 * res['tolerance_eV_per_atom']:.1f} meV/atom)",
              f"Result: {'PASS' if res['passed'] else 'FAIL'}", ""]
    return "\n".join(lines)
