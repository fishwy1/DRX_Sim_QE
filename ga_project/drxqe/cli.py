"""Quantum ESPRESSO workflow for ga_project: ``python -m drxqe <command> ...``

Run from the ga_project folder. ``python -m drxqe --help`` lists the
commands; the repository README gives the order to run them in.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from . import constants as C
from . import convergence, ga_gate, outputs, qe_inputs, slurm
from .compositions import ALL_COMPOSITIONS, STUDY_COMPOSITIONS
from .ga_structures import (STRUCTURES_DIR, list_structures, prepare_calculation,
                            read_ga_structure)
from .structure import read_poscar, read_structure_dir


# ---------------------------------------------------------------------------
# Compositions and ready-made structures
# ---------------------------------------------------------------------------
def cmd_compositions(args):
    rows = [c.summary_row() for c in ALL_COMPOSITIONS.values()]
    cols = list(rows[0])
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


def _select(args, compositions) -> list:
    entries = list_structures(Path(args.structures), compositions)
    if args.ids:
        entries = [e for e in entries if e[1] in args.ids]
    elif args.n is not None:
        per: dict = {}
        keep = []
        for e in entries:
            per[e[0]] = per.get(e[0], 0) + 1
            if per[e[0]] <= args.n:
                keep.append(e)
        entries = keep
    if not entries:
        sys.exit("no structures selected")
    return entries


def cmd_check_structures(args):
    """Read every ready-made structure and run the consistency checks."""
    entries = list_structures(Path(args.structures))
    counts: dict = {}
    for comp, sid, folder in entries:
        read_ga_structure(folder)      # raises with the reason if anything is off
        counts[comp] = counts.get(comp, 0) + 1
    print(f"{len(entries)} structures passed: " +
          ", ".join(f"{k} {v}" for k, v in counts.items()))


def cmd_prepare(args):
    out = Path(args.out)
    entries = _select(args, args.compositions)
    manifest = []
    for comp, sid, folder in entries:
        cid = f"{comp}_{sid}"
        prepare_calculation(folder, out / comp / cid,
                            {"structure_id": sid, "round": 1, "role": "random"})
        manifest.append({"calc_id": cid, "composition": comp, "structure_id": sid,
                         "role": "random", "source": str(folder)})
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    per: dict = {}
    for m in manifest:
        per[m["composition"]] = per.get(m["composition"], 0) + 1
    print("prepared " + ", ".join(f"{k} {v}" for k, v in per.items()) + f" under {out}")
    print("next: python -m drxqe write-inputs " + str(out))


# ---------------------------------------------------------------------------
# Inputs and collection
# ---------------------------------------------------------------------------
def _calc_dirs(args) -> list:
    out = []
    for d in (Path(x) for x in args.dirs):
        if (d / "structure.json").exists():
            out.append(d)
        else:
            out.extend(outputs.find_calculations(d))
    if not out:
        sys.exit("no calculation directories (with structure.json) found")
    return out


def _write_inputs(calc_dir: Path, structure, kpoints, workflow, args, cluster,
                  high_cutoff: bool = False):
    """Write one calculation's pw.x inputs and job.slurm.

    ``high_cutoff`` raises both cutoffs by 600/520 (the plan's 520 -> 600 eV
    reliability step).
    """
    settings = qe_inputs.load_qe_settings(getattr(args, "qe_settings", None))
    scale = C.RELIABILITY_ENCUT / C.ENCUT if high_cutoff else 1.0
    stages = qe_inputs.write_calculation(calc_dir, structure, kpoints=kpoints,
                                         workflow=workflow, ecut_scale=scale,
                                         settings=settings)
    slurm.write_job_script(calc_dir, stages, cluster)
    return stages


def cmd_write_inputs(args):
    cluster = slurm.load_cluster(args.cluster)
    n = 0
    for d in _calc_dirs(args):
        s = read_structure_dir(d)
        meta = json.loads((d / "structure.json").read_text())
        mesh = tuple(args.kpoints) if args.kpoints else tuple(meta.get("kpoints", C.KPOINT_BASELINE))
        _write_inputs(d, s, mesh, args.workflow, args, cluster)
        n += 1
    print(f"wrote {args.workflow} Quantum ESPRESSO inputs for {n} calculations")


def cmd_collect(args):
    recs = [outputs.collect_calculation(d) for d in outputs.find_calculations(args.root)]
    outputs.write_summary(recs, args.out)
    counts: dict = {}
    for r in recs:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    hours = sum(r.get("core_hours", 0) for r in recs)
    print(f"{len(recs)} calculations: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print(f"core-hours logged: {hours:.1f}")
    for r in recs:
        if r["status"] == "flagged":
            why = []
            if not r.get("charge_balance_ok"):
                why.append(f"Mn labels {r.get('mn_found')} vs expected {r.get('mn_expected')}")
            if not r.get("site_check_ok"):
                why.append(f"{r['max_displacement_species']} moved "
                           f"{r['max_cation_displacement_A']:.2f} A")
            if r.get("relax_converged") is False:
                why.append("relax2 did not converge")
            print(f"  flagged {r['calc_id']}: " + "; ".join(why))
    print(f"wrote {args.out}")


# ---------------------------------------------------------------------------
# Convergence tests
# ---------------------------------------------------------------------------
def _default_convergence_ids(source: Path) -> list:
    """2 control, 1 y0.05, 2 y0.10 from a prepared round."""
    want = {"control": 2, "y0.05": 1, "y0.10": 2}
    rows = list(csv.DictReader(open(source / "manifest.csv")))
    ids = []
    for comp, k in want.items():
        ids += [r["calc_id"] for r in rows if r["composition"] == comp][:k]
    return ids


def cmd_convergence_setup(args):
    source, out = Path(args.source), Path(args.out)
    ids = args.ids or _default_convergence_ids(source)
    cluster = slurm.load_cluster(args.cluster)
    for mesh in (C.KPOINT_GAMMA_ONLY, C.KPOINT_BASELINE):
        tag = "k" + "".join(map(str, mesh))
        for cid in ids:
            src = next(source.glob(f"*/{cid}"), None)
            if src is None:
                sys.exit(f"structure {cid} not found under {source}")
            dst = out / "kpoints" / tag / cid
            dst.mkdir(parents=True, exist_ok=True)
            for f in ("POSCAR", "structure.json"):
                shutil.copy(src / f, dst / f)
            _write_inputs(dst, read_structure_dir(dst), mesh, "full", args, cluster)
    print(f"k-point test: {len(ids)} structures x 2 meshes under {out / 'kpoints'}")
    print("structures: " + ", ".join(ids))


def cmd_reliability_setup(args):
    relaxed, out = Path(args.relaxed), Path(args.out)
    cluster = slurm.load_cluster(args.cluster)
    n = 0
    for d in outputs.find_calculations(relaxed):
        geom = d / "static" / "POSCAR"
        if not geom.exists():
            print(f"skipping {d.name}: no relaxed structure yet")
            continue
        meta = json.loads((d / "structure.json").read_text())
        s = read_poscar(geom, meta["species"], meta["site_ids"])
        dst = out / d.name
        meta_out = {k: v for k, v in meta.items() if k not in ("initial_frac", "initial_lattice")}
        meta_out["role"] = "reliability"
        s.write(dst, f"{d.name} reliability", meta_out)
        _write_inputs(dst, read_structure_dir(dst), C.RELIABILITY_KPOINTS, "static",
                      args, cluster, high_cutoff=True)
        n += 1
    print(f"reliability test: {n} scf runs at {C.RELIABILITY_ENCUT}/{C.ENCUT} x the "
          f"cutoffs, {'x'.join(map(str, C.RELIABILITY_KPOINTS))} mesh under {out}")


def _energies(root: Path) -> dict:
    out = {}
    for d in outputs.find_calculations(root):
        r = outputs.collect_calculation(d)
        if r.get("energy_eV_per_atom") is not None:
            out[r["calc_id"]] = r["energy_eV_per_atom"]
    return out


def cmd_convergence_report(args):
    if args.test == "kpoints":
        a = _energies(Path(args.dir) / "k111")
        b = _energies(Path(args.dir) / "k222")
        res = convergence.evaluate(a, b, C.KPOINT_TEST_TOLERANCE)
        text = convergence.format_report("k-point test (Procedure 3)", res,
                                         "1x1x1 (Gamma)", "2x2x2 (baseline)")
        text += ("Decision: use the Gamma point for production runs.\n" if res["passed"] else
                 "Decision: keep the 2x2x2 mesh; relaxation and barrier costs roughly "
                 "double (see Computing Budget).\n")
    else:
        if not args.baseline:
            sys.exit("--baseline is required for the reliability report")
        a = _energies(Path(args.baseline))
        b = _energies(Path(args.high))
        res = convergence.evaluate(a, b, C.RELIABILITY_TOLERANCE)
        text = convergence.format_report("Reliability test (Procedure 3)", res,
                                         "production cutoffs",
                                         f"cutoffs x {C.RELIABILITY_ENCUT}/{C.ENCUT}, 3x3x3")
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")


# ---------------------------------------------------------------------------
# Ga site and stability gate
# ---------------------------------------------------------------------------
def cmd_ga_site_prepare(args):
    """Octahedral one-Ga cells from the ready-made y0.025 structures."""
    out = Path(args.out)
    entries = list_structures(Path(args.structures), ["y0.025"])
    if args.ids:
        entries = [e for e in entries if e[1] in args.ids]
    else:
        entries = entries[:C.N_GA_SITE_CHECK_CELLS]
    if len(entries) < C.N_GA_SITE_CHECK_CELLS:
        print(f"warning: the plan uses {C.N_GA_SITE_CHECK_CELLS} cells; "
              f"{len(entries)} selected")
    for k, (comp, sid, folder) in enumerate(entries):
        cid = f"ga_oct_{sid}"
        prepare_calculation(folder, out / "oct" / cid,
                            {"structure_id": sid, "role": "ga_octahedral", "pair_id": k})
    print(f"prepared {len(entries)} one-Ga octahedral cells under {out / 'oct'} "
          f"({', '.join(e[1] for e in entries)})")
    print("relax these first, then run: python -m drxqe ga-site tetrahedral")


def cmd_ga_site_tet(args):
    oct_root, out = Path(args.oct_root), Path(args.out)
    for d in outputs.find_calculations(oct_root):
        meta = json.loads((d / "structure.json").read_text())
        geom = d / "POSCAR" if args.unrelaxed else d / "static" / "POSCAR"
        if not geom.exists():
            print(f"skipping {d.name}: {geom} missing (relax first or use --unrelaxed)")
            continue
        s = read_poscar(geom, meta["species"], meta["site_ids"])
        i_ga = s.species.index("Ga")
        ga_site = s.site_ids[i_ga]
        new, choice = ga_gate.move_to_tetrahedral(s, ga_site)
        cid = d.name.replace("oct", "tet")
        extra = {k: v for k, v in meta.items() if k not in ("initial_frac", "initial_lattice")}
        extra.update({"role": "ga_tetrahedral", "ga_site_id": ga_site,
                      "source": str(geom), "tetrahedron": {
                          k: choice[k] for k in ("direction", "corner_site_ids",
                                                 "other_corner_species", "n_li")}})
        new.write(out / cid, f"{cid} Ga tetrahedral", extra)
        print(f"{cid}: Ga moved from site {ga_site} into tetrahedron "
              f"{choice['direction']} (other corners: {', '.join(choice['other_corner_species'])})")


def cmd_references_setup(args):
    src, out = Path(args.poscar_dir), Path(args.out)
    cluster = slurm.load_cluster(args.cluster)
    for name in ga_gate.REFERENCE_COMPOUNDS:
        cands = [src / f"{name}.vasp", src / f"POSCAR_{name}", src / name / "POSCAR"]
        path = next((p for p in cands if p.exists()), None)
        if path is None:
            print(f"missing {name}: put its POSCAR at {cands[0]}")
            continue
        s = read_poscar(path)
        ga_gate.check_reference_formula(s, name)
        s = type(s)(s.lattice, s.frac, ga_gate.reference_species(s, name))
        mesh = qe_inputs.mesh_from_length(s.lattice, args.rk)
        s.write(out / name, f"{name} reference",
                {"composition": name, "role": "reference", "kpoints": list(mesh)})
        _write_inputs(out / name, read_structure_dir(out / name), mesh, "full", args, cluster)
        print(f"{name}: {len(s)} atoms, k-mesh {'x'.join(map(str, mesh))}")


def _ga_displacement(calc_dir: Path):
    meta = json.loads((calc_dir / "structure.json").read_text())
    s = read_poscar(calc_dir / "static" / "POSCAR", meta["species"], meta["site_ids"])
    disp = outputs.cation_displacements(np.array(meta["initial_frac"]), s.frac,
                                        s.lattice, s.species)
    return float(disp[s.species.index("Ga")])


def cmd_gate(args):
    notes = []
    oct_recs = {json.loads((d / "structure.json").read_text())["pair_id"]: d
                for d in outputs.find_calculations(Path(args.ga_site) / "oct")}
    tet_recs = {json.loads((d / "structure.json").read_text())["pair_id"]: d
                for d in outputs.find_calculations(Path(args.ga_site) / "tet")}
    pairs = []
    for pid in sorted(oct_recs):
        if pid not in tet_recs:
            notes.append(f"pair {pid}: tetrahedral calculation missing")
            continue
        ro = outputs.collect_calculation(oct_recs[pid])
        rt = outputs.collect_calculation(tet_recs[pid])
        if ro.get("energy_eV") is None or rt.get("energy_eV") is None:
            notes.append(f"pair {pid}: calculation not finished")
            continue
        if ro["status"] != "accepted":
            notes.append(f"pair {pid}: octahedral run flagged ({oct_recs[pid].name})")
        if not rt.get("charge_balance_ok"):
            notes.append(f"pair {pid}: tetrahedral run failed the Mn charge check")
        d_ga = _ga_displacement(tet_recs[pid])
        stayed = d_ga <= C.MAX_CATION_DISPLACEMENT
        if not stayed:
            notes.append(f"pair {pid}: Ga moved {d_ga:.2f} A away from the tetrahedral "
                         "site during relaxation (counted as octahedral preference)")
        pairs.append({"calc_id": oct_recs[pid].name.replace("ga_oct_", ""),
                      "E_oct": ro["energy_eV"], "E_tet": rt["energy_eV"],
                      "ga_stayed_tetrahedral": stayed})
    site = ga_gate.site_preference(pairs)

    refs = {}
    for name in ga_gate.REFERENCE_COMPOUNDS:
        d = Path(args.references) / name
        r = outputs.collect_calculation(d) if (d / "structure.json").exists() else {}
        if r.get("energy_eV_per_atom") is None:
            sys.exit(f"reference {name} has no finished energy in {d}")
        if r["status"] != "accepted":
            notes.append(f"reference {name} was flagged by the checks; inspect it")
        refs[name] = r["energy_eV_per_atom"]
    rows = outputs.read_summary(args.drx_summary)
    pick = min if args.drx_energy == "min" else (lambda v: sum(v) / len(v))
    e = {}
    for comp in ("control", "y0.10"):
        vals = [float(r["energy_eV_per_atom"]) for r in rows
                if r["composition"] == comp and r["status"] == "accepted"]
        if not vals:
            sys.exit(f"no accepted {comp} energies in {args.drx_summary}")
        e[comp] = pick(vals)
        notes.append(f"{comp}: {args.drx_energy} of {len(vals)} accepted DRX energies used")
    notes.append("DFT code: Quantum ESPRESSO")
    stab = ga_gate.stability(e["control"], e["y0.10"], refs, two_sided=args.two_sided)
    text = ga_gate.gate_report(site, stab, notes)
    print(text)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text)
    ga_gate.write_json(Path(args.out).with_suffix(".json"),
                       {"site_preference": site, "stability": stab,
                        "reference_energies_eV_per_atom": refs,
                        "drx_energies_eV_per_atom": e, "notes": notes})
    print(f"wrote {args.out}")


def cmd_qe_prepare_stage(args):
    path = qe_inputs.prepare_stage(Path(args.calc_dir), args.prev, args.next)
    print(f"wrote {path}")


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m drxqe", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    def qe_cluster(sp):
        sp.add_argument("--cluster", help="cluster YAML (default config/cluster.yaml)")
        sp.add_argument("--qe-settings", help="QE settings YAML (default config/qe.yaml)")

    def selection(sp):
        sp.add_argument("--structures", default=str(STRUCTURES_DIR),
                        help="folder of ready-made structures (default ga_project/structures)")
        sp.add_argument("--ids", nargs="*", help="structure ids, e.g. s000 s001")

    s = sub.add_parser("compositions", help="print the composition table (Procedure 1)")
    s.add_argument("--csv", help="also write the table to this CSV file")
    s.set_defaults(func=cmd_compositions)

    s = sub.add_parser("check-structures", help="check every ready-made structure")
    s.add_argument("--structures", default=str(STRUCTURES_DIR))
    s.set_defaults(func=cmd_check_structures)

    s = sub.add_parser("prepare", help="calculation folders from the ready-made structures")
    selection(s)
    s.add_argument("--compositions", nargs="+", default=list(STUDY_COMPOSITIONS),
                   choices=list(ALL_COMPOSITIONS))
    s.add_argument("--n", type=int, default=20,
                   help="first N structures per composition (default 20; ignored with --ids)")
    s.add_argument("--out", default="runs/round1")
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("write-inputs", help="pw.x inputs + job.slurm (Procedure 3)")
    s.add_argument("dirs", nargs="+", help="calculation dirs or roots to search")
    s.add_argument("--kpoints", type=int, nargs=3, help="mesh, e.g. 1 1 1 (default 2 2 2)")
    s.add_argument("--workflow", choices=list(qe_inputs.WORKFLOWS), default="full")
    qe_cluster(s)
    s.set_defaults(func=cmd_write_inputs)

    s = sub.add_parser("collect", help="summarise finished runs and apply checks")
    s.add_argument("root")
    s.add_argument("--out", default="results/dft_summary.csv")
    s.set_defaults(func=cmd_collect)

    s = sub.add_parser("convergence-setup", help="k-point test inputs (Procedure 3)")
    s.add_argument("--source", default="runs/round1")
    s.add_argument("--ids", nargs="*",
                   help="calculation ids, e.g. control_s000 (default 2 control, 1 y0.05, 2 y0.10)")
    s.add_argument("--out", default="runs/convergence")
    qe_cluster(s)
    s.set_defaults(func=cmd_convergence_setup)

    s = sub.add_parser("reliability-setup", help="higher-cutoff, 3x3x3 energy-only inputs")
    s.add_argument("--relaxed", required=True,
                   help="relaxed k-point-test runs at the chosen mesh, e.g. runs/convergence/kpoints/k111")
    s.add_argument("--out", default="runs/convergence/reliability")
    qe_cluster(s)
    s.set_defaults(func=cmd_reliability_setup)

    s = sub.add_parser("convergence-report", help="evaluate a convergence test")
    s.add_argument("test", choices=["kpoints", "reliability"])
    s.add_argument("--dir", default="runs/convergence/kpoints", help="(kpoints) test root")
    s.add_argument("--baseline", help="(reliability) production-settings runs")
    s.add_argument("--high", default="runs/convergence/reliability",
                   help="(reliability) high-settings runs")
    s.add_argument("--out")
    s.set_defaults(func=cmd_convergence_report)

    s = sub.add_parser("ga-site", help="Ga octahedral/tetrahedral cells (Procedure 4)")
    gs = s.add_subparsers(dest="ga_command", required=True)
    b = gs.add_parser("prepare", help="three one-Ga (y0.025) octahedral cells")
    selection(b)
    b.add_argument("--out", default="runs/ga_site")
    b.set_defaults(func=cmd_ga_site_prepare)
    t = gs.add_parser("tetrahedral", help="tetrahedral-Ga cells from relaxed octahedral ones")
    t.add_argument("--oct-root", default="runs/ga_site/oct")
    t.add_argument("--out", default="runs/ga_site/tet")
    t.add_argument("--unrelaxed", action="store_true",
                   help="use the starting POSCAR (for testing only)")
    t.set_defaults(func=cmd_ga_site_tet)

    s = sub.add_parser("references-setup", help="reference compounds for the stability check")
    s.add_argument("--poscar-dir", default="references")
    s.add_argument("--out", default="runs/references")
    s.add_argument("--rk", type=float, default=30.0,
                   help="k-point length (A); mesh n_i = round(rk*|b_i|)")
    qe_cluster(s)
    s.set_defaults(func=cmd_references_setup)

    s = sub.add_parser("qe-prepare-stage",
                       help="(run by job scripts) start a stage from the previous pw.out")
    s.add_argument("calc_dir")
    s.add_argument("prev")
    s.add_argument("next")
    s.set_defaults(func=cmd_qe_prepare_stage)

    s = sub.add_parser("gate", help="evaluate the Ga site and stability gate")
    s.add_argument("--ga-site", default="runs/ga_site")
    s.add_argument("--references", default="runs/references")
    s.add_argument("--drx-summary", default="results/dft_summary.csv")
    s.add_argument("--drx-energy", choices=["min", "mean"], default="min",
                   help="which DRX energy per composition enters the reaction")
    s.add_argument("--two-sided", action="store_true",
                   help="require |difference| <= 10 meV/atom instead of one-sided")
    s.add_argument("--out", default="results/ga_gate.md")
    s.set_defaults(func=cmd_gate)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
