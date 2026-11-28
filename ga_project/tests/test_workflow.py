"""The whole QE workflow on the ready-made structures, with fake pw.x runs."""

import json

import pytest

from drxqe.cli import main
from drxqe.structure import read_structure_dir
from fake_qe import fake_qe_run

REFS = {"LiGaO2": ["Li", "Ga", "O", "O"], "Li2TiO3": ["Li", "Li", "Ti", "O", "O", "O"],
        "LiMnO2": ["Li", "Mn", "O", "O"], "Li2MnO3": ["Li", "Li", "Mn", "O", "O", "O"]}


def _write_reference_poscars(d):
    """Stand-in cells with the right formulas (not real crystal structures)."""
    d.mkdir()
    for name, els in REFS.items():
        order = [e for e in ("Li", "Mn", "Ti", "Ga", "O") if e in els]
        n = len(els)
        coords = "\n".join(f"{k / n:.4f} {k / n:.4f} {k / n:.4f}" for k in range(n))
        (d / f"{name}.vasp").write_text(
            f"{name}\n1.0\n5 0 0\n0 5 0\n0 0 5\n{' '.join(order)}\n"
            f"{' '.join(str(els.count(e)) for e in order)}\nDirect\n{coords}\n")


def test_full_workflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    q = ["--kpoints", "1", "1", "1"]
    main(["check-structures"])
    main(["prepare", "--n", "4"])
    manifest = (tmp_path / "runs/round1/manifest.csv").read_text()
    assert "y0.10_s003" in manifest and "y0.025" not in manifest
    main(["write-inputs", "runs/round1"] + q)
    for d in sorted((tmp_path / "runs/round1").glob("*/*")):
        fake_qe_run(d, {"control": -9000.0, "y0.05": -8999.0, "y0.10": -8998.0}[d.parent.name])
    main(["collect", "runs/round1"])
    assert (tmp_path / "results/dft_summary.csv").read_text().count(",accepted,") == 12

    # convergence tests
    main(["convergence-setup"])
    for d in sorted((tmp_path / "runs/convergence/kpoints").glob("*/*")):
        fake_qe_run(d, -9000.0 + (0.0 if d.parent.name == "k111" else -1.0))
    main(["convergence-report", "kpoints", "--out", "results/kpoint_test.md"])
    assert "Result: PASS" in (tmp_path / "results/kpoint_test.md").read_text()
    main(["reliability-setup", "--relaxed", "runs/convergence/kpoints/k111"])
    st = json.loads((tmp_path / "runs/convergence/reliability/control_s000/static/qe_stage.json")
                    .read_text())
    assert st["namelists"]["system"]["ecutwfc"] == pytest.approx(70 * 600 / 520, abs=1e-3)
    assert st["kpoints"] == [3, 3, 3]

    # Ga site check on the ready-made y0.025 cells
    main(["ga-site", "prepare"])
    oct_dirs = sorted((tmp_path / "runs/ga_site/oct").iterdir())
    assert [d.name for d in oct_dirs] == ["ga_oct_s000", "ga_oct_s001", "ga_oct_s002"]
    main(["write-inputs", "runs/ga_site/oct"] + q)
    for d in oct_dirs:
        fake_qe_run(d, -8999.5)
    main(["ga-site", "tetrahedral"])
    main(["write-inputs", "runs/ga_site/tet"] + q)
    for k, d in enumerate(sorted((tmp_path / "runs/ga_site/tet").iterdir())):
        fake_qe_run(d, -8999.5 + (0.8 if k < 2 else -0.2))   # octahedral wins 2 of 3

    _write_reference_poscars(tmp_path / "references")
    main(["references-setup"])
    for name, e in {"LiGaO2": -50.0, "Li2TiO3": -60.0, "LiMnO2": -55.0, "Li2MnO3": -58.0}.items():
        d = tmp_path / "runs/references" / name
        fake_qe_run(d, e * len(read_structure_dir(d)))
    main(["gate"])
    report = (tmp_path / "results/ga_gate.md").read_text()
    assert "Octahedral preferred in 2 of 3" in report and "Quantum ESPRESSO" in report
    assert "| s000 |" in report
