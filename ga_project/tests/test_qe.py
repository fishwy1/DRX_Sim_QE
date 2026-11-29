"""pw.x inputs, output parsing, stage hand-off and checks."""

import numpy as np
import pytest

from drxqe import outputs, qe_inputs, qe_outputs, slurm
from drxqe.compositions import STUDY_COMPOSITIONS
from drxqe.ga_structures import STRUCTURES_DIR, prepare_calculation
from drxqe.structure import random_structures, read_poscar, read_structure_dir
from fake_qe import fake_qe_run, pw_out_text


@pytest.fixture
def settings():
    s = qe_inputs.load_qe_settings()
    s["pseudo_dir"] = "/nonexistent"     # forces the z_valence fallback
    return s


@pytest.fixture
def calc(tmp_path):
    d = tmp_path / "y0.10_s000"
    prepare_calculation(STRUCTURES_DIR / "y0.10" / "s000", d)
    return d


def test_unit_conversions(calc, settings):
    st = qe_inputs.stage_settings(read_structure_dir(calc), "relax1", settings, (1, 1, 1))
    c, s, e = (st["namelists"][k] for k in ("control", "system", "electrons"))
    assert e["conv_thr"] == pytest.approx(1e-6 / 13.6057, rel=1e-4)      # EDIFF
    assert c["forc_conv_thr"] == pytest.approx(0.02 / 25.711, rel=1e-3)  # EDIFFG
    assert s["degauss"] == pytest.approx(0.05 / 13.6057, rel=1e-4)       # SIGMA
    assert c["calculation"] == "vc-relax" and st["namelists"]["cell"]["cell_dofree"] == "all"


def test_pw_input_from_ready_structure(calc, settings):
    s = read_structure_dir(calc)
    text = qe_inputs.pw_input(s, qe_inputs.stage_settings(s, "relax1", settings, (2, 2, 2)))
    assert "nat = 160" in text and "ntyp = 6" in text
    assert f"{4 / 15:.6g}" in text and f"{3 / 15:.6g}" in text     # Mn3+ / Mn4+ starts
    assert "HUBBARD (atomic)" in text and "U Mn3-3d 3.9" in text and "U Mn4-3d 3.9" in text
    assert text.count("\n  Mn4 ") == 1 + 4 and text.count("\n  Ga ") == 1 + 4
    assert "K_POINTS automatic\n  2 2 2 0 0 0" in text
    st = qe_inputs.stage_settings(s, "static", settings, (1, 1, 1))
    assert "K_POINTS gamma" in qe_inputs.pw_input(s, st)


def test_z_valence_from_upf(tmp_path, settings):
    settings["pseudo_dir"] = str(tmp_path)
    (tmp_path / settings["pseudopotentials"]["Mn"]).write_text(
        '<PP_HEADER\n  element="Mn"\n  z_valence="1.500000000000E+01"\n/>')
    assert qe_inputs.z_valence("Mn", settings) == 15.0


def test_parse_pw_output(tmp_path):
    s = random_structures(STUDY_COMPOSITIONS["control"], 1, 0)[0].sorted_for_poscar()
    s.lattice = s.lattice * 1.02
    moments = [0.0] * 48 + [3.7] * 16 + [0.0] * 96
    p = tmp_path / "pw.out"
    p.write_text(pw_out_text(s, -12345.0, moments, relax=True))
    r = qe_outputs.parse_pw_output(p)
    assert r["finished"] and r["relax_converged"]
    assert r["energy_sigma0"] == pytest.approx(-12345.0, abs=1e-5)
    assert r["magnetization"] == pytest.approx(moments)
    assert np.allclose(r["final_lattice"], s.lattice, atol=1e-6)
    assert np.allclose(r["final_frac"], s.frac, atol=1e-8)
    p.write_text(pw_out_text(s, -1.0, moments, relax=True, converged=False))
    assert not qe_outputs.parse_pw_output(p)["relax_converged"]


def test_alternate_moment_format():
    text = ("     Magnetic moment per site\n"
            "     atom:    1    charge:    9.1    magn:    3.8500    constr:    0.0\n"
            "     atom:    2    charge:    9.1    magn:   -3.0100    constr:    0.0\n\n")
    assert qe_outputs._last_moments(text) == [3.85, -3.01]


def test_job_script(calc, settings):
    stages = qe_inputs.write_calculation(calc, read_structure_dir(calc), settings=settings)
    job = slurm.job_script("x", stages, slurm.load_cluster())
    assert "pw.x" in job and "-m drxqe qe-prepare-stage" in job and "PYTHONPATH" in job
    assert str(slurm.PROJECT_DIR) in job


@pytest.mark.parametrize("moments_ok, shift, status", [
    (True, 0.3, "accepted"), (False, 0.3, "flagged"), (True, 1.2, "flagged")])
def test_collect_checks(calc, settings, moments_ok, shift, status):
    s = read_structure_dir(calc)
    qe_inputs.write_calculation(calc, s, settings=settings)
    moments = None if moments_ok else [3.85 if sp.startswith("Mn") else 0.0 for sp in s.species]
    fake_qe_run(calc, -9000.0, moments=moments, displace={0: [shift, 0, 0]})
    r = outputs.collect_calculation(calc)
    assert r["status"] == status and r["code"] == "qe"
    assert r["energy_eV"] == pytest.approx(-9000.0, abs=1e-4)
    # the hand-off wrote the relaxed cell into the next stage
    assert np.allclose(read_poscar(calc / "static" / "POSCAR").lattice, s.lattice * 1.01)


def test_mn_moment_override(calc, settings):
    s = read_structure_dir(calc)
    settings["mn_moment_nominal"] = {"Mn2+": 4.2, "Mn3+": 3.4, "Mn4+": 2.6}
    qe_inputs.write_calculation(calc, s, settings=settings)
    low = [{"Mn3+": 3.4, "Mn4+": 2.65}.get(sp, 0.0) for sp in s.species]
    fake_qe_run(calc, -9000.0, moments=low)
    assert outputs.collect_calculation(calc)["charge_balance_ok"]


def test_vasp_folder_is_refused(tmp_path):
    (tmp_path / "relax1").mkdir()
    (tmp_path / "relax1" / "INCAR").write_text("ENCUT = 520\n")
    with pytest.raises(ValueError, match="VASP"):
        outputs.parse_stage(tmp_path / "relax1")


def test_diagonalization_setting(calc, settings):
    s = read_structure_dir(calc)
    st = qe_inputs.stage_settings(s, "static", settings, (1, 1, 1))
    assert "diagonalization = 'cg'" in qe_inputs.pw_input(s, st)      # config/qe.yaml
    settings["diagonalization"] = "david"
    st = qe_inputs.stage_settings(s, "static", settings, (1, 1, 1))
    assert "diagonalization = 'david'" in qe_inputs.pw_input(s, st)
    del settings["diagonalization"]                                     # older local files
    st = qe_inputs.stage_settings(s, "static", settings, (1, 1, 1))
    assert "diagonalization = 'cg'" in qe_inputs.pw_input(s, st)


def test_job_script_runs_without_slurm(calc, settings, tmp_path):
    """bash job.slurm on a laptop: no SLURM variables, no mpirun, a stand-in pw.x."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    tests_dir = Path(__file__).resolve().parent
    fakebin = tmp_path / "bin"
    fakebin.mkdir()
    (fakebin / "pw.x").write_text(f"""#!{sys.executable}
import sys, json, pathlib
sys.path[:0] = [{str(tests_dir)!r}, {str(tests_dir.parent)!r}]
from fake_qe import pw_out_text, nominal_moments
from drxqe.structure import read_poscar
meta = json.loads(pathlib.Path("../structure.json").read_text())
s = read_poscar("POSCAR", meta["species"], meta["site_ids"])
relax = "vc-relax" in pathlib.Path("pw.in").read_text()
print(pw_out_text(s, -9000.0, nominal_moments(s.species), relax=relax), end="")
""")
    (fakebin / "pw.x").chmod(0o755)
    cluster = slurm.load_cluster(slurm.PROJECT_DIR / "config" / "cluster.mac.yaml")
    cluster["python"] = sys.executable
    s = read_structure_dir(calc)
    stages = qe_inputs.write_calculation(calc, s, kpoints=(1, 1, 1), settings=settings)
    slurm.write_job_script(calc, stages, cluster)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    env["PATH"] = f"{fakebin}:{env['PATH']}"
    res = subprocess.run(["bash", "job.slurm"], cwd=calc, env=env,
                         capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "all stages finished" in res.stdout
    assert (calc / "stage_times.txt").read_text().split()[1:3] == ["local", "1"]
    assert outputs.collect_calculation(calc)["status"] == "accepted"
