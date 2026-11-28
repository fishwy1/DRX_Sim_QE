"""The ready-made structures in ga_project/structures are read correctly."""

import json
import shutil

import numpy as np
import pytest

from drxqe import constants as C
from drxqe.compositions import ALL_COMPOSITIONS
from drxqe.ga_structures import (STRUCTURES_DIR, list_structures, prepare_calculation,
                                 read_ga_structure)
from drxqe.structure import ideal_supercell, read_structure_dir, shortest_periodic_distance


def test_all_structures_listed():
    entries = list_structures()
    assert len(entries) == 320
    for comp in ALL_COMPOSITIONS:
        assert sum(e[0] == comp for e in entries) == 80


@pytest.mark.parametrize("comp", list(ALL_COMPOSITIONS))
def test_read_matches_meta(comp):
    folder = STRUCTURES_DIR / comp / "s007"
    s, meta = read_ga_structure(folder)
    assert len(s) == 160 and s.species_counts() == ALL_COMPOSITIONS[comp].counts
    # site ids map every atom back to meta.json's label for that site
    for sp, sid in zip(s.species, s.site_ids):
        if sp != "O":
            assert meta["site_labels"][sid] == sp.replace("+", "")
    assert sorted(s.site_ids) == list(range(160))
    # Mn starting moments follow the POSCAR Mn order
    mn = [sp for sp in s.species if sp.startswith("Mn")]
    assert meta["mn_start_moments"] == [4.0 if x == "Mn3+" else 3.0 for x in mn]
    # cation positions are the ideal lattice sites
    _, cfrac, _ = ideal_supercell()
    cat = [i for i, sp in enumerate(s.species) if sp != "O"]
    assert np.allclose(s.frac[cat], cfrac[[s.site_ids[i] for i in cat]])


def test_cell_matches_plan():
    s, _ = read_ga_structure(STRUCTURES_DIR / "control" / "s000")
    assert shortest_periodic_distance(s.lattice) == pytest.approx(11.74, abs=0.01)


def test_prepare_keeps_poscar(tmp_path):
    src = STRUCTURES_DIR / "y0.10" / "s003"
    prepare_calculation(src, tmp_path / "c")
    assert (tmp_path / "c" / "POSCAR").read_bytes() == (src / "POSCAR").read_bytes()
    s = read_structure_dir(tmp_path / "c")
    assert s.species.count("Mn4+") == 4 and s.species.count("Ga") == 4
    meta = json.loads((tmp_path / "c" / "structure.json").read_text())
    assert meta["composition"] == "y0.10" and len(meta["initial_frac"]) == 160


def _copy(tmp_path, comp="y0.05", sid="s001"):
    dst = tmp_path / comp / sid
    shutil.copytree(STRUCTURES_DIR / comp / sid, dst)
    return dst


def test_inconsistent_meta_is_rejected(tmp_path):
    d = _copy(tmp_path)
    meta = json.loads((d / "meta.json").read_text())
    i = meta["site_labels"].index("Ti")
    j = meta["site_labels"].index("Li")
    meta["site_labels"][i], meta["site_labels"][j] = "Li", "Ti"
    (d / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="meta.json says"):
        read_ga_structure(d)


def test_wrong_moments_rejected(tmp_path):
    d = _copy(tmp_path)
    meta = json.loads((d / "meta.json").read_text())
    meta["mn_start_moments"] = [4.0] * 16
    (d / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="mn_start_moments"):
        read_ga_structure(d)


def test_off_lattice_rejected(tmp_path):
    d = _copy(tmp_path)
    lines = (d / "POSCAR").read_text().splitlines()
    lines[8] = "  0.0100000000 0.0000000000 0.0000000000"
    (d / "POSCAR").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="not on the ideal"):
        read_ga_structure(d)


def test_compositions_charge_balanced():
    for c in ALL_COMPOSITIONS.values():
        assert c.is_charge_balanced() and c.n_cation == C.N_CATION_SITES
    assert round(ALL_COMPOSITIONS["y0.10"].capacity_equivalent()) == 96
