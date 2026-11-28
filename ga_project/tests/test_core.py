"""Gate, convergence and geometry logic shared with the DRX repository."""

import numpy as np
import pytest

from drxqe import constants as C
from drxqe import convergence, ga_gate, outputs
from drxqe.ga_structures import STRUCTURES_DIR, read_ga_structure
from drxqe.structure import ideal_supercell, minimum_image_vectors, tetrahedra_around_site


@pytest.mark.parametrize("y", [0.0, 0.025, 0.05, 0.10])
def test_reaction_balanced(y):
    assert ga_gate.check_balance(y)


def test_stability_gate():
    refs = {"LiGaO2": -5.0, "Li2TiO3": -6.0, "LiMnO2": -5.5, "Li2MnO3": -5.8}
    e0 = -23.2 / 4 + 0.020
    e_same = ga_gate.reaction_energy(0.10, 0.0, refs) + 0.020
    assert ga_gate.stability(e0, e_same, refs)["passed"]
    assert not ga_gate.stability(e0, e_same + 0.015, refs)["passed"]
    assert ga_gate.stability(e0, e_same - 0.015, refs)["passed"]
    assert not ga_gate.stability(e0, e_same - 0.015, refs, two_sided=True)["passed"]


def test_site_preference_rules():
    pairs = [{"calc_id": "a", "E_oct": -1.0, "E_tet": -0.5, "ga_stayed_tetrahedral": True},
             {"calc_id": "b", "E_oct": -1.0, "E_tet": -1.2, "ga_stayed_tetrahedral": True},
             {"calc_id": "c", "E_oct": -1.0, "E_tet": -1.1, "ga_stayed_tetrahedral": False}]
    assert ga_gate.site_preference(pairs)["octahedral_wins"] == 2


def test_tetrahedral_move_on_ready_structure():
    s, _ = read_ga_structure(STRUCTURES_DIR / "y0.025" / "s000")
    i = s.species.index("Ga")
    new, choice = ga_gate.move_to_tetrahedral(s, s.site_ids[i])
    idx = {sid: k for k, sid in enumerate(s.site_ids)}
    corners = [idx[c] for c in choice["corner_site_ids"]]
    v = minimum_image_vectors(np.repeat(new.frac[i:i + 1], 4, 0), s.frac[corners], s.lattice)
    assert np.allclose(np.linalg.norm(v, axis=1), C.LATTICE_CONSTANT * np.sqrt(3) / 4)


def test_tetrahedra_geometry():
    tets = tetrahedra_around_site(0)
    lat, cfrac, _ = ideal_supercell()
    assert len(tets) == 8
    for t in tets:
        f = cfrac[t["corner_site_ids"]]
        v = minimum_image_vectors(np.repeat(f[:1], 4, 0), f, lat)
        assert np.allclose(np.linalg.norm(v, axis=1)[1:], C.LATTICE_CONSTANT / np.sqrt(2))


def test_convergence_logic():
    a = {"s1": -6.000, "s2": -6.010, "s3": -6.020}
    b = {"s1": -6.100, "s2": -6.1104, "s3": -6.1197}
    res = convergence.evaluate(a, b, 0.001)
    assert res["max_change_eV_per_atom"] == pytest.approx(0.0007, abs=1e-9) and res["passed"]


@pytest.mark.parametrize("m, label, amb", [
    (3.02, "Mn4+", False), (3.85, "Mn3+", False), (4.9, "Mn2+", False), (3.45, "Mn4+", True)])
def test_label_mn(m, label, amb):
    assert outputs.label_mn(m) == (label, amb)
