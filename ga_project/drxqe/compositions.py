"""Procedure 1: compositions, charge balance and the Mn redox limit.

Li, total Mn and O are fixed. Each Ga3+ that replaces a Ti4+ is balanced by
one Mn3+ becoming Mn4+.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import constants as C

# Formal charges used for charge-balance checks
FORMAL_CHARGE = {
    "Li": 1,
    "Mn2+": 2,
    "Mn3+": 3,
    "Mn4+": 4,
    "Ti": 4,
    "Ga": 3,
    "Nb": 5,
    "O": -2,
}

# Species placed on cation sites. Mn3+ and Mn4+ are tracked separately.
CATION_SPECIES = ("Li", "Mn2+", "Mn3+", "Mn4+", "Ti", "Ga", "Nb")


def element_of(species: str) -> str:
    """Return the element symbol for a species label (``"Mn3+"`` -> ``"Mn"``)."""
    return species.rstrip("+0123456789")


@dataclass(frozen=True)
class Composition:
    """Atom counts in one 160-atom cell.

    ``counts`` maps species labels (Li, Mn3+, Mn4+, Ti, Ga, Nb, O) to the
    number of atoms in the cell.
    """

    name: str
    counts: dict = field(hash=False)

    # ----- basic properties ------------------------------------------------
    @property
    def n_cation(self) -> int:
        return sum(n for s, n in self.counts.items() if s != "O")

    @property
    def n_atoms(self) -> int:
        return sum(self.counts.values())

    @property
    def y(self) -> float:
        """Ga per formula unit."""
        return self.counts.get("Ga", 0) / C.N_FORMULA_UNITS

    def element_counts(self) -> dict:
        out: dict = {}
        for s, n in self.counts.items():
            el = element_of(s)
            out[el] = out.get(el, 0) + n
        return out

    def total_charge(self) -> int:
        return sum(FORMAL_CHARGE[s] * n for s, n in self.counts.items())

    def is_charge_balanced(self) -> bool:
        return self.total_charge() == 0

    def per_formula_unit(self) -> dict:
        """Element amounts per Li1.2Mn0.4(Ti,Ga)0.4O2 formula unit."""
        return {el: n / C.N_FORMULA_UNITS for el, n in self.element_counts().items()}

    def formula(self) -> str:
        parts = []
        for el in C.ELEMENT_ORDER:
            x = self.per_formula_unit().get(el, 0)
            if x:
                parts.append(f"{el}{x:g}")
        return "".join(parts)

    # ----- plan quantities -------------------------------------------------
    def formula_mass(self) -> float:
        """Mass of one formula unit (g/mol)."""
        return sum(C.ATOMIC_MASS[el] * x for el, x in self.per_formula_unit().items())

    def mn_redox_limit(self) -> float:
        """Electrons Mn can give up on charging, per formula unit.

        Mn3+ -> Mn4+ gives 1 e-, Mn2+ -> Mn4+ gives 2 e-.
        """
        e = self.counts.get("Mn3+", 0) + 2 * self.counts.get("Mn2+", 0)
        return e / C.N_FORMULA_UNITS

    def capacity_equivalent(self) -> float:
        """Capacity equivalent of the Mn redox limit (mAh/g)."""
        return C.FARADAY_MAH_PER_MOL * self.mn_redox_limit() / self.formula_mass()

    def cation_species_list(self) -> list:
        """Cation species in a fixed order, one entry per cation site."""
        out = []
        for s in CATION_SPECIES:
            out.extend([s] * self.counts.get(s, 0))
        return out

    def summary_row(self) -> dict:
        n_ti_control = C.N_MN_TOTAL  # Ti in the control equals 16
        return {
            "composition": self.name,
            "formula": self.formula(),
            "Li": self.counts.get("Li", 0),
            "Mn3+": self.counts.get("Mn3+", 0),
            "Mn4+": self.counts.get("Mn4+", 0),
            "Ti": self.counts.get("Ti", 0),
            "Ga": self.counts.get("Ga", 0),
            "Ti_replaced_pct": round(100 * self.counts.get("Ga", 0) / n_ti_control, 1),
            "formula_mass_g_per_mol": round(self.formula_mass(), 3),
            "mn_redox_limit_e_per_fu": round(self.mn_redox_limit(), 3),
            "capacity_equivalent_mAh_per_g": round(self.capacity_equivalent(), 1),
            "charge_balanced": self.is_charge_balanced(),
        }


def ga_composition(n_ga: int, name: str | None = None) -> Composition:
    """Composition with ``n_ga`` Ga atoms in the 160-atom cell.

    Each Ga replaces one Ti and turns one Mn3+ into Mn4+.
    """
    n_ti_control = 16
    if not 0 <= n_ga <= n_ti_control:
        raise ValueError(f"n_ga must be between 0 and {n_ti_control}")
    counts = {
        "Li": C.N_LI,
        "Mn3+": C.N_MN_TOTAL - n_ga,
        "Mn4+": n_ga,
        "Ti": n_ti_control - n_ga,
        "Ga": n_ga,
        "O": C.N_OXYGEN,
    }
    if name is None:
        name = "control" if n_ga == 0 else f"y{n_ga / C.N_FORMULA_UNITS:.3f}".rstrip("0")
    comp = Composition(name=name, counts={k: v for k, v in counts.items() if v})
    _validate(comp)
    return comp


def composition_from_y(y: float) -> Composition:
    n_ga = round(y * C.N_FORMULA_UNITS)
    if abs(n_ga - y * C.N_FORMULA_UNITS) > 1e-9:
        raise ValueError(f"y = {y} does not give a whole number of Ga in 40 formula units")
    return ga_composition(n_ga)


def _validate(comp: Composition) -> None:
    if comp.n_cation != C.N_CATION_SITES:
        raise ValueError(f"{comp.name}: {comp.n_cation} cations, expected {C.N_CATION_SITES}")
    if comp.counts.get("O", 0) != C.N_OXYGEN:
        raise ValueError(f"{comp.name}: O count must be {C.N_OXYGEN}")
    if not comp.is_charge_balanced():
        raise ValueError(f"{comp.name}: total charge {comp.total_charge()} != 0")


# The three study compositions of the plan, keyed by the names used in
# ga_project/structures
STUDY_COMPOSITIONS = {
    "control": ga_composition(0, "control"),
    "y0.05": ga_composition(2, "y0.05"),
    "y0.10": ga_composition(4, "y0.10"),
}

# One Ga per cell (y = 0.025): the Ga site-preference check (Procedure 4)
# uses these cells; the plan also lists y = 0.025 as an optional addition.
GA_SITE_CHECK_COMPOSITION = ga_composition(1, "y0.025")

ALL_COMPOSITIONS = {"control": STUDY_COMPOSITIONS["control"],
                    "y0.025": GA_SITE_CHECK_COMPOSITION,
                    "y0.05": STUDY_COMPOSITIONS["y0.05"],
                    "y0.10": STUDY_COMPOSITIONS["y0.10"]}


def get_composition(name: str) -> Composition:
    if name in ALL_COMPOSITIONS:
        return ALL_COMPOSITIONS[name]
    raise KeyError(f"unknown composition '{name}'; choose from {list(ALL_COMPOSITIONS)}")
