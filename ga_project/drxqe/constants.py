"""Settings fixed by the scaled research plan.

Each value carries the plan section it comes from. These values were fixed
before any calculation was run, so change them only if the plan changes and
record the change in docs/IMPLEMENTATION_NOTES.md.
"""

# --- Procedure 1: cell size and fixed atom counts -------------------------
N_CATION_SITES = 80          # 160-atom cell: 80 cation sites + 80 O
N_OXYGEN = 80
N_LI = 48                    # Li1.2 per formula unit x 40 formula units
N_MN_TOTAL = 16              # Mn0.4 x 40
N_FORMULA_UNITS = 40         # Li1.2Mn0.4(Ti,Ga)0.4O2 -> 2 O per f.u.
ATOMS_PER_FORMULA_UNIT = 4.0  # 1.2 + 0.4 + 0.4 + 2

# Ga levels studied (y in Li1.2Mn0.4Ti0.4-yGayO2)
STUDY_Y_VALUES = (0.0, 0.05, 0.10)

# Faraday constant expressed in mAh/mol (96485.33 C/mol / 3.6 C/mAh)
FARADAY_MAH_PER_MOL = 26801.0

# Standard atomic masses (g/mol), IUPAC abridged values
ATOMIC_MASS = {
    "Li": 6.94,
    "Mn": 54.938,
    "Ti": 47.867,
    "Ga": 69.723,
    "Nb": 92.906,
    "O": 15.999,
}

# --- Procedure 2: crystal model -------------------------------------------
LATTICE_CONSTANT = 4.15      # Angstrom, starting cubic rocksalt a
SUPERCELL_DIAGONAL = (4, 4, 5)  # multiples of the primitive rocksalt cell
STRUCTURES_PER_COMPOSITION = 35
TOTAL_STRUCTURES = 105

# --- Procedure 3: DFT settings ---------------------------------------------
# The plan states these in VASP terms. drxqe.qe_inputs converts them to
# Quantum ESPRESSO units; ENCUT and RELIABILITY_ENCUT only set the ratio
# (600/520) used to raise the QE cutoffs in the reliability test.
ENCUT = 520                  # eV
EDIFF = 1e-6                 # eV
EDIFFG = -0.02               # eV/A (negative = force criterion)
HUBBARD_U = {"Mn": 3.9}      # eV, Materials Project value; no U on Ti/Ga/Nb

# Starting magnetic moments (mu_B), all Mn spins parallel
INITIAL_MAGMOM = {
    "Li": 0.0,
    "O": 0.0,
    "Ti": 0.0,
    "Ga": 0.0,
    "Nb": 0.0,
    "Mn2+": 5.0,
    "Mn3+": 4.0,
    "Mn4+": 3.0,
}

KPOINT_BASELINE = (2, 2, 2)
KPOINT_GAMMA_ONLY = (1, 1, 1)
KPOINT_TEST_TOLERANCE = 0.001   # eV/atom: 1 meV/atom on energy differences
N_CONVERGENCE_STRUCTURES = 5

RELIABILITY_ENCUT = 600
RELIABILITY_KPOINTS = (3, 3, 3)
RELIABILITY_TOLERANCE = 0.002   # eV/atom: 2 meV/atom

# Mn oxidation-state labels from the magnetic moment: "near 5, 4 and 3 mu_B".
# Midpoints between the nominal values are used as cut points. A moment within
# MAGMOM_AMBIGUITY_WINDOW of a cut point is flagged for manual inspection.
MN_MOMENT_NOMINAL = {"Mn2+": 5.0, "Mn3+": 4.0, "Mn4+": 3.0}
MAGMOM_AMBIGUITY_WINDOW = 0.2

# Site check: largest allowed cation displacement (Angstrom) = half the
# octahedral-to-tetrahedral distance (a*sqrt(3)/4 = 1.797 A at a = 4.15 A).
MAX_CATION_DISPLACEMENT = 0.9

# --- Procedure 4: Ga site and stability gate -------------------------------
N_GA_SITE_CHECK_CELLS = 3
GA_SITE_MIN_OCTAHEDRAL_WINS = 2
STABILITY_GATE_TOLERANCE = 0.010  # eV/atom: 10 meV/atom
STABILITY_Y = 0.10

# Order of elements in every POSCAR this project writes
ELEMENT_ORDER = ("Li", "Mn", "Ti", "Ga", "Nb", "O")
