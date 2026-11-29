# Quantum ESPRESSO workflow: implementation notes

The research plan specifies VASP. `drxqe` runs the same DFT steps with
Quantum ESPRESSO (QE), for use when VASP is not available. This file lists
every choice the plan does not settle, so it can be checked by the mentor and
recorded before production runs. Plan settings live in `drxqe/constants.py`.

Running the project with QE instead of VASP is a change to the plan. Record
the date and reason here, and run **every** calculation with QE: total
energies from different codes cannot be compared.

## Ready-made structures

| Topic | Choice in the code | Why |
| :- | :- | :- |
| Source | `structures/<composition>/sNNN/POSCAR` + `meta.json`, written by `build_structures.py` (seed 2026) | These are the project's round-1 random arrangements. |
| Reading them | Each POSCAR position is matched to the ideal 4 × 4 × 5 rocksalt lattice to get its site id; the label (`Mn3`/`Mn4`, …) then comes from `meta.json` for that site. Counts, labels, `mn_start_moments` and charge balance are all cross-checked. | Any mismatch stops with an error instead of starting a wrong calculation. `python -m drxqe check-structures` runs the checks on all 320. |
| Calculation folders | `prepare` copies the POSCAR unchanged and adds `structure.json` | The run starts from exactly the file in `structures/`. |
| How many | `prepare --n 20` takes `s000`–`s019` of control, y0.05 and y0.10 | The plan budgets 35 structures per composition in total (round 1 random, later rounds from Monte Carlo); the round-1 share is not specified. 80 per composition were built, so there is room to add more. |
| y0.025 | Used for the Ga site check; not part of `prepare` by default | The plan's study compositions are y = 0, 0.05 and 0.10; y = 0.025 is listed as an optional addition. Add it with `prepare --compositions control y0.025 y0.05 y0.10`. |
| Ga/Ti swap pairs | Not in `structures/` | The plan's dopant-signal test (Procedure 5) needs 5 pairs of structures that differ by one Ga/Ti exchange. Build them before the cluster-expansion step. |

## Ga site and stability gate (plan Procedure 4)

| Topic | Choice in the code | Why / plan link |
| :- | :- | :- |
| One-Ga cells | The first three ready-made y0.025 structures (`s000`–`s002`; choose others with `ga-site prepare --ids`) | The plan says "one Ga atom per cell". `structures/y0.025` already holds random one-Ga arrangements with the right charge balance. |
| Which tetrahedral site | Among the 8 tetrahedra touching the Ga site, the one whose other three corners hold the most Li (ties: fewer high-valent cations, then a fixed order) | A Ga atom in a tetrahedral site shares faces with the octahedra at its corners. Li neighbours give the least repulsion, which gives tetrahedral Ga its best chance and makes the test conservative. |
| Ga position | Centre of the four corner-cation positions of the *relaxed* octahedral cell, then a full relaxation with the same settings | The plan says to move Ga in a relaxed arrangement. |
| Ga leaves the tetrahedral site | If Ga moves more than 0.9 Å during relaxation, the case counts as octahedral preference and is flagged in the report | A tetrahedral site that is not a local minimum cannot be preferred. **Please confirm.** |
| Stability tolerance | One-sided: pass unless y = 0.10 is more than 10 meV/atom *less* stable against the decomposition than the control. `drx gate --two-sided` uses \|difference\| ≤ 10 meV/atom instead. | The plan says "within 10 meV per atom of the control's". A Ga material that is *more* stable should not fail the gate. **Please confirm.** |
| DRX energy in the reaction | Lowest accepted energy per composition (`--drx-energy min`); `mean` is available | The plan does not say which arrangement to use. Early in the project these are random arrangements, so both compositions are compared on the same footing. |
| Reference compounds | Lowest-energy Materials Project entry for each formula (`scripts/fetch_reference_structures.py`), or your own POSCARs in `references/` | Same DFT settings as the DRX cells. The k-point mesh follows a length rule with R_k = 30 Å (the 2 × 2 × 2 DRX mesh corresponds to about 19–24 Å). |
| Energy corrections | None applied | Mn and O are balanced on both sides of the reaction, so Materials Project-style O and Mn+U corrections cancel. |

## DFT settings

| Topic | Choice in the code | Why |
| :- | :- | :- |
| k-point test | The 5 structures are relaxed and run through the static stage at both 1 × 1 × 1 and 2 × 2 × 2. The 1 meV/atom limit is applied to *every* pairwise energy difference, including pairs of different composition. | Testing full relaxations checks the setting that will be used. Including cross-composition pairs is stricter than needed for the cluster expansion. |
| Convergence structures | The first prepared structures: 2 control, 1 y = 0.05, 2 y = 0.10 (`control_s000`, `control_s001`, `y0.05_s000`, `y0.10_s000`, `y0.10_s001`) | Spread over compositions. These relaxed structures also give the early DRX energies the gate needs in week 3. |
| Reliability test | scf run with both cutoffs × 600/520 and a 3 × 3 × 3 mesh on the relaxed geometry from the chosen mesh, compared with that mesh's static energy | "Recalculated (energy only)" in the plan. |
| Charge-balance check | Counts of each Mn label must match the counts the structure was built with. Charge may move to a different Mn site; that is reported (`n_mn_label_changed`) but not failed. | The plan checks counts only. |
| Site check | Starting fractional coordinates are placed in the relaxed cell, and the mean displacement of all atoms is removed before measuring | Uniform cell expansion and rigid drift are not cation hops. |
| Core-hours | `job.slurm` logs wall seconds × tasks per stage in `stage_times.txt`; `python -m drxqe collect` sums them | Supports the plan's spending controls. Use the cluster's accounting records for the official log in `budget/core_hours_log.csv`. |
| Pseudopotentials | SSSP PBE Efficiency (GBRV ultrasoft for Li, Mn, Ti; pslibrary PAW for Ga, Nb, O), set in `config/qe.yaml` | Tested library, the usual QE counterpart of the Materials Project POTCAR set. File names must be checked against the downloaded version. |
| Cutoffs | `ecutwfc` = 70 Ry, `ecutrho` = 780 Ry by default; reliability test at 600/520 × both | The plan's 520 eV is a VASP number and does not carry over. Each cutoff is the largest SSSP 1.3 PBE Efficiency recommendation among the elements: Ga sets `ecutwfc` (70 Ry) and Mn sets `ecutrho` (780 Ry, dual 12). The reliability test then plays the same role as the 600 eV check. |
| Solver | `diagonalization = 'cg'` (conjugate gradients), set by `diagonalization:` in `config/qe.yaml`; used when the key is missing | In the first test the default Davidson solver stopped at the start of cycle 2 with error code 1547 (the full message was not saved); `cg` ran without errors with and without Hubbard U. `cg` is slower per cycle; `david` can be tried on a cluster. |
| Running on a Mac | One `pw.x` process, no `mpirun` (`config/cluster.mac.yaml`) | With the conda-forge QE 7.6 / Open MPI 5.0 build on Apple silicon, every multi-process run gave NaN values or a segmentation fault in the first cycle, and OpenMP threads were about 5× slower than one process. |
| Convergence thresholds | `conv_thr` = 1e-6 eV = 7.35e-8 Ry; `forc_conv_thr` = 0.02 eV/Å = 7.78e-4 Ry/bohr; `etot_conv_thr` = 1e-5 Ry; `press_conv_thr` = 0.5 kbar | Direct unit conversions of the plan's EDIFF and EDIFFG. QE also needs energy and pressure criteria, which VASP's EDIFFG does not have. |
| Smearing | Gaussian, `degauss` = 0.05 eV = 3.67e-3 Ry; reported energy = F + TS/2 | Matches the VASP ISMEAR = 0 / SIGMA = 0.05 setting and VASP's `energy(sigma->0)`. |
| Hubbard U | U = 3.9 eV on Mn 3d, `HUBBARD (atomic)` card (QE 7.1+) | Keeps the plan's value. The number is not exactly equivalent between codes because the projectors differ. It is the same for every QE run, so energy differences stay consistent. |
| Mn oxidation labels | QE species `Mn3` and `Mn4` (and `Mn2`) with their own `starting_magnetization` = moment ÷ valence electrons (read from the UPF file) | QE sets starting moments per species, not per atom. |
| Moment-based labels | Same 5/4/3 μB rule by default; `mn_moment_nominal` in `config/qe.yaml` can replace the nominal values | QE's sphere-integrated moments usually run below nominal. Check the first runs before trusting the charge-balance check. |
| Moments printed | `verbosity = 'high'` | Makes pw.x print the per-site magnetic moments the charge-balance check needs. |
| Stage hand-off | `python -m drxqe qe-prepare-stage` reads the last `CELL_PARAMETERS`/`ATOMIC_POSITIONS` in `pw.out` (the final ones if the relaxation converged) | pw.x has no CONTCAR file. Writing CONTCAR/POSCAR copies lets the site check, the Ga tetrahedral cells and the reliability test read the relaxed structures, and lets you open them in VESTA. |
| Scratch files | `tmp/` is deleted after each stage | Wavefunctions for 160-atom cells are large and are not reused. |
| VASP folders | `drxqe` refuses to read a stage folder that holds VASP files | Total energies from different codes have different zero points, so they must never be compared. |
