# DRX_Sim1

Simulation files for the Ga-substituted disordered-rocksalt (DRX) cathode
project, Li₁.₂Mn₀.₄Ti₀.₄₋ᵧGaᵧO₂. The study, set out in the scaled ($10,000)
research plan, asks whether replacing some Ti⁴⁺ with Ga³⁺ improves Li⁺
transport. Everything lives in [`ga_project/`](ga_project):

| Part | What it is |
| :- | :- |
| `build_structures.py` | Generates the atomic models (pure numpy) |
| `structures/` | 320 ready-made models: 80 random cation arrangements for each of 4 compositions |
| `vesta/` | The same models as single `.vasp` files, for opening in VESTA |
| `drxqe/` | Quantum ESPRESSO workflow: inputs, job scripts, checks, convergence tests and the Ga go/no-go gate |
| `config/`, `scripts/`, `tests/`, `docs/`, `budget/` | Settings, helper scripts, tests, implementation notes and a core-hour log |

The plan's DFT code is VASP. The VASP workflow, with Quantum ESPRESSO (QE)
as a backup, is in [fishwy1/DRX](https://github.com/fishwy1/DRX). This
repository holds the QE path of that code, adapted to run directly on the
structures here.

## The models

### Compositions

Every model is a 160-atom cell: 80 cation sites and 80 oxygen. Li, Mn and O
are fixed. Each Ga³⁺ replaces a Ti⁴⁺, and one Mn³⁺ becomes Mn⁴⁺ to keep the
total charge at zero.

| Composition | y | Li | Mn³⁺ | Mn⁴⁺ | Ti | Ga | Mn redox limit (e⁻ per f.u.) | Capacity equivalent (mAh/g) | Role in the plan |
| :- | -: | -: | -: | -: | -: | -: | -: | -: | :- |
| `control` | 0 | 48 | 16 | 0 | 16 | 0 | 0.400 | 132 | Ga-free control |
| `y0.025` | 0.025 | 48 | 15 | 1 | 15 | 1 | 0.375 | 123 | One Ga per cell: Ga site check; optional extra composition |
| `y0.05` | 0.05 | 48 | 14 | 2 | 14 | 2 | 0.350 | 114 | Study composition |
| `y0.10` | 0.10 | 48 | 12 | 4 | 12 | 4 | 0.300 | 96 | Study composition |

`python -m drxqe compositions` prints this table from the code.

### How they were built

`build_structures.py` starts from the rocksalt (NaCl-type) structure with a
lattice constant of 4.15 Å. Oxygen fills one face-centred-cubic grid and the
cations share the other. The cell is a 4 × 4 × 5 stack of the primitive
rocksalt cell. Each atom is 11.74 Å from its nearest periodic copy, as the
plan requires.

For each composition, the script shuffles the 80 cation labels at random
(seed 2026) and places one on each cation site, so each model has the same
atom counts in a different arrangement. No arrangement is repeated.

```bash
cd ga_project
python build_structures.py            # 80 structures per composition (as committed)
python build_structures.py --n 3      # quick test
```

### File format

```
structures/
  manifest.json                 list of every structure (composition, id, round, source)
  <composition>/sNNN/POSCAR     VASP 5 format; atoms grouped Li, Mn, Ti, Ga, O
  <composition>/sNNN/meta.json  composition, counts, site_labels, mn_start_moments
vesta/<composition>_sNNN.vasp   identical copies of the POSCARs
```

- **`site_labels`**: the label on each of the 80 cation sites (`Li`, `Mn3`, `Mn4`, `Ti`, `Ga`). Sites are numbered in the same order as the cation positions in the cell.
- **`mn_start_moments`**: the starting magnetic moment of each Mn in POSCAR order: 4 μB for Mn³⁺, 3 μB for Mn⁴⁺. A POSCAR only says "Mn", so this is how a DFT run knows which Mn starts as which ion.

`python -m drxqe check-structures` re-reads all 320 models and checks that
positions, labels, starting moments, counts and charge balance agree.

## Quantum ESPRESSO workflow

`drxqe` runs the plan's DFT steps (General Goals 2 and 3) with Quantum
ESPRESSO's `pw.x`:

| Plan step | What drxqe does | Commands |
| :- | :- | :- |
| Procedure 3: DFT energies | Relax → relax → energy for each model; SLURM job scripts; k-point and reliability tests; energies, volumes and Mn oxidation states; charge-balance and site checks | `prepare`, `write-inputs`, `collect`, `convergence-setup`, `reliability-setup`, `convergence-report` |
| Procedure 4: Ga site and stability gate | Ga moved from its octahedral site to a tetrahedral one in three relaxed y0.025 cells; reference compounds; GO/NO-GO report | `ga-site prepare`, `ga-site tetrahedral`, `references-setup`, `gate` |

### Requirements

- Python 3.10 or newer with numpy and PyYAML (`pip install -r ga_project/requirements.txt`).
- Quantum ESPRESSO 7.1 or newer on the cluster. 7.1 introduced the `HUBBARD` card the inputs use.
- [SSSP PBE Efficiency](https://www.materialscloud.org/discover/sssp) pseudopotentials.
- Optional: `pip install mp-api pymatgen` and a free Materials Project API key, to download the reference compounds for the stability check.

Run every command from the `ga_project` folder as `python -m drxqe <command>`.
Nothing needs to be installed: the job scripts add `ga_project` to
`PYTHONPATH` themselves. Every command has `--help`.

### Setup

1. Copy `config/cluster.yaml` to `config/cluster.local.yaml` and fill in your allocation, partition, cores per node and QE module.
2. Copy `config/qe.yaml` to `config/qe.local.yaml`. Check the pseudopotential file names against your SSSP download, and set `ecutwfc`/`ecutrho` to the largest SSSP recommendation among Li, Mn, Ti, Ga, Nb and O.
3. Point to the pseudopotentials and keep the two settings files in a variable:

   ```bash
   cd ga_project
   export DRX_PSEUDO_DIR=/path/to/SSSP_efficiency
   QE="--cluster config/cluster.local.yaml --qe-settings config/qe.local.yaml"
   ```

### Steps

1. **Check the models and make calculation folders.** `prepare` copies the first 20 structures of control, y0.05 and y0.10 into `runs/round1/` and adds the labels each run needs. Change the selection with `--n`, `--ids` or `--compositions`.

   ```bash
   python -m drxqe check-structures
   python -m drxqe prepare --n 20 --out runs/round1
   python -m drxqe write-inputs runs/round1 $QE
   ```

2. **Benchmark one run** before spending more (plan, *Spending controls*). Each job logs its run time; `collect` turns that into core-hours.

   ```bash
   scripts/submit_all.sh runs/round1 --limit 1
   ```

3. **k-point test**, which decides about half of the computing cost:

   ```bash
   python -m drxqe convergence-setup --source runs/round1 $QE
   scripts/submit_all.sh runs/convergence/kpoints
   python -m drxqe convergence-report kpoints --out results/kpoint_test.md
   ```

4. **Reliability test**: energies again with both cutoffs × 600/520 (the plan's 520 → 600 eV step) and a 3 × 3 × 3 mesh. Use `k111` if the k-point test passed, otherwise `k222`.

   ```bash
   python -m drxqe reliability-setup --relaxed runs/convergence/kpoints/k111 $QE
   scripts/submit_all.sh runs/convergence/reliability
   python -m drxqe convergence-report reliability --baseline runs/convergence/kpoints/k111 --out results/reliability_test.md
   ```

5. **Ga site check.** Relax three one-Ga cells (`structures/y0.025/s000`–`s002`), then build and relax the same cells with Ga in a tetrahedral site. Use the mesh chosen in step 3.

   ```bash
   python -m drxqe ga-site prepare
   python -m drxqe write-inputs runs/ga_site/oct --kpoints 1 1 1 $QE
   scripts/submit_all.sh runs/ga_site/oct
   # after they finish:
   python -m drxqe ga-site tetrahedral
   python -m drxqe write-inputs runs/ga_site/tet --kpoints 1 1 1 $QE
   scripts/submit_all.sh runs/ga_site/tet
   ```

6. **Reference compounds** (LiGaO₂, Li₂TiO₃, LiMnO₂, Li₂MnO₃) for the stability check. Check the polymorphs listed in `references/sources.csv`, or put your own POSCAR at `references/<formula>.vasp`.

   ```bash
   MP_API_KEY=... python scripts/fetch_reference_structures.py --out references
   python -m drxqe references-setup $QE
   scripts/submit_all.sh runs/references
   ```

7. **Go/no-go gate.** This writes `results/ga_gate.md`, a readable report ending in GO or NO-GO, and `results/ga_gate.json`.

   ```bash
   python -m drxqe collect runs/convergence/kpoints/k111 --out results/dft_summary.csv
   python -m drxqe gate
   ```

8. **Production runs.** If the Gamma point passed, rewrite the round-1 inputs with it. Then run a pilot, and stop to reassess if the pilot uses more than 20% of the budget.

   ```bash
   python -m drxqe write-inputs runs/round1 --kpoints 1 1 1 $QE
   scripts/submit_all.sh runs/round1 --limit 10
   scripts/submit_all.sh runs/round1
   python -m drxqe collect runs/round1 --out results/dft_summary.csv
   ```

### What a run looks like

```
runs/round1/y0.10/y0.10_s000/
  POSCAR, structure.json   starting model (copied from structures/) and its labels
  relax1/                  vc-relax, pass 1: pw.in, pw.out, CONTCAR
  relax2/                  vc-relax, pass 2, started from relax1's final structure
  static/                  scf energy on relax2's final structure
  job.slurm                runs the three stages and skips any that already finished
  stage_times.txt          run time per stage (for core-hours)
```

pw.x does not write a CONTCAR file. Between stages, the job script runs
`python -m drxqe qe-prepare-stage`, which reads the final structure from
`pw.out` and writes the next `pw.in`. It also saves `CONTCAR`/`POSCAR` copies
in POSCAR format, which VESTA can open.

### Results

`collect` writes `results/dft_summary.csv`, one row per calculation, and lists
any flagged runs with the reason:

| Column | Meaning |
| :- | :- |
| `energy_eV`, `energy_eV_per_atom` | Final energy (zero-smearing estimate F + TS/2) |
| `volume_A3` | Relaxed cell volume |
| `mn_expected`, `mn_found`, `charge_balance_ok` | Mn³⁺/Mn⁴⁺ counts the model started with, the counts read from the final magnetic moments, and whether they match |
| `max_cation_displacement_A`, `site_check_ok` | Largest cation move from its starting site, and whether it stays within the plan's 0.9 Å |
| `status` | `accepted`, `flagged`, `in_progress` or `not_run` |
| `core_hours` | From the job's own timing log |

### Test run on a Mac

A single energy calculation on one model is a useful check of the whole setup
before cluster time is spent. These steps follow the first test, on an M5 Pro
MacBook Pro with 24 GB of memory.

1. **Install** Python and Quantum ESPRESSO together with conda (conda-forge has Apple-silicon builds):

   ```bash
   conda create -n drx -c conda-forge python=3.12 numpy pyyaml pytest qe -y
   conda activate drx
   ```

2. **Download the PBE pseudopotentials**: `SSSP_1.3.0_PBE_efficiency.tar.gz`, not the PBEsol or precision sets. Check the download and unpack it:

   ```bash
   curl -L -o ~/Downloads/SSSP_1.3.0_PBE_efficiency.tar.gz \
     "https://archive.materialscloud.org/records/gvag2-y0636/files/SSSP_1.3.0_PBE_efficiency.tar.gz?download=1"
   md5 ~/Downloads/SSSP_1.3.0_PBE_efficiency.tar.gz      # a58f1b3373f330179fd0832c48bb9a52
   mkdir -p ~/SSSP_efficiency
   tar -xzf ~/Downloads/SSSP_1.3.0_PBE_efficiency.tar.gz -C ~/SSSP_efficiency
   ```

3. **Use the Mac settings**, which run a single `pw.x` process:

   ```bash
   cd ga_project
   cp config/cluster.mac.yaml config/cluster.local.yaml
   cp config/qe.yaml config/qe.local.yaml
   sed -i '' "s|^pseudo_dir:.*|pseudo_dir: $HOME/SSSP_efficiency|" config/qe.local.yaml
   ```

4. **Run one energy calculation** on `control/s000`. The job script runs without SLURM, and `caffeinate -i` keeps the Mac awake (keep it plugged in, lid open). `nohup … &` keeps it running if Terminal is closed.

   ```bash
   python -m drxqe prepare --compositions control --ids s000 --out runs/test
   python -m drxqe write-inputs runs/test --kpoints 1 1 1 --workflow static \
       --cluster config/cluster.local.yaml --qe-settings config/qe.local.yaml
   cd runs/test/control/control_s000
   nohup caffeinate -i bash job.slurm > run.log 2>&1 &
   ```

5. **Follow it**: `grep -E "estimated scf accuracy|total magnetization" static/pw.out | tail -4`. The accuracy should fall toward the target of 7.35 × 10⁻⁸ Ry (the plan's 10⁻⁶ eV), and the total magnetization should level off near 64 μB per cell for the control (16 Mn³⁺ × 4 μB). When `run.log` ends with "all stages finished", run `python -m drxqe collect runs/test --out results/test_summary.csv` from `ga_project` and check `charge_balance_ok`.

What the first test found, and why the settings are as they are:

| Finding | Consequence |
| :- | :- |
| With the conda-forge build (QE 7.6, Open MPI 5.0, OpenBLAS 0.3.34), every run started through `mpirun`, with 4, 8 or 12 processes, gave NaN values or a segmentation fault in the first cycle. One process worked. | `config/cluster.mac.yaml` runs one process. On a cluster, use the cluster's own QE and MPI. |
| OpenMP threads (1 process × 8 threads) worked but took about 11 minutes for the first cycle, against about 2 minutes for one process. | Threads are not used on the Mac. |
| The default Davidson solver stopped at the start of cycle 2 with error code 1547 (the full message was not saved). Conjugate gradients (`cg`) ran without errors, with or without Hubbard U. | `diagonalization: cg` is the default in `config/qe.yaml`. |
| The first cycles lose most of the starting magnetization (about 1 μB per cell after cycle 1) and then rebuild it (about 14 μB after cycle 4). The accuracy jumps at cycle 2 and then falls. | Normal for a large magnetic cell started from atomic densities; check that the magnetization levels off near the expected value. |

A full energy calculation with `cg` on one process takes several hours. Relaxations
(`--workflow full`) take days per model on a laptop, so they belong on a cluster.

### Things to check before production

- **Solver.** `diagonalization: cg` in `config/qe.yaml` is robust but slower than Davidson. On a cluster you can try `david` on one model; switch back to `cg` if the run stops with an error in the solver.
- **Mn moments.** QE reports magnetic moments integrated in small spheres, which usually come out below the nominal 5/4/3 μB used to label Mn²⁺/Mn³⁺/Mn⁴⁺. Look at the moments from the first runs. If they are shifted, set `mn_moment_nominal` in `config/qe.yaml` and record the change.
- **Don't mix codes.** VASP and QE energies cannot be compared. If the project runs on QE, every calculation must use it: structures, Ga cells, reference compounds and convergence tests. `drxqe` refuses to read VASP folders.
- **Open choices.** [`ga_project/docs/QE_NOTES.md`](ga_project/docs/QE_NOTES.md) lists every choice the plan leaves open, with reasons. The ones that affect the gate:
  - the stability test is one-sided by default (`--two-sided` is available);
  - a tetrahedral Ga that relaxes back out of its site counts as octahedral preference;
  - the reaction uses the lowest-energy DRX model per composition (`--drx-energy mean` is available).
- **Still to do.** The plan's dopant-signal test needs 5 pairs of models that differ by one Ga/Ti exchange. They are not in `structures/` yet and are needed before the cluster-expansion step.

## Tests

```bash
cd ga_project
pip install -r requirements.txt
pytest -q tests        # 38 tests, about 3 seconds
```

The tests read the real structures. They also run the whole workflow on
fake `pw.out` files: prepare → inputs → runs → collect → convergence tests →
Ga site check → references → gate. GitHub Actions runs them on every pull
request.

## VASP inputs (`make_vasp_inputs.py`)

`ga_project/make_vasp_inputs.py` turns each model in `structures/` into a ready-to-run
VASP calculation folder, for use if a VASP licence becomes available. No POTCAR is
created or stored, because VASP data is licensed.

**Usage** (run from inside `ga_project/`):

    python3 make_vasp_inputs.py --limit 2    # first 2 per composition, for a test
    python3 make_vasp_inputs.py              # all 320

Output goes to `calcs/`, which is not committed because it can be regenerated.
Each model gets three stages (`01_relax`, `02_relax`, `03_static`), a `potcar_list.txt`,
a Slurm job script `run_all.sh`, and `meta.json` (the Mn3+/Mn4+ assignment used for the
starting magnetic moments).

**Settings from the research plan (Step 3):** PBE, U = 3.9 eV on Mn only, 520 eV cutoff,
EDIFF 1e-6, force threshold 0.02 eV/A, spin-polarized, starting moments 4 (Mn3+) and
3 (Mn4+) muB, 2x2x2 k-mesh.

**Assumptions to confirm** (not in the plan): 0.6 muB starting moment on Li, Ti, Ga and O;
POTCARs Li_sv, Mn_pv, Ti_pv, Ga_d, O; ALGO Fast, ISMEAR 0, SIGMA 0.05, LASPH and LMAXMIX 4.
Cluster settings in `run_all.sh` are marked `CHANGE_ME`.

**Status:** tested only for file generation. Never run against real VASP.

## Repository layout

```
ga_project/
  build_structures.py       model generator
  structures/               320 ready-made models (POSCAR + meta.json) and manifest.json
  vesta/                    the same models as .vasp files for VESTA
  drxqe/                    Quantum ESPRESSO workflow (python -m drxqe)
    ga_structures.py        reads and checks the ready-made models
    qe_inputs.py            pw.x inputs and the stage hand-off
    qe_outputs.py           pw.out parsing
    outputs.py              Mn labels, charge-balance and site checks, summary table
    convergence.py          k-point and reliability tests
    ga_gate.py              Ga site preference, reaction energies, gate report
    slurm.py                job scripts
    compositions.py, structure.py, constants.py   compositions, geometry, plan settings
    cli.py                  the commands
  config/cluster.yaml       cluster template
  config/cluster.mac.yaml   settings for a test run on a Mac (one process)
  config/qe.yaml            pseudopotentials, cutoffs, Hubbard U, solver
  scripts/                  submit_all.sh, fetch_reference_structures.py
  docs/QE_NOTES.md          choices the plan leaves open
  budget/core_hours_log.csv core-hour log template
  tests/                    pytest suite
  runs/, results/           created by the workflow (runs/ is ignored by git)
```

## References

- Research plan: *Research Plan – Ga-Substituted DRX Cathodes (Scaled, $10,000)*, in the project's Google Drive.
- Lee, J. et al. *Science* 343, 519 (2014); Urban, A., Lee, J., Ceder, G. *Adv. Energy Mater.* 4, 1400478 (2014): Li percolation in DRX cathodes.
- Jain, A. et al. *Phys. Rev. B* 84, 045115 (2011): the U = 3.9 eV value for Mn.
- Prandini, G. et al. *npj Comput. Mater.* 4, 72 (2018): SSSP pseudopotentials.
- Giannozzi, P. et al. *J. Phys.: Condens. Matter* 29, 465901 (2017): Quantum ESPRESSO.
