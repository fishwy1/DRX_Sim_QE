"""
Turn the structures made by build_structures.py into ready-to-run VASP folders.
Settings follow Step 3 of the research plan. Needs only the python standard library.
No POTCAR is written (licensed). A recipe for building it is included instead.

Usage:  python make_vasp_inputs.py                 (all structures)
        python make_vasp_inputs.py --limit 2       (first 2 per composition, for testing)
"""
import argparse, json, os, shutil

# ---- settings from the plan (Step 3) -----------------------------------
ENCUT = 520          # eV plane-wave cutoff
EDIFF = "1E-6"       # electronic convergence (eV)
EDIFFG = -0.02       # force threshold (eV/Angstrom)
KMESH = (2, 2, 2)    # baseline k-points (a 1x1x1 test is a later step)
U_VALUES = {"Mn": 3.9}              # Hubbard U (eV); none on Ti, Ga, Li, O
U_L = {"Mn": 2}                     # d-electrons for Mn; -1 means "no U"
OTHER_MOMENT = 0.6                  # starting moment for non-Mn atoms (ASSUMPTION: Materials Project default)
POTCAR_NAMES = {"Li": "Li_sv", "Mn": "Mn_pv", "Ti": "Ti_pv", "Ga": "Ga_d", "O": "O"}  # ASSUMPTION: Materials Project choices; confirm with mentor
# -------------------------------------------------------------------------

def read_poscar_header(path):
    lines = open(path).read().splitlines()
    return lines[5].split(), [int(x) for x in lines[6].split()]

def magmom_string(elements, counts, mn_moments):
    parts, mn_i = [], 0
    for el, n in zip(elements, counts):
        if el == "Mn":
            assert n == len(mn_moments), "Mn count mismatch with meta.json"
            parts += [f"{m}" for m in mn_moments]
        else:
            parts.append(f"{n}*{OTHER_MOMENT}")
    return " ".join(parts)

def incar(name, elements, counts, mn_moments, stage):
    ldaul = " ".join(str(U_L.get(e, -1)) for e in elements)
    ldauu = " ".join(str(U_VALUES.get(e, 0)) for e in elements)
    ldauj = " ".join("0" for _ in elements)
    t = f"""SYSTEM = {name} {stage}
# --- method ---
GGA = PE
PREC = Accurate
ENCUT = {ENCUT}
EDIFF = {EDIFF}
ALGO = Fast
NELM = 150
LASPH = .TRUE.
LREAL = Auto
ISMEAR = 0
SIGMA = 0.05
# --- magnetism (all Mn spins parallel) ---
ISPIN = 2
MAGMOM = {magmom_string(elements, counts, mn_moments)}
# --- Hubbard U (Mn only) ---
LDAU = .TRUE.
LDAUTYPE = 2
LDAUL = {ldaul}
LDAUU = {ldauu}
LDAUJ = {ldauj}
LDAUPRINT = 1
LMAXMIX = 4
# --- output ---
LWAVE = .FALSE.
LCHARG = .FALSE.
"""
    if stage.endswith("relax"):
        t += f"""# --- relaxation: positions, cell shape and volume ---
IBRION = 2
ISIF = 3
NSW = 200
EDIFFG = {EDIFFG}
"""
    else:
        t += """# --- final fixed-geometry energy ---
IBRION = -1
NSW = 0
LORBIT = 11
"""
    return t

def kpoints():
    return f"Gamma-centered mesh\n0\nGamma\n{KMESH[0]} {KMESH[1]} {KMESH[2]}\n0 0 0\n"

RUN_SCRIPT = """#!/bin/bash
#SBATCH --job-name={name}
#SBATCH --nodes=1
#SBATCH --ntasks=64            # CHANGE_ME: cores per node on your cluster
#SBATCH --time=48:00:00        # CHANGE_ME
#SBATCH --partition=CHANGE_ME
#SBATCH --account=CHANGE_ME
# Runs 3 stages in order: 01_relax -> 02_relax -> 03_static
set -e
# module load vasp             # CHANGE_ME: how your cluster loads VASP
VASP="srun vasp_std"           # CHANGE_ME: your launch command
PSP="${{VASP_PSP_DIR:?set VASP_PSP_DIR to the PAW_PBE folder}}"

cd "$(dirname "$0")"
# build POTCAR from the licensed library, in the same element order as POSCAR
rm -f POTCAR
for el in $(cat potcar_list.txt); do cat "$PSP/$el/POTCAR" >> POTCAR; done

prev=""
for stage in 01_relax 02_relax 03_static; do
  cd $stage
  if [ -f DONE ]; then cd ..; prev=$stage; continue; fi
  if [ -n "$prev" ]; then cp ../$prev/CONTCAR POSCAR; fi
  cp ../POTCAR POTCAR
  $VASP > vasp.out 2>&1
  if [[ $stage == *relax ]] && ! grep -q "reached required accuracy" OUTCAR; then
    echo "$stage did not converge; stopping" >&2; exit 1
  fi
  touch DONE
  cd ..; prev=$stage
done
echo "all stages finished"
"""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="structures")
    ap.add_argument("--out", default="calcs")
    ap.add_argument("--limit", type=int, default=None, help="max structures per composition")
    a = ap.parse_args()

    n = 0
    for comp in sorted(os.listdir(a.src)):
        cdir = os.path.join(a.src, comp)
        if not os.path.isdir(cdir): continue
        ids = sorted(d for d in os.listdir(cdir) if d.startswith("s"))[: a.limit]
        for sid in ids:
            src = os.path.join(cdir, sid)
            meta = json.load(open(os.path.join(src, "meta.json")))
            elements, counts = read_poscar_header(os.path.join(src, "POSCAR"))
            name = f"{comp}_{sid}"
            dst = os.path.join(a.out, comp, sid)
            for stage in ("01_relax", "02_relax", "03_static"):
                os.makedirs(os.path.join(dst, stage), exist_ok=True)
                open(os.path.join(dst, stage, "INCAR"), "w").write(
                    incar(name, elements, counts, meta["mn_start_moments"], stage))
                open(os.path.join(dst, stage, "KPOINTS"), "w").write(kpoints())
            shutil.copy(os.path.join(src, "POSCAR"), os.path.join(dst, "01_relax", "POSCAR"))
            shutil.copy(os.path.join(src, "meta.json"), os.path.join(dst, "meta.json"))
            open(os.path.join(dst, "potcar_list.txt"), "w").write(" ".join(POTCAR_NAMES[e] for e in elements) + "\n")
            rs = os.path.join(dst, "run_all.sh")
            open(rs, "w").write(RUN_SCRIPT.format(name=name))
            os.chmod(rs, 0o755)
            n += 1
    print(f"wrote {n} calculation folders to {a.out}/")

if __name__ == "__main__":
    main()
