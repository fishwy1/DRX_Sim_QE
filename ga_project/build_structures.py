"""
Round-1 structure generator for Li1.2Mn0.4Ti(0.4-y)Ga(y)O2 disordered rocksalt.
Pure numpy: no pymatgen needed. Writes VASP POSCARs + a manifest.

Usage:  python build_structures.py            (80 structures per composition)
        python build_structures.py --n 3      (quick test)
"""
import argparse, json, os
import numpy as np

A = 4.15                      # starting conventional lattice constant (Å)
NX, NY, NZ = 4, 4, 5          # supercell of the PRIMITIVE rocksalt cell
MIN_DIST = 1.8                # sanity check on cation-O distances (Å)

# counts per 80 cation sites: Li, Mn3+, Mn4+, Ti, Ga
COMPS = {
    "control": dict(Li=48, Mn3=16, Mn4=0, Ti=16, Ga=0),
    "y0.025":  dict(Li=48, Mn3=15, Mn4=1, Ti=15, Ga=1),
    "y0.05":   dict(Li=48, Mn3=14, Mn4=2, Ti=14, Ga=2),
    "y0.10":   dict(Li=48, Mn3=12, Mn4=4, Ti=12, Ga=4),
}
CHARGE = dict(Li=1, Mn3=3, Mn4=4, Ti=4, Ga=3)

def check_comp(name, c):
    n = sum(c.values())
    q = sum(CHARGE[k] * v for k, v in c.items())
    assert n == 80, f"{name}: {n} cations, expected 80"
    assert q == 160, f"{name}: cation charge {q}, expected +160 to balance 80 O2-"

def lattice():
    prim = 0.5 * A * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
    return prim * np.array([[NX], [NY], [NZ]])

def sites():
    idx = [(i, j, k) for i in range(NX) for j in range(NY) for k in range(NZ)]
    cat = np.array([[i / NX, j / NY, k / NZ] for i, j, k in idx])
    ani = cat + np.array([0.5 / NX, 0.5 / NY, 0.5 / NZ])   # O at (1/2,1/2,1/2) prim
    return cat % 1.0, ani % 1.0

def min_distance(L, f1, f2):
    best = 1e9
    for a in f1:
        d = f2 - a
        d -= np.round(d)
        best = min(best, np.linalg.norm(d @ L, axis=1).min())
    return best

def write_poscar(path, title, L, groups):
    with open(path, "w") as f:
        f.write(title + "\n1.0\n")
        for v in L: f.write("  %.10f %.10f %.10f\n" % tuple(v))
        names = [g for g, c in groups if len(c)]
        f.write(" ".join(names) + "\n" + " ".join(str(len(c)) for g, c in groups if len(c)) + "\nDirect\n")
        for g, c in groups:
            for p in c: f.write("  %.10f %.10f %.10f\n" % tuple(p))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--out", default="structures")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    L = lattice()
    cat, ani = sites()
    print(f"cell volume {abs(np.linalg.det(L)):.1f} Å^3, lengths {np.linalg.norm(L,axis=1).round(2)}")
    print(f"cation-O nearest distance {min_distance(L, cat[:5], ani):.3f} Å")
    manifest = []
    rng = np.random.default_rng(args.seed)
    for name, c in COMPS.items():
        check_comp(name, c)
        seen = set()
        for n in range(args.n):
            while True:
                labels = np.array(["Li"] * c["Li"] + ["Mn3"] * c["Mn3"] + ["Mn4"] * c["Mn4"]
                                  + ["Ti"] * c["Ti"] + ["Ga"] * c["Ga"])
                rng.shuffle(labels)
                key = labels.tobytes()
                if key not in seen: seen.add(key); break
            d = os.path.join(args.out, name, f"s{n:03d}")
            os.makedirs(d, exist_ok=True)
            el = lambda e: cat[np.isin(labels, e)]
            groups = [("Li", el(["Li"])), ("Mn", el(["Mn3", "Mn4"])),
                      ("Ti", el(["Ti"])), ("Ga", el(["Ga"])), ("O", ani)]
            write_poscar(os.path.join(d, "POSCAR"), f"{name} s{n:03d}", L, groups)
            # Mn ordering in POSCAR follows site order; record which Mn are 4+ (for MAGMOM 3 vs 4)
            mn_labels = [l for l in labels if l in ("Mn3", "Mn4")]
            json.dump({"composition": name, "counts": c,
                       "mn_start_moments": [4.0 if l == "Mn3" else 3.0 for l in mn_labels],
                       "site_labels": labels.tolist()},
                      open(os.path.join(d, "meta.json"), "w"))
            manifest.append(dict(composition=name, id=f"s{n:03d}", round=1, source="random"))
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=1)
    print(f"wrote {len(manifest)} structures to {args.out}/")

if __name__ == "__main__":
    main()
