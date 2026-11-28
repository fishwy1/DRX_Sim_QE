"""Read pw.x output files: the QE counterpart of ``outputs.parse_outcar``.

``parse_pw_output`` returns the same keys as ``parse_outcar`` (energies in
eV, volume in A^3, per-atom magnetic moments), plus the last cell and atomic
positions printed, which ``qe_inputs.prepare_stage`` uses to start the next
stage.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .qe_inputs import BOHR_TO_ANG, RY_TO_EV

_FREE = re.compile(r"^!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry", re.M)
_SMEAR = re.compile(r"smearing contrib\. \(-TS\)\s+=\s+(-?\d+\.\d+)\s+Ry")
_VOLUME = re.compile(r"unit-cell volume\s+=\s+(\d+\.\d+)\s+\(a\.u\.\)\^3")
_NEW_VOLUME = re.compile(r"new unit-cell volume\s+=\s+(\d+\.\d+)\s+a\.u\.\^3")
_MAGN = re.compile(r"atom[:\s]+(\d+).*?magn[=:]\s*(-?\d+\.\d+)")
_CELL = re.compile(r"CELL_PARAMETERS\s*\(?\s*(alat\s*=\s*[-0-9.]+|bohr|angstrom|alat)?\s*\)?",
                   re.I)
_POS = re.compile(r"ATOMIC_POSITIONS\s*\(?\s*(crystal|angstrom|bohr|alat)\s*\)?", re.I)
_ALAT = re.compile(r"lattice parameter \(alat\)\s+=\s+(\d+\.\d+)\s+a\.u\.")


def parse_pw_output(path: Path) -> dict:
    text = Path(path).read_text(errors="replace")
    out = {
        "finished": "JOB DONE." in text,
        "relax_converged": ("End final coordinates" in text
                            and "The maximum number of steps has been reached" not in text),
        "energy_sigma0": None,
        "energy_toten": None,
        "volume": None,
        "n_ionic_steps": len(_FREE.findall(text)),
        "magnetization": None,
        "final_lattice": None,
        "final_frac": None,
    }
    free = _FREE.findall(text)
    if free:
        f_ry = float(free[-1])
        # sigma -> 0 estimate, as VASP's energy(sigma->0) = F + TS/2
        last_bang = text.rfind("!    total energy")
        smear = _SMEAR.findall(text[last_bang:])
        e0_ry = f_ry - 0.5 * float(smear[0]) if smear else f_ry
        out["energy_toten"] = f_ry * RY_TO_EV
        out["energy_sigma0"] = e0_ry * RY_TO_EV
    vols = _NEW_VOLUME.findall(text) or _VOLUME.findall(text)
    if vols:
        out["volume"] = float(vols[-1]) * BOHR_TO_ANG ** 3
    out["magnetization"] = _last_moments(text)
    out["final_lattice"], out["final_frac"] = _last_geometry(text)
    return out


def _last_moments(text: str):
    idx = text.rfind("Magnetic moment per site")
    if idx < 0:
        return None
    moments = {}
    for ln in text[idx:].splitlines()[1:]:
        m = _MAGN.search(ln)
        if m:
            moments[int(m.group(1))] = float(m.group(2))
        elif ln.strip() and moments:
            break
    if not moments:
        return None
    return [moments[i] for i in sorted(moments)]


def _block_after(text: str, start: int, n: int) -> list:
    rows = []
    for ln in text[start:].splitlines()[1:]:
        parts = ln.split()
        if not parts:
            if rows:
                break
            continue
        rows.append(parts)
        if len(rows) == n:
            break
    return rows


def _last_geometry(text: str):
    """Last CELL_PARAMETERS and ATOMIC_POSITIONS (crystal) printed by vc-relax."""
    lattice = frac = None
    cells = list(_CELL.finditer(text))
    if cells:
        m = cells[-1]
        rows = _block_after(text, m.start(), 3)
        vec = np.array([[float(x) for x in r[:3]] for r in rows])
        unit = (m.group(1) or "alat").lower().replace(" ", "")
        if unit.startswith("alat="):
            vec *= float(unit.split("=")[1]) * BOHR_TO_ANG
        elif unit == "alat":
            alat = _ALAT.findall(text)
            vec *= float(alat[0]) * BOHR_TO_ANG
        elif unit == "bohr":
            vec *= BOHR_TO_ANG
        lattice = vec
    nat = re.search(r"number of atoms/cell\s+=\s+(\d+)", text)
    positions = list(_POS.finditer(text))
    if positions and nat:
        m = positions[-1]
        if m.group(1).lower() != "crystal":
            raise ValueError("expected ATOMIC_POSITIONS (crystal) in pw.out")
        rows = _block_after(text, m.start(), int(nat.group(1)))
        frac = np.array([[float(x) for x in r[1:4]] for r in rows])
    return lattice, frac
