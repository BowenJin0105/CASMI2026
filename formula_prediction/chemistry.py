"""Mass decomposition and fragment evidence for neutral molecular formulas."""

from dataclasses import dataclass
from itertools import product
import math
import re

import numpy as np


# The order is the Hill order for carbon-containing compounds.
ELEMENTS = ("C", "H", "Br", "Cl", "F", "I", "N", "O", "P", "S", "Si")
MASS = np.array([
    12.0, 1.00782503223, 78.9183376, 34.968852682, 18.99840316273,
    126.9044719, 14.00307400443, 15.99491461957, 30.97376199842,
    31.9720711744, 27.97692653465,
])
BOUNDS = np.array([125, 250, 4, 6, 12, 3, 18, 44, 4, 6, 3])
DBE = np.array([2, -1, -1, -1, -1, -1, 1, 0, 1, 0, 2])
CORE = [6, 7, 8, 9]
RARE = [2, 3, 4, 5, 10]
ELEMENT_PENALTIES = np.array([0, 0, 0.9, 0.7, 0.8, 1.4, 0.17, 0, 0.55, 0.4, 1.5])
TOKEN = re.compile(r"([A-Z][a-z]?)([1-9][0-9]*)?")
PROTON = 1.007276466621
WATER = 18.010564684
SODIUM = 22.989220702
POTASSIUM = 38.963157906


@dataclass(frozen=True)
class Adduct:
    shift: float
    charge: int
    molecules: int = 1

    def neutral_mass(self, precursor):
        return (abs(self.charge) * precursor - self.shift) / self.molecules


ADDUCTS = {
    "[M+H]+": Adduct(PROTON, 1),
    "[M+NH4]+": Adduct(18.033825553, 1),
    "[M-H2O+H]+": Adduct(PROTON - WATER, 1),
    "[M-2H2O+H]+": Adduct(PROTON - 2 * WATER, 1),
    "[M+Na]+": Adduct(SODIUM, 1),
    "[M+K]+": Adduct(POTASSIUM, 1),
    "[M-H]-": Adduct(-PROTON, -1),
    "[M-H2O-H]-": Adduct(-WATER - PROTON, -1),
    "[M+CH2O2-H]-": Adduct(46.005479304 - PROTON, -1),
    "[M+Cl]-": Adduct(34.969401262, -1),
    "[M+2H]2+": Adduct(2 * PROTON, 2),
    "[M-2H]2-": Adduct(-2 * PROTON, -2),
    "[2M+H]+": Adduct(PROTON, 1, 2),
    "[2M-H]-": Adduct(-PROTON, -1, 2),
    "[M]+": Adduct(-0.00054858, 1),
    "[M]-": Adduct(0.00054858, -1),
}
ALIASES = {
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M-H4O2+H]+": "[M-2H2O+H]+",
    "[M+H3N+H]+": "[M+NH4]+",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
}


def formula_text(counts):
    return "".join(
        element + (str(count) if count != 1 else "")
        for element, count in zip(ELEMENTS, counts) if count
    )


def normalise_label(text):
    """Order formula tokens without altering labels outside the search alphabet."""
    tokens = TOKEN.findall(text or "")
    if not tokens or "".join(a + b for a, b in tokens) != text:
        return text or ""
    counts = {element: int(count or 1) for element, count in tokens}
    if len(counts) != len(tokens) or not counts.keys() <= set(ELEMENTS):
        return text
    return formula_text([counts.get(element, 0) for element in ELEMENTS])


def composition_prior(candidates):
    """Downweight complex heteroatom combinations without discarding them."""
    carbon, nitrogen = candidates[:, 0], candidates[:, 6]
    excess_nitrogen = np.maximum(nitrogen - (0.25 * carbon + 2), 0)
    rare_count = candidates[:, RARE].sum(axis=1)
    penalty = (
        candidates @ ELEMENT_PENALTIES
        + 0.2 * excess_nitrogen
        + 0.35 * np.maximum(rare_count - 1, 0)
    )
    return np.exp(-penalty)


@dataclass(frozen=True)
class Spectrum:
    spectrum_id: str
    precursor: float
    adduct_name: str
    adduct: Adduct
    mz: np.ndarray
    intensity: np.ndarray
    instrument: str

    @property
    def neutral_mass(self):
        return self.adduct.neutral_mass(self.precursor)


def make_spectrum(spectrum_id, precursor, adduct_name, mode, mz, intensity, instrument):
    name = (adduct_name or "").replace(" ", "").strip()
    name = ALIASES.get(name, name)
    adduct = ADDUCTS.get(name)
    if adduct is None:
        return None, "unsupported_adduct"
    mode = (mode or "").lower().strip()
    if mode in ("positive", "negative") and (adduct.charge > 0) != (mode == "positive"):
        return None, "adduct_polarity_conflict"
    if precursor is None or not math.isfinite(precursor) or adduct.neutral_mass(precursor) <= 0:
        return None, "invalid_precursor"

    masses = np.asarray(mz if mz is not None else [], dtype=float)
    weights = np.asarray(intensity if intensity is not None else [], dtype=float)
    if masses.ndim != 1 or masses.shape != weights.shape:
        masses = weights = np.empty(0)
    valid = np.isfinite(masses) & np.isfinite(weights) & (masses > 0) & (weights > 0)
    order = np.argsort(masses[valid], kind="stable")
    return Spectrum(
        spectrum_id, precursor, name, adduct, masses[valid][order],
        weights[valid][order], instrument or "",
    ), None


class FormulaEnumerator:
    """Solve carbon and hydrogen counts from an exact mass and heavy-element counts."""

    def __init__(self, bounds=BOUNDS, max_rare_atoms=3):
        self.bounds = np.minimum(BOUNDS, bounds)
        core = np.array(list(product(*(range(int(self.bounds[i]) + 1) for i in CORE))), dtype=np.int16)
        core_mass = core @ MASS[CORE]
        order = core_mass.argsort()
        self.core = core[order]
        self.core_mass = core_mass[order]
        rare = np.array([
            counts for counts in product(
                *(range(min(max_rare_atoms, int(self.bounds[i])) + 1) for i in RARE)
            ) if sum(counts) <= max_rare_atoms
        ], dtype=np.int16)
        self.rare = rare
        self.rare_mass = rare @ MASS[RARE]

    def enumerate(self, target, tolerance, *, parent):
        """Enumerate exact-mass matches within the configured elemental bounds."""
        if target <= 0 or tolerance <= 0:
            return np.empty((0, len(ELEMENTS)), dtype=np.int16)

        # CH contributes an integer nominal mass plus the hydrogen mass defect.
        hydrogen_defect = MASS[1] - 1
        steps = math.ceil(self.bounds[1] * hydrogen_defect + 2 * tolerance)
        matches = []
        for rare, rare_mass in zip(self.rare, self.rare_mass):
            end = self.core_mass.searchsorted(target - rare_mass + tolerance, side="right")
            if not end:
                continue
            residual = target - rare_mass - self.core_mass[:end]
            largest_nominal = np.floor(residual + tolerance).astype(int)
            for shift in range(steps + 1):
                nominal = largest_nominal - shift
                residue = nominal % 12
                # For every nominal mass, H has a fixed remainder modulo 12.
                h_centre = ((residual - nominal) / hydrogen_defect - residue) / 12
                nearest = np.rint(h_centre).astype(int)
                near_offsets = range(-int(tolerance / (12 * hydrogen_defect) + 0.5),
                                     int(tolerance / (12 * hydrogen_defect) + 0.5) + 1)
                for offset in near_offsets:
                    hydrogen = residue + 12 * (nearest + offset)
                    carbon = (nominal - hydrogen) // 12
                    fits = (
                        (hydrogen >= 0) & (hydrogen <= self.bounds[1])
                        & (carbon >= int(parent)) & (carbon <= self.bounds[0])
                        & (np.abs(residual - (12 * carbon + MASS[1] * hydrogen)) <= tolerance)
                    )
                    if not np.any(fits):
                        continue
                    found = np.empty((np.count_nonzero(fits), len(ELEMENTS)), dtype=np.int16)
                    found[:, 0] = carbon[fits]
                    found[:, 1] = hydrogen[fits]
                    found[:, CORE] = self.core[:end][fits]
                    found[:, RARE] = rare
                    dbe2 = 2 + found @ DBE
                    if parent:
                        found = found[(dbe2 >= 0) & (dbe2 % 2 == 0)]
                    else:
                        found = found[(dbe2 >= -1) & (found.sum(axis=1) > 0)]
                    if len(found):
                        matches.append(found)
        return np.vstack(matches) if matches else np.empty((0, len(ELEMENTS)), dtype=np.int16)


def fragment_evidence(spectrum, candidates, enumerator, peak_limit, fragment_ppm):
    """Weight peaks explainable by an elemental subformula of each parent."""
    sign = 1 if spectrum.adduct.charge > 0 else -1
    keep = (spectrum.mz >= 20) & (np.abs(spectrum.mz - spectrum.precursor) > 1.05)
    mz, intensity = spectrum.mz[keep], spectrum.intensity[keep]
    order = np.argsort(-intensity, kind="stable")[:peak_limit]
    offsets = [sign * PROTON]
    if spectrum.adduct_name == "[M+Na]+":
        offsets.append(SODIUM)
    if spectrum.adduct_name == "[M+K]+":
        offsets.append(POTASSIUM)

    scores = np.zeros(len(candidates))
    if not len(order):
        return scores, False
    weights = np.sqrt(intensity[order] / intensity[order].max())
    for mass, weight in zip(mz[order], weights / weights.sum()):
        tolerance = max(0.0015, mass * fragment_ppm * 1e-6)
        alternatives = np.vstack([
            enumerator.enumerate(mass - offset, tolerance, parent=False) for offset in offsets
        ])
        if not len(alternatives):
            continue
        # Chunk both axes so formula-rich fragments remain bounded in memory.
        for start in range(0, len(candidates), 128):
            chunk = candidates[start:start + 128]
            matches = np.zeros(len(chunk), dtype=bool)
            for part in range(0, len(alternatives), 256):
                options = alternatives[part:part + 256]
                matches |= (options[None, :, :] <= chunk[:, None, :]).all(axis=2).any(axis=1)
                if matches.all():
                    break
            scores[start:start + len(chunk)] += matches * weight
    return scores, True
