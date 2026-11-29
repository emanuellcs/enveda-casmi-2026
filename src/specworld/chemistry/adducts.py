"""Exact CODATA-2018 / AME2012 adduct mass table, alias resolution, and carrier channels."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

ELECTRON_MASS: float = 0.000548579909065

# AME2012 / IUPAC monoisotopic atomic masses matching the mass-spectrometry plugin.
ATOMIC_MASSES: dict[str, float] = {
    "H": 1.00782503223,
    "B": 11.00930536,
    "C": 12.0,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "F": 18.99840316273,
    "Na": 22.9897692820,
    "Si": 27.97692653465,
    "P": 30.97376199842,
    "S": 31.9720711744,
    "Cl": 34.968852682,
    "K": 38.9637064864,
    "Br": 78.9183376,
    "I": 126.9044719,
}

OTHER_ADDUCT_ID: int = 10
NUM_ADDUCT_EMBEDDINGS: int = 11

_WHITESPACE_RE = re.compile(r"\s+")
_TRAILING_UNIT_CHARGE_RE = re.compile(r"\]1([+-])$")
_BRACKET_CHARGE_FLIP_RE = re.compile(r"\]([+-])(\d+)$")


@dataclass(frozen=True)
class AdductSpec:
    """Physical specification for a mass spectrometry precursor adduct."""

    adduct_id: int
    canonical_name: str
    competition_name: str
    charge: int
    mult: int
    ion_mode: Literal["positive", "negative"]
    mass_delta: float
    required_neutral_min_atoms: dict[str, int]
    has_carrier_channel: bool
    q0_mass_delta: float
    q1_mass_delta: float | None
    q1_element_delta: dict[str, int]
    precursor_element_delta: dict[str, int]
    adduct_ion_slots: tuple[tuple[str, float], ...]


_PROTON_DELTA = ATOMIC_MASSES["H"] - ELECTRON_MASS
_DEPROTON_DELTA = -ATOMIC_MASSES["H"] + ELECTRON_MASS
_H2O_MASS = 2.0 * ATOMIC_MASSES["H"] + ATOMIC_MASSES["O"]
_NH4_DELTA = ATOMIC_MASSES["N"] + 4.0 * ATOMIC_MASSES["H"] - ELECTRON_MASS
_NA_DELTA = ATOMIC_MASSES["Na"] - ELECTRON_MASS
_K_DELTA = ATOMIC_MASSES["K"] - ELECTRON_MASS
_FA_H_DELTA = ATOMIC_MASSES["C"] + 2.0 * ATOMIC_MASSES["O"] + ATOMIC_MASSES["H"] + ELECTRON_MASS
_CL_DELTA = ATOMIC_MASSES["Cl"] + ELECTRON_MASS


TEST_ADDUCT_SPECS: tuple[AdductSpec, ...] = (
    AdductSpec(
        adduct_id=0,
        canonical_name="[M+H]+",
        competition_name="[M+H]+",
        charge=1,
        mult=1,
        ion_mode="positive",
        mass_delta=_PROTON_DELTA,
        required_neutral_min_atoms={},
        has_carrier_channel=False,
        q0_mass_delta=_PROTON_DELTA,
        q1_mass_delta=None,
        q1_element_delta={},
        precursor_element_delta={"H": 1},
        adduct_ion_slots=(),
    ),
    AdductSpec(
        adduct_id=1,
        canonical_name="[M+NH4]+",
        competition_name="[M+NH4]+",
        charge=1,
        mult=1,
        ion_mode="positive",
        mass_delta=_NH4_DELTA,
        required_neutral_min_atoms={},
        has_carrier_channel=True,
        q0_mass_delta=_PROTON_DELTA,
        q1_mass_delta=_NH4_DELTA,
        q1_element_delta={"N": 1, "H": 4},
        precursor_element_delta={"N": 1, "H": 4},
        adduct_ion_slots=(("NH4+", _NH4_DELTA),),
    ),
    AdductSpec(
        adduct_id=2,
        canonical_name="[M+H-H2O]+",
        competition_name="[M-H2O+H]+",
        charge=1,
        mult=1,
        ion_mode="positive",
        mass_delta=_PROTON_DELTA - _H2O_MASS,
        required_neutral_min_atoms={"H": 2, "O": 1},
        has_carrier_channel=True,
        q0_mass_delta=_PROTON_DELTA,
        q1_mass_delta=_PROTON_DELTA - _H2O_MASS,
        q1_element_delta={"H": -1, "O": -1},
        precursor_element_delta={"H": -1, "O": -1},
        adduct_ion_slots=(),
    ),
    AdductSpec(
        adduct_id=3,
        canonical_name="[M+H-2H2O]+",
        competition_name="[M-2H2O+H]+",
        charge=1,
        mult=1,
        ion_mode="positive",
        mass_delta=_PROTON_DELTA - 2.0 * _H2O_MASS,
        required_neutral_min_atoms={"H": 4, "O": 2},
        has_carrier_channel=True,
        q0_mass_delta=_PROTON_DELTA,
        q1_mass_delta=_PROTON_DELTA - 2.0 * _H2O_MASS,
        q1_element_delta={"H": -3, "O": -2},
        precursor_element_delta={"H": -3, "O": -2},
        adduct_ion_slots=(),
    ),
    AdductSpec(
        adduct_id=4,
        canonical_name="[M+Na]+",
        competition_name="[M+Na]+",
        charge=1,
        mult=1,
        ion_mode="positive",
        mass_delta=_NA_DELTA,
        required_neutral_min_atoms={},
        has_carrier_channel=True,
        q0_mass_delta=_PROTON_DELTA,
        q1_mass_delta=_NA_DELTA,
        q1_element_delta={"Na": 1},
        precursor_element_delta={"Na": 1},
        adduct_ion_slots=(("Na+", _NA_DELTA),),
    ),
    AdductSpec(
        adduct_id=5,
        canonical_name="[M+K]+",
        competition_name="[M+K]+",
        charge=1,
        mult=1,
        ion_mode="positive",
        mass_delta=_K_DELTA,
        required_neutral_min_atoms={},
        has_carrier_channel=True,
        q0_mass_delta=_PROTON_DELTA,
        q1_mass_delta=_K_DELTA,
        q1_element_delta={"K": 1},
        precursor_element_delta={"K": 1},
        adduct_ion_slots=(("K+", _K_DELTA),),
    ),
    AdductSpec(
        adduct_id=6,
        canonical_name="[M-H]-",
        competition_name="[M-H]-",
        charge=-1,
        mult=1,
        ion_mode="negative",
        mass_delta=_DEPROTON_DELTA,
        required_neutral_min_atoms={},
        has_carrier_channel=False,
        q0_mass_delta=_DEPROTON_DELTA,
        q1_mass_delta=None,
        q1_element_delta={},
        precursor_element_delta={"H": -1},
        adduct_ion_slots=(),
    ),
    AdductSpec(
        adduct_id=7,
        canonical_name="[M-H2O-H]-",
        competition_name="[M-H2O-H]-",
        charge=-1,
        mult=1,
        ion_mode="negative",
        mass_delta=_DEPROTON_DELTA - _H2O_MASS,
        required_neutral_min_atoms={"H": 2, "O": 1},
        has_carrier_channel=True,
        q0_mass_delta=_DEPROTON_DELTA,
        q1_mass_delta=_DEPROTON_DELTA - _H2O_MASS,
        q1_element_delta={"H": -3, "O": -1},
        precursor_element_delta={"H": -3, "O": -1},
        adduct_ion_slots=(),
    ),
    AdductSpec(
        adduct_id=8,
        canonical_name="[M+FA-H]-",
        competition_name="[M+CH2O2-H]-",
        charge=-1,
        mult=1,
        ion_mode="negative",
        mass_delta=_FA_H_DELTA,
        required_neutral_min_atoms={},
        has_carrier_channel=True,
        q0_mass_delta=_DEPROTON_DELTA,
        q1_mass_delta=_FA_H_DELTA,
        q1_element_delta={"C": 1, "H": 1, "O": 2},
        precursor_element_delta={"C": 1, "H": 1, "O": 2},
        adduct_ion_slots=(("HCOO-", _FA_H_DELTA),),
    ),
    AdductSpec(
        adduct_id=9,
        canonical_name="[M+Cl]-",
        competition_name="[M+Cl]-",
        charge=-1,
        mult=1,
        ion_mode="negative",
        mass_delta=_CL_DELTA,
        required_neutral_min_atoms={},
        has_carrier_channel=True,
        q0_mass_delta=_DEPROTON_DELTA,
        q1_mass_delta=_CL_DELTA,
        q1_element_delta={"Cl": 1},
        precursor_element_delta={"Cl": 1},
        adduct_ion_slots=(("Cl-", _CL_DELTA),),
    ),
)

_AUXILIARY_SPECS: tuple[AdductSpec, ...] = (
    AdductSpec(
        adduct_id=OTHER_ADDUCT_ID,
        canonical_name="[M+Hac-H]-",
        competition_name="[M+Hac-H]-",
        charge=-1,
        mult=1,
        ion_mode="negative",
        mass_delta=2.0 * ATOMIC_MASSES["C"]
        + 3.0 * ATOMIC_MASSES["H"]
        + 2.0 * ATOMIC_MASSES["O"]
        + ELECTRON_MASS,
        required_neutral_min_atoms={},
        has_carrier_channel=True,
        q0_mass_delta=_DEPROTON_DELTA,
        q1_mass_delta=2.0 * ATOMIC_MASSES["C"]
        + 3.0 * ATOMIC_MASSES["H"]
        + 2.0 * ATOMIC_MASSES["O"]
        + ELECTRON_MASS,
        q1_element_delta={"C": 2, "H": 3, "O": 2},
        precursor_element_delta={"C": 2, "H": 3, "O": 2},
        adduct_ion_slots=(),
    ),
    AdductSpec(
        adduct_id=OTHER_ADDUCT_ID,
        canonical_name="[M+ACN+H]+",
        competition_name="[M+ACN+H]+",
        charge=1,
        mult=1,
        ion_mode="positive",
        mass_delta=2.0 * ATOMIC_MASSES["C"]
        + 4.0 * ATOMIC_MASSES["H"]
        + ATOMIC_MASSES["N"]
        - ELECTRON_MASS,
        required_neutral_min_atoms={},
        has_carrier_channel=False,
        q0_mass_delta=_PROTON_DELTA,
        q1_mass_delta=None,
        q1_element_delta={},
        precursor_element_delta={"C": 2, "H": 4, "N": 1},
        adduct_ion_slots=(),
    ),
    AdductSpec(
        adduct_id=OTHER_ADDUCT_ID,
        canonical_name="[M+2H]2+",
        competition_name="[M+2H]2+",
        charge=2,
        mult=1,
        ion_mode="positive",
        mass_delta=2.0 * _PROTON_DELTA,
        required_neutral_min_atoms={},
        has_carrier_channel=False,
        q0_mass_delta=_PROTON_DELTA,
        q1_mass_delta=None,
        q1_element_delta={},
        precursor_element_delta={"H": 2},
        adduct_ion_slots=(),
    ),
    AdductSpec(
        adduct_id=OTHER_ADDUCT_ID,
        canonical_name="[2M+H]+",
        competition_name="[2M+H]+",
        charge=1,
        mult=2,
        ion_mode="positive",
        mass_delta=_PROTON_DELTA,
        required_neutral_min_atoms={},
        has_carrier_channel=False,
        q0_mass_delta=_PROTON_DELTA,
        q1_mass_delta=None,
        q1_element_delta={},
        precursor_element_delta={"H": 1},
        adduct_ion_slots=(),
    ),
    AdductSpec(
        adduct_id=OTHER_ADDUCT_ID,
        canonical_name="[2M+Na]+",
        competition_name="[2M+Na]+",
        charge=1,
        mult=2,
        ion_mode="positive",
        mass_delta=_NA_DELTA,
        required_neutral_min_atoms={},
        has_carrier_channel=True,
        q0_mass_delta=_PROTON_DELTA,
        q1_mass_delta=_NA_DELTA,
        q1_element_delta={"Na": 1},
        precursor_element_delta={"Na": 1},
        adduct_ion_slots=(("Na+", _NA_DELTA),),
    ),
    AdductSpec(
        adduct_id=OTHER_ADDUCT_ID,
        canonical_name="[2M-H]-",
        competition_name="[2M-H]-",
        charge=-1,
        mult=2,
        ion_mode="negative",
        mass_delta=_DEPROTON_DELTA,
        required_neutral_min_atoms={},
        has_carrier_channel=False,
        q0_mass_delta=_DEPROTON_DELTA,
        q1_mass_delta=None,
        q1_element_delta={},
        precursor_element_delta={"H": -1},
        adduct_ion_slots=(),
    ),
    AdductSpec(
        adduct_id=OTHER_ADDUCT_ID,
        canonical_name="[M+Br]-",
        competition_name="[M+Br]-",
        charge=-1,
        mult=1,
        ion_mode="negative",
        mass_delta=ATOMIC_MASSES["Br"] + ELECTRON_MASS,
        required_neutral_min_atoms={},
        has_carrier_channel=True,
        q0_mass_delta=_DEPROTON_DELTA,
        q1_mass_delta=ATOMIC_MASSES["Br"] + ELECTRON_MASS,
        q1_element_delta={"Br": 1},
        precursor_element_delta={"Br": 1},
        adduct_ion_slots=(("Br-", ATOMIC_MASSES["Br"] + ELECTRON_MASS),),
    ),
    AdductSpec(
        adduct_id=OTHER_ADDUCT_ID,
        canonical_name="[M]+",
        competition_name="[M]+",
        charge=1,
        mult=1,
        ion_mode="positive",
        mass_delta=-ELECTRON_MASS,
        required_neutral_min_atoms={},
        has_carrier_channel=False,
        q0_mass_delta=-ELECTRON_MASS,
        q1_mass_delta=None,
        q1_element_delta={},
        precursor_element_delta={},
        adduct_ion_slots=(),
    ),
    AdductSpec(
        adduct_id=OTHER_ADDUCT_ID,
        canonical_name="[M]-",
        competition_name="[M]-",
        charge=-1,
        mult=1,
        ion_mode="negative",
        mass_delta=ELECTRON_MASS,
        required_neutral_min_atoms={},
        has_carrier_channel=False,
        q0_mass_delta=ELECTRON_MASS,
        q1_mass_delta=None,
        q1_element_delta={},
        precursor_element_delta={},
        adduct_ion_slots=(),
    ),
)

_SPEC_BY_CANONICAL: dict[str, AdductSpec] = {
    spec.canonical_name: spec for spec in (*TEST_ADDUCT_SPECS, *_AUXILIARY_SPECS)
}

_ADDUCT_ALIASES: dict[str, str] = {
    "[M+H]+": "[M+H]+",
    "[M+NH4]+": "[M+NH4]+",
    "[M+H-H2O]+": "[M+H-H2O]+",
    "[M-H2O+H]+": "[M+H-H2O]+",
    "[M+H-2H2O]+": "[M+H-2H2O]+",
    "[M-2H2O+H]+": "[M+H-2H2O]+",
    "[M+H-H4O2]+": "[M+H-2H2O]+",
    "[M+Na]+": "[M+Na]+",
    "[M+K]+": "[M+K]+",
    "[M-H]-": "[M-H]-",
    "[M-H2O-H]-": "[M-H2O-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M+FA-H]-": "[M+FA-H]-",
    "[M+CH2O2-H]-": "[M+FA-H]-",
    "[M+HCOO]-": "[M+FA-H]-",
    "[M+HCO2]-": "[M+FA-H]-",
    "[M-H+FA]-": "[M+FA-H]-",
    "[M+HCOOH-H]-": "[M+FA-H]-",
    "[M+Cl]-": "[M+Cl]-",
    "[M+Hac-H]-": "[M+Hac-H]-",
    "[M+HAc-H]-": "[M+Hac-H]-",
    "[M+OAc]-": "[M+Hac-H]-",
    "[M+CH3COO]-": "[M+Hac-H]-",
    "[M+CH3CO2]-": "[M+Hac-H]-",
    "[M+C2H4O2-H]-": "[M+Hac-H]-",
    "[M+ACN+H]+": "[M+ACN+H]+",
    "[M+2H]2+": "[M+2H]2+",
    "[2M+H]+": "[2M+H]+",
    "[2M+Na]+": "[2M+Na]+",
    "[2M-H]-": "[2M-H]-",
    "[M+Br]-": "[M+Br]-",
    "[M]+": "[M]+",
    "[M]-": "[M]-",
}

_LOWER_ALIASES: dict[str, str] = {k.lower(): v for k, v in _ADDUCT_ALIASES.items()}

TEST_CANONICAL_ADDUCTS: tuple[str, ...] = tuple(spec.canonical_name for spec in TEST_ADDUCT_SPECS)


def _normalize_adduct_spelling(raw: str) -> str:
    # Normalize whitespace, Unicode minus, radical dots, and explicit unit charge.
    cleaned = _WHITESPACE_RE.sub("", raw.strip())
    cleaned = cleaned.replace("\u2212", "-").replace("\u2022", "").replace("*", "")
    cleaned = _BRACKET_CHARGE_FLIP_RE.sub(r"]\2\1", cleaned)
    cleaned = _TRAILING_UNIT_CHARGE_RE.sub(r"]\1", cleaned)
    return cleaned


def canonicalize_adduct_name(adduct: str) -> str:
    """Resolve competition or alias adduct notation to canonical Fiehn name."""
    if not isinstance(adduct, str) or not adduct.strip():
        return "<OTHER>"
    norm = _normalize_adduct_spelling(adduct)
    if norm in _ADDUCT_ALIASES:
        return _ADDUCT_ALIASES[norm]
    lower = norm.lower()
    if lower in _LOWER_ALIASES:
        return _LOWER_ALIASES[lower]
    return "<OTHER>"


def get_adduct_spec(adduct: str) -> AdductSpec | None:
    """Return AdductSpec for a known adduct or alias, or None if unmapped (<OTHER>)."""
    canon = canonicalize_adduct_name(adduct)
    return _SPEC_BY_CANONICAL.get(canon)


def get_adduct_id(adduct: str) -> int:
    """Return embedding index 0..9 for test adducts or 10 for <OTHER>."""
    spec = get_adduct_spec(adduct)
    if spec is None:
        return OTHER_ADDUCT_ID
    return spec.adduct_id


def is_test_adduct(adduct: str) -> bool:
    """Return True if adduct resolves to one of the 10 competition test adducts."""
    return get_adduct_id(adduct) < OTHER_ADDUCT_ID


def precursor_mz_to_neutral_mass(precursor_mz: float, adduct: str) -> float:
    """Convert observed precursor m/z to neutral monoisotopic analyte mass in Da."""
    if precursor_mz <= 0.0:
        raise ValueError(f"precursor_mz must be positive, got {precursor_mz}")
    spec = get_adduct_spec(adduct)
    if spec is None:
        raise ValueError(f"Unsupported adduct for mass conversion: {adduct!r}")
    neutral_mass = (abs(spec.charge) * float(precursor_mz) - spec.mass_delta) / spec.mult
    if neutral_mass <= 0.0:
        raise ValueError(
            f"Nonphysical neutral mass {neutral_mass:.6f} Da from m/z={precursor_mz} and {adduct!r}"
        )
    return float(neutral_mass)


def neutral_mass_to_precursor_mz(neutral_mass: float, adduct: str) -> float:
    """Convert neutral monoisotopic mass in Da to theoretical precursor m/z."""
    if neutral_mass <= 0.0:
        raise ValueError(f"neutral_mass must be positive, got {neutral_mass}")
    spec = get_adduct_spec(adduct)
    if spec is None:
        raise ValueError(f"Unsupported adduct for mass conversion: {adduct!r}")
    mz = (spec.mult * float(neutral_mass) + spec.mass_delta) / abs(spec.charge)
    if mz <= 0.0:
        raise ValueError(
            f"Nonphysical precursor m/z {mz:.6f} from mass={neutral_mass} and {adduct!r}"
        )
    return float(mz)


def ppm_error(observed: float, theoretical: float) -> float:
    """Compute signed relative mass error in parts per million."""
    if theoretical <= 0.0:
        raise ValueError(f"theoretical mass must be positive, got {theoretical}")
    return float((observed - theoretical) / theoretical * 1.0e6)


def compatible_cross_adducts(adduct: str) -> tuple[str, ...]:
    """Return same-polarity canonical adducts sharing unshifted de-adducted fragments."""
    spec = get_adduct_spec(adduct)
    if spec is None:
        return ()
    if spec.ion_mode == "positive":
        return ("[M+H]+", "[M+NH4]+", "[M+H-H2O]+", "[M+H-2H2O]+", "[M+Na]+", "[M+K]+")
    return ("[M-H]-", "[M-H2O-H]-", "[M+FA-H]-", "[M+Cl]-")
