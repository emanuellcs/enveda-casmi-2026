"""RDKit 2026.03.3 canonicalization, tautomer normalization, and IK14 deduplication."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()
_FRAGMENT_CHOOSER = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_NORMALIZER = rdMolStandardize.Normalizer()
_UNCHARGER = rdMolStandardize.Uncharger()


@dataclass(frozen=True)
class CanonicalStructure:
    """Stereo-stripped, tautomer-canonicalized 2D molecular structure."""

    mol: Chem.Mol
    canonical_smiles: str
    ik14: str
    heavy_atom_key: tuple[tuple[str, int], ...]
    molecular_formula: str
    exact_neutral_mass: float


def _heavy_atom_counts_from_mol(mol: Chem.Mol) -> tuple[tuple[str, int], ...]:
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    return tuple(sorted(counts.items()))


def heavy_atom_composition(smiles: str) -> tuple[tuple[str, int], ...] | None:
    """Return sorted heavy-atom counts (excluding H, ignoring formal charge)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return _heavy_atom_counts_from_mol(mol)
    except (ValueError, RuntimeError, TypeError):
        return None


def canonicalize_smiles_to_ik14(smiles: str) -> str | None:
    """Canonicalize SMILES to stereo-stripped tautomer InChIKey14 matching the metric."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        # Strip stereochemistry before tautomer enumeration so stereocenters
        # cannot pin double-bond placement during canonical tautomer selection.
        Chem.RemoveStereochemistry(mol)
        canonical_mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
        inchikey = Chem.MolToInchiKey(canonical_mol)
        if not inchikey:
            return None
        return str(inchikey[:14])
    except (ValueError, RuntimeError, TypeError):
        return None


def canonicalize_mol_2d(smiles: str) -> CanonicalStructure | None:
    """Parse SMILES and return its stereo-stripped tautomer-canonical 2D representation."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        canonical_mol = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
        inchikey = Chem.MolToInchiKey(canonical_mol)
        if not inchikey:
            return None
        canon_smiles = Chem.MolToSmiles(canonical_mol, isomericSmiles=False, canonical=True)
        formula = str(rdMolDescriptors.CalcMolFormula(canonical_mol))
        exact_mass = float(Descriptors.ExactMolWt(canonical_mol))
        return CanonicalStructure(
            mol=canonical_mol,
            canonical_smiles=canon_smiles,
            ik14=str(inchikey[:14]),
            heavy_atom_key=_heavy_atom_counts_from_mol(canonical_mol),
            molecular_formula=formula,
            exact_neutral_mass=exact_mass,
        )
    except (ValueError, RuntimeError, TypeError):
        return None


def standardize_external_smiles(smiles: str) -> CanonicalStructure | None:
    """Strip salts, normalize, uncharge, and canonicalize an external DB structure."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        clean_mol = rdMolStandardize.Cleanup(mol)
        parent_mol = _FRAGMENT_CHOOSER.choose(clean_mol)
        norm_mol = _NORMALIZER.normalize(parent_mol)
        uncharged_mol = _UNCHARGER.uncharge(norm_mol)
        std_smiles = Chem.MolToSmiles(uncharged_mol, isomericSmiles=False, canonical=True)
        return canonicalize_mol_2d(std_smiles)
    except (ValueError, RuntimeError, TypeError):
        return None


def deduplicate_candidates_by_ik14(
    candidates: Sequence[tuple[str, float]],
    max_items: int = 25,
) -> list[tuple[str, str, float]]:
    """Sort candidates descending by score and deduplicate on canonical InChIKey14."""
    if max_items < 1:
        raise ValueError(f"max_items must be >= 1, got {max_items}")
    ordered = sorted(candidates, key=lambda item: -float(item[1]))
    seen_ik14: set[str] = set()
    kept: list[tuple[str, str, float]] = []
    for raw_smiles, score in ordered:
        ik14 = canonicalize_smiles_to_ik14(raw_smiles)
        if ik14 is None or ik14 in seen_ik14:
            continue
        seen_ik14.add(ik14)
        kept.append((raw_smiles.strip(), ik14, float(score)))
        if len(kept) >= max_items:
            break
    return kept
