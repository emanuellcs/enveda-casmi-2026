"""Tautomer-canonical 2D molecular graph featurizer for Cleavage-Aware Graph Transformer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem

from specworld.chemistry.adducts import ATOMIC_MASSES
from specworld.chemistry.canonicalize import CanonicalStructure, canonicalize_mol_2d

NODE_FEAT_DIM: int = 64
EDGE_FEAT_DIM: int = 16
SPD_MAX: int = 13
V_MAX_TRAIN: int = 96
V_MAX_INFER: int = 128

_ATOM_ELEM_INDEX: dict[str, int] = {
    "C": 0,
    "N": 1,
    "O": 2,
    "F": 3,
    "P": 4,
    "S": 5,
    "Cl": 6,
    "Br": 7,
    "I": 8,
    "B": 9,
    "Si": 10,
    "Na": 11,
}
_FORMAL_CHARGE_INDEX: dict[int, int] = {-2: 0, -1: 1, 0: 2, 1: 3, 2: 4, 3: 5}
_HYB_INDEX: dict[Chem.HybridizationType, int] = {
    Chem.HybridizationType.S: 0,
    Chem.HybridizationType.SP: 1,
    Chem.HybridizationType.SP2: 2,
    Chem.HybridizationType.SP3: 3,
    Chem.HybridizationType.SP3D: 4,
    Chem.HybridizationType.SP3D2: 5,
}
_BOND_TYPE_INDEX: dict[Chem.BondType, int] = {
    Chem.BondType.SINGLE: 0,
    Chem.BondType.DOUBLE: 1,
    Chem.BondType.TRIPLE: 2,
    Chem.BondType.AROMATIC: 3,
}
_HALOGENS = frozenset({"F", "Cl", "Br", "I"})
_PT = Chem.GetPeriodicTable()

# Precompiled SMARTS patterns for chemically labile bond and functional-group indicators.
_SMARTS_CARBONYL = Chem.MolFromSmarts("[CX3]=[OX1]")
_SMARTS_ESTER_ETHER_O = Chem.MolFromSmarts("[OX2]([#6])[#6]")
_SMARTS_AMIDE_N = Chem.MolFromSmarts("[NX3][CX3]=[OX1]")
_SMARTS_ANOMERIC_C = Chem.MolFromSmarts("[CX4]([OX2])[OX2]")
_SMARTS_GLYC_C_O = Chem.MolFromSmarts("[CX4;R]([OX2;R])!@-[OX2]")
_SMARTS_GLYC_O_R = Chem.MolFromSmarts("[OX2]([CX4;R][OX2;R])!@-[#6]")
_SMARTS_ESTER_ACYL = Chem.MolFromSmarts("[CX3](=[OX1])-[OX2]")
_SMARTS_ESTER_ALKYL = Chem.MolFromSmarts("[OX2]([CX3]=[OX1])-[#6]")
_SMARTS_AMIDE_BOND = Chem.MolFromSmarts("[CX3](=[OX1])-[NX3]")
_SMARTS_ETHER_BOND = Chem.MolFromSmarts("[OX2;X2;!$([OX2][CX3]=[OX1])]-[#6]")


@dataclass(frozen=True)
class MolecularGraphFeatures:
    """2D heavy-atom graph features, shortest-path distances, and bond arrays."""

    num_atoms: int
    num_bonds: int
    node_feats: np.ndarray
    edge_feats: np.ndarray
    spd_mat: np.ndarray
    bond_index: np.ndarray
    bond_feats: np.ndarray
    atomic_nums: np.ndarray
    implicit_h_counts: np.ndarray
    canonical_smiles: str
    ik14: str


def canonicalize_mol_ordered(smiles: str) -> tuple[CanonicalStructure, Chem.Mol]:
    """Canonicalize SMILES to RDKit 2026.03.3 2D tautomer with deterministic atom ordering."""
    canon = canonicalize_mol_2d(smiles)
    if canon is None:
        raise ValueError(f"Failed to canonicalize SMILES: {smiles!r}")
    # Re-parse canonical SMILES so atom and bond indices depend zero on input SMILES order.
    ordered_mol = Chem.MolFromSmiles(canon.canonical_smiles)
    if ordered_mol is None:
        raise ValueError(f"Failed to re-parse canonical SMILES: {canon.canonical_smiles!r}")
    return canon, ordered_mol


def _bond_pair_set(mol: Chem.Mol, pattern: Chem.Mol | None) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    if pattern is None:
        return pairs
    for match in mol.GetSubstructMatches(pattern):
        if len(match) >= 2:
            a, b = int(match[0]), int(match[1])
            pairs.add((min(a, b), max(a, b)))
    return pairs


def _atom_match_set(mol: Chem.Mol, pattern: Chem.Mol | None, pos: int) -> set[int]:
    if pattern is None:
        return set()
    return {int(match[pos]) for match in mol.GetSubstructMatches(pattern) if len(match) > pos}


def _resolve_graph_mol(
    mol_or_smiles: Chem.Mol | str,
    canonicalize: bool,
) -> tuple[Chem.Mol, str, str]:
    if isinstance(mol_or_smiles, str):
        if canonicalize:
            canon, ordered = canonicalize_mol_ordered(mol_or_smiles)
            return ordered, canon.canonical_smiles, canon.ik14
        mol = Chem.MolFromSmiles(mol_or_smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {mol_or_smiles!r}")
        canon_smi = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
        canon_struct = canonicalize_mol_2d(canon_smi)
        ik14 = canon_struct.ik14 if canon_struct is not None else ""
        return mol, canon_smi, ik14

    if isinstance(mol_or_smiles, Chem.Mol):
        raw_smi = Chem.MolToSmiles(mol_or_smiles, isomericSmiles=False, canonical=True)
        if canonicalize:
            canon, ordered = canonicalize_mol_ordered(raw_smi)
            return ordered, canon.canonical_smiles, canon.ik14
        canon_struct = canonicalize_mol_2d(raw_smi)
        canon_smi = canon_struct.canonical_smiles if canon_struct is not None else raw_smi
        ik14 = canon_struct.ik14 if canon_struct is not None else ""
        return mol_or_smiles, canon_smi, ik14

    raise TypeError(f"Expected Chem.Mol or str, got {type(mol_or_smiles).__name__}")


def featurize_molecular_graph(
    mol_or_smiles: Chem.Mol | str,
    canonicalize: bool = True,
) -> MolecularGraphFeatures:
    """Compute [V, 64] atom, [V, V, 16] edge, [V, V] SPD, and [E, 16] bond tensors."""
    mol, canon_smi, ik14 = _resolve_graph_mol(mol_or_smiles, canonicalize=canonicalize)
    num_atoms = mol.GetNumAtoms()
    if num_atoms == 0:
        raise ValueError("Cannot featurize an empty molecule")
    num_bonds = mol.GetNumBonds()

    ring_info = mol.GetRingInfo()
    atom_ring_sizes: list[set[int]] = [set() for _ in range(num_atoms)]
    for ring in ring_info.AtomRings():
        r_size = len(ring)
        for a_idx in ring:
            atom_ring_sizes[int(a_idx)].add(r_size)

    carbonyl_c = _atom_match_set(mol, _SMARTS_CARBONYL, 0)
    carbonyl_o = _atom_match_set(mol, _SMARTS_CARBONYL, 1)
    ester_ether_o = _atom_match_set(mol, _SMARTS_ESTER_ETHER_O, 0)
    amide_n = _atom_match_set(mol, _SMARTS_AMIDE_N, 0)
    anomeric_c = _atom_match_set(mol, _SMARTS_ANOMERIC_C, 0)

    glyc_pairs = _bond_pair_set(mol, _SMARTS_GLYC_C_O) | _bond_pair_set(mol, _SMARTS_GLYC_O_R)
    ester_pairs = _bond_pair_set(mol, _SMARTS_ESTER_ACYL) | _bond_pair_set(
        mol, _SMARTS_ESTER_ALKYL
    )
    amide_ether_pairs = _bond_pair_set(mol, _SMARTS_AMIDE_BOND) | _bond_pair_set(
        mol, _SMARTS_ETHER_BOND
    )

    node_feats = np.zeros((num_atoms, NODE_FEAT_DIM), dtype=np.float32)
    atomic_nums = np.zeros((num_atoms,), dtype=np.int64)
    implicit_h_counts = np.zeros((num_atoms,), dtype=np.int64)
    denom_centrality = float(max(num_atoms - 1, 1))

    for idx, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        z_num = atom.GetAtomicNum()
        atomic_nums[idx] = z_num
        total_h = int(atom.GetTotalNumHs())
        implicit_h_counts[idx] = total_h

        # 0..12: element one-hot
        node_feats[idx, _ATOM_ELEM_INDEX.get(sym, 12)] = 1.0
        # 13..19: formal charge one-hot
        fc_offset = _FORMAL_CHARGE_INDEX.get(atom.GetFormalCharge(), 6)
        node_feats[idx, 13 + fc_offset] = 1.0
        # 20..26: degree one-hot (0..5, >=6)
        deg = atom.GetDegree()
        node_feats[idx, 20 + min(deg, 6)] = 1.0
        # 27..32: total H count one-hot (0..4, >=5)
        node_feats[idx, 27 + min(total_h, 5)] = 1.0
        # 33..39: hybridization one-hot
        hyb_offset = _HYB_INDEX.get(atom.GetHybridization(), 6)
        node_feats[idx, 33 + hyb_offset] = 1.0

        # 40..48: aromaticity, ring membership, ring sizes 3..8, >=9
        if atom.GetIsAromatic():
            node_feats[idx, 40] = 1.0
        if atom.IsInRing():
            node_feats[idx, 41] = 1.0
        r_sizes = atom_ring_sizes[idx]
        for r_idx, target_r in enumerate((3, 4, 5, 6, 7, 8)):
            if target_r in r_sizes:
                node_feats[idx, 42 + r_idx] = 1.0
        if any(r >= 9 for r in r_sizes):
            node_feats[idx, 48] = 1.0

        # 49..63: scalar physics, centrality, and local functional indicators
        exact_m = ATOMIC_MASSES.get(sym)
        if exact_m is None:
            exact_m = float(_PT.GetMostCommonIsotopeMass(z_num)) if z_num > 0 else atom.GetMass()
        node_feats[idx, 49] = float(exact_m / 127.0)
        node_feats[idx, 50] = float(atom.GetTotalValence() / 8.0)
        node_feats[idx, 51] = float(atom.GetNumRadicalElectrons() / 4.0)
        node_feats[idx, 52] = float(deg / denom_centrality)
        node_feats[idx, 53] = 1.0 if (sym in ("N", "O", "S") and total_h > 0) else 0.0
        node_feats[idx, 54] = 1.0 if (sym in ("N", "O") and atom.GetFormalCharge() <= 0) else 0.0
        node_feats[idx, 55] = 1.0 if sym not in ("C", "H") else 0.0
        node_feats[idx, 56] = 1.0 if sym in _HALOGENS else 0.0
        node_feats[idx, 57] = 1.0 if idx in carbonyl_c else 0.0
        node_feats[idx, 58] = 1.0 if idx in carbonyl_o else 0.0
        node_feats[idx, 59] = 1.0 if idx in ester_ether_o else 0.0
        node_feats[idx, 60] = 1.0 if idx in amide_n else 0.0
        node_feats[idx, 61] = 1.0 if idx in anomeric_c else 0.0

        bonds = atom.GetBonds()
        has_bridge_bond = any(not b.IsInRing() for b in bonds)
        node_feats[idx, 62] = 1.0 if has_bridge_bond else 0.0
        if deg > 0:
            ring_bond_cnt = sum(1 for b in bonds if b.IsInRing())
            node_feats[idx, 63] = float(ring_bond_cnt / float(deg))

    edge_feats = np.zeros((num_atoms, num_atoms, EDGE_FEAT_DIM), dtype=np.float32)
    bond_index = np.zeros((num_bonds, 2), dtype=np.int64)
    bond_feats = np.zeros((num_bonds, EDGE_FEAT_DIM), dtype=np.float32)

    for b_idx, bond in enumerate(mol.GetBonds()):
        u = int(bond.GetBeginAtomIdx())
        v = int(bond.GetEndAtomIdx())
        bond_index[b_idx, 0] = u
        bond_index[b_idx, 1] = v
        pair = (min(u, v), max(u, v))

        bf = np.zeros((EDGE_FEAT_DIM,), dtype=np.float32)
        bf[_BOND_TYPE_INDEX.get(bond.GetBondType(), 4)] = 1.0
        in_ring = bond.IsInRing()
        bf[5] = 1.0 if bond.GetIsConjugated() else 0.0
        bf[6] = 1.0 if in_ring else 0.0
        bf[7] = 0.0 if in_ring else 1.0

        sym_u = mol.GetAtomWithIdx(u).GetSymbol()
        sym_v = mol.GetAtomWithIdx(v).GetSymbol()
        pair_syms = {sym_u, sym_v}
        if pair_syms == {"C", "O"}:
            bf[8] = 1.0
        elif pair_syms == {"C", "N"}:
            bf[9] = 1.0
        elif pair_syms == {"C", "S"}:
            bf[10] = 1.0
        elif pair_syms == {"C", "P"}:
            bf[11] = 1.0
        elif pair_syms in ({"O", "P"}, {"O", "S"}):
            bf[12] = 1.0

        if pair in glyc_pairs:
            bf[13] = 1.0
        if pair in ester_pairs:
            bf[14] = 1.0
        if pair in amide_ether_pairs:
            bf[15] = 1.0

        bond_feats[b_idx] = bf
        edge_feats[u, v] = bf
        edge_feats[v, u] = bf

    raw_dist = Chem.GetDistanceMatrix(mol)
    clipped = np.clip(raw_dist, 0.0, float(SPD_MAX))
    spd_mat = np.rint(clipped).astype(np.int64)
    np.fill_diagonal(spd_mat, 0)

    return MolecularGraphFeatures(
        num_atoms=num_atoms,
        num_bonds=num_bonds,
        node_feats=node_feats,
        edge_feats=edge_feats,
        spd_mat=spd_mat,
        bond_index=bond_index,
        bond_feats=bond_feats,
        atomic_nums=atomic_nums,
        implicit_h_counts=implicit_h_counts,
        canonical_smiles=canon_smi,
        ik14=ik14,
    )
