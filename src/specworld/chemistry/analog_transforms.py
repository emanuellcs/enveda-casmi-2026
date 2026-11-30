"""Formula-delta-directed enzymatic SMARTS, single-cut MMPs, and regioisomer editing."""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rdkit import Chem
from rdkit.Chem import rdChemReactions, rdMolDescriptors

from specworld.chemistry.canonicalize import CanonicalStructure, canonicalize_mol_2d

FormulaDelta = tuple[tuple[str, int], ...]

_ALLOWED_ELEMENTS: frozenset[str] = frozenset(
    {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "B", "Si"}
)


def mol_formula_counts(mol: Chem.Mol) -> dict[str, int]:
    """Count exact elemental stoichiometry directly from atoms and attached hydrogens."""
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        anum = atom.GetAtomicNum()
        if anum == 1:
            counts["H"] = counts.get("H", 0) + 1
            continue
        sym = atom.GetSymbol()
        counts[sym] = counts.get(sym, 0) + 1
        h_imp = int(atom.GetTotalNumHs(includeNeighbors=False))
        if h_imp > 0:
            counts["H"] = counts.get("H", 0) + h_imp
    return {k: v for k, v in counts.items() if v > 0}


def compute_formula_delta(
    src: Mapping[str, int] | Chem.Mol,
    tgt: Mapping[str, int] | Chem.Mol,
) -> FormulaDelta:
    """Compute signed sparse element delta (tgt - src) sorted alphabetically by symbol."""
    c_src = mol_formula_counts(src) if isinstance(src, Chem.Mol) else dict(src)
    c_tgt = mol_formula_counts(tgt) if isinstance(tgt, Chem.Mol) else dict(tgt)
    all_elems = sorted(set(c_src.keys()) | set(c_tgt.keys()))
    diffs: list[tuple[str, int]] = []
    for elem in all_elems:
        dv = int(c_tgt.get(elem, 0)) - int(c_src.get(elem, 0))
        if dv != 0:
            diffs.append((elem, dv))
    return tuple(diffs)


def invert_formula_delta(delta: FormulaDelta) -> FormulaDelta:
    """Negate a sparse FormulaDelta for inverse transforms."""
    return tuple((elem, -cnt) for elem, cnt in delta)


def add_formula_deltas(d1: FormulaDelta, d2: FormulaDelta) -> FormulaDelta:
    """Compose two FormulaDeltas algebraically."""
    acc: dict[str, int] = dict(d1)
    for elem, cnt in d2:
        acc[elem] = acc.get(elem, 0) + cnt
    return tuple((elem, cnt) for elem, cnt in sorted(acc.items()) if cnt != 0)


def subtract_formula_deltas(total: FormulaDelta, part: FormulaDelta) -> FormulaDelta:
    """Compute remaining delta (total - part) for 2-step meet-in-the-middle lookup."""
    return add_formula_deltas(total, invert_formula_delta(part))


def formula_delta_to_str(delta: FormulaDelta) -> str:
    """Format canonical human-readable signed formula delta string."""
    if not delta:
        return "0"
    parts: list[str] = []
    for elem, cnt in delta:
        sign = "+" if cnt > 0 else "-"
        mag = abs(cnt)
        parts.append(f"{sign}{elem}" if mag == 1 else f"{sign}{elem}{mag}")
    return " ".join(parts)


def compute_sa_score(mol: Chem.Mol) -> float:
    """Compute deterministic [1.0, 10.0] synthetic accessibility penalty score."""
    n_heavy = float(max(mol.GetNumHeavyAtoms(), 1))
    n_rings = float(rdMolDescriptors.CalcNumRings(mol))
    n_rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
    n_spiro = float(rdMolDescriptors.CalcNumSpiroAtoms(mol))
    n_bridge = float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol))
    rings = mol.GetRingInfo().AtomRings()
    macro_pen = 0.6 * sum(1.0 for r in rings if len(r) > 8)
    size_term = 0.04 * (n_heavy / max(n_rings + 1.0, 1.0))
    raw = (
        1.0
        + n_rings * 0.4
        + n_rot * 0.1
        + 0.05 * n_rings
        + size_term
        + 0.5 * n_spiro
        + 0.5 * n_bridge
        + macro_pen
    )
    return float(min(max(raw, 1.0), 10.0))


def compute_np_likeness_and_bio_prior(mol: Chem.Mol) -> tuple[float, float]:
    """Compute NP-likeness proxy and log_bio_prior aligned with Engine B BioCoreIndex."""
    n_heavy = float(max(mol.GetNumHeavyAtoms(), 1))
    n_rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    counts = mol_formula_counts(mol)
    o_ratio = float(counts.get("O", 0)) / n_heavy
    n_ratio = float(counts.get("N", 0)) / n_heavy
    _ = n_rot
    np_like = float(min(max(0.5 + 0.8 * o_ratio + 0.4 * fsp3 - 0.5 * n_ratio, 0.0), 1.0))
    return np_like, float(np_like - 0.5)


def has_anti_bredt_strain(mol: Chem.Mol) -> bool:
    """Detect Bredt-violating bridgehead alkenes (S <= 6) and small-ring alkynes/allenes."""
    ring_info = mol.GetRingInfo()
    atom_rings = [set(r) for r in ring_info.AtomRings()]
    if not atom_rings:
        return False

    # Check triple bonds or cumulated double bonds inside small/medium rings (size <= 7).
    for r_set in atom_rings:
        if len(r_set) > 7:
            continue
        for a_idx in r_set:
            atom = mol.GetAtomWithIdx(a_idx)
            dbl_in_ring = 0
            for bond in atom.GetBonds():
                other = bond.GetOtherAtomIdx(a_idx)
                if other not in r_set or bond.GetIsAromatic():
                    continue
                bt = bond.GetBondType()
                if bt == Chem.BondType.TRIPLE:
                    return True
                if bt == Chem.BondType.DOUBLE:
                    dbl_in_ring += 1
            if dbl_in_ring >= 2:
                return True

    # Detect bridged bicyclic systems with bridge sum S = |R1 U R2| - 2 <= 6 (total <= 8 atoms).
    n_rings = len(atom_rings)
    for i in range(n_rings):
        r1 = atom_rings[i]
        for j in range(i + 1, n_rings):
            r2 = atom_rings[j]
            shared = r1 & r2
            if len(shared) < 3:
                continue
            union = r1 | r2
            if len(union) > 8:
                continue
            only_r1 = r1 - r2
            only_r2 = r2 - r1
            bridgeheads: set[int] = set()
            for a_idx in shared:
                nbrs = {nbr.GetIdx() for nbr in mol.GetAtomWithIdx(a_idx).GetNeighbors()}
                in_union = nbrs & union
                if len(in_union) >= 3 and (nbrs & only_r1) and (nbrs & only_r2):
                    bridgeheads.add(a_idx)
            if not bridgeheads:
                continue
            for bond in mol.GetBonds():
                if bond.GetBondType() != Chem.BondType.DOUBLE or bond.GetIsAromatic():
                    continue
                u = bond.GetBeginAtomIdx()
                v = bond.GetEndAtomIdx()
                if u in union and v in union and (u in bridgeheads or v in bridgeheads):
                    return True
    return False


def _has_allowed_elements(mol: Chem.Mol) -> bool:
    return all(atom.GetSymbol() in _ALLOWED_ELEMENTS for atom in mol.GetAtoms())


def sanitize_product_mol(
    mol: Chem.Mol,
    require_neutral: bool = True,
    reject_anti_bredt: bool = True,
    max_sa_score: float | None = None,
) -> CanonicalStructure | None:
    """Sanitize generated/edited RDKit Mol, filter strain/charge, and canonicalize 2D."""
    try:
        work = Chem.Mol(mol)
        if len(Chem.GetMolFrags(work)) != 1:
            return None
        work.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(work)
        Chem.SanitizeMol(work)
        Chem.RemoveStereochemistry(work)
        work = Chem.RemoveHs(work)
    except Exception:
        return None

    if work.GetNumHeavyAtoms() < 1 or not _has_allowed_elements(work):
        return None
    if any(atom.GetNumRadicalElectrons() != 0 for atom in work.GetAtoms()):
        return None
    if require_neutral and Chem.GetFormalCharge(work) != 0:
        return None
    if reject_anti_bredt and has_anti_bredt_strain(work):
        return None
    if max_sa_score is not None and compute_sa_score(work) > float(max_sa_score):
        return None

    try:
        raw_smi = Chem.MolToSmiles(work, isomericSmiles=False, canonical=True)
    except Exception:
        return None
    return canonicalize_mol_2d(raw_smi)


@dataclass(frozen=True)
class TransformRule:
    """Bidirectional enzymatic Reaction SMARTS indexed by exact FormulaDelta."""

    name: str
    smarts: str
    delta: FormulaDelta
    category: str = "enzymatic"

    def compile(self) -> rdChemReactions.ChemicalReaction:
        rxn = rdChemReactions.ReactionFromSmarts(self.smarts)
        if rxn.GetNumReactantTemplates() != 1 or rxn.GetNumProductTemplates() != 1:
            raise ValueError(f"Rule {self.name} must be single-reactant single-product SMARTS")
        return rxn


def _d(**kwargs: int) -> FormulaDelta:
    return tuple((k, v) for k, v in sorted(kwargs.items()) if v != 0)


ENZYMATIC_TRANSFORMS: tuple[TransformRule, ...] = (
    # +O / -O oxidations and reductions
    TransformRule("arom_hydroxylation", "[cH1:1]>>[c:1][OH]", _d(O=1)),
    TransformRule("aliph_ch2_hydroxylation", "[CH2;X4:1]>>[CH1:1][OH]", _d(O=1)),
    TransformRule("aliph_ch_hydroxylation", "[CH1;X4:1]>>[C:1][OH]", _d(O=1)),
    TransformRule("methyl_hydroxylation", "[CH3;X4:1]>>[CH2:1][OH]", _d(O=1)),
    TransformRule("aldehyde_to_acid", "[CH1;X3:1](=[O:2])>>[C:1](=[O:2])[OH]", _d(O=1)),
    TransformRule("phenol_dehydroxylation", "[c:1]-[OX2H1]>>[c:1]", _d(O=-1)),
    TransformRule("aliph_dehydroxylation", "[CX4:1]-[OX2H1]>>[C:1]", _d(O=-1)),
    TransformRule("acid_to_aldehyde", "[CX3:1](=[OX1:2])-[OX2H1]>>[C:1](=[O:2])", _d(O=-1)),
    # +CH2 / -CH2 methylations and demethylations
    TransformRule("o_methylation", "[OX2H1:1]>>[O:1][CH3]", _d(C=1, H=2)),
    TransformRule("nh2_methylation", "[NX3H2:1]>>[N:1][CH3]", _d(C=1, H=2)),
    TransformRule("nh_methylation", "[NX3H1;!$([n]):1]>>[N:1][CH3]", _d(C=1, H=2)),
    TransformRule("indole_n_methylation", "[nH1:1]>>[n:1][CH3]", _d(C=1, H=2)),
    TransformRule("arom_c_methylation", "[cH1:1]>>[c:1][CH3]", _d(C=1, H=2)),
    TransformRule("o_demethylation", "[OX2:1]-[CH3]>>[O:1]", _d(C=-1, H=-2)),
    TransformRule("n_demethylation", "[NX3:1]-[CH3]>>[N:1]", _d(C=-1, H=-2)),
    TransformRule("indole_n_demethylation", "[n:1]-[CH3]>>[n:1]", _d(C=-1, H=-2)),
    TransformRule("arom_c_demethylation", "[c:1]-[CH3]>>[c:1]", _d(C=-1, H=-2)),
    # -2H / +2H alcohol-carbonyl and desaturation-hydrogenation
    TransformRule(
        "sec_alcohol_to_ketone",
        "[CH1;X4:1]([#6:2])([#6:3])[OX2H1:4]>>[C:1]([#6:2])([#6:3])=[O:4]",
        _d(H=-2),
    ),
    TransformRule(
        "ketone_to_sec_alcohol",
        "[C;X3:1]([#6:2])([#6:3])=[OX1:4]>>[C:1]([#6:2])([#6:3])[O:4]",
        _d(H=2),
    ),
    TransformRule(
        "prim_alcohol_to_aldehyde",
        "[CH2;X4:1]([#6:2])[OX2H1:3]>>[C:1]([#6:2])=[O:3]",
        _d(H=-2),
    ),
    TransformRule(
        "aldehyde_to_prim_alcohol",
        "[CH1;X3:1]([#6:2])=[OX1:3]>>[C:1]([#6:2])[O:3]",
        _d(H=2),
    ),
    TransformRule(
        "alkane_desaturation",
        "[CX4;H1,H2,H3:1]-[CX4;H1,H2,H3:2]>>[C:1]=[C:2]",
        _d(H=-2),
    ),
    TransformRule(
        "alkene_hydrogenation",
        "[CX3:1]=[CX3:2]>>[C:1]-[C:2]",
        _d(H=2),
    ),
    # +O-2H / -O+2H methylene-ketone & methyl-aldehyde
    TransformRule("ch2_to_ketone", "[CH2;X4:1]>>[C:1](=O)", _d(O=1, H=-2)),
    TransformRule(
        "ketone_to_ch2",
        "[C;X3:1]([#6:2])([#6:3])=[OX1]>>[C:1]([#6:2])([#6:3])",
        _d(O=-1, H=2),
    ),
    TransformRule("methyl_to_aldehyde", "[CH3;X4:1]>>[C:1](=O)", _d(O=1, H=-2)),
    TransformRule("aldehyde_to_methyl", "[CH1;X3:1]=[OX1]>>[C:1]", _d(O=-1, H=2)),
    # -H2O / +H2O dehydration & hydration
    TransformRule(
        "alcohol_dehydration",
        "[CX4:1]([OX2H1])-[CX4;H1,H2,H3:2]>>[C:1]=[C:2]",
        _d(H=-2, O=-1),
    ),
    TransformRule(
        "alkene_hydration",
        "[CX3:1]=[CX3:2]>>[C:1]([OH])-[C:2]",
        _d(H=2, O=1),
    ),
    # +CO2 / -CO2 carboxylation & decarboxylation
    TransformRule("arom_carboxylation", "[cH1:1]>>[c:1]C(=O)O", _d(C=1, O=2)),
    TransformRule(
        "decarboxylation",
        "[c,CX4:1]-C(=O)[OX2H1]>>[*:1]",
        _d(C=-1, O=-2),
    ),
    # +C2H2O / -C2H2O acetylation & deacetylation
    TransformRule("o_acetylation", "[OX2H1:1]>>[O:1]C(=O)C", _d(C=2, H=2, O=1)),
    TransformRule("n_acetylation", "[NX3;H1,H2;!$([n]):1]>>[N:1]C(=O)C", _d(C=2, H=2, O=1)),
    TransformRule("o_deacetylation", "[OX2:1]-C(=O)[CH3]>>[O:1]", _d(C=-2, H=-2, O=-1)),
    TransformRule("n_deacetylation", "[NX3:1]-C(=O)[CH3]>>[N:1]", _d(C=-2, H=-2, O=-1)),
    # +C5H8 / -C5H8 prenylation & deprenylation
    TransformRule("arom_prenylation", "[cH1:1]>>[c:1]CC=C(C)C", _d(C=5, H=8)),
    TransformRule(
        "arom_deprenylation",
        "[c:1]-[CH2]-[CH1]=[C]([CH3])[CH3]>>[c:1]",
        _d(C=-5, H=-8),
    ),
    # +CH2O / -CH2O methoxylation & demethoxylation
    TransformRule("arom_methoxylation", "[cH1:1]>>[c:1]OC", _d(C=1, H=2, O=1)),
    TransformRule("arom_demethoxylation", "[c:1]-[OX2]-[CH3]>>[c:1]", _d(C=-1, H=-2, O=-1)),
    # +C6H10O5 / -C6H10O5 O-glucosylation & O-deglucosylation
    TransformRule(
        "o_glucosylation",
        "[OX2H1:1]>>[O:1]C1OC(CO)C(O)C(O)C1O",
        _d(C=6, H=10, O=5),
    ),
    TransformRule(
        "o_deglucosylation",
        "[OX2:1]-C1OC(CO)C(O)C(O)C1O>>[O:1]",
        _d(C=-6, H=-10, O=-5),
    ),
    # +SO3 / -SO3 sulfation & desulfation
    TransformRule("o_sulfation", "[OX2H1:1]>>[O:1]S(=O)(=O)O", _d(O=3, S=1)),
    TransformRule("o_desulfation", "[OX2:1]-S(=O)(=O)[OX2H1]>>[O:1]", _d(O=-3, S=-1)),
    # +HPO3 / -HPO3 phosphorylation & dephosphorylation
    TransformRule("o_phosphorylation", "[OX2H1:1]>>[O:1]P(=O)(O)O", _d(H=1, O=3, P=1)),
    TransformRule(
        "o_dephosphorylation",
        "[OX2:1]-P(=O)([OX2H1])[OX2H1]>>[O:1]",
        _d(H=-1, O=-3, P=-1),
    ),
    # Halogenation & amination pairs
    TransformRule("arom_fluorination", "[cH1:1]>>[c:1]F", _d(F=1, H=-1)),
    TransformRule("arom_defluorination", "[c:1]-F>>[c:1]", _d(F=-1, H=1)),
    TransformRule("arom_chlorination", "[cH1:1]>>[c:1]Cl", _d(Cl=1, H=-1)),
    TransformRule("arom_dechlorination", "[c:1]-Cl>>[c:1]", _d(Cl=-1, H=1)),
    TransformRule("arom_amination", "[cH1:1]>>[c:1]N", _d(H=1, N=1)),
    TransformRule("arom_deamination", "[c:1]-[NX3H2]>>[c:1]", _d(H=-1, N=-1)),
)

_COMPILED_ENZYMATIC_RXNS: dict[str, rdChemReactions.ChemicalReaction] = {
    rule.name: rule.compile() for rule in ENZYMATIC_TRANSFORMS
}


def apply_transform_rule(
    src_mol: Chem.Mol,
    rule: TransformRule,
    max_products: int = 32,
    reject_anti_bredt: bool = True,
    max_sa_score: float | None = 7.5,
) -> list[CanonicalStructure]:
    """Apply single-reactant SMARTS rule, sanitize, and verify exact FormulaDelta."""
    rxn = _COMPILED_ENZYMATIC_RXNS.get(rule.name) or rule.compile()
    src_counts = mol_formula_counts(src_mol)
    src_canon = canonicalize_mol_2d(Chem.MolToSmiles(src_mol, isomericSmiles=False, canonical=True))
    src_ik = src_canon.ik14 if src_canon is not None else ""

    # Compute exact target formula check in O(1).
    out: list[CanonicalStructure] = []
    seen_ik: set[str] = set()
    try:
        prods = rxn.RunReactants((src_mol,))
    except Exception:
        return []

    for prod_tuple in prods:
        if not prod_tuple:
            continue
        cand = sanitize_product_mol(
            prod_tuple[0],
            require_neutral=True,
            reject_anti_bredt=reject_anti_bredt,
            max_sa_score=max_sa_score,
        )
        if cand is None or cand.ik14 == src_ik or cand.ik14 in seen_ik:
            continue
        actual_delta = compute_formula_delta(src_counts, mol_formula_counts(cand.mol))
        if actual_delta != rule.delta:
            continue
        seen_ik.add(cand.ik14)
        out.append(cand)
        if len(out) >= max_products:
            break
    return out


def generate_regioisomer_shifts(
    src_mol: Chem.Mol,
    max_variants: int = 32,
    max_sub_heavy: int = 6,
    reject_anti_bredt: bool = True,
    max_sa_score: float | None = 7.5,
) -> list[CanonicalStructure]:
    """Shift small exocyclic substituents across aromatic cH sites with DeltaF == 0."""
    src_counts = mol_formula_counts(src_mol)
    src_canon = canonicalize_mol_2d(Chem.MolToSmiles(src_mol, isomericSmiles=False, canonical=True))
    src_ik = src_canon.ik14 if src_canon is not None else ""

    arom_ch_sites = [
        atom.GetIdx()
        for atom in src_mol.GetAtoms()
        if atom.GetIsAromatic()
        and atom.GetSymbol() == "C"
        and int(atom.GetTotalNumHs()) >= 1
    ]
    if not arom_ch_sites:
        return []

    results: list[CanonicalStructure] = []
    seen_ik: set[str] = set()

    for bond in src_mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        au = src_mol.GetAtomWithIdx(u)
        av = src_mol.GetAtomWithIdx(v)

        ring_idx: int | None = None
        sub_root: int | None = None
        if au.GetIsAromatic() and au.IsInRing() and not av.IsInRing():
            ring_idx, sub_root = u, v
        elif av.GetIsAromatic() and av.IsInRing() and not au.IsInRing():
            ring_idx, sub_root = v, u
        if ring_idx is None or sub_root is None:
            continue

        # Collect non-ring substituent component reachable from sub_root without crossing bond.
        sub_atoms: set[int] = {sub_root}
        queue: deque[int] = deque([sub_root])
        touches_ring = False
        while queue:
            cur = queue.popleft()
            for nbr in src_mol.GetAtomWithIdx(cur).GetNeighbors():
                n_idx = nbr.GetIdx()
                if cur == sub_root and n_idx == ring_idx:
                    continue
                if n_idx == ring_idx or nbr.IsInRing():
                    touches_ring = True
                    break
                if n_idx not in sub_atoms:
                    sub_atoms.add(n_idx)
                    queue.append(n_idx)
            if touches_ring or len(sub_atoms) > max_sub_heavy:
                break
        if touches_ring or not (1 <= len(sub_atoms) <= max_sub_heavy):
            continue

        for target_idx in arom_ch_sites:
            if target_idx == ring_idx or target_idx in sub_atoms:
                continue
            rw = Chem.RWMol(src_mol)
            rw.RemoveBond(ring_idx, sub_root)
            rw.AddBond(target_idx, sub_root, Chem.BondType.SINGLE)
            rw.GetAtomWithIdx(target_idx).SetNumExplicitHs(0)
            rw.GetAtomWithIdx(ring_idx).SetNumExplicitHs(0)
            rw.GetAtomWithIdx(ring_idx).SetNoImplicit(False)
            cand = sanitize_product_mol(
                rw.GetMol(),
                require_neutral=True,
                reject_anti_bredt=reject_anti_bredt,
                max_sa_score=max_sa_score,
            )
            if cand is None or cand.ik14 == src_ik or cand.ik14 in seen_ik:
                continue
            if compute_formula_delta(src_counts, mol_formula_counts(cand.mol)) != ():
                continue
            seen_ik.add(cand.ik14)
            results.append(cand)
            if len(results) >= max_variants:
                return results
    return results


@dataclass(frozen=True)
class MMPRule:
    """Single-cut matched molecular pair transformation rule indexed by exact FormulaDelta."""

    old_rgroup: str
    new_rgroup: str
    delta: FormulaDelta
    support: int


def _single_cut_decompositions(
    mol: Chem.Mol,
    max_rgroup_heavy: int = 12,
    min_core_heavy: int = 4,
) -> list[tuple[str, str, Chem.Mol]]:
    """Decompose mol across single acyclic bonds into (core_smi, rg_smi, core_mol_with_dummy)."""
    n_heavy = mol.GetNumHeavyAtoms()
    out: list[tuple[str, str, Chem.Mol]] = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        if bond.GetBeginAtom().GetAtomicNum() <= 1 or bond.GetEndAtom().GetAtomicNum() <= 1:
            continue
        frag_mol = Chem.FragmentOnBonds(
            mol,
            [bond.GetIdx()],
            addDummies=True,
            dummyLabels=[(1, 1)],
        )
        frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=True)
        if len(frags) != 2:
            continue
        f0, f1 = frags
        h0 = sum(1 for a in f0.GetAtoms() if a.GetAtomicNum() > 1)
        h1 = sum(1 for a in f1.GetAtoms() if a.GetAtomicNum() > 1)

        candidates: list[tuple[Chem.Mol, int, Chem.Mol, int]] = [(f0, h0, f1, h1), (f1, h1, f0, h0)]
        for core_m, core_h, rg_m, rg_h in candidates:
            if (
                core_h >= min_core_heavy
                and 1 <= rg_h <= max_rgroup_heavy
                and core_h >= 0.5 * float(n_heavy)
            ):
                core_smi = Chem.MolToSmiles(core_m, isomericSmiles=False, canonical=True)
                rg_smi = Chem.MolToSmiles(rg_m, isomericSmiles=False, canonical=True)
                out.append((core_smi, rg_smi, core_m))
    return out


def _attach_rgroup_to_core(core_mol: Chem.Mol, new_rg_mol: Chem.Mol) -> Chem.Mol | None:
    """Attach a [1*]-labeled R-group to a [1*]-labeled core molecule and delete dummies."""
    combo = Chem.CombineMols(core_mol, new_rg_mol)
    offset = core_mol.GetNumAtoms()

    d1_idx: int | None = None
    u1_idx: int | None = None
    for atom in core_mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            nbrs = atom.GetNeighbors()
            if len(nbrs) != 1:
                return None
            d1_idx = atom.GetIdx()
            u1_idx = nbrs[0].GetIdx()
            break

    d2_idx: int | None = None
    u2_idx: int | None = None
    for atom in new_rg_mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            nbrs = atom.GetNeighbors()
            if len(nbrs) != 1:
                return None
            d2_idx = offset + atom.GetIdx()
            u2_idx = offset + nbrs[0].GetIdx()
            break

    if d1_idx is None or u1_idx is None or d2_idx is None or u2_idx is None:
        return None

    rw = Chem.RWMol(combo)
    rw.AddBond(u1_idx, u2_idx, Chem.BondType.SINGLE)
    # Delete dummy atoms strictly in descending index order to avoid renumbering shift.
    for d_idx in sorted((d1_idx, d2_idx), reverse=True):
        rw.RemoveAtom(d_idx)
    return rw.GetMol()


class MMPTransformBank:
    """Exact FormulaDelta-indexed bank of mined single-cut natural-product/ChEMBL MMPs."""

    def __init__(self, rules: Sequence[MMPRule], max_rgroup_heavy: int = 12) -> None:
        self.rules: tuple[MMPRule, ...] = tuple(rules)
        self.max_rgroup_heavy = int(max_rgroup_heavy)
        self.by_delta_and_old: dict[tuple[FormulaDelta, str], list[MMPRule]] = {}
        self.by_delta: dict[FormulaDelta, list[MMPRule]] = {}
        self._rg_mol_cache: dict[str, Chem.Mol] = {}

        for rule in self.rules:
            self.by_delta_and_old.setdefault((rule.delta, rule.old_rgroup), []).append(rule)
            self.by_delta.setdefault(rule.delta, []).append(rule)

    def _get_rg_mol(self, rg_smi: str) -> Chem.Mol | None:
        cached = self._rg_mol_cache.get(rg_smi)
        if cached is not None:
            return cached
        mol = Chem.MolFromSmiles(rg_smi)
        if mol is not None:
            self._rg_mol_cache[rg_smi] = mol
        return mol

    def apply_for_delta(
        self,
        src_mol: Chem.Mol,
        target_delta: FormulaDelta,
        max_products: int = 32,
        reject_anti_bredt: bool = True,
        max_sa_score: float | None = 7.5,
    ) -> list[CanonicalStructure]:
        """Apply all mined MMP rules matching target_delta and an existing R-group on src_mol."""
        if target_delta not in self.by_delta:
            return []

        src_counts = mol_formula_counts(src_mol)
        src_canon = canonicalize_mol_2d(
            Chem.MolToSmiles(src_mol, isomericSmiles=False, canonical=True)
        )
        src_ik = src_canon.ik14 if src_canon is not None else ""

        decomps = _single_cut_decompositions(src_mol, max_rgroup_heavy=self.max_rgroup_heavy)
        seen_ik: set[str] = set()
        results: list[CanonicalStructure] = []

        for _core_smi, old_rg, core_mol in decomps:
            matching_rules = self.by_delta_and_old.get((target_delta, old_rg), ())
            for rule in matching_rules:
                new_rg_mol = self._get_rg_mol(rule.new_rgroup)
                if new_rg_mol is None:
                    continue
                joined = _attach_rgroup_to_core(core_mol, new_rg_mol)
                if joined is None:
                    continue
                cand = sanitize_product_mol(
                    joined,
                    require_neutral=True,
                    reject_anti_bredt=reject_anti_bredt,
                    max_sa_score=max_sa_score,
                )
                if cand is None or cand.ik14 == src_ik or cand.ik14 in seen_ik:
                    continue
                if compute_formula_delta(src_counts, mol_formula_counts(cand.mol)) != target_delta:
                    continue
                seen_ik.add(cand.ik14)
                results.append(cand)
                if len(results) >= max_products:
                    return results
        return results

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_rgroup_heavy": self.max_rgroup_heavy,
            "rules": [
                {
                    "old_rgroup": r.old_rgroup,
                    "new_rgroup": r.new_rgroup,
                    "delta": [[e, int(c)] for e, c in r.delta],
                    "support": int(r.support),
                }
                for r in self.rules
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> MMPTransformBank:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        rules = [
            MMPRule(
                old_rgroup=str(item["old_rgroup"]),
                new_rgroup=str(item["new_rgroup"]),
                delta=tuple((str(e), int(c)) for e, c in item["delta"]),
                support=int(item["support"]),
            )
            for item in payload["rules"]
        ]
        return cls(rules=rules, max_rgroup_heavy=int(payload.get("max_rgroup_heavy", 12)))


def mine_single_cut_mmps(
    smiles_list: Sequence[str],
    exclude_ik14s: set[str] | frozenset[str] | None = None,
    max_rules: int = 2500,
    min_support: int = 2,
    max_rgroup_heavy: int = 12,
) -> MMPTransformBank:
    """Mine bidirectional single-cut MMPs strictly excluding held-out Val/Lockbox IK14s."""
    excl = set() if exclude_ik14s is None else set(exclude_ik14s)
    core_to_rgs: dict[str, set[tuple[str, str]]] = {}
    rg_counts_cache: dict[str, dict[str, int]] = {}
    seen_mols: set[str] = set()

    for raw_smi in smiles_list:
        canon = canonicalize_mol_2d(raw_smi)
        if canon is None or canon.ik14 in excl or canon.ik14 in seen_mols:
            continue
        seen_mols.add(canon.ik14)
        for core_smi, rg_smi, _core_m in _single_cut_decompositions(
            canon.mol, max_rgroup_heavy=max_rgroup_heavy
        ):
            if rg_smi not in rg_counts_cache:
                rg_mol = Chem.MolFromSmiles(rg_smi)
                if rg_mol is None:
                    continue
                rg_counts_cache[rg_smi] = mol_formula_counts(rg_mol)
            core_to_rgs.setdefault(core_smi, set()).add((canon.ik14, rg_smi))

    pair_supports: dict[tuple[str, str], set[str]] = {}
    for _core_smi, entries in core_to_rgs.items():
        if len(entries) < 2:
            continue
        items = sorted(entries)
        for i in range(len(items)):
            ik_a, rg_a = items[i]
            for j in range(i + 1, len(items)):
                ik_b, rg_b = items[j]
                if ik_a == ik_b or rg_a == rg_b:
                    continue
                pair_supports.setdefault((rg_a, rg_b), set()).add(f"{ik_a}|{ik_b}")
                pair_supports.setdefault((rg_b, rg_a), set()).add(f"{ik_b}|{ik_a}")

    ranked_rules: list[MMPRule] = []
    for (rg_a, rg_b), pair_ids in pair_supports.items():
        sup = len(pair_ids)
        if sup < min_support:
            continue
        delta = compute_formula_delta(rg_counts_cache[rg_a], rg_counts_cache[rg_b])
        ranked_rules.append(
            MMPRule(old_rgroup=rg_a, new_rgroup=rg_b, delta=delta, support=sup)
        )

    ranked_rules.sort(key=lambda r: (-r.support, r.old_rgroup, r.new_rgroup))
    return MMPTransformBank(
        rules=ranked_rules[: max(max_rules, 0)],
        max_rgroup_heavy=max_rgroup_heavy,
    )


@dataclass(frozen=True)
class AnalogEditProduct:
    """Single sanitized candidate produced by C1 enzymatic/MMP/regioisomer editing."""

    structure: CanonicalStructure
    seed_ik14: str
    edit_steps: int
    rule_trace: tuple[str, ...]
    sa_score: float
    np_likeness: float
    log_bio_prior: float


class AnalogTransformBank:
    """Unified DeltaF-indexed enzymatic SMARTS + single-cut MMP + 2-step beam engine."""

    def __init__(
        self,
        enzymatic_rules: Sequence[TransformRule] = ENZYMATIC_TRANSFORMS,
        mmp_bank: MMPTransformBank | None = None,
    ) -> None:
        self.enzymatic_by_delta: dict[FormulaDelta, list[TransformRule]] = {}
        for rule in enzymatic_rules:
            self.enzymatic_by_delta.setdefault(rule.delta, []).append(rule)
        self.mmp_bank = mmp_bank

    @property
    def available_deltas(self) -> set[FormulaDelta]:
        deltas = set(self.enzymatic_by_delta.keys())
        if self.mmp_bank is not None:
            deltas.update(self.mmp_bank.by_delta.keys())
        return deltas

    def _apply_step(
        self,
        src_mol: Chem.Mol,
        delta: FormulaDelta,
        reject_anti_bredt: bool = True,
        max_sa_score: float | None = 7.5,
        enable_regioisomer: bool = True,
        max_per_rule: int = 16,
    ) -> list[tuple[CanonicalStructure, str]]:
        hits: list[tuple[CanonicalStructure, str]] = []
        seen_ik: set[str] = set()

        if delta == () and enable_regioisomer:
            for cand in generate_regioisomer_shifts(
                src_mol,
                max_variants=max_per_rule,
                reject_anti_bredt=reject_anti_bredt,
                max_sa_score=max_sa_score,
            ):
                if cand.ik14 not in seen_ik:
                    seen_ik.add(cand.ik14)
                    hits.append((cand, "regioisomer_shift"))

        for rule in self.enzymatic_by_delta.get(delta, ()):
            for cand in apply_transform_rule(
                src_mol,
                rule,
                max_products=max_per_rule,
                reject_anti_bredt=reject_anti_bredt,
                max_sa_score=max_sa_score,
            ):
                if cand.ik14 not in seen_ik:
                    seen_ik.add(cand.ik14)
                    hits.append((cand, rule.name))

        if self.mmp_bank is not None:
            for cand in self.mmp_bank.apply_for_delta(
                src_mol,
                target_delta=delta,
                max_products=max_per_rule,
                reject_anti_bredt=reject_anti_bredt,
                max_sa_score=max_sa_score,
            ):
                if cand.ik14 not in seen_ik:
                    seen_ik.add(cand.ik14)
                    hits.append((cand, "mmp"))
        return hits

    def apply_exact_delta(
        self,
        seed: CanonicalStructure,
        target_counts: Mapping[str, int],
        exclude_ik14s: set[str] | frozenset[str] | None = None,
        reject_anti_bredt: bool = True,
        max_sa_score: float | None = 7.5,
        enable_regioisomer: bool = True,
        max_outputs: int = 32,
    ) -> list[AnalogEditProduct]:
        """Generate 1-step analogs matching exact target stoichiometry from a seed structure."""
        excl = set() if exclude_ik14s is None else set(exclude_ik14s)
        target_delta = compute_formula_delta(mol_formula_counts(seed.mol), target_counts)
        out: list[AnalogEditProduct] = []
        seen_ik: set[str] = set()
        for cand, label in self._apply_step(
            seed.mol,
            delta=target_delta,
            reject_anti_bredt=reject_anti_bredt,
            max_sa_score=max_sa_score,
            enable_regioisomer=enable_regioisomer,
        ):
            if cand.ik14 in excl or cand.ik14 in seen_ik:
                continue
            seen_ik.add(cand.ik14)
            np_like, log_bio = compute_np_likeness_and_bio_prior(cand.mol)
            out.append(
                AnalogEditProduct(
                    structure=cand,
                    seed_ik14=seed.ik14,
                    edit_steps=1,
                    rule_trace=(label,),
                    sa_score=compute_sa_score(cand.mol),
                    np_likeness=np_like,
                    log_bio_prior=log_bio,
                )
            )
            if len(out) >= max_outputs:
                break
        return out

    def beam_search_two_step(
        self,
        seeds: Sequence[CanonicalStructure],
        target_counts: Mapping[str, int],
        score_fn: Callable[[CanonicalStructure], float],
        beam_width: int = 24,
        max_step1_per_seed: int = 16,
        max_outputs: int = 60,
        exclude_ik14s: set[str] | frozenset[str] | None = None,
        reject_anti_bredt: bool = True,
        max_sa_score: float | None = 7.5,
        enable_regioisomer: bool = True,
        enable_two_step: bool = True,
    ) -> list[AnalogEditProduct]:
        """Run 1-step exact edits plus meet-in-the-middle 2-step beam edits."""
        excl = set() if exclude_ik14s is None else set(exclude_ik14s)
        deltas = self.available_deltas
        best_by_ik: dict[str, tuple[float, AnalogEditProduct]] = {}

        # Step 1: exact 1-step hits + intermediate step-1 pool for reachable 2-step bridges.
        beam_entries: list[tuple[float, CanonicalStructure, str, FormulaDelta, str]] = []
        for seed in seeds:
            seed_counts = mol_formula_counts(seed.mol)
            full_delta = compute_formula_delta(seed_counts, target_counts)

            if full_delta in deltas or (full_delta == () and enable_regioisomer):
                for prod in self.apply_exact_delta(
                    seed,
                    target_counts=target_counts,
                    exclude_ik14s=excl,
                    reject_anti_bredt=reject_anti_bredt,
                    max_sa_score=max_sa_score,
                    enable_regioisomer=enable_regioisomer,
                ):
                    sc = float(score_fn(prod.structure))
                    prev = best_by_ik.get(prod.structure.ik14)
                    if prev is None or sc > prev[0]:
                        best_by_ik[prod.structure.ik14] = (sc, prod)

            if not enable_two_step:
                continue

            step1_per_seed: list[tuple[float, CanonicalStructure, FormulaDelta, str]] = []
            for d1 in sorted(deltas):
                d2 = subtract_formula_deltas(full_delta, d1)
                if d2 not in deltas and not (d2 == () and enable_regioisomer):
                    continue
                for inter, lbl1 in self._apply_step(
                    seed.mol,
                    delta=d1,
                    reject_anti_bredt=reject_anti_bredt,
                    max_sa_score=max_sa_score,
                    enable_regioisomer=False,
                    max_per_rule=4,
                ):
                    step1_per_seed.append((float(score_fn(inter)), inter, d2, lbl1))
            step1_per_seed.sort(key=lambda t: (-t[0], t[1].ik14))
            for sc1, inter, d2, lbl1 in step1_per_seed[: max(max_step1_per_seed, 1)]:
                beam_entries.append((sc1, inter, seed.ik14, d2, lbl1))

        if enable_two_step and beam_entries:
            beam_entries.sort(key=lambda t: (-t[0], t[1].ik14))
            for _sc1, inter, seed_ik, d2, lbl1 in beam_entries[: max(beam_width, 1)]:
                for cand, lbl2 in self._apply_step(
                    inter.mol,
                    delta=d2,
                    reject_anti_bredt=reject_anti_bredt,
                    max_sa_score=max_sa_score,
                    enable_regioisomer=enable_regioisomer,
                    max_per_rule=8,
                ):
                    if cand.ik14 in excl or cand.ik14 == seed_ik:
                        continue
                    np_like, log_bio = compute_np_likeness_and_bio_prior(cand.mol)
                    prod = AnalogEditProduct(
                        structure=cand,
                        seed_ik14=seed_ik,
                        edit_steps=2,
                        rule_trace=(lbl1, lbl2),
                        sa_score=compute_sa_score(cand.mol),
                        np_likeness=np_like,
                        log_bio_prior=log_bio,
                    )
                    sc = float(score_fn(cand)) - 0.1 * math.log1p(1.0)
                    prev = best_by_ik.get(cand.ik14)
                    if prev is None or (prev[1].edit_steps > 1 and sc > prev[0]):
                        best_by_ik[cand.ik14] = (sc, prod)

        ranked = sorted(
            best_by_ik.values(),
            key=lambda kv: (-kv[0], kv[1].edit_steps, kv[1].structure.ik14),
        )
        return [prod for _sc, prod in ranked[: max(max_outputs, 1)]]


__all__ = [
    "ENZYMATIC_TRANSFORMS",
    "AnalogEditProduct",
    "AnalogTransformBank",
    "FormulaDelta",
    "MMPRule",
    "MMPTransformBank",
    "TransformRule",
    "add_formula_deltas",
    "apply_transform_rule",
    "compute_formula_delta",
    "compute_np_likeness_and_bio_prior",
    "compute_sa_score",
    "formula_delta_to_str",
    "generate_regioisomer_shifts",
    "has_anti_bredt_strain",
    "invert_formula_delta",
    "mine_single_cut_mmps",
    "mol_formula_counts",
    "sanitize_product_mol",
    "subtract_formula_deltas",
]
