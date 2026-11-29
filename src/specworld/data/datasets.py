"""LMDB molecule cache, auxiliary targets, PyTorch SpectrumBagDataset, and collator."""

from __future__ import annotations

import io
import math
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lmdb
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import QED, rdMolDescriptors
from torch.utils.data import Dataset

from specworld.chemistry.adducts import get_adduct_id
from specworld.chemistry.fingerprints import (
    FP_PACKED_BYTES,
    FP_TOTAL_BITS,
    compute_fingerprint_4096_from_mol,
    pack_fingerprint,
    unpack_fingerprint,
)
from specworld.chemistry.formula import compute_rdbe, parse_formula
from specworld.chemistry.graph_features import (
    EDGE_FEAT_DIM,
    NODE_FEAT_DIM,
    MolecularGraphFeatures,
    canonicalize_mol_ordered,
    featurize_molecular_graph,
)
from specworld.chemistry.subformula_basis import (
    DEFAULT_K_MAX_TRAIN,
    MAX_REPS_PER_SLOT,
    NUM_HEAVY_ELEMENTS,
    SLOT_META_DIM,
    SubformulaBasis,
    build_subformula_basis,
)
from specworld.data.bags import (
    MAX_BAG_SIZE,
    MoleculeBagSpec,
    sample_bag_indices,
)
from specworld.data.preprocess import ProcessedSpectrum, preprocess_spectrum
from specworld.data.schema import (
    CE_MAX_LEN,
    UNKNOWN_INSTRUMENT_ID,
    CurationConfig,
    encode_base_peak_feats,
    normalize_instrument_family,
    normalize_polarity,
    parse_collision_energy,
)

AUX_TARGET_DIM: int = 32
AUX_ELEMENTS: tuple[str, ...] = ("N", "O", "P", "S", "F", "Cl", "Br", "I", "B", "Si")


@dataclass(frozen=True)
class MoleculeRecord:
    """Precomputed 2D molecular graph, H(G) basis, packed 4096-bit FP, and aux targets."""

    metric_ik14: str
    canonical_smiles: str
    exact_neutral_mass: float
    graph: MolecularGraphFeatures
    basis: SubformulaBasis
    fp_packed: np.ndarray
    aux_targets: np.ndarray


def compute_aux_targets_32(mol_or_smiles: Chem.Mol | str) -> np.ndarray:
    """Compute 32-dim finite element and physicochemical target vector for a molecule."""
    if isinstance(mol_or_smiles, str):
        _, mol = canonicalize_mol_ordered(mol_or_smiles)
    elif isinstance(mol_or_smiles, Chem.Mol):
        mol = mol_or_smiles
    else:
        raise TypeError(f"Expected Chem.Mol or str, got {type(mol_or_smiles).__name__}")

    out = np.zeros((AUX_TARGET_DIM,), dtype=np.float32)
    formula_str = str(rdMolDescriptors.CalcMolFormula(mol))
    try:
        counts = parse_formula(formula_str)
    except ValueError:
        counts = {}

    for idx, elem in enumerate(AUX_ELEMENTS):
        cnt = int(counts.get(elem, 0))
        out[idx] = 1.0 if cnt > 0 else 0.0
        out[10 + idx] = float(math.log1p(cnt))

    n_heavy = float(mol.GetNumHeavyAtoms())
    n_rings = float(rdMolDescriptors.CalcNumRings(mol))
    n_arom = float(rdMolDescriptors.CalcNumAromaticRings(mol))
    n_hbd = float(rdMolDescriptors.CalcNumHBD(mol))
    n_hba = float(rdMolDescriptors.CalcNumHBA(mol))
    n_rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
    tpsa = float(rdMolDescriptors.CalcTPSA(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    rdbe_val = float(compute_rdbe(counts)) if counts.get("C", 0) > 0 else 0.0
    try:
        qed_val = float(QED.qed(mol))
    except (ValueError, RuntimeError):
        qed_val = 0.5

    # Normalized heuristic SA complexity proxy and NP-likeness proxy in [0, 1].
    chiral_proxy = 0.05 * n_rings + 0.04 * float(n_heavy / max(n_rings + 1.0, 1.0))
    sa_proxy = float(min(max((1.0 + n_rings * 0.4 + n_rot * 0.1 + chiral_proxy) / 10.0, 0.0), 1.0))
    o_ratio = float(counts.get("O", 0)) / max(n_heavy, 1.0)
    n_ratio = float(counts.get("N", 0)) / max(n_heavy, 1.0)
    np_proxy = float(min(max(0.5 + 0.8 * o_ratio + 0.4 * fsp3 - 0.5 * n_ratio, 0.0), 1.0))

    out[20] = np.float32(n_heavy / 50.0)
    out[21] = np.float32(n_rings / 10.0)
    out[22] = np.float32(n_arom / 6.0)
    out[23] = np.float32(n_hbd / 10.0)
    out[24] = np.float32(n_hba / 15.0)
    out[25] = np.float32(n_rot / 15.0)
    out[26] = np.float32(tpsa / 200.0)
    out[27] = np.float32(fsp3)
    out[28] = np.float32(rdbe_val / 20.0)
    out[29] = np.float32(qed_val)
    out[30] = np.float32(sa_proxy)
    out[31] = np.float32(np_proxy)
    return out


def compute_molecule_record(
    smiles: str,
    k_max: int = DEFAULT_K_MAX_TRAIN,
) -> MoleculeRecord:
    """Compute canonical graph, H(G) subformula basis, packed 4096-bit FP, and aux targets."""
    canon, ordered_mol = canonicalize_mol_ordered(smiles)
    graph = featurize_molecular_graph(ordered_mol, canonicalize=False)
    basis = build_subformula_basis(ordered_mol, k_max=k_max, canonicalize=False)
    fp_bits = compute_fingerprint_4096_from_mol(ordered_mol)
    fp_packed = pack_fingerprint(fp_bits)
    aux_targets = compute_aux_targets_32(ordered_mol)
    return MoleculeRecord(
        metric_ik14=canon.ik14,
        canonical_smiles=canon.canonical_smiles,
        exact_neutral_mass=canon.exact_neutral_mass,
        graph=graph,
        basis=basis,
        fp_packed=fp_packed,
        aux_targets=aux_targets,
    )


def _serialize_molecule_record(rec: MoleculeRecord) -> bytes:
    buf = io.BytesIO()
    g = rec.graph
    b = rec.basis
    np.savez(
        buf,
        meta_str=np.array([rec.metric_ik14, rec.canonical_smiles], dtype="U512"),
        exact_neutral_mass=np.array([rec.exact_neutral_mass], dtype=np.float64),
        node_feats=g.node_feats,
        edge_feats=g.edge_feats,
        spd_mat=g.spd_mat,
        bond_index=g.bond_index,
        bond_feats=g.bond_feats,
        atomic_nums=g.atomic_nums,
        implicit_h_counts=g.implicit_h_counts,
        parent_heavy_counts=b.parent_heavy_counts,
        parent_h_count=np.array([b.parent_h_count], dtype=np.int32),
        slot_heavy_counts=b.slot_heavy_counts,
        slot_h_anchor=b.slot_h_anchor,
        slot_heavy_mass=b.slot_heavy_mass,
        slot_tier=b.slot_tier,
        slot_num_cuts=b.slot_num_cuts,
        slot_nl_id=b.slot_nl_id,
        slot_multiplicity=b.slot_multiplicity,
        slot_is_adduct_ion=b.slot_is_adduct_ion,
        basis_atom_masks=b.basis_atom_masks,
        basis_bond_masks=b.basis_bond_masks,
        basis_rep_valid=b.basis_rep_valid,
        basis_slot_meta=b.basis_slot_meta,
        fp_packed=rec.fp_packed,
        aux_targets=rec.aux_targets,
    )
    return zlib.compress(buf.getvalue(), level=1)


def _deserialize_molecule_record(blob: bytes) -> MoleculeRecord:
    raw = zlib.decompress(blob)
    with np.load(io.BytesIO(raw), allow_pickle=False) as zf:
        meta_str = zf["meta_str"]
        ik14 = str(meta_str[0])
        canon_smi = str(meta_str[1])
        exact_m = float(zf["exact_neutral_mass"][0])
        node_feats = zf["node_feats"]
        edge_feats = zf["edge_feats"]
        spd_mat = zf["spd_mat"]
        bond_index = zf["bond_index"]
        bond_feats = zf["bond_feats"]
        atomic_nums = zf["atomic_nums"]
        implicit_h = zf["implicit_h_counts"]
        slot_heavy = zf["slot_heavy_counts"]

        graph = MolecularGraphFeatures(
            num_atoms=int(node_feats.shape[0]),
            num_bonds=int(bond_index.shape[0]),
            node_feats=node_feats,
            edge_feats=edge_feats,
            spd_mat=spd_mat,
            bond_index=bond_index,
            bond_feats=bond_feats,
            atomic_nums=atomic_nums,
            implicit_h_counts=implicit_h,
            canonical_smiles=canon_smi,
            ik14=ik14,
        )
        basis = SubformulaBasis(
            num_slots=int(slot_heavy.shape[0]),
            num_atoms=int(node_feats.shape[0]),
            num_bonds=int(bond_index.shape[0]),
            parent_heavy_counts=zf["parent_heavy_counts"],
            parent_h_count=int(zf["parent_h_count"][0]),
            slot_heavy_counts=slot_heavy,
            slot_h_anchor=zf["slot_h_anchor"],
            slot_heavy_mass=zf["slot_heavy_mass"],
            slot_tier=zf["slot_tier"],
            slot_num_cuts=zf["slot_num_cuts"],
            slot_nl_id=zf["slot_nl_id"],
            slot_multiplicity=zf["slot_multiplicity"],
            slot_is_adduct_ion=zf["slot_is_adduct_ion"],
            basis_atom_masks=zf["basis_atom_masks"],
            basis_bond_masks=zf["basis_bond_masks"],
            basis_rep_valid=zf["basis_rep_valid"],
            basis_slot_meta=zf["basis_slot_meta"],
        )
        return MoleculeRecord(
            metric_ik14=ik14,
            canonical_smiles=canon_smi,
            exact_neutral_mass=exact_m,
            graph=graph,
            basis=basis,
            fp_packed=zf["fp_packed"],
            aux_targets=zf["aux_targets"],
        )


class MoleculeCacheLMDB:
    """Read-only MMAP LMDB reader and builder keyed by canonical metric_ik14."""

    def __init__(self, path: str | Path, max_readers: int = 126) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"MoleculeCacheLMDB path not found: {self.path}")
        self._env = lmdb.open(
            str(self.path),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=max_readers,
        )

    @classmethod
    def write_records(
        cls,
        path: str | Path,
        records: Sequence[MoleculeRecord],
        map_size_bytes: int = 1 << 30,
        commit_interval: int = 1000,
    ) -> Path:
        """Create and populate an LMDB store from precomputed MoleculeRecord items."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        env = lmdb.open(str(target), map_size=int(map_size_bytes))
        try:
            txn = env.begin(write=True)
            for idx, rec in enumerate(records, start=1):
                txn.put(rec.metric_ik14.encode("utf-8"), _serialize_molecule_record(rec))
                if idx % commit_interval == 0:
                    txn.commit()
                    txn = env.begin(write=True)
            txn.commit()
            env.sync()
        finally:
            env.close()
        return target

    def get(self, metric_ik14: str) -> MoleculeRecord | None:
        """Fetch and deserialize one MoleculeRecord by metric_ik14, or None if missing."""
        key = metric_ik14.encode("utf-8")
        with self._env.begin(write=False) as txn:
            blob = txn.get(key)
        if blob is None:
            return None
        return _deserialize_molecule_record(bytes(blob))

    def __contains__(self, metric_ik14: str) -> bool:
        key = metric_ik14.encode("utf-8")
        with self._env.begin(write=False) as txn:
            return txn.get(key) is not None

    def __len__(self) -> int:
        stats: dict[str, Any] = self._env.stat()
        return int(stats["entries"])

    def close(self) -> None:
        """Close the underlying LMDB environment."""
        self._env.close()

    def __enter__(self) -> MoleculeCacheLMDB:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


class SpectrumBagDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset returning variable-size molecule bags and optional graph/basis records."""

    def __init__(
        self,
        spectra_df: pd.DataFrame,
        bags: Sequence[MoleculeBagSpec] | None = None,
        cache_lmdb: MoleculeCacheLMDB | None = None,
        curation_cfg: CurationConfig | None = None,
        is_training: bool = True,
        s_max: int = MAX_BAG_SIZE,
        single_spectrum_dropout_p: float = 0.25,
        inst_dropout_p: float = 0.25,
        base_peak_dropout_p: float = 0.15,
        max_bag_shift_ppm: float = 12.0,
        adduct_weights: dict[int, float] | None = None,
        include_molecules: bool = True,
        k_max: int = DEFAULT_K_MAX_TRAIN,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.curation_cfg = CurationConfig() if curation_cfg is None else curation_cfg
        self.cache_lmdb = cache_lmdb
        self.is_training = bool(is_training)
        self.s_max = int(s_max)
        self.single_spectrum_dropout_p = float(single_spectrum_dropout_p)
        self.inst_dropout_p = float(inst_dropout_p)
        self.base_peak_dropout_p = float(base_peak_dropout_p)
        self.max_bag_shift_ppm = float(max_bag_shift_ppm)
        self.adduct_weights = adduct_weights
        self.include_molecules = bool(include_molecules)
        self.k_max = int(k_max)
        self.seed = int(seed)
        self._epoch = 0

        # Extract column arrays once for fast lock-free indexing in __getitem__.
        self._raw_mzs = spectra_df["ms2_mzs"].tolist()
        self._raw_ints = spectra_df["ms2_normalized_intensities"].tolist()
        self._prec_mzs = spectra_df["precursor_mz"].astype(np.float64).tolist()
        self._adducts = spectra_df["adduct"].astype(str).tolist()
        self._pols = spectra_df["ionization_mode"].tolist()
        self._insts = spectra_df["instrument_type"].tolist()
        self._base_peaks = spectra_df["base_peak_intensity"].tolist()
        self._ce_ev = spectra_df["collision_energy_ev"].tolist()
        self._ce_orig = spectra_df["collision_energy_orig"].tolist()
        self._ce_units = spectra_df["collision_energy_orig_units"].tolist()

        if "precursor_error_ppm" in spectra_df.columns:
            self._ppm_errs: list[float | None] = spectra_df["precursor_error_ppm"].tolist()
        else:
            self._ppm_errs = [None] * len(self._raw_mzs)

        if "normalized_smiles" in spectra_df.columns:
            self._row_smiles: list[str | None] = [
                None if v is None else str(v) for v in spectra_df["normalized_smiles"].tolist()
            ]
        elif "canonical_smiles" in spectra_df.columns:
            self._row_smiles = [
                None if v is None else str(v) for v in spectra_df["canonical_smiles"].tolist()
            ]
        else:
            self._row_smiles = [None] * len(self._raw_mzs)

        if bags is not None:
            self.bags = list(bags)
        else:
            self.bags = self._build_bags_from_df(spectra_df)

        self._bag_smiles: list[str | None] = [
            self._row_smiles[bag.spectrum_indices[0]] for bag in self.bags
        ]

    def _build_bags_from_df(self, df: pd.DataFrame) -> list[MoleculeBagSpec]:
        key_col = "metric_ik14" if "metric_ik14" in df.columns else "molecule_id"
        keys = df[key_col].astype(str).tolist()
        mol_ids = df["molecule_id"].astype(str).tolist()
        ik_vals = (
            df["metric_ik14"].astype(str).tolist()
            if "metric_ik14" in df.columns
            else mol_ids
        )

        grouped_indices: dict[str, list[int]] = {}
        first_meta: dict[str, tuple[str, str]] = {}
        for row_i, (k, mid, ik) in enumerate(zip(keys, mol_ids, ik_vals, strict=True)):
            grouped_indices.setdefault(k, []).append(row_i)
            first_meta.setdefault(k, (mid, ik))

        out_bags: list[MoleculeBagSpec] = []
        for k in sorted(grouped_indices.keys()):
            idxs = tuple(grouped_indices[k])
            qws: list[float] = []
            aids: list[int] = []
            for ri in idxs:
                err = self._ppm_errs[ri]
                if err is not None and isinstance(err, (int, float, np.number)):
                    ferr = float(err)
                    qw = math.exp(-max(0.0, abs(ferr) - 5.0) / 15.0) if math.isfinite(ferr) else 1.0
                else:
                    qw = 1.0
                qws.append(qw)
                aids.append(get_adduct_id(self._adducts[ri]))
            mid, ik = first_meta[k]
            out_bags.append(
                MoleculeBagSpec(
                    molecule_id=mid,
                    metric_ik14=ik,
                    spectrum_indices=idxs,
                    quality_weights=tuple(qws),
                    adduct_ids=tuple(aids),
                )
            )
        return out_bags

    def set_epoch(self, epoch: int) -> None:
        """Set epoch number for reproducible bag and augmentation sampling."""
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.bags)

    def _prepare_single_spectrum(
        self,
        row_idx: int,
        rng: np.random.Generator,
        apply_shift: bool,
        shift_ppm: float,
    ) -> dict[str, Any]:
        prec_mz = float(self._prec_mzs[row_idx])
        raw_err = self._ppm_errs[row_idx]
        ppm_err = (
            None
            if raw_err is None or (isinstance(raw_err, float) and math.isnan(raw_err))
            else float(raw_err)
        )
        proc: ProcessedSpectrum = preprocess_spectrum(
            self._raw_mzs[row_idx],
            self._raw_ints[row_idx],
            precursor_mz=prec_mz,
            precursor_error_ppm=ppm_err,
            cfg=self.curation_cfg,
            is_training=self.is_training,
        )

        mzs = proc.mzs
        target_mzs = proc.target_mzs
        eff_prec = proc.precursor_mz
        if apply_shift and abs(shift_ppm) > 0.0:
            factor = 1.0 + shift_ppm * 1.0e-6
            mzs = (mzs * factor).astype(np.float32)
            target_mzs = (target_mzs * factor).astype(np.float32)
            eff_prec = prec_mz * factor

        adduct_str = self._adducts[row_idx]
        add_id = get_adduct_id(adduct_str)
        pol_id = normalize_polarity(self._pols[row_idx], adduct=adduct_str)
        raw_inst = self._insts[row_idx]
        inst_id = normalize_instrument_family(None if raw_inst is None else str(raw_inst))

        raw_bp = self._base_peaks[row_idx]
        bp_val = (
            None
            if raw_bp is None or (isinstance(raw_bp, float) and math.isnan(raw_bp))
            else float(raw_bp)
        )
        bp_feats = encode_base_peak_feats(bp_val)

        if self.is_training:
            if float(rng.random()) < self.inst_dropout_p:
                inst_id = UNKNOWN_INSTRUMENT_ID
            if float(rng.random()) < self.base_peak_dropout_p:
                bp_feats = np.zeros((2,), dtype=np.float32)

        raw_units = self._ce_units[row_idx]
        ce_parsed = parse_collision_energy(
            self._ce_ev[row_idx],
            self._ce_orig[row_idx],
            None if raw_units is None else str(raw_units),
            precursor_mz=eff_prec,
        )
        return {
            "mzs": mzs,
            "intensities": proc.intensities,
            "peak_flags": proc.peak_flags,
            "target_mzs": target_mzs,
            "target_probs": proc.target_probs,
            "cond_adduct": add_id,
            "cond_pol": pol_id,
            "cond_inst": inst_id,
            "ce_values": ce_parsed.ce_values,
            "ce_mask": ce_parsed.ce_mask,
            "ce_flags": ce_parsed.ce_flags,
            "base_peak_feats": bp_feats,
            "precursor_mz": float(eff_prec),
            "quality_weight": float(proc.quality_weight),
        }

    def __getitem__(self, idx: int) -> dict[str, Any]:
        bag = self.bags[idx]
        rng = np.random.default_rng(
            [self.seed, self._epoch, int(idx)]
        )
        spec_idxs = sample_bag_indices(
            bag,
            s_max=self.s_max,
            is_training=self.is_training,
            single_spectrum_dropout_p=self.single_spectrum_dropout_p,
            adduct_weights=self.adduct_weights,
            rng=rng,
        )

        apply_shift = self.is_training and self.max_bag_shift_ppm > 0.0
        shift_ppm = (
            float(rng.uniform(-self.max_bag_shift_ppm, self.max_bag_shift_ppm))
            if apply_shift
            else 0.0
        )
        spectra_items = [
            self._prepare_single_spectrum(ri, rng=rng, apply_shift=apply_shift, shift_ppm=shift_ppm)
            for ri in spec_idxs
        ]

        sample: dict[str, Any] = {
            "molecule_id": bag.molecule_id,
            "metric_ik14": bag.metric_ik14,
            "spectra": spectra_items,
        }
        if self.include_molecules:
            rec: MoleculeRecord | None = None
            if self.cache_lmdb is not None:
                rec = self.cache_lmdb.get(bag.metric_ik14)
            if rec is None:
                smi = self._bag_smiles[idx]
                if not smi:
                    raise KeyError(
                        f"Molecule {bag.metric_ik14!r} missing from LMDB cache and has no SMILES"
                    )
                rec = compute_molecule_record(smi, k_max=self.k_max)
            sample["molecule"] = rec
        return sample


def collate_molecule_bags(
    items: Sequence[dict[str, Any]],
    max_peaks: int = 128,
    s_max: int = MAX_BAG_SIZE,
    v_max: int = 96,
    e_max: int = 160,
    k_max: int = DEFAULT_K_MAX_TRAIN,
    pad_to_max: bool = False,
) -> dict[str, Any]:
    """Collate variable-length spectrum bags and 2D molecular/basis graphs with bool masks."""
    b_mol = len(items)
    if b_mol == 0:
        raise ValueError("Cannot collate empty batch")

    bag_lengths = [len(item["spectra"]) for item in items]
    b_spec = sum(bag_lengths)
    if b_spec == 0:
        raise ValueError("Batch contains zero spectra")

    mzs = torch.zeros((b_spec, max_peaks), dtype=torch.float32)
    intensities = torch.zeros((b_spec, max_peaks), dtype=torch.float32)
    peak_flags = torch.zeros((b_spec, max_peaks, 3), dtype=torch.float32)
    peak_valid_mask = torch.zeros((b_spec, max_peaks), dtype=torch.bool)

    target_mzs = torch.zeros((b_spec, max_peaks), dtype=torch.float32)
    target_probs = torch.zeros((b_spec, max_peaks), dtype=torch.float32)
    target_valid_mask = torch.zeros((b_spec, max_peaks), dtype=torch.bool)

    cond_adduct = torch.zeros((b_spec,), dtype=torch.int64)
    cond_pol = torch.zeros((b_spec,), dtype=torch.int64)
    cond_inst = torch.zeros((b_spec,), dtype=torch.int64)
    ce_values = torch.zeros((b_spec, CE_MAX_LEN), dtype=torch.float32)
    ce_mask = torch.zeros((b_spec, CE_MAX_LEN), dtype=torch.bool)
    ce_flags = torch.zeros((b_spec, 3), dtype=torch.float32)
    base_peak_feats = torch.zeros((b_spec, 2), dtype=torch.float32)
    precursor_mz = torch.zeros((b_spec,), dtype=torch.float32)
    quality_weight = torch.zeros((b_spec,), dtype=torch.float32)

    bag_spec_indices = torch.zeros((b_mol, s_max), dtype=torch.int64)
    bag_mask = torch.zeros((b_mol, s_max), dtype=torch.bool)
    bag_ptr = torch.zeros((b_mol + 1,), dtype=torch.int64)

    spec_cursor = 0
    for mol_i, item in enumerate(items):
        bag_ptr[mol_i] = spec_cursor
        specs = item["spectra"]
        for slot_i, sp in enumerate(specs[:s_max]):
            n_p = min(int(sp["mzs"].shape[0]), max_peaks)
            mzs[spec_cursor, :n_p] = torch.from_numpy(np.asarray(sp["mzs"][:n_p], dtype=np.float32))
            intensities[spec_cursor, :n_p] = torch.from_numpy(
                np.asarray(sp["intensities"][:n_p], dtype=np.float32)
            )
            peak_flags[spec_cursor, :n_p] = torch.from_numpy(
                np.asarray(sp["peak_flags"][:n_p], dtype=np.float32)
            )
            peak_valid_mask[spec_cursor, :n_p] = True

            n_t = min(int(sp["target_mzs"].shape[0]), max_peaks)
            if n_t > 0:
                target_mzs[spec_cursor, :n_t] = torch.from_numpy(
                    np.asarray(sp["target_mzs"][:n_t], dtype=np.float32)
                )
                target_probs[spec_cursor, :n_t] = torch.from_numpy(
                    np.asarray(sp["target_probs"][:n_t], dtype=np.float32)
                )
                target_valid_mask[spec_cursor, :n_t] = True

            cond_adduct[spec_cursor] = int(sp["cond_adduct"])
            cond_pol[spec_cursor] = int(sp["cond_pol"])
            cond_inst[spec_cursor] = int(sp["cond_inst"])
            ce_values[spec_cursor] = torch.from_numpy(
                np.asarray(sp["ce_values"], dtype=np.float32)
            )
            ce_mask[spec_cursor] = torch.from_numpy(np.asarray(sp["ce_mask"], dtype=bool))
            ce_flags[spec_cursor] = torch.from_numpy(np.asarray(sp["ce_flags"], dtype=np.float32))
            base_peak_feats[spec_cursor] = torch.from_numpy(
                np.asarray(sp["base_peak_feats"], dtype=np.float32)
            )
            precursor_mz[spec_cursor] = float(sp["precursor_mz"])
            quality_weight[spec_cursor] = float(sp["quality_weight"])

            bag_spec_indices[mol_i, slot_i] = spec_cursor
            bag_mask[mol_i, slot_i] = True
            spec_cursor += 1
    bag_ptr[b_mol] = spec_cursor

    batch: dict[str, Any] = {
        "molecule_ids": [str(item["molecule_id"]) for item in items],
        "metric_ik14": [str(item["metric_ik14"]) for item in items],
        "mzs": mzs[:spec_cursor],
        "intensities": intensities[:spec_cursor],
        "peak_flags": peak_flags[:spec_cursor],
        "peak_valid_mask": peak_valid_mask[:spec_cursor],
        "target_mzs": target_mzs[:spec_cursor],
        "target_probs": target_probs[:spec_cursor],
        "target_valid_mask": target_valid_mask[:spec_cursor],
        "cond_adduct": cond_adduct[:spec_cursor],
        "cond_pol": cond_pol[:spec_cursor],
        "cond_inst": cond_inst[:spec_cursor],
        "ce_values": ce_values[:spec_cursor],
        "ce_mask": ce_mask[:spec_cursor],
        "ce_flags": ce_flags[:spec_cursor],
        "base_peak_feats": base_peak_feats[:spec_cursor],
        "precursor_mz": precursor_mz[:spec_cursor],
        "quality_weight": quality_weight[:spec_cursor],
        "bag_spec_indices": bag_spec_indices,
        "bag_mask": bag_mask,
        "bag_ptr": bag_ptr,
    }

    if "molecule" not in items[0]:
        return batch

    recs: list[MoleculeRecord] = [item["molecule"] for item in items]
    obs_v = max(rec.graph.num_atoms for rec in recs)
    obs_e = max(rec.graph.num_bonds for rec in recs)
    obs_k = max(rec.basis.num_slots for rec in recs)
    v_pad = v_max if pad_to_max else min(max(obs_v, 1), v_max)
    e_pad = e_max if pad_to_max else min(max(obs_e, 1), e_max)
    k_pad = k_max if pad_to_max else min(max(obs_k, 1), k_max)

    node_feats = torch.zeros((b_mol, v_pad, NODE_FEAT_DIM), dtype=torch.float32)
    node_mask = torch.zeros((b_mol, v_pad), dtype=torch.bool)
    edge_feats = torch.zeros((b_mol, v_pad, v_pad, EDGE_FEAT_DIM), dtype=torch.float32)
    spd_mat = torch.zeros((b_mol, v_pad, v_pad), dtype=torch.int64)
    bond_index = torch.zeros((b_mol, e_pad, 2), dtype=torch.int64)
    bond_feats = torch.zeros((b_mol, e_pad, EDGE_FEAT_DIM), dtype=torch.float32)
    bond_mask = torch.zeros((b_mol, e_pad), dtype=torch.bool)

    basis_atom_masks = torch.zeros(
        (b_mol, k_pad, MAX_REPS_PER_SLOT, v_pad), dtype=torch.bool
    )
    basis_bond_masks = torch.zeros(
        (b_mol, k_pad, MAX_REPS_PER_SLOT, e_pad), dtype=torch.bool
    )
    basis_rep_valid = torch.zeros((b_mol, k_pad, MAX_REPS_PER_SLOT), dtype=torch.bool)
    basis_heavy_counts = torch.zeros((b_mol, k_pad, NUM_HEAVY_ELEMENTS), dtype=torch.int16)
    basis_h_anchor = torch.zeros((b_mol, k_pad), dtype=torch.int16)
    basis_heavy_mass = torch.zeros((b_mol, k_pad), dtype=torch.float64)
    basis_tier = torch.zeros((b_mol, k_pad), dtype=torch.int8)
    basis_nl_id = torch.zeros((b_mol, k_pad), dtype=torch.int16)
    basis_is_adduct_ion = torch.zeros((b_mol, k_pad), dtype=torch.bool)
    basis_slot_meta = torch.zeros((b_mol, k_pad, SLOT_META_DIM), dtype=torch.float32)
    basis_valid = torch.zeros((b_mol, k_pad), dtype=torch.bool)

    parent_heavy_counts = torch.zeros((b_mol, NUM_HEAVY_ELEMENTS), dtype=torch.int16)
    parent_h_count = torch.zeros((b_mol,), dtype=torch.int16)
    fp_bits = torch.zeros((b_mol, FP_TOTAL_BITS), dtype=torch.float32)
    aux_targets = torch.zeros((b_mol, AUX_TARGET_DIM), dtype=torch.float32)
    neutral_mass = torch.zeros((b_mol,), dtype=torch.float64)

    for mol_i, rec in enumerate(recs):
        g = rec.graph
        b = rec.basis
        nv = min(g.num_atoms, v_pad)
        ne = min(g.num_bonds, e_pad)
        nk = min(b.num_slots, k_pad)

        node_feats[mol_i, :nv] = torch.from_numpy(g.node_feats[:nv])
        node_mask[mol_i, :nv] = True
        edge_feats[mol_i, :nv, :nv] = torch.from_numpy(g.edge_feats[:nv, :nv])
        spd_mat[mol_i, :nv, :nv] = torch.from_numpy(g.spd_mat[:nv, :nv])
        if ne > 0:
            bond_index[mol_i, :ne] = torch.from_numpy(g.bond_index[:ne])
            bond_feats[mol_i, :ne] = torch.from_numpy(g.bond_feats[:ne])
            bond_mask[mol_i, :ne] = True

        if nk > 0:
            basis_atom_masks[mol_i, :nk, :, :nv] = torch.from_numpy(
                b.basis_atom_masks[:nk, :, :nv]
            )
            if ne > 0:
                basis_bond_masks[mol_i, :nk, :, :ne] = torch.from_numpy(
                    b.basis_bond_masks[:nk, :, :ne]
                )
            basis_rep_valid[mol_i, :nk] = torch.from_numpy(b.basis_rep_valid[:nk])
            basis_heavy_counts[mol_i, :nk] = torch.from_numpy(b.slot_heavy_counts[:nk])
            basis_h_anchor[mol_i, :nk] = torch.from_numpy(b.slot_h_anchor[:nk])
            basis_heavy_mass[mol_i, :nk] = torch.from_numpy(b.slot_heavy_mass[:nk])
            basis_tier[mol_i, :nk] = torch.from_numpy(b.slot_tier[:nk])
            basis_nl_id[mol_i, :nk] = torch.from_numpy(b.slot_nl_id[:nk])
            basis_is_adduct_ion[mol_i, :nk] = torch.from_numpy(b.slot_is_adduct_ion[:nk])
            basis_slot_meta[mol_i, :nk] = torch.from_numpy(b.basis_slot_meta[:nk])
            basis_valid[mol_i, :nk] = True

        parent_heavy_counts[mol_i] = torch.from_numpy(b.parent_heavy_counts)
        parent_h_count[mol_i] = int(b.parent_h_count)
        unpacked = unpack_fingerprint(rec.fp_packed.reshape(FP_PACKED_BYTES)).astype(np.float32)
        fp_bits[mol_i] = torch.from_numpy(unpacked)
        aux_targets[mol_i] = torch.from_numpy(rec.aux_targets)
        neutral_mass[mol_i] = float(rec.exact_neutral_mass)

    batch.update(
        {
            "node_feats": node_feats,
            "node_mask": node_mask,
            "edge_feats": edge_feats,
            "spd_mat": spd_mat,
            "bond_index": bond_index,
            "bond_feats": bond_feats,
            "bond_mask": bond_mask,
            "basis_atom_masks": basis_atom_masks,
            "basis_bond_masks": basis_bond_masks,
            "basis_rep_valid": basis_rep_valid,
            "basis_heavy_counts": basis_heavy_counts,
            "basis_h_anchor": basis_h_anchor,
            "basis_heavy_mass": basis_heavy_mass,
            "basis_tier": basis_tier,
            "basis_nl_id": basis_nl_id,
            "basis_is_adduct_ion": basis_is_adduct_ion,
            "basis_slot_meta": basis_slot_meta,
            "basis_valid": basis_valid,
            "parent_heavy_counts": parent_heavy_counts,
            "parent_h_count": parent_h_count,
            "fp_bits": fp_bits,
            "aux_targets": aux_targets,
            "neutral_mass": neutral_mass,
        }
    )
    return batch
