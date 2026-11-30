"""Engine A (Class 1): Neutral-mass & precursor-m/z MMAP Flash Entropy + ModCos + Latents."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd

from specworld.chemistry.adducts import (
    canonicalize_adduct_name,
    compatible_cross_adducts,
    get_adduct_spec,
    precursor_mz_to_neutral_mass,
)
from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.chemistry.spectral_metrics import apply_entropy_weight
from specworld.data.preprocess import preprocess_spectrum
from specworld.data.schema import (
    CurationConfig,
    normalize_instrument_family,
    normalize_polarity,
)


@dataclass(frozen=True)
class QuerySpectrum:
    """Normalized query spectrum entry passed to Engine A SpectralLibraryStore."""

    mzs: np.ndarray
    probs: np.ndarray
    precursor_mz: float
    adduct: str
    polarity: int
    quality_weight: float = 1.0
    z_spec: np.ndarray | None = None


@dataclass(frozen=True)
class EngineACandidate:
    """Aggregated Class 1 reference hit and analog/margin diagnostics."""

    metric_ik14: str
    canonical_smiles: str
    lib_max_ent: float
    lib_max_modcos: float
    lib_latent_cos: float
    lib_timstof_hit: bool
    lib_top1_margin: float
    matched_spectra_count: int


@dataclass(frozen=True)
class AnalogSeed:
    """Mass-unconstrained structural analog seed from Engine A or Engine B FAISS."""

    metric_ik14: str
    canonical_smiles: str
    formula: str
    exact_mass: float
    analog_score: float
    source: str


def _normalize_rows_f32(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > 1.0e-12, arr / np.maximum(norms, 1.0e-12), 0.0)
    return np.ascontiguousarray(safe, dtype=np.float32)


def _build_and_save_faiss_ip(
    vectors_f32: np.ndarray,
    index_path: Path,
    ivf_threshold: int = 4096,
    nlist: int = 64,
) -> dict[str, Any]:
    normed = _normalize_rows_f32(vectors_f32)
    n_rows, dim = normed.shape
    if n_rows < ivf_threshold or n_rows < max(nlist, 8):
        index: faiss.Index = faiss.IndexFlatIP(dim)
        index.add(normed)
        index_type = "IndexFlatIP"
    else:
        eff_nlist = min(max(nlist, 4), n_rows // 16)
        quantizer = faiss.IndexFlatIP(dim)
        ivf = faiss.IndexIVFFlat(quantizer, dim, eff_nlist, faiss.METRIC_INNER_PRODUCT)
        ivf.train(normed)
        ivf.add(normed)
        ivf.nprobe = min(16, eff_nlist)
        index = ivf
        index_type = "IndexIVFFlat"
    faiss.write_index(index, str(index_path))
    return {"index_type": index_type, "num_vectors": int(n_rows), "dim": int(dim)}


def _greedy_1to1_match(
    mzs_a: np.ndarray,
    w_a: np.ndarray,
    mzs_b: np.ndarray,
    w_b: np.ndarray,
    ppm_tol: float,
    min_da_tol: float,
    shifts: tuple[float, ...],
) -> list[tuple[int, int]]:
    if mzs_a.size == 0 or mzs_b.size == 0:
        return []
    pair_best: dict[tuple[int, int], tuple[float, float]] = {}
    for shift in shifts:
        j_start = 0
        for idx_a in range(int(mzs_a.size)):
            mz_a = float(mzs_a[idx_a])
            target_b = mz_a - float(shift)
            if target_b <= 0.0:
                continue
            tol_a = max(min_da_tol, ppm_tol * 1.0e-6 * max(mz_a, target_b))
            lo = target_b - tol_a
            hi = target_b + tol_a
            while j_start < int(mzs_b.size) and float(mzs_b[j_start]) < lo:
                j_start += 1
            j_pos = j_start
            while j_pos < int(mzs_b.size) and float(mzs_b[j_pos]) <= hi:
                mz_b = float(mzs_b[j_pos])
                tol_pair = max(min_da_tol, ppm_tol * 1.0e-6 * max(mz_a, mz_b))
                err = abs(mz_b - target_b)
                if err <= tol_pair:
                    prod = float(w_a[idx_a] * w_b[j_pos])
                    key = (idx_a, j_pos)
                    prev = pair_best.get(key)
                    if prev is None or prod > prev[0] or (prod == prev[0] and err < prev[1]):
                        pair_best[key] = (prod, err)
                j_pos += 1
    if not pair_best:
        return []

    ranked = sorted(
        pair_best.items(),
        key=lambda kv: (-kv[1][0], kv[1][1], kv[0][0], kv[0][1]),
    )
    used_a: set[int] = set()
    used_b: set[int] = set()
    matches: list[tuple[int, int]] = []
    for (idx_a, idx_b), _ in ranked:
        if idx_a in used_a or idx_b in used_b:
            continue
        used_a.add(idx_a)
        used_b.add(idx_b)
        matches.append((idx_a, idx_b))
    return matches


def _pair_entropy_and_modcos(
    mz_q: np.ndarray,
    prob_q: np.ndarray,
    sqrt_q: np.ndarray,
    prec_q: float,
    mz_r: np.ndarray,
    prob_r: np.ndarray,
    sqrt_r: np.ndarray,
    prec_r: float,
    ppm_tol: float,
    min_da_tol: float,
) -> tuple[float, float]:
    """Compute cross-adduct Flash Entropy and Modified Cosine from preweighted peaks."""
    ent_unshifted = 0.0
    m0 = _greedy_1to1_match(
        mz_q, prob_q, mz_r, prob_r, ppm_tol=ppm_tol, min_da_tol=min_da_tol, shifts=(0.0,)
    )
    if m0:
        acc = 0.0
        for ia, ib in m0:
            pa = float(prob_q[ia])
            qb = float(prob_r[ib])
            if pa > 0.0 and qb > 0.0:
                acc += (pa + qb) * math.log(pa + qb) - pa * math.log(pa) - qb * math.log(qb)
        ent_unshifted = float(np.clip(acc / math.log(4.0), 0.0, 1.0))

    delta_prec = float(prec_q) - float(prec_r)
    shifts: tuple[float, ...] = (0.0,) if abs(delta_prec) <= min_da_tol else (0.0, delta_prec)

    ent_val = ent_unshifted
    if len(shifts) > 1:
        ms = _greedy_1to1_match(
            mz_q, prob_q, mz_r, prob_r, ppm_tol=ppm_tol, min_da_tol=min_da_tol, shifts=shifts
        )
        if ms:
            acc_s = 0.0
            for ia, ib in ms:
                pa = float(prob_q[ia])
                qb = float(prob_r[ib])
                if pa > 0.0 and qb > 0.0:
                    acc_s += (pa + qb) * math.log(pa + qb) - pa * math.log(pa) - qb * math.log(qb)
            ent_val = max(ent_val, float(np.clip(acc_s / math.log(4.0), 0.0, 1.0)))

    mc_matches = _greedy_1to1_match(
        mz_q, sqrt_q, mz_r, sqrt_r, ppm_tol=ppm_tol, min_da_tol=min_da_tol, shifts=shifts
    )
    modcos = 0.0
    if mc_matches:
        modcos = float(
            np.clip(sum(float(sqrt_q[ia] * sqrt_r[ib]) for ia, ib in mc_matches), 0.0, 1.0)
        )
    return ent_val, modcos


class SpectralLibraryStore:
    """Memory-mapped Engine A spectral reference store keyed by prec-m/z and neutral mass."""

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = Path(store_dir)
        manifest_path = self.store_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"SpectralLibraryStore manifest not found: {manifest_path}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.adduct_vocab: list[str] = list(self.manifest["adduct_vocab"])

        self.mol_df = pd.read_parquet(self.store_dir / "molecules.parquet")
        self._mol_ik14s: list[str] = self.mol_df["metric_ik14"].astype(str).tolist()
        self._mol_smiles: list[str] = self.mol_df["canonical_smiles"].astype(str).tolist()
        self._mol_formulas: list[str] = self.mol_df["formula"].astype(str).tolist()
        self._mol_masses: np.ndarray = self.mol_df["exact_neutral_mass"].to_numpy(dtype=np.float64)
        self._ik_to_mol_idx: dict[str, int] = {
            ik: i for i, ik in enumerate(self._mol_ik14s)
        }

        self.peaks_mz = np.load(self.store_dir / "peaks_mz.npy", mmap_mode="r")
        self.peaks_prob = np.load(self.store_dir / "peaks_prob.npy", mmap_mode="r")
        self.peaks_sqrt = np.load(self.store_dir / "peaks_sqrt.npy", mmap_mode="r")
        self.peak_offsets = np.load(self.store_dir / "peak_offsets.npy", mmap_mode="r")

        self.precursor_mz = np.load(self.store_dir / "precursor_mz.npy", mmap_mode="r")
        self.neutral_mass = np.load(self.store_dir / "neutral_mass.npy", mmap_mode="r")
        self.polarity = np.load(self.store_dir / "polarity.npy", mmap_mode="r")
        self.adduct_canon_id = np.load(self.store_dir / "adduct_canon_id.npy", mmap_mode="r")
        self.is_timstof = np.load(self.store_dir / "is_timstof.npy", mmap_mode="r")
        self.spec_mol_idx = np.load(self.store_dir / "spec_mol_idx.npy", mmap_mode="r")

        self.sorted_prec = np.load(self.store_dir / "sorted_prec.npy", mmap_mode="r")
        self.order_by_prec = np.load(self.store_dir / "order_by_prec.npy", mmap_mode="r")
        self.sorted_neutral = np.load(self.store_dir / "sorted_neutral.npy", mmap_mode="r")
        self.order_by_neutral = np.load(self.store_dir / "order_by_neutral.npy", mmap_mode="r")

        lat_path = self.store_dir / "latents_fp16.npy"
        self.latents_fp16: np.ndarray | None = (
            np.load(lat_path, mmap_mode="r") if lat_path.is_file() else None
        )
        faiss_path = self.store_dir / "latents.faiss"
        self.faiss_index: faiss.Index | None = (
            faiss.read_index(str(faiss_path), faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
            if faiss_path.is_file()
            else None
        )

    @property
    def num_spectra(self) -> int:
        return int(self.manifest["num_spectra"])

    @property
    def num_molecules(self) -> int:
        return int(self.manifest["num_molecules"])

    @classmethod
    def build_from_curated(
        cls,
        spectra_df: pd.DataFrame,
        molecules_df: pd.DataFrame,
        out_dir: str | Path,
        latents_fp16: np.ndarray | None = None,
        curation_cfg: CurationConfig | None = None,
        build_faiss: bool = True,
        faiss_ivf_threshold: int = 4096,
        faiss_nlist: int = 64,
    ) -> Path:
        """Build MMAP Engine A reference store strictly from in_engine_a_ref == True spectra."""
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        c_cfg = CurationConfig() if curation_cfg is None else curation_cfg

        if "in_engine_a_ref" in spectra_df.columns:
            mask = spectra_df["in_engine_a_ref"].astype(bool).to_numpy()
        else:
            mask = np.ones((len(spectra_df),), dtype=bool)
        kept_pos = np.flatnonzero(mask)
        if kept_pos.size == 0:
            raise ValueError("Zero reference spectra available for Engine A store")

        ref_df = spectra_df.iloc[kept_pos].reset_index(drop=True)
        kept_latents = latents_fp16[kept_pos] if latents_fp16 is not None else None

        ik_to_smi: dict[str, str] = {}
        for ik, smi in zip(
            molecules_df["metric_ik14"].astype(str).tolist(),
            molecules_df["canonical_smiles"].astype(str).tolist(),
            strict=True,
        ):
            ik_to_smi[ik] = smi

        has_clean_cols = (
            "clean_target_mzs" in ref_df.columns and "clean_target_probs" in ref_df.columns
        )
        raw_mzs_col = [] if has_clean_cols else ref_df["ms2_mzs"].tolist()
        raw_ints_col = [] if has_clean_cols else ref_df["ms2_normalized_intensities"].tolist()
        clean_mzs_col = ref_df["clean_target_mzs"].tolist() if has_clean_cols else []
        clean_probs_col = ref_df["clean_target_probs"].tolist() if has_clean_cols else []

        prec_list = ref_df["precursor_mz"].astype(np.float64).tolist()
        add_list = ref_df["adduct"].astype(str).tolist()
        pol_list = ref_df["ionization_mode"].tolist()
        inst_list = (
            ref_df["instrument_type"].tolist()
            if "instrument_type" in ref_df.columns
            else [None] * len(ref_df)
        )
        ik_col = (
            ref_df["metric_ik14"].astype(str).tolist()
            if "metric_ik14" in ref_df.columns
            else ref_df["molecule_id"].astype(str).tolist()
        )
        smi_col = (
            ref_df["canonical_smiles"].astype(str).tolist()
            if "canonical_smiles" in ref_df.columns
            else [ik_to_smi.get(ik, "") for ik in ik_col]
        )

        mol_idx_map: dict[str, int] = {}
        mol_rows: list[dict[str, Any]] = []
        adduct_vocab_map: dict[str, int] = {}
        adduct_vocab: list[str] = []

        all_mz_chunks: list[np.ndarray] = []
        all_prob_chunks: list[np.ndarray] = []
        all_sqrt_chunks: list[np.ndarray] = []
        offsets: list[int] = [0]
        cur_offset = 0

        prec_arr: list[float] = []
        nm_arr: list[float] = []
        pol_arr: list[int] = []
        add_canon_arr: list[int] = []
        tims_arr: list[bool] = []
        spec_mol_arr: list[int] = []
        valid_latent_rows: list[int] = []

        for r_i in range(len(ref_df)):
            prec_mz = float(prec_list[r_i])
            if not math.isfinite(prec_mz) or prec_mz <= 0.0:
                continue

            if has_clean_cols:
                mzs_r = np.asarray(clean_mzs_col[r_i], dtype=np.float64)
                ints_r = np.asarray(clean_probs_col[r_i], dtype=np.float64)
            else:
                proc = preprocess_spectrum(
                    raw_mzs_col[r_i],
                    raw_ints_col[r_i],
                    precursor_mz=prec_mz,
                    cfg=c_cfg,
                    is_training=False,
                )
                mzs_r = proc.target_mzs.astype(np.float64)
                ints_r = proc.target_probs.astype(np.float64)

            pos_mask = np.isfinite(mzs_r) & np.isfinite(ints_r) & (mzs_r > 0.0) & (ints_r > 0.0)
            if not np.any(pos_mask):
                continue
            mzs_r = mzs_r[pos_mask]
            ints_r = ints_r[pos_mask]
            order = np.argsort(mzs_r, kind="mergesort")
            mzs_r = mzs_r[order]
            ints_r = ints_r[order]

            probs_r = apply_entropy_weight(ints_r).astype(np.float32)
            sq = np.sqrt(ints_r)
            sq_norm = float(np.linalg.norm(sq))
            sqrt_r = (sq / max(sq_norm, 1.0e-12)).astype(np.float32)

            ik = ik_col[r_i]
            if ik not in mol_idx_map:
                m_idx = len(mol_rows)
                mol_idx_map[ik] = m_idx
                smi = smi_col[r_i] or ik_to_smi.get(ik, "")
                canon = canonicalize_mol_2d(smi) if smi else None
                mol_rows.append(
                    {
                        "mol_idx": m_idx,
                        "metric_ik14": ik,
                        "canonical_smiles": canon.canonical_smiles if canon else smi,
                        "formula": canon.molecular_formula if canon else "",
                        "exact_neutral_mass": (
                            float(canon.exact_neutral_mass) if canon else 0.0
                        ),
                    }
                )
            else:
                m_idx = mol_idx_map[ik]

            add_str = add_list[r_i]
            canon_add = canonicalize_adduct_name(add_str)
            if canon_add not in adduct_vocab_map:
                adduct_vocab_map[canon_add] = len(adduct_vocab)
                adduct_vocab.append(canon_add)
            add_cid = adduct_vocab_map[canon_add]

            spec_obj = get_adduct_spec(add_str)
            if spec_obj is not None:
                try:
                    nm_val = float(precursor_mz_to_neutral_mass(prec_mz, add_str))
                except ValueError:
                    nm_val = 0.0
            else:
                nm_val = 0.0

            pol_val = normalize_polarity(pol_list[r_i], adduct=add_str)
            raw_inst = inst_list[r_i]
            is_tims = normalize_instrument_family(None if raw_inst is None else str(raw_inst)) == 0

            all_mz_chunks.append(mzs_r)
            all_prob_chunks.append(probs_r)
            all_sqrt_chunks.append(sqrt_r)
            cur_offset += int(mzs_r.size)
            offsets.append(cur_offset)

            prec_arr.append(prec_mz)
            nm_arr.append(nm_val)
            pol_arr.append(pol_val)
            add_canon_arr.append(add_cid)
            tims_arr.append(is_tims)
            spec_mol_arr.append(m_idx)
            valid_latent_rows.append(r_i)

        if not prec_arr:
            raise ValueError("Zero valid non-empty reference spectra remained for Engine A")

        pd.DataFrame(mol_rows).to_parquet(target_dir / "molecules.parquet", index=False)
        np.save(target_dir / "peaks_mz.npy", np.concatenate(all_mz_chunks).astype(np.float64))
        np.save(target_dir / "peaks_prob.npy", np.concatenate(all_prob_chunks).astype(np.float32))
        np.save(target_dir / "peaks_sqrt.npy", np.concatenate(all_sqrt_chunks).astype(np.float32))
        np.save(target_dir / "peak_offsets.npy", np.asarray(offsets, dtype=np.int64))

        prec_np = np.asarray(prec_arr, dtype=np.float64)
        nm_np = np.asarray(nm_arr, dtype=np.float64)
        np.save(target_dir / "precursor_mz.npy", prec_np)
        np.save(target_dir / "neutral_mass.npy", nm_np)
        np.save(target_dir / "polarity.npy", np.asarray(pol_arr, dtype=np.int8))
        np.save(target_dir / "adduct_canon_id.npy", np.asarray(add_canon_arr, dtype=np.int16))
        np.save(target_dir / "is_timstof.npy", np.asarray(tims_arr, dtype=bool))
        np.save(target_dir / "spec_mol_idx.npy", np.asarray(spec_mol_arr, dtype=np.int32))

        order_p = np.argsort(prec_np, kind="mergesort").astype(np.int64)
        np.save(target_dir / "sorted_prec.npy", prec_np[order_p])
        np.save(target_dir / "order_by_prec.npy", order_p)

        valid_nm_idx = np.flatnonzero(nm_np > 0.0)
        order_n = valid_nm_idx[np.argsort(nm_np[valid_nm_idx], kind="mergesort")].astype(np.int64)
        np.save(target_dir / "sorted_neutral.npy", nm_np[order_n])
        np.save(target_dir / "order_by_neutral.npy", order_n)

        faiss_meta: dict[str, Any] | None = None
        if kept_latents is not None:
            lat_f32 = _normalize_rows_f32(kept_latents[valid_latent_rows])
            np.save(target_dir / "latents_fp16.npy", lat_f32.astype(np.float16))
            if build_faiss and lat_f32.shape[0] > 0:
                faiss_meta = _build_and_save_faiss_ip(
                    lat_f32,
                    target_dir / "latents.faiss",
                    ivf_threshold=faiss_ivf_threshold,
                    nlist=faiss_nlist,
                )

        manifest = {
            "num_spectra": int(prec_np.size),
            "num_molecules": len(mol_rows),
            "adduct_vocab": adduct_vocab,
            "has_latents": kept_latents is not None,
            "faiss": faiss_meta,
        }
        (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return target_dir

    def _compatible_adduct_ids(self, adduct: str) -> set[int]:
        compat_names = compatible_cross_adducts(adduct)
        if not compat_names:
            canon = canonicalize_adduct_name(adduct)
            compat_names = (canon,)
        compat_set = set(compat_names)
        return {idx for idx, name in enumerate(self.adduct_vocab) if name in compat_set}

    def query_bag(
        self,
        query_spectra: Sequence[QuerySpectrum],
        ppm_tol: float = 15.0,
        min_da_tol: float = 0.005,
        mass_ppm_tol: float = 25.0,
        exclude_ik14s: set[str] | frozenset[str] | None = None,
        top_k: int = 100,
    ) -> list[EngineACandidate]:
        """Run neutral-mass + precursor-m/z cross-adduct Flash Entropy + ModCos + latent search."""
        if not query_spectra:
            return []

        excl_mol_ids: set[int] = set()
        if exclude_ik14s:
            excl_mol_ids = {
                self._ik_to_mol_idx[ik] for ik in exclude_ik14s if ik in self._ik_to_mol_idx
            }

        total_weight = 0.0
        mol_ent_wsum: dict[int, float] = {}
        mol_mc_wsum: dict[int, float] = {}
        mol_lat_wsum: dict[int, float] = {}
        mol_tims_hit: dict[int, bool] = {}
        mol_match_cnt: dict[int, int] = {}

        for q in query_spectra:
            qw = max(float(q.quality_weight), 1.0e-4)
            total_weight += qw

            qmz = np.asarray(q.mzs, dtype=np.float64)
            qint = np.asarray(q.probs, dtype=np.float64)
            pos = np.isfinite(qmz) & np.isfinite(qint) & (qmz > 0.0) & (qint > 0.0)
            if not np.any(pos):
                continue
            qmz = qmz[pos]
            qint = qint[pos]
            ord_q = np.argsort(qmz, kind="mergesort")
            qmz = qmz[ord_q]
            qint = qint[ord_q]
            q_prob = apply_entropy_weight(qint).astype(np.float64)
            sq = np.sqrt(qint)
            q_sqrt = sq / max(float(np.linalg.norm(sq)), 1.0e-12)

            cand_specs: set[int] = set()
            prec_tol = max(0.01, mass_ppm_tol * 1.0e-6 * float(q.precursor_mz))
            p_lo = int(np.searchsorted(self.sorted_prec, q.precursor_mz - prec_tol, side="left"))
            p_hi = int(np.searchsorted(self.sorted_prec, q.precursor_mz + prec_tol, side="right"))
            if p_hi > p_lo:
                cand_specs.update(int(x) for x in self.order_by_prec[p_lo:p_hi].tolist())

            if get_adduct_spec(q.adduct) is not None and self.sorted_neutral.size > 0:
                try:
                    q_nm = precursor_mz_to_neutral_mass(float(q.precursor_mz), q.adduct)
                except ValueError:
                    q_nm = 0.0
                if q_nm > 0.0:
                    nm_tol = max(0.01, mass_ppm_tol * 1.0e-6 * q_nm)
                    n_lo = int(np.searchsorted(self.sorted_neutral, q_nm - nm_tol, side="left"))
                    n_hi = int(np.searchsorted(self.sorted_neutral, q_nm + nm_tol, side="right"))
                    if n_hi > n_lo:
                        cand_specs.update(
                            int(x) for x in self.order_by_neutral[n_lo:n_hi].tolist()
                        )

            compat_adds = self._compatible_adduct_ids(q.adduct)
            z_q: np.ndarray | None = None
            if q.z_spec is not None and self.latents_fp16 is not None:
                z_raw = np.asarray(q.z_spec, dtype=np.float32)
                z_norm = float(np.linalg.norm(z_raw))
                if z_norm > 1.0e-12:
                    z_q = z_raw / z_norm

            per_mol_ent: dict[int, float] = {}
            per_mol_mc: dict[int, float] = {}
            per_mol_lat: dict[int, float] = {}

            for r_idx in cand_specs:
                m_idx = int(self.spec_mol_idx[r_idx])
                if m_idx in excl_mol_ids:
                    continue
                if int(self.polarity[r_idx]) != int(q.polarity):
                    continue
                if int(self.adduct_canon_id[r_idx]) not in compat_adds:
                    continue

                s0 = int(self.peak_offsets[r_idx])
                s1 = int(self.peak_offsets[r_idx + 1])
                ent_val, mc_val = _pair_entropy_and_modcos(
                    mz_q=qmz,
                    prob_q=q_prob,
                    sqrt_q=q_sqrt,
                    prec_q=float(q.precursor_mz),
                    mz_r=np.asarray(self.peaks_mz[s0:s1], dtype=np.float64),
                    prob_r=np.asarray(self.peaks_prob[s0:s1], dtype=np.float64),
                    sqrt_r=np.asarray(self.peaks_sqrt[s0:s1], dtype=np.float64),
                    prec_r=float(self.precursor_mz[r_idx]),
                    ppm_tol=ppm_tol,
                    min_da_tol=min_da_tol,
                )
                lat_val = 0.0
                if z_q is not None and self.latents_fp16 is not None:
                    lat_r = np.asarray(self.latents_fp16[r_idx], dtype=np.float32)
                    lat_val = float(np.dot(z_q, lat_r))

                if ent_val > per_mol_ent.get(m_idx, -1.0):
                    per_mol_ent[m_idx] = ent_val
                if mc_val > per_mol_mc.get(m_idx, -1.0):
                    per_mol_mc[m_idx] = mc_val
                if lat_val > per_mol_lat.get(m_idx, -2.0):
                    per_mol_lat[m_idx] = lat_val
                if bool(self.is_timstof[r_idx]):
                    mol_tims_hit[m_idx] = True
                mol_match_cnt[m_idx] = mol_match_cnt.get(m_idx, 0) + 1

            for m_idx, ev in per_mol_ent.items():
                mol_ent_wsum[m_idx] = mol_ent_wsum.get(m_idx, 0.0) + qw * ev
                mol_mc_wsum[m_idx] = mol_mc_wsum.get(m_idx, 0.0) + qw * per_mol_mc.get(m_idx, 0.0)
                mol_lat_wsum[m_idx] = (
                    mol_lat_wsum.get(m_idx, 0.0) + qw * per_mol_lat.get(m_idx, 0.0)
                )

        if not mol_ent_wsum or total_weight <= 0.0:
            return []

        scored: list[tuple[float, int, float, float, float]] = []
        for m_idx, ent_ws in mol_ent_wsum.items():
            ent_avg = ent_ws / total_weight
            mc_avg = mol_mc_wsum.get(m_idx, 0.0) / total_weight
            lat_avg = mol_lat_wsum.get(m_idx, 0.0) / total_weight
            rank_score = 0.50 * ent_avg + 0.40 * mc_avg + 0.10 * max(lat_avg, 0.0)
            scored.append((rank_score, m_idx, ent_avg, mc_avg, lat_avg))

        scored.sort(key=lambda t: (-t[0], self._mol_ik14s[t[1]]))
        top_score = scored[0][0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0

        results: list[EngineACandidate] = []
        for rank_i, (r_score, m_idx, ent_avg, mc_avg, lat_avg) in enumerate(scored[:top_k]):
            margin = (top_score - second_score) if rank_i == 0 else (r_score - top_score)
            results.append(
                EngineACandidate(
                    metric_ik14=self._mol_ik14s[m_idx],
                    canonical_smiles=self._mol_smiles[m_idx],
                    lib_max_ent=float(ent_avg),
                    lib_max_modcos=float(mc_avg),
                    lib_latent_cos=float(lat_avg),
                    lib_timstof_hit=bool(mol_tims_hit.get(m_idx, False)),
                    lib_top1_margin=float(margin),
                    matched_spectra_count=int(mol_match_cnt.get(m_idx, 0)),
                )
            )
        return results

    def search_analogs(
        self,
        query_z_spec: np.ndarray,
        top_k: int = 30,
        exclude_ik14s: set[str] | frozenset[str] | None = None,
    ) -> list[AnalogSeed]:
        """Retrieve mass-unconstrained structural analogs via MMAP FAISS spectral latents."""
        if self.latents_fp16 is None and self.faiss_index is None:
            return []
        zq = np.asarray(query_z_spec, dtype=np.float32).reshape(1, -1)
        zn = float(np.linalg.norm(zq))
        if zn <= 1.0e-12:
            return []
        zq = np.ascontiguousarray(zq / zn, dtype=np.float32)

        excl = set() if exclude_ik14s is None else set(exclude_ik14s)
        n_fetch = min(max(top_k * 8, 64), self.num_spectra)

        if self.faiss_index is not None:
            scores, ids = self.faiss_index.search(zq, n_fetch)
            cand_scores = scores[0].tolist()
            cand_ids = ids[0].tolist()
        else:
            assert self.latents_fp16 is not None
            sims = np.asarray(self.latents_fp16, dtype=np.float32) @ zq[0]
            order = np.argsort(-sims, kind="mergesort")[:n_fetch]
            cand_ids = order.tolist()
            cand_scores = sims[order].tolist()

        seen_ik: set[str] = set()
        analogs: list[AnalogSeed] = []
        for s_idx, score in zip(cand_ids, cand_scores, strict=True):
            if int(s_idx) < 0:
                continue
            m_idx = int(self.spec_mol_idx[int(s_idx)])
            ik = self._mol_ik14s[m_idx]
            if ik in excl or ik in seen_ik:
                continue
            seen_ik.add(ik)
            analogs.append(
                AnalogSeed(
                    metric_ik14=ik,
                    canonical_smiles=self._mol_smiles[m_idx],
                    formula=self._mol_formulas[m_idx],
                    exact_mass=float(self._mol_masses[m_idx]),
                    analog_score=float(score),
                    source="engine_a",
                )
            )
            if len(analogs) >= top_k:
                break
        return analogs
