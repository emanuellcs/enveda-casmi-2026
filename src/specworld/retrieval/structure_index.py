"""Engine B (Class 2): MMAP Bio-Core+ LMDB/FAISS, formula purge, and blake2b PubChem shards."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import lmdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import QED, rdMolDescriptors

from specworld.chemistry.canonicalize import canonicalize_mol_2d, standardize_external_smiles
from specworld.chemistry.fingerprints import (
    FP_PACKED_BYTES,
    FP_TOTAL_BITS,
    compute_fingerprint_4096_from_mol,
    pack_fingerprint,
)
from specworld.chemistry.formula import format_hill_formula, parse_formula
from specworld.retrieval.spectral_library import AnalogSeed, _normalize_rows_f32

ALLOWED_ORGANIC_ELEMENTS: frozenset[str] = frozenset(
    {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "B", "Si"}
)
_VAL_HEADER_FMT = "<d4efH"
_VAL_HEADER_SIZE = struct.calcsize(_VAL_HEADER_FMT)
_KEY_MASS_FMT = ">I"


@dataclass(frozen=True)
class BioCoreRecord:
    """Deserialized Engine B Bio-Core+ entry."""

    metric_ik14: str
    canonical_smiles: str
    formula: str
    exact_mass: float
    log_bio_prior: float
    np_likeness: float
    sa_score: float
    qed: float
    fp_packed: np.ndarray
    z_graph_int8: np.ndarray
    z_graph_scale: float


@dataclass(frozen=True)
class PubChemTailRecord:
    """Deserialized Engine B PubChem long-tail entry carrying top-1024 MI fingerprint bits."""

    metric_ik14: str
    canonical_smiles: str
    formula: str
    exact_mass: float
    top1024_fp_packed: np.ndarray
    log_bio_prior: float
    np_likeness: float


def formula_to_shard_id(formula: str, num_shards: int = 256) -> int:
    """Cross-process deterministic shard ID via hashlib.blake2b on canonical Hill formula."""
    if num_shards < 1 or num_shards > 65536:
        raise ValueError(f"num_shards must lie in [1, 65536], got {num_shards}")
    stripped = formula.strip()
    try:
        canon = format_hill_formula(parse_formula(stripped)) or stripped
    except ValueError:
        canon = stripped
    digest = hashlib.blake2b(canon.encode("utf-8"), digest_size=2).digest()
    if num_shards == 256:
        # Match 1-byte digest explicitly for canonical 256-shard PubChem partitioning.
        digest = hashlib.blake2b(canon.encode("utf-8"), digest_size=1).digest()
        return int.from_bytes(digest, byteorder="big")
    return int.from_bytes(digest, byteorder="big") % num_shards


def quantize_z_graph_int8(z_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int8 quantization and scale recovery for graph embeddings."""
    arr = np.asarray(z_f32, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    max_abs = np.max(np.abs(arr), axis=-1)
    scales = np.where(max_abs > 1.0e-12, max_abs / 127.0, 0.0).astype(np.float32)
    q = (
        np.where(
            scales[:, None] > 0.0,
            np.rint(arr / np.maximum(scales[:, None], 1.0e-12)),
            0.0,
        )
        .clip(-127, 127)
        .astype(np.int8)
    )
    if single:
        return q[0], scales[0]
    return q, scales


def dequantize_z_graph_dot(
    z_mol: np.ndarray,
    q_int8: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    """Compute approximate cosine/dot product between normalized z_mol and int8 z_graph."""
    zq = np.asarray(z_mol, dtype=np.float32).ravel()
    zn = float(np.linalg.norm(zq))
    if zn <= 1.0e-12 or q_int8.size == 0:
        return np.zeros((q_int8.shape[0] if q_int8.ndim == 2 else 1,), dtype=np.float32)
    zq_norm = zq / zn
    q_arr = np.asarray(q_int8, dtype=np.float32)
    sc_arr = np.asarray(scales, dtype=np.float32)
    dots = (q_arr @ zq_norm) * sc_arr
    return np.asarray(dots, dtype=np.float32)


def _compute_bio_priors(
    mol: Chem.Mol,
    raw_log_bio: float | None = None,
) -> tuple[float, float, float, float]:
    n_heavy = float(max(mol.GetNumHeavyAtoms(), 1))
    n_rings = float(rdMolDescriptors.CalcNumRings(mol))
    n_rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
    fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym != "H":
            counts[sym] = counts.get(sym, 0) + 1
    o_ratio = float(counts.get("O", 0)) / n_heavy
    n_ratio = float(counts.get("N", 0)) / n_heavy
    np_likeness = float(min(max(0.5 + 0.8 * o_ratio + 0.4 * fsp3 - 0.5 * n_ratio, 0.0), 1.0))
    chiral_proxy = 0.05 * n_rings + 0.04 * (n_heavy / max(n_rings + 1.0, 1.0))
    sa_score = float(min(max(1.0 + n_rings * 0.4 + n_rot * 0.1 + chiral_proxy, 1.0), 10.0))
    try:
        qed_val = float(QED.qed(mol))
    except (ValueError, RuntimeError):
        qed_val = 0.5
    log_bio = float(raw_log_bio) if raw_log_bio is not None else float(np_likeness - 0.5)
    return log_bio, np_likeness, sa_score, qed_val


def _has_allowed_elements_only(mol: Chem.Mol) -> bool:
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in ALLOWED_ORGANIC_ELEMENTS:
            return False
    return True


def _pack_biocore_key(exact_mass: float, formula: str, ik14: str) -> bytes:
    mass_bin = max(0, int(round(exact_mass * 100.0)))
    return (
        struct.pack(_KEY_MASS_FMT, mass_bin)
        + b"|"
        + formula.encode("ascii")
        + b"|"
        + ik14.encode("ascii")
    )


def _pack_biocore_value(
    exact_mass: float,
    log_bio_prior: float,
    np_likeness: float,
    sa_score: float,
    qed: float,
    fp_packed: np.ndarray,
    z_int8: np.ndarray,
    z_scale: float,
    canonical_smiles: str,
) -> bytes:
    smi_bytes = canonical_smiles.encode("utf-8")
    header = struct.pack(
        _VAL_HEADER_FMT,
        float(exact_mass),
        float(log_bio_prior),
        float(np_likeness),
        float(sa_score),
        float(qed),
        float(z_scale),
        len(smi_bytes),
    )
    fp_b = np.asarray(fp_packed, dtype=np.uint8).reshape(FP_PACKED_BYTES).tobytes()
    z_b = np.asarray(z_int8, dtype=np.int8).tobytes()
    return header + fp_b + z_b + smi_bytes


def _unpack_biocore_entry(key: bytes, value: bytes, z_dim: int) -> BioCoreRecord:
    sep1 = key.index(b"|", 4)
    sep2 = key.index(b"|", sep1 + 1)
    formula = key[sep1 + 1 : sep2].decode("ascii")
    ik14 = key[sep2 + 1 :].decode("ascii")

    exact_mass, log_bio, np_like, sa_sc, qed_v, z_scale, smi_len = struct.unpack(
        _VAL_HEADER_FMT, value[:_VAL_HEADER_SIZE]
    )
    offset = _VAL_HEADER_SIZE
    fp_packed = np.frombuffer(value[offset : offset + FP_PACKED_BYTES], dtype=np.uint8).copy()
    offset += FP_PACKED_BYTES
    z_int8 = (
        np.frombuffer(value[offset : offset + z_dim], dtype=np.int8).copy()
        if z_dim > 0
        else np.zeros((0,), dtype=np.int8)
    )
    offset += z_dim
    canon_smi = value[offset : offset + smi_len].decode("utf-8")
    return BioCoreRecord(
        metric_ik14=ik14,
        canonical_smiles=canon_smi,
        formula=formula,
        exact_mass=float(exact_mass),
        log_bio_prior=float(log_bio),
        np_likeness=float(np_like),
        sa_score=float(sa_sc),
        qed=float(qed_v),
        fp_packed=fp_packed,
        z_graph_int8=z_int8,
        z_graph_scale=float(z_scale),
    )


def _standardize_and_dedup_df(
    records_df: pd.DataFrame,
    min_mass_da: float,
    max_mass_da: float,
    max_heavy_atoms: int,
    exclude_ik14s: set[str] | frozenset[str] | None,
    z_graphs: np.ndarray | None,
    use_external_std: bool = True,
) -> tuple[list[dict[str, Any]], np.ndarray | None]:
    smiles_col_name = "canonical_smiles" if "canonical_smiles" in records_df.columns else "smiles"
    raw_smiles = records_df[smiles_col_name].astype(str).tolist()
    has_log_bio = "log_bio_prior" in records_df.columns
    log_bios = records_df["log_bio_prior"].tolist() if has_log_bio else [None] * len(raw_smiles)
    excl = set() if exclude_ik14s is None else set(exclude_ik14s)

    seen_ik: set[str] = set()
    kept_rows: list[dict[str, Any]] = []
    kept_z_indices: list[int] = []

    for r_i, (raw_smi, raw_lb) in enumerate(zip(raw_smiles, log_bios, strict=True)):
        canon = (
            canonicalize_mol_2d(raw_smi)
            if (smiles_col_name == "canonical_smiles" and not use_external_std)
            else standardize_external_smiles(raw_smi)
        )
        if canon is None:
            continue
        if canon.ik14 in excl or canon.ik14 in seen_ik:
            continue
        if not (min_mass_da <= canon.exact_neutral_mass <= max_mass_da):
            continue
        n_heavy = canon.mol.GetNumHeavyAtoms()
        if n_heavy < 1 or n_heavy > max_heavy_atoms:
            continue
        if not _has_allowed_elements_only(canon.mol):
            continue

        lb_val: float | None = None
        if (
            raw_lb is not None
            and isinstance(raw_lb, (int, float, np.number))
            and math.isfinite(float(raw_lb))
        ):
            lb_val = float(raw_lb)
        log_bio, np_like, sa_sc, qed_v = _compute_bio_priors(canon.mol, lb_val)
        fp_bits = compute_fingerprint_4096_from_mol(canon.mol)
        fp_packed = pack_fingerprint(fp_bits)

        seen_ik.add(canon.ik14)
        kept_rows.append(
            {
                "metric_ik14": canon.ik14,
                "canonical_smiles": canon.canonical_smiles,
                "formula": canon.molecular_formula,
                "exact_mass": float(canon.exact_neutral_mass),
                "log_bio_prior": log_bio,
                "np_likeness": np_like,
                "sa_score": sa_sc,
                "qed": qed_v,
                "fp_bits": fp_bits,
                "fp_packed": fp_packed,
            }
        )
        kept_z_indices.append(r_i)

    kept_z = np.asarray(z_graphs[kept_z_indices], dtype=np.float32) if z_graphs is not None else None
    return kept_rows, kept_z


class BioCoreIndex:
    """Read-only MMAP Bio-Core+ LMDB + MMAP FAISS analog store + formula table."""

    def __init__(self, index_dir: str | Path, max_readers: int = 126) -> None:
        self.index_dir = Path(index_dir)
        manifest_path = self.index_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"BioCoreIndex manifest not found: {manifest_path}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.z_dim = int(self.manifest.get("z_dim", 0))

        lmdb_path = self.index_dir / "bio_core.lmdb"
        if not lmdb_path.exists():
            raise FileNotFoundError(f"BioCore LMDB not found: {lmdb_path}")
        self._env = lmdb.open(
            str(lmdb_path),
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=max_readers,
        )

        priors_path = self.index_dir / "bit_priors.npy"
        self.bit_priors: np.ndarray = (
            np.load(priors_path).astype(np.float32)
            if priors_path.is_file()
            else np.full((FP_TOTAL_BITS,), 0.05, dtype=np.float32)
        )

        faiss_path = self.index_dir / "analogs.faiss"
        meta_path = self.index_dir / "analog_meta.parquet"
        self.faiss_index: faiss.Index | None = (
            faiss.read_index(str(faiss_path), faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
            if faiss_path.is_file()
            else None
        )
        if meta_path.is_file():
            meta_df = pd.read_parquet(meta_path)
            self._analog_iks: list[str] = meta_df["metric_ik14"].astype(str).tolist()
            self._analog_smis: list[str] = meta_df["canonical_smiles"].astype(str).tolist()
            self._analog_forms: list[str] = meta_df["formula"].astype(str).tolist()
            self._analog_masses: np.ndarray = meta_df["exact_mass"].to_numpy(dtype=np.float64)
        else:
            self._analog_iks = []
            self._analog_smis = []
            self._analog_forms = []
            self._analog_masses = np.zeros((0,), dtype=np.float64)

    @classmethod
    def build(
        cls,
        records_df: pd.DataFrame,
        out_dir: str | Path,
        z_graphs: np.ndarray | None = None,
        min_mass_da: float = 140.0,
        max_mass_da: float = 1200.0,
        max_heavy_atoms: int = 112,
        compact_lmdb: bool = True,
        map_size_bytes: int = 128 << 20,
        build_faiss: bool = True,
        faiss_ivf_threshold: int = 4096,
        faiss_nlist: int = 64,
        faiss_pq_m: int = 32,
        faiss_pq_nbits: int = 8,
        exclude_ik14s: set[str] | frozenset[str] | None = None,
        use_external_std: bool = True,
    ) -> dict[str, Any]:
        """Standardize structures, build compacted MMAP LMDB, FAISS, and formula table."""
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        kept_rows, kept_z = _standardize_and_dedup_df(
            records_df=records_df,
            min_mass_da=min_mass_da,
            max_mass_da=max_mass_da,
            max_heavy_atoms=max_heavy_atoms,
            exclude_ik14s=exclude_ik14s,
            z_graphs=z_graphs,
            use_external_std=use_external_std,
        )
        if not kept_rows:
            raise ValueError("Zero valid structures survived Bio-Core+ standardization filters")

        if kept_z is not None and kept_z.shape[0] > 0:
            z_dim = int(kept_z.shape[1])
            q_int8, q_scales = quantize_z_graph_int8(kept_z)
        else:
            z_dim = 0
            q_int8 = np.zeros((len(kept_rows), 0), dtype=np.int8)
            q_scales = np.zeros((len(kept_rows),), dtype=np.float32)

        lmdb_raw = target_dir / "bio_core_raw.lmdb"
        lmdb_final = target_dir / "bio_core.lmdb"
        for p in (lmdb_raw, lmdb_final):
            if p.exists():
                shutil.rmtree(p)

        env = lmdb.open(str(lmdb_raw), map_size=int(map_size_bytes))
        bit_counts = np.zeros((FP_TOTAL_BITS,), dtype=np.float64)
        formula_counts: dict[str, int] = {}
        formula_masses: dict[str, float] = {}
        analog_rows: list[dict[str, Any]] = []

        try:
            txn = env.begin(write=True)
            for idx, row in enumerate(kept_rows, start=1):
                key_b = _pack_biocore_key(row["exact_mass"], row["formula"], row["metric_ik14"])
                val_b = _pack_biocore_value(
                    exact_mass=row["exact_mass"],
                    log_bio_prior=row["log_bio_prior"],
                    np_likeness=row["np_likeness"],
                    sa_score=row["sa_score"],
                    qed=row["qed"],
                    fp_packed=row["fp_packed"],
                    z_int8=q_int8[idx - 1],
                    z_scale=float(q_scales[idx - 1]),
                    canonical_smiles=row["canonical_smiles"],
                )
                txn.put(key_b, val_b)
                if idx % 2000 == 0:
                    txn.commit()
                    txn = env.begin(write=True)

                bit_counts += row["fp_bits"]
                f_str = row["formula"]
                formula_counts[f_str] = formula_counts.get(f_str, 0) + 1
                formula_masses[f_str] = row["exact_mass"]
                analog_rows.append(
                    {
                        "metric_ik14": row["metric_ik14"],
                        "canonical_smiles": row["canonical_smiles"],
                        "formula": f_str,
                        "exact_mass": row["exact_mass"],
                    }
                )
            txn.commit()
            env.sync()
            if compact_lmdb:
                lmdb_final.mkdir(parents=True, exist_ok=True)
                env.copy(str(lmdb_final), compact=True)
                env.close()
                shutil.rmtree(lmdb_raw)
            else:
                env.close()
                lmdb_raw.rename(lmdb_final)
        except Exception:
            env.close()
            raise

        priors = (bit_counts / float(len(kept_rows))).clip(1.0e-4, 1.0 - 1.0e-4).astype(np.float32)
        np.save(target_dir / "bit_priors.npy", priors)

        # Standalone formula table (<10 MB in Bio-Core+ production) decouples Stage 1 & Engine B.
        total_f = float(sum(formula_counts.values()))
        denom_f = total_f + float(max(len(formula_counts), 1))
        f_rows = [
            {
                "formula": f,
                "exact_mass": formula_masses[f],
                "count": cnt,
                "log_pi_bio": float(math.log(float(cnt + 1) / denom_f)),
            }
            for f, cnt in sorted(formula_counts.items())
        ]
        pd.DataFrame(f_rows).to_parquet(target_dir / "bio_pubchem_formulas.parquet", index=False)

        faiss_meta: dict[str, Any] | None = None
        if build_faiss and kept_z is not None and kept_z.shape[0] > 0:
            normed_z = _normalize_rows_f32(kept_z)
            n_vec, dim = normed_z.shape
            use_ivfpq = (
                n_vec >= max(faiss_ivf_threshold, 1024)
                and (dim % max(faiss_pq_m, 1) == 0)
            )
            if use_ivfpq:
                eff_nlist = min(max(faiss_nlist, 8), n_vec // 32)
                quantizer = faiss.IndexFlatIP(dim)
                index: faiss.Index = faiss.IndexIVFPQ(
                    quantizer,
                    dim,
                    eff_nlist,
                    faiss_pq_m,
                    faiss_pq_nbits,
                    faiss.METRIC_INNER_PRODUCT,
                )
                index.train(normed_z)
                index.add(normed_z)
                index_type = "IndexIVFPQ"
            else:
                index = faiss.IndexFlatIP(dim)
                index.add(normed_z)
                index_type = "IndexFlatIP"
            faiss.write_index(index, str(target_dir / "analogs.faiss"))
            pd.DataFrame(analog_rows).to_parquet(target_dir / "analog_meta.parquet", index=False)
            faiss_meta = {"index_type": index_type, "num_vectors": int(n_vec), "dim": int(dim)}

        manifest = {
            "num_entries": len(kept_rows),
            "num_formulas": len(f_rows),
            "z_dim": z_dim,
            "compact_lmdb": compact_lmdb,
            "faiss": faiss_meta,
        }
        (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def query_mass_window(
        self,
        neutral_mass: float,
        ppm_tol: float = 25.0,
        min_da_tol: float = 0.005,
        exclude_ik14s: set[str] | frozenset[str] | None = None,
    ) -> list[BioCoreRecord]:
        """Scan all Bio-Core+ entries within +-tol of neutral_mass regardless of formula rank."""
        tol_da = max(float(min_da_tol), float(ppm_tol) * 1.0e-6 * float(neutral_mass))
        m_lo = float(neutral_mass) - tol_da
        m_hi = float(neutral_mass) + tol_da
        bin_lo = max(0, int(math.floor(m_lo * 100.0)) - 1)
        bin_hi = int(math.ceil(m_hi * 100.0)) + 1
        excl = set() if exclude_ik14s is None else set(exclude_ik14s)

        out: list[BioCoreRecord] = []
        with self._env.begin(write=False) as txn:
            with txn.cursor() as cur:
                ok = cur.set_range(struct.pack(_KEY_MASS_FMT, bin_lo))
                while ok:
                    key_b = bytes(cur.key())
                    key_bin = struct.unpack(_KEY_MASS_FMT, key_b[:4])[0]
                    if key_bin > bin_hi:
                        break
                    rec = _unpack_biocore_entry(key_b, bytes(cur.value()), z_dim=self.z_dim)
                    if rec.metric_ik14 not in excl and abs(rec.exact_mass - neutral_mass) <= tol_da:
                        out.append(rec)
                    ok = cur.next()
        return out

    def query_formulas(
        self,
        formulas_with_mass: Sequence[tuple[str, float]],
        exclude_ik14s: set[str] | frozenset[str] | None = None,
    ) -> list[BioCoreRecord]:
        """Lookup exact formula matches across neighboring 0.01 Da LMDB prefix bins."""
        excl = set() if exclude_ik14s is None else set(exclude_ik14s)
        seen_ik: set[str] = set()
        out: list[BioCoreRecord] = []
        with self._env.begin(write=False) as txn:
            with txn.cursor() as cur:
                for raw_f, mass_val in formulas_with_mass:
                    b_center = max(0, int(round(float(mass_val) * 100.0)))
                    f_bytes = raw_f.strip().encode("ascii")
                    for b_v in range(max(0, b_center - 1), b_center + 2):
                        prefix = struct.pack(_KEY_MASS_FMT, b_v) + b"|" + f_bytes + b"|"
                        ok = cur.set_range(prefix)
                        while ok:
                            key_b = bytes(cur.key())
                            if not key_b.startswith(prefix):
                                break
                            rec = _unpack_biocore_entry(key_b, bytes(cur.value()), z_dim=self.z_dim)
                            if rec.metric_ik14 not in excl and rec.metric_ik14 not in seen_ik:
                                seen_ik.add(rec.metric_ik14)
                                out.append(rec)
                            ok = cur.next()
        return out

    def search_analogs(
        self,
        z_mol: np.ndarray,
        top_k: int = 30,
        exclude_ik14s: set[str] | frozenset[str] | None = None,
    ) -> list[AnalogSeed]:
        """Search MMAP FAISS Bio-Core+ analog index for top-K structural seeds."""
        if self.faiss_index is None or not self._analog_iks:
            return []
        zq = np.asarray(z_mol, dtype=np.float32).reshape(1, -1)
        zn = float(np.linalg.norm(zq))
        if zn <= 1.0e-12:
            return []
        zq = np.ascontiguousarray(zq / zn, dtype=np.float32)

        excl = set() if exclude_ik14s is None else set(exclude_ik14s)
        n_fetch = min(max(top_k + len(excl) + 16, 64), len(self._analog_iks))
        scores, ids = self.faiss_index.search(zq, n_fetch)

        out: list[AnalogSeed] = []
        for idx_i, score in zip(ids[0].tolist(), scores[0].tolist(), strict=True):
            if int(idx_i) < 0:
                continue
            ii = int(idx_i)
            ik = self._analog_iks[ii]
            if ik in excl:
                continue
            out.append(
                AnalogSeed(
                    metric_ik14=ik,
                    canonical_smiles=self._analog_smis[ii],
                    formula=self._analog_forms[ii],
                    exact_mass=float(self._analog_masses[ii]),
                    analog_score=float(score),
                    source="engine_b",
                )
            )
            if len(out) >= top_k:
                break
        return out

    def close(self) -> None:
        self._env.close()

    def __enter__(self) -> BioCoreIndex:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def load_purged_formula_table(
    parquet_path: str | Path,
    exclude_formula_counts: Mapping[str, int] | None = None,
) -> tuple[pd.DataFrame, list[tuple[str, float]], dict[str, float]]:
    """Load bio_pubchem_formulas.parquet and subtract held-out Class 3 formulas."""
    df = pd.read_parquet(parquet_path)
    excl = {} if exclude_formula_counts is None else dict(exclude_formula_counts)

    kept_rows: list[dict[str, Any]] = []
    for f_raw, m_raw, c_raw in zip(
        df["formula"].astype(str).tolist(),
        df["exact_mass"].astype(float).tolist(),
        df["count"].astype(int).tolist(),
        strict=True,
    ):
        rem = int(c_raw) - int(excl.get(f_raw, 0))
        if rem > 0:
            kept_rows.append({"formula": f_raw, "exact_mass": float(m_raw), "count": rem})

    if not kept_rows:
        empty = pd.DataFrame(columns=["formula", "exact_mass", "count", "log_pi_bio"])
        return empty, [], {}

    total = float(sum(r["count"] for r in kept_rows))
    denom = total + float(len(kept_rows))
    for r in kept_rows:
        r["log_pi_bio"] = float(math.log(float(r["count"] + 1) / denom))

    purged_df = pd.DataFrame(kept_rows)
    db_pairs = [
        (str(r["formula"]), float(r["exact_mass"])) for r in kept_rows
    ]
    log_priors = {str(r["formula"]): float(r["log_pi_bio"]) for r in kept_rows}
    return purged_df, db_pairs, log_priors


class PubChemShardStore:
    """256-shard blake2b Zstd Parquet store carrying Top-1024 highest-MI FP bits."""

    def __init__(self, shards_dir: str | Path) -> None:
        self.shards_dir = Path(shards_dir)
        manifest_path = self.shards_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"PubChemShardStore manifest not found: {manifest_path}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.num_shards = int(self.manifest["num_shards"])
        self.top1024_bit_indices: np.ndarray = np.load(
            self.shards_dir / "top1024_bit_indices.npy"
        ).astype(np.int64)
        self.last_query_shards_read: int = 0

    @classmethod
    def build(
        cls,
        records_df: pd.DataFrame,
        out_dir: str | Path,
        top_mi_bit_indices: np.ndarray,
        num_shards: int = 256,
        min_mass_da: float = 140.0,
        max_mass_da: float = 1200.0,
        max_heavy_atoms: int = 112,
        exclude_ik14s: set[str] | frozenset[str] | None = None,
        use_external_std: bool = True,
    ) -> dict[str, Any]:
        """Partition standardized tail structures across deterministic blake2b Zstd shards."""
        target_dir = Path(out_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        top_idx = np.asarray(top_mi_bit_indices, dtype=np.int64)
        if top_idx.ndim != 1 or top_idx.size == 0:
            raise ValueError("top_mi_bit_indices must be a non-empty 1D index array")

        kept_rows, _ = _standardize_and_dedup_df(
            records_df=records_df,
            min_mass_da=min_mass_da,
            max_mass_da=max_mass_da,
            max_heavy_atoms=max_heavy_atoms,
            exclude_ik14s=exclude_ik14s,
            z_graphs=None,
            use_external_std=use_external_std,
        )
        np.save(target_dir / "top1024_bit_indices.npy", top_idx)

        buckets: dict[int, list[dict[str, Any]]] = {}
        for row in kept_rows:
            sid = formula_to_shard_id(row["formula"], num_shards=num_shards)
            sub_bits = row["fp_bits"][top_idx]
            sub_packed = np.packbits(sub_bits.astype(np.uint8), bitorder="little").tobytes()
            buckets.setdefault(sid, []).append(
                {
                    "metric_ik14": row["metric_ik14"],
                    "canonical_smiles": row["canonical_smiles"],
                    "formula": row["formula"],
                    "exact_mass": row["exact_mass"],
                    "top1024_fp_packed": sub_packed,
                    "log_bio_prior": row["log_bio_prior"],
                    "np_likeness": row["np_likeness"],
                }
            )

        schema = pa.schema(
            [
                ("metric_ik14", pa.string()),
                ("canonical_smiles", pa.string()),
                ("formula", pa.string()),
                ("exact_mass", pa.float64()),
                ("top1024_fp_packed", pa.binary()),
                ("log_bio_prior", pa.float32()),
                ("np_likeness", pa.float32()),
            ]
        )
        for sid, rows in buckets.items():
            table = pa.Table.from_pylist(rows, schema=schema)
            pq.write_table(table, target_dir / f"shard_{sid:03d}.parquet", compression="zstd")

        manifest = {
            "num_entries": len(kept_rows),
            "num_shards": int(num_shards),
            "num_nonempty_shards": len(buckets),
            "num_mi_bits": int(top_idx.size),
        }
        (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def query_formulas_batched(
        self,
        mol_to_formulas: Mapping[str, Sequence[str]],
        exclude_ik14s: set[str] | frozenset[str] | None = None,
    ) -> dict[str, list[PubChemTailRecord]]:
        """Read each touched Zstd Parquet shard at most once across all query molecules."""
        excl = set() if exclude_ik14s is None else set(exclude_ik14s)
        results: dict[str, list[PubChemTailRecord]] = {str(mid): [] for mid in mol_to_formulas}
        shard_to_formulas: dict[int, set[str]] = {}
        formula_to_mols: dict[str, list[str]] = {}

        for mid, formulas in mol_to_formulas.items():
            mid_str = str(mid)
            for f_raw in formulas:
                f_str = f_raw.strip()
                if not f_str:
                    continue
                sid = formula_to_shard_id(f_str, num_shards=self.num_shards)
                shard_to_formulas.setdefault(sid, set()).add(f_str)
                formula_to_mols.setdefault(f_str, []).append(mid_str)

        shards_read = 0
        for sid, f_set in sorted(shard_to_formulas.items()):
            shard_path = self.shards_dir / f"shard_{sid:03d}.parquet"
            if not shard_path.is_file():
                continue
            shards_read += 1
            table = pq.read_table(shard_path)
            filt = pc.is_in(table["formula"], value_set=pa.array(sorted(f_set), type=pa.string()))
            sub = table.filter(filt)
            if sub.num_rows == 0:
                continue

            iks = sub["metric_ik14"].to_pylist()
            smis = sub["canonical_smiles"].to_pylist()
            forms = sub["formula"].to_pylist()
            masses = sub["exact_mass"].to_pylist()
            packed_list = sub["top1024_fp_packed"].to_pylist()
            log_bios = sub["log_bio_prior"].to_pylist()
            np_likes = sub["np_likeness"].to_pylist()

            for ik, smi, fm, ms, pk, lb, npl in zip(
                iks, smis, forms, masses, packed_list, log_bios, np_likes, strict=True
            ):
                if ik in excl:
                    continue
                rec = PubChemTailRecord(
                    metric_ik14=str(ik),
                    canonical_smiles=str(smi),
                    formula=str(fm),
                    exact_mass=float(ms),
                    top1024_fp_packed=np.frombuffer(pk, dtype=np.uint8).copy(),
                    log_bio_prior=float(lb),
                    np_likeness=float(npl),
                )
                for mid_str in formula_to_mols.get(str(fm), ()):
                    results[mid_str].append(rec)

        self.last_query_shards_read = shards_read
        return results


class EngineBStructureIndex:
    """Unified Engine B facade combining Milestone 1 Bio-Core+ and optional PubChem shards."""

    def __init__(
        self,
        bio_core: BioCoreIndex,
        pubchem_tail: PubChemShardStore | None = None,
    ) -> None:
        self.bio_core = bio_core
        self.pubchem_tail = pubchem_tail

    @classmethod
    def open(
        cls,
        bio_core_dir: str | Path,
        pubchem_tail_dir: str | Path | None = None,
    ) -> EngineBStructureIndex:
        bc = BioCoreIndex(bio_core_dir)
        pt = (
            PubChemShardStore(pubchem_tail_dir)
            if pubchem_tail_dir is not None and (Path(pubchem_tail_dir) / "manifest.json").is_file()
            else None
        )
        return cls(bio_core=bc, pubchem_tail=pt)

    def close(self) -> None:
        self.bio_core.close()

    def __enter__(self) -> EngineBStructureIndex:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
