"""Cluster-disjoint 3-tier validation + Lockbox splitter and leakage audit gate."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from specworld.chemistry.canonicalize import CanonicalStructure, canonicalize_mol_2d
from specworld.chemistry.fingerprints import compute_morgan_2048_bits
from specworld.data.schema import ENVEDA_180_LIB, ENVEDA_NP_LIB, Splits3TierConfig

TRAIN_SPLIT = "train"
VAL_CLASS1A_SPLIT = "val_class1a_dev"
LOCKBOX_TIMSTOF_SPLIT = "lockbox_timstof"
VAL_CLASS1B_SPLIT = "val_class1b"
VAL_CLASS2_3_SPLIT = "val_class2_3"
LOCKBOX_NP_SPLIT = "lockbox_np"
QUARANTINED_SPLIT = "quarantined_near_val"


class SplitLeakageError(RuntimeError):
    """Raised when any train/validation/Lockbox anti-leakage invariant is violated."""


@dataclass(frozen=True)
class MoleculeSplitRecord:
    """Per-molecule metadata and split assignment record."""

    metric_ik14: str
    canonical_smiles: str
    cluster_id: int
    split: str
    stage3_fold: int
    has_enveda_np: bool
    has_enveda_180: bool
    has_other_np_lib: bool
    val_class1b_query_lib: str | None


@dataclass(frozen=True)
class SplitAuditReport:
    """Summary counts and verified Tanimoto separation guarantees across all splits."""

    num_molecules: int
    num_spectra: int
    counts_by_split: dict[str, int]
    spectra_by_eval_role: dict[str, int]
    max_tanimoto_val_lockbox_vs_train: float
    num_quarantined_near_val: int
    overlap_checks_passed: bool


class _DisjointSet:
    """Iterative union-find with path compression and rank merging."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def compute_generic_murcko_scaffold(mol: Chem.Mol) -> str:
    """Compute canonical generic Bemis-Murcko scaffold SMILES (empty if acyclic)."""
    try:
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf.GetNumAtoms() == 0:
            return ""
        generic = MurckoScaffold.MakeScaffoldGeneric(scaf)
        return str(Chem.MolToSmiles(generic, isomericSmiles=False, canonical=True))
    except (ValueError, RuntimeError):
        return ""


def cluster_molecules_scaffold_and_tanimoto(
    smiles_list: Sequence[str],
    tanimoto_threshold: float = 0.70,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster molecules via generic Murcko scaffold union Morgan-2048 Tanimoto >= thr."""
    n = len(smiles_list)
    if n == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 2048), dtype=np.uint8)

    fp_mat = np.zeros((n, 2048), dtype=np.uint8)
    scaffold_groups: dict[str, list[int]] = {}
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid canonical SMILES at index {idx}: {smi!r}")
        fp_mat[idx] = compute_morgan_2048_bits(mol, canonicalize=False)
        scaf = compute_generic_murcko_scaffold(mol)
        if scaf:
            scaffold_groups.setdefault(scaf, []).append(idx)

    dsu = _DisjointSet(n)
    for members in scaffold_groups.values():
        first = members[0]
        for other in members[1:]:
            dsu.union(first, other)

    # Exact single-linkage Morgan-2048 Tanimoto via chunked float32 matrix multiply.
    fp_f32 = fp_mat.astype(np.float32)
    pop = np.sum(fp_f32, axis=1)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = fp_f32[start:end]
        pop_c = pop[start:end]
        inter = chunk @ fp_f32.T
        union = pop_c[:, None] + pop[None, :] - inter
        hit_mask = (union > 0.0) & (
            inter.astype(np.float64) >= (tanimoto_threshold - 1.0e-9) * union.astype(np.float64)
        )
        rows, cols = np.nonzero(hit_mask)
        for r_loc, c_glob in zip(rows.tolist(), cols.tolist(), strict=True):
            r_glob = start + r_loc
            if c_glob > r_glob:
                dsu.union(r_glob, c_glob)

    root_map: dict[int, int] = {}
    cluster_ids = np.empty((n,), dtype=np.int64)
    for idx in range(n):
        root = dsu.find(idx)
        cid = root_map.get(root)
        if cid is None:
            cid = len(root_map)
            root_map[root] = cid
        cluster_ids[idx] = cid
    return cluster_ids, fp_mat


def _max_pairwise_tanimoto(
    query_fps: np.ndarray,
    ref_fps: np.ndarray,
    chunk_size: int = 1024,
) -> tuple[float, np.ndarray]:
    """Compute global max Tanimoto and per-ref max similarity against query set."""
    n_ref = ref_fps.shape[0]
    n_q = query_fps.shape[0]
    if n_ref == 0 or n_q == 0:
        return 0.0, np.zeros((n_ref,), dtype=np.float64)

    q_f32 = query_fps.astype(np.float32)
    r_f32 = ref_fps.astype(np.float32)
    pop_q = np.sum(q_f32, axis=1)
    pop_r = np.sum(r_f32, axis=1)

    per_ref_max = np.zeros((n_ref,), dtype=np.float64)
    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        inter = q_f32[start:end] @ r_f32.T
        union = pop_q[start:end, None] + pop_r[None, :] - inter
        sim = np.where(
            union > 0.0,
            inter.astype(np.float64) / np.maximum(union.astype(np.float64), 1.0),
            0.0,
        )
        per_ref_max = np.maximum(per_ref_max, np.max(sim, axis=0))

    return float(np.max(per_ref_max)), per_ref_max


def _scale_target_count(total_mols: int, full_target: int, frac_cap: float) -> int:
    if total_mols == 0:
        return 0
    if total_mols >= full_target * 3:
        return full_target
    return min(full_target, max(1, int(round(frac_cap * float(total_mols)))))


def build_three_tier_splits(
    spectra_df: pd.DataFrame,
    cfg: Splits3TierConfig | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, SplitAuditReport]:
    """Partition molecules and spectra into leak-free 3-tier validation and Lockbox splits."""
    conf = Splits3TierConfig() if cfg is None else cfg
    if "normalized_smiles" not in spectra_df.columns or "ingest_lib" not in spectra_df.columns:
        raise ValueError("spectra_df must include 'normalized_smiles' and 'ingest_lib'")

    canon_cache: dict[str, CanonicalStructure | None] = {}
    row_ik14: list[str | None] = []
    row_canon_smi: list[str] = []
    for raw_smi in spectra_df["normalized_smiles"].tolist():
        key = "" if raw_smi is None else str(raw_smi)
        if key not in canon_cache:
            canon_cache[key] = canonicalize_mol_2d(key)
        cs = canon_cache[key]
        if cs is None:
            row_ik14.append(None)
            row_canon_smi.append("")
        else:
            row_ik14.append(cs.ik14)
            row_canon_smi.append(cs.canonical_smiles)

    work_df = spectra_df.copy()
    work_df["metric_ik14"] = row_ik14
    work_df["canonical_smiles"] = row_canon_smi
    work_df = work_df[work_df["metric_ik14"].notna()].copy()
    if work_df.empty:
        raise ValueError("No valid RDKit canonicalizable molecules found in spectra_df")

    adducts_col = work_df["adduct"].astype(str) if "adduct" in work_df.columns else None
    mol_libs: dict[str, set[str]] = {}
    mol_smi: dict[str, str] = {}
    mol_spec_cnt: dict[str, int] = {}
    mol_adducts: dict[str, set[str]] = {}

    ik_list = work_df["metric_ik14"].astype(str).tolist()
    smi_list = work_df["canonical_smiles"].astype(str).tolist()
    lib_list = work_df["ingest_lib"].astype(str).tolist()
    add_list = adducts_col.tolist() if adducts_col is not None else ["unknown"] * len(ik_list)

    for ik14, csmi, lib, add_s in zip(ik_list, smi_list, lib_list, add_list, strict=True):
        mol_smi.setdefault(ik14, csmi)
        mol_libs.setdefault(ik14, set()).add(lib)
        mol_spec_cnt[ik14] = mol_spec_cnt.get(ik14, 0) + 1
        mol_adducts.setdefault(ik14, set()).add(add_s)

    unique_ik14 = sorted(mol_smi.keys())
    n_mols = len(unique_ik14)
    ik_to_idx = {ik: i for i, ik in enumerate(unique_ik14)}

    unique_smis = [mol_smi[ik] for ik in unique_ik14]
    cluster_ids, morgan_2048 = cluster_molecules_scaffold_and_tanimoto(
        unique_smis, tanimoto_threshold=conf.tanimoto_threshold
    )

    has_enp = np.array([ENVEDA_NP_LIB in mol_libs[ik] for ik in unique_ik14], dtype=bool)
    has_180 = np.array([ENVEDA_180_LIB in mol_libs[ik] for ik in unique_ik14], dtype=bool)
    other_libs_per_mol: list[list[str]] = [
        sorted(lib for lib in mol_libs[ik] if lib not in {ENVEDA_NP_LIB, ENVEDA_180_LIB})
        for ik in unique_ik14
    ]
    has_other_np = np.array([len(ol) > 0 for ol in other_libs_per_mol], dtype=bool)

    rng = np.random.default_rng(seed)
    mol_splits = [TRAIN_SPLIT] * n_mols
    val1b_query_libs: list[str | None] = [None] * n_mols

    # 1. Partition enveda-np-examples molecules into Val-Class 1A-Dev and Lockbox-timsTOF.
    enp_indices = np.flatnonzero(has_enp)
    if enp_indices.size > 0:
        perm_enp = rng.permutation(enp_indices)
        n_1a = int(round(conf.val_class1a_frac * float(perm_enp.size)))
        if perm_enp.size >= 2:
            n_1a = min(max(n_1a, 1), int(perm_enp.size) - 1)
        for m_idx in perm_enp[:n_1a].tolist():
            mol_splits[m_idx] = VAL_CLASS1A_SPLIT
        for m_idx in perm_enp[n_1a:].tolist():
            mol_splits[m_idx] = LOCKBOX_TIMSTOF_SPLIT

    # 2. Cluster-disjoint selection for Val-Class 2/3 and Lockbox-NP.
    cluster_members: dict[int, list[int]] = {}
    for m_idx, cid in enumerate(cluster_ids.tolist()):
        cluster_members.setdefault(cid, []).append(m_idx)

    # Disallow clusters touching enveda-np-examples or lacking any natural-product member.
    eligible_clusters: list[tuple[float, int]] = []
    for cid, members in cluster_members.items():
        if any(has_enp[m] for m in members):
            continue
        np_members = [m for m in members if has_other_np[m]]
        if not np_members:
            continue
        # Prefer diverse multi-spectrum / multi-adduct NP clusters with clean sizes.
        richness = max(
            mol_spec_cnt[unique_ik14[m]] + 2 * len(mol_adducts[unique_ik14[m]])
            for m in np_members
        )
        eligible_clusters.append((float(richness) + float(rng.random()), cid))

    eligible_clusters.sort(key=lambda item: -item[0])

    # Reserve enough eligible NP clusters when dataset is small so splits stay populated.
    non_enp_np_count = int(np.sum(has_other_np & (~has_enp)))
    target_c2 = _scale_target_count(non_enp_np_count, conf.val_class2_target, 0.25)
    target_lb_np = _scale_target_count(non_enp_np_count, conf.lockbox_np_target, 0.12)

    c2_count = 0
    lb_count = 0
    for _, cid in eligible_clusters:
        members = cluster_members[cid]
        np_members = [m for m in members if has_other_np[m]]
        if lb_count < target_lb_np:
            target_split = LOCKBOX_NP_SPLIT
            lb_count += len(np_members)
        elif c2_count < target_c2:
            target_split = VAL_CLASS2_3_SPLIT
            c2_count += len(np_members)
        else:
            break
        for m in members:
            if has_other_np[m]:
                mol_splits[m] = target_split
            else:
                mol_splits[m] = QUARANTINED_SPLIT

    # 3. Val-Class 1B: multi-library NPs from remaining train candidates (zero C2/C3 cluster leak).
    cand_1b = [
        m
        for m in range(n_mols)
        if mol_splits[m] == TRAIN_SPLIT and len(other_libs_per_mol[m]) >= 2
    ]
    target_1b = _scale_target_count(non_enp_np_count, conf.val_class1b_target, 0.15)
    if cand_1b:
        perm_1b = rng.permutation(np.asarray(cand_1b, dtype=np.int64))
        for m_idx in perm_1b[: min(target_1b, len(cand_1b))].tolist():
            mol_splits[m_idx] = VAL_CLASS1B_SPLIT
            opts = other_libs_per_mol[m_idx]
            val1b_query_libs[m_idx] = opts[int(rng.integers(0, len(opts)))]

    # 4. Quarantine any remaining train molecule whose Morgan-2048 Tanimoto >= threshold vs C2/LB.
    val_lb_idx = np.array(
        [
            i
            for i, sp in enumerate(mol_splits)
            if sp in {VAL_CLASS2_3_SPLIT, LOCKBOX_NP_SPLIT}
        ],
        dtype=np.int64,
    )
    train_idx = np.array(
        [i for i, sp in enumerate(mol_splits) if sp == TRAIN_SPLIT],
        dtype=np.int64,
    )
    if val_lb_idx.size > 0 and train_idx.size > 0:
        _, per_train_max = _max_pairwise_tanimoto(morgan_2048[val_lb_idx], morgan_2048[train_idx])
        leak_hits = np.flatnonzero(per_train_max >= conf.tanimoto_threshold - 1.0e-9)
        for loc_i in leak_hits.tolist():
            mol_splits[int(train_idx[loc_i])] = QUARANTINED_SPLIT

    # 5. Assign Stage 3 cluster-grouped 5-fold CV IDs across all dev validation splits.
    val_dev_splits = {VAL_CLASS1A_SPLIT, VAL_CLASS1B_SPLIT, VAL_CLASS2_3_SPLIT}
    val_clusters: dict[int, int] = {}
    for m_idx, sp in enumerate(mol_splits):
        if sp in val_dev_splits:
            cid = int(cluster_ids[m_idx])
            val_clusters[cid] = val_clusters.get(cid, 0) + 1

    fold_counts = [0] * conf.stage3_num_folds
    cluster_to_fold: dict[int, int] = {}
    for cid, cnt in sorted(val_clusters.items(), key=lambda item: (-item[1], item[0])):
        best_fold = int(np.argmin(fold_counts))
        cluster_to_fold[cid] = best_fold
        fold_counts[best_fold] += cnt

    stage3_folds = [
        cluster_to_fold[int(cluster_ids[i])] if mol_splits[i] in val_dev_splits else -1
        for i in range(n_mols)
    ]

    molecules_df = pd.DataFrame(
        {
            "metric_ik14": unique_ik14,
            "canonical_smiles": unique_smis,
            "cluster_id": cluster_ids,
            "split": mol_splits,
            "stage3_fold": stage3_folds,
            "has_enveda_np": has_enp,
            "has_enveda_180": has_180,
            "has_other_np_lib": has_other_np,
            "val_class1b_query_lib": val1b_query_libs,
            "num_spectra": [mol_spec_cnt[ik] for ik in unique_ik14],
        }
    )

    # 6. Annotate every spectrum row cleanly.
    row_splits: list[str] = []
    row_cids: list[int] = []
    row_folds: list[int] = []
    row_train_flags: list[bool] = []
    row_ref_flags: list[bool] = []
    row_roles: list[str] = []

    for ik, lib in zip(
        work_df["metric_ik14"].tolist(), work_df["ingest_lib"].tolist(), strict=True
    ):
        m_idx = ik_to_idx[str(ik)]
        sp = mol_splits[m_idx]
        cid = int(cluster_ids[m_idx])
        fold = stage3_folds[m_idx]
        row_splits.append(sp)
        row_cids.append(cid)
        row_folds.append(fold)

        if sp == TRAIN_SPLIT:
            row_train_flags.append(True)
            row_ref_flags.append(True)
            row_roles.append("train")
        elif sp == VAL_CLASS1A_SPLIT:
            row_train_flags.append(False)
            if str(lib) == ENVEDA_NP_LIB:
                row_ref_flags.append(False)
                row_roles.append("val_class1a_query")
            else:
                row_ref_flags.append(True)
                row_roles.append("engine_a_ref_only")
        elif sp == LOCKBOX_TIMSTOF_SPLIT:
            row_train_flags.append(False)
            if str(lib) == ENVEDA_NP_LIB:
                row_ref_flags.append(False)
                row_roles.append("lockbox_timstof_query")
            else:
                row_ref_flags.append(True)
                row_roles.append("engine_a_ref_only")
        elif sp == VAL_CLASS1B_SPLIT:
            row_train_flags.append(False)
            if str(lib) == val1b_query_libs[m_idx]:
                row_ref_flags.append(False)
                row_roles.append("val_class1b_query")
            else:
                row_ref_flags.append(True)
                row_roles.append("engine_a_ref_only")
        elif sp == VAL_CLASS2_3_SPLIT:
            row_train_flags.append(False)
            row_ref_flags.append(False)
            row_roles.append("val_class2_3_query")
        elif sp == LOCKBOX_NP_SPLIT:
            row_train_flags.append(False)
            row_ref_flags.append(False)
            row_roles.append("lockbox_np_query")
        else:
            row_train_flags.append(False)
            row_ref_flags.append(True)
            row_roles.append("excluded")

    work_df["mol_split"] = row_splits
    work_df["cluster_id"] = row_cids
    work_df["stage3_fold"] = row_folds
    work_df["in_world_model_train"] = row_train_flags
    work_df["in_engine_a_ref"] = row_ref_flags
    work_df["eval_role"] = row_roles

    report = verify_split_isolation(
        molecules_df=molecules_df,
        spectra_df=work_df,
        tanimoto_threshold=conf.tanimoto_threshold,
        morgan_2048=morgan_2048,
    )
    return molecules_df, work_df, report


def verify_split_isolation(
    molecules_df: pd.DataFrame,
    spectra_df: pd.DataFrame,
    tanimoto_threshold: float = 0.70,
    morgan_2048: np.ndarray | None = None,
) -> SplitAuditReport:
    """Assert zero metric_ik14, cluster, fold, and Tanimoto leakage across all splits."""
    train_iks = set(molecules_df.loc[molecules_df["split"] == TRAIN_SPLIT, "metric_ik14"])
    non_train_iks = set(molecules_df.loc[molecules_df["split"] != TRAIN_SPLIT, "metric_ik14"])
    overlap_iks = train_iks & non_train_iks
    if overlap_iks:
        raise SplitLeakageError(f"Duplicate metric_ik14 across train/eval splits: {overlap_iks}")

    enp_iks = set(molecules_df.loc[molecules_df["has_enveda_np"], "metric_ik14"])
    train_spec_iks = set(spectra_df.loc[spectra_df["in_world_model_train"], "metric_ik14"])
    if train_spec_iks & enp_iks:
        raise SplitLeakageError("enveda-np-examples molecule leaked into World Model training")

    forbidden_ref_iks = set(
        molecules_df.loc[
            molecules_df["split"].isin([VAL_CLASS2_3_SPLIT, LOCKBOX_NP_SPLIT]),
            "metric_ik14",
        ]
    )
    ref_spec_iks = set(spectra_df.loc[spectra_df["in_engine_a_ref"], "metric_ik14"])
    if (ref_spec_iks & forbidden_ref_iks) or (train_spec_iks & forbidden_ref_iks):
        raise SplitLeakageError(
            "Val-Class 2/3 or Lockbox-NP molecule leaked into Train or Engine A"
        )

    # Verify Stage 3 fold cluster isolation and zero Lockbox inclusion in Stage 3 folds.
    bad_lockbox_folds = molecules_df[
        molecules_df["split"].isin([LOCKBOX_TIMSTOF_SPLIT, LOCKBOX_NP_SPLIT, TRAIN_SPLIT])
        & (molecules_df["stage3_fold"] >= 0)
    ]
    if not bad_lockbox_folds.empty:
        raise SplitLeakageError("Train or Lockbox molecules must have stage3_fold == -1")

    seen_clusters: dict[int, int] = {}
    for cid, fold in zip(
        molecules_df["cluster_id"].tolist(),
        molecules_df["stage3_fold"].tolist(),
        strict=True,
    ):
        if int(fold) < 0:
            continue
        prev = seen_clusters.get(int(cid))
        if prev is not None and prev != int(fold):
            raise SplitLeakageError(
                f"Cluster {cid} spans multiple Stage 3 CV folds ({prev} vs {fold})"
            )
        seen_clusters[int(cid)] = int(fold)

    query_roles = {
        "val_class1a_query",
        "lockbox_timstof_query",
        "val_class1b_query",
        "val_class2_3_query",
        "lockbox_np_query",
    }
    bad_query_rows = spectra_df[
        spectra_df["eval_role"].isin(query_roles)
        & (spectra_df["in_world_model_train"] | spectra_df["in_engine_a_ref"])
    ]
    if not bad_query_rows.empty:
        raise SplitLeakageError("Held-out query spectra marked for World Model train or Engine A")

    # Compute exact Morgan-2048 Tanimoto check between Val-Class 2/3 + Lockbox-NP and Train.
    if morgan_2048 is None:
        if molecules_df.empty:
            fps = np.zeros((0, 2048), dtype=np.uint8)
        else:
            fps = np.stack(
                [
                    compute_morgan_2048_bits(smi, canonicalize=False)
                    for smi in molecules_df["canonical_smiles"].tolist()
                ],
                axis=0,
            )
    else:
        fps = morgan_2048

    val_lb_mask = molecules_df["split"].isin([VAL_CLASS2_3_SPLIT, LOCKBOX_NP_SPLIT]).to_numpy()
    train_mask = (molecules_df["split"] == TRAIN_SPLIT).to_numpy()
    max_tan, _ = _max_pairwise_tanimoto(fps[val_lb_mask], fps[train_mask])
    if max_tan >= tanimoto_threshold - 1.0e-9:
        raise SplitLeakageError(
            f"Max Tanimoto(Val-Class 2/3 U Lockbox-NP, Train) = {max_tan:.4f} >= "
            f"{tanimoto_threshold:.4f}"
        )

    split_counts = {str(k): int(v) for k, v in molecules_df["split"].value_counts().items()}
    role_counts = {str(k): int(v) for k, v in spectra_df["eval_role"].value_counts().items()}
    n_quar = split_counts.get(QUARANTINED_SPLIT, 0)
    return SplitAuditReport(
        num_molecules=int(len(molecules_df)),
        num_spectra=int(len(spectra_df)),
        counts_by_split=split_counts,
        spectra_by_eval_role=role_counts,
        max_tanimoto_val_lockbox_vs_train=max_tan,
        num_quarantined_near_val=n_quar,
        overlap_checks_passed=True,
    )
