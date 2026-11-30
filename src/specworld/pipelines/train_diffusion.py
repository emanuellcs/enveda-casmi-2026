"""Pretrain & spectrum-align 16.2M SAFE Masked Discrete Diffusion / AR decoder + yield gate."""

from __future__ import annotations

import functools
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset

from specworld.chemistry.analog_transforms import mol_formula_counts, sanitize_product_mol
from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.chemistry.fingerprints import (
    FP_TOTAL_BITS,
    compute_fingerprint_4096_from_mol,
    compute_morgan_2048_bits,
)
from specworld.chemistry.safe_codec import (
    PAD_TOKEN_ID,
    decode_safe,
    encode_safe,
    export_vocab_json,
    extract_safe_core_span,
    formula_to_heavy_vec,
    tokenize_safe,
)
from specworld.chemistry.subformula_basis import NUM_HEAVY_ELEMENTS
from specworld.config import PathsConfig, seed_everything
from specworld.data.datasets import SpectrumBagDataset, collate_molecule_bags
from specworld.data.schema import CurationConfig
from specworld.data.splits import (
    LOCKBOX_NP_SPLIT,
    LOCKBOX_TIMSTOF_SPLIT,
    QUARANTINED_SPLIT,
    TRAIN_SPLIT,
    VAL_CLASS1A_SPLIT,
    VAL_CLASS1B_SPLIT,
    VAL_CLASS2_3_SPLIT,
)
from specworld.models.layers import WorldModelConfig
from specworld.models.safe_diffusion import (
    SafeAutoregressiveDecoder,
    SafeDiffusionDecoder,
    SafeDiffusionTaskConfig,
    build_formula_cond_tensor,
)
from specworld.pipelines.train_formula_head import _load_frozen_world_model
from specworld.pipelines.train_world_model import (
    _capture_rng_state,
    _restore_rng_state,
    _select_amp_config,
    compute_lr_for_step,
    save_atomic_checkpoint,
)

_EVAL_OR_LOCKBOX_SPLITS: frozenset[str] = frozenset(
    {
        VAL_CLASS1A_SPLIT,
        VAL_CLASS1B_SPLIT,
        VAL_CLASS2_3_SPLIT,
        LOCKBOX_TIMSTOF_SPLIT,
        LOCKBOX_NP_SPLIT,
        QUARANTINED_SPLIT,
    }
)


def purge_diffusion_structures(
    records_df: pd.DataFrame,
    exclude_ik14s: set[str] | frozenset[str] | None = None,
    exclude_smiles: Sequence[str] | None = None,
    max_tanimoto: float = 0.70,
) -> pd.DataFrame:
    """Exclude exact held-out IK14s and any molecule with Morgan-2048 Tanimoto >= threshold."""
    excl_iks: set[str] = set() if exclude_ik14s is None else set(exclude_ik14s)
    excl_fp_rows: list[np.ndarray] = []
    if exclude_smiles:
        for raw_s in exclude_smiles:
            canon = canonicalize_mol_2d(str(raw_s))
            if canon is None:
                continue
            excl_iks.add(canon.ik14)
            excl_fp_rows.append(compute_morgan_2048_bits(canon.mol).astype(np.float32))

    excl_mat = np.stack(excl_fp_rows, axis=0) if excl_fp_rows else None
    excl_sums = excl_mat.sum(axis=1) if excl_mat is not None else None

    smi_col = "canonical_smiles" if "canonical_smiles" in records_df.columns else "smiles"
    kept_rows: list[dict[str, str]] = []
    seen_ik: set[str] = set()

    for raw_s in records_df[smi_col].astype(str).tolist():
        canon = canonicalize_mol_2d(raw_s)
        if canon is None or canon.ik14 in excl_iks or canon.ik14 in seen_ik:
            continue
        if excl_mat is not None and excl_sums is not None:
            cand_fp = compute_morgan_2048_bits(canon.mol).astype(np.float32)
            cand_sum = float(cand_fp.sum())
            inter = excl_mat @ cand_fp
            union = np.maximum(excl_sums + cand_sum - inter, 1.0)
            if float(np.max(inter / union)) >= float(max_tanimoto):
                continue
        seen_ik.add(canon.ik14)
        kept_rows.append({"metric_ik14": canon.ik14, "canonical_smiles": canon.canonical_smiles})

    return pd.DataFrame(kept_rows, columns=["metric_ik14", "canonical_smiles"])


def _load_structure_records(
    df: pd.DataFrame,
    max_seq_len: int,
    z_mols: np.ndarray | None = None,
    fp_probs: np.ndarray | None = None,
    has_z_mol: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    smi_col = "canonical_smiles" if "canonical_smiles" in df.columns else "smiles"
    records: list[dict[str, Any]] = []
    for idx_r, smi in enumerate(df[smi_col].astype(str).tolist()):
        if limit is not None and len(records) >= limit:
            break
        canon = canonicalize_mol_2d(smi)
        if canon is None:
            continue
        try:
            safe_str = encode_safe(canon.mol)
            tok_ids = tokenize_safe(safe_str, add_bos_eos=True)
            _core_s, scaf_ids = extract_safe_core_span(safe_str)
        except ValueError:
            continue
        if len(tok_ids) > max_seq_len or len(tok_ids) < 3:
            continue
        counts = mol_formula_counts(canon.mol)
        hv, h_cnt, rdbe = formula_to_heavy_vec(counts)
        fp_true = compute_fingerprint_4096_from_mol(canon.mol).astype(np.float32)
        fp_arr = fp_true if fp_probs is None else np.asarray(fp_probs[idx_r], dtype=np.float32)
        z_arr = (
            np.asarray(z_mols[idx_r], dtype=np.float32)
            if z_mols is not None
            else None
        )
        records.append(
            {
                "metric_ik14": canon.ik14,
                "canonical_smiles": canon.canonical_smiles,
                "token_ids": np.asarray(tok_ids, dtype=np.int64),
                "scaf_len": int(min(len(scaf_ids), len(tok_ids) - 2)),
                "scaffold_blocks": [safe_str.split(".")[0]] if "." in safe_str else [],
                "heavy_vec": hv.astype(np.float32),
                "h_count": float(h_cnt),
                "rdbe": float(rdbe),
                "counts": counts,
                "fp_probs": fp_arr,
                "z_mol": z_arr,
                "has_z_mol": bool(has_z_mol and z_arr is not None),
            }
        )
    return records


class _SafeMoleculeDataset(Dataset[dict[str, Any]]):
    def __init__(self, records: Sequence[dict[str, Any]]) -> None:
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]


def _collate_safe_batch(
    items: Sequence[dict[str, Any]],
    d_mol: int,
    scaffold_cond_prob: float,
    fp_noise_std: float,
    fp_dropout_p: float,
    is_training: bool,
    rng: np.random.Generator,
) -> dict[str, torch.Tensor]:
    bsz = len(items)
    max_l = max(int(it["token_ids"].shape[0]) for it in items)

    tok_pad = np.full((bsz, max_l), PAD_TOKEN_ID, dtype=np.int64)
    val_pad = np.zeros((bsz, max_l), dtype=bool)
    scaf_pad = np.zeros((bsz, max_l), dtype=bool)
    heavy_vecs = np.zeros((bsz, NUM_HEAVY_ELEMENTS), dtype=np.float32)
    h_counts = np.zeros((bsz,), dtype=np.float32)
    rdbes = np.zeros((bsz,), dtype=np.float32)
    fp_mat = np.zeros((bsz, FP_TOTAL_BITS), dtype=np.float32)
    z_mat = np.zeros((bsz, d_mol), dtype=np.float32)
    has_fp = np.ones((bsz,), dtype=bool)
    has_z = np.zeros((bsz,), dtype=bool)

    for i, it in enumerate(items):
        tids = it["token_ids"]
        seq_l = int(tids.shape[0])
        tok_pad[i, :seq_l] = tids
        val_pad[i, :seq_l] = True
        if int(it["scaf_len"]) > 0 and float(rng.random()) < float(scaffold_cond_prob):
            scaf_pad[i, 1 : 1 + int(it["scaf_len"])] = True

        heavy_vecs[i] = it["heavy_vec"]
        h_counts[i] = float(it["h_count"])
        rdbes[i] = float(it["rdbe"])

        fp_vec = np.asarray(it["fp_probs"], dtype=np.float32).copy()
        if is_training and fp_noise_std > 0.0:
            noise = np.asarray(
                rng.normal(0.0, fp_noise_std, size=fp_vec.shape), dtype=np.float32
            )
            fp_vec = np.clip(fp_vec + noise, 0.01, 0.99)
        if is_training and fp_dropout_p > 0.0 and float(rng.random()) < float(fp_dropout_p):
            has_fp[i] = False
        fp_mat[i] = fp_vec

        if it["has_z_mol"] and it["z_mol"] is not None:
            z_mat[i] = np.asarray(it["z_mol"], dtype=np.float32)
            has_z[i] = True

    formula_cond = build_formula_cond_tensor(heavy_vecs, h_counts, rdbes)
    return {
        "token_ids": torch.from_numpy(tok_pad),
        "valid_mask": torch.from_numpy(val_pad),
        "scaffold_mask": torch.from_numpy(scaf_pad),
        "formula_cond": formula_cond,
        "fp_probs": torch.from_numpy(fp_mat),
        "z_mol": torch.from_numpy(z_mat),
        "has_fp": torch.from_numpy(has_fp),
        "has_z_mol": torch.from_numpy(has_z),
    }


def _extract_world_model_mol_conds(
    world_model: torch.nn.Module,
    dataset: SpectrumBagDataset,
    device: torch.device,
    batch_size: int = 32,
    s_max: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Run frozen WorldModel once per molecule bag to cache (z_mol, fp_probs)."""
    if len(dataset) == 0:
        return (
            np.zeros((0, 512), dtype=np.float32),
            np.zeros((0, FP_TOTAL_BITS), dtype=np.float32),
        )
    collate_fn = functools.partial(collate_molecule_bags, s_max=s_max)
    loader = DataLoader(
        dataset,
        batch_size=max(batch_size, 1),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    z_list: list[np.ndarray] = []
    fp_list: list[np.ndarray] = []
    world_model.eval()
    with torch.no_grad():
        for raw_batch in loader:
            batch = {
                k: (v.to(device=device) if isinstance(v, torch.Tensor) else v)
                for k, v in raw_batch.items()
            }
            _, _, set_out = world_model.encode_spectra_bag(batch)  # type: ignore[operator]
            z_list.append(set_out.z_mol.detach().cpu().float().numpy())
            fp_list.append(torch.sigmoid(set_out.fp_logits).detach().cpu().float().numpy())
    return np.concatenate(z_list, axis=0), np.concatenate(fp_list, axis=0)


def evaluate_safe_yield_gate(
    model: SafeDiffusionDecoder | SafeAutoregressiveDecoder,
    eval_records: Sequence[Mapping[str, Any]],
    device: torch.device,
    sample_steps: int = 16,
    samples_per_mol: int = 4,
    max_sa_score: float = 7.5,
    pre_p6_yield_gate: float = 0.25,
    pre_p6_validity_gate: float = 0.92,
) -> dict[str, Any]:
    """Run Pre-P6 validity, heavy-atom exactness, and exact full-formula yield gate."""
    _ = device
    if not eval_records:
        return {
            "num_molecules": 0,
            "total_samples": 0,
            "rdkit_validity_rate": 0.0,
            "heavy_atom_exact_rate": 0.0,
            "exact_formula_valid_yield": 0.0,
            "passed_validity_gate": False,
            "passed_yield_gate": False,
            "recommend_ar_fallback": False,
        }

    total_samples = 0
    rdkit_valid = 0
    heavy_exact = 0
    full_formula_valid = 0

    model.eval()
    for idx_m, rec in enumerate(eval_records):
        target_hv = np.asarray(rec["heavy_vec"], dtype=np.int64)
        samples = model.sample_with_budget_commit(
            target_heavy_vec=target_hv,
            h_count=int(rec["h_count"]),
            rdbe=float(rec["rdbe"]),
            fp_probs=np.asarray(rec["fp_probs"], dtype=np.float32),
            z_mol=np.asarray(rec["z_mol"], dtype=np.float32) if rec.get("has_z_mol") else None,
            scaffold_safe_blocks=rec.get("scaffold_blocks"),
            num_samples=samples_per_mol,
            sample_steps=sample_steps,
            temperature=1.0,
            seed=1000 + idx_m,
        )
        for sample in samples:
            total_samples += 1
            decoded = decode_safe(str(sample["safe_str"]))
            if decoded is None:
                continue
            san = sanitize_product_mol(
                decoded.mol,
                require_neutral=True,
                reject_anti_bredt=True,
                max_sa_score=max_sa_score,
            )
            if san is None:
                continue
            rdkit_valid += 1
            counts = mol_formula_counts(san.mol)
            target_counts: Mapping[str, int] = rec["counts"]
            same_heavy = {k: v for k, v in counts.items() if k != "H"} == {
                k: v for k, v in target_counts.items() if k != "H"
            }
            if same_heavy:
                heavy_exact += 1
            if counts == dict(target_counts):
                full_formula_valid += 1

    denom = float(max(total_samples, 1))
    val_rate = float(rdkit_valid) / denom
    hv_rate = float(heavy_exact) / denom
    yield_rate = float(full_formula_valid) / denom
    passed_val = val_rate >= float(pre_p6_validity_gate)
    passed_yield = yield_rate >= float(pre_p6_yield_gate)
    return {
        "num_molecules": len(eval_records),
        "total_samples": total_samples,
        "rdkit_validity_rate": val_rate,
        "heavy_atom_exact_rate": hv_rate,
        "exact_formula_valid_yield": yield_rate,
        "passed_validity_gate": passed_val,
        "passed_yield_gate": passed_yield,
        "recommend_ar_fallback": not (passed_val and passed_yield),
    }


def _evaluate_val_loss(
    model: SafeDiffusionDecoder | SafeAutoregressiveDecoder,
    loader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
) -> float:
    if len(loader) == 0:
        return 0.0
    model.eval()
    total_loss = 0.0
    steps = 0
    with torch.no_grad():
        for raw_batch in loader:
            batch = {k: v.to(device=device) for k, v in raw_batch.items()}
            loss, _metrics = model.compute_loss(
                token_ids=batch["token_ids"],
                valid_mask=batch["valid_mask"],
                formula_cond=batch["formula_cond"],
                fp_probs=batch["fp_probs"],
                z_mol=batch["z_mol"],
                scaffold_mask=batch["scaffold_mask"],
                has_fp=batch["has_fp"],
                has_z_mol=batch["has_z_mol"],
            )
            total_loss += float(loss.item())
            steps += 1
    return total_loss / float(max(steps, 1))


def _model_state_payload(
    model: SafeDiffusionDecoder | SafeAutoregressiveDecoder,
    cfg: SafeDiffusionTaskConfig,
    epoch: int,
    best_val_loss: float,
) -> dict[str, Any]:
    return {
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "model_state_dict": model.state_dict(),
        "model_config": cfg.model.model_dump(mode="json"),
        "train_config": cfg.train.model_dump(mode="json"),
    }


def run_train_diffusion(
    data_dir: str | Path,
    out_dir: str | Path,
    task_cfg: SafeDiffusionTaskConfig | None = None,
    structures_input: str | Path | None = None,
    world_model_cfg: WorldModelConfig | None = None,
    world_model_ckpt: str | Path | None = None,
    resume: str = "auto",
    init_ckpt: str | Path | None = None,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Train or spectrum-align 16.2M SAFE diffusion / AR decoder cleanly."""
    t0 = time.perf_counter()
    cfg = (
        SafeDiffusionTaskConfig(
            paths=PathsConfig(
                data_dir=Path(data_dir),
                out_dir=Path(out_dir),
                cache_dir=Path(out_dir) / "cache",
            )
        )
        if task_cfg is None
        else task_cfg
    )
    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    rng = np.random.default_rng(cfg.repro.seed)

    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    prep_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    export_vocab_json(out_path / "safe_vocab.json")

    molecules_df = pd.read_parquet(prep_path / "molecules.parquet")
    excl_df = (
        molecules_df[molecules_df["split"].astype(str).isin(_EVAL_OR_LOCKBOX_SPLITS)]
        if "split" in molecules_df.columns
        else molecules_df.iloc[0:0]
    )
    excl_iks = set(excl_df["metric_ik14"].astype(str).tolist()) if not excl_df.empty else set()
    excl_smiles = (
        excl_df["canonical_smiles"].astype(str).tolist()
        if not excl_df.empty and "canonical_smiles" in excl_df.columns
        else []
    )

    m_cfg = cfg.model
    t_cfg = cfg.train

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []

    if t_cfg.stage == "pretrain":
        if structures_input is not None:
            raw_struct_df = pd.read_parquet(structures_input)
        elif "split" in molecules_df.columns:
            raw_struct_df = molecules_df[molecules_df["split"].astype(str) == TRAIN_SPLIT]
        else:
            raw_struct_df = molecules_df

        purged_df = purge_diffusion_structures(
            raw_struct_df,
            exclude_ik14s=excl_iks,
            exclude_smiles=excl_smiles,
            max_tanimoto=0.70,
        )
        all_recs = _load_structure_records(
            purged_df,
            max_seq_len=m_cfg.max_seq_len,
            has_z_mol=False,
            limit=t_cfg.max_train_molecules,
        )
        if not all_recs:
            raise ValueError("Zero valid purified molecules remained for SAFE pretraining")
        n_val = min(max(len(all_recs) // 10, 1), 64) if len(all_recs) > 2 else 0
        val_records = all_recs[:n_val] if n_val > 0 else all_recs
        train_records = all_recs[n_val:] if n_val > 0 and len(all_recs) > n_val else all_recs
    else:
        # Stage == "align": pair molecule bags with frozen WorldModel (z_mol, fp_probs).
        spectra_df = pd.read_parquet(prep_path / "curated_spectra.parquet")
        ik_to_smi = {
            str(ik): str(smi)
            for ik, smi in zip(
                molecules_df["metric_ik14"].astype(str).tolist(),
                molecules_df["canonical_smiles"].astype(str).tolist(),
                strict=True,
            )
        }
        wm_cfg = WorldModelConfig() if world_model_cfg is None else world_model_cfg
        eff_wm_ckpt = (
            world_model_ckpt if world_model_ckpt is not None else t_cfg.world_model_checkpoint
        )
        world_model = _load_frozen_world_model(wm_cfg, eff_wm_ckpt, device)

        if "in_world_model_train" in spectra_df.columns:
            train_df = spectra_df[spectra_df["in_world_model_train"].astype(bool)].reset_index(
                drop=True
            )
        elif "split" in spectra_df.columns:
            train_df = spectra_df[spectra_df["split"].astype(str) == TRAIN_SPLIT].reset_index(
                drop=True
            )
        else:
            train_df = spectra_df

        if "eval_role" in spectra_df.columns:
            val_df = spectra_df[
                spectra_df["eval_role"].astype(str) == "val_class2_3_query"
            ].reset_index(drop=True)
        elif "split" in spectra_df.columns:
            val_df = spectra_df[
                spectra_df["split"].astype(str) == VAL_CLASS2_3_SPLIT
            ].reset_index(drop=True)
        else:
            val_df = spectra_df.iloc[0:0]

        curation_cfg = CurationConfig()
        train_ds = SpectrumBagDataset(
            spectra_df=train_df,
            curation_cfg=curation_cfg,
            is_training=False,
            s_max=t_cfg.s_max,
            single_spectrum_dropout_p=0.0,
            inst_dropout_p=0.0,
            base_peak_dropout_p=0.0,
            max_bag_shift_ppm=0.0,
            include_molecules=False,
            seed=cfg.repro.seed,
        )
        if len(train_ds) == 0:
            raise ValueError("Zero train spectrum bags available for SAFE alignment")
        z_tr, fp_tr = _extract_world_model_mol_conds(
            world_model, train_ds, device=device, batch_size=t_cfg.batch_size, s_max=t_cfg.s_max
        )
        tr_df = pd.DataFrame(
            [
                {"canonical_smiles": ik_to_smi.get(bag.metric_ik14, "")}
                for bag in train_ds.bags
            ]
        )
        train_records = _load_structure_records(
            tr_df,
            max_seq_len=m_cfg.max_seq_len,
            z_mols=z_tr,
            fp_probs=fp_tr,
            has_z_mol=True,
            limit=t_cfg.max_train_molecules,
        )

        val_ds = (
            SpectrumBagDataset(
                spectra_df=val_df,
                curation_cfg=curation_cfg,
                is_training=False,
                s_max=t_cfg.s_max,
                single_spectrum_dropout_p=0.0,
                inst_dropout_p=0.0,
                base_peak_dropout_p=0.0,
                max_bag_shift_ppm=0.0,
                include_molecules=False,
                seed=cfg.repro.seed,
            )
            if not val_df.empty
            else None
        )
        if val_ds is not None and len(val_ds) > 0:
            z_va, fp_va = _extract_world_model_mol_conds(
                world_model, val_ds, device=device, batch_size=t_cfg.batch_size, s_max=t_cfg.s_max
            )
            va_df = pd.DataFrame(
                [
                    {"canonical_smiles": ik_to_smi.get(bag.metric_ik14, "")}
                    for bag in val_ds.bags
                ]
            )
            val_records = _load_structure_records(
                va_df,
                max_seq_len=m_cfg.max_seq_len,
                z_mols=z_va,
                fp_probs=fp_va,
                has_z_mol=True,
                limit=t_cfg.val_eval_molecules,
            )
        if not val_records:
            val_records = train_records[: max(min(len(train_records), t_cfg.val_eval_molecules), 1)]

    model: SafeDiffusionDecoder | SafeAutoregressiveDecoder = (
        SafeAutoregressiveDecoder(m_cfg)
        if t_cfg.architecture == "autoregressive"
        else SafeDiffusionDecoder(m_cfg)
    ).to(device)

    eff_init = init_ckpt if init_ckpt is not None else t_cfg.init_from_checkpoint
    if eff_init is not None:
        init_p = Path(eff_init)
        if not init_p.is_file():
            raise FileNotFoundError(f"Init diffusion checkpoint not found: {init_p}")
        state_in = (
            load_file(str(init_p), device=str(device))
            if init_p.suffix == ".safetensors"
            else torch.load(init_p, map_location=device, weights_only=False)["model_state_dict"]
        )
        model.load_state_dict(state_in, strict=False)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg.lr),
        weight_decay=float(t_cfg.weight_decay),
        betas=(0.9, 0.95),
    )

    train_collate = functools.partial(
        _collate_safe_batch,
        d_mol=m_cfg.d_mol,
        scaffold_cond_prob=t_cfg.scaffold_cond_prob,
        fp_noise_std=t_cfg.fp_noise_std,
        fp_dropout_p=t_cfg.fp_dropout_p,
        is_training=True,
        rng=rng,
    )
    val_collate = functools.partial(
        _collate_safe_batch,
        d_mol=m_cfg.d_mol,
        scaffold_cond_prob=0.0,
        fp_noise_std=0.0,
        fp_dropout_p=0.0,
        is_training=False,
        rng=rng,
    )
    train_loader = DataLoader(
        _SafeMoleculeDataset(train_records),
        batch_size=max(min(t_cfg.batch_size, len(train_records)), 1),
        shuffle=True,
        num_workers=0,
        collate_fn=train_collate,
    )
    val_loader = DataLoader(
        _SafeMoleculeDataset(val_records),
        batch_size=max(min(t_cfg.batch_size, len(val_records)), 1),
        shuffle=False,
        num_workers=0,
        collate_fn=val_collate,
    )

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    last_ckpt_path = out_path / "last.pt"
    best_ckpt_path = out_path / "best.pt"
    best_st_path = out_path / "safe_diffusion_best.safetensors"

    resume_path: Path | None = None
    if resume == "auto" and last_ckpt_path.is_file():
        resume_path = last_ckpt_path
    elif resume not in ("auto", "none"):
        cand = Path(resume)
        if cand.is_file():
            resume_path = cand
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        _restore_rng_state(ckpt.get("rng_state"))

    amp_enabled, amp_dtype, use_scaler = _select_amp_config(t_cfg.precision, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    total_steps = max(t_cfg.epochs * max(len(train_loader), 1), 1)
    warmup_steps = int(round(t_cfg.warmup_ratio * float(total_steps)))

    epochs_ran = 0
    stale_epochs = 0
    last_save_ts = time.monotonic()
    last_train_loss = 0.0

    for epoch in range(start_epoch, t_cfg.epochs):
        model.train()
        ep_loss = 0.0
        ep_steps = 0
        for raw_batch in train_loader:
            lr_val = compute_lr_for_step(
                step=global_step,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                lr=t_cfg.lr,
                min_lr=t_cfg.min_lr,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_val

            batch = {k: v.to(device=device) for k, v in raw_batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                loss, _metrics = model.compute_loss(
                    token_ids=batch["token_ids"],
                    valid_mask=batch["valid_mask"],
                    formula_cond=batch["formula_cond"],
                    fp_probs=batch["fp_probs"],
                    z_mol=batch["z_mol"],
                    scaffold_mask=batch["scaffold_mask"],
                    has_fp=batch["has_fp"],
                    has_z_mol=batch["has_z_mol"],
                )
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.grad_clip_norm))
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.grad_clip_norm))
                optimizer.step()

            global_step += 1
            ep_loss += float(loss.item())
            ep_steps += 1
            if (time.monotonic() - last_save_ts) >= float(t_cfg.checkpoint_interval_minutes) * 60.0:
                save_atomic_checkpoint(
                    last_ckpt_path,
                    {
                        **_model_state_payload(model, cfg, epoch, best_val_loss),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "global_step": global_step,
                        "rng_state": _capture_rng_state(),
                    },
                )
                last_save_ts = time.monotonic()

        last_train_loss = ep_loss / float(max(ep_steps, 1))
        val_loss = _evaluate_val_loss(model, val_loader, device=device)
        epochs_ran += 1

        if val_loss <= best_val_loss or not best_ckpt_path.is_file():
            best_val_loss = min(best_val_loss, val_loss)
            stale_epochs = 0
            save_atomic_checkpoint(
                best_ckpt_path, _model_state_payload(model, cfg, epoch, best_val_loss)
            )
            save_file(model.state_dict(), str(best_st_path))
        else:
            stale_epochs += 1

        save_atomic_checkpoint(
            last_ckpt_path,
            {
                **_model_state_payload(model, cfg, epoch, best_val_loss),
                "optimizer_state_dict": optimizer.state_dict(),
                "global_step": global_step,
                "rng_state": _capture_rng_state(),
            },
        )
        if stale_epochs >= int(t_cfg.early_stop_patience):
            break

    if best_ckpt_path.is_file():
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"], strict=True)

    gate_eval_recs = val_records[: max(min(len(val_records), int(t_cfg.val_eval_molecules)), 1)]
    yield_gate = evaluate_safe_yield_gate(
        model=model,
        eval_records=gate_eval_recs,
        device=device,
        sample_steps=min(int(t_cfg.sample_steps), 16),
        samples_per_mol=int(t_cfg.val_samples_per_mol),
        pre_p6_yield_gate=float(t_cfg.pre_p6_yield_gate),
        pre_p6_validity_gate=float(t_cfg.pre_p6_validity_gate),
    )

    summary: dict[str, Any] = {
        "stage": t_cfg.stage,
        "architecture": t_cfg.architecture,
        "num_train_molecules": len(train_records),
        "num_val_molecules": len(val_records),
        "epochs_completed": start_epoch + epochs_ran,
        "global_steps": global_step,
        "last_train_loss": round(last_train_loss, 6),
        "best_val_loss": round(best_val_loss if math.isfinite(best_val_loss) else 0.0, 6),
        "yield_gate": yield_gate,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "artifacts": {
            "best_pt": str(best_ckpt_path),
            "best_safetensors": str(best_st_path),
            "safe_vocab_json": str(out_path / "safe_vocab.json"),
        },
    }
    (out_path / "diffusion_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


__all__ = [
    "evaluate_safe_yield_gate",
    "purge_diffusion_structures",
    "run_train_diffusion",
]
