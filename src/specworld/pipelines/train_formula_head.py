"""Train & calibrate the ~2.5M Stage 1 FormulaCrossAttentionHead over frozen WorldModel."""

from __future__ import annotations

import functools
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from specworld.chemistry.formula import format_hill_formula, parse_formula
from specworld.config import PathsConfig, seed_everything
from specworld.data.datasets import SpectrumBagDataset, collate_molecule_bags
from specworld.data.preprocess import preprocess_spectrum
from specworld.data.schema import CurationConfig
from specworld.data.splits import TRAIN_SPLIT
from specworld.models.formula_head import (
    FormulaCandidateBatchItem,
    FormulaCrossAttentionHead,
    FormulaHeadConfig,
    FormulaHeadTaskConfig,
    Stage1SpectrumInput,
    build_stage1_formula_candidates,
    collate_formula_examples,
    compute_formula_listwise_loss,
    fit_temperature,
)
from specworld.models.layers import WorldModelConfig
from specworld.models.world_model import UnifiedWorldModel
from specworld.pipelines.train_world_model import (
    compute_lr_for_step,
    save_atomic_checkpoint,
)


def compute_train_formula_log_priors(molecules_df: pd.DataFrame) -> dict[str, float]:
    """Compute Laplace-smoothed log formula priors strictly on split == 'train' molecules."""
    train_df = molecules_df[molecules_df["split"].astype(str) == TRAIN_SPLIT]
    counts: dict[str, int] = {}
    total = 0
    for smi in train_df["canonical_smiles"].astype(str).tolist():
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        raw_f = str(rdMolDescriptors.CalcMolFormula(mol))
        try:
            canon_f = format_hill_formula(parse_formula(raw_f))
        except ValueError:
            canon_f = raw_f
        if canon_f:
            counts[canon_f] = counts.get(canon_f, 0) + 1
            total += 1
    if total == 0:
        return {}
    denom = float(total + max(len(counts), 1))
    return {f: float(math.log(float(cnt + 1) / denom)) for f, cnt in counts.items()}


def load_db_formula_table(parquet_path: str | Path | None) -> list[tuple[str, float]] | None:
    """Load optional standalone database formula table (formula, exact_mass)."""
    if parquet_path is None:
        return None
    p = Path(parquet_path)
    if not p.is_file():
        raise FileNotFoundError(f"DB formula parquet not found: {p}")
    df = pd.read_parquet(p)
    return [
        (str(f), float(m))
        for f, m in zip(df["formula"].tolist(), df["exact_mass"].tolist(), strict=True)
    ]


def _load_frozen_world_model(
    wm_cfg: WorldModelConfig,
    ckpt_path: str | Path | None,
    device: torch.device,
) -> UnifiedWorldModel:
    model = UnifiedWorldModel(wm_cfg).to(device)
    if ckpt_path is not None:
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"WorldModel checkpoint not found: {p}")
        if p.suffix == ".safetensors":
            state = load_file(str(p), device=str(device))
        else:
            raw = torch.load(p, map_location=device, weights_only=False)
            state = raw.get("model_state_dict", raw)
        model.load_state_dict(state, strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def extract_frozen_bag_embeddings(
    world_model: UnifiedWorldModel,
    dataset: SpectrumBagDataset,
    device: torch.device,
    batch_size: int = 32,
    s_max: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen (z_mol, aux_preds) once per molecule bag under torch.no_grad."""
    if len(dataset) == 0:
        d_mol = int(world_model.cfg.d_model)
        d_aux = int(world_model.cfg.aux_dim)
        return (
            torch.zeros((0, d_mol), dtype=torch.float32),
            torch.zeros((0, d_aux), dtype=torch.float32),
        )

    collate_fn = functools.partial(collate_molecule_bags, s_max=s_max)
    loader = DataLoader(
        dataset,
        batch_size=max(batch_size, 1),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    z_chunks: list[torch.Tensor] = []
    aux_chunks: list[torch.Tensor] = []
    world_model.eval()
    with torch.no_grad():
        for raw_batch in loader:
            batch = {
                k: (v.to(device=device) if isinstance(v, torch.Tensor) else v)
                for k, v in raw_batch.items()
            }
            _, _, set_out = world_model.encode_spectra_bag(batch)
            z_chunks.append(set_out.z_mol.detach().cpu().float())
            aux_chunks.append(set_out.aux_preds.detach().cpu().float())
    return torch.cat(z_chunks, dim=0), torch.cat(aux_chunks, dim=0)


def _ik14_formula_map(molecules_df: pd.DataFrame) -> dict[str, str]:
    out: dict[str, str] = {}
    for ik, smi in zip(
        molecules_df["metric_ik14"].astype(str).tolist(),
        molecules_df["canonical_smiles"].astype(str).tolist(),
        strict=True,
    ):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        raw_f = str(rdMolDescriptors.CalcMolFormula(mol))
        try:
            canon_f = format_hill_formula(parse_formula(raw_f))
        except ValueError:
            canon_f = raw_f
        if canon_f:
            out[ik] = canon_f
    return out


def _build_examples_for_split(
    spectra_df: pd.DataFrame,
    bags: list[Any],
    z_mols: torch.Tensor,
    aux_preds: torch.Tensor,
    ik_to_formula: dict[str, str],
    formula_log_priors: dict[str, float],
    db_formula_set: list[tuple[str, float]] | None,
    head_cfg: FormulaHeadConfig,
    max_spectra_subformula: int,
    inject_true_if_missing: bool,
    curation_cfg: CurationConfig,
) -> list[FormulaCandidateBatchItem]:
    raw_mzs = spectra_df["ms2_mzs"].tolist()
    raw_ints = spectra_df["ms2_normalized_intensities"].tolist()
    prec_mzs = spectra_df["precursor_mz"].astype(np.float64).tolist()
    adducts = spectra_df["adduct"].astype(str).tolist()
    base_peaks = spectra_df["base_peak_intensity"].tolist()
    ppm_errs = (
        spectra_df["precursor_error_ppm"].tolist()
        if "precursor_error_ppm" in spectra_df.columns
        else [None] * len(spectra_df)
    )

    examples: list[FormulaCandidateBatchItem] = []
    for bag_i, bag in enumerate(bags):
        sp_inputs: list[Stage1SpectrumInput] = []
        for ri in bag.spectrum_indices:
            err_raw = ppm_errs[ri]
            err_val = (
                None
                if err_raw is None or (isinstance(err_raw, float) and math.isnan(err_raw))
                else float(err_raw)
            )
            proc = preprocess_spectrum(
                raw_mzs[ri],
                raw_ints[ri],
                precursor_mz=float(prec_mzs[ri]),
                precursor_error_ppm=err_val,
                cfg=curation_cfg,
                is_training=inject_true_if_missing,
            )
            bp_raw = base_peaks[ri]
            bp_val = (
                None
                if bp_raw is None or (isinstance(bp_raw, float) and math.isnan(bp_raw))
                else float(bp_raw)
            )
            iso_p1 = proc.peak_flags[:, 1] > 0.5
            iso_p2 = proc.peak_flags[:, 2] > 0.5
            sp_inputs.append(
                Stage1SpectrumInput(
                    precursor_mz=proc.precursor_mz,
                    adduct=adducts[ri],
                    peak_mzs=proc.mzs,
                    peak_ints=proc.intensities,
                    iso_flags=(iso_p1 | iso_p2),
                    iso_p2_flags=iso_p2,
                    base_peak_intensity=bp_val,
                    quality_weight=proc.quality_weight,
                )
            )

        item = build_stage1_formula_candidates(
            molecule_id=bag.molecule_id,
            metric_ik14=bag.metric_ik14,
            bag_spectra=sp_inputs,
            aux_preds_32=aux_preds[bag_i].numpy(),
            z_mol=z_mols[bag_i].numpy(),
            formula_log_priors=formula_log_priors,
            db_formula_set=db_formula_set,
            c_max=head_cfg.c_max,
            halogen_prob_threshold=head_cfg.halogen_prob_threshold,
            max_spectra_subformula=max_spectra_subformula,
            true_formula=ik_to_formula.get(bag.metric_ik14),
            inject_true_if_missing=inject_true_if_missing,
        )
        examples.append(item)
    return examples


def evaluate_formula_head(
    model: FormulaCrossAttentionHead,
    examples: list[FormulaCandidateBatchItem],
    device: torch.device,
    batch_size: int = 64,
) -> tuple[dict[str, float | int], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate NLL, overall recall@1/3/5, fluorinated recall@5, and return validation logits."""
    if not examples:
        empty_m: dict[str, float | int] = {
            "val_nll": 0.0,
            "val_enum_recall": 0.0,
            "val_top1_recall": 0.0,
            "val_top3_recall": 0.0,
            "val_top5_recall": 0.0,
            "val_fluorinated_count": 0,
            "val_fluorinated_top5_recall": 1.0,
        }
        return (
            empty_m,
            torch.zeros((0, 1), dtype=torch.float32),
            torch.zeros((0, 1), dtype=torch.bool),
            torch.zeros((0,), dtype=torch.int64),
        )

    c_pad_global = max(max(int(ex.cand_feats.shape[0]) for ex in examples), 1)
    model.eval()
    raw_padded_list: list[torch.Tensor] = []
    mask_padded_list: list[torch.Tensor] = []
    tgt_list: list[torch.Tensor] = []

    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    enum_hits = 0
    fl_total = 0
    fl_top5_hits = 0
    loss_sum = 0.0
    loss_denom = 0

    with torch.no_grad():
        for start in range(0, len(examples), max(batch_size, 1)):
            chunk = examples[start : start + max(batch_size, 1)]
            batch = collate_formula_examples(chunk)
            z_m = batch["z_mol"].to(device=device)
            aux = batch["aux_preds"].to(device=device)
            cf = batch["cand_feats"].to(device=device)
            cm = batch["cand_mask"].to(device=device)
            tgt = batch["target_idx"].to(device=device)

            out = model(z_mol=z_m, aux_preds=aux, cand_feats=cf, cand_mask=cm)
            valid_rows = (tgt >= 0) & cm.any(dim=-1)
            n_val = int(valid_rows.sum().item())
            if n_val > 0:
                l_b = compute_formula_listwise_loss(out.calibrated_logits, cm, tgt)
                loss_sum += float(l_b.item()) * n_val
                loss_denom += n_val

            cur_c = int(cm.shape[1])
            pad_cols = c_pad_global - cur_c
            if pad_cols > 0:
                raw_pad = torch.cat(
                    [
                        out.raw_scores.cpu(),
                        torch.zeros((len(chunk), pad_cols), dtype=torch.float32),
                    ],
                    dim=1,
                )
                mask_pad = torch.cat(
                    [cm.cpu(), torch.zeros((len(chunk), pad_cols), dtype=torch.bool)],
                    dim=1,
                )
            else:
                raw_pad = out.raw_scores.cpu()
                mask_pad = cm.cpu()
            raw_padded_list.append(raw_pad)
            mask_padded_list.append(mask_pad)
            tgt_list.append(tgt.cpu())

            probs_cpu = out.probs.cpu()
            for r_i, ex in enumerate(chunk):
                if ex.has_fluorine:
                    fl_total += 1
                if ex.target_idx < 0:
                    continue
                enum_hits += 1
                n_c = len(ex.formulas)
                order = torch.argsort(probs_cpu[r_i, :n_c], descending=True)
                rank = int((order == ex.target_idx).nonzero(as_tuple=False).item())
                if rank == 0:
                    top1_hits += 1
                if rank < 3:
                    top3_hits += 1
                if rank < 5:
                    top5_hits += 1
                    if ex.has_fluorine:
                        fl_top5_hits += 1

    n_all = float(len(examples))
    metrics: dict[str, float | int] = {
        "val_nll": float(loss_sum / max(loss_denom, 1)),
        "val_enum_recall": float(enum_hits / n_all),
        "val_top1_recall": float(top1_hits / n_all),
        "val_top3_recall": float(top3_hits / n_all),
        "val_top5_recall": float(top5_hits / n_all),
        "val_fluorinated_count": int(fl_total),
        "val_fluorinated_top5_recall": (
            float(fl_top5_hits / fl_total) if fl_total > 0 else 1.0
        ),
    }
    return (
        metrics,
        torch.cat(raw_padded_list, dim=0),
        torch.cat(mask_padded_list, dim=0),
        torch.cat(tgt_list, dim=0),
    )


def _build_head_optimizer(
    model: FormulaCrossAttentionHead,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    decay: list[torch.Tensor] = []
    no_decay: list[torch.Tensor] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "bias" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": float(weight_decay)},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(lr),
        betas=(0.9, 0.95),
    )


def run_train_formula_head(
    data_dir: str | Path,
    out_dir: str | Path,
    task_cfg: FormulaHeadTaskConfig | None = None,
    world_model_cfg: WorldModelConfig | None = None,
    world_model_ckpt: str | Path | None = None,
    resume: str = "auto",
    device_str: str | None = None,
) -> dict[str, Any]:
    """Train, calibrate, and gate the Stage 1 ~2.5M FormulaCrossAttentionHead."""
    t0 = time.perf_counter()
    cfg = (
        FormulaHeadTaskConfig(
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

    h_cfg = cfg.model
    t_cfg = cfg.train
    wm_cfg = WorldModelConfig() if world_model_cfg is None else world_model_cfg
    if wm_cfg.d_model != h_cfg.d_mol or wm_cfg.aux_dim != h_cfg.d_aux:
        raise ValueError(
            f"WorldModel dims ({wm_cfg.d_model}, {wm_cfg.aux_dim}) != "
            f"FormulaHeadConfig ({h_cfg.d_mol}, {h_cfg.d_aux})"
        )

    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = (
        torch.device(device_str)
        if device_str is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    spectra_df = pd.read_parquet(data_path / "curated_spectra.parquet")
    molecules_df = pd.read_parquet(data_path / "molecules.parquet")

    train_df = spectra_df[spectra_df["in_world_model_train"].astype(bool)].reset_index(drop=True)
    val_df = spectra_df[spectra_df["eval_role"].astype(str) == "val_class2_3_query"].reset_index(
        drop=True
    )
    if val_df.empty:
        fallback_roles = {"val_class1a_query", "val_class1b_query"}
        val_df = spectra_df[spectra_df["eval_role"].astype(str).isin(fallback_roles)].reset_index(
            drop=True
        )
    if train_df.empty:
        raise ValueError("No training spectra found for FormulaCrossAttentionHead")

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
    if t_cfg.max_train_bags is not None:
        train_ds.bags = train_ds.bags[: int(t_cfg.max_train_bags)]

    val_ds = SpectrumBagDataset(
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
    if t_cfg.max_val_bags is not None:
        val_ds.bags = val_ds.bags[: int(t_cfg.max_val_bags)]

    ckpt_ref = world_model_ckpt if world_model_ckpt is not None else t_cfg.world_model_checkpoint
    world_model = _load_frozen_world_model(wm_cfg, ckpt_ref, device=device)

    train_z, train_aux = extract_frozen_bag_embeddings(
        world_model, train_ds, device=device, batch_size=max(t_cfg.batch_size, 1), s_max=t_cfg.s_max
    )
    val_z, val_aux = extract_frozen_bag_embeddings(
        world_model, val_ds, device=device, batch_size=max(t_cfg.batch_size, 1), s_max=t_cfg.s_max
    )
    del world_model

    priors = compute_train_formula_log_priors(molecules_df)
    db_table = load_db_formula_table(t_cfg.db_formula_parquet)
    ik_to_formula = _ik14_formula_map(molecules_df)

    train_examples = _build_examples_for_split(
        spectra_df=train_df,
        bags=train_ds.bags,
        z_mols=train_z,
        aux_preds=train_aux,
        ik_to_formula=ik_to_formula,
        formula_log_priors=priors,
        db_formula_set=db_table,
        head_cfg=h_cfg,
        max_spectra_subformula=t_cfg.max_spectra_per_bag_subformula,
        inject_true_if_missing=True,
        curation_cfg=curation_cfg,
    )
    val_examples = _build_examples_for_split(
        spectra_df=val_df,
        bags=val_ds.bags,
        z_mols=val_z,
        aux_preds=val_aux,
        ik_to_formula=ik_to_formula,
        formula_log_priors=priors,
        db_formula_set=db_table,
        head_cfg=h_cfg,
        max_spectra_subformula=t_cfg.max_spectra_per_bag_subformula,
        inject_true_if_missing=False,
        curation_cfg=curation_cfg,
    )

    head = FormulaCrossAttentionHead(h_cfg).to(device)
    optimizer = _build_head_optimizer(head, lr=t_cfg.lr, weight_decay=t_cfg.weight_decay)

    latest_ckpt = out_path / "latest.pt"
    best_ckpt = out_path / "best.pt"
    best_safe = out_path / "formula_head_best.safetensors"

    start_epoch = 0
    global_step = 0
    best_val_nll = float("inf")
    patience_ctr = 0
    history: list[dict[str, Any]] = []

    resume_path: Path | None = None
    if resume == "auto" and latest_ckpt.is_file():
        resume_path = latest_ckpt
    elif resume not in ("auto", "none", ""):
        cand_r = Path(resume)
        if cand_r.is_file():
            resume_path = cand_r

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        head.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        best_val_nll = float(ckpt.get("best_val_nll", float("inf")))
        patience_ctr = int(ckpt.get("patience_ctr", 0))
        history = list(ckpt.get("history", []))

    use_amp = device.type == "cuda" and t_cfg.precision in ("bf16", "fp16")
    amp_dtype = (
        torch.bfloat16
        if (t_cfg.precision == "bf16" and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    steps_per_ep = max((len(train_examples) + t_cfg.batch_size - 1) // t_cfg.batch_size, 1)
    total_steps = max(t_cfg.epochs * steps_per_ep, 1)
    warmup_steps = int(round(t_cfg.warmup_ratio * float(total_steps)))
    rng = np.random.default_rng(cfg.repro.seed)

    for epoch in range(start_epoch, t_cfg.epochs):
        head.train()
        order = rng.permutation(len(train_examples)).tolist()
        ep_loss = 0.0
        ep_batches = 0

        for b_start in range(0, len(order), max(t_cfg.batch_size, 1)):
            b_idxs = order[b_start : b_start + max(t_cfg.batch_size, 1)]
            batch = collate_formula_examples([train_examples[i] for i in b_idxs])
            z_m = batch["z_mol"].to(device=device)
            aux = batch["aux_preds"].to(device=device)
            cf = batch["cand_feats"].to(device=device)
            cm = batch["cand_mask"].to(device=device)
            tgt = batch["target_idx"].to(device=device)

            cur_lr = compute_lr_for_step(
                global_step,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                lr=t_cfg.lr,
                min_lr=t_cfg.min_lr,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = head(z_mol=z_m, aux_preds=aux, cand_feats=cf, cand_mask=cm)
                loss = compute_formula_listwise_loss(out.calibrated_logits, cm, tgt)

            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), max_norm=float(t_cfg.grad_clip_norm))
            optimizer.step()
            global_step += 1
            ep_loss += float(loss.item())
            ep_batches += 1

        train_loss = ep_loss / max(ep_batches, 1)
        val_metrics, _, _, _ = evaluate_formula_head(
            head, val_examples, device=device, batch_size=max(t_cfg.batch_size, 1)
        )
        monitored = float(val_metrics["val_nll"]) if val_examples else train_loss
        improved = monitored < best_val_nll
        if improved:
            best_val_nll = monitored
            patience_ctr = 0
        else:
            patience_ctr += 1

        history.append(
            {
                "epoch": epoch + 1,
                "global_step": global_step,
                "train_nll": train_loss,
                **val_metrics,
            }
        )
        payload = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "model_state_dict": head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_nll": best_val_nll,
            "patience_ctr": patience_ctr,
            "history": history,
        }
        save_atomic_checkpoint(latest_ckpt, payload)
        if improved or not best_ckpt.is_file():
            save_atomic_checkpoint(best_ckpt, payload)
            tensors_cpu = {k: v.detach().cpu() for k, v in head.state_dict().items()}
            tmp_safe = best_safe.with_name(f"{best_safe.name}.tmp")
            save_file(tensors_cpu, str(tmp_safe))
            os.replace(tmp_safe, best_safe)

        if patience_ctr >= t_cfg.early_stop_patience:
            break

    # Load best checkpoint before optional post-hoc temperature calibration.
    if best_ckpt.is_file():
        best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
        head.load_state_dict(best_state["model_state_dict"], strict=True)

    final_val_metrics, raw_val, mask_val, tgt_val = evaluate_formula_head(
        head, val_examples, device=device, batch_size=max(t_cfg.batch_size, 1)
    )
    nll_before_cal = float(final_val_metrics["val_nll"])
    nll_after_cal = nll_before_cal
    if t_cfg.calibrate_temperature and val_examples:
        _, nll_before_cal, nll_after_cal = fit_temperature(
            head, raw_val.to(device), mask_val.to(device), tgt_val.to(device)
        )
        final_val_metrics["val_nll"] = nll_after_cal
        cal_payload = {
            "epoch": history[-1]["epoch"] if history else start_epoch,
            "global_step": global_step,
            "model_state_dict": head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_nll": nll_after_cal,
            "patience_ctr": patience_ctr,
            "history": history,
        }
        save_atomic_checkpoint(best_ckpt, cal_payload)
        tensors_cpu = {k: v.detach().cpu() for k, v in head.state_dict().items()}
        tmp_safe = best_safe.with_name(f"{best_safe.name}.tmp")
        save_file(tensors_cpu, str(tmp_safe))
        os.replace(tmp_safe, best_safe)

    recall5_ok = float(final_val_metrics["val_top5_recall"]) >= float(t_cfg.val_recall5_gate)
    fl_cnt = int(final_val_metrics["val_fluorinated_count"])
    fl_ok = True if fl_cnt == 0 else (
        float(final_val_metrics["val_fluorinated_top5_recall"])
        >= float(t_cfg.val_fluorinated_recall5_gate)
    )

    summary = {
        "parameter_count": head.parameter_count(),
        "device": str(device),
        "num_train_examples": len(train_examples),
        "num_val_examples": len(val_examples),
        "epochs_completed": history[-1]["epoch"] if history else start_epoch,
        "global_step": global_step,
        "temperature": head.temperature_value(),
        "val_nll_before_cal": nll_before_cal,
        "val_nll_after_cal": nll_after_cal,
        **final_val_metrics,
        "recall5_gate_passed": recall5_ok,
        "fluorinated_recall5_gate_passed": fl_ok,
        "history": history,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "artifacts": {
            "latest_checkpoint": str(latest_ckpt),
            "best_checkpoint": str(best_ckpt),
            "best_safetensors": str(best_safe),
        },
    }
    (out_path / "formula_head_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
