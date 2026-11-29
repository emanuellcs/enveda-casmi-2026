"""Stage A & B UnifiedWorldModel training loop with Drive-safe atomic resume checkpoints."""

from __future__ import annotations

import functools
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from specworld.chemistry.adducts import get_adduct_id
from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.chemistry.fingerprints import (
    FP_TOTAL_BITS,
    compute_fingerprint_4096_from_mol,
    unpack_fingerprint,
)
from specworld.config import PathsConfig, seed_everything
from specworld.data.datasets import MoleculeCacheLMDB, SpectrumBagDataset, collate_molecule_bags
from specworld.data.hard_negatives import BioCoreIsomerQueue, MassBucketBatchSampler
from specworld.data.schema import ENVEDA_180_LIB
from specworld.models.layers import WorldModelTaskConfig, WorldModelTrainConfig
from specworld.models.world_model import UnifiedWorldModel


def compute_inverse_sqrt_adduct_weights(spectra_df: pd.DataFrame) -> dict[int, float]:
    """Compute Stage B inverse square-root adduct weights capped and normalized to mean 1.0."""
    counts: dict[int, int] = {}
    for raw_add in spectra_df["adduct"].astype(str).tolist():
        aid = get_adduct_id(raw_add)
        counts[aid] = counts.get(aid, 0) + 1
    if not counts:
        return {}
    max_cnt = max(counts.values())
    raw_w = {aid: math.sqrt(float(max_cnt) / float(max(cnt, 1))) for aid, cnt in counts.items()}
    mean_w = sum(raw_w.values()) / float(len(raw_w))
    return {aid: min(5.0, val / max(mean_w, 1.0e-8)) for aid, val in raw_w.items()}


def apply_stage_b_sampling(
    train_spectra_df: pd.DataFrame,
    replay_ratio: float | None,
    seed: int = 42,
) -> pd.DataFrame:
    """Filter Stage B training data to NP libraries plus optional enveda-180 replay fraction."""
    if replay_ratio is None:
        return train_spectra_df
    is_180 = train_spectra_df["ingest_lib"].astype(str) == ENVEDA_180_LIB
    np_df = train_spectra_df[~is_180]
    e180_df = train_spectra_df[is_180]
    if np_df.empty or e180_df.empty:
        return train_spectra_df

    target_rows = int(round(max(float(replay_ratio), 0.0) * float(len(np_df))))
    if target_rows <= 0:
        return np_df.reset_index(drop=True)
    if target_rows >= len(e180_df):
        return train_spectra_df.reset_index(drop=True)

    # Sample whole molecule bags cleanly from enveda-180 up to target_rows.
    rng = np.random.default_rng(seed)
    ik_counts = e180_df["metric_ik14"].astype(str).value_counts()
    iks = ik_counts.index.to_numpy()
    perm = rng.permutation(len(iks))
    keep_iks: list[str] = []
    acc = 0
    for pos in perm.tolist():
        ik = str(iks[pos])
        keep_iks.append(ik)
        acc += int(ik_counts[ik])
        if acc >= target_rows:
            break
    kept_180 = e180_df[e180_df["metric_ik14"].astype(str).isin(set(keep_iks))]
    return pd.concat([np_df, kept_180], ignore_index=True)


def build_optimizer(
    model: UnifiedWorldModel,
    lr: float = 3.0e-4,
    weight_decay: float = 0.05,
) -> torch.optim.AdamW:
    """Construct AdamW with weight decay only on >=2D non-EMA trainable tensors."""
    decay_params: list[torch.Tensor] = []
    no_decay_params: list[torch.Tensor] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or "emb" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": float(weight_decay)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=float(lr),
        betas=(0.9, 0.95),
    )


def compute_lr_for_step(
    step: int,
    total_steps: int,
    warmup_steps: int,
    lr: float,
    min_lr: float,
) -> float:
    """Compute linear warmup + cosine decay learning rate."""
    if total_steps <= 0:
        return lr
    if step < warmup_steps and warmup_steps > 0:
        return float(lr) * float(step + 1) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    progress = min(max(float(step - warmup_steps) / float(denom), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr) + (float(lr) - float(min_lr)) * cosine


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any] | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_atomic_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    """Write checkpoint via temporary file + os.replace so preemption never corrupts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _compute_bag_formulas_masses_and_priors(
    bags: list[Any],
    ik_to_smi: dict[str, str],
    cache_lmdb: MoleculeCacheLMDB | None,
) -> tuple[list[str], list[float], torch.Tensor]:
    formulas: list[str] = []
    masses: list[float] = []
    bit_counts = np.zeros((FP_TOTAL_BITS,), dtype=np.float64)
    seen_priors: set[str] = set()

    for bag in bags:
        ik = str(bag.metric_ik14)
        smi = ik_to_smi.get(ik, "")
        rec = cache_lmdb.get(ik) if cache_lmdb is not None else None
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None and rec is not None:
            mol = Chem.MolFromSmiles(rec.canonical_smiles)
        if mol is None and smi:
            canon = canonicalize_mol_2d(smi)
            if canon is not None:
                mol = canon.mol

        if mol is not None:
            formulas.append(str(rdMolDescriptors.CalcMolFormula(mol)))
            mass_val = (
                float(rec.exact_neutral_mass)
                if rec is not None
                else float(rdMolDescriptors.CalcExactMolWt(mol))
            )
            masses.append(mass_val)
            if ik not in seen_priors:
                if rec is not None:
                    bits = unpack_fingerprint(rec.fp_packed).astype(np.float64)
                else:
                    bits = compute_fingerprint_4096_from_mol(mol).astype(np.float64)
                bit_counts += bits
                seen_priors.add(ik)
        else:
            formulas.append("C0")
            masses.append(float(rec.exact_neutral_mass) if rec is not None else 0.0)

    n_seen = max(len(seen_priors), 1)
    pi_d = torch.from_numpy((bit_counts / float(n_seen)).astype(np.float32))
    return formulas, masses, pi_d


def _move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device=device, non_blocking=(device.type == "cuda"))
        else:
            out[k] = v
    return out


def _select_amp_config(
    precision: str,
    device: torch.device,
) -> tuple[bool, torch.dtype, bool]:
    if device.type != "cuda" or precision == "fp32":
        return False, torch.float32, False
    if precision == "bf16":
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False
        return True, torch.float16, True
    if precision == "fp16":
        return True, torch.float16, True
    return False, torch.float32, False


def _filter_spectra_for_mol_limit(
    df: pd.DataFrame,
    v_max: int,
    ik_to_smi: dict[str, str],
) -> pd.DataFrame:
    allowed_iks: set[str] = set()
    for ik in df["metric_ik14"].astype(str).unique().tolist():
        smi = ik_to_smi.get(ik, "")
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is not None and 0 < mol.GetNumAtoms() <= v_max:
            allowed_iks.add(ik)
    return df[df["metric_ik14"].astype(str).isin(allowed_iks)].reset_index(drop=True)


def run_train_world_model(
    data_dir: str | Path,
    out_dir: str | Path,
    task_cfg: WorldModelTaskConfig | None = None,
    resume: str = "auto",
    init_ckpt: str | Path | None = None,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Train or resume UnifiedWorldModel (Stage A / Stage B) and save atomic checkpoints."""
    t0 = time.perf_counter()
    cfg = (
        WorldModelTaskConfig(
            paths=PathsConfig(
                data_dir=Path(data_dir),
                out_dir=Path(out_dir),
                cache_dir=Path(out_dir) / "cache",
            )
        )
        if task_cfg is None
        else task_cfg
    )

    m_cfg = cfg.model
    t_cfg: WorldModelTrainConfig = cfg.train
    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)

    data_path = Path(data_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    spectra_df = pd.read_parquet(data_path / "curated_spectra.parquet")
    molecules_df = pd.read_parquet(data_path / "molecules.parquet")
    lmdb_path = data_path / "molecule_cache.lmdb"
    cache_lmdb = MoleculeCacheLMDB(lmdb_path) if lmdb_path.exists() else None

    try:
        ik_to_smi = dict(
            zip(
                molecules_df["metric_ik14"].astype(str),
                molecules_df["canonical_smiles"].astype(str),
                strict=True,
            )
        )
        train_mask = spectra_df["in_world_model_train"].astype(bool)
        train_df = spectra_df[train_mask].reset_index(drop=True)
        train_df = _filter_spectra_for_mol_limit(train_df, v_max=t_cfg.v_max, ik_to_smi=ik_to_smi)
        if t_cfg.stage == "stage_b":
            train_df = apply_stage_b_sampling(
                train_df, replay_ratio=t_cfg.enveda_180_replay_ratio, seed=cfg.repro.seed
            )
        if train_df.empty:
            raise ValueError("No eligible molecules/spectra found in train split")

        val_roles = {"val_class2_3_query", "val_class1a_query"}
        val_df = spectra_df[spectra_df["eval_role"].astype(str).isin(val_roles)].reset_index(
            drop=True
        )
        val_df = _filter_spectra_for_mol_limit(val_df, v_max=t_cfg.v_max, ik_to_smi=ik_to_smi)

        add_weights = (
            compute_inverse_sqrt_adduct_weights(train_df)
            if t_cfg.inverse_sqrt_adduct_weight
            else None
        )
        train_ds = SpectrumBagDataset(
            spectra_df=train_df,
            cache_lmdb=cache_lmdb,
            is_training=True,
            s_max=t_cfg.s_max,
            single_spectrum_dropout_p=t_cfg.single_spectrum_dropout_p,
            inst_dropout_p=t_cfg.inst_dropout_p,
            base_peak_dropout_p=t_cfg.base_peak_dropout_p,
            max_bag_shift_ppm=t_cfg.max_bag_shift_ppm,
            adduct_weights=add_weights,
            include_molecules=True,
            k_max=t_cfg.k_max,
            seed=cfg.repro.seed,
        )
        train_formulas, train_masses, pi_d = _compute_bag_formulas_masses_and_priors(
            train_ds.bags, ik_to_smi=ik_to_smi, cache_lmdb=cache_lmdb
        )
        eff_batch = min(t_cfg.batch_size_mol, len(train_ds))
        train_sampler = MassBucketBatchSampler(
            metric_ik14s=[b.metric_ik14 for b in train_ds.bags],
            formulas=train_formulas,
            neutral_masses=train_masses,
            batch_size=max(eff_batch, 1),
            bucket_min=t_cfg.bucket_min,
            bucket_max=t_cfg.bucket_max,
            mass_ppm_tol=t_cfg.mass_ppm_tol,
            drop_last=len(train_ds) >= eff_batch and eff_batch > 1,
            seed=cfg.repro.seed,
        )

        val_ds: SpectrumBagDataset | None = None
        if not val_df.empty:
            val_ds = SpectrumBagDataset(
                spectra_df=val_df,
                cache_lmdb=cache_lmdb,
                is_training=False,
                s_max=t_cfg.s_max,
                single_spectrum_dropout_p=0.0,
                inst_dropout_p=0.0,
                base_peak_dropout_p=0.0,
                max_bag_shift_ppm=0.0,
                include_molecules=True,
                k_max=t_cfg.k_max,
                seed=cfg.repro.seed,
            )

        if device_str is not None:
            device = torch.device(device_str)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        base_model = UnifiedWorldModel(m_cfg).to(device)
        base_model.set_fp_bit_priors(pi_d)

        init_path_str = str(init_ckpt) if init_ckpt is not None else t_cfg.init_from_checkpoint
        latest_ckpt = out_path / "latest.pt"
        resume_path: Path | None = None
        if resume == "auto" and latest_ckpt.is_file():
            resume_path = latest_ckpt
        elif resume not in ("auto", "none", ""):
            cand_p = Path(resume)
            if cand_p.is_file():
                resume_path = cand_p

        if resume_path is None and init_path_str:
            init_p = Path(init_path_str)
            if not init_p.is_file():
                raise FileNotFoundError(f"init_from_checkpoint not found: {init_p}")
            ckpt_init = torch.load(init_p, map_location=device, weights_only=False)
            state_init = ckpt_init.get("model_state_dict", ckpt_init)
            base_model.load_state_dict(state_init, strict=True)

        optimizer = build_optimizer(base_model, lr=t_cfg.lr, weight_decay=t_cfg.weight_decay)
        use_amp, amp_dtype, use_scaler = _select_amp_config(t_cfg.precision, device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        start_epoch = 0
        global_step = 0
        best_val_loss = float("inf")
        patience_ctr = 0
        history: list[dict[str, Any]] = []

        if resume_path is not None:
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            base_model.load_state_dict(ckpt["model_state_dict"], strict=True)
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scaler_state_dict" in ckpt and use_scaler:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = int(ckpt.get("epoch", 0))
            global_step = int(ckpt.get("global_step", 0))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            patience_ctr = int(ckpt.get("patience_ctr", 0))
            history = list(ckpt.get("history", []))
            _restore_rng_state(ckpt.get("rng_state"))

        run_model: Any = base_model
        if t_cfg.compile_model and device.type == "cuda" and hasattr(torch, "compile"):
            run_model = torch.compile(base_model)

        collate_fn = functools.partial(
            collate_molecule_bags,
            s_max=t_cfg.s_max,
            v_max=t_cfg.v_max,
            e_max=t_cfg.e_max,
            k_max=t_cfg.k_max,
        )
        num_workers = t_cfg.num_workers if device.type == "cuda" else 0
        queue = (
            BioCoreIsomerQueue(
                capacity=t_cfg.queue_capacity,
                embed_dim=m_cfg.d_model,
                device=device,
            )
            if t_cfg.use_biocore_queue
            else None
        )

        steps_per_epoch = max(len(train_sampler), 1)
        if t_cfg.max_steps_per_epoch is not None:
            steps_per_epoch = min(steps_per_epoch, int(t_cfg.max_steps_per_epoch))
        opt_steps_per_epoch = max(steps_per_epoch // max(t_cfg.grad_accum_steps, 1), 1)
        total_opt_steps = max(t_cfg.epochs * opt_steps_per_epoch, 1)
        warmup_steps = int(round(t_cfg.warmup_ratio * float(total_opt_steps)))

        last_ckpt_time = time.monotonic()
        best_ckpt_path = out_path / "best.pt"
        best_safe_path = out_path / "world_model_best.safetensors"

        for epoch in range(start_epoch, t_cfg.epochs):
            train_ds.set_epoch(epoch)
            train_sampler.set_epoch(epoch)
            loader = DataLoader(
                train_ds,
                batch_sampler=train_sampler,
                num_workers=num_workers,
                collate_fn=collate_fn,
                pin_memory=(device.type == "cuda"),
            )

            base_model.train()
            optimizer.zero_grad(set_to_none=True)
            ep_metrics: dict[str, float] = {}
            ep_batches = 0

            for batch_idx, raw_batch in enumerate(loader):
                if (
                    t_cfg.max_steps_per_epoch is not None
                    and batch_idx >= t_cfg.max_steps_per_epoch
                ):
                    break
                batch = _move_batch_to_device(raw_batch, device=device)

                q_z: torch.Tensor | None = None
                q_mask: torch.Tensor | None = None
                if queue is not None:
                    q_z, q_mask = queue.query_hard_negatives(
                        batch["neutral_mass"],
                        batch["metric_ik14"],
                        ppm_tol=t_cfg.mass_ppm_tol,
                        max_per_mol=t_cfg.queue_max_per_mol,
                    )

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    out = run_model.compute_losses(batch, queue_z=q_z, queue_mask=q_mask)
                    loss_scaled = out.total_loss / float(max(t_cfg.grad_accum_steps, 1))

                if use_scaler:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                is_accum_boundary = ((batch_idx + 1) % max(t_cfg.grad_accum_steps, 1) == 0) or (
                    (batch_idx + 1) == steps_per_epoch
                )
                if is_accum_boundary:
                    cur_lr = compute_lr_for_step(
                        global_step,
                        total_steps=total_opt_steps,
                        warmup_steps=warmup_steps,
                        lr=t_cfg.lr,
                        min_lr=t_cfg.min_lr,
                    )
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr

                    if use_scaler:
                        scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(
                        [p for p in base_model.parameters() if p.requires_grad],
                        max_norm=float(t_cfg.grad_clip_norm),
                    )
                    if use_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    base_model.update_ema()
                    global_step += 1

                if queue is not None:
                    queue.enqueue(out.z_graph.detach(), batch["neutral_mass"], batch["metric_ik14"])

                for k, v in out.metrics.items():
                    ep_metrics[k] = ep_metrics.get(k, 0.0) + float(v)
                ep_batches += 1

                elapsed_min = (time.monotonic() - last_ckpt_time) / 60.0
                if (
                    t_cfg.checkpoint_interval_minutes > 0.0
                    and elapsed_min >= t_cfg.checkpoint_interval_minutes
                ):
                    save_atomic_checkpoint(
                        latest_ckpt,
                        {
                            "epoch": epoch,
                            "global_step": global_step,
                            "model_state_dict": base_model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                            "best_val_loss": best_val_loss,
                            "patience_ctr": patience_ctr,
                            "history": history,
                            "rng_state": _capture_rng_state(),
                        },
                    )
                    last_ckpt_time = time.monotonic()

            train_avg = {k: v / max(ep_batches, 1) for k, v in ep_metrics.items()}

            val_avg: dict[str, float] = {}
            if val_ds is not None:
                base_model.eval()
                val_loader = DataLoader(
                    val_ds,
                    batch_size=max(min(t_cfg.batch_size_mol, len(val_ds)), 1),
                    shuffle=False,
                    num_workers=num_workers,
                    collate_fn=collate_fn,
                )
                val_sum: dict[str, float] = {}
                val_batches = 0
                with torch.no_grad():
                    for raw_vb in val_loader:
                        vb = _move_batch_to_device(raw_vb, device=device)
                        with torch.amp.autocast(
                            device_type=device.type,
                            dtype=amp_dtype,
                            enabled=use_amp,
                        ):
                            v_out = base_model.compute_losses(vb)
                        for k, v in v_out.metrics.items():
                            val_sum[k] = val_sum.get(k, 0.0) + float(v)
                        val_batches += 1
                val_avg = {f"val_{k}": v / max(val_batches, 1) for k, v in val_sum.items()}

            monitored = float(val_avg.get("val_total_loss", train_avg.get("total_loss", 0.0)))
            improved = monitored < best_val_loss
            if improved:
                best_val_loss = monitored
                patience_ctr = 0
            else:
                patience_ctr += 1

            epoch_rec = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "train": train_avg,
                "val": val_avg,
                "best_val_loss": best_val_loss,
            }
            history.append(epoch_rec)

            ckpt_payload = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "model_state_dict": base_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                "best_val_loss": best_val_loss,
                "patience_ctr": patience_ctr,
                "history": history,
                "rng_state": _capture_rng_state(),
            }
            save_atomic_checkpoint(latest_ckpt, ckpt_payload)
            last_ckpt_time = time.monotonic()

            if improved or not best_ckpt_path.is_file():
                save_atomic_checkpoint(best_ckpt_path, ckpt_payload)
                tensors_cpu = {k: v.detach().cpu() for k, v in base_model.state_dict().items()}
                tmp_safe = best_safe_path.with_name(f"{best_safe_path.name}.tmp")
                save_file(tensors_cpu, str(tmp_safe))
                os.replace(tmp_safe, best_safe_path)

            if patience_ctr >= t_cfg.early_stop_patience:
                break

        summary = {
            "stage": t_cfg.stage,
            "device": str(device),
            "precision": t_cfg.precision,
            "param_breakdown": base_model.parameter_breakdown(),
            "num_train_bags": len(train_ds),
            "num_val_bags": len(val_ds) if val_ds is not None else 0,
            "epochs_completed": history[-1]["epoch"] if history else start_epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
            "history": history,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "artifacts": {
                "latest_checkpoint": str(latest_ckpt),
                "best_checkpoint": str(best_ckpt_path),
                "best_safetensors": str(best_safe_path),
            },
        }
        (out_path / "train_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary
    finally:
        if cache_lmdb is not None:
            cache_lmdb.close()
