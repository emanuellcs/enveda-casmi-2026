"""Three-tier and strict Lockbox evaluator computing MRR@25, Recall@K, and 5-mix sensitivity."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from specworld.chemistry.adducts import TEST_CANONICAL_ADDUCTS, canonicalize_adduct_name
from specworld.chemistry.submission import score_mrr_at_k
from specworld.config import PathsConfig, seed_everything
from specworld.data.splits import (
    LOCKBOX_NP_SPLIT,
    LOCKBOX_TIMSTOF_SPLIT,
    VAL_CLASS1A_SPLIT,
    VAL_CLASS1B_SPLIT,
    VAL_CLASS2_3_SPLIT,
    SplitLeakageError,
)
from specworld.models.formula_head import FormulaHeadConfig
from specworld.models.layers import WorldModelConfig
from specworld.pipelines.train_reranker import (
    _candidates_from_bag_sample,
    extract_reranker_bags_from_prepared,
    load_reranker_bags,
)
from specworld.ranking.reranker import (
    MetaRerankerTaskConfig,
    RerankerBagSample,
    SlotAllocatorConfig,
    Stage3MetaReranker,
)
from specworld.ranking.slot_allocator import PRIOR_MIXES_5, AllocatedCandidate, allocate_top25_slots

LOCKBOX_SPLITS: frozenset[str] = frozenset({LOCKBOX_TIMSTOF_SPLIT, LOCKBOX_NP_SPLIT})
DEFAULT_EVAL_SPLITS: tuple[str, ...] = (
    VAL_CLASS1A_SPLIT,
    VAL_CLASS1B_SPLIT,
    VAL_CLASS2_3_SPLIT,
)


def _compute_subset_metrics(
    bags: Sequence[RerankerBagSample],
    allocs: Sequence[list[AllocatedCandidate]],
) -> dict[str, Any]:
    if not bags:
        return {
            "count": 0,
            "mrr25": 0.0,
            "recall_at_1": 0.0,
            "recall_at_5": 0.0,
            "recall_at_25": 0.0,
        }

    rrs: list[float] = []
    r1 = 0
    r5 = 0
    r25 = 0
    sol_rows: list[dict[str, str]] = []
    sub_rows: list[dict[str, str]] = []

    for idx, (bag, slots) in enumerate(zip(bags, allocs, strict=True)):
        sol_id = f"{bag.molecule_id}__{idx}"
        # Prefer first matching SMILES from candidate pool if known, else canonicalik14 check.
        true_smiles = bag.candidate_smiles[0] if bag.candidate_smiles else "CCO"
        for csmi, cik in zip(bag.candidate_smiles, bag.candidate_ik14s, strict=True):
            if cik == bag.metric_ik14:
                true_smiles = csmi
                break

        rank_hit: int | None = None
        for s in slots[:25]:
            if s.metric_ik14 == bag.metric_ik14:
                rank_hit = int(s.rank)
                break
        if rank_hit is not None:
            rrs.append(1.0 / float(rank_hit))
            if rank_hit == 1:
                r1 += 1
            if rank_hit <= 5:
                r5 += 1
            if rank_hit <= 25:
                r25 += 1
        else:
            rrs.append(0.0)

        # Verify against metric formula using actual SMILES only when true SMILES is in pool.
        if any(cik == bag.metric_ik14 for cik in bag.candidate_ik14s):
            sol_rows.append({"molecule_id": sol_id, "smiles": true_smiles})
            sub_rows.append(
                {
                    "molecule_id": sol_id,
                    "smiles": ";".join(s.canonical_smiles for s in slots[:25]),
                }
            )

    n = float(len(bags))
    exact_mrr = float(np.mean(rrs))
    metric_verified_mrr: float | None = None
    if sol_rows:
        metric_verified_mrr = score_mrr_at_k(
            pd.DataFrame(sol_rows),
            pd.DataFrame(sub_rows),
            max_rank=25,
        )

    return {
        "count": len(bags),
        "mrr25": exact_mrr,
        "metric_fn_mrr25_positive_pool": metric_verified_mrr,
        "recall_at_1": float(r1) / n,
        "recall_at_5": float(r5) / n,
        "recall_at_25": float(r25) / n,
    }


def run_evaluate_3tier(
    data_dir: str | Path,
    reranker_dir: str | Path,
    out_dir: str | Path,
    task_cfg: MetaRerankerTaskConfig | None = None,
    bags_input: str | Path | None = None,
    splits: Sequence[str] | None = None,
    allow_lockbox: bool = False,
    allocator_config_path: str | Path | None = None,
    world_model_cfg: WorldModelConfig | None = None,
    world_model_ckpt: str | Path | None = None,
    formula_head_cfg: FormulaHeadConfig | None = None,
    formula_head_ckpt: str | Path | None = None,
    diffusion_ckpt: str | Path | None = None,
    index_dir: str | Path | None = None,
    mmp_bank_path: str | Path | None = None,
    db_formula_parquet: str | Path | None = None,
    device_str: str = "cpu",
    max_bags: int | None = None,
) -> dict[str, Any]:
    """Evaluate 3-tier generalization, 10 test adducts, and 5-mix sensitivity."""
    t0 = time.perf_counter()
    requested_splits = tuple(DEFAULT_EVAL_SPLITS if splits is None else splits)
    if not allow_lockbox:
        locked = [s for s in requested_splits if str(s).lower() in LOCKBOX_SPLITS]
        if locked:
            raise SplitLeakageError(
                f"Lockbox evaluation on {locked!r} blocked unless allow_lockbox=True"
            )

    cfg = (
        MetaRerankerTaskConfig(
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

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if bags_input is not None:
        bags = load_reranker_bags(bags_input)
        if splits is not None:
            keep_s = set(requested_splits)
            bags = [b for b in bags if b.split in keep_s]
        if max_bags is not None:
            bags = bags[: int(max_bags)]
    else:
        bags = extract_reranker_bags_from_prepared(
            prepared_dir=data_dir,
            allowed_splits=requested_splits,
            world_model_cfg=world_model_cfg,
            world_model_ckpt=world_model_ckpt,
            formula_head_cfg=formula_head_cfg,
            formula_head_ckpt=formula_head_ckpt,
            diffusion_ckpt=diffusion_ckpt,
            index_dir=index_dir,
            mmp_bank_path=mmp_bank_path,
            db_formula_parquet=db_formula_parquet,
            device_str=device_str,
            max_bags=max_bags,
            top_k_stage2b=cfg.reranker.top_k_stage2b,
            enable_cycle_consistency=cfg.reranker.enable_cycle_consistency,
            allow_lockbox=allow_lockbox,
        )

    if not allow_lockbox:
        for b in bags:
            if str(b.split).lower() in LOCKBOX_SPLITS:
                raise SplitLeakageError(
                    f"Lockbox split {b.split!r} found in evaluation bags while allow_lockbox=False"
                )

    reranker = Stage3MetaReranker.load(reranker_dir, omp_num_threads=cfg.runtime.omp_num_threads)
    alloc_cfg = cfg.allocator
    eff_alloc_path = (
        Path(allocator_config_path)
        if allocator_config_path is not None
        else Path(reranker_dir).parent / "allocator_config.json"
    )
    if eff_alloc_path.is_file():
        alloc_cfg = SlotAllocatorConfig.model_validate(
            json.loads(eff_alloc_path.read_text(encoding="utf-8"))
        )

    allocs: list[list[AllocatedCandidate]] = []
    pred_rows: list[dict[str, Any]] = []
    for bag in bags:
        probs, _raw, p_none = reranker.predict_bag(
            bag.features,
            molecule_id=bag.molecule_id,
            use_oof_fold_if_present=True,
        )
        cands = _candidates_from_bag_sample(bag)
        fmap = {(bag.true_formula or ""): 1.0} if bag.true_formula else None
        slots = allocate_top25_slots(
            candidates=cands,
            reranker_probs=probs,
            cfg=alloc_cfg,
            formula_probs=fmap,
            p_none_listnet=p_none,
        )
        allocs.append(slots)

        hit_rank = 0
        for s in slots[:25]:
            if s.metric_ik14 == bag.metric_ik14:
                hit_rank = int(s.rank)
                break
        pred_rows.append(
            {
                "molecule_id": bag.molecule_id,
                "metric_ik14": bag.metric_ik14,
                "split": bag.split,
                "novelty_class": bag.novelty_class,
                "hit_rank": hit_rank,
                "rr25": (1.0 / float(hit_rank)) if hit_rank > 0 else 0.0,
                "smiles_joined": ";".join(s.canonical_smiles for s in slots[:25]),
            }
        )

    overall = _compute_subset_metrics(bags, allocs)

    by_split: dict[str, Any] = {}
    split_groups: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(bags):
        split_groups[b.split].append(i)
    for sp_name, idxs in sorted(split_groups.items()):
        by_split[sp_name] = _compute_subset_metrics(
            [bags[i] for i in idxs], [allocs[i] for i in idxs]
        )

    by_class: dict[str, Any] = {}
    for cls_id in (1, 2, 3):
        idxs = [i for i, b in enumerate(bags) if b.novelty_class == cls_id]
        by_class[f"class_{cls_id}"] = _compute_subset_metrics(
            [bags[i] for i in idxs], [allocs[i] for i in idxs]
        )

    # Compute 5-mix sensitivity using class means.
    mix_scores: dict[str, float] = {}
    for mix_name, weights in PRIOR_MIXES_5.items():
        w_sum = 0.0
        w_act = 0.0
        for w_idx, cls_id in enumerate((1, 2, 3)):
            cls_stats = by_class[f"class_{cls_id}"]
            if cls_stats["count"] > 0:
                w_sum += weights[w_idx] * float(cls_stats["mrr25"])
                w_act += weights[w_idx]
        mix_scores[mix_name] = (w_sum / w_act) if w_act > 0.0 else float(overall["mrr25"])

    adduct_groups: dict[str, list[int]] = defaultdict(list)
    for i, b in enumerate(bags):
        for raw_add in b.adducts:
            c_add = canonicalize_adduct_name(raw_add)
            adduct_groups[c_add].append(i)
    per_adduct: dict[str, Any] = {}
    all_adduct_keys = list(TEST_CANONICAL_ADDUCTS) + [
        a for a in sorted(adduct_groups.keys()) if a not in TEST_CANONICAL_ADDUCTS
    ]
    for a_key in all_adduct_keys:
        idxs = adduct_groups.get(a_key, [])
        if idxs:
            per_adduct[a_key] = _compute_subset_metrics(
                [bags[i] for i in idxs], [allocs[i] for i in idxs]
            )

    fl_idxs = [i for i, b in enumerate(bags) if b.has_fluorine]
    tims_idxs = [i for i, b in enumerate(bags) if b.is_timstof]
    fluorinated_metrics = _compute_subset_metrics(
        [bags[i] for i in fl_idxs], [allocs[i] for i in fl_idxs]
    )
    timstof_metrics = _compute_subset_metrics(
        [bags[i] for i in tims_idxs], [allocs[i] for i in tims_idxs]
    )

    pd.DataFrame(pred_rows).to_parquet(out_path / "eval_predictions.parquet", index=False)

    report = {
        "allow_lockbox": bool(allow_lockbox),
        "requested_splits": list(requested_splits),
        "overall": overall,
        "by_split": by_split,
        "by_novelty_class": by_class,
        "prior_mixes_5": mix_scores,
        "worst_case_5mix_mrr25": min(mix_scores.values()) if mix_scores else 0.0,
        "per_adduct": per_adduct,
        "fluorinated": fluorinated_metrics,
        "timstof": timstof_metrics,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (out_path / "eval_3tier_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
