"""Hierarchical Top-25 slot allocation, minimax tail hedging, and submission padding."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.ranking.features import SENTINEL_ENGINE_A, UnifiedCandidate
from specworld.ranking.reranker import RerankerBagSample, SlotAllocatorConfig

PRIOR_MIXES_5: dict[str, tuple[float, float, float]] = {
    "spectrum_heavy": (0.60, 0.25, 0.15),
    "balanced": (0.35, 0.40, 0.25),
    "novelty_heavy": (0.15, 0.40, 0.45),
    "database_heavy": (0.20, 0.60, 0.20),
    "class3_extreme": (0.10, 0.30, 0.60),
}

_DIVERSE_PADDING_SMILES: tuple[str, ...] = (
    "CCO",
    "CC(=O)O",
    "c1ccccc1",
    "CC(=O)N",
    "CCCC(=O)O",
    "c1ccncc1",
    "CC1CCCCC1",
    "Cc1ccc(O)cc1",
    "CC(=O)c1ccccc1",
    "O=C(O)c1ccccc1",
    "CCc1ccccc1",
    "COc1ccccc1",
    "Nc1ccccc1",
    "CC1CCC(C)CC1",
    "c1ccc2ccccc2c1",
    "O=C1CCCC1",
    "O=C1CCCCC1",
    "CC(C)CC(=O)O",
    "CC1=CC(=O)CCC1",
    "Oc1ccc2ccccc2c1",
    "COc1ccc(C=O)cc1",
    "O=C(O)CCc1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "COc1ccc(O)c(OC)c1",
    "O=c1oc2ccccc2cc1O",
)


@dataclass(frozen=True)
class AllocatedCandidate:
    """Single slot assignment in the Top-25 CASMI submission list."""

    rank: int
    metric_ik14: str
    canonical_smiles: str
    formula: str
    posterior_prob: float
    raw_reranker_prob: float
    route_origin: str


def _sigmoid(x: float) -> float:
    x_c = min(max(float(x), -30.0), 30.0)
    return float(1.0 / (1.0 + math.exp(-x_c)))


def compute_hierarchical_posteriors(
    candidates: Sequence[UnifiedCandidate],
    reranker_probs: np.ndarray,
    formula_probs: Mapping[str, float] | None = None,
    p_none_listnet: float = 0.2,
    novelty_priors: tuple[float, float, float] = (0.35, 0.40, 0.25),
) -> np.ndarray:
    """Combine P(F | X_u), bag-conditioned P(route | X_u, F), and Stage 3 score."""
    n = len(candidates)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)

    p1, p2, p3 = novelty_priors
    fmap = formula_probs or {}

    max_lib_ent = max(
        (c.lib_max_ent for c in candidates if c.route_in_engine_a),
        default=SENTINEL_ENGINE_A,
    )
    has_a = max_lib_ent > SENTINEL_ENGINE_A
    # Strong spectral library hits shift effective bag posterior toward Class 1.
    a_boost = _sigmoid((max_lib_ent - 0.65) * 7.0) if has_a else 0.05
    absent_shift = min(max(float(p_none_listnet), 0.0), 1.0)

    w1 = max(p1 * (0.2 + 2.5 * a_boost) * (1.1 - 0.5 * absent_shift), 1.0e-3)
    w2 = max(p2 * (1.0 + 0.3 * absent_shift), 1.0e-3)
    w3 = max(p3 * (0.9 + 0.6 * absent_shift), 1.0e-3)
    w_tot = w1 + w2 + w3
    w1, w2, w3 = w1 / w_tot, w2 / w_tot, w3 / w_tot

    raw_scores = np.zeros((n,), dtype=np.float64)
    for i, cand in enumerate(candidates):
        p_f = max(float(fmap.get(cand.formula, cand.stage1_formula_prob)), 1.0e-4)
        s_local = max(float(reranker_probs[i]), 1.0e-6)
        route_w = 0.0
        if cand.route_in_engine_a:
            route_w = max(route_w, w1 * (1.0 + 0.25 * float(cand.lib_timstof_hit > 0.5)))
        if cand.route_in_engine_b:
            route_w = max(route_w, w2)
        if cand.route_in_engine_c1 or cand.route_in_engine_c2:
            route_w = max(route_w, w3)
        if route_w <= 0.0:
            route_w = min(w2, w3)
        raw_scores[i] = p_f * route_w * s_local

    tot = float(np.sum(raw_scores))
    if tot <= 1.0e-15:
        return np.full((n,), 1.0 / float(n), dtype=np.float64)
    return raw_scores / tot


def apply_fallback_ladder(
    selected: Sequence[AllocatedCandidate],
    extra_candidates: Sequence[UnifiedCandidate] = (),
    extra_smiles: Sequence[str] = (),
    max_slots: int = 25,
    fallback_smiles: str = "CCO",
) -> list[AllocatedCandidate]:
    """Guarantee exact length max_slots with unique RDKit 2026.03.3 metric_ik14 values."""
    out: list[AllocatedCandidate] = []
    seen_ik14: set[str] = set()

    def _try_append(
        ik14: str,
        smiles: str,
        formula: str,
        post_p: float,
        raw_p: float,
        origin: str,
    ) -> None:
        if len(out) >= max_slots or ik14 in seen_ik14 or not smiles:
            return
        seen_ik14.add(ik14)
        out.append(
            AllocatedCandidate(
                rank=len(out) + 1,
                metric_ik14=ik14,
                canonical_smiles=smiles,
                formula=formula,
                posterior_prob=float(post_p),
                raw_reranker_prob=float(raw_p),
                route_origin=origin,
            )
        )

    for item in selected:
        _try_append(
            item.metric_ik14,
            item.canonical_smiles,
            item.formula,
            item.posterior_prob,
            item.raw_reranker_prob,
            item.route_origin,
        )

    for cand in extra_candidates:
        if len(out) >= max_slots:
            break
        canon = canonicalize_mol_2d(cand.canonical_smiles)
        if canon is None:
            continue
        _try_append(
            canon.ik14,
            canon.canonical_smiles,
            cand.formula or canon.molecular_formula,
            0.0,
            0.0,
            cand.candidate_origin,
        )

    for smi in (*extra_smiles, fallback_smiles, *_DIVERSE_PADDING_SMILES):
        if len(out) >= max_slots:
            break
        canon = canonicalize_mol_2d(smi)
        if canon is None:
            continue
        _try_append(
            canon.ik14,
            canon.canonical_smiles,
            canon.molecular_formula,
            0.0,
            0.0,
            "fallback",
        )

    # Last-resort non-empty pad only if RDKit somehow rejected every template.
    while len(out) < max_slots:
        idx = len(out) + 1
        out.append(
            AllocatedCandidate(
                rank=idx,
                metric_ik14=f"FALLBACK_IK_{idx:02d}",
                canonical_smiles=fallback_smiles,
                formula="",
                posterior_prob=0.0,
                raw_reranker_prob=0.0,
                route_origin="fallback",
            )
        )
    return out


def allocate_top25_slots(
    candidates: Sequence[UnifiedCandidate],
    reranker_probs: np.ndarray,
    cfg: SlotAllocatorConfig | None = None,
    formula_probs: Mapping[str, float] | None = None,
    p_none_listnet: float = 0.2,
    novelty_priors: tuple[float, float, float] | None = None,
    extra_smiles: Sequence[str] = (),
) -> list[AllocatedCandidate]:
    """Allocate exactly max_slots unique-ik14 structures with mild tail hedging."""
    conf = SlotAllocatorConfig() if cfg is None else cfg
    priors = conf.default_novelty_priors if novelty_priors is None else novelty_priors

    if not candidates:
        return apply_fallback_ladder(
            selected=[],
            extra_smiles=extra_smiles,
            max_slots=conf.max_slots,
            fallback_smiles=conf.fallback_smiles,
        )

    posteriors = compute_hierarchical_posteriors(
        candidates=candidates,
        reranker_probs=reranker_probs,
        formula_probs=formula_probs,
        p_none_listnet=p_none_listnet,
        novelty_priors=priors,
    )

    order = np.argsort(-posteriors, kind="mergesort")
    dedup_items: list[tuple[UnifiedCandidate, float, float]] = []
    seen_ik14: set[str] = set()
    for idx in order.tolist():
        cand = candidates[int(idx)]
        canon = canonicalize_mol_2d(cand.canonical_smiles)
        ik14 = canon.ik14 if canon is not None else cand.metric_ik14
        smi = canon.canonical_smiles if canon is not None else cand.canonical_smiles
        if ik14 in seen_ik14:
            continue
        seen_ik14.add(ik14)
        cand_clean = UnifiedCandidate(
            metric_ik14=ik14,
            canonical_smiles=smi,
            formula=cand.formula,
            exact_mass=cand.exact_mass,
            route_in_engine_a=cand.route_in_engine_a,
            route_in_engine_b=cand.route_in_engine_b,
            route_in_engine_c1=cand.route_in_engine_c1,
            route_in_engine_c2=cand.route_in_engine_c2,
            lib_max_ent=cand.lib_max_ent,
            lib_max_modcos=cand.lib_max_modcos,
            lib_timstof_hit=cand.lib_timstof_hit,
            lib_top1_margin=cand.lib_top1_margin,
            stage1_formula_prob=cand.stage1_formula_prob,
            cos_zmol_zgraph=cand.cos_zmol_zgraph,
            fp_llr_blk=cand.fp_llr_blk,
            log_bio_prior=cand.log_bio_prior,
            np_likeness=cand.np_likeness,
            sa_score=cand.sa_score,
            edit_steps=cand.edit_steps,
            c2_nll=cand.c2_nll,
            prec_abs_ppm_err=cand.prec_abs_ppm_err,
            candidate_origin=cand.candidate_origin,
        )
        dedup_items.append(
            (cand_clean, float(posteriors[int(idx)]), float(reranker_probs[int(idx)]))
        )

    max_slots = int(conf.max_slots)
    primary = dedup_items[:max_slots]
    reserve_pool = dedup_items[max_slots:]

    # Determine whether mild tail hedging applies in this confidence regime.
    lib_ents = [c.lib_max_ent for c, _, _ in dedup_items if c.route_in_engine_a]
    lib_margins = [c.lib_top1_margin for c, _, _ in dedup_items if c.route_in_engine_a]
    top_ent = max(lib_ents, default=SENTINEL_ENGINE_A)
    top_margin = max(lib_margins, default=SENTINEL_ENGINE_A)
    is_confident_class1 = (top_ent >= 0.85) and (top_margin >= 0.15)
    has_engine_a = top_ent > SENTINEL_ENGINE_A

    if not is_confident_class1 and reserve_pool:
        if has_engine_a:
            tail_slots_wanted = max(int(conf.class1_low_floor_slots), 0)
            p_floor = float(conf.mild_tail_floor_class1_low)

            def _is_tail(c: UnifiedCandidate) -> bool:
                return not c.route_in_engine_a
        else:
            tail_slots_wanted = max(int(conf.other_tail_floor_slots), 0)
            p_floor = float(conf.mild_tail_floor_other)

            def _is_tail(c: UnifiedCandidate) -> bool:
                return (c.route_in_engine_c1 or c.route_in_engine_c2) and not c.route_in_engine_b

        if tail_slots_wanted > 0:
            present_tail = sum(1 for c, _, _ in primary if _is_tail(c))
            needed = max(0, tail_slots_wanted - present_tail)
            if needed > 0:
                eligible_tail = [item for item in reserve_pool if _is_tail(item[0])]
                if not eligible_tail and conf.min_tail_slots_class2_and_3 and not has_engine_a:
                    eligible_tail = [item for item in reserve_pool if not item[0].route_in_engine_a]
                chosen_tail = [
                    item for item in eligible_tail if item[1] >= p_floor or item[2] >= p_floor
                ][:needed]
                if not chosen_tail and eligible_tail:
                    chosen_tail = eligible_tail[:needed]
                # Preserve at least (max_slots - needed) highest-posterior slots untouched.
                replace_idx = len(primary) - 1
                for t_item in chosen_tail:
                    while replace_idx >= 1 and _is_tail(primary[replace_idx][0]):
                        replace_idx -= 1
                    if replace_idx >= max_slots - tail_slots_wanted - 1 and replace_idx >= 1:
                        primary[replace_idx] = t_item
                        replace_idx -= 1

    allocated = [
        AllocatedCandidate(
            rank=i + 1,
            metric_ik14=c.metric_ik14,
            canonical_smiles=c.canonical_smiles,
            formula=c.formula,
            posterior_prob=p_post,
            raw_reranker_prob=p_raw,
            route_origin=c.candidate_origin,
        )
        for i, (c, p_post, p_raw) in enumerate(primary)
    ]
    return apply_fallback_ladder(
        selected=allocated,
        extra_candidates=[c for c, _, _ in dedup_items],
        extra_smiles=extra_smiles,
        max_slots=max_slots,
        fallback_smiles=conf.fallback_smiles,
    )


def _evaluate_mix_mrr(
    bags: Sequence[RerankerBagSample],
    bag_allocations: Sequence[list[AllocatedCandidate]],
    mix_weights: tuple[float, float, float],
) -> float:
    by_class: dict[int, list[float]] = {1: [], 2: [], 3: []}
    for bag, slots in zip(bags, bag_allocations, strict=True):
        rr = 0.0
        for s in slots[:25]:
            if s.metric_ik14 == bag.metric_ik14:
                rr = 1.0 / float(s.rank)
                break
        cls_id = bag.novelty_class if bag.novelty_class in (1, 2, 3) else 2
        by_class[cls_id].append(rr)

    weighted_sum = 0.0
    active_w = 0.0
    for idx, cls_id in enumerate((1, 2, 3)):
        vals = by_class[cls_id]
        if vals:
            weighted_sum += mix_weights[idx] * float(np.mean(vals))
            active_w += mix_weights[idx]
    if active_w <= 0.0:
        return 0.0
    return weighted_sum / active_w


def optimize_tail_hedging_minimax(
    bags: Sequence[RerankerBagSample],
    candidates_by_bag: Sequence[Sequence[UnifiedCandidate]],
    reranker_probs_by_bag: Sequence[np.ndarray],
    base_cfg: SlotAllocatorConfig | None = None,
    formula_probs_by_bag: Sequence[Mapping[str, float]] | None = None,
    p_none_by_bag: Sequence[float] | None = None,
) -> tuple[SlotAllocatorConfig, dict[str, float]]:
    """Select mild tail-hedging parameters maximizing worst-case MRR@25 across 5 priors."""
    cfg0 = SlotAllocatorConfig() if base_cfg is None else base_cfg
    if not bags:
        return cfg0, {name: 0.0 for name in PRIOR_MIXES_5}

    grid_c1_slots = (0, 1, 2)
    grid_other_slots = (1, 2, 3)
    grid_floors = (0.01, 0.02, 0.03)

    best_cfg = cfg0
    best_worst = -1.0
    best_mix_scores: dict[str, float] = {}

    for c1_s in grid_c1_slots:
        for oth_s in grid_other_slots:
            for fl in grid_floors:
                cand_cfg = cfg0.model_copy(
                    update={
                        "class1_low_floor_slots": c1_s,
                        "other_tail_floor_slots": oth_s,
                        "mild_tail_floor_class1_low": max(fl, 0.02),
                        "mild_tail_floor_other": fl,
                    }
                )
                allocs: list[list[AllocatedCandidate]] = []
                for i in range(len(bags)):
                    fmap = formula_probs_by_bag[i] if formula_probs_by_bag else None
                    p_none = p_none_by_bag[i] if p_none_by_bag else 0.2
                    allocs.append(
                        allocate_top25_slots(
                            candidates=candidates_by_bag[i],
                            reranker_probs=reranker_probs_by_bag[i],
                            cfg=cand_cfg,
                            formula_probs=fmap,
                            p_none_listnet=p_none,
                        )
                    )
                mix_scores = {
                    name: _evaluate_mix_mrr(bags, allocs, priors)
                    for name, priors in PRIOR_MIXES_5.items()
                }
                worst = min(mix_scores.values())
                if worst > best_worst + 1.0e-9:
                    best_worst = worst
                    best_cfg = cand_cfg
                    best_mix_scores = mix_scores

    return best_cfg, best_mix_scores
