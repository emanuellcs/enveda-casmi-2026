"""Stage 3 cross-validated meta-reranker: LightGBM, CatBoost, ListNet-NONE MLP, and Platt."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from pydantic import BaseModel, ConfigDict, Field
from sklearn.model_selection import GroupKFold

from specworld.config import BaseConfig
from specworld.data.splits import (
    LOCKBOX_NP_SPLIT,
    LOCKBOX_TIMSTOF_SPLIT,
    QUARANTINED_SPLIT,
    SplitLeakageError,
)
from specworld.ranking.features import STAGE3_FEATURE_NAMES, STAGE3_NUM_FEATURES

FORBIDDEN_TRAIN_SPLITS: frozenset[str] = frozenset(
    {LOCKBOX_TIMSTOF_SPLIT, LOCKBOX_NP_SPLIT, QUARANTINED_SPLIT}
)


class MetaRerankerConfig(BaseModel):
    """Hyperparameters for Stage 3 GBDT + ListNet-NONE ensemble and Platt calibration."""

    model_config = ConfigDict(extra="forbid")

    n_folds: int = 5
    seed: int = 42
    top_k_stage2a: int = 120
    top_k_stage2b: int = 40
    stage2b_ppm_tol: float = 15.0
    stage2b_min_da_tol: float = 0.005
    stage2b_delta_h_min: int = -4
    stage2b_delta_h_max: int = 4
    stage2b_batch_size: int = 32
    stage2b_entropy_w: float = 0.75
    stage2b_entropy_eps: float = 1.0e-5
    enable_cycle_consistency: bool = True
    cycle_min_score_threshold: float = -1.0
    use_lightgbm: bool = True
    use_catboost: bool = True
    use_listnet_mlp: bool = True
    lgb_num_leaves: int = 31
    lgb_learning_rate: float = 0.03
    lgb_n_estimators: int = 400
    lgb_min_child_samples: int = 20
    lgb_subsample: float = 0.85
    lgb_colsample_bytree: float = 0.85
    catboost_iterations: int = 400
    catboost_depth: int = 6
    catboost_learning_rate: float = 0.04
    mlp_hidden_dims: tuple[int, ...] = (128, 64)
    mlp_dropout: float = 0.15
    mlp_epochs: int = 30
    mlp_lr: float = 1.0e-3
    mlp_weight_decay: float = 1.0e-4
    mlp_batch_bags: int = 32
    calibration_lr: float = 0.05
    calibration_steps: int = 200
    platt_prior_pos_rate: float = 0.10
    blend_weights: tuple[float, float, float, float] = (0.35, 0.25, 0.25, 0.15)


class SlotAllocatorConfig(BaseModel):
    """Configuration for hierarchical Top-25 submission slot allocation and tail hedging."""

    model_config = ConfigDict(extra="forbid")

    max_slots: int = 25
    top_k_formulas: int = 5
    high_mass_threshold: float = 500.0
    high_mass_top_k_formulas: int = 8
    formula_cum_prob_target: float = 0.995
    formula_top1_early_stop: float = 0.98
    formula_min_k: int = 3
    mild_tail_floor_class1_low: float = 0.03
    mild_tail_floor_other: float = 0.02
    class1_low_floor_slots: int = 1
    other_tail_floor_slots: int = 2
    min_tail_slots_class2_and_3: bool = True
    tail_min_margin_ratio: float = 0.05
    fallback_smiles: str = "CCO"
    default_novelty_priors: tuple[float, float, float] = (0.35, 0.40, 0.25)
    enable_minimax_hedge: bool = True


class MetaRerankerTaskConfig(BaseConfig):
    """Top-level configuration schema matching configs/ranking/meta_reranker.yaml."""

    model_config = ConfigDict(extra="forbid")

    reranker: MetaRerankerConfig = Field(default_factory=MetaRerankerConfig)
    allocator: SlotAllocatorConfig = Field(default_factory=SlotAllocatorConfig)


@dataclass
class RerankerBagSample:
    """Single molecule bag training/evaluation example for Stage 3."""

    molecule_id: str
    metric_ik14: str
    split: str
    candidate_ik14s: list[str]
    candidate_smiles: list[str]
    features: np.ndarray
    labels: np.ndarray
    cluster_id: str | None = None
    true_formula: str | None = None
    in_biocore: bool = False
    is_timstof: bool = False
    has_fluorine: bool = False
    adducts: tuple[str, ...] = ()
    novelty_class: int | None = None


def assert_no_split_leakage(bags: Sequence[RerankerBagSample]) -> None:
    """Enforce zero lockbox or quarantined molecule leakage into Stage 3 CV fitting."""
    for bag in bags:
        split_lower = str(bag.split).strip().lower()
        if split_lower in FORBIDDEN_TRAIN_SPLITS:
            raise SplitLeakageError(
                f"Forbidden split {bag.split!r} detected in Stage 3 training bag "
                f"{bag.molecule_id!r}"
            )


def _group_keys_for_bags(bags: Sequence[RerankerBagSample]) -> list[str]:
    keys: list[str] = []
    for bag in bags:
        raw = str(bag.cluster_id).strip() if bag.cluster_id else str(bag.metric_ik14).strip()
        keys.append(raw or bag.metric_ik14)
    return keys


class ListNetNoneMLP(nn.Module):
    """Set/listwise scoring MLP with a learned pool-conditioned NONE logit."""

    def __init__(
        self,
        in_dim: int = STAGE3_NUM_FEATURES,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        layers: list[nn.Module] = []
        prev = self.in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, int(h)))
            layers.append(nn.LayerNorm(int(h)))
            layers.append(nn.SiLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            prev = int(h)
        self.backbone = nn.Sequential(*layers)
        self.cand_head = nn.Linear(prev, 1)
        self.none_head = nn.Sequential(
            nn.Linear(prev * 2, max(prev // 2, 16)),
            nn.SiLU(),
            nn.Linear(max(prev // 2, 16), 1),
        )

    def forward_bag(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cand_logits [N], none_logit []) for one standardized candidate pool."""
        if x.ndim != 2 or int(x.shape[1]) != self.in_dim:
            raise ValueError(f"Expected [N, {self.in_dim}], got {tuple(x.shape)}")
        h = self.backbone(x)
        cand_logits = self.cand_head(h).squeeze(-1)
        h_mean = h.mean(dim=0)
        h_max = h.max(dim=0).values
        none_logit = self.none_head(torch.cat([h_mean, h_max], dim=-1)).squeeze(-1)
        return cand_logits, none_logit

    def predict_bag_probs(self, x: torch.Tensor) -> tuple[np.ndarray, float]:
        """Return (P(cand_i = true | pool), P(NONE | pool)) under ListNet softmax."""
        self.eval()
        with torch.no_grad():
            if int(x.shape[0]) == 0:
                return np.zeros((0,), dtype=np.float64), 1.0
            cand_logits, none_logit = self.forward_bag(x)
            all_logits = torch.cat([cand_logits, none_logit.unsqueeze(0)], dim=0)
            probs = F.softmax(all_logits.float(), dim=0).cpu().numpy().astype(np.float64)
            return probs[:-1], float(probs[-1])


@dataclass
class PlattCalibrator:
    """1D logistic calibration mapping raw ensemble score to probability in (0, 1)."""

    scale: float = 1.0
    bias: float = 0.0
    mean: float = 0.0
    std: float = 1.0

    def fit(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        lr: float = 0.05,
        steps: int = 200,
    ) -> PlattCalibrator:
        """Fit L2-regularized 1D logistic calibrator on out-of-fold scores."""
        s = np.asarray(scores, dtype=np.float64)
        y = np.asarray(labels, dtype=np.float64)
        if s.size == 0:
            return self
        self.mean = float(np.mean(s))
        std_val = float(np.std(s))
        self.std = std_val if std_val > 1.0e-8 else 1.0
        z = np.clip((s - self.mean) / self.std, -15.0, 15.0)

        w_t = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        b_t = torch.tensor(-1.5, dtype=torch.float64, requires_grad=True)
        z_t = torch.from_numpy(z)
        y_t = torch.from_numpy(np.clip(y, 0.0, 1.0))

        opt = torch.optim.Adam([w_t, b_t], lr=float(lr))
        for _ in range(max(steps, 10)):
            opt.zero_grad()
            logits = w_t * z_t + b_t
            loss = F.binary_cross_entropy_with_logits(logits, y_t) + 1.0e-3 * (w_t**2 + b_t**2)
            loss.backward()
            opt.step()

        self.scale = float(max(float(w_t.item()), 1.0e-3))
        self.bias = float(b_t.item())
        return self

    def transform(self, scores: np.ndarray) -> np.ndarray:
        """Convert raw scores into calibrated probabilities."""
        s = np.asarray(scores, dtype=np.float64)
        z = np.clip((s - self.mean) / max(self.std, 1.0e-8), -15.0, 15.0)
        logits = np.clip(self.scale * z + self.bias, -30.0, 30.0)
        return np.asarray(1.0 / (1.0 + np.exp(-logits)), dtype=np.float64)

    def to_dict(self) -> dict[str, float]:
        """Serialize parameters to plain float dict."""
        return {
            "scale": float(self.scale),
            "bias": float(self.bias),
            "mean": float(self.mean),
            "std": float(self.std),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlattCalibrator:
        """Restore PlattCalibrator from JSON dict."""
        return cls(
            scale=float(data.get("scale", 1.0)),
            bias=float(data.get("bias", 0.0)),
            mean=float(data.get("mean", 0.0)),
            std=float(data.get("std", 1.0)),
        )


@dataclass
class _FoldModels:
    lgb_cls: lgb.Booster | None = None
    lgb_rank: lgb.Booster | None = None
    cat_cls: CatBoostClassifier | None = None
    mlp: ListNetNoneMLP | None = None
    mlp_mean: np.ndarray | None = None
    mlp_std: np.ndarray | None = None


def _stack_bags(
    bags: Sequence[RerankerBagSample],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    groups: list[int] = []
    for bag in bags:
        n_c = int(bag.features.shape[0])
        if n_c == 0:
            continue
        xs.append(np.asarray(bag.features, dtype=np.float32))
        ys.append(np.asarray(bag.labels, dtype=np.float32))
        groups.append(n_c)
    if not xs:
        return (
            np.zeros((0, STAGE3_NUM_FEATURES), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            [],
        )
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0), groups


def _train_listnet_fold(
    train_bags: Sequence[RerankerBagSample],
    cfg: MetaRerankerConfig,
    seed: int,
) -> tuple[ListNetNoneMLP, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x_all, _, _ = _stack_bags(train_bags)
    if x_all.shape[0] > 0:
        mean = np.mean(x_all, axis=0).astype(np.float32)
        std = np.maximum(np.std(x_all, axis=0), 1.0e-5).astype(np.float32)
    else:
        mean = np.zeros((STAGE3_NUM_FEATURES,), dtype=np.float32)
        std = np.ones((STAGE3_NUM_FEATURES,), dtype=np.float32)

    mlp = ListNetNoneMLP(
        in_dim=STAGE3_NUM_FEATURES,
        hidden_dims=cfg.mlp_hidden_dims,
        dropout=cfg.mlp_dropout,
    )
    opt = torch.optim.AdamW(
        mlp.parameters(), lr=float(cfg.mlp_lr), weight_decay=float(cfg.mlp_weight_decay)
    )
    valid_bags = [b for b in train_bags if b.features.shape[0] > 0]
    if not valid_bags:
        mlp.eval()
        return mlp, mean, std

    for _epoch in range(max(cfg.mlp_epochs, 1)):
        mlp.train()
        order = rng.permutation(len(valid_bags))
        for start in range(0, len(order), max(cfg.mlp_batch_bags, 1)):
            batch_idx = order[start : start + max(cfg.mlp_batch_bags, 1)]
            opt.zero_grad()
            losses: list[torch.Tensor] = []
            for bi in batch_idx:
                bag = valid_bags[int(bi)]
                x_norm = ((bag.features.astype(np.float32) - mean) / std).astype(np.float32)
                x_t = torch.from_numpy(x_norm)
                cand_logits, none_logit = mlp.forward_bag(x_t)
                all_logits = torch.cat([cand_logits, none_logit.unsqueeze(0)], dim=0)
                log_probs = F.log_softmax(all_logits, dim=0)

                y_pos = np.maximum(np.asarray(bag.labels, dtype=np.float64), 0.0)
                pos_sum = float(np.sum(y_pos))
                target = np.zeros((y_pos.shape[0] + 1,), dtype=np.float32)
                if pos_sum > 0.0:
                    target[:-1] = (y_pos / pos_sum).astype(np.float32)
                else:
                    target[-1] = 1.0
                target_t = torch.from_numpy(target)
                losses.append(-(target_t * log_probs).sum())

            if losses:
                total_loss = torch.stack(losses).mean()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(mlp.parameters(), 2.0)
                opt.step()

    mlp.eval()
    return mlp, mean, std


def _logit_clip(probs: np.ndarray, eps: float = 1.0e-5) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.asarray(np.log(p / (1.0 - p)), dtype=np.float64)


class Stage3MetaReranker:
    """Out-of-fold ensemble of LightGBM (Cls + Lambdarank), CatBoost, ListNet-NONE, and Platt."""

    def __init__(
        self,
        cfg: MetaRerankerConfig | None = None,
        omp_num_threads: int = 2,
    ) -> None:
        self.cfg = MetaRerankerConfig() if cfg is None else cfg
        self.omp_num_threads = max(int(omp_num_threads), 1)
        self.folds: list[_FoldModels] = []
        self.calibrator = PlattCalibrator()
        self.fold_assignments: dict[str, int] = {}
        self.fit_summary: dict[str, Any] = {}

    def _predict_single_fold(
        self,
        fold: _FoldModels,
        features: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        n = int(features.shape[0])
        if n == 0:
            return np.zeros((0,), dtype=np.float64), 0.0

        w0, w1, w2, w3 = self.cfg.blend_weights
        weighted_sum = np.zeros((n,), dtype=np.float64)
        active_w = 0.0
        none_prob_sum = 0.0
        none_cnt = 0

        x_f32 = np.asarray(features, dtype=np.float32)
        if fold.lgb_cls is not None and w0 > 0.0:
            p_lgb = np.asarray(fold.lgb_cls.predict(x_f32), dtype=np.float64)
            weighted_sum += w0 * _logit_clip(p_lgb)
            active_w += w0

        if fold.lgb_rank is not None and w1 > 0.0:
            r_lgb = np.asarray(fold.lgb_rank.predict(x_f32), dtype=np.float64)
            weighted_sum += w1 * np.clip(r_lgb, -15.0, 15.0)
            active_w += w1

        if fold.cat_cls is not None and w2 > 0.0:
            p_cat = np.asarray(fold.cat_cls.predict_proba(x_f32)[:, 1], dtype=np.float64)
            weighted_sum += w2 * _logit_clip(p_cat)
            active_w += w2

        if fold.mlp is not None and fold.mlp_mean is not None and fold.mlp_std is not None:
            x_norm = ((x_f32 - fold.mlp_mean) / fold.mlp_std).astype(np.float32)
            p_mlp, p_none = fold.mlp.predict_bag_probs(torch.from_numpy(x_norm))
            none_prob_sum += p_none
            none_cnt += 1
            if w3 > 0.0:
                weighted_sum += w3 * _logit_clip(p_mlp)
                active_w += w3

        if active_w <= 0.0:
            raw = np.zeros((n,), dtype=np.float64)
        else:
            raw = weighted_sum / active_w

        p_absent = none_prob_sum / float(none_cnt) if none_cnt > 0 else 0.5
        return raw, float(p_absent)

    def _fit_one_fold(
        self,
        train_bags: Sequence[RerankerBagSample],
        fold_idx: int,
    ) -> _FoldModels:
        x_tr, y_tr, g_tr = _stack_bags(train_bags)
        model = _FoldModels()
        seed = int(self.cfg.seed) + fold_idx * 97
        if x_tr.shape[0] == 0:
            return model

        has_both_classes = len(np.unique((y_tr > 0.5).astype(np.int32))) >= 2

        if self.cfg.use_lightgbm and has_both_classes:
            cls_est = lgb.LGBMClassifier(
                n_estimators=int(self.cfg.lgb_n_estimators),
                learning_rate=float(self.cfg.lgb_learning_rate),
                num_leaves=int(self.cfg.lgb_num_leaves),
                min_child_samples=min(
                    int(self.cfg.lgb_min_child_samples), max(x_tr.shape[0] // 2, 1)
                ),
                subsample=float(self.cfg.lgb_subsample),
                colsample_bytree=float(self.cfg.lgb_colsample_bytree),
                random_state=seed,
                n_jobs=self.omp_num_threads,
                verbosity=-1,
            )
            cls_est.fit(x_tr, (y_tr > 0.5).astype(np.int32))
            model.lgb_cls = cls_est.booster_

            if g_tr and max(g_tr) >= 1:
                rank_est = lgb.LGBMRanker(
                    objective="lambdarank",
                    n_estimators=int(self.cfg.lgb_n_estimators),
                    learning_rate=float(self.cfg.lgb_learning_rate),
                    num_leaves=int(self.cfg.lgb_num_leaves),
                    min_child_samples=min(
                        int(self.cfg.lgb_min_child_samples), max(x_tr.shape[0] // 2, 1)
                    ),
                    subsample=float(self.cfg.lgb_subsample),
                    colsample_bytree=float(self.cfg.lgb_colsample_bytree),
                    label_gain=[0.0, 1.0],
                    random_state=seed + 1,
                    n_jobs=self.omp_num_threads,
                    verbosity=-1,
                )
                rank_est.fit(x_tr, (y_tr > 0.5).astype(np.int32), group=g_tr)
                model.lgb_rank = rank_est.booster_

        if self.cfg.use_catboost and has_both_classes:
            cat = CatBoostClassifier(
                iterations=int(self.cfg.catboost_iterations),
                depth=min(int(self.cfg.catboost_depth), 8),
                learning_rate=float(self.cfg.catboost_learning_rate),
                loss_function="Logloss",
                random_seed=seed + 2,
                thread_count=self.omp_num_threads,
                verbose=0,
                allow_writing_files=False,
            )
            cat.fit(x_tr, (y_tr > 0.5).astype(np.int32))
            model.cat_cls = cat

        if self.cfg.use_listnet_mlp:
            mlp, mean, std = _train_listnet_fold(train_bags, cfg=self.cfg, seed=seed + 3)
            model.mlp = mlp
            model.mlp_mean = mean
            model.mlp_std = std

        return model

    def fit(self, bags: Sequence[RerankerBagSample]) -> dict[str, Any]:
        """Train cross-validated cluster-disjoint ensemble and out-of-fold Platt calibrator."""
        assert_no_split_leakage(bags)
        usable = [b for b in bags if b.features.shape[0] > 0]
        if len(usable) < 2:
            raise ValueError("Stage3MetaReranker.fit requires at least 2 non-empty bags")

        for bag in usable:
            if bag.features.ndim != 2 or int(bag.features.shape[1]) != STAGE3_NUM_FEATURES:
                raise ValueError(
                    f"Bag {bag.molecule_id!r} features must have shape [N, {STAGE3_NUM_FEATURES}], "
                    f"got {bag.features.shape}"
                )

        group_keys = _group_keys_for_bags(usable)
        unique_groups = sorted(set(group_keys))
        eff_folds = min(max(int(self.cfg.n_folds), 2), len(unique_groups))
        if eff_folds < 2:
            raise ValueError("Need at least 2 distinct ik14/cluster groups for CV fitting")

        gkf = GroupKFold(n_splits=eff_folds)
        dummy_x = np.zeros((len(usable), 1), dtype=np.float32)

        self.folds = []
        self.fold_assignments = {}
        oof_scores_by_bag: list[np.ndarray] = [
            np.zeros((b.features.shape[0],), dtype=np.float64) for b in usable
        ]
        oof_score_list: list[np.ndarray] = []
        oof_label_list: list[np.ndarray] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(dummy_x, groups=group_keys)):
            tr_groups = {group_keys[int(i)] for i in tr_idx}
            va_groups = {group_keys[int(i)] for i in va_idx}
            overlap_groups = tr_groups & va_groups
            if overlap_groups:
                raise SplitLeakageError(f"CV fold {fold_idx} group overlap: {overlap_groups}")

            tr_ik14 = {usable[int(i)].metric_ik14 for i in tr_idx}
            va_ik14 = {usable[int(i)].metric_ik14 for i in va_idx}
            if tr_ik14 & va_ik14:
                raise SplitLeakageError(
                    f"CV fold {fold_idx} metric_ik14 overlap: {tr_ik14 & va_ik14}"
                )

            tr_bags = [usable[int(i)] for i in tr_idx]
            fold_model = self._fit_one_fold(tr_bags, fold_idx=fold_idx)
            self.folds.append(fold_model)

            for vi in va_idx:
                v_bag = usable[int(vi)]
                self.fold_assignments[v_bag.molecule_id] = int(fold_idx)
                raw_s, _ = self._predict_single_fold(fold_model, v_bag.features)
                oof_scores_by_bag[int(vi)] = raw_s
                oof_score_list.append(raw_s)
                oof_label_list.append((np.asarray(v_bag.labels) > 0.5).astype(np.float64))

        all_oof_s = np.concatenate(oof_score_list, axis=0)
        all_oof_y = np.concatenate(oof_label_list, axis=0)
        self.calibrator = PlattCalibrator().fit(
            all_oof_s,
            all_oof_y,
            lr=float(self.cfg.calibration_lr),
            steps=int(self.cfg.calibration_steps),
        )

        # Compute OOF top-1 / MRR@25 diagnostic before finalizing.
        rr_sum = 0.0
        for b_i, bag in enumerate(usable):
            probs = self.calibrator.transform(oof_scores_by_bag[b_i])
            order = np.argsort(-probs, kind="mergesort")
            ranks = [idx + 1 for idx, ci in enumerate(order[:25]) if bag.labels[int(ci)] > 0.5]
            if ranks:
                rr_sum += 1.0 / float(ranks[0])
        oof_mrr25 = rr_sum / float(len(usable))

        self.fit_summary = {
            "num_bags": len(usable),
            "num_unique_groups": len(unique_groups),
            "n_folds": eff_folds,
            "oof_mrr25": float(oof_mrr25),
            "calibrator": self.calibrator.to_dict(),
            "feature_names": list(STAGE3_FEATURE_NAMES),
        }
        return dict(self.fit_summary)

    def predict_bag(
        self,
        features: np.ndarray,
        molecule_id: str | None = None,
        use_oof_fold_if_present: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Predict (calibrated_probs, raw_scores, mean_none_prob) across CV fold models."""
        if not self.folds:
            raise RuntimeError("Stage3MetaReranker has not been fitted or loaded")
        n = int(features.shape[0])
        if n == 0:
            return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64), 1.0

        if (
            use_oof_fold_if_present
            and molecule_id is not None
            and molecule_id in self.fold_assignments
        ):
            fold_idx = self.fold_assignments[molecule_id]
            raw_scores, none_prob = self._predict_single_fold(self.folds[fold_idx], features)
        else:
            raw_accum = np.zeros((n,), dtype=np.float64)
            none_accum = 0.0
            for fold in self.folds:
                raw_f, p_none_f = self._predict_single_fold(fold, features)
                raw_accum += raw_f
                none_accum += p_none_f
            raw_scores = raw_accum / float(len(self.folds))
            none_prob = none_accum / float(len(self.folds))

        probs = self.calibrator.transform(raw_scores)
        return probs, raw_scores, float(none_prob)

    def save(self, out_dir: Path | str) -> Path:
        """Persist native LightGBM/CatBoost/MLP fold artifacts and Platt calibration."""
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        fold_dir = root / "folds"
        fold_dir.mkdir(parents=True, exist_ok=True)

        fold_manifest: list[dict[str, Any]] = []
        for idx, fold in enumerate(self.folds):
            entry: dict[str, Any] = {"fold_idx": idx}
            if fold.lgb_cls is not None:
                p = fold_dir / f"lgb_cls_f{idx}.txt"
                fold.lgb_cls.save_model(str(p))
                entry["lgb_cls"] = p.name
            if fold.lgb_rank is not None:
                p = fold_dir / f"lgb_rank_f{idx}.txt"
                fold.lgb_rank.save_model(str(p))
                entry["lgb_rank"] = p.name
            if fold.cat_cls is not None:
                p = fold_dir / f"cat_cls_f{idx}.cbm"
                fold.cat_cls.save_model(str(p))
                entry["cat_cls"] = p.name
            if fold.mlp is not None and fold.mlp_mean is not None and fold.mlp_std is not None:
                p = fold_dir / f"listnet_f{idx}.pt"
                torch.save(
                    {
                        "state_dict": fold.mlp.state_dict(),
                        "in_dim": fold.mlp.in_dim,
                        "hidden_dims": list(self.cfg.mlp_hidden_dims),
                        "dropout": float(self.cfg.mlp_dropout),
                        "mean": fold.mlp_mean,
                        "std": fold.mlp_std,
                    },
                    p,
                )
                entry["mlp"] = p.name
            fold_manifest.append(entry)

        meta = {
            "config": self.cfg.model_dump(mode="json"),
            "omp_num_threads": int(self.omp_num_threads),
            "calibrator": self.calibrator.to_dict(),
            "fold_assignments": dict(self.fold_assignments),
            "folds": fold_manifest,
            "fit_summary": self.fit_summary,
        }
        (root / "reranker_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return root

    @classmethod
    def load(cls, model_dir: Path | str, omp_num_threads: int = 2) -> Stage3MetaReranker:
        """Load saved Stage 3 ensemble and Platt calibrator from directory."""
        root = Path(model_dir)
        meta = json.loads((root / "reranker_meta.json").read_text(encoding="utf-8"))
        cfg = MetaRerankerConfig.model_validate(meta["config"])
        inst = cls(
            cfg=cfg,
            omp_num_threads=int(meta.get("omp_num_threads", omp_num_threads)),
        )
        inst.calibrator = PlattCalibrator.from_dict(meta["calibrator"])
        inst.fold_assignments = {
            str(k): int(v) for k, v in meta.get("fold_assignments", {}).items()
        }
        inst.fit_summary = dict(meta.get("fit_summary", {}))

        fold_dir = root / "folds"
        loaded_folds: list[_FoldModels] = []
        for entry in meta["folds"]:
            fm = _FoldModels()
            if "lgb_cls" in entry:
                fm.lgb_cls = lgb.Booster(model_file=str(fold_dir / entry["lgb_cls"]))
            if "lgb_rank" in entry:
                fm.lgb_rank = lgb.Booster(model_file=str(fold_dir / entry["lgb_rank"]))
            if "cat_cls" in entry:
                cat = CatBoostClassifier()
                cat.load_model(str(fold_dir / entry["cat_cls"]))
                fm.cat_cls = cat
            if "mlp" in entry:
                ckpt = torch.load(
                    fold_dir / entry["mlp"], map_location="cpu", weights_only=False
                )
                mlp = ListNetNoneMLP(
                    in_dim=int(ckpt["in_dim"]),
                    hidden_dims=tuple(int(x) for x in ckpt["hidden_dims"]),
                    dropout=float(ckpt["dropout"]),
                )
                mlp.load_state_dict(ckpt["state_dict"])
                mlp.eval()
                fm.mlp = mlp
                fm.mlp_mean = np.asarray(ckpt["mean"], dtype=np.float32)
                fm.mlp_std = np.asarray(ckpt["std"], dtype=np.float32)
            loaded_folds.append(fm)

        inst.folds = loaded_folds
        return inst


def group_split_check(bags: Sequence[RerankerBagSample]) -> dict[str, int]:
    """Return cluster/ik14 summary counts confirming unique identities."""
    groups = _group_keys_for_bags(bags)
    by_split: dict[str, set[str]] = defaultdict(set)
    for b, g in zip(bags, groups, strict=True):
        by_split[b.split].add(g)
    return {k: len(v) for k, v in sorted(by_split.items())}
