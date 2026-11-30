"""Stage 3 cross-validated meta-reranker training and minimax slot hedge tuning."""

from __future__ import annotations

import json
import pickle
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from specworld.chemistry.canonicalize import canonicalize_mol_2d
from specworld.config import PathsConfig, seed_everything
from specworld.data.schema import CurationConfig
from specworld.data.splits import (
    LOCKBOX_NP_SPLIT,
    LOCKBOX_TIMSTOF_SPLIT,
    QUARANTINED_SPLIT,
    VAL_CLASS1A_SPLIT,
    VAL_CLASS1B_SPLIT,
    VAL_CLASS2_3_SPLIT,
)
from specworld.models.formula_head import FormulaHeadConfig
from specworld.models.layers import WorldModelConfig
from specworld.pipelines.infer_kaggle import (
    KaggleInferenceConfig,
    extract_stage1_and_routes,
    load_formula_head_checkpoint,
    load_safe_sampler_checkpoint,
    load_world_model_checkpoint,
    prepare_bag_inputs_from_rows,
)
from specworld.pipelines.train_formula_head import (
    compute_train_formula_log_priors,
    load_db_formula_table,
)
from specworld.ranking.features import (
    STAGE3_NUM_FEATURES,
    UnifiedCandidate,
    build_stage3_feature_matrix,
    merge_candidate_routes,
    verify_candidates_stage2b,
)
from specworld.ranking.reranker import (
    MetaRerankerTaskConfig,
    RerankerBagSample,
    SlotAllocatorConfig,
    Stage3MetaReranker,
    assert_no_split_leakage,
    group_split_check,
)
from specworld.ranking.slot_allocator import PRIOR_MIXES_5, optimize_tail_hedging_minimax
from specworld.retrieval.analog_generator import AnalogEditsConfig, EngineCGenerator
from specworld.retrieval.spectral_library import SpectralLibraryStore
from specworld.retrieval.structure_index import EngineBStructureIndex

DEFAULT_RERANKER_SPLITS: tuple[str, ...] = (
    VAL_CLASS1A_SPLIT,
    VAL_CLASS1B_SPLIT,
    VAL_CLASS2_3_SPLIT,
)
FORBIDDEN_EXTRACT_SPLITS: frozenset[str] = frozenset(
    {LOCKBOX_TIMSTOF_SPLIT, LOCKBOX_NP_SPLIT, QUARANTINED_SPLIT}
)


def load_reranker_bags(path: str | Path) -> list[RerankerBagSample]:
    """Load serialized RerankerBagSample records from .pkl, .json, or .parquet."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Reranker bags file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".pkl":
        with p.open("rb") as fh:
            raw = pickle.load(fh)
        return [
            item
            if isinstance(item, RerankerBagSample)
            else RerankerBagSample(
                **{
                    **item,
                    "features": np.asarray(item["features"], dtype=np.float32),
                    "labels": np.asarray(item["labels"], dtype=np.float32),
                    "adducts": tuple(item.get("adducts", ())),
                }
            )
            for item in raw
        ]
    if suffix == ".json":
        raw_list = json.loads(p.read_text(encoding="utf-8"))
        return [
            RerankerBagSample(
                molecule_id=str(d["molecule_id"]),
                metric_ik14=str(d["metric_ik14"]),
                split=str(d["split"]),
                candidate_ik14s=[str(x) for x in d["candidate_ik14s"]],
                candidate_smiles=[str(x) for x in d["candidate_smiles"]],
                features=np.asarray(d["features"], dtype=np.float32),
                labels=np.asarray(d["labels"], dtype=np.float32),
                cluster_id=None if d.get("cluster_id") is None else str(d["cluster_id"]),
                true_formula=None if d.get("true_formula") is None else str(d["true_formula"]),
                in_biocore=bool(d.get("in_biocore", False)),
                is_timstof=bool(d.get("is_timstof", False)),
                has_fluorine=bool(d.get("has_fluorine", False)),
                adducts=tuple(str(a) for a in d.get("adducts", ())),
                novelty_class=(
                    None if d.get("novelty_class") is None else int(d["novelty_class"])
                ),
            )
            for d in raw_list
        ]
    if suffix == ".parquet":
        df = pd.read_parquet(p)
        bags: list[RerankerBagSample] = []
        for row in df.itertuples(index=False):
            feat_mat = np.asarray(row.features, dtype=np.float32)
            if feat_mat.ndim == 1:
                n_c = len(row.candidate_ik14s)
                feat_mat = feat_mat.reshape(n_c, STAGE3_NUM_FEATURES)
            nc_val = getattr(row, "novelty_class", None)
            bags.append(
                RerankerBagSample(
                    molecule_id=str(row.molecule_id),
                    metric_ik14=str(row.metric_ik14),
                    split=str(row.split),
                    candidate_ik14s=[str(x) for x in row.candidate_ik14s],
                    candidate_smiles=[str(x) for x in row.candidate_smiles],
                    features=feat_mat,
                    labels=np.asarray(row.labels, dtype=np.float32),
                    cluster_id=(
                        None
                        if getattr(row, "cluster_id", None) is None
                        else str(getattr(row, "cluster_id"))
                    ),
                    true_formula=(
                        None
                        if getattr(row, "true_formula", None) is None
                        else str(getattr(row, "true_formula"))
                    ),
                    in_biocore=bool(getattr(row, "in_biocore", False)),
                    is_timstof=bool(getattr(row, "is_timstof", False)),
                    has_fluorine=bool(getattr(row, "has_fluorine", False)),
                    adducts=tuple(str(a) for a in getattr(row, "adducts", ())),
                    novelty_class=None if nc_val is None or pd.isna(nc_val) else int(nc_val),
                )
            )
        return bags
    raise ValueError(f"Unsupported bags file extension: {p.suffix!r}")


def save_reranker_bags(bags: Sequence[RerankerBagSample], out_path: str | Path) -> Path:
    """Persist RerankerBagSample records to .pkl for fast Stage 3 retraining/eval."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".json":
        serial = []
        for b in bags:
            d = asdict(b)
            d["features"] = b.features.tolist()
            d["labels"] = b.labels.tolist()
            d["adducts"] = list(b.adducts)
            serial.append(d)
        target.write_text(json.dumps(serial), encoding="utf-8")
        return target
    with target.open("wb") as fh:
        pickle.dump(list(bags), fh, protocol=pickle.HIGHEST_PROTOCOL)
    return target


def _candidates_from_bag_sample(bag: RerankerBagSample) -> list[UnifiedCandidate]:
    """Reconstruct UnifiedCandidate metadata rows directly from a stored bag's feature matrix."""
    out: list[UnifiedCandidate] = []
    feats = np.asarray(bag.features, dtype=np.float64)
    for i, (ik14, smi) in enumerate(
        zip(bag.candidate_ik14s, bag.candidate_smiles, strict=True)
    ):
        row = feats[i]
        in_a = bool(row[0] > 0.5)
        in_b = bool(row[1] > 0.5)
        in_c1 = bool(row[2] > 0.5)
        in_c2 = bool(row[3] > 0.5)
        origin = "engine_a" if in_a else ("engine_b" if in_b else ("engine_c2" if in_c2 else "engine_c1"))
        out.append(
            UnifiedCandidate(
                metric_ik14=ik14,
                canonical_smiles=smi,
                formula=bag.true_formula or "",
                exact_mass=0.0,
                route_in_engine_a=in_a,
                route_in_engine_b=in_b,
                route_in_engine_c1=in_c1,
                route_in_engine_c2=in_c2,
                lib_max_ent=float(row[4]),
                lib_max_modcos=float(row[5]),
                lib_timstof_hit=float(row[6]),
                lib_top1_margin=float(row[7]),
                stage1_formula_prob=float(row[8]),
                cos_zmol_zgraph=float(row[10]),
                fp_llr_blk=float(row[11]),
                log_bio_prior=float(row[12]),
                prec_abs_ppm_err=float(row[20]),
                np_likeness=float(row[21]),
                sa_score=float(row[22]),
                edit_steps=float(row[23]),
                candidate_origin=origin,
            )
        )
    return out


def extract_reranker_bags_from_prepared(
    prepared_dir: str | Path,
    allowed_splits: Sequence[str] = DEFAULT_RERANKER_SPLITS,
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
    top_k_stage2b: int = 40,
    enable_cycle_consistency: bool = True,
    allow_lockbox: bool = False,
) -> list[RerankerBagSample]:
    """Run live Stage 1 + Engine A/B/C + Stage 2B extraction on prepared molecule splits."""
    prep_path = Path(prepared_dir)
    spectra_df = pd.read_parquet(prep_path / "curated_spectra.parquet")
    molecules_df = pd.read_parquet(prep_path / "molecules.parquet")

    if not allow_lockbox:
        bad = [s for s in allowed_splits if str(s).lower() in FORBIDDEN_EXTRACT_SPLITS]
        if bad:
            from specworld.data.splits import SplitLeakageError

            raise SplitLeakageError(
                f"Cannot extract splits {bad!r} when allow_lockbox=False"
            )

    dev = torch.device(device_str)
    world_model = load_world_model_checkpoint(world_model_ckpt, device=dev, wm_cfg=world_model_cfg)
    formula_head = load_formula_head_checkpoint(
        formula_head_ckpt, device=dev, head_cfg=formula_head_cfg
    )
    sampler = load_safe_sampler_checkpoint(diffusion_ckpt, device=dev)

    mol_meta: dict[str, dict[str, Any]] = {}
    for row in molecules_df.itertuples(index=False):
        ik = str(row.metric_ik14)
        mol_meta[ik] = {
            "canonical_smiles": str(getattr(row, "canonical_smiles", "")),
            "molecular_formula": str(getattr(row, "molecular_formula", "")),
            "cluster_id": (
                None
                if getattr(row, "cluster_id", None) is None
                else str(getattr(row, "cluster_id"))
            ),
            "in_biocore": bool(getattr(row, "in_biocore", False)),
            "has_fluorine": "F" in str(getattr(row, "molecular_formula", "")),
        }

    formula_priors = compute_train_formula_log_priors(molecules_df)
    db_formula_table = load_db_formula_table(db_formula_parquet)

    idx_root = Path(index_dir) if index_dir is not None else None
    spectral_lib: SpectralLibraryStore | None = None
    structure_index: EngineBStructureIndex | None = None
    bit_priors: np.ndarray | None = None
    if idx_root is not None:
        if (idx_root / "spectral_lib" / "manifest.json").is_file():
            spectral_lib = SpectralLibraryStore(idx_root / "spectral_lib")
        bio_dir = idx_root / "bio_core"
        tail_dir = idx_root / "pubchem_tail"
        if (bio_dir / "manifest.json").is_file():
            structure_index = EngineBStructureIndex.open(
                bio_core_dir=bio_dir,
                pubchem_tail_dir=tail_dir if (tail_dir / "manifest.json").is_file() else None,
            )
            bit_priors = np.asarray(structure_index.bio_core.bit_priors, dtype=np.float32)

    engine_c = EngineCGenerator(
        cfg=AnalogEditsConfig(mmp_bank_path=str(mmp_bank_path) if mmp_bank_path else None),
        bit_priors=bit_priors,
    )

    curation_cfg = CurationConfig()
    inf_cfg = KaggleInferenceConfig()
    sub_df = spectra_df[spectra_df["split"].astype(str).isin(set(allowed_splits))].reset_index(
        drop=True
    )
    if "eval_role" in sub_df.columns:
        q_mask = sub_df["eval_role"].astype(str).str.endswith("query")
        if bool(q_mask.any()):
            sub_df = sub_df[q_mask].reset_index(drop=True)

    key_col = "metric_ik14" if "metric_ik14" in sub_df.columns else "molecule_id"
    bags_out: list[RerankerBagSample] = []

    try:
        for grp_key, grp in sub_df.groupby(key_col, sort=True):
            if max_bags is not None and len(bags_out) >= int(max_bags):
                break
            ik14 = str(grp_key)
            split_str = str(grp["split"].iloc[0])
            mol_id = str(grp["molecule_id"].iloc[0])
            meta = mol_meta.get(ik14, {})
            canon_smi = str(meta.get("canonical_smiles", ""))
            canon = canonicalize_mol_2d(canon_smi) if canon_smi else None
            true_ik = canon.ik14 if canon is not None else ik14
            true_formula = str(meta.get("molecular_formula", ""))

            bag_spectra, st1_inputs, q_specs, used_adducts = prepare_bag_inputs_from_rows(
                grp.reset_index(drop=True), curation_cfg=curation_cfg, s_max=inf_cfg.s_max
            )
            if not bag_spectra:
                continue

            # For Class 1b/2/3 evaluation, exclude query molecule identity from Engine A/B ref hits
            # when validating generalization outside the library.
            excl = {true_ik} if split_str in {VAL_CLASS1B_SPLIT, VAL_CLASS2_3_SPLIT} else None

            extracted = extract_stage1_and_routes(
                molecule_id=mol_id,
                metric_ik14=true_ik,
                bag_spectra=bag_spectra,
                stage1_inputs=st1_inputs,
                query_specs=q_specs,
                world_model=world_model,
                formula_head=formula_head,
                device=dev,
                spectral_lib=spectral_lib,
                structure_index=structure_index,
                engine_c=engine_c,
                formula_log_priors=formula_priors,
                db_formula_table=db_formula_table,
                inf_cfg=inf_cfg,
                exclude_ik14s=excl,
            )

            cands: list[UnifiedCandidate] = list(extracted["candidates"])
            if sampler is not None and extracted["formula_formulas"]:
                c2_cands = engine_c.generate_c2_candidates(
                    seeds=extracted["extra_smiles"][:6],
                    target_formulas=extracted["formula_formulas"][:2],
                    neutral_mass=float(extracted["consensus_mass"]),
                    z_mol=extracted["z_mol"],
                    fp_logits=extracted["fp_logits"],
                    c2_sampler=sampler,
                    exclude_ik14s=excl,
                )
                if c2_cands:
                    by_ik = {c.metric_ik14: c for c in cands}
                    for nc in merge_candidate_routes(
                        engine_c_cands=c2_cands,
                        formula_prob_map=extracted["formula_probs"],
                        consensus_mass=float(extracted["consensus_mass"]),
                    ):
                        by_ik.setdefault(nc.metric_ik14, nc)
                    cands = list(by_ik.values())

            cands = cands[: max(int(top_k_stage2b), 1)]
            if not cands:
                continue

            verifs = verify_candidates_stage2b(
                candidates=cands,
                bag_spectra=bag_spectra,
                world_model=world_model,
                device=dev,
                z_mol=extracted["z_mol"],
                fp_logits=extracted["fp_logits"],
                bit_priors=bit_priors,
                enable_cycle_consistency=enable_cycle_consistency,
                use_amp_fp16=(dev.type == "cuda"),
            )
            x_mat = build_stage3_feature_matrix(
                candidates=cands,
                verifications=verifs,
                stage1_formula_entropy=float(extracted["formula_entropy"]),
                bag_num_spectra=len(bag_spectra),
            )
            labels = np.array(
                [1.0 if c.metric_ik14 == true_ik else 0.0 for c in cands], dtype=np.float32
            )

            in_bio = bool(meta.get("in_biocore", False))
            if split_str in {VAL_CLASS1A_SPLIT, VAL_CLASS1B_SPLIT, LOCKBOX_TIMSTOF_SPLIT}:
                nov_cls = 1
            elif in_bio:
                nov_cls = 2
            else:
                nov_cls = 3

            is_tims = any(
                "tims" in str(v).lower()
                for v in grp["instrument_type"].tolist()
                if v is not None
            )
            bags_out.append(
                RerankerBagSample(
                    molecule_id=mol_id,
                    metric_ik14=true_ik,
                    split=split_str,
                    candidate_ik14s=[c.metric_ik14 for c in cands],
                    candidate_smiles=[c.canonical_smiles for c in cands],
                    features=x_mat,
                    labels=labels,
                    cluster_id=meta.get("cluster_id"),
                    true_formula=true_formula or None,
                    in_biocore=in_bio,
                    is_timstof=is_tims,
                    has_fluorine=bool(meta.get("has_fluorine", False)),
                    adducts=used_adducts,
                    novelty_class=nov_cls,
                )
            )
    finally:
        if structure_index is not None:
            structure_index.close()

    return bags_out


def run_train_reranker(
    data_dir: str | Path,
    out_dir: str | Path,
    task_cfg: MetaRerankerTaskConfig | None = None,
    bags_input: str | Path | None = None,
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
    """Train Stage 3 CV meta-reranker and optimize mild tail hedging across 5 prior mixes."""
    t0 = time.perf_counter()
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
        if max_bags is not None:
            bags = bags[: int(max_bags)]
    else:
        bags = extract_reranker_bags_from_prepared(
            prepared_dir=data_dir,
            allowed_splits=DEFAULT_RERANKER_SPLITS,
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
            allow_lockbox=False,
        )
        save_reranker_bags(bags, out_path / "extracted_reranker_bags.pkl")

    assert_no_split_leakage(bags)
    split_counts = group_split_check(bags)

    reranker = Stage3MetaReranker(
        cfg=cfg.reranker,
        omp_num_threads=cfg.runtime.omp_num_threads,
    )
    fit_summary = reranker.fit(bags)

    tuned_alloc: SlotAllocatorConfig = cfg.allocator
    minimax_scores: dict[str, float] = {k: 0.0 for k in PRIOR_MIXES_5}
    usable = [b for b in bags if b.features.shape[0] > 0]
    if cfg.allocator.enable_minimax_hedge and usable:
        cands_by_bag = [_candidates_from_bag_sample(b) for b in usable]
        probs_by_bag: list[np.ndarray] = []
        p_none_by_bag: list[float] = []
        fmap_by_bag: list[dict[str, float]] = []
        for b in usable:
            probs, _raw, p_none = reranker.predict_bag(
                b.features, molecule_id=b.molecule_id, use_oof_fold_if_present=True
            )
            probs_by_bag.append(probs)
            p_none_by_bag.append(p_none)
            fmap_by_bag.append({(b.true_formula or ""): 1.0} if b.true_formula else {})
        tuned_alloc, minimax_scores = optimize_tail_hedging_minimax(
            bags=usable,
            candidates_by_bag=cands_by_bag,
            reranker_probs_by_bag=probs_by_bag,
            base_cfg=cfg.allocator,
            formula_probs_by_bag=fmap_by_bag,
            p_none_by_bag=p_none_by_bag,
        )

    reranker_dir = reranker.save(out_path / "reranker")
    alloc_path = out_path / "allocator_config.json"
    alloc_path.write_text(
        json.dumps(tuned_alloc.model_dump(mode="json"), indent=2), encoding="utf-8"
    )

    report = {
        "reranker_dir": str(reranker_dir),
        "allocator_config_path": str(alloc_path),
        "split_group_counts": split_counts,
        "fit_summary": fit_summary,
        "minimax_5mix_oof_mrr25": minimax_scores,
        "worst_case_5mix_oof_mrr25": min(minimax_scores.values()) if minimax_scores else 0.0,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    (out_path / "train_reranker_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
