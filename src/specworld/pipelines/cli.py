"""Unified CLI entrypoint for specworld workflows."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from specworld import __version__
from specworld.config import (
    _read_yaml_mapping,
    assert_rdkit_version,
    deep_merge_dicts,
    interpolate_env_vars,
    load_config,
    parse_cli_overrides,
    seed_everything,
)
from specworld.data.schema import PrepareDataTaskConfig
from specworld.models.formula_head import FormulaHeadConfig, FormulaHeadTaskConfig
from specworld.models.layers import WorldModelConfig, WorldModelTaskConfig
from specworld.models.safe_diffusion import SafeDiffusionTaskConfig
from specworld.pipelines.build_indexes import IndexBuildTaskConfig, run_build_indexes
from specworld.pipelines.evaluate_3tier import run_evaluate_3tier
from specworld.pipelines.infer_kaggle import (
    KaggleInferenceTaskConfig,
    run_infer_kaggle,
    run_infer_merge,
    run_infer_phase1,
    run_infer_shard,
)
from specworld.pipelines.prepare_data import run_prepare_data
from specworld.pipelines.train_diffusion import run_train_diffusion
from specworld.pipelines.train_formula_head import run_train_formula_head
from specworld.pipelines.train_reranker import run_train_reranker
from specworld.pipelines.train_world_model import run_train_world_model
from specworld.ranking.reranker import MetaRerankerTaskConfig


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level specworld argument parser."""
    parser = argparse.ArgumentParser(
        prog="specworld",
        description="CLI entrypoint for Enveda CASMI 2026 structure identification pipelines.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser(
        "check-env",
        help="Verify Python 3.12, pinned RDKit version, config loading, and PyTorch status.",
    )
    check_parser.add_argument(
        "--config",
        default="configs/base.yaml",
        help="Path to base configuration YAML file.",
    )
    check_parser.add_argument(
        "--override",
        nargs="*",
        default=(),
        help="Optional dotted key=value configuration overrides.",
    )

    prep_parser = subparsers.add_parser(
        "prepare-data",
        help="Audit train.parquet, preprocess spectra, build 3-tier splits, and cache H(G) LMDB.",
    )
    prep_parser.add_argument(
        "--base-config",
        default="configs/base.yaml",
        help="Path to base YAML configuration.",
    )
    prep_parser.add_argument(
        "--config",
        default="configs/data/curation.yaml",
        help="Path to data curation YAML configuration.",
    )
    prep_parser.add_argument(
        "--splits-config",
        default="configs/data/splits_3tier.yaml",
        help="Path to 3-tier + Lockbox splits YAML configuration.",
    )
    prep_parser.add_argument("--input", required=True, help="Path to raw train.parquet file.")
    prep_parser.add_argument(
        "--out", required=True, help="Output directory for prepared artifacts."
    )
    prep_parser.add_argument(
        "--skip-lmdb",
        action="store_true",
        help="Skip building molecule_cache.lmdb during preparation.",
    )
    prep_parser.add_argument(
        "--override",
        nargs="*",
        default=(),
        help="Optional dotted key=value configuration overrides.",
    )

    train_wm_parser = subparsers.add_parser(
        "train-world-model",
        help="Train or resume UnifiedWorldModel (Stage A pretraining or Stage B fine-tuning).",
    )
    train_wm_parser.add_argument(
        "--base-config",
        default="configs/base.yaml",
        help="Path to base YAML configuration.",
    )
    train_wm_parser.add_argument(
        "--config",
        default="configs/models/world_model_stage_a.yaml",
        help="Path to WorldModel YAML configuration.",
    )
    train_wm_parser.add_argument(
        "--data-dir",
        required=True,
        help="Directory containing curated_spectra.parquet, molecules.parquet, and optional LMDB.",
    )
    train_wm_parser.add_argument(
        "--out",
        required=True,
        help="Output checkpoint and summary directory.",
    )
    train_wm_parser.add_argument(
        "--resume",
        default="auto",
        help="Resume policy ('auto', 'none', or explicit checkpoint path).",
    )
    train_wm_parser.add_argument(
        "--init-ckpt",
        default=None,
        help="Optional warm-start checkpoint path (e.g. Stage A -> Stage B).",
    )
    train_wm_parser.add_argument(
        "--device",
        default=None,
        help="Optional torch device override (e.g. 'cpu' or 'cuda:0').",
    )
    train_wm_parser.add_argument(
        "--override",
        nargs="*",
        default=(),
        help="Optional dotted key=value configuration overrides.",
    )

    train_fh_parser = subparsers.add_parser(
        "train-formula-head",
        help="Train and calibrate Stage 1 FormulaCrossAttentionHead over frozen WorldModel.",
    )
    train_fh_parser.add_argument(
        "--base-config",
        default="configs/base.yaml",
        help="Path to base YAML configuration.",
    )
    train_fh_parser.add_argument(
        "--config",
        default="configs/models/formula_head.yaml",
        help="Path to FormulaHead YAML configuration.",
    )
    train_fh_parser.add_argument(
        "--world-model-config",
        default="configs/models/world_model_stage_a.yaml",
        help="Path to frozen WorldModel YAML configuration.",
    )
    train_fh_parser.add_argument(
        "--world-model-ckpt",
        default=None,
        help="Optional checkpoint (.pt or .safetensors) for the frozen WorldModel.",
    )
    train_fh_parser.add_argument(
        "--world-model-override",
        nargs="*",
        default=(),
        help="Optional dotted key=value overrides for frozen WorldModel config.",
    )
    train_fh_parser.add_argument(
        "--data-dir",
        required=True,
        help="Directory containing curated_spectra.parquet and molecules.parquet.",
    )
    train_fh_parser.add_argument(
        "--out",
        required=True,
        help="Output checkpoint and summary directory.",
    )
    train_fh_parser.add_argument(
        "--resume",
        default="auto",
        help="Resume policy ('auto', 'none', or explicit checkpoint path).",
    )
    train_fh_parser.add_argument(
        "--device",
        default=None,
        help="Optional torch device override (e.g. 'cpu' or 'cuda:0').",
    )
    train_fh_parser.add_argument(
        "--override",
        nargs="*",
        default=(),
        help="Optional dotted key=value overrides for FormulaHead config.",
    )

    build_idx_parser = subparsers.add_parser(
        "build-indexes",
        help="Build Engine A spectral store and Engine B Bio-Core+/PubChem indexes.",
    )
    build_idx_parser.add_argument(
        "--base-config",
        default="configs/base.yaml",
        help="Base YAML config path.",
    )
    build_idx_parser.add_argument(
        "--config",
        default="configs/retrieval/index_build.yaml",
        help="Retrieval index build YAML config path.",
    )
    build_idx_parser.add_argument(
        "--prepared-dir",
        required=True,
        help="Prepared data directory with spectra.parquet and molecules.parquet.",
    )
    build_idx_parser.add_argument(
        "--out",
        required=True,
        help="Output artifact directory for Engine A, Engine B, and PubChem shards.",
    )
    build_idx_parser.add_argument(
        "--biocore-input",
        default=None,
        help="Optional Parquet/CSV table for Bio-Core+ candidate structures.",
    )
    build_idx_parser.add_argument(
        "--pubchem-input",
        default=None,
        help="Optional Parquet/CSV table for PubChem long-tail structures.",
    )
    build_idx_parser.add_argument(
        "--world-model-config",
        default=None,
        help="Optional WorldModel YAML config used when encoding latents.",
    )
    build_idx_parser.add_argument(
        "--world-model-ckpt",
        default=None,
        help="Optional Stage 1 WorldModel checkpoint for offline latent encoding.",
    )
    build_idx_parser.add_argument(
        "--world-model-override",
        nargs="*",
        default=(),
        help="Optional dotted key=value overrides for WorldModel config.",
    )
    build_idx_parser.add_argument(
        "--device",
        default=None,
        help="Optional compute device override for WorldModel encoding.",
    )
    build_idx_parser.add_argument(
        "--override",
        nargs="*",
        default=(),
        help="Optional dotted key=value overrides for IndexBuildTaskConfig.",
    )

    train_diff_parser = subparsers.add_parser(
        "train-diffusion",
        help="Pretrain or spectrum-align the SAFE Masked Discrete Diffusion / AR decoder.",
    )
    train_diff_parser.add_argument(
        "--base-config",
        default="configs/base.yaml",
        help="Path to base YAML configuration.",
    )
    train_diff_parser.add_argument(
        "--config",
        default="configs/models/safe_diffusion_pretrain.yaml",
        help="Path to SAFE diffusion YAML configuration.",
    )
    train_diff_parser.add_argument(
        "--structures-input",
        default=None,
        help="Optional Parquet table of purified structures for SAFE pretraining.",
    )
    train_diff_parser.add_argument(
        "--world-model-config",
        default="configs/models/world_model_stage_a.yaml",
        help="Path to frozen WorldModel YAML configuration used in stage align.",
    )
    train_diff_parser.add_argument(
        "--world-model-ckpt",
        default=None,
        help="Optional frozen WorldModel checkpoint for SAFE alignment.",
    )
    train_diff_parser.add_argument(
        "--world-model-override",
        nargs="*",
        default=(),
        help="Optional dotted key=value overrides for frozen WorldModel config.",
    )
    train_diff_parser.add_argument(
        "--data-dir",
        required=True,
        help="Directory containing curated_spectra.parquet and molecules.parquet.",
    )
    train_diff_parser.add_argument(
        "--out",
        required=True,
        help="Output checkpoint and summary directory.",
    )
    train_diff_parser.add_argument(
        "--resume",
        default="auto",
        help="Resume policy ('auto', 'none', or explicit checkpoint path).",
    )
    train_diff_parser.add_argument(
        "--init-ckpt",
        default=None,
        help="Optional warm-start SAFE diffusion checkpoint (e.g. pretrain -> align).",
    )
    train_diff_parser.add_argument(
        "--device",
        default=None,
        help="Optional torch device override (e.g. 'cpu' or 'cuda:0').",
    )
    train_diff_parser.add_argument(
        "--override",
        nargs="*",
        default=(),
        help="Optional dotted key=value overrides for SafeDiffusionTaskConfig.",
    )

    tr_rank_parser = subparsers.add_parser(
        "train-reranker",
        help="Train Stage 3 CV meta-reranker and tune 5-mix minimax slot allocator.",
    )
    tr_rank_parser.add_argument("--base-config", default="configs/base.yaml")
    tr_rank_parser.add_argument("--config", default="configs/ranking/meta_reranker.yaml")
    tr_rank_parser.add_argument("--data-dir", required=True)
    tr_rank_parser.add_argument("--out", required=True)
    tr_rank_parser.add_argument("--bags-input", default=None)
    tr_rank_parser.add_argument("--world-model-config", default=None)
    tr_rank_parser.add_argument("--world-model-ckpt", default=None)
    tr_rank_parser.add_argument("--formula-head-config", default=None)
    tr_rank_parser.add_argument("--formula-head-ckpt", default=None)
    tr_rank_parser.add_argument("--diffusion-ckpt", default=None)
    tr_rank_parser.add_argument("--index-dir", default=None)
    tr_rank_parser.add_argument("--mmp-bank", default=None)
    tr_rank_parser.add_argument("--device", default="cpu")
    tr_rank_parser.add_argument("--max-bags", type=int, default=None)
    tr_rank_parser.add_argument("--override", nargs="*", default=())

    eval_parser = subparsers.add_parser(
        "evaluate-3tier",
        help="Evaluate 3-tier generalization, 10 adducts, and 5-mix sensitivity.",
    )
    eval_parser.add_argument("--base-config", default="configs/base.yaml")
    eval_parser.add_argument("--config", default="configs/ranking/meta_reranker.yaml")
    eval_parser.add_argument("--data-dir", required=True)
    eval_parser.add_argument("--reranker-dir", required=True)
    eval_parser.add_argument("--out", required=True)
    eval_parser.add_argument("--bags-input", default=None)
    eval_parser.add_argument("--splits", nargs="*", default=None)
    eval_parser.add_argument("--allow-lockbox", action="store_true")
    eval_parser.add_argument("--allocator-config", default=None)
    eval_parser.add_argument("--world-model-config", default=None)
    eval_parser.add_argument("--world-model-ckpt", default=None)
    eval_parser.add_argument("--formula-head-config", default=None)
    eval_parser.add_argument("--formula-head-ckpt", default=None)
    eval_parser.add_argument("--diffusion-ckpt", default=None)
    eval_parser.add_argument("--index-dir", default=None)
    eval_parser.add_argument("--mmp-bank", default=None)
    eval_parser.add_argument("--device", default="cpu")
    eval_parser.add_argument("--max-bags", type=int, default=None)
    eval_parser.add_argument("--override", nargs="*", default=())

    p1_parser = subparsers.add_parser(
        "infer-phase1",
        help="Run Phase I CPU/MMAP Engine A/B/C1 retrieval and write worker shards.",
    )
    p1_parser.add_argument("--base-config", default="configs/base.yaml")
    p1_parser.add_argument("--config", default="configs/inference/kaggle_dual_t4.yaml")
    p1_parser.add_argument("--test-parquet", required=True)
    p1_parser.add_argument("--work-dir", required=True)
    p1_parser.add_argument("--world-model-config", default=None)
    p1_parser.add_argument("--world-model-ckpt", default=None)
    p1_parser.add_argument("--formula-head-config", default=None)
    p1_parser.add_argument("--formula-head-ckpt", default=None)
    p1_parser.add_argument("--index-dir", default=None)
    p1_parser.add_argument("--mmp-bank", default=None)
    p1_parser.add_argument("--device", default="cpu")
    p1_parser.add_argument("--override", nargs="*", default=())

    sh_parser = subparsers.add_parser(
        "infer-shard",
        help="Run Phase II isolated GPU shard (Engine C2 + Stage 2B + Stage 3 + Top-25).",
    )
    sh_parser.add_argument("--base-config", default="configs/base.yaml")
    sh_parser.add_argument("--config", default=None)
    sh_parser.add_argument("--shard-path", required=True)
    sh_parser.add_argument("--out-parquet", required=True)
    sh_parser.add_argument("--world-model-config", default=None)
    sh_parser.add_argument("--world-model-ckpt", default=None)
    sh_parser.add_argument("--diffusion-ckpt", default=None)
    sh_parser.add_argument("--reranker-dir", default=None)
    sh_parser.add_argument("--allocator-config", default=None)
    sh_parser.add_argument("--bit-priors", default=None)
    sh_parser.add_argument("--watchdog-seconds", type=float, default=None)
    sh_parser.add_argument("--device", default=None)
    sh_parser.add_argument("--override", nargs="*", default=())

    mg_parser = subparsers.add_parser(
        "infer-merge",
        help="Run Phase III shard merge, fallback completeness, and submission validation.",
    )
    mg_parser.add_argument("--manifest", required=True)
    mg_parser.add_argument("--shard-parquets", nargs="+", required=True)
    mg_parser.add_argument("--out", required=True)
    mg_parser.add_argument("--fallback-smiles", default="CCO")

    kg_parser = subparsers.add_parser(
        "infer-kaggle",
        help="Run end-to-end Phase I/II/III memory-separated inference to submission.parquet.",
    )
    kg_parser.add_argument("--base-config", default="configs/base.yaml")
    kg_parser.add_argument("--config", default="configs/inference/kaggle_dual_t4.yaml")
    kg_parser.add_argument("--test-parquet", required=True)
    kg_parser.add_argument("--out", required=True)
    kg_parser.add_argument("--work-dir", default=None)
    kg_parser.add_argument("--world-model-config", default=None)
    kg_parser.add_argument("--world-model-ckpt", default=None)
    kg_parser.add_argument("--formula-head-config", default=None)
    kg_parser.add_argument("--formula-head-ckpt", default=None)
    kg_parser.add_argument("--diffusion-ckpt", default=None)
    kg_parser.add_argument("--reranker-dir", default=None)
    kg_parser.add_argument("--allocator-config", default=None)
    kg_parser.add_argument("--index-dir", default=None)
    kg_parser.add_argument("--mmp-bank", default=None)
    kg_parser.add_argument("--device", default="auto")
    kg_parser.add_argument("--override", nargs="*", default=())
    return parser


def _collect_env_report(config_path: str, overrides: Sequence[str]) -> dict[str, Any]:
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            f"Python 3.12 required, got {sys.version_info.major}.{sys.version_info.minor}"
        )

    cfg = load_config(base_config_path=config_path, overrides=overrides)
    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    rdkit_version = assert_rdkit_version(cfg.runtime.expected_rdkit_version)

    torch_available = importlib.util.find_spec("torch") is not None
    torch_version: str | None = None
    cuda_available = False
    device_count = 0
    arch_list: list[str] = []
    if torch_available:
        torch = importlib.import_module("torch")
        torch_version = str(torch.__version__)
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            device_count = int(torch.cuda.device_count())
            arch_list = list(torch.cuda.get_arch_list())

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return {
        "package_version": __version__,
        "python_version": py_ver,
        "rdkit_version": rdkit_version,
        "torch_available": torch_available,
        "torch_version": torch_version,
        "cuda_available": cuda_available,
        "cuda_device_count": device_count,
        "cuda_arch_list": arch_list,
        "seed": cfg.repro.seed,
        "paths": {
            "data_dir": str(cfg.paths.data_dir),
            "out_dir": str(cfg.paths.out_dir),
            "cache_dir": str(cfg.paths.cache_dir),
        },
    }


def _run_prepare_data_cli(args: argparse.Namespace) -> dict[str, Any]:
    merged = _read_yaml_mapping(args.base_config)
    if args.config:
        merged = deep_merge_dicts(merged, _read_yaml_mapping(args.config))
    if args.splits_config:
        merged = deep_merge_dicts(merged, _read_yaml_mapping(args.splits_config))
    if args.override:
        merged = deep_merge_dicts(merged, parse_cli_overrides(args.override))
    cfg = PrepareDataTaskConfig.model_validate(interpolate_env_vars(merged))

    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    assert_rdkit_version(cfg.runtime.expected_rdkit_version)

    return run_prepare_data(
        input_parquet=Path(args.input),
        out_dir=Path(args.out),
        curation_cfg=cfg.curation,
        splits_cfg=cfg.splits,
        seed=cfg.repro.seed,
        build_lmdb=not bool(args.skip_lmdb),
    )


def _run_train_world_model_cli(args: argparse.Namespace) -> dict[str, Any]:
    merged = _read_yaml_mapping(args.base_config)
    if args.config:
        merged = deep_merge_dicts(merged, _read_yaml_mapping(args.config))
    if args.override:
        merged = deep_merge_dicts(merged, parse_cli_overrides(args.override))
    cfg = WorldModelTaskConfig.model_validate(interpolate_env_vars(merged))

    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    assert_rdkit_version(cfg.runtime.expected_rdkit_version)

    return run_train_world_model(
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out),
        task_cfg=cfg,
        resume=str(args.resume),
        init_ckpt=args.init_ckpt,
        device_str=args.device,
    )


def _run_train_formula_head_cli(args: argparse.Namespace) -> dict[str, Any]:
    merged = _read_yaml_mapping(args.base_config)
    if args.config:
        merged = deep_merge_dicts(merged, _read_yaml_mapping(args.config))
    if args.override:
        merged = deep_merge_dicts(merged, parse_cli_overrides(args.override))
    cfg = FormulaHeadTaskConfig.model_validate(interpolate_env_vars(merged))

    wm_merged = _read_yaml_mapping(args.base_config)
    if args.world_model_config:
        wm_merged = deep_merge_dicts(wm_merged, _read_yaml_mapping(args.world_model_config))
    if args.world_model_override:
        wm_merged = deep_merge_dicts(wm_merged, parse_cli_overrides(args.world_model_override))
    wm_cfg = WorldModelTaskConfig.model_validate(interpolate_env_vars(wm_merged))

    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    assert_rdkit_version(cfg.runtime.expected_rdkit_version)

    return run_train_formula_head(
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out),
        task_cfg=cfg,
        world_model_cfg=wm_cfg.model,
        world_model_ckpt=args.world_model_ckpt,
        resume=str(args.resume),
        device_str=args.device,
    )


def _run_build_indexes_cli(args: argparse.Namespace) -> dict[str, Any]:
    merged = _read_yaml_mapping(args.base_config)
    if args.config:
        merged = deep_merge_dicts(merged, _read_yaml_mapping(args.config))
    if args.override:
        merged = deep_merge_dicts(merged, parse_cli_overrides(args.override))
    cfg = IndexBuildTaskConfig.model_validate(interpolate_env_vars(merged))

    wm_cfg = None
    if args.world_model_ckpt is not None:
        wm_merged = _read_yaml_mapping(args.base_config)
        if args.world_model_config:
            wm_merged = deep_merge_dicts(wm_merged, _read_yaml_mapping(args.world_model_config))
        if args.world_model_override:
            wm_merged = deep_merge_dicts(
                wm_merged, parse_cli_overrides(args.world_model_override)
            )
        wm_cfg = WorldModelTaskConfig.model_validate(interpolate_env_vars(wm_merged)).model

    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    assert_rdkit_version(cfg.runtime.expected_rdkit_version)

    return run_build_indexes(
        prepared_dir=Path(args.prepared_dir),
        out_dir=Path(args.out),
        task_cfg=cfg,
        biocore_input=args.biocore_input,
        pubchem_input=args.pubchem_input,
        world_model_cfg=wm_cfg,
        world_model_ckpt=args.world_model_ckpt,
        device_str=args.device,
    )


def _run_train_diffusion_cli(args: argparse.Namespace) -> dict[str, Any]:
    merged = _read_yaml_mapping(args.base_config)
    if args.config:
        merged = deep_merge_dicts(merged, _read_yaml_mapping(args.config))
    if args.override:
        merged = deep_merge_dicts(merged, parse_cli_overrides(args.override))
    cfg = SafeDiffusionTaskConfig.model_validate(interpolate_env_vars(merged))

    wm_cfg = None
    if args.world_model_ckpt is not None or cfg.train.stage == "align":
        wm_merged = _read_yaml_mapping(args.base_config)
        if args.world_model_config:
            wm_merged = deep_merge_dicts(wm_merged, _read_yaml_mapping(args.world_model_config))
        if args.world_model_override:
            wm_merged = deep_merge_dicts(
                wm_merged, parse_cli_overrides(args.world_model_override)
            )
        wm_cfg = WorldModelTaskConfig.model_validate(interpolate_env_vars(wm_merged)).model

    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    assert_rdkit_version(cfg.runtime.expected_rdkit_version)

    return run_train_diffusion(
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out),
        task_cfg=cfg,
        structures_input=args.structures_input,
        world_model_cfg=wm_cfg,
        world_model_ckpt=args.world_model_ckpt,
        resume=str(args.resume),
        init_ckpt=args.init_ckpt,
        device_str=args.device,
    )


def _merge_yaml_task_dict(
    base_config: str,
    task_config: str | None,
    overrides: Sequence[str],
    fallback_paths: dict[str, str] | None = None,
) -> dict[str, Any]:
    base_p = Path(base_config)
    merged: dict[str, Any]
    if base_p.is_file():
        merged = _read_yaml_mapping(base_config)
    else:
        merged = {
            "paths": fallback_paths
            or {"data_dir": "./data", "out_dir": "./out", "cache_dir": "./out/cache"}
        }
    if task_config is not None and Path(task_config).is_file():
        merged = deep_merge_dicts(merged, _read_yaml_mapping(task_config))
    if overrides:
        merged = deep_merge_dicts(merged, parse_cli_overrides(overrides))
    return dict(interpolate_env_vars(merged))


def _optional_subconfigs(
    base_config: str,
    wm_config: str | None,
    fh_config: str | None = None,
) -> tuple[WorldModelConfig | None, FormulaHeadConfig | None]:
    wm_cfg = None
    if wm_config is not None and Path(wm_config).is_file():
        wm_cfg = WorldModelTaskConfig.model_validate(
            _merge_yaml_task_dict(base_config, wm_config, ())
        ).model
    fh_cfg = None
    if fh_config is not None and Path(fh_config).is_file():
        fh_cfg = FormulaHeadTaskConfig.model_validate(
            _merge_yaml_task_dict(base_config, fh_config, ())
        ).model
    return wm_cfg, fh_cfg


def _run_train_reranker_cli(args: argparse.Namespace) -> dict[str, Any]:
    merged = _merge_yaml_task_dict(args.base_config, args.config, args.override)
    cfg = MetaRerankerTaskConfig.model_validate(merged)
    wm_cfg, fh_cfg = _optional_subconfigs(
        args.base_config, args.world_model_config, args.formula_head_config
    )
    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    assert_rdkit_version(cfg.runtime.expected_rdkit_version)
    return run_train_reranker(
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out),
        task_cfg=cfg,
        bags_input=args.bags_input,
        world_model_cfg=wm_cfg,
        world_model_ckpt=args.world_model_ckpt,
        formula_head_cfg=fh_cfg,
        formula_head_ckpt=args.formula_head_ckpt,
        diffusion_ckpt=args.diffusion_ckpt,
        index_dir=args.index_dir,
        mmp_bank_path=args.mmp_bank,
        device_str=args.device,
        max_bags=args.max_bags,
    )


def _run_evaluate_3tier_cli(args: argparse.Namespace) -> dict[str, Any]:
    merged = _merge_yaml_task_dict(args.base_config, args.config, args.override)
    cfg = MetaRerankerTaskConfig.model_validate(merged)
    wm_cfg, fh_cfg = _optional_subconfigs(
        args.base_config, args.world_model_config, args.formula_head_config
    )
    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    assert_rdkit_version(cfg.runtime.expected_rdkit_version)
    return run_evaluate_3tier(
        data_dir=Path(args.data_dir),
        reranker_dir=Path(args.reranker_dir),
        out_dir=Path(args.out),
        task_cfg=cfg,
        bags_input=args.bags_input,
        splits=args.splits,
        allow_lockbox=bool(args.allow_lockbox),
        allocator_config_path=args.allocator_config,
        world_model_cfg=wm_cfg,
        world_model_ckpt=args.world_model_ckpt,
        formula_head_cfg=fh_cfg,
        formula_head_ckpt=args.formula_head_ckpt,
        diffusion_ckpt=args.diffusion_ckpt,
        index_dir=args.index_dir,
        mmp_bank_path=args.mmp_bank,
        device_str=args.device,
        max_bags=args.max_bags,
    )


def _run_infer_phase1_cli(args: argparse.Namespace) -> dict[str, Any]:
    merged = _merge_yaml_task_dict(args.base_config, args.config, args.override)
    cfg = KaggleInferenceTaskConfig.model_validate(merged)
    wm_cfg, fh_cfg = _optional_subconfigs(
        args.base_config, args.world_model_config, args.formula_head_config
    )
    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    assert_rdkit_version(cfg.runtime.expected_rdkit_version)
    return run_infer_phase1(
        test_parquet=Path(args.test_parquet),
        work_dir=Path(args.work_dir),
        task_cfg=cfg,
        world_model_ckpt=args.world_model_ckpt,
        world_model_cfg=wm_cfg,
        formula_head_ckpt=args.formula_head_ckpt,
        formula_head_cfg=fh_cfg,
        index_dir=args.index_dir,
        mmp_bank_path=args.mmp_bank,
        device_str=args.device,
    )


def _run_infer_shard_cli(args: argparse.Namespace) -> dict[str, Any]:
    shard_p = Path(args.shard_path)
    saved_task = shard_p.parent / "inference_task_config.json"
    overrides = list(args.override)
    if args.watchdog_seconds is not None:
        overrides.append(f"inference.watchdog_max_seconds={float(args.watchdog_seconds)}")

    if args.config is None and not overrides and saved_task.is_file():
        cfg = KaggleInferenceTaskConfig.model_validate(
            json.loads(saved_task.read_text(encoding="utf-8"))
        )
    else:
        merged = _merge_yaml_task_dict(
            args.base_config,
            args.config,
            overrides,
            fallback_paths={
                "data_dir": str(shard_p.parent),
                "out_dir": str(Path(args.out_parquet).parent),
                "cache_dir": str(shard_p.parent / "cache"),
            },
        )
        cfg = KaggleInferenceTaskConfig.model_validate(merged)
    wm_cfg, _ = _optional_subconfigs(args.base_config, args.world_model_config, None)
    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    assert_rdkit_version(cfg.runtime.expected_rdkit_version)
    return run_infer_shard(
        shard_path=shard_p,
        out_parquet=Path(args.out_parquet),
        task_cfg=cfg,
        world_model_ckpt=args.world_model_ckpt,
        world_model_cfg=wm_cfg,
        diffusion_ckpt=args.diffusion_ckpt,
        reranker_dir=args.reranker_dir,
        allocator_config_path=args.allocator_config,
        bit_priors_path=args.bit_priors,
        device_str=args.device,
    )


def _run_infer_kaggle_cli(args: argparse.Namespace) -> dict[str, Any]:
    merged = _merge_yaml_task_dict(args.base_config, args.config, args.override)
    cfg = KaggleInferenceTaskConfig.model_validate(merged)
    wm_cfg, fh_cfg = _optional_subconfigs(
        args.base_config, args.world_model_config, args.formula_head_config
    )
    seed_everything(cfg.repro.seed, deterministic=cfg.repro.deterministic)
    assert_rdkit_version(cfg.runtime.expected_rdkit_version)
    return run_infer_kaggle(
        test_parquet=Path(args.test_parquet),
        out_submission=Path(args.out),
        work_dir=args.work_dir,
        task_cfg=cfg,
        config_path=args.config,
        world_model_ckpt=args.world_model_ckpt,
        world_model_cfg=wm_cfg,
        formula_head_ckpt=args.formula_head_ckpt,
        formula_head_cfg=fh_cfg,
        diffusion_ckpt=args.diffusion_ckpt,
        reranker_dir=args.reranker_dir,
        allocator_config_path=args.allocator_config,
        index_dir=args.index_dir,
        mmp_bank_path=args.mmp_bank,
        device_str=args.device,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI entrypoint and return POSIX exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "check-env":
        report = _collect_env_report(args.config, args.override)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "prepare-data":
        report = _run_prepare_data_cli(args)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "train-world-model":
        report = _run_train_world_model_cli(args)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "train-formula-head":
        report = _run_train_formula_head_cli(args)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "build-indexes":
        report = _run_build_indexes_cli(args)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "train-diffusion":
        report = _run_train_diffusion_cli(args)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "train-reranker":
        report = _run_train_reranker_cli(args)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "evaluate-3tier":
        report = _run_evaluate_3tier_cli(args)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "infer-phase1":
        report = _run_infer_phase1_cli(args)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "infer-shard":
        report = _run_infer_shard_cli(args)
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "infer-merge":
        report = run_infer_merge(
            manifest_path=args.manifest,
            shard_parquets=args.shard_parquets,
            out_submission=args.out,
            fallback_smiles=args.fallback_smiles,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "infer-kaggle":
        report = _run_infer_kaggle_cli(args)
        print(json.dumps(report, indent=2))
        return 0
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
