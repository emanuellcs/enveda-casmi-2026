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
from specworld.pipelines.prepare_data import run_prepare_data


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
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
