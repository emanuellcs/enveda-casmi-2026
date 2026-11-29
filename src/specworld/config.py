"""Typed YAML configuration loader, reproducibility seeding, and RDKit pin checks."""

from __future__ import annotations

import importlib
import importlib.util
import os
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar, overload

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from specworld import EXPECTED_RDKIT_VERSION

TConfig = TypeVar("TConfig", bound="BaseConfig")

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z0-9_]+)\}")
_DEFAULT_ENV_VARS: dict[str, str] = {
    "SPECWORLD_DATA_DIR": "./data",
    "SPECWORLD_OUT_DIR": "./artifacts",
}


class PathsConfig(BaseModel):
    """Filesystem root directories resolved from YAML and environment variables."""

    model_config = ConfigDict(extra="forbid")

    data_dir: Path
    out_dir: Path
    cache_dir: Path


class ReproConfig(BaseModel):
    """Deterministic RNG settings across Python, NumPy, and optional PyTorch."""

    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    deterministic: bool = True


class RuntimeConfig(BaseModel):
    """Pinned runtime invariants and worker threading limits."""

    model_config = ConfigDict(extra="forbid")

    expected_rdkit_version: str = EXPECTED_RDKIT_VERSION
    num_workers: int = 2
    omp_num_threads: int = 2


class BaseConfig(BaseModel):
    """Root configuration schema inherited by all task YAML configs."""

    model_config = ConfigDict(extra="forbid")

    repro: ReproConfig = Field(default_factory=ReproConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    paths: PathsConfig


def deep_merge_dicts(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge nested mappings where override keys take precedence."""
    merged: dict[str, Any] = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], Mapping) and isinstance(val, Mapping):
            merged[key] = deep_merge_dicts(merged[key], val)
        else:
            merged[key] = val
    return merged


def interpolate_env_vars(value: Any, defaults: Mapping[str, str] | None = None) -> Any:
    """Expand ${VAR} placeholders across nested YAML structures."""
    fallback = _DEFAULT_ENV_VARS if defaults is None else defaults
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            if var_name in os.environ:
                return os.environ[var_name]
            if var_name in fallback:
                return fallback[var_name]
            raise KeyError(f"Unset environment variable placeholder: {var_name}")

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [interpolate_env_vars(item, fallback) for item in value]
    if isinstance(value, dict):
        return {k: interpolate_env_vars(v, fallback) for k, v in value.items()}
    return value


def parse_cli_overrides(items: Sequence[str]) -> dict[str, Any]:
    """Parse dotted key=value CLI overrides into a nested dictionary."""
    result: dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid override {item!r}: expected dotted key=value")
        raw_key, raw_val = item.split("=", 1)
        parts = [part.strip() for part in raw_key.split(".")]
        if not raw_key.strip() or any(not part for part in parts):
            raise ValueError(f"Invalid override key path in {item!r}")
        parsed_val = yaml.safe_load(raw_val)
        cursor = result
        for part in parts[:-1]:
            existing = cursor.get(part)
            if existing is None:
                nxt: dict[str, Any] = {}
                cursor[part] = nxt
                cursor = nxt
            elif isinstance(existing, dict):
                cursor = existing
            else:
                raise ValueError(f"Override path collision at {part!r} in {item!r}")
        cursor[parts[-1]] = parsed_val
    return result


def _read_yaml_mapping(path: str | Path) -> dict[str, Any]:
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML in {resolved} must be a mapping")
    return data


@overload
def load_config(
    task_config_path: str | Path | None = None,
    base_config_path: str | Path = "configs/base.yaml",
    overrides: Sequence[str] | None = None,
    config_cls: None = None,
) -> BaseConfig: ...


@overload
def load_config(
    task_config_path: str | Path | None = None,
    base_config_path: str | Path = "configs/base.yaml",
    overrides: Sequence[str] | None = None,
    config_cls: type[TConfig] = ...,
) -> TConfig: ...


def load_config(
    task_config_path: str | Path | None = None,
    base_config_path: str | Path = "configs/base.yaml",
    overrides: Sequence[str] | None = None,
    config_cls: type[TConfig] | None = None,
) -> BaseConfig | TConfig:
    """Load and validate config with precedence: base YAML < task YAML < CLI overrides."""
    merged = _read_yaml_mapping(base_config_path)
    if task_config_path is not None:
        merged = deep_merge_dicts(merged, _read_yaml_mapping(task_config_path))
    if overrides:
        merged = deep_merge_dicts(merged, parse_cli_overrides(overrides))
    expanded = interpolate_env_vars(merged)
    target_cls: type[BaseConfig] = BaseConfig if config_cls is None else config_cls
    return target_cls.model_validate(expanded)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed standard RNGs and configure PyTorch determinism when installed."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    if importlib.util.find_spec("torch") is not None:
        torch = importlib.import_module("torch")
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic and hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def assert_rdkit_version(expected: str = EXPECTED_RDKIT_VERSION) -> str:
    """Assert that the active RDKit runtime matches the pinned competition release."""
    rdkit = importlib.import_module("rdkit")
    actual = str(rdkit.__version__)
    if actual != expected:
        raise RuntimeError(f"RDKit version mismatch: expected {expected}, got {actual}")
    return actual
