"""Tests for YAML config hierarchy, environment interpolation, seeding, and CLI."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from conftest import CONFIGS_DIR
from specworld.config import assert_rdkit_version, load_config, seed_everything
from specworld.pipelines import cli


def test_python_and_rdkit_pin() -> None:
    """Verify Python 3.12 runtime and exact RDKit 2026.03.3 pin."""
    assert sys.version_info[:2] == (3, 12)
    assert assert_rdkit_version() == "2026.03.3"


def test_load_base_config_and_env_interpolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ${VAR} interpolation resolves defaults and overrides from env."""
    monkeypatch.delenv("SPECWORLD_DATA_DIR", raising=False)
    monkeypatch.delenv("SPECWORLD_OUT_DIR", raising=False)
    cfg_default = load_config(base_config_path=CONFIGS_DIR / "base.yaml")
    assert cfg_default.paths.data_dir == Path("./data")
    assert cfg_default.paths.out_dir == Path("./artifacts")
    assert cfg_default.paths.cache_dir == Path("./artifacts/cache")

    monkeypatch.setenv("SPECWORLD_DATA_DIR", "/tmp/casmi_data")
    monkeypatch.setenv("SPECWORLD_OUT_DIR", "/tmp/casmi_out")
    cfg_env = load_config(base_config_path=CONFIGS_DIR / "base.yaml")
    assert cfg_env.paths.data_dir == Path("/tmp/casmi_data")
    assert cfg_env.paths.out_dir == Path("/tmp/casmi_out")
    assert cfg_env.paths.cache_dir == Path("/tmp/casmi_out/cache")


def test_task_config_and_cli_override_precedence(tmp_path: Path) -> None:
    """Verify precedence: base.yaml < task YAML < CLI overrides."""
    task_yaml = tmp_path / "task.yaml"
    task_yaml.write_text("repro:\n  seed: 123\nruntime:\n  num_workers: 4\n", encoding="utf-8")

    cfg_task = load_config(
        task_config_path=task_yaml,
        base_config_path=CONFIGS_DIR / "base.yaml",
    )
    assert cfg_task.repro.seed == 123
    assert cfg_task.runtime.num_workers == 4

    cfg_cli = load_config(
        task_config_path=task_yaml,
        base_config_path=CONFIGS_DIR / "base.yaml",
        overrides=["repro.seed=999"],
    )
    assert cfg_cli.repro.seed == 999
    assert cfg_cli.runtime.num_workers == 4


def test_extra_keys_rejected(tmp_path: Path) -> None:
    """Verify Pydantic extra='forbid' rejects unknown configuration fields."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("repro:\n  unknown_key: true\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(task_config_path=bad_yaml, base_config_path=CONFIGS_DIR / "base.yaml")


def test_seed_everything_determinism() -> None:
    """Verify repeated calls with the same seed reproduce identical RNG streams."""
    seed_everything(123)
    py_a = random.random()
    np_a = np.random.rand(4)

    seed_everything(123)
    py_b = random.random()
    np_b = np.random.rand(4)

    assert py_a == py_b
    assert np.array_equal(np_a, np_b)


def test_cli_check_env(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify CLI check-env command emits valid JSON with pinned RDKit version."""
    exit_code = cli.main(["check-env", "--config", str(CONFIGS_DIR / "base.yaml")])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rdkit_version"] == "2026.03.3"
    assert payload["python_version"].startswith("3.12.")
    assert payload["seed"] == 42
