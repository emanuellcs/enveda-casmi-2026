"""Shared pytest path fixtures for specworld."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
CONFIGS_DIR = REPO_ROOT / "configs"
