"""AST enforcement tests preserving the zero-PyTorch chemistry boundary."""

from __future__ import annotations

import ast
from pathlib import Path

from conftest import SRC_DIR

FORBIDDEN_ROOTS = frozenset(
    {
        "torch",
        "torchvision",
        "torchaudio",
        "lightning",
        "pytorch_lightning",
        "cuda",
        "triton",
    }
)


def find_forbidden_imports(source: str) -> list[str]:
    """Return sorted forbidden root module names imported in Python source."""
    tree = ast.parse(source)
    hits: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in FORBIDDEN_ROOTS:
                    hits.add(root)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            root = node.module.split(".", 1)[0]
            if root in FORBIDDEN_ROOTS:
                hits.add(root)
    return sorted(hits)


def test_chemistry_has_zero_torch_imports() -> None:
    """Verify no module inside specworld.chemistry imports PyTorch or CUDA."""
    chem_dir = SRC_DIR / "specworld" / "chemistry"
    py_files = sorted(chem_dir.rglob("*.py"))
    assert py_files, f"Expected Python files under {chem_dir}"

    violations: dict[Path, list[str]] = {}
    for path in py_files:
        found = find_forbidden_imports(path.read_text(encoding="utf-8"))
        if found:
            violations[path] = found
    assert not violations, f"Forbidden imports in chemistry/: {violations}"


def test_ast_guard_detects_forbidden_imports() -> None:
    """Verify the AST guard detects direct, submodule, and aliased imports."""
    sample = "\n".join(
        [
            "import numpy as np",
            "import torch",
            "from torch.nn import Linear",
            "import lightning.pytorch as L",
        ]
    )
    assert find_forbidden_imports(sample) == ["lightning", "torch"]
