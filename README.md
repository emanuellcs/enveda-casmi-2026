# specworld: Bidirectional World Model for Enveda CASMI 2026

`specworld` is a Python 3.12 scientific machine learning package for 2D small-molecule structure elucidation from high-resolution LC-MS/MS spectra, built from first principles for the Enveda CASMI 2026 benchmark.

## System Overview

The system combines a unified bidirectional world model (pairwise $\Delta m/z$ peak encoder, multi-spectrum set fusion transformer, cleavage-aware 2D molecular graph backbone, and subformula-basis forward simulator) with three parallel candidate generation routes (spectral library search, Bio-Core+ database retrieval, and delta-formula analog editing plus formula-constrained SAFE generation), ranked via physical forward verification and calibrated MRR@25 slot allocation.

```mermaid
flowchart LR
    SPEC["MS/MS Bag (S_u = 1..16)"] --> PREP["Preprocessing and Stage 1 Formula Engine"]
    PREP --> INV["Inverse Encoder: z_mol, Fingerprint Logits, Element Priors"]
    PREP --> ENG["Engines A / B / C Candidate Generation"]
    INV --> ENG
    ENG --> FWD["Stage 2B: Graph Backbone + Subformula Forward Simulator"]
    FWD --> RANK["Stage 3: Calibrated Reranker and MRR@25 Slot Allocator"]
```

## Repository Layout (Bootstrap Stage)

```text
enveda-casmi-2026/
|-- pyproject.toml
|-- uv.lock
|-- configs/
|   \-- base.yaml
|-- docker/
|   |-- Dockerfile.dev
|   |-- requirements-kaggle.txt
|   \-- build_wheelhouse.sh
|-- src/
|   \-- specworld/
|       |-- __init__.py
|       |-- config.py
|       |-- chemistry/         # Pure Python + RDKit + NumPy (zero PyTorch dependency)
|       \-- pipelines/
|           \-- cli.py
\-- tests/
    |-- conftest.py
    |-- test_dependency_boundary.py
    \-- test_config_and_env.py
```

## Local CPU Docker Development and Verification

All local tests and offline wheelhouse exports run inside a Python 3.12.13 container pinned to `rdkit==2026.3.3`:

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.dev -t specworld:dev .

docker run --rm --platform linux/amd64 -v "$PWD:/workspace" specworld:dev \
  pytest -v --strict-markers

docker run --rm --platform linux/amd64 -v "$PWD:/workspace" specworld:dev \
  ruff check src tests

docker run --rm --platform linux/amd64 -v "$PWD:/workspace" specworld:dev \
  mypy src

docker run --rm --platform linux/amd64 -v "$PWD:/workspace" specworld:dev \
  specworld check-env --config configs/base.yaml
```

## Offline Kaggle Wheelhouse Export

Build and verify the `manylinux_x86_64` Python 3.12 offline wheelhouse outside the repository tree:

```bash
docker run --rm --platform linux/amd64 \
  -v "$PWD:/workspace" \
  -v "/tmp/specworld-wheels:/tmp/wheelhouse" \
  specworld:dev bash docker/build_wheelhouse.sh /tmp/wheelhouse

docker run --rm --platform linux/amd64 --network=none \
  -v "/tmp/specworld-wheels:/wheels:ro" \
  python:3.12.13-slim-bookworm bash -c \
  "pip install --no-index --find-links=/wheels rdkit==2026.3.3 specworld && python -c 'import rdkit, specworld; assert rdkit.__version__ == \"2026.03.3\"'"
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
