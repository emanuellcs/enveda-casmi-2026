#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-/tmp/wheelhouse}"
mkdir -p "$OUT_DIR"

python -m pip wheel --no-deps --no-build-isolation . -w "$OUT_DIR"
python -m pip download \
  --only-binary=:all: \
  -r docker/requirements-kaggle.txt \
  -d "$OUT_DIR"

(
  cd "$OUT_DIR"
  sha256sum *.whl > SHA256SUMS
)
