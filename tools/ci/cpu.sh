#!/usr/bin/env bash
# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#
# CI, cpu tier: what every change must pass on a machine without a GPU.
#
#   bash tools/ci/cpu.sh                      # every test that needs no GPU
#   bash tools/ci/cpu.sh cpu -L '^quick$'     # the arguments after the preset go to ctest
#
# CPU-only build (the float64 reference backend), then the tests of the cpu preset: the reference against
# transformers, the tokenizer, the golden tests on cpu_ref, the layering and numerics checks.
#  Output in logs/ci/: the log (<preset>.log) and ctest's JUnit report (ctest.xml).
set -euo pipefail
cd "$(dirname "$0")/../.."
PRESET=${1:-cpu}
case "$PRESET" in
  cpu) ;;
  *) echo "usage: bash tools/ci/cpu.sh [cpu] [ctest arguments...]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
mkdir -p logs/ci
exec > >(tee "logs/ci/$PRESET.log") 2>&1
echo "== flyx CI, $PRESET, $(git rev-parse --short HEAD), $(date -u +%Y-%m-%dT%H:%MZ)"
SECONDS=0
# Native Rust UI (apps/flyx-ui/) is tested separately in .github/workflows/ui.yml.
cmake --preset "$PRESET" ${FLYX_CI_CACHE_PROGRAM:+"-DFLYX_CACHE_PROGRAM=$FLYX_CI_CACHE_PROGRAM"} \
  -DFLYX_BUILD_UI=OFF
cmake --build --preset cpu
echo "== $PRESET: configure and build ${SECONDS}s"
SECONDS=0
# ctest reads a relative --output-junit against the build directory: name it from here.
ctest --preset "$PRESET" --output-junit "$PWD/logs/ci/ctest.xml" "$@"
echo "== $PRESET: ctest ${SECONDS}s"
echo "== $PRESET: ok"
