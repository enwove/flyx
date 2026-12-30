#!/usr/bin/env bash
# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
# Ninja's -o names the target even for generated sources and precompiled headers.
set -eu
module=engine
previous=
for arg in "$@"; do
  if [[ "$previous" == -o ]]; then
    case "$arg" in
      tests/*|bench/*) module=tests ;;
      backends/*|CMakeFiles/flyx_cuda_cold_cpu.dir/*|CMakeFiles/flyx-cpu_ref.dir/*) module=backends ;;
      CMakeFiles/flyx_models.dir/*) module=models ;;
    esac
    break
  fi
  previous=$arg
done
export CCACHE_DIR="$CCACHE_DIR/$module"
exec ccache "$@"
