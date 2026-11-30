#!/usr/bin/env bash
# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#
# Prepare a fresh Linux GPU machine (Ubuntu 24.04 with the CUDA 13 toolkit, e.g. nvidia/cuda:13.0.2-devel-ubuntu24.04)
# for run_tiers.sh: build tools, the Hugging Face CLI, and flyx built from a source tarball of the commit to measure.
#
#   git archive --format=tar.gz -o flyx-src.tgz COMMIT          # on your machine
#   scp flyx-src.tgz root@HOST:/root/
#   ssh root@HOST 'mkdir -p /root/flyx && tar xzf /root/flyx-src.tgz -C /root/flyx &&
#     bash /root/flyx/bench/tiers/setup_box.sh'
#
# Builds flyx-cli, the CUDA backend and kld into $FLYX_SRC/build (default: this script's checkout) for this
# machine's GPU, Release, without the tuning candidates. Logs go to $LOGS (default $HOME/logs).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
FLYX_SRC=${FLYX_SRC:-$(cd "$HERE/../.." && pwd)}
LOGS=${LOGS:-$HOME/logs}
mkdir -p "$LOGS"
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  git cmake ninja-build build-essential pkg-config python3 python3-pip curl libcurl4-openssl-dev libssl-dev \
  > "$LOGS/apt.log" 2>&1
echo "apt=$?"
pip3 install -q --break-system-packages "huggingface_hub[cli]" > "$LOGS/pip.log" 2>&1
echo "pip=$?"
cmake -S "$FLYX_SRC" -B "$FLYX_SRC/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DFLYX_TUNE_CANDIDATES=OFF \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc > "$LOGS/cfg.log" 2>&1 &&
  cmake --build "$FLYX_SRC/build" -j "$(nproc)" --target flyx-cli flyx-cuda kld > "$LOGS/build.log" 2>&1
build=$?
echo "build=$build"
ls "$FLYX_SRC/build/bin"
exit $build  # the build's status: an earlier build's bin/ is no success
