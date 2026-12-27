// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CUDA kernels as host-callable launchers, all of them: for the runtime, the tests and the benchmarks.  A kernel
// file includes the families it defines and calls (launchers/<family>.cuh), never this header, so that a change to one
// family rebuilds that family alone (tools/check_layering.py).
//
// Conventions
//   * activations are float32 row-major [rows, n]; weights bf16 [N, K] row-major
//   * anything that changes between rounds (positions, anchor, ring slot, the
//     recurrent-state slot) is read on the device from DevParams, so a round
//     can be captured once in a CUDA graph and replayed
//   * every launcher takes the stream to enqueue on and never synchronizes
#pragma once

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/attn_res.cuh"
#include "backends/cuda/kernels/launchers/draft.cuh"
#include "backends/cuda/kernels/launchers/expert_cache.cuh"
#include "backends/cuda/kernels/launchers/gdn.cuh"
#include "backends/cuda/kernels/launchers/gemm.cuh"
#include "backends/cuda/kernels/launchers/gemm_blocks.cuh"
#include "backends/cuda/kernels/launchers/head_planes.cuh"
#include "backends/cuda/kernels/launchers/hyper_connection.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/linear_f32.cuh"
#include "backends/cuda/kernels/launchers/loop_ctrl.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/qsa.cuh"
#include "backends/cuda/kernels/launchers/rel_attention.cuh"
#include "backends/cuda/kernels/launchers/rows.cuh"
#include "backends/cuda/kernels/launchers/sampling.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/shortconv.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/launchers/vision.cuh"
