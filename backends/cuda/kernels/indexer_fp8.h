// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A DSA indexer's prompt passes on FP8 tensor cores (KernelOptions::flash_fp8; indexer_fp8.cu), for qsa_score_groups
// and qsa_score_and_select (launchers/qsa.cuh has their contract).
#pragma once

#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/qsa.cuh"

namespace flyx::cuda {

// Whether a launch's rows are scored here: a prompt pass's chain (prefill_tc: more than 16 rows; no tree) under
// flash_fp8, 4 heads of 128 dims (8 too in a build with the tuning candidates), binary16 keys, proj on 16 bytes.  Among
// such passes nothing of it depends on the pass's rows or position.
bool dsa_fp8_takes(const SparseIndex& ix, const float* proj, const IndexCache& cache, const TreeRows* tree,
                   bool prefill_tc, const Launch* L);
// Rows [first, first + n)'s scores into scores[n, stride], as qsa_score_groups.
void dsa_fp8_scores(const SparseIndex& ix, const float* proj, const IndexCache& cache, int first, int n, float* scores,
                    int stride, const DevParams* p, cudaStream_t st);
// What qsa_select_groups selects over those scores, without storing them; `work` holds `floats` floats.  False (nothing
// launched) where that is less than a row's work, or keep or stride is past what the kernels take.
bool dsa_fp8_select(const SparseIndex& ix, const float* proj, const IndexCache& cache, int first, int n, float* work,
                    size_t floats, int stride, int* selected, const DevParams* p, cudaStream_t st, void* key_scratch,
                    size_t key_bytes);

}  // namespace flyx::cuda
