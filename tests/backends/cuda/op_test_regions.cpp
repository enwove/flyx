// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The backend's regions the kernel tests run (op_test.cuh): a host translation unit, as the region headers include
// core headers, which no CUDA translation unit includes.
#include "backends/cuda/regions/layers.h"

namespace flyx::optest {

void region_gemm(const float* x, int ldx, const flyx::cuda::Lin& W, int N, int K, float* y, int ldy, int rows,
                 bool accumulate, const flyx::cuda::Launch& L) {
  flyx::cuda::gemm(x, ldx, W, N, K, y, ldy, rows, accumulate, L);
}

void region_mlp(float* x, const flyx::cuda::MlpBlock& f, int R, float* h, float* proj, int ld_proj, float* act,
                int ld_act, const flyx::cuda::Launch& L, bool fused, float* branch) {
  flyx::cuda::RowView v;
  v.b.x = x;
  v.b.h = h;
  v.b.proj = proj;
  v.b.act = act;
  v.ld_proj = ld_proj;
  v.ld_act = ld_act;
  v.L = L;
  flyx::cuda::mlp(v, f, R, fused, {.branch = branch});
}

}  // namespace flyx::optest
