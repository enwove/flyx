// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the hyper-connection kernels share (hyper_connection.cu: a round's; hc_prefill.cu: a prompt pass's;
// hc_static.cu: the static reads and writes).
#pragma once

#include <initializer_list>
#include <stdexcept>
#include <string>

#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/norm.cuh"

namespace flyx::cuda {

constexpr int kMaxGridY = 65535;

// The kernels of fours read and write four values at a time: hidden a multiple of 4, float32 rows on 16 bytes, bf16 and
// binary16 ones on 8 (null: a row the launch does not use).  Every buffer of the engine is so; other rows are refused.
inline void need_fours(const char* what, int hidden, std::initializer_list<const float*> rows,
                       std::initializer_list<const void*> halves = {}) {
  bool ok = hidden > 0 && hidden % 4 == 0;
  for (const float* p : rows) ok = ok && norm_aligned(p, 16);
  for (const void* p : halves) ok = ok && norm_aligned(p, 8);
  if (!ok) throw std::invalid_argument(std::string("flyx-cuda: ") + what + ": hidden % 4 or rows off 16 bytes");
}

// Where a norm's rows go: staged for the next GEMM (and hc_norm beside them, where asked for), or hc_norm alone.
inline Out hc_norm_out(const char* what, const Launch& L, int rows, int streams, int hidden, bool stage, bool q8,
                       float* hc_norm) {
  if (stage && q8 && hidden % 32 != 0)
    throw std::runtime_error(std::string(what) + ": Q8 staging requires hidden multiple of 32");
  if (!stage && !hc_norm) throw std::runtime_error(std::string(what) + ": no output (hc_norm null and nothing staged)");
  Out o{};
  if (stage) {
    o = split_out(L, rows, streams * hidden, q8);
    o.also = hc_norm;
  } else {
    o.y = hc_norm;
  }
  return o;
}

// v = wide + s x, element by element (k_hc_row's `t += inj_scale * x`).
__device__ __forceinline__ float4 hc_scatter4(float4 v, float s, float4 x) {
  v.x += s * x.x;
  v.y += s * x.y;
  v.z += s * x.z;
  v.w += s * x.w;
  return v;
}

// hc_scatter_rmsnorm of a pass's rows on float32 streams (hc_row_kernel_takes): one block a row, the same bits.
void hc_row_norm(const float* x_scat, const float* inject, float* wide, float* wide_copy, const float* w, float offset,
                 float eps, const Out& o, float* inv_rms_out, int rows, int streams, int hidden, const Launch& L);

}  // namespace flyx::cuda
