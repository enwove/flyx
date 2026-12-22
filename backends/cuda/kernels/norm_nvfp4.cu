// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt pass's RMS norm straight into the NVFP4 rows the W4A4 GEMMs read (sm_120a; gemm_w4a4.cu): the normed values
// are rounded in the registers that made them, so no float32 rows go to memory and back between the norm and the
// GEMMs' input rounding (rmsnorm_split into Scratch::af32, then quantize_rows_nvfp4).  Built for sm_120a only, in the
// W4A4 kernels' library: the e2m1 conversions are the row quantizer's (nvfp4_rows.cuh).
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/gemm.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/norm.cuh"
#include "backends/cuda/kernels/nvfp4_rows.cuh"

namespace flyx::cuda {
namespace {

// A row a block of 512 threads, as k_rmsnorm (rows.cu) takes it: each thread its values tid, tid + 512, ... in
// registers (n <= kNormCache * 512), their 1 / rms by rms_inv (k_rmsnorm's sums in its order) and each value its
// rms_value product rounded to float32, the value rmsnorm_split stores (f32 non-null: stored too, [row][n]).  Then
// quantize_rows_nvfp4's rounding of those values (nvfp4_rows.cuh, step by step): the row's largest magnitude (a
// maximum, the same whichever threads find it), each 16-value block's from the 16 lanes that hold it (n % 128 == 0: a
// warp's 32 values lie in the row or past it together), the block's scale and factor (nvfp4_block), and every fourth
// lane the codes of its own value and its next three lanes' (nvfp4_codes4: the coalesced quantizer's conversions of
// the same four values, its two bytes where it writes them).  x and w as k_rmsnorm reads them: no const __restrict__
// (numerics.md rule 5: nothing an earlier kernel wrote is read through one).
template <class TIn>
__global__ void __launch_bounds__(512, 2)
    k_rmsnorm_nvfp4(const TIn* x, int ldx, const float* w, float offset, float eps, int n, uint8_t* __restrict__ q,
                    uint8_t* __restrict__ s, float* __restrict__ inv_out, float* __restrict__ f32) {
  pdl_trigger();
  const int r = int(blockIdx.x), tid = int(threadIdx.x), lane = tid & 31;
  const TIn* xr = x + size_t(r) * ldx;
  float v[kNormCache], wv[kNormCache];
  const float inv = rms_inv(xr, w, n, eps, v, wv);
  float bmax[kNormCache];
  float amax = 0.f;
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = tid + u * 512;
    bmax[u] = 0.f;
    if (i < n) {  // the whole warp (n % 128 == 0), so its shuffles take every lane
      v[u] = rms_value<true>(v[u], inv, offset, wv[u]);
      if (f32) f32[size_t(r) * n + i] = v[u];
      float bm = fabsf(v[u]);
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 8));
      bmax[u] = bm;
      amax = fmaxf(amax, bm);
    }
  }
  const float gs = nvfp4_rows::nvfp4_row_scale(block_max(amax));
  if (tid == 0) inv_out[r] = nvfp4_rows::nvfp4_row_inv(gs);
  uint16_t* qr = reinterpret_cast<uint16_t*>(q + size_t(r) * size_t(n >> 1));
  uint8_t* sr = s + size_t(r) * size_t(n >> 4);
#pragma unroll
  for (int u = 0; u < kNormCache; ++u) {
    const int i = tid + u * 512;
    if (i < n) {
      const nvfp4_rows::Nvfp4Block blk = nvfp4_rows::nvfp4_block(bmax[u], gs);
      const float v1 = __shfl_down_sync(0xffffffffu, v[u], 1);
      const float v2 = __shfl_down_sync(0xffffffffu, v[u], 2);
      const float v3 = __shfl_down_sync(0xffffffffu, v[u], 3);
      if ((lane & 3) == 0) qr[i >> 2] = nvfp4_rows::nvfp4_codes4(v[u], v1, v2, v3, blk.fac);
      if ((lane & 15) == 0) sr[i >> 4] = blk.sc;
    }
  }
}

template <class TIn>
void launch_rmsnorm_nvfp4(const TIn* x, int ldx, const float* w, float offset, float eps, int rows, int n, uint8_t* q,
                          uint8_t* s, float* inv, float* f32, cudaStream_t st) {
  if (rows <= 0) return;
  if (!rmsnorm_nvfp4_takes(n)) {  // a caller that did not ask rmsnorm_nvfp4_takes: a bug, not a state to recover from
    std::fprintf(stderr, "flyx-cuda: rmsnorm_nvfp4 takes rows of 128 to %d values, a multiple of 128, on sm_120 (%d)\n",
                 kNormCache * 512, n);
    std::abort();
  }
  k_rmsnorm_nvfp4<TIn><<<rows, 512, 0, st>>>(x, ldx, w, offset, eps, n, q, s, inv, f32);
}

}  // namespace

bool rmsnorm_nvfp4_takes(int n) {
  return n >= 128 && n % 128 == 0 && n <= kNormCache * 512 && gemm_w4a4_supported();
}

void rmsnorm_nvfp4(const float* x, int ldx, const float* w, float offset, float eps, int rows, int n, uint8_t* q,
                   uint8_t* s, float* inv, float* f32, cudaStream_t st) {
  launch_rmsnorm_nvfp4(x, ldx, w, offset, eps, rows, n, q, s, inv, f32, st);
}

void rmsnorm_nvfp4(const bf16* x, int ldx, const float* w, float offset, float eps, int rows, int n, uint8_t* q,
                   uint8_t* s, float* inv, float* f32, cudaStream_t st) {
  launch_rmsnorm_nvfp4(x, ldx, w, offset, eps, rows, n, q, s, inv, f32, st);
}

}  // namespace flyx::cuda
