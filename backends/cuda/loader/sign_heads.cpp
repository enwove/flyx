// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The 1-bit copies of the heads that drafts pick their candidates from.
#include <algorithm>
#include <vector>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/cuda_alloc.h"

namespace flyx::cuda {

// Whether drafts pick their candidates from a 1-bit copy of head h (draft_pick, draft_head=pick): a head of whole
// groups of 128 values and kDraftPickFloats tokens or more, bf16 or packed (GGML blocks or NVFP4 planes), of any
// width (the 1-bit scans take K a span of 128 at a time, draft_score_bf16 a bf16 candidate row 4096 values at a time).
bool want_sign_head(const HeadBlock& h, const BackendOptions& o) {
  const bool packed = h.wb.data || h.wn.q;
  return !o.full_draft_head && (h.w || packed) && h.hidden % 128 == 0 && h.vocab >= kDraftPickFloats;
}

// Compute a 1-bit SignHead for a bf16 matrix (w), a packed GGML BlockMat (wb) or NVFP4 planes (fp4: q, s, rs) into
// pre-allocated dst_bits / dst_scales (in device memory when to_device is true, else host memory via temporary GPU
// staging).  Packed rows are made float32 a run at a time (embed_blocks, embed_fp4) and signed from those values.
bool build_sign_head_into(flyx_bmodel* m, const bf16* w, const BlockMat* wb, int N, int K, uint32_t* dst_bits,
                          bf16* dst_scales, bool to_device, const char* what, const Lin* fp4) {
  const bool fp4_rows = fp4 && fp4->q && fp4->s && fp4->rs;
  if ((!w && !(wb && wb->data) && !fp4_rows) || N < kDraftPickFloats || K % 128 != 0 || !dst_bits || !dst_scales)
    return false;
  const size_t tiled = size_t(N + 255) / 256 * 256;  // whole tiles of 256 rows
  const size_t bits_bytes = tiled * size_t(K) / 32 * sizeof(uint32_t);
  const size_t scales_bytes = tiled * size_t(K) / 64 * sizeof(bf16);
  // Device allocations and host ids outlive stream_g so unwinding always syncs st before freeing them.
  struct DeviceGuard {
    void* p = nullptr;
    ~DeviceGuard() {
      if (p) cudaFree(p);
    }
  } tmp_bits_g, tmp_scales_g, dids_g, rows_g;
  std::vector<int> ids;
  struct StreamGuard {
    cudaStream_t st = nullptr;
    ~StreamGuard() {
      if (st) {
        (void)cudaStreamSynchronize(st);
        cudaStreamDestroy(st);
      }
    }
  } stream_g;
  if (create_stream_flags(&stream_g.st, cudaStreamDefault) != cudaSuccess) {
    stream_g.st = nullptr;
    (void)cudaGetLastError();
    return false;
  }
  cudaStream_t st = stream_g.st;
  SignHead dev_out{dst_bits, dst_scales};
  if (!to_device) {
    if (cuda_alloc_device(&tmp_bits_g.p, bits_bytes) != cudaSuccess ||
        cuda_alloc_device(&tmp_scales_g.p, scales_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      if (m->verbose)
        std::fprintf(stderr, "flyx-cuda: no room to build 1-bit %s (%.0f MiB); reading full matrix\n", what,
                     double(bits_bytes + scales_bytes) / 1048576.0);
      return false;
    }
    dev_out.bits = static_cast<uint32_t*>(tmp_bits_g.p);
    dev_out.scales = static_cast<bf16*>(tmp_scales_g.p);
  }
  if (w) {
    make_sign_head(w, N, K, &dev_out, st);
  } else {
    constexpr int kRun = 1024;
    const int run_rows = std::min(kRun, N);
    if (cuda_alloc_device(&dids_g.p, sizeof(int) * size_t(N)) != cudaSuccess ||
        cuda_alloc_device(&rows_g.p, sizeof(float) * size_t(run_rows) * size_t(K)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    ids.resize(size_t(N));
    for (int i = 0; i < N; ++i) ids[size_t(i)] = i;
    int* dids = static_cast<int*>(dids_g.p);
    float* rows = static_cast<float*>(rows_g.p);
    CK(cudaMemcpyAsync(dids, ids.data(), sizeof(int) * size_t(N), cudaMemcpyHostToDevice, st));
    for (int n0 = 0; n0 < N; n0 += kRun) {
      const int n = std::min(kRun, N - n0);
      if (wb && wb->data) embed_blocks(dids + n0, *wb, K, rows, n, st);
      else embed_fp4(dids + n0, fp4->q, fp4->s, fp4->rs, K, rows, n, st);
      make_sign_head_rows(rows, n0, n, K, &dev_out, st);
    }
  }
  if (!to_device) {
    CK(cudaMemcpyAsync(dst_bits, dev_out.bits, bits_bytes, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(dst_scales, dev_out.scales, scales_bytes, cudaMemcpyDeviceToHost, st));
  }
  CK(cudaStreamSynchronize(st));
  if (m->verbose)
    std::fprintf(stderr, "flyx-cuda: 1-bit %s (%.1f MB) for two-stage draft screening\n", what,
                 sign_head_bytes(N, K) / 1e6);
  return true;
}

}  // namespace flyx::cuda
