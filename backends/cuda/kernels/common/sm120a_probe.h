// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure probe sequence and host TMA helpers for sm_120a-only GEMM kernels: requires strictly CC 12.0 (120a-real SASS
// has no minor-version forward compatibility), always clears sticky CUDA errors after probing attributes or setting
// dynamic shared memory, caches probe results per device, and looks up / encodes 2D CUtensorMap descriptors.
#pragma once

#if defined(__CUDACC__) || defined(CUDA_VERSION)
#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#endif

namespace flyx::cuda {

template <class HasEncode, class GetAttr, class SetSmem, class ClearErr>
inline bool gemm_q8_0_tma_probe_ok(int major, int minor, HasEncode&& has_encode, GetAttr&& get_attr,
                                   SetSmem&& set_smem, ClearErr&& clear_err) {
  if (major != 12 || minor != 0 || !has_encode()) return false;
  auto prep = [&](int idx) {
    const bool image = get_attr(idx);
    clear_err();
    if (!image) return false;
    const bool ok = set_smem(idx);
    if (!ok) clear_err();
    return ok;
  };
  return prep(0) && prep(1);
}

#if defined(__CUDACC__) || defined(CUDA_VERSION)

using TmaEncodeTiledFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                      const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                      CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline TmaEncodeTiledFn tma_encode_tiled_fn() {
  static const TmaEncodeTiledFn f = [] {
    void* q = nullptr;
    cudaDriverEntryPointQueryResult r{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
        r != cudaDriverEntryPointSuccess) {
      cudaGetLastError();
      return TmaEncodeTiledFn(nullptr);
    }
    return reinterpret_cast<TmaEncodeTiledFn>(q);
  }();
  return f;
}

// A CUtensorMap as a kernel's argument.
struct alignas(64) TmaMap {
  unsigned long long w[16];
};
static_assert(sizeof(TmaMap) == sizeof(CUtensorMap), "a map argument is the driver's map");

// 2D map of `outer` rows of `inner` elements (`pitch` bytes apart), boxes of `[box_outer][box_inner]`; out-of-bounds
// reads return zeros.
inline bool tma_encode_2d(TmaMap* out, CUtensorMapDataType type, const void* base, uint64_t inner, uint64_t outer,
                          uint64_t pitch, uint32_t box_inner, uint32_t box_outer, CUtensorMapSwizzle swizzle,
                          CUtensorMapL2promotion l2) {
  const TmaEncodeTiledFn f = tma_encode_tiled_fn();
  if (!f) return false;
  CUtensorMap cm{};
  const cuuint64_t dim[2] = {cuuint64_t(inner), cuuint64_t(outer)};
  const cuuint64_t stride[1] = {cuuint64_t(pitch)};
  const cuuint32_t box[2] = {cuuint32_t(box_inner), cuuint32_t(box_outer)};
  const cuuint32_t es[2] = {1, 1};
  if (f(&cm, type, 2, const_cast<void*>(base), dim, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
    return false;
  std::memcpy(out, &cm, sizeof(*out));
  return true;
}

// Byte matrix [rows][cols] (cols bytes a row), boxes of [box_rows][box_cols].
inline bool tma_encode_2d_u8(TmaMap* out, const void* base, uint64_t cols, uint64_t rows, uint32_t box_cols,
                             uint32_t box_rows, CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2) {
  return tma_encode_2d(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, base, cols, rows, cols, box_cols, box_rows, swizzle, l2);
}

// Per-device cached probe state: each kernel family owns its own static instance so probing one never masks another.
struct Sm120aProbeCache {
  static constexpr int kMaxDevices = 64;
  std::atomic<int8_t> known[kMaxDevices]{};  // 0 not probed yet, 1 no, 2 yes
  std::mutex mu;

  template <class ProbeFn>
  bool get_or_probe(ProbeFn&& probe) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
      cudaGetLastError();
      return false;
    }
    if (const int8_t k = known[dev].load(std::memory_order_acquire)) return k == 2;
    std::lock_guard<std::mutex> lock(mu);
    if (const int8_t k = known[dev].load(std::memory_order_relaxed)) return k == 2;
    const bool ok = probe(dev);
    known[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
  }

  template <class GetAttr, class SetSmem>
  bool probe_tma(GetAttr&& get_attr, SetSmem&& set_smem) {
    return get_or_probe([&](int dev) {
      int major = 0, minor = 0;
      if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
          cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
      }
      return gemm_q8_0_tma_probe_ok(
          major, minor, [] { return tma_encode_tiled_fn() != nullptr; }, get_attr, set_smem,
          [] { cudaGetLastError(); });
    });
  }
};

#endif  // defined(__CUDACC__) || defined(CUDA_VERSION)

}  // namespace flyx::cuda
