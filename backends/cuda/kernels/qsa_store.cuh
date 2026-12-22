// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Emulated low-bit host store rounding (QsaCache::host_store) shared between qsa_cache.cu (k_qsa_fetch_store)
// and indexed_attention.cu (on-the-fly fallback when a query reads an uncached position in [sink, q - exact_window)).
#pragma once

#include <cuda_fp8.h>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// Orthonormal Walsh-Hadamard transform of a row of 32 * E values held E per lane (value i * 32 + lane in x[i]):
// its own inverse, preserving every inner product (<Hq, Hk> = <q, k>).  Callers hand it FP8 values already rounded
// (__fmul_rn(e4m3, scale)) so that no product contracts into its first adds: the bits of ops/qsa/store.h.
template <int E>
__device__ __forceinline__ void qsa_walsh_hadamard(float (&x)[E], int lane) {
#pragma unroll
  for (int b = 1; b < 32; b <<= 1)
#pragma unroll
    for (int i = 0; i < E; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, x[i], b);
      x[i] = (lane & b) ? o - x[i] : x[i] + o;
    }
#pragma unroll
  for (int s = 1; s < E; s <<= 1)
#pragma unroll
    for (int i = 0; i < E; ++i)
      if (!(i & s)) {
        const float u = x[i], w = x[i + s];
        x[i] = u + w, x[i + s] = u - w;
      }
  const float scale = __frsqrt_rn(32.f * E);  // correctly rounded (ops/qsa/store.h); 1/16 exactly at hd 256
#pragma unroll
  for (int i = 0; i < E; ++i) x[i] *= scale;
}

__device__ __forceinline__ float qsa_warp_max_abs(float v) {
  v = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Nearest E2M1 value (0, 0.5, 1, 1.5, 2, 3, 4, 6 and their negatives; ties to the even code).
__device__ __forceinline__ float qsa_e2m1_nearest(float v) {
  const float a = fabsf(v);
  const float m = a <= 0.25f ? 0.f : a < 0.75f ? 0.5f : a <= 1.25f ? 1.f : a < 1.75f ? 1.5f
                : a <= 2.5f ? 2.f : a < 3.5f ? 3.f : a <= 5.f ? 4.f : 6.f;
  return copysignf(m, v);
}

// A row as a store of `mode` (QsaCache::host_store) gives it back, each block of 32 values a lane's x[i] across the
// warp.  sym4: amax / 7 a block, nearest code.  q4_0: ggml's Q4_0 (d = value of largest magnitude / -8, codes
// trunc(x / d + 8.5) in [0, 15], decoded (code - 8) * half(d)) of the row's Walsh-Hadamard transform, transformed back.
// k8v4: when fp8, K is kept as native FP8 E4M3 (exact pass-through); when !fp8, K in 8 bits (64 values a binary16
// scale, amax / 127, nearest code, not transformed); V as q4_0.  nvfp4: 16 values an E4M3 scale (amax / 6, at least
// 2^-9) and E2M1 codes, K transformed, V not.
template <int E>
__device__ void qsa_store_round(float (&x)[E], int mode, bool v_part, int lane, bool fp8 = false) {
  if (mode == kQsaStoreK8V4 && !v_part && fp8) return;
  const bool q4 = mode == kQsaStoreQ4_0 || (mode == kQsaStoreK8V4 && v_part);
  const bool turn = q4 || (mode == kQsaStoreNvfp4 && !v_part);
  if (turn) qsa_walsh_hadamard<E>(x, lane);
  if (mode == kQsaStoreSym4) {
#pragma unroll
    for (int i = 0; i < E; ++i) {
      const float q = qsa_warp_max_abs(x[i]) / 7.f;
      x[i] = q > 0.f ? rintf(x[i] / q) * q : 0.f;
    }
  } else if (q4) {
#pragma unroll
    for (int i = 0; i < E; ++i) {
      float big = fabsf(x[i]), value = x[i];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float b = __shfl_xor_sync(0xffffffffu, big, o), v = __shfl_xor_sync(0xffffffffu, value, o);
        if (b > big || (b == big && v > value)) big = b, value = v;
      }
      const float d = value / -8.f, id = d != 0.f ? 1.f / d : 0.f;
      const int code = min(15, max(0, __float2int_rz(__fmaf_rn(x[i], id, 8.5f))));
      x[i] = float(code - 8) * __half2float(__float2half_rn(d));
    }
  } else if (mode == kQsaStoreK8V4) {
#pragma unroll
    for (int i = 0; i < E; i += 2) {
      const float second = i + 1 < E ? x[i + 1] : 0.f;
      const float s = __half2float(__float2half_rn(fmaxf(qsa_warp_max_abs(x[i]), qsa_warp_max_abs(second)) / 127.f));
#pragma unroll
      for (int k = i; k < i + 2 && k < E; ++k) {
        const int q = s > 0.f ? int(fminf(127.f, fmaxf(-127.f, rintf(x[k] / s)))) : 0;
        x[k] = float(q) * s;
      }
    }
  } else if (mode == kQsaStoreNvfp4) {
#pragma unroll
    for (int i = 0; i < E; ++i) {
      float amax = fabsf(x[i]);
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
      const float s = e4m3_to_float(__nv_cvt_float_to_fp8(fmaxf(amax, 6.f / 512.f) / 6.f, __NV_SATFINITE, __NV_E4M3));
      x[i] = qsa_e2m1_nearest(fminf(6.f, fmaxf(-6.f, x[i] / s))) * s;
    }
  }
  if (turn) qsa_walsh_hadamard<E>(x, lane);
}

// Packed Q4_0 block (18 bytes per 32 values, 2-byte aligned): 2-byte binary16 scale d + 16 packed 4-bit codes
// (low nibble = lane 0..15, high nibble = lane 16..31).  Bit-identical to qsa_store_round's q4 path.
template <int E>
__device__ __forceinline__ void qsa_pack_q4(float (&x)[E], uint8_t* dst, int lane) {
  qsa_walsh_hadamard<E>(x, lane);
#pragma unroll
  for (int i = 0; i < E; ++i) {
    float big = fabsf(x[i]), value = x[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float b = __shfl_xor_sync(0xffffffffu, big, o), v = __shfl_xor_sync(0xffffffffu, value, o);
      if (b > big || (b == big && v > value)) big = b, value = v;
    }
    const float d = value / -8.f, id = d != 0.f ? 1.f / d : 0.f;
    const int code = min(15, max(0, __float2int_rz(__fmaf_rn(x[i], id, 8.5f))));
    const int hi = __shfl_xor_sync(0xffffffffu, code, 16);
    uint8_t* blk = dst + i * 18;
    // The scale as one 2-byte __half store (and read back as one 2-byte load): nvcc 13.0.88 for sm_120 miscompiled
    // the converted binary16 split into two 1-byte stores (its F2I conversion's bytes came out wrong), so do not
    // write it byte by byte.  blk is 2-byte aligned (18-byte blocks, every row and head stride even), and only this
    // backend reads the bytes back (device-only: no endianness contract).
    if (lane == 0) *reinterpret_cast<__half*>(blk) = __float2half_rn(d);
    if (lane < 16) blk[2 + lane] = uint8_t(code | (hi << 4));
  }
}

template <int E>
__device__ __forceinline__ void qsa_unpack_q4(const uint8_t* src, float (&x)[E], int lane) {
#pragma unroll
  for (int i = 0; i < E; ++i) {
    const uint8_t* blk = src + i * 18;
    const float d = __half2float(*reinterpret_cast<const __half*>(blk));
    const uint8_t packed = blk[2 + (lane & 15)];
    const int code = (lane < 16) ? (packed & 0x0F) : (packed >> 4);
    x[i] = float(code - 8) * d;
  }
  qsa_walsh_hadamard<E>(x, lane);
}

// Packed K8 block (for k8v4 when !fp8, 2-byte aligned): 2-byte binary16 scale + min(hd, 64) int8 codes per 64-value
// (or 32-value if E == 1) block.  Bit-identical to qsa_store_round's k8v4 K path.
template <int E>
__device__ __forceinline__ void qsa_pack_k8(const float (&x)[E], uint8_t* dst, int lane) {
  constexpr int stride = (E >= 2 ? 66 : 34);
#pragma unroll
  for (int i = 0; i < E; i += 2) {
    const float second = i + 1 < E ? x[i + 1] : 0.f;
    const __half sh = __float2half_rn(fmaxf(qsa_warp_max_abs(x[i]), qsa_warp_max_abs(second)) / 127.f);
    const float s = __half2float(sh);
    uint8_t* blk = dst + (i >> 1) * stride;
    // One 2-byte store, as qsa_pack_q4's scale (nvcc 13.0.88's byte-split miscompile); 66- and 34-byte blocks keep
    // blk 2-byte aligned.
    if (lane == 0) *reinterpret_cast<__half*>(blk) = sh;
#pragma unroll
    for (int k = 0; k < 2 && i + k < E; ++k) {
      const int q = s > 0.f ? int(fminf(127.f, fmaxf(-127.f, rintf(x[i + k] / s)))) : 0;
      reinterpret_cast<int8_t*>(blk + 2)[k * 32 + lane] = int8_t(q);
    }
  }
}

template <int E>
__device__ __forceinline__ void qsa_unpack_k8(const uint8_t* src, float (&x)[E], int lane) {
  constexpr int stride = (E >= 2 ? 66 : 34);
#pragma unroll
  for (int i = 0; i < E; i += 2) {
    const uint8_t* blk = src + (i >> 1) * stride;
    const float s = __half2float(*reinterpret_cast<const __half*>(blk));
#pragma unroll
    for (int k = 0; k < 2 && i + k < E; ++k)
      x[i + k] = float(reinterpret_cast<const int8_t*>(blk + 2)[k * 32 + lane]) * s;
  }
}

}  // namespace flyx::cuda
