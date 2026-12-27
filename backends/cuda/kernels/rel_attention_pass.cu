// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Relative-position-bias attention of prompt passes: FlashAttention on tensor cores, and its far key tiles.
#include <algorithm>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/table_reach.cuh"
#include "backends/cuda/kernels/common/mma_e4m3.cuh"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/rel_attention.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/rel_attention_impl.cuh"
#include "backends/cuda/variants/prefill_shapes.h"

namespace flyx::cuda {

bool rel_far_pass(const Launch& L, int position, int rows, int rel_extent, int window, bool e4m3) {
  const KernelOptions& o = opts(L);
  const long long far_keys = (long long)position + rows - rel_extent;
  const long long pairs = e4m3 && o.attn_far_tiles ? 1 : o.attn_far_pairs;
  return window <= 0 && rel_extent > 0 && far_keys > 0 && pairs > 0 && rows * far_keys >= pairs;
}

namespace {

template <int HD>
__host__ __device__ constexpr int rel_flash_kt() {
  return HD >= 128 ? 32 : 64;
}

// The far keys of pass row `row` (the pass's first row at position base): the keys [0, rel_far_keys), a multiple of
// the key tile KT, each at least the bias extent before the row, so none of their pairs takes a bias or a mask.  A
// group of 16 rows has its first row's (every later row has them, and up to a tile more): the far kernel
// (k_rel_flash_prefill_far) computes a group's and the pass's other kernel the rest, both by this one rule; on FP8
// tensor cores (k_rel_flash_prefill_far_fp8, far_on 2) each row takes its own.
__device__ __forceinline__ int rel_far_keys(int base, int row, int rel_extent, int KT) {
  return max(0, (base + row - rel_extent + 1) & ~(KT - 1));
}

// Option attn_rb_stage: a key tile's relative-bias rows (d_rel 16) staged in shared memory, one row a distance the
// tile's 64 queries and KT keys span, padded to 20 floats so a quarter warp's eight distances fall in distinct banks.
constexpr int kRelRbLd = 20;
template <int HD>
constexpr size_t rel_flash_smem(int d_rel, bool rb_stage = false) {
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;
  return size_t(64 + 2 * rel_flash_kt<HD>()) * (HD + 8) * sizeof(kv16) + size_t(64) * rs_ld * sizeof(float) +
         (rb_stage ? size_t(64 + rel_flash_kt<HD>() - 1) * kRelRbLd * sizeof(float) : 0);
}

// Option attn_kv_prefetch (FP8 caches): a key tile's FP8 rows and scales, read into registers while the tile before it
// is computed (thread tid holds the tile's 8-value pieces tid, tid + 128, ...; zeros where the key is out of range).
template <int PER>
struct RelKvRegs {
  uint2 k[PER], v[PER];
  float ks[PER], vs[PER];
};

// A row's relative bias at one distance, d_rel 16: its r_q (rq0..rq3) dotted with the distance's bias row (b0..b3) in
// this one order of roundings (every prefill path of k_rel_flash_prefill takes it).
__device__ __forceinline__ float rel_bias_dot16(float4 rq0, float4 rq1, float4 rq2, float4 rq3, float4 b0, float4 b1,
                                                float4 b2, float4 b3) {
  float rb = __fmaf_rn(rq0.x, b0.x, __fmaf_rn(rq0.y, b0.y, __fmaf_rn(rq0.z, b0.z, __fmul_rn(rq0.w, b0.w))));
  rb = __fmaf_rn(rq1.x, b1.x, __fmaf_rn(rq1.y, b1.y, __fmaf_rn(rq1.z, b1.z, __fmaf_rn(rq1.w, b1.w, rb))));
  rb = __fmaf_rn(rq2.x, b2.x, __fmaf_rn(rq2.y, b2.y, __fmaf_rn(rq2.z, b2.z, __fmaf_rn(rq2.w, b2.w, rb))));
  return __fmaf_rn(rq3.x, b3.x, __fmaf_rn(rq3.y, b3.y, __fmaf_rn(rq3.z, b3.z, __fmaf_rn(rq3.w, b3.w, rb))));
}

// The flash kernel's output rows in 8 bits (option attn_out_q8): blocks_stage's groups of 32 columns of a row, its
// scale the group's largest |value| / 127 and each value rint(v / scale), here from the same float32 values the
// float32 epilogue writes (v = o / l, times the gate's sigmoid).  A head's group G is the warp's n-tiles 4G .. 4G + 3:
// eight values in each of the four lanes of a row, whose maximum two shuffles finish.
template <int NT>
__device__ __forceinline__ void rel_flash_q8_out(const Out& out, const float (&o)[NT][4], const float (&l)[2],
                                                 int wrow0, int rows, int col0, int g, int t,
                                                 const float* __restrict__ gate, int ld_gate) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int row = wrow0 + g + 8 * half;
    const bool live = row < rows;
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
#pragma unroll
    for (int G = 0; G < NT / 4; ++G) {
      float v[4][2];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int d = (4 * G + j) * 8 + 2 * t + e;
          float x = o[4 * G + j][2 * half + e] * inv;
          if (gate && live) x *= sigm(gate[size_t(row) * ld_gate + col0 + d]);
          v[j][e] = x;
        }
      float mx = fabsf(v[0][0]);
#pragma unroll
      for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fmaxf(fabsf(v[j][0]), fabsf(v[j][1])));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float dg = mx / 127.f;
      if (!live) continue;
      int8_t* q = out.q8 + size_t(row) * out.q8_k + col0 + 32 * G;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int p0 = q8_of(v[j][0], dg), p1 = q8_of(v[j][1], dg);
        *reinterpret_cast<uint16_t*>(q + 8 * j + 2 * t) =
            uint16_t(uint8_t(int8_t(p0))) | uint16_t(uint16_t(uint8_t(int8_t(p1))) << 8);
      }
      if (t == 0) out.q8_d[size_t(row) * (out.q8_k / 32) + (col0 >> 5) + G] = dg;
    }
  }
}

template <int NT>
__device__ __forceinline__ float rel_flash_rescale(int half, float mx, float (&o)[NT][4], float (&m)[2],
                                                    float (&l)[2]) {
  const float mnew = fmaxf(m[half], mx);
  if (mnew > m[half]) {
    const float alpha = exp2f(__fsub_rn(m[half], mnew));
    m[half] = mnew;
    l[half] = __fmul_rn(l[half], alpha);
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      o[n][2 * half] = __fmul_rn(o[n][2 * half], alpha);
      o[n][2 * half + 1] = __fmul_rn(o[n][2 * half + 1], alpha);
    }
  }
  return mnew;
}

template <int ST, int NT>
__device__ __forceinline__ void rel_flash_softmax(int half, float mx, bool tile_full_causal, float (&s)[ST][4],
                                                  float (&o)[NT][4], float (&m)[2], float (&l)[2]) {
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  const float mnew = rel_flash_rescale(half, mx, o, m, l);
  if (tile_full_causal) {
#pragma unroll
    for (int j = 0; j < ST; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& v = s[j][2 * half + e];
        v = exp2f(__fsub_rn(v, mnew));
        l[half] = __fadd_rn(l[half], v);
      }
  } else {
#pragma unroll
    for (int j = 0; j < ST; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& v = s[j][2 * half + e];
        v = v == -INFINITY ? 0.f : exp2f(__fsub_rn(v, mnew));
        l[half] = __fadd_rn(l[half], v);
      }
  }
}

// The unmasked HD128 path interleaves the two half-rows after rescaling both.
template <int ST, int NT>
__device__ __forceinline__ void rel_flash_plain_softmax(float scale, const float (&sv_half)[2], float (&s)[ST][4],
                                                        float (&o)[NT][4], float (&m)[2], float (&l)[2]) {
  constexpr float kLog2e = 1.4426950408889634f;
  float mx_h[2] = {-INFINITY, -INFINITY};
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const float sv = sv_half[half];
#pragma unroll
    for (int j = 0; j < ST; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& v = s[j][2 * half + e];
        v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, 0.f), sv), kLog2e);
        mx_h[half] = fmaxf(mx_h[half], v);
      }
    mx_h[half] = fmaxf(mx_h[half], __shfl_xor_sync(0xffffffffu, mx_h[half], 1));
    mx_h[half] = fmaxf(mx_h[half], __shfl_xor_sync(0xffffffffu, mx_h[half], 2));
  }
  float mnew_h[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) mnew_h[half] = rel_flash_rescale(half, mx_h[half], o, m, l);
#pragma unroll
  for (int j = 0; j < ST; ++j) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      s[j][e] = exp2f(__fsub_rn(s[j][e], mnew_h[0]));
      l[0] = __fadd_rn(l[0], s[j][e]);
      s[j][2 + e] = exp2f(__fsub_rn(s[j][2 + e], mnew_h[1]));
      l[1] = __fadd_rn(l[1], s[j][2 + e]);
    }
  }
}

template <int HD, bool FP8, int NT>
__device__ __forceinline__ void rel_flash_output(const Out& out, const float (&o)[NT][4], const float (&l)[2],
                                                 int wrow0, int rows, int h, int nh, int g, int t,
                                                 const float* gate, int ld_gate, int ld_out) {
  if constexpr (HD % 32 == 0 && FP8) {  // FP8 caches only: the epilogue is about +54 KB of code an instance
    if (out.q8) {  // option attn_out_q8: the output projection's 8-bit rows, as blocks_stage writes them
      rel_flash_q8_out<NT>(out, o, l, wrow0, rows, h * HD, g, t, gate, ld_gate);
      return;
    }
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int row = wrow0 + g + 8 * half;
    if (row >= rows) continue;
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int d = n * 8 + 2 * t + e;
        float v = o[n][2 * half + e] * inv;
        if (gate) v *= sigm(gate[size_t(row) * ld_gate + h * HD + d]);
        put(out, size_t(row) * ld_out + h * HD + d, size_t(row) * nh * HD + h * HD + d, v);
      }
  }
}

template <int NT>
__device__ __forceinline__ void rel_flash_state(bool store, float* state, int nh, int h, int wrow0, int rows, int g,
                                                int t, float (&o)[NT][4], float (&m)[2], float (&l)[2]) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    if (row >= rows) continue;
    float* p = state + (size_t(row) * nh + h) * kFlashStateFloats(NT * 8);
    if (store) {
      if (t == 0) p[0] = m[half];
      p[1 + t] = l[half];
    } else {
      m[half] = p[0];
      l[half] = p[1 + t];
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& x = p[8 + n * 8 + 2 * t + e];
        if (store) x = o[n][2 * half + e];
        else o[n][2 * half + e] = x;
      }
  }
}

// Prefill relative-position-bias attention on tensor cores (mma.m16n8k16 binary16 in, fp32 accumulate).
// Supports linear and SWA ring caches (kv.slot_of), binary16 and FP8 caches, windowed prefill (RelWindow),
// exact fp32 relative-bias dot products, virtual 0 sink (m=0, l=(t==0?1:0)), and output sigmoid gate.
// A block takes 64 positions of one query head (4 warps x 16 rows).  A pair's logit and the online softmax round each
// operation on its own (__fmaf_rn, __fsub_rn, __fmul_rn, __fadd_rn: the compiler fuses no product into a sum), the
// one sequence that k_rel_flash_prefill_gqa3, k_rel_flash_prefill_hd128_fast and k_rel_flash_prefill_far compute too,
// whatever the compiler and the architecture.  far_on 1: the far kernel took each 16-row group's far key tiles
// (rel_far_keys of its first row) and left the group's softmax state in `state`: a group that has such tiles starts
// from that state at its first key past them.  far_on 2: the far kernel took each row's own on FP8 tensor cores
// (k_rel_flash_prefill_far_fp8) and left each row's state: a group starts past its first row's and masks each later
// row's keys below its own.
template <int HD, bool FP8>
__global__ void __launch_bounds__(128)
    k_rel_flash_prefill(const float* __restrict__ q, const float* __restrict__ r_q, KvRef kv,
                        const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink,
                        const float* __restrict__ gate, int ld_gate, int nh, int nkv, int d_rel, int rel_extent,
                        int window, int rows, float scale, const DevParams* P, int pos_add, int k_lo, int k_hi,
                        int first_win, int last_win, float* __restrict__ state, Out out, int ld_out,
                        int rb_stage, int kv_prefetch, int far_on) {
  pdl_trigger();
  constexpr int KT = rel_flash_kt<HD>(), LD = HD + 8, NT = HD / 8, ST = KT / 8;
  constexpr int kThreads = 128, kRows = 64;
  constexpr float kLog2e = 1.4426950408889634f;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;

  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Qs)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw);
  kv16(*Ks)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw + size_t(kRows) * LD * sizeof(kv16));
  kv16(*Vs)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw + size_t(kRows + KT) * LD * sizeof(kv16));
  float* Rs = reinterpret_cast<float*>(sm_raw + size_t(kRows + 2 * KT) * LD * sizeof(kv16));

  const int r0 = blockIdx.y * 64, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = blockIdx.x;
  const int g = lane >> 2, t = lane & 3;
  const int kvh = h / (nh / nkv);
  const int base = P->position + pos_add;

  for (int i = tid; i < kRows * HD / 2; i += kThreads) {
    const int r = i / (HD / 2), c = 2 * (i % (HD / 2));
    float2 v = make_float2(0.f, 0.f);
    if (r0 + r < rows) v = *reinterpret_cast<const float2*>(q + (size_t(r0 + r) * nh + h) * HD + c);
    *reinterpret_cast<__half2*>(&Qs[r][c]) = __floats2half2_rn(v.x, v.y);
  }
  const bool use_rel = d_rel > 0 && rel_extent > 0 && rel_bias != nullptr;
  if (use_rel) {
    for (int i = tid; i < kRows * d_rel; i += kThreads) {
      const int r = i / d_rel, dm = i - r * d_rel;
      Rs[r * rs_ld + dm] = (r0 + r < rows) ? r_q[(size_t(r0 + r) * nh + h) * d_rel + dm] : 0.f;
    }
  }

  const int wrow0 = r0 + warp * 16;
  const int last_row = min(rows, r0 + 64) - 1;
  const int w_first = window > 0 ? max(0, base + r0 - window + 1) : 0;
  // This warp's first key after its far key tiles; the block's first tile is its first group's.
  const int far_k = far_on ? rel_far_keys(base, wrow0, rel_extent, KT) : 0;
  // far_on 2 (k_rel_flash_prefill_far_fp8 took each row's own far keys): a group's later rows have up to a tile more,
  // which the tile from far_k masks for them (whole: a fully masked tile changes no sum).
  const int far_last = far_on == 2 ? rel_far_keys(base, min(wrow0 + 15, rows - 1), rel_extent, KT) : far_k;
  // Skip whole key tiles so moving a row to another query block preserves its online softmax groups.
  const int kstart = max(max(k_lo, w_first & ~(KT - 1)), far_on ? rel_far_keys(base, r0, rel_extent, KT) : 0);
  const int kwin = min(base + last_row + 1, k_hi);

  float o[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  // Virtual 0 sink: logit 0 (0 in log2 units) with value 0 -> exp2(0 - 0) = 1 summed across the 4 lanes (t==0 holds 1).
  float m[2] = {0.f, 0.f};
  float l[2] = {t == 0 ? 1.f : 0.f, t == 0 ? 1.f : 0.f};
  if (state && (far_on ? far_last > 0 : !first_win))
    rel_flash_state<NT>(false, state, nh, h, wrow0, rows, g, t, o, m, l);

  float sv_half[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    sv_half[half] = row < rows ? sink[size_t(row) * ld_sink + h] : 0.f;
  }
  const bool rb_aligned16 = use_rel && d_rel == 16 && (reinterpret_cast<uintptr_t>(rel_bias) & 15u) == 0;
  // rb_stage (option attn_rb_stage, the launcher's smem has room): each key tile's bias rows read once into RBs, the
  // same values the global loads below read, so the same FMAs.
  const bool stage_rb = rb_stage && rb_aligned16;
  float* RBs = Rs + size_t(kRows) * rs_ld;

  // kv_prefetch: the FP8 tile's loads for k0 + KT go out before tile k0 is computed, and are converted and stored at
  // the top of their own turn, as the direct loads below convert them (an out-of-range key reads as zeros either way).
  constexpr int kPieces = KT * HD / 8, kPer = (kPieces + kThreads - 1) / kThreads;
  RelKvRegs<kPer> nx;
  auto fetch_kv = [&](int kn) {
#pragma unroll
    for (int u = 0; u < kPer; ++u) {
      const int i = tid + u * kThreads, r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = kn + r;
      nx.k[u] = nx.v[u] = make_uint2(0, 0);
      nx.ks[u] = nx.vs[u] = 0.f;
      if (i < kPieces && pos >= w_first && pos < kwin) {
        const int cell = kv.slot_of(pos);
        const size_t at = (size_t(cell) * nkv + kvh) * HD + c;
        nx.k[u] = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kv.k) + at);
        nx.v[u] = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kv.v) + at);
        nx.ks[u] = kv.kscales(cell)[size_t(cell) * nkv + kvh];
        nx.vs[u] = kv.vscales(cell)[size_t(cell) * nkv + kvh];
      }
    }
  };
  if (FP8 && kv_prefetch && kstart < kwin) fetch_kv(kstart);

  for (int k0 = kstart; k0 < kwin; k0 += KT) {
    __syncthreads();
    if (FP8 && kv_prefetch) {
#pragma unroll
      for (int u = 0; u < kPer; ++u) {
        const int i = tid + u * kThreads, r = i / (HD / 8), c = 8 * (i % (HD / 8));
        if (i >= kPieces) break;
        float kf[8], vf[8];
        e4m3x4_to_float(nx.k[u].x, kf);
        e4m3x4_to_float(nx.k[u].y, kf + 4);
        e4m3x4_to_float(nx.v[u].x, vf);
        e4m3x4_to_float(nx.v[u].y, vf + 4);
        const float ksc = nx.ks[u], vsc = nx.vs[u];
        *reinterpret_cast<uint4*>(&Ks[r][c]) =
            make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                       pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
        *reinterpret_cast<uint4*>(&Vs[r][c]) =
            make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                       pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
      }
      if (k0 + KT < kwin) fetch_kv(k0 + KT);
    } else if constexpr (FP8) {
      for (int i = tid; i < KT * HD / 8; i += kThreads) {
        const int r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = k0 + r;
        uint4 kb = make_uint4(0, 0, 0, 0), vb = kb;
        if (pos >= w_first && pos < kwin) {
          const int cell = kv.slot_of(pos);
          const size_t at = (size_t(cell) * nkv + kvh) * HD + c;
          const uint2 kq = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kv.k) + at);
          const uint2 vq = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(kv.v) + at);
          const float ksc = kv.kscales(cell)[size_t(cell) * nkv + kvh];
          const float vsc = kv.vscales(cell)[size_t(cell) * nkv + kvh];
          float kf[8], vf[8];
          e4m3x4_to_float(kq.x, kf);
          e4m3x4_to_float(kq.y, kf + 4);
          e4m3x4_to_float(vq.x, vf);
          e4m3x4_to_float(vq.y, vf + 4);
          kb = make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                          pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
          vb = make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                          pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
        }
        *reinterpret_cast<uint4*>(&Ks[r][c]) = kb;
        *reinterpret_cast<uint4*>(&Vs[r][c]) = vb;
      }
    } else {
      const kv16* Kc = static_cast<const kv16*>(kv.k);
      const kv16* Vc = static_cast<const kv16*>(kv.v);
      for (int i = tid; i < KT * HD / 8; i += kThreads) {
        const int r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = k0 + r;
        const bool ok = pos >= w_first && pos < kwin;
        const int cell = ok ? kv.slot_of(pos) : 0;
        const size_t at = (size_t(cell) * nkv + kvh) * HD + c;
        cp_async16(&Ks[r][c], Kc + at, ok);
        cp_async16(&Vs[r][c], Vc + at, ok);
      }
      cp_async_commit();
      cp_async_wait<0>();
    }
    // The tile's distances qpos - key run from d_lo (the first query, the last key) over 64 + KT - 1 values.
    const int d_lo = base + r0 - (k0 + KT - 1);
    if (stage_rb) {
      for (int i = tid; i < (64 + KT - 1) * 4; i += kThreads) {
        const int dd = i >> 2, c4 = i & 3, dist = d_lo + dd;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (dist >= 0 && dist < rel_extent)
          v = __ldg(reinterpret_cast<const float4*>(rel_bias + size_t(dist) * 16) + c4);
        *reinterpret_cast<float4*>(RBs + dd * kRelRbLd + 4 * c4) = v;
      }
    }
    __syncthreads();
    if (wrow0 >= rows || k0 < far_k || base + wrow0 + 15 < k0 ||
        (window > 0 && k0 + KT - 1 < base + wrow0 - window + 1))
      continue;

    const int q_lo = base + wrow0, q_hi = base + min(wrow0 + 15, rows - 1);

    float s[ST][4];
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) {
      uint32_t a[4];
      ldmatrix_x4(a, &Qs[warp * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
#pragma unroll
      for (int j = 0; j < ST; ++j) {
        uint32_t b[2];
        ldmatrix_x2(b, &Ks[j * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
        mma_f16(s[j], a, b);
      }
    }

    const bool tile_has_rel =
        use_rel && (base + wrow0) < (k0 + KT - 1 + rel_extent) && (base + wrow0 + 15) >= k0;
    const bool tile_full_causal = (wrow0 + 15 < rows) &&
                                  (k0 >= (window > 0 ? max(0, q_hi - window + 1) : 0)) && (k0 + KT - 1 <= q_lo) &&
                                  (k0 + KT <= kwin) && k0 >= far_last;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = wrow0 + g + 8 * half, qpos = base + row;
      const int row_first = max(window > 0 ? max(0, qpos - window + 1) : 0,
                                  far_on == 2 ? rel_far_keys(base, row, rel_extent, KT) : 0);
      const float sv = sv_half[half];
      float mx = -INFINITY;
      if (tile_full_causal && !tile_has_rel) {
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& v = s[j][2 * half + e];
            v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, 0.f), sv), kLog2e);
            mx = fmaxf(mx, v);
          }
      } else {
        float4 rq0 = make_float4(0.f, 0.f, 0.f, 0.f), rq1 = rq0, rq2 = rq0, rq3 = rq0;
        const float* rq_ptr = tile_has_rel ? &Rs[(warp * 16 + g + 8 * half) * rs_ld] : nullptr;
        if (tile_has_rel && rb_aligned16 && row < rows) {
          rq0 = *reinterpret_cast<const float4*>(rq_ptr);
          rq1 = *reinterpret_cast<const float4*>(rq_ptr + 4);
          rq2 = *reinterpret_cast<const float4*>(rq_ptr + 8);
          rq3 = *reinterpret_cast<const float4*>(rq_ptr + 12);
        }
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = k0 + j * 8 + 2 * t + e;
            float& v = s[j][2 * half + e];
            if (tile_full_causal || (row < rows && key >= row_first && key <= qpos && key < kwin)) {
              float rb = 0.f;
              if (tile_has_rel && row < rows) {
                const int dist = qpos - key;
                if (dist >= 0 && dist < rel_extent) {
                  const float* br = rel_bias + size_t(dist) * d_rel;
                  if (rb_aligned16) {
                    float4 b0, b1, b2, b3;
                    if (stage_rb) {
                      const float4* s4 = reinterpret_cast<const float4*>(RBs + (dist - d_lo) * kRelRbLd);
                      b0 = s4[0], b1 = s4[1], b2 = s4[2], b3 = s4[3];
                    } else {
                      b0 = __ldg(reinterpret_cast<const float4*>(br));
                      b1 = __ldg(reinterpret_cast<const float4*>(br + 4));
                      b2 = __ldg(reinterpret_cast<const float4*>(br + 8));
                      b3 = __ldg(reinterpret_cast<const float4*>(br + 12));
                    }
                    rb = rel_bias_dot16(rq0, rq1, rq2, rq3, b0, b1, b2, b3);
                  } else {
                    for (int dm = 0; dm < d_rel; ++dm) rb = __fmaf_rn(rq_ptr[dm], __ldg(br + dm), rb);
                  }
                }
              }
              v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, rb), sv), kLog2e);
            } else {
              v = -INFINITY;
            }
            mx = fmaxf(mx, v);
          }
      }
      rel_flash_softmax(half, mx, tile_full_causal, s, o, m, l);
    }

#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      const int j = kk / 8;
      const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                             pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        uint32_t b[2];
        ldmatrix_x2_trans(b, &Vs[kk + (lane & 15)][n * 8]);
        mma_f16(o[n], a, b);
      }
    }
  }

  if (state && !last_win) {
    rel_flash_state<NT>(true, state, nh, h, wrow0, rows, g, t, o, m, l);
    return;
  }
  rel_flash_output<HD, FP8>(out, o, l, wrow0, rows, h, nh, g, t, gate, ld_gate, ld_out);
}

// Bank-conflict-free 16-byte chunk swizzle for HD=128 KV tiles (16 chunks/row).
__device__ __forceinline__ int rel_swz_kv(int r, int c8) { return (c8 ^ (r & 7)) << 3; }

// Interleaved 2-way and 4-way d_rel=16 dot products: identical rounding order to rel_bias_dot16 (w->z->y->x per float4)
// so every bit matches while filling Blackwell's 4-cycle FP32 FMA pipeline with independent chains.
__device__ __forceinline__ void rel_bias_dot16_x2(float4 rq0, float4 rq1, float4 rq2, float4 rq3, float4 b0, float4 b1,
                                                  float4 b2, float4 b3, float4 d0, float4 d1, float4 d2, float4 d3,
                                                  float& o0, float& o1) {
  float r0 = __fmul_rn(rq0.w, b0.w), r1 = __fmul_rn(rq0.w, d0.w);
  r0 = __fmaf_rn(rq0.z, b0.z, r0); r1 = __fmaf_rn(rq0.z, d0.z, r1);
  r0 = __fmaf_rn(rq0.y, b0.y, r0); r1 = __fmaf_rn(rq0.y, d0.y, r1);
  r0 = __fmaf_rn(rq0.x, b0.x, r0); r1 = __fmaf_rn(rq0.x, d0.x, r1);
  r0 = __fmaf_rn(rq1.w, b1.w, r0); r1 = __fmaf_rn(rq1.w, d1.w, r1);
  r0 = __fmaf_rn(rq1.z, b1.z, r0); r1 = __fmaf_rn(rq1.z, d1.z, r1);
  r0 = __fmaf_rn(rq1.y, b1.y, r0); r1 = __fmaf_rn(rq1.y, d1.y, r1);
  r0 = __fmaf_rn(rq1.x, b1.x, r0); r1 = __fmaf_rn(rq1.x, d1.x, r1);
  r0 = __fmaf_rn(rq2.w, b2.w, r0); r1 = __fmaf_rn(rq2.w, d2.w, r1);
  r0 = __fmaf_rn(rq2.z, b2.z, r0); r1 = __fmaf_rn(rq2.z, d2.z, r1);
  r0 = __fmaf_rn(rq2.y, b2.y, r0); r1 = __fmaf_rn(rq2.y, d2.y, r1);
  r0 = __fmaf_rn(rq2.x, b2.x, r0); r1 = __fmaf_rn(rq2.x, d2.x, r1);
  r0 = __fmaf_rn(rq3.w, b3.w, r0); r1 = __fmaf_rn(rq3.w, d3.w, r1);
  r0 = __fmaf_rn(rq3.z, b3.z, r0); r1 = __fmaf_rn(rq3.z, d3.z, r1);
  r0 = __fmaf_rn(rq3.y, b3.y, r0); r1 = __fmaf_rn(rq3.y, d3.y, r1);
  o0 = __fmaf_rn(rq3.x, b3.x, r0); o1 = __fmaf_rn(rq3.x, d3.x, r1);
}

__device__ __forceinline__ void rel_bias_dot16_x4(float4 a0, float4 a1, float4 a2, float4 a3, float4 c0, float4 c1,
                                                  float4 c2, float4 c3, float4 b0, float4 b1, float4 b2, float4 b3,
                                                  float4 d0, float4 d1, float4 d2, float4 d3, float& oa0, float& oa1,
                                                  float& oc0, float& oc1) {
  float r0 = __fmul_rn(a0.w, b0.w), r1 = __fmul_rn(a0.w, d0.w), s0 = __fmul_rn(c0.w, b0.w), s1 = __fmul_rn(c0.w, d0.w);
  r0 = __fmaf_rn(a0.z, b0.z, r0); r1 = __fmaf_rn(a0.z, d0.z, r1); s0 = __fmaf_rn(c0.z, b0.z, s0); s1 = __fmaf_rn(c0.z, d0.z, s1);
  r0 = __fmaf_rn(a0.y, b0.y, r0); r1 = __fmaf_rn(a0.y, d0.y, r1); s0 = __fmaf_rn(c0.y, b0.y, s0); s1 = __fmaf_rn(c0.y, d0.y, s1);
  r0 = __fmaf_rn(a0.x, b0.x, r0); r1 = __fmaf_rn(a0.x, d0.x, r1); s0 = __fmaf_rn(c0.x, b0.x, s0); s1 = __fmaf_rn(c0.x, d0.x, s1);
  r0 = __fmaf_rn(a1.w, b1.w, r0); r1 = __fmaf_rn(a1.w, d1.w, r1); s0 = __fmaf_rn(c1.w, b1.w, s0); s1 = __fmaf_rn(c1.w, d1.w, s1);
  r0 = __fmaf_rn(a1.z, b1.z, r0); r1 = __fmaf_rn(a1.z, d1.z, r1); s0 = __fmaf_rn(c1.z, b1.z, s0); s1 = __fmaf_rn(c1.z, d1.z, s1);
  r0 = __fmaf_rn(a1.y, b1.y, r0); r1 = __fmaf_rn(a1.y, d1.y, r1); s0 = __fmaf_rn(c1.y, b1.y, s0); s1 = __fmaf_rn(c1.y, d1.y, s1);
  r0 = __fmaf_rn(a1.x, b1.x, r0); r1 = __fmaf_rn(a1.x, d1.x, r1); s0 = __fmaf_rn(c1.x, b1.x, s0); s1 = __fmaf_rn(c1.x, d1.x, s1);
  r0 = __fmaf_rn(a2.w, b2.w, r0); r1 = __fmaf_rn(a2.w, d2.w, r1); s0 = __fmaf_rn(c2.w, b2.w, s0); s1 = __fmaf_rn(c2.w, d2.w, s1);
  r0 = __fmaf_rn(a2.z, b2.z, r0); r1 = __fmaf_rn(a2.z, d2.z, r1); s0 = __fmaf_rn(c2.z, b2.z, s0); s1 = __fmaf_rn(c2.z, d2.z, s1);
  r0 = __fmaf_rn(a2.y, b2.y, r0); r1 = __fmaf_rn(a2.y, d2.y, r1); s0 = __fmaf_rn(c2.y, b2.y, s0); s1 = __fmaf_rn(c2.y, d2.y, s1);
  r0 = __fmaf_rn(a2.x, b2.x, r0); r1 = __fmaf_rn(a2.x, d2.x, r1); s0 = __fmaf_rn(c2.x, b2.x, s0); s1 = __fmaf_rn(c2.x, d2.x, s1);
  r0 = __fmaf_rn(a3.w, b3.w, r0); r1 = __fmaf_rn(a3.w, d3.w, r1); s0 = __fmaf_rn(c3.w, b3.w, s0); s1 = __fmaf_rn(c3.w, d3.w, s1);
  r0 = __fmaf_rn(a3.z, b3.z, r0); r1 = __fmaf_rn(a3.z, d3.z, r1); s0 = __fmaf_rn(c3.z, b3.z, s0); s1 = __fmaf_rn(c3.z, d3.z, s1);
  r0 = __fmaf_rn(a3.y, b3.y, r0); r1 = __fmaf_rn(a3.y, d3.y, r1); s0 = __fmaf_rn(c3.y, b3.y, s0); s1 = __fmaf_rn(c3.y, d3.y, s1);
  oa0 = __fmaf_rn(a3.x, b3.x, r0); oa1 = __fmaf_rn(a3.x, d3.x, r1); oc0 = __fmaf_rn(c3.x, b3.x, s0); oc1 = __fmaf_rn(c3.x, d3.x, s1);
}

template <int WARPS>
constexpr size_t rel_flash_hd128_fast_smem(int d_rel, bool rb_stage) {
  constexpr int kRows = WARPS * 16;
  constexpr int kRbRows = kRows + 32;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;
  constexpr size_t kv_p1 = size_t(WARPS == 8 ? 8 * 32 : 4 * 32) * 128 * sizeof(kv16);  // 64 KiB (W8) or 32 KiB (W4)
  constexpr size_t kv_p2 = size_t(4 * 32) * 128 * sizeof(kv16);                        // 32 KiB
  if (rb_stage) {
    // When rb_stage is active (d_rel == 16), r_q is hoisted to registers during prolog so Rs aliases Ks/Vs.
    // Padded stride kRelRbLd (20 floats) eliminates all SMEM bank conflicts on RBs reads.
    const size_t p2 = kv_p2 + size_t(2 * kRbRows) * kRelRbLd * sizeof(float);
    return kv_p1 > p2 ? kv_p1 : p2;
  }
  return kv_p1 + size_t(kRows) * size_t(rs_ld) * sizeof(float);
}

// Fast HD=128, 1-head-per-block FlashAttention for attn_full_tiles:
// - WARPS=8 (128 Q-rows, 256 threads, 1 CTA/SM, 64 KiB SMEM): full-context prefill. Stages 64 keys (2x32 sub-tiles)
//   per __syncthreads() in Phase 1 to halve barrier overhead and overlap warp softmax with Tensor Core MMA, with
//   1 FP8 chunk/thread interleaved directly inside Q@K^T and P@V.
// - WARPS=4 (64 Q-rows, 128 threads, 2 CTAs/SM, 47 KiB SMEM): SWA (window <= 1024) and short prompts. Hoists r_q into
//   registers so Rs aliases prolog SMEM, leaving room for bank-conflict-free kRelRbLd=20 double-buffered RBs[2],
//   4-way interleaved rel_bias_dot16 inside Q@K^T, and overlapped V dequant inside P@V.
// Produces bit-identical outputs to k_rel_flash_prefill<128, FP8>: a pair's logit and the online softmax round each
// operation on its own as there.  far_on: as k_rel_flash_prefill's; each warp skips the compute of its own 16 rows'
// far tiles while the block's loads and barriers stay as they are.
template <bool FP8, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 4 ? 2 : 1)
    k_rel_flash_prefill_hd128_fast(const float* __restrict__ q, const float* __restrict__ r_q, KvRef kv,
                                   const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink,
                                   const float* __restrict__ gate, int ld_gate, int nh, int nkv, int d_rel,
                                   int rel_extent, int window, int rows, float scale, const DevParams* P, int pos_add,
                                   int k_lo, int k_hi, int first_win, int last_win, float* __restrict__ state, Out out,
                                   int ld_out, int rb_stage, int kv_prefetch, int far_on) {
  static_assert(WARPS == 4 || WARPS == 8);
  pdl_trigger();
  constexpr int HD = 128, KT = 32, NT = HD / 8, ST = KT / 8;
  constexpr int kThreads = WARPS * 32, kRows = WARPS * 16, kRbRows = kRows + KT;
  constexpr int kFp8Chunks = 256 / kThreads;  // 1 for WARPS=8, 2 for WARPS=4
  constexpr bool kStage64 = (WARPS == 8);
  constexpr float kLog2e = 1.4426950408889634f;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;
  const bool use_rel = d_rel > 0 && rel_extent > 0 && rel_bias != nullptr;
  const bool rb_aligned16 = use_rel && d_rel == 16 && (reinterpret_cast<uintptr_t>(rel_bias) & 15u) == 0;
  const bool stage_rb = rb_stage && rb_aligned16;

  extern __shared__ __align__(16) unsigned char sm_raw[];
  // Prolog layout: Qs_tmp[kRows][128] at offset 0 (<= 32 KiB).
  // If stage_rb (d_rel == 16), Rs_prolog sits at 32 KiB (or 16 KiB for W4) and is hoisted to registers before K-loop.
  // Otherwise Rs persists past Phase 1 KV buffers (64 KiB for W8, 32 KiB for W4).
  constexpr size_t kP1KvBytes = size_t(kStage64 ? 8 * KT : 4 * KT) * HD * sizeof(kv16);
  kv16(*Qs_tmp)[HD] = reinterpret_cast<kv16(*)[HD]>(sm_raw);
  // Phase 1 (WARPS=8 uses 64-key stages: Ks64[2][64][128], Vs64[2][64][128]; WARPS=4 uses 32-key stages).
  kv16(*Ks64)[2 * KT][HD] = reinterpret_cast<kv16(*)[2 * KT][HD]>(sm_raw);
  kv16(*Vs64)[2 * KT][HD] = reinterpret_cast<kv16(*)[2 * KT][HD]>(sm_raw + size_t(4 * KT) * HD * sizeof(kv16));
  // Phase 2 (and WARPS=4 Phase 1): 32-key double-buffered Ks, Vs, and bank-conflict-free RBs[2][kRbRows][kRelRbLd].
  kv16(*Ks)[KT][HD] = reinterpret_cast<kv16(*)[KT][HD]>(sm_raw);
  kv16(*Vs)[KT][HD] = reinterpret_cast<kv16(*)[KT][HD]>(sm_raw + size_t(2 * KT) * HD * sizeof(kv16));
  float(*RBs)[kRbRows][kRelRbLd] =
      reinterpret_cast<float(*)[kRbRows][kRelRbLd]>(sm_raw + size_t(4 * KT) * HD * sizeof(kv16));
  float* Rs = reinterpret_cast<float*>(sm_raw + (stage_rb ? size_t(kRows) * HD * sizeof(kv16) : kP1KvBytes));

  // Schedule longest causal row-blocks first so short blocks fill the tail wave.
  const int h = blockIdx.x;
  const int r0 = int(gridDim.y - 1 - blockIdx.y) * kRows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int kvh = h / (nh / nkv);
  const int base = P->position + pos_add;
  const int wrow0 = r0 + warp * 16;

  // Stage Q rows into swizzled Qs_tmp (and r_q into Rs when d_rel != 16), then load Q permanently into registers.
  for (int i = tid; i < kRows * (HD / 2); i += kThreads) {
    const int r = i >> 6, c = (i & 63) << 1;
    float2 v = make_float2(0.f, 0.f);
    if (r0 + r < rows) v = *reinterpret_cast<const float2*>(q + (size_t(r0 + r) * nh + h) * HD + c);
    *reinterpret_cast<__half2*>(&Qs_tmp[r][rel_swz_kv(r, c >> 3) + (c & 7)]) = __floats2half2_rn(v.x, v.y);
  }
  if (use_rel && !rb_aligned16) {
    for (int i = tid; i < kRows * d_rel; i += kThreads) {
      const int r = i / d_rel, dm = i - r * d_rel;
      Rs[r * rs_ld + dm] = (r0 + r < rows) ? r_q[(size_t(r0 + r) * nh + h) * d_rel + dm] : 0.f;
    }
  }
  __syncthreads();

  uint32_t q_reg[HD / 16][4];
#pragma unroll
  for (int kk = 0; kk < HD; kk += 16) {
    const int qr = warp * 16 + (lane & 15);
    const int qc8 = (kk >> 3) + (lane >> 4);
    ldmatrix_x4(q_reg[kk / 16], &Qs_tmp[qr][rel_swz_kv(qr, qc8)]);
  }
  __syncthreads();

  const int last_row = min(rows, r0 + kRows) - 1;
  const int w_first = window > 0 ? max(0, base + r0 - window + 1) : 0;
  // This warp's first key after its far key tiles; the block's first tile is its first group's.
  const int far_k = far_on ? rel_far_keys(base, wrow0, rel_extent, KT) : 0;
  // far_on 2 (k_rel_flash_prefill_far_fp8 took each row's own far keys): a group's later rows have up to a tile more,
  // which the tile from far_k masks for them (whole: a fully masked tile changes no sum).
  const int far_last = far_on == 2 ? rel_far_keys(base, min(wrow0 + 15, rows - 1), rel_extent, KT) : far_k;
  const int kstart = max(max(k_lo, w_first & ~(KT - 1)), far_on ? rel_far_keys(base, r0, rel_extent, KT) : 0);
  const int kwin = min(base + last_row + 1, k_hi);
  const int n_tiles = kstart < kwin ? (kwin - kstart + KT - 1) / KT : 0;

  // Leading tiles where every row in the CTA is strictly causal, inside window, and beyond rel_extent (zero bias/mask).
  // far_on: none (the far kernel took the first group's, and kstart ends within a tile of plain_k_limit), so every
  // tile goes through compute_general_tile, which skips a warp's own far tiles.
  const int plain_k_limit = min(kwin, base + r0 + 1 - (use_rel ? rel_extent : 0));
  const int n_plain_raw =
      (window <= 0 && !far_on && plain_k_limit > kstart) ? min(n_tiles, (plain_k_limit - kstart) / KT) : 0;
  const int n_plain = kStage64 ? (n_plain_raw & ~1) : n_plain_raw;

  float o[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m[2] = {0.f, 0.f};
  float l[2] = {t == 0 ? 1.f : 0.f, t == 0 ? 1.f : 0.f};
  if (state && (far_on ? far_last > 0 : !first_win))
    rel_flash_state<NT>(false, state, nh, h, wrow0, rows, g, t, o, m, l);

  float sv_half[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    sv_half[half] = row < rows ? sink[size_t(row) * ld_sink + h] : 0.f;
  }

  auto load_rb_tile = [&](int k0, int buf) {
    if (!stage_rb) return;
    const int d_lo = base + r0 - (k0 + KT - 1);
    if (d_lo >= rel_extent || d_lo + kRows + KT - 2 < 0) return;
    for (int i = tid; i < (kRows + KT - 1) * 4; i += kThreads) {
      const int dd = i >> 2, c4 = i & 3, dist = d_lo + dd;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (dist >= 0 && dist < rel_extent)
        v = __ldg(reinterpret_cast<const float4*>(rel_bias + size_t(dist) * 16) + c4);
      *reinterpret_cast<float4*>(&RBs[buf][dd][c4 << 2]) = v;
    }
  };

  // Pipelined P@V with 2-stage ldmatrix_x2_trans register double-buffering (zero SMEM load stalls).
  auto compute_pv_ptr = [&](const kv16 (*V_tile)[HD], const float (&s)[ST][4]) {
#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      const int j = kk / 8;
      const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                             pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
      const int vr = kk + (lane & 15);
      uint32_t b_cur[2], b_nxt[2];
      ldmatrix_x2_trans(b_cur, &V_tile[vr][rel_swz_kv(vr, 0)]);
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        if (n + 1 < NT) ldmatrix_x2_trans(b_nxt, &V_tile[vr][rel_swz_kv(vr, n + 1)]);
        mma_f16(o[n], a, b_cur);
        b_cur[0] = b_nxt[0];
        b_cur[1] = b_nxt[1];
      }
    }
  };

  // Pipelined Q@K^T: preload all 4 K-fragments for the next kk step before issuing MMAs.
  auto compute_qk_ptr = [&](const kv16 (*K_tile)[HD], float (&s)[ST][4]) {
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
    uint32_t b_cur[ST][2];
#pragma unroll
    for (int j = 0; j < ST; ++j) {
      const int kr = j * 8 + (lane & 7);
      const int kc8 = (lane >> 3) & 1;
      ldmatrix_x2(b_cur[j], &K_tile[kr][rel_swz_kv(kr, kc8)]);
    }
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) {
      uint32_t b_nxt[ST][2];
      if (kk + 16 < HD) {
#pragma unroll
        for (int j = 0; j < ST; ++j) {
          const int kr = j * 8 + (lane & 7);
          const int kc8 = ((kk + 16) >> 3) + ((lane >> 3) & 1);
          ldmatrix_x2(b_nxt[j], &K_tile[kr][rel_swz_kv(kr, kc8)]);
        }
      }
#pragma unroll
      for (int j = 0; j < ST; ++j) mma_f16(s[j], q_reg[kk / 16], b_cur[j]);
      if (kk + 16 < HD) {
#pragma unroll
        for (int j = 0; j < ST; ++j) b_cur[j][0] = b_nxt[j][0], b_cur[j][1] = b_nxt[j][1];
      }
    }
  };

  auto compute_plain_subtile = [&](const kv16 (*K_tile)[HD], const kv16 (*V_tile)[HD]) {
    if (wrow0 >= rows) return;
    float s[ST][4];
    compute_qk_ptr(K_tile, s);
    rel_flash_plain_softmax(scale, sv_half, s, o, m, l);
    compute_pv_ptr(V_tile, s);
  };

  auto compute_general_tile = [&](int k0, int buf, float4 rq0_0, float4 rq1_0, float4 rq2_0, float4 rq3_0,
                                  float4 rq0_1, float4 rq1_1, float4 rq2_1, float4 rq3_1) {
    if (wrow0 >= rows || k0 < far_k || base + wrow0 + 15 < k0 ||
        (window > 0 && k0 + KT - 1 < base + wrow0 - window + 1))
      return;
    const int d_lo = base + r0 - (k0 + KT - 1);
    const int q_lo = base + wrow0, q_hi = base + min(wrow0 + 15, rows - 1);
    const bool full = k0 + KT - 1 <= q_lo && k0 + KT - 1 < kwin && (window <= 0 || k0 >= q_hi - window + 1) &&
                      k0 >= far_last;
    const bool full_bias = full && use_rel && stage_rb && q_hi - k0 < rel_extent;
    const bool full_plain = full && (!use_rel || q_lo - (k0 + KT - 1) >= rel_extent);

    float s[ST][4];
    compute_qk_ptr(Ks[buf], s);
    float mx_h[2] = {-INFINITY, -INFINITY};
    bool tile_full_causal = full;

    if (full_bias) {
      // Bank-conflict-free RBs[buf][dd][0..15] (stride kRelRbLd=20) with 4-way interleaved rel_bias_dot16_x4
      // sharing RBs loads across half=0 and half=1 (-37.5% SMEM loads, 4x FMA ILP, zero rb_acc regs).
      const int dd_hi = (base + wrow0 + g + 8) - d_lo - k0 - 2 * t;
#pragma unroll
      for (int step = 0; step <= ST; ++step) {
        const int dd0 = dd_hi - step * 8;
        const int dd1 = dd0 - 1;
        const float* rb0p = RBs[buf][dd0];
        const float* rb1p = RBs[buf][dd1];
        const float4 p0 = *reinterpret_cast<const float4*>(rb0p);
        const float4 p1 = *reinterpret_cast<const float4*>(rb0p + 4);
        const float4 p2 = *reinterpret_cast<const float4*>(rb0p + 8);
        const float4 p3 = *reinterpret_cast<const float4*>(rb0p + 12);
        const float4 q0 = *reinterpret_cast<const float4*>(rb1p);
        const float4 q1 = *reinterpret_cast<const float4*>(rb1p + 4);
        const float4 q2 = *reinterpret_cast<const float4*>(rb1p + 8);
        const float4 q3 = *reinterpret_cast<const float4*>(rb1p + 12);
        if (step == 0) {
          float b10, b11;
          rel_bias_dot16_x2(rq0_1, rq1_1, rq2_1, rq3_1, p0, p1, p2, p3, q0, q1, q2, q3, b10, b11);
          s[0][2] = __fmul_rn(__fsub_rn(__fmaf_rn(s[0][2], scale, b10), sv_half[1]), kLog2e);
          s[0][3] = __fmul_rn(__fsub_rn(__fmaf_rn(s[0][3], scale, b11), sv_half[1]), kLog2e);
          mx_h[1] = fmaxf(mx_h[1], fmaxf(s[0][2], s[0][3]));
        } else if (step < ST) {
          float b10, b11, b00, b01;
          rel_bias_dot16_x4(rq0_1, rq1_1, rq2_1, rq3_1, rq0_0, rq1_0, rq2_0, rq3_0, p0, p1, p2, p3, q0, q1, q2, q3,
                            b10, b11, b00, b01);
          s[step][2] = __fmul_rn(__fsub_rn(__fmaf_rn(s[step][2], scale, b10), sv_half[1]), kLog2e);
          s[step][3] = __fmul_rn(__fsub_rn(__fmaf_rn(s[step][3], scale, b11), sv_half[1]), kLog2e);
          mx_h[1] = fmaxf(mx_h[1], fmaxf(s[step][2], s[step][3]));
          s[step - 1][0] = __fmul_rn(__fsub_rn(__fmaf_rn(s[step - 1][0], scale, b00), sv_half[0]), kLog2e);
          s[step - 1][1] = __fmul_rn(__fsub_rn(__fmaf_rn(s[step - 1][1], scale, b01), sv_half[0]), kLog2e);
          mx_h[0] = fmaxf(mx_h[0], fmaxf(s[step - 1][0], s[step - 1][1]));
        } else {
          float b00, b01;
          rel_bias_dot16_x2(rq0_0, rq1_0, rq2_0, rq3_0, p0, p1, p2, p3, q0, q1, q2, q3, b00, b01);
          s[ST - 1][0] = __fmul_rn(__fsub_rn(__fmaf_rn(s[ST - 1][0], scale, b00), sv_half[0]), kLog2e);
          s[ST - 1][1] = __fmul_rn(__fsub_rn(__fmaf_rn(s[ST - 1][1], scale, b01), sv_half[0]), kLog2e);
          mx_h[0] = fmaxf(mx_h[0], fmaxf(s[ST - 1][0], s[ST - 1][1]));
        }
      }
    } else {
      const bool tile_has_rel =
          use_rel && (base + wrow0) < (k0 + KT - 1 + rel_extent) && (base + wrow0 + 15) >= k0;
      tile_full_causal = (k0 >= (window > 0 ? max(0, q_hi - window + 1) : 0)) && (k0 + KT - 1 <= q_lo) &&
                         (k0 + KT <= kwin) && k0 >= far_last;
      if ((tile_full_causal && !tile_has_rel) || full_plain) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const float sv = sv_half[half];
#pragma unroll
          for (int j = 0; j < ST; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              float& v = s[j][2 * half + e];
              v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, 0.f), sv), kLog2e);
              mx_h[half] = fmaxf(mx_h[half], v);
            }
        }
      } else {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row = wrow0 + g + 8 * half, qpos = base + row;
          const int row_first = max(window > 0 ? max(0, qpos - window + 1) : 0,
                                  far_on == 2 ? rel_far_keys(base, row, rel_extent, KT) : 0);
          const float sv = sv_half[half];
          const float* rq_ptr = tile_has_rel ? &Rs[(warp * 16 + g + 8 * half) * rs_ld] : nullptr;
          const float4 r0_v = half == 0 ? rq0_0 : rq0_1, r1_v = half == 0 ? rq1_0 : rq1_1;
          const float4 r2_v = half == 0 ? rq2_0 : rq2_1, r3_v = half == 0 ? rq3_0 : rq3_1;
#pragma unroll
          for (int j = 0; j < ST; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int key = k0 + j * 8 + 2 * t + e;
              float& v = s[j][2 * half + e];
              if (tile_full_causal || (row < rows && key >= row_first && key <= qpos && key < kwin)) {
                float rb = 0.f;
                if (tile_has_rel && row < rows) {
                  const int dist = qpos - key;
                  if (dist >= 0 && dist < rel_extent) {
                    const float* br = rel_bias + size_t(dist) * d_rel;
                    if (rb_aligned16) {
                      float4 b0, b1, b2, b3;
                      if (stage_rb) {
                        const float* rbp = RBs[buf][dist - d_lo];
                        b0 = *reinterpret_cast<const float4*>(rbp);
                        b1 = *reinterpret_cast<const float4*>(rbp + 4);
                        b2 = *reinterpret_cast<const float4*>(rbp + 8);
                        b3 = *reinterpret_cast<const float4*>(rbp + 12);
                      } else {
                        b0 = __ldg(reinterpret_cast<const float4*>(br));
                        b1 = __ldg(reinterpret_cast<const float4*>(br + 4));
                        b2 = __ldg(reinterpret_cast<const float4*>(br + 8));
                        b3 = __ldg(reinterpret_cast<const float4*>(br + 12));
                      }
                      rb = rel_bias_dot16(r0_v, r1_v, r2_v, r3_v, b0, b1, b2, b3);
                    } else {
                      for (int dm = 0; dm < d_rel; ++dm) rb = __fmaf_rn(rq_ptr[dm], __ldg(br + dm), rb);
                    }
                  }
                }
                v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, rb), sv), kLog2e);
              } else {
                v = -INFINITY;
              }
              mx_h[half] = fmaxf(mx_h[half], v);
            }
        }
      }
    }

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float mx = mx_h[half];
      rel_flash_softmax(half, mx, tile_full_causal, s, o, m, l);
    }

    compute_pv_ptr(Vs[buf], s);
  };

  auto load_rq_global = [&](float4& a0, float4& a1, float4& a2, float4& a3, float4& b0, float4& b1, float4& b2,
                            float4& b3) {
    a0 = a1 = a2 = a3 = b0 = b1 = b2 = b3 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (!rb_aligned16) return;
    const int row0 = wrow0 + g, row1 = wrow0 + g + 8;
    const bool r_al16 = (reinterpret_cast<uintptr_t>(r_q) & 15u) == 0;
    auto ld4 = [&](const float* p, float4& v0, float4& v1, float4& v2, float4& v3) {
      if (r_al16) {
        v0 = __ldg(reinterpret_cast<const float4*>(p));
        v1 = __ldg(reinterpret_cast<const float4*>(p + 4));
        v2 = __ldg(reinterpret_cast<const float4*>(p + 8));
        v3 = __ldg(reinterpret_cast<const float4*>(p + 12));
      } else {
        v0 = make_float4(p[0], p[1], p[2], p[3]);
        v1 = make_float4(p[4], p[5], p[6], p[7]);
        v2 = make_float4(p[8], p[9], p[10], p[11]);
        v3 = make_float4(p[12], p[13], p[14], p[15]);
      }
    };
    if (row0 < rows) ld4(r_q + (size_t(row0) * nh + h) * 16, a0, a1, a2, a3);
    if (row1 < rows) ld4(r_q + (size_t(row1) * nh + h) * 16, b0, b1, b2, b3);
  };

  if (n_tiles > 0) {
    if constexpr (FP8) {
      // 16-byte FP8 chunks: 256 chunks / kThreads (1 chunk/thread for WARPS=8, 2 for WARPS=4).
      struct Fp8Chunk16 {
        uint4 k, v;
        float ks, vs;
        bool ok_k, ok_v;
      };
      auto fetch_fp8_k = [&](int k0, Fp8Chunk16 (&c)[kFp8Chunks], bool unchecked) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          const int r = i >> 3, col = (i & 7) << 4, pos = k0 + r;
          const bool ok = unchecked || (pos >= w_first && pos < kwin);
          c[u].ok_k = ok;
          if (ok) {
            const int cell = kv.slot_of(pos);
            const size_t at = (size_t(cell) * nkv + kvh) * HD + col;
            c[u].k = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) + at);
            c[u].ks = kv.kscales(cell)[size_t(cell) * nkv + kvh];
          }
        }
      };
      auto fetch_fp8_v = [&](int k0, Fp8Chunk16 (&c)[kFp8Chunks], bool unchecked) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          const int r = i >> 3, col = (i & 7) << 4, pos = k0 + r;
          const bool ok = unchecked || (pos >= w_first && pos < kwin);
          c[u].ok_v = ok;
          if (ok) {
            const int cell = kv.slot_of(pos);
            const size_t at = (size_t(cell) * nkv + kvh) * HD + col;
            c[u].v = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.v) + at);
            c[u].vs = kv.vscales(cell)[size_t(cell) * nkv + kvh];
          }
        }
      };
      auto fetch_fp8 = [&](int k0, Fp8Chunk16 (&c)[kFp8Chunks], bool unchecked) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          const int r = i >> 3, col = (i & 7) << 4, pos = k0 + r;
          const bool ok = unchecked || (pos >= w_first && pos < kwin);
          c[u].ok_k = ok;
          c[u].ok_v = ok;
          if (ok) {
            const int cell = kv.slot_of(pos);
            const size_t at = (size_t(cell) * nkv + kvh) * HD + col;
            c[u].k = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) + at);
            c[u].v = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.v) + at);
            c[u].ks = kv.kscales(cell)[size_t(cell) * nkv + kvh];
            c[u].vs = kv.vscales(cell)[size_t(cell) * nkv + kvh];
          }
        }
      };
      auto store_fp8_k_dst = [&](kv16 (*K_dst)[HD], const Fp8Chunk16 (&c)[kFp8Chunks], bool unchecked, int part) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          const int r = i >> 3, c8_0 = (i & 7) << 1;
          uint4 kb = make_uint4(0, 0, 0, 0);
          if (unchecked || c[u].ok_k) {
            const float ksc = c[u].ks;
            float kf[8];
            if (part == 0) {
              e4m3x4_to_float(c[u].k.x, kf);
              e4m3x4_to_float(c[u].k.y, kf + 4);
            } else {
              e4m3x4_to_float(c[u].k.z, kf);
              e4m3x4_to_float(c[u].k.w, kf + 4);
            }
            kb = make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                            pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
          }
          *reinterpret_cast<uint4*>(&K_dst[r][rel_swz_kv(r, c8_0 + part)]) = kb;
        }
      };
      auto store_fp8_v_dst = [&](kv16 (*V_dst)[HD], const Fp8Chunk16 (&c)[kFp8Chunks], bool unchecked, int part) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          const int r = i >> 3, c8_0 = (i & 7) << 1;
          uint4 vb = make_uint4(0, 0, 0, 0);
          if (unchecked || c[u].ok_v) {
            const float vsc = c[u].vs;
            float vf[8];
            if (part == 0) {
              e4m3x4_to_float(c[u].v.x, vf);
              e4m3x4_to_float(c[u].v.y, vf + 4);
            } else {
              e4m3x4_to_float(c[u].v.z, vf);
              e4m3x4_to_float(c[u].v.w, vf + 4);
            }
            vb = make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                            pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
          }
          *reinterpret_cast<uint4*>(&V_dst[r][rel_swz_kv(r, c8_0 + part)]) = vb;
        }
      };
      auto store_fp8_dst = [&](kv16 (*K_dst)[HD], kv16 (*V_dst)[HD], const Fp8Chunk16 (&c)[kFp8Chunks], bool unchecked) {
        store_fp8_k_dst(K_dst, c, unchecked, 0);
        store_fp8_k_dst(K_dst, c, unchecked, 1);
        store_fp8_v_dst(V_dst, c, unchecked, 0);
        store_fp8_v_dst(V_dst, c, unchecked, 1);
      };

      // Phase 1: unmasked plain tiles (zero bias/RBs/Rs/masking), interleaving next tile's FP8 K/V dequant &
      // prefetch directly inside Q@K^T and P@V Tensor Core MMA loops.
      if (n_plain > 0) {
        auto run_plain_step = [&](const kv16 (*K_cur)[HD], const kv16 (*V_cur)[HD], kv16 (*K_nxt)[HD],
                                  kv16 (*V_nxt)[HD], Fp8Chunk16 (&c)[kFp8Chunks], bool do_store, bool do_fetch,
                                  int fetch_k0) {
          if (wrow0 < rows) {
            float s[ST][4];
#pragma unroll
            for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
            uint32_t b_cur[ST][2];
#pragma unroll
            for (int j = 0; j < ST; ++j) {
              const int kr = j * 8 + (lane & 7);
              const int kc8 = (lane >> 3) & 1;
              ldmatrix_x2(b_cur[j], &K_cur[kr][rel_swz_kv(kr, kc8)]);
            }
#pragma unroll
            for (int kk = 0; kk < HD; kk += 16) {
              uint32_t b_nxt[ST][2];
              if (kk + 16 < HD) {
#pragma unroll
                for (int j = 0; j < ST; ++j) {
                  const int kr = j * 8 + (lane & 7);
                  const int kc8 = ((kk + 16) >> 3) + ((lane >> 3) & 1);
                  ldmatrix_x2(b_nxt[j], &K_cur[kr][rel_swz_kv(kr, kc8)]);
                }
              }
#pragma unroll
              for (int j = 0; j < ST; ++j) mma_f16(s[j], q_reg[kk / 16], b_cur[j]);
              if (do_store) {
                if (kk == 0) store_fp8_k_dst(K_nxt, c, true, 0);
                else if (kk == 32) store_fp8_k_dst(K_nxt, c, true, 1);
                else if (kk == 64 && do_fetch) fetch_fp8_k(fetch_k0, c, true);
              }
              if (kk + 16 < HD) {
#pragma unroll
                for (int j = 0; j < ST; ++j) b_cur[j][0] = b_nxt[j][0], b_cur[j][1] = b_nxt[j][1];
              }
            }

            rel_flash_plain_softmax(scale, sv_half, s, o, m, l);

#pragma unroll
            for (int kk = 0; kk < KT; kk += 16) {
              const int j = kk / 8;
              const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                                     pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
              const int vr = kk + (lane & 15);
              uint32_t vb_cur[2], vb_nxt[2];
              ldmatrix_x2_trans(vb_cur, &V_cur[vr][rel_swz_kv(vr, 0)]);
#pragma unroll
              for (int n = 0; n < NT; ++n) {
                if (n + 1 < NT) ldmatrix_x2_trans(vb_nxt, &V_cur[vr][rel_swz_kv(vr, n + 1)]);
                mma_f16(o[n], a, vb_cur);
                if (do_store) {
                  if (kk == 0 && n == 0) store_fp8_v_dst(V_nxt, c, true, 0);
                  else if (kk == 0 && n == 8) store_fp8_v_dst(V_nxt, c, true, 1);
                  else if (kk == 16 && n == 0 && do_fetch) fetch_fp8_v(fetch_k0, c, true);
                }
                vb_cur[0] = vb_nxt[0];
                vb_cur[1] = vb_nxt[1];
              }
            }
          } else if (do_store) {
            store_fp8_dst(K_nxt, V_nxt, c, true);
            if (do_fetch) fetch_fp8(fetch_k0, c, true);
          }
        };

        if constexpr (kStage64) {
          // 64-key stages (2x32 sub-tiles per __syncthreads()): halves barrier stalls and allows warps to overlap
          // softmax/SFU with Tensor Core MMA across sub-tiles 0 and 1.
          const int n_pairs = n_plain >> 1;
          Fp8Chunk16 cur_c[kFp8Chunks];
          fetch_fp8(kstart, cur_c, true);
          store_fp8_dst(Ks64[0], Vs64[0], cur_c, true);
          fetch_fp8(kstart + KT, cur_c, true);
          store_fp8_dst(Ks64[0] + KT, Vs64[0] + KT, cur_c, true);
          if (kv_prefetch && n_pairs > 1) fetch_fp8(kstart + 2 * KT, cur_c, true);
          __syncthreads();

          for (int pi = 0; pi < n_pairs; ++pi) {
            const int buf = pi & 1, next = buf ^ 1;
            const int k0 = kstart + (pi * 2) * KT;
            const bool has_next = (pi + 1 < n_pairs);
            if (has_next && !kv_prefetch) fetch_fp8(k0 + 2 * KT, cur_c, true);
            // Sub-tile 0: stores next stage's first 32 keys, then prefetches next stage's second 32 keys.
            run_plain_step(Ks64[buf], Vs64[buf], Ks64[next], Vs64[next], cur_c, has_next, kv_prefetch && has_next,
                           k0 + 3 * KT);
            if (has_next && !kv_prefetch) fetch_fp8(k0 + 3 * KT, cur_c, true);
            // Sub-tile 1: stores next stage's second 32 keys, then prefetches stage pi+2's first 32 keys.
            run_plain_step(Ks64[buf] + KT, Vs64[buf] + KT, Ks64[next] + KT, Vs64[next] + KT, cur_c, has_next,
                           kv_prefetch && (pi + 2 < n_pairs), k0 + 4 * KT);
            if (has_next) __syncthreads();
          }
          if (n_plain < n_tiles) __syncthreads();  // cleanly release Ks64/Vs64 before Phase 2 aliases RBs
        } else {
          Fp8Chunk16 cur_c[kFp8Chunks];
          fetch_fp8(kstart, cur_c, true);
          store_fp8_dst(Ks[0], Vs[0], cur_c, true);
          if (kv_prefetch && n_plain > 1) fetch_fp8(kstart + KT, cur_c, true);
          __syncthreads();
          for (int ti = 0; ti < n_plain; ++ti) {
            const int buf = ti & 1, next = buf ^ 1, k0 = kstart + ti * KT;
            const bool has_next = (ti + 1 < n_plain);
            if (has_next && !kv_prefetch) fetch_fp8(k0 + KT, cur_c, true);
            run_plain_step(Ks[buf], Vs[buf], Ks[next], Vs[next], cur_c, has_next, kv_prefetch && (ti + 2 < n_plain),
                           k0 + 2 * KT);
            if (has_next) __syncthreads();
          }
          if (n_plain < n_tiles) __syncthreads();
        }
      }

      if (n_plain < n_tiles) {
        // Phase 2: biased and/or causal/window tiles (and all tiles for SWA).
        float4 rq0_0, rq1_0, rq2_0, rq3_0, rq0_1, rq1_1, rq2_1, rq3_1;
        load_rq_global(rq0_0, rq1_0, rq2_0, rq3_0, rq0_1, rq1_1, rq2_1, rq3_1);
        Fp8Chunk16 cur_c[kFp8Chunks];
        const int p2_start = kstart + n_plain * KT;
        const int p2_tiles = n_tiles - n_plain;
        fetch_fp8(p2_start, cur_c, false);
        store_fp8_dst(Ks[0], Vs[0], cur_c, false);
        load_rb_tile(p2_start, 0);
        if (kv_prefetch && p2_tiles > 1) fetch_fp8(p2_start + KT, cur_c, false);
        __syncthreads();

        for (int ti = 0; ti < p2_tiles; ++ti) {
          const int buf = ti & 1, next = buf ^ 1, k0 = p2_start + ti * KT;
          const bool has_next = (ti + 1 < p2_tiles);
          if (has_next) {
            if (!kv_prefetch) fetch_fp8(k0 + KT, cur_c, false);
            store_fp8_dst(Ks[next], Vs[next], cur_c, false);
            load_rb_tile(k0 + KT, next);
            if (kv_prefetch && ti + 2 < p2_tiles) fetch_fp8(k0 + 2 * KT, cur_c, false);
          }
          compute_general_tile(k0, buf, rq0_0, rq1_0, rq2_0, rq3_0, rq0_1, rq1_1, rq2_1, rq3_1);
          if (has_next) __syncthreads();
        }
      }
    } else {
      const kv16* Kc = static_cast<const kv16*>(kv.k);
      const kv16* Vc = static_cast<const kv16*>(kv.v);
      auto issue_kv16_dst = [&](kv16 (*K_dst)[HD], kv16 (*V_dst)[HD], int k0) {
        for (int i = tid; i < KT * (HD / 8); i += kThreads) {
          const int r = i >> 4, c8 = i & 15, pos = k0 + r;
          const bool ok = pos >= w_first && pos < kwin;
          const int cell = ok ? kv.slot_of(pos) : 0;
          const size_t at = (size_t(cell) * nkv + kvh) * HD + (c8 << 3);
          cp_async16(&K_dst[r][rel_swz_kv(r, c8)], Kc + at, ok);
          cp_async16(&V_dst[r][rel_swz_kv(r, c8)], Vc + at, ok);
        }
        cp_async_commit();
      };
      if (n_plain > 0) {
        if constexpr (kStage64) {
          const int n_pairs = n_plain >> 1;
          issue_kv16_dst(Ks64[0], Vs64[0], kstart);
          issue_kv16_dst(Ks64[0] + KT, Vs64[0] + KT, kstart + KT);
          cp_async_wait<0>();
          __syncthreads();
          for (int pi = 0; pi < n_pairs; ++pi) {
            const int buf = pi & 1, next = buf ^ 1, k0 = kstart + (pi * 2) * KT;
            if (pi + 1 < n_pairs) {
              issue_kv16_dst(Ks64[next], Vs64[next], k0 + 2 * KT);
              issue_kv16_dst(Ks64[next] + KT, Vs64[next] + KT, k0 + 3 * KT);
            }
            compute_plain_subtile(Ks64[buf], Vs64[buf]);
            compute_plain_subtile(Ks64[buf] + KT, Vs64[buf] + KT);
            if (pi + 1 < n_pairs) {
              cp_async_wait<0>();
              __syncthreads();
            }
          }
          if (n_plain < n_tiles) __syncthreads();
        } else {
          issue_kv16_dst(Ks[0], Vs[0], kstart);
          cp_async_wait<0>();
          __syncthreads();
          for (int ti = 0; ti < n_plain; ++ti) {
            const int buf = ti & 1, next = buf ^ 1, k0 = kstart + ti * KT;
            if (ti + 1 < n_plain) issue_kv16_dst(Ks[next], Vs[next], k0 + KT);
            compute_plain_subtile(Ks[buf], Vs[buf]);
            if (ti + 1 < n_plain) {
              cp_async_wait<0>();
              __syncthreads();
            }
          }
          if (n_plain < n_tiles) __syncthreads();
        }
      }
      if (n_plain < n_tiles) {
        float4 rq0_0, rq1_0, rq2_0, rq3_0, rq0_1, rq1_1, rq2_1, rq3_1;
        load_rq_global(rq0_0, rq1_0, rq2_0, rq3_0, rq0_1, rq1_1, rq2_1, rq3_1);
        const int p2_start = kstart + n_plain * KT;
        const int p2_tiles = n_tiles - n_plain;
        issue_kv16_dst(Ks[0], Vs[0], p2_start);
        load_rb_tile(p2_start, 0);
        cp_async_wait<0>();
        __syncthreads();
        for (int ti = 0; ti < p2_tiles; ++ti) {
          const int buf = ti & 1, next = buf ^ 1, k0 = p2_start + ti * KT;
          if (ti + 1 < p2_tiles) {
            issue_kv16_dst(Ks[next], Vs[next], k0 + KT);
            load_rb_tile(k0 + KT, next);
          }
          compute_general_tile(k0, buf, rq0_0, rq1_0, rq2_0, rq3_0, rq0_1, rq1_1, rq2_1, rq3_1);
          if (ti + 1 < p2_tiles) {
            cp_async_wait<0>();
            __syncthreads();
          }
        }
      }
    }
  }

  if (state && !last_win) {
    rel_flash_state<NT>(true, state, nh, h, wrow0, rows, g, t, o, m, l);
    return;
  }
  rel_flash_output<HD, FP8>(out, o, l, wrow0, rows, h, nh, g, t, gate, ld_gate, ld_out);
}

template <int ROW_WARPS = 2>
constexpr size_t rel_flash_gqa3_smem(int d_rel) {
  constexpr int HD = 128, KT = 32, LD = HD + 8, Q_ROWS = ROW_WARPS * 16;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;
  // Double-buffered Ks[2] + Vs[2] (34.8 KB) + optional double-buffered RBs[2][Q_ROWS+KT][16] (<= 12.3 KB),
  // aliased by Qs_tmp[3 * Q_ROWS][LD] in prolog, followed by Rs[3 * Q_ROWS][rs_ld].
  const size_t q_bytes = size_t(3 * Q_ROWS) * LD * sizeof(kv16);
  const size_t kv_bytes = size_t(4 * KT) * LD * sizeof(kv16);
  const size_t rb_bytes = (d_rel == 16) ? size_t(2 * (Q_ROWS + KT)) * 16 * sizeof(float) : 0;
  const size_t kv_rb_bytes = kv_bytes + rb_bytes;
  const size_t base_bytes = q_bytes > kv_rb_bytes ? q_bytes : kv_rb_bytes;
  return base_bytes + size_t(3 * Q_ROWS) * rs_ld * sizeof(float);
}

// GQA-3 (nh == 3 * nkv, HD == 128) prefill FlashAttention: shares one double-buffered KV load across all 3 Q-heads
// and ROW_WARPS*16 Q-rows (Q held in registers via prolog SMEM alias, bit-identical to k_rel_flash_prefill).
// ROW_WARPS=4 (12 warps = 384 threads, 64 Q-rows) doubles SM occupancy, halves KV/FP8-unpack traffic per Q-row,
// drops per-thread FP8 prefetch state to 1 chunk, stages double-buffered rel_bias in SMEM, and schedules longest
// causal tiles first (reverse blockIdx.y) to eliminate tail-wave imbalance.  far_on: as k_rel_flash_prefill's.
template <bool FP8, int ROW_WARPS = 2>
__global__ void __launch_bounds__(3 * ROW_WARPS * 32, 1)
    k_rel_flash_prefill_gqa3(const float* __restrict__ q, const float* __restrict__ r_q, KvRef kv,
                             const float* __restrict__ rel_bias, const float* __restrict__ sink, int ld_sink,
                             const float* __restrict__ gate, int ld_gate, int nh, int nkv, int d_rel, int rel_extent,
                             int window, int rows, float scale, const DevParams* P, int pos_add, int k_lo, int k_hi,
                             int first_win, int last_win, float* __restrict__ state, Out out, int ld_out,
                             int far_on) {
  pdl_trigger();
  constexpr int HD = 128, KT = 32, LD = HD + 8, NT = HD / 8, ST = KT / 8;
  constexpr int Q_ROWS = ROW_WARPS * 16;
  constexpr int kThreads = 3 * ROW_WARPS * 32;
  constexpr int kFp8Chunks = (256 + kThreads - 1) / kThreads;
  constexpr int kRbRows = Q_ROWS + KT;
  constexpr float kLog2e = 1.4426950408889634f;
  const int rs_ld = d_rel > 0 ? ((d_rel + 3) / 4) * 4 : 0;

  const size_t q_bytes = size_t(3 * Q_ROWS) * LD * sizeof(kv16);
  const size_t kv_bytes = size_t(4 * KT) * LD * sizeof(kv16);
  const size_t rb_bytes = (d_rel == 16) ? size_t(2 * kRbRows) * 16 * sizeof(float) : 0;
  const size_t rs_off = (q_bytes > kv_bytes + rb_bytes) ? q_bytes : (kv_bytes + rb_bytes);

  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Qs_tmp)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw);
  kv16(*Ks)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw);
  kv16(*Vs)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw + size_t(2 * KT) * LD * sizeof(kv16));
  float(*RBs)[kRbRows][16] = reinterpret_cast<float(*)[kRbRows][16]>(sm_raw + kv_bytes);
  float* Rs = reinterpret_cast<float*>(sm_raw + rs_off);

  // Schedule longest causal row-blocks first so short blocks fill the tail wave.
  const int kvh = blockIdx.x;
  const int r0 = int(gridDim.y - 1 - blockIdx.y) * Q_ROWS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g_head = warp / ROW_WARPS, w_row = warp - g_head * ROW_WARPS, h = kvh * 3 + g_head;
  const int g = lane >> 2, t = lane & 3;
  const int base = P->position + pos_add;

  // Stage 3 * Q_ROWS Q rows into Qs_tmp (aliasing Ks/Vs/RBs before KV loads), then pull into per-warp MMA registers.
  for (int i = tid; i < 3 * Q_ROWS * (HD / 2); i += kThreads) {
    const int row_idx = i / (HD / 2), c = 2 * (i % (HD / 2));
    const int gh = row_idx / Q_ROWS, r = row_idx - gh * Q_ROWS;
    float2 v = make_float2(0.f, 0.f);
    if (r0 + r < rows) v = *reinterpret_cast<const float2*>(q + (size_t(r0 + r) * nh + kvh * 3 + gh) * HD + c);
    *reinterpret_cast<__half2*>(&Qs_tmp[row_idx][c]) = __floats2half2_rn(v.x, v.y);
  }
  const bool use_rel = d_rel > 0 && rel_extent > 0 && rel_bias != nullptr;
  if (use_rel) {
    for (int i = tid; i < 3 * Q_ROWS * d_rel; i += kThreads) {
      const int row_idx = i / d_rel, dm = i - row_idx * d_rel;
      const int gh = row_idx / Q_ROWS, r = row_idx - gh * Q_ROWS;
      Rs[row_idx * rs_ld + dm] =
          (r0 + r < rows) ? r_q[(size_t(r0 + r) * nh + kvh * 3 + gh) * d_rel + dm] : 0.f;
    }
  }
  __syncthreads();

  uint32_t q_reg[HD / 16][4];
#pragma unroll
  for (int kk = 0; kk < HD; kk += 16)
    ldmatrix_x4(q_reg[kk / 16], &Qs_tmp[warp * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
  __syncthreads();

  const int wrow0 = r0 + w_row * 16;
  const int last_row = min(rows, r0 + Q_ROWS) - 1;
  const int w_first = window > 0 ? max(0, base + r0 - window + 1) : 0;
  const int far_k = far_on ? rel_far_keys(base, wrow0, rel_extent, KT) : 0;
  // far_on 2 (k_rel_flash_prefill_far_fp8 took each row's own far keys): a group's later rows have up to a tile more,
  // which the tile from far_k masks for them (whole: a fully masked tile changes no sum).
  const int far_last = far_on == 2 ? rel_far_keys(base, min(wrow0 + 15, rows - 1), rel_extent, KT) : far_k;
  const int kstart = max(max(k_lo, w_first & ~(KT - 1)), far_on ? rel_far_keys(base, r0, rel_extent, KT) : 0);
  const int kwin = min(base + last_row + 1, k_hi);
  const int n_tiles = kstart < kwin ? (kwin - kstart + KT - 1) / KT : 0;

  float o[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m[2] = {0.f, 0.f};
  float l[2] = {t == 0 ? 1.f : 0.f, t == 0 ? 1.f : 0.f};
  if (state && (far_on ? far_last > 0 : !first_win))
    rel_flash_state<NT>(false, state, nh, h, wrow0, rows, g, t, o, m, l);

  float sv_half[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    sv_half[half] = row < rows ? sink[size_t(row) * ld_sink + h] : 0.f;
  }
  const bool rb_aligned16 = use_rel && d_rel == 16 && (reinterpret_cast<uintptr_t>(rel_bias) & 15u) == 0;
  const bool stage_rb = rb_aligned16;

  auto load_rb_tile = [&](int k0, int buf) {
    if (!stage_rb) return;
    const int d_lo = max(0, base + r0 - (k0 + KT - 1));
    const int d_hi = min(rel_extent - 1, base + last_row - k0);
    if (d_lo > d_hi) return;
    const int n_rows = d_hi - d_lo + 1;
    for (int i = tid; i < n_rows * 4; i += kThreads) {
      const int rr = i >> 2, c4 = (i & 3) << 2;
      *reinterpret_cast<float4*>(&RBs[buf][rr][c4]) =
          __ldg(reinterpret_cast<const float4*>(rel_bias + size_t(d_lo + rr) * 16 + c4));
    }
  };

  auto run_tile = [&](int k0, int buf) {
    if (wrow0 >= rows || k0 < far_k || base + wrow0 + 15 < k0 ||
        (window > 0 && k0 + KT - 1 < base + wrow0 - window + 1))
      return;
    float s[ST][4];
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) {
#pragma unroll
      for (int j = 0; j < ST; ++j) {
        uint32_t b[2];
        ldmatrix_x2(b, &Ks[buf][j * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
        mma_f16(s[j], q_reg[kk / 16], b);
      }
    }

    const bool tile_has_rel =
        use_rel && (base + wrow0) < (k0 + KT - 1 + rel_extent) && (base + wrow0 + 15) >= k0;
    const bool tile_full_causal =
        (wrow0 + 15 < rows) && (k0 >= (window > 0 ? max(0, base + wrow0 + 15 - window + 1) : 0)) &&
        (k0 + KT - 1 <= base + wrow0) && (k0 + KT <= kwin) && k0 >= far_last;
    const int rb_d_lo = stage_rb ? max(0, base + r0 - (k0 + KT - 1)) : 0;
    const bool tile_all_rel_smem =
        tile_full_causal && tile_has_rel && stage_rb && (base + wrow0 + 15 - k0 < rel_extent);

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = wrow0 + g + 8 * half, qpos = base + row;
      const int row_first = max(window > 0 ? max(0, qpos - window + 1) : 0,
                                  far_on == 2 ? rel_far_keys(base, row, rel_extent, KT) : 0);
      const float sv = sv_half[half];
      float mx = -INFINITY;
      if (tile_full_causal && !tile_has_rel) {
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& v = s[j][2 * half + e];
            v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, 0.f), sv), kLog2e);
            mx = fmaxf(mx, v);
          }
      } else if (tile_all_rel_smem) {
        const float* rq_ptr = &Rs[(warp * 16 + g + 8 * half) * rs_ld];
        const float4 rq0 = *reinterpret_cast<const float4*>(rq_ptr);
        const float4 rq1 = *reinterpret_cast<const float4*>(rq_ptr + 4);
        const float4 rq2 = *reinterpret_cast<const float4*>(rq_ptr + 8);
        const float4 rq3 = *reinterpret_cast<const float4*>(rq_ptr + 12);
        const int dist0 = qpos - (k0 + 2 * t) - rb_d_lo;
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float* br = RBs[buf][dist0 - j * 8 - e];
            const float4 b0 = *reinterpret_cast<const float4*>(br);
            const float4 b1 = *reinterpret_cast<const float4*>(br + 4);
            const float4 b2 = *reinterpret_cast<const float4*>(br + 8);
            const float4 b3 = *reinterpret_cast<const float4*>(br + 12);
            float rb = __fmaf_rn(rq0.x, b0.x, __fmaf_rn(rq0.y, b0.y, __fmaf_rn(rq0.z, b0.z, __fmul_rn(rq0.w, b0.w))));
            rb = __fmaf_rn(rq1.x, b1.x, __fmaf_rn(rq1.y, b1.y, __fmaf_rn(rq1.z, b1.z, __fmaf_rn(rq1.w, b1.w, rb))));
            rb = __fmaf_rn(rq2.x, b2.x, __fmaf_rn(rq2.y, b2.y, __fmaf_rn(rq2.z, b2.z, __fmaf_rn(rq2.w, b2.w, rb))));
            rb = __fmaf_rn(rq3.x, b3.x, __fmaf_rn(rq3.y, b3.y, __fmaf_rn(rq3.z, b3.z, __fmaf_rn(rq3.w, b3.w, rb))));
            float& v = s[j][2 * half + e];
            v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, rb), sv), kLog2e);
            mx = fmaxf(mx, v);
          }
      } else {
        float4 rq0, rq1, rq2, rq3;
        const float* rq_ptr = tile_has_rel ? &Rs[(warp * 16 + g + 8 * half) * rs_ld] : nullptr;
        if (tile_has_rel && rb_aligned16 && row < rows) {
          rq0 = *reinterpret_cast<const float4*>(rq_ptr);
          rq1 = *reinterpret_cast<const float4*>(rq_ptr + 4);
          rq2 = *reinterpret_cast<const float4*>(rq_ptr + 8);
          rq3 = *reinterpret_cast<const float4*>(rq_ptr + 12);
        }
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = k0 + j * 8 + 2 * t + e;
            float& v = s[j][2 * half + e];
            if (tile_full_causal || (row < rows && key >= row_first && key <= qpos && key < kwin)) {
              float rb = 0.f;
              if (tile_has_rel) {
                const int dist = qpos - key;
                if (dist >= 0 && dist < rel_extent) {
                  if (stage_rb) {
                    const float* br = RBs[buf][dist - rb_d_lo];
                    const float4 b0 = *reinterpret_cast<const float4*>(br);
                    const float4 b1 = *reinterpret_cast<const float4*>(br + 4);
                    const float4 b2 = *reinterpret_cast<const float4*>(br + 8);
                    const float4 b3 = *reinterpret_cast<const float4*>(br + 12);
                    rb = __fmaf_rn(rq0.x, b0.x, __fmaf_rn(rq0.y, b0.y, __fmaf_rn(rq0.z, b0.z, __fmul_rn(rq0.w, b0.w))));
                    rb = __fmaf_rn(rq1.x, b1.x,
                                   __fmaf_rn(rq1.y, b1.y, __fmaf_rn(rq1.z, b1.z, __fmaf_rn(rq1.w, b1.w, rb))));
                    rb = __fmaf_rn(rq2.x, b2.x,
                                   __fmaf_rn(rq2.y, b2.y, __fmaf_rn(rq2.z, b2.z, __fmaf_rn(rq2.w, b2.w, rb))));
                    rb = __fmaf_rn(rq3.x, b3.x,
                                   __fmaf_rn(rq3.y, b3.y, __fmaf_rn(rq3.z, b3.z, __fmaf_rn(rq3.w, b3.w, rb))));
                  } else {
                    const float* br = rel_bias + size_t(dist) * d_rel;
                    for (int dm = 0; dm < d_rel; ++dm) rb = __fmaf_rn(rq_ptr[dm], __ldg(br + dm), rb);
                  }
                }
              }
              v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, rb), sv), kLog2e);
            } else {
              v = -INFINITY;
            }
            mx = fmaxf(mx, v);
          }
      }
      rel_flash_softmax(half, mx, tile_full_causal, s, o, m, l);
    }

#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      const int j = kk / 8;
      const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                             pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        uint32_t b[2];
        ldmatrix_x2_trans(b, &Vs[buf][kk + (lane & 15)][n * 8]);
        mma_f16(o[n], a, b);
      }
    }
  };

  if (n_tiles > 0) {
    if constexpr (FP8) {
      struct Fp8Chunk {
        uint4 k, v;
        float ks, vs;
        bool ok;
      };
      auto prefetch_fp8 = [&](int k0, Fp8Chunk (&c)[kFp8Chunks]) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          if (i < 256) {
            const int r = i >> 3, col = (i & 7) << 4, pos = k0 + r;
            const bool ok = pos >= w_first && pos < kwin;
            c[u].ok = ok;
            if (ok) {
              const int cell = kv.slot_of(pos);
              const size_t at = (size_t(cell) * nkv + kvh) * HD + col;
              c[u].k = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) + at);
              c[u].v = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.v) + at);
              c[u].ks = kv.kscales(cell)[size_t(cell) * nkv + kvh];
              c[u].vs = kv.vscales(cell)[size_t(cell) * nkv + kvh];
            }
          }
        }
      };
      auto unpack_fp8 = [&](const Fp8Chunk (&c)[kFp8Chunks], int buf) {
#pragma unroll
        for (int u = 0; u < kFp8Chunks; ++u) {
          const int i = tid + u * kThreads;
          if (i < 256) {
            const int r = i >> 3, col = (i & 7) << 4;
            uint4 kb0 = make_uint4(0, 0, 0, 0), kb1 = kb0, vb0 = kb0, vb1 = kb0;
            if (c[u].ok) {
              const float ksc = c[u].ks, vsc = c[u].vs;
              float kf[8], vf[8];
              e4m3x4_to_float(c[u].k.x, kf);
              e4m3x4_to_float(c[u].k.y, kf + 4);
              e4m3x4_to_float(c[u].v.x, vf);
              e4m3x4_to_float(c[u].v.y, vf + 4);
              kb0 = make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                               pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
              vb0 = make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                               pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
              e4m3x4_to_float(c[u].k.z, kf);
              e4m3x4_to_float(c[u].k.w, kf + 4);
              e4m3x4_to_float(c[u].v.z, vf);
              e4m3x4_to_float(c[u].v.w, vf + 4);
              kb1 = make_uint4(pack_f16(kf[0] * ksc, kf[1] * ksc), pack_f16(kf[2] * ksc, kf[3] * ksc),
                               pack_f16(kf[4] * ksc, kf[5] * ksc), pack_f16(kf[6] * ksc, kf[7] * ksc));
              vb1 = make_uint4(pack_f16(vf[0] * vsc, vf[1] * vsc), pack_f16(vf[2] * vsc, vf[3] * vsc),
                               pack_f16(vf[4] * vsc, vf[5] * vsc), pack_f16(vf[6] * vsc, vf[7] * vsc));
            }
            *reinterpret_cast<uint4*>(&Ks[buf][r][col]) = kb0;
            *reinterpret_cast<uint4*>(&Ks[buf][r][col + 8]) = kb1;
            *reinterpret_cast<uint4*>(&Vs[buf][r][col]) = vb0;
            *reinterpret_cast<uint4*>(&Vs[buf][r][col + 8]) = vb1;
          }
        }
      };
      {
        Fp8Chunk first_c[kFp8Chunks];
        prefetch_fp8(kstart, first_c);
        load_rb_tile(kstart, 0);
        unpack_fp8(first_c, 0);
      }
      __syncthreads();
      Fp8Chunk nxt_c[kFp8Chunks];
      for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1, nxt = cur ^ 1, k0 = kstart + ti * KT;
        if (ti + 1 < n_tiles) prefetch_fp8(k0 + KT, nxt_c);
        run_tile(k0, cur);
        if (ti + 1 < n_tiles) {
          load_rb_tile(k0 + KT, nxt);
          unpack_fp8(nxt_c, nxt);
          __syncthreads();
        }
      }
    } else {
      const kv16* Kc = static_cast<const kv16*>(kv.k);
      const kv16* Vc = static_cast<const kv16*>(kv.v);
      auto issue_f16 = [&](int k0, int buf) {
        for (int i = tid; i < KT * (HD / 8); i += kThreads) {
          const int r = i >> 4, c = (i & 15) << 3, pos = k0 + r;
          const bool ok = pos >= w_first && pos < kwin;
          const int cell = ok ? kv.slot_of(pos) : 0;
          const size_t at = (size_t(cell) * nkv + kvh) * HD + c;
          cp_async16(&Ks[buf][r][c], Kc + at, ok);
          cp_async16(&Vs[buf][r][c], Vc + at, ok);
        }
        cp_async_commit();
      };
      issue_f16(kstart, 0);
      load_rb_tile(kstart, 0);
      for (int ti = 0; ti < n_tiles; ++ti) {
        const int cur = ti & 1, nxt = cur ^ 1, k0 = kstart + ti * KT;
        if (ti + 1 < n_tiles) {
          issue_f16(k0 + KT, nxt);
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();
        run_tile(k0, cur);
        if (ti + 1 < n_tiles) {
          load_rb_tile(k0 + KT, nxt);
          __syncthreads();
        }
      }
    }
  }

  if (state && !last_win) {
    rel_flash_state<NT>(true, state, nh, h, wrow0, rows, g, t, o, m, l);
    return;
  }
  rel_flash_output<HD, FP8>(out, o, l, wrow0, rows, h, nh, g, t, gate, ld_gate, ld_out);
}

// A block of the far kernel: a KV head's three query heads, 64 rows each, a warp a head's 16 rows.
constexpr int kRelFarRows = 64, kRelFarThreads = 3 * 2 * kRelFarRows;

// The key tiles the far kernel computes between two barriers: two of a binary16 cache; one of an FP8 cache, whose
// next tile's bytes wait in registers.
__host__ __device__ constexpr int rel_far_tiles(bool fp8) { return fp8 ? 1 : 2; }

constexpr size_t rel_flash_far_smem(bool fp8) {
  constexpr int HD = 128, KT = 32, LD = HD + 8;
  // The queries' staging (read into registers before the first key tile) lies over the K and V tiles' buffers.
  const size_t queries = size_t(3 * kRelFarRows) * LD * sizeof(kv16);
  const size_t tiles = size_t(4 * rel_far_tiles(fp8) * KT) * LD * sizeof(kv16);
  return queries > tiles ? queries : tiles;
}

// The far key tiles of a prompt pass (option attn_far_tiles; head dim 128, three query heads a KV head, no sliding
// window, a cache of a slot a position): for each group of 16 rows the key tiles rel_far_keys names, which take no
// bias and no mask.  The tiles, their order and every operation on a row are k_rel_flash_prefill's on such a tile
// (each rounding written out: the compiler fuses no product into a sum), so the softmax state this kernel leaves in
// `state` (rel_flash_state's layout) is to the bit what that kernel holds after them, and the pass's other kernel
// goes on from it (its `far_on`).
// Without the bias a thread keeps within the 170 registers a block of 12 warps leaves it (the queries in
// registers), on every architecture, where a kernel that carries the bias has the warps its registers allow (on
// sm_100 and sm_120 6 to 8 an SM; on sm_80 to sm_90 the group kernel 6, the per-head kernel over binary16 caches
// up to 12): a warp scheduler's tensor cores take one MMA every 16 cycles (`cuda_bench relflash ROWS CTX probe`),
// and a warp's 64 MMAs a tile leave them idle most of the tile unless other warps of its scheduler have theirs
// ready.  One barrier every TS tiles (rel_far_tiles): K and V of the next TS tiles arrive (cp.async; an FP8 tile's
// bytes through registers, converted as the other kernels convert them) while the warps compute these.
template <bool FP8>
__global__ void __launch_bounds__(kRelFarThreads)
    k_rel_flash_prefill_far(const float* __restrict__ q, KvRef kv, const float* __restrict__ sink, int ld_sink,
                            int nh, int nkv, int rel_extent, int rows, float scale, const DevParams* P, int pos_add,
                            float* __restrict__ state) {
  pdl_trigger();
  constexpr int HD = 128, KT = 32, LD = HD + 8, NT = HD / 8, ST = KT / 8, TS = rel_far_tiles(FP8);
  constexpr float kLog2e = 1.4426950408889634f;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Qs_tmp)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw);
  // Two sets of TS tiles each of K and V: tile i in set (i / TS) & 1.
  kv16(*Ks)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw);
  kv16(*Vs)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw + size_t(2 * TS * KT) * LD * sizeof(kv16));

  const int kvh = blockIdx.x, r0 = blockIdx.y * kRelFarRows, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = kvh * 3 + (warp >> 2), wrow0 = r0 + (warp & 3) * 16;
  const int g = lane >> 2, t = lane & 3;
  const int base = P->position + pos_add;
  // This warp's far key tiles, and the block's: its last group of rows has the most.
  const int wn = wrow0 < rows ? rel_far_keys(base, wrow0, rel_extent, KT) / KT : 0;
  const int n = rel_far_keys(base, min(r0 + kRelFarRows - 16, (rows - 1) & ~15), rel_extent, KT) / KT;
  if (n <= 0) return;

  // The block's queries in binary16, head after head, then each warp's 16 rows into its registers.
  for (int i = tid; i < 3 * kRelFarRows * (HD / 2); i += kRelFarThreads) {
    const int rr = i / (HD / 2), c = 2 * (i % (HD / 2)), r = rr % kRelFarRows, hh = kvh * 3 + rr / kRelFarRows;
    float2 v = make_float2(0.f, 0.f);
    if (r0 + r < rows) v = *reinterpret_cast<const float2*>(q + (size_t(r0 + r) * nh + hh) * HD + c);
    *reinterpret_cast<__half2*>(&Qs_tmp[rr][c]) = __floats2half2_rn(v.x, v.y);
  }
  __syncthreads();
  uint32_t q_reg[HD / 16][4];
#pragma unroll
  for (int kk = 0; kk < HD; kk += 16)
    ldmatrix_x4(q_reg[kk / 16], &Qs_tmp[warp * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
  __syncthreads();

  float o[NT][4];
#pragma unroll
  for (int nn = 0; nn < NT; ++nn) o[nn][0] = o[nn][1] = o[nn][2] = o[nn][3] = 0.f;
  // Virtual 0 sink, as k_rel_flash_prefill starts a row.
  float m[2] = {0.f, 0.f};
  float l[2] = {t == 0 ? 1.f : 0.f, t == 0 ? 1.f : 0.f};
  float sv_half[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    sv_half[half] = row < rows ? sink[size_t(row) * ld_sink + h] : 0.f;
  }

  auto tile_set = [](int ti) { return ((ti / TS) & 1) * TS + ti % TS; };
  // One key tile for this warp's 16 rows: QK^T, the online softmax, PV.
  auto run_tile = [&](int ti) {
    const int buf = tile_set(ti);
    float s[ST][4];
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kk = 0; kk < HD; kk += 16) {
#pragma unroll
      for (int j = 0; j < ST; ++j) {
        uint32_t b[2];
        ldmatrix_x2(b, &Ks[buf][j * 8 + (lane & 7)][kk + ((lane >> 3) & 1) * 8]);
        mma_f16(s[j], q_reg[kk / 16], b);
      }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float sv = sv_half[half];
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < ST; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& v = s[j][2 * half + e];
          v = __fmul_rn(__fsub_rn(__fmaf_rn(v, scale, 0.f), sv), kLog2e);
          mx = fmaxf(mx, v);
        }
      rel_flash_softmax(half, mx, true, s, o, m, l);
    }
#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      const int j = kk / 8;
      const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                             pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
#pragma unroll
      for (int nn = 0; nn < NT; ++nn) {
        uint32_t b[2];
        ldmatrix_x2_trans(b, &Vs[buf][kk + (lane & 15)][nn * 8]);
        mma_f16(o[nn], a, b);
      }
    }
  };

  if constexpr (FP8) {
    // A tile's bytes: 256 pieces of 16 dims of K and of V, a piece a thread.
    auto fetch = [&](int ti, RelFarPiece& c) {
      if (tid >= KT * (HD / 16)) return;
      const int pos = ti * KT + (tid >> 3);
      const size_t at = (size_t(pos) * nkv + kvh) * HD + ((tid & 7) << 4);
      c.k = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.k) + at);
      c.v = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(kv.v) + at);
      c.ks = kv.kscales(pos)[size_t(pos) * nkv + kvh];
      c.vs = kv.vscales(pos)[size_t(pos) * nkv + kvh];
    };
    auto unpack = [&](int ti, const RelFarPiece& c) {
      if (tid >= KT * (HD / 16)) return;
      const int buf = tile_set(ti), r = tid >> 3, col = (tid & 7) << 4;
      rel_far_store(c, Ks, Vs, buf, r, col);
    };
    RelFarPiece next;
    fetch(0, next);
    unpack(0, next);
    for (int ti = 0; ti < n; ++ti) {
      __syncthreads();  // tile ti is in its set, and no warp reads the other set any more
      if (ti + 1 < n) fetch(ti + 1, next);
      if (ti < wn) run_tile(ti);
      if (ti + 1 < n) unpack(ti + 1, next);
    }
  } else {
    const kv16* Kc = static_cast<const kv16*>(kv.k);
    const kv16* Vc = static_cast<const kv16*>(kv.v);
    auto issue = [&](int first) {  // the TS tiles from `first` on, those the block has
      for (int i = tid; i < TS * KT * (HD / 8); i += kRelFarThreads) {
        const int ti = first + i / (KT * (HD / 8)), r = (i >> 4) % KT, c = (i & 15) << 3;
        if (ti >= n) break;
        const size_t at = (size_t(ti * KT + r) * nkv + kvh) * HD + c;
        cp_async16(&Ks[tile_set(ti)][r][c], Kc + at);
        cp_async16(&Vs[tile_set(ti)][r][c], Vc + at);
      }
      cp_async_commit();
    };
    issue(0);
    for (int first = 0; first < n; first += TS) {
      cp_async_wait<0>();
      __syncthreads();  // these TS tiles are in their set, and no warp reads the other set any more
      if (first + TS < n) issue(first + TS);
#pragma unroll
      for (int u = 0; u < TS; ++u)
        if (first + u < wn) run_tile(first + u);
    }
  }

  if (wn > 0) rel_flash_state<NT>(true, state, nh, h, wrow0, rows, g, t, o, m, l);
}

// The far key tiles of a prompt pass on FP8 tensor cores (KernelOptions::flash_fp8, an FP8 cache): the far kernel's
// blocks and softmax state, k_flash_gqa_fp8's arithmetic.  The cache's e4m3 bytes go into mma.m16n8k32 as they are,
// each query times its power of two rounded to e4m3 (e4m3_query_fit), a score one binary16 sum moved into float32
// once; P times the value scales, scaled to kE4m3ProbSum a row over a tile, rounded to e4m3, and a tile's P V one
// binary16 sum.  Each row takes its own far keys (rel_far_keys of the row: its position alone gives them, a multiple
// of 32) in key tiles of 64 on absolute positions, the keys past them masked, so a row's bits depend neither on its
// pass's rows nor on where they start.  The virtual 0 sink and each row's sink logit as the far kernel's: a pair's
// log2 logit is q k scale log2(e) less the sink's, so the state it leaves (rel_flash_state's layout, m in those units,
// l a lane's share; every row of a warp that has far keys) is one the pass's other kernel goes on from (far_on 2).
constexpr int kRelFarFp8Keys = 64;
constexpr size_t kRelFarFp8Smem = size_t(2) * 2 * kRelFarFp8Keys * 128 + size_t(2) * 2 * kRelFarFp8Keys * sizeof(float);

__global__ void __launch_bounds__(kRelFarThreads)
    k_rel_flash_prefill_far_fp8(const float* __restrict__ q, KvRef kv, const float* __restrict__ sink, int ld_sink,
                                int nh, int nkv, int rel_extent, int rows, float scale, const DevParams* P,
                                int pos_add, float* __restrict__ state) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  __trap();
#else
  constexpr int HD = 128, KT = 32, KEYS = kRelFarFp8Keys, KS = HD / 32, CH = HD / 16, SG = KEYS / 8;
  constexpr float kLog2e = 1.4426950408889634f;
  pdl_trigger();
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* const raw = smem;  // [buffer][K, V][key][HD], chunk c of key r at 16 (c ^ (r & 7))
  auto row_scales = reinterpret_cast<float (*)[2][KEYS]>(smem + size_t(2) * 2 * KEYS * HD);  // [buffer][K, V][key]
  // The last rows have the most far keys: they start first, the short blocks fill the tail.
  const int kvh = blockIdx.x, r0 = (int(gridDim.y) - 1 - int(blockIdx.y)) * kRelFarRows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int h = kvh * 3 + (warp >> 2), wrow0 = r0 + (warp & 3) * 16;
  const int base = P->position + pos_add;
  // This warp's far keys (its last row has the most), and the block's.
  const int wn = wrow0 < rows ? rel_far_keys(base, min(wrow0 + 15, rows - 1), rel_extent, KT) : 0;
  const int n = rel_far_keys(base, min(r0 + kRelFarRows, rows) - 1, rel_extent, KT);
  if (n <= 0) return;

  const int pitch = nkv * HD;
  const uint8_t* const codes[2] = {static_cast<const uint8_t*>(kv.k) + size_t(kvh) * HD,
                                   static_cast<const uint8_t*>(kv.v) + size_t(kvh) * HD};
  auto load = [&](int buf, int k0) {  // keys from n on: zeros
    unsigned char* to = raw + size_t(buf) * 2 * KEYS * HD;
    for (int i = tid; i < 2 * KEYS * CH; i += kRelFarThreads) {
      const int v = i / (KEYS * CH), r = (i / CH) % KEYS, c = i % CH;
      const bool ok = k0 + r < n;
      cp_async16(to + (v * KEYS + r) * HD + 16 * (c ^ (r & 7)), codes[v] + size_t(ok ? k0 + r : k0) * pitch + 16 * c,
                 ok);
    }
    if (tid < 2 * KEYS) {
      const int v = tid / KEYS, r = tid % KEYS;
      const bool ok = k0 + r < n;
      const int key = ok ? k0 + r : k0;
      cp_async4(&row_scales[buf][v][r], (v ? kv.vscales(key) : kv.kscales(key)) + size_t(key) * nkv + kvh, ok);
    }
    cp_async_commit();
  };
  load(0, 0);

  // The rows' A fragments: words 0, 1 dims 32 s + 4 t .. + 3 of rows g, g + 8; words 2, 3 the same + 16.
  uint32_t qa[KS][4];
  float unit[2], sink2[2];  // what a product times its key's scale is multiplied by; the sink's log2 logit
  int far[2];               // the row's far keys
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    far[half] = row < rows ? rel_far_keys(base, row, rel_extent, KT) : 0;
    const float* at = row < rows ? q + (size_t(row) * nh + h) * HD + 4 * t : nullptr;
    auto part = [&](int s, int hh) {
      return at ? *reinterpret_cast<const float4*>(at + 32 * s + 16 * hh) : make_float4(0.f, 0.f, 0.f, 0.f);
    };
    float n2 = 0.f;
#pragma unroll
    for (int s = 0; s < KS; ++s)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const float4 v = part(s, hh);
        n2 = __fmaf_rn(v.x, v.x, __fmaf_rn(v.y, v.y, __fmaf_rn(v.z, v.z, __fmaf_rn(v.w, v.w, n2))));
      }
    n2 += __shfl_xor_sync(0xffffffffu, n2, 1);
    n2 += __shfl_xor_sync(0xffffffffu, n2, 2);
    float fit;
    e4m3_query_fit(n2, scale, &fit, &unit[half]);
#pragma unroll
    for (int s = 0; s < KS; ++s)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const float4 v = part(s, hh);
        qa[s][2 * hh + half] = pack_e4m3x4(v.x * fit, v.y * fit, v.z * fit, v.w * fit);
      }
    sink2[half] = row < rows ? __fmul_rn(sink[size_t(row) * ld_sink + h], kLog2e) : 0.f;
  }
  // The online softmax from the virtual 0 sink: o[c][half][i] is dim 16 c + 4 t + i of row g (half 0) or g + 8.
  float o[CH][2][4], m[2] = {0.f, 0.f}, l[2] = {t == 0 ? 1.f : 0.f, t == 0 ? 1.f : 0.f};
#pragma unroll
  for (int c = 0; c < CH; ++c)
#pragma unroll
    for (int half = 0; half < 2; ++half) o[c][half][0] = o[c][half][1] = o[c][half][2] = o[c][half][3] = 0.f;

  for (int k0 = 0; k0 < n; k0 += KEYS) {
    const int buf = (k0 / KEYS) & 1;
    cp_async_wait<0>();
    __syncthreads();  // the tile landed, and every warp is done with the other buffer
    if (k0 + KEYS < n) load(buf ^ 1, k0 + KEYS);
    if (k0 >= wn) continue;
    const unsigned char* const kt = raw + size_t(buf) * 2 * KEYS * HD;
    const unsigned char* const vt = kt + KEYS * HD;

    // S = Q K^T: s[j] holds keys 8 j + 2 t (+1) of rows g (0, 1) and g + 8 (2, 3), times the keys' scales.
    float s[SG][4];
    {
      uint32_t c16[SG][2];
#pragma unroll
      for (int j = 0; j < SG; ++j) c16[j][0] = c16[j][1] = 0u;
#pragma unroll
      for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int j = 0; j < SG; j += 2) {  // key groups j and j + 1 in one load: dims 32 ks .., 32 ks + 16 .. of each
          const int mi = lane >> 3, r = 8 * (j + (mi >> 1)) + (lane & 7), chunk = 2 * ks + (mi & 1);
          uint32_t b[4];
          ldmatrix_x4(b, kt + r * HD + 16 * (chunk ^ (r & 7)));
          mma_e4m3_sum16(c16[j], qa[ks], b);
          mma_e4m3_sum16(c16[j + 1], qa[ks], b + 2);
        }
#pragma unroll
      for (int j = 0; j < SG; ++j) {
        const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&c16[j][0]));
        const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&c16[j][1]));
        s[j][0] = x.x, s[j][1] = x.y, s[j][2] = y.x, s[j][3] = y.y;
      }
    }
    auto row_scale = [&](int v, int j, int e) { return row_scales[buf][v][j * 8 + 2 * t + e]; };

    // The online softmax, then P times the value scales, scaled to kE4m3ProbSum a row, as e4m3.  All: every key of
    // the tile is a far key of every row of the warp, the same operations without the mask's tests.
    float alpha[2], undo[2];
    auto softmax = [&](auto all) {
      constexpr bool All = decltype(all)::value;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        float most = -INFINITY;
#pragma unroll
        for (int j = 0; j < SG; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& x = s[j][2 * half + e];
            x = !All && k0 + j * 8 + 2 * t + e >= far[half]
                    ? -INFINITY
                    : __fsub_rn(__fmul_rn(__fmul_rn(x, row_scale(0, j, e)), unit[half]), sink2[half]);
            most = fmaxf(most, x);
          }
        most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 1));
        most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
        const float mnew = fmaxf(m[half], most);
        alpha[half] = mnew == m[half] ? 1.f : ex2_ftz(__fsub_rn(m[half], mnew));
        m[half] = mnew;
        float sum = 0.f, mass = 0.f;
#pragma unroll
        for (int j = 0; j < SG; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& x = s[j][2 * half + e];
            const float p = !All && x == -INFINITY ? 0.f : ex2_ftz(__fsub_rn(x, mnew));
            sum = __fadd_rn(sum, p);
            x = __fmul_rn(p, row_scale(1, j, e));
            mass = __fadd_rn(mass, fabsf(x));
          }
        l[half] = __fadd_rn(__fmul_rn(l[half], alpha[half]), sum);
        mass = __fadd_rn(mass, __shfl_xor_sync(0xffffffffu, mass, 1));
        mass = __fadd_rn(mass, __shfl_xor_sync(0xffffffffu, mass, 2));
        const float fit = mass > kE4m3ProbFloor ? kE4m3ProbSum / mass : 0.f;
        undo[half] = mass > kE4m3ProbFloor ? mass * (1.f / kE4m3ProbSum) : 0.f;
#pragma unroll
        for (int j = 0; j < SG; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) s[j][2 * half + e] *= fit;
      }
    };
    if (k0 + KEYS <= rel_far_keys(base, wrow0, rel_extent, KT)) softmax(std::true_type{});
    else softmax(std::false_type{});
    // A fragments of P, one a 32 keys (key groups 4 hh ..): rows g (0, 2) and g + 8 (1, 3), keys (2 t, 2 t + 1,
    // 2 t + 8, 2 t + 9) and the same + 16.
    uint32_t pa[KEYS / 32][4];
#pragma unroll
    for (int hh = 0; hh < KEYS / 32; ++hh) {
      const float(*x)[4] = s + 4 * hh;
      pa[hh][0] = pack_e4m3x4(x[0][0], x[0][1], x[1][0], x[1][1]);
      pa[hh][1] = pack_e4m3x4(x[0][2], x[0][3], x[1][2], x[1][3]);
      pa[hh][2] = pack_e4m3x4(x[2][0], x[2][1], x[3][0], x[3][1]);
      pa[hh][3] = pack_e4m3x4(x[2][2], x[2][3], x[3][2], x[3][3]);
    }
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
      for (int c = 0; c < CH; ++c)
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
          for (int i = 0; i < 4; ++i) o[c][half][i] = __fmul_rn(o[c][half][i], alpha[half]);
    }
    // O += P V, 16 dims at a time, as k_flash_gqa_fp8's: words of ldmatrix.trans, two byte_perms a pair of dims.
#pragma unroll
    for (int c = 0; c < CH; ++c) {
      uint32_t ce[2] = {0u, 0u}, co[2] = {0u, 0u};
#pragma unroll
      for (int hh = 0; hh < KEYS / 32; ++hh) {
        const int key = 32 * hh + lane;
        uint32_t rv[4];
        ldmatrix_x4_t(rv, vt + key * HD + 16 * (c ^ (key & 7)));
        const uint32_t even[2] = {__byte_perm(rv[0], rv[1], 0x6420u), __byte_perm(rv[2], rv[3], 0x6420u)};
        const uint32_t odd[2] = {__byte_perm(rv[0], rv[1], 0x7531u), __byte_perm(rv[2], rv[3], 0x7531u)};
        mma_e4m3_sum16(ce, pa[hh], even);
        mma_e4m3_sum16(co, pa[hh], odd);
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float2 ev = __half22float2(*reinterpret_cast<const __half2*>(&ce[half]));
        const float2 od = __half22float2(*reinterpret_cast<const __half2*>(&co[half]));
        o[c][half][0] = __fmaf_rn(ev.x, undo[half], o[c][half][0]);
        o[c][half][1] = __fmaf_rn(od.x, undo[half], o[c][half][1]);
        o[c][half][2] = __fmaf_rn(ev.y, undo[half], o[c][half][2]);
        o[c][half][3] = __fmaf_rn(od.y, undo[half], o[c][half][3]);
      }
    }
  }
  if (wn <= 0) return;
#pragma unroll
  for (int half = 0; half < 2; ++half) {  // rel_flash_state's layout: m, a lane's l, the output by dim
    const int row = wrow0 + g + 8 * half;
    if (row >= rows) continue;
    float* p = state + (size_t(row) * nh + h) * kFlashStateFloats(HD);
    if (t == 0) p[0] = m[half];
    p[1 + t] = l[half];
#pragma unroll
    for (int c = 0; c < CH; ++c)
#pragma unroll
      for (int i = 0; i < 4; ++i) p[8 + 16 * c + 4 * t + i] = o[c][half][i];
  }
#endif
}

}  // namespace

template <int HD, bool FP8>
bool launch_rel_flash(const float* q, const float* r, KvRef kv, const float* rel_bias, const float* sink, int ld_sink,
                      const float* gate, int ld_gate, int nh, int nkv, int d_rel, int rel_extent, int window, int rows,
                      float scale, const DevParams* P, float* out, int ld_out, const Launch& L, int pos_add,
                      const RelWindow& win, bool q8) {
  if (d_rel > 64 || (q8 && (out || win.state || HD % 32 || !FP8))) return false;
  // Option attn_far_tiles: where the caller lends the pass a softmax state (RelWindow::far_state), the far kernel
  // takes the key tiles beyond the bias extent first, and the pass's other kernel goes on from the state it leaves:
  // each 16-row group's tiles in binary16 (far_on 1), or under RelWindow::far_e4m3 each row's own on FP8 tensor
  // cores (far_on 2).
  float* state = win.state;
  int far_on = 0;
  if constexpr (HD == 128) {
    if (win.far_state && !win.state && opts(L).attn_far_tiles && nkv > 0 && nh == 3 * nkv && window <= 0 &&
        kv.ring <= 0 && rel_bias && d_rel > 0 && rel_extent > 0) {
      const dim3 grid(nkv, ceil_div(rows, kRelFarRows));
      static const bool ready_far = set_dynamic_smem(k_rel_flash_prefill_far<FP8>, rel_flash_far_smem(FP8));
      if (FP8 && win.far_e4m3) {
        k_rel_flash_prefill_far_fp8<<<grid, kRelFarThreads, kRelFarFp8Smem, L.st>>>(
            q, kv, sink, ld_sink, nh, nkv, rel_extent, rows, scale, P, pos_add, win.far_state);
        state = win.far_state;
        far_on = 2;
      } else if (ready_far) {
        k_rel_flash_prefill_far<FP8><<<grid, kRelFarThreads, rel_flash_far_smem(FP8), L.st>>>(
            q, kv, sink, ld_sink, nh, nkv, rel_extent, rows, scale, P, pos_add, win.far_state);
        state = win.far_state;
        far_on = 1;
      }
    }
  }
  const int k_lo = win.state ? win.k_lo : 0;
  const int k_hi = win.state ? win.k_hi : INT_MAX;
  const int first_win = win.state ? int(win.first) : 1;
  const int last_win = win.state ? int(win.last) : 1;
  const Out dst = (!win.state || win.last) ? (out ? Out{out, nullptr, nullptr} : split_out(L, rows, nh * HD, q8))
                                           : Out{nullptr, nullptr, nullptr};
  if constexpr (HD == 128) {
    // The pass's block, as option attn_gqa_block names them: 0 a head (the kernels below), 1 a KV head's query group.
    // The option's default (-1) takes the block this GPU's table gives the pass (rel_flash_block: the group without a
    // rule).  The group's 64 rows of each head run where their shared memory holds the bias rows (d_rel <= 32) and the
    // pass has more than 32 rows; elsewhere the group takes 32 rows of each head.
    const KernelOptions& o = opts(L);
    const int block = !(nkv > 0 && nh == 3 * nkv) ? 0
                      : o.attn_gqa_block >= 0     ? o.attn_gqa_block
                      : rel_flash_block(o.tuning, own_table(o), nh, nkv, HD, FP8, d_rel, rel_extent, window, rows);
    if (block == 1) {
      static const bool ready_gqa3_w4 =
          set_dynamic_smem(k_rel_flash_prefill_gqa3<FP8, 4>, rel_flash_gqa3_smem<4>(32));
      if (ready_gqa3_w4 && d_rel <= 32 && rows > 32) {
        const size_t smem = rel_flash_gqa3_smem<4>(d_rel);
        k_rel_flash_prefill_gqa3<FP8, 4><<<dim3(nkv, ceil_div(rows, 64)), 384, smem, L.st>>>(
            q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P,
            pos_add, k_lo, k_hi, first_win, last_win, state, dst, ld_out, far_on);
        return true;
      }
      const size_t smem = rel_flash_gqa3_smem<2>(d_rel);
      static const bool ready_gqa3 = set_dynamic_smem(k_rel_flash_prefill_gqa3<FP8, 2>, rel_flash_gqa3_smem<2>(64));
      (void)ready_gqa3;
      k_rel_flash_prefill_gqa3<FP8, 2><<<dim3(nkv, ceil_div(rows, 32)), 192, smem, L.st>>>(
          q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P, pos_add,
          k_lo, k_hi, first_win, last_win, state, dst, ld_out, far_on);
      return true;
    }
  }
  const bool rb_stage = opts(L).attn_rb_stage && d_rel == 16;
  const bool kv_prefetch = FP8 && opts(L).attn_kv_prefetch;
  if constexpr (HD == 128) {
    if (opts(L).attn_full_tiles || !FLYX_TUNE_CANDIDATES) {
      const bool rb_stage_eff =
          rb_stage && d_rel == 16 && rel_extent > 0 && rel_bias != nullptr &&
          (reinterpret_cast<uintptr_t>(rel_bias) & 15u) == 0;
      if (rows > 64 && (window <= 0 || window > 1024)) {
        static const bool ready_w8 = set_dynamic_smem(
            k_rel_flash_prefill_hd128_fast<FP8, 8>,
            std::max(rel_flash_hd128_fast_smem<8>(64, false), rel_flash_hd128_fast_smem<8>(16, true)));
        const size_t smem8 = rel_flash_hd128_fast_smem<8>(d_rel, rb_stage_eff);
        if (ready_w8) {
          k_rel_flash_prefill_hd128_fast<FP8, 8><<<dim3(nh, ceil_div(rows, 128)), 256, smem8, L.st>>>(
              q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P,
              pos_add, k_lo, k_hi, first_win, last_win, state, dst, ld_out, int(rb_stage_eff), int(kv_prefetch),
              far_on);
          return true;
        }
      }
      static const bool ready_w4 = set_dynamic_smem(
          k_rel_flash_prefill_hd128_fast<FP8, 4>,
          std::max(rel_flash_hd128_fast_smem<4>(64, false), rel_flash_hd128_fast_smem<4>(16, true)));
      const size_t smem4 = rel_flash_hd128_fast_smem<4>(d_rel, rb_stage_eff);
      if (ready_w4) {
        k_rel_flash_prefill_hd128_fast<FP8, 4><<<dim3(nh, ceil_div(rows, 64)), 128, smem4, L.st>>>(
            q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P,
            pos_add, k_lo, k_hi, first_win, last_win, state, dst, ld_out, int(rb_stage_eff), int(kv_prefetch), far_on);
        return true;
      }
    }
  }
  if constexpr (HD != 128 || FLYX_TUNE_CANDIDATES) {  // at 128 dims: with attn_full_tiles=0 alone
    static const bool ready = set_dynamic_smem(k_rel_flash_prefill<HD, FP8>, rel_flash_smem<HD>(64, true));
    (void)ready;
    k_rel_flash_prefill<HD, FP8><<<dim3(nh, ceil_div(rows, 64)), 128, rel_flash_smem<HD>(d_rel, rb_stage), L.st>>>(
        q, r, kv, rel_bias, sink, ld_sink, gate, ld_gate, nh, nkv, d_rel, rel_extent, window, rows, scale, P, pos_add,
        k_lo, k_hi, first_win, last_win, state, dst, ld_out, int(rb_stage), int(kv_prefetch), far_on);
    return true;
  } else {
    throw std::runtime_error("flyx-cuda: relative attention's prompt kernels need " +
                             std::to_string(rel_flash_hd128_fast_smem<4>(64, false)) +
                             " bytes of shared memory a block");
  }
}

#if FLYX_TUNE_CANDIDATES  // a release build's relative attention has heads of 128 dims alone (rel_attention_fits)
template bool launch_rel_flash<32, true>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
template bool launch_rel_flash<32, false>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
template bool launch_rel_flash<64, true>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
template bool launch_rel_flash<64, false>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
#endif
template bool launch_rel_flash<128, true>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
template bool launch_rel_flash<128, false>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
#if FLYX_TUNE_CANDIDATES
template bool launch_rel_flash<256, true>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
template bool launch_rel_flash<256, false>(const float*, const float*, KvRef, const float*, const float*, int, const float*,
    int, int, int, int, int, int, int, float, const DevParams*, float*, int, const Launch&, int, const RelWindow&, bool);
#endif

}  // namespace flyx::cuda
