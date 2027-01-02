// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the kernels of a round's sparse attention (indexed_attention.cu) and a prompt pass's (qsa_attend_pass.cu,
// qsa_attend_union.cu) share:
// a row's keys and their cells, its query, and the attention over them on the tensor cores.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/qsa.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/qsa_keys.cuh"
#include "backends/cuda/kernels/split_rows.cuh"

namespace flyx::cuda {

// A call of qsa_selected_attention, or FLYX_MAX_ROWS rows of it, as its launchers hand it on.
struct QsaAttendCall {
  const SparseIndex& ix;
  const int* selected;  // those rows'
  const QsaHeads& h;
  const QsaHostCells& host;
  const Launch& L;
  const DevParams* p;
  const TreeRows* tree;
  int first, n;
};
// A prompt pass's rows on the tensor cores.  q8.q8 non-null: their output in 8 bits there too, `out` then scratch.
void qsa_attend_pass(const QsaAttendCall& c, const Out& q8);
// The same, 8 rows a block on the union of their keys; false: not such a pass, and nothing ran.
bool qsa_attend_union(const QsaAttendCall& c, const Out& q8);

namespace {

constexpr float kQsaPScale = 16384.f;
constexpr int kQsaQueryTop = 14;

__device__ __forceinline__ __half2 e4m3x2_to_f16x2(uint8_t c0, uint8_t c1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const uint16_t packed = uint16_t(c0) | (uint16_t(c1) << 8);
  return __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3));
#else
  const uint32_t u = uint32_t(c0) | (uint32_t(c1) << 16);
  const uint32_t r = ((u & 0x00800080u) << 8) | ((u & 0x007f007fu) << 7);
  const uint32_t s256 = 0x5c005c00u;
  return __hmul2(*reinterpret_cast<const __half2*>(&r), *reinterpret_cast<const __half2*>(&s256));
#endif
}

__device__ __forceinline__ uint32_t hmul2_bits(uint32_t a, __half2 b) {
  const __half2 p = __hmul2(*reinterpret_cast<const __half2*>(&a), b);
  return *reinterpret_cast<const uint32_t*>(&p);
}

// A row's keys: its selected groups' positions in order, then its trailing partial group's.
struct QsaRow {
  int r, local_r, base, groups, complete, count;
  // The positions [store_lo, store_lo + store_len) are behind group_to_slot: those before `base`, or with a host store
  // (QsaExactWindow) those between the sink and the exact window.
  int store_lo;
  uint32_t store_len;

  // Row `local` of a launch whose first row is `first` (stored: whether a position can be in the store).
  __device__ __forceinline__ QsaRow(const SparseIndex& ix, const QsaExactWindow& ew, int position, const TreeRows* tree,
                                    int first, int local, bool stored)
      : r(first + local), local_r(local), base(position) {
    const int q_pos = base + tree_depth(tree, r), visible = q_pos + 1;
    groups = visible / ix.group;
    complete = min(groups, ix.keep) * ix.group;
    count = complete + visible % ix.group;
    store_lo = ew.host_store ? ew.sink : 0;
    const int store_hi = ew.host_store ? (q_pos - ew.window) : base;
    store_len = stored && store_hi > store_lo ? uint32_t(store_hi - store_lo) : 0u;
  }

  // The cell of key k < count: a cell of kv (>= 0), or of far as -1 - its cell.  ROUND_FB (a host store without every
  // group cached: a wide draft round, a tree deeper than the window, a call without a map): *need_round, whether the
  // position's store value is to be rounded from its exact cell.
  template <bool ROUND_FB = false>
  __device__ __forceinline__ int cell(const SparseIndex& ix, const int* selected, const int* group_to_slot,
                                      const KvRef& kv, int k, const TreeRows* tree, bool* need_round = nullptr) const {
    if constexpr (ROUND_FB) *need_round = false;
    int pos = k;
    if (groups > ix.keep) {
      if (k < complete) {
        const int off = k % ix.group, g = selected[size_t(local_r) * ix.keep + k / ix.group];
        pos = g * ix.group + off;
        if (uint32_t(pos - store_lo) < store_len) {
          const int at = !ROUND_FB || (group_to_slot && (!tree || pos < base)) ? group_to_slot[g] : -1;
          if (at >= 0) return at + off;
          if (at <= -2) return -1 - (-2 - at + off);
          if constexpr (ROUND_FB) *need_round = true;
        }
        return kv.slot_of(tree_slot(tree, r, base, pos));
      }
      pos = groups * ix.group + k - complete;
    }
    if constexpr (ROUND_FB) {
      if (uint32_t(pos - store_lo) < store_len) *need_round = true;
    }
    return kv.slot_of(tree_slot(tree, r, base, pos));
  }
};

// Where a KV head's keys and values lie in the cells QsaRow::cell names, from column `col` of the head on.
struct QsaCells {
  const KvRef &kv, &far;
  int nkv, kvh;

  __device__ __forceinline__ static size_t row(int cell) { return size_t(cell >= 0 ? cell : -1 - cell); }
  __device__ __forceinline__ const uint8_t* bytes(int cell, bool v) const {
    return static_cast<const uint8_t*>(v ? (cell >= 0 ? kv.v : far.v) : (cell >= 0 ? kv.k : far.k));
  }
  template <int HD, kv_storage::KvFormat F>
  __device__ __forceinline__ const uint8_t* values(int cell, bool v, int col) const {
    if constexpr (F == kv_storage::KvFormat::nvfp4) {
      return bytes(cell, v) + row(cell) * size_t(KvRef::nvfp4_row(nkv, HD)) + size_t(kvh) * (HD / 2) + size_t(col / 2);
    } else {
      const size_t at = (row(cell) * nkv + kvh) * HD + col;
      return bytes(cell, v) + (F == kv_storage::KvFormat::fp8 ? at : at * sizeof(kv16));
    }
  }
  // An NVFP4 cell's block scales (e4m3, one a 16 columns).
  template <int HD>
  __device__ __forceinline__ const uint8_t* blocks(int cell, bool v, int col) const {
    return bytes(cell, v) + row(cell) * size_t(KvRef::nvfp4_row(nkv, HD)) + size_t(nkv) * size_t(HD / 2) +
           size_t(kvh) * (HD / 16) + size_t(col / 16);
  }
  __device__ __forceinline__ const float* scale(int cell, bool v) const {
    const float* scales = cell >= 0 ? (v ? kv.vs : kv.ks) : (v ? far.vs : far.ks);
    return scales + row(cell) * nkv + kvh;
  }
};

// ---- The tensor-core kernels' shared steps.  Lane (g, t) of a warp holds heads 2 t and 2 t + 1 of 8, keys g and g + 8
// of 16 (a score fragment), columns g and g + 8 of 16 (an output one) or 2 t, 2 t + 1, 2 t + 8 and 2 t + 9 (a query's).

// STEPS * 16 columns of the lane's query head g, from `query` (ok: there is such a head), and their largest magnitude.
template <int STEPS>
__device__ __forceinline__ float qsa_query(const float* query, bool ok, int t_lane, float (&x)[STEPS][4]) {
  float top = 0.f;
#pragma unroll
  for (int s = 0; s < STEPS; ++s) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      x[s][e] = ok ? query[16 * s + 2 * t_lane + (e & 1) + 8 * (e >> 1)] : 0.f;
      top = fmaxf(top, fabsf(x[s][e]));
    }
  }
  top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1));
  return fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
}
// The power of two that takes a largest magnitude below 2^kQsaQueryTop.
__device__ __forceinline__ int qsa_query_shift(float top) {
  int ex = 0;
  frexpf(top, &ex);
  return kQsaQueryTop - ex;
}
// Four values as a B fragment's two words, in NP binary16 parts (split_parts'), two values to a conversion.
template <int NP>
__device__ __forceinline__ void qsa_fragment(const float (&x)[4], uint32_t (&b)[NP][2]) {
#pragma unroll
  for (int word = 0; word < 2; ++word) {
    float lo = x[2 * word], hi = x[2 * word + 1];
#pragma unroll
    for (int i = 0; i < NP; ++i) {
      const __half2 h = __floats2half2_rn(lo, hi);
      b[i][word] = pack_halves(__low2half(h), __high2half(h));
      lo = __fsub_rn(lo, __low2float(h)), hi = __fsub_rn(hi, __high2float(h));
    }
  }
}
template <int STEPS, int NP>
__device__ __forceinline__ void qsa_query_fragments(const float (&x)[STEPS][4], int shift,
                                                    uint32_t (&b)[STEPS][NP][2]) {
#pragma unroll
  for (int s = 0; s < STEPS; ++s) {
    float y[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) y[e] = ldexpf(x[s][e], shift);
    qsa_fragment<NP>(y, b[s]);
  }
}
// The lane's two heads (the warp's first is head h0 of G): whether they are there, and what scales their scores.
__device__ __forceinline__ void qsa_head_scales(int h0, int G, int t_lane, int shift, float scale, bool (&ok)[2],
                                                float (&by)[2]) {
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    ok[j] = h0 + 2 * t_lane + j < G;
    by[j] = ldexpf(scale, -__shfl_sync(0xffffffffu, shift, 4 * (2 * t_lane + j)));
  }
}
// The lane's two heads' sums of probabilities over the warp's keys.
__device__ __forceinline__ void qsa_sum_keys(float (&l)[2]) {
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) l[j] = __fadd_rn(l[j], __shfl_xor_sync(0xffffffffu, l[j], x));
}
// What undoes the scale of the outputs' sums (exact): p's 2^14, or 2^(14 - E) of a scaled cache (QsaProbabilities).
template <bool SCALED>
__device__ __forceinline__ float qsa_unscale(int ve) {
  return SCALED ? (ve != INT_MIN ? ldexpf(1.f, ve - kQsaQueryTop) : 0.f) : 1.f / kQsaPScale;
}
// Column d of the rows' output, times its gate.
__device__ __forceinline__ void qsa_put(float* out, const float* gate, int ld, int r, size_t d, int row, float v) {
  if (gate) v *= 1.f / (1.f + expf(-gate[size_t(r) * ld + d]));
  out[size_t(r) * row + d] = v;
}

template <int W>
__device__ __forceinline__ void qsa_reduce_scores(const float4 (&t)[W], float (&sp)[4]) {
  static_assert(W == 2 || W == 4);
  if constexpr (W == 4) {
    sp[0] = __fadd_rn(__fadd_rn(t[0].x, t[1].x), __fadd_rn(t[2].x, t[3].x));
    sp[1] = __fadd_rn(__fadd_rn(t[0].y, t[1].y), __fadd_rn(t[2].y, t[3].y));
    sp[2] = __fadd_rn(__fadd_rn(t[0].z, t[1].z), __fadd_rn(t[2].z, t[3].z));
    sp[3] = __fadd_rn(__fadd_rn(t[0].w, t[1].w), __fadd_rn(t[2].w, t[3].w));
  } else {
    sp[0] = __fadd_rn(t[0].x, t[1].x);
    sp[1] = __fadd_rn(t[0].y, t[1].y);
    sp[2] = __fadd_rn(t[0].z, t[1].z);
    sp[3] = __fadd_rn(t[0].w, t[1].w);
  }
}

// Each lane carries four probabilities and the two columns' corrections across the wait for V.
template <bool SCALED>
struct QsaProbabilities {
  static constexpr int KT = 16;
  float corr[2], pv[4];

  __device__ __forceinline__ void update(const float (&sp)[4], int g_lane, int key0, int k_end,
                                         const bool (&cok)[2], const float (&cs)[2], const float (&ksc)[2],
                                         float (&m)[2], float (&l)[2]) {
    float v[4], tm[2];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int j = e & 1, k_local = g_lane + 8 * (e >> 1);
      float s = sp[e];
      if constexpr (SCALED) s = __fmul_rn(s, ksc[e >> 1]);
      v[e] = (cok[j] && key0 + k_local < k_end) ? __fmul_rn(s, cs[j]) : -INFINITY;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      tm[j] = fmaxf(v[j], v[j + 2]);
#pragma unroll
      for (int x = 4; x < 32; x <<= 1) tm[j] = fmaxf(tm[j], __shfl_xor_sync(0xffffffffu, tm[j], x));
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float mn = fmaxf(m[j], tm[j]);
      corr[j] = mn == m[j] ? 1.f : expf(m[j] - mn);
      m[j] = mn;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) pv[e] = v[e] == -INFINITY ? 0.f : expf(v[e] - m[e & 1]);
#pragma unroll
    for (int j = 0; j < 2; ++j) l[j] = __fadd_rn(__fmaf_rn(l[j], corr[j], pv[j]), pv[j + 2]);
  }

  // Track the scaled (FP8/NVFP4) value exponent and rescale the previous output before adding the new tile.
  template <int KSW>
  __device__ __forceinline__ void rescale(int g_lane, const float* scales, int& ve, float (&o)[KSW][4]) {
    float pscale = kQsaPScale, ocorr = 1.f;
    if constexpr (SCALED) {
      // The async copies zero-fill missing V scales, including the tail of each split.
      const float big = warp_max_nonnegative(fmaxf(scales[g_lane], scales[g_lane + 8]));
      int eb = INT_MIN;
      if (big > 0.f) frexpf(big, &eb);
      if (eb > ve) {
        if (ve != INT_MIN) ocorr = ldexpf(1.f, ve - eb);
        ve = eb;
      }
      if (ve != INT_MIN) pscale = ldexpf(1.f, kQsaQueryTop - ve);
    }
#pragma unroll
    for (int mt = 0; mt < KSW; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        o[mt][e] = __fmul_rn(o[mt][e], SCALED ? __fmul_rn(corr[e & 1], ocorr) : corr[e & 1]);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float pe = pv[e];
      if constexpr (SCALED) pe = __fmul_rn(pe, scales[g_lane + 8 * (e >> 1)]);
      pv[e] = __fmul_rn(pe, pscale);
    }
  }

  // P^T as B fragments, in NP binary16 parts.
  template <int NP>
  __device__ __forceinline__ void pack(uint32_t (&bp)[NP][2]) const {
    qsa_fragment<NP>(pv, bp);
#pragma unroll
    for (int i = 0; i < NP; ++i) bp[i][0] = movmatrix_trans(bp[i][0]), bp[i][1] = movmatrix_trans(bp[i][1]);
  }
};

// Each of 16 keys' four block scales, K's and V's: a QsaTile's in NVFP4.
template <bool NV>
struct QsaTileBlocks {
  uint32_t blocks[2][16];
};
template <>
struct QsaTileBlocks<false> {};

// A warp's 64 columns of the K and V of 16 keys in shared memory, as the cache holds them, and the tensor cores'
// fragments made from them in registers (exact in binary16).  Chunk c of 16 bytes of key j lies at c ^ (j's low bits),
// which keeps a fragment's lanes on different banks.
template <kv_storage::KvFormat F>
struct QsaTile : QsaTileBlocks<F == kv_storage::KvFormat::nvfp4> {
  static constexpr bool FP8 = F == kv_storage::KvFormat::fp8, NV = F == kv_storage::KvFormat::nvfp4;
  static constexpr int KEYS = 16, COLUMNS = 64, STEPS = COLUMNS / 16;
  static constexpr int WIDE = NV ? 32 : FP8 ? 16 : 8;  // columns a chunk
  static constexpr int CHUNKS = COLUMNS / WIDE;

  __align__(16) uint8_t bytes[2][KEYS][CHUNKS][16];  // K, V

  __device__ __forceinline__ uint8_t* at(int v, int key, int chunk) {
    return bytes[v][key][chunk ^ ((key & 7) / (8 / CHUNKS))];
  }
  // Copies the head's columns from `col` of the keys whose cells are `cells`; keys from `held` on become zeros.
  template <int HD>
  __device__ __forceinline__ void copy(const QsaCells& from, const int* cells, int held, int col, bool v, int lane) {
#pragma unroll
    for (int i = lane; i < KEYS * CHUNKS; i += 32) {
      const int key = i / CHUNKS, chunk = i % CHUNKS;
      cp_async16(at(v, key, chunk), from.values<HD, F>(cells[key], v, col + chunk * WIDE), key < held);
    }
    if constexpr (NV) {
      if (lane < KEYS) cp_async4(&this->blocks[v][lane], from.blocks<HD>(cells[lane], v, col), lane < held);
    }
    cp_async_commit();
  }

  // run(step, a): the A fragments of K, 16 columns a step: rows are keys g and g + 8.
  template <class Run>
  __device__ __forceinline__ void keys(int lane, Run run) {
    const int g_lane = lane >> 2, t_lane = lane & 3, row = lane & 15, half = lane >> 4;
    uint32_t a[4];
    if constexpr (FP8) {
      // ldmatrix leaves columns 4 t .. 4 t + 3 in a lane; the group's four lanes swap them for the fragment's 2 t,
      // 2 t + 1, 2 t + 8 and 2 t + 9.
      const int lo = (lane & ~3) | (t_lane >> 1), hi = lo | 2;
      const uint32_t pick = (t_lane & 1) ? 0x7632u : 0x5410u;
      auto columns = [&](uint32_t x, uint32_t (&h)[2]) {
        const uint32_t x0 = __shfl_sync(0xffffffffu, x, lo), x1 = __shfl_sync(0xffffffffu, x, hi);
        e4m3x4_to_f16bits(__byte_perm(x0, x1, pick), h);
      };
#pragma unroll
      for (int pair = 0; pair < STEPS / 2; ++pair) {
        uint32_t x[4];
        ldmatrix_x4(x, at(0, row, 2 * pair + half));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          uint32_t h0[2], h1[2];
          columns(x[2 * i], h0);
          columns(x[2 * i + 1], h1);
          a[0] = h0[0], a[1] = h1[0], a[2] = h0[1], a[3] = h1[1];
          run(2 * pair + i, a);
        }
      }
    } else if constexpr (NV) {
      // One ldmatrix holds the 64 columns' codes.
      uint32_t x[4];
      ldmatrix_x4(x, at(0, row, half));
      const uint32_t s0 = this->blocks[0][g_lane], s8 = this->blocks[0][g_lane + 8];
      const uint32_t pick = 0x0040u + 0x0011u * uint32_t(t_lane);
#pragma unroll
      for (int step = 0; step < STEPS; ++step) {
        const int lo = (lane & ~3) | ((step & 1) << 1), hi = lo | 1;
        auto columns = [&](uint32_t w) {
          const uint32_t x0 = __shfl_sync(0xffffffffu, w, lo), x1 = __shfl_sync(0xffffffffu, w, hi);
          return __byte_perm(x0, x1, pick);
        };
        const uint32_t c0 = columns((step & 2) ? x[2] : x[0]), c8 = columns((step & 2) ? x[3] : x[1]);
        uint32_t h[4];
        e2m1x8_to_f16x8(__byte_perm(c0, c8, 0x5410u), h);
        const __half2 b0 = e4m3_to_f16x2(uint8_t((s0 >> (8 * step)) & 0xFFu));
        const __half2 b8 = e4m3_to_f16x2(uint8_t((s8 >> (8 * step)) & 0xFFu));
        a[0] = hmul2_bits(h[0], b0), a[1] = hmul2_bits(h[2], b8);
        a[2] = hmul2_bits(h[1], b0), a[3] = hmul2_bits(h[3], b8);
        run(step, a);
      }
    } else {
#pragma unroll
      for (int step = 0; step < STEPS; ++step) {
        ldmatrix_x4(a, at(0, row, 2 * step + half));
        run(step, a);
      }
    }
  }

  // run(step, a): the A fragments of V^T, whose rows are two of the 64 columns: value_column(step, g, row).
  template <class Run>
  __device__ __forceinline__ void values(int lane, Run run) {
    const int g_lane = lane >> 2, t_lane = lane & 3, row = (lane & 7) + ((lane >> 4) << 3), half = (lane >> 3) & 1;
    uint32_t x[4], a[4];
    if constexpr (FP8) {
#pragma unroll
      for (int pair = 0; pair < STEPS / 2; ++pair) {
        ldmatrix_x4_t(x, at(1, row, 2 * pair + half));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          e4m3x4_to_f16bits(__byte_perm(x[i], 0u, 0x3120u), a);
          e4m3x4_to_f16bits(__byte_perm(x[2 + i], 0u, 0x3120u), a + 2);
          run(2 * pair + i, a);
        }
      }
    } else if constexpr (NV) {
      ldmatrix_x4_t(x, at(1, row, half));
#pragma unroll
      for (int hb = 0; hb < 2; ++hb) {
        const int shift = 8 * (2 * hb + (g_lane >> 2));
        auto scales = [&](int key) {
          return e4m3x2_to_f16x2(uint8_t((this->blocks[1][key] >> shift) & 0xFFu),
                                 uint8_t((this->blocks[1][key + 1] >> shift) & 0xFFu));
        };
        const __half2 b0 = scales(2 * t_lane), b8 = scales(2 * t_lane + 8);
        uint32_t h0[4], h8[4];
        e2m1x8_to_f16x8(x[hb], h0);
        e2m1x8_to_f16x8(x[2 + hb], h8);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          a[0] = hmul2_bits(__byte_perm(h0[i], h0[2 + i], 0x5410u), b0);
          a[1] = hmul2_bits(__byte_perm(h0[i], h0[2 + i], 0x7632u), b0);
          a[2] = hmul2_bits(__byte_perm(h8[i], h8[2 + i], 0x5410u), b8);
          a[3] = hmul2_bits(__byte_perm(h8[i], h8[2 + i], 0x7632u), b8);
          run(2 * hb + i, a);
        }
      }
    } else {
#pragma unroll
      for (int step = 0; step < STEPS; ++step) {
        ldmatrix_x4_t(a, at(1, row, 2 * step + half));
        run(step, a);
      }
    }
  }
  __device__ __forceinline__ static int value_column(int step, int g_lane, int row) {
    return NV    ? 32 * (step >> 1) + 4 * g_lane + 2 * (step & 1) + row
           : FP8 ? 16 * step + 2 * g_lane + row
                 : 16 * step + g_lane + 8 * row;
  }
};

// The cells of the keys of RING tiles of 16, and a scaled cache's K and V scales: tile i's at i % RING.
template <bool SCALED, int RING>
struct QsaRing {
  int cell[RING][16];
  float scale[2][RING][16];
};
template <int RING>
struct QsaRing<false, RING> {
  int cell[RING][16];
};

// Attention over a row's selected keys on the tensor cores, G <= 8 query heads a KV head, HD 128 or 256: W = HD / 64
// warps take every 16-key tile together, warp w owning columns [64 w, 64 w + 64) of Q, K, V and O (a QsaTile each).
// A tile's scores add the warps' partial dot products in shared memory in a fixed order, (w0 + w1) + (w2 + w3); every
// warp then runs the same online softmax on the same scores and multiplies its own columns of V.  One warp, in turn,
// resolves the cells and scales of the tile two ahead.
// NP: q and p go in as NP binary16 parts (split_parts; three are 33 bits, more than float32's 24).  K and V are exact
// in binary16, so every product is exact and the sums are float32's.  q is scaled by a power of two that takes its
// head's largest |value| below 2^14 and p by 2^14 (QsaProbabilities), so the low parts stay normal.
// SPLIT (a round's rows): grid (n, nkv, splits), split s taking the row's tiles [s * per, s * per + per), per =
// ceil(tiles / splits); more than one split writes k_qsa_attend_combine's partials, an empty one -inf and 0.
// Neither the tiles nor the order of the sums depends on the rows beside a row (Contract K), and a tree's row has the
// bits of decoding its path.
template <int HD, kv_storage::KvFormat F, int NP, bool SPLIT>
__device__ __forceinline__ void qsa_attend_columns(const SparseIndex& ix, const int* selected, const float* q,
                                                   const KvRef& kv, const int* group_to_slot, const KvRef& far, int nh,
                                                   int nkv, const float* gate, int ld, float* out, float* part,
                                                   int first, const DevParams* p, const TreeRows* tree,
                                                   const QsaExactWindow& ew) {
  static_assert(HD == 128 || HD == 256, "column-split attention: HD 128 or 256");
  static_assert(NP >= 1 && NP <= 3, "q and p in 1 to 3 binary16 parts");
  constexpr bool SCALED = F != kv_storage::KvFormat::binary16;
  using Tile = QsaTile<F>;
  constexpr int KT = Tile::KEYS, CW = Tile::COLUMNS, STEPS = Tile::STEPS, W = HD / CW, RING = SCALED ? 4 : 3;
  struct Smem {
    Tile tile[W];
    union {
      float4 sp[W][32];  // the warps' partial scores
      float top[W][8];   // the warps' largest |q| of a head, before them
    };
    QsaRing<SCALED, RING> ring;
  };
  __shared__ __align__(16) Smem sm;
  // An SM runs five of a prompt pass's largest blocks (binary16, HD 256) at once while one takes no more than this;
  // 128 bytes more and it runs four, a third slower (an RTX 5070 Ti).
  static_assert(sizeof(Smem) <= 18688, "a block's shared memory");

  const int G = nh / nkv, kvh = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g_lane = lane >> 2, t_lane = lane & 3;
  const int col0 = warp * CW;
  const int split = SPLIT ? int(blockIdx.z) : 0, splits = SPLIT ? int(gridDim.z) : 1;
  if constexpr (SPLIT) pdl_wait();
  const QsaRow row(ix, ew, p->position, tree, first, blockIdx.x, group_to_slot != nullptr);
  const int n_tiles = (row.count + KT - 1) / KT, per = (n_tiles + splits - 1) / splits;
  const int t_lo = SPLIT ? min(n_tiles, split * per) : 0;
  const int nt = SPLIT ? min(n_tiles - t_lo, per) : n_tiles;  // this split's tiles
  const int k_lo = t_lo * KT;                                 // its first key, and one past its last
  const int k_end = SPLIT ? min(row.count, k_lo + nt * KT) : row.count;
  auto partial = [&](int h) { return part + ((size_t(row.local_r) * nh + h) * splits + split) * (HD + 2); };
  if (SPLIT && nt <= 0) {
    if (splits > 1) {
      for (int i = threadIdx.x; i < G * (HD + 2); i += blockDim.x)
        partial(kvh * G + i / (HD + 2))[i % (HD + 2)] = i % (HD + 2) == 0 ? -INFINITY : 0.f;
    }
    return;
  }

  Tile& mine = sm.tile[warp];
  const QsaCells cells{kv, far, nkv, kvh};
  // Key k's cell and its scales (past the split: 0, and its copies are zeros).
  struct Key {
    int cell = 0;
    float scale[2] = {0.f, 0.f};
  };
  auto resolve = [&](int k) {
    Key key;
    if (k < k_end) {
      key.cell = row.cell(ix, selected, group_to_slot, kv, k, tree);
      if constexpr (SCALED)
        key.scale[0] = __ldg(cells.scale(key.cell, false)), key.scale[1] = __ldg(cells.scale(key.cell, true));
    }
    return key;
  };
  auto publish = [&](int i, int j, const Key& key) {
    sm.ring.cell[i % RING][j] = key.cell;
    if constexpr (SCALED) sm.ring.scale[0][i % RING][j] = key.scale[0], sm.ring.scale[1][i % RING][j] = key.scale[1];
  };
  auto copy = [&](int i, bool v) {
    mine.template copy<HD>(cells, sm.ring.cell[i % RING], k_end - (k_lo + i * KT), col0, v, lane);
  };

  uint32_t bq[STEPS][NP][2];
  float cs[2];
  bool cok[2];
  {
    float x[STEPS][4];
    const bool ok = g_lane < G;
    float top = qsa_query(q + (size_t(row.r) * nh + kvh * G + (ok ? g_lane : 0)) * HD + col0, ok, t_lane, x);
    if (t_lane == 0) sm.top[warp][g_lane] = top;
    if (warp == 0) publish(lane / KT, lane % KT, resolve(k_lo + lane));  // the first two tiles
    __syncthreads();
#pragma unroll
    for (int w = 0; w < W; ++w) top = fmaxf(top, sm.top[w][g_lane]);
    __syncthreads();  // every warp has read them: the first tile's scores may be written
    const int shift = qsa_query_shift(top);
    qsa_query_fragments(x, shift, bq);
    qsa_head_scales(0, G, t_lane, shift, rsqrtf(float(HD)), cok, cs);
  }

  float o[STEPS][4];
#pragma unroll
  for (int s = 0; s < STEPS; ++s) o[s][0] = o[s][1] = o[s][2] = o[s][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  int ve = INT_MIN;

  copy(0, false);
  for (int i = 0; i < nt; ++i) {
    // The ring slot of tile i + 2 was last read before the previous tile's barrier.
    const bool resolver = warp == i % W && lane < KT && i + 2 < nt;
    Key ahead;
    if (resolver) ahead = resolve(k_lo + (i + 2) * KT + lane);

    copy(i, true);  // V of this tile, while its K arrives
    cp_async_wait<1>();
    __syncwarp();

    // This warp's 64 columns of S^T = K Q^T, a chain a part, the parts added from the smallest.
    float sp[4];
    {
      float chain[NP][4];
#pragma unroll
      for (int x = 0; x < NP; ++x) chain[x][0] = chain[x][1] = chain[x][2] = chain[x][3] = 0.f;
      mine.keys(lane, [&](int step, const uint32_t(&a)[4]) {
#pragma unroll
        for (int x = 0; x < NP; ++x) mma_f16(chain[x], a, bq[step][x]);
      });
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        sp[e] = chain[NP - 1][e];
#pragma unroll
        for (int x = NP - 2; x >= 0; --x) sp[e] = __fadd_rn(chain[x][e], sp[e]);
      }
    }
    __syncwarp();  // the warp has read K: the next tile's may land
    if (i + 1 < nt) copy(i + 1, false);

    sm.sp[warp][lane] = make_float4(sp[0], sp[1], sp[2], sp[3]);
    if (resolver) publish(i + 2, lane, ahead);
    __syncthreads();
    {
      float4 t[W];
#pragma unroll
      for (int w = 0; w < W; ++w) t[w] = sm.sp[w][lane];
      __syncthreads();  // every warp has read them: the next tile's may be written
      qsa_reduce_scores(t, sp);
    }

    float ksc[2] = {1.f, 1.f};
    const float* v_scales = nullptr;
    if constexpr (SCALED) {
      ksc[0] = sm.ring.scale[0][i % RING][g_lane], ksc[1] = sm.ring.scale[0][i % RING][g_lane + 8];
      v_scales = sm.ring.scale[1][i % RING];
    }
    QsaProbabilities<SCALED> probs;
    probs.update(sp, g_lane, k_lo + i * KT, k_end, cok, cs, ksc, m, l);
    // A scaled cache's scales reduce while V is copied; binary16 keeps its fragments' lifetimes short.
    auto wait_v = [&]() {
      if (i + 1 < nt) cp_async_wait<1>();
      else cp_async_wait<0>();
      __syncwarp();
    };
    if constexpr (!SCALED) wait_v();
    probs.rescale(g_lane, v_scales, ve, o);
    uint32_t bp[NP][2];
    probs.pack(bp);
    if constexpr (SCALED) wait_v();
    mine.values(lane, [&](int step, const uint32_t(&a)[4]) {
#pragma unroll
      for (int x = 0; x < NP; ++x) mma_f16(o[step], a, bp[x]);
    });
    __syncwarp();  // the warp has read V: the next tile's may land
  }

  qsa_sum_keys(l);
  const float unscale = qsa_unscale<SCALED>(ve);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    if (!cok[j]) continue;
    const int h = kvh * G + 2 * t_lane + j;
    const bool live = l[j] > 0.f;
    if (splits > 1) {
      float* to = partial(h);
      if (warp == 0 && g_lane == 0) to[0] = live ? m[j] : -INFINITY, to[1] = live ? l[j] : 0.f;
#pragma unroll
      for (int s = 0; s < STEPS; ++s)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          to[2 + col0 + Tile::value_column(s, g_lane, e)] = live ? __fmul_rn(o[s][2 * e + j], unscale) : 0.f;
    } else {
      const float inv = live ? unscale / l[j] : 0.f;
#pragma unroll
      for (int s = 0; s < STEPS; ++s)
#pragma unroll
        for (int e = 0; e < 2; ++e)
          qsa_put(out, gate, ld, row.r, size_t(h) * HD + col0 + Tile::value_column(s, g_lane, e), nh * HD,
                  o[s][2 * e + j] * inv);
    }
  }
}

// run(HD): an attention head's dims, those of its instance.
template <class Run>
void with_qsa_head_dim(int hd, Run run) {
  if constexpr (kEveryIndex) {
    if (hd == 32) return run(std::integral_constant<int, 32>{});
    if (hd == 64) return run(std::integral_constant<int, 64>{});
    if (hd == 128) return run(std::integral_constant<int, 128>{});
  }
  run(std::integral_constant<int, 256>{});
}

// run(F): the format of the K/V's cells, in an instance of its own.
template <class Run>
void with_kv_format(kv_storage::KvFormat format, Run run) {
  using kv_storage::KvFormat;
  if (format == KvFormat::nvfp4) run(std::integral_constant<KvFormat, KvFormat::nvfp4>{});
  else if (format == KvFormat::fp8) run(std::integral_constant<KvFormat, KvFormat::fp8>{});
  else run(std::integral_constant<KvFormat, KvFormat::binary16>{});
}

}  // namespace
}  // namespace flyx::cuda
