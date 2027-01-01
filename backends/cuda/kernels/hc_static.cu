// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The static READ and WRITE of hyper-connection streams (NemoChonk's wide residual).
// Every read and write runs one helper for a value's term and one for a row's norm, so hc_write_read gives each value
// and row the instructions of hc_write and hc_read.

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/hc_base.cuh"
#include "backends/cuda/kernels/launchers/hyper_connection.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/norm.cuh"

namespace flyx::cuda {
namespace {

// A read's next term: m + w x, the product rounded once into the sum.  A value's streams are summed in order from -0.
__device__ __forceinline__ float hc_read_term(float w, float x, float m) { return __fmaf_rn(w, x, m); }
// A write's stream value: w x + r X, the product r X rounded first.
__device__ __forceinline__ float hc_write_value(float w, float x, float r, float X) {
  return __fmaf_rn(w, x, __fmul_rn(r, X));
}

// A read on the device: its weights and norm (HcRead's), and where its rows go (out, and stage: split_out's Out).
struct HcReadArgs {
  const float* w = nullptr;
  const float* norm_w = nullptr;
  float offset = 0.f, eps = 0.f;
  float* out = nullptr;
  int ld_out = 0;
  bool stage = false;
  Out o{nullptr, nullptr, nullptr, nullptr};
  int8_t* codes = nullptr;     // [rows][n] with row_scale [rows]: the rows in per-row INT8 (HcRead::i8_row)
  float* row_scale = nullptr;
};

// hc_write: a thread four consecutive values of a row (blockIdx.y), those of kHcWriteAhead streams asked for together;
// the weights, which no kernel of a round writes, while the kernel before still runs.
constexpr int kHcWriteAhead = 4;
__global__ void __launch_bounds__(256) k_hc_write(float* wide, const float* x, int ldx, const float* __restrict__ w,
                                                  const float* __restrict__ r, int streams, int n) {
  const int i = 4 * (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)), row = int(blockIdx.y);
  float wv[kHcWriteAhead], rv[kHcWriteAhead];
  auto stream_weights = [&](int s0) {
#pragma unroll
    for (int k = 0; k < kHcWriteAhead; ++k) {
      const int s = min(s0 + k, streams - 1);
      wv[k] = w[s], rv[k] = r[s];
    }
  };
  stream_weights(0);
  pdl_wait();
  pdl_trigger();
  if (i >= n) return;
  const float4 xi = *reinterpret_cast<const float4*>(x + size_t(row) * ldx + i);
  float* X = wide + size_t(row) * streams * n + i;
  for (int s0 = 0; s0 < streams; s0 += kHcWriteAhead) {
    if (s0) stream_weights(s0);
    float4 v[kHcWriteAhead];
#pragma unroll
    for (int k = 0; k < kHcWriteAhead; ++k)
      if (s0 + k < streams) v[k] = *reinterpret_cast<const float4*>(X + size_t(s0 + k) * n);
#pragma unroll
    for (int k = 0; k < kHcWriteAhead; ++k)
      if (s0 + k < streams)
        *reinterpret_cast<float4*>(X + size_t(s0 + k) * n) =
            make_float4(hc_write_value(wv[k], xi.x, rv[k], v[k].x), hc_write_value(wv[k], xi.y, rv[k], v[k].y),
                        hc_write_value(wv[k], xi.z, rv[k], v[k].z), hc_write_value(wv[k], xi.w, rv[k], v[k].w));
  }
}

// Where a read's rows go beside `out`: nowhere, in 8 bits, in put's other forms, or in 8 bits with one scale a row.
enum class HcStage { None, Q8, Parts, Row };

// The streams a read reads, and for a write before it the written rows ([rows][ldx]), weights and retentions.
struct HcStreams {
  float* wide = nullptr;
  int streams = 0, n = 0;
  const float* x = nullptr;
  int ldx = 0;
  const float *w = nullptr, *r = nullptr;
};

struct Hc4 {
  float v[4];
};
__device__ __forceinline__ Hc4 hc_load4(const float* p) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  return {{a.x, a.y, a.z, a.w}};
}
__device__ __forceinline__ void hc_store4(float* p, const Hc4& a) {
  *reinterpret_cast<float4*>(p) = make_float4(a.v[0], a.v[1], a.v[2], a.v[3]);
}

// hc_read (WRITE false) and hc_write_read (WRITE) of a row by a block of 128 Q threads (Q 2 or 4) of four consecutive
// values: a value written into the streams as k_hc_write writes it, then each read's sum over the streams in order from
// -0, and the norms' sums of squares by block512_sum's tree over the lanes i % 512, in rows.cu's rms_inv order (so a
// read of one stream of weight 1 is rmsnorm bit for bit).  Eight threads hold 32 values side by side, a part of one of
// the tree's 16 virtual warps (a strand); its part p the values of units U p .. U p + U - 1 (unit u: the row's values
// 512 u ..), n <= 512 U Q.  A thread asks for the values of AHEAD streams at once and then sums them stream by stream;
// what no kernel of a round writes (the read weights, the norms') it asks for while the kernel before still runs.
template <bool WRITE, bool SIDE, HcStage STAGE, int Q, int U, int AHEAD>
__global__ void __launch_bounds__(128 * Q) k_hc_read(HcStreams d, HcReadArgs a, HcReadArgs b) {
  static_assert(Q == 2 || Q == 4);
  const int r = int(blockIdx.x), lane = int(threadIdx.x) & 31, part = (lane >> 3) & (Q - 1);
  const int strand = int(threadIdx.x) / (8 * Q), n = d.n, streams = d.streams;
  const int at = 32 * strand + 4 * (lane & 7) + 512 * U * part;
  auto has = [&](int u) { return at + 512 * u < n; };
  // Invalid lanes must not read another lane's cells: a WRITE can update those in place.
  auto load = [&](const float* p, int u) { return has(u) ? hc_load4(p + at + 512 * u) : Hc4{}; };

  Hc4 ga[U], gb[U];  // the norms' weights
  auto norm_weights = [&](const HcReadArgs& a, Hc4(&g)[U]) {
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (a.norm_w) g[u] = load(a.norm_w, u);
  };
  norm_weights(a, ga);
  if constexpr (SIDE) norm_weights(b, gb);
  float wa[AHEAD], wb[AHEAD], ww[AHEAD], wr[AHEAD];
  auto stream_weights = [&](int s0) {
#pragma unroll
    for (int k = 0; k < AHEAD; ++k) {
      const int s = min(s0 + k, streams - 1);
      wa[k] = a.w[s];
      if constexpr (SIDE) wb[k] = b.w[s];
      if constexpr (WRITE) ww[k] = d.w[s], wr[k] = d.r[s];
    }
  };
  stream_weights(0);
  pdl_wait();
  pdl_trigger();

  float* row = d.wide + size_t(r) * streams * n;
  Hc4 xv[U], ma[U], mb[U];
#pragma unroll
  for (int u = 0; u < U; ++u) {
    ma[u] = mb[u] = {{-0.f, -0.f, -0.f, -0.f}};
    if constexpr (WRITE) xv[u] = load(d.x + size_t(r) * d.ldx, u);
  }
  for (int s0 = 0; s0 < streams; s0 += AHEAD) {
    if (s0) stream_weights(s0);
    Hc4 X[AHEAD][U];
#pragma unroll
    for (int k = 0; k < AHEAD; ++k)
#pragma unroll
      for (int u = 0; u < U; ++u) X[k][u] = load(row + size_t(min(s0 + k, streams - 1)) * n, u);
#pragma unroll
    for (int k = 0; k < AHEAD; ++k) {
      if (s0 + k >= streams) break;
#pragma unroll
      for (int u = 0; u < U; ++u) {
        Hc4 v = X[k][u];
        if constexpr (WRITE) {
#pragma unroll
          for (int e = 0; e < 4; ++e) v.v[e] = hc_write_value(ww[k], xv[u].v[e], wr[k], v.v[e]);
          if (has(u)) hc_store4(row + size_t(s0 + k) * n + at + 512 * u, v);
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          ma[u].v[e] = hc_read_term(wa[k], v.v[e], ma[u].v[e]);
          if constexpr (SIDE) mb[u].v[e] = hc_read_term(wb[k], v.v[e], mb[u].v[e]);
        }
      }
    }
  }

  float inv_a = 1.f, inv_b = 1.f;
  if (a.norm_w || (SIDE && b.norm_w)) {
    constexpr int R = SIDE ? 2 : 1;
    __shared__ float sh[R][16];
    float ss[R][4] = {};
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
      for (int e = 0; e < 4; ++e) {  // a value past n adds nothing
        if (!has(u)) ma[u].v[e] = 0.f;
        if constexpr (SIDE)
          if (!has(u)) mb[u].v[e] = 0.f;
      }
    // a virtual lane's sum over its units in order: each part goes on from the one before it (after step q part q's
    // sums are right, the others' of no use)
#pragma unroll
    for (int q = 0; q < Q; ++q)
#pragma unroll
      for (int k = 0; k < R; ++k)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          if (q) ss[k][e] = __shfl_sync(0xffffffffu, ss[k][e], lane - 8);
#pragma unroll
          for (int u = 0; u < U; ++u) {
            const float m = k ? mb[u].v[e] : ma[u].v[e];
            ss[k][e] = __fmaf_rn(m, m, ss[k][e]);
          }
        }
#pragma unroll
    for (int k = 0; k < R; ++k) {  // block512_sum's tree: lane xors 4, 2, 1, then a thread's own four lanes
#pragma unroll
      for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
        for (int e = 0; e < 4; ++e) ss[k][e] = __fadd_rn(ss[k][e], __shfl_xor_sync(0xffffffffu, ss[k][e], off));
      if (part == Q - 1 && (lane & 7) == 0)
        sh[k][strand] = __fadd_rn(__fadd_rn(ss[k][0], ss[k][2]), __fadd_rn(ss[k][1], ss[k][3]));
    }
    __syncthreads();
    auto inverse = [&](const float(&sums)[16], float eps) {
      return rsqrtf(warp_sum(lane < 16 ? sums[lane] : 0.f) / n + eps);
    };
    if (a.norm_w) inv_a = inverse(sh[0], a.eps);
    if constexpr (SIDE)
      if (b.norm_w) inv_b = inverse(sh[1], b.eps);
  }

  auto normed = [](Hc4 m, float inv, const HcReadArgs& a, const Hc4& g) {
    if (!a.norm_w) return m;
#pragma unroll
    for (int e = 0; e < 4; ++e) m.v[e] = rms_value<true>(m.v[e], inv, a.offset, g.v[e]);
    return m;
  };
  Hc4 ya[U];
#pragma unroll
  for (int u = 0; u < U; ++u) ya[u] = normed(ma[u], inv_a, a, ga[u]);
  if constexpr (STAGE == HcStage::Row) {  // k_i8_row_quant_f32's steps: the row's largest magnitude, then the codes
    __shared__ float most[4 * Q];
    float m = 0.f;
#pragma unroll
    for (int u = 0; u < U; ++u)
      if (has(u))
#pragma unroll
        for (int e = 0; e < 4; ++e) m = fmaxf(m, fabsf(ya[u].v[e]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) most[int(threadIdx.x) >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 4 * Q; ++w) m = fmaxf(m, most[w]);
    const float dg = q8_scale_of(m);
    if (threadIdx.x == 0) a.row_scale[r] = dg;
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (!has(u)) continue;
      int p[4];
      q8_of_group(ya[u].v, dg, p);
      uint32_t word = 0;
#pragma unroll
      for (int e = 0; e < 4; ++e) word |= uint32_t(uint8_t(int8_t(p[e]))) << (8 * e);
      *reinterpret_cast<uint32_t*>(a.codes + size_t(r) * n + at + 512 * u) = word;
    }
  }
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const int i = at + 512 * u;
    const Hc4& y = ya[u];
    if (a.out && has(u)) hc_store4(a.out + size_t(r) * a.ld_out + i, y);
    if constexpr (STAGE == HcStage::Q8) {
      put_q8_quad_norm<false, false>(a.o, r, i >> 5, y.v[0], y.v[1], y.v[2], y.v[3], has(u));
    } else if constexpr (STAGE == HcStage::Parts) {
      if (has(u)) {
        const size_t p = size_t(r) * n + i;
#pragma unroll
        for (int e = 0; e < 4; ++e) put(a.o, p + e, p + e, y.v[e]);
      }
    }
    if constexpr (SIDE)
      if (has(u)) hc_store4(b.out + size_t(r) * b.ld_out + i, normed(mb[u], inv_b, b, gb[u]));
  }
}

constexpr int kHcReadMost = 8192;  // the values of a row four units a thread of 512 hold

// Whether k_hc_read takes the rows: n % 4 == 0 and at most kHcReadMost, fours aligned to 16 bytes in every row (x, the
// streams, both outputs, the norm weights; 8-bit rows of 32 n' to 4).
template <bool WRITE>
bool hc_read_takes(const HcStreams& d, const HcReadArgs& a, const HcReadArgs& b, bool side) {
  auto fours = [](const float* p, int ld) { return norm_aligned(p, 16) && ld % 4 == 0; };
  return !(d.n % 4 || d.n > kHcReadMost || !fours(d.wide, 0) || !fours(a.norm_w, 0) || !fours(a.out, a.ld_out) ||
           (WRITE && !fours(d.x, d.ldx)) || (a.stage && a.o.q8 && (d.n % 32 || !norm_aligned(a.o.q8, 4))) ||
           !norm_aligned(a.codes, 4) || (side && (!fours(b.norm_w, 0) || !fours(b.out, b.ld_out))));
}

template <bool WRITE>
void launch_hc_read(const HcStreams& d, const HcReadArgs& a, const HcReadArgs& b, bool side, int rows,
                    const Launch& L) {
  if (!hc_read_takes<WRITE>(d, a, b, side))
    throw std::invalid_argument("flyx-cuda: a hyper-connection read of " + std::to_string(d.n) +
                                " values: hidden % 4, over " + std::to_string(kHcReadMost) + " or rows off 16 bytes");
  auto launch = [&](auto has_side, auto stage) {
    constexpr bool SIDE = decltype(has_side)::value;
    constexpr HcStage STAGE = decltype(stage)::value;
    auto run = [&](auto kernel, int threads) { launch_dependent(kernel, dim3(rows), dim3(threads), L, d, a, b); };
    // three units a thread; 8192 values: four, and fewer streams in flight (its registers)
    if (d.n <= 3072) run(k_hc_read<WRITE, SIDE, STAGE, 2, 3, 3>, 256);
    else if (d.n <= 6144) run(k_hc_read<WRITE, SIDE, STAGE, 4, 3, 3>, 512);
    else run(k_hc_read<WRITE, SIDE, STAGE, 4, 4, 2>, 512);
  };
  auto staged = [&](auto has_side) {
    if (a.codes) launch(has_side, std::integral_constant<HcStage, HcStage::Row>{});
    else if (!a.stage) launch(has_side, std::integral_constant<HcStage, HcStage::None>{});
    else if (a.o.q8) launch(has_side, std::integral_constant<HcStage, HcStage::Q8>{});
    else launch(has_side, std::integral_constant<HcStage, HcStage::Parts>{});
  };
  if (side) staged(std::true_type{});
  else staged(std::false_type{});
}

HcReadArgs hc_read_args(const HcRead& d, int rows, int n, const Launch& L, const char* what) {
  if (!d.w || (!d.out && !d.stage && !d.i8_row))
    throw std::runtime_error(std::string(what) + ": a read without weights or rows");
  if (d.stage && d.i8_row) throw std::runtime_error(std::string(what) + ": a read staged both ways");
  if (d.stage && d.q8 && n % 32) throw std::runtime_error(std::string(what) + ": 8-bit staging needs hidden % 32 == 0");
  HcReadArgs a;
  a.w = d.w;
  a.norm_w = d.norm_w;
  a.offset = d.offset;
  a.eps = d.eps;
  a.out = d.out;
  a.ld_out = d.ld_out;
  a.stage = d.stage;
  if (d.stage) a.o = split_out(L, rows, n, d.q8);
  if (d.i8_row) a.codes = L.scratch->q8, a.row_scale = L.scratch->row_scale;
  return a;
}
HcReadArgs hc_side_args(const HcRead* side, int rows, int n, const Launch& L, const char* what) {
  if (!side) return HcReadArgs{};
  HcRead s = *side;
  s.stage = s.i8_row = false;  // the side rows' reader (an MoE's routed experts) stages them itself
  return hc_read_args(s, rows, n, L, what);
}

}  // namespace

void hc_read(const float* wide, int rows, int streams, int hidden, const HcRead& main, const HcRead* side,
             const Launch& L) {
  if (rows <= 0 || hidden <= 0) return;
  if (streams < 1) throw std::runtime_error("hc_read: no streams");
  const HcReadArgs a = hc_read_args(main, rows, hidden, L, "hc_read");
  const HcReadArgs b = hc_side_args(side, rows, hidden, L, "hc_read (side)");
  HcStreams d;
  d.wide = const_cast<float*>(wide);  // read alone
  d.streams = streams;
  d.n = hidden;
  launch_hc_read<false>(d, a, b, side != nullptr, rows, L);
}

bool hc_read_i8_row_takes(const float* wide, const float* x, int ldx, int hidden, const HcRead& main,
                          const HcRead* side, const Launch& L) {
  if (!main.i8_row || !L.scratch || !L.scratch->q8 || !L.scratch->row_scale) return false;
  const HcReadArgs a = hc_read_args(main, 1, hidden, L, "hc_read"), b = hc_side_args(side, 1, hidden, L, "hc_read");
  const HcStreams d{const_cast<float*>(wide), 1, hidden, x, ldx, nullptr, nullptr};
  return x ? hc_read_takes<true>(d, a, b, side != nullptr) : hc_read_takes<false>(d, a, b, side != nullptr);
}

void hc_write(float* wide, const float* x, int ldx, const float* w, const float* r, int rows, int streams, int hidden,
              cudaStream_t st, const Launch* L) {
  if (rows <= 0 || hidden <= 0 || streams <= 0) return;
  need_fours("hc_write", hidden | ldx, {wide, x});
  for (int at = 0; at < rows;) {
    const int count = std::min(rows - at, kMaxGridY);
    launch_dependent_if(L && opts(*L).pdl, k_hc_write, dim3(ceil_div(hidden, 1024), count), dim3(256), 0, -1, st,
                        wide + size_t(at) * streams * hidden, x + size_t(at) * ldx, ldx, w, r, streams, hidden);
    at += count;
  }
}

void hc_write_read(float* wide, const float* x, int ldx, const float* w, const float* r, int rows, int streams,
                   int hidden, const HcRead& main, const HcRead* side, const Launch& L) {
  if (rows <= 0 || hidden <= 0) return;
  if (streams < 1) throw std::runtime_error("hc_write_read: no streams");
  const HcReadArgs a = hc_read_args(main, rows, hidden, L, "hc_write_read");
  const HcReadArgs b = hc_side_args(side, rows, hidden, L, "hc_write_read (side)");
  const HcStreams d{wide, streams, hidden, x, ldx, w, r};
  launch_hc_read<true>(d, a, b, side != nullptr, rows, L);
}

}  // namespace flyx::cuda
