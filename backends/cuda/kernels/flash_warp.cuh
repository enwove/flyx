// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the prefill attention kernels on tensor cores share.  A warp holds 16 query rows of one head: a lane the rows g
// and g + 8 (its halves; g = lane / 4) and, of every 8 keys or output columns, 2 t and 2 t + 1 (t = lane % 4), as the
// tensor cores' accumulators lie: s[j][2 half + e] is the score of key 8 j + 2 t + e, o[n][2 half + e] output column
// 8 n + 2 t + e.
#pragma once

#include <climits>
#include <type_traits>
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/launchers/attention.cuh"

namespace flyx::cuda {

// A lane's place: its warp's first row and query head, g and t.
struct FlashLane {
  int row0, h, g, t;
  __device__ __forceinline__ int row(int half) const { return row0 + g + 8 * half; }
  __device__ __forceinline__ int head(int) const { return h; }
};

// f(column, value) for each of a half's output columns the lane holds, in order; of FP8 tensor cores' output:
// o[c][half][i] is column 16 c + 4 t + i.
template <class Lane, int NT, class F>
__device__ __forceinline__ void flash_columns(const Lane& at, int half, float (&o)[NT][4], F f) {
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int e = 0; e < 2; ++e) f(n * 8 + 2 * at.t + e, o[n][2 * half + e]);
}
template <class Lane, int CH, class F>
__device__ __forceinline__ void flash_columns(const Lane& at, int half, float (&o)[CH][2][4], F f) {
#pragma unroll
  for (int c = 0; c < CH; ++c)
#pragma unroll
    for (int i = 0; i < 4; ++i) f(c * 16 + 4 * at.t + i, o[c][half][i]);
}

// The output so far of each half times its alpha, where a row of the warp has one that is not 1 (times 1: the same bits).
template <class Lane, class O>
__device__ __forceinline__ void flash_rescale(const Lane& at, O& o, const float (&alpha)[2]) {
  if (!__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) return;
#pragma unroll
  for (int half = 0; half < 2; ++half)
    flash_columns(at, half, o, [&](int, float& v) { v = __fmul_rn(v, alpha[half]); });
}

// A query's place in FlashWindow::state: its softmax's maximum, the four lanes' sums, three floats of a kernel's own, the
// output's columns from [8] on.
__device__ __forceinline__ float* flash_state_at(float* state, int nh, int row, int head, int hd) {
  return state + (size_t(row) * nh + head) * kFlashStateFloats(hd);
}
// A window's softmax state of a warp's queries, as the warp holds it: the maximum (the same in the four lanes of a row),
// each lane's sum, and the lane's output columns.  Exact both ways, so the windows give one pass's bits.  A warp with
// some of a head's hd columns (k_flash_prefill512's halves): its own from column0 on, the header only if `header`.
template <class Lane, class O>
__device__ __forceinline__ void flash_state(bool store, float* state, int nh, int hd, int rows, const Lane& at, O& o,
                                            float (&m)[2], float (&l)[2], int column0 = 0, bool header = true) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = at.row(half);
    if (row >= rows) continue;
    float* p = flash_state_at(state, nh, row, at.head(half), hd);
    if (store) {
      if (header && at.t == 0) p[0] = m[half];
      if (header) p[1 + at.t] = l[half];
    } else {
      m[half] = p[0];
      l[half] = p[1 + at.t];
    }
    flash_columns(at, half, o, [&](int column, float& v) {
      float& x = p[8 + column0 + column];
      if (store) x = v;
      else v = x;
    });
  }
}

// The query values of R rows from row0 on (zeros past the pass's `rows`), of `heads` heads from h on one after the other
// (zeros from head `end` on), into shared memory in binary16, a thread of `threads` its share.
template <int HD, int LD>
__device__ __forceinline__ void flash_stage_queries(kv16 (*Qs)[LD], int R, const float* q, int nh, int h, int row0,
                                                    int rows, int tid, int threads, int heads = 1,
                                                    int end = INT_MAX) {
  for (int i = tid; i < heads * R * HD / 2; i += threads) {
    const int to = i / (HD / 2), c = 2 * (i % (HD / 2)), slot = heads > 1 ? to / R : 0, r = to - slot * R;
    float2 v = make_float2(0.f, 0.f);
    if (row0 + r < rows && h + slot < end)
      v = *reinterpret_cast<const float2*>(q + (size_t(row0 + r) * nh + h + slot) * HD + c);
    *reinterpret_cast<__half2*>(&Qs[to][c]) = __floats2half2_rn(v.x, v.y);
  }
}

// S += Q K^T over 16 of the head's dims, from `dim` on, for a tile of 8 ST keys: a load brings two key groups.
template <int ST, int LD>
__device__ __forceinline__ void flash_add_scores(float (&s)[ST][4], const uint32_t (&qa)[4], const kv16 (*Ks)[LD],
                                                 int dim, int lane) {
#pragma unroll
  for (int j = 0; j < ST; j += 2) {
    uint32_t b[4];
    ldmatrix_x4(b, &Ks[j * 8 + (lane & 7) + ((lane >> 4) & 1) * 8][dim + ((lane >> 3) & 1) * 8]);
    mma_f16(s[j], qa, b);
    mma_f16(s[j + 1], qa, b + 2);
  }
}

// P of keys 8 j .. 8 j + 15 in binary16, as an A fragment of P V.
template <int ST>
__device__ __forceinline__ void flash_prob_fragment(uint32_t (&pa)[4], const float (&s)[ST][4], int j) {
  pa[0] = pack_f16(s[j][0], s[j][1]);
  pa[1] = pack_f16(s[j][2], s[j][3]);
  pa[2] = pack_f16(s[j + 1][0], s[j + 1][1]);
  pa[3] = pack_f16(s[j + 1][2], s[j + 1][3]);
}

// O += P V over 16 keys of a tile, from `key` on: a load brings two groups of 8 columns.
template <int NT, int LD>
__device__ __forceinline__ void flash_add_values(float (&o)[NT][4], const uint32_t (&pa)[4], const kv16 (*Vs)[LD],
                                                 int key, int lane) {
#pragma unroll
  for (int n = 0; n < NT; n += 2) {
    uint32_t b[4];
    ldmatrix_x4_t(b, &Vs[key + (lane & 15)][(n + (lane >> 4)) * 8]);
    mma_f16(o[n], pa, b);
    mma_f16(o[n + 1], pa, b + 2);
  }
}

// The online softmax over a tile of 8 ST keys from k0 on: the products s, times sl2, become the probabilities, m, l and
// o the state with the tile in it.  `full`: no key of the tile is masked for the warp's rows; else a row sees the keys
// up to its position (base + row) and, of those, a sliding window's last `sliding` (0: all).  The maxima as trees
// (exact in any order); alpha 1 exactly where a row's maximum does not grow, o rescaled on one vote of the warp, as
// times 1 gives the same bits; exponents on the SFU alone (ex2_ftz); every product and sum rounded on its own
// (numerics.md rule 2), a row's sum taking its keys in their order.  Full or not, the same operations on a key that is
// seen: a row's bits do not depend on which of the two its warp runs.
template <int ST, int NT>
__device__ __forceinline__ void flash_softmax(float (&s)[ST][4], float (&o)[NT][4], float (&m)[2], float (&l)[2],
                                              const FlashLane& at, int base, int rows, int k0, int sliding, bool full,
                                              float sl2) {
  if (full) {
#pragma unroll
    for (int j = 0; j < ST; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) s[j][e] = __fmul_rn(s[j][e], sl2);
  } else {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = at.row(half), qpos = base + row;
#pragma unroll
      for (int j = 0; j < ST; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = k0 + j * 8 + 2 * at.t + e;
          float& v = s[j][2 * half + e];
          v = row < rows && key <= qpos && (!sliding || key > qpos - sliding) ? __fmul_rn(v, sl2) : -INFINITY;
        }
    }
  }
  float mx[2];  // each half's largest score: a tree of its lane's, then over its quad
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float a[ST];
#pragma unroll
    for (int j = 0; j < ST; ++j) a[j] = fmaxf(s[j][2 * half], s[j][2 * half + 1]);
#pragma unroll
    for (int w = ST / 2; w >= 1; w /= 2)
#pragma unroll
      for (int j = 0; j < w; ++j) a[j] = fmaxf(a[j], a[j + w]);
    mx[half] = a[0];
  }
#pragma unroll
  for (int x = 1; x <= 2; x *= 2)
#pragma unroll
    for (int half = 0; half < 2; ++half) mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], x));
  float alpha[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const float mnew = fmaxf(m[half], mx[half]);
    alpha[half] = m[half] == mnew ? 1.f : ex2_ftz(__fsub_rn(m[half], mnew));  // (no -inf - -inf)
    m[half] = mnew;
    l[half] = __fmul_rn(l[half], alpha[half]);
  }
  flash_rescale(at, o, alpha);
  // the probabilities, each half's sum over its keys in their order
  auto exponents = [&](auto masked) {
#pragma unroll
    for (int j = 0; j < ST; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          float& v = s[j][2 * half + e];
          v = decltype(masked)::value && m[half] == -INFINITY ? 0.f : ex2_ftz(__fsub_rn(v, m[half]));
          l[half] = __fadd_rn(l[half], v);
        }
  };
  if (full) exponents(std::false_type{});  // (its maxima are finite)
  else exponents(std::true_type{});
}

// A row's softmax sum: its quad's lanes' together.
__device__ __forceinline__ float flash_sum(float l) {
  l += __shfl_xor_sync(0xffffffffu, l, 1);
  return l + __shfl_xor_sync(0xffffffffu, l, 2);
}
// One over it.  A sink joins it first, in the scores' log2 units (exp2 of its excess over the row's maximum m, one
// rounding).
__device__ __forceinline__ float flash_inverse(float sum, const float* sink, float m) {
  if (sink) sum += exp2f(fminf(__fmaf_rn(*sink, 1.4426950408889634f, -m), 126.f));
  return sum > 0.f ? 1.f / sum : 0.f;
}

// Where a pass's `rows` rows of `width` output values (every head's) go, the column a warp's own start at, and the gates
// they pass, by their sigmoid (null: none).
struct FlashOut {
  const Out& out;
  int ld_out, rows, width, column;
  const float* gate;
  int ld_gate;
};

// A row's output columns of a quad into the next projection's 8-bit rows (Out::q8), as blocks_stage writes them: a
// group of 32 columns has the scale of its largest magnitude / 127, each value rint(v / scale).  A group is four of the
// quad's column tiles, eight values in each lane, whose maximum two shuffles finish: every lane of the warp calls this,
// for a row past the pass's too (not `live`: nothing stored).
template <int NT>
__device__ __forceinline__ void flash_put_q8(const FlashOut& to, int row, bool live, int t, const float (&v)[NT][2]) {
#pragma unroll
  for (int group = 0; group < NT / 4; ++group) {
    const float(*x)[2] = v + 4 * group;
    float mx = fabsf(x[0][0]);
#pragma unroll
    for (int j = 0; j < 4; ++j) mx = fmaxf(mx, fmaxf(fabsf(x[j][0]), fabsf(x[j][1])));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float scale = mx / 127.f;
    if (!live) continue;
    int8_t* q = to.out.q8 + size_t(row) * to.out.q8_k + to.column + 32 * group;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t lo = uint8_t(int8_t(q8_of(x[j][0], scale))), hi = uint8_t(int8_t(q8_of(x[j][1], scale)));
      *reinterpret_cast<uint16_t*>(q + 8 * j + 2 * t) = uint16_t(lo | hi << 8);
    }
    if (t == 0) to.out.q8_d[size_t(row) * (to.out.q8_k / 32) + (to.column >> 5) + group] = scale;
  }
}

// A warp's rows on their way out: o over the softmax's sums, gated.  Q8: the kernel takes Out::q8 too.
template <bool Q8 = false, int NT>
__device__ __forceinline__ void flash_out(const FlashOut& to, const FlashLane& at, float (&o)[NT][4],
                                          const float (&l)[2], const float (&m)[2], const float* sink = nullptr) {
  const bool q8 = Q8 && to.out.q8;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const float sum = flash_sum(l[half]);  // (every lane of the warp)
    const int row = at.row(half);
    const bool live = row < to.rows;
    if (!q8 && !live) continue;
    const float inv = flash_inverse(sum, live ? sink : nullptr, m[half]);
    float v[NT][2];  // (all of them before the stores: half the code of a store beside each value's gate)
    flash_columns(at, half, o, [&](int column, float x) {
      x *= inv;
      if (to.gate && live) x *= sigm(to.gate[size_t(row) * to.ld_gate + to.column + column]);
      v[column / 8][column & 1] = x;
    });
    if (q8) {
      flash_put_q8(to, row, live, at.t, v);
      continue;
    }
    const size_t at_y = size_t(row) * to.ld_out + to.column, at_split = size_t(row) * to.width + to.column;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
      const int d = n * 8 + 2 * at.t;
      if (to.out.hi && !to.out.mid && !to.out.f32) {  // bf16 rows: two columns a store
        *reinterpret_cast<__nv_bfloat162*>(to.out.hi + at_split + d) = __floats2bfloat162_rn(v[n][0], v[n][1]);
      } else {
        put(to.out, at_y + d, at_split + d, v[n][0]);
        put(to.out, at_y + d + 1, at_split + d + 1, v[n][1]);
      }
    }
  }
}

}  // namespace flyx::cuda
