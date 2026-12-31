// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A DSA indexer's prompt passes on FP8 tensor cores (KernelOptions::flash_fp8): the scores of 128-dim binary16 keys
// under 4 query heads (NemoChonk's; 8 too in a build with the tuning candidates), and the positions each row keeps,
// selected without storing its scores.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/mma_e4m3.cuh"
#include "backends/cuda/kernels/indexer_fp8.h"

namespace flyx::cuda {
namespace {

// The scores.  Each query head times the power of two that takes its norm to at most kE4m3QueryNorm, and each key
// times the one that takes its largest magnitude into [64, 128), are rounded to e4m3; a head's dot product is one
// binary16 sum on mma.m16n8k32 (at most 8.5 x 128 sqrt(128) < 65504, so no partial sum leaves binary16).  Its ReLU
// times the head's weight (w w_scale over the query's power of two, times a power of two of the row that takes the
// row's largest weight below 1 / H, in binary16) and the sum over the heads (pairs of heads, then pairs of pairs) stay
// in binary16, two scores an instruction; float32 then takes the key's power of two off.  What is left is the score
// over a power of two of the row's own, which orders the row's keys as the score does.  Every operation on a (row, key)
// is the same whichever launch, block, warp or tile holds it.
//
// The selection.  k_dsa_fp8 (kSample) scores every step-th key, k_dsa_fp8_cut takes from them a bound that more than
// `keep` of the row's keys are expected to reach, k_dsa_fp8 (kFilter) scores every key and lists those that reach it,
// and k_dsa_fp8_pick keeps the best `keep` of the list.  Where a list holds at least `keep` keys and is whole, every
// key off it is below `keep` keys on it, so the bound changes nothing about what is kept; k_dsa_fp8_rescan selects for
// the rows whose list is not, from their scores computed again.
constexpr int kDims = 128, kKeys = 64, kWarps = 16;
constexpr int kKeyChunks = 16;  // the lanes a key is converted by, 8 dims each
constexpr int kCandidates = 6142;  // a row's list
constexpr int kRowFloats = 2 * kCandidates;
constexpr int kStaged = 2 * kKeys;  // candidates a row stages in shared memory, a tile's worth past where it empties
constexpr int kMaxKeep = 2048;
constexpr int kIndexBits = 22;  // of a position in a rank
constexpr uint32_t kLastIndex = (1u << kIndexBits) - 1u;
constexpr int kBins = 2048;
constexpr int kWindow = 1 << 17;  // positions a bitmap of kept ones covers
constexpr int kPickThreads = 1024, kRescanWarps = 8;

__host__ __device__ constexpr int parts(int n, int each) { return (n + each - 1) / each; }  // rounded up

enum Mode { kDense, kSample, kFilter };

// A row's bound, the least score listed with the last position listed at that score, and its list's length (past
// kCandidates: not whole).  A NaN bound lists nothing.
struct RowList {
  float least;
  int at;
  int count;
  int pad;
};
static_assert(sizeof(RowList) == 4 * sizeof(float));

// The keys a launch's sample is spaced by, from the positions its first row sees: 4,096 to 8,192 sampled of up to 2^18
// positions, one of 64 past that, and in launches of at most kLaunchRows never more than a row's floats hold.
constexpr int kLaunchRows = kRowFloats - 8192;
__host__ __device__ constexpr int sample_step(int n) {
  const int fine = n >> 12 > 64 ? 64 : n >> 12 > 1 ? n >> 12 : 1;
  const int coarse = n / kRowFloats + 2;
  return n > 64 * (kRowFloats - 1024) && coarse > fine ? coarse : fine;
}

template <int H>
constexpr int kHeadBits = H == 8 ? 3 : 2;
template <int H>
constexpr int kRows = 16 / H;  // a warp's

constexpr size_t kTileBytes = size_t(kKeys) * kDims + kKeys * sizeof(float);  // [key][dim], then [key] 1 / its power
constexpr size_t kKeysSmem = 2 * kTileBytes;
template <int H>
constexpr size_t kStageSmem = size_t(kWarps) * kRows<H> * (kStaged * sizeof(uint2) + sizeof(int));

__device__ __forceinline__ __half2 as_half2(uint32_t w) { return *reinterpret_cast<const __half2*>(&w); }
__device__ __forceinline__ uint32_t bits_of(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }

// Sixteen lanes' part of a key: lane c's dims [8 c, 8 c + 8) in `w`, into row r of a tile (its 16-byte
// chunks swizzled by r & 7).  Every lane of the warp calls it, for two keys.
__device__ __forceinline__ void put_key(unsigned char* tile, int r, int c, uint4 w) {
  auto top = [](uint32_t x) { return max(x & 0x7fffu, x >> 16 & 0x7fffu); };
  uint32_t most = max(max(top(w.x), top(w.y)), max(top(w.z), top(w.w)));
#pragma unroll
  for (int o = 1; o < kKeyChunks; o <<= 1) most = max(most, __shfl_xor_sync(0xffffffffu, most, o));
  const uint32_t e = most >> 10, power = e < 6 ? 30u : 36u - e;  // 2^(power - 15), at most 2^15
  const __half2 fit = as_half2(power << 10 | power << 26);
  auto pack = [&](uint32_t x) {
    return uint32_t(__nv_cvt_halfraw2_to_fp8x2(__hmul2(as_half2(x), fit), __NV_SATFINITE, __NV_E4M3));
  };
  *reinterpret_cast<uint2*>(tile + r * kDims + 16 * ((c >> 1) ^ (r & 7)) + 8 * (c & 1)) =
      make_uint2(pack(w.x) | pack(w.y) << 16, pack(w.z) | pack(w.w) << 16);
  if (!c) reinterpret_cast<float*>(tile + kKeys * kDims)[r] = __uint_as_float((142u - power) << 23);
}

// Where the pass can lend its attention output, convert the filter's keys just once for all the blocks of rows.
// The tile includes the inverse powers and has exactly the layout put_key gives it in shared memory. Only the
// last tile needs padding: a block that sees fewer keys ignores the scores of those past its rows.
__global__ void k_dsa_fp8_pack(const kv16* __restrict__ keys, unsigned char* __restrict__ tiles, int end,
                               const DevParams* p) {
  const int k0 = blockIdx.x * kKeys, n = p->position + end;
  if (k0 >= n) return;
  const int c = threadIdx.x % kKeyChunks;
  for (int r = threadIdx.x / kKeyChunks; r < kKeys; r += blockDim.x / kKeyChunks) {
    const uint4 w = k0 + r < n ? *reinterpret_cast<const uint4*>(keys + size_t(k0 + r) * kDims + 8 * c)
                               : make_uint4(0u, 0u, 0u, 0u);
    put_key(tiles + size_t(blockIdx.x) * kTileBytes, r, c, w);
  }
}

// A warp's 16 queries, the heads of rows [row0, row0 + 16 / H) in order (a row past `rows`: zeros), as A fragments: a
// lane's dims 32 s + 4 t .. + 3 (words 0, 1: queries g, g + 8) and 32 s + 16 + 4 t .. + 3 (words 2, 3); with each
// query's weight, twice, and what a score of its row is multiplied by last.
template <int H>
struct Queries {
  uint32_t a[kDims / 32][4];
  uint32_t weight[2];
  float unit[2];

  __device__ __forceinline__ void load(const SparseIndex& ix, const float* proj, int first, int row0, int rows) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = row0 + (g + 8 * half) / H, h = g % H;
      const bool ok = row < rows;
      const float* at = proj + (size_t(first + (ok ? row : 0)) * (H + 1) + h) * kDims + 4 * t;
      float4 v[kDims / 16];
      float n2 = 0.f;
#pragma unroll
      for (int c = 0; c < kDims / 16; ++c) {
        v[c] = ok ? *reinterpret_cast<const float4*>(at + 16 * c) : make_float4(0.f, 0.f, 0.f, 0.f);
        n2 = __fmaf_rn(v[c].z, v[c].z, __fmaf_rn(v[c].w, v[c].w, n2));
        n2 = __fmaf_rn(v[c].x, v[c].x, __fmaf_rn(v[c].y, v[c].y, n2));
      }
      n2 += __shfl_xor_sync(0xffffffffu, n2, 1);
      n2 += __shfl_xor_sync(0xffffffffu, n2, 2);
      float fit, unused;
      e4m3_query_fit(n2, 1.f, &fit, &unused);
      const float undo = __uint_as_float((254u << 23) - __float_as_uint(fit));  // 1 / fit, a power of two
#pragma unroll
      for (int c = 0; c < kDims / 16; ++c)
        a[c >> 1][2 * (c & 1) + half] = pack_e4m3x4(v[c].x * fit, v[c].y * fit, v[c].z * fit, v[c].w * fit);
      const float w = ok ? __fmul_rn(__fmul_rn(ix.w[size_t(first + row) * ix.ldw + h], ix.w_scale), undo) : 0.f;
      uint32_t most = __float_as_uint(fabsf(w));
#pragma unroll
      for (int o = 4; o < 4 * H; o <<= 1) most = max(most, __shfl_xor_sync(0xffffffffu, most, o));
      const int up = min(max(253 - kHeadBits<H> - int(most >> 23), 1), 253);  // its exponent field
      const __half w16 = __float2half_rn(__fmul_rn(w, __int_as_float(up << 23)));
      weight[half] = pack_halves(w16, w16);
      unit[half] = __int_as_float((254 - up) << 23);
    }
  }
};

// A tile's scores for the warp's rows, the key's and the row's powers of two not yet taken off: z[half][i] holds keys
// 8 (H i + g % H) + 2 t and + 1 of row (g + 8 half) / H.
template <int H>
__device__ __forceinline__ void tile_scores(const unsigned char* tile, const Queries<H>& q, uint32_t (&z)[2][8 / H]) {
  constexpr unsigned kAll = 0xffffffffu;
  const int lane = threadIdx.x & 31, m = lane >> 3;
  uint32_t x[8][2];
#pragma unroll
  for (int j = 0; j < 8; ++j) x[j][0] = x[j][1] = 0u;
#pragma unroll
  for (int s = 0; s < kDims / 32; ++s)
#pragma unroll
    for (int j = 0; j < 8; j += 2) {  // key groups j and j + 1 in one load: dims 32 s .., 32 s + 16 .. of each
      const int r = 8 * (j + (m >> 1)) + (lane & 7), chunk = 2 * s + (m & 1);
      uint32_t b[4];
      ldmatrix_x4(b, tile + r * kDims + 16 * (chunk ^ (r & 7)));
      mma_e4m3_sum16(x[j], q.a[s], b);
      mma_e4m3_sum16(x[j + 1], q.a[s], b + 2);
    }
  const __half2 zero = as_half2(0u);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    uint32_t y[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) y[j] = bits_of(__hmul2(__hmax2(as_half2(x[j][half]), zero), as_half2(q.weight[half])));
    // Over the heads: of every pair of key groups a lane keeps one and gives the lane it adds with the other.
#pragma unroll
    for (int b = 0; b < kHeadBits<H>; ++b) {
      const bool odd = lane >> (2 + b) & 1;
#pragma unroll
      for (int i = 0; i < 4 >> b; ++i) {
        const uint32_t mine = odd ? y[2 * i + 1] : y[2 * i], theirs = odd ? y[2 * i] : y[2 * i + 1];
        y[i] = bits_of(__hadd2(as_half2(mine), as_half2(__shfl_xor_sync(kAll, theirs, 4 << b))));
      }
    }
#pragma unroll
    for (int i = 0; i < 8 / H; ++i) z[half][i] = y[i];
  }
}

// Rows [first, first + rows) against their keys, 64 rows (H = 4) and an even share of their key tiles a block; a tile
// is 64 keys on absolute positions (kSample: of the keys step apart).  The next tile goes straight to the other
// buffer where it is already converted, else through registers and put_key after this tile's MMAs.
//   kDense: scores[row][key].
//   kSample: out[row][j], key j step's score over the row's power of two.
//   kFilter: the keys that reach the row's bound, (position, score over the row's power of two) in any order in
//   out[row], their number added to lists[row].count.  A warp stages its rows' in shared memory: a global atomic every
//   kStaged - kKeys of them or more, and one at the end.
template <int H, Mode MODE, bool Packed>
__global__ void __launch_bounds__(32 * kWarps, 1)
    k_dsa_fp8(SparseIndex ix, const float* __restrict__ proj, const void* __restrict__ input, int first, int rows,
              float* __restrict__ out, int stride, RowList* __restrict__ lists, const DevParams* p) {
  constexpr int kBlockRows = kWarps * kRows<H>;
  const int before = p->position + first;  // row r sees before + r + 1 positions
  const int step = MODE == kSample ? sample_step(before + 1) : 1;
  const int block0 = blockIdx.y * kBlockRows;
  const int seen_all = before + min(rows, block0 + kBlockRows);
  if (seen_all <= ix.keep) return;
  const int seen = parts(seen_all, step);
  const int tiles = parts(seen, kKeys);
  const int tile0 = int(int64_t(blockIdx.x) * tiles / gridDim.x);
  const int tile1 = int(int64_t(blockIdx.x + 1) * tiles / gridDim.x);
  if (tile0 >= tile1) return;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int row0 = block0 + warp * kRows<H>;

  uint4 next[2];
  auto fetch = [&](int tile, int buf) {
    if constexpr (Packed) {
      const auto* from = static_cast<const unsigned char*>(input) + size_t(tile) * kTileBytes;
      for (int i = 16 * tid; i < int(kTileBytes); i += 16 * 32 * kWarps)
        cp_async16(smem + buf * kTileBytes + i, from + i);
      cp_async_commit();
    } else {
      const auto* keys = static_cast<const kv16*>(input);
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const int j = tile * kKeys + 32 * v + 2 * warp + (lane >> 4);
        next[v] = j < seen ? *reinterpret_cast<const uint4*>(keys + size_t(j) * step * kDims + 8 * (lane & 15))
                           : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };
  auto store = [&](int buf) {
    if constexpr (!Packed) {
#pragma unroll
      for (int v = 0; v < 2; ++v) put_key(smem + buf * kTileBytes, 32 * v + 2 * warp + (lane >> 4), lane & 15, next[v]);
    }
  };
  fetch(tile0, 0);
  Queries<H> q;
  q.load(ix, proj, first, row0, rows);
  store(0);

  const int local[2] = {g / H, (g + 8) / H};  // the lane's rows among the warp's
  int end[2];                                 // the keys they score
  float least[2], above[2];
  int at[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = row0 + local[half], n = before + row + 1;
    end[half] = row < rows && n > ix.keep ? parts(n, step) : 0;
    if constexpr (MODE == kFilter) {
      const RowList l = end[half] ? lists[row] : RowList{NAN, 0, 0, 0};
      least[half] = l.least, at[half] = l.at;
      above[half] = nextafterf(l.least, INFINITY);
    }
  }
  uint2* const staged = reinterpret_cast<uint2*>(smem + kKeysSmem) + warp * kRows<H> * kStaged;  // [row][kStaged]
  int* const count = reinterpret_cast<int*>(smem + kKeysSmem + size_t(kWarps) * kRows<H> * kStaged * sizeof(uint2)) +
                     warp * kRows<H>;
  if constexpr (MODE == kFilter)
    if (lane < kRows<H>) count[lane] = 0;
  auto empty = [&](int past) {  // the warp's rows that stage more than `past` candidates, into their lists
#pragma unroll
    for (int r = 0; r < kRows<H>; ++r) {
      const int m = count[r];
      if (m <= past) continue;
      int to = 0;
      if (!lane) to = atomicAdd(&lists[row0 + r].count, m);
      to = __shfl_sync(0xffffffffu, to, 0);
      uint2* const list = reinterpret_cast<uint2*>(out + size_t(row0 + r) * stride);
      for (int i = lane; i < m; i += 32)
        if (to + i < kCandidates) list[to + i] = staged[r * kStaged + i];
      __syncwarp();
      if (!lane) count[r] = 0;
      __syncwarp();
    }
  };

  int buf = 0;
  for (int tile = tile0; tile < tile1; ++tile, buf ^= 1) {
    if constexpr (Packed) cp_async_wait<0>();
    __syncthreads();  // the tile's keys written, and every warp done with the other buffer
    const bool more = tile + 1 < tile1;
    if (more) fetch(tile + 1, buf ^ 1);
    const unsigned char* const kt = smem + buf * kTileBytes;
    const float* const undo = reinterpret_cast<const float*>(kt + kKeys * kDims);
    uint32_t z[2][8 / H];
    tile_scores<H>(kt, q, z);
    const int k0 = tile * kKeys;
    float s[2][8 / H][2];
#pragma unroll
    for (int i = 0; i < 8 / H; ++i) {
      const float2 u = *reinterpret_cast<const float2*>(undo + 8 * (H * i + g % H) + 2 * t);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float2 f = __half22float2(as_half2(z[half][i]));
        s[half][i][0] = __fmul_rn(f.x, u.x), s[half][i][1] = __fmul_rn(f.y, u.y);
      }
    }
    auto key_of = [&](int i, int e) { return k0 + 8 * (H * i + g % H) + 2 * t + e; };
    if constexpr (MODE == kFilter) {
      uint32_t hits = 0u;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float bound = k0 > at[half] ? above[half] : least[half];
#pragma unroll
        for (int i = 0; i < 8 / H; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e)
            if (s[half][i][e] >= bound) hits |= 1u << (half * (16 / H) + 2 * i + e);
      }
      if (__any_sync(0xffffffffu, hits)) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          uint32_t mine = hits >> (half * (16 / H)) & ((1u << (16 / H)) - 1u);
#pragma unroll
          for (int i = 0; i < 16 / H; ++i)
            if (key_of(i >> 1, i & 1) >= end[half]) mine &= ~(1u << i);
          if (!mine) continue;
          int to = atomicAdd(&count[local[half]], __popc(mine));
#pragma unroll
          for (int i = 0; i < 16 / H; ++i)
            if (mine >> i & 1u)
              staged[local[half] * kStaged + to++] =
                  make_uint2(uint32_t(key_of(i >> 1, i & 1)), __float_as_uint(s[half][i >> 1][i & 1]));
        }
        __syncwarp();
        empty(kStaged - kKeys);
      }
    } else {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        float* const to = out + size_t(row0 + local[half]) * stride;
#pragma unroll
        for (int i = 0; i < 8 / H; ++i)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int k = key_of(i, e);
            if (k < end[half]) to[k] = MODE == kDense ? __fmul_rn(s[half][i][e], q.unit[half]) : s[half][i][e];
          }
      }
    }
    if (more) store(buf ^ 1);
  }
  if constexpr (MODE == kFilter) empty(0);
}

// Position i at score v in a row's order, the larger first: DsaKey's order of the scores (-0 equal to +0, a NaN last;
// the 10 low bits of such a score's float32 are 0), then the earlier position.  No two positions have the same.
__device__ __forceinline__ uint64_t rank_of(float v, uint32_t i) {
  const uint32_t b = __float_as_uint(__fadd_rn(v, 0.f));
  const uint32_t key = (b & 0x7fffffffu) > 0x7f800000u ? 0u : (b >> 31) ? ~b : b | 0x80000000u;
  return uint64_t(key >> 10) << kIndexBits | (kLastIndex - i);
}
__device__ __forceinline__ uint32_t rank_index(uint64_t rank) { return kLastIndex - (uint32_t(rank) & kLastIndex); }
__device__ __forceinline__ float rank_score(uint64_t rank) {
  const uint32_t key = uint32_t(rank >> kIndexBits) << 10;
  return __uint_as_float((key >> 31) ? key & 0x7fffffffu : ~(key | 0x3ffu));
}

// The sum of `mine` over the block's threads before this one.
template <int THREADS>
__device__ unsigned sum_before(unsigned mine, unsigned* total = nullptr) {
  constexpr int NW = THREADS / 32;
  constexpr unsigned kAll = 0xffffffffu;
  static_assert(NW <= 32);
  __shared__ unsigned warps[NW];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  auto scan = [&](unsigned v) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const unsigned u = __shfl_up_sync(kAll, v, o);
      if (lane >= o) v += u;
    }
    return v;
  };
  const unsigned here = scan(mine);
  if (lane == 31) warps[warp] = here;
  __syncthreads();
  const unsigned upto = scan(lane < NW ? warps[lane] : 0u);
  const unsigned prior = __shfl_sync(kAll, upto, (warp + 31) & 31);
  if (total) *total = __shfl_sync(kAll, upto, 31);
  __syncthreads();
  return (warp ? prior : 0u) + here - mine;
}

// The want-th largest of the block's ranks, or a smaller value that no other rank reaches: 11 bits a pass from the top,
// until the ranks left are all kept.  each(body) calls body(rank, there) for them, every lane of a warp at once.
template <int THREADS, class Each>
__device__ uint64_t cut_at(unsigned want, unsigned* hist, Each each) {
  constexpr int PER = kBins / THREADS;
  __shared__ uint64_t s_prefix;
  __shared__ unsigned s_want, s_done;
  const int tid = threadIdx.x, lane = tid & 31;
  uint64_t prefix = 0u;
#pragma unroll 1
  for (int shift = 33;; shift -= 11) {
    for (int i = tid; i < kBins; i += THREADS) hist[i] = 0u;
    __syncthreads();
    each([&](uint64_t rank, bool there) {
      const unsigned bin = there && rank >> shift >> 11 == prefix ? unsigned(rank >> shift) & (kBins - 1) : ~0u;
      const unsigned peers = __match_any_sync(0xffffffffu, bin);  // a warp's ranks of one bin add once
      if (bin != ~0u && lane == __ffs(peers) - 1) atomicAdd(hist + bin, unsigned(__popc(peers)));
    });
    __syncthreads();
    // Thread t holds bins top .. top - PER + 1 (top = kBins - 1 - t PER).
    const int top = kBins - 1 - tid * PER;
    unsigned sum = 0u;
#pragma unroll
    for (int k = 0; k < PER; ++k) sum += hist[top - k];
    unsigned from = sum_before<THREADS>(sum);
    if (from < want && from + sum >= want) {  // one thread: its bins hold the want-th
#pragma unroll 1
      for (int k = 0;; ++k) {
        const unsigned c = hist[top - k];
        if (from + c >= want) {
          s_prefix = prefix << 11 | unsigned(top - k);
          s_done = shift == 0 || from + c == want;
          s_want = want - from;
          break;
        }
        from += c;
      }
    }
    __syncthreads();
    prefix = s_prefix, want = s_want;
    const bool done = s_done;
    __syncthreads();
    if (done) return prefix << shift;
  }
}

// A row's bound (RowList), its list emptied: the rank that `keep` of the row's keys are expected to have in the sample,
// and 4.5 standard deviations of it more.
__global__ void __launch_bounds__(kPickThreads, 1)
    k_dsa_fp8_cut(SparseIndex ix, const float* __restrict__ sample, int first, RowList* __restrict__ lists,
                  const DevParams* p) {
  constexpr int kSlots = parts(kRowFloats, kPickThreads);
  __shared__ unsigned hist[kBins];
  const int n = p->position + first + blockIdx.x + 1, tid = threadIdx.x;
  if (n <= ix.keep) return;
  const int step = sample_step(p->position + first + 1), count = parts(n, step);
  const float expect = float(ix.keep) * float(count) / float(n);
  const int want = int(ceilf(expect + 4.5f * sqrtf(expect))) + 4;
  RowList list{-INFINITY, INT_MAX, 0, 0};
  if (want < count) {
    sample += size_t(blockIdx.x) * kRowFloats;
    const int slots = parts(count, kPickThreads);
    uint64_t rank[kSlots];
#pragma unroll
    for (int v = 0; v < kSlots; ++v) {
      const int j = tid + kPickThreads * v;
      rank[v] = j < count ? rank_of(sample[j], uint32_t(j) * step) : 0u;
    }
    const uint64_t cut = cut_at<kPickThreads>(unsigned(want), hist, [&](auto&& body) {
#pragma unroll
      for (int v = 0; v < kSlots; ++v)
        if (v < slots) body(rank[v], tid + kPickThreads * v < count);
    });
    list.least = rank_score(cut), list.at = int(rank_index(cut));
  }
  if (!tid) lists[blockIdx.x] = list;
}

// The positions of a bitmap of [lo, lo + kWindow) into selected, ascending, from `done` on; the positions so far.
template <int THREADS>
__device__ int put_window(const uint32_t* kept, int lo, int done, int* selected) {
  constexpr int PER = kWindow / 32 / THREADS;
  const int w0 = threadIdx.x * PER;
  unsigned mine = 0u, total;
#pragma unroll
  for (int k = 0; k < PER; ++k) mine += __popc(kept[w0 + k]);
  int to = done + int(sum_before<THREADS>(mine, &total));
#pragma unroll 1
  for (int k = 0; mine && k < PER; ++k)
    for (uint32_t w = kept[w0 + k]; w; w &= w - 1u) selected[to++] = lo + 32 * (w0 + k) + __ffs(w) - 1;
  return done + int(total);
}

template <int THREADS>
__device__ void clear_window(uint32_t* kept) {
  __syncthreads();
  for (int i = threadIdx.x; i < kWindow / 32; i += THREADS) kept[i] = 0u;
  __syncthreads();
}

__device__ __forceinline__ bool list_serves(const RowList& l, int keep) {
  return l.count >= keep && l.count <= kCandidates;
}

// A row's `keep` best of its list, in ascending order; every position where the row sees no more.
__global__ void __launch_bounds__(kPickThreads, 1)
    k_dsa_fp8_pick(SparseIndex ix, const float* __restrict__ out, const RowList* __restrict__ lists,
                   int* __restrict__ selected, int first, const DevParams* p) {
  constexpr int kSlots = parts(kCandidates, kPickThreads);
  __shared__ unsigned hist[kBins];
  __shared__ uint32_t kept[kWindow / 32];
  const int n = p->position + first + blockIdx.x + 1, tid = threadIdx.x;
  selected += size_t(blockIdx.x) * ix.keep;
  if (n <= ix.keep) {
    for (int i = tid; i < n; i += kPickThreads) selected[i] = i;
    return;
  }
  const RowList l = lists[blockIdx.x];
  if (!list_serves(l, ix.keep)) return;
  const uint2* const list = reinterpret_cast<const uint2*>(out + size_t(blockIdx.x) * kRowFloats);
  const int slots = parts(l.count, kPickThreads);
  uint64_t rank[kSlots];
#pragma unroll
  for (int v = 0; v < kSlots; ++v) {
    const int j = tid + kPickThreads * v;
    rank[v] = 0u;
    if (j < l.count) {
      const uint2 c = list[j];
      rank[v] = rank_of(__uint_as_float(c.y), c.x);
    }
  }
  auto each = [&](auto&& body) {
#pragma unroll
    for (int v = 0; v < kSlots; ++v)
      if (v < slots) body(rank[v], tid + kPickThreads * v < l.count);
  };
  const uint64_t cut = cut_at<kPickThreads>(unsigned(ix.keep), hist, each);
  int done = 0;
  for (int lo = 0; lo < n; lo += kWindow) {
    clear_window<kPickThreads>(kept);
    each([&](uint64_t r, bool there) {
      const uint32_t at = rank_index(r) - uint32_t(lo);
      if (there && r >= cut && at < uint32_t(kWindow)) atomicOr(&kept[at >> 5], 1u << (at & 31));
    });
    __syncthreads();
    done = put_window<kPickThreads>(kept, lo, done, selected);
  }
}

constexpr size_t kRescanSmem = kRescanWarps * kTileBytes;

// The rows whose list does not serve: the same selection over every score, computed again each time it is read (a warp
// a tile, the row's heads its first H queries).
template <int H>
__global__ void __launch_bounds__(32 * kRescanWarps)
    k_dsa_fp8_rescan(SparseIndex ix, const float* __restrict__ proj, const kv16* __restrict__ keys,
                     const RowList* __restrict__ lists, int* __restrict__ selected, int first, const DevParams* p) {
  constexpr int kThreads = 32 * kRescanWarps;
  const int row = blockIdx.x, n = p->position + first + row + 1;
  if (n <= ix.keep || list_serves(lists[row], ix.keep)) return;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ unsigned hist[kBins];
  __shared__ uint32_t kept[kWindow / 32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  unsigned char* const kt = smem + warp * kTileBytes;
  const float* const undo = reinterpret_cast<const float*>(kt + kKeys * kDims);
  selected += size_t(row) * ix.keep;
  Queries<H> q;
  q.load(ix, proj, first, row, row + 1);
  // The positions [lo, hi), lo on a tile.
  auto sweep = [&](int lo, int hi, auto&& body) {
    for (int k0 = lo + warp * kKeys; k0 < hi; k0 += kRescanWarps * kKeys) {
      for (int r = lane >> 4; r < kKeys; r += 2)
        put_key(kt, r, lane & 15,
                k0 + r < n ? *reinterpret_cast<const uint4*>(keys + size_t(k0 + r) * kDims + 8 * (lane & 15))
                           : make_uint4(0u, 0u, 0u, 0u));
      __syncwarp();
      uint32_t z[2][8 / H];
      tile_scores<H>(kt, q, z);
#pragma unroll
      for (int i = 0; i < 8 / H; ++i) {
        const float2 f = __half22float2(as_half2(z[0][i]));
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int r = 8 * (H * i + g % H) + 2 * t + e;
          body(rank_of(__fmul_rn(e ? f.y : f.x, undo[r]), uint32_t(k0 + r)), g < H && k0 + r < hi);
        }
      }
      __syncwarp();
    }
  };
  const uint64_t cut = cut_at<kThreads>(unsigned(ix.keep), hist, [&](auto&& body) { sweep(0, n, body); });
  int done = 0;
  for (int lo = 0; lo < n; lo += kWindow) {
    clear_window<kThreads>(kept);
    sweep(lo, min(n, lo + kWindow), [&](uint64_t r, bool there) {
      const uint32_t at = rank_index(r) - uint32_t(lo);
      if (there && r >= cut) atomicOr(&kept[at >> 5], 1u << (at & 31));
    });
    __syncthreads();
    done = put_window<kThreads>(kept, lo, done, selected);
  }
}

template <class Kernel>
void need_smem(Kernel kernel, size_t bytes) {
  if (!set_dynamic_smem(kernel, bytes)) throw std::runtime_error("dsa_fp8: a block's shared memory");
}

bool heads_compiled(int heads) { return heads == 4 || (FLYX_TUNE_CANDIDATES && heads == 8); }

// run(H): the query heads of a row (heads_compiled's), those of its instance.
template <class Run>
void with_heads([[maybe_unused]] int heads, Run run) {
#if FLYX_TUNE_CANDIDATES
  if (heads == 8) return run(std::integral_constant<int, 8>{});
#endif
  run(std::integral_constant<int, 4>{});
}

// About two waves of resident blocks, each block row's `tiles` key tiles split over them.
template <int H, Mode MODE, bool Packed = false>
void launch_scores(const SparseIndex& ix, const float* proj, const void* input, int first, int n, float* out,
                   int stride, int keys, RowList* lists, const DevParams* p, cudaStream_t st) {
  auto kernel = k_dsa_fp8<H, MODE, Packed>;
  constexpr size_t smem = kKeysSmem + (MODE == kFilter ? kStageSmem<H> : 0);
  static const bool ready = (need_smem(kernel, smem), true);
  (void)ready;
  static ResidentCache resident;
  const int gy = ceil_div(n, kWarps * kRows<H>);
  const int gx = std::clamp(ceil_div(2 * resident.get(kernel, 32 * kWarps, smem), gy), 1,
                            std::max(1, ceil_div(keys, kKeys)));
  kernel<<<dim3(gx, gy), 32 * kWarps, smem, st>>>(ix, proj, input, first, n, out, stride, lists, p);
}

template <int H>
void launch_select(const SparseIndex& ix, const float* proj, const IndexCache& cache, int first, int n, float* out,
                   int stride, RowList* lists, int* selected, const DevParams* p, cudaStream_t st, const void* packed) {
  static const bool ready = (need_smem(k_dsa_fp8_rescan<H>, kRescanSmem), true);
  (void)ready;
  launch_scores<H, kSample>(ix, proj, cache.groups, first, n, out, kRowFloats, std::min(stride, kRowFloats), nullptr,
                             p, st);
  k_dsa_fp8_cut<<<n, kPickThreads, 0, st>>>(ix, out, first, lists, p);
  if (packed)
    launch_scores<H, kFilter, true>(ix, proj, packed, first, n, out, kRowFloats, stride, lists, p, st);
  else
    launch_scores<H, kFilter>(ix, proj, cache.groups, first, n, out, kRowFloats, stride, lists, p, st);
  k_dsa_fp8_pick<<<n, kPickThreads, 0, st>>>(ix, out, lists, selected, first, p);
  k_dsa_fp8_rescan<H><<<n, 32 * kRescanWarps, kRescanSmem, st>>>(
      ix, proj, static_cast<const kv16*>(cache.groups), lists, selected, first, p);
}

}  // namespace

bool dsa_fp8_takes(const SparseIndex& ix, const float* proj, const IndexCache& cache, const TreeRows* tree,
                   bool prefill_tc, const Launch* L) {
  return L && opts(*L).flash_fp8 && prefill_tc && !tree && ix.mode == FLYX_INDEX_DSA && ix.group == 1 &&
         ix.dim == kDims && heads_compiled(ix.heads) && cache.prec == kIndexFp16 &&
         reinterpret_cast<uintptr_t>(proj) % 16 == 0;
}

void dsa_fp8_scores(const SparseIndex& ix, const float* proj, const IndexCache& cache, int first, int n, float* scores,
                    int stride, const DevParams* p, cudaStream_t st) {
  with_heads(ix.heads, [&](auto h) {
    launch_scores<decltype(h)::value, kDense>(ix, proj, cache.groups, first, n, scores, stride, stride, nullptr, p, st);
  });
}

bool dsa_fp8_select(const SparseIndex& ix, const float* proj, const IndexCache& cache, int first, int n, float* work,
                    size_t floats, int stride, int* selected, const DevParams* p, cudaStream_t st, void* key_scratch,
                    size_t key_bytes) {
  if (ix.keep > kMaxKeep || stride > int(kLastIndex)) return false;
  const int fit =
      int(std::min({floats / (kRowFloats + sizeof(RowList) / sizeof(float)), size_t(n), size_t(kLaunchRows)}));
  if (fit < 1) return false;
  const int block = kWarps * 16 / ix.heads;  // launches of whole blocks' rows, about as many each
  const int tiles = ceil_div(stride, kKeys);
  const bool pack = n > block && key_scratch && reinterpret_cast<uintptr_t>(key_scratch) % 16 == 0 &&
                    key_bytes >= size_t(tiles) * kTileBytes;
  if (pack)
    k_dsa_fp8_pack<<<tiles, 256, 0, st>>>(static_cast<const kv16*>(cache.groups),
                                          static_cast<unsigned char*>(key_scratch), first + n, p);
  const int most = fit >= n ? n : fit >= block ? fit / block * block : fit;
  const int launches = ceil_div(n, most), even = ceil_div(n, launches);
  const int tile = most >= block ? std::min(most, ceil_div(even, block) * block) : even;
  RowList* const lists = reinterpret_cast<RowList*>(work + size_t(tile) * kRowFloats);
  for (int at = 0; at < n; at += tile) {
    const int m = std::min(tile, n - at);
    int* const to = selected + size_t(at) * ix.keep;
    with_heads(ix.heads, [&](auto h) {
      launch_select<decltype(h)::value>(ix, proj, cache, first + at, m, work, stride, lists, to, p, st,
                                        pack ? key_scratch : nullptr);
    });
  }
  return true;
}

}  // namespace flyx::cuda
