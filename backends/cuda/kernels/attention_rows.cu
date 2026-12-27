// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Decode and verification attention on tensor cores, for binary16 and FP8 caches (KernelOptions::rows_mma): the
// partials of attention_split's grouped kernel, for k_attention_combine.
//
// A block takes one KV head, one key split and up to kMaxWarps / ceil(G / 8) rows of a round (G = nh / nkv query heads
// a KV head), their (row, query head) pairs in the columns of its warps' MMAs: column c = slot * G + head, 8 a warp
// (warp c / 8, column c % 8).  Where G is a multiple of 8 each row has warps of its own (G = 16: two); elsewhere the
// next row's heads take a warp's free columns (G = 4: two rows a warp, G = 6: four rows in three warps), so the same
// blocks run fewer warps and as many MMAs as their columns need, where a warp a row left 8 - G of its 8 columns empty.
// The keys go through shared memory in tiles of 16 (cp.async: the next tile's copies in flight while a step runs, or
// the next stages - 1 tiles' with FP8 caches where a GPU's table names more stages), each read once for all the
// block's rows; there the float32 split kernel had each row read them again, and kept a 256-dim key in a lane's
// registers.
//
// Scores S^T = K Q^T on mma.m16n8k16, keys as m and query vectors as n: a warp's output O^T (dims x its 8 queries)
// is 64 floats a lane at head dim 256, not 128 as with queries as m, so its query fragments stay in registers.  The
// probabilities come out keys x queries; movmatrix turns them into the B operand of O^T += V^T P^T.
//
// Precision: q and p go into the tensor cores as binary16 parts (the nearest, then the nearest to what is left, ...):
// one by default at every head dim (11 significant bits, matching prefill's k_flash_prefill and llama.cpp's
// fattn-mma-f16, validated by Gate 5 KL in docs/design/numerics.md), or two / three (up to 33 significant bits) via
// rows_attention_parts for HD <= 256 (always one at HD 512); the caches are binary16, so every product is exact, and
// the sums are float32.  A query vector is first scaled by a power of two (exact) so its largest value is just below
// 2^14 and its low parts stay normal; p in (0, 1] by 2^14 likewise.  llama.cpp rounds q and p to binary16 in its MMA
// kernel and keeps them float32 in its vector one (numerics.md).
//
// FP8 caches: a tile's e4m3 bytes and its keys' scales go through shared memory, the bytes become
// binary16 there (exactly: every e4m3 value is one), a score is the products' sum times its key's scale, and a key's
// value scale goes into p (p times the scale, in parts, times 2^(14 - E), E the exponent of the largest value scale of
// the row's keys so far; the output is rescaled exactly when E grows), so every product stays exact as with binary16
// caches.
//
// Bits: a row's active keys [first, end) (window > 0: keys j with |p - j| < window, reading key % kv.ring when
// kv.ring > 0) are split by its own active key count (attn_split_range), tiles start at multiples of 16 keys counted
// from 0, and a warp skips the tiles none of its rows' keys of the split reach (keys outside the block's split are
// zero-filled).  An MMA's output column depends on its own B column alone (its query vector, or its probabilities),
// wherever in the warp it sits, and a column whose row has no key in a tile its warp takes for another row takes exact
// no-ops there (its scores -infinity: the rescale exactly 1, p 0, its P^T column zeros, which add nothing to a
// nonzero output; a zero one is written +0), so a row gets the exact same bits whatever rows share its block and its
// warps: verifying k rows gives each the bits decoding it alone gives.  attention_strata's packed scan relies on the
// same column property.
//
// A round's row whose split this block is past its own attn_split_used(len) splits has no partial there that
// k_attention_combine reads: a block with no other rows returns before it waits for the kernel before (the grid's
// first block after waiting, so the kernel's end follows that one's), and no row writes such a slot (at 16 rows and
// 1.5K keys about 54 of the 64 splits, some 14 MB a layer at G = 16 that went to memory unread).
//
// A tree round's tiles from the one holding the round's first key are each row's own (its round keys through its
// ancestors' slots): they run as one sequence of steps with the shared tiles before them, a row at a time, each loaded
// while the step before it runs (where each step waited for its own load).
#include <algorithm>
#include <climits>
#include <cstring>
#include <iterator>
#include <type_traits>
#include <utility>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/table_reach.cuh"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/variants/attention_rows.h"

namespace flyx::cuda {
namespace {

constexpr int kTileKeys = 16;        // keys a tile: the m of the scores' MMA
constexpr int kMaxWarps = kAttentionRowsDefault.max_warps;
constexpr int kFp8Warps = 4;         // warps a block at least, with FP8 caches
constexpr int kLoadWarps = 8;        // ... with binary16 caches
constexpr float kPScale = 16384.f;   // p into the tensor cores times 2^14, the output times 2^-14
constexpr int kQueryTop = 14;        // a query vector scaled so its largest |value| is below 2^14
constexpr int kQueryTop8 = 8;        // ... as e4m3: below 2^8 (e4m3's largest is 448)

// The shared memory a block takes: binary16 key and value tiles, two of each; with FP8 or NVFP4 caches one of each
// (Q8: a value tile only, the scores read the keys' bytes), and the bytes and scales of STAGES tiles staged beside them.
template <int HD, kv_storage::KvFormat F, bool Q8>
__host__ __device__ constexpr int staged_stride() {  // Q8: HD+16; NVFP4: HD/2 codes + 16B scale chunk
  if constexpr (F == kv_storage::KvFormat::nvfp4) return HD / 2 + 16;
  else return Q8 ? HD + 16 : HD;
}
template <int HD, kv_storage::KvFormat F, bool Q8, int STAGES>
constexpr size_t rows_mma_smem() {
  constexpr bool SCALED = F != kv_storage::KvFormat::binary16;
  constexpr size_t tile = size_t(kTileKeys) * (HD + 8) * sizeof(kv16);
  constexpr size_t staged = size_t(STAGES) * 2 * kTileKeys * (staged_stride<HD, F, Q8>() + sizeof(float));
  return SCALED ? (Q8 ? 1 : 2) * tile + staged : 4 * tile;
}

// Whether the code for compute capability cc holds the kernel of a configuration (variants/attention_rows.h,
// table_reach.cuh): the default always, a GPU table's where a GPU of that table runs the code for the same cache
// format and head dim; q in e4m3 (Q8) from sm_89's code on for FP8 caches alone (KernelOptions::fp8_mma: the FP8
// tensor cores, code for sm_89 or later); configurations with max_warps > 8 only at head dims <= 128 so the
// 128-register-per-thread cap at 512 threads/block fits without heavy spilling.
template <kv_storage::KvFormat F, int HD, bool Q8, int MAX_WARPS, int MIN_BLKS, int STAGES, int ROWS>
constexpr bool rows_mma_compiled([[maybe_unused]] int cc) {
  if constexpr ((F != kv_storage::KvFormat::fp8 && Q8) || (MAX_WARPS > 8 && HD > 128)) {
    return false;
  } else {
    if (Q8 && cc < 89) return false;
#if FLYX_TUNE_CANDIDATES
    return true;
#else
    constexpr AttentionRowsConfig config{MAX_WARPS, MIN_BLKS, STAGES, ROWS};
    if constexpr (config == kAttentionRowsDefault) {
      return true;
    } else {
      for (int i = 0; i < tables::kAttentionRowsCount; ++i) {
        const auto& r = tables::kAttentionRows[i];
        if (r.kv == static_cast<int>(F) && (r.hd == 0 || r.hd == HD) &&
            AttentionRowsConfig{r.max_warps, r.min_blocks, r.stages, r.rows_a_block} == config &&
            table_runs_on(r.sku, cc))
          return true;
      }
      return false;
    }
#endif
  }
}
template <kv_storage::KvFormat F, int HD, bool Q8, int MAX_WARPS, int MIN_BLKS, int STAGES, int ROWS, int CC>
inline constexpr bool kRowsMmaCompiled = rows_mma_compiled<F, HD, Q8, MAX_WARPS, MIN_BLKS, STAGES, ROWS>(CC);

// grid (ceil(rows / rows a block), nkv, splits): the blocks of a round's rows for one split next to each other.
// Q8 (FP8 caches only): a query vector as e4m3 (times a power of two: its largest |value| below 2^8), the scores
// on mma.m16n8k32 with the keys' bytes as they are. q_e4m3 (not Q8): the same e4m3 query vector, held
// exactly in binary16 and summed on the binary16 tensor cores, for a GPU whose e4m3 sums are not float32's (sm_89).
// attention_rows_mma_block: the block of the rows from r0 (KV head blockIdx.y, split blockIdx.z), for
// k_attention_rows_mma (r0 its blockIdx.x's) and for k_attention_rows_mma_seqs.
template <int HD, int NP, kv_storage::KvFormat F, bool Q8, int MAX_WARPS, int MIN_BLKS, int STAGES, int ROWS>
__device__ __forceinline__ void attention_rows_mma_block(
    const float* q, KvRef kv, int nh, int nkv, int rows, int rows_per_block, int causal, int extra, float scale,
    const DevParams* P, float* __restrict__ part, int pos_add, int from, const TreeRows* __restrict__ tree,
    int q_e4m3, SplitWindow sw, int window, int r0) {
  constexpr bool FP8 = F == kv_storage::KvFormat::fp8;
  constexpr bool NV = F == kv_storage::KvFormat::nvfp4;
  constexpr bool SCALED = FP8 || NV;
  static_assert(FP8 || !Q8, "q in e4m3 needs an FP8 cache");
  static_assert(ROWS >= 1 && ROWS <= 30, "ROWS fits bitmasks in k_attention_rows_mma");
#ifdef __CUDA_ARCH__
  if constexpr (!kRowsMmaCompiled<F, HD, Q8, MAX_WARPS, MIN_BLKS, STAGES, ROWS, __CUDA_ARCH__ / 10>) {
    __trap();
  } else {
#endif
  pdl_trigger();
  constexpr int KS = HD / 16, LD = HD + 8;  // 16-dim steps of the scores, and 16-dim tiles of the output
  constexpr int K8 = HD / 32;               // Q8: 32-dim steps of the scores
  constexpr int NBK = SCALED ? (Q8 ? 0 : 1) : 2, NBV = SCALED ? 1 : 2;  // binary16 key and value tile buffers
  constexpr int RS = staged_stride<HD, F, Q8>();
  constexpr int NS = SCALED ? STAGES : 2;  // the copies' buffers: staged bytes (FP8, NVFP4), else binary16 tiles
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto Ks = reinterpret_cast<kv16 (*)[kTileKeys][LD]>(smem_raw);
  auto Vs = reinterpret_cast<kv16 (*)[kTileKeys][LD]>(smem_raw + size_t(NBK) * kTileKeys * LD * sizeof(kv16));
  // FP8: [buffer][K, V][key][dim] bytes, then [buffer][K, V][key] scales
  unsigned char* staged = smem_raw + size_t(NBK + NBV) * kTileKeys * LD * sizeof(kv16);
  auto Rb = reinterpret_cast<uint8_t (*)[2][kTileKeys][RS]>(staged);
  auto Sc = reinterpret_cast<float (*)[2][kTileKeys]>(staged + size_t(NS) * 2 * kTileKeys * RS);
  const kv16* Kc = static_cast<const kv16*>(kv.k);
  const kv16* Vc = static_cast<const kv16*>(kv.v);
  const int G = nh / nkv, kvh = blockIdx.y, split = blockIdx.z, splits = gridDim.z;
  const int nr = min(rows_per_block, rows - r0);  // nr <= ROWS
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  // The block's columns c = slot * G + head (row r0 + slot, query head kvh * G + head), 8 a warp: the warp's are
  // [cw, cw + 8), of the row slots [ws0, ws1) (none for a warp past the block's columns).
  const int ncol = nr * G, cw = 8 * warp, ws0 = cw / G, ws1 = min(nr, (cw + 7) / G + 1);
  const int base = P->position + pos_add;  // a round's positions are set before it runs (no kernel of it writes them)
  const int ring = window > 0 ? kv.ring : 0;
  // Each of the block's rows, once (a tree's depths come from its table: not a load at every use; the arrays indexed
  // by the unrolled loop alone): own bit i, row i of `from` active keys or more (the float32 kernels take the others);
  // need bit i, ... and its partial of this split one k_attention_combine reads (its first attn_split_used(len)
  // splits: the others are empty and never read); sks[i], ske[i]: its keys of this split.
  // window > 0: keys j with |p - j| < window (as k_attention).
  unsigned own = 0, need = 0;
  int sks[ROWS], ske[ROWS];
  int lo = INT_MAX, hi = 0;  // the keys of this split any of the block's rows has
  {
    const bool on = tree_on(tree);
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
      const int p = base + (on && i < nr ? int(tree->depth[r0 + i]) : r0 + i);
      const int all = causal ? p + 1 : base + extra;
      const int first = window > 0 ? max(0, p - window + 1) : 0;
      const int end = window > 0 ? min(all, p + window) : all;
      const int len = max(0, end - first);
      int a = 0, b = 0;
      if (i < nr) {
        attn_split_range(len, split, splits, &a, &b);
        a += first;
        b += first;
      }
      sks[i] = a;
      ske[i] = b;
      const bool is_mine = i < nr && len >= from;
      own |= unsigned(is_mine) << i;
      if (is_mine && split < attn_split_used(len, splits)) need |= 1u << i;
      if (is_mine && a < b) lo = min(lo, a), hi = max(hi, b);
    }
  }
  auto mine = [&](int i) { return i < nr && ((own >> i) & 1u); };  // i < nr <= ROWS: a shift below 32
  auto out_of = [&](int i, int h) { return ((size_t(r0 + i) * nh + kvh * G + h) * splits + split) * (HD + 2); };
  const int orig_ks = sks[0], orig_ke = ske[0];
  // The float32 kernels' rows, or splits past each row's: gone while the kernel before still runs (the first block
  // after waiting for it: the kernels after wait for that one through this one's end)
  if (!need) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) pdl_wait();
    return;
  }
  pdl_wait();  // q and the round's keys come from the kernels before
  if (sw.state) {
    // Windowed launch always passes rows_per_block = 1 (nr = 1, single row r0).
    if (orig_ks >= orig_ke) {
      if (sw.first) {
        for (int idx = threadIdx.x; idx < G * (HD + 2); idx += blockDim.x) {
          const int c = idx / (HD + 2), e = idx - c * (HD + 2);
          part[out_of(0, c) + e] = e == 0 ? -INFINITY : 0.f;
        }
      }
      return;
    }
    lo = max(orig_ks, sw.k_lo);
    hi = min(orig_ke, sw.k_hi);
    if (lo >= hi) return;
  } else if (lo >= hi) {  // empty partials (the read ones)
    for (int idx = threadIdx.x; idx < nr * G * (HD + 2); idx += blockDim.x) {
      const int c = idx / (HD + 2), e = idx - c * (HD + 2);
      if ((need >> (c / G)) & 1u) part[out_of(c / G, c % G) + e] = e == 0 ? -INFINITY : 0.f;
    }
    return;
  }
  // From here each row's keys in shared memory (block-uniform; the steps read them, so the registers keep the tiles'
  // state): rk[0][i], rk[1][i], row slot i's keys of this split, none for a row that is not this kernel's; sw: the
  // window's part of row 0's.
  __shared__ int rk[2][ROWS];
#pragma unroll
  for (int i = 0; i < ROWS; ++i)
    if (threadIdx.x == unsigned(i)) {
      const bool keep = (own >> i) & 1u;
      rk[0][i] = !keep ? 0 : sw.state ? lo : sks[i];
      rk[1][i] = !keep ? 0 : sw.state ? hi : ske[i];
    }
  __syncthreads();
  // The hull of the warp's rows' keys: the shared tiles it steps through.
  int wks = INT_MAX, wke = 0;
  for (int i = ws0; i < ws1; ++i)
    if (rk[0][i] < rk[1][i]) wks = min(wks, rk[0][i]), wke = max(wke, rk[1][i]);
  // The lane's two columns of the scores and the output: cw + 2 t + j, head chead[j] of row slot cslot[j].
  int cslot[2], chead[2], cks[2], cke[2];
  bool cok[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int c = cw + 2 * t + j;
    cslot[j] = c / G;
    chead[j] = c - cslot[j] * G;
    cok[j] = c < ncol && mine(cslot[j]);
    cks[j] = cok[j] ? rk[0][cslot[j]] : 0;
    cke[j] = cok[j] ? rk[1][cslot[j]] : 0;
  }
  // The B fragments of column cw + g, scaled by 2^sh: dims 16 ks + 2 t (+1) and + 8 (+9) in binary16 parts; Q8:
  // bq[0][kb] dims 32 kb + 4 t (+1, +2, +3) and + 16 (...) in e4m3.
  uint32_t bq[Q8 ? 1 : NP][Q8 ? K8 : KS][2];
  int sh;
  {
    const int c = cw + g, s = c / G;
    const bool qok = c < ncol && mine(s);
    float qx[KS][4];
    float mx = 0.f;
    const float* qp = q + (size_t(r0 + (qok ? s : 0)) * nh + kvh * G + (qok ? c - s * G : 0)) * HD;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const int x = 4 * ks + h, w = x % 8;  // Q8: value w of step x / 8
        const int d = Q8 ? 32 * (x / 8) + 4 * t + (w & 3) + 16 * (w >> 2) : 16 * ks + 2 * t + (h & 1) + 8 * (h >> 1);
        qx[ks][h] = qok ? qp[d] : 0.f;
        mx = fmaxf(mx, fabsf(qx[ks][h]));
      }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    int ex = 0;
    frexpf(mx, &ex);  // mx < 2^ex (0: ex 0)
    sh = (Q8 ? kQueryTop8 : kQueryTop) - ex;
    if constexpr (Q8) {
#pragma unroll
      for (int kb = 0; kb < K8; ++kb)
#pragma unroll
        for (int f = 0; f < 2; ++f) {  // values 8 kb + 4 f .. + 3 of the lane: qx[2 kb + f][0..3]
          const float* v = qx[2 * kb + f];
          const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(ldexpf(v[0], sh), ldexpf(v[1], sh)), __NV_SATFINITE,
                                                       __NV_E4M3);
          const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(ldexpf(v[2], sh), ldexpf(v[3], sh)), __NV_SATFINITE,
                                                       __NV_E4M3);
          bq[0][kb][f] = (lo & 0xFFFFu) | (hi << 16);
        }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        __half p[4][NP];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          float x = ldexpf(qx[ks][h], sh);
          if (q_e4m3)  // Q8's rounding (its largest |value| below 2^kQueryTop8), then back up: one exact part
            x = ldexpf(e4m3_to_float(__nv_cvt_float_to_fp8(ldexpf(x, kQueryTop8 - kQueryTop), __NV_SATFINITE,
                                                            __NV_E4M3)),
                       kQueryTop - kQueryTop8);
          split_parts(x, p[h]);
        }
#pragma unroll
        for (int i = 0; i < NP; ++i) {
          bq[i][ks][0] = pack_halves(p[0][i], p[1][i]);
          bq[i][ks][1] = pack_halves(p[2][i], p[3][i]);
        }
      }
    }
  }
  float cs[2];  // column 2 t + j's score factor: the softmax scale times 2^-sh of its query vector (exact)
#pragma unroll
  for (int j = 0; j < 2; ++j) cs[j] = ldexpf(scale, -__shfl_sync(0xffffffffu, sh, 4 * (2 * t + j)));

  float o[KS][4];  // O^T times 2^14 (FP8: 2^(14 - E)): tile mt holds dims 16 mt + g (+8), columns 2 t (+1)
#pragma unroll
  for (int mt = 0; mt < KS; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};  // l: this lane's keys' share
  // FP8: E of column 2 t + j's output scale 2^(14 - E), its row's (INT_MIN: no value scale of the row's keys yet)
  int ve[2] = {INT_MIN, INT_MIN};
  if (sw.state && orig_ks < sw.k_lo) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (!cok[j]) continue;
      const float* hp = sw.carry + (size_t(r0 + cslot[j]) * nh + kvh * G + chead[j]) * kSplitStateFloats(HD);
      m[j] = hp[0];
      l[j] = hp[2 + g];
#pragma unroll
      for (int mt = 0; mt < KS; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[mt][2 * h + j] = hp[10 + 16 * mt + g + 8 * h];
      if constexpr (SCALED) ve[j] = reinterpret_cast<const int*>(hp)[1];  // every head of the row wrote its E
    }
  }
  // row >= 0: a tree's row slot, its round keys from its ancestors' slots; -1: keys as they are (a chain's rows,
  // or the keys before the round, which every row of a tree shares).  Keys outside [k_lo, k_hi) are zero-filled
  // (masked; zeros keep 0 x V a zero and never read overwritten ring slots or out-of-range tree entries).
  auto load = [&](int tile, int buf, int row, int k_lo, int k_hi) {
    auto at_of = [&](int key) {
      const int k = (key < k_lo || key >= k_hi) ? k_lo : (row >= 0 ? tree_slot(tree, r0 + row, base, key) : key);
      return ring > 0 ? k % ring : k;
    };
    if constexpr (FP8) {
      for (int i = threadIdx.x; i < 2 * kTileKeys * (HD / 16); i += blockDim.x) {
        const int v = i / (kTileKeys * (HD / 16)), r = (i / (HD / 16)) % kTileKeys, c = i % (HD / 16);
        const int key = tile * kTileKeys + r;
        const bool valid = key >= k_lo && key < k_hi;
        const uint8_t* src = static_cast<const uint8_t*>(v ? kv.v : kv.k) + (size_t(at_of(key)) * nkv + kvh) * HD;
        cp_async16(&Rb[buf][v][r][16 * c], src + 16 * c, valid);
      }
      if (threadIdx.x < 2 * kTileKeys) {
        const int v = threadIdx.x / kTileKeys, r = threadIdx.x % kTileKeys, key = tile * kTileKeys + r;
        const bool valid = key >= k_lo && key < k_hi;
        const int at = at_of(key);
        cp_async4(&Sc[buf][v][r], (v ? kv.vscales(at) : kv.kscales(at)) + size_t(at) * nkv + kvh, valid);
      }
    } else if constexpr (NV) {
      constexpr int kChunks = HD / 32 + 1;  // HD/32 code uint4s + 1 aligned 16-byte block-scale chunk
      const size_t pr = size_t(KvRef::nvfp4_row(nkv, HD));
      const size_t code_bytes = size_t(nkv) * size_t(HD / 2);
      const size_t soff = size_t(kvh) * size_t(HD / 16);
      const size_t sc_off = code_bytes + (soff & ~size_t(15));
      for (int i = threadIdx.x; i < 2 * kTileKeys * kChunks; i += blockDim.x) {
        const int v = i / (kTileKeys * kChunks), r = (i / kChunks) % kTileKeys, c = i % kChunks;
        const int key = tile * kTileKeys + r;
        const bool valid = key >= k_lo && key < k_hi;
        const uint8_t* rowp = static_cast<const uint8_t*>(v ? kv.v : kv.k) + size_t(at_of(key)) * pr;
        const uint8_t* src = (c < HD / 32) ? (rowp + size_t(kvh) * size_t(HD / 2) + 16 * c) : (rowp + sc_off);
        cp_async16(&Rb[buf][v][r][16 * c], src, valid);
      }
      if (threadIdx.x < 2 * kTileKeys) {
        const int v = threadIdx.x / kTileKeys, r = threadIdx.x % kTileKeys, key = tile * kTileKeys + r;
        const bool valid = key >= k_lo && key < k_hi;
        const int at = at_of(key);
        cp_async4(&Sc[buf][v][r], (v ? kv.vscales(at) : kv.kscales(at)) + size_t(at) * nkv + kvh, valid);
      }
    } else {
      for (int i = threadIdx.x; i < 2 * kTileKeys * (HD / 8); i += blockDim.x) {
        const int v = i / (kTileKeys * (HD / 8)), r = (i / (HD / 8)) % kTileKeys, c = i % (HD / 8);
        const int key = tile * kTileKeys + r;
        const bool valid = key >= k_lo && key < k_hi;
        const kv16* src = (v ? Vc : Kc) + (size_t(at_of(key)) * nkv + kvh) * HD + 8 * c;
        cp_async16(v ? &Vs[buf][r][8 * c] : &Ks[buf][r][8 * c], src, valid);
      }
    }
    cp_async_commit();
  };
  // FP8 / NVFP4: a staged tile's bytes into the binary16 tiles (exact), by every thread of the block (Q8: values only).
  auto convert = [&](int buf) {
    if constexpr (FP8) {
      constexpr int first = Q8 ? kTileKeys * (HD / 8) : 0;  // Q8: from the first value
      for (int i = first + threadIdx.x; i < 2 * kTileKeys * (HD / 8); i += blockDim.x) {
        const int v = i / (kTileKeys * (HD / 8)), r = (i / (HD / 8)) % kTileKeys, c = i % (HD / 8);
        const uint2 w = *reinterpret_cast<const uint2*>(&Rb[buf][v][r][8 * c]);
        uint32_t hw[4];
        e4m3x4_to_f16bits(w.x, hw);
        e4m3x4_to_f16bits(w.y, hw + 2);
        *reinterpret_cast<uint4*>(v ? &Vs[0][r][8 * c] : &Ks[0][r][8 * c]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
      }
    } else if constexpr (NV) {
      const int sbase = int((size_t(kvh) * size_t(HD / 16)) & size_t(15));
      for (int i = threadIdx.x; i < 2 * kTileKeys * (HD / 16); i += blockDim.x) {
        const int v = i / (kTileKeys * (HD / 16)), r = (i / (HD / 16)) % kTileKeys, b = i % (HD / 16);
        const uint2 cw = *reinterpret_cast<const uint2*>(&Rb[buf][v][r][8 * b]);
        const __half2 sv2 = e4m3_to_f16x2(Rb[buf][v][r][HD / 2 + sbase + b]);
        uint32_t h0[4], h1[4];
        e2m1x8_to_f16x8(cw.x, h0);
        e2m1x8_to_f16x8(cw.y, h1);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const __half2 m0 = __hmul2(*reinterpret_cast<const __half2*>(&h0[e]), sv2);
          const __half2 m1 = __hmul2(*reinterpret_cast<const __half2*>(&h1[e]), sv2);
          h0[e] = *reinterpret_cast<const uint32_t*>(&m0);
          h1[e] = *reinterpret_cast<const uint32_t*>(&m1);
        }
        kv16* dst = v ? &Vs[0][r][16 * b] : &Ks[0][r][16 * b];
        *reinterpret_cast<uint4*>(dst) = make_uint4(h0[0], h0[1], h0[2], h0[3]);
        *reinterpret_cast<uint4*>(dst + 8) = make_uint4(h1[0], h1[1], h1[2], h1[3]);
      }
    }
  };
  // One tile of keys into the state of the lane's columns: those of every row of the warp (only < 0), or of row slot
  // `only` alone (a tree's round tile, read through that row's ancestors' slots).  A column whose row has none of the
  // tile's keys takes exact no-ops: its scores -infinity, so its rescale is exactly 1 (and FP8's), its p 0 and its
  // P^T column zeros (0 x V adds nothing to its output).
  auto step = [&](int tile, int buf, int sbuf, int only) {
    bool act[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) act[j] = cok[j] && (only < 0 || cslot[j] == only);
    // S^T: keys g (+8) x columns 2 t (+1), a part a chain (Q8: one, the keys' bytes as the A operand)
    constexpr int SP = Q8 ? 1 : NP;
    float sp[SP][4];
#pragma unroll
    for (int i = 0; i < SP; ++i) sp[i][0] = sp[i][1] = sp[i][2] = sp[i][3] = 0.f;
    if constexpr (Q8) {
#pragma unroll
      for (int kb = 0; kb < K8; ++kb) {
        uint32_t a[4];
        ldmatrix_x4(a, &Rb[sbuf][0][lane & 15][32 * kb + (lane >> 4) * 16]);
        mma_e4m3(sp[0], a, bq[0][kb]);
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t a[4];
        ldmatrix_x4(a, &Ks[buf][lane & 15][16 * ks + (lane >> 4) * 8]);
#pragma unroll
        for (int i = 0; i < NP; ++i) mma_f16(sp[i], a, bq[i][ks]);
      }
    }
    float v[4], tm[2];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int j = e & 1, key = tile * kTileKeys + g + 8 * (e >> 1);
      float s = sp[SP - 1][e];  // the parts' sums from the smallest: sp[0] + (sp[1] + sp[2])
#pragma unroll
      for (int i = SP - 2; i >= 0; --i) s = __fadd_rn(sp[i][e], s);
      if constexpr (SCALED) s = __fmul_rn(s, Sc[sbuf][0][key - tile * kTileKeys]);  // the key's scale
      v[e] = act[j] && key >= cks[j] && key < cke[j] ? __fmul_rn(s, cs[j]) : -INFINITY;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      tm[j] = fmaxf(v[j], v[j + 2]);
#pragma unroll
      for (int x = 4; x < 32; x <<= 1) tm[j] = fmaxf(tm[j], __shfl_xor_sync(0xffffffffu, tm[j], x));
    }
    float corr[2], p[4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float mn = fmaxf(m[j], tm[j]);
      corr[j] = mn == m[j] ? 1.f : __expf(m[j] - mn);  // exactly 1 when the tile changed nothing
      m[j] = mn;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) p[e] = v[e] == -INFINITY ? 0.f : __expf(v[e] - m[e & 1]);
#pragma unroll
    for (int j = 0; j < 2; ++j) l[j] = __fadd_rn(__fmaf_rn(l[j], corr[j], p[j]), p[j + 2]);
    // FP8 / NVFP4: the value scales of each row's keys in this tile; a column's output scale follows its row's largest so far
    float pscale[2] = {kPScale, kPScale}, ocorr[2] = {1.f, 1.f};
    if constexpr (SCALED) {
      int eb[2] = {INT_MIN, INT_MIN};  // every value scale of column 2 t + j's row's keys in the tile below 2^eb[j]
      const int key = tile * kTileKeys + (lane & 15);
      for (int i = ws0; i < ws1; ++i) {  // the warp's rows (G a multiple of 8: one), the same for the whole warp
        const int a = rk[0][i], b = rk[1][i];
        if (a >= b || (only >= 0 && i != only)) continue;
        float big = lane < 16 && key >= a && key < b ? Sc[sbuf][1][lane] : 0.f;
#pragma unroll
        for (int x = 16; x; x >>= 1) big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, x));  // the whole warp
        int e = INT_MIN;
        if (big > 0.f) frexpf(big, &e);
#pragma unroll
        for (int j = 0; j < 2; ++j)
          if (cslot[j] == i) eb[j] = e;
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (eb[j] > ve[j]) {
          if (ve[j] != INT_MIN) ocorr[j] = ldexpf(1.f, ve[j] - eb[j]);  // exact: a power of two
          ve[j] = eb[j];
        }
        if (ve[j] != INT_MIN) pscale[j] = ldexpf(1.f, kQueryTop - ve[j]);
      }
    }
#pragma unroll
    for (int mt = 0; mt < KS; ++mt)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        o[mt][e] = __fmul_rn(o[mt][e], SCALED ? __fmul_rn(corr[e & 1], ocorr[e & 1]) : corr[e & 1]);
    // P^T as the B operand: keys 2 t (+1) and + 8 (+9) of column g, in parts
    uint32_t bp[NP][2];
    {
      __half h[4][NP];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float pe = p[e];
        if constexpr (SCALED) pe = pe == 0.f ? 0.f : __fmul_rn(pe, Sc[sbuf][1][g + 8 * (e >> 1)]);  // its key's value scale (before the transpose)
        split_parts(pe * pscale[e & 1], h[e]);
      }
#pragma unroll
      for (int i = 0; i < NP; ++i) {
        bp[i][0] = movmatrix_trans(pack_halves(h[0][i], h[1][i]));
        bp[i][1] = movmatrix_trans(pack_halves(h[2][i], h[3][i]));
      }
    }
    // O^T += V^T P^T: A = V^T (dims x keys) from the value tile, transposed on the way
#pragma unroll
    for (int mt = 0; mt < KS; ++mt) {
      uint32_t a[4];
      ldmatrix_x4_t(a, &Vs[buf][(lane & 7) + ((lane >> 4) << 3)][16 * mt + ((lane >> 3) & 1) * 8]);
#pragma unroll
      for (int i = 0; i < NP; ++i) mma_f16(o[mt], a, bp[i]);
    }
  };
  const int t0 = lo / kTileKeys, t1 = (hi - 1) / kTileKeys;
  // A tree's tiles from the one holding the round's first key: each row's own keys there (its round keys through its
  // ancestors' slots); the tiles before are every row's, read once for the block.
  const int ts = tree_on(tree) ? max(t0, min(t1 + 1, base > 0 ? base / kTileKeys : 0)) : t1 + 1;
  // The block's steps, one sequence, each loaded while the NS - 1 before it run (NS buffers): the shared tiles t0 ..
  // ts - 1 (row -1, every warp whose rows' keys reach into the tile), then for each tile ts .. t1 each row whose keys
  // reach into it, in row order (its warp alone: each row steps through the same tiles in the same order as decoding
  // it alone).  holders(tile): bit i, row i's keys reach into the tile.
  auto holders = [&](int tile) {
    unsigned b = 0;
    for (int i = 0; i < nr; ++i)
      if (rk[0][i] < rk[1][i] && tile * kTileKeys < rk[1][i] && tile * kTileKeys + kTileKeys > rk[0][i]) b |= 1u << i;
    return b;
  };
  auto next_step = [&](int& tile, int& row) {  // the step after (tile, row); tile > t1: none
    unsigned left;  // the rows of `tile` after `row`
    if (row < 0) {
      if (++tile < ts) return;
      left = tile <= t1 ? holders(tile) : 0u;
    } else {
      left = holders(tile) & ~((2u << row) - 1u);  // row < nr <= ROWS
    }
    while (!left && ++tile <= t1) left = holders(tile);
    row = left ? __ffs(int(left)) - 1 : 0;
  };
  auto load_step = [&](int tile, int buf, int row) {  // a row's step: its keys alone; a shared one: the block's
    load(tile, buf, row, row >= 0 ? rk[0][row] : lo, row >= 0 ? rk[1][row] : hi);
  };
  int tile = t0 - 1, row = -1;  // the step that runs next
  next_step(tile, row);
  int ltile = tile, lrow = row;  // the step whose copies start next
  auto load_next = [&](int buf) {  // its copies into buf, one commit group a step (an empty one past the last)
    if (ltile <= t1) {
      load_step(ltile, buf, lrow);
      next_step(ltile, lrow);
    } else {
      cp_async_commit();
    }
  };
#pragma unroll
  for (int s = 0; s < NS - 1; ++s) load_next(s);
  for (int n = 0; tile <= t1; ++n) {
    const int buf = n % NS;
    load_next((n + NS - 1) % NS);  // the buffers step n - 1 read
    cp_async_wait<NS - 1>();       // step n's group done, the NS - 1 after it in flight
    __syncthreads();
    if constexpr (SCALED) {
      convert(buf);
      __syncthreads();
    }
    // the warp's rows' keys in the tile (warps past the rows only load and convert)
    const bool takes = row < 0 ? wks < wke && tile * kTileKeys < wke && tile * kTileKeys + kTileKeys > wks
                               : row >= ws0 && row < ws1;
    if (takes) step(tile, SCALED ? 0 : buf, buf, row);
    __syncthreads();  // buf is reloaded at the next step (FP8/NVFP4: the binary16 tiles too)
    next_step(tile, row);
  }
  if (sw.state && orig_ke > sw.k_hi) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (!cok[j]) continue;
      float* hp = sw.state + (size_t(r0 + cslot[j]) * nh + kvh * G + chead[j]) * kSplitStateFloats(HD);
      if (g == 0) {
        hp[0] = m[j];
        if constexpr (SCALED) reinterpret_cast<int*>(hp)[1] = ve[j];
      }
      hp[2 + g] = l[j];
#pragma unroll
      for (int mt = 0; mt < KS; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) hp[10 + 16 * mt + g + 8 * h] = o[mt][2 * h + j];
    }
    return;
  }
  // the columns' p sums over the 8 lanes that hold their keys (a fixed tree), then the partials the combine reads
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) l[j] = __fadd_rn(l[j], __shfl_xor_sync(0xffffffffu, l[j], x));
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    if (!cok[j] || !((need >> cslot[j]) & 1u)) continue;  // cok: cslot[j] < nr
    float* pr = part + out_of(cslot[j], chead[j]);
    if (g == 0) {
      pr[0] = m[j];
      pr[1] = l[j];
    }
    // the output's scale back: 2^-14, or 2^(E - 14) with FP8/NVFP4 caches (exact), plus +0: a zero output is +0 whatever
    // no-op steps its column took (the MMA's sign of a zero sum is the hardware's; every other value is the product)
    const float back = SCALED && ve[j] != INT_MIN ? ldexpf(1.f, ve[j] - kQueryTop) : 1.f / kPScale;
#pragma unroll
    for (int mt = 0; mt < KS; ++mt)
#pragma unroll
      for (int h = 0; h < 2; ++h) pr[2 + 16 * mt + g + 8 * h] = __fmaf_rn(o[mt][2 * h + j], back, 0.f);
  }
#ifdef __CUDA_ARCH__
  }
#endif
}
template <int HD, int NP, kv_storage::KvFormat F, bool Q8, int MAX_WARPS, int MIN_BLKS, int STAGES, int ROWS>
__global__ void __launch_bounds__(32 * MAX_WARPS, MIN_BLKS) k_attention_rows_mma(
    const float* q, KvRef kv, int nh, int nkv, int rows, int rows_per_block, int causal, int extra, float scale,
    const DevParams* P, float* __restrict__ part, int pos_add, int from, const TreeRows* __restrict__ tree,
    int q_e4m3, SplitWindow sw = {}, int window = 0) {
  attention_rows_mma_block<HD, NP, F, Q8, MAX_WARPS, MIN_BLKS, STAGES, ROWS>(
      q, kv, nh, nkv, rows, rows_per_block, causal, extra, scale, P, part, pos_add, from, tree, q_e4m3, sw, window,
      int(blockIdx.x) * rows_per_block);
}
// attention_rows_mma_seqs: grid (the sequences' row blocks, nkv, splits), the default configuration's kernel; a block
// is k_attention_rows_mma's for its rows of the launch's (q and the partials: the launch's rows) on their sequence: its
// cache, and its positions P->position + the launch's pos_add + r - first.
template <int HD, int NP, kv_storage::KvFormat F, bool Q8>
__global__ void __launch_bounds__(32 * kMaxWarps, kAttentionRowsDefault.min_blocks) k_attention_rows_mma_seqs(
    const __grid_constant__ AttnSeqs t, const float* q, int nh, int nkv, int rows_per_block, float scale,
    float* __restrict__ part, int from, int q_e4m3, int window) {
  int r0;
  const int i = t.of_block(rows_per_block, blockIdx.x, &r0);
  attention_rows_mma_block<HD, NP, F, Q8, kMaxWarps, kAttentionRowsDefault.min_blocks, kAttentionRowsDefault.stages,
                           kAttentionRowsDefault.rows>(
      q, t.kv(i), nh, nkv, t.e[i].first + t.e[i].rows, rows_per_block, 1, 0, scale, t.e[i].P, part, t.shift(i), from,
      nullptr, q_e4m3, SplitWindow{}, window, r0);
}

// The kernel for np parts of q (one past head dim 256).  A function of its own, not a lambda in the launcher: MSVC
// does not resolve these template-ids inside a lambda nested in launch_rows_mma_cfg's generic one.
template <int HD, kv_storage::KvFormat F, bool Q8, int MAX_WARPS, int MIN_BLKS, int STAGES, int ROWS>
auto rows_mma_of_parts(int np) {
  if constexpr (HD <= 256)
    return np == 1   ? k_attention_rows_mma<HD, 1, F, Q8, MAX_WARPS, MIN_BLKS, STAGES, ROWS>
           : np == 2 ? k_attention_rows_mma<HD, 2, F, Q8, MAX_WARPS, MIN_BLKS, STAGES, ROWS>
                     : k_attention_rows_mma<HD, 3, F, Q8, MAX_WARPS, MIN_BLKS, STAGES, ROWS>;
  else
    return k_attention_rows_mma<HD, 1, F, Q8, MAX_WARPS, MIN_BLKS, STAGES, ROWS>;
}
// rows_mma_of_parts for the kernel of several sequences' rows.
template <int HD, kv_storage::KvFormat F, bool Q8>
auto rows_mma_seqs_of_parts(int np) {
  if constexpr (HD <= 256)
    return np == 1   ? k_attention_rows_mma_seqs<HD, 1, F, Q8>
           : np == 2 ? k_attention_rows_mma_seqs<HD, 2, F, Q8>
                     : k_attention_rows_mma_seqs<HD, 3, F, Q8>;
  else
    return k_attention_rows_mma_seqs<HD, 1, F, Q8>;
}

// How a launch's q goes into the tensor cores.
// parts: one binary16 part by default at every head dim (matching k_flash_prefill and llama.cpp's fattn-mma-f16,
// backed by Gate 5 KL measurements in docs/design/numerics.md); rows_attention_parts=2|3 selects multi-part Ozaki
// splitting for HD <= 256.  Head dim 512 (Gemma 4's global layers): one, always (a lane's output is 128 floats there;
// three parts of q would not fit its registers beside them).
// asked_q8, q8: q as e4m3 over FP8 caches where asked: on FP8 tensor cores where their sums are float32's (fp8_mma),
// else the same e4m3 query vector on the binary16 ones.
struct RowsMmaForm {
  int parts;
  bool asked_q8, q8;
};
template <int HD, kv_storage::KvFormat F>
RowsMmaForm rows_mma_form(const KernelOptions& opt) {
  const int asked = opt.rows_mma_parts;
  const bool asked_q8 = F == kv_storage::KvFormat::fp8 && opt.rows_mma_q8;
  return {HD > 256 ? 1 : asked ? asked : 1, asked_q8, asked_q8 && opt.fp8_mma};
}

// The warps a block of `rows` rows runs, of its kernel's MAX_WARPS: a sequence's own launch (launch_rows_mma_cfg) and
// the one launch of several sequences' rows (launch_rows_mma_seqs) both take them here.
// A warp's 8 columns take the block's (row, query head) pairs in order, so a block's rows' columns fill as many
// warps as a warp a row's where G is a multiple of 8, fewer elsewhere (G = 4: 4 for 8 rows, not 8).  A block runs
// more, the ones past its rows' columns loading (and converting) the key tiles with the others: the same bits.  FP8 /
// NVFP4: at least kFp8Warps (a row alone in a warp of its own left the SMs idle: one row at 63K tokens on the 5070 Ti
// ran 4% slower than the float32 kernel).  binary16: at least kLoadWarps, as a split's tiles follow one another and
// a warp alone spends more of a step copying the next tile than computing its own (one row over a window of 512
// keys, 8 query heads on a KV head of 256 dims, RTX 5080, cuda_bench attn with FLYX_BENCH_WINDOW=512: 25 us a layer
// with one warp, 13 with eight).
template <kv_storage::KvFormat F, int MAX_WARPS>
int rows_mma_warps(int rows, int G) {
  constexpr bool SCALED = F != kv_storage::KvFormat::binary16;
  return std::max(std::min(SCALED ? kFp8Warps : kLoadWarps, MAX_WARPS), ceil_div(rows * G, 8));
}

// The configuration named for a launch of `rows` rows of a cache of format f at head dim hd: the option's
// (rows_attention_cfg), else the rule of the GPU's own table's [[attention_rows]], for FP8 and NVFP4 caches whose KV
// heads' query heads fill one or two warps; the default elsewhere.  A launch runs it where the loaded code holds it
// (launch_rows_mma_named), else the default.  The same bits either way: a row gets them whatever rows share its block.
AttentionRowsConfig rows_mma_config(kv_storage::KvFormat f, int hd, int nh, int nkv, int rows, const Launch& L) {
  const int wr = attention_rows_warps_per_row(nh, nkv);
  if (f == kv_storage::KvFormat::binary16 || (wr != 1 && wr != 2)) return kAttentionRowsDefault;
  const int forced = opts(L).rows_mma_cfg;
  return forced >= 0 ? attention_rows_cfg_of(forced) : attention_rows_config(own_table(opts(L)), rows, f, wr, hd);
}
// Whether a launch of `rows` rows runs a named configuration, not the default: rows_mma_config's where the loaded
// code holds it (launch_rows_mma_named's test, as attention_rows_cfg_compiled asks it of a configuration by its
// index).  The one launch of several sequences' rows runs the default, and takes the sequences whose own launches
// run it too (attention_rows_mma_seqs_takes).
bool rows_mma_runs_named(kv_storage::KvFormat f, int hd, int nh, int nkv, int rows, const Launch& L) {
  const AttentionRowsConfig cfg = rows_mma_config(f, hd, nh, nkv, rows, L);
  for (int i = 0; i < kAttentionRowsConfigCount; ++i)
    if (cfg == kAttentionRowsConfigs[i]) return attention_rows_cfg_compiled(i + 1, f, hd);
  return false;
}

template <int HD, kv_storage::KvFormat F, int MAX_WARPS, int MIN_BLKS, int STAGES, int ROWS>
void launch_rows_mma_cfg(const float* q, KvRef kv, int nh, int nkv, int rows, bool causal, int extra, float scale,
                         const DevParams* P, float* partial, int splits, const Launch& L, int pos_add, int from,
                         const TreeRows* tree, const SplitWindow& sw, int window) {
  constexpr bool FP8 = F == kv_storage::KvFormat::fp8;
  // ROWS rows a block where G divides into a warp's columns (as many as MAX_WARPS warps' columns hold), else
  // min(ROWS, MAX_WARPS / WR) rows a block so nr never exceeds ROWS (e.g. MAX_WARPS = 16, WR = 2 -> 8 rows a block).
  const int G = nh / nkv, WR = (G + 7) / 8;
  const int rows_per_block = sw.state ? 1 : std::min(ROWS, WR == 1 ? 8 * MAX_WARPS / G : MAX_WARPS / WR);
  const int blocks = ceil_div(rows, rows_per_block);
  const int warps = rows_mma_warps<F, MAX_WARPS>(std::min(rows, rows_per_block), G);
  const RowsMmaForm form = rows_mma_form<HD, F>(opts(L));
  auto pick = [&](auto q8_tag) {
    constexpr bool Q8 = decltype(q8_tag)::value;
    constexpr size_t smem = rows_mma_smem<HD, F, Q8, STAGES>();
    const auto of_parts = &rows_mma_of_parts<HD, F, Q8, MAX_WARPS, MIN_BLKS, STAGES, ROWS>;
    if constexpr (smem > 48 * 1024) {  // past the default dynamic limit (head dim 512; FP8 staging of 4 tiles)
      static const bool attr = set_dynamic_smem(of_parts(1), smem) && (HD > 256 || (set_dynamic_smem(of_parts(2), smem) &&
                                                                                   set_dynamic_smem(of_parts(3), smem)));
      (void)attr;
    }
    launch_dependent_smem(of_parts(form.parts), dim3(blocks, nkv, splits), dim3(32 * warps), smem, L, q, kv, nh, nkv,
                          rows, rows_per_block, int(causal), extra, scale, P, partial, pos_add, from, tree,
                          int(form.asked_q8 && !Q8), sw, window);
  };
  if constexpr (FP8) {
    if (form.q8) return pick(std::true_type{});
  }
  pick(std::false_type{});
}

// The sequences' rows on the default configuration, which each sequence's own launch runs too
// (attention_rows_mma_seqs_takes): a sequence's blocks hold the rows its own launch's hold, and run the warps
// rows_mma_warps gives the launch's most rows of a sequence.  A sequence of that many rows runs the warps of its own
// launch; one of fewer rows as many or more, the ones past its rows' columns loading (binary16 caches: kLoadWarps in
// either launch, all the default kernel has).
template <int HD, kv_storage::KvFormat F>
void launch_rows_mma_seqs(const AttnSeqs& t, const float* q, int nh, int nkv, float scale, float* partial, int splits,
                          const Launch& L, int from, int window) {
  constexpr bool FP8 = F == kv_storage::KvFormat::fp8;
  // launch_rows_mma_cfg's rows a block of the default configuration
  const int G = nh / nkv, WR = (G + 7) / 8;
  const int rows_per_block = std::min(kAttentionRowsDefault.rows, WR == 1 ? 8 * kMaxWarps / G : kMaxWarps / WR);
  const int warps = rows_mma_warps<F, kMaxWarps>(std::min(t.most(), rows_per_block), G);
  const RowsMmaForm form = rows_mma_form<HD, F>(opts(L));
  auto pick = [&](auto q8_tag) {
    constexpr bool Q8 = decltype(q8_tag)::value;
    constexpr size_t smem = rows_mma_smem<HD, F, Q8, kAttentionRowsDefault.stages>();
    const auto of_parts = &rows_mma_seqs_of_parts<HD, F, Q8>;
    if constexpr (smem > 48 * 1024) {  // past the default dynamic limit (head dim 512)
      static const bool attr =
          set_dynamic_smem(of_parts(1), smem) &&
          (HD > 256 || (set_dynamic_smem(of_parts(2), smem) && set_dynamic_smem(of_parts(3), smem)));
      (void)attr;
    }
    launch_dependent_smem(of_parts(form.parts), dim3(t.blocks(rows_per_block), nkv, splits), dim3(32 * warps), smem, L,
                          t, q, nh, nkv, rows_per_block, scale, partial, from, int(form.asked_q8 && !Q8), window);
  };
  if constexpr (FP8) {
    if (form.q8) return pick(std::true_type{});
  }
  pick(std::false_type{});
}

template <int HD>
void launch_rows_mma_seqs(const AttnSeqs& t, const float* q, int nh, int nkv, float scale, float* partial, int splits,
                          const Launch& L, int from, int window) {
  const KvRef kv = t.kv(0);  // the sequences' caches are of one format (AttnSeqs)
  if (kv.nvfp4())
    launch_rows_mma_seqs<HD, kv_storage::KvFormat::nvfp4>(t, q, nh, nkv, scale, partial, splits, L, from, window);
  else if (kv.fp8())
    launch_rows_mma_seqs<HD, kv_storage::KvFormat::fp8>(t, q, nh, nkv, scale, partial, splits, L, from, window);
  else
    launch_rows_mma_seqs<HD, kv_storage::KvFormat::binary16>(t, q, nh, nkv, scale, partial, splits, L, from, window);
}

// The configuration `cfg` names (one of kAttentionRowsConfigs) where the loaded code holds it: true, launched.
template <int HD, kv_storage::KvFormat F, size_t... I>
bool launch_rows_mma_named(const AttentionRowsConfig& cfg, std::index_sequence<I...>, const float* q, KvRef kv, int nh,
                           int nkv, int rows, bool causal, int extra, float scale, const DevParams* P, float* partial,
                           int splits, const Launch& L, int pos_add, int from, const TreeRows* tree,
                           const SplitWindow& sw, int window) {
  const int cc = compiled_arch();
  const int wr = (nh / nkv + 7) / 8;
  const bool q8 = (F == kv_storage::KvFormat::fp8) && opts(L).rows_mma_q8 && opts(L).fp8_mma;
  auto take = [&](auto i) -> bool {
    constexpr AttentionRowsConfig c = kAttentionRowsConfigs[decltype(i)::value];
    if constexpr (c.max_warps > 8 && HD > 128) {
      return false;
    } else {
      if (!(cfg == c) || wr > c.max_warps) return false;
      const bool compiled =
          q8 ? rows_mma_compiled<F, HD, true, c.max_warps, c.min_blocks, c.stages, c.rows>(cc)
             : rows_mma_compiled<F, HD, false, c.max_warps, c.min_blocks, c.stages, c.rows>(cc);
      if (!compiled) return false;
      launch_rows_mma_cfg<HD, F, c.max_warps, c.min_blocks, c.stages, c.rows>(
          q, kv, nh, nkv, rows, causal, extra, scale, P, partial, splits, L, pos_add, from, tree, sw, window);
      return true;
    }
  };
  return (take(std::integral_constant<size_t, I>{}) || ...);
}

template <int HD, kv_storage::KvFormat F>
void launch_rows_mma(const float* q, KvRef kv, int nh, int nkv, int rows, bool causal, int extra, float scale,
                     const DevParams* P, float* partial, int splits, const Launch& L, int pos_add, int from,
                     const TreeRows* tree, const SplitWindow& sw, int window) {
  if constexpr (F != kv_storage::KvFormat::binary16) {
    if (!sw.state) {
      // Explicit measurement override (rows_attention_cfg) or the GPU's own table's [[attention_rows]] rule
      // (rows_mma_config) where the loaded code holds it: every configuration gives a row the same bits as the
      // default's.
      const AttentionRowsConfig cfg = rows_mma_config(F, HD, nh, nkv, rows, L);
      if (!(cfg == kAttentionRowsDefault) &&
          launch_rows_mma_named<HD, F>(cfg, std::make_index_sequence<std::size(kAttentionRowsConfigs)>{}, q, kv, nh,
                                       nkv, rows, causal, extra, scale, P, partial, splits, L, pos_add, from, tree, sw,
                                       window))
        return;
    }
  }
  constexpr AttentionRowsConfig d = kAttentionRowsDefault;
  launch_rows_mma_cfg<HD, F, d.max_warps, d.min_blocks, d.stages, d.rows>(q, kv, nh, nkv, rows, causal, extra, scale,
                                                                          P, partial, splits, L, pos_add, from, tree,
                                                                          sw, window);
}

template <int HD>
void launch_rows_mma(const float* q, KvRef kv, int nh, int nkv, int rows, bool causal, int extra, float scale,
                     const DevParams* P, float* partial, int splits, const Launch& L, int pos_add, int from,
                     const TreeRows* tree, const SplitWindow& sw, int window) {
  if (kv.nvfp4())
    launch_rows_mma<HD, kv_storage::KvFormat::nvfp4>(q, kv, nh, nkv, rows, causal, extra, scale, P, partial, splits, L,
                                                     pos_add, from, tree, sw, window);
  else if (kv.fp8())
    launch_rows_mma<HD, kv_storage::KvFormat::fp8>(q, kv, nh, nkv, rows, causal, extra, scale, P, partial, splits, L,
                                                   pos_add, from, tree, sw, window);
  else
    launch_rows_mma<HD, kv_storage::KvFormat::binary16>(q, kv, nh, nkv, rows, causal, extra, scale, P, partial, splits,
                                                        L, pos_add, from, tree, sw, window);
}

}  // namespace

bool attention_rows_mma_takes(const KvRef& kv, int nh, int nkv, int hd, int window) {
  if (nkv <= 0 || nh % nkv != 0 || nh / nkv > 8 * kMaxWarps) return false;
  if (window > 0 && kv.ring > 0 && (kv.sink > 0 || kv.ring_pad > 0)) return false;
  // 512, Gemma 4's global layers: binary16 caches
  return hd == 32 || hd == 64 || hd == 128 || hd == 256 || (hd == 512 && !kv.scaled());
}

bool attention_rows_mma_seqs_takes(const AttnSeqs& seqs, int nh, int nkv, int hd, int window, const Launch& L) {
  for (int i = 0; i < kRoundSeqs; ++i) {
    if (!seqs.e[i].rows) continue;
    const KvRef kv = seqs.kv(i);
    if (!attention_rows_mma_takes(kv, nh, nkv, hd, window)) return false;
    // (the sequence's own launch: the option or the GPU's table decides its configuration)
    if (rows_mma_runs_named(kv.format(), hd, nh, nkv, seqs.e[i].rows, L)) return false;
  }
  return true;
}

bool attention_rows_mma(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, bool causal, int extra,
                        float scale, const DevParams* P, float* partial, int splits, const Launch& L, int pos_add,
                        int from, const TreeRows* tree, const SplitWindow& sw, int window) {
  if (!attention_rows_mma_takes(kv, nh, nkv, hd, window)) return false;
  switch (hd) {
  case 32: launch_rows_mma<32>(q, kv, nh, nkv, rows, causal, extra, scale, P, partial, splits, L, pos_add, from, tree, sw, window);
    break;
  case 64: launch_rows_mma<64>(q, kv, nh, nkv, rows, causal, extra, scale, P, partial, splits, L, pos_add, from, tree, sw, window);
    break;
  case 128: launch_rows_mma<128>(q, kv, nh, nkv, rows, causal, extra, scale, P, partial, splits, L, pos_add, from, tree, sw, window);
    break;
  case 256: launch_rows_mma<256>(q, kv, nh, nkv, rows, causal, extra, scale, P, partial, splits, L, pos_add, from, tree, sw, window);
    break;
  case 512:  // the rows of `from` keys or more (attention_rows_mma_from)
    launch_rows_mma<512, kv_storage::KvFormat::binary16>(q, kv, nh, nkv, rows, causal, extra, scale, P, partial, splits,
                                                         L, pos_add, from, tree, sw, window);
    break;
  default: return false;
  }
  return true;
}

bool attention_rows_mma_seqs(const AttnSeqs& seqs, const float* q, int nh, int nkv, int hd, float scale,
                             float* partial, int splits, const Launch& L, int from, int window) {
  if (!attention_rows_mma_seqs_takes(seqs, nh, nkv, hd, window, L)) return false;
  switch (hd) {
  case 32: launch_rows_mma_seqs<32>(seqs, q, nh, nkv, scale, partial, splits, L, from, window); break;
  case 64: launch_rows_mma_seqs<64>(seqs, q, nh, nkv, scale, partial, splits, L, from, window); break;
  case 128: launch_rows_mma_seqs<128>(seqs, q, nh, nkv, scale, partial, splits, L, from, window); break;
  case 256: launch_rows_mma_seqs<256>(seqs, q, nh, nkv, scale, partial, splits, L, from, window); break;
  case 512:
    launch_rows_mma_seqs<512, kv_storage::KvFormat::binary16>(seqs, q, nh, nkv, scale, partial, splits, L, from,
                                                              window);
    break;
  default: return false;
  }
  return true;
}

const char* attention_rows_cfg_name(int cfg) {
  if (cfg == 0) return "default";
  if (cfg >= 1 && cfg <= kAttentionRowsConfigCount) return kAttentionRowsConfigNames[cfg - 1];
  return "auto";
}

int attention_rows_cfg_index(const char* name) {
  if (!name) return -2;
  if (std::strcmp(name, "auto") == 0) return -1;
  if (std::strcmp(name, "default") == 0) return 0;
  for (int i = 0; i < kAttentionRowsConfigCount; ++i)
    if (std::strcmp(name, kAttentionRowsConfigNames[i]) == 0) return i + 1;
  return -2;
}

bool attention_rows_cfg_compiled(int cfg, kv_storage::KvFormat fmt, int hd) {
  return attention_rows_cfg_compiled_for(cfg, fmt, hd, compiled_arch(), FLYX_TUNE_CANDIDATES != 0);
}

bool attention_rows_cfg_compiled(int cfg) {
  return attention_rows_cfg_compiled_all(cfg, compiled_arch(), FLYX_TUNE_CANDIDATES != 0);
}

}  // namespace flyx::cuda
