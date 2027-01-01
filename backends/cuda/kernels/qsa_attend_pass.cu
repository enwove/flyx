// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt pass's sparse attention (QSA) on the tensor cores: a row a block, or the rows at 8 adjacent positions on the
// union of their keys.

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/qsa.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/qsa_attend.cuh"
#include "backends/cuda/kernels/split_rows.cuh"

namespace flyx::cuda {
namespace {

template <int HD, kv_storage::KvFormat F>
__host__ __device__ constexpr size_t qsa_prefill_tc_unit_bytes() {
  constexpr int KT = 16;
  constexpr int LD = HD + 8;
  constexpr size_t kTileBytes = size_t(KT) * LD * sizeof(kv16);
  if constexpr (F == kv_storage::KvFormat::binary16) {
    return 2 * kTileBytes;
  } else if constexpr (F == kv_storage::KvFormat::fp8) {
    constexpr size_t kFp8Bytes = size_t(KT) * HD;
    return kTileBytes + 2 * kFp8Bytes + 2 * KT * sizeof(float) + 16;
  } else {
    constexpr size_t kRawBytes = size_t(KT) * (HD / 2);
    constexpr size_t kRbsStride = (HD / 16 < 4) ? 4 : (HD / 16);
    constexpr size_t kRbsBytes = size_t(KT) * kRbsStride;
    return kTileBytes + 2 * kRawBytes + 2 * kRbsBytes + 2 * KT * sizeof(float) + 16;
  }
}

// Prefill / wide GQA Tensor Core selected attention (mma.m16n8k16 with cp.async ping-pong K/V prefetch).
// Supports HD in {32, 64, 128, 256}, FP16, FP8, and NVFP4 KV, cells found as QsaRow::cell says (kv, or far).
// Grid (n, nkv * blocks a KV head): a launch's blocks run one KV head's rows after another's, so the KV head's
// cells stay in L2 while its rows read them.
// When G <= 8 and HD <= 64 (SPLIT_WARPS == 2; HD 128 and 256 take k_qsa_attend_prefill_tc_cols): 2 warps split
// `count` in 16-key tiles (even/odd tiles), each with its own ping-pong K/V shared memory (zero __syncthreads inside
// the main loop), merging deterministically at the end.
// When G > 8 (SPLIT_WARPS == 1, HT warps = ceil(G/8) <= 4): HT warps share a single ping-pong K/V tile so K and V
// are read ONCE for all G query heads (e.g. 12x or 16x reuse).
template <int HD, kv_storage::KvFormat F, int SPLIT_WARPS>
__global__ void k_qsa_attend_prefill_tc(SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q,
                                        KvRef kv, const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv,
                                        const float* __restrict__ gate, int ld, float* __restrict__ out, int first,
                                        const DevParams* p, QsaExactWindow ew) {
  using kv_storage::KvFormat;
  constexpr bool FP8 = F == KvFormat::fp8;
  constexpr bool NV = F == KvFormat::nvfp4;
  constexpr bool SCALED = F != KvFormat::binary16;
  constexpr int KT = 16;
  constexpr int KS = HD / 16;
  constexpr int LD = HD + 8;

  const int G = nh / nkv;
  const int HT = (G + 7) / 8;
  const int kvh = (SPLIT_WARPS == 2 || HT <= 4) ? int(blockIdx.y) : int(blockIdx.y) / HT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g_lane = lane >> 2, t_lane = lane & 3;
  const int head_tile = (SPLIT_WARPS == 2) ? 0 : (HT <= 4 ? warp : int(blockIdx.y) % HT);
  const int h_base = head_tile * 8;

  const QsaRow row(ix, ew, p->position, nullptr, first, blockIdx.x, group_to_slot != nullptr);
  const int r = row.r, count = row.count;
  const int n_tiles = (count + KT - 1) / KT;

  // This warp's <= 8 query heads as MMA B fragments, scaled by 2^shift.
  uint32_t bq[KS][1][2];
  float cs[2];
  bool cok[2];
  {
    float x[KS][4];
    const bool ok = h_base + g_lane < G;
    const float top = qsa_query(q + (size_t(r) * nh + kvh * G + (ok ? h_base + g_lane : 0)) * HD, ok, t_lane, x);
    const int shift = qsa_query_shift(top);
    qsa_query_fragments(x, shift, bq);
    qsa_head_scales(h_base, G, t_lane, shift, rsqrtf(float(HD)), cok, cs);
  }

  // Shared memory layout:
  // FP16:  per-group-of-warps 2 ping-pong tiles of [16][LD] kv16 (each tile 8.45 KB at HD=256).
  // FP8:   per-group-of-warps 2 raw byte buffers [16][HD] + 2 scale buffers [16] + 1 kv16 tile [16][LD].
  // NVFP4: per-group-of-warps 2 code buffers [16][HD/2] + 2 block-scale buffers [16][kRbsStride] + 2 scale buffers [16] + 1 kv16 tile.
  extern __shared__ float4 sm_f4[];
  unsigned char* sm_raw = reinterpret_cast<unsigned char*>(sm_f4);
  constexpr size_t kTileBytes = size_t(KT) * LD * sizeof(kv16);
  constexpr size_t kRawBytes = NV ? (size_t(KT) * (HD / 2)) : (size_t(KT) * HD);
  constexpr int kRbsStride = (HD / 16 < 4) ? 4 : (HD / 16);
  constexpr size_t kRbsBytes = NV ? (size_t(KT) * kRbsStride) : 0;
  constexpr size_t kUnitBytes = qsa_prefill_tc_unit_bytes<HD, F>();
  static_assert(kUnitBytes % 16 == 0, "16-byte aligned unit shared memory");
  unsigned char* my_sm = sm_raw + (SPLIT_WARPS == 2 ? size_t(warp) * kUnitBytes : 0);

  kv16(*Tile0)[LD] = reinterpret_cast<kv16(*)[LD]>(my_sm);
  kv16(*Tile1)[LD] = reinterpret_cast<kv16(*)[LD]>(my_sm + (SCALED ? 0 : kTileBytes));
  [[maybe_unused]] uint8_t(*Rb_fp8)[KT][HD] = reinterpret_cast<uint8_t(*)[KT][HD]>(my_sm + kTileBytes);
  [[maybe_unused]] uint8_t(*Rb_nv)[KT][HD / 2] = reinterpret_cast<uint8_t(*)[KT][HD / 2]>(my_sm + kTileBytes);
  [[maybe_unused]] uint8_t(*Rbs)[KT][kRbsStride] =
      reinterpret_cast<uint8_t(*)[KT][kRbsStride]>(my_sm + kTileBytes + 2 * kRawBytes);
  float(*Sc)[KT] = reinterpret_cast<float(*)[KT]>(my_sm + kTileBytes + 2 * kRawBytes + 2 * kRbsBytes);

  const int loader_tid = (SPLIT_WARPS == 2) ? lane : int(threadIdx.x);
  const int loader_n = (SPLIT_WARPS == 2) ? 32 : int(blockDim.x);

  // Lanes 0..15 each keep one cell for both K and V. A masked key keeps slot zero.
  static_assert(HD == 32 || HD % 64 == 0, "a tile's chunk shuffles use whole warps");
  auto resolve_tile_slot = [&](int tile) {
    const int k_me = tile * KT + lane;
    return lane < KT && k_me < count ? row.cell(ix, selected, group_to_slot, kv, k_me, nullptr) : 0;
  };

  // Tile `tile`'s K or V into buffer `buf`, with the FP8 and NVFP4 scales (slot: lane j's, the cell of key j).
  const QsaCells cells{kv, far, nkv, kvh};
  auto issue_load_kv = [&](int tile, int slot, bool is_v, int buf) {
    const int held = count - tile * KT;
    // Where a key has one item its lane holds the cell; where it has more, the items are whole warps', which shuffle.
    auto each = [&](auto items, auto send) {
      constexpr int N = decltype(items)::value;
      for (int i = loader_tid; i < KT * N; i += loader_n) {
        const int key = i / N;
        send(key, i % N, N == 1 ? slot : __shfl_sync(0xffffffffu, slot, key), key < held);
      }
    };
    constexpr int WIDE = NV ? 32 : FP8 ? 16 : 8;  // columns a 16-byte chunk
    each(std::integral_constant<int, HD / WIDE>{}, [&](int key, int c, int cell, bool ok) {
      void* to = NV ? static_cast<void*>(&Rb_nv[buf][key][16 * c])
                    : FP8 ? static_cast<void*>(&Rb_fp8[buf][key][16 * c])
                          : static_cast<void*>(&(buf ? Tile1 : Tile0)[key][8 * c]);
      cp_async16(to, cells.values<HD, F>(cell, is_v, c * WIDE), ok);
    });
    if constexpr (NV && HD == 256) {
      each(std::integral_constant<int, 1>{}, [&](int key, int, int cell, bool ok) {
        cp_async16(Rbs[buf][key], cells.blocks<HD>(cell, is_v, 0), ok);
      });
    } else if constexpr (NV) {  // four block scales a word; at HD 32 a head has two: the word that holds them
      each(std::integral_constant<int, (HD > 64 ? HD / 64 : 1)>{}, [&](int key, int w, int cell, bool ok) {
        const uintptr_t at = reinterpret_cast<uintptr_t>(cells.blocks<HD>(cell, is_v, 64 * w));
        cp_async4(&Rbs[buf][key][4 * w], reinterpret_cast<const void*>(at & ~uintptr_t(3)), ok);
      });
    }
    if constexpr (SCALED) {
      each(std::integral_constant<int, 1>{},
           [&](int key, int, int cell, bool ok) { cp_async4(&Sc[buf][key], cells.scale(cell, is_v), ok); });
    }
    cp_async_commit();
  };

  auto convert_scaled_to_tile = [&](int src_buf) {
    if constexpr (FP8) {
      constexpr int chunks_per_key = HD / 8;
      for (int i = loader_tid; i < KT * chunks_per_key; i += loader_n) {
        const int j = i / chunks_per_key, c = (i % chunks_per_key) * 8;
        const uint2 w = *reinterpret_cast<const uint2*>(&Rb_fp8[src_buf][j][c]);
        uint32_t hw[4];
        e4m3x4_to_f16bits(w.x, hw);
        e4m3x4_to_f16bits(w.y, hw + 2);
        *reinterpret_cast<uint4*>(&Tile0[j][c]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
      }
    } else if constexpr (NV) {
      constexpr int blocks_per_key = HD / 16;
      const int bs_off = (HD == 32) ? ((kvh & 1) * 2) : 0;
      for (int i = loader_tid; i < KT * blocks_per_key; i += loader_n) {
        const int j = i / blocks_per_key, b = i % blocks_per_key, c = b * 16;
        const uint2 cw = *reinterpret_cast<const uint2*>(&Rb_nv[src_buf][j][b * 8]);
        const __half2 sv = e4m3_to_f16x2(Rbs[src_buf][j][bs_off + b]);
        uint32_t h0[4], h1[4];
        e2m1x8_to_f16x8(cw.x, h0);
        e2m1x8_to_f16x8(cw.y, h1);
        *reinterpret_cast<uint4*>(&Tile0[j][c]) =
            make_uint4(hmul2_bits(h0[0], sv), hmul2_bits(h0[1], sv), hmul2_bits(h0[2], sv), hmul2_bits(h0[3], sv));
        *reinterpret_cast<uint4*>(&Tile0[j][c + 8]) =
            make_uint4(hmul2_bits(h1[0], sv), hmul2_bits(h1[1], sv), hmul2_bits(h1[2], sv), hmul2_bits(h1[3], sv));
      }
    }
  };

  auto sync_loader = [&]() {
    if constexpr (SPLIT_WARPS == 2) __syncwarp();
    else __syncthreads();
  };

  float o[KS][4];
#pragma unroll
  for (int mt = 0; mt < KS; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  int ve = INT_MIN;

  const int tile_start = (SPLIT_WARPS == 2) ? warp : 0;
  const int tile_step = (SPLIT_WARPS == 2) ? 2 : 1;

  if (tile_start < n_tiles) {
    int slot = resolve_tile_slot(tile_start);
    issue_load_kv(tile_start, slot, false, 0);  // prefetch K of first tile into buf 0
    for (int tile = tile_start; tile < n_tiles; tile += tile_step) {
      // Prefetch V of current tile into buf 1 while waiting for K in buf 0.
      issue_load_kv(tile, slot, true, 1);
      cp_async_wait<1>();
      sync_loader();
      if constexpr (SCALED) {
        convert_scaled_to_tile(0);
        sync_loader();
      }

      // S^T = K @ Q^T
      float sp[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        uint32_t a[4];
        ldmatrix_x4(a, &Tile0[lane & 15][16 * ks + (lane >> 4) * 8]);
        mma_f16(sp, a, bq[ks][0]);
      }

      float ksc[2] = {1.f, 1.f};
      if constexpr (SCALED) {
        ksc[0] = Sc[0][g_lane];
        ksc[1] = Sc[0][g_lane + 8];
      }
      QsaProbabilities<SCALED> probs;
      probs.update(sp, g_lane, tile * KT, count, cok, cs, ksc, m, l);

      // Wait for V in buf 1 while prefetching K of next tile into buf 0.
      sync_loader();  // ensure K reads from Tile0 / Rb[0] finished before overwriting buf 0
      const int next_tile = tile + tile_step;
      if (next_tile < n_tiles) {
        slot = resolve_tile_slot(next_tile);
        issue_load_kv(next_tile, slot, false, 0);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      sync_loader();
      if constexpr (SCALED) {
        convert_scaled_to_tile(1);
        sync_loader();
      }

      probs.rescale(g_lane, SCALED ? Sc[1] : nullptr, ve, o);
      uint32_t bp[1][2];
      probs.pack(bp);
      kv16(*Vtile)[LD] = SCALED ? Tile0 : Tile1;
#pragma unroll
      for (int mt = 0; mt < KS; ++mt) {
        uint32_t a[4];
        ldmatrix_x4_t(a, &Vtile[(lane & 7) + ((lane >> 4) << 3)][16 * mt + ((lane >> 3) & 1) * 8]);
        mma_f16(o[mt], a, bp[0]);
      }
      sync_loader();
    }
  }

  qsa_sum_keys(l);
  const float unscale = qsa_unscale<SCALED>(ve);
  if constexpr (SPLIT_WARPS == 2) {
    // Reuse sm_raw for deterministic warp 0 + warp 1 merge: m[8] + l[8] + o[8 * HD] floats (<= 8.26 KB).
    __syncthreads();
    float* merge_m = reinterpret_cast<float*>(sm_raw);
    float* merge_l = merge_m + 8;
    float* merge_o = merge_l + 8;
    if (warp == 1) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (!cok[j]) continue;
        const int hl = 2 * t_lane + j;
        if (g_lane == 0) {
          merge_m[hl] = m[j];
          merge_l[hl] = l[j];
        }
        float* mo = merge_o + hl * HD;
#pragma unroll
        for (int mt = 0; mt < KS; ++mt) {
          mo[16 * mt + g_lane] = o[mt][j] * unscale;
          mo[16 * mt + g_lane + 8] = o[mt][2 + j] * unscale;
        }
      }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        if (!cok[j]) continue;
        const int hl = 2 * t_lane + j;
        const int h = kvh * G + hl;
        const float m0 = m[j], l0 = l[j];
        const float m1 = merge_m[hl], l1 = merge_l[hl];
        const float top = fmaxf(m0, m1);
        const float f0 = m0 == -INFINITY ? 0.f : expf(m0 - top);
        const float f1 = m1 == -INFINITY ? 0.f : expf(m1 - top);
        const float total = l0 * f0 + l1 * f1;
        const float inv = total > 0.f ? 1.f / total : 0.f;
        const float* mo = merge_o + hl * HD;
#pragma unroll
        for (int mt = 0; mt < KS; ++mt) {
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int d = 16 * mt + g_lane + 8 * half;
            const float o0 = o[mt][2 * half + j] * unscale;
            const float o1 = mo[d];
            qsa_put(out, gate, ld, r, size_t(h) * HD + d, nh * HD, (o0 * f0 + o1 * f1) * inv);
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (!cok[j]) continue;
      const int h = kvh * G + h_base + 2 * t_lane + j;
      const float inv = l[j] > 0.f ? (unscale / l[j]) : 0.f;
#pragma unroll
      for (int mt = 0; mt < KS; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int d = 16 * mt + g_lane + 8 * half;
          qsa_put(out, gate, ld, r, size_t(h) * HD + d, nh * HD, o[mt][2 * half + j] * inv);
        }
      }
    }
  }
}

// A prompt pass's rows: grid (n, nkv), a KV head's rows together so its cells stay in L2.
template <int HD, kv_storage::KvFormat F>
__global__ void __launch_bounds__(HD / 2, 8) k_qsa_attend_prefill_tc_cols(
    SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q, KvRef kv,
    const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv, const float* __restrict__ gate, int ld,
    float* __restrict__ out, int first, const DevParams* p, QsaExactWindow ew) {
  qsa_attend_columns<HD, F, 1, false>(ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, nullptr, first,
                                      p, nullptr, ew);
}

// A prompt pass's BlockUnion (HD 256, G <= 8, FP8 K/V, groups of 4, no rounded host store: launch_prefill_tc): a block
// takes the 8 rows at positions 8 b .. 8 b + 7, warp w row w with its <= 8 query heads over all 256 columns.  Adjacent rows select mostly the same groups, so the block walks the ascending union of its rows' groups
// once, copying each union tile's K and V bytes into shared memory a single time for all 8 warps; a warp masks to
// -inf the keys its row did not select.
//
// The union.  A row's groups are ascending (the select emits them in group order; a row that sees no more groups than
// kept takes 0 .. groups - 1).  The block merges them in windows of kQsaUnionWindow group IDs from the smallest group
// not yet taken: each warp marks its row's groups in the window in a shared bitmap (a bit a row), then the block
// compacts the bitmap, in ascending order, into a ring of entries (group, rows reading it).  No hash table, no
// capacity to overflow and no global scratch: a window makes at most 2 * kQsaUnionWindow entries, the ring keeps
// them until their tile's cells are resolved.  The windows run in parallel over the block's threads, so no group's
// merge waits on a load of the group before it.  A row past keep reads a group below `base` through group_to_slot,
// one within keep reads its keys in place (KvRef::slot_of), as QsaRow::cell says; where both kinds share a block
// (one block a pass at most) they read the group as two entries.  The rows' trailing partial groups (at most 10
// consecutive positions over 8 rows) are one last tile, each key kept for exactly the rows whose tail holds it.
//
// Arithmetic.  E4M3 (FP8_MMA, code for sm_90 or later): 32-key tiles (8 groups).  The query is e4m3 with a
// scale a head (its largest |q| maps to 448), the scores mma.m16n8k32 e4m3 x e4m3 -> float32 straight from the
// cache's bytes; P times the keys' V scales is e4m3 with a scale a tile and head (the tile's largest maps to 448),
// O^T += V^T P^T on mma.m16n8k32 straight from the cache's bytes, a tile's sums folded into float32 O as
// o * alpha + sums * scale.  Key 4 t + i of P's B fragment is key (2 t, 2 t + 8, 2 t + 1, 2 t + 9)[i] of the tile (+16
// for the second half) so that movmatrix leaves P's bytes where m16n8k32 takes them, and V's A fragment reads the
// same keys (two byte_perms of ldmatrix.trans words a fragment register pair); A rows g and g + 8 are columns 2 g and
// 2 g + 1 of a 16-column tile, undone at the store.  Without E4M3 (FP8_MMA false, option qsa_union=f16): the same block and union on
// mma.m16n8k16 with 16-key tiles, binary16 Q times 2^sh, K and V converted exactly from e4m3 in registers (K's 16
// columns of a step in the order ldmatrix leaves them, Q's B fragment in the same order), P times the V scales in
// binary16 with a power-of-two scale a tile and head.
//
// A row's tiles, the order of its sums and its probabilities' scales follow the rows beside it.  Contract K holds all
// the same: those rows are the same 8 positions in every pass that has them all, and a model with these layers starts its
// passes and keeps their states at multiples of its GDN's chunk (gdn_chunk_align: 32).  So every prompt pass takes these
// blocks, however few its rows.
constexpr int kQsaUnionRows = 8;  // a block's rows, a warp each
static_assert(kQsaCacheTile % kQsaUnionRows == 0, "a hosted pass's tiles of kQsaCacheTile rows hold whole blocks");
constexpr int kQsaUnionGroup = 4;      // positions a group
constexpr int kQsaUnionWindow = 256;   // group IDs a merge window spans (a bitmap word, two groups, a thread)
constexpr int kQsaUnionRing = 1024;    // union entries kept: a window's 2 * 256 past the tile being resolved
constexpr float kQsaUnionFloor = 1e-30f;  // a largest |value| below it scales as zero (its inverse stays finite)

// 2^x on the SFU (ex2.approx.ftz: relative error near 2^-22, far below the e4m3 rounding of the probabilities it
// feeds; -inf gives 0).  exp2f's range handling costs the union kernel registers it spills at 2 blocks an SM.
__device__ __forceinline__ float qsa_union_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
// A special register read afresh (asm volatile: never merged with an earlier read), so that values the epilogue
// derives from it are not held in registers over the union kernel's loop.
__device__ __forceinline__ int qsa_union_ctaid_y() {
  int v;
  asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(v));
  return v;
}
// A float from global into shared memory through the current cp.async group (no register held while it flies).
__device__ __forceinline__ void qsa_union_cp_async4(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(gmem));
}

// FP8_MMA's code below sm_90 is never launched (qsa_union_e4m3_loaded: sm_89's e4m3 sums are not float32's): a trap
// there.  The binary16 body (FP8_MMA false) is compiled for every code (option qsa_union=f16: qsa_union_form).
// Q8: the output as the out projection's 8-bit inputs (q8: GGML block weights that take them), k_stage_q8's bits from
// the float32 values the plain epilogue stores (a group of 32 columns of a head is columns 2 g, 2 g + 1 of two
// 16-column tiles in the 8 lanes of one t, so its largest magnitude is theirs, shuffled), in place of `out`.
template <int HD, bool FP8_MMA, bool Q8 = false>
__global__ void __launch_bounds__(kQsaUnionRows * 32, 2) k_qsa_attend_prefill_union(
    SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q, KvRef kv,
    const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv, const float* __restrict__ gate, int ld,
    float* __restrict__ out, int first, int n, const DevParams* p, Out q8) {
  static_assert(HD == 256, "BlockUnion prefill: head dim 256");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  if constexpr (FP8_MMA) {
    __trap();
  } else {
#endif
  constexpr bool E4M3 = FP8_MMA;
  constexpr unsigned kAll = 0xffffffffu;
  constexpr int NT = kQsaUnionRows * 32;
  constexpr int KT = E4M3 ? 32 : 16;       // keys a tile
  constexpr int GT = KT / kQsaUnionGroup;  // union entries a tile
  constexpr int MP = KT / 16;              // 16-key score MMAs a K step
  constexpr int CH = HD / 16;              // 16-byte chunks of a key's row; 16-column output tiles
  constexpr int QB = E4M3 ? HD / 32 : HD / 16;  // Q's B fragments (a K step each)
  constexpr int kRingMask = kQsaUnionRing - 1;
  static_assert(kQsaUnionWindow / 2 <= NT, "a thread compacts at most one bitmap word");
  static_assert((kQsaUnionRing & kRingMask) == 0 && kQsaUnionRing >= 2 * kQsaUnionWindow + 2 * GT, "entry ring");
  static_assert(KT * CH % NT == 0 && KT <= 32, "whole copy steps; a tile's keys a lane each");

  // E4M3: the warps' Q^T B fragments live in shared memory (a lane reads back only its own), which keeps the
  // kernel within 128 registers at 2 blocks an SM.  binary16 (never launched: qsa_union_e4m3_loaded) keeps them in
  // registers: its 16 fragments a lane would not fit beside the copies.
  constexpr int QS = E4M3 ? kQsaUnionRows : 1;
  struct Smem {
    // Three rotating copy buffers: tile T's K in kv[(2 T) % 3], its V in kv[(2 T + 1) % 3]; T + 1's K takes T - 1's
    // V buffer (free after the top barrier), T + 1's V takes T's K buffer (free after the middle barrier).
    uint8_t kv[3][KT][HD];              // a tile's bytes: chunk c of key j at chunk c ^ (j & 7)
    uint2 q[QS][E4M3 ? QB : 1][32];     // warp w, K step s, lane: its B fragment
    int uid[kQsaUnionRing];             // entries: group (| INT_MIN: rows reading it in place)
    uint8_t umask[kQsaUnionRing];       //   and the rows reading it
    uint32_t bm[kQsaUnionWindow / 2];   // group g0 + 2 i + h: word i, bits 16 h + w (via the map), 16 h + 8 + w
    int cell[4][KT];                    // a tile's keys: cell (-1 - cell: far's), K and V scales, rows
    float2 kvs[4][KT];
    float2 cs[kQsaUnionRows][4];        // warp w, lane (g, t): its heads' score scales (log2 domain)
    // Values the loop reads rarely, kept here rather than in registers (the loop holds o's 64): row w's selection,
    // its length (~length: read in place), groups taken and next group; the pass's first position, row 0's, the rows
    // the launch holds (a bit each), a tail tile.
    const int* wsel[kQsaUnionRows];
    int wlen[kQsaUnionRows];
    int wcur[kQsaUnionRows];
    int next[kQsaUnionRows];
    int wsum[kQsaUnionRows];
    int base, pos0, held, has_tail;
    uint8_t kmask[4][KT];
  };
  __shared__ __align__(16) Smem sm;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g_lane = lane >> 2, t_lane = lane & 3;
  const int kvh = blockIdx.y;
  const int G = nh / nkv;
  const int base = p->position;
  // Row 0's position (row w's is pos0 + w): blocks lie at multiples of 8, so the launch's first may start before it.
  const int pos0 = (base + first) / kQsaUnionRows * kQsaUnionRows + int(blockIdx.x) * kQsaUnionRows;
  const int r = pos0 - base + warp, local_r = r - first;
  const bool my_ok = local_r >= 0 && local_r < n;
  {
    const int my_groups = (pos0 + warp + 1) / kQsaUnionGroup;
    const bool in_place = my_groups <= ix.keep;
    const int my_len = my_ok ? min(my_groups, ix.keep) : 0;
    const int* my_sel = selected + size_t(my_ok ? local_r : 0) * ix.keep;
    if (lane == 0) {
      sm.wsel[warp] = my_sel;
      sm.wlen[warp] = in_place ? ~my_len : my_len;
      sm.wcur[warp] = 0;
      sm.next[warp] = my_len > 0 ? (in_place ? 0 : __ldg(my_sel)) : INT_MAX;
    }
    if (tid == 0) {
      const int from = max(base + first - pos0, 0), to = min(base + first + n - pos0, kQsaUnionRows);
      int held = 0;
      bool has_tail = false;
#pragma unroll
      for (int w = 0; w < kQsaUnionRows; ++w) {
        const bool here = w >= from && w < to;
        held |= int(here) << w;
        has_tail |= here && (pos0 + w + 1) % kQsaUnionGroup != 0;
      }
      sm.base = base;
      sm.pos0 = pos0;
      sm.held = held;
      sm.has_tail = has_tail;
    }
  }
  if (tid < kQsaUnionWindow / 2) sm.bm[tid] = 0u;  // ordered before the first marks by the first window's barrier

  // The row's query heads as Q^T's B fragments: lane (g, t) holds head g, columns 16 s + 4 t .. + 3 (step s of 16).
  // E4M3: in sm.q[warp][.][lane], written and read by the lane alone (no barrier needed).
  uint32_t bq[E4M3 ? 1 : QB][2];
  float q_unscale;
  {
    const bool qok = my_ok && g_lane < G;
    const float* qp = q + (size_t(qok ? r : 0) * nh + kvh * G + (qok ? g_lane : 0)) * HD + 4 * t_lane;
    float qx[CH][4];
    float mx = 0.f;
#pragma unroll
    for (int s = 0; s < CH; ++s)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        qx[s][i] = qok ? __ldg(qp + 16 * s + i) : 0.f;
        mx = fmaxf(mx, fabsf(qx[s][i]));
      }
    mx = fmaxf(mx, __shfl_xor_sync(kAll, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(kAll, mx, 2));
    if constexpr (E4M3) {
      // m16n8k32 B: b0 rows 4 t .. + 3, b1 rows 16 + 4 t .. + 3 of a 32-column step, column g.
      // A largest |q| near the float32 floor counts as zero: 448 / mx must stay finite (0 * inf in the zeros).
      const float inv = mx > kQsaUnionFloor ? 448.f / mx : 0.f;
      q_unscale = mx * (1.f / 448.f);
#pragma unroll
      for (int s = 0; s < CH; ++s) {
        const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(qx[s][0] * inv, qx[s][1] * inv), __NV_SATFINITE,
                                                     __NV_E4M3);
        const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(qx[s][2] * inv, qx[s][3] * inv), __NV_SATFINITE,
                                                     __NV_E4M3);
        uint32_t* const qs = reinterpret_cast<uint32_t*>(&sm.q[warp][s >> 1][lane]);
        qs[s & 1] = (lo & 0xffffu) | (hi << 16);
      }
    } else {
      // m16n8k16 B: b0 rows (2 t, 2 t + 1), b1 rows (2 t + 8, 2 t + 9) stand for columns 4 t .. 4 t + 3 of the step,
      // where the K fragment (ldmatrix of the raw bytes) has them too.
      int ex = 0;
      frexpf(mx, &ex);
      const int sh = kQsaQueryTop - ex;
      q_unscale = ldexpf(1.f, -sh);
#pragma unroll
      for (int s = 0; s < CH; ++s) {
        bq[s][0] = pack_f16(ldexpf(qx[s][0], sh), ldexpf(qx[s][1], sh));
        bq[s][1] = pack_f16(ldexpf(qx[s][2], sh), ldexpf(qx[s][3], sh));
      }
    }
  }
  // Score scale of the lane's heads 2 t + j (log2 domain): softmax by exp2.  Kept in sm.cs (read a tile, not held
  // over the loop), published to the warp's lanes by the first window's barriers.
  {
    float cs[2];
#pragma unroll
    for (int j = 0; j < 2; ++j)
      cs[j] = __shfl_sync(kAll, q_unscale, 4 * (2 * t_lane + j)) * (rsqrtf(float(HD)) * 1.4426950408889634f);
    if (g_lane == 0) sm.cs[warp][t_lane] = make_float2(cs[0], cs[1]);
  }

  // ---- The union of the rows' groups: windows into the entry ring (block-wide, uniform) ----
  int made = 0;         // entries made
  bool merged = false;  // every row's groups made
  auto window = [&]() {
    __syncthreads();  // the rows' next groups written
    int g0 = INT_MAX;
#pragma unroll
    for (int w = 0; w < kQsaUnionRows; ++w) g0 = min(g0, sm.next[w]);
    if (g0 == INT_MAX) {
      merged = true;
      return;
    }
    const int g_end = g0 + kQsaUnionWindow;
    int next_id = sm.next[warp];
    if (next_id < g_end) {
      const int wl = sm.wlen[warp];
      const bool in_place = wl < 0;
      const int len = in_place ? ~wl : wl;
      const int* const sel = sm.wsel[warp];
      int cur = sm.wcur[warp];
      const int bit = (in_place ? 8 : 0) + warp;
      for (;;) {
        const int i = cur + lane;
        const int v = i < len ? (in_place ? i : __ldg(sel + i)) : INT_MAX;
        const bool in = v < g_end;  // and >= g0: ascending from next_id
        if (in) atomicOr(&sm.bm[(v - g0) >> 1], 1u << ((((v - g0) & 1) << 4) + bit));
        const unsigned took = __ballot_sync(kAll, in);
        cur += __popc(took);
        if (took != kAll) {
          next_id = __shfl_sync(kAll, v, __ffs(~took) - 1);
          break;
        }
      }
      if (lane == 0) sm.wcur[warp] = cur;  // the warp's alone
    }
    __syncthreads();  // marks done, and every thread's g0 read
    if (lane == 0) sm.next[warp] = next_id;
    uint32_t word = 0u;
    if (tid < kQsaUnionWindow / 2) {
      word = sm.bm[tid];
      sm.bm[tid] = 0u;  // the next window marks after its first barrier
    }
    const int cnt = int((word & 0xffu) != 0) + int((word & 0xff00u) != 0) + int((word & 0xff0000u) != 0) +
                    int((word >> 24) != 0);
    int incl = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(kAll, incl, o);
      if (lane >= o) incl += u;
    }
    if (lane == 31) sm.wsum[warp] = incl;
    __syncthreads();
    int at = made + incl - cnt, total = 0;
#pragma unroll
    for (int w = 0; w < kQsaUnionRows; ++w) {
      const int c = sm.wsum[w];
      if (w < warp) at += c;
      total += c;
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {  // group g0 + 2 tid through group_to_slot, in place; g0 + 2 tid + 1 likewise
      const uint32_t rows = (word >> (8 * b)) & 0xffu;
      if (rows) {
        sm.uid[at & kRingMask] = (g0 + 2 * tid + (b >> 1)) | ((b & 1) ? INT_MIN : 0);
        sm.umask[at & kRingMask] = uint8_t(rows);
        ++at;
      }
    }
    made += total;
  };
  // Entries through tile X's made (or every one): its cells can be resolved.
  auto make_through = [&](int X) {
    while (!merged && made < GT * (X + 1)) window();
  };
  // Tiles: the union's, then the tails' (once every entry is made).
  auto exists = [&](int X) {
    const int u = (made + GT - 1) / GT;
    return X < u || (merged && X == u && sm.has_tail);
  };

  // ---- A tile's keys (a lane a key): cells, scales, rows; resolved over an iteration, published by a barrier ----
  // res_begin loads the entry and its group_to_slot word; res_mid writes the cell and rows to slot X & 3 and sends
  // the K and V scales there by cp.async, in the group V(T + 1)'s copy commits (landed before tile X's top barrier).
  struct Res {
    int at = -1, pos = 0;
    uint32_t rows = 0;
  };
  auto res_begin = [&](int X, Res& R) {
    if (X * GT < made) {
      const int e = X * GT + (lane >> 2);
      if (e < made) {
        const int id = sm.uid[e & kRingMask];
        const int g = id & INT_MAX;
        R.rows = sm.umask[e & kRingMask];
        R.pos = g * kQsaUnionGroup + (lane & 3);
        if (id >= 0 && group_to_slot && R.pos < sm.base) R.at = __ldg(group_to_slot + g);
      }
    } else {
      const int pos0 = sm.pos0, held = sm.held;
      R.pos = (pos0 + 1) / kQsaUnionGroup * kQsaUnionGroup + lane;
#pragma unroll
      for (int w = 0; w < kQsaUnionRows; ++w) {
        const int qw = pos0 + w;
        if (R.pos >= (qw + 1) / kQsaUnionGroup * kQsaUnionGroup && R.pos <= qw) R.rows |= uint32_t(held) & (1u << w);
      }
    }
  };
  auto res_mid = [&](int X, const Res& R) {
    const int s = X & 3;
    int cell = 0;
    if (R.rows) {
      const int off = lane & 3;  // a tail key's at is -1: off unused
      cell = R.at >= 0 ? R.at + off : R.at <= -2 ? -1 - (-2 - R.at + off) : kv.slot_of(R.pos);
      const size_t c = size_t(cell >= 0 ? cell : -1 - cell) * nkv + kvh;
      const KvRef& from = cell >= 0 ? kv : far;
      qsa_union_cp_async4(&sm.kvs[s][lane].x, from.ks + c);
      qsa_union_cp_async4(&sm.kvs[s][lane].y, from.vs + c);
    } else {
      sm.kvs[s][lane] = make_float2(0.f, 0.f);
    }
    sm.cell[s][lane] = cell;
    sm.kmask[s][lane] = uint8_t(R.rows);
  };
  // Tile X's K (is_v: V) bytes into buffer `buf` (zeros for a key no row reads), then a commit group, empty when the
  // tile does not exist: every iteration commits two groups, so each wait keeps exactly one group in flight.
  auto issue = [&](int X, bool is_v, int buf) {
    if (exists(X)) {
      const int s = X & 3;
#pragma unroll
      for (int it = 0; it < KT * CH / NT; ++it) {
        const int i = tid + NT * it, j = i / CH, c = i % CH;
        const int cell = sm.cell[s][j];
        const bool ok = sm.kmask[s][j] != 0;
        const KvRef& from = cell >= 0 ? kv : far;
        const size_t at = (size_t(cell >= 0 ? cell : -1 - cell) * nkv + kvh) * HD + 16 * c;
        cp_async16(&sm.kv[buf][j][16 * (c ^ (j & 7))], static_cast<const uint8_t*>(is_v ? from.v : from.k) + at, ok);
      }
    }
    cp_async_commit();
  };

  float o[CH][4];
#pragma unroll
  for (int mt = 0; mt < CH; ++mt) o[mt][0] = o[mt][1] = o[mt][2] = o[mt][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

  make_through(1);
  __syncthreads();
  if (warp < 2 && lane < KT && exists(warp)) {
    Res R;
    res_begin(warp, R);
    res_mid(warp, R);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  issue(0, false, 0);
  issue(0, true, 1);

  // Iteration T: tile T's cells in slot T & 3, its K in buffer kb and its V in kb + 1 (mod 3), both issued an
  // iteration ago (K before V); T + 1's cells published.  The top barrier (K(T) landed) frees T - 1's V buffer for
  // K(T + 1); the middle one (V(T) landed) frees K(T)'s for V(T + 1).  T + 2 is resolved by warp T % 8 and published
  // by the next top barrier.
  int kb = 0;
  for (int T = 0; exists(T); ++T) {
    const int vb = kb == 2 ? 0 : kb + 1, nb = kb == 0 ? 2 : kb - 1;
    make_through(T + 2);
    cp_async_wait<1>();  // K(T) landed; V(T) may still be in flight
    __syncthreads();
    issue(T + 1, false, nb);
    const bool resolver = warp == (T & (kQsaUnionRows - 1)) && lane < KT && exists(T + 2);
    Res R;
    if (resolver) res_begin(T + 2, R);
    const int s = T & 3;
    // A row that reads none of the tile's keys skips it: its o, m and l would come out unchanged bit for bit
    // (alpha 1, p 0, o + 0), and the warp is its row.
    const bool mine_any = __any_sync(kAll, lane < KT && ((sm.kmask[s][lane & (KT - 1)] >> warp) & 1u));

    // S^T = K Q^T: lane (g, t) keys 16 mp + g (+ 8) x heads 2 t (+ 1).
    float sc[MP][4];
#pragma unroll
    for (int mp = 0; mp < MP; ++mp) sc[mp][0] = sc[mp][1] = sc[mp][2] = sc[mp][3] = 0.f;
    if (mine_any) {
#pragma unroll
      for (int ks = 0; ks < HD / 32; ++ks) {
        const int ch = 2 * ks + (lane >> 4);
        if constexpr (E4M3) {
          const uint2 qb = sm.q[warp][ks][lane];
          const uint32_t b[2] = {qb.x, qb.y};
#pragma unroll
          for (int mp = 0; mp < MP; ++mp) {
            const int kr = 16 * mp + (lane & 15);
            uint32_t a[4];
            ldmatrix_x4(a, &sm.kv[kb][kr][16 * (ch ^ (kr & 7))]);
            mma_e4m3(sc[mp], a, b);
          }
        } else {
          const int kr = lane & 15;
          uint32_t rk[4], x0[2], x1[2];
          ldmatrix_x4(rk, &sm.kv[kb][kr][16 * (ch ^ (kr & 7))]);
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            e4m3x4_to_f16bits(rk[2 * hf], x0);
            e4m3x4_to_f16bits(rk[2 * hf + 1], x1);
            const uint32_t a[4] = {x0[0], x1[0], x0[1], x1[1]};
            mma_f16(sc[0], a, bq[2 * ks + hf]);
          }
        }
      }
    }
    if (resolver) res_mid(T + 2, R);

    // Online softmax over the keys this warp's row reads; P times the keys' V scales, in place of the scores
    // (sc[mp][2 h + j]: key 16 mp + g + 8 h, head 2 t + j).
    float ps[2] = {0.f, 0.f};
    uint32_t bp[2] = {0u, 0u};
    if (mine_any) {
      float tm[2] = {-INFINITY, -INFINITY};
      const float2 csw = sm.cs[warp][t_lane];
#pragma unroll
      for (int mp = 0; mp < MP; ++mp)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int key = 16 * mp + g_lane + 8 * h;
          const bool mine = (sm.kmask[s][key] >> warp) & 1u;
          const float ksc = sm.kvs[s][key].x;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float x = mine ? sc[mp][2 * h + j] * (j ? csw.y : csw.x) * ksc : -INFINITY;
            sc[mp][2 * h + j] = x;
            tm[j] = fmaxf(tm[j], x);
          }
        }
      float alpha[2], pinv[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int x = 4; x < 32; x <<= 1) tm[j] = fmaxf(tm[j], __shfl_xor_sync(kAll, tm[j], x));
        const float mn = fmaxf(m[j], tm[j]);
        alpha[j] = m[j] == mn ? 1.f : qsa_union_exp2(m[j] - mn);  // m -inf, mn finite: 0
        m[j] = mn;
        float sum = 0.f, big = 0.f;
#pragma unroll
        for (int mp = 0; mp < MP; ++mp)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const float x = sc[mp][2 * h + j];
            const float e = x == -INFINITY ? 0.f : qsa_union_exp2(x - mn);
            sum += e;
            const float pv = e * sm.kvs[s][16 * mp + g_lane + 8 * h].y;
            sc[mp][2 * h + j] = pv;
            big = fmaxf(big, pv);
          }
        l[j] = fmaf(l[j], alpha[j], sum);
#pragma unroll
        for (int x = 4; x < 32; x <<= 1) big = fmaxf(big, __shfl_xor_sync(kAll, big, x));
        // A tile whose largest p * vs is below kQsaUnionFloor is dropped (beside the row's largest key, p = 1, it is
        // nothing): its inverse scale stays finite.
        if constexpr (E4M3) {
          pinv[j] = big > kQsaUnionFloor ? 448.f / big : 0.f;
          ps[j] = big * (1.f / 448.f);
        } else {
          int eb = 0;
          frexpf(big, &eb);  // big < 2^eb: big * 2^(15 - eb) < 2^15, binary16's
          pinv[j] = big > kQsaUnionFloor ? ldexpf(1.f, 15 - eb) : 0.f;
          ps[j] = ldexpf(1.f, eb - 15);
        }
      }

      // P^T as the B fragment: an 8 x 8 transpose of (key, head) pairs.
      if constexpr (E4M3) {
        // Lane (g, t): halves (keys g, g + 8) x heads 2 t, 2 t + 1 -> after movmatrix head g, bytes keys
        // (2 t, 2 t + 8, 2 t + 1, 2 t + 9): b0 for keys 0..15, b1 for 16..31.
#pragma unroll
        for (int mp = 0; mp < MP; ++mp) {
          const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(sc[mp][0] * pinv[0], sc[mp][2] * pinv[0]),
                                                       __NV_SATFINITE, __NV_E4M3);
          const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(sc[mp][1] * pinv[1], sc[mp][3] * pinv[1]),
                                                       __NV_SATFINITE, __NV_E4M3);
          bp[mp] = movmatrix_trans((lo & 0xffffu) | (hi << 16));
        }
      } else {
        bp[0] = movmatrix_trans(pack_f16(sc[0][0] * pinv[0], sc[0][1] * pinv[1]));
        bp[1] = movmatrix_trans(pack_f16(sc[0][2] * pinv[0], sc[0][3] * pinv[1]));
      }

      // o * alpha, skipped (exactly) when no head's maximum moved: o * 1 is o.
      if (__any_sync(kAll, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
        for (int mt = 0; mt < CH; ++mt)
#pragma unroll
          for (int e = 0; e < 4; ++e) o[mt][e] *= alpha[e & 1];
      }
    }

    cp_async_wait<1>();  // V(T) landed; K(T + 1) may still be in flight
    __syncthreads();     // and every warp's reads of K(T) are done
    issue(T + 1, true, kb);

    // O^T += V^T P^T: A rows g, g + 8 = columns 16 mt + 2 g, + 1; a tile's sums folded into o at the tile's scale.
    if (mine_any) {
      if constexpr (E4M3) {
#pragma unroll
        for (int mt = 0; mt < CH; ++mt) {
          // ldmatrix.trans of keys 8 i .. 8 i + 7 (lanes 8 i ..), columns 16 mt ..: word i bytes
          // (key 8 i + 2 t, cols 2 g, 2 g + 1), (key 8 i + 2 t + 1, cols 2 g, 2 g + 1).
          uint32_t rv[4];
          ldmatrix_x4_t(rv, &sm.kv[vb][lane][16 * (mt ^ (lane & 7))]);
          const uint32_t a[4] = {__byte_perm(rv[0], rv[1], 0x6240u), __byte_perm(rv[0], rv[1], 0x7351u),
                                 __byte_perm(rv[2], rv[3], 0x6240u), __byte_perm(rv[2], rv[3], 0x7351u)};
          float c[4] = {0.f, 0.f, 0.f, 0.f};
          mma_e4m3(c, a, bp);
#pragma unroll
          for (int e = 0; e < 4; ++e) o[mt][e] = fmaf(c[e], ps[e & 1], o[mt][e]);
          // ptxas would otherwise hoist up to 7 tiles' ldmatrix and sums ahead of their folds (about 56 registers)
          // and spill o for them; a warp barrier orders the warp's shared reads, so it caps that run at 4.
          if (mt % 4 == 3) __syncwarp();
        }
      } else {
#pragma unroll
        for (int mt2 = 0; mt2 < CH / 2; ++mt2) {
          const int kr = lane & 15, ch = 2 * mt2 + (lane >> 4);
          uint32_t rv[4];
          ldmatrix_x4_t(rv, &sm.kv[vb][kr][16 * (ch ^ (kr & 7))]);
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            uint32_t x[2], y[2];
            e4m3x4_to_f16bits(__byte_perm(rv[2 * hf], 0u, 0x3120u), x);
            e4m3x4_to_f16bits(__byte_perm(rv[2 * hf + 1], 0u, 0x3120u), y);
            const uint32_t a[4] = {x[0], x[1], y[0], y[1]};
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            mma_f16(c, a, bp);
            const int mt = 2 * mt2 + hf;
#pragma unroll
            for (int e = 0; e < 4; ++e) o[mt][e] = fmaf(c[e], ps[e & 1], o[mt][e]);
          }
        }
      }
    }
    kb = nb;
  }

#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) l[j] += __shfl_xor_sync(kAll, l[j], x);
  // The row, its heads and their gate, from the block's indices read again (not held over the loop).
  const int er = sm.pos0 - sm.base + warp;
  if (er < first || er - first >= n) return;
  const int eG = nh / nkv, ekvh = qsa_union_ctaid_y();
  if constexpr (Q8) {
    // Every lane of the warp shuffles (a head past G computes and stores nothing of its own).
    const int K = nh * HD, units = K / 32;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const bool hok = 2 * t_lane + j < eG;
      const int h = ekvh * eG + (hok ? 2 * t_lane + j : 0);
      const float inv = l[j] > 0.f ? 1.f / l[j] : 0.f;
      const float* grow = gate ? gate + size_t(unsigned(er)) * unsigned(ld) + size_t(unsigned(h)) * HD : nullptr;
      int8_t* qrow = q8.q8 + size_t(unsigned(er)) * unsigned(K) + size_t(unsigned(h)) * HD;
#pragma unroll
      for (int k = 0; k < CH / 2; ++k) {  // group k of the head: tiles 2 k and 2 k + 1
        float val[2][2];
        float mx = 0.f;
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            const int mt = 2 * k + u, d = 16 * mt + 2 * g_lane + half;
            float v = o[mt][2 * half + j] * inv;
            if (grow) {
              float rg;
              asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rg) : "f"(1.f + qsa_union_exp2(-grow[d] * 1.4426950408889634f)));
              v *= rg;
            }
            val[u][half] = v;
            mx = fmaxf(mx, fabsf(v));
          }
#pragma unroll
        for (int x = 4; x < 32; x <<= 1) mx = fmaxf(mx, __shfl_xor_sync(kAll, mx, x));
        if (hok) {
          const float dg = mx / 127.f;
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int c = 16 * (2 * k + u) + 2 * g_lane;
            const uint32_t b0 = uint8_t(int8_t(q8_of(val[u][0], dg))), b1 = uint8_t(int8_t(q8_of(val[u][1], dg)));
            *reinterpret_cast<uint16_t*>(qrow + c) = uint16_t(b0 | (b1 << 8));
          }
          if (g_lane == 0) q8.q8_d[size_t(unsigned(er)) * unsigned(units) + unsigned(h) * (HD / 32) + k] = dg;
        }
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      if (2 * t_lane + j >= eG) continue;
      const int h = ekvh * eG + 2 * t_lane + j;
      const float inv = l[j] > 0.f ? 1.f / l[j] : 0.f;
      // Unsigned widening (every value here is >= 0): a signed one would reuse the prologue's sign words.
      float* orow = out + (size_t(unsigned(er)) * unsigned(nh) + unsigned(h)) * HD;
      const float* grow = gate ? gate + size_t(unsigned(er)) * unsigned(ld) + size_t(unsigned(h)) * HD : nullptr;
#pragma unroll
      for (int mt = 0; mt < CH; ++mt)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int d = 16 * mt + 2 * g_lane + half;
          float val = o[mt][2 * half + j] * inv;
          if (grow) {
            float rg;
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rg) : "f"(1.f + qsa_union_exp2(-grow[d] * 1.4426950408889634f)));
            val *= rg;
          }
          orow[d] = val;
        }
    }
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  }
#endif
}

// The rows [first, first + n) of x ([rows][K] float32) in 8 bits where o puts them, as k_stage_q8 stages a prefill
// pass's rows: a warp a group of 32 (put_q8).
__global__ void __launch_bounds__(256) k_qsa_stage_q8_rows(const float* x, int K, Out o, int first) {
  pdl_trigger();
  const int r = first + int(blockIdx.x), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int g = warp; g < K / 32; g += 8) put_q8(o, r, g, x[size_t(r) * K + 32 * g + lane]);
}

// Whether the BlockUnion kernel's loaded code takes the e4m3 tensor cores (code for sm_90 or later: sm_89's e4m3 sums
// are not float32's, KernelOptions::fp8_mma).  Queried once (single-GPU backend).
bool qsa_union_e4m3_loaded() {
  static const bool loaded = [] {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, k_qsa_attend_prefill_union<256, true>) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return fa.ptxVersion >= 90;
  }();
  return loaded;
}

// The BlockUnion kernel's form for option qsa_union (kQsaUnion*): kQsaUnionOff, F16 or E4m3.  auto and e4m3: e4m3
// where its code is loaded, else none (the per-row kernels: on an RTX 5070 Ti the binary16 form took as long as them
// on a Qwen4-35B-A3B 8K prefill, 604 vs 602 ms, and longer on 32K, 2103 vs 1949; e4m3 567 and 1846).  f16: binary16
// everywhere, for measurement on GPUs before sm_90.
int qsa_union_form(int option) {
  if (option == kQsaUnionOff || (option == kQsaUnionF16 && kEveryIndex)) return option;
  return qsa_union_e4m3_loaded() ? kQsaUnionE4m3 : kQsaUnionOff;
}

// The rows with an attention head of HD dims over K/V in format F: from the union kernel, its epilogue writing q8, or a
// row a block, `out` once written staged in q8 (k_qsa_stage_q8_rows).
template <int HD, kv_storage::KvFormat F>
void launch_pass(const QsaAttendCall& c, const Out& q8) {
  constexpr size_t kUnitBytes = qsa_prefill_tc_unit_bytes<HD, F>();
  const QsaHeads& h = c.h;
  const int HT = (h.nh / h.nkv + 7) / 8;
  const bool q8_out = q8.q8 != nullptr;
  if constexpr (HD == 256 && F == kv_storage::KvFormat::fp8) {
    // A prompt pass's rows 8 a block on the union of their keys (k_qsa_attend_prefill_union), on the e4m3 tensor
    // cores where the loaded code is sm_90's, or the binary16 ones by option (qsa_union_form).
    const int form = qsa_union_form(opts(c.L).qsa_union);
    if (HT == 1 && c.ix.group == kQsaUnionGroup && !c.host.exact.host_store && form != kQsaUnionOff) {
      const auto launch = [&](auto kernel) {
        // The blocks of n rows from any position (one of them may hold none: only the device knows where they start).
        const dim3 grid(ceil_div(c.n + kQsaUnionRows - 1, kQsaUnionRows), h.nkv);
        launch_dependent_if(false, kernel, grid, dim3(kQsaUnionRows * 32), 0, -1, c.L.st, c.ix, c.selected, h.q, h.kv,
                            c.host.map, c.host.spill, h.nh, h.nkv, h.gate, h.ld_gate, h.out, c.first, c.n, c.p, q8);
      };
      if constexpr (kEveryIndex) {  // qsa_union=f16, which a release build refuses
        if (form == kQsaUnionF16)
          return q8_out ? launch(k_qsa_attend_prefill_union<HD, false, true>)
                        : launch(k_qsa_attend_prefill_union<HD, false, false>);
      }
      return q8_out ? launch(k_qsa_attend_prefill_union<HD, true, true>)
                    : launch(k_qsa_attend_prefill_union<HD, true, false>);
    }
  }
  // Rows fastest (blockIdx.x), KV heads after (blockIdx.y): one KV head's cells at a time in L2.
  const auto launch = [&](auto kernel, int heads, int threads, size_t smem) {
    launch_dependent_if(false, kernel, dim3(c.n, heads), dim3(threads), smem, -1, c.L.st, c.ix, c.selected, h.q, h.kv,
                        c.host.map, c.host.spill, h.nh, h.nkv, h.gate, h.ld_gate, h.out, c.first, c.p, c.host.exact);
  };
  if (HT == 1) {
    if constexpr (HD >= 128)
      launch(k_qsa_attend_prefill_tc_cols<HD, F>, h.nkv, HD / 2, 0);
    else
      launch(k_qsa_attend_prefill_tc<HD, F, 2>, h.nkv, 64, std::max(2 * kUnitBytes, size_t(8) * (HD + 4) * sizeof(float)));
  } else if (HT <= 4) {
    launch(k_qsa_attend_prefill_tc<HD, F, 1>, h.nkv, HT * 32, kUnitBytes);
  } else {
    launch(k_qsa_attend_prefill_tc<HD, F, 1>, h.nkv * HT, 32, kUnitBytes);
  }
  if (q8_out) k_qsa_stage_q8_rows<<<c.n, 256, 0, c.L.st>>>(h.out, h.nh * HD, q8, c.first);
}

}  // namespace

void qsa_attend_pass(const QsaAttendCall& c, const Out& q8) {
  with_qsa_head_dim(c.h.hd, [&](auto hd) {
    with_kv_format(c.h.kv.format(), [&](auto f) { launch_pass<decltype(hd)::value, decltype(f)::value>(c, q8); });
  });
}

}  // namespace flyx::cuda
