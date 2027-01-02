// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt pass's sparse attention (QSA) on the tensor cores, a row a block (qsa_attend_union.cu: 8 rows a block).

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

// The rows [first, first + n) of x ([rows][K] float32) in 8 bits where o puts them, as k_stage_q8 stages a prefill
// pass's rows: a warp a group of 32 (put_q8).
__global__ void __launch_bounds__(256) k_qsa_stage_q8_rows(const float* x, int K, Out o, int first) {
  pdl_trigger();
  const int r = first + int(blockIdx.x), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int g = warp; g < K / 32; g += 8) put_q8(o, r, g, x[size_t(r) * K + 32 * g + lane]);
}

// The rows with an attention head of HD dims over K/V in format F, a row a block; `out`, once written, staged in q8.
template <int HD, kv_storage::KvFormat F>
void launch_pass(const QsaAttendCall& c, const Out& q8) {
  constexpr size_t kUnitBytes = qsa_prefill_tc_unit_bytes<HD, F>();
  const QsaHeads& h = c.h;
  const int HT = (h.nh / h.nkv + 7) / 8;
  const bool q8_out = q8.q8 != nullptr;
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
  if (qsa_attend_union(c, q8)) return;
  with_qsa_head_dim(c.h.hd, [&](auto hd) {
    with_kv_format(c.h.kv.format(), [&](auto f) { launch_pass<decltype(hd)::value, decltype(f)::value>(c, q8); });
  });
}

}  // namespace flyx::cuda
