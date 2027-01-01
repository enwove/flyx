// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// QSA (Query-Selected Attention): a row attends to the groups of positions its indexer picks (qsa_index.cu writes the
// index, qsa_score.cu and qsa_select.cu pick), on query heads grouped by KV head: a round's rows in split-K parts, a
// prompt pass's on the tensor cores.  Where the K/V is in host memory it is read in a QSA cache's cells (qsa_cache.cu:
// group_to_slot, its spill cells, the ring).
// DeepSeek's lightning indexer (DSA: SparseIndex::mode) runs on the same steps at group 1: its keys
// (k_dsa_write_keys), its weighted scores (a chain at 128 dims on the lane-octet scorer's DSA instance,
// every other launch on the vector scorer's: the same bits; under KernelOptions::flash_fp8 a prompt pass's on FP8
// tensor cores, indexer_fp8.cu) and a select over a 32-bit key (DsaKey).

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/qsa.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "backends/cuda/kernels/qsa_attend.cuh"
#include "backends/cuda/kernels/qsa_store.cuh"
#include "backends/cuda/kernels/split_rows.cuh"

namespace flyx::cuda {
namespace {

constexpr int kQsaDecWarps = 4;

// A cell's K and V of KV head kvh, lane's DPL adjacent values (FP8/NVFP4: their row scales, ks / vs at the cell's).
template <int HD, kv_storage::KvFormat F>
__device__ __forceinline__ void load_kv_vec(const KvRef& kv, int slot, int nkv, int kvh, int lane,
                                            float (&kf)[HD / 32], float (&vf)[HD / 32]) {
  using kv_storage::KvFormat;
  constexpr int DPL = HD / 32;
  const size_t cell = size_t(slot) * nkv + kvh;
  const uint8_t* k = static_cast<const uint8_t*>(kv.k);
  const uint8_t* v = static_cast<const uint8_t*>(kv.v);
  if constexpr (F == KvFormat::nvfp4) {
    const size_t row = size_t(slot) * KvRef::nvfp4_row(nkv, HD);
    kv_lane_fp4(k + row, nkv, HD, kvh, lane, kv.ks[cell], kf);
    kv_lane_fp4(v + row, nkv, HD, kvh, lane, kv.vs[cell], vf);
  } else if constexpr (F == KvFormat::fp8) {
    kv_lane(k + cell * HD + lane * DPL, kv.ks[cell], kf);
    kv_lane(v + cell * HD + lane * DPL, kv.vs[cell], vf);
  } else {
    kv_lane(static_cast<const kv16*>(kv.k) + cell * HD + lane * DPL, kf);
    kv_lane(static_cast<const kv16*>(kv.v) + cell * HD + lane * DPL, vf);
  }
}

// On-the-fly store-rounded K/V load from an exact ring cell (bit-identical to k_qsa_fetch_store + load_kv_vec),
// reusing warp-private shared scratch s_tmp[HD] to transpose i*32+lane <-> lane*DPL+e.
template <int HD, bool FP8>
__device__ void load_kv_vec_rounded(const KvRef& kv, int slot, int nkv, int kvh, int lane, int mode, float* s_tmp,
                                    float (&kf)[HD / 32], float (&vf)[HD / 32]) {
  constexpr int DPL = HD / 32;
  const size_t cell = size_t(slot) * nkv + kvh;
  const size_t at = cell * HD;
  auto load_part = [&](bool v_part, float (&out)[DPL]) {
    const void* ptr = v_part ? kv.v : kv.k;
    const float rs = FP8 ? (v_part ? kv.vs : kv.ks)[cell] : 1.f;
    if constexpr (FP8) {
      if (!v_part && mode == kQsaStoreK8V4) {
        const uint8_t* kp = static_cast<const uint8_t*>(ptr) + at + lane * DPL;
#pragma unroll
        for (int e = 0; e < DPL; ++e) out[e] = e4m3_to_float(kp[e]) * rs;
        return;
      }
    }
    float x[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
      if constexpr (FP8) x[i] = e4m3_to_float(static_cast<const uint8_t*>(ptr)[at + i * 32 + lane]) * rs;
      else x[i] = __half2float(static_cast<const kv16*>(ptr)[at + i * 32 + lane]);
    }
    qsa_store_round<DPL>(x, mode, v_part, lane, FP8);
#pragma unroll
    for (int i = 0; i < DPL; ++i) {
      if constexpr (FP8) {
        const uint8_t b = rs > 0.f ? uint8_t(__nv_cvt_float_to_fp8(x[i] / rs, __NV_SATFINITE, __NV_E4M3)) : 0;
        s_tmp[i * 32 + lane] = e4m3_to_float(b) * rs;
      } else {
        s_tmp[i * 32 + lane] = __half2float(__float2half_rn(x[i]));
      }
    }
    __syncwarp();
#pragma unroll
    for (int e = 0; e < DPL; ++e) out[e] = s_tmp[lane * DPL + e];
    __syncwarp();
  };
  load_part(false, kf);
  load_part(true, vf);
}

// Decode / narrow GQA Split-K selected attention (full FP32, bit-exact across row counts and indirection).
// Grid: (n_rows, nkv * head_groups, splits).  Block: 128 threads (4 warps).
// Each CTA handles up to GH query heads sharing one KV head, reading each selected K and V once with 128-bit loads.
// ROUND_FB = false (default fast path): zero store_round code in the kernel.
// ROUND_FB = true (GH = 1 fallback): also supports on-the-fly rounding when an uncached position in [sink, q - W)
// is read from the exact ring (e.g., wide draft round with depth > W on tiny models, or direct calls without map).
template <int HD, int GH, kv_storage::KvFormat F, bool ROUND_FB = false>
__global__ void __launch_bounds__(kQsaDecWarps * 32)
    k_qsa_attend_decode_gqa(SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q, KvRef kv,
                            const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv,
                            const float* __restrict__ gate, int ld, float* __restrict__ out, float* __restrict__ part,
                            int first, const DevParams* p, const TreeRows* tree, QsaExactWindow ew) {
  static_assert(!ROUND_FB || F != kv_storage::KvFormat::nvfp4, "NVFP4 QSA requires exact host store");
  pdl_trigger();
  constexpr int DPL = HD / 32;
  const int G = nh / nkv;
  const int head_groups = (G + GH - 1) / GH;
  const int kvh = blockIdx.y / head_groups;
  const int hg = blockIdx.y % head_groups;
  const int h_start = hg * GH;
  const int gh_actual = min(GH, G - h_start);
  const int split = blockIdx.z, splits = gridDim.z;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  pdl_wait();

  const QsaRow row(ix, ew, p->position, tree, first, blockIdx.x, ROUND_FB || group_to_slot);
  const int r = row.r, local_r = row.local_r, count = row.count;
  const int chunk = (count + splits - 1) / splits;
  const int k_lo = min(count, split * chunk);
  const int k_hi = min(count, k_lo + chunk);

  if (k_lo >= k_hi) {
    if (splits > 1) {
      for (int hi = 0; hi < gh_actual; ++hi) {
        const int h = kvh * G + h_start + hi;
        float* pr = part + ((size_t(local_r) * nh + h) * splits + split) * (HD + 2);
        for (int idx = threadIdx.x; idx < HD + 2; idx += blockDim.x) pr[idx] = idx == 0 ? -INFINITY : 0.f;
      }
    }
    return;
  }

  // Bank-conflict-free Q layout: Qs[hi][e][lane] -> lane accesses bank `lane`.
  __shared__ float Qs[GH][DPL][32];
  __shared__ float s_m[kQsaDecWarps][GH], s_l[kQsaDecWarps][GH];
  __shared__ float s_acc[kQsaDecWarps][HD];

  for (int idx = threadIdx.x; idx < gh_actual * HD; idx += blockDim.x) {
    const int hi = idx / HD, d = idx % HD;
    const int h = kvh * G + h_start + hi;
    Qs[hi][d % DPL][d / DPL] = q[(size_t(r) * nh + h) * HD + d];
  }
  __syncthreads();

  float acc[GH][DPL];
  float m[GH], l[GH];
#pragma unroll
  for (int hi = 0; hi < GH; ++hi) {
    m[hi] = -INFINITY;
    l[hi] = 0.f;
#pragma unroll
    for (int e = 0; e < DPL; ++e) acc[hi][e] = 0.f;
  }
  const float scale = rsqrtf(float(HD));

  for (int k = k_lo + warp; k < k_hi; k += kQsaDecWarps) {
    bool need_round = false;
    const int cell = row.cell<ROUND_FB>(ix, selected, group_to_slot, kv, k, tree, &need_round);
    float kf[DPL], vf[DPL];
    if (need_round) {
      if constexpr (ROUND_FB)
        load_kv_vec_rounded<HD, F == kv_storage::KvFormat::fp8>(kv, cell, nkv, kvh, lane, ew.host_store, s_acc[warp],
                                                                kf, vf);
    } else if (cell >= 0) {
      load_kv_vec<HD, F>(kv, cell, nkv, kvh, lane, kf, vf);
    } else {
      load_kv_vec<HD, F>(far, -1 - cell, nkv, kvh, lane, kf, vf);
    }
#pragma unroll
    for (int hi = 0; hi < GH; ++hi) {
      if (hi >= gh_actual) break;
      float dot = 0.f;
#pragma unroll
      for (int e = 0; e < DPL; ++e) dot += Qs[hi][e][lane] * kf[e];
      const float z = warp_sum(dot) * scale;
      const float next = fmaxf(m[hi], z);
      const float a = expf(m[hi] - next), w = expf(z - next);
#pragma unroll
      for (int e = 0; e < DPL; ++e) acc[hi][e] = acc[hi][e] * a + w * vf[e];
      l[hi] = l[hi] * a + w;
      m[hi] = next;
    }
  }

  if (!lane) {
#pragma unroll
    for (int hi = 0; hi < GH; ++hi) {
      s_m[warp][hi] = m[hi];
      s_l[warp][hi] = l[hi];
    }
  }
  for (int hi = 0; hi < gh_actual; ++hi) {
#pragma unroll
    for (int e = 0; e < DPL; ++e) s_acc[warp][lane * DPL + e] = acc[hi][e];
    __syncthreads();
    const int h = kvh * G + h_start + hi;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
      float top = -INFINITY;
#pragma unroll
      for (int w = 0; w < kQsaDecWarps; ++w) top = fmaxf(top, s_m[w][hi]);
      float total = 0.f, output = 0.f;
      if (top != -INFINITY) {
#pragma unroll
        for (int w = 0; w < kQsaDecWarps; ++w) {
          if (s_m[w][hi] == -INFINITY) continue;
          const float f = expf(s_m[w][hi] - top);
          total += s_l[w][hi] * f;
          output += s_acc[w][d] * f;
        }
      }
      if (splits > 1) {
        float* pr = part + ((size_t(local_r) * nh + h) * splits + split) * (HD + 2);
        if (d == 0) {
          pr[0] = top;
          pr[1] = total;
        }
        pr[2 + d] = output;
      } else {
        const size_t at = (size_t(r) * nh + h) * HD + d;
        const float gval = gate ? 1.f / (1.f + expf(-gate[size_t(r) * ld + h * HD + d])) : 1.f;
        out[at] = (output / total) * gval;
      }
    }
    __syncthreads();
  }
}

__global__ void k_qsa_attend_combine(const float* __restrict__ part, const float* __restrict__ gate, int ld,
                                     Out out, int nh, int hd, int first, int splits) {
  static_assert(kQsaDecodeSplits <= 32, "k_qsa_attend_combine warp-0 reduction assumes splits <= 32");
  pdl_trigger();
  const int h = blockIdx.x, local_r = blockIdx.y, r = first + local_r;
  const float* base = part + ((size_t(local_r) * nh + h) * splits) * (hd + 2);
  __shared__ float s_f[kQsaDecodeSplits];
  __shared__ float s_top, s_total;
  pdl_wait();
  if (threadIdx.x < 32) {
    const int s = int(threadIdx.x);
    const float m = s < splits ? base[size_t(s) * (hd + 2)] : -INFINITY;
    const float l = s < splits ? base[size_t(s) * (hd + 2) + 1] : 0.f;
    float top = m;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, off));
    const float f = (s < splits && top != -INFINITY && m != -INFINITY) ? expf(m - top) : -1.f;
    if (s < splits) s_f[s] = f;
    float tot = 0.f;
    for (int k = 0; k < splits; ++k) {
      const float lk = __shfl_sync(0xffffffffu, l, k);
      const float fk = __shfl_sync(0xffffffffu, f, k);
      if (s == 0 && fk >= 0.f) tot += lk * fk;
    }
    if (s == 0) {
      s_top = top;
      s_total = tot;
    }
  }
  __syncthreads();
  const float top = s_top, total = s_total;
  for (int d = threadIdx.x; d < hd; d += blockDim.x) {
    // Every split's partial read before the first is added (a split past `splits` reads the last one, then dropped),
    // as the gate: the same additions in the same order, without a wait on each read in turn.
    float pv[kQsaDecodeSplits];
#pragma unroll
    for (int s = 0; s < kQsaDecodeSplits; ++s) pv[s] = base[size_t(min(s, splits - 1)) * (hd + 2) + 2 + d];
    const float g = gate ? gate[size_t(r) * ld + h * hd + d] : 0.f;
    float output = 0.f;
    if (top != -INFINITY) {
#pragma unroll
      for (int s = 0; s < kQsaDecodeSplits; ++s) {
        if (s < splits) {
          const float f = s_f[s];
          if (f >= 0.f) output += pv[s] * f;
        }
      }
    }
    const float gval = gate ? 1.f / (1.f + expf(-g)) : 1.f;
    const float v = (output / total) * gval;
    if (out.q8) {
      put_q8(out, r, (h * hd + d) >> 5, v);
    } else {
      out.y[(size_t(r) * nh + h) * hd + d] = v;
    }
  }
}

// A round's rows (KernelOptions::rows_mma), or a narrow pass's: grid (n, nkv, splits), the splits by the layer's keep
// alone (qsa_decode_splits).  Every number of parts has the same register budget.
template <int HD, kv_storage::KvFormat F, int NP>
__global__ void __launch_bounds__(HD / 2, 4) k_qsa_attend_decode_tc_cols(
    SparseIndex ix, const int* __restrict__ selected, const float* __restrict__ q, KvRef kv,
    const int* __restrict__ group_to_slot, KvRef far, int nh, int nkv, const float* __restrict__ gate, int ld,
    float* __restrict__ out, float* __restrict__ part, int first, const DevParams* p, const TreeRows* tree,
    QsaExactWindow ew) {
  pdl_trigger();
  qsa_attend_columns<HD, F, NP, true>(ix, selected, q, kv, group_to_slot, far, nh, nkv, gate, ld, out, part, first, p,
                                      tree, ew);
}

// A round's or a narrow pass's rows with an attention head of HD dims over K/V in format F, in `splits` parts of the
// keys: on the tensor cores with q and p in tc_parts binary16 parts (HD 128 or 256, G <= 8), or in float32 (0);
// `rounded`: some of its keys are rounded as the host store's on the fly (the float32 kernel, a head a block).
template <int HD, kv_storage::KvFormat F>
void launch_rows(const QsaAttendCall& c, float* part, int splits, int tc_parts, bool rounded) {
  const QsaHeads& h = c.h;
  const auto launch = [&](auto kernel, int heads, int threads) {
    launch_dependent(kernel, dim3(c.n, heads, splits), dim3(threads), c.L, c.ix, c.selected, h.q, h.kv, c.host.map,
                     c.host.spill, h.nh, h.nkv, h.gate, h.ld_gate, h.out, part, c.first, c.p, c.tree, c.host.exact);
  };
  if constexpr (HD >= 128) {
    if (tc_parts) {
      if constexpr (kEveryIndex) {  // rows_attention_parts=1|2, which a release build refuses
        if (tc_parts == 1) return launch(k_qsa_attend_decode_tc_cols<HD, F, 1>, h.nkv, HD / 2);
        if (tc_parts == 2) return launch(k_qsa_attend_decode_tc_cols<HD, F, 2>, h.nkv, HD / 2);
      }
      return launch(k_qsa_attend_decode_tc_cols<HD, F, 3>, h.nkv, HD / 2);
    }
  }
  if constexpr (F != kv_storage::KvFormat::nvfp4) {
    if (rounded) return launch(k_qsa_attend_decode_gqa<HD, 1, F, true>, h.nh, kQsaDecWarps * 32);
  }
  const int G = h.nh / h.nkv;
  const auto grouped = [&](auto gh) {
    constexpr int GH = decltype(gh)::value;
    launch(k_qsa_attend_decode_gqa<HD, GH, F, false>, h.nkv * ceil_div(G, GH), kQsaDecWarps * 32);
  };
  // Fewer than 8 query heads a KV head: a kernel of their own count, or (in a release build, whose models have 8 or
  // more) the one of 8, which skips the heads there are not.  The same bits.
  if constexpr (kEveryIndex) {
    if (G <= 1) return grouped(std::integral_constant<int, 1>{});
    if (G <= 2) return grouped(std::integral_constant<int, 2>{});
    if (G <= 4) return grouped(std::integral_constant<int, 4>{});
    if (G <= 6) return grouped(std::integral_constant<int, 6>{});
  }
  if (G > 8 && G <= 12) return grouped(std::integral_constant<int, 12>{});
  grouped(std::integral_constant<int, 8>{});
}

}  // namespace

bool qsa_attention_fits(int hd) { return attention_head_dim(hd) && (kEveryIndex || hd == 256); }

int qsa_decode_splits(int keep, int group, int max_splits) {
  if (max_splits <= 1) return 1;
  const int target = std::clamp((keep * group + 63) / 64, 1, kQsaDecodeSplits);
  return std::min(target, max_splits);
}

int qsa_decode_tc_parts(int decode_tc_parts, int nh, int nkv, int hd) {
  if (decode_tc_parts == 0 || nkv <= 0 || nh % nkv != 0 || nh / nkv > 8 || (hd != 128 && hd != 256)) return 0;
  if (decode_tc_parts > 0) return std::min(decode_tc_parts, 3);
  // All HD in {128, 256}, G <= 8 instantiations of k_qsa_attend_decode_tc_cols are 0-spill and KV-bandwidth-bound at
  // NP=3 (33-bit q/p precision), matching or beating NP=1 on FP16 KV while avoiding binary16 q/p rounding.
  return 3;
}

void qsa_selected_attention(const SparseIndex& ix, const int* selected, const QsaHeads& h, const QsaRows& rows,
                            const QsaAttend& how, const Launch& L, const QsaHostCells& host) {
  using kv_storage::KvFormat;
  const int n = rows.n, hd = h.hd;
  if (n <= 0) return;
  if (rows.first < 0 || rows.rows < 0 || (rows.rows > 0 && rows.first + n > rows.rows))
    throw std::invalid_argument("qsa_selected_attention: rows [first, first + n) past those of their pass");
  const int pass_rows = rows.rows > 0 ? rows.rows : rows.first + n;
  const KvFormat fmt = h.kv.format();
  if (host.spill.k && host.spill.format() != fmt)
    throw std::logic_error("flyx-cuda: QSA spill cells in another K/V format");
  const QsaExactWindow& exact = host.exact;
  if (fmt == KvFormat::nvfp4 && exact.host_store != kQsaStoreExact)
    throw std::logic_error("flyx-cuda: QSA NVFP4 K/V requires qsa_host_store=exact");
  if (how.tensor_cores && !rows.tree && !(exact.host_store && !host.map) &&
      (hd == 32 || hd == 64 || hd == 128 || hd == 256)) {
    if (how.stage_q8 && (!L.scratch || L.round_rows || hd % 32 != 0 || pass_rows <= FLYX_MAX_ROWS))
      throw std::invalid_argument(
          "qsa_selected_attention: a prompt pass's Q8 output needs a scratch, hd % 32 == 0 and more than FLYX_MAX_ROWS "
          "rows");
    return qsa_attend_pass({ix, selected, h, host, L, rows.p, nullptr, rows.first, n},
                           how.stage_q8 ? split_out(L, pass_rows, h.nh * hd, true) : Out{});
  }
  // The decode / narrow kernel: its splits by the layer's keep alone, and FLYX_MAX_ROWS rows a launch where it splits
  // (what `part` holds: the rows' output does not depend on which launch takes them).
  const int splits = how.part ? qsa_decode_splits(ix.keep, ix.group, how.max_splits) : 1;
  if (how.stage_q8 && (!L.scratch || splits <= 1 || hd % 32 != 0 || hd > 256))
    throw std::invalid_argument(
        "qsa_selected_attention: Q8 staging requires a scratch, splits > 1, hd % 32 == 0, and hd <= 256");
  const Out combined = how.stage_q8 ? split_out(L, pass_rows, h.nh * hd, true) : Out{h.out};
  // The tensor cores where asked (rows_mma) and the kernel takes the shape, except over a rounded host store: the
  // on-the-fly store rounding of positions no slot holds is the float32 kernel's alone, and whether a call needs it
  // follows its row count (round_fallback), so such a layer keeps the float32 kernel at every row count (a row's
  // kernel, like its bits, never depends on the rows beside it).
  const int tc_parts = exact.host_store ? 0 : qsa_decode_tc_parts(how.tc_parts, h.nh, h.nkv, hd);
  const bool rounded = exact.host_store && (!host.map || exact.round_fallback);
  const int step = splits > 1 ? FLYX_MAX_ROWS : n;
  for (int at = 0; at < n; at += step) {
    const QsaAttendCall c{ix, selected + size_t(at) * ix.keep, h, host, L, rows.p, rows.tree, rows.first + at,
                          std::min(step, n - at)};
    with_qsa_head_dim(hd, [&](auto d) {
      with_kv_format(fmt, [&](auto f) {
        launch_rows<decltype(d)::value, decltype(f)::value>(c, how.part, splits, tc_parts, rounded);
      });
    });
    if (splits > 1)
      launch_dependent(k_qsa_attend_combine, dim3(h.nh, c.n), dim3(std::min(256, std::max(32, hd))), L, how.part,
                       h.gate, h.ld_gate, combined, h.nh, hd, c.first, splits);
  }
}

void indexed_attention(const SparseIndex& ix, float* proj, const IndexCache& cache, const QsaPicks& picks,
                       const QsaHeads& h, int rows, const DevParams* p, const TreeRows* tree, const QsaAttend& how,
                       const Launch& L, int attend_tile, const QsaCache* qsa, int position) {
  if (rows <= 0) return;
  qsa_write_index(ix, proj, cache, rows, p, tree, L);
  QsaPicks to = picks;
  if (to.tile <= 0) to.tile = rows;
  const int step = std::max(to.tile, attend_tile);
  QsaHostCells host;
  if (qsa) {
    host.map = qsa->map;
    host.spill = qsa->spill;
    if (qsa->host_store)
      host.exact = {qsa->sink, qsa->exact_window, qsa->host_store, rows > qsa->exact_window - ix.group + 1};
  }
  for (int first = 0; first < rows; first += step) {
    const int n = std::min(step, rows - first);
    // The attention writes these rows only after selection, on this stream. Earlier tiles' outputs stay live.
    to.keys = h.out ? h.out + size_t(first) * h.nh * h.hd : nullptr;
    to.key_bytes = size_t(n) * h.nh * h.hd * sizeof(float);
    qsa_score_and_select(ix, proj, cache, {first, n, p, tree, rows}, to, L, how.tensor_cores);
    // K/V in host memory: the cache's slots and spill cells hold kQsaCacheTile rows' groups at a time.  The same
    // kernels as on the device, cut at multiples of kQsaCacheTile positions as their blocks are: the same bits.
    for (int at = 0, m; at < n; at += m) {
      m = qsa ? std::min(kQsaCacheTile - (position + first + at) % kQsaCacheTile, n - at) : n;
      const int* const selected = to.selected + size_t(at) * ix.keep;
      if (qsa) qsa_prepare(*qsa, selected, first + at, m, rows, h.kv, p, tree, L.st);
      qsa_selected_attention(ix, selected, h, {first + at, m, p, tree, rows}, how, L, host);
    }
  }
}

}  // namespace flyx::cuda
