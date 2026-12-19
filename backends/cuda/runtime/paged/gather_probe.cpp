// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/regions/paged_separate_gather.h"
#include "backends/cuda/runtime/paged/gather_reserve.h"
#include "backends/cuda/runtime/working_set.h"
#include "backends/cuda/runtime/cuda_alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace flyx::cuda::paged {

namespace {
// The layout class of a paged expert layer, as its gather runs (layers.cpp): gate|up stacked (the grouped dp4a
// branch) or stored apart (paged_separate_gather.h).  Each class is probed, priced and enabled on its own rates.
bool layer_separate(const flyx_bmodel* m, const ExpertLayer& el) {
  return !el.moe_blocks.empty() && std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]).separate_gate_up;
}

// A separately stored layer as the probe runs it: the block's own (paged_separate_layer), on the layer's tables.
PagedSeparateLayer probe_separate_layer(const ExpertLayer& el, const MoeBlock& moe) {
  PagedSeparateLayer l = paged_separate_layer(moe);
  l.group_bases = el.dev_bases;
  l.group_hosts = el.dev_hosts;
  l.resident = el.dev_resident;
  l.group_experts = el.group_experts;
  return l;
}

// The rows of gather scratch a layer of either class would read for `pairs` pairs, and the bytes the sequences
// reserve for them (state.cpp alloc_rows: mapped_experts().gather_bytes): a layer whose copies do not fit there is
// refused by the flags as by the round, never enabled to run direct.
bool separate_gather_fits(const flyx_bmodel* m, const PagedSeparateLayer& l, int pairs) {
  const size_t avail = paged_gather_bytes(m, pairs);
  return avail > 0 && paged_separate_gather_bytes(l, pairs) <= avail;
}

void probe_gather_class(flyx_bmodel* m, const ExpertLayer& el, const MoeBlock& moe,
                        const std::vector<int>& dev_ids, const std::vector<int>& host_ids, bool separate,
                        PagedGatherRates* out) {
  *out = {};
  out->probed = true;
  const char* cls = separate ? "separate" : "gate|up";
  const int E = el.n_experts, K = std::max(el.top_k, 1), H = moe.hidden, I = moe.inter;
  int R_multi = std::min(8, std::min(FLYX_MAX_ROWS, std::min(E, kGatherPlanPairs) / K));
  if (R_multi < 2) R_multi = 1;
  const PagedSeparateLayer sep = separate ? probe_separate_layer(el, moe) : PagedSeparateLayer{};

  auto gathered_bytes_for = [&](int pairs) -> size_t {
    if (separate) return paged_separate_gather_bytes(sep, pairs);
    const size_t gu_sz = checkpoint_align(size_mul(el.layout.gu_data_stride, size_t(pairs))) +
                         checkpoint_align(size_mul(el.layout.gu_scales_stride, size_t(pairs))) +
                         (el.layout.has_rs ? checkpoint_align(size_mul(sizeof(float), size_t(pairs))) : 0);
    const size_t dn_sz = checkpoint_align(size_mul(el.layout.dn_data_stride, size_t(pairs))) +
                         checkpoint_align(size_mul(el.layout.dn_scales_stride, size_t(pairs))) +
                         (el.layout.has_rs ? checkpoint_align(size_mul(sizeof(float), size_t(pairs))) : 0);
    return std::max(gu_sz, dn_sz);
  };

  size_t free_vram = 0, total_vram = 0;
  if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
    while (R_multi > 1) {
      const size_t need = gathered_bytes_for(R_multi * K) + (32ull << 20);
      if (free_vram >= need + (128ull << 20)) break;
      R_multi = (R_multi > 4) ? 4 : 1;
    }
    if (free_vram < gathered_bytes_for(R_multi * K) + (96ull << 20)) {
      out->refusal = "free VRAM below the probe's scratch";
      if (m->verbose)
        std::fprintf(stderr, "flyx-cuda: paged gather probe skipped (class=%s L%d: %s)\n", cls, el.physical_layer,
                     out->refusal);
      return;
    }
  }

  const int max_R = std::max(1, R_multi);
  const int max_M = max_R * K;
  uint8_t* slab = nullptr;
  cudaStream_t pst = nullptr;
  SideStream gs{};
  cudaEvent_t gather_gate = nullptr, ev0 = nullptr, ev1 = nullptr;

  try {
    MoeScratch sc{};
    sc.chunk_rows = max_R;
    sc.max_experts = E;
    sc.max_top_k = K;
    const size_t gu_or_down = std::max(size_t(2) * size_t(I), size_t(H));
    sc.stage_elems = size_t(max_M) * size_t(std::max(H, I));
    // Pack all 15 probe buffers into one single 256B-aligned cudaMalloc to avoid ~25 ms WDDM alloc/free churn.
    auto a256 = [](size_t n) { return (std::max<size_t>(n, 16) + 255u) & ~size_t(255u); };
    const size_t sz_pairs = a256(size_t(max_M) * sizeof(int));
    const size_t sz_tasks = a256(size_t(std::max(max_M, 256)) * sizeof(MoeTask));
    const size_t sz_down = a256(size_t(max_M) * gu_or_down * sizeof(float));
    const size_t sz_ntasks = a256(sizeof(int));
    const size_t sz_staged = a256(sc.stage_elems * sizeof(bf16));
    const size_t sz_q8d = a256(((sc.stage_elems + 31) / 32) * sizeof(float));
    const size_t sz_q8s = a256(((sc.stage_elems + 15) / 16) * sizeof(float));
    const size_t sz_x = a256(size_t(max_R) * size_t(H) * sizeof(float));
    const size_t sz_act = a256(size_t(max_M) * size_t(I) * sizeof(float));
    const size_t sz_y = a256(size_t(max_R) * size_t(H) * sizeof(float));
    const size_t sz_ids = a256(size_t(max_M) * sizeof(int));
    const size_t sz_weights = a256(size_t(max_M) * sizeof(float));
    const size_t sz_gids = a256(size_t(max_M) * sizeof(int));
    const size_t sz_gslot = a256(size_t(max_M) * sizeof(int));
    const size_t sz_gath = a256(gathered_bytes_for(max_M));
    const size_t total_slab = sz_pairs + sz_tasks + sz_down + sz_ntasks + sz_staged + sz_q8d + sz_q8s + sz_x +
                              sz_act + sz_y + sz_ids + sz_weights + sz_gids + sz_gslot + sz_gath;
    CK(cuda_alloc_device(&slab, total_slab));
    size_t off = 0;
    auto take = [&](size_t sz) -> void* {
      uint8_t* p = slab + off;
      off += sz;
      return p;
    };
    sc.pairs = static_cast<int*>(take(sz_pairs));
    sc.tasks = static_cast<MoeTask*>(take(sz_tasks));
    sc.down_buf = static_cast<float*>(take(sz_down));
    sc.n_tasks = static_cast<int*>(take(sz_ntasks));
    auto* staged = static_cast<uint8_t*>(take(sz_staged));
    sc.q8_a = reinterpret_cast<int8_t*>(staged);
    sc.bf16_a = reinterpret_cast<bf16*>(staged);
    sc.q8_d = static_cast<float*>(take(sz_q8d));
    sc.q8_s = static_cast<float*>(take(sz_q8s));

    auto* x = static_cast<float*>(take(sz_x));
    auto* act = static_cast<float*>(take(sz_act));
    auto* y = static_cast<float*>(take(sz_y));
    auto* ids = static_cast<int*>(take(sz_ids));
    auto* weights = static_cast<float*>(take(sz_weights));
    auto* gather_ids = static_cast<int*>(take(sz_gids));
    auto* gather_slot = static_cast<int*>(take(sz_gslot));
    auto* gathered = static_cast<uint8_t*>(take(sz_gath));

    CK(cudaStreamCreateWithFlags(&pst, cudaStreamNonBlocking));
    create_side(&gs);
    CK(cudaEventCreateWithFlags(&gather_gate, cudaEventDisableTiming));
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    Launch L{pst, nullptr, &m->opt.kernels, nullptr, nullptr};
    L.round_rows = true;

    // The shapes the class's rounds gather (the same predicate as the layer's round): a refused shape is not timed
    // and keeps a zero rate, so no layer of it is ever priced as gathering.
    if (separate) {
      if (const char* why = paged_separate_gather_refusal(sep, 1, &sc, L)) throw std::runtime_error(why);
    } else if (!moe_grouped_dp4a_takes(moe.gate_up, 1, K, H, &sc, L) ||
               !moe_grouped_dp4a_takes(moe.down, 1, K, I, &sc, L)) {
      throw std::runtime_error("not grouped dp4a");
    }

    std::vector<float> xh(size_t(max_R) * size_t(H));
    std::mt19937 rng(17);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (float& v : xh) v = dist(rng);
    const std::vector<float> wh(size_t(max_M), 1.f / float(K));
    CK(cudaMemcpyAsync(x, xh.data(), xh.size() * sizeof(float), cudaMemcpyHostToDevice, pst));
    CK(cudaMemcpyAsync(weights, wh.data(), wh.size() * sizeof(float), cudaMemcpyHostToDevice, pst));

    const ExpertGroupTable gt_gu{el.dev_bases,          el.layout.gu_data_off, el.layout.gu_scales_off,
                                 el.layout.gu_rs_off,   el.group_experts,      int(el.layout.has_rs)};
    const ExpertGroupTable gt_dn{el.dev_bases,          el.layout.dn_data_off, el.layout.dn_scales_off,
                                 el.layout.dn_rs_off,   el.group_experts,      int(el.layout.has_rs)};
    const bool fused = moe_act_base(moe.act);

    auto make_copies = [&](const ExpertMat& tmpl, size_t data_off, size_t scales_off, size_t rs_off,
                           size_t data_stride, size_t scales_stride, int M, GroupedGatherPlanes* out_planes) {
      GroupedGatherPlanes& pl = *out_planes;
      pl = {};
      pl.group_experts = el.group_experts;
      const size_t scale_at = checkpoint_align(size_mul(data_stride, size_t(M)));
      const size_t gains_at = scale_at + checkpoint_align(size_mul(scales_stride, size_t(M)));
      auto add_plane = [&](auto& ptr, size_t g_off, size_t stride, size_t dst_off) {
        if (!ptr || !stride) return;
        const int blocks = int(std::min<size_t>(128, (stride + 2047) / 2048));
        pl.plane[pl.count++] = {el.dev_hosts, g_off, gathered + dst_off, stride, blocks};
        pl.blocks += blocks;
        ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(gathered + dst_off);
      };
      ExpertMat c = tmpl;
      c.n_experts = M;
      if (c.blk.data) c.blk.rows = M * c.N;
      add_plane(c.w, data_off, data_stride, 0);
      add_plane(c.q, data_off, data_stride, 0);
      add_plane(c.blk.data, data_off, data_stride, 0);
      add_plane(c.s, scales_off, scales_stride, scale_at);
      add_plane(c.blk.scales, scales_off, scales_stride, scale_at);
      if (el.layout.has_rs) add_plane(c.rs, rs_off, sizeof(float), gains_at);
      return c;
    };

    auto copy_beside = [&](const GroupedGatherPlanes& planes, int M, cudaEvent_t copied) {
      CK(cudaEventRecord(gs.fork, pst));
      CK(cudaStreamWaitEvent(gs.st, gs.fork, 0));
      gather_copy_grouped(planes, ids, gather_slot, M, gs.st);
      CK(cudaEventRecord(copied, gs.st));
    };

    // The separate class's rounds, direct and gathered, exactly as the layer runs them (paged_separate_gather.h).
    auto separate_round = [&](int R, bool use_gather) {
      PagedSeparateRound r;
      r.x = x;
      r.ids = ids;
      r.weights = weights;
      r.rows = R;
      r.gu = sc.down_buf;
      r.act = act;
      r.out = y;
      r.accumulate = false;
      r.sc = &sc;
      r.L = L;
      r.exact_situ = moe_situ_exact(L, R, moe.gate_up);
      r.gather_ids = gather_ids;
      r.gather_slot = gather_slot;
      r.gathered = gathered;
      r.gathered_bytes = sz_gath;
      r.side = gs;
      r.copied = gather_gate;
      if (use_gather) run_paged_separate_gather(sep, r);
      else run_paged_separate_direct(sep, r, fused);
    };

    auto time_pair = [&](int R, int n_cold, double* d_med, double* g_med, double* diff_med) {
      const int M = R * K;
      GroupedGatherPlanes gate_planes, down_planes;
      const ExpertMat gate_copies = separate ? ExpertMat{}
                                             : make_copies(moe.gate_up, el.layout.gu_data_off,
                                                           el.layout.gu_scales_off, el.layout.gu_rs_off,
                                                           el.layout.gu_data_stride, el.layout.gu_scales_stride, M,
                                                           &gate_planes);
      const ExpertMat down_copies = separate ? ExpertMat{}
                                             : make_copies(moe.down, el.layout.dn_data_off, el.layout.dn_scales_off,
                                                           el.layout.dn_rs_off, el.layout.dn_data_stride,
                                                           el.layout.dn_scales_stride, M, &down_planes);
      auto run_once = [&](bool use_gather) -> double {
        CK(cudaEventRecord(ev0, pst));
        if (separate) {
          separate_round(R, use_gather);
        } else if (use_gather) {
          gather_plan(ids, M, el.dev_resident, E, M, gather_ids, gather_slot, pst);
          MoeStaged gu_staged = MoeStaged::none;
          MoeStaged dn_staged = MoeStaged::none;
          copy_beside(gate_planes, M, gather_gate);
          moe_bank_gate_up_grouped(x, H, moe.gate_up, gt_gu, gather_ids, R, K, I, H, moe.act, fused,
                                   fused ? act : sc.down_buf, fused ? I : 2 * I, &sc, L, false, nullptr,
                                   BankRange{0, E, &gu_staged});
          CK(cudaStreamWaitEvent(pst, gather_gate, 0));
          moe_bank_gate_up(x, H, gate_copies, gather_ids, R, K, I, H, moe.act, fused, fused ? act : sc.down_buf,
                           fused ? I : 2 * I, &sc, L, /*q8_ready=*/true, nullptr, BankRange{E, M, &gu_staged});
          copy_beside(down_planes, M, gs.join);
          if (!fused)
            moe_act_rows(sc.down_buf, 2 * I, I, moe.act, gather_ids, act, I, M, pst,
                         moe_situ_exact(L, R, moe.gate_up));
          moe_bank_down_grouped(act, I, moe.down, gt_dn, gather_ids, weights, R, K, H, I, y, H, false, &sc, L, nullptr,
                                0, {BankRange{0, E, &dn_staged}, true}, false);
          CK(cudaStreamWaitEvent(pst, gs.join, 0));
          moe_bank_down(act, I, down_copies, gather_ids, weights, R, K, H, I, y, H, false, &sc, L, nullptr, 0,
                        {BankRange{E, M, &dn_staged}, true}, nullptr, /*q8_ready=*/true);
          moe_sum_slots(sc.down_buf, weights, R, K, H, y, false, pst);
        } else {
          const int grouped = moe_bank_gate_up_grouped(x, H, moe.gate_up, gt_gu, ids, R, K, I, H, moe.act, fused,
                                                       fused ? act : sc.down_buf, fused ? I : 2 * I, &sc, L, false,
                                                       nullptr, BankRange{});
          if (!fused)
            moe_act_rows(sc.down_buf, 2 * I, I, moe.act, ids, act, I, M, pst, moe_situ_exact(L, R, moe.gate_up));
          moe_bank_down_grouped(act, I, moe.down, gt_dn, ids, weights, R, K, H, I, y, H, false, &sc, L, nullptr,
                                grouped, {BankRange{}, false}, false);
        }
        CK(cudaEventRecord(ev1, pst));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        return double(ms);
      };
      constexpr int kWarmup = 1;
      constexpr int kReps = 3;
      std::vector<double> d_samples, g_samples, diff_samples;
      d_samples.reserve(kReps);
      g_samples.reserve(kReps);
      diff_samples.reserve(kReps);
      std::vector<int> h_ids(size_t(M), 0);
      for (int rep = 0; rep < kWarmup + kReps; ++rep) {
        // Rotate cold & resident expert IDs per rep and alternate direct/gather order on identical routing vectors
        // so transient PCIe/WDDM jitter and L2 cache warmth cancel out symmetrically.
        for (int r = 0; r < R; ++r) {
          for (int k = 0; k < K; ++k) {
            const size_t idx = (size_t(rep) * size_t(K) + size_t(r) * 3u + size_t(k)) % dev_ids.size();
            h_ids[size_t(r * K + k)] = dev_ids[idx];
          }
        }
        if (n_cold > 0) {
          for (int c = 0; c < n_cold; ++c) {
            const int cid = host_ids[(size_t(rep) * size_t(n_cold) + size_t(c)) % host_ids.size()];
            const int row = c % R;
            const int slot = (c / R) % K;
            h_ids[size_t(row * K + slot)] = cid;
            if (R > 1 && c < R) {
              const int row2 = (row + 1) % R;
              const int slot2 = (slot + 1) % K;
              h_ids[size_t(row2 * K + slot2)] = cid;
            }
          }
        }
        CK(cudaMemcpyAsync(ids, h_ids.data(), size_t(M) * sizeof(int), cudaMemcpyHostToDevice, pst));
        double d_ms = 0.0, g_ms = 0.0;
        if ((rep & 1) == 0) {
          d_ms = run_once(false);
          g_ms = run_once(true);
        } else {
          g_ms = run_once(true);
          d_ms = run_once(false);
        }
        if (rep >= kWarmup) {
          d_samples.push_back(d_ms);
          g_samples.push_back(g_ms);
          diff_samples.push_back(d_ms - g_ms);
        }
      }
      auto median = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
      };
      *d_med = median(d_samples);
      *g_med = median(g_samples);
      *diff_med = median(diff_samples);
    };

    const int n1 = std::min<int>(2, std::min<int>(K, int(host_ids.size())));
    double d1_0 = 0.0, g1_0 = 0.0, diff1_0 = 0.0;
    double d1_c = 0.0, g1_c = 0.0, diff1_c = 0.0;
    time_pair(1, 0, &d1_0, &g1_0, &diff1_0);
    time_pair(1, n1, &d1_c, &g1_c, &diff1_c);
    const double floor1 = std::max(0.002, 0.015 * d1_0);
    out->r1_overhead = std::max(floor1, -diff1_0);
    const double slope1 = (diff1_c - diff1_0) / double(n1);
    out->r1_save = (slope1 > floor1) ? slope1 : 0.0;

    double dM_0 = 0.0, dM_c = 0.0, gM_0 = 0.0, gM_c = 0.0, diffM_0 = 0.0, diffM_c = 0.0;
    int cM = 0;
    const char* multi_refusal = nullptr;
    if (R_multi <= 1) {
      multi_refusal = "one row fits";
    } else if (separate) {
      multi_refusal = paged_separate_gather_refusal(sep, R_multi, &sc, L);
    } else if (!moe_grouped_dp4a_takes(moe.gate_up, R_multi, K, H, &sc, L) ||
               !moe_grouped_dp4a_takes(moe.down, R_multi, K, I, &sc, L)) {
      multi_refusal = "not grouped dp4a";
    }
    if (!multi_refusal) {
      cM = std::min<int>(int(host_ids.size()), std::max(2, std::min(K, 8)));
      time_pair(R_multi, 0, &dM_0, &gM_0, &diffM_0);
      time_pair(R_multi, cM, &dM_c, &gM_c, &diffM_c);
      const double floorM = std::max(0.003, 0.015 * dM_0);
      out->multi_overhead = std::max(floorM, -diffM_0);
      const double slopeM = (diffM_c - diffM_0) / double(cM);
      out->multi_save = (slopeM > floorM) ? slopeM : 0.0;
      out->multi_rows = R_multi;
    }

    if (m->verbose) {
      std::fprintf(stderr,
                   "flyx-cuda: paged gather probe (class=%s L%d, R=1/%d, c=%d/%d): r1 direct=%.1f/%.1f us "
                   "gather=%.1f/%.1f us (ovh=%.1f save=%.1f us/cold -> %s); multi direct=%.1f/%.1f us "
                   "gather=%.1f/%.1f us (ovh=%.1f save=%.1f us/cold -> %s%s)\n",
                   cls, el.physical_layer, R_multi, n1, cM, d1_0 * 1e3, d1_c * 1e3, g1_0 * 1e3, g1_c * 1e3,
                   out->r1_overhead * 1e3, out->r1_save * 1e3, out->r1_save > 0.0 ? "saves; priced per layer" : "no saving",
                   dM_0 * 1e3, dM_c * 1e3, gM_0 * 1e3, gM_c * 1e3, out->multi_overhead * 1e3, out->multi_save * 1e3,
                   multi_refusal ? "not probed: " : (out->multi_save > 0.0 ? "saves; priced per layer" : "no saving"),
                   multi_refusal ? multi_refusal : "");
    }
  } catch (const std::exception& e) {
    out->r1_save = 0.0;
    out->multi_save = 0.0;
    out->refusal = "refused or failed";
    if (m->verbose) {
      std::fprintf(stderr, "flyx-cuda: paged gather probe skipped (class=%s L%d: %s)\n", cls, el.physical_layer,
                   e.what());
    }
  }
  if (ev0) cudaEventDestroy(ev0);
  if (ev1) cudaEventDestroy(ev1);
  if (gather_gate) cudaEventDestroy(gather_gate);
  destroy_side(gs);
  if (pst) cudaStreamDestroy(pst);
  if (slab) cudaFree(slab);
  cudaGetLastError();
}
}  // namespace

void measure_paged_gather(flyx_bmodel* m, PagedWeightsState& st,
                          const std::unordered_map<int, uint8_t*>* high_zone_dev_ptrs) {
  st.paged_gather_measured = true;
  st.r1_gather_overhead = 0.0;
  st.r1_gather_save_per_cold = 0.0;
  st.multi_gather_overhead = 0.0;
  st.multi_gather_save_per_cold = 0.0;
  st.sep_gather = {};
  if (!m || st.from_test || !m->opt.expert_overlap || !m->opt.expert_gather) {
    if (m && m->verbose && !st.from_test)
      std::fprintf(stderr, "flyx-cuda: paged gather probe skipped (%s off)\n",
                   !m->opt.expert_overlap ? "expert_overlap" : "expert_gather");
    return;
  }

  bool any_class_unprobed = false;
  for (const bool separate : {false, true}) {
    const ExpertLayer* probe_el = nullptr;
    const MoeBlock* probe_moe = nullptr;
    std::vector<int> dev_ids;
    std::vector<int> host_ids;
    int class_layers = 0;
    const char* why_none = "no layer with resident and GPU-readable host experts";
    for (const auto& el : st.expert_layers) {
      if (el.moe_blocks.empty() || layer_separate(m, el) != separate) continue;
      ++class_layers;
      if (el.biased || el.group_experts <= 0 || !el.dev_bases || !el.dev_hosts || !el.dev_resident ||
          int(el.last_resident.size()) != el.n_experts) {
        continue;
      }
      const auto& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
      if (moe.act.bias || moe.down_b || moe.lora) continue;
      if (separate) {
        if (const char* why = paged_separate_gather_shape_refusal(probe_separate_layer(el, moe), &m->opt.kernels)) {
          why_none = why;
          continue;
        }
      }
      std::vector<int> d_ids, h_ids;
      for (const auto& ge : el.groups) {
        const bool in_hz = high_zone_dev_ptrs && high_zone_dev_ptrs->count(ge.tid) != 0;
        for (int e = ge.first_expert; e < ge.first_expert + ge.count && e < el.n_experts; ++e) {
          if (high_zone_dev_ptrs ? in_hz : (el.last_resident[size_t(e)] != 0)) d_ids.push_back(e);
          else if (ge.host_ptr && ge.gpu_accessible) h_ids.push_back(e);
        }
      }
      if (int(d_ids.size()) >= std::max(el.top_k, 1) && h_ids.size() >= 2) {
        probe_el = &el;
        probe_moe = &moe;
        dev_ids = std::move(d_ids);
        host_ids = std::move(h_ids);
        break;
      }
    }
    if (class_layers == 0) continue;
    if (!probe_el || !probe_moe) {
      any_class_unprobed = true;
      if (m->verbose)
        std::fprintf(stderr, "flyx-cuda: paged gather probe: no probe layer (class=%s, %d layers: %s)%s\n",
                     separate ? "separate" : "gate|up", class_layers, why_none,
                     high_zone_dev_ptrs ? "; retried at the first decode publish" : "");
      continue;
    }

    const ExpertLayer& el = *probe_el;
    bool restore_probe_tables = false;
    if (high_zone_dev_ptrs) {
      std::vector<const uint8_t*> tmp_bases(el.groups.size(), nullptr);
      std::vector<uint8_t> tmp_res(size_t(el.n_experts), 0);
      for (size_t gi = 0; gi < el.groups.size(); ++gi) {
        const auto& ge = el.groups[gi];
        const auto hit = high_zone_dev_ptrs->find(ge.tid);
        if (hit != high_zone_dev_ptrs->end()) {
          tmp_bases[gi] = hit->second;
          for (int e = ge.first_expert; e < ge.first_expert + ge.count && e < el.n_experts; ++e)
            tmp_res[size_t(e)] = 1;
        } else {
          tmp_bases[gi] = ge.host_ptr ? ge.host_ptr : el.last_bases[gi];
        }
      }
      TransferLanes& lanes = m->paged->lanes();
      (void)lanes.h2d([&](cudaStream_t s) {
        CK(cudaMemcpyAsync(el.dev_bases, tmp_bases.data(), tmp_bases.size() * sizeof(const uint8_t*),
                           cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(el.dev_resident, tmp_res.data(), tmp_res.size() * sizeof(uint8_t), cudaMemcpyHostToDevice,
                           s));
      });
      lanes.sync(FenceStream::kH2DCritical);
      restore_probe_tables = true;
    }
    PagedGatherRates rates;
    probe_gather_class(m, el, *probe_moe, dev_ids, host_ids, separate, &rates);
    if (separate) {
      st.sep_gather = rates;
    } else {
      st.r1_gather_overhead = rates.r1_overhead;
      st.r1_gather_save_per_cold = rates.r1_save;
      st.multi_gather_overhead = rates.multi_overhead;
      st.multi_gather_save_per_cold = rates.multi_save;
      if (rates.multi_save > 0.0 || rates.multi_overhead > 0.0) st.multi_gather_probe_rows = rates.multi_rows;
    }
    if (restore_probe_tables) {
      // Best effort, as before: a failed restore leaves the probe's tables, which the next bind rewrites.
      try {
        TransferLanes& lanes = m->paged->lanes();
        (void)lanes.h2d([&](cudaStream_t s) {
          (void)cudaMemcpyAsync(el.dev_bases, el.last_bases.data(), el.last_bases.size() * sizeof(const uint8_t*),
                                cudaMemcpyHostToDevice, s);
          (void)cudaMemcpyAsync(el.dev_resident, el.last_resident.data(),
                                el.last_resident.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, s);
        });
        lanes.sync(FenceStream::kH2DCritical);
      } catch (...) {
        (void)cudaGetLastError();
      }
    }
  }
  if (high_zone_dev_ptrs && any_class_unprobed) st.paged_gather_measured = false;  // retry on first decode publish
  cudaGetLastError();
}

void update_paged_gather_flags(flyx_bmodel* m, PagedWeightsState& st, bool* any_ptr_changed) {
  if (!m || st.expert_layers.empty()) return;
  // Each layer priced on its class's probe (gate|up stacked, or stored apart): the rates of the rounds it runs.
  PagedGatherRates fused_rates;
  fused_rates.r1_overhead = st.r1_gather_overhead;
  fused_rates.r1_save = st.r1_gather_save_per_cold;
  fused_rates.multi_overhead = st.multi_gather_overhead;
  fused_rates.multi_save = st.multi_gather_save_per_cold;
  fused_rates.multi_rows = st.multi_gather_probe_rows;
  fused_rates.probed = st.paged_gather_measured;
  auto rates_of = [&](bool separate) -> const PagedGatherRates& { return separate ? st.sep_gather : fused_rates; };
  const bool need_hist =
      !st.from_test && (fused_rates.r1_save > 0.0 || fused_rates.multi_save > 0.0 || st.sep_gather.r1_save > 0.0 ||
                        st.sep_gather.multi_save > 0.0);
  // Reuse the pinned histogram buffer freshly fetched by read_paged_router_hits when valid, else batch all
  // per-layer route_histogram D2H copies into ONE non-blocking pinned transfer on hist_stream (avoiding 24x
  // synchronous pageable WDDM D2H stalls after bind_active_class_objects).
  bool hist_ready = false;
  if (need_hist) {
    if (st.hist_cached_for_gather && st.host_hist_pinned && st.hist_offsets.size() == st.expert_layers.size()) {
      hist_ready = true;
    } else {
      if (!st.hist_stream) (void)cudaStreamCreateWithFlags(&st.hist_stream, cudaStreamNonBlocking);
      st.hist_offsets.assign(st.expert_layers.size(), 0);
      size_t total_u32 = 0;
      for (size_t li = 0; li < st.expert_layers.size(); ++li) {
        st.hist_offsets[li] = total_u32;
        if (st.expert_layers[li].route_histogram && st.expert_layers[li].n_experts > 0) {
          total_u32 += size_t(st.expert_layers[li].n_experts) * 2u;
        }
      }
      if (total_u32 > st.host_hist_cap && total_u32 > 0) {
        if (st.host_hist_pinned) {
          (void)cudaFreeHost(st.host_hist_pinned);
          st.host_hist_pinned = nullptr;
          st.host_hist_cap = 0;
        }
        if (cuda_alloc_pinned(&st.host_hist_pinned, total_u32 * sizeof(uint32_t)) == cudaSuccess) {
          st.host_hist_cap = total_u32;
        } else {
          (void)cudaGetLastError();
        }
      }
      if (st.hist_stream && st.host_hist_pinned && total_u32 > 0) {
        bool any_enqueued = false;
        bool ok = true;
        for (size_t li = 0; li < st.expert_layers.size(); ++li) {
          const auto& el = st.expert_layers[li];
          if (el.resident_experts >= el.n_experts || el.biased || !el.route_histogram || el.n_experts <= 0) continue;
          if (cudaMemcpyAsync(st.host_hist_pinned + st.hist_offsets[li], el.route_histogram,
                              size_t(2 * el.n_experts) * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                              st.hist_stream) != cudaSuccess) {
            ok = false;
            break;
          }
          any_enqueued = true;
        }
        if (ok && any_enqueued) {
          hist_ready = (cudaStreamSynchronize(st.hist_stream) == cudaSuccess);
        }
      }
    }
  }
  st.hist_cached_for_gather = false;
  std::vector<uint8_t> want_r1_vec(st.expert_layers.size(), 0);
  std::vector<uint8_t> want_multi_vec(st.expert_layers.size(), 0);
  double total_multi_net_ms = 0.0;
  int max_K = 0, max_E = 0, r_multi_wanted = 2;
  size_t total_visits = 0;
  // Evidence for verbose: per class [0] gate|up, [1] separate, the layers that could gather, those enabled, and why
  // the others were not (the last reason seen).
  int class_layers[2] = {0, 0}, class_r1[2] = {0, 0}, class_multi[2] = {0, 0};
  const char* class_refusal[2] = {nullptr, nullptr};
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const auto& el = st.expert_layers[li];
    const int E = el.n_experts;
    const int K = std::max(el.top_k, 1);
    max_K = std::max(max_K, K);
    max_E = std::max(max_E, E);
    total_visits += el.moe_blocks.size();
    const bool want_all_res = (el.resident_experts >= E);
    const bool separate = layer_separate(m, el);
    const PagedGatherRates& rates = rates_of(separate);
    const int r_multi = std::max(rates.multi_rows, 2);
    if (!el.moe_blocks.empty()) ++class_layers[separate];
    // A separately stored layer gathers through paged_separate_gather.h: the layer's own shape, and copies of all
    // three projections within the scratch the sequences reserve (the round checks both again and runs direct when
    // either fails, so a layer failing them here is never enabled and never priced as gathering).
    bool r1_fits = true, multi_fits = true;
    if (separate && !want_all_res && !el.biased && !el.moe_blocks.empty()) {
      const PagedSeparateLayer sl =
          paged_separate_layer(std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]));
      if (const char* why = paged_separate_gather_shape_refusal(sl, &m->opt.kernels)) {
        r1_fits = multi_fits = false;
        class_refusal[1] = why;
      } else {
        r1_fits = separate_gather_fits(m, sl, K);
        multi_fits = separate_gather_fits(m, sl, r_multi * K);
        if (!r1_fits || !multi_fits) class_refusal[1] = "copies past the reserved gather scratch";
      }
    }
    bool want_r1 = false;
    bool want_multi = false;
    if (!want_all_res && !el.biased && (r1_fits || multi_fits) && (rates.r1_save > 0.0 || rates.multi_save > 0.0)) {
      std::vector<double> p(size_t(E), 0.0);
      double p_sum = 0.0;
      if (hist_ready && st.host_hist_pinned && li < st.hist_offsets.size() && el.route_histogram &&
          st.hist_offsets[li] + size_t(2 * E) <= st.host_hist_cap) {
        const uint32_t* hist_buf = st.host_hist_pinned + st.hist_offsets[li];
        // Prefer decode counts [E..2E) when available, else prompt counts [0..E).
        double dec_sum = 0.0, pf_sum = 0.0;
        for (int e = 0; e < E; ++e) {
          pf_sum += double(hist_buf[size_t(e)]);
          dec_sum += double(hist_buf[size_t(E + e)]);
        }
        if (dec_sum > 0.0) {
          for (int e = 0; e < E; ++e) p[size_t(e)] = double(hist_buf[size_t(E + e)]) / dec_sum;
          p_sum = 1.0;
        } else if (pf_sum > 0.0) {
          for (int e = 0; e < E; ++e) p[size_t(e)] = double(hist_buf[size_t(e)]) / pf_sum;
          p_sum = 1.0;
        }
      }
      if (!(p_sum > 0.0) && int(el.prior_scores.size()) == E) {
        p = el.prior_scores;
        p_sum = 1.0;
      }
      if (!(p_sum > 0.0) && E > 0) {
        std::fill(p.begin(), p.end(), 1.0 / double(E));
      }
      double p_cold = 0.0;
      double exp_distinct_multi = 0.0;
      for (int e = 0; e < E && e < int(el.last_resident.size()); ++e) {
        if (el.last_resident[size_t(e)]) continue;
        p_cold += p[size_t(e)];
        const double hit1 = std::min(1.0, double(K) * p[size_t(e)]);
        exp_distinct_multi += 1.0 - std::pow(1.0 - hit1, double(r_multi));
      }
      const double exp_cold_r1 = double(K) * p_cold;
      want_r1 = r1_fits && rates.r1_save > 0.0 && exp_cold_r1 * rates.r1_save >= rates.r1_overhead;
      const double multi_net_ms = exp_distinct_multi * rates.multi_save - rates.multi_overhead;
      want_multi = multi_fits && rates.multi_save > 0.0 && multi_net_ms >= 0.0;
      if (want_multi) {
        total_multi_net_ms += multi_net_ms * double(std::max<size_t>(1, el.moe_blocks.size()));
        r_multi_wanted = std::max(r_multi_wanted, r_multi);
      }
      if (!want_r1 && !want_multi && !class_refusal[separate])
        class_refusal[separate] = "expected cold routes below the measured overhead";
    } else if (!want_all_res && !el.biased && !class_refusal[separate]) {
      class_refusal[separate] = rates.probed ? (rates.refusal ? rates.refusal : "no measured saving") : "not probed";
    }
    want_r1_vec[li] = uint8_t(want_r1);
    want_multi_vec[li] = uint8_t(want_multi);
  }
  // Multi-row gather reserves a permanent per-session bounce buffer (r_multi * K experts), displacing resident
  // experts from VRAM. Disable multi-row gather unless its aggregate per-round saving exceeds the conservative
  // PCIe opportunity cost of the experts that bounce buffer displaces.
  const size_t gather_b = (max_K > 0 && r_multi_wanted > 0) ? paged_gather_bytes(m, r_multi_wanted * max_K) : 0;
  if (total_multi_net_ms > 0.0 && gather_b > 0 && max_K > 0 && max_E > 0 && !st.expert_layers.empty()) {
    const int r_multi = r_multi_wanted;
    const double eff_read_ms_b = 1.0 / (60.0 * 1e6);
    const double avg_visits = double(std::max<size_t>(total_visits, st.expert_layers.size())) /
                              double(st.expert_layers.size());
    const double vram_opp_ms =
        0.25 * (double(gather_b) * eff_read_ms_b) * (double(r_multi * max_K) / double(max_E)) * avg_visits;
    if (total_multi_net_ms < vram_opp_ms) {
      std::fill(want_multi_vec.begin(), want_multi_vec.end(), uint8_t(0));
    }
  }
  bool changed = false;
  st.gather_flags_published = true;
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const auto& el = st.expert_layers[li];
    const bool want_r1 = want_r1_vec[li] != 0;
    const bool want_multi = want_multi_vec[li] != 0;
    const bool separate = layer_separate(m, el);
    class_r1[separate] += int(want_r1);
    class_multi[separate] += int(want_multi);
    for (int blk : el.moe_blocks) {
      auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
      if (moe.paged_gather_r1 != want_r1) {
        moe.paged_gather_r1 = want_r1;
        changed = true;
        if (any_ptr_changed) *any_ptr_changed = true;
      }
      if (moe.paged_gather_multi != want_multi) {
        moe.paged_gather_multi = want_multi;
        changed = true;
        if (any_ptr_changed) *any_ptr_changed = true;
      }
    }
  }
  if (m->verbose && changed) {
    for (const bool separate : {false, true}) {
      if (!class_layers[separate]) continue;
      const PagedGatherRates& rates = rates_of(separate);
      std::fprintf(stderr,
                   "flyx-cuda: paged gather flags (class=%s): r1 %d/%d layers, multi %d/%d (probe save r1=%.1f "
                   "multi=%.1f us/cold, ovh r1=%.1f multi=%.1f us)%s%s\n",
                   separate ? "separate" : "gate|up", class_r1[separate], class_layers[separate],
                   class_multi[separate], class_layers[separate], rates.r1_save * 1e3, rates.multi_save * 1e3,
                   rates.r1_overhead * 1e3, rates.multi_overhead * 1e3, class_refusal[separate] ? "; not: " : "",
                   class_refusal[separate] ? class_refusal[separate] : "");
    }
  }
}

namespace {

// One separately stored layer's gather reserve, by its own eligibility and the separate class's measured rates
// (gather_reserve.h).  Neither the moe's enabled flags (false until the first decode publish enables them, after a
// first session's sequence is built) nor its paged_all_resident (the prefill plan's, at that build) decides here:
// both are phase=1 / decode facts the build cannot read yet, and update_paged_gather_flags prices the layer again
// for the decode plan when it publishes.  The structural checks are the round's own (layers.cpp sep_gather, via
// paged_separate_gather_shape_refusal) and update's fits (separate_gather_fits against the sequences' scratch).
int reserve_separate_gather_rows_for(const flyx_bmodel* m, const PagedWeightsState& st, const ExpertLayer& el,
                                     int planned_rows) {
  if (el.moe_blocks.empty() || el.biased || el.top_k <= 0 || !layer_separate(m, el)) return 0;
  if (st.from_test || !m->opt.expert_overlap || !m->opt.expert_gather) return 0;
  const MoeBlock& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
  if (moe.paged_groups.empty()) return 0;
  const PagedSeparateLayer sl = paged_separate_layer(moe);
  if (paged_separate_gather_shape_refusal(sl, &m->opt.kernels)) return 0;
  const int K = std::max(el.top_k, 1);
  if (!separate_gather_fits(m, sl, K)) return 0;
  const bool measured = st.sep_gather.probed;
  const int multi_candidate = std::min(planned_rows, std::max(st.sep_gather.multi_rows, 2));
  const bool fits_multi =
      measured && st.sep_gather.multi_save > 0.0 && separate_gather_fits(m, sl, multi_candidate * K);
  return separate_gather_reserve_rows(/*eligible=*/true, measured, st.sep_gather.r1_save > 0.0,
                                      st.sep_gather.multi_save > 0.0, st.sep_gather.multi_rows,
                                      /*fits_r1=*/true, fits_multi, planned_rows);
}

}  // namespace

int max_paged_gather_rows(const flyx_bmodel* m, int planned_rows) {
  if (!has_paged_weights(m) || planned_rows <= 0) return 0;
  const PagedWeightsState& st = *m->paged_weights;
  bool any_r1 = false;
  int best = 0;
  for (const auto& blk : m->blocks) {
    const auto* moe = std::get_if<MoeBlock>(&blk);
    if (!moe || moe->paged_groups.empty()) continue;
    if (moe->separate_gate_up) {
      // Flags already published (a later session): they stay authoritative, whatever the prefill plan now says
      // about residency.  Before the first decode publish they are all false and the reserve below decides.
      best = std::max(best, published_gather_reserve_rows(moe->paged_gather_r1, moe->paged_gather_multi, planned_rows));
      continue;
    }
    if (moe->paged_all_resident) continue;
    if (moe->paged_gather_multi) {
      best = planned_rows;
      break;
    }
    if (moe->paged_gather_r1) any_r1 = true;
  }
  if (any_r1) best = std::max(best, 1);
  // The measured rates decide a separate layer's reserve only until a decode publish priced it (its flags above):
  // after that a layer the flags left off reserves nothing, whatever its class's rates would have reserved.
  if (best < planned_rows && !st.gather_flags_published) {
    for (const auto& el : st.expert_layers) {
      best = std::max(best, reserve_separate_gather_rows_for(m, st, el, planned_rows));
      if (best >= planned_rows) break;
    }
  }
  if (best > 0 && m->verbose && !st.from_test) {
    // Reserved (this sizing) is not enabled (update_paged_gather_flags at the decode publish, printed there) and
    // not run (layers.cpp's round): the three lines are told apart by their wording.
    static std::atomic<bool> told_reserve{false};
    if (!told_reserve.exchange(true))
      std::fprintf(stderr, "flyx-cuda: paged gather scratch reserved rows=%d (flags publish at decode)\n", best);
  }
  return best;
}

bool read_paged_gather_probe(const flyx_bmodel* m, double* r1_ovh_ms, double* r1_save_ms, double* multi_ovh_ms,
                             double* multi_save_ms) {
  if (!m || !m->paged_weights || !m->paged_weights->paged_gather_measured) return false;
  const auto& st = *m->paged_weights;
  int separate_layers = 0;
  for (const auto& el : st.expert_layers) separate_layers += int(layer_separate(m, el));
  if (2 * separate_layers > int(st.expert_layers.size())) {
    if (r1_ovh_ms) *r1_ovh_ms = st.sep_gather.r1_overhead;
    if (r1_save_ms) *r1_save_ms = st.sep_gather.r1_save;
    if (multi_ovh_ms) *multi_ovh_ms = st.sep_gather.multi_overhead;
    if (multi_save_ms) *multi_save_ms = st.sep_gather.multi_save;
    return true;
  }
  if (r1_ovh_ms) *r1_ovh_ms = st.r1_gather_overhead;
  if (r1_save_ms) *r1_save_ms = st.r1_gather_save_per_cold;
  if (multi_ovh_ms) *multi_ovh_ms = st.multi_gather_overhead;
  if (multi_save_ms) *multi_save_ms = st.multi_gather_save_per_cold;
  return true;
}

PagedSeparateLayer paged_separate_layer(const MoeBlock& moe) {
  PagedSeparateLayer l;
  l.gate = moe.gate_up;
  l.up = moe.up;
  l.down = moe.down;
  l.gate_planes = {moe.paged_gu_data_off, moe.paged_gu_scales_off, moe.paged_gu_rs_off, moe.paged_gu_data_stride,
                   moe.paged_gu_scales_stride};
  l.up_planes = {moe.paged_up_data_off, moe.paged_up_scales_off, moe.paged_up_rs_off, moe.paged_up_data_stride,
                 moe.paged_up_scales_stride};
  l.down_planes = {moe.paged_dn_data_off, moe.paged_dn_scales_off, moe.paged_dn_rs_off, moe.paged_dn_data_stride,
                   moe.paged_dn_scales_stride};
  l.group_bases = moe.paged_group_bases_dev;
  l.group_hosts = moe.paged_group_hosts_dev;
  l.resident = moe.paged_resident_dev;
  l.group_experts = moe.paged_group_experts;
  l.has_rs = moe.paged_has_rs;
  l.hidden = moe.hidden;
  l.inter = moe.inter;
  l.n_experts = moe.n_experts;
  l.top_k = moe.top_k;
  l.act = moe.act;
  l.down_bias = moe.down_b != nullptr;
  l.lora = static_cast<bool>(moe.lora);
  return l;
}

}  // namespace flyx::cuda::paged
