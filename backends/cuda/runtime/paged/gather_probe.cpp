// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/regions/paged_gather.h"
#include "backends/cuda/runtime/paged/cuda_handles.h"
#include "backends/cuda/runtime/paged/gather_reserve.h"
#include "backends/cuda/runtime/working_set.h"
#include "backends/cuda/runtime/cuda_alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

namespace flyx::cuda::paged {

namespace {
// The layout class of a paged expert layer (paged_gather.h): gate|up one matrix or stored apart.  Each class is probed,
// priced and enabled on its own rates.
bool layer_separate(const flyx_bmodel* m, const ExpertLayer& el) {
  return !el.moe_blocks.empty() && std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]).separate_gate_up;
}

// A layer as the probe runs it: the block's own (paged_gather_layer), on the layer's tables.
PagedGatherLayer probe_layer(const ExpertLayer& el, const MoeBlock& moe) {
  PagedGatherLayer l = paged_gather_layer(moe);
  l.group_bases = el.dev_bases.get();
  l.group_hosts = el.dev_hosts.get();
  l.resident = el.dev_resident.get();
  l.group_experts = el.group_experts;
  return l;
}

// The rows of gather scratch a layer of either class would read for `pairs` pairs, and the bytes the sequences
// reserve for them (state.cpp alloc_rows: paged_gather_bytes): a layer whose copies do not fit there is
// refused by the flags as by the round, never enabled to run direct.
bool separate_gather_fits(const flyx_bmodel* m, const PagedGatherLayer& l, int pairs) {
  const size_t avail = paged_gather_bytes(m, pairs);
  const bool fuse = m && m->opt.fusion && moe_act_base(l.act);
  return avail > 0 && paged_layer_gather_bytes(l, pairs, fuse) <= avail;
}

// RAII holder for a probe CUDA graph executable so capture failures or exceptions never leak graph handles.
struct ProbeGraphExec {
  cudaGraphExec_t exec = nullptr;
  ProbeGraphExec() = default;
  ProbeGraphExec(const ProbeGraphExec&) = delete;
  ProbeGraphExec& operator=(const ProbeGraphExec&) = delete;
  ~ProbeGraphExec() { reset(); }
  void reset() {
    if (exec) {
      (void)cudaGraphExecDestroy(exec);
      exec = nullptr;
    }
  }
  template <class Fn>
  bool capture(cudaStream_t st, Fn&& record) {
    reset();
    cudaGraph_t graph = nullptr;
    bool ok = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
    if (ok) {
      try {
        record();
      } catch (const std::exception&) {
        ok = false;
      }
      ok = (cudaStreamEndCapture(st, &graph) == cudaSuccess) && ok && graph;
    }
    if (ok) ok = cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess;
    if (graph) (void)cudaGraphDestroy(graph);
    if (!ok) {
      reset();
      (void)cudaGetLastError();
    }
    return ok;
  }
};

struct ClearCudaError {
  ~ClearCudaError() noexcept { (void)cudaGetLastError(); }
};

struct ProbeResources {
  uint8_t* slab = nullptr;
  cudaStream_t pst = nullptr;
  SideStream gs{};
  ProbeResources() = default;
  ProbeResources(const ProbeResources&) = delete;
  ProbeResources& operator=(const ProbeResources&) = delete;
  ~ProbeResources() noexcept {
    destroy_side(gs);
    if (pst) (void)cudaStreamDestroy(pst);
    if (slab) (void)cudaFree(slab);
  }
};

void upload_probe_tables(TransferLanes& lanes, const ExpertLayer& el, const std::vector<const uint8_t*>& bases,
                         const std::vector<uint8_t>& resident) {
  (void)lanes.h2d([&](cudaStream_t s) {
    copy_on_stream(el.dev_bases.get(), bases.data(), bases.size() * sizeof(const uint8_t*), cudaMemcpyHostToDevice, s);
    copy_on_stream(el.dev_resident.get(), resident.data(), resident.size() * sizeof(uint8_t), cudaMemcpyHostToDevice,
                   s);
  });
  lanes.sync(FenceStream::kH2DCritical);
}

void probe_gather_class(flyx_bmodel* m, const ExpertLayer& el, const MoeBlock& moe,
                        const std::vector<int>& dev_ids, const std::vector<int>& host_ids, bool separate,
                        PagedGatherRates* out) {
  *out = {};
  out->probed = true;
  const char* cls = separate ? "separate" : "gate|up";
  // H: the experts' width, their gate|up GEMM's K and their down GEMM's rows (MoeBlock::expert_in: the latent's where
  // they run in it)
  const int E = el.n_experts, K = std::max(el.top_k, 1), H = moe.expert_in(), I = moe.inter;
  const bool fused = m->opt.fusion && moe_act_base(moe.act);
  int R_multi = std::min(8, std::min(FLYX_MAX_ROWS, std::min(E, kGatherPlanPairs) / K));
  if (R_multi < 2) R_multi = 1;
  const PagedGatherLayer layer = probe_layer(el, moe);

  auto gathered_bytes_for = [&](int pairs) { return paged_layer_gather_bytes(layer, pairs, separate && fused); };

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
  // Destruction order: events -> side stream -> pst -> slab -> clear sticky CUDA error.
  ClearCudaError clear_err;
  ProbeResources pr;
  CudaEvent gather_gate, ev0, ev1;

  try {
    MoeScratch sc{};
    sc.chunk_rows = max_R;
    sc.max_experts = E;
    sc.max_top_k = K;
    const size_t gu_or_down = std::max(size_t(2) * size_t(I), size_t(H));
    sc.stage_elems = size_t(max_M) * size_t(std::max(H, I));
    // Pack all 15 probe buffers into one single 256B-aligned cudaMalloc to avoid ~25 ms WDDM alloc/free churn.
    const size_t sz_gath = align_up_256(std::max<size_t>(gathered_bytes_for(max_M), 16));
    uint8_t* staged = nullptr;
    float *x = nullptr, *act = nullptr, *y = nullptr, *weights = nullptr;
    int *ids = nullptr, *gather_ids = nullptr, *gather_slot = nullptr;
    uint8_t* gathered = nullptr;
    size_t total_slab = 0;
    auto carve = [&](bool assign) {
      size_t off = 0;
      auto take = [&](auto*& dst, size_t bytes) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(dst)>>;
        if (assign) dst = reinterpret_cast<T*>(pr.slab + off);
        off += align_up_256(std::max<size_t>(bytes, 16));
      };
      take(sc.pairs, size_t(max_M) * sizeof(int));
      take(sc.tasks, size_t(std::max(max_M, 256)) * sizeof(MoeTask));
      take(sc.down_buf, size_t(max_M) * gu_or_down * sizeof(float));
      take(sc.n_tasks, sizeof(int));
      take(staged, sc.stage_elems * sizeof(bf16));
      take(sc.q8_d, ((sc.stage_elems + 31) / 32) * sizeof(float));
      take(sc.q8_s, ((sc.stage_elems + 15) / 16) * sizeof(float));
      take(x, size_t(max_R) * size_t(H) * sizeof(float));
      take(act, size_t(max_M) * size_t(I) * sizeof(float));
      take(y, size_t(max_R) * size_t(H) * sizeof(float));
      take(ids, size_t(max_M) * sizeof(int));
      take(weights, size_t(max_M) * sizeof(float));
      take(gather_ids, size_t(max_M) * sizeof(int));
      take(gather_slot, size_t(max_M) * sizeof(int));
      take(gathered, sz_gath);
      total_slab = off;
    };
    carve(/*assign=*/false);
    CK(cuda_alloc_device(&pr.slab, total_slab));
    carve(/*assign=*/true);
    sc.q8_a = reinterpret_cast<int8_t*>(staged);
    sc.bf16_a = reinterpret_cast<bf16*>(staged);

    CK(cudaStreamCreateWithFlags(&pr.pst, cudaStreamNonBlocking));
    create_side(&pr.gs);
    gather_gate.create(cudaEventDisableTiming);
    ev0.create(cudaEventDefault);
    ev1.create(cudaEventDefault);
    Launch L{pr.pst, nullptr, &m->opt.kernels, nullptr, nullptr};
    L.round_rows = true;

    // The shapes the class's rounds gather (the same predicate as the layer's round): a refused shape is not timed
    // and keeps a zero rate, so no layer of it is ever priced as gathering.
    if (const char* why = paged_gather_refusal(layer, 1, &sc, L)) throw std::runtime_error(why);

    std::vector<float> xh(size_t(max_R) * size_t(H));
    std::mt19937 rng(17);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (float& v : xh) v = dist(rng);
    const std::vector<float> wh(size_t(max_M), 1.f / float(K));
    copy_on_stream(x, xh.data(), xh.size() * sizeof(float), cudaMemcpyHostToDevice, pr.pst);
    copy_on_stream(weights, wh.data(), wh.size() * sizeof(float), cudaMemcpyHostToDevice, pr.pst);

    // The class's rounds, direct and gathered, exactly as the layer runs them (paged_gather.h).
    auto enqueue_round = [&](int R, bool use_gather) {
      PagedGatherRound r;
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
      r.side = pr.gs;
      r.copied = gather_gate;
      if (use_gather) run_paged_gather(layer, r, paged_gather_detail::NoopDownWait{}, m->opt.fusion);
      else run_paged_direct(layer, r, m->opt.fusion);
    };

    // Per-width runner: captures direct and gathered rounds into CUDA graphs once per R when m->opt.graphs is on so
    // the probe times actual graphed decode execution (eliminating ungraphed WDDM per-kernel launch distortion while
    // keeping ungraphed timing when graphs are disabled).
    struct ProbeWidth {
      int R = 0;
      int M = 0;
      ProbeGraphExec direct_exec, gather_exec;
      bool prepared = false;
      bool graphed = false;
    };
    auto time_pair = [&](ProbeWidth& w, int n_cold, double* d_med, double* g_med, double* diff_med) {
      const int R = w.R, M = w.M;
      auto run_once = [&](bool use_gather) -> double {
        CK(cudaEventRecord(ev0, pr.pst));
        if (w.graphed) {
          CK(cudaGraphLaunch(use_gather ? w.gather_exec.exec : w.direct_exec.exec, pr.pst));
        } else {
          enqueue_round(R, use_gather);
        }
        CK(cudaEventRecord(ev1, pr.pst));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        return double(ms);
      };
      constexpr int kWarmup = 1;
      constexpr int kReps = 5;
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
        copy_on_stream(ids, h_ids.data(), size_t(M) * sizeof(int), cudaMemcpyHostToDevice, pr.pst);
        if (!w.prepared) {
          // Warm up outside capture so lazy kernel module/table initialization finishes before cudaStreamBeginCapture.
          enqueue_round(R, false);
          enqueue_round(R, true);
          CK(cudaEventRecord(ev1, pr.pst));
          CK(cudaEventSynchronize(ev1));
          w.prepared = true;
          if (m->opt.graphs) {
            const bool ok_d = w.direct_exec.capture(pr.pst, [&]() { enqueue_round(R, false); });
            const bool ok_g = ok_d && w.gather_exec.capture(pr.pst, [&]() { enqueue_round(R, true); });
            if (ok_g) {
              w.graphed = true;
              // One graphed replay outside timed reps so first-launch graph upload completes during warmup.
              CK(cudaGraphLaunch(w.direct_exec.exec, pr.pst));
              CK(cudaGraphLaunch(w.gather_exec.exec, pr.pst));
              CK(cudaEventRecord(ev1, pr.pst));
              CK(cudaEventSynchronize(ev1));
            } else {
              w.direct_exec.reset();
              w.gather_exec.reset();
              w.graphed = false;
            }
          }
          continue;
        }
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

    struct WidthResult {
      double d0 = 0.0, g0 = 0.0, dc = 0.0, gc = 0.0, overhead = 0.0, save = 0.0;
      bool graphed = false;
    };
    auto measure_width = [&](int R, int n_cold, double min_floor) -> WidthResult {
      WidthResult wr{};
      ProbeWidth w;
      w.R = R;
      w.M = R * K;
      double diff0 = 0.0, diffc = 0.0;
      time_pair(w, 0, &wr.d0, &wr.g0, &diff0);
      time_pair(w, n_cold, &wr.dc, &wr.gc, &diffc);
      wr.graphed = w.graphed;
      const double floor_ms = std::max(min_floor, 0.015 * wr.d0);
      wr.overhead = std::max(floor_ms, -diff0);
      const double slope = (diffc - diff0) / double(n_cold);
      wr.save = (slope > floor_ms) ? slope : 0.0;
      return wr;
    };

    const int n1 = std::min<int>(2, std::min<int>(K, int(host_ids.size())));
    const WidthResult r1 = measure_width(1, n1, 0.002);
    out->r1_overhead = r1.overhead;
    out->r1_save = r1.save;

    WidthResult rM{};
    int cM = 0;
    const char* multi_refusal = (R_multi <= 1) ? "one row fits" : paged_gather_refusal(layer, R_multi, &sc, L);
    if (!multi_refusal) {
      cM = std::min<int>(int(host_ids.size()), std::max(2, std::min(K, 8)));
      rM = measure_width(R_multi, cM, 0.003);
      out->multi_overhead = rM.overhead;
      out->multi_save = rM.save;
      out->multi_rows = R_multi;
    }

    if (m->verbose) {
      std::fprintf(stderr,
                   "flyx-cuda: paged gather probe (class=%s L%d, R=1/%d, c=%d/%d, graphed=%d/%d): r1 direct=%.1f/%.1f "
                   "us gather=%.1f/%.1f us (ovh=%.1f save=%.1f us/cold -> %s); multi direct=%.1f/%.1f us "
                   "gather=%.1f/%.1f us (ovh=%.1f save=%.1f us/cold -> %s%s)\n",
                   cls, el.physical_layer, R_multi, n1, cM, int(r1.graphed), int(rM.graphed), r1.d0 * 1e3,
                   r1.dc * 1e3, r1.g0 * 1e3, r1.gc * 1e3, out->r1_overhead * 1e3, out->r1_save * 1e3,
                   out->r1_save > 0.0 ? "saves; priced per layer" : "no saving", rM.d0 * 1e3, rM.dc * 1e3,
                   rM.g0 * 1e3, rM.gc * 1e3, out->multi_overhead * 1e3, out->multi_save * 1e3,
                   multi_refusal ? "not probed: "
                                 : (out->multi_save > 0.0 ? "saves; priced per layer" : "no saving"),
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
}
}  // namespace

void measure_paged_gather(flyx_bmodel* m, PagedWeightsState& st,
                          const std::unordered_map<int, uint8_t*>* high_zone_dev_ptrs) {
  st.paged_gather_measured = true;
  st.fused_gather = {};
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
        if (const char* why = paged_gather_shape_refusal(probe_layer(el, moe), &m->opt.kernels)) {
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
      upload_probe_tables(m->paged->lanes(), el, tmp_bases, tmp_res);
      restore_probe_tables = true;
    }
    PagedGatherRates rates;
    probe_gather_class(m, el, *probe_moe, dev_ids, host_ids, separate, &rates);
    (separate ? st.sep_gather : st.fused_gather) = rates;
    if (restore_probe_tables) {
      // Best effort, as before: a failed restore leaves the probe's tables, which the next bind rewrites.
      try {
        upload_probe_tables(m->paged->lanes(), el, el.last_bases, el.last_resident);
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
  auto rates_of = [&](bool separate) -> const PagedGatherRates& { return separate ? st.sep_gather : st.fused_gather; };
  const bool need_hist =
      !st.from_test && (st.fused_gather.r1_save > 0.0 || st.fused_gather.multi_save > 0.0 ||
                        st.sep_gather.r1_save > 0.0 || st.sep_gather.multi_save > 0.0);
  // The route counters in host memory: those read_paged_router_hits or the expert cache's seeding fetched
  // (hist_cached_for_gather), else one fetch here (fetch_route_histograms).
  const bool hist_ready =
      need_hist &&
      ((st.hist_cached_for_gather && st.host_hist_pinned.data && st.hist_offsets.size() == st.expert_layers.size()) ||
       fetch_route_histograms(st));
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
    // (a cached layer's rounds bring their cold experts into its slots: nothing is left to gather)
    const bool cached = li < st.expert_cache.layers.size() && st.expert_cache.layers[li].live;
    const bool want_all_res = cached || el.resident_experts >= E;
    const bool separate = layer_separate(m, el);
    const PagedGatherRates& rates = rates_of(separate);
    const int r_multi = std::max(rates.multi_rows, 2);
    if (!el.moe_blocks.empty()) ++class_layers[separate];
    // A separately stored layer gathers through paged_gather.h: the layer's own shape, and copies of all
    // three projections within the scratch the sequences reserve (the round checks both again and runs direct when
    // either fails, so a layer failing them here is never enabled and never priced as gathering).
    bool r1_fits = true, multi_fits = true;
    if (separate && !want_all_res && !el.biased && !el.moe_blocks.empty()) {
      const PagedGatherLayer sl =
          paged_gather_layer(std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]));
      if (const char* why = paged_gather_shape_refusal(sl, &m->opt.kernels)) {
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
      if (hist_ready && st.host_hist_pinned.data && li < st.hist_offsets.size() && el.route_histogram &&
          st.hist_offsets[li] + size_t(2 * E) <= st.host_hist_pinned.cap) {
        const uint32_t* hist_buf = st.host_hist_pinned.data + st.hist_offsets[li];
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
  // Multi-row gather reserves a per-session bounce buffer (multi_cap * K experts), displacing resident experts or
  // eating post-publish VRAM slack. Shrink multi_cap once against post-publish VRAM headroom (before sessions allocate,
  // since layers.cpp supports copy_slots < M with per-expert in-place fallback) and disable multi-row gather unless its
  // aggregate per-round saving exceeds the conservative PCIe opportunity cost of the experts that bounce buffer
  // displaces.
  const int planned_multi = std::min(FLYX_MAX_ROWS, std::max(1, m->round_rows));
  int multi_cap = planned_multi;
  if (max_K > 0 && r_multi_wanted > 0) {
    if (st.multi_gather_max_rows == 0) {
      size_t free_vram = 0, total_vram = 0;
      if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
        const uint64_t reserve = wddm_budget_reserve(free_vram, device_reserve_floor());
        const size_t avail = free_vram > reserve ? size_t(free_vram - reserve) : 0;
        const size_t gather_limit = avail / 3;
        while (multi_cap >= 2 && paged_gather_bytes(m, multi_cap * max_K) > gather_limit) {
          multi_cap = (multi_cap > 8) ? 8 : (multi_cap > 4) ? 4 : (multi_cap > 2) ? 2 : 0;
        }
        st.multi_gather_max_rows = multi_cap >= 2 ? multi_cap : -1;
      } else {
        st.multi_gather_max_rows = multi_cap;
      }
    } else {
      multi_cap = st.multi_gather_max_rows >= 2 ? std::min(planned_multi, st.multi_gather_max_rows) : 0;
    }
    if (multi_cap < 2) {
      std::fill(want_multi_vec.begin(), want_multi_vec.end(), uint8_t(0));
      multi_cap = 0;
    }
  }
  const size_t gather_b =
      (max_K > 0 && multi_cap >= 2 && r_multi_wanted > 0) ? paged_gather_bytes(m, multi_cap * max_K) : 0;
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
    auto set_flag = [&](bool& field, bool value) {
      if (field != value) {
        field = value;
        changed = true;
        if (any_ptr_changed) *any_ptr_changed = true;
      }
    };
    for (int blk : el.moe_blocks) {
      auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
      set_flag(moe.paged_gather_r1, want_r1);
      set_flag(moe.paged_gather_multi, want_multi);
    }
  }
  // Each round graph keeps its count until it is counted again, by a session's next capture of it (plan_counted) or
  // by the next seq_size, so the graphs' room comes to hold the gather nodes and forks now on.  No graph_mu here:
  // this publish holds prefill_mu, and seq_size's count takes prefill_mu under graph_mu.
  if (changed) m->gather_flips.fetch_add(1, std::memory_order_release);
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
// paged_gather_shape_refusal) and update's fits (separate_gather_fits against the sequences' scratch).
int reserve_separate_gather_rows_for(const flyx_bmodel* m, const PagedWeightsState& st, const ExpertLayer& el,
                                     int planned_rows) {
  if (el.moe_blocks.empty() || el.biased || el.top_k <= 0 || !layer_separate(m, el)) return 0;
  if (st.from_test || !m->opt.expert_overlap || !m->opt.expert_gather) return 0;
  const MoeBlock& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
  if (moe.paged_groups.empty()) return 0;
  const PagedGatherLayer sl = paged_gather_layer(moe);
  if (paged_gather_shape_refusal(sl, &m->opt.kernels)) return 0;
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
  const int capped_planned = st.multi_gather_max_rows > 0   ? std::min(planned_rows, st.multi_gather_max_rows)
                             : st.multi_gather_max_rows < 0 ? 1
                                                            : planned_rows;
  bool any_r1 = false;
  int best = 0;
  for (const auto& blk : m->blocks) {
    const auto* moe = std::get_if<MoeBlock>(&blk);
    if (!moe || moe->paged_groups.empty()) continue;
    if (moe->separate_gate_up) {
      // Flags already published (a later session): they stay authoritative, whatever the prefill plan now says
      // about residency.  Before the first decode publish they are all false and the reserve below decides.
      best = std::max(best, published_gather_reserve_rows(moe->paged_gather_r1, moe->paged_gather_multi,
                                                          capped_planned));
      continue;
    }
    if (moe->paged_all_resident) continue;
    if (moe->paged_gather_multi) {
      best = capped_planned;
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
  const PagedGatherRates& r =
      (2 * separate_layers > int(st.expert_layers.size())) ? st.sep_gather : st.fused_gather;
  if (r1_ovh_ms) *r1_ovh_ms = r.r1_overhead;
  if (r1_save_ms) *r1_save_ms = r.r1_save;
  if (multi_ovh_ms) *multi_ovh_ms = r.multi_overhead;
  if (multi_save_ms) *multi_save_ms = r.multi_save;
  return true;
}

PagedGatherLayer paged_gather_layer(const MoeBlock& moe) {
  PagedGatherLayer l;
  l.gate = moe.gate_up;
  if (moe.separate_gate_up) l.up = moe.up;
  l.down = moe.down;
  l.gate_planes = moe.paged_gu;
  l.up_planes = moe.paged_up;
  l.down_planes = moe.paged_dn;
  l.group_bases = moe.paged_group_bases_dev;
  l.group_hosts = moe.paged_group_hosts_dev;
  l.resident = moe.paged_resident_dev;
  l.group_experts = moe.paged_group_experts;
  l.has_rs = moe.paged_has_rs;
  l.hidden = moe.expert_in();  // the experts' width: the latent's where they run in it
  l.inter = moe.inter;
  l.n_experts = moe.n_experts;
  l.top_k = moe.top_k;
  l.act = moe.act;
  l.down_bias = moe.down_b != nullptr;
  l.lora = static_cast<bool>(moe.lora);
  return l;
}

}  // namespace flyx::cuda::paged
