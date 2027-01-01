// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/regions/paged_gather.h"
#include "backends/cuda/runtime/paged/cuda_handles.h"
#include "backends/cuda/runtime/paged/gather_reserve.h"
#include "backends/cuda/runtime/working_set.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "core/interfaces/op_sizing.h"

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

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Times a layer class's decode rounds on one of its layers, its cold experts read in place (direct) and copied to the
// device first (gathered): what gathering costs a round, and what it saves for each cold expert.
class GatherProbe {
 public:
  // `dev_ids`, `host_ids`: the layer's experts on the device (top_k and more) and in host memory (two and more).
  GatherProbe(flyx_bmodel* m, const ExpertLayer& el, const MoeBlock& moe, const std::vector<int>& dev_ids,
              const std::vector<int>& host_ids, bool separate)
      : m_(m), el_(el), moe_(moe), dev_ids_(dev_ids), host_ids_(host_ids), separate_(separate),
        layer_(probe_layer(el, moe)), K_(std::max(el.top_k, 1)), H_(moe.expert_in()), I_(moe.inter) {}

  PagedGatherRates run() {
    PagedGatherRates out;
    out.probed = true;
    out.refusal = choose_rows();
    if (out.refusal) {
      say_skipped(out.refusal);
      return out;
    }
    try {
      allocate();
      // The shapes the class's rounds gather (the same predicate as the layer's round): a refused shape is not timed
      // and keeps a zero rate, so no layer of it is ever priced as gathering.
      if (const char* why = paged_gather_refusal(layer_, 1, &sc_, launch_)) throw std::runtime_error(why);
      fill_inputs();
      const int cold = int(host_ids_.size());
      const Measured one = measure(1, std::min({2, K_, cold}), 0.002);
      out.r1_overhead = one.overhead;
      out.r1_save = one.save;
      Measured several;
      const char* const why = rows_ <= 1 ? "one row fits" : paged_gather_refusal(layer_, rows_, &sc_, launch_);
      if (!why) {
        several = measure(rows_, std::min(cold, std::max(2, std::min(K_, 8))), 0.003);
        out.multi_overhead = several.overhead;
        out.multi_save = several.save;
        out.multi_rows = rows_;
      }
      if (m_->verbose) report(one, several, why);
    } catch (const std::exception& e) {
      out.r1_save = out.multi_save = 0.0;
      out.refusal = "refused or failed";
      say_skipped(e.what());
    }
    return out;
  }

 private:
  // A round of R rows, its two graphs captured once (prepare) where the model decodes through graphs: the probe then
  // times what its decode runs, without WDDM's launches of every kernel by itself.
  struct Round {
    int R = 0;
    bool prepared = false, graphed = false;
    ProbeGraphExec direct, gathered;
  };
  // Medians, in ms: the round both ways, and the difference of the two timed one after the other.
  struct Times {
    double direct = 0.0, gathered = 0.0, saved = 0.0;
  };
  struct Measured {
    Times warm, cold;  // no cold expert; n_cold of them
    int n_cold = 0;
    bool graphed = false;
    double overhead = 0.0, save = 0.0;  // of gathering at all; for each cold expert
  };

  const char* class_name() const { return separate_ ? "separate" : "gate|up"; }
  void say_skipped(const char* why) const {
    if (m_->verbose)
      std::fprintf(stderr, "flyx-cuda: paged gather probe skipped (class=%s L%d: %s)\n", class_name(),
                   el_.physical_layer, why);
  }

  size_t gathered_bytes(int rows) const {
    return paged_layer_gather_bytes(layer_, rows * K_, separate_ && m_->opt.fusion && moe_act_base(moe_.act));
  }

  // The widest round to time (rows_; 1: single rows alone): up to 8 rows, as many as the free VRAM holds the scratch
  // of.  Returns why none fits.
  const char* choose_rows() {
    rows_ = std::min({8, FLYX_MAX_ROWS, std::min(el_.n_experts, kGatherPlanPairs) / K_});
    if (rows_ < 2) rows_ = 1;
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) return nullptr;
    while (rows_ > 1 && free < gathered_bytes(rows_) + (160ull << 20)) rows_ = rows_ > 4 ? 4 : 1;
    return free < gathered_bytes(rows_) + (96ull << 20) ? "free VRAM below the probe's scratch" : nullptr;
  }

  // Every buffer in one allocation, 256 bytes apart (15 by themselves cost about 25 ms under WDDM), then the streams
  // and events.
  void allocate() {
    const int M = rows_ * K_;
    sc_.chunk_rows = rows_;
    sc_.max_experts = el_.n_experts;
    sc_.max_top_k = K_;
    sc_.stage_elems = size_t(M) * size_t(std::max(H_, I_));
    gathered_bytes_ = align_up_256(std::max<size_t>(gathered_bytes(rows_), 16));
    uint8_t* staged = nullptr;
    const auto carve = [&]() -> size_t {  // on no slab yet: the size alone
      size_t off = 0;
      const auto take = [&](auto*& dst, size_t bytes) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(dst)>>;
        if (pr_.slab) dst = reinterpret_cast<T*>(pr_.slab + off);
        off += align_up_256(std::max<size_t>(bytes, 16));
      };
      take(sc_.pairs, size_t(M) * sizeof(int));
      take(sc_.tasks, size_t(std::max(M, 256)) * sizeof(MoeTask));
      take(sc_.down_buf, size_t(M) * std::max(size_t(2) * size_t(I_), size_t(H_)) * sizeof(float));
      take(sc_.n_tasks, sizeof(int));
      take(staged, sc_.stage_elems * sizeof(bf16));
      take(sc_.q8_d, ((sc_.stage_elems + 31) / 32) * sizeof(float));
      take(sc_.q8_s, ((sc_.stage_elems + 15) / 16) * sizeof(float));
      take(x_, size_t(rows_) * size_t(H_) * sizeof(float));
      take(act_, size_t(M) * size_t(I_) * sizeof(float));
      take(y_, size_t(rows_) * size_t(H_) * sizeof(float));
      take(ids_, size_t(M) * sizeof(int));
      take(weights_, size_t(M) * sizeof(float));
      take(gather_ids_, size_t(M) * sizeof(int));
      take(gather_slot_, size_t(M) * sizeof(int));
      take(gathered_, gathered_bytes_);
      return off;
    };
    CK(cuda_alloc_device(&pr_.slab, carve()));
    carve();
    sc_.q8_a = reinterpret_cast<int8_t*>(staged);
    sc_.bf16_a = reinterpret_cast<bf16*>(staged);

    CK(cudaStreamCreateWithFlags(&pr_.pst, cudaStreamNonBlocking));
    create_side(&pr_.gs);
    copied_.create(cudaEventDisableTiming);
    began_.create(cudaEventDefault);
    ended_.create(cudaEventDefault);
    launch_ = Launch{pr_.pst, nullptr, &m_->opt.kernels, nullptr, nullptr};
    launch_.round_rows = true;
  }

  void fill_inputs() {
    std::vector<float> x(size_t(rows_) * size_t(H_));
    std::mt19937 rng(17);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (float& v : x) v = dist(rng);
    const std::vector<float> w(size_t(rows_ * K_), 1.f / float(K_));
    copy_on_stream(x_, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, pr_.pst);
    copy_on_stream(weights_, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice, pr_.pst);
  }

  // The class's round exactly as the layer runs it (paged_gather.h).
  void enqueue(int R, bool gather) {
    PagedGatherRound r;
    r.x = x_;
    r.ids = ids_;
    r.weights = weights_;
    r.rows = R;
    r.gu = sc_.down_buf;
    r.act = act_;
    r.out = y_;
    r.accumulate = false;
    r.sc = &sc_;
    r.L = launch_;
    r.exact_situ = moe_situ_exact(launch_, R, moe_.gate_up);
    r.gather_ids = gather_ids_;
    r.gather_slot = gather_slot_;
    r.gathered = gathered_;
    r.gathered_bytes = gathered_bytes_;
    r.side = pr_.gs;
    r.copied = copied_;
    if (gather) run_paged_gather(layer_, r, paged_gather_detail::NoopDownWait{}, m_->opt.fusion);
    else run_paged_direct(layer_, r, m_->opt.fusion);
  }

  // The experts of repetition `rep`'s round: other resident and cold ones each time, a cold one in two rows where there
  // are several.
  void route(int rep, int R, int n_cold) {
    std::vector<int> ids(size_t(R * K_), 0);
    for (int r = 0; r < R; ++r)
      for (int k = 0; k < K_; ++k)
        ids[size_t(r * K_ + k)] =
            dev_ids_[(size_t(rep) * size_t(K_) + size_t(r) * 3u + size_t(k)) % dev_ids_.size()];
    for (int c = 0; c < n_cold; ++c) {
      const int cold = host_ids_[(size_t(rep) * size_t(n_cold) + size_t(c)) % host_ids_.size()];
      const int row = c % R, slot = (c / R) % K_;
      ids[size_t(row * K_ + slot)] = cold;
      if (R > 1 && c < R) ids[size_t((row + 1) % R * K_ + (slot + 1) % K_)] = cold;
    }
    copy_on_stream(ids_, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice, pr_.pst);
  }

  void finish() {
    CK(cudaEventRecord(ended_, pr_.pst));
    CK(cudaEventSynchronize(ended_));
  }

  // Both ways once by themselves, so that lazily loaded kernels and tables are there before a capture begins; then
  // their graphs, launched once to have them uploaded.
  void prepare(Round* w) {
    enqueue(w->R, false);
    enqueue(w->R, true);
    finish();
    w->prepared = true;
    if (!m_->opt.graphs) return;
    w->graphed = w->direct.capture(pr_.pst, [&] { enqueue(w->R, false); }) &&
                 w->gathered.capture(pr_.pst, [&] { enqueue(w->R, true); });
    if (w->graphed) {
      CK(cudaGraphLaunch(w->direct.exec, pr_.pst));
      CK(cudaGraphLaunch(w->gathered.exec, pr_.pst));
      finish();
    } else {
      w->direct.reset();
      w->gathered.reset();
    }
  }

  double time_once(const Round& w, bool gather) {
    CK(cudaEventRecord(began_, pr_.pst));
    if (w.graphed) CK(cudaGraphLaunch(gather ? w.gathered.exec : w.direct.exec, pr_.pst));
    else enqueue(w.R, gather);
    finish();
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, began_, ended_));
    return double(ms);
  }

  // Both ways on the same routes, turn about which goes first, so that the link's and WDDM's jitter and a warm L2 favor
  // neither.  A round's first repetition warms it up.
  Times time_both(Round* w, int n_cold) {
    constexpr int kWarmup = 1, kReps = 5;
    std::vector<double> direct, gathered, saved;
    for (int rep = 0; rep < kWarmup + kReps; ++rep) {
      route(rep, w->R, n_cold);
      if (!w->prepared) {
        prepare(w);
        continue;
      }
      const bool gather_first = (rep & 1) != 0;
      const double first = time_once(*w, gather_first), second = time_once(*w, !gather_first);
      if (rep < kWarmup) continue;
      direct.push_back(gather_first ? second : first);
      gathered.push_back(gather_first ? first : second);
      saved.push_back(direct.back() - gathered.back());
    }
    return {median(std::move(direct)), median(std::move(gathered)), median(std::move(saved))};
  }

  // A difference under `least_ms`, or under 1.5% of the round, is the clock's noise.
  Measured measure(int R, int n_cold, double least_ms) {
    Measured out;
    Round w;
    w.R = R;
    out.n_cold = n_cold;
    out.warm = time_both(&w, 0);
    out.cold = time_both(&w, n_cold);
    out.graphed = w.graphed;
    const double noise = std::max(least_ms, 0.015 * out.warm.direct);
    out.overhead = std::max(noise, -out.warm.saved);
    const double each = (out.cold.saved - out.warm.saved) / double(n_cold);
    out.save = each > noise ? each : 0.0;
    return out;
  }

  // `not_several`: why rounds of several rows were not timed, or null.
  void report(const Measured& one, const Measured& several, const char* not_several) const {
    const auto verdict = [](double save) { return save > 0.0 ? "saves; priced per layer" : "no saving"; };
    std::fprintf(stderr,
                 "flyx-cuda: paged gather probe (class=%s L%d, R=1/%d, c=%d/%d, graphed=%d/%d): r1 direct=%.1f/%.1f "
                 "us gather=%.1f/%.1f us (ovh=%.1f save=%.1f us/cold -> %s); multi direct=%.1f/%.1f us "
                 "gather=%.1f/%.1f us (ovh=%.1f save=%.1f us/cold -> %s%s)\n",
                 class_name(), el_.physical_layer, rows_, one.n_cold, several.n_cold, int(one.graphed),
                 int(several.graphed), one.warm.direct * 1e3, one.cold.direct * 1e3, one.warm.gathered * 1e3,
                 one.cold.gathered * 1e3, one.overhead * 1e3, one.save * 1e3, verdict(one.save),
                 several.warm.direct * 1e3, several.cold.direct * 1e3, several.warm.gathered * 1e3,
                 several.cold.gathered * 1e3, several.overhead * 1e3, several.save * 1e3,
                 not_several ? "not probed: " : verdict(several.save), not_several ? not_several : "");
  }

  flyx_bmodel* const m_;
  const ExpertLayer& el_;
  const MoeBlock& moe_;
  const std::vector<int>&dev_ids_, &host_ids_;
  const bool separate_;
  const PagedGatherLayer layer_;
  // The experts' width, their gate|up GEMM's K and their down GEMM's rows, is MoeBlock::expert_in: the latent's where
  // they run in it.
  const int K_, H_, I_;
  int rows_ = 1;
  // Destroyed last to first: the events, the streams and the slab, then a sticky CUDA error cleared.
  ClearCudaError clear_error_;
  ProbeResources pr_;
  CudaEvent copied_, began_, ended_;
  Launch launch_{};
  MoeScratch sc_{};
  size_t gathered_bytes_ = 0;
  float *x_ = nullptr, *act_ = nullptr, *y_ = nullptr, *weights_ = nullptr;
  int *ids_ = nullptr, *gather_ids_ = nullptr, *gather_slot_ = nullptr;
  uint8_t* gathered_ = nullptr;
};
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
    (separate ? st.sep_gather : st.fused_gather) =
        GatherProbe(m, el, *probe_moe, dev_ids, host_ids, separate).run();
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
        exp_distinct_multi += interfaces::op_sizing::expert_touch(p[size_t(e)], 1, K, r_multi);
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
  // since moe.cpp supports copy_slots < M with per-expert in-place fallback) and disable multi-row gather unless its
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
// for the decode plan when it publishes.  The structural checks are the round's own (moe.cpp sep_gather, via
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
    // not run (moe.cpp's round): the three lines are told apart by their wording.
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
