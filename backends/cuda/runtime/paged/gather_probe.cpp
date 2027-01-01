// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/regions/paged_gather.h"
#include "backends/cuda/runtime/paged/cuda_handles.h"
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
// A layer as the probe runs it: the block's own (paged_gather_layer), on the layer's tables.
PagedGatherLayer probe_layer(const ExpertLayer& el, const MoeBlock& moe) {
  PagedGatherLayer l = paged_gather_layer(moe);
  l.group_bases = el.dev_bases.get();
  l.group_hosts = el.dev_hosts.get();
  l.resident = el.dev_resident.get();
  l.group_experts = el.group_experts;
  return l;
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
