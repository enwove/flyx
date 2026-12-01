// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/offload/expert_order.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/offload/hybrid_cache.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/offload/offload_plan.h"
#include "backends/cuda/runtime/offload/staging_ring.h"

#include <array>
#include <deque>
#include <map>
#include <shared_mutex>

namespace flyx::cuda {
// Every round sees stable projection addresses. At quiescence, equally sized pages can exchange
// physical backing across weights without increasing the device budget or changing any value.
struct MappedExpertPair {
  struct PromptPlane {
    DevicePieces view;
    const DevicePieces* slot = nullptr;
    size_t first = 0, bytes = 0;
    const std::vector<uint8_t>* hot = nullptr;
    const uint8_t* source = nullptr;
    uint8_t* dest = nullptr;
    void upload(cudaStream_t stream) const;
  };
  struct Projection {
    ExpertMat mat;
    size_t payload = 0, scales = 0;
    ExpertMat prompt;
    std::array<PromptPlane, 2> planes;
    size_t gather_bytes(int pairs) const;
    ExpertMat gather(uint8_t* buffer, const int* ids, int* compact, int pairs, cudaStream_t stream) const;
    // `count` copies of its experts in `buffer` (gather's layout), and the planes that copy into them.
    ExpertMat copies(uint8_t* buffer, int count, GatherPlanes* planes) const;
  };
  Projection gate, down;
  const std::atomic<bool>* gather = nullptr;
  // [n_experts] by physical slot: every page of both projections on the device (ExpertAddressSpace::resident).
  const uint8_t* resident = nullptr;
  int stage_min_rows = INT_MAX;
  class ExpertAddressSpace* owner = nullptr;
  std::pair<int, int> weights{-1, -1};  // the gate|up and down weights
  int hidden = 0, top_k = 0;  // the block's; the hybrid's calibration routes its visits
  // The hybrid cold experts (expert_hybrid, weight-offload.md): [n_experts] by physical slot, the CPU's workers can
  // read every page of the expert's gate|up (ExpertAddressSpace::cpu_readable); null where this layer hands the CPU
  // none.  How many of a visit's candidates the CPU takes, by their count: for rounds of fewer than four rows and of
  // four or more (hybrid_take_for): every candidate (the default), a share (option expert_hybrid_share) or measured at
  // load (-2); the online share takes part of it.
  const uint8_t* cpu_ok = nullptr;
  // Whole-expert hybrid mode (expert_hybrid>=1 with moe_situ=exact on NVFP4 q8 / Q8_0): [n_experts] by slot where
  // both gate|up and down pages are host-readable (so granule-boundary slots can still hand off gate|up via cpu_ok).
  const uint8_t* cpu_ok_down = nullptr;
  HybridTake hybrid_take[2];
  const HybridTake& hybrid_take_for(int rows) const { return hybrid_take[rows >= kHybridTakeWideRows]; }
  // What its tables save, measured with them, and whether a round of each class takes the hybrid's kernels at all:
  // [2], set by each placement from the layer's routes (ExpertAddressSpace::select_gather); null: wherever the table
  // hands some.
  HybridValue hybrid_value[2];
  const std::atomic<bool>* hybrid_pays = nullptr;
  bool hybrid_pays_for(int rows) const {
    return !hybrid_pays || hybrid_pays[rows >= kHybridTakeWideRows].load(std::memory_order_relaxed);
  }
  // The online take's share the GPU reads (mapped host memory; null: the table's take alone) and this layer's slots
  // in it, a row class each.
  const volatile uint8_t* hybrid_share = nullptr;
  int hybrid_index = 0;
  int hybrid_slot(int rows) const { return 2 * hybrid_index + (rows >= kHybridTakeWideRows); }
  // The gate|up block scales the CPU reads (binary16, NVFP4's e4m3 bytes): the mapped plane, or a host copy of a plane
  // small enough to sit in device memory (ExpertAddressSpace::allocate; scales never change).
  const void* cpu_scales = nullptr;
  // Whole-expert hybrid mode (expert_hybrid>=1 with moe_situ=exact on NVFP4 q8 / Q8_0): down scales and flag.
  const void* down_cpu_scales = nullptr;
  bool hybrid_down = false;
};

class ExpertAddressSpace {
public:
  void* allocate(flyx_bmodel* model, int weight, size_t bytes, size_t experts, size_t hot);
  void attach(flyx_bmodel* model, MoeBlock& block, int gate, int down, int resident,
              const std::array<const flyx_tensor_view*, 4>& views);
  void load_profile();
  void request_boundary(bool begin, cudaStream_t stream);
  // The load's groups of layers (OffloadPlan::groups), whose split set_resident moves the pages to.
  void set_split(std::vector<ExpertGroup> groups) { split_ = std::move(groups); }
  // The device keeps `experts` a layer as the load would (mapped_cold_split: each layer's cold experts, and each of
  // its planes floor(hot x stride) bytes of pages, as the load sizes them), a layer the load gave no host pages
  // keeping all of them and its share of the cold ones spread evenly over the group's layers that have host pages.
  // Within each plane the coldest device pages move to host memory, the hottest host pages to the device, addresses
  // kept; planes giving pages back go first.  The same count again moves no page; a count and back restores every
  // plane's page count (the bytes exactly).  1, refused, while a request is open; FLYX_ERR_OOM, the device short part
  // way (the pages moved so far stand); 0 moved, *out what it moved.
  int set_resident(flyx_bmodel* model, int experts, flyx_residency_cost* out);
  // Reads only (ABI 66, expert_cold_routes): for n = 0 .. n_out - 1, the distinct experts off the device that `rows`
  // independent rows route to at set_resident(n)'s split (split_at), each layer's experts ranked by the scores the
  // placement ranks by (Histogram::order.scores), a row taking expert e as often as top_k times its share of the
  // layer's scores, summed over a token's visits of the mapped layers (rows 1: its cold routes).  Entries written (0:
  // no mapped layer).
  int cold_routes(int rows, double* out, int n_out);
  std::shared_lock<std::shared_mutex> reading();
  size_t gather_bytes(int pairs) const;
  void note_rows(int rows);
  int planned_rows() const { return max_rows_.load(std::memory_order_relaxed); }
  void init_prefill(flyx_bmodel* model, const std::array<size_t, 2>& slots);
  void count_resident(size_t routes);
  // A user request's routed decode slots recorded so far (each window's when a boundary or a prompt end reads the
  // device's counts) and the resident ones among them, as the placement served them; the plan chooser reads them.
  // cpu_cold: of the same routes, those the CPU path's placement would have missed (each layer's planned residents,
  // the experts first by the decode heat, else the shipped prior: the placement the CPU path loads with).
  void decode_counts(uint64_t* slots, uint64_t* hits, uint64_t* cpu_cold = nullptr) {
    std::lock_guard lock(mutex_);
    *slots = decode_routes_;
    *hits = decode_routes_ - decode_cold_;
    if (cpu_cold) *cpu_cold = decode_cpu_cold_;
  }
  // The page redistributions since load past the load's own (prompt ends, between requests): seconds and pages.
  void switch_counts(double* seconds, uint64_t* pages) {
    std::lock_guard lock(mutex_);
    *seconds = redistribute_seconds_;
    *pages = redistributed_;
  }
  void prefill(const Pass& ps, const MoeBlock& block, const MoeScratch* sc, float* out, bool accumulate, bool fused);
  void open();
  void finish_prompt(cudaStream_t stream);
  void close(const flyx_seq* seq) noexcept;
  void report(FILE* out) const;
  // After the load's placement: the CPU's workers, the host reads of the pages they take and the share of the
  // experts they take, where option expert_hybrid asks for them and a layer's gate|up type has the CPU kernel.
  void start_hybrid(flyx_bmodel* model);
  HybridPool* hybrid() { return hybrid_.get(); }
  bool has_hybrid_down() const { return hybrid_down_; }
  // The widest hybrid layer's inputs and gate|up columns (a sequence's mailbox takes them).
  int hybrid_K() const { return hybrid_K_; }
  int hybrid_N() const { return hybrid_N_; }

private:
  struct Plane {
    DevicePieces memory;
    int weight = 0;
    size_t stride = 0;
    uint8_t* data = nullptr;
    std::vector<uint8_t> hot;
    bool host_reads = false;  // its host pages readable by the CPU (start_hybrid, promote)
    std::vector<MappedExpertPair::PromptPlane*> views;
  };
  // Each paged weight's experts on the device at `experts` a layer, and its experts (set_resident's split).
  std::map<int, std::pair<int, int>> split_at(int experts) const;
  std::vector<ExpertGroup> split_;
  struct Histogram {
    explicit Histogram(size_t n) : order(n), decode(n), recorded(n), heat(n), unsaved(n) {}
    ExpertOrder order;
    uint32_t* device = nullptr;
    int* slots = nullptr;
    std::vector<uint32_t> decode, recorded;
    std::vector<uint64_t> heat, unsaved;  // lifetime decode counts and the increments awaiting a cache merge
    std::span<const uint16_t> prior;
    int planned = 0;  // the plan's resident experts of the layer (what the CPU path would keep: decode_counts)
    bool lifetime_scores = false;
    size_t desired = 0;
    std::atomic<bool> gather{false};
    int top_k = 0;
    // The layer's recent decode rows and those of them with a host expert (halved as new ones come), for its gather.
    double observed_rows = 0, observed_host_rows = 0;
    uint8_t* resident = nullptr;     // resident() by physical slot on the device, for the round gathers
    uint8_t* cpu_ok = nullptr;       // cpu_readable(layer, slot, false): gate|up host-readable (hybrid layers)
    uint8_t* cpu_ok_down = nullptr;  // cpu_readable(layer, slot, true): gate|up and down host-readable (hybrid_down)
    // The hybrid's kernels in rounds of fewer than kHybridTakeWideRows rows and of more (select_gather), and a layer of
    // these weights, whose tables they take (start_hybrid).
    std::atomic<bool> hybrid[2] = {true, true};
    const MappedExpertPair* hybrid_layer = nullptr;
  };
  bool resident(std::pair<int, int> pair, size_t slot) const;
  bool cpu_readable(const MappedExpertPair& layer, size_t slot, bool whole_pair = false) const;
  // Every page of the slot's gate|up payload on the device.
  bool device_resident(const MappedExpertPair& layer, size_t slot) const;
  // The CPU's take on the layer for rounds of `rows` rows, measured (mapped_experts.cpp); note: what it measured.
  HybridTake calibrate_take(flyx_bmodel* model, const MappedExpertPair& layer, int rows, HybridValue* value,
                            std::string* note);
  // expert_hybrid_share=-2: every hybrid layer's tables measured, or this machine's from the cache (start_hybrid).
  void measured_takes(flyx_bmodel* model, CpuIsa isa);
  void publish_residency(std::pair<int, int> pair, Histogram& h) const;
  bool record_decode(std::pair<int, int> pair, Histogram& h);
  void observe(bool between_requests = false);
  std::vector<ProfileLayer> profile_layers() const;
  void save_profile(std::vector<ProfileLayer> taken);
  void select_gather();
  enum class Placement { ColdPrompt, Load, BetweenRequests };
  void promote(Placement mode);
  void rank_experts(bool all);
  std::array<DevicePieces, 2> prefill_backing_;
  std::deque<Plane> planes_;
  std::deque<MappedExpertPair> pairs_;
  StagingRing<2> prefill_ring_;  // drains before the views or their backing are released
  std::map<std::pair<int, int>, Histogram> histograms_;
  uint8_t* scratch_ = nullptr;
  size_t granule_ = 0, sessions_ = 0;
  uint64_t hits_ = 0, slots_ = 0, full_routes_ = 0;
  uint64_t decode_routes_ = 0, decode_cold_ = 0, decode_cpu_cold_ = 0;  // decode_counts
  double redistribute_seconds_ = 0;               // switch_counts
  uint64_t redistributed_ = 0;
  bool failed_ = false, pending_ = false, verbose_ = false;
  double observed_rows_ = 0;  // decaying decode rows observed (nonzero: the warm placement has served some)
  std::filesystem::path profile_;
  uint64_t fingerprint_ = kFingerprintSeed;
  size_t requests_ = 0;
  unsigned sole_requests_ = 0;  // consecutive requests started at quiescence, saturated at two
  bool profiles_enabled_ = false, has_prior_ = false, warm_start_ = false, user_started_ = false;
  std::shared_mutex pages_mu_;  // shared across submission, exclusive across sync, remap and map publication
  std::mutex mutex_;
  std::atomic<int> max_rows_{0};
  // The online take's shares (kHybridSlots bytes of mapped host memory, HybridPool::tune): freed after the pool's workers.
  struct HostShare {
    uint8_t* host = nullptr;
    ~HostShare() {
      if (host) cudaFreeHost(host);
    }
  } hybrid_share_;
  std::unique_ptr<HybridPool> hybrid_;
  // Host copies of small scale planes in device memory, for the CPU's workers: rank_experts moves experts between
  // slots in them too, so promote takes them again before the workers resume.
  struct ScaleCopy {
    const uint8_t* device = nullptr;
    size_t bytes = 0;
    std::vector<uint16_t> host;
  };
  std::deque<ScaleCopy> scale_copies_;
  void refresh_scale_copies() noexcept;
  int hybrid_K_ = 0, hybrid_N_ = 0;
  bool hybrid_down_ = false;
  int hybrid_kept_ = -1;  // the row classes with the hybrid's kernels at the last placement, for the verbose report
  int gathering_ = -1;    // the layers whose multirow rounds gather, at the last choice, for the verbose report
};
} // namespace flyx::cuda
