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
  // gate: the stacked gate|up, or the gate where gate and up are stored apart (separate: up then holds the up).
  Projection gate, up, down;
  bool separate = false;
  // [2]: [0] single-row rounds (R == 1, measured at load), [1] multi-row rounds (R > 1).
  const std::atomic<bool>* gather = nullptr;
  bool gather_for(int rows) const { return gather && gather[rows > 1].load(std::memory_order_relaxed); }
  // [n_experts] by physical slot: every page of its projections on the device (ExpertAddressSpace::resident).
  const uint8_t* resident = nullptr;
  int stage_min_rows = INT_MAX;
  class ExpertAddressSpace* owner = nullptr;
  std::pair<int, int> weights{-1, -1};  // the gate|up (or gate) and down weights
  int hidden = 0, top_k = 0;  // the block's; the hybrid's calibration routes its visits
  float situ_beta = 0.f, situ_linear_beta = 0.f;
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
  // The gate|up (or gate, and separately stored up) block scales the CPU reads (binary16, NVFP4's e4m3 bytes): the
  // mapped plane, or a host copy of a plane small enough to sit in device memory (ExpertAddressSpace::allocate).
  const void* cpu_scales = nullptr;
  const void* up_cpu_scales = nullptr;
  // Whole-expert hybrid mode (expert_hybrid>=1 with moe_situ=exact on NVFP4 q8 / Q8_0): down scales and flag.
  const void* down_cpu_scales = nullptr;
  bool hybrid_down = false;
  bool is_draft = false;
};

class ExpertAddressSpace {
public:
  void* allocate(flyx_bmodel* model, int weight, size_t bytes, size_t experts, size_t hot,
                 size_t layer_max_stride = 0);
  // Describe the mapped planes and the layer keys in bind order. prepare_load sets their slot and backing tables
  // before allocate or attach publishes any of them.
  void describe_weight(int weight, size_t experts, size_t hot, size_t layer_max_stride, size_t payload,
                       size_t scales, size_t gains);
  void describe_layer(flyx_bmodel* model, int gate, int down, int resident, size_t experts,
                      const std::array<const flyx_tensor_view*, 4>& views, int up,
                      const flyx_tensor_view* up_view, const uint16_t* expert_prior, bool is_draft = false);
  void prepare_load();
  std::span<const int> load_order(int weight) const;
  // views: router, router bias, gate|up (or gate) and down; up >= 0: the layer's separately stored up (block.up) and
  // its view; expert_prior: optional model-supplied routing count prior [block.n_experts] (NULL = none);
  // is_draft: true when the MoE block belongs to a drafter (e.g. HC/MTP) rather than a target RUN visit.
  void attach(flyx_bmodel* model, MoeBlock& block, int gate, int down, int resident,
              const std::array<const flyx_tensor_view*, 4>& views, int up = -1,
              const flyx_tensor_view* up_view = nullptr, const uint16_t* expert_prior = nullptr,
              bool is_draft = false);
  struct ResidentBankSpec {
    int gate = -1;
    int down = -1;
    size_t experts = 0;
  };
  // Record an unattached fully resident target MoE layer in a mapped-expert model so cold_host_share() includes its
  // zero-cold routed slots and resident_ms_per_token() counts matching-shape resident visits.
  void note_resident_layer(flyx_bmodel* model, const MoeBlock& block, const ResidentBankSpec* spec = nullptr);
  void load_profile();
  // begin 1 or 0: a request's start or end (true).  begin 2: the sole open request's prefill quiescence barrier; false
  // where it is not set (another request open, or no residency changes: set_resident refuses either way).
  bool request_boundary(int begin, cudaStream_t stream);
  // The load's groups of layers (OffloadPlan::groups), whose split set_resident moves the pages to.
  void set_split(std::vector<ExpertGroup> groups) { split_ = std::move(groups); }
  // Immutable model descriptor captured at bind() for dry-run fresh-open placement in cold_bytes(mode=1,2).
  void set_spec(MappedModelSpec spec) { spec_ = std::move(spec); }
  // The device keeps `experts` a layer: each plane changes by what the load's formula changes between the count its
  // pages were last set to and this one (mapped_cold_split: each layer's cold experts, and each plane covering the
  // layer's aligned resident slots mapped_layer_resident_slots / mapped_plane_device_pages, a layer the load gave no
  // host pages keeping all of them and its share of the cold ones spread evenly over the group's layers that have host
  // pages), so a warm start's placement across layers stays.  Within each plane the coldest device pages move to host
  // memory, the hottest host pages to the device, addresses kept; planes giving pages back go first.  The same count
  // again moves no page; a count and back restores every plane's page count (the bytes exactly).  1, refused, while a
  // request is open; 2 where it never moves (residency changes off, or pages failed); experts -1 asks only (0: it would
  // move); FLYX_ERR_OOM, the device short part way (the pages moved so far stand); 0 moved, *out what it moved.
  int set_resident(flyx_bmodel* model, int experts, flyx_residency_cost* out);
  // Reads only (ABI 66, expert_cold_routes): for n = 0 .. n_out - 1, the distinct experts off the device that `rows`
  // independent rows route to at set_resident(n)'s split (split_at), each layer's experts ranked by the scores the
  // placement ranks by (Histogram::order.scores), a row taking expert e as often as top_k times its share of the
  // layer's scores, summed over a token's visits of the mapped layers (rows 1: its cold routes).  Entries written (0:
  // no mapped layer).
  int cold_routes(int rows, double* out, int n_out);
  // Reads only (ABI 86, expert_cold_bytes): for n = 0 .. n_out - 1, byte-weighted cold host traffic per decoded token.
  // mode == FLYX_COLD_BYTES_IN_PLACE (0): in-place set_resident(n) page placement on the live model.
  // mode == FLYX_COLD_BYTES_FRESH_TARGET (1): dry-run fresh plain-target open at cap n (plan_mapped_open + price).
  // mode == FLYX_COLD_BYTES_FRESH_FULL (2): dry-run fresh full-descriptor open at cap n (plan_mapped_open + price).
  int cold_bytes(int cur_cap, int mode, flyx_cold_bytes_point* out, int n_out) const;
  std::shared_lock<std::shared_mutex> reading();
  size_t gather_bytes(int pairs) const;
  void note_rows(int rows, bool drafted = true);
  void set_rows(int gather_rows, int planned_rows);
  // Widest lowered round (1..FLYX_MAX_ROWS, 0 before any round is lowered): sizes a session's expert gather buffers
  // (including R==1 single-row gather).
  int gather_rows() const { return gather_rows_.load(std::memory_order_relaxed); }
  // Widest lowered drafted round (1..FLYX_MAX_ROWS, staying 1 when only plain or prompt-lookup plans are lowered):
  // prices expected decode rows and per-layer gather vs in-place read cost without letting rare lookup rounds
  // scale plain-decode swap budgets by FLYX_MAX_ROWS.
  int planned_rows() const { return planned_rows_.load(std::memory_order_relaxed); }
  uint64_t gather_gen() const { return gather_gen_.load(std::memory_order_relaxed); }
  void init_prefill(flyx_bmodel* model, const std::array<size_t, 3>& slots);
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
  // A layer-major pass's MoE node (plan.cpp, LayerMajor): each projection's cold pages staged to the prompt slots once
  // for all its sub-passes, whose prefill() calls read them there; each slot is released after the last sub-pass's
  // use (or here, at the latest).
  void hold_prefill(const MoeBlock& block, cudaStream_t stream);
  void release_prefill();
  void open();
  // A sole request's prompt has run (its last pass): rank the experts by the mixture of its routes and the prior its
  // kind of request was fitted to (PromptMixture), and price the moves the decode after it repays, `decode_limit`
  // tokens at most (negative: the request named none, its limit the context's end).  The moves wait for its first
  // round (start_rounds).
  void finish_prompt(cudaStream_t stream, int decode_limit, int context_room = -1);
  // A round is about to be submitted on `stream`: the moves a prompt's end left due go first (quiescent, the request
  // still the only one), after its first token has gone out.
  void start_rounds(cudaStream_t stream);
  void close(const flyx_seq* seq) noexcept;
  void report(FILE* out) const;
  // After the load's placement: the CPU's workers, the host reads of the pages they take and the share of the
  // experts they take, where option expert_hybrid asks for them and a layer's gate|up type has the CPU kernel.
  void start_hybrid(flyx_bmodel* model);
  // After the load's placement: what decode's in-place reads of host expert pages cost on this machine, timed with
  // the GEMM a round runs (a one-row visit, direct and gathered, with and without host experts), for pricing moves
  // and choosing single-row gather.
  void measure_reads(flyx_bmodel* model);
  double read_ms_per_byte() const { return read_ms_per_byte_; }
  double measured_read_ms_per_byte() const { return read_ms_per_byte_; }
  double measured_host_bytes() const { return measured_host_bytes_; }
  double resident_visit_ms() const { return resident_visit_ms_; }
  // Fraction [0, 1] of routed MoE visits hitting host experts across all MoE layers (attached mapped layers and
  // unattached fully resident layers) from current placement histograms and observed decode hits (-1.0 if unmeasured).
  double cold_host_share() const;
  // Expected cold expert bytes read per target decode token across all MoE layers (< 0 if unmeasured; 0.0 if all
  // scored/observed routes are resident). Computed per physical mapped bank using exact visits, top_k, and stride.
  double cold_bytes_per_token() const;
  // Lower bound on all-device 1-row MoE compute time per target decode token (ms), summing resident_visit_ms across
  // MoE visits matching the timed layer's shape/dtype (0 if unmeasured or when no target visit matches; *valid is true
  // whenever measure_reads() timed a layer with a recorded shape).
  double resident_ms_per_token(bool* valid = nullptr) const;
  HybridPool* hybrid() { return hybrid_.get(); }
  bool has_hybrid_down() const { return hybrid_down_; }
  // The widest hybrid layer's inputs and gate|up columns (a sequence's mailbox takes them).
  int hybrid_K() const { return hybrid_K_; }
  int hybrid_N() const { return hybrid_N_; }

private:
  struct Plane {
    DevicePieces memory;
    int weight = 0;
    size_t experts = 0;
    size_t stride = 0;
    size_t layer_max_stride = 0;  // widest expert plane stride of this plane's layer (aligned initial / set_resident sizing)
    size_t payload_stride = 0;    // paired payload plane stride for scale planes (priced residency protection)
    bool is_scale = false;
    uint8_t* data = nullptr;
    std::vector<uint8_t> hot;
    // Pages evicted by set_resident() since the last promote(), in eviction order (LIFO). Returning a temporary
    // prefill loan before promote() runs restores these exact pages so gate/up/down stay aligned across 2 MiB VMM
    // pages and pending ColdPrompt expert exchanges (start_rounds) pack hot experts cleanly.
    std::vector<size_t> lent_pages;
    bool host_reads = false;  // its host pages readable by the CPU (start_hybrid, promote)
    std::vector<MappedExpertPair::PromptPlane*> views;
  };
  Plane& describe_plane(int weight, size_t bytes, size_t experts, size_t hot, size_t layer_max_stride);
  struct Page {
    double frequency;
    size_t order;
    Plane* plane;
    size_t index;
  };
  // promote(Load)'s page exchanges (plan_load_page_swaps), which prepare_load makes in the tables before upload.
  std::vector<MappedPageSwap> load_page_swaps() const;
  bool read_profile();
  bool preordered_load_ = false;
  // The layer (its histogram's key: gate|up or gate, and down) holds `weight`: one of those two or its separately
  // stored up.  Every page move and expert move of a layer takes all of its weights' planes.
  bool holds(std::pair<int, int> layer, int weight) const;
  std::map<int, int> ups_;  // a layer's separately stored up, by its gate
  // Each paged weight's experts on the device at `experts` a layer, and its experts (set_resident's split).
  std::map<int, std::pair<int, int>> split_at(int experts) const;
  std::vector<ExpertGroup> split_;
  MappedModelSpec spec_;
  // set_resident: the split the pages were last set to (-1: the load's, the open's gpu_experts), each plane's pages a
  // change that stopped part way moved since, and what the plane's range cut off its last target (signed): the
  // formula's change applies from there.  At the ends of the range a split's device bytes are then not split_at's
  // exactly; the engine's ledger follows the bytes memory() reports, not the estimate.
  int count_ = -1;
  std::vector<int64_t> stopped_pages_, clamped_pages_;
  // set_resident: pages moved since the device's residency tables were last published (a publish refused, as WDDM
  // refuses copies while the machine's memory is short): the next change publishes them, moving pages or not.
  bool unpublished_ = false;
  struct Histogram {
    explicit Histogram(size_t n) : order(n), decode(n), recorded(n), heat(n), unsaved(n) {}
    ExpertOrder order;
    uint32_t* device = nullptr;
    int* slots = nullptr;
    std::vector<uint32_t> decode, recorded;
    std::vector<uint64_t> heat, unsaved;  // lifetime decode counts and the increments awaiting a cache merge
    std::vector<uint16_t> prior;
    int planned = 0;  // the plan's resident experts of the layer (what the CPU path would keep: decode_counts)
    bool lifetime_scores = false;
    size_t desired = 0;
    std::atomic<bool> gather[2] = {false, false};
    int top_k = 0, visits = 0;  // visits: the program's to the layer (a repeated layer counts each route of each)
    std::vector<int> target_top_ks;  // per-visit top_k across target RUN visits only (excludes draft-only MTP MoE)
    bool target = false;  // a target visit described the layer (describe_layer; draft-only MTP MoE: false)
    // The layer's recent decode rows, rows with a host expert, and cold routes (halved as new ones come), for gather.
    double observed_rows = 0, observed_host_rows = 0, observed_cold_routes = 0;
    // Per-bank decode routed hits/slots and host-page bytes observed under the current placement (reset on moves).
    uint64_t observed_hits = 0, observed_slots = 0;
    double observed_host_bytes = 0.0;
    uint8_t* resident = nullptr;     // resident() by physical slot on the device, for the round gathers
    uint8_t* cpu_ok = nullptr;       // cpu_readable(layer, slot, false): gate|up host-readable (hybrid layers)
    uint8_t* cpu_ok_down = nullptr;  // cpu_readable(layer, slot, true): gate|up and down host-readable (hybrid_down)
    // The hybrid's kernels in rounds of fewer than kHybridTakeWideRows rows and of more (select_gather), and a layer of
    // these weights, whose tables they take (start_hybrid).
    std::atomic<bool> hybrid[2] = {true, true};
    const MappedExpertPair* hybrid_layer = nullptr;
    // The distributions a sole request's prompt end ranked by (its prompt's routes, the prior), for the fit at its end.
    std::vector<double> mix_prompt, mix_prior;
  };
  bool resident(std::pair<int, int> pair, size_t slot) const;
  size_t slot_host_bytes(std::pair<int, int> pair, size_t slot) const;
  bool has_host_pages(std::pair<int, int> pair) const;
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
  void save_profile();
  void select_gather(bool r1_only = false);
  enum class Placement { ColdPrompt, Load, BetweenRequests };
  // Load moves every page the scores ask for; the others the moves that `rows` decode rows are expected to repay
  // (moves_that_pay: each move's saving a row against its measured cost).  Throws PageMoveRefused where the driver
  // refused a remap part way: the pairs exchanged by then stand, the rest keep their backing and bytes, every page
  // mapped as the tables say (another error leaves them as they are).
  void promote(Placement mode, double rows = 0);
  // After a refused move: every touched page (a plane's) mapped as the tables say, with its prompt views and the CPU's
  // reads of it; false where the driver still refuses.
  bool remap(const std::vector<std::pair<Plane*, size_t>>& touched);
  // The page moves of request boundaries (promote's) after the driver refused one: none at the boundaries between
  // tries, 0, 1, 3, 7 ... of them (the next boundary, then every 2nd, 4th ...), until a move goes through.  Waiting
  // changes no value: the placement stays as it is.  moves_due: a boundary that would move pages, whether they may.
  bool moves_due();
  void move_refused(const PageMoveRefused& e);
  unsigned refused_moves_ = 0, moves_wait_ = 0;
  void rank_experts(bool upload);
  // ColdPrompt's swaps: in each layer, the experts in slots whose pages are all on the device for higher scoring ones
  // in slots that are not, the swaps `rows` rows repay; the bytes swapped.
  size_t exchange_experts(double rows);
  // At a sole request's prompt end: the scores, the mixture of its prompt's routes and the prior (h.heat) by the
  // weight its prompt's length was fitted to (the session's on `stream` where it has fitted one, else this machine's);
  // the distributions kept for the fit.
  void rank_by_prompt(cudaStream_t stream);
  // At its end: the weight its decode supports (fit_mixture), learned for prompts of its length, and its decode rows,
  // the session's and this machine's.
  void fit_prompt_mixture(cudaStream_t stream);
  // The decode rows a placement made now is expected to serve: the recent replies' (the session's on `stream`, else
  // this machine's, kept between loads), at most the request's own limit (`decode_limit` tokens of planned_rows() rows;
  // negative: none named).  Before any reply: that limit, or where it names none the prompt's rows.
  double expected_rows(int decode_limit, cudaStream_t stream, int context_room = -1) const;
  // learned_, kept between loads beside the decode profile (read by load_profile; written after a request's end that
  // learned, outside the locks, one write at a time under save_mu_).
  std::filesystem::path learned_file() const;
  void save_learned() noexcept;
  // A kernel's time to copy host page bytes (a gathered round's, and a move's), measured once: host pages copied in
  // turn.
  void measure_copies();
  // The ms a decoded row spends on a byte of the layer's experts in host pages (measure_reads, measure_copies).
  double read_ms_per_byte(const Histogram& h) const;
  std::array<DevicePieces, 3> prefill_backing_;
  std::deque<Plane> planes_;
  ExpertRelocationStaging relocation_staging_;
  std::deque<MappedExpertPair> pairs_;
  StagingRing<3> prefill_ring_;  // drains before the views or their backing are released
  struct PrefillHold {
    const MappedExpertPair* pair = nullptr;
    std::unique_ptr<StagingRing<3>::Pipeline> pipe;
    bool waited[3] = {};
  } hold_;  // hold_prefill's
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
  std::atomic<bool> prefill_barrier_{false};
  bool profiles_enabled_ = false, learned_cache_ = false, has_prior_ = false, warm_start_ = false,
       user_started_ = false;
  mutable std::shared_mutex pages_mu_;  // shared across submission, exclusive across sync, remap and map publication
  mutable std::mutex mutex_;
  std::mutex save_mu_;  // one profile merge at a time (save_profile); taken before mutex_, never while holding it
  std::atomic<int> gather_rows_{0}, planned_rows_{0};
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
  int hybrid_kept_ = -1;   // the row classes with the hybrid's kernels at the last placement, for the verbose report
  int gathering_ = -1;     // the layers whose multirow rounds gather, at the last choice, for the verbose report
  int gathering_r1_ = -1;  // the layers whose single-row rounds gather, at the last choice, for the verbose report
  std::atomic<uint64_t> gather_gen_{0};  // bumped whenever select_gather() changes a layer's gather or hybrid choice
  // What the requests taught: the prompt-end ranking's weight by prompt length (fitted at each sole request's end)
  // and the decode rows a request has had (decaying; negative before the first): this machine's (learned_, kept
  // between loads; learned_due_: changed since written) and each session's, by its stream.  The prompt rows of the
  // request whose fit is due (mix_due_).
  LearnedPlacement learned_;
  std::map<cudaStream_t, LearnedPlacement> sessions_learned_;
  bool mix_due_ = false, learned_due_ = false;
  double mix_rows_ = 0;
  // A prompt end's moves, due at the request's first round (start_rounds), priced over move_rows_ decode rows.
  std::atomic<bool> move_due_{false};
  double move_rows_ = 0;
  // Measured on this machine: ms a host page byte takes decode to read in place (measure_reads) and a kernel to copy
  // (measure_copies), single-row gather fixed overhead and per-cold-route saving (measure_reads), a swapped expert
  // byte (the swaps' copies, decaying) and a page pair (copies and remaps averaged over exchanges,
  // pair_time_ / pairs_timed_); 0 until measured.
  double read_ms_per_byte_ = 0, measured_host_bytes_ = 0, resident_visit_ms_ = 0, copy_ms_per_byte_ = 0,
         swap_ms_per_byte_ = 0, pair_ms_ = 0;
  double r1_gather_overhead_ = 0, r1_gather_save_per_cold_ = 0;
  double pair_time_ = 0, pairs_timed_ = 0;
  struct MoeShapeKey {
    int hidden = 0;
    int inter = 0;
    int top_k = 0;
    int gate_kind = 0;
    int down_kind = 0;
    bool separate = false;
    bool operator==(const MoeShapeKey&) const = default;
  };
  static MoeShapeKey shape_of(const MoeBlock& b);
  static MoeShapeKey shape_of(const MappedExpertPair& p);
  struct ResidentBank {
    int gate = -1;
    int down = -1;
    size_t experts = 0;
  };
  std::map<std::pair<int, int>, ResidentBank> resident_banks_;
  uint64_t resident_routed_slots_ = 0;
  std::vector<MoeShapeKey> resident_shapes_;
  bool has_measured_shape_ = false;
  MoeShapeKey measured_shape_{};
};
} // namespace flyx::cuda
