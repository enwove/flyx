// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/offload/expert_order.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/offload/hybrid_cache.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/offload/load_layout.h"
#include "backends/cuda/runtime/offload/staging_ring.h"
#include "backends/cuda/runtime/offload/weight_pages.h"

#include <array>
#include <deque>
#include <map>
#include <shared_mutex>
#include <thread>

namespace flyx::cuda {
// The planes an ExpertMat holds, which its pointers say once bound: NVFP4's q and s, packed blocks' data, scales and
// E8M0 exponents, bf16 rows' w, and the per-expert float32 scales rs.  A paged group's binding sets these and no other.
struct ExpertMatPlanes {
  bool w = false, q = false, s = false, blk_data = false, blk_scales = false, blk_e8 = false, rs = false;
  static ExpertMatPlanes of(const ExpertMat& m) {
    ExpertMatPlanes p;
    p.w = m.w != nullptr;
    p.q = m.q != nullptr;
    p.s = m.s != nullptr;
    p.blk_data = m.blk.data != nullptr;
    p.blk_scales = m.blk.scales != nullptr;
    p.blk_e8 = m.blk.e8 != nullptr;
    p.rs = m.rs != nullptr;
    return p;
  }
  bool data() const { return w || q || blk_data; }
  bool scales() const { return s || blk_scales; }
  bool operator==(const ExpertMatPlanes&) const = default;
};
// Every round sees stable projection addresses. At quiescence, equally sized pages can exchange
// physical backing across weights without increasing the device budget or changing any value.
struct MappedExpertPair {
  struct PromptPlane {
    DevicePieces view;
    const DevicePieces* slot = nullptr;
    size_t first = 0, bytes = 0;
    const std::vector<uint8_t>* hot = nullptr;
    const uint8_t* source = nullptr;
    const WeightPages* paged = nullptr;
    uint8_t* dest = nullptr;
    void upload(cudaStream_t stream) const;
  };
  struct Projection {
    ExpertMat mat;
    size_t payload = 0, scales = 0, e8 = 0;  // e8: MXFP4 experts' E8M0 exponents for MXFP8 inputs (BlockMat::e8)
    ExpertMat prompt;
    std::array<PromptPlane, 3> planes;  // payload, scales and E8M0 exponents
    size_t gather_bytes(int pairs) const;
    ExpertMat gather(uint8_t* buffer, const int* ids, int* compact, int pairs, cudaStream_t stream) const;
    // `count` copies of its experts in `buffer` (gather's layout), and the planes that copy into them.
    ExpertMat copies(uint8_t* buffer, int count, GatherPlanes* planes) const;
  };
  // gate: the stacked gate|up, or the gate where gate and up are stored apart (separate: up then holds the up).
  Projection gate, up, down;
  bool separate = false;
  // Its experts have biases (ExpertAddressSpace::rows, read by slot): its rounds never gather, a gathered copy's id
  // being no slot, and the hybrid takes none of its experts.
  bool biased = false;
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
  // Its activation SwiGLU or SiTU with no gate|up biases (kernels.cuh moe_act_base), which the hybrid's finish applies
  // (k_hybrid_finish, SiTU's two betas): the hybrid takes none of a layer of another's experts (the clamped SwiGLU).
  bool base_act = true;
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
  // expert_pack=publish: its experts are not loaded (open registered them; the first phase-2 resource plan packs them
  // from the file straight into the layer's expert_group objects).  Until then its projections' mats are templates
  // (shape, dtype and planes, no memory), it has no planes here, and nothing may read its
  // experts: describe_paged_group takes its geometry from this, copy_group_to_host refuses it.  Null: loaded as ever.
  std::shared_ptr<const PagedExpertLayer> deferred;
  int deferred_resident = 0;  // accepted open split, distinct from the materialized device count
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
                      const flyx_tensor_view* up_view, const uint16_t* expert_prior);
  void prepare_load();
  void set_movable(bool movable) { movable_ = movable; }
  void describe_move_step(int weight, int step);
  // Pins host copies of the device-resident chunks of every paged plane (WeightPages::pin), those a demotion takes
  // first (the highest expert slots) first, in the pinned room left past `pinned_headroom`; makes the moves' streams
  // first (ensure_move_streams).
  void cache_movable_pages(flyx_bmodel* model, size_t pinned_headroom, std::optional<uint64_t> admitted_room);
  // The streams expert moves and exchanges run on (move_stream_; adapt_stream_ under expert_hybrid), made once where a
  // plane is paged; false where none is (nothing moves).  A load that keeps no host copies of its device-resident pages
  // (BackendOptions::expert_load_caches = 0) calls this alone.
  bool ensure_move_streams(flyx_bmodel* model);
  std::span<const int> load_order(int weight) const;
  // `experts` rows of `bytes` in all, one an expert of the layer `weight` names (one of its projections' weights), in
  // model memory: a placement or an exchange that moves an expert to another slot moves its row with it, so the row
  // at a slot is always its expert's (an expert's biases, which the GEMMs read by the slot the route maps to).  A
  // planned load (load_order) leaves the caller to write each expert's row at its slot.
  void* rows(flyx_bmodel* model, int weight, size_t bytes, size_t experts);
  // views: router, router bias, gate|up (or gate) and down; up >= 0: the layer's separately stored up (block.up) and
  // its view; expert_prior: optional model-supplied routing count prior [block.n_experts] (NULL = none).
  void attach(flyx_bmodel* model, MoeBlock& block, int gate, int down, int resident,
              const std::array<const flyx_tensor_view*, 4>& views, int up = -1,
              const flyx_tensor_view* up_view = nullptr, const uint16_t* expert_prior = nullptr,
              std::shared_ptr<const PagedExpertLayer> deferred = nullptr);
  void load_profile();
  // begin 1 or 0: a request's start or end (true).  begin 2: the sole open request's prefill quiescence barrier; false
  // where it is not set (another request open, or no residency changes: set_resident refuses either way).
  bool request_boundary(int begin, cudaStream_t stream);
  // The load's groups of layers (LoadLayout::groups), whose split set_resident moves the pages to.
  void set_split(std::vector<ExpertGroup> groups) { split_ = std::move(groups); }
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
  bool allows_exact_moves() const;
  int expert_move_room(flyx_expert_move_room* room) const;
  void move_exact(flyx_bmodel* model, std::span<const std::pair<const MappedExpertPair*, int>> target,
                  flyx_layer_residency_cost& cost, std::span<const WeightPages::Change> dense,
                  std::span<WeightPages* const> dense_donors);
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
  bool hold_prefill(const MoeBlock& block, cudaStream_t stream);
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
  void read_in_place(const MappedExpertPair& pair);
  void close(const flyx_seq* seq) noexcept;
  void report(FILE* out) const;
  // After the load's placement: the CPU's workers, the host reads of the pages they take and the share of the
  // experts they take, where option expert_hybrid asks for them and a layer's gate|up type has the CPU kernel.
  void start_hybrid(flyx_bmodel* model);
  // After the load's placement: what decode's in-place reads of host expert pages cost on this machine, timed with
  // the GEMM a round runs (a one-row visit, direct and gathered, with and without host experts), for pricing moves
  // and choosing single-row gather.
  void measure_reads(flyx_bmodel* model);
  double measured_read_ms_per_byte() const { return read_ms_per_byte_; }
  double measured_host_bytes() const { return measured_host_bytes_; }
  double r1_gather_overhead() const { return r1_gather_overhead_; }
  double r1_gather_save_per_cold() const { return r1_gather_save_per_cold_; }
  HybridPool* hybrid() { return hybrid_.get(); }
  bool has_hybrid_down() const { return hybrid_down_; }
  void wait_for_adapt(bool report_move = false);
  void report_first_decode_routes(int rounds) const;
  // The widest hybrid layer's inputs and gate|up columns (a sequence's mailbox takes them).
  int hybrid_K() const { return hybrid_K_; }
  int hybrid_N() const { return hybrid_N_; }
  // Paged Class 4 migration hooks: copy expert_group slices out of ExpertAddressSpace planes and
  // release the old WeightPages / DevicePieces and prefill staging ring.
  struct PagedGroupLayout {
    ExpertMat gu_template, dn_template;
    size_t gu_data_stride = 0, gu_scales_stride = 0;
    size_t dn_data_stride = 0, dn_scales_stride = 0;
    size_t gu_data_off = 0, gu_scales_off = 0, gu_rs_off = 0;
    size_t dn_data_off = 0, dn_scales_off = 0, dn_rs_off = 0;
    size_t group_bytes = 0;
    bool has_rs = false;
    bool biased = false;
    bool gather_r1 = false;
    bool gather_multi = false;
    // separate: gate (gu_*) and up (up_*) are stored apart (MappedExpertPair::separate), each with planes of its own
    // in the group (paged_group_offsets: gate's, then up's, then down's), up never read as the second half of a
    // gate|up matrix.  A gate|up layer's offsets are those of a layout without up's planes.
    bool separate = false;
    ExpertMat up_template;
    size_t up_data_stride = 0, up_scales_stride = 0;
    size_t up_data_off = 0, up_scales_off = 0, up_rs_off = 0;
    // How bind() places the templates' planes in a group's object.  Not described (describe_paged_group's templates,
    // the opened layer's matrices): every plane a template points at.  described (paged_group_layout, from the model
    // description before any open): the templates carry every field but no address; their planes are *_planes, the
    // ones expert_mat would have set (expert_mat_planes).  Readers that test a template's pointers for its kind
    // (bind_weights' cold_cpu_mat_dtype) read the bound group's matrices or *_planes on a described layout.
    bool described = false;
    ExpertMatPlanes gu_planes, up_planes, dn_planes;
    // A group's matrices of `count` experts bound to its object at `base`: gate|up (or a separately stored gate),
    // down, and a separately stored up on planes of its own (else none).  bind_weights' bind_paged_group_mats.
    void bind(PagedExpertGroup& pg, uint8_t* base, int count) const;
  };
  PagedGroupLayout describe_paged_group(const MappedExpertPair& pair, int group_experts) const;
  // Copy logical experts [first_expert, first_expert + count) into `dst` (un-permuting physical slots to logical IDs).
  void copy_group_to_host(const MappedExpertPair& pair, const PagedGroupLayout& layout, int first_expert, int count,
                          uint8_t* dst, size_t dst_bytes, cudaStream_t stream) const;
  // Reset `pair`'s logical->physical slot table to identity [0..E-1] once paged weights hold experts in logical order.
  void reset_order_identity(const MappedExpertPair& pair);
  // Release optional host caches on resident WeightPages chunks (reclaiming pinned RAM before paged migration).
  void release_resident_host_caches(flyx_bmodel* model);
  // Legacy weight bytes currently held across MappedExperts planes that migration will free.
  size_t paged_migratable_host_bytes() const;
  size_t paged_migratable_device_bytes(const flyx_bmodel* model = nullptr) const;
  size_t paged_migratable_pinned_bytes() const;
  // Release all WeightPages / DevicePieces backing the planes of `pair` (and clear its PromptPlane views).
  void release_layer_planes(flyx_bmodel* model, const MappedExpertPair& pair);
  // Release the fixed prefill staging ring (`prefill_backing_` + `prefill_ring_`).
  void release_prefill_ring(flyx_bmodel* model);
  bool paged_released() const { return paged_released_; }
  int layer_resident_experts(const MappedExpertPair& layer) const;
  int layer_device_page_bytes(const MappedExpertPair& layer, int count, uint64_t* out, uint64_t* unbacked) const;
  int layer_prefill_copy_bytes(const MappedExpertPair& layer, int count, int32_t* min_rows, uint64_t bytes[3]) const;
  int layer_expert_host_copy(const MappedExpertPair& layer, int expert) const;
  int layer_router_hits(const MappedExpertPair& layer, uint64_t* out_distinct, uint64_t* out_rows,
                        uint64_t* per_expert, int32_t n_per_expert) const;
  std::vector<double> layer_prior_scores(const MappedExpertPair& layer) const;
  // The decode profile for the unified planner (flyx_backend_api::expert_prior_scores): the layer named by its
  // histogram's key, its file routes blended with the model prior as read_profile blends them, normalized into
  // out[0..n); false (out untouched) where the layout ranks its own slots (not movable), profiles are off, no file of
  // this model was read, the file held no route through the layer, or n is not its expert count.
  bool profile_scores(std::pair<int, int> weights, double* out, size_t n) const;
  // The unified load's recording of the decode profile (paged::profile_request_boundary), which the request
  // boundaries here no longer do once the planes moved to the paged runtime: whether a profile file is read and
  // written at all; a window's decode routes added to the layer's counts awaiting the merge; the layers whose planes
  // did not move, recorded here as a boundary would (baseline_only: their counts now become the window's start);
  // and the merge (save_profile: true merged, false kept for the next).
  bool profile_recording() const { return profiles_enabled_ && !profile_.empty(); }
  bool add_profile_routes(std::pair<int, int> weights, std::span<const uint64_t> routes);
  uint64_t record_unmigrated_profile(bool baseline_only);
  bool flush_profile() { return save_profile(); }

private:
  struct Plane {
    DevicePieces memory;
    std::unique_ptr<WeightPages> paged;
    int weight = 0;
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
  std::pair<std::vector<Page>, std::vector<Page>> rank_pages(bool priced);
  bool read_profile();
  // A movable layout's read of the profile for the planner alone (load_profile): profile_blend and profile_local of
  // every layer, nothing the placement here ranks by (heat, order, warm_start_, has_prior_).
  void read_profile_blend();
  bool preordered_load_ = false;
  bool exact_layer_counts_ = false;
  bool movable_ = false;
  // The layer (its histogram's key: gate|up or gate, and down) holds `weight`: one of those two or its separately
  // stored up.  Every page move and expert move of a layer takes all of its weights' planes.
  bool holds(std::pair<int, int> layer, int weight) const;
  // The layer's separately stored up weight (ups_), or -1.
  int up_weight(std::pair<int, int> layer) const;
  std::map<int, int> ups_;  // a layer's separately stored up, by its gate
  std::map<int, int> move_steps_;
  CudaStream move_stream_;
  CudaStream adapt_stream_;
  // Each paged weight's experts on the device at `experts` a layer, and its experts (set_resident's split).
  std::map<int, std::pair<int, int>> split_at(int experts) const;
  std::vector<ExpertGroup> split_;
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
    explicit Histogram(size_t n) : order(n), decode(n), recorded(n), heat(n), unsaved(n), router_unit(n) {}
    ExpertOrder order;
    uint32_t* device = nullptr;
    int* slots = nullptr;
    std::vector<uint32_t> decode, recorded;
    std::vector<uint64_t> heat, unsaved;  // lifetime counts and increments awaiting cache merge
    RouterHitUnitTracker router_unit;     // active residency/epoch unit (D, T) & per-expert hits
    std::vector<uint16_t> prior;
    int planned = 0;  // the plan's resident experts of the layer (what the CPU path would keep: decode_counts)
    bool lifetime_scores = false;
    std::atomic<bool> gather[2] = {false, false};
    bool biased = false;  // a layer of these weights with expert biases (MappedExpertPair::biased): never gathers
    int top_k = 0, visits = 0;  // visits: the program's to the layer (a repeated layer counts each route of each)
    // The layer's recent decode rows, rows with a host expert, and cold routes (halved as new ones come), for gather.
    double observed_rows = 0, observed_host_rows = 0, observed_cold_routes = 0;
    uint8_t* resident = nullptr;     // resident() by physical slot on the device, for the round gathers
    uint8_t* cpu_ok = nullptr;       // cpu_readable(layer, slot, false): gate|up host-readable (hybrid layers)
    uint8_t* cpu_ok_down = nullptr;  // cpu_readable(layer, slot, true): gate|up and down host-readable (hybrid_down)
    // The hybrid's kernels in rounds of fewer than kHybridTakeWideRows rows and of more (select_gather), and a layer of
    // these weights, whose tables they take (start_hybrid).
    std::atomic<bool> hybrid[2] = {true, true};
    const MappedExpertPair* hybrid_layer = nullptr;
    // The distributions a sole request's prompt end ranked by (its prompt's routes, the prior), for the fit at its end.
    std::vector<double> mix_prompt, mix_prior;
    // The profile file's counts for the layer as the load read them (profile_scores): their sum (0: no machine
    // history here, the planner keeps its own seed) and their blend with the prior (read_profile's, kPriorWeight),
    // normalized (profile_planner_scores; empty where the sum is 0).
    uint64_t profile_local = 0;
    std::vector<double> profile_blend;
    // Its planes moved to the paged runtime (release_layer_planes): the paged recorder reads its counter from there;
    // record_unmigrated_profile the others.
    bool profile_migrated = false;
  };
  bool resident(std::pair<int, int> pair, size_t slot) const;
  size_t host_bytes(std::pair<int, int> pair, size_t slot) const;
  bool cpu_readable(const MappedExpertPair& layer, size_t slot, bool whole_pair = false, int target = -1) const;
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
  bool save_profile();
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
  struct SlotSwap { std::pair<int, int> weights; int a, b; };
  bool exchange_paged_plane(const Plane& plane, std::span<const SlotSwap> swaps, uint8_t* host_scratch,
                            WeightSwapTiming& timing);
  // ColdPrompt's swaps: in each layer, the experts in slots whose pages are all on the device for higher scoring ones
  // in slots that are not, the swaps `rows` rows repay; the bytes swapped. A restore scores the destination
  // layout but exchanges the current slots, leaving the table unpublished until the restore commits.
  size_t exchange_experts(double rows, std::vector<SlotSwap>* restoring = nullptr);
  void schedule_paged_adapt(double rows);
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
  uint64_t request_host_bytes_ = 0, request_cpu_routes_ = 0, request_host_routes_ = 0;
  double redistribute_seconds_ = 0;               // switch_counts
  uint64_t redistributed_ = 0;
  bool paged_released_ = false;
  std::atomic<bool> failed_{false};
  bool pending_ = false, verbose_ = false;
  double observed_rows_ = 0;  // decaying decode rows observed (nonzero: the warm placement has served some)
  std::filesystem::path profile_;
  uint64_t fingerprint_ = kFingerprintSeed;
  size_t requests_ = 0;
  std::atomic<bool> prefill_barrier_{false};
  bool profiles_enabled_ = false, learned_cache_ = false, has_prior_ = false, warm_start_ = false,
       user_started_ = false;
  mutable std::shared_mutex pages_mu_;  // shared across submission, exclusive across sync, remap and map publication
  double donor_remap_ms_ = 0;
  uint64_t donor_remap_bytes_ = 0;
  uint32_t donor_samples_ = 0;
  mutable std::mutex mutex_;
  std::atomic<bool> deferred_host_maps_{false};
  std::mutex save_mu_;  // one profile merge at a time (save_profile); taken before mutex_, never while holding it
  std::atomic<int> max_rows_{0};
  std::unique_ptr<HybridPool> hybrid_;
  // Host copies of small scale planes in device memory, for the CPU's workers: rank_experts moves experts between
  // slots in them too, so promote takes them again before the workers resume.
  struct ScaleCopy {
    const uint8_t* device = nullptr;
    size_t bytes = 0;
    uint16_t* address = nullptr;
    std::vector<uint16_t> host;
  };
  std::deque<ScaleCopy> scale_copies_;
  void refresh_scale_copies() noexcept;
  std::mutex adapt_mu_;
  std::jthread adapt_thread_;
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
  double read_ms_per_byte_ = 0, measured_host_bytes_ = 0, copy_ms_per_byte_ = 0, swap_ms_per_byte_ = 0, pair_ms_ = 0;
  double r1_gather_overhead_ = 0, r1_gather_save_per_cold_ = 0;
  double pair_time_ = 0, pairs_timed_ = 0;
};
} // namespace flyx::cuda
