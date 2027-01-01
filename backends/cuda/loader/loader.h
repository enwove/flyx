// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Load-only weight uploader: maps description weights onto device or pinned host memory during open_model(),
// keeping transient dedup maps and double-buffered staging scoped to bind() instead of flyx_bmodel.
#pragma once

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backends/common/target_stacks.h"
#include "backends/cuda/backend.h"
#include "backends/cuda/loader/expert_destination.h"
#include "backends/cuda/loader/file_reads.h"
#include "backends/cuda/loader/layout.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/loader/weight_layout.h"
#include "backends/cuda/runtime/working_set.h"
#include <deque>
#include <set>

namespace flyx::cuda {

// Page-locked buffers the packed rows go through to the device, two in turn: the rows of one are laid out while the
// other is copied (WeightLoader::pack_rows). Made at the first upload, freed when WeightLoader ends.
// Also owns a small double-buffered device BF16 staging pair (2 x 16 MiB, allocated lazily) so drafter linears
// stream-quantize directly into NVFP4/Q8_0 on `st` without uploading a full BF16 copy first.
struct LoadStaging {
  static constexpr size_t kBytes = kLoadSlotBytes;
  static constexpr size_t kQuantBytes = size_t(16) << 20;
  struct Slot {
    uint8_t* buf = nullptr;
    cudaEvent_t done = nullptr;
    Slot() = default;
    Slot(const Slot&) = delete;
    Slot& operator=(const Slot&) = delete;
    ~Slot() {
      if (done) cudaEventDestroy(done);
      if (buf) cudaFreeHost(buf);
    }
  };
  Slot slots[2];
  bf16* d_quant[2] = {nullptr, nullptr};
  size_t d_quant_bytes = 0;
  uint8_t* d_qout_data = nullptr;
  size_t d_qout_data_cap = 0;
  uint8_t* d_qout_scales = nullptr;
  size_t d_qout_scales_cap = 0;
  float* d_qout_rs = nullptr;
  size_t d_qout_rs_cap = 0;
  float* gains_buf = nullptr;
  size_t gains_cap = 0;
  size_t gains_off = 0;
  cudaStream_t st = nullptr;
  int next = 0;
  LoadStaging();
  ~LoadStaging();
  int turn() { return std::exchange(next, next ^ 1); }  // the slot whose turn it is
  // That slot once the copies out of it are done.  send queues the next ones, sent follows their last.
  Slot& take() {
    Slot& slot = slots[turn()];
    CK(cudaEventSynchronize(slot.done));
    return slot;
  }
  void send(void* dst, const void* src, size_t bytes) {
    CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st));
  }
  void sent(Slot& slot) { CK(cudaEventRecord(slot.done, st)); }
  void ensure_quant_staging(size_t min_bytes);
  void ensure_quant_host_out(size_t data_bytes, size_t scales_bytes, size_t rs_elems);
  const float* stage_gains(const float* src, size_t count);
};

// Target quantization applied on the fly during WeightLoader::lin_stack_quant for drafter linears.
enum class DraftQuant { kNone, kNvfp4, kQ8 };

struct DraftQuants {
  DraftQuant mtp = DraftQuant::kNone;
  DraftQuant dflash = DraftQuant::kNone;
  DraftQuant dspark = DraftQuant::kNone;
  DraftQuant dspine = DraftQuant::kNone;
  DraftQuant eagle4 = DraftQuant::kNone;
};

// The state indices of the description -> this backend's tables.
struct StateMap {
  std::vector<int> kv, gdn, sconv, index;  // per description state: index in StateTable::kv / ::gdn / ::sconv, else -1
  std::vector<bool> ring;
};

using flyx::backends::StackForm;  // the form a stack of several formats is held in

StateMap bind_states(flyx_bmodel* m, const flyx_model_desc& d);
// A block's adapters without their weights: each linear's rank as uploaded, its columns and its scale.
Adapters shape_adapters(const flyx_model_desc& d, const flyx_lora* l, int n);

// WeightLoader binds into `sink` while this lives (null: into allocations of its own).
struct SlabSinkGuard {
  flyx_bmodel* model;
  SlabSink* prev;
  SlabSinkGuard(flyx_bmodel* m, SlabSink* s) noexcept : model(m), prev(m->slab_sink) { m->slab_sink = s; }
  ~SlabSinkGuard() noexcept { model->slab_sink = prev; }
  SlabSinkGuard(const SlabSinkGuard&) = delete;
  SlabSinkGuard& operator=(const SlabSinkGuard&) = delete;
};

class AdapterCarve;

// Metadata retained by bind_skeleton() until materialize_from_disk() writes all paged weight objects directly from
// disk into their final ObjectTable slabs (then freed immediately).
struct SkeletonData {
  std::vector<flyx_weight> weights;
  std::deque<std::pair<flyx_tensor_view, std::string>> views;
  std::vector<flyx_block> blocks;
  std::vector<flyx_state> states;
  flyx_model_desc desc{};
  std::vector<std::vector<int>> phys_wls;
  int embed_wl = -1;
  int head_wl = -1;
  DraftQuants dq{};
  DraftQuant hc_dq = DraftQuant::kNone;
  StateMap sm;
  std::unordered_map<int, std::shared_ptr<const PagedExpertLayer>> expert_layers;
  std::unordered_map<int, std::vector<double>> expert_priors;
  std::unordered_map<int, std::pair<int, int>> expert_weight_keys;
  // An MTP's MoE block whose routed experts are expert layer drafter_expert_layer (one past phys_wls: the drafter's own
  // routed layer of the manifest); -1 both: the MoE binds its experts inside the MTP's layer part.
  int drafter_expert_layer = -1;
  int drafter_expert_block = -1;
  std::vector<char> block_is_paged;
  std::shared_ptr<AdapterCarve> adapter_carve;  // the room of every block's adapters (null: no block has any)
};

inline bool linear_stack_compatible(const flyx_weight& a, const flyx_weight& b, bool packed_blocks) {
  const auto& x = *a.t;
  const auto& y = *b.t;
  if (x.ndim != 2 || y.ndim != 2 || x.shape[1] != y.shape[1]) return false;
  auto fp4 = [](int type) { return type == FLYX_DT_NVFP4 || type == FLYX_DT_GGML_NVFP4; };
  if (fp4(x.dtype) != fp4(y.dtype)) return false;
  const bool px = packed_blocks && blocks_supported(x.dtype, int(x.shape[1]));
  const bool py = packed_blocks && blocks_supported(y.dtype, int(y.shape[1]));
  return px == py && (!px || a.activations == b.activations);
}

DraftQuant resolve_hc_quant(const flyx_model_desc& d, const std::vector<char>& draft, const BackendOptions& options);

// Per weight of `d`, 1 where a block's bind reads it itself (a paged layer's object or the block's own binding):
// bind_skeleton uploads every other 1-D [hidden] vector of numbers apart, for FLYX_NODE_RES_MIX (vec_weights), so a
// weight left out here is held twice.
std::vector<char> block_owned_weights(const flyx_model_desc& d);

// What drafter linears hold once uploaded, for the active-precision report (flyx_bmodel::active_draft_weights):
// "nvfp4" (NVFP4 planes), "q8" (Q8_0 blocks, made at load or kept from the file) or "exact" (the file's own
// precision: bf16, or GGML blocks of another type kept as they are), whichever most of `lins` hold; "" when none
// was uploaded.  The policy (DraftQuant) alone does not say: lin_stack_quant keeps packed blocks unless nvfp4 is
// asked for explicitly and comes out smaller, so a Q8_0 drafter under auto beside an NVFP4 target stays Q8_0.
const char* held_precision(const std::vector<const Lin*>& lins);

// Reusable device scratch for WeightLoader::pack_quantize_nvfp4 (allocated lazily and freed in finish()/destructor).
struct PackedQuantScratch {
  int* dids = nullptr;
  uint8_t* d_data = nullptr;
  uint16_t* d_scales = nullptr;
  float* f32 = nullptr;
  bf16* b16 = nullptr;
  size_t cap_ids = 0, cap_data = 0, cap_scales = 0, cap_f32 = 0, cap_b16 = 0;
  ~PackedQuantScratch();
  void ensure(size_t run, size_t max_row_bytes, size_t max_row_scales, size_t K, cudaStream_t st);
};

class RowPool;

// Packed GGML blocks with the inputs the weight takes (flyx_weight::activations).
BlockMat block_mat(const uint8_t* data, const uint16_t* scales, int dtype, int rows, int activations);

class WeightLoader {
 public:
  // The stored row that row r of an upload is, for a weight whose file keeps
  // its rows in another order than the kernels (empty: the same order).
  using RowOrder = std::function<size_t(size_t)>;

  WeightLoader(flyx_bmodel* model, const flyx_model_desc& desc);
  ~WeightLoader();
  WeightLoader(const WeightLoader&) = delete;
  WeightLoader& operator=(const WeightLoader&) = delete;

  flyx_bmodel* model() const { return m_; }
  const flyx_model_desc& desc() const { return desc_; }
  // Whether the weights bound go to a sink that only counts: no bytes to read, convert or copy for them.
  bool measuring() const { return m_->slab_sink && m_->slab_sink->measure_only; }
  const LoadTimes& times() const { return times_; }

  // Wait for any in-flight asynchronous packed-weight copies and release the staging buffers and worker pool; the
  // weights read since the last trim_read leave the working set, and finish waits for every trim.
  void finish();
  // Clears per-object dedup maps between distinct paged objects while keeping staging buffers, workers and reads alive.
  void clear_dense_cache();
  // Copy small host data to `dst` honoring m_->slab_sink (no-op in measure_only, memcpy on host slab, cudaMemcpy H2D).
  void copy_to_dst(void* dst, const void* src, size_t bytes);
  // Queue a contiguous tensor's file reads ahead for LoadReads (no-op when reads_ is inactive or tensor is not backed).
  void tensor_ahead(int w, bool to_host);
  // The file pages of the weights asked for (t) since the last call leave this process's working set
  // (MappedPageTrimmer: on a thread of its own, while the load reads on).  bind calls it once a block is bound, when
  // the copies have read them: a weight two blocks share is uploaded once, and one
  // asked for again is noted again.
  void trim_read();

  // Weight w's tensor, noted as asked for and read (asked_, read_, noted_).  Only on the thread that binds: those
  // notes are not synchronized.
  const flyx_tensor_view* t(int w) const;
  // Whether a block's binding read weight w (anything the loader was asked for).  One that none read is a program
  // node's (FLYX_NODE_RES_MIX names its vector by weight index).
  bool asked(int w) const { return w >= 0 && size_t(w) < asked_.size() && asked_[size_t(w)]; }
  static size_t numel(const flyx_tensor_view* v);
  static bool numbers(const flyx_tensor_view* v);

  // Copy a [rows, K] matrix into dst (bf16, device or host_alloc memory), converting if stored in another type.
  void put_bf16(bf16* dst, int w, const RowOrder& order = {}, bool host = false);
  // Copy `bytes` from host (e.g. mmapped file) to device memory via double-buffered pinned staging for large tensors.
  void upload_staged(void* dst, const void* src, size_t bytes);
  bf16* mat(int w);
  // A matrix in host memory (host_alloc), for row gathers only: not shared through mats.
  bf16* mat_host(int w);
  // Several matrices with the same K stacked by rows; orders (optional): a row order per matrix.
  bf16* stack(const std::vector<int>& ws, int* rows_out = nullptr, const std::vector<RowOrder>& orders = {});

  // Whether a matrix stays packed: a GGML block type the kernels take (and option blocks is not bf16).
  bool packable(int w) const;
  // Whether several 2D weights share format and activation rounding so lin_stack keeps them packed/NVFP4 together.
  bool can_stack(const std::vector<int>& ws) const;
  // A packable matrix on the device as gemm_blocks reads it.
  BlockMat pack(int w, const RowOrder& order = {});
  // The same in host memory (host_alloc), for row gathers only: not shared through packs.
  BlockMat pack_host(int w) { return pack_run({w}, {}, true); }
  // A Q8_0 head (head_planes_fit) on the device held as planes (BlockMat::planes, head_planes.cuh), packed once;
  // *finite: whether it is, and every scale it has is a finite number.  A weight another reader packed already stays
  // as that reader has it; pack() of a weight held as planes throws (no other reader takes them).
  BlockMat pack_planes(int w, bool* finite);
  // Neighbouring tensors of one block type and width as one matrix of all their rows; planes_finite non-null: held
  // as planes, and whether every scale is finite there.
  BlockMat pack_run(const std::vector<int>& ws, const std::vector<RowOrder>& orders, bool host = false,
                    bool* planes_finite = nullptr);
  // One tensor's rows at data and scales (device memory, or host_alloc memory when host); planes_finite as pack_run's
  // (left alone where every scale is finite, false where one is not).
  void pack_rows(int w, const RowOrder& order, uint8_t* data, uint16_t* scales, bool host,
                 bool* planes_finite = nullptr);

  // A linear weight as stored: NVFP4 stays NVFP4 (with its scales), GGML blocks stay packed, anything else -> bf16.
  Lin lin(int w) { return lin_stack({w}); }
  // Several linears with the same K stacked by rows (one GEMM computes them all; packed blocks: one GEMM per run
  // of neighbouring tensors of one block type, each run one matrix, on the shared input).
  Lin lin_stack(const std::vector<int>& ws, int* rows_out = nullptr, const std::vector<RowOrder>& orders = {});
  // A 3D stacked MoE expert weight [E, N, K] (NVFP4 with optional per-expert scale2, packed GGML blocks, or bf16),
  // every expert on the device (a drafter's: the target's experts bind through the paged slab).
  ExpertMat expert_mat(int w) { return expert_mat(std::vector<int>{w}); }
  // [E, N_i, K] weights stacked expert by expert (gate and up stored apart, as one gate|up matrix).  first_scales:
  // parts with per-expert scales of their own are stacked under the first's, the caller taking the others' ratios to
  // them elsewhere.
  ExpertMat expert_mat(const std::vector<int>& ws, bool first_scales = false);
  // The same experts (NVFP4, GGML blocks or bf16 rows, every one of the layer, one weight or a stack as expert_mat's)
  // laid straight into the paged expert_group objects `dest` names (deferred_layer_destinations: paged_group_offsets'
  // planes, each group's experts at its plane + (e - first) x stride, logical order), without a whole-layer plane:
  // expert_mat's packing and file reads (queue them ahead with expert_ahead(ws, E, false)), the per-expert scales at
  // their plane.  Refuses E8M0 planes, a load order other than the identity, a destination that does not take
  // the packed layout (check_expert_destination) and weights expert_mat uploaded already; keeps nothing (a later
  // expert_mat of ws reads the file again).  Host groups are written when it returns, device groups' copies done.
  void expert_into(const std::vector<int>& ws, const ExpertDestination& dest, bool first_scales = false,
                   bool sync_device = true);
  // Synchronize all asynchronous device copies queued on the loader's staging stream.
  void sync_staging();
  // A 3D weight's per-expert scales: [E], 1 where it has none.
  std::vector<float> expert_scales(int w) const;
  // Queues the core's reads of the file ranges expert_mat(ws, hot, mapped, ...) copies (where the core reads the file:
  // FileReads), so that the disk reads them while the load works on the blocks before.
  void expert_ahead(int w, int hot, bool mapped) { expert_ahead(std::vector<int>{w}, hot, mapped); }
  void expert_ahead(const std::vector<int>& ws, int hot, bool mapped);
  bool reads_file() const { return reads_.active(); }
  // Drafter linear with zero-spike GPU streaming quantization directly into NVFP4 or Q8_0 when requested.
  Lin lin_quant(int w, DraftQuant q) { return lin_stack_quant({w}, q); }
  Lin lin_stack_quant(const std::vector<int>& ws, DraftQuant q, int* rows_out = nullptr,
                      const std::vector<RowOrder>& orders = {});

  std::vector<float> host_f32(int w) const;
  // A matrix's per-tensor scale (a GGUF's NAME.scale beside NVFP4 or F8_E4M3 blocks: flyx_weight::scale2), which
  // its values are read times; 1 when it has none (and for ModelOpt's NVFP4, whose scale2 the planes carry).
  double scale_of(int w) const;
  // Rows of ws (each in its order), decoded on the host and quantized on the device as they stream through the
  // staging buffers: Q8_0 blocks at q8_payload / q8_scales (q kQ8), or NVFP4 planes at fq / fs / frs (kNvfp4).
  void quantize_rows(const std::vector<int>& ws, const std::vector<RowOrder>& orders, DraftQuant q,
                     uint8_t* q8_payload, uint16_t* q8_scales, uint8_t* fq, uint8_t* fs, float* frs);
  // A round's exact float32 values, sharing the row-major prefill matrix (or its slice) when bf16 holds them.
  RoundWeight round_weight(int w, const bf16* prefill);
  // A small control linear with exact float32 weights and activations in rounds for F32, F16 and F64 files; an F32
  // or BF16 weight whose inputs are FLYX_ACT_F32 keeps those weights in every pass (Lin::f32_inputs).
  Lin lin_f32(int w);
  float* vec(int w);
  float* vecs(const std::vector<int>& ws);
  float* put(const std::vector<float>& values);

  // The vision encoder's weights (bind_vision.cpp), held where BackendOptions::vision says and, the linears, as
  // vision_quant says.
  VisionVec vision_vec(int w) { return vision_put(host_f32(w)); }
  VisionVec vision_put(const std::vector<float>& values);
  // exact: held as vision_quant=exact holds it, whatever the option (flyx_vision_merge_block::exact_weights).
  VisionLin vision_lin(int w, bool exact = false) { return vision_lin_stack({w}, exact); }
  VisionLin vision_lin_stack(const std::vector<int>& ws, bool exact = false);

 private:
  // How expert_mat copies a 3D expert weight, or weights stacked expert by expert, at a split, and so the file ranges
  // the core's reads are asked for: its only plan, which expert_ahead queues ahead from and expert_mat's loops take
  // (FileReads matches a range queued ahead only on its exact start and length).
  struct ExpertCopy {
    size_t all = 0, E = 0, N = 0, K = 0;  // experts in the file, experts copied to the device, rows each, columns
    bool direct = false;                  // mapped experts: every expert's rows copied, the cold ones to host pages
    std::span<const int> order;           // direct: the experts in the order copied (empty: the file's)
    // Copied a staging slot's rows at a time: rows copied in all: one weight's each file_row bytes of the file from
    // `file` on, a stack's in its parts.
    const uint8_t* file = nullptr;
    size_t rows = 0, file_row = 0, chunk = 0;
    // Weights stacked expert by expert (gpt-oss's gate and up, stored apart; none for one weight): an expert's rows of
    // each part in turn, N in all.  A part's own rows are each file_row bytes of its tensor from `file` on (the first
    // part's `file` is the copy's).
    struct Part {
      const uint8_t* file = nullptr;
      size_t rows = 0;  // an expert's
    };
    std::vector<Part> parts;
    bool reads() const { return order.empty(); }  // the chunks in the file's order: the core's reads of them
    const uint8_t* at(size_t r0) const { return file + r0 * file_row; }  // one weight's (a stack's: part_run)
    size_t rows_at(size_t r0) const { return std::min(chunk, rows - r0); }
    // A stack's part p among its rows r0 .. r1 - 1 in the file's order: one run of the part's own rows (its rows of an
    // expert follow those of the expert before), the run's first row and how many.
    std::pair<size_t, size_t> part_run(size_t p, size_t r0, size_t r1) const;
  };
  ExpertCopy expert_copy(const std::vector<int>& ws, int hot, bool mapped) const;
  // A stack's parts checked against its first (one dtype, expert count, width and scale): each one's rows an expert
  // and its view.
  void expert_parts(const std::vector<int>& ws, bool first_scales, std::vector<size_t>& part_rows,
                    std::vector<const flyx_tensor_view*>& part_views);
  // One contiguous range of rows [from, from + rows) inside a chunk, targeting either host memory (packed directly
  // by the worker pool) or device memory (packed into LoadStaging and copied asynchronously on staging_->st).
  struct ExpertChunkRun {
    size_t from = 0;            // first row within the chunk [0, nr)
    size_t rows = 0;            // row count
    bool device = false;
    uint8_t* data = nullptr;    // destination payload plane at this run's first row
    uint8_t* scales = nullptr;  // destination scales plane at this run's first row (null when scales_row == 0)
    uint8_t* e8 = nullptr;      // destination E8M0 plane at this run's first row (null when e8_row == 0)
  };
  using ExpertRunPlan = std::function<void(size_t r0, size_t nr, std::vector<ExpertChunkRun>& runs)>;
  // copy's rows packed a staging slot at a time (NVFP4, GGML blocks or bf16) from the core's reads (or the mapping)
  // into the runs `plan` supplies for each chunk: expert_mat's and expert_into's one packing.
  void pack_expert_chunks(const std::vector<int>& ws, const ExpertCopy& copy, const ExpertLayout& layout,
                          const std::vector<size_t>& part_rows,
                          const std::vector<const flyx_tensor_view*>& part_views, const ExpertRunPlan& plan);
  // reads_.ahead of each chunk (a stack's: of each part's run of it), where c.reads()
  void queue_expert_reads(const ExpertCopy& c);
  Lin pack_quantize_nvfp4(const std::vector<int>& ws, int* rows_out, const std::vector<RowOrder>& orders);
  void parallel_rows(size_t n, const std::function<void(size_t, size_t)>& fn);
  void parallel_memcpy(void* dst, const void* src, size_t bytes);
  void copy_host_from_file(void* dst, const void* src, size_t bytes, bool use_reads);
  // A tensor's bytes in the file a staging slot's worth at a time: all pieces asked for ahead; and that, then each
  // taken in order by fn(offset, bytes, data).
  void pieces_ahead(const void* file, size_t bytes);
  template <class Fn>
  void each_piece(const void* file, size_t bytes, Fn&& fn);
  void upload_f32_fill(float* dst, size_t count, float value, bool to_host);
  void upload_nvfp4_planes(int w, const RowOrder& order, uint8_t* dst_q, uint8_t* dst_s, float* dst_rs, bool to_host);
  // Weights ws' rows into l's planes, which are in host memory; and one weight's, quantized, from l's row `first` on.
  void fill_vision_lin(const std::vector<int>& ws, const VisionLin& l);
  void quantize_vision_rows(int w, const VisionLin& l, size_t first);

  flyx_bmodel* m_ = nullptr;
  flyx_model_desc desc_;
  mutable std::vector<bool> asked_;          // t(w) was called
  mutable std::vector<int> read_;            // t(w) since trim_read, each once
  mutable std::vector<bool> noted_;          // in read_
  MappedPageTrimmer trimmer_;                // trim_read's
  struct DenseCache {
    std::unordered_map<int, bf16*> mats;      // matrices uploaded once (a tied head is the embedding)
    std::unordered_map<int, BlockMat> packs;  // block weights packed once
    std::unordered_map<int, bool> planes;     // of those, heads held as planes: whether every scale is finite
    std::unordered_map<int, float*> vecs;     // 1D/small float vectors uploaded once (shared across loop passes)
    std::unordered_map<int, RoundWeight> round_weights;
    std::map<std::vector<int>, Lin> lins;     // linears uploaded once (shared across loop passes)
  };
  DenseCache dense_;
  std::map<std::vector<int>, std::string> mixed_;  // lin_stack's stacks of several formats, for finish()'s report
  std::map<std::vector<int>, ExpertMat> experts_;  // 3D expert tensors uploaded once (shared across loop passes)
  std::unique_ptr<PackedQuantScratch> packed_scratch_;
  // Made at the first use; destroyed before packed_scratch_ (syncs st before scratch frees).
  std::unique_ptr<LoadStaging> staging_;
  LoadStaging& staging() { return staging_ ? *staging_ : *(staging_ = std::make_unique<LoadStaging>()); }
  std::unique_ptr<RowPool> pool_;            // destroyed before staging_ if unwinding without finish()
  FileReads reads_;                          // the core's reads of the file for the copies (flyx_bmodel::file_reads)
  LoadTimes times_{};
};

// Bind a single block of `d` into `m->blocks[block_index]` (or return it without mutating `m->blocks` when
// `commit == false`, used by measure_only sizing). Honors `m->slab_sink` for direct-to-VRAM, direct-to-Host, or
// measure-only carving.  When `skip_selector_codebooks` is true on a FLYX_BLOCK_DFLASH2 block, sel_pred/sel_succ are
// left unbound so they can live in their own paged drafter_weights slab (bind_dflash2_codebooks).
Block bind_single_block(WeightLoader& L, const flyx_model_desc& d, int block_index, const StateMap& sm,
                        const DraftQuants& dq, DraftQuant hc_dq,
                        const std::shared_ptr<const PagedExpertLayer>& deferred,
                        const EmbedBlock* tied_embed_src, int tied_embed_weight,
                        const PleBlock* existing_ple, bool skip_selector_codebooks = false);

// Pack only sel_pred and sel_succ of FLYX_BLOCK_DFLASH2 `block_index` into `m->slab_sink`, writing the resulting
// pointers into `target` (nullptr in measure_only mode).
void bind_dflash2_codebooks(WeightLoader& L, const flyx_model_desc& d, int block_index, DFlashBlock* target);

// Queue ahead all large 2D weight tensors read by block `block_index` (excluding routed MoE experts, which use
// expert_ahead).  When `skip_selector_codebooks` is true on FLYX_BLOCK_DFLASH2, skips sel_pred/sel_succ.
void queue_block_dense_reads(WeightLoader& L, const flyx_model_desc& d, int block_index, bool to_host,
                             bool skip_selector_codebooks = false);

// Queue ahead only sel_pred and sel_succ of FLYX_BLOCK_DFLASH2 `block_index`.
void queue_dflash2_codebooks_reads(WeightLoader& L, const flyx_model_desc& d, int block_index, bool to_host);

// Collect every relocatable weight pointer inside `blk` that lies within `[slab_base, slab_base + slab_bytes)`
// as `{offset_from_base, setter}` fixups for PagedWeightsState.
void collect_block_slab_fixups(Block& blk, const uint8_t* slab_base, size_t slab_bytes,
                               std::vector<PagedFixup>* out_fixups);

}  // namespace flyx::cuda
