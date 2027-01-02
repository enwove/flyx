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
#include "backends/cuda/loader/load_staging.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/loader/row_format.h"
#include "backends/cuda/loader/weight_layout.h"
#include "backends/cuda/runtime/working_set.h"
#include <deque>
#include <set>

namespace flyx::cuda {

// What a drafter's linears are quantized to as they are uploaded (WeightLoader::lin_stack_quant).
enum class DraftQuant { kNone, kNvfp4, kQ8 };
// A row's bytes in the planes of that format: NVFP4's codes, scales and gain, Q8_0's codes and scales.
inline RowBytes quant_row_planes(DraftQuant q, size_t K) {
  if (q == DraftQuant::kNvfp4) return {K / 2, K / 16, sizeof(float)};
  return {K, K / 32 * sizeof(uint16_t)};
}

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

class RowPool;

// Packed GGML blocks with the inputs the weight takes (flyx_weight::activations).
BlockMat block_mat(const uint8_t* data, const uint16_t* scales, int dtype, int rows, int activations);

class WeightLoader {
 public:
  using RowOrder = cuda::RowOrder;

  WeightLoader(flyx_bmodel* model, const flyx_model_desc& desc);
  ~WeightLoader();
  WeightLoader(const WeightLoader&) = delete;
  WeightLoader& operator=(const WeightLoader&) = delete;

  flyx_bmodel* model() const { return m_; }
  const flyx_model_desc& desc() const { return desc_; }
  // Whether the weights bound go to a sink that only counts: no bytes to read, convert or copy for them.
  bool measuring() const { return m_->slab_sink && m_->slab_sink->measure_only; }
  // Whether they go to host memory: a sink there.
  bool to_host() const { return m_->slab_sink && !m_->slab_sink->device; }
  const LoadTimes& times() const { return times_; }

  // Waits for the copies queued and frees what they went through and the worker threads; the weights read since the
  // last trim_read leave the working set, and finish waits for every trim.
  void finish();
  // Forgets what was uploaded, between paged objects: each holds its own copy of a weight.
  void clear_dense_cache() { dense_ = {}, experts_.clear(); }
  // Asks the core for the file's bytes of a matrix in the order its upload takes them.
  void tensor_ahead(int w);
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

  // `bytes` bytes at `src` (the file's mapping, or memory that may go once this returns) at `dst`, where the weights
  // bound go or where `host` says.  A copy to the device is queued: sync_staging waits for it.
  void upload(void* dst, const void* src, size_t bytes) { upload(dst, src, bytes, to_host()); }
  void upload(void* dst, const void* src, size_t bytes, bool host);
  // A matrix's values as bf16 at dst.
  void put_bf16(bf16* dst, int w, const RowOrder& order = {});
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
  // expert_mat's packing and file reads, the per-expert scales at their plane.  Refuses E8M0 planes, a destination
  // that does not take the packed layout (check_expert_destination) and weights expert_mat uploaded already; keeps
  // nothing (a later expert_mat of ws reads the file again).  Host groups are written when it returns; sync_staging
  // waits for the copies to the device's.
  void expert_into(const std::vector<int>& ws, const ExpertDestination& dest, bool first_scales = false);
  // Waits for the copies to the device queued so far.
  void sync_staging();
  // A 3D weight's per-expert scales: [E], 1 where it has none.
  std::vector<float> expert_scales(int w) const;
  // Asks the core for the file's bytes of the experts in the order expert_mat and expert_into take them.
  void expert_ahead(const std::vector<int>& ws);
  bool reads_file() const { return reads_.active(); }
  // A drafter's linears, quantized to q as they are uploaded (quantizes says which are: the others as lin_stack's).
  Lin lin_quant(int w, DraftQuant q) { return lin_stack_quant({w}, q); }
  Lin lin_stack_quant(const std::vector<int>& ws, DraftQuant q, int* rows_out = nullptr,
                      const std::vector<RowOrder>& orders = {});

  std::vector<float> host_f32(int w) const;
  // A matrix's per-tensor scale (a GGUF's NAME.scale beside NVFP4 or F8_E4M3 blocks: flyx_weight::scale2), which
  // its values are read times; 1 when it has none (and for ModelOpt's NVFP4, whose scale2 the planes carry).
  double scale_of(int w) const;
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
  // Which rows of a chunk go where: to the device, or packed where they stay in host memory.
  struct RowRun {
    size_t from = 0, rows = 0;  // in the chunk
    bool device = false;
    RowPlanes to;  // the first one's
  };
  // The runs of the source's rows first .. first + rows - 1.
  using RunPlan = std::function<void(size_t first, size_t rows, std::vector<RowRun>& runs)>;
  // A source and the format of its rows, for the planes of a matrix from `plane` on.
  struct PlaneRows {
    size_t plane = 0;
    RowSource source;
    RowFormat format;
  };

  // row_upload.cpp.  Every upload is lay_rows': the source's rows read and packed a staging slot at a time.
  void lay_rows(const RowSource& source, const RowFormat& format, const RunPlan& plan);
  void lay_rows(const RowSource& source, const RowFormat& format, const RowPlanes& to, bool host);
  RowChunk read_rows(const RowSource& source, const RowFormat& format, size_t first, size_t rows);
  void pack_rows(const RowChunk& chunk, const RowFormat& format, std::span<const RowRun> runs);
  void parallel_rows(size_t n, const std::function<void(size_t, size_t)>& fn);
  // Weight w's tensor, not noted as asked for.
  const flyx_tensor_view& view(int w) const;
  // The form the kernels take matrix w in, in a stack K values wide.
  StackForm form_of(int w, int64_t K) const;
  std::vector<PlaneRows> rows_of(int w, StackForm form, const RowOrder& order) const;
  // Matrix w's rows at `to` in that form: bf16 values, NVFP4's codes, scales and gains, or blocks' payload and scales.
  void lay_weight(int w, StackForm form, const RowOrder& order, const RowPlanes& to, bool host);
  // The matrices' rows quantized on the device, one after the other at `to`, where the weights bound go.
  void quantize_rows(const std::vector<int>& ws, const std::vector<RowOrder>& orders, DraftQuant q,
                     const RowPlanes& to);

  // weights.cpp.
  Lin make_stack(const std::vector<int>& ws, const std::vector<RowOrder>& orders, size_t rows);
  Lin stack_blocks(const std::vector<int>& ws, const std::vector<RowOrder>& orders);
  Lin stack_nvfp4(const std::vector<int>& ws, const std::vector<RowOrder>& orders, size_t rows);
  // Memory for rows quantized to q, and its planes.
  Lin quant_lin(DraftQuant q, size_t rows, size_t K, RowPlanes* planes);
  Lin quantized(const std::vector<int>& ws, const std::vector<RowOrder>& orders, DraftQuant q);
  // Whether a drafter's stack is quantized to q: not where it is held as small as it is, or as NVFP4, already, nor at a
  // width q has no whole blocks of.  Refuses members of several widths or of no numbers.
  bool quantizes(const std::vector<int>& ws, const std::vector<RowOrder>& orders, DraftQuant q) const;

  // expert_weights.cpp.
  struct ExpertStack {
    ExpertLayout layout;  // of all its rows
    RowSource source;
    RowFormat format;
    size_t rows;  // an expert's
  };
  ExpertStack expert_stack(const std::vector<int>& ws) const;
  void check_expert_stack(const std::vector<int>& ws, bool first_scales) const;

  // bind_vision.cpp: weights ws' rows into l's planes, which are in host memory; and one weight's, quantized, from l's
  // row `first` on.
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
  std::unique_ptr<LoadStaging> staging_;  // made at the first use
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
void queue_block_dense_reads(WeightLoader& L, const flyx_model_desc& d, int block_index,
                             bool skip_selector_codebooks = false);

// Queue ahead only sel_pred and sel_succ of FLYX_BLOCK_DFLASH2 `block_index`.
void queue_dflash2_codebooks_reads(WeightLoader& L, const flyx_model_desc& d, int block_index);

// Collect every relocatable weight pointer inside `blk` that lies within `[slab_base, slab_base + slab_bytes)`
// as `{offset_from_base, setter}` fixups for PagedWeightsState.
void collect_block_slab_fixups(Block& blk, const uint8_t* slab_base, size_t slab_bytes,
                               std::vector<PagedFixup>* out_fixups);

}  // namespace flyx::cuda
