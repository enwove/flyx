// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A model opened: the options settled by its description and the GPU, its blocks bound and the buffers its rounds share
// allocated.
#include "backends/common/residual_rule.h"
#include "backends/cuda/backend.h"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/loader/block_binders.h"
#include "backends/cuda/loader/draft_experts.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/module_loading.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "core/interfaces/memory_policy.h"
#include "core/interfaces/options.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

namespace flyx::cuda {

// Whether the model's NVFP4 weights take NVFP4 inputs in passes of more than 16 rows (FLYX_ACT_NVFP4_BF16: the W4A4
// kernels), on a device that has those kernels.  The prefill GEMMs pick them by K (gemm_prefill.cu w4a4: K a multiple
// of 128, their tile), so where any 2D NVFP4 weight takes them every one of such a K does, and the others (another K,
// which those kernels do not take) take bf16 ones; 3D expert stacks take what their kernels give them (FLYX_ACT_FORMAT,
// option moe_nvfp4).  A contract this backend cannot compute fails here rather than turning into another one.
bool nvfp4_inputs(const flyx_model_desc& desc, bool* on, std::string* err) {
  constexpr int64_t kTile = 128;
  int with = 0;
  const flyx_tensor_view* bf16_in_tile = nullptr;  // a 2D NVFP4 weight of such a K without NVFP4 inputs
  for (int i = 0; i < desc.n_weights; ++i) {
    const flyx_weight& w = desc.weights[i];
    if (!w.t || (w.t->dtype != FLYX_DT_NVFP4 && w.t->dtype != FLYX_DT_GGML_NVFP4)) continue;
    if (w.activations != FLYX_ACT_NVFP4_BF16) {
      if (w.t->ndim == 2 && w.t->shape[1] % kTile == 0 && !bf16_in_tile) bf16_in_tile = w.t;
      continue;
    }
    ++with;
    if (w.t->ndim != 2 || w.t->shape[1] % kTile)
      return *err = std::string(w.t->name) + ": NVFP4 inputs need K a multiple of 128 (asked for with --activations "
                    "nvfp4; left unset, such matrices take bf16 inputs)", false;
  }
  if (with && bf16_in_tile)
    return *err = std::string(bf16_in_tile->name) + ": bf16 inputs beside NVFP4 weights of NVFP4 inputs, at a K the "
                  "W4A4 kernels take (they pick by K: one K, one way)", false;
  if (with && !gemm_w4a4_supported())
    return *err = "the model's NVFP4 weights take NVFP4 inputs, which this device or build cannot compute (they need "
                  "the FP4 tensor cores of sm_120a: RTX 50 series, RTX PRO Blackwell; leave --activations unset for bf16 "
                  "inputs here, or use --activations bf16)", false;
  *on = with > 0;
  return true;
}

bool mxfp4_pass_moe(const flyx_model_desc& desc, const flyx_moe_block& f, bool packed_blocks) {
  auto mxfp4 = [&](int32_t w) {
    return w >= 0 && w < desc.n_weights && desc.weights[w].t && desc.weights[w].t->dtype == FLYX_DT_GGML_MXFP4 &&
           desc.weights[w].t->ndim == 3;
  };
  return packed_blocks && f.act == FLYX_MOE_SWIGLU_OAI && !f.separate_gate_up &&
         (f.gate_up >= 0 ? mxfp4(f.gate_up) : mxfp4(f.gate) && mxfp4(f.up)) && mxfp4(f.down);
}

bool mxfp4_inputs(const flyx_model_desc& desc, bool packed_blocks, std::string* err) {
  // The experts of the MoE blocks the MXFP4 expert pass kernels take (mxfp4_pass_moe, the packing apart: said below)
  std::vector<char> pass_experts(size_t(std::max(0, desc.n_weights)), 0);
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& b = desc.blocks[i];
    if (b.kind != FLYX_BLOCK_MOE || !mxfp4_pass_moe(desc, b.moe, true)) continue;
    for (const int32_t w : {b.moe.gate_up, b.moe.gate, b.moe.up, b.moe.down})
      if (w >= 0 && w < desc.n_weights) pass_experts[size_t(w)] = 1;
  }
  for (int i = 0; i < desc.n_weights; ++i) {
    const flyx_weight& w = desc.weights[i];
    const bool mxfp8 = w.activations == FLYX_ACT_MXFP8 || w.activations == FLYX_ACT_MXFP8_Q8;
    if (!w.t || (w.activations != FLYX_ACT_BF16 && !mxfp8)) continue;
    const char* what = w.activations == FLYX_ACT_BF16 ? "bf16" : "MXFP8";
    if (w.t->dtype != FLYX_DT_GGML_MXFP4 || w.t->ndim != 3)
      return *err = std::string(w.t->name) + ": " + what + " inputs on CUDA are MXFP4 experts' alone", false;
    if (!pass_experts[size_t(i)])
      return *err = std::string(w.t->name) + ": " + what + " inputs on CUDA are gpt-oss's MXFP4 experts' alone (the "
                    "clamped SwiGLU, gate and up stacked), which the MXFP4 expert pass kernels take; this model's "
                    "MXFP4 experts take the GGML blocks' expert kernels, whose inputs are 8-bit (--activations q8)",
             false;
    if (!packed_blocks)
      return *err = std::string(w.t->name) + ": " + what + " inputs on MXFP4 experts kept packed alone (the option "
                    "blocks=bf16 decodes them, whose kernels take float32 inputs)", false;
    if (mxfp8 && !moe_mxfp4_mxfp8_supported())
      return *err = "MXFP8 inputs need block-scaled tensor cores this device or build does not have (sm_120)", false;
  }
  return true;
}

bool resolve_tuning(BackendOptions* r, std::string* why) {
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, kBackendDevice) != cudaSuccess) {
    cudaGetLastError();
    return *why = "cannot query device 0", false;
  }
  const int dev_cc = prop.major * 10 + prop.minor, code_cc = compiled_arch();
  r->kernels.tuning_arch = 0;
  if (r->tuning_defaults) {
    r->kernels.tuning = -1;
  } else if (!r->tuning_table.empty()) {
    r->kernels.tuning = gemm_tuning_named(r->tuning_table.c_str());
    if (r->kernels.tuning < 0)
      return *why = "options: no tuning table named \"" + r->tuning_table + "\" (" + gemm_tuning_names() + ")", false;
    if (!gemm_tuning_compiled_for(r->kernels.tuning, code_cc))
      return *why = "options: tuning table \"" + r->tuning_table + "\" is not compiled for loaded sm_" +
                    std::to_string(code_cc) + " code in this release build",
             false;
  } else {
    r->kernels.tuning = gemm_tuning_auto(prop.name, dev_cc, code_cc, &r->kernels.tuning_arch);
  }
  return true;
}

void take_table_counts(BackendOptions* r) {
  const int own = own_table(r->kernels);
  int round_far = 0, far_pairs = 0;
  gemm_tuning_attn_far(own, &round_far, &far_pairs);
  if (!r->attn_round_far_given) r->kernels.attn_round_far = round_far;
  if (!r->attn_far_pairs_given) r->kernels.attn_far_pairs = far_pairs;
  if (const int n = gemm_tuning_guess_experts(own); n > 0 && !r->guess_k_given) r->kernels.guess_k = n;
  if (const int n = gemm_tuning_prefetch_experts(own); n > 0 && !r->prefetch_k_given) r->kernels.prefetch_k = n;
  if (!r->round_wide_given) r->kernels.round_wide = gemm_tuning_round_wide(own);
  r->kernels.rel_wide_least = gemm_tuning_rel_round_wide_least(own);
  r->kernels.round_sandwich_q8 = gemm_tuning_round_sandwich_q8(own);
  r->kernels.hc_down_slices = gemm_tuning_hc_down_slices(own);
  r->kernels.hc_up_rows4 = gemm_tuning_hc_up_rows4(own);
  r->kernels.moe_gu_units2 = gemm_tuning_moe_gu_units2(own);
  r->kernels.selector_pairs = gemm_tuning_selector_pairs(own);
  if (!r->select_loads16_given) r->kernels.select_loads16 = gemm_tuning_select_loads16(own);
  gemm_tuning_loop_gate(own, &r->kernels.loop_gate_two, &r->kernels.loop_gate_four);
  if (!r->ahead_blocks_given) r->kernels.ahead_blocks = gemm_tuning_ahead_blocks(own);
  if (!r->side_ahead_given) r->side_ahead = gemm_tuning_side_ahead(own);
  if (!r->scatter_ahead_given) r->scatter_ahead = gemm_tuning_scatter_ahead(own);
  if (!r->gdn_ahead_blocks_given) r->kernels.gdn_ahead_blocks = gemm_tuning_gdn_ahead_blocks(own);
  if (!r->mixer_ahead_blocks_given) r->kernels.mixer_ahead_blocks = gemm_tuning_mixer_ahead_blocks(own);
  if (!r->head_screen_given) r->head_screen = gemm_tuning_head_screen(own);
  if (!r->context_beside_given) r->kernels.context_beside = gemm_tuning_context_beside(own);
}

// Whether a model's head scores a wide round's rows at once: the round GEMM of every head block of the model, a
// drafter's own head among them, is its packed blocks' with inputs in 8 bits (head_gemm), whose launches take a
// wide round's rows (gemm_blocks_staged).
static bool head_scores_wide(const flyx_bmodel* m) {
  for (const Block& b : m->blocks)
    if (const auto* h = std::get_if<HeadBlock>(&b))
      if (!h->wb.data || !h->wb.q8) return false;
  return true;
}

// The rows of a wide round a model's head scores at once: the round's widest where its head scores a wide round's
// rows at once; else 16, the head 16 rows at a time.
static int head_wide_rows(const flyx_bmodel* m) {
  return m->wide_rows > FLYX_MAX_ROWS && head_scores_wide(m) ? m->wide_rows : FLYX_MAX_ROWS;
}

// The rows a model's passes and rounds size their buffers by, from its bound blocks (their weights placed or not:
// bind_skeleton.cpp bind_unplaced): what the kernels need of a row (row_needs, 8-bit inputs as the file declares
// them), the passes' alignment, the rounds' widest rows, and those of them the head scores at once.
void settle_rows(flyx_bmodel* m, const flyx_model_desc& d) {
  m->need = row_needs(m);
  for (int i = 0; i < d.n_weights; ++i)
    m->need.q8 = m->need.q8 || d.weights[i].activations == FLYX_ACT_Q8 ||
                 d.weights[i].activations == FLYX_ACT_MXFP8_Q8;
  // Prefill passes must start at multiples of the chunk to reproduce a longer pass (numerics.md: K).  A gated delta
  // product's pass runs the chunks (gdp_chunk, under fusion=0 gdn_chunk) on u rows a token from position u pos0: a
  // chunk boundary exactly where pos0 is one (u 3, coprime to the chunk).
  bool chunked = !m->states.gdn.empty();
  for (const GdnDims& gd : m->states.gdn) chunked = chunked && gdn_chunk_takes(gd.one_update());
  m->prefill_align = chunked ? gdn_chunk_align() : 1;
  // Wide lookup rounds (up to FLYX_MAX_WIDE_ROWS rows, every row the 1..16-row bits): wide=1, or wide=auto where
  // every projection of the stack is NVFP4 (17..64-row GEMMs that read the weights once) and 24 GB of the GPU stay
  // free for the sequences' wider round buffers.
  if (m->opt.wide != 1) {
    size_t free_b = 0, total_b = 0;
    const bool roomy = gpu_memory(&free_b, &total_b) && free_b >= size_t(24) * 1000000000;
    if (m->opt.wide == 2 || (m->need.fp4 && roomy)) m->wide_rows = FLYX_MAX_WIDE_ROWS;  // RowNeeds::fp4
  }
  m->head_once_rows = head_wide_rows(m);
  m->kept_tap_rows = m->opt.kernels.kept_taps && m->drafters.dflash_block() >= 0 ? 4 * m->wide_rows : 0;
}

namespace {

// Whether a description has a relative attention with an adapter on one of its linears (flyx_rel_attn_block::lora).
bool rel_adapters(const flyx_model_desc& d) {
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_REL_ATTN)
      for (const flyx_lora& l : d.blocks[i].rel_attn.lora)
        if (l.rank > 0) return true;
  return false;
}

// The GPU memory free beside a description's weights as its file holds them.
struct RoomBeside {
  bool known = false;  // the GPU said what is free
  uint64_t free = 0, weights = 0;
  // Whether `bytes` more stay free once the weights are on the GPU.
  bool holds(uint64_t bytes) const { return known && free > weights && free - weights >= bytes; }
};

RoomBeside room_beside(const flyx_model_desc& d) {
  RoomBeside room;
  size_t free = 0, total = 0;
  room.known = gpu_memory(&free, &total);
  (void)cudaGetLastError();
  room.free = room.known ? free : 0;
  for (int i = 0; i < d.n_weights; ++i)
    if (d.weights[i].t) room.weights += d.weights[i].t->nbytes;
  return room;
}

// What the options left to auto want free beside the weights: draft-only experts as stored (else the smaller type, as
// the plan sheds target experts for the drafter); an n-gram table on the GPU; a token table there, whose rows a prompt
// pass reads faster on the GPU (the 27B's 4096 rows: 2.6 ms over PCIe on the RTX PRO 6000), where the memory is not
// missed.
constexpr uint64_t kDraftExpertsRoom = uint64_t(2) << 30, kNgramTableRoom = uint64_t(4) << 30;
constexpr uint64_t kTokenTableRoom = 32'000'000'000;

// An open until its model is built: what was asked, and the options as the description and the GPU settle them.
struct Opening {
  const flyx_model_desc* desc;  // the caller's, or `experts`' own
  const flyx_open_options& ask;
  BackendOptions opt;
  std::shared_ptr<DraftExperts> experts;  // draft-only experts held in fewer bits than the file's; null: none
  std::string nvfp4_decode;               // the rounds' inputs of NVFP4 weights, for the report
  int ple_placement = FLYX_PLE_AUTO;
  int far_table = 0;  // the tuning table's attn_round_far
  int capability = 0, grid_rows = 0;      // the device's: major * 10 + minor, and the widest launch grid
};

int read_options(Opening& o) {
  o.opt.vision = o.ask.vision_device;
  o.opt.vision_quant = o.ask.vision_quant;
  o.opt.draft_weights = o.ask.draft_weights == FLYX_DRAFT_WEIGHTS_NVFP4   ? interfaces::DraftWeightsMode::kNvfp4
                        : o.ask.draft_weights == FLYX_DRAFT_WEIGHTS_Q8    ? interfaces::DraftWeightsMode::kQ8
                        : o.ask.draft_weights == FLYX_DRAFT_WEIGHTS_EXACT ? interfaces::DraftWeightsMode::kExact
                                                                          : interfaces::DraftWeightsMode::kAuto;
  o.opt.kernels.flash_fp8 = o.ask.prompt_attention == FLYX_PROMPT_ATTENTION_E4M3;       // flash_fp8= wins
  o.opt.kernels.moe_pass_mxfp8 = o.ask.prompt_experts == FLYX_PROMPT_EXPERTS_MXFP8;  // moe_pass_mxfp8= wins
  std::string why;
  if (!resolve_options(o.ask.options, &o.opt, &why)) return fail("options: " + why);
  // The core's CPU ledger: what the CPU pools take, and the machine's CPU.
  o.opt.cpu_cap = o.ask.cpu_cap;
  o.opt.cpu_brand = o.ask.cpu_brand ? o.ask.cpu_brand : "";
  o.opt.cpu_quota_milli = o.ask.cpu_quota_milli;
  o.opt.round_rows = std::max(1, int(o.ask.round_rows));
  // expert_path=exact, which names no processor, only the GPU's bits, is the mapped path on latent experts.  An
  // option that hands experts to the CPU is refused on a model whose experts it cannot compute.
  const std::string_view text = o.ask.options ? o.ask.options : "";
  if (interfaces::backend_opt_get(text, "expert_path") == "exact" && latent_experts(*o.desc))
    o.opt.expert_path = int(ExpertPath::mapped);
  if (o.opt.expert_path == int(ExpertPath::hybrid))
    if (why = cpu_path_refusal(*o.desc, o.opt.packed_blocks); !why.empty())
      return fail(why + ". Use expert_path=mapped instead of expert_path=hybrid.");
  audit::start(o.opt.alloc_audit.c_str());
  return 0;
}

// Draft-only experts held in fewer bits: everything after (the estimate, the plan, bind) reads their new views.
int hold_draft_experts(Opening& o) try {
  auto held = std::make_shared<DraftExperts>();
  const bool sheds_experts = [&] {
    if (o.opt.draft_experts >= 0) return false;
    const RoomBeside room = room_beside(*o.desc);
    return room.known && !room.holds(kDraftExpertsRoom);
  }();
  const double t0 = load_clock();
  if (!draft_experts(*o.desc, o.opt, sheds_experts, true, held.get())) return 0;
  if (o.ask.verbose)
    std::fprintf(stderr, "flyx-cuda: draft-only experts: %d tensors, %.0f MiB as stored -> %.0f MiB as %s (%.2f s)\n",
                 held->tensors, double(held->file_bytes) / (1 << 20), double(held->held_bytes) / (1 << 20),
                 held->dtype == FLYX_DT_GGML_Q4_K ? "Q4_K" : "IQ4_XS", load_clock() - t0);
  o.desc = &held->desc;
  o.experts = std::move(held);
  return 0;
} catch (const std::exception& e) {
  return fail_exception(e, "open_model: draft-only experts: ");
}

// The inputs of the weights whose tensor cores this GPU may not have.
int settle_inputs(Opening& o) {
  resolve_nvfp4_decode(*o.desc, &o.opt, &o.nvfp4_decode);
  std::string why;
  if (!nvfp4_inputs(*o.desc, &o.opt.kernels.prefill_fp4, &why)) return fail(why);
  if (!mxfp4_inputs(*o.desc, o.opt.packed_blocks, &why)) return fail(why);
  return 0;
}

// Where the token table, the n-gram table and the vision encoder go under auto.
void settle_places(Opening& o) {
  const flyx_model_desc& d = *o.desc;
  const RoomBeside room = room_beside(d);
  // Host memory frees the token table's GPU memory for a few kilobytes of reads a token.
  if (o.opt.embed == 0) o.opt.embed = room.holds(kTokenTableRoom) ? 2 : 1;
  const flyx_block* const end = d.blocks + d.n_blocks;
  const flyx_block* ple = std::find_if(d.blocks, end, [](const flyx_block& b) { return b.kind == FLYX_BLOCK_PLE; });
  if (ple != end) o.ple_placement = o.ask.ple_placement;
  if (ple != end && o.ple_placement == FLYX_PLE_AUTO) {
    // Off the device: whole on the host where it fits the room the core gives the load (0: unknown, none), else read
    // from its file through a row cache of ple_hot_bytes (FLYX_PLE_DISK), as the estimate places it.
    const flyx_tensor_view* t = d.weights[ple->ple.table].t;
    o.ple_placement = room.holds(kNgramTableRoom)
                          ? int(FLYX_PLE_GPU)
                          : interfaces::host_ple_placement(t ? t->nbytes : 0, t && t->read_at, o.ask.ple_host_room,
                                                           o.ask.ple_hot_bytes);
  }
  if (o.opt.vision == FLYX_VISION_DEV_AUTO) o.opt.vision = resolve_vision_device(d, o.opt, room.free, nullptr);
}

// The kernels' options by what the GPU and the loaded code have, and by its tuning table.
int settle_kernels(Opening& o) {
  cudaDeviceProp prop{};
  cudaGetDeviceProperties(&prop, kBackendDevice);
  o.capability = prop.major * 10 + prop.minor;
  o.grid_rows = std::min(prop.maxGridSize[1], prop.maxGridSize[2]);
  KernelOptions& k = o.opt.kernels;
  // FP8 tensor cores whose e4m3 sums are float32's: sm_90 and later.  Ada's (sm_89: L4, L40S) sum in fewer bits:
  // attention with q in e4m3 came out about 50 times past the op test's tolerance (relative error up to 1.5e-3
  // against 2e-5), where H100 and B200 held it.  Without them rows_attention_q=fp8 sums the same e4m3 query
  // vector on the binary16 tensor cores (attention_rows.cu). And the loaded code must have them.
  const int code = compiled_arch();
  k.fp8_mma = o.capability >= 90 && code >= 89;
  // FP8 tensor cores summing in binary16 (prompt attention, flash_fp8): sm_89 and later.
  k.flash_fp8 = k.flash_fp8 && o.capability >= 89 && code >= 89;
  k.moe_pass_mxfp8 = k.moe_pass_mxfp8 && moe_mxfp4_mxfp8_supported();
  // The GPU's own table, else its architecture's, unless the options name one or none.
  if (std::string why; !resolve_tuning(&o.opt, &why)) return fail(why);
  if (!o.opt.pdl_given) k.pdl = gemm_tuning_pdl(k.tuning);
  take_table_counts(&o.opt);
  // The far key tiles of a round's row (attn_round_far) change the bits of the rows that take them, and a table
  // names its count with the accuracy held on the model as its file has it.  A stack with an adapter on a relative
  // attention's linears, which the tiles' queries and keys come from, takes the table's count by the option alone:
  // without it every key of its rounds' rows stays in the float32 kernel.
  o.far_table = k.attn_round_far;
  if (!o.opt.attn_round_far_given && o.far_table > 0 && rel_adapters(*o.desc)) k.attn_round_far = 0;
  return 0;
}

// The model with its options and nothing bound.
std::unique_ptr<flyx_bmodel> make_model(Opening& o) {
  auto m = std::make_unique<flyx_bmodel>(std::move(o.opt));
  m->prefill_launch_rows = o.grid_rows;
  m->draft_experts = o.experts;
  m->auto_from = o.ask.lock_auto_from ? std::max(0, int(o.ask.auto_from)) : -1;
  m->ple_placement = o.ple_placement;
  m->ple_unpinned_file = m->opt.ple_unpinned >= 0 ? m->opt.ple_unpinned == 1 : o.ask.ple_placement == FLYX_PLE_AUTO;
  m->ple_hot_bytes = o.ask.ple_hot_bytes;
  m->verbose = o.ask.verbose;
  static_assert(int32_t(flyx::kv_storage::KvFormat::binary16) == 0 &&
                int32_t(flyx::kv_storage::KvFormat::fp8) == 1 && int32_t(flyx::kv_storage::KvFormat::nvfp4) == 2);
  m->kv_format = static_cast<flyx::kv_storage::KvFormat>(o.ask.kv_format);
  m->max_ctx = o.ask.max_ctx;
  m->graph_prices = graph_prices(o.capability);
  return m;
}

void report_options(const Opening& o, const flyx_bmodel& m) {
  if (const char* late = module_loading_warning()) {
    static std::once_flag told;  // once a process: every load of it runs on the same count
    std::call_once(told, [late] { std::fprintf(stderr, "flyx-cuda: %s\n", late); });
  }
  if (!m.verbose) return;
  const std::string table = gemm_tuning_label(m.opt.kernels.tuning, m.opt.kernels.tuning_arch, o.capability);
  std::fprintf(stderr, "flyx-cuda: options %s; tuning table %s\n", describe(m.opt).c_str(), table.c_str());
  if (!o.nvfp4_decode.empty()) std::fprintf(stderr, "flyx-cuda: NVFP4 decode %s\n", o.nvfp4_decode.c_str());
  // (tests/e2e/inkling2_test.cpp reads this line)
  if (o.far_table != m.opt.kernels.attn_round_far)
    std::fprintf(stderr,
                 "flyx-cuda: attn_round_far=0: a relative attention with adapters takes the table's far key tiles "
                 "(attn_round_far=%d) by the option alone\n",
                 o.far_table);
  std::fprintf(stderr, "flyx-cuda: kernel modules loaded with %s\n", configure_module_loading());
}

// The seconds an open's steps took, for its report.
struct OpenTimes {
  double context = 0, skeleton = 0, buffers = 0, sync = 0;
  double total() const { return context + skeleton + buffers + sync; }
};

// The GPU's context, the model's blocks and the buffers its rounds share.
int bind_model(flyx_bmodel* m, const flyx_model_desc& d, const flyx_file_reads* reads, OpenTimes* times) {
  double last = load_clock();
  const auto lap = [&last](double* step) {
    const double now = load_clock();
    *step = now - std::exchange(last, now);
  };
  CK(cudaSetDevice(kBackendDevice));
  if (m->opt.strata_copy_timing && !m->opt.strata_copy_chunks) {
    const auto timing = copy_ring_timing(kCopyChunksAuto);
    if (m->verbose && timing.bytes_per_ms > 0)
      std::fprintf(stderr, "flyx-cuda: copy timing %.1f GB/s, %.2f us per added node, %.0f%% overlap\n",
                   timing.bytes_per_ms / 1e6, 1000 * timing.extra_node_ms, 100 * timing.overlap);
  }
  CK(cudaFree(nullptr));  // the context, here rather than in the first upload
  lap(&times->context);
  {
    struct Reads {  // the core's, for bind's copies only
      flyx_bmodel* m;
      ~Reads() { m->file_reads = nullptr; }
    } during{m};
    m->file_reads = reads;
    bind_skeleton(m, d);
  }
  m->res16 = flyx::backends::residual_in_bf16(d);
  if (m->verbose)
    std::fprintf(stderr, "flyx-cuda: prefill passes of more than 16 rows keep the residual in %s\n",
                 m->res16 ? "bf16" : "float32");
  std::string why;
  for (const Block& b : m->blocks)
    if (!supported(m, b, &why)) return fail(why);
  lap(&times->skeleton);
  settle_rows(m, d);
  // The probes of the sm_120a prompt GEMMs load their kernels' code (CUDA loads a kernel's at its first use): here,
  // not in the first prompt.
  if (m->need.q8 && m->opt.kernels.q8_tma) {
    gemm_q8_0_tma_supported();
    if (m->opt.kernels.i8_row) gemm_i8_row_tma_supported();
  }
  init_qsa_stage_shape(m);
  alloc_batch(m);
  CK(create_event_flags(&m->prefill_ev, cudaEventDisableTiming));
  lap(&times->buffers);
  CK(cudaDeviceSynchronize());
  lap(&times->sync);
  return 0;
}

// The GPU's memory did not hold a model's weights: the model freed, and the refusal, which says what else holds the
// memory and what would help.
int fail_weights_room(std::unique_ptr<flyx_bmodel> m, const flyx_model_desc& d, const OutOfDeviceMemory& e) {
  // Not the free memory at the start: on Windows that leaves out what other programs hold until the GPU runs short.
  // Past the free memory, what this process holds (the weights so far and its CUDA runtime) where the system says,
  // else the weights so far: the rest is other programs'.  Sample before releasing partial allocations.
  size_t free = 0, total = 0;
  const bool mem_ok = gpu_memory(&free, &total) && total > 0;
  const size_t process = gpu_process_memory();
  const size_t held = m->bytes;
  // From the description: a drafter's layers may come before its block, and run out of memory before it is bound.
  // Read before the model goes: with draft-only experts `d` is the description they hold.
  const bool drafter = std::any_of(d.blocks, d.blocks + d.n_blocks, [](const flyx_block& b) {
    return b.kind == FLYX_BLOCK_MTP || b.kind == FLYX_BLOCK_KV_SHARED_MTP || is_block_drafter_kind(b.kind);
  });
  m.reset();
  if (const int code = fail_exception(e, "uploading weights: "); code == FLYX_ERR_DEVICE) return code;
  const bool runtime_known = process > 0 && process >= held;
  const size_t own = runtime_known ? process : held;
  const size_t others = mem_ok && total > free && total - free > own ? total - free - own : 0;
  const bool has_others =
      others >= (runtime_known ? interfaces::kClosableOthersKnownBytes : interfaces::kClosableOthersUnknownBytes);
  char head[160] = "Not enough VRAM while loading weights.";
  if (has_others)
    std::snprintf(head, sizeof(head), "Not enough VRAM while loading weights: %.2f / %.2f GB used by other apps.",
                  others / 1e9, total / 1e9);
  else if (mem_ok)
    std::snprintf(head, sizeof(head), "Not enough VRAM while loading weights (%.2f GB GPU).", total / 1e9);
  const std::string advice =
      has_others
          ? std::string("Close other apps") + (drafter ? ", disable speculative decoding" : "") +
                ", or use a smaller quantization."
          : (drafter ? "Disable speculative decoding or use a smaller quantization." : "Use a smaller quantization.");
  return fail_oom(std::string(head) + " " + advice);
}

void report_open(const flyx_bmodel& m, const OpenTimes& times) {
  if (!m.verbose) return;
  std::fprintf(stderr, "flyx-cuda: weights %.2f GB on the GPU", m.bytes / 1e9);
  if (m.vision_dev_bytes) std::fprintf(stderr, " (vision %.2f GB)", m.vision_dev_bytes / 1e9);
  if (m.host_bytes) {
    std::fprintf(stderr, ", %.2f GB in host memory", m.host_bytes / 1e9);
    if (m.vision_host_bytes && m.host_bytes > m.vision_host_bytes)
      std::fprintf(stderr, " (embedding + vision %.2f GB)", m.vision_host_bytes / 1e9);
    else
      std::fprintf(stderr, m.vision_host_bytes ? " (vision)" : " (the embedding)");
  }
  if (m.vision_disk_bytes) std::fprintf(stderr, ", %.2f GB on disk (vision)", m.vision_disk_bytes / 1e9);
  std::fprintf(stderr, "\n");
  std::fprintf(stderr,
               "flyx-cuda: load %.2f s: the GPU's context %.2f s; skeleton %.2f s; round buffers %.2f s; sync %.2f s\n",
               times.total(), times.context, times.skeleton, times.buffers, times.sync);
}

}  // namespace

int open_model(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  if (!out) return fail("missing model output");
  *out = nullptr;
  if (device_lost()) return fail_device_lost();
  static constexpr flyx_open_options kNoneAsked{};
  Opening o{desc, opts ? *opts : kNoneAsked};
  set_commit_room_verbose(o.ask.verbose);
  if (!desc || desc->n_weights < 0 || (desc->n_weights && !desc->weights) || desc->n_blocks < 0 ||
      (desc->n_blocks && !desc->blocks))
    return fail("invalid model tables");
  // The rules over the description (backends/common/abi_checks.h), before anything else reads it.
  std::string why;
  if (!keeps_mode_rules(*desc, &why)) return fail(why);
  if (const int32_t kv = o.ask.kv_format; kv < 0 || kv > int32_t(flyx::kv_storage::KvFormat::nvfp4))
    return fail("cuda: unknown kv_format " + std::to_string(kv));
  if (const int code = read_options(o); code != 0) return code;
  if (const int code = hold_draft_experts(o); code != 0) return code;
  if (const int code = settle_inputs(o); code != 0) return code;
  settle_places(o);
  if (const int code = settle_kernels(o); code != 0) return code;
  std::unique_ptr<flyx_bmodel> m = make_model(o);
  report_options(o, *m);
  // The kernels' hard limits, before anything is allocated for the model.
  if (!kernel_limits(*o.desc, &m->prefill_launch_rows, &why)) return fail(why);
  OpenTimes times;
  try {
    if (const int code = bind_model(m.get(), *o.desc, o.ask.file_reads, &times); code != 0) return code;
  } catch (const OutOfDeviceMemory& e) {
    return fail_weights_room(std::move(m), *o.desc, e);
  } catch (const std::exception& e) {
    m.reset();
    return fail_exception(e, "uploading weights: ");
  }
  // The skeleton leaves an MTP's experts to the placement of the paged weights: the requantized blocks live until then.
  if (o.experts)
    m->release_draft_blocks = [held = o.experts.get(), verbose = m->verbose != 0] {
      const uint64_t freed = held->release_blocks();
      if (verbose)
        std::fprintf(stderr,
                     "flyx-cuda: draft-only experts: %.0f MiB of re-quantized blocks released after materialize\n",
                     double(freed) / (1 << 20));
    };
  report_open(*m, times);
  static std::atomic<uint64_t> epoch{0};
  m->opened_epoch.store(epoch.fetch_add(1, std::memory_order_relaxed) + 1, std::memory_order_relaxed);
  *out = m.release();
  return 0;
}

}  // namespace flyx::cuda
