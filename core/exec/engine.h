// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Engine: one loaded model (its file, backend, plans, speculation cost table
// and device memory account).  Sessions are core/session/session.h.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "core/exec/committed_sessions.h"
#include "core/exec/execution_loop.h"
#include "core/exec/host_keep_monitor.h"
#include "core/exec/kv_read_config.h"
#include "core/exec/placement_options.h"
#include "core/exec/plan_allocator.h"
#include "core/exec/round_prices.h"
#include "core/exec/seq_geometry.h"
#include "core/exec/telemetry.h"
#include "core/exec/thinking_budget.h"
#include "core/grammar/grammar.h"
#include "core/interfaces/model.h"
#include "core/modelfile/load_reads.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/auto_config.h"
#include "core/plan/budget.h"
#include "core/plan/layout_rental.h"
#include "core/plan/expert_heat.h"
#include "core/plan/plans.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/key_set.h"
#include "core/plan/prompt_touch.h"
#include "core/plan/step_work.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"
#include "core/os/os.h"
#include "core/render/chat.h"
#include "core/speculation/controller.h"
#include "core/speculation/round_costs.h"
#include "core/speculation/tree_calibration.h"
#include "core/tokenizer/tokenizer.h"
#include "core/resources/ledger.h"
#include "core/vision/image.h"
#include "flyx/backend_abi.h"
#include "flyx/flyx.h"

namespace flyx {

class Session;
struct GenerateRequest;

// A context memory cut to under this is called short where the load reports it (its log, the server's telemetry): a
// coding agent's own instructions and tools take half of it or more before the first question.
inline constexpr int kShortCtx = 32768;
// Default server session cap when --sessions is unset (also SchedulerOptions::kDefaultSessions).  A fully resident
// model keeps room for up to this many full-context sessions before spending remaining VRAM on wider prefill passes.
inline constexpr int kDefaultSessions = 8;

struct EngineOptions {
  // A positive caller-supplied length is exact. Zero and --ctx max request capacity fitting.
  int max_ctx = 0;
  bool ctx_given = false;
  // --auto: how much precision the settings nobody named may give for speed or context (core/plan/auto_config.h).
  plan::AutoLevel auto_level = plan::AutoLevel::kDefault;
  bool ctx_max = false;
  std::string backend;       // empty = auto
  std::string backend_dir;   // empty = next to the executable
  bool speculative = true;
  // interfaces::kDrafterModes ("mtp" | "dflash2" | "dflash" | "dspark" | "dspine" | "eagle4" | "all" | "none") |
  // empty = the drafter files' drafters and the model file's MTP layer, else its block drafter (models/model.h:
  // choose_drafters); on CUDA a block drafter only where it costs the model no room on the GPU and the model has no MTP
  // layer, or where its rounds pay for it, its and the model's without it both measured; the MTP layer beside it only
  // where its measured rounds pay for it too (auto_level); a host backend keeps every drafter nobody named.  With
  // several, the drafter is chosen every round.
  std::string drafter;
  // The most tokens a reply takes where its request names no limit (serve --max-tokens); 0: the model file's own
  // (ModelFile::max_new_tokens), else up to the end of the context, as other servers do.
  int max_new_tokens = 0;
  // Files with drafters' weights beside the model file: a GGUF holding only the MTP
  // layer (unsloth ships Qwen3.8-27B's so: MTP/mtp-*.gguf), a block drafter's file (python/convert --draft
  // alone).  Empty: none.
  std::vector<std::string> drafter_files;
  // More files of a GGUF model (--shard): one of its split's numbered files from another directory, or an extra shard,
  // such as llama.cpp's PLE-only GGUF beside a PLE-less one (convert_hf_to_gguf.py --ple-only / --no-ple), whose
  // table one file may serve to several quantizations of a model (ModelFile::open).  Empty: none.
  std::vector<std::string> shards;
  // A LoRA adapter beside the model file, as Hugging Face PEFT saves it (a directory of adapter_config.json and
  // adapter_model.safetensors: core/modelfile/peft_dir.cpp), run unmerged on every pass.  Empty: none.
  std::string lora_file;
  // Optional multimodal vision projector companion GGUF (mmproj-*.gguf). Empty: none.
  std::string mmproj_file;
  // A Hub name without a tier, of a repository of .flyx tiers with a flyx-tiers.json (apps/common/model_source.h:
  // pick_tier): its tier of the most quality that loads on this machine, not the one of the longest context (--prefer).
  bool prefer_quality = false;
  // Disable loading any vision encoder even if mmproj weights are present (--no-vision).
  bool vision = true;
  // Where vision encoder weights live: "disk" (default: auto-deleted temp file on disk, 0 bytes VRAM & 0 bytes
  // locked host RAM, 3-stage streamed via OS page cache), "host" (pinned host RAM, 0 VRAM), "gpu" (GPU resident),
  // or "auto" (GPU if >= 8 GB free after weights, else disk).
  std::string vision_device = "disk";
  int ple_placement = FLYX_PLE_AUTO;
  uint64_t ple_hot_bytes = uint64_t(96) << 20;  // a disk-placed PLE table's row cache; 0: none
  // On-the-fly quantization of floating-point vision linear weights: "q8" (default: Q8_0, ~46% smaller),
  // "exact" (keep file BF16/F16/F32), or "nvfp4" (NVFP4, ~70% smaller). Pre-quantized mmproj stays packed.
  std::string vision_quant = "q8";
  // Optional cap on merged visual tokens per image (0 = auto by context size and detail level).
  int vision_max_tokens = 0;
  int verbose = 0;
  // Requested prefill width. Zero lets the planner choose the split for each prompt.
  int prefill_chunk = 0;
  // The widest prompt pass every session keeps room for on its bound decode layout, so that a prompt no wider runs
  // there with nothing published (flyx_seq_layout::bound_pass_rows): -1 the load prices it
  // (Engine::priced_bound_pass_rows), 0 none (every prompt publishes its own layout), N that many rows.
  int bound_pass_rows = -1;
  // Target K/V cache: FLYX_KV_FP8 (e4m3, a scale per position and head: half the memory and attention reads),
  // FLYX_KV_NVFP4 (4-bit K/V: E2M1 codes, an E4M3 scale per 16 values, a float row factor per head), FLYX_KV_16
  // (binary16, llama.cpp's), or FLYX_KV_DEFAULT: --auto's choice (plan::load_setups), which a load leaves here.  It
  // starts from interfaces::Model::default_kv_format() (NVFP4 on Muse Glimmer global layers, FP8 on other
  // architectures with FP8 K/V kernels, binary16 on Gemma 4), takes the next finer format where the backend refuses
  // one for the model's shapes or options, and a coarser one where auto_level allows it and it pays.  A format named
  // here is the only one tried.
  int kv = FLYX_KV_DEFAULT;
  kv_storage::KvFormat kv_format() const {
    return kv == FLYX_KV_NVFP4 ? kv_storage::KvFormat::nvfp4
           : kv == FLYX_KV_FP8 ? kv_storage::KvFormat::fp8
                               : kv_storage::KvFormat::binary16;
  }
  // Where the K/V caches go: GPU memory first, then page-locked host memory the GPU reads over the
  // bus (the same bits; decoding past the GPU's part reads the rest over the bus every step).  kv_gpu: positions
  // kept on the GPU at most (-1: as many as fit).  kv_ram: bytes of host memory for the rest (-1: what the machine
  // and its cgroup can pin less plan::host_keep(); 0: none, and
  // a context that does not fit the GPU shrinks as before).  kv_method: how attention reads the caches ("exact":
  // every position, every step; "strata[:BITS]": a low-bit copy, "auto[:BITS]": exact, then the copy).
  int kv_gpu = -1;
  int64_t kv_ram = -1;
  std::string kv_method = "auto";
  // With the K/V in host memory, the layers whose low-bit copy stays on the GPU at most; the others' copy is in host
  // memory too, each read through a staging a round fills a layer ahead. -1: as many as fit.
  int kv_copy_gpu = -1;
  // Host memory the process takes besides, which kv_ram's auto leaves aside.  (The server's store of parked
  // conversations, is not: it takes what the sessions' K/V leave, Scheduler.)
  uint64_t host_reserved = 0;
  // Opt-in memory reserves in bytes (-1: automatic plan::device_reserve / measured plan::host_keep defaults; 0: let
  // flyx use all free VRAM / pinnable RAM on a dedicated machine or headless VM).
  int64_t vram_reserve = -1;
  int64_t ram_reserve = -1;
  // Drafts verified per round: -1 = chosen each round by the speculation
  // controller from the measured cost of each width and the acceptance seen
  // so far; >= 0 pins the width (tests, benchmarks; the drafter is still
  // chosen when there are several).
  int width = -1;
  // Measurements and tests: every reply launches these rounds in turn (indices into widths()), no lookup round,
  // instead of choosing (RoundChooser::cycle); empty: chosen.  The output is the same either way.
  std::vector<size_t> cycle;
  // Backend options, "key=value,..." (backends/<name> documents them), passed through to the backend.
  std::string backend_options;
  // How linears round their inputs, PREFILL[/DECODE]: the inputs of prefill passes, then of rounds (the same where left
  // out); "" = as each weight's file has it (GGML block weights: 8-bit inputs in prefill passes).  The modes are
  // interfaces::ModelOptions::activations' ("nvfp4" alone is "nvfp4/bf16"; docs/models.md, Precision); a backend that
  // cannot compute one refuses the model.
  std::string activations;
  // A Jinja chat template to use instead of the one in the model file (its source, not a path).
  std::string chat_template;
  // Render with the chat format's own renderer when the template has one;
  // false: the Jinja engine always (FLYX_CHAT_NATIVE=0).
  bool chat_native = true;
  bool prepare_reply_vocab = false;  // prepare the grammar's vocabulary alongside the model upload
  // Drafts looked up in the sequence itself when the text just written
  // appeared before, verified 15 at a time with no drafter run;
  // FLYX_LOOKUP=0 turns it off.  The output is the same either way.
  bool lookup = true;
  bool lookup_given = false;
  // Rounds whose drafter drafts a tree of drafts (FLYX_DRAFT_TREE; DFlash2's and DSpark's candidates, best first by
  // their calibrated edge probabilities) besides its chains, the controller choosing among all of them by measured cost
  // and acceptance; with a pinned width, the drafter's tree of that many drafts in place of its chain.  FLYX_DRAFT_TREES
  // says too.  Not given: --auto's choice, on where the model's drafter takes them by default and no width is pinned
  // (Model::draft_trees_by_default: DFlash2, DSpark and EAGLE-4 on attention-only targets, EAGLE-4 beside a gated
  // delta net too) and chains, where the device does not hold every layer beside the trees, would do no better
  // (plan::SetupOption::trees_offered).  The output is the same either way.
  bool draft_trees = false;
  bool draft_trees_given = false;
  // Intra-round confidence optimal stopping on drafters that support adaptive plans; FLYX_ADAPTIVE=0 turns it off.
  bool adaptive = true;
  bool adaptive_given = false;
  // The rounds' costs learned from the rounds read (RoundCosts), the load's timings their start; off: the load's
  // timings throughout.  FLYX_LEARN_COSTS=0 turns it off.  The output is the same either way.
  bool learn_costs = true;
  // FLYX_LOAD_READS: the core reads the model file for the backend's open past the file cache (LoadReads) where the
  // system says that pays and the file cache would not keep the file (0), never (-1), or on every load with every
  // range from the disk, none tested for the file cache (1: to measure the reads, and for tests).
  int load_reads = 0;
  // FLYX_DECODE_STREAM (default on; 0 disables): decode layouts may stream dense weights the device does not hold
  // (Keep::streamed through the backend's decode dense ring, rounds without captured graphs) where that prices a
  // faster round or the pinned budget cannot hold their host copies (core/plan/dense_offload.h).  Off: they are read
  // in place, as before.
  bool decode_stream = true;
  // FLYX_DECODE_STREAM=all: every dense layer streamed in decode, whatever fits (the tests' way to run streamed rounds
  // on models the device holds whole).
  bool decode_stream_all = false;
  // FLYX_DECODE_EXPERTS: the most experts of a layer a decode layout keeps on the device (-1: what the budget holds).
  // It measures a smaller card's decode on a larger one, and lets the tests read cold experts on models that fit.
  int decode_experts = -1;
  // Optional authorization predicate evaluated BEFORE opening or inspecting derived files (split GGUF shards,
  // PEFT adapter files, drafter directory configs/safetensors). Empty: unrestricted.
  PathAllowFn allow_path;
  // Hand-written JSON plan file (--resource-plan-file FILE, tools/plans/README.md): the shape, per-object
  // placement and pull-ahead the resource walk runs. Empty: floor_plan(). A file that does not fit, or whose
  // shape a request does not run, is refused (see check_hand_plan).
  std::string resource_plan_file;
};

// Fills the options the caller left unset from the environment: FLYX_BACKEND,
// FLYX_BACKEND_DIR, FLYX_DRAFTER, FLYX_ACTIVATIONS; FLYX_BACKEND_OPTIONS goes before the
// caller's backend options (a key given twice takes the later value);
// FLYX_CHAT_NATIVE=0 turns chat_native off, FLYX_LOOKUP=0 lookup, FLYX_DRAFT_TREES=1 / 0 turns draft_trees on / off.
// The only place the engine reads the environment.
void apply_environment(EngineOptions* o);
// The drafters a model file's "recommended"."drafter" names, in order: a --drafter word, or a non-empty list of named
// drafters (no "", all or none), each once.  False, *out empty, for anything else (flyx pack refuses it, a load
// ignores it).
bool recommended_drafters(const nlohmann::json& drafter, std::vector<std::string>* out);
// Select the first recommendation once, only when the caller supplied no drafter.
bool apply_recommended(const nlohmann::json& header, EngineOptions* o);
// Whether the unified load's real backend open is offered the core's reads of the model file (LoadReads),
// mirroring the legacy open's gate: an explicit on (load_reads > 0) always offers, off (< 0) never; auto (0)
// offers only where the system reads a model file unbuffered to profit, no read-ahead is already warming the
// file, cold experts take no CPU path (cpu_cold), and the bytes the open copies plus the pinned/pageable host
// bytes it keeps exceed the memory available at the open. The sum saturates: no wrap makes a huge demand small.
bool unified_load_reads_offered(int load_reads, bool unbuffered, bool ahead_started, bool cpu_cold,
                                uint64_t copied_bytes, uint64_t pinned_bytes, uint64_t pageable_bytes,
                                uint64_t available_bytes);
// The backend library `o` asks for (else the first of cuda, cpu_ref that loads) and the device it found.  *lib must
// stay loaded while *api is used.
bool open_backend(const EngineOptions& o, std::unique_ptr<os::DynLib>* lib, const flyx_backend_api** api,
                  flyx_device_info* info, std::string* err);
// The device a model would run on, before one is named (flyx serve: which files fit).  The library stays loaded for
// the process: an engine opening it later shares it.
bool probe_device(const EngineOptions& o, std::string* backend, flyx_device_info* info, std::string* err);

// What admission changes in the sessions there are: those at rest forecast as gone (their ids), with the pages and
// arenas they hold now, and whether the request gets a session made for it.
struct SessionChange {
  std::vector<uint64_t> leaving;
  bool made = false;
};

class Engine {
 public:
  ~Engine();
  // A zero limit lets the server try a second session while preserving AUTO's exact GPU prefix.
  bool load(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit = 1);

  const Tokenizer& tokenizer() const { return tok_; }
  // The chat template (check ok(): a file without one still runs raw prompts).
  const ChatTemplate& chat() const { return chat_; }
  // A text as a document the model reads from its start (flyx::document_tokens, core/render/chat.h).
  std::vector<int32_t> document_tokens(std::string_view text) const { return flyx::document_tokens(tok_, chat_, text); }
  // What a spent thinking budget refuses as this model's tokenizer has it (ChatTemplate::spent_budget with each
  // token's text, the vocabulary read once, at load), for a request whose reply may call tools (calls) or one whose
  // reply may not; null where the format refuses nothing.
  std::shared_ptr<const ThinkingBudget::Refusals> thinking_refusals(bool calls) const {
    return thinking_refusals_[calls ? 1 : 0];
  }
  const ModelFile& model_file() const { return file_; }
  const flyx_backend_api* api() const { return api_; }
  const std::string& backend_name() const { return backend_name_; }
  const flyx_device_info& device() const { return device_; }
  // The device's live figures (load, temperature, power, memory); false when the
  // backend has none.  Any thread.
  bool device_stats(flyx_device_stats* out) const {
    return api_ && api_->device_stats && api_->device_stats(out) == 0;
  }
  // Whether the backend lost the device (it answers FLYX_ERR_DEVICE from then on, memory() among its
  // calls): nothing more runs until the process restarts; *why the backend's message, which names the first error.
  // Asked after a request failed, never on the way of one that runs.
  bool device_failed(std::string* why) const {
    flyx_memory_info info{};
    if (!api_ || !bm_ || !api_->memory || api_->memory(bm_, &info) != FLYX_ERR_DEVICE) return false;
    const char* message = api_->last_error ? api_->last_error() : nullptr;
    *why = message && *message ? message : "the GPU's context failed: restart flyx";
    return true;
  }
  const interfaces::Model& model() const { return *model_; }
  // The drafters in use ("mtp+dflash2", "none").
  const char* drafter() const { return drafter_.c_str(); }
  // Whether a drafter is active on this engine (compares string values, never const char* pointers).
  bool has_drafter() const {
    return model_ != nullptr && !drafter_.empty() && drafter_ != "none" && opt_.drafter != "none" &&
           model_->drafters() > 0;
  }
  // Effective drafter weight precision ("nvfp4", "q8", "exact"; empty when no neural drafter is active).
  const std::string& draft_weights() const { return active_draft_weights_; }
  // Automatic VRAM-saving adjustments applied during load() (empty when requested settings fit as-is).
  const EngineOptions& options() const { return opt_; }
  int width() const { return plans_.widest(); }  // the widest round
  // The rounds to choose from: round i verifies widths()[i] drafts of drafter round_drafters()[i] (-1: none), as a
  // tree when round_trees()[i]. round_ms()[i] is its price at load; RoundCosts learns how it changes with context.
  // round_name(i) names the plan ("mtp 3", "0", "dflash2 tree 11").  round_trunks()[i]: a tree's longest trunk,
  // the most of its first drafts that can be the drafter's chain (one pass of its block; EAGLE-4's static trunk of
  // FLYX_SEQUENTIAL_TRUNK); each round's own is tree_chain_rows of its result; 0 for a chain.
  const std::vector<int>& widths() const { return plans_.widths; }
  const std::vector<int>& round_drafters() const { return plans_.drafters; }
  const std::vector<bool>& round_trees() const { return plans_.drafter_trees; }
  const std::vector<int>& round_trunks() const { return prices_.trunks; }
  // Whether drafter d drafts tree rounds (round_trees: one of its rounds is a tree).
  bool drafts_trees(int d) const {
    for (size_t i = 0; i < plans_.drafters.size(); ++i)
      if (plans_.drafters[i] == d && plans_.drafter_trees[i]) return true;
    return false;
  }
  const std::vector<double>& round_ms() const { return prices_.ms; }
  // What this engine's sessions' trees gave a round beyond their trunks, their drafters' acceptance by position and
  // their lookup rounds': the means a session's estimates of them start from (SharedTokens, SpecController).
  SharedTokens* round_tokens() const { return &prices_.tokens; }
  // What this engine's sessions' verified rounds taught each drafter's trees to rate their edges by (TreeCalibration:
  // a tree round launches with it, flyx_gen_params::tree_calibration).
  TreeCalibration* tree_calibration() const { return &prices_.trees; }
  // What the rounds and the lookup rounds cost at a context, learned from the rounds this engine's sessions read
  // (RoundCosts: round_ms() and lookup_ms() their start); null where EngineOptions::learn_costs is off, or with one
  // plan and no lookup rounds (no costs choose among them: round_ms() is no timing).
  RoundCosts* round_costs() const { return opt_.learn_costs && prices_.chosen ? &prices_.round_costs : nullptr; }
  RoundCosts* lookup_costs() const { return opt_.learn_costs && prices_.chosen ? &prices_.lookup_costs : nullptr; }
  // Whether the chooser has a cost for every round it may pick: one round (nothing to choose), or every round plan
  // timed at load (time_load_rounds) with costs chosen.  A chooser over untimed rounds would compare stand-ins.
  bool round_costs_timed() const { return prices_.complete(plans_); }
  // The generations under way on this engine's sessions (Generation's lifetime, any thread: sessions may generate at
  // once through the C API), and a count of their beginnings and ends: a round's cost is learned only where its
  // generation was the only one from its launch to its read.
  void generation_began() const { note_generation(+1); }
  void generation_ended() const { note_generation(-1); }
  int generations() const { return generations_.load(); }
  // A generation decoded `mix`: what weigh_decode_layouts weighs the layouts by, and where it decoded alone in one
  // layout (mix.ms), what its rounds took there.  Any thread.
  void note_decoded(const plan::DecodedMix& mix) const;
  // The tokens a generation of this load decodes on average (note_decoded's); 0 before the first ends.
  double tokens_per_generation() const;
  // From `now_ms` on, `decoding` of the running requests are in their rounds (the scheduler's, before each step it gives
  // them): the sessions decoding together (plan::DecodeConcurrency).  Any thread.
  void note_decoding(double now_ms, int decoding);
  // The decode layouts decoding moves between, weighed at a session's decode home with no other generation running
  // (Generation::ensure_decode_home) on what was decoded since the engine last weighed them (note_decoded: its tokens
  // and the rounds that gave them, priced at each layout's prices of those rounds or its best round's; layout_rate);
  // `request` builds the planner's request of that decode home (its position, its session's binding, the runtime
  // state), called only where there is something to weigh; `budget` the tokens that generation may still decode.  Each
  // choice is a rental (plan::LayoutRental): decoding moves to the other layout once what it lost against it, with
  // what the generation would lose there (tokens_per_generation within `budget`), reaches what the move costs, the
  // rounds then priced as that layout's.
  //  - The sessions every decode layout is solved and priced for (RuntimeStateSnapshot::decode_sessions): one from the
  //    load, a lone user's; the sessions that decoded together since the last weighing (plan::DecodeConcurrency) where
  //    the layout solved for them leads the current one, both priced for that many sessions (price_layout_rounds).
  //    After a move the drafters' two layouts are weighed again for them (choose_draft_layouts).
  //  - Where the decode layouts keep the drafters' weights their draft step alone reads, where the device cannot hold
  //    them beside the model's (WorkBatch::draft_share): on the device (1), or in host memory, read by the rounds that
  //    draft (0).  The load prices both layouts' rounds and the move from each to the other, decodes in the one whose
  //    best round gives more tokens a millisecond by the acceptance a session starts from
  //    (SpecController::layout_tokens), and keeps both layouts' weights reachable (a host copy of each weight either
  //    leaves off the device).  Each is weighed at its prices scaled by what the replies decoded in it alone took
  //    against them (plan::LayoutTimes).
  // True: a layout changed.
  bool weigh_decode_layouts(const std::function<plan::PlanRequest()>& request, int budget);
  // Raised each time the rounds' prices are installed (install_round_prices: at load, on a move of the drafters' or
  // the sessions' layout): a copy of round_ms() and lookup_ms() taken at another epoch is stale.
  uint64_t round_prices_epoch() const { return round_prices_epoch_.load(); }
  uint64_t generation_epoch() const { return generation_epoch_.load(); }
  std::string round_name(size_t i) const;
  // The round plans the load lowered: handles only, no resource-plan side effect.  A round launches under its
  // session's decode home, which the caller publishes first (Generation::ensure_decode_home and its launch's
  // prepare_decode_launch, or a Scheduler batch through Generation::ensure_batch_decode_home).
  flyx_plan* round_plan(size_t i) const { return plans_.rounds[i]; }
  // Rounds whose drafts the engine gives (EngineOptions::lookup): no drafter runs.
  const std::vector<int>& lookup_widths() const { return plans_.given_widths; }
  const std::vector<double>& lookup_ms() const { return prices_.lookup_ms; }
  flyx_plan* lookup_plan(size_t i) const { return plans_.given[i]; }
  // Rounds that verify a tree of given drafts (gen.parents), where the backend has them; empty: none.
  const std::vector<int>& tree_widths() const { return plans_.tree_widths; }
  flyx_plan* tree_plan(size_t i) const { return plans_.trees[i]; }
  // Optional intra-round adaptive stopping plan per drafter (null if unavailable).
  flyx_plan* adaptive_plan(int d) const {
    return d >= 0 && size_t(d) < plans_.adaptive.size() ? plans_.adaptive[size_t(d)] : nullptr;
  }
  const std::vector<std::vector<int>>& adaptive_checkpoints() const { return plans_.adaptive_checkpoints; }
  // Whether session `s` runs adaptive plan `p` with its stopping on the device now (the backend's seq_stops_on_device):
  // false where it cannot (no graphs, a host call in the round's bodies, a capture the driver refused), and then the
  // chooser launches fixed widths in its place (Generation::sync_device_stops).
  bool seq_stops_on_device(const flyx_seq* s, const flyx_plan* p) const {
    return api_ && api_->seq_stops_on_device && s && p && api_->seq_stops_on_device(s, p) != 0;
  }
  // The same for drafter d's adaptive plan (false: it has none).
  bool drafter_stops_on_device(const flyx_seq* s, int d) const {
    return seq_stops_on_device(s, adaptive_plan(d));
  }
  flyx_bmodel* bmodel() const { return bm_; }
  flyx_plan* prefill_plan() const { return plans_.prefill; }
  flyx_plan* vision_plan() const { return plans_.vision; }
  bool has_vision() const {
    return model_ && model_->vision() != nullptr && plans_.vision != nullptr && api_ && api_->encode_vision != nullptr;
  }
  // One image's merged visual token budget at `detail`: "low" 256; "high" the most the model's image processor gives
  // an image (model_max_tokens, VisionAdapter::max_tokens; 0: no limit of its own), within the prompt's room; "auto"
  // (any other) the same within half of it; each at most vision_max_tokens (> 0).  None depends on the GPU's memory:
  // an encode takes no more patches than it holds then, and says so (encode_image).
  static int image_token_budget_for(int max_ctx, int vision_max_tokens, int model_max_tokens,
                                    const std::string& detail);
  int image_token_budget(const std::string& detail, size_t n_images) const;
  // Decode, preprocess, and encode one image into projected embeddings (cached by SHA-256 + detail + max_tokens).
  // An image takes no more patches than the encoder's buffers hold at the time (the backend's vision_room): where
  // they hold fewer than max_tokens' patches it is encoded at fewer tokens (CachedVision::n_embeds below full_embeds),
  // with a warning, and an encode after the cache evicts it asks no more than that budget.  When client_error is
  // non-null, sets *client_error = true for malformed input / missing vision encoder and false for internal backend
  // failures.
  bool encode_image(const interfaces::ImageInput& img, int max_tokens, std::shared_ptr<const vision::CachedVision>* out,
                    std::string* err, bool* client_error = nullptr) const;
  // The rows an image encoded at `n_embeds` rows takes at `max_tokens`: more where the GPU's memory capped it (its
  // grant in the vision cache), without encoding it.
  int32_t image_full_embeds(const interfaces::ImageInput& img, int max_tokens, int32_t n_embeds) const;
  // Tests: the cache's eviction of every encoded image, the budgets capped images got kept.
  void drop_encoded_images_for_test() const { vision_cache_.clear_embeddings(); }
  // Tests: override drafter name/option on a loaded engine (e.g. "none" while model_->drafters() > 0) and refresh
  // the cached decode round width.
  void set_drafter_for_test(std::string drafter, std::string opt_drafter = {}) {
    drafter_ = std::move(drafter);
    opt_.drafter = std::move(opt_drafter);
    decode_shape_.round_width = compute_unified_decode_round_width();
    decode_shape_.sequential_draft_steps = compute_sequential_draft_steps();
  }
  // Prefill passes reproduce a longer pass bit for bit when they start at a multiple of this.
  int prefill_align() const { return prefill_align_; }
  // Rows per prefill pass: the option, as a multiple of prefill_align().
  int prefill_chunk() const { return prefill_chunk_; }
  // Bench applies a width to a single sequential request. Restore the previous width even if lowering fails.
  bool apply_per_request_prefill_chunk(int rows, std::string* err);
  bool restore_prefill_chunk(int saved_rows, std::string* err);
  // The load's own pass size, under any width a request asked for since: where a prompt's passes end in a pass of a
  // round's rows or fewer (a round's bits, numerics.md: K) goes by it, however wide the passes are.
  int prefill_base() const { return unmerged_chunk_ ? unmerged_chunk_ : prefill_chunk_; }
  // The device's launch-grid ceiling (flyx_device_info::max_prefill_rows; 0 = unlimited), bounded by the
  // opened backend model's pass-by-pass launch limit (flyx_backend_abilities::prefill_launch_rows) once open.
  // Used to bound automatic pass sizing; user-requested widths are validated via plan::user_prefill_width_refused.
  int backend_max_prefill_rows() const {
    int cap = device_.max_prefill_rows > 0 ? device_.max_prefill_rows : INT32_MAX;
    if (api_ && bm_ && api_->backend_abilities) {
      if (cached_prefill_launch_bm_ != bm_) {
        flyx_backend_abilities ab{};
        cached_prefill_launch_rows_ =
            (api_->backend_abilities(bm_, &ab) == 0 && ab.prefill_launch_rows > 0) ? int(ab.prefill_launch_rows) : 0;
        cached_prefill_launch_bm_ = bm_;
      }
      if (cached_prefill_launch_rows_ > 0) cap = std::min(cap, cached_prefill_launch_rows_);
    }
    return cap;
  }
  // What `s`'s own state lets one prefill pass take (flyx_seq_limits: CUDA's pageable K/V rings bound its rows, its
  // window rings how far a pass runs past the snapshot it keeps); INT32_MAX each where the backend reports none, the
  // session's own passes (Session::pass_rows) each where it fails to.
  flyx_seq_limits pass_limits(Session& s, int prompt_end = 0) const;
  // The plan of prompt passes on a session's bound decode layout wider than the load's own, up to the rows every
  // session keeps room for (Plans::bound); null: none.
  flyx_plan* bound_prefill_plan() const { return plans_.bound; }
  // The load solved a decode layout and published it (the paged weights path).
  bool has_paged_resource_plan() const { return decode_layout_published_; }
  std::recursive_mutex& resource_plan_mu() const { return resource_plan_mu_; }
  // Where other programs took much of the device's memory since the decode layouts' budget was read, or gave it back,
  // the budget follows (plan::device_budget_move): Windows pages memory out instead of refusing it, and the rounds
  // would read the weights paged out over the link for as long as the other program runs.  It stays where the context
  // served would not fit what is left (context_fits_after_weights): no request is refused for a move.  Asked where a
  // reply starts and after each round; reads the device's memory only as often as costs kFollowShare of the time.
  // Whether the decode layout bound was solved on a budget that has moved since (true until decode_home_solved()).
  bool follow_device_memory();
  void take_device_memory();  // that reading and what follows from it, now
  bool device_budget_moved() const { return device_budget_moved_.load(std::memory_order_acquire); }
  void decode_home_solved() { device_budget_moved_.store(false, std::memory_order_release); }
  // The phase of the resource plan just published (0 prefill, 1 decode); set at every publish through the loop.
  void note_resource_phase(int phase);

  // Unified execution loop entry points (core/exec/execution_loop.h):
  // Single path combining ModelTree::bind_session -> UnifiedPlanner -> PlanAllocator -> StepExecutor / CUDA Graph.
  bool unified_loop_available() const;
  // The load is CUDA's: its weights are packed and placed when the load publishes, and its manifests are sized from the
  // primary session's K/V geometry, the only load whose sessions carry a bound K/V geometry.  A host backend has its
  // weights at open and keeps the static sizing, even where the unified loop runs on it.
  bool unified_manifest_load() const { return unified_manifest_load_; }
  exec::LoopContext make_unified_loop_context(uint64_t session_id = 0, int64_t prefill_end = 0);
  interfaces::ResourceManifest build_adjusted_manifest(const interfaces::ManifestRequest& req) const {
    return adjusted_manifest(req, nullptr);
  }
  // build_adjusted_manifest's manifest where every workspace floor it needs was quoted before
  // (prefill_workspace_minimum asked once a load), so that no backend call is made; nullopt where one was not, or
  // where the manifest is refused (the caller's own build gives the refusal with the backend's message).  Any thread,
  // while the load stands.
  std::optional<interfaces::ResourceManifest> build_adjusted_manifest_quoted(
      const interfaces::ManifestRequest& req) const;
  bool record_backend_object_bytes(const plan::FlatResourcePlan& flat, const std::vector<uint64_t>& actual_bytes);
  bool uses_kv_indexer() const { return kv_config_.indexer.has_value(); }
  // The room a decode pool may take past what its plan packs (plan::decode_pool_fragment_bytes over the model's routed
  // blocks), for the expert swaps that trade it; 0 for a model without routed experts.  Neither the steady decode
  // budget nor the sessions' room counts it.
  uint64_t decode_pool_fragment_room() const;
  // Computes the decode pool fragmentation room for a model description, deduplicating shared physical expert
  // weight tensors across unfolded visits (e.g., looped MoE architectures).
  static uint64_t compute_decode_pool_fragment_room(const flyx_model_desc& desc);
  // Tests: override the computed decode pool fragment room (applies during load() and refreshes the cached value).
  void set_decode_pool_fragment_room_for_test(uint64_t bytes) {
    decode_pool_fragment_room_override_ = bytes;
    decode_shape_.pool_fragment_room = bytes;
  }
  int default_expert_group_size() const;
  plan::WorkBatch make_unified_work_batch(int rows, int64_t pos_begin, bool is_decode_round,
                                          uint64_t session_id = 0) const;
  flyx_plan* acquire_unified_prefill_plan(const plan::HandPlanShape& shape, std::string* err = nullptr,
                                          bool* oom = nullptr);
  void release_unified_prefill_plans();
  const plan::ExactStepWorkModel* step_work_model() const { return step_work_model_.get(); }
  exec::DecodeRoutes sample_decode_routes(int rounds);
  // A prompt's routes (is_decode false) also measure the share of experts one pass of `pass_rows` rows touched, where
  // the prompt ran as that one pass (0: no pass's touch is known).
  bool ingest_router_hits(bool is_decode, bool mid_decode = false, int pass_rows = 0);
  void clear_active_decode_heat();
  const exec::PlanAllocator& plan_allocator() const { return plan_allocator_; }
  // The planner's caches of decode layouts and the one kept for a heat past its own (KeptDecodeRent), as tests read
  // them between requests.
  const plan::UnifiedPlanner& unified_planner() const { return unified_planner_; }
  // Single source of truth for real load-time prefill budgets (device held VRAM, pinned peak, private RAM),
  // shared between load-time hand-plan validation and the prefill residency solver.
  // Shape-independent driver/OS memory facts captured once per prefill solve scope so evaluating multiple candidate
  // shapes only queries shape-dependent prefill_carried_workspace(sh) and pure arithmetic.
  struct PrefillBudgetSnapshot {
    plan::PrefillBudgetInputs base_inputs{};
    uint64_t kept_reserve_bytes = 0;
    bool device_wddm = false;
    uint64_t decode_pool_fragment_bytes = 0;
    int64_t explicit_pinned_mb = -1;
    uint64_t reclaimable_device_bytes = 0;
    uint64_t pending_session_device_bytes = 0;
    bool quiet = false;  // one of many readings (follow_device_memory): not logged
  };
  bool capture_prefill_budget_snapshot(PrefillBudgetSnapshot* out, int fallback_ctx = 0,
                                       std::string* err = nullptr) const;
  bool prefill_budgets_from_snapshot(const PrefillBudgetSnapshot& snap, const plan::HandPlanShape& shape,
                                     plan::PrefillBudgets* out, std::string* err = nullptr) const;
  bool prefill_budgets(const plan::HandPlanShape& shape, plan::PrefillBudgets* out, std::string* err = nullptr) const;
  // O(1) epoch of engine-owned decode snapshot inputs (0 when steady_decode_budgets_ is unset).
  uint64_t decode_state_epoch() const {
    return steady_decode_budgets_ ? decode_state_epoch_.load(std::memory_order_acquire) : 0;
  }
  // Admits a prepared request on `s`: opens its request boundary under admission's lock.  No result means the caller
  // should retry admission.
  std::optional<int> open_request(Session& s, bool wait);
  const std::vector<int32_t>& eos() const { return eos_; }
  // A reply's limit where its request names none (EngineOptions::max_new_tokens, else the model file's); 0: none,
  // the context's end.
  int default_max_new_tokens() const { return opt_.max_new_tokens > 0 ? opt_.max_new_tokens : model_max_new_; }
  // The model's vocabulary as grammars see it (core/grammar), built at load or on first use.
  Grammar& grammar();

  // The model leases weights and workspace once. session_bytes() is the full-context sequence bill.
  ResourceLedger& ledger() { return ledger_; }
  uint64_t session_bytes() const { return full_session().size.device; }
  // Host memory a session's K/V take (0: none), and what the K/V may take in all.
  uint64_t session_host_bytes() const { return full_session().size.host; }
  uint64_t host_budget() const { return budget_.host_budget; }
  // Host memory the sessions' K/V hold mapped for the device only, which no process memory figure counts
  // (flyx_seq_size.host_mapped): monitors add it to the process's own.
  uint64_t host_mapped_in_use() const { return host_mapped_.load(); }
  // The load's memory plan: what holds the GPU besides the model, and, where memory cut the context under the one
  // wanted (--ctx max: the model's own; no --ctx: the default), which memory did.
  const plan::Budget& budget() const { return budget_; }
  int wanted_ctx() const { return wanted_ctx_; }
  bool ctx_short() const { return budget_.ctx_limit != plan::CtxLimit::kNone && opt_.max_ctx < kShortCtx; }
  // Where a session's K/V caches live: all on the GPU, or its first positions and the rest in host
  // memory.
  const flyx_seq_layout& kv_layout() const { return budget_.layout; }
  int sessions_that_fit() const;  // more sessions the budget allows now (large number if unknown)
  plan::SessionPlan full_session() const {
    std::lock_guard lock(session_mu_);
    return full_session_;
  }
  // Admission is a forecast, never a physical reservation. A running request protects only
  // the growth beyond the pages already counted in the model's pools.
  struct KvForecast {
    uint64_t session_id = 0;
    plan::PrefillBudgets pages{};
    uint64_t demand_device = 0;  // linear buffers outside the manifest
    // The layout an incoming request was admitted with: a decode round of one row on it, what each further row of a
    // prompt pass takes (0: not priced), and whether every layer's weights stay on the device beside the sessions.
    double round_ms = 0.0;
    double prompt_row_ms = 0.0;
    bool holds_layers = true;
  };
  bool fits_shared_kv(int end, const Session* reuse, const std::vector<KvForecast>& running, KvForecast* incoming,
                      const plan::SessionPlan* requested = nullptr, const SessionChange& change = {});
  plan::SessionPlan plan_for_capacity(int capacity) const;
  // A session of `layout` with its bill (seq_size): another placement of the same caches, their snapshots loading
  // across placements only.  So `layout` keeps the loaded sessions' method, its argument and
  // their literal AUTO switch; false with *err where it does not or the backend refuses it.
  bool session_plan(const flyx_seq_layout& layout, plan::SessionPlan* out, std::string* err) const;
  bool reserve_session(const plan::SessionPlan& plan, Lease* gpu, Lease* host, Lease* pageable, std::string* err);
  // Count live sessions with paged state from successful creation through completed teardown.
  void note_paged_owner(bool live);
  int paged_owners() const { return sessions_.owners(); }
  // The committed sessions and what holds them now (exec::SessionCounts): never waits on session_mu_, so a solve under
  // resource_plan_mu_ (prefill_budgets) reads them while an admission holding session_mu_ waits for that lock.
  exec::SessionCounts session_counts() const { return sessions_.counts(ledger_); }
  // Fixed session prices cached per layout and sizing epoch.
  exec::CommittedSessionBills committed_session_bills() const;
  void release_mapped(uint64_t bytes) {
    host_mapped_.fetch_sub(bytes);
    bump_decode_state_epoch();
  }
  uint64_t host_room() const { return host_ledger_.budget(); }
  uint64_t host_in_use() const { return host_ledger_.used(); }
  // The host memory the open's split put the model in (the estimate's offloaded weights, pinned and pageable, a PLE
  // table kept there included), and what a switch to another model gives back with the sessions' host leases.
  uint64_t host_weight_bytes() const { return host_weight_bytes_; }
  // The core's reads of the model file at the last backend open (LoadReads; offered false where it read none): the
  // `*_load_reads` tests check that the backend took its weights from them (Record::served), each byte read once.
  const LoadReads::Record& load_reads() const { return load_reads_; }
  uint64_t host_pageable_room() const {
    std::lock_guard lock(session_mu_);
    return host_pageable_budget_;
  }
  uint64_t host_unmapped_in_use() const { return pageable_ledger_.used(); }
  // What this load's first session and request took of the host memory past their plan: the sessions report to it.
  exec::HostKeepMonitor& host_keep() { return host_keep_; }
  plan::HostKeepProfile host_keep_profile() const { return host_keep_.profile(); }
  // The process's page-locked memory and its cap (flyx_backend_api::host_pinned; cap 0: nothing caps it).  false: not
  // known (the backend failed to tell).
  bool host_pinned(uint64_t* usage, uint64_t* cap) const;
  std::string memory_report() const;
  // ---- a request's plan (core/exec/request_plans.cpp) -------------
  static constexpr const char* kPlannerName = "unified paged resource planner";
  struct PlanFacts {
    flyx_seq_layout layout{};
    int copies = 0;
    int rows = 0;
  };
  PlanFacts plan_facts(const plan::SessionPlan& session) const;

  // Admission's lock (session_mu_), as open_request takes it: waited for, or tried (not owned: busy).  Public so tests
  // can hold admission on another thread.
  std::unique_lock<std::recursive_mutex> acquire_admission_lock(bool wait);

 private:
  struct LoadAsk;
  struct LoadResources;
  struct LayoutReport;
  struct HandLoad;
  struct PlacedWeights;
  struct LoadRoom;
  void clear_unified_runtime();
  // The model's manifest for `req` with the backend's workspace floors and packed weight sizes; `unquoted` set: a floor
  // not quoted before is not asked, and *unquoted says one was missing.
  interfaces::ResourceManifest adjusted_manifest(const interfaces::ManifestRequest& req, bool* unquoted) const;
  // Drops the backend model with everything lowered, priced or placed on it: before a load, after a failed one, at the
  // end.
  void close_model();
  // The backend's message for the call that just failed, `otherwise` where it gave none.
  std::string backend_message(const char* otherwise) const {
    const char* why = api_->last_error ? api_->last_error() : nullptr;
    return why && *why ? why : otherwise;
  }
  bool read_hand_plan(std::string* err);
  bool build_load_resources(const flyx_seq_layout& layout, const char* phase, LoadResources& out, std::string* err);
  // Reserves the paged objects' fixed addresses for sessions of `layout` and learns the packed sizes and the VMM costs
  // (phase 3): no weight is placed and nothing is mapped.
  bool reserve_load_resource_vas(const flyx_seq_layout& layout, std::string* err);
  // Solves where the weights live and places them there (phase 2).  pack_reads (ABI 114): the reads of the file the
  // open was given, for the experts that open deferred; valid for the call.  setups: --auto's walk, which takes the
  // decode layout's quote here, before a weight is read (false with *err: another setup is opened instead).
  bool place_load_weights(const flyx_file_reads* pack_reads, plan::SetupSearch* setups, PlacedWeights* out,
                          std::string* err);
  // Then enters the decode layout (phase 1), or a hand plan's prefill pass, and fits the context and the sessions the
  // load commits to into the memory the weights left.
  bool settle_load(const PlacedWeights& placed, LoadRoom* room, std::string* err);
  bool enter_load_layout(const PlacedWeights& load, bool compact, std::string* err);
  void wait_for_mapped(const plan::GpuHeld& before) const;
  plan::UnifiedPlan solve_load_decode(const PlacedWeights& load, bool weights_on_disk, plan::WorkBatch* work);
  // Where the layout with the drafters' draft parts held gives up for them weights the layout with them in host memory
  // keeps on the device (the device cannot hold the model and its drafters; `decode` is solved for `request` at
  // `post_ctx`, one or the other by its draft_share): solves the other at the same context, prices both, makes `decode`
  // the one whose best round gives more tokens a millisecond by the acceptance a session starts from (and draft_share_
  // its share), and returns the other, kept reachable for weigh_draft_layout.  Both are priced on `cache_layers`, the
  // layers the published expert cache serves; null where none is published yet, each then on the layers its own solve
  // gives the cache.  Where it gives up none (plan::holds_all_of), `decode` is the held one and none is returned.
  plan::UnifiedPlan choose_draft_layouts(const plan::PlanRequest& request, int64_t post_ctx, plan::UnifiedPlan* decode,
                                         const std::vector<int>* cache_layers);
  // weigh_decode_layouts' two rentals, on `mix` decoded since the last weighing (`together` the sessions that decoded
  // together meanwhile, another count than decode_sessions_) and `ahead` tokens to decode before the next.  True: the
  // layout moved.
  bool weigh_decode_sessions(const plan::PlanRequest& request, int together, const plan::DecodedMix& mix,
                             double ahead);
  // The drafters' two layouts for `request`'s sessions and budget, the one to decode in chosen as the load chose it,
  // and the rounds priced as that layout's (`layout`: the request's own, solved).
  void price_decode_layout(const plan::PlanRequest& request, int64_t post_ctx, plan::UnifiedPlan* layout);
  // `timed`: of `mix`, what generations decoded alone in the current layout, and the time its rounds took.
  bool weigh_draft_layout(const plan::DecodedMix& mix, const plan::DecodedMix& timed, double ahead);
  // The drafts a decode layout's round verifies (WorkBatch::round_width), what it is solved for: where it holds the
  // drafters' weights, the drafters' rounds'; where it leaves them in host memory (draft_share 0), the rounds that
  // verify drafts no drafter drafted, the widest lookup a launch holds (what a summary copied from its document decodes
  // there), plain decoding's one row where the engine looks none up.
  int layout_round_width(double draft_share) const {
    return int(std::lround(draft_share * double(decode_shape_.round_width) +
                           (1.0 - draft_share) * double(decode_shape_.lookup_width)));
  }
  void sync_steady_decode_budgets();
  bool read_load_room(LoadRoom* out, std::string* err) const;
  bool take_load_room(const LoadRoom& load, std::string* err);
  void take_layout_report(const plan::FlatResourcePlan& flat, const LayoutReport& report, int phase);
  void seed_expert_heat(const interfaces::ResourceManifest& manifest);
  bool check_hand_plan(LoadResources* resources, HandLoad* out, std::string* err) const;
  bool enter_hand_prefill(const plan::UnifiedPlan& decode, const interfaces::BoundModelTree* binding,
                          std::string* err);
  exec::AllocateRequest load_allocate_request(const plan::UnifiedPlan& plan, const plan::WorkBatch& work,
                                              const interfaces::BoundModelTree* binding) const;
  void log_load_decode_layout(const plan::UnifiedPlan& decode, const plan::WorkBatch& work) const;
  // The primary session's K/V geometry for the load's manifests (ABI 113 seq_kv_geometry, core/exec/seq_geometry.h):
  // on CUDA's load alone, asked under FLYX_PAGED_KV_OWNER on `layout` and kept as load_kv_geometry_, asked again only
  // when the layout or the backend model changed.  Any other load asks nothing and keeps no snapshot (its manifests
  // keep the static sizing).  false: *err says why; nothing may be reserved or published from a manifest without it.
  bool refresh_load_kv_geometry(const flyx_seq_layout& layout, std::string* err);
  // The sessions' room after the shared workspace changed with the prefill passes (set_pass_rows): the room at load
  // less the weights' and the workspace's leases.
  void plan_update_session_room();
  // Prefill passes of `rows` rows from now on (whole passes of the load's joined: the same bits), the shared buffers
  // and the workspace's lease following: lowered wider first (the buffers grow), or after the wider plan went (they
  // shrink, over VMM).  Only while no request runs.  False with *err: the passes as
  // they were.
  bool set_pass_rows(int rows, std::string* err);
  std::map<int, uint64_t> workspace_at_;  // the workspace measured with prefill passes of so many rows
  mutable std::mutex plan_mu_;  // load_pass_rows_ and room_at_load_
  int load_pass_rows_ = 0;      // the prefill passes' rows the load lowered (set_pass_rows' base grid)
  uint64_t room_at_load_ = 0;   // the sessions' room at load (plan_update_session_room)

  // What qsa_auto_rounded_sink_ holds for the open model at the context it serves: the first QSA sink where the
  // backend's automatic store rounds the positions it keeps in host memory, else 0.
  int qsa_auto_rounding_sink() const;
  void initialize_load_prices();
  flyx_seq_size loaded_session_size(flyx_seq_size size, int ctx) const;
  // A session's layout at `ctx` tokens: its K/V reads (kv_config_) and the room it keeps for prompt passes on its bound
  // decode layout (bound_pass_rows_).
  flyx_seq_layout context_layout(int ctx) const {
    flyx_seq_layout layout = kv_config_.layout(ctx);
    layout.bound_pass_rows = bound_pass_rows_;
    return layout;
  }
  // Serve `ctx` tokens a session from here on: its layout, size and bills, its K/V geometry and QSA rounding.
  bool take_context(int ctx, std::string* err);
  // Keep the context where `check` passes it.  Short of memory, --ctx N refuses the load and --ctx max takes the
  // longest one that passes.  `when` goes into the refusal.  The load settles it twice: before the weights are read,
  // so that no model is read for a context it cannot serve, and on the budgets their placement left.
  bool settle_context(const char* when, plan::ContextFit (Engine::*check)(), std::string* err);
  plan::ContextFit context_fits_before_weights();
  plan::ContextFit context_fits_after_weights();
  interfaces::BoundModelTree full_context_binding() const;  // a session of the load's own geometry and context
  // Reads through the copy (KvReadConfig::split_open): beside the context taken, the GPU keeps the most positions that
  // make a round no slower.  The context stays.
  bool split_load_kv(std::string* err);
  plan::ContextFit check_shared_kv_fit(int end, const Session* reuse, const std::vector<KvForecast>& running,
                                       KvForecast* incoming, const plan::SessionPlan* requested,
                                       const SessionChange& change = {});
  // The widest prompt pass every session keeps room for on its bound decode layout, from the load's decode layout
  // `decode` (solved with none kept) and its rates: each width from two rounds' rows doubled up to one pass of the
  // load, its sessions' bytes (seq_size), the decode layout solved with that much less device memory, never with less
  // than the full-context sessions the load holds without it need (plan::BoundPassSessionPromise), and what a prompt of
  // that width saves on it (plan::bound_pass_saving_ms, its own layout's publishes at the time solving it takes before
  // any has run, the median of three: plan::publish_from_solves_ms, with the granules that layout maps past the decode
  // layout's: plan::own_layout_vmm_ms); the widest whose prompt pays for its room over a conversation's decoded tokens,
  // a token priced at the round decoding runs (plan::decoded_token_price, DecodeLayoutAmortization::bound_pass_tokens),
  // at the dearer of a session's start and the end of the served context, a width whose room narrows the passes of a
  // prompt that fills the context not kept (plan::settle_bound_pass_rows).  0: none.  Under resource_plan_mu().
  int priced_bound_pass_rows(const plan::UnifiedPlan& decode, const interfaces::BoundModelTree* bound_model,
                             int64_t post_ctx);
  class BoundPassPricer;  // bound_pass_rows.cpp
  // Every session keeps room for prompt passes of `rows` rows on its bound decode layout from now on (the loaded
  // layout and its bills, bound_pass_rows_), the plan of passes wider than the shared buffers lowered; none where the
  // backend's sessions keep no room for such passes (seq_size bills none).  False: refused, the width kept before
  // stays.
  bool keep_bound_pass_rows(int rows, std::string* err);
  // ---- a load's steps, in their order: load()'s ----
  // Forgets the model before and what was learned on it.
  void begin_load(const EngineOptions& opt, int session_limit);
  bool read_load_options(LoadAsk* ask, std::string* err);
  bool open_files(const std::string& path, std::string* err);
  bool load_text(std::string* err);
  bool take_backend_keys(LoadAsk* ask, std::string* err);
  bool open_load_model(const interfaces::ModelOptions& mo, bool drafters_unnamed, std::string* err);
  plan::SetupFacts setup_facts(const LoadAsk& ask) const;
  void take_reply_ends();
  void set_kv_method(const LoadAsk& ask, bool copy);
  // Sole load path after file and model discovery. Host weights are ready at open. CUDA
  // opens a metadata-only backend skeleton (zero target weight I/O),
  // reserves VAs + probes exact packed object bytes (phase=3), probes hardware speeds, solves the decode layout with
  // the weights still on disk, materializes all weights in a single sequential file sweep directly into their final
  // VRAM/Pinned/Pageable slabs (phase=2), seeds RoundCosts from equations, and enters the decode layout (phase=1).
  // False with *err: the model is closed again.
  bool load_unified(const LoadAsk& ask, const plan::PromptPrecision& prompt, plan::SetupSearch* setups,
                    std::string* err);
  // Its steps: a failed one leaves the model for load_unified to close.
  bool load_setup(const LoadAsk& ask, const plan::PromptPrecision& prompt, plan::SetupSearch* setups,
                  std::string* err);
  int table_placement(const LoadAsk& ask, const flyx_tensor_view* ple, uint64_t host_room, int ctx) const;
  bool open_load_backend(const LoadAsk& ask, const plan::PromptPrecision& prompt, plan::SetupSearch* setups,
                         std::string* err);
  bool lower_load_plans(std::string* err);
  void place_kv_copies();
  bool budget_load(std::string* err);
  bool quote_load(std::string* err);
  std::unique_ptr<LoadReads> offer_load_reads(bool read_ahead) const;
  // The context the options ask for: --ctx max, or none given, the model's own.
  int asked_ctx() const;
  bool load_backend(std::string* err);
  // The round prices of the lowered plans (prices_), timed on a host backend (spec::time_rounds).
  bool time_load_rounds(std::string* err);
  // The same for CUDA from ExactStepWorkModel + HardwareSpeeds + solved decode layout (<1 ms, no calibration pass), the
  // layers of the published layout's expert cache priced as plan::price_decode_round prices them (cache_layers);
  // RoundCosts::observe() refines every round's exact latency online during real generation.
  void seed_unified_round_costs(const plan::UnifiedPlan& decode_plan, const interfaces::ResourceManifest& manifest);
  // A decode layout's round prices at a context of `context` tokens (seed_unified_round_costs'): plans_.rounds' in
  // order, then each lookup width's.  `cache_layers`: the layers whose rounds bring the experts they miss to the device
  // (plan::DecodeRoundModel::cache_layers).
  struct LayoutRoundPrices {
    std::vector<double> ms, lookup_ms;
  };
  // `sessions` decoding together: each price is then the wall time of a round of every one of them (each its own
  // round of the plan's rows, those a launch holds together where the layout's rounds share one:
  // plan::rounds_share_launch), so the tokens a millisecond of the layout are `sessions` times its rounds'.
  LayoutRoundPrices price_layout_rounds(const plan::UnifiedPlan& decode_plan,
                                        const interfaces::ResourceManifest& manifest, int context,
                                        const std::vector<int>& cache_layers, int sessions = 1) const;
  // prices_ from `p`: the controller's costs start over from them (RoundPrices::finish).
  void install_round_prices(const LayoutRoundPrices& p);
  // The tokens a millisecond a layout of round prices `p` decodes `mix` at (plan::mixed_rate): its rounds at their
  // prices in `p`, or at the best of plans_' rounds where that is less (plain decoding's one token, a drafter's chain
  // SpecController::layout_tokens; a tree is rated as none), as are the tokens no round gave.  `p` priced for
  // `sessions` decoding together: the tokens of all of them.
  double layout_rate(const LayoutRoundPrices& p, const plan::DecodedMix& mix, int sessions = 1) const;
  // The same of a layout solved for a quote (plan::SetupQuote), by the acceptance a session starts from; 0: not solved.
  double quoted_rate(const plan::UnifiedPlan& layout, int context) const;
  void refresh_expert_cache_layers();
  void rebuild_dense_cpu_fits();
  // prices_ for the lowered plans at a context of `context` tokens, none priced yet, and what the calibration's scratch
  // sequence must leave the device.
  void begin_round_prices(int context);
  bool round_refused(int rc, std::string* err);
  size_t plain_round() const;  // plain decoding's round among plans_.rounds (SIZE_MAX: none)
  // The prompt the load's rounds are timed on and its prefill warm-up runs on, its last 64
  // tokens at most.
  std::vector<int32_t> calibration_prompt() const;
  // What the calibration's scratch sequence must leave the device (the memory plan's reserve), and what it lacked.
  uint64_t scratch_keep_ = 0, scratch_short_ = 0;

  EngineOptions opt_;
  ModelFile file_;
  Tokenizer tok_;
  ChatTemplate chat_;
  std::shared_ptr<const ThinkingBudget::Refusals> thinking_refusals_[2];  // without calls, with
  std::unique_ptr<os::DynLib> lib_;
  const flyx_backend_api* api_ = nullptr;
  std::string backend_name_;
  flyx_device_info device_{};
  std::unique_ptr<interfaces::Model> model_;          // the file as blocks, with the drafters in use
  flyx_bmodel* bm_ = nullptr;
  mutable const flyx_bmodel* cached_prefill_launch_bm_ = nullptr;
  mutable int cached_prefill_launch_rows_ = 0;
  // The kept rows of taps one read of the drafter's waiting context weights serves (flyx_backend_abilities::
  // context_read_rows; 0: the backend keeps none, every round runs the step).
  int context_read_rows_ = 0;
  // The rows of a head a drafter's pick scores for each row it drafts (flyx_backend_abilities, 0: the whole head).
  int draft_pick_rows_ = 0;
  int prefill_align_ = 1, prefill_chunk_ = 1024;
  int unmerged_chunk_ = 0;  // The load's own chunk while a request's wider one is lowered (prefill_base()).
  int compute_unified_decode_round_width() const;
  int compute_sequential_draft_steps() const;
  uint64_t compute_decode_pool_fragment_room() const;
  void bump_decode_state_epoch() const { decode_state_epoch_.fetch_add(1, std::memory_order_release); }
  void note_generation(int by) const {
    generations_.fetch_add(by);
    generation_epoch_.fetch_add(1);
    bump_decode_state_epoch();
  }
  plan::Plans plans_;
  // weigh_draft_layout's, a load's (close_model resets them): the share the decode layouts are solved for (written
  // at load, by weigh_draft_layout and on a move of the sessions' layout under resource_plan_mu(), read by any work
  // batch), whether the two layouts differ (else the share stays 1) and each one's round prices (a session's round,
  // the controller's), the prices its rate is weighed by (a round of the `sessions` decoding together it was priced
  // for, decode_sessions_, who share a launch where its rounds do) and its move to the other (plan::layout_move_ms),
  // [0] in host memory and [1] held, what the load's decode solve took (a move solves the other layout), and the
  // rental between them.  The layout the load did not enter keeps the plan it was solved as until the one entered is
  // published, which prices it again beside that one and drops it (seed_unified_round_costs).  Each keeps what the
  // replies decoded in it took against its prices (`times`), from its solve on.
  struct DraftLayout {
    LayoutRoundPrices prices, together;
    int sessions = 1;
    double move_ms = 0.0;
    plan::UnifiedPlan plan;  // (the layout not entered's, until it is priced)
    plan::LayoutTimes times;
  };
  // `d`'s prices of decode layout `plan` (DraftLayout): `one` where a session's round is priced already.
  void price_draft_layout(DraftLayout& d, const plan::UnifiedPlan& plan, const interfaces::ResourceManifest& manifest,
                          int context, const std::vector<int>& cache_layers,
                          const LayoutRoundPrices* one = nullptr) const;
  // The tokens a millisecond of all the sessions `d` was priced for, decoding `mix` in it.
  double draft_layout_rate(const DraftLayout& d, const plan::DecodedMix& mix) const;
  std::atomic<double> draft_share_{1.0};
  bool draft_layouts_apart_ = false;
  DraftLayout draft_layouts_[2];
  double layout_solve_ms_ = 0.0;
  plan::LayoutRental draft_rental_;
  // weigh_decode_layouts' other rental (a load's): the sessions the decode layouts are solved and priced for (written
  // by it under resource_plan_mu(), read by any runtime snapshot), the sessions measured decoding together since its
  // last weighing (concurrency_mu_), and the rental between the layout solved for the one and for the other.
  std::atomic<int> decode_sessions_{1};
  // The bound decode layout's round graphs (FLYX_ROUND_GRAPHS_*: both before one is bound) and the sessions' graph room
  // its weights took (PlanAllocator's on_decode_bound), and of each kind the most sessions leased while a layout whose
  // rounds capture graphs of it was bound: each may have taken that kind's whole room, which the driver keeps for later
  // graphs once they go.
  std::atomic<uint32_t> bound_round_graphs_{FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH};
  std::atomic<uint64_t> bound_lent_graph_bytes_{0};
  std::atomic<int> graph_own_sessions_most_{0}, graph_batch_sessions_most_{0};
  void note_decode_bound(uint32_t round_graphs, uint64_t lent_graph_bytes);
  void note_graph_sessions();  // after a capturing layout's publish, or a lease under one
  // The sessions' room for round graphs a decode solve may lend (RuntimeStateSnapshot::graph_room), for `sessions`
  // sessions or the committed ones, whichever are more.
  plan::RuntimeStateSnapshot::GraphRoom graph_room_state(size_t sessions) const;
  std::mutex concurrency_mu_;
  plan::DecodeConcurrency concurrency_;
  plan::LayoutRental sessions_rental_;
  mutable std::mutex decoded_mu_;
  mutable plan::DecodedMix decoded_;  // what the generations decoded since weigh_decode_layouts last weighed
  mutable plan::DecodedMix timed_;    // of that, what generations decoded alone in one layout (DecodedMix::ms)
  mutable double generation_tokens_ = 0.0;  // the tokens the load's generations decoded, and how many generations
  mutable int generations_decoded_ = 0;
  std::atomic<uint64_t> round_prices_epoch_{0};
  std::string drafter_ = "none";            // drafter(): the model's drafters whose rounds the plans have
  std::string active_draft_weights_;        // effective drafter weights precision (nvfp4/q8/exact, or empty)
  exec::PlacementOptions placement_;        // the backend options the planner follows
  // RuntimeStateSnapshot::expert_cache: the backend's flyx_expert_cache_stats::enabled, and once the experts are packed,
  // whether it names a layer (expert_cache_layers_).
  bool expert_cache_ = false;
  std::vector<int> expert_cache_layers_;
  std::vector<plan::DenseCpuFit> dense_cpu_fits_;
  // Physical layer -> the bytes of its placed dense object the CPU's MLP reads in place (place_weights' report; empty
  // before it).
  std::unordered_map<int, uint64_t> packed_cpu_mlp_bytes_;
  std::unordered_map<int, uint64_t> packed_lead_bytes_;  // flyx_res_layout::out_object_lead_bytes, by physical layer
  // What the lowered decode rounds and their pool take (compute_*), for the plans solved while they stay lowered.
  struct DecodeShape {
    int round_width = 0;
    int lookup_width = 0;  // the drafts of the widest lookup round a launch holds (0: the engine looks none up)
    // The steps a round of a drafter that drafts a step at a time runs: the widest such drafter's own expected
    // drafts (WorkBatch::draft_steps), never a block drafter's beside it.
    int sequential_draft_steps = 0;
    int widest_round_rows = 0;
    uint64_t pool_fragment_room = 0;
  } decode_shape_;
  mutable std::atomic<uint64_t> decode_state_epoch_{1};
  exec::RoundPrices prices_;                 // each round plan's cost, as priced at load and as learned
  mutable std::atomic<int> generations_{0};  // generations(), generation_epoch()
  mutable std::atomic<uint64_t> generation_epoch_{0};
  std::vector<int32_t> eos_;
  int model_max_new_ = 0;  // the model file's own (default_max_new_tokens)
  // The logits a grammar masks, read before the load builds the grammar beside --auto's setups, which swap model_.
  int grammar_vocab_ = 0;
  std::unique_ptr<Grammar> grammar_;
  std::mutex grammar_mu_;
  mutable vision::VisionCache vision_cache_;
  // Resolved once after model defaults, before backend open (kv_read_config.h).
  exec::KvReadConfig kv_config_;
  // The rows every session keeps room for prompt passes on its bound decode layout (flyx_seq_layout::bound_pass_rows),
  // whose routed groups the decode plans' pageable expert stage covers (WorkBatch::bound_pass_rows): the options' from
  // the load's start, settled by keep_bound_pass_rows (a priced width, or none where the backend keeps no room); every
  // context keeps it.
  int bound_pass_rows_ = 0;
  ResourceLedger ledger_;
  plan::Budget budget_;                     // leases from ledger_
  int wanted_ctx_ = 0;                      // the context before the budget fitted it
  plan::SessionPlan full_session_;
  uint64_t session_bill_epoch_ = 0;
  // The QSA sink past which the automatic store rounds wherever a session keeps positions in host memory
  // (qsa_auto_rounding_sink; 0: it never rounds here, or the options fix the store or its hosting).  qsa_rounds reads
  // it so a layout change (plan_for_capacity, a request plan's placement) never changes the store's arithmetic.
  int qsa_auto_rounded_sink_ = 0;
  // The options the model was opened with (their text apart: `options` is null here).
  flyx_open_options loaded_open_{};
  std::string loaded_open_text_;
  bool qsa_rounds(const flyx_seq_layout& l) const {
    return qsa_auto_rounded_sink_ > 0 && l.max_ctx > qsa_auto_rounded_sink_ && l.device_positions < l.max_ctx;
  }
  ResourceLedger host_ledger_;
  ResourceLedger pageable_ledger_;  // the pageable subset of each host lease
  uint64_t host_pageable_budget_ = 0;
  friend class Session;
  // Serializes session sizing and reservation with replanning and request admission. A move can
  // reenter it to attach the replacement sequence. Pending allocations keep their width after reserving.
  mutable std::recursive_mutex session_mu_;
  // The load's session limit, the sessions made and being made, and their bills (taken after session_mu_, or without).
  mutable exec::CommittedSessions sessions_;
  // Probe the common layout once. Capacity planning includes peak non-manifest demand once.
  bool probe_session_bills(const flyx_seq_layout& layout, exec::CommittedSessionBills* out, std::string* err,
                           bool at_capacity = false) const;
  // What the committed sessions take of `live` and whether they fit, by the load's reserve and the pool's fragment room.
  exec::CommittedRoom committed_room_at(const flyx_memory_info& live, const exec::CommittedSessionBills& bills,
                                        const exec::SessionCounts& counts) const;
  void invalidate_session_bills() const;
  std::atomic<uint64_t> host_mapped_{0};
  uint64_t host_weight_bytes_ = 0;  // host_weight_bytes()
  LoadReads::Record load_reads_;    // load_reads()
  exec::HostKeepMonitor host_keep_{host_ledger_};
  // Backend-measured per-granule VMM costs and active ObjectClass bitmask, as the load's phases 3 and 2 reported them.
  std::optional<plan::VmmCostModel> resource_vmm_cost_;
  uint32_t resource_active_classes_mask_ = ~0u;
  std::optional<plan::HandPlan> hand_plan_;
  plan::KeySet session_pinned_keys_;
  plan::KeySet decode_off_gpu_keys_;
  // ABI 109: exact backend-packed weight object sizes reported by the load's phases 3 and 2,
  // keyed by ResourceObject::key so UnifiedPlanner / Walk / StreamArena match CUDA K-quant/IQ/bf16 packing.
  std::unordered_map<uint64_t, uint64_t> backend_weight_bytes_by_key_;
  // The backend's prefill workspace floors by (rows, enclosing rows, step kind): pure host answers from what the load
  // settled, asked once a load (build_adjusted_manifest).
  mutable std::mutex workspace_floors_mu_;
  mutable std::map<std::tuple<int32_t, int32_t, int32_t>, uint64_t> workspace_floors_;
  bool decode_layout_published_ = false;  // has_paged_resource_plan
  mutable std::recursive_mutex resource_plan_mu_;
  int active_resource_phase_ = -1;

  // Unified 2D offload planner + exact step work + compiled PlanAllocator.
  plan::HardwareSpeeds hardware_speeds_;
  std::shared_ptr<const plan::ExactStepWorkModel> step_work_model_;
  plan::SpeedFeedbackQueue speed_feedback_;
  plan::ExpertHeatTable expert_heat_;
  exec::PublishOverhead publish_overhead_;  // every request's loop learns a swap's price from the ones before it
  plan::PromptTouchTable prompt_touch_;  // what prompt manifests bill their passes' expert reads at
  std::map<int, int> phys_to_first_visit_;
  std::map<int, int> phys_expert_count_;
  plan::RouterHits read_router_hits(bool commit);
  plan::RouterHits last_router_hits_by_phys_;
  plan::UnifiedPlanner unified_planner_;
  exec::PlanAllocator plan_allocator_;
  std::map<std::tuple<int, int, int>, flyx_plan*> unified_prefill_plans_;
  // A temporary prefill plan of `width` rows in `order` (sub-passes of `sub_rows`), lowered only where the backend's
  // workspace quote for it fits the device's room now; false with *err otherwise.
  bool lower_temporary_prefill(int width, interfaces::PrefillOrder order, int sub_rows, flyx_plan** out,
                               std::string* err, bool* oom = nullptr);
  mutable std::vector<flyx_node> prefill_nodes_;  // the model's prefill program the temporary plans lower (prefill_program)
  uint64_t unified_prefill_plan_ws_bytes_ = 0;
  std::optional<plan::PrefillBudgets> steady_decode_budgets_;
  static constexpr double kFollowShare = 1e-3;
  // follow_device_memory: when to read the device's memory next (os::now_ms), never without a budget to follow it.
  std::atomic<double> follow_at_ms_{HUGE_VAL};
  std::atomic<bool> device_budget_moved_{false};
  void forget_decode_budgets();  // steady_decode_budgets_ and what follows it: a load begins, or a model closes
  std::optional<uint64_t> decode_pool_fragment_room_override_;
  bool unified_manifest_ready_ = false;
  bool unified_manifest_load_ = false;  // unified_manifest_load()
  plan::SetupQuote load_quote_;  // what the setup being opened does on this machine, for plan::SetupSearch::take
  // The load's immutable K/V geometry snapshot (refresh_load_kv_geometry): what build_adjusted_manifest gives a request
  // that names no geometry.  Dropped whenever the backend model is closed (close_model).
  LoadKvGeometry load_kv_geometry_;
};

// Registers a backend linked directly into the executable (used by standalone single-file builds).
// Looked up before dynamic libraries unless --backend-dir / FLYX_BACKEND_DIR is explicitly set.
void register_builtin_backend(const char* name, flyx_backend_entry_fn entry);

std::string fit_refusal_reason(const std::string& resource, const std::string& detail);

}  // namespace flyx
