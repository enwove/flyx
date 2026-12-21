// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Engine: one loaded model (its file, backend, plans, speculation cost table
// and device memory account).  Sessions are core/session/session.h.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "core/exec/execution_loop.h"
#include "core/exec/kv_read_config.h"
#include "core/exec/plan_allocator.h"
#include "core/exec/seq_geometry.h"
#include "core/exec/telemetry.h"
#include "core/exec/thinking_budget.h"
#include "core/grammar/grammar.h"
#include "core/interfaces/model.h"
#include "core/modelfile/load_reads.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/budget.h"
#include "core/plan/expert_heat.h"
#include "core/plan/plans.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/step_work.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"
#include "core/os/os.h"
#include "core/render/chat.h"
#include "core/speculation/calibrate.h"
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
  bool ctx_max = false;
  std::string backend;       // empty = auto
  std::string backend_dir;   // empty = next to the executable
  bool speculative = true;
  // interfaces::kDrafterModes ("mtp" | "dflash2" | "dflash" | "dspark" | "dspine" | "eagle4" | "all" | "none") |
  // empty = the drafter files' drafters and the model file's MTP layer, else its block drafter (models/model.h:
  // choose_drafters).  With several, the drafter is chosen every round.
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
  // Target K/V cache: FLYX_KV_FP8 (e4m3, a scale per position and head: half the memory and attention reads),
  // FLYX_KV_NVFP4 (4-bit K/V: E2M1 codes, an E4M3 scale per 16 values, a float row factor per head),
  // FLYX_KV_16 (binary16, llama.cpp's), or FLYX_KV_DEFAULT: resolved from interfaces::Model::default_kv_format()
  // (NVFP4 on Muse Glimmer global layers, FP8 on other architectures with FP8 K/V kernels, binary16 on Gemma 4).
  // The default is a preference: where the backend refuses it for the model's shapes or options (a plain -1 from
  // open), the load cascades nvfp4 -> fp8 -> binary16 and leaves the accepted format here, while an explicit
  // FLYX_KV_FP8 or FLYX_KV_NVFP4 refuses the load.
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
  int gpu_experts = -1;  // resident routed experts per layer (-1: elastic placement)
  int gpu_layers = -1;   // resident target layers (-1: elastic placement)
  // Whether an elastic load fits expert residency and session K/V together ("auto", "on", "off"; empty = "auto").
  // "auto" and "off" keep the elastic fit's split (and AUTO's switch); "on" asks for the retired joint fit and is refused.
  std::string joint_fit;
  // Per-request expert residency and session-placement switching ("auto", "on", "off"; empty = "auto").
  // "auto" and "on" switch at request boundaries where applicable; "off" keeps the load's plan throughout.
  std::string plan_switch;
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
  bool chat_native_given = false;
  bool prepare_reply_vocab = false;  // prepare the grammar's vocabulary alongside the model upload
  // Drafts looked up in the sequence itself when the text just written
  // appeared before, verified 15 at a time with no drafter run;
  // FLYX_LOOKUP=0 turns it off.  The output is the same either way.
  bool lookup = true;
  bool lookup_given = false;
  // Rounds whose drafter drafts a tree of drafts (FLYX_DRAFT_TREE; DFlash2's and DSpark's candidates, best first by
  // their calibrated edge probabilities) besides its chains, the controller choosing among all of them by measured cost
  // and acceptance; with a pinned width, the drafter's tree of that many drafts in place of its chain.  FLYX_DRAFT_TREES
  // says too.  Not given: on where the model's drafter takes them by default and no width is pinned
  // (Model::draft_trees_by_default: DFlash2, DSpark and EAGLE-4 on attention-only targets, EAGLE-4 beside a gated
  // delta net too) and the device holds every weight beside them (plan::keeps_draft_trees: else chains, the load opened
  // again without them).  The output is the same either way.
  bool draft_trees = false;
  bool draft_trees_given = false;
  // Intra-round confidence optimal stopping on drafters that support adaptive plans; FLYX_ADAPTIVE=0 turns it off.
  bool adaptive = true;
  bool adaptive_given = false;
  // The rounds' costs learned from the rounds read (RoundCosts), the load's timings their start; off: the load's
  // timings throughout.  FLYX_LEARN_COSTS=0 turns it off.  The output is the same either way.
  bool learn_costs = true;
  bool learn_costs_given = false;
  // Reject retired live planning and calibration requests before opening the model.
  bool plan_live = false;
  std::string plan_calibration;  // a per-machine calibration file of the retired chooser; "" none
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
  // Optional authorization predicate evaluated BEFORE opening or inspecting derived files (split GGUF shards,
  // PEFT adapter files, drafter directory configs/safetensors). Empty: unrestricted.
  PathAllowFn allow_path;
  // Retired plan trace (--plan-trace): a non-empty path refuses the load (flyx solve-plan -v shows placement).
  std::string plan_trace_path;
  // Hand-written JSON plan file (--resource-plan-file FILE, tools/plans/README.md): the shape, per-object
  // placement and pull-ahead the resource walk runs. Empty: floor_plan(). A file that does not fit, or whose
  // shape a request does not run, is refused (see publish_load_resource_manifest).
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
// The backend options of the unified load's opens: `options`, plus expert_load_caches=0 for the CUDA backend on the
// unified manifest load, whose first published resource plan migrates every mapped expert layer into the paged runtime
// and so frees load-time host copies of the device-resident expert pages unread (backends/cuda: cache_movable_pages,
// migrate_weights).  An expert_load_caches the options already give is kept; any other backend or load is unchanged.
// The backend library `o` asks for (else the first of cuda, cpu_ref that loads) and the device it found.  *lib must
// stay loaded while *api is used.
bool open_backend(const EngineOptions& o, std::unique_ptr<os::DynLib>* lib, const flyx_backend_api** api,
                  flyx_device_info* info, std::string* err);
// The device a model would run on, before one is named (flyx serve: which files fit).  The library stays loaded for
// the process: an engine opening it later shares it.
bool probe_device(const EngineOptions& o, std::string* backend, flyx_device_info* info, std::string* err);

namespace exec {

// Fixed bytes outside the shared pool, per committed session. The unified path fills both
// positions from one dry build. Separate first/additional prices remain for legacy layouts.
struct CommittedSessionBills {
  bool known = false;        // the backend sized both (else nothing is pending: no bill is read as 0 bytes taken)
  bool from_live = false;    // OWNER or OFF refused: both from the layout as given (FLYX_PAGED_KV_LIVE, as before)
  uint64_t first_device = 0, additional_device = 0;
  uint64_t first_pinned = 0, additional_pinned = 0;        // page-locked host bytes (flyx_seq_size::pinned)
  uint64_t first_host = 0, additional_host = 0;            // all host bytes (flyx_seq_size::host)
  uint64_t first_unmapped = 0, additional_unmapped = 0;    // host less host_mapped: the pageable ledger's part
};
CommittedSessionBills committed_session_bills(const flyx_seq_size& owner, const flyx_seq_size& off);

// The committed sessions and what holds them now.  `leased` is the device ledger's session leases (one per Session
// from reserve_session until its leases go back: made, or between its lease and the end of its build); `in_flight` is
// Engine::session_allocations_ (a Session counts one from its lease until its build made the sequence, or until the
// lease went back where none was made).  Engine::reserve_session takes the lease and counts it in flight in one step
// under Engine::session_counts_mu_, and session_counts() reads both under it, so every lease read is either made or
// counted in flight.  What changes outside that lock only lowers what counts as made: a refused build gives its lease
// back before its count drops, and a build that made its sequence drops its count after noting its owner.
struct SessionCounts {
  int committed = 1;     // N = max(1, the load's session limit)
  int leased = 0;
  int in_flight = 0;
  int paged_owners = 0;  // made sequences holding the paged K/V slots (Engine::note_paged_owner)
};
// Sessions a live figure (the device's free memory, the process's pinned usage, the RAM available) already holds:
// leased less in flight (never a session leased or in flight taken as made).  A live figure read after the counts holds
// each of them.  The one moment it counts one made that is not: a Session frees its sequence before its leases go back.
int sessions_in_live_free(const SessionCounts& c);

// What the committed sessions still take on each tier: N = max(1, committed), `counted` of them already in the
// figure the bytes are taken from (plan::pending_session_bytes per tier), all at Bn once an owner holds the slots.
struct PendingSessions {
  int sessions = 0;  // N - counted, at least 0
  bool owner_taken = false;
  uint64_t device = 0, pinned = 0, host = 0, unmapped = 0;
};
PendingSessions pending_sessions(const CommittedSessionBills& bills, int committed, int counted, bool owner_taken);

// The device bytes kept free under the sessions: --vram-reserve, the live allocator floor and the device's floor as
// one bound (their larger, never a sum), through plan::paged_prefill_device_reserve.
uint64_t session_device_reserve(uint64_t total, bool gpu_paged, int64_t user_reserve, uint64_t live_floor,
                                uint64_t device_floor, uint64_t granularity);

// The end of a unified load: its committed sessions against one live report (`in`: total, free, reserve, leased; the
// bills and sessions are filled here from `bills` and `counts`, the sessions already in `free` not taken again).
struct CommittedRoom {
  plan::SessionRoomInputs in;  // as passed to plan::session_room
  plan::SessionRoom room;
  PendingSessions pending;     // the live tiers' pending sessions (device, pinned)
  uint64_t need = 0;           // pending.device: room.need where any session is pending, else 0
  uint64_t shortfall = 0;      // need past room.room (0 where unknown)
  bool fits() const { return shortfall == 0; }
};
CommittedRoom committed_session_room(plan::SessionRoomInputs in, const CommittedSessionBills& bills,
                                     const SessionCounts& counts);

}  // namespace exec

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
  // Whether the device's context failed (the backend answers FLYX_ERR_DEVICE from then on, memory() among its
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
  // tree when round_trees()[i], and costs round_ms()[i] at a context of round_ms_at() tokens and
  // round_ms_per_token()[i] more for every token past it (0 at load, a round costing the same at any context: RoundCosts
  // learns more); round_name(i) says so ("mtp 3", "0", "dflash2 tree 11").  round_trunks()[i]: a tree's longest trunk,
  // the most of its first drafts that can be the drafter's chain (one pass of its block; EAGLE-4's static trunk of
  // FLYX_SEQUENTIAL_TRUNK); each round's own is tree_chain_rows of its result; 0 for a chain.
  const std::vector<int>& widths() const { return plans_.widths; }
  const std::vector<int>& round_drafters() const { return plans_.drafters; }
  const std::vector<bool>& round_trees() const { return plans_.drafter_trees; }
  const std::vector<int>& round_trunks() const { return round_trunks_; }
  // Whether drafter d drafts tree rounds (round_trees: one of its rounds is a tree).
  bool drafts_trees(int d) const {
    for (size_t i = 0; i < plans_.drafters.size(); ++i)
      if (plans_.drafters[i] == d && plans_.drafter_trees[i]) return true;
    return false;
  }
  const std::vector<double>& round_ms() const { return round_ms_; }
  const std::vector<double>& round_ms_per_token() const { return round_ms_per_token_; }
  int round_ms_at() const { return round_ms_at_; }
  // What this engine's sessions' trees gave a round beyond their trunks, their drafters' acceptance by position and
  // their lookup rounds': the means a session's estimates of them start from (SharedTokens, SpecController).
  SharedTokens* round_tokens() const { return &round_tokens_; }
  // What this engine's sessions' verified rounds taught each drafter's trees to rate their edges by (TreeCalibration:
  // a tree round launches with it, flyx_gen_params::tree_calibration).
  TreeCalibration* tree_calibration() const { return &tree_calibration_; }
  // What the rounds and the lookup rounds cost at a context, learned from the rounds this engine's sessions read
  // (RoundCosts: round_ms() and lookup_ms() their start); null where EngineOptions::learn_costs is off, or with one
  // plan and no lookup rounds (no costs choose among them: round_ms() is no timing).
  RoundCosts* round_costs() const { return opt_.learn_costs && costs_chosen_ ? &round_costs_ : nullptr; }
  RoundCosts* lookup_costs() const { return opt_.learn_costs && costs_chosen_ ? &lookup_costs_ : nullptr; }
  // Whether the chooser has a cost for every round it may pick: one round (nothing to choose), or every round plan
  // timed at load (time_load_rounds) with costs chosen.  A chooser over untimed rounds would compare stand-ins.
  bool round_costs_timed() const {
    if (plans_.widths.size() <= 1 && plans_.given.empty()) return true;
    return costs_chosen_ && round_timed_.size() == plans_.widths.size() &&
           std::all_of(round_timed_.begin(), round_timed_.end(), [](bool timed) { return timed; });
  }
  // The generations under way on this engine's sessions (Generation's lifetime, any thread: sessions may generate at
  // once through the C API), and a count of their beginnings and ends: a round's cost is learned only where its
  // generation was the only one from its launch to its read.
  void generation_began() const {
    std::lock_guard lock(generations_mu_);
    generations_.fetch_add(1);
    generation_epoch_.fetch_add(1);
    bump_decode_state_epoch();
  }
  void generation_ended() const {
    std::lock_guard lock(generations_mu_);
    generations_.fetch_sub(1);
    generation_epoch_.fetch_add(1);
    bump_decode_state_epoch();
  }
  // Runs f where the caller's generation is the engine's only one, and no other begins until f returns (one that
  // begins on another thread waits for it). Skip f when another generation is active.
  template <class F>
  bool while_sole_generation(F&& f) const {
    std::lock_guard lock(generations_mu_);
    if (generations_.load() != 1) return false;
    f();
    return true;
  }
  int generations() const { return generations_.load(); }
  uint64_t generation_epoch() const { return generation_epoch_.load(); }
  std::string round_name(size_t i) const;
  // The round plans the load lowered: handles only, no resource-plan side effect.  A round launches under its
  // session's decode home, which the caller publishes first (Generation::ensure_decode_home and its launch's
  // prepare_decode_launch, a Scheduler batch through Generation::ensure_decode_home, or publish_session_decode_home
  // outside a request).
  flyx_plan* round_plan(size_t i) const { return plans_.rounds[i]; }
  // Rounds whose drafts the engine gives (EngineOptions::lookup): no drafter runs.
  const std::vector<int>& lookup_widths() const { return plans_.given_widths; }
  const std::vector<double>& lookup_ms() const { return lookup_ms_; }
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
    cached_decode_round_width_ = compute_unified_decode_round_width();
  }
  // Prefill passes reproduce a longer pass bit for bit when they start at a multiple of this.
  int prefill_align() const { return prefill_align_; }
  // Rows per prefill pass: the option, as a multiple of prefill_align().
  int prefill_chunk() const { return prefill_chunk_; }
  // Bench applies a width to a single sequential request. Restore the previous width even if lowering fails.
  bool apply_per_request_prefill_chunk(int rows, std::string* err);
  bool restore_prefill_chunk(int saved_rows, std::string* err);
  // The load's own pass size, of which wider passes join whole ones (prefill_end): where a prompt's passes end in a
  // pass of a round's rows or fewer (a round's bits, numerics.md: K) goes by it, whatever width the passes join to.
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
  // Where a pass from `pos` ends: at most `most` rows (0: prefill_chunk()), whole passes of prefill_base() joined.
  int prefill_end(int pos, int tokens, int next_cut, int most = 0) const;
  // What `s`'s own state lets one prefill pass take (flyx_seq_limits: CUDA's pageable K/V rings bound its rows, its
  // window rings how far a pass runs past the snapshot it keeps); INT32_MAX each where the backend reports none, the
  // session's own passes (Session::pass_rows) each where it fails to.
  flyx_seq_limits pass_limits(Session& s, int prompt_end = 0) const;
  // The prefill plan, pass width and pass ends `s` runs off the unified loop (a backend without resource plans): the
  // load's plan at the session's own pass rows.
  flyx_plan* active_prefill_plan(const Session& s) const;
  int active_prefill_chunk(const Session& s) const;
  int active_prefill_end(const Session& s, int pos, int tokens, int next_cut) const;
  // ABI 100: reserve ObjectTable fixed VAs + probe VMM costs before load calibration rounds run (phase 3, zero
  // physical prewarm and no weight migration), then validate --resource-plan and publish initial decode residency.
  // `layout` (reserve): the layout the load opens its sessions with, for the K/V geometry the manifests are sized
  // from (refresh_load_kv_geometry); null: the layout last asked, else budget_.layout.  The publish asks on
  // budget_.layout.
  bool reserve_load_resource_vas(std::string* err = nullptr, int ctx_override = 0,
                                 const flyx_seq_layout* layout = nullptr);
  // pack_reads (ABI 114): the reads of the file the open was given, for the phase-2 publish's packing of the experts
  // that open deferred (calibrate_after_pack alone); valid for the call.
  bool publish_load_resource_manifest(std::string* err = nullptr, bool publish_initial_decode = true,
                                      bool calibrate_after_pack = false,
                                      const flyx_file_reads* pack_reads = nullptr);
  // The primary session's K/V geometry for the load's manifests (ABI 113 seq_kv_geometry, core/exec/seq_geometry.h):
  // on the unified manifest load alone, asked under FLYX_PAGED_KV_OWNER on `layout` (null: as reserve's) and kept as
  // load_kv_geometry_, asked again only when the layout or the backend model changed.  Any other load asks nothing and
  // keeps no snapshot (its manifests keep the static sizing).  false: *err says why; nothing may be reserved or
  // published from a manifest without it.
  bool refresh_load_kv_geometry(const flyx_seq_layout* layout, std::string* err);
  // The load solved a decode layout and published it (the paged weights path).
  bool has_paged_resource_plan() const { return decode_layout_published_; }
  std::recursive_mutex& resource_plan_mu() const { return resource_plan_mu_; }
  // The phase of the resource plan just published (0 prefill, 1 decode); set at every publish through the loop.
  void note_resource_phase(int phase);

  // Unified execution loop entry points (core/exec/execution_loop.h):
  // Single path combining ModelTree::bind_session -> UnifiedPlanner -> PlanAllocator -> StepExecutor / CUDA Graph.
  bool unified_loop_available() const;
  // The load took the unified manifest route (unified_manifest_load_): its manifests are sized from the primary
  // session's K/V geometry, the only load whose sessions carry a bound K/V geometry.  Any other load keeps the
  // static sizing, even where the unified loop runs on it (the CPU reference backend's loads among them).
  bool unified_manifest_load() const { return unified_manifest_load_; }
  bool packed_experts_at_publish() const { return packed_experts_at_publish_; }
  exec::LoopContext make_unified_loop_context(uint64_t session_id = 0, int64_t prefill_end = 0);
  interfaces::ResourceManifest build_adjusted_manifest(const interfaces::ManifestRequest& req) const;
  bool record_backend_object_bytes(const plan::FlatResourcePlan& flat, const std::vector<uint64_t>& actual_bytes);
  bool uses_kv_indexer() const { return kv_config_.indexer.has_value(); }
  // The room a decode pool may take past what its plan packs (plan::decode_pool_fragment_bytes over the model's routed
  // blocks), for the expert swaps that trade it; 0 for a model without routed experts.  Neither the steady decode
  // budget nor the sessions' room counts it.
  uint64_t decode_pool_fragment_room() const;
  int unified_decode_round_width() const;
  int default_expert_group_size() const;
  plan::WorkBatch make_unified_work_batch(int rows, int64_t pos_begin, bool is_decode_round,
                                          uint64_t session_id = 0) const;
  flyx_plan* acquire_unified_prefill_plan(const plan::HandPlanShape& shape, std::string* err = nullptr);
  void release_unified_prefill_plans();
  const plan::ExactStepWorkModel* step_work_model() const { return step_work_model_.get(); }
  exec::DecodeRoutes sample_decode_routes(int rounds);
  bool ingest_router_hits(bool is_decode, bool mid_decode = false);
  void clear_active_decode_heat();
  const exec::PlanAllocator& plan_allocator() const { return plan_allocator_; }
  void clear_unified_runtime();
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
  // A session of `layout` with its bill (seq_size): another placement of the same caches for Session::relayout,
  // whose snapshots load across placements only.  So `layout` keeps the loaded sessions' method, its argument and
  // their literal AUTO switch; false with *err where it does not or the backend refuses it.
  bool session_plan(const flyx_seq_layout& layout, plan::SessionPlan* out, std::string* err) const;
  bool reserve_session(const plan::SessionPlan& plan, Lease* gpu, Lease* host, Lease* pageable, std::string* err);
  // Count live sessions with paged state from successful creation through completed teardown.
  void note_paged_owner(bool live);
  int paged_owners() const { return paged_owners_.load(std::memory_order_acquire); }
  // The committed sessions and what holds them now (exec::SessionCounts): never waits on session_mu_, so a solve under
  // resource_plan_mu_ (prefill_budgets) reads them while an admission holding session_mu_ waits for that lock.
  exec::SessionCounts session_counts() const;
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
  plan::HostKeepProfile host_keep_profile() const {
    std::lock_guard<std::mutex> lock(host_keep_mu_);
    return host_keep_profile_;
  }
  const std::string& host_keep_key() const { return host_keep_key_; }
  std::optional<os::HostMemory> begin_host_keep_measure(const plan::SessionPlan& plan);
  void observe_session_alloc(const plan::SessionPlan& plan, const os::HostMemory& before);
  void observe_first_request(uint64_t snapshot_reserved = 0);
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
  struct LoadResources;
  bool read_hand_plan(std::string* err);
  bool build_load_resources(int context, const flyx_seq_layout* layout, const char* phase,
                            LoadResources& out, std::string* err);
  // The sessions' room after the shared workspace changed with the prefill passes (set_pass_rows): the room at load
  // less the weights' and the workspace's leases.
  void plan_update_session_room();
  // Prefill passes of `rows` rows from now on (whole passes of the load's joined: the same bits), the shared buffers
  // and the workspace's lease following: lowered wider first (the buffers grow), or after the wider plan went (they
  // shrink, over VMM).  Only while no request runs (a request's plan, plan_move).  False with *err: the passes as
  // they were.
  bool set_pass_rows(int rows, std::string* err);
  std::map<int, uint64_t> workspace_at_;  // the workspace measured with prefill passes of so many rows
  mutable std::mutex plan_mu_;  // load_pass_rows_ and room_at_load_
  int load_pass_rows_ = 0;      // the prefill passes' rows the load lowered (set_pass_rows' base grid)
  uint64_t room_at_load_ = 0;   // the sessions' room at load (plan_update_session_room)

  // What qsa_auto_rounded_sink_ holds for a load of `target` opened with `opened` (its K/V precision among them) and
  // `backend_options` at context `ctx`: the first QSA sink where the backend's automatic store rounds the positions it
  // keeps in host memory, else 0.
  int qsa_auto_rounding_sink(const flyx_model_desc& target, flyx_open_options opened,
                             const std::string& backend_options, int ctx) const;
  // The process's page-locked memory and its cap (flyx_backend_api::host_pinned; cap 0: nothing caps it).  false: not
  // known (the backend failed to tell).
  bool host_pinned(uint64_t* usage, uint64_t* cap) const;
  void initialize_load_prices();
  flyx_seq_size loaded_session_size(flyx_seq_size size, int ctx) const;
  bool fit_load_context(const flyx_memory_info& memory, std::string* err);
  bool check_shared_kv_fit(int end, const Session* reuse, const std::vector<KvForecast>& running,
                           KvForecast* incoming, const plan::SessionPlan* requested,
                           plan::CtxLimit* limit_out = nullptr,
                           std::string* why_out = nullptr, bool* fatal_out = nullptr,
                           const SessionChange& change = {});
  bool reconcile_post_publish_context(int initial_copy_host, std::string* err);
  // Sole load path after file and model discovery. Host weights are ready at open. CUDA
  // opens a metadata-only backend skeleton (zero target weight I/O, zero LayerRing/MappedExperts),
  // reserves VAs + probes exact packed object bytes (phase=3), probes hardware speeds, solves the initial prefill
  // placement from Tier::Disk via UnifiedPlanner, materializes all weights in a single sequential file sweep directly
  // into their final VRAM/Pinned/Pageable slabs (phase=2), seeds RoundCosts from equations, and publishes phase=0.
  bool load_unified(const std::string& clean_backend_opts, int vdev_abi, int vquant_abi,
                    int dw_abi, bool ahead_started, std::string* err);
  bool load_backend(std::string* err);
  // Times every round plan on the lowered plans (spec::time_rounds) and seeds the chooser's costs (RoundCosts): the
  // one place round_ms_, round_timed_, round_ms_per_token_ and costs_chosen_ are set, during calibration.
  bool time_load_rounds(std::string* err, const spec::CalibrationBindings* bindings = nullptr);
  bool time_bound_load_rounds(std::string* err);
  // Seeds RoundCosts directly from ExactStepWorkModel + HardwareSpeeds + solved decode layout (<1 ms, zero dummy
  // calibration passes); RoundCosts::observe() refines every round's exact latency online during real generation.
  bool seed_unified_round_costs(const plan::UnifiedPlan& decode_plan, const interfaces::ResourceManifest& manifest,
                                std::string* err);
  void refresh_cold_layer_caps();
  void rebuild_dense_cpu_fits();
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
  int prefill_align_ = 1, prefill_chunk_ = 1024;
  bool has_full_width_sample_ = true;
  int unmerged_chunk_ = 0;  // The load's own chunk where wider passes join it (prefill_base()).
  int compute_unified_decode_round_width() const;
  uint64_t compute_decode_pool_fragment_room() const;
  void bump_decode_state_epoch() const { decode_state_epoch_.fetch_add(1, std::memory_order_release); }
  void reset_cached_load_options() {
    drafter_ = "none";
    cached_allow_host_compute_ = true;
    cached_force_host_compute_ = false;
    cached_disable_dense_cpu_ = false;
    cached_dense_cpu_fits_.clear();
    cached_explicit_pinned_mb_ = -1;
    cached_decode_round_width_ = 0;
    cached_widest_round_rows_ = 0;
    cached_decode_pool_fragment_room_ = 0;
  }
  plan::Plans plans_;
  std::string drafter_ = "none";            // drafter(): the model's drafters whose rounds the plans have
  std::string active_draft_weights_;        // effective drafter weights precision (nvfp4/q8/exact, or empty)
  bool cached_allow_host_compute_ = true;
  bool cached_force_host_compute_ = false;
  bool cached_disable_dense_cpu_ = false;
  std::vector<plan::DenseCpuFit> cached_dense_cpu_fits_;
  int64_t cached_explicit_pinned_mb_ = -1;
  int cached_decode_round_width_ = 0;
  int cached_widest_round_rows_ = 0;
  uint64_t cached_decode_pool_fragment_room_ = 0;
  mutable std::atomic<uint64_t> decode_state_epoch_{1};
  std::vector<double> round_ms_;            // measured cost of each round plan (core/speculation)
  std::vector<bool> round_timed_;           // ... whether each was timed (not time_rounds' 1.0 stand-in)
  std::vector<double> lookup_ms_;           // measured cost of each lookup plan (core/speculation)
  std::vector<double> round_ms_per_token_;  // ... more for every token of context past round_ms_at_
  mutable SharedTokens round_tokens_;
  mutable TreeCalibration tree_calibration_;
  mutable RoundCosts round_costs_, lookup_costs_;  // round_costs(), lookup_costs()
  bool costs_chosen_ = false;                       // ... learned
  mutable std::mutex generations_mu_;               // a generation's beginning and end, while_sole_generation
  mutable std::atomic<int> generations_{0};         // generations(), generation_epoch()
  mutable std::atomic<uint64_t> generation_epoch_{0};
  int round_ms_at_ = 0;
  void clear_model_placement() {
    resource_plan_bm_ = nullptr;
    active_resource_phase_ = -1;
    backend_weight_bytes_by_key_.clear();
    load_kv_geometry_.clear();  // the closed or replaced model's: a reopen asks its own
  }
  std::vector<int> round_trunks_;
  std::vector<int32_t> eos_;
  int model_max_new_ = 0;  // the model file's own (default_max_new_tokens)
  std::unique_ptr<Grammar> grammar_;
  std::mutex grammar_mu_;
  mutable vision::VisionCache vision_cache_;
  // Resolved once after model defaults, before backend open (kv_read_config.h).
  exec::KvReadConfig kv_config_;
  ResourceLedger ledger_;
  plan::Budget budget_;                     // leases from ledger_
  int wanted_ctx_ = 0;                      // the context before the budget fitted it
  plan::SessionPlan full_session_;
  uint64_t session_bill_epoch_ = 0;
  // The QSA sink past which the automatic store rounds wherever a session keeps positions in host memory
  // (qsa_auto_rounding_sink; 0: it never rounds here, or the options fix the store or its hosting).  qsa_rounds reads
  // it so a layout change (plan_for_capacity, a request plan's placement) never changes the store's arithmetic.
  int qsa_auto_rounded_sink_ = 0;
  // The open options the load's estimates took once it fitted (make_open_options; their backend options apart, the
  // pointer set where they are used): what is asked of its placement after the load (the plain-probe record's bounds).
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
  // A leaf: reserve_session's session lease and its in-flight count are taken together under it, and session_counts()
  // reads them under it.  Nothing else is locked while it is held but the ledger's own mutex.
  mutable std::mutex session_counts_mu_;
  std::atomic<int> session_allocations_{0};
  // The committed sessions' budget (exec::CommittedSessionBills): N from the load's session limit, the owners the
  // Session side notes, and B1/Bn cached per sizing.  session_bills_mu_ is a leaf: taken after session_mu_ (tried) and
  // never held while another engine lock is taken.
  int session_limit_ = 1;  // raw limit passed to Engine::load (0 = server auto concurrency)
  std::atomic<int> committed_sessions_{1};
  std::atomic<int> paged_owners_{0};
  struct SessionBillCache {
    bool valid = false;
    uint64_t epoch = 0;  // session_bill_epoch_ the bills were probed at
    exec::CommittedSessionBills bills;
  };
  mutable std::mutex session_bills_mu_;
  mutable SessionBillCache session_bills_;
  // Probe the common layout once. Capacity planning includes peak non-manifest demand once.
  bool probe_session_bills(const flyx_seq_layout& layout, exec::CommittedSessionBills* out, std::string* err,
                           bool at_capacity = false) const;
  // What the committed sessions take of `live` and whether they fit, by the load's reserve and the pool's fragment room.
  exec::CommittedRoom committed_room_at(const flyx_memory_info& live, const exec::CommittedSessionBills& bills,
                                        const exec::SessionCounts& counts) const;
  void store_session_bills(const exec::CommittedSessionBills& bills, uint64_t epoch) const;
  void invalidate_session_bills() const;
  std::atomic<uint64_t> host_mapped_{0};
  uint64_t host_weight_bytes_ = 0;  // host_weight_bytes()
  LoadReads::Record load_reads_;    // load_reads()
  mutable std::mutex host_keep_mu_;
  plan::HostKeepProfile host_keep_profile_;
  std::string host_keep_dir_, host_keep_key_;
  bool host_keep_cache_on_ = false;
  bool host_keep_cold_ = false;
  bool host_keep_session_pending_ = false;
  os::HostMemory host_keep_before_alloc_;
  uint64_t host_keep_alloc_extra_ = 0, host_keep_alloc_ppm_ = 0;
  uint64_t host_keep_planned_host_ = 0, host_keep_planned_mapped_ = 0;
  uint64_t host_keep_max_extra_ = 0;
  std::atomic<bool> host_keep_measured_{false};
  // Backend-measured per-granule VMM costs and active ObjectClass bitmask reported by set_resource_plan (ABI 100/103),
  // plus last error (F-12).
  std::optional<plan::VmmCostModel> resource_vmm_cost_;
  uint32_t resource_active_classes_mask_ = ~0u;
  std::optional<plan::HandPlan> hand_plan_;
  std::unordered_set<uint64_t> session_pinned_keys_;
  std::unordered_set<uint64_t> decode_off_gpu_keys_;
  std::unordered_set<uint64_t> session_resident_keys_;
  // ABI 109: exact backend-packed weight object sizes reported at load-time set_resource_plan (phase 2/3),
  // keyed by ResourceObject::key so UnifiedPlanner / Walk / StreamArena match CUDA K-quant/IQ/bf16 packing.
  std::unordered_map<uint64_t, uint64_t> backend_weight_bytes_by_key_;
  std::string resource_plan_error_;
  bool decode_layout_published_ = false;  // has_paged_resource_plan
  mutable std::recursive_mutex resource_plan_mu_;
  const flyx_bmodel* resource_plan_bm_ = nullptr;
  int active_resource_phase_ = -1;

  // Unified 2D offload planner + exact step work + compiled PlanAllocator.
  plan::HardwareSpeeds hardware_speeds_;
  std::shared_ptr<const plan::ExactStepWorkModel> step_work_model_;
  plan::SpeedFeedbackQueue speed_feedback_;
  plan::ExpertHeatTable expert_heat_;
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
                               std::string* err);
  mutable std::vector<flyx_node> prefill_nodes_;  // the model's prefill program the temporary plans lower (prefill_program)
  uint64_t unified_prefill_plan_ws_bytes_ = 0;
  std::optional<plan::PrefillBudgets> steady_decode_budgets_;
  bool unified_manifest_ready_ = false;
  // The tree's prefill and decode manifests use the primary session's K/V geometry, including when an
  // explicit expert placement selects the legacy weight loader. Other routes keep static sizing.
  bool unified_manifest_load_ = false;
  bool packed_experts_at_publish_ = false;
  // This load's draft trees came on by default (Model::draft_trees_by_default), not asked for; and the decode layout it
  // solved with them left a weight off the device (plan::keeps_draft_trees), so Engine::load opens it again with
  // chains, before any weight is read.
  bool trees_by_default_ = false;
  bool trees_leave_weights_off_ = false;
  // The load's immutable K/V geometry snapshot (refresh_load_kv_geometry): what build_adjusted_manifest gives a request
  // that names no geometry.  Dropped whenever the backend model is closed (clear_model_placement).
  LoadKvGeometry load_kv_geometry_;
};

// Registers a backend linked directly into the executable (used by standalone single-file builds).
// Looked up before dynamic libraries unless --backend-dir / FLYX_BACKEND_DIR is explicitly set.
void register_builtin_backend(const char* name, flyx_backend_entry_fn entry);

std::string fit_refusal_reason(const std::string& resource, const std::string& detail);

}  // namespace flyx
