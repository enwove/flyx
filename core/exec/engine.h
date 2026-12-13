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
#include <unordered_set>
#include <vector>

#include "core/exec/apply_candidate.h"
#include "core/exec/execution_loop.h"
#include "core/exec/hardware_probe_registry.h"
#include "core/exec/load_weight_view.h"
#include "core/exec/measurement_sink.h"
#include "core/exec/plan_allocator.h"
#include "core/exec/plan_runtime.h"
#include "core/exec/plan_shadow.h"
#include "core/exec/probe_lite.h"
#include "core/exec/seq_geometry.h"
#include "core/exec/shape_executor.h"
#include "core/exec/step4_plan_trace.h"
#include "core/exec/telemetry.h"
#include "core/exec/thinking_budget.h"
#include "core/grammar/grammar.h"
#include "core/interfaces/model.h"
#include "core/modelfile/load_reads.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/budget.h"
#include "core/plan/expert_heat.h"
#include "core/plan/joint_fit.h"
#include "core/plan/pass_width.h"
#include "core/plan/plan_prices.h"
#include "core/plan/plans.h"
#include "core/plan/prefill_borrow.h"
#include "core/plan/request_plan.h"
#include "core/plan/residency.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/step_work.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/speed_table.h"
#include "core/plan/unified_planner.h"
#include "core/os/os.h"
#include "core/render/chat.h"
#include "core/speculation/calibrate.h"
#include "core/speculation/controller.h"
#include "core/speculation/round_costs.h"
#include "core/tokenizer/tokenizer.h"
#include "core/resources/ledger.h"
#include "core/vision/image.h"
#include "flyx/backend_abi.h"
#include "flyx/flyx.h"

namespace flyx {

class Session;
struct GenerateRequest;

// The shortest context a context the caller did not ask for shrinks to when its session does not fit (llama.cpp's
// --fit stops at the same); shorter, the load fails and says what would fit.
inline constexpr int kMinFittedCtx = 4096;
// --ctx max for a model whose file names no context of its own.
inline constexpr int kCtxMaxUnnamed = 262144;
// The fewest rows of a prefill pass of an automatic size the elastic load goes down to before it gives up (a
// shorter pass reads every weight once for fewer rows).
inline constexpr int kElasticMinPrefill = 256;
// A context memory cut to under this is called short where the load reports it (its log, the server's telemetry): a
// coding agent's own instructions and tools take half of it or more before the first question.
inline constexpr int kShortCtx = 32768;
// Default server session cap when --sessions is unset (also SchedulerOptions::kDefaultSessions).  A fully resident
// model keeps room for up to this many full-context sessions before spending remaining VRAM on wider prefill passes.
inline constexpr int kDefaultSessions = 8;
// Sessions kept by default when --sessions is unset on an offloaded model (before widening prefill passes or growing
// resident experts for per-request plans): two active conversations fit while giving spare VRAM to prompt speed.
inline constexpr int kOffloadDefaultSessions = 2;
// Upper bound on automatic and widened prefill passes (same ceiling as prefill_chunk_for), but for the automatic passes
// of a model the backend names wider ones for (WidePrefill); widened passes stop here for every model (a prefill borrow's
// wider passes run on a temporary plan of their own: core/plan/prefill_borrow.h).
inline constexpr int kAutoMaxPrefillRows = 4096;
// Step divisor when a widened prefill pass is refused by the exact workspace/session bill: retry a quarter narrower
// (rounded down to whole base passes, at least one base pass), so intermediate widths such as 3,072 are checked
// before dropping to half.
inline constexpr int kWidenBackoffDivisor = 4;

struct EngineOptions {
  int max_ctx = 8192;
  // max_ctx was asked for (--ctx) and stays as it is.  Otherwise a context whose session does not fit in GPU memory
  // shrinks to the longest that does, down to kMinFittedCtx tokens.
  bool ctx_given = false;
  // --ctx max: the model's own context (Model::trained_ctx; kCtxMaxUnnamed when its file names none), or the longest
  // the GPU and host memory hold together when that does not fit (max_ctx is set at load).
  bool ctx_max = false;
  std::string backend;       // empty = auto
  std::string backend_dir;   // empty = next to the executable
  bool speculative = true;
  // interfaces::kDrafterModes ("mtp" | "dflash2" | "dflash" | "dspark" | "dspine" | "eagle4" | "dv" | "all" |
  // "none") | empty = the drafter files' drafters and the model file's MTP layer, else its block drafter
  // (models/model.h: choose_drafters); its DV drafter only when named ("dv", "all").  With several, the drafter is
  // chosen every round; DV is never beside another drafter, its rounds chosen against plain decoding's and lookup's
  // every round (docs/design/dv.md).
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
  uint64_t ple_hot_bytes = uint64_t(64) << 20;
  // On-the-fly quantization of floating-point vision linear weights: "q8" (default: Q8_0, ~46% smaller),
  // "exact" (keep file BF16/F16/F32), or "nvfp4" (NVFP4, ~70% smaller). Pre-quantized mmproj stays packed.
  std::string vision_quant = "q8";
  // Optional cap on merged visual tokens per image (0 = auto by context size and detail level).
  int vision_max_tokens = 0;
  int verbose = 0;
  // Prompt rows per prefill pass: the buffers for one chunk are shared by all sessions, and a sliding-window
  // layer's ring in each session holds a chunk more than its window.
  // 0: by the device memory the weights leave, and the wider passes the backend names for the model and device
  // (prefill_chunk_for).
  int prefill_chunk = 0;
  // Target K/V cache: FLYX_KV_FP8 (e4m3, a scale per position and head: half the memory and the attention reads, the
  // next-token distributions as close to binary16's as the 8-bit inputs of the weights already make them),
  // FLYX_KV_16 (binary16, llama.cpp's), or FLYX_KV_DEFAULT: binary16 where the device has room for it (Engine::load:
  // 32 GB or more left after the weights), which is finer and faster to fill, or where the model asks for it
  // (interfaces::Model::kv_fp8_by_default: binary16 on Llama, whose next tokens FP8 moves visibly, on Qwen4Exp, on
  // gpt-oss and on Gemma 4), else FP8.
  int kv = FLYX_KV_DEFAULT;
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
  // Open with every layer's dense weights, embed, head and routed experts bound as independently movable allocations
  // (flyx_open_layout_options::layer_residency), so that the executor can move them while the model is open
  // (Engine::set_forced_shape).  The placement is the one the caps name; a load without it cannot move dense weights.
  bool movable_residency = false;
  int gpu_experts = -1;  // resident routed experts per layer (-1: elastic placement)
  int gpu_layers = -1;   // resident target layers (-1: elastic placement)
  // Whether an elastic load fits expert residency and session K/V together ("auto", "on", "off"; empty = "auto").
  // "auto" and "off" keep the elastic fit's split (and AUTO's switch); "on" runs core/plan/joint_fit.h.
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
  // Drafts looked up in the sequence itself when the text just written
  // appeared before, verified 15 at a time with no drafter run;
  // FLYX_LOOKUP=0 turns it off.  The output is the same either way.
  bool lookup = true;
  bool lookup_given = false;
  // Rounds whose drafter drafts a tree of drafts (FLYX_DRAFT_TREE; DFlash2's and DSpark's candidates, best first)
  // besides its chains, the controller choosing among all of them by measured cost and acceptance; FLYX_DRAFT_TREES
  // says too.  Not given: on where the model's drafter takes them by default (Model::draft_trees_by_default: DSpark).
  // The output is the same either way.
  bool draft_trees = false;
  bool draft_trees_given = false;
  // Intra-round confidence optimal stopping on drafters that support adaptive plans; FLYX_ADAPTIVE=0 turns it off.
  bool adaptive = true;
  bool adaptive_given = false;
  // The rounds' costs learned from the rounds read (RoundCosts), the load's timings their start; off: the load's
  // timings throughout.  FLYX_LEARN_COSTS=0 turns it off.  The output is the same either way.
  bool learn_costs = true;
  bool learn_costs_given = false;
  // Once a load succeeds: the prefill passes the backend names for it (flyx_backend_api::warm_prefill_rows; CUDA:
  // gpt-oss's experts with every expert and layer on the GPU, 256 rows and twice as many up to the longest), untimed,
  // so a prompt's first pass of a length waits for no kernel's module.  FLYX_WARM_PREFILL=0 turns them off.  The output
  // is the same either way.
  bool warm_prefill = true;
  bool warm_prefill_given = false;
  // Automatically step down VRAM-heavy optional features on tight GPUs (vision gpu->disk, draft_weights->nvfp4,
  // drop DFlash2 keeping MTP, drop drafters keeping prompt lookup). Never changes target output tokens.
  // Benchmarks set this to false so measurements never silently alter configuration.
  bool elastic_load = true;
  // The per-request plan chooser in shadow mode (core/exec/plan_shadow.h): forecasts logged beside the plan that runs.
  bool plan_shadow = true;
  // FLYX_PLAN=live: between requests, apply what the loaded representation takes of the chooser's pick (PlanShadow::
  // apply_live: the hybrid's online take restarted from the forecast's share).  Off by default.
  bool plan_live = false;
  std::string plan_calibration;  // a per-machine calibration file (core/plan/chooser.h); "" none
  // Prompt passes widen into the room the load leaves for the CPU cold-expert path too, not only mapped experts.
  bool wide_prefill_cpu = false;
  // FLYX_LOAD_READS: the core reads the model file for the backend's open past the file cache (LoadReads) where the
  // system says that pays and the file cache would not keep the file (0), never (-1), or on every load with every
  // range from the disk, none tested for the file cache (1: to measure the reads, and for tests).
  int load_reads = 0;
  // Optional authorization predicate evaluated BEFORE opening or inspecting derived files (split GGUF shards,
  // PEFT adapter files, drafter directory configs/safetensors). Empty: unrestricted.
  PathAllowFn allow_path;
  // Plan trace (offload-plan.md Section 8): JSONL trace file for planner decisions (startup measurement,
  // choose_residency, admission/refusal, opened-placement verification, PlanPrices build/lookup, units, P7 moves).
  // Empty (default OFF, zero overhead).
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
// The settings a model file's header recommends ("recommended": flyx pack --recommended), applied by load() after
// apply_environment: "drafter" when o->drafter is still empty and o names no drafter file (and o->speculative).  A
// list of drafters sets the first; the rest, in order, go to *later (load() tries them for a longer context or more
// target layers on the GPU).  True when it set the drafter.
bool apply_recommended(const nlohmann::json& header, EngineOptions* o, std::vector<std::string>* later = nullptr);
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
// Where calibration can follow the automatic resource plan, prefer packing eligible experts
// into the planned objects. Explicit user choices always win.
std::string unified_open_backend_options(const std::string& options, bool cuda_backend, bool unified_manifest_load,
                                         bool allow_publish = false);

// The backend library `o` asks for (else the first of cuda, cpu_ref that loads) and the device it found.  *lib must
// stay loaded while *api is used.  *path (where given): the library's file ("" for a backend built in).
bool open_backend(const EngineOptions& o, std::unique_ptr<os::DynLib>* lib, const flyx_backend_api** api,
                  flyx_device_info* info, std::string* err, std::string* path = nullptr);
// The device a model would run on, before one is named (flyx serve: which files fit).  The library stays loaded for
// the process: an engine opening it later shares it.
bool probe_device(const EngineOptions& o, std::string* backend, flyx_device_info* info, std::string* err);
// Prefill passes of an automatic size wider than the engine's own rule gives that the backend's kernels run faster on
// a model and device (flyx_load_estimate::wide_prefill_rows and wide_prefill_free, ABI 88): passes of `rows` rows where
// the weights leave the device `free` bytes or more; rows 0: none.
struct WidePrefill {
  int rows = 0;
  uint64_t free = 0;
};
// The upper bound on automatic prefill passes: the backend's wider passes' rows where it names wider ones than
// kAutoMaxPrefillRows, else kAutoMaxPrefillRows.
int auto_max_prefill_rows(const WidePrefill& wide);
// The rows of a prefill pass of an automatic size (EngineOptions::prefill_chunk 0) where the weights leave the device
// free_bytes: 4096 from 16 GB, 2048 from 8 GB, else 1024 (engine.cpp says why), or wide.rows where that is more and
// free_bytes is wide.free or more; at most auto_max_prefill_rows(wide), and max_rows where positive.
int prefill_chunk_for(uint64_t free_bytes, const WidePrefill& wide = {}, int max_rows = 0);

namespace exec {

// What each of a load's committed sessions costs, per tier, from two seq_size dry builds of the loaded layout (ABI
// 113's flyx_seq_layout::paged_kv): `first` (B1) under FLYX_PAGED_KV_OWNER, the one sequence that can bind the model's
// paged K/V slots (its K/V in the pool the manifest prices), `additional` (Bn) under FLYX_PAGED_KV_OFF, every other
// one, all of its K/V in its own memory: Bn may far exceed B1.  Device bytes are those outside the paged pool
// (plan::session_device_bill once the manifest prices the pool), the bill reserve_session leases.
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
// Engine::session_allocations_ (a Session counts one from just after its lease, under session_mu_, until its build
// made the sequence, or until the lease went back where none was made).  Leases come and go only under session_mu_
// and the count only rises there, so under it every lease read is either made or counted in flight; without it an
// admission or a refused build can fall between the two reads, any number of them.
struct SessionCounts {
  int committed = 1;             // N = max(1, the load's session limit)
  int leased = 0;
  int in_flight = 0;
  bool admission_locked = true;  // read under session_mu_
  int paged_owners = 0;          // made sequences holding the paged K/V slots (Engine::note_paged_owner)
};
// Sessions a live figure (the device's free memory, the process's pinned usage, the RAM available) already holds:
// leased less in flight, read under session_mu_ (none where it was not: every committed session stays pending, more
// kept than needed, never a session leased or in flight taken as made).  A live figure read after the counts holds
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

class Engine {
 public:
  ~Engine();
  // A zero limit lets the server try a second session while preserving AUTO's exact GPU prefix.
  bool load(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit = 1);

  const Tokenizer& tokenizer() const { return tok_; }
  // The chat template (check ok(): a file without one still runs raw prompts).
  const ChatTemplate& chat() const { return chat_; }
  // What a spent thinking budget refuses as this model's tokenizer has it (ChatTemplate::spent_budget with each
  // token's text, the vocabulary read once, at load), for a request whose reply may call tools (calls) or one whose
  // reply may not; null where the format refuses nothing.
  std::shared_ptr<const ThinkingBudget::Refusals> thinking_refusals(bool calls) const {
    return thinking_refusals_[calls ? 1 : 0];
  }
  // Step A new-planner SpeedTable injection (FLYX_USE_NEW_PLANNER=1 only):
  // live GPU A/B fills this from PR 3's boot measurement (same-shape scratch
  // tensors before placement, no weights needed); Step A CPU tests inject
  // fake measured samples via set_speed_table_for_test so the entire
  // straight-line load path is proven end-to-end on CPU. Default path never
  // reads it, so default behavior stays identical.
  void set_speed_table_for_test(const plan::SpeedTable& speed,
                                std::vector<std::pair<std::string, std::string>> stage_kernels = {}) {
    new_planner_speed_ = speed;
    new_planner_stage_kernels_ = std::move(stage_kernels);
    new_planner_speed_injected_ = true;
  }
  const plan::SpeedTable& new_planner_speed_table() const { return new_planner_speed_; }
  const std::vector<plan::LayerResidency>& loaded_layer_residency() const { return loaded_layer_residency_; }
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
  // The drafters in use ("mtp+dflash2", "none"): the model's, but one whose rounds the backend runs at no width (DV on
  // a backend without its kernels: refused() says why).
  const char* drafter() const { return drafter_.c_str(); }
  // Effective drafter weight precision ("nvfp4", "q8", "exact"; empty when no neural drafter is active).
  const std::string& draft_weights() const { return active_draft_weights_; }
  // Automatic VRAM-saving adjustments applied during load() (empty when requested settings fit as-is).
  const std::vector<LoadAdjustment>& load_adjustments() const { return load_adjustments_; }
  // Widths of a drafter the backend did not lower, each with why ("dv 31: ..."); empty: none.
  const std::string& refused() const { return plans_.refused; }
  const EngineOptions& options() const { return opt_; }
  int width() const { return plans_.widest(); }  // the widest round
  // The rounds to choose from: round i verifies widths()[i] drafts of drafter round_drafters()[i] (-1: none), as a
  // tree when round_trees()[i], and costs round_ms()[i] at a context of round_ms_at() tokens and
  // round_ms_per_token()[i] more for every token past it (from a second timing at round_ms_again_at() tokens where a
  // drafter's state follows its own rounds only; 0 otherwise, a round costing the same at any context); round_name(i)
  // says so ("mtp 3", "0", "dflash2 tree 11", "dv tree 31", "dv warm-up": a round of no drafts of a drafter,
  // Model::restarts).  round_trunks()[i]: a tree's trunk, the drafter's chain its first drafts are (its widest chain's
  // width); 0 for a chain; -1 for a tree without one (a drafter that drafts nothing but trees: SpecController).
  const std::vector<int>& widths() const { return plans_.widths; }
  const std::vector<int>& round_drafters() const { return plans_.drafters; }
  const std::vector<bool>& round_trees() const { return plans_.drafter_trees; }
  const std::vector<int>& round_trunks() const { return round_trunks_; }
  const std::vector<double>& round_ms() const { return round_ms_; }
  const std::vector<double>& round_ms_per_token() const { return round_ms_per_token_; }
  int round_ms_at() const { return round_ms_at_; }
  int round_ms_again_at() const { return round_ms_again_at_; }
  // What the trees without a trunk of this engine's sessions gave a round: the means every reply's estimate of them
  // starts from (a session's first reply's too); and the engine's credit for probing DV (SharedTokens, SpecController).
  SharedTokens* round_tokens() const { return &round_tokens_; }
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
  }
  void generation_ended() const {
    std::lock_guard lock(generations_mu_);
    generations_.fetch_sub(1);
    generation_epoch_.fetch_add(1);
  }
  // Runs f where the caller's generation is the engine's only one, and no other begins until f returns (one that
  // begins on another thread waits for it): FLYX_PLAN=live's plan between requests (Generation::shadow_begin), which
  // the C API's threads would otherwise apply under another generation's rounds.  False, f not run, where another
  // generation is under way.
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
  int current_resource_phase() const {
    const int alloc_phase = plan_allocator_.active_phase();
    return alloc_phase >= 0 ? alloc_phase : active_resource_phase_;
  }
  flyx_plan* round_plan(size_t i) const {
    if (current_resource_phase() == 0) (void)const_cast<Engine*>(this)->ensure_decode_resource_plan(nullptr);
    return plans_.rounds[i];
  }
  // Rounds whose drafts the engine gives (EngineOptions::lookup): no drafter runs.
  const std::vector<int>& lookup_widths() const { return plans_.given_widths; }
  const std::vector<double>& lookup_ms() const { return lookup_ms_; }
  flyx_plan* lookup_plan(size_t i) const {
    if (current_resource_phase() == 0) (void)const_cast<Engine*>(this)->ensure_decode_resource_plan(nullptr);
    return plans_.given[i];
  }
  // Rounds that verify a tree of given drafts (gen.parents), where the backend has them; empty: none.
  const std::vector<int>& tree_widths() const { return plans_.tree_widths; }
  flyx_plan* tree_plan(size_t i) const {
    if (current_resource_phase() == 0) (void)const_cast<Engine*>(this)->ensure_decode_resource_plan(nullptr);
    return plans_.trees[i];
  }
  // Optional intra-round adaptive stopping plan per drafter (null if unavailable).
  flyx_plan* adaptive_plan(int d) const {
    if (d >= 0 && size_t(d) < plans_.adaptive.size() && plans_.adaptive[size_t(d)]) {
      if (current_resource_phase() == 0) (void)const_cast<Engine*>(this)->ensure_decode_resource_plan(nullptr);
      return plans_.adaptive[size_t(d)];
    }
    return nullptr;
  }
  const std::vector<std::vector<int>>& adaptive_checkpoints() const { return plans_.adaptive_checkpoints; }
  flyx_bmodel* bmodel() const { return bm_; }
  flyx_plan* prefill_plan() const { return plans_.prefill; }
  flyx_plan* vision_plan() const { return plans_.vision; }
  bool has_vision() const {
    return model_ && model_->vision() != nullptr && plans_.vision != nullptr && api_ && api_->encode_vision != nullptr;
  }
  // Compute per-image merged visual token budget from detail level, context size, and vision_max_tokens.
  static int image_token_budget_for(int max_ctx, int vision_max_tokens, const std::string& detail);
  int image_token_budget(const std::string& detail, size_t n_images) const;
  // Decode, preprocess, and encode one image into projected embeddings (cached by SHA-256 + detail + max_tokens).
  // An image takes no more patches than the encoder's buffers hold at the time (the backend's vision_room): where
  // they hold fewer than max_tokens' patches it is encoded at fewer tokens (CachedVision::n_embeds below full_embeds),
  // with a warning, and an encode after the cache evicts it asks no more than that budget.  When client_error is
  // non-null, sets *client_error = true for malformed input / missing vision encoder and false for internal backend
  // failures.
  bool encode_image(const interfaces::ImageInput& img, int max_tokens, std::shared_ptr<const vision::CachedVision>* out,
                    std::string* err, bool* client_error = nullptr) const;
  // Tests: the cache's eviction of every encoded image, the budgets capped images got kept.
  void drop_encoded_images_for_test() const { vision_cache_.clear_embeddings(); }
  // Prefill passes reproduce a longer pass bit for bit when they start at a multiple of this.
  int prefill_align() const { return prefill_align_; }
  // Rows per prefill pass: the option, as a multiple of prefill_align().
  int prefill_chunk() const { return prefill_chunk_; }
  int unmerged_chunk() const { return unmerged_chunk_; }
  // Bench --prompts per-request forced width (GenerateRequest::prefill_chunk_override): the single forced-width
  // path shared with --prefill-chunk.  0: none (the load's width).  While set, plan_widths() is just this width
  // (default planner) and the new-planner prefill pick is filtered to it, both lowered through the same
  // plan::lower_prefill via set_pass_rows.  Only for sequential use (bench: one generation at a time); the
  // holder restores the load's width after the request so nothing leaks to the next one.
  int per_request_forced_rows() const { return per_request_forced_rows_.load(std::memory_order_acquire); }
  // Applies a per-request forced width through the same lowering as --prefill-chunk (set_pass_rows).  False with
  // *err where the backend refuses the width; the flag is still set so plan_widths() stays forced (the caller
  // restores).  Only while sole generation (bench); concurrent use is refused.
  bool apply_per_request_prefill_chunk(int rows, std::string* err);
  // Restores the load's width after a per-request override, through the same lowering.  False with *err where the
  // backend refuses; the flag is cleared regardless so the next request is not forced.
  bool restore_prefill_chunk(int saved_rows, std::string* err);
  // True where the per-request width is only held (per_request_forced_rows) and lowered by the request's own plan
  // (FLYX_USE_NEW_PLANNER=1 with the new planner loaded: after its moves_before, never eagerly); false: the default
  // planner's set_pass_rows lowering at apply and restore.
  bool per_request_width_deferred() const;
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
  flyx_seq_limits pass_limits(Session& s) const;
  // Temporary prefill expert borrow (core/plan/prefill_borrow.h, core/exec/request_plans.cpp): while a sole generation
  // prefills, temporarily borrow cold resident experts to widen passes and return them before decode or between passes
  // if another request arrives.  The borrow is the session's whose generation took it: only that session's passes run
  // on its wide plan, and only its generation ends it.  Other sessions see the load's plan and pass width.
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
  // Publishes one prefill pass's step lists.  Fatal (F-12): false with *err when the hand plan is refused for
  // this shape, the walk is invalid, or set_resource_plan rejects it — the caller must fail the request with
  // that reason rather than run on stale lists.  True when nothing was published because no backend hook or
  // manifest applies (the pass runs as it always did).
  bool publish_prefill_resource_plan(const Session& s, int rows, int64_t pos_begin, const plan::OffloadPlan* planned,
                                     std::string* err = nullptr, int request_rows = 0);
  bool publish_prefill_resource_plan_for_shape(int width, interfaces::PrefillOrder order, int sub_rows,
                                               std::span<const LayerShape> layers, std::string* err = nullptr,
                                               int64_t pos_begin = 0, int request_rows = 0);
  bool publish_decode_resource_plan(std::span<const LayerShape> layers, std::string* err = nullptr,
                                    bool seed_only = false);
  bool ensure_decode_resource_plan(std::string* err = nullptr);
  bool has_paged_resource_plan() const { return !default_resource_layers_.empty(); }
  std::recursive_mutex& resource_plan_mu() const { return resource_plan_mu_; }
  void note_resource_phase(int phase);

  // Unified execution loop entry points (core/exec/execution_loop.h):
  // Single path combining ModelTree::bind_session -> UnifiedPlanner -> PlanAllocator -> StepExecutor / CUDA Graph.
  bool unified_loop_available() const;
  // The load took the unified manifest route (unified_manifest_load_): its manifests are sized from the primary
  // session's K/V geometry, the only load whose sessions carry a bound K/V geometry.  Any other load keeps the
  // static sizing, even where the unified loop runs on it (the CPU reference backend's loads among them).
  bool unified_manifest_load() const { return unified_manifest_load_; }
  bool packed_experts_at_publish() const { return packed_experts_at_publish_; }
  exec::LoopContext make_unified_loop_context();
  interfaces::ResourceManifest build_adjusted_manifest(const interfaces::ManifestRequest& req) const;
  void record_backend_object_bytes(const plan::FlatResourcePlan& flat, const std::vector<uint64_t>& actual_bytes);
  void fill_kv_indexer_policy(bool* kv_draft_out, std::optional<bool>* force_kv_indexed_out) const;
  int unified_decode_round_width() const;
  int default_expert_group_size() const;
  plan::WorkBatch make_unified_work_batch(int rows, int64_t pos_begin, bool is_decode_round,
                                          uint64_t session_id = 0) const;
  flyx_plan* acquire_unified_prefill_plan(const plan::HandPlanShape& shape, std::string* err = nullptr);
  const plan::HardwareSpeeds& hardware_speeds() const { return hardware_speeds_; }
  const plan::ExactStepWorkModel* step_work_model() const { return step_work_model_.get(); }
  const plan::ExpertHeatTable& expert_heat() const { return expert_heat_; }
  void snapshot_router_hits_baseline();
  bool sample_router_hits_preview(plan::ExpertHeatTable* out_preview);
  bool ingest_router_hits(bool is_decode, bool mid_decode = false);
  void clear_active_decode_heat();
  const plan::UnifiedPlanner& unified_planner() const { return unified_planner_; }
  const exec::PlanAllocator& plan_allocator() const { return plan_allocator_; }
  void clear_unified_runtime();
  // Single source of truth for real load-time prefill budgets (device held VRAM, pinned peak, private RAM),
  // shared between load-time hand-plan validation and the prefill residency solver.
  bool prefill_budgets(const plan::HandPlanShape& shape, plan::PrefillBudgets* out, std::string* err = nullptr) const;
  // Solves the fastest feasible prefill residency + shape plan for `rows` tokens at context `ctx_len` using
  // `prefill_budgets()` and the Engine's live SpeedTable / VmmCostModel / decode phase masks.
  bool solve_prefill_plan(int rows, int64_t ctx_len, int max_sub_rows, const std::string& plan_name,
                          plan::ResidencySolverResult* out, std::string* err = nullptr,
                          double stage_bytes_per_ms = 0.0,
                          std::span<const plan::HandPlanShape> candidate_shapes = {}) const;
  // Admit a prepared request, optionally taking a borrow. No result means the caller should retry admission.
  std::optional<int> open_request(Session& s, int from, int to, bool wait, bool* borrowed, std::string* note);
  // Captures submission-time pass identity/epoch before prefill runs and
  // finalizes it on completion only when generation and epoch stayed unchanged
  // (telemetry only, behind FLYX_USE_NEW_PLANNER).
  std::optional<ShadowPassStart> begin_shadow_pass_timing(const Session& s, int pass_pos, int rows, bool borrowed,
                                                               uint64_t expected_generation) const;
  std::optional<ShadowPassTiming> finish_shadow_pass_timing(const ShadowPassStart& sub, double ms) const;
  void advance_shadow_version(bool invalidate_placement = false);
  void note_live_plan_applied();
  // Ends `s`'s borrow (nothing for any other session's): frees the wide plan and returns the borrowed experts.  Inside its
  // request that takes the prefill barrier (request_boundary(seq, 2)); where the backend refuses it (another request
  // open), the experts stay borrowed and settle_borrow_return() finishes the return later.
  // Returns false if L4 transitions to isolated (torn split quarantined); true otherwise.
  bool end_prefill_borrow(Session& s, bool inside_request);
  // A return end_prefill_borrow could not make: made now if no request is open (after a request_boundary(seq, 0)).
  // Returns false if L4 transitions to isolated; true otherwise.
  bool settle_borrow_return();
  bool prefill_borrow_active() const { return borrow_.active.load(std::memory_order_acquire); }
  bool borrow_return_due() const {
    return !borrow_.active.load(std::memory_order_acquire) &&
           borrow_.return_fence_bytes.load(std::memory_order_acquire) > 0;
  }
  bool borrow_isolated(std::string* reason = nullptr) const;
  // What a borrow is priced from (telemetry and tests): the link's and residency changes' measured prices, and the
  // temporary workspace's fitted lines.
  plan::LinkModel borrow_link() const {
    std::lock_guard<std::mutex> lock(plan_mu_);
    return dyn_.link;
  }
  plan::WorkspaceCost borrow_workspace_cost() const {
    std::lock_guard<std::mutex> lock(plan_mu_);
    return dyn_.workspace;
  }
  plan::PassTimes borrow_pass_times() const {
    std::lock_guard<std::mutex> lock(plan_mu_);
    return dyn_.pass_times;
  }
  std::optional<uint64_t> measured_weight_bytes(int experts) const {
    std::lock_guard<std::mutex> lock(plan_mu_);
    if (const auto it = dyn_.measured_weights.find(experts); it != dyn_.measured_weights.end()) return it->second;
    return std::nullopt;
  }
  // A request's first prompt pass from position 0, `rows` rows the whole width its plan takes, timed from its
  // submission until the device finished it (`ms`): a sample of that width's pass time at the split the device holds
  // now (plan::PassTimes; the borrows' price follows the recent ones beside the load's, their lower median).
  void note_pass_time(int rows, double ms);
  // A session's sequence made in `ms` (Session::init): a move that places the session anew frees its sequence and
  // makes it again, so until a move's own rest is measured (plan_move), its relayout_ms is the newest sequence's time.
  void note_sequence_made(double ms);
  bool can_time_borrow_pass(const Session& s, int rows) const;
  bool owns_prefill_borrow(const Session& s) const { return borrow_.owner.load(std::memory_order_acquire) == &s; }

  // ---- Executor: a request forced to a 2D shape (core/exec/shape_executor.h, core/exec/forced_shape.cpp) ----
  //
  // set_forced_shape names the shape the next requests run as; the executor chooses nothing.  At each request's
  // open (before its request boundary) the residency moves from where it is to the shape's layers in one backend
  // transaction, the prefill plan is lowered for the shape's width, order and sub_rows, and the request prefills on
  // it; at the end of the prefill the plan is freed and, for DecodeLayout::return_to_default, the residency moves back
  // to what it was before the first forced request.  A shape the backend cannot land exactly is refused at once, or
  // at the request's open, before anything has moved.  The planner does not run while a shape is forced.
  struct ForcedShapeReport {
    bool ran = false;
    ForcedShape shape;
    std::string refused;  // why the shape or its return was refused (empty: none)
    ShapeMoveReport out_move, back_move;
    PrefillWorkspaceQuote workspace;
    double lower_ms = 0, free_ms = 0;
    // Device and host memory (flyx_memory_info::process; the process's page-locked host memory) read before the
    // move, after the move and the lowering, when the prefill ended, and after the return; peak is their largest.
    uint64_t device_process_bytes[4] = {0, 0, 0, 0};
    uint64_t peak_device_process_bytes = 0;
    uint64_t pinned_host_bytes[4] = {0, 0, 0, 0};
    uint64_t peak_pinned_host_bytes = 0;
    uint64_t graph_captures = 0;  // round graphs captured since the first move of this request, read at its end
    double graph_capture_ms = 0;
    bool returned = false;
  };
  bool set_forced_shape(const ForcedShape& shape, std::string* err);
  void clear_forced_shape();
  bool forced_shape_active() const { return forced_.active.load(std::memory_order_acquire); }
  bool owns_forced_shape(const Session& s) const { return forced_.owner.load(std::memory_order_acquire) == &s; }
  ForcedShapeReport forced_shape_report() const;
  // The executor over the loaded model's prefill program, and the facts the planner reads through it (valid until
  // the engine is destroyed).
  ShapeExecutor shape_executor() const;
  bool begin_planned_shape(Session& s, const plan::OffloadPlan& plan, flyx_plan** handle,
                           ShapeMoveReport* moved, std::string* err);
  bool end_planned_shape(Session& s, flyx_plan* handle, std::span<const plan::LayerPlan> decode_layers,
                         ShapeMoveReport* moved, std::string* err);
  // Ends a request's forced shape: frees its plan, then moves back where its decode layout says (end_prefill_borrow
  // does this for every exit of a generation).  False if the return was refused or torn.
  bool end_forced_shape(Session& s, bool inside_request);  // Another session's generation holds a borrow: a request starting on `s` asks it to yield and waits for its next pass boundary.
  bool borrow_held_elsewhere(const Session& s) const {
    const Session* owner = borrow_.owner.load(std::memory_order_acquire);
    return owner && owner != &s;
  }
  void request_borrow_yield() { borrow_.yield_requested.store(true, std::memory_order_release); }
  bool borrow_yield_due(const Session& s) const {
    return owns_prefill_borrow(s) && borrow_.yield_requested.load(std::memory_order_acquire);
  }
  bool roomy() const { return roomy_; }  // at least 32 GB free after the text target weights
  // auto_max_prefill_rows, at most device_.max_prefill_rows where the backend caps rows
  int max_auto_prefill_rows() const;
  int auto_prefill_chunk() const;  // opt_.prefill_chunk == 0: prefill_chunk_for the device memory left
  const std::vector<int32_t>& eos() const { return eos_; }
  // A reply's limit where its request names none (EngineOptions::max_new_tokens, else the model file's); 0: none,
  // the context's end.
  int default_max_new_tokens() const { return opt_.max_new_tokens > 0 ? opt_.max_new_tokens : model_max_new_; }
  // The model's vocabulary as grammars see it (core/grammar), built on first use.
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
  plan::SessionPlan plan_for_capacity(int capacity) const;
  // A session of `layout` with its bill (seq_size): another placement of the same caches for Session::relayout,
  // whose snapshots load across placements only.  So `layout` keeps the loaded sessions' method, its argument and
  // their literal AUTO switch; false with *err where it does not or the backend refuses it.
  bool session_plan(const flyx_seq_layout& layout, plan::SessionPlan* out, std::string* err) const;
  bool reserve_session(const plan::SessionPlan& plan, Lease* gpu, Lease* host, Lease* pageable, std::string* err);
  // The Session side of the paged K/V slots' one owner: a sequence whose plan bound them (plan.size.paged) was made
  // (live, called once seq_new_in succeeded) or freed (false, once seq_free returned), never before.  A count, not a
  // flag: a new owner made before the old one's free is noted counts 2 for that moment; a free with none counted is
  // ignored.  Budgets then price every pending session at Bn (exec::CommittedSessionBills).
  void note_paged_owner(bool live);
  int paged_owners() const { return paged_owners_.load(std::memory_order_acquire); }
  // The committed sessions and what holds them now (session_mu_ tried, never waited on: exec::SessionCounts).
  exec::SessionCounts session_counts() const;
  // B1 and Bn at the sessions' current sizing (full_session_'s layout and sizing epoch): probed by two seq_size dry
  // builds once per load, manifest publish or width change, cached between (known false: nothing to probe).
  exec::CommittedSessionBills committed_session_bills() const;
  void release_mapped(uint64_t bytes) { host_mapped_.fetch_sub(bytes); }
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
  PlanShadow* plan_shadow() const { return plan_shadow_.get(); }
  exec::PlanTraceWriter* plan_trace_writer() const { return step4_plan_trace_.get(); }
  exec::LiveMeasurementSink* measurement_sink() const { return step4_sink_.get(); }
  exec::PlanPricesManager* plan_prices_manager() const { return step4_prices_mgr_.get(); }
  const ShadowSnapshot& shadow_snapshot() const { return shadow_snapshot_; }

  // Step 4 unit plan lookup & traced prices publishing (active ONLY when FLYX_USE_NEW_PLANNER is ON).
  // Strictly refuses (logs NoPlanReason, writes --plan-trace, returns null plan) â€” zero clamping, zero fallback.
  exec::PlanPricesManager::PickUnitResult pick_step4_unit_plan(const plan::WorkKey& key, plan::PickScratch& scratch,
                                                               uint64_t unit_id = 0, int draft_tokens = 0,
                                                               const plan::SplitInput* split_input = nullptr,
                                                               exec::UnitTraceRecord* deferred_trace_out = nullptr,
                                                               bool trace_success = true,
                                                               bool plain_decode_graph = false,
                                                               plan::SessionKvState session_kv = {},
                                                               flyx_seq* prefill_seq = nullptr) const;
  void step4_trace_unit_pick(const exec::PlanPricesManager::PickUnitResult& res, const plan::WorkKey& key,
                            const plan::SplitInput& split, const plan::PickScratch& scratch,
                            exec::UnitTraceRecord& rec, plan::SessionKvState session_kv) const;
  void step4_write_unit_trace(const exec::UnitTraceRecord& rec) const;
  uint64_t step4_next_unit_id() const { return step4_next_unit_id_.fetch_add(1, std::memory_order_relaxed); }
  uint64_t step4_next_generation_id() const { return step4_next_gen_id_.fetch_add(1, std::memory_order_relaxed); }
  uint64_t step4_prices_generation() const;
  flyx_plan* step4_get_or_lower_prefill_plan(const plan::OffloadPlan& plan, int rows, std::string* err);
  flyx_plan* step4_get_or_lower_round_plan(int width, int drafter, bool given, bool tree, bool adaptive,
                                           interfaces::ColdExpertPath cold_path, flyx_plan* fallback_default,
                                           std::string* err);
  void step4_record_captured_graph(const plan::OffloadPlan& plan);
  void step4_record_round_observation(int rows, const plan::OffloadPlan& plan);
  void step4_record_decode_timing(int rows, int context, int accepted, double ms,
                                  const std::vector<plan::LayerPlan>& layers);
  void step4_record_prefill_observation(int rows, double elapsed_ms, const plan::OffloadPlan& plan);
  void step4_flush_round_distribution();
  void step4_clear_plan_cache();
  bool rebuild_step4_plan_prices(const plan::BakedState& baked,
                                 std::shared_ptr<const plan::MemoryTable> memory_table,
                                 const plan::PassPricer& pricer, const plan::MoveCost& moves,
                                 const plan::PlanDomain& single_domain, const plan::PlanDomain& fused_domain,
                                 std::span<const plan::LayerResidency> r0_residency, const std::string& reason,
                                 std::string* err = nullptr,
                                 const plan::PassPricer* fused_pricer = nullptr,
                                 const plan::MoveCost* fused_moves = nullptr,
                                 const plan::SpeedTable* speed = nullptr);

  // ---- a request's plan (core/plan/request_plan.h; core/exec/request_plans.cpp) -------------
  // At each request's boundary the engine can move to the expert residency and session placement the request's
  // expected length runs fastest on (the load's joint fit, per request): fewer experts and the session's low-bit
  // copies on the GPU for a long document, the most experts for short requests.  Only on mapped experts, whose
  // placement changes no token, with no explicit --gpu-experts or K/V tiers, and only while one generation runs.
  // What a request ran on: the plan's epoch, resident experts a layer (-1: no expert axis) and its session's layout.
  struct PlanFacts {
    uint64_t epoch = 0;
    int experts = -1;
    flyx_seq_layout layout{};
    int copies = 0;       // the session's caches with a low-bit copy (flyx_seq_size::copies)
    int strata_from = 0;  // the first position its rounds read through the copy (flyx_seq_size::strata_from)
    int rows = 0;          // the rows a prefill pass took at most
    double qsa_round = 0;  // a round's reads into its QSA caches (flyx_seq_size::qsa_round_bytes)
    double qsa_prompt = 0;  // a prompt row's (flyx_seq_size::qsa_prompt_bytes)
  };
  // One change at a request's boundary: "layout" (expert residency and the session's placement), from and to, its
  // measured time and bytes (pages moved, the session's state out and back), the pages moved and why.
  struct PlanChange {
    uint64_t epoch = 0;
    std::string type, from, to, why;
    double seconds = 0;
    uint64_t bytes = 0;
    uint32_t pages = 0;
  };
  // The plan a request would run on, without moving anything (the planner's estimate-only interface).
  struct PlanQuery {
    int prompt = 0;           // the request's prompt tokens
    int reused = 0;           // of them, already in its session's state
    int expected_length = 0;  // its expected end position (prompt and reply); 0: the recorded replies', else unbounded
    enum class Drafter { kOn, kOff, kReleased } drafter = Drafter::kOn;
    bool cpu_path = false;    // cold experts computed on the CPU: the split changes tokens, so no switching
    int session_rows = 0;     // the rows a pass of its session's sequence holds (Session::seq_rows; 0: the engine's)
    int borrow_base_rows = 0, borrow_max_rows = 0;  // the session's pass width and backend limit, when a borrow can run
  };
  struct PlanEstimate {
    bool ok = false;           // false: why
    std::string why;
    int experts = -1;          // resident experts a layer
    int rows = 0;              // the rows a prefill pass takes at most (whole passes of the load's joined)
    int copies_gpu = 0, copies_host = 0;
    int device_positions = 0, strata_from = 0;
    double qsa_round = 0;      // a round's reads into its QSA caches (flyx_seq_size::qsa_round_bytes)
    double qsa_prompt = 0;     // a prompt row's (flyx_seq_size::qsa_prompt_bytes)
    uint64_t room_left = 0;    // device bytes the session leaves free
    bool gate4 = false;        // every plan gives the same tokens (mapped experts), drafted or not
    uint64_t link_bytes = 0;   // the switch's: expert pages and the session's state, out and back
    uint64_t state_bytes = 0;  // of them, the session's state once (the host memory its snapshot takes meanwhile)
    int graph_rebuilds = 0;    // the session's round graphs captured again (a new sequence)
    // The session stays as it is (its placement the same, its sequence holding the passes' rows): residency and
    // passes move alone, its state not copied (plan_move).
    bool in_place = false;
    double request_ms = 0;     // the request's predicted link time on it
    plan::RequestCost current_cost, candidate_cost;  // the current request's costs for the switch policy
    int borrow_rows = 0, borrow_experts = 0;  // a temporary borrow beat the permanent plans
    double switch_ms = 0;      // the switch's predicted time (a width change's with it)
    // The most a later request loses on this plan: a move back (switch_ms), or without bound where none exists (a
    // continued state cannot come back from wider passes: plan_estimate).
    double back_ms = 0;
    // What each request after this one gains there as the recorded ones say, an EWMA (plan::expected_gain; 0 with
    // none recorded), each priced as this one is (the timed prompt passes where they reach), its loss at most back_ms.
    double later_ms = 0;
    bool switch_pays = false;  // the rule would move there (judge_switch)
    plan::SessionPlan session; // the session's plan there
    plan::RequestSpan span;    // the request it priced
    // No reply length known (no max_tokens, none recorded): span ends at the prompt, and no plan whose rounds run
    // slower than the current one's is taken, by the estimate or by a move stepping down from it (plan_move).
    bool reply_unbounded = false;
  };
  bool plan_dynamic() const {
    std::lock_guard lock(plan_mu_);
    return dyn_.on;
  }
  std::string plan_dynamic_off() const {
    std::lock_guard lock(plan_mu_);
    return dyn_.off_why;
  }
  double link_bytes_per_ms() const { return link_bytes_per_ms_; }
  uint64_t plan_epoch() const;
  std::vector<PlanChange> plan_changes() const;  // the recent ones, oldest first
  PlanFacts plan_facts(const plan::SessionPlan& session) const;
  PlanEstimate plan_estimate(const PlanQuery& q, const plan::SessionPlan& session) const;
  // Whether a request plan of `experts` a layer and `rows`-row prefill passes fits the device for `session` (holding
  // its lease) beside the full-context sessions the load planned: the test a plan_estimate candidate takes, the session
  // placed anew in the room left, or kept in its placement where `same_place` (a candidate at other rows).
  bool plan_fits(const plan::SessionPlan& session, int experts, int rows, bool same_place = false) const;
  // Whether a request plan of `to` (a split, pass rows and the session's placement there) is one a move was undone
  // for, with the engine and `session` where they were then (plan_estimate passes it over, at the split it is at as at
  // any other).
  bool plan_refused(const plan::SessionPlan& session, const plan::PlanPoint& to) const;
  // At a request's boundary (Generation::start, after its prefix is reused and before its first pass, while it is the
  // only generation): the plan for it, moved to where it pays.  True where the session's state moved (to prepare it
  // again); *note says what was decided.
  bool plan_boundary(Session& s, const GenerateRequest& req, int reused, std::string* note);
  // Moves `s` and the residency to `target` (plan_estimate's) now, as plan_boundary does once it decides: only while
  // it is the only generation and its request boundary is not open.  `next`: the prompt about to run.  True where the
  // session's state moved (prepare it again; *out the change, recorded, with its measured time and bytes); false where
  // nothing moved (out->why).
  using NewPlannerLayerMeta = exec::LoadLayerMeta;
  // The target layers' residency a plan names where its experts differ between layers (the current layers' dense and
  // K/V placement kept); empty where they are the same on every layer (the uniform count says it all).
  std::vector<plan::LayerResidency> new_planner_residency_of_plan(const plan::OffloadPlan& plan) const;
  // Whether the plan puts any layer's dense weights or experts anywhere but where the open model has them now.
  bool new_planner_plan_changes_residency(const plan::OffloadPlan& plan) const;
  // The load kept this layer's experts wholly resident and the backend cannot change a layer it kept whole.
  bool new_planner_layer_experts_fixed(size_t layer) const;
  struct NewPlannerReplaceRequest {
    int gpu_layers = -1;
    int gpu_experts_per_layer = -1;
    int rows_per_pass = 0;
    std::vector<plan::LayerResidency> layer_residency;
    flyx_seq_layout layout{};
    bool has_layout = false;
    interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
    interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    bool own_row_buffers = false;
    bool has_order = false;
    bool has_cold_path = false;
    // When set and single_plan_prices is built, look up placement via pick_offload_plan.
    std::optional<plan::WorkKey> pick_key;
    plan::SessionKvState pick_session_kv;
    // Section 3 loan outward move: non-empty borrow tag (e.g. "borrow").
    // Validated by check_borrow_target_for_step_b; arms deferred_return on apply.
    std::optional<std::string> borrow_target;
    // Optional execution plan (cold_path / order / own_row_buffers) lowered for a
    // temporary loan pass inside apply_candidate without changing opened_placement.
    std::optional<plan::OffloadPlan> loan_exec_plan;
    bool in_place = true;
    bool another_request_open = false;
    bool move_requested = true;
    uint64_t return_bytes = 0;
    std::vector<int32_t> next_tokens;
    std::string why;
  };
  struct NewPlannerReplaceResult {
    plan::ApplyStatus status = plan::ApplyStatus::rejected;
    std::string reason;
    plan::ChosenCandidate active;
    std::optional<plan::OffloadPlan> picked_plan;
    uint64_t published_epoch = 0;
    std::string published_quote_id;
    bool moved = false;
    bool return_reserved = false;
    bool checked_before_move = false;
    bool applied_via_l4 = false;
    bool relayout_moved = false;
    uint64_t relayout_bytes = 0;
    // Non-owning handle to the temporary wide prefill plan allocated during a
    // Section 3 loan apply_candidate (freed by settle_replace_return before grow-back).
    flyx_plan* loan_plan = nullptr;
  };
  // Post-load in-place placement replacement (PR 4 Step B Part 2, P7):
  // Pass-boundary validation goes strictly through MemoryTable::check_plan,
  // and move-time execution/revalidation goes strictly through
  // MemoryTable::apply_plan / apply_candidate -> L4 four states.
  NewPlannerReplaceResult plan_replace(Session& s, const NewPlannerReplaceRequest& target);
  NewPlannerReplaceResult settle_replace_return(bool another_request_open = false);
  bool new_planner_active() const { return new_planner_.initialized; }
  const plan::ChosenCandidate& new_planner_active_candidate() const { return new_planner_.active; }
  uint64_t new_planner_epoch() const { return new_planner_.epoch; }
  const plan::PlanPrices* new_planner_single_plan_prices() const {
    return new_planner_.single_plan_prices ? &*new_planner_.single_plan_prices : nullptr;
  }
  std::optional<plan::MemoryReservation> new_planner_deferred_return() const {
    std::lock_guard<std::mutex> lock(borrow_mu_);
    return new_planner_.deferred_return ? std::optional<plan::MemoryReservation>(new_planner_.deferred_return->fence)
                                        : std::nullopt;
  }
  uint64_t new_planner_deferred_return_fence_bytes() const {
    return deferred_return_fence_bytes_.load(std::memory_order_acquire);
  }

  bool plan_move(Session& s, const PlanEstimate& target, const std::vector<int32_t>& next, const std::string& why,
                 PlanChange* out);
  // After a request: what it was and what it cost, for the next boundaries' expectations.
  void plan_observe(const PlanFacts& ran, int reused, int prompt, int output, const flyx_usage& usage);
  // A change made at the current request's boundary besides the layout (the planner's cold-path plan, type "cold"),
  // recorded with the layout's: the layout first, then the rest, one epoch increment for the boundary however many
  // change.  Returns the epoch it records under.
  uint64_t plan_record(PlanChange change);
  // Compares a clean non-host-K/V prompt within the probed depth range against a disk-cached pass-compute curve,
  // invalidating the cache file after consecutive large same-direction divergences so the next load re-measures.
  void observe_prefill_compute(int prompt_tokens, double prefill_ms);

  // Borrow-then-session lock acquisition shared by open_request,
  // end_prefill_borrow, and settle_borrow_return (rule 5). Public so the
  // deterministic lock-order test pins the acquisition order: borrow
  // (borrow_mu_), then session (session_mu_). Acquisition order is recorded
  // into bounded thread-local storage (two slots, overwritten per call):
  // no allocation, no timing. open_request, end_prefill_borrow, and
  // settle_borrow_return all take locks only through here.
  struct BorrowSessionLocks {
    std::unique_lock<std::mutex> borrow;
    std::unique_lock<std::recursive_mutex> session;
  };
  BorrowSessionLocks acquire_borrow_session_locks(bool wait);
  static constexpr int kLockOrderDepth = 2;
  static thread_local const char* lock_order_log_[kLockOrderDepth];
  static thread_local int lock_order_count_;
  // Test hook: the lock acquisition order recorded by the last
  // acquire_borrow_session_locks on this thread.
  static std::vector<std::string> recorded_lock_order_for_test();
  void set_hand_plan_for_test(const plan::HandPlan& hp) { hand_plan_ = hp; }

 private:
  // The per-request plans' state (request_plans.cpp).
  struct DynamicPlans {
    bool on = false;
    std::string off_why;       // why they are off (plan_dynamic_off)
    plan::KvTiers tiers;       // the load's
    plan::MemorySizeCalculator shape;    // the target's
    int experts = -1;          // resident experts a layer now
    int load_experts = -1;     // ... at load
    int high = 0;              // the most a split may take (the estimate's whole fit)
    // Prefill passes: the load's own rows (the passes a request's join whole, so their bits are the load's), and the
    // full-context sessions the room a wider pass takes leaves (the load's widening keeps as many: widen_prefill),
    // with the device room they take at the load's placement; widths: whether a request's plan may change them (no
    // --prefill-chunk).
    int base_rows = 0, planned = 2;
    // At load: the weights memory() reported, the weights' lease, the sessions' room and the K/V's host budget.  A
    // residency change sets the lease, the room and the host budget from these and the weights the device holds then
    // (plan_follow_weights), never step by step: a step refused or undone left them apart from what the device held
    // (an undone grow, its lease refused, left the lease the whole grow short; the host budget, raised by nothing past
    // the load's and lowered in full, lost every undone grow for good).
    uint64_t weights_at_load = 0, lease_at_load = 0, workspace_at_load = 0, room_at_load = 0;
    uint64_t host_at_load = 0, host_pageable_at_load = 0;
    // The most device bytes a residency change towards more experts took beyond the estimate's difference (pages are
    // placed a plane at a time: about 54 MB for one expert a layer more on Q2_K_XL, 71 MB for sixteen), measured on
    // the load's seed and on every move since: a plan that takes room prices it too (plan_candidate), so a move in
    // place does not run the device short part way.
    uint64_t overshoot = 0;
    std::map<int, uint64_t> measured_weights;  // live device weight bytes at splits the backend reached
    bool widths = false;
    flyx_open_options open{};  // the load's open options, for estimates at other splits
    std::string open_text;     // their backend options
    uint64_t estimate_free = 0, estimate_total = 0;
    uint64_t prefill_fixed_bytes = 0, prefill_row_bytes = 0;  // from estimate_load, for temporary borrow workspaces
    // A session's device bytes for each row its passes hold more (estimate_load's session_row_bytes: its window rings
    // and stagings hold a pass's rows). seq_size sizes a sequence at the passes lowered now.
    uint64_t session_row_bytes = 0;
    plan::LinkModel link;
    // Prompt passes timed from position 0 (time_borrow_passes at load, then each fresh prompt's first: note_pass_time).
    plan::PassTimes pass_times;
    double streamed_bytes = 0;  // per-pass streamed dense-layer bytes when dense layers are offloaded
    // A prefill borrow's temporary workspace: its lowering and its free, each a line in its bytes through the load's
    // timed temporary plans (time_borrow_passes) and the recent borrows' own (bytes, ms); the bytes each width's took.
    plan::WorkspaceCost workspace;
    std::map<int, uint64_t> borrow_ws_at;
    std::vector<std::pair<double, double>> ws_alloc_load, ws_free_load;
    std::deque<std::pair<double, double>> ws_alloc_recent, ws_free_recent;
    plan::SwitchPolicy policy;
    std::deque<plan::RequestSpan> recent;  // newest first
    std::deque<plan::RoundSample> rounds;  // the recent requests' decode, newest first (plan::fit_rounds)
    // The recent moves' measurements the price follows (link.switch_scale, link.relayout_ms and
    // link.state_bytes_per_ms, their lower medians): each page move's residency time over its pages' price (the seed's
    // own, 1, first), each move's time beside its residency and state (the first move's apart: it may carry a first
    // capture, counted only until another), and each move's state transfer rate (bytes each way per ms, seeded from
    // load calibration when available).
    std::deque<double> scale_samples{1.0}, relayout_samples, state_rate_samples;
    double first_relayout_ms = -1;
    double output_ewma = 0;    // a reply's tokens (0: none seen)
    double tokens_per_round = 1;
    double rows = 1;           // a decode round's rows (1 + drafts verified)
    uint64_t epoch = 0;
    std::deque<PlanChange> changes;
    int since_switch = 1 << 20;  // requests since the last switch
    uint64_t boundary = 0, epoch_boundary = 0;  // request boundaries so far, and the one the epoch last moved at
    int last_direction = 0;      // the last switch's: +1 towards more experts, -1 fewer
    // Moves undone (plan_move): the split, passes and placement they went for (the estimate's), and where the engine
    // and the session were then (their split, passes and placement, the device memory free).  A plan does not choose
    // one again while those are the same (plan_estimate): it would cost the move both ways again for nothing.
    struct Refused {
      int experts = -1, rows = 0, to_positions = 0, to_hosted = 0;
      int from_experts = -1, from_rows = 0, positions = 0, hosted = 0;
      uint64_t available = 0;
      // Short of room part way: a move up, the device's (no split as large either, at any width); a move down, the
      // host's (no split as small either while the sessions hold no less host memory than `sessions_host`).
      bool short_of_room = false;
      uint64_t sessions_host = 0;  // the sessions' host leases when it was undone
    };
    std::deque<Refused> refused;  // newest first, a few
  };
  // A prefill borrow: the wide plan and the experts borrowed for it, the session's whose generation took it (owner).
  // borrow_mu_ guards the fields that are not atomic against another thread's begin, end or settle; only the owner's
  // thread reads the wide plan, and only it (or the engine's destructor) frees it.
  //
  // Track D: every placement change (borrow, return, settle) runs through L4
  // apply_candidate / settle_return, which admit or refuse atomically and end
  // in exactly one of applied / rejected / return_later / isolated. Lock order
  // is borrow (borrow_mu_), then session (session_mu_): see
  // acquire_borrow_session_locks, whose order the deterministic lock-order
  // test pins. Return-page memory stays reserved through return_fence_bytes
  // (the L2-quoted return space, enforced on session admission while due),
  // never through a scope-guard lease.
  struct PrefillBorrow {
    std::atomic<const Session*> owner{nullptr};
    std::atomic<bool> active{false};
    flyx_plan* wide_plan = nullptr;
    int wide_chunk = 0;
    int base_experts = -1;     // the split the borrow returns to
    int current_experts = -1;  // the split borrowed right now
    uint64_t borrow_bytes = 0;
    uint64_t ws_bytes = 0;
    uint64_t base_weights = 0;      // device weights before the borrow (settle verify_new target)
    uint64_t borrowed_weights = 0;  // device weights while borrowed (settle verify_old)
    Lease workspace_lease;     // the wide plan's workspace admission: released at end even when the return defers
    // L2-quoted return space, held out of session admission while the return
    // is due. Atomic so session admission (reserve_session, which must never
    // take borrow_mu_ under session_mu_) can enforce the fence race-free.
    std::atomic<uint64_t> return_fence_bytes{0};
    // The applied borrow's L2 bill (prior placement id, return fence) and exact
    // source layout: the settle re-quote binds this recorded split and layout,
    // never a re-derived one or an incoming session's layout.
    std::optional<plan::MemoryNeeded::CandidateQuote> applied_borrow;
    std::optional<flyx_seq_layout> applied_source_layout;
    std::vector<int32_t> applied_source_kv_dev_pos;
    std::vector<int32_t> applied_source_kv_copy_host;
    int applied_base_rows = 0;
    std::atomic<bool> yield_requested{false};
    // A torn (unverifiable) move quarantined the residency split: no further
    // borrow, prefill, or decode runs on the torn state.
    bool tainted = false;
    std::atomic<bool> isolated{false};
    std::string isolated_reason;
  };
  enum class BorrowAttempt { kApplied, kNotApplied, kIsolated };
  enum class SettleAttempt { kApplied, kDeferred, kIsolated };
  // Back to `base` from `from` experts a layer. Track D routes every borrow and
  // return placement change through L4 (apply_candidate / settle_return),
  // which end in exactly one of applied / rejected / return_later / isolated;
  // the old direct-residency retry ladder (return_lent_experts) is deleted.
  // L4's move callback reports the backend's own rc (0 moved, 1/2 retryable
  // refusal, other torn), and the Engine's per-candidate loop below takes the
  // next candidate on OOM. Holds the borrow and session admission locks.
  // The quote a borrow attempt bills (fresh table, explicit source layout),
  // and the L4 backend wiring a borrow or return move runs on.
  plan::MemoryTable::ObservedCandidateSizing observe_borrow_candidate_sizing(
      const plan::QuoteRequest& qr, int anchor_experts, bool zero_workspace) const;
  std::optional<plan::MemoryTable> make_borrow_table(const plan::QuoteRequest& qr, int anchor_experts,
                                                   bool zero_workspace, std::string* err);
  SettleAttempt settle_borrow_via_l4_locked(bool another_request_open, int rows, std::string* note);
  // L2 identity helpers for borrow quotes (identity only: the table computes
  // the real bills from live backend quotes; the engine binds these exact
  // strings as prior/current across borrow and settle).
  int borrow_weight_layers() const;
  std::string base_split_id(int layers, int experts, const flyx_seq_layout& layout, int rows) const;
  std::string borrowed_split_id(int layers, int experts, const flyx_seq_layout& layout, int rows) const;
  // Live machine room for borrow quotes and L4 snapshots (device free plus
  // split host budgets, same math the table backend serves).
  std::optional<plan::MemoryTable::AvailableMemory> borrow_live_room() const;
  // Estimated {device, host} weight bytes at `experts`, adjusted for observed
  // shrink shortfalls: the single source the borrow prices and the L2 move
  // bill use (both backend-estimate-derived, never core-summed).
  std::function<std::optional<std::pair<uint64_t, uint64_t>>(int)> borrow_weights_fn(int base_experts) const;
  // Whether a borrow return is still due: the borrow ended with pages out.
  // Derived from atomics only (never a separate flag): no active borrow and
  // a positive fenced return. reserve_session enforces the fence without
  // taking borrow_mu_, so no lock-order inversion is possible here.
  // A residency change from `from` to `to` experts that took the backend `ms`: a sample of the link's switch_scale
  // against its pages' price (the estimates' difference, the way's rate and fixed time), as a request plan's move.
  void note_page_price(int from, int to, double ms);
  void note_page_price_locked(uint64_t planned, double ms, plan::PageWay way);  // under plan_mu_
  // Times prompt passes at load, before any session, as a borrow runs them (plan::PassTimes): the load's pass, then twice
  // as wide on temporary plans, borrowing what each needs, through the widths request plans take and on while a row
  // gets cheaper; their lowerings and frees are the workspace's first cost points.  Without them no borrow is priced.
  // False where the borrowed pages did not come back to the load's split.
  bool time_borrow_passes(const flyx_open_options& opened);
  BorrowAttempt begin_prefill_borrow_locked(Session& s, int from, int to, std::string* note);
  plan::BorrowRequest prefill_borrow_request(const plan::SessionPlan& session, int from, int to, int base_rows,
                                        int max_rows, plan::PassTimes* pass_times) const;
  void note_weight_bytes(int experts, uint64_t bytes);
  bool plan_verify_residency(int experts, const flyx_memory_info& observed, int anchor_experts,
                             const flyx_memory_info& anchor, std::string* why = nullptr) const;
  bool plan_verify_residency_weights(int experts, uint64_t observed, int anchor_experts, uint64_t anchor,
                                     uint64_t granularity, bool reported = false) const;
  void isolate_plan_residency(std::string reason);
  uint64_t shrink_bytes(int from, int to, uint64_t estimate) const;
  uint64_t prefill_borrow_host_room() const;
  // The text timed prompt passes read (the pass compute probe's and time_borrow_passes'), its tokens repeated to `n`.
  std::vector<int32_t> probe_pass_tokens(int n) const;
  void note_workspace(double bytes, double alloc_ms, double free_ms);  // < 0: not timed; refits, takes plan_mu_
  uint64_t borrow_workspace_at(int rows) const;
  // A split's weights on the device and the host bytes its offloaded weights take (the backend's estimate; cached).
  // Only differences between two splits are read, as what a residency change moves (memory()'s weights): the load's
  // runtime floor (min_runtime_bytes) is no part of it, since a running load's runtime does not follow its weights.
  std::optional<std::pair<uint64_t, uint64_t>> plan_weights_at(int experts) const;
  // The weights' lease, the sessions' room and the K/V's host budget where the device holds `weights` (memory()), from
  // the load's: the lease records what the device holds even past the budget (false, *why: the budget did not hold
  // it); the host budget gives the pinned pages the experts left on the host theirs, never more than the load's.
  bool plan_follow_weights(uint64_t weights, std::string* why);
  void plan_update_session_room();
  // `target` is not chosen again from where the engine is (`from_experts`, `from_rows`) and `session` is (plan_refused).
  void plan_remember_refused(const PlanEstimate& target, int from_experts, int from_rows,
                             const plan::SessionPlan& session, bool short_of_room = false);
  void setup_request_plans(const plan::KvTiers& tiers, int resident_experts, bool fit_experts, bool requested,
                           const flyx_open_options& estimate, const flyx_open_options& opened, int session_limit);
  // The engine's plan for a request with `span` on `session`, by the estimates (no move): the plan point and the
  // session's plan there; false where none fits.
  // own_held: the session's leases are still held (its own room counts as free for it). keep: keep its placement.
  // A kept sequence keeps its bill too. A replacement at the active width is sized again. sized_rows: the pass rows
  // session.size was taken at (0: the passes lowered now); a sequence for wider passes takes their rows' growth.
  bool plan_candidate(const plan::SessionPlan& session, bool own_held, int experts, int rows, plan::PlanPoint* point,
                      plan::SessionPlan* placed, uint64_t* room_left, bool keep = false, bool reallocate = false,
                      int sized_rows = 0) const;
  // The shared workspace with prefill passes of `rows` rows: as measured at that width (workspace_at_), else on the
  // line through the two nearest measured ones (through 0 and the one where only one is: the buffers grow with the
  // rows).
  uint64_t workspace_at(int rows) const;
  // Prefill passes of `rows` rows from now on (whole passes of the load's joined: the same bits), the shared buffers
  // and the workspace's lease following: lowered wider first (the buffers grow), or after the wider plan went (they
  // shrink, over VMM).  Only while no request runs (a request's plan, plan_move).  False with *err: the passes as
  // they were.
  bool set_pass_rows(int rows, std::string* err);
  std::map<int, uint64_t> workspace_at_;  // the workspace measured with prefill passes of so many rows
  // The widths a request's plan prices a prefill pass at: the load's rows and their doublings up to 4,096 and the
  // context, and the current width.
  std::vector<int> plan_widths() const;
  plan::PlanPoint plan_point(const plan::SessionPlan& session, int experts) const;
  // The backend's cold routes a token at every split (expert_cold_routes, ABI 71) into dyn_.shape, where it reports
  // them: the placement's routing profile moves with the requests.
  void plan_refresh_routes();
  // The request plans' link at load, measured: the backend's copy rate (host_copy_rate, ABI 71, else link_rate) for the
  // reads it prices, a step of `seed_step` experts a layer's residency down and back (set_expert_residency) for a
  // move's rate and fixed time each way, and the passes and temporary plans a prefill borrow runs (time_borrow_passes).
  // False (*err) if the residency seed failed to return to the load's split.
  bool plan_seed_link(int seed_step, uint64_t granularity, const flyx_open_options& opened, std::string* err);
  std::string plan_text(const plan::PlanPoint& p) const;
  mutable std::mutex plan_mu_;  // dyn_'s history and records; the moves themselves run on the generation's thread
  mutable std::map<int, std::pair<uint64_t, uint64_t>> plan_weights_;
  DynamicPlans dyn_;
  PrefillBorrow borrow_;
  mutable std::mutex borrow_mu_;

  // The request forced to a shape (set_forced_shape): the shape, the session whose request runs it, its plan and the
  // residency to return to.  Guarded by borrow_mu_ like the borrow it stands beside; owner and active are atomic.
  struct ForcedShapeState {
    std::atomic<bool> active{false};
    std::atomic<const Session*> owner{nullptr};
    ForcedShape shape;
    flyx_plan* plan = nullptr;
    int width = 0;
    // Cached forced prefill plan reused across requests under a paged resource plan (when Class 5 owns row banks,
    // owned_prefill_alloc holds only DevParams/token indices, <= 2 MiB, avoiding per-request lower + plan_free).
    flyx_plan* cached_plan = nullptr;
    const flyx_bmodel* cached_plan_bm = nullptr;
    int cached_width = 0;
    interfaces::PrefillOrder cached_order = interfaces::PrefillOrder::pass_by_pass;
    int cached_sub_rows = 0;
    std::vector<LayerShape> default_layers;  // the residency before the first forced request
    bool has_default = false;
    bool return_due = false;  // a return end_forced_shape could not make inside its request
    ForcedShapeReport report;
    uint64_t captures_before = 0;
    double capture_s_before = 0;
  };
  ForcedShapeState forced_;
  mutable std::vector<flyx_node> shape_nodes_;
  // The forced shape's open and return, under borrow_mu_ then session_mu_ (open_request's locks).
  std::optional<int> begin_forced_shape_locked(Session& s, std::string* note);
  bool settle_forced_return_locked(std::string* note);
  void note_forced_memory(int point);
  // The per-layer residency a movable open binds for the placement `oo`'s scalar caps name (engine.cpp).
  void append_prefill_workspaces(plan::PlanFacts& facts, int width) const;
  Session* planned_shape_owner_ = nullptr;  // guarded by borrow-then-session locks
  std::vector<LayerShape> planned_shape_return_;
  bool movable_open_layout(const flyx_open_options& oo, std::vector<flyx_layer_residency>* layers,
                           std::vector<int32_t>* experts, std::span<const NewPlannerLayerMeta> meta = {}) const;
  struct ExpertArithmetic {
    int experts;
    bool cpu_arithmetic;
    bool matches(const ExpertArithmetic& other) const {
      return cpu_arithmetic == other.cpu_arithmetic && (!cpu_arithmetic || experts == other.experts);
    }
  };
  // The free GPU and host memory a loaded drafter-free load's answer holds at (engine.cpp's PlainProbeRecord), from its
  // own placement; ram_now: the available host memory the caller measured before the load.  pin_need: the page-locked
  // memory that load takes beside what the process held before it opened (its own pins and its session's), which the
  // process's cap must leave room for (flyx_backend_api::host_pinned); 0 where nothing capped it.  runtime: the GPU
  // memory that load held past its weights and workspace (the device's free memory and the process's, less the free
  // figure the GPU bounds are on), so that another load's figures give plain decoding's; UINT64_MAX: not known.
  struct MemoryBounds {
    uint64_t vram_lo = 0, vram_hi = 0, ram_lo = 0, ram_hi = 0, pin_need = 0, runtime = UINT64_MAX;
  };
  struct PlainLoad {
    bool probed = false, rounded_qsa = false;
    std::optional<ExpertArithmetic> experts;
    // The answer came from an earlier load's record (cache_dir, cache_key), not from a drafter-free load this time;
    // no_cache: load the target alone whatever the records hold (a load that took a record and failed).
    bool cached = false, no_cache = false;
    std::string cache_dir, cache_key;
    // The drafter-free load's answer as its record holds it, kept once the load it was taken for opens (a load that
    // fails leaves no record to fail with again).
    std::string record;
    // A cached answer's bounds, and the page-locked memory the process held before this load opened: checked again
    // once the drafted load has opened (Engine::plain_record_holds_open).
    MemoryBounds bounds;
    uint64_t pinned_before = 0;
  };
  // pinned_before: the page-locked memory the process held before the load opened (host_pinned's usage).
  MemoryBounds plain_probe_bounds(uint64_t ram_now, int session_limit, uint64_t pinned_before) const;
  // What qsa_auto_rounded_sink_ holds for a load of `target` opened with `opened` (its K/V precision among them) and
  // `backend_options` at context `ctx`: the first QSA sink where the backend's automatic store rounds the positions it
  // keeps in host memory, else 0.  Both load paths ask it: the legacy load of its drafter-free target before plain
  // decoding's probe, the unified load of the model it finally opened.
  int qsa_auto_rounding_sink(const flyx_model_desc& target, flyx_open_options opened,
                             const std::string& backend_options, int ctx) const;
  // The process's page-locked memory and its cap (flyx_backend_api::host_pinned; cap 0: nothing caps it).  false: not
  // known (the backend failed to tell).
  bool host_pinned(uint64_t* usage, uint64_t* cap) const;
  // Whether a cached answer still holds at the memory this opened load measures: the free GPU memory plain decoding's
  // load would place at now (the device's free memory and the process's, less what that load held past its weights and
  // workspace) and the page-locked cap now beside what the process held before this load opened.  *why: what does not
  // hold, or with -v what does.
  bool plain_record_holds_open(const PlainLoad& plain_load, std::string* why) const;
  // The target-only QSA probe also returns the expert arithmetic of the load it kept.
  bool load_with_expert_fit(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit,
                            std::optional<ExpertArithmetic>* expert_fit);
  // joint_lowered_: the joint fit kept fewer experts than the weights' fit (retry without the joint fit on failure).
  bool load_impl(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit,
                 bool warn_deprecated, PlainLoad& plain_load, std::optional<ExpertArithmetic>* expert_fit);
  // Step A straight-line new-planner load behind FLYX_USE_NEW_PLANNER.
  // Called unconditionally from load_impl when the flag is on (never falls back
  // to the legacy reopen loop). Quotes the whole feasible set once, builds
  // PlanTable & picks via pick_offload_plan over SpeedTable measurements,
  // enforces L4 admission, opens once, and checks readiness second; fails cleanly
  // with fit_refusal_reason on any miss (zero reopen, zero old-cache reads).
  bool load_with_new_planner(const plan::KvTiers& tiers, const interfaces::ModelOptions& base_mo,
                             const std::vector<std::string>& later_drafters,
                             const std::string& clean_backend_opts, int vdev_abi, int vquant_abi,
                             int dw_abi, int session_limit, bool requested_trees, bool ahead_started,
                             std::string* err);
  // First-principles unified load for models exposing a ModelTree on CUDA:
  // opens a metadata-only backend skeleton (paged_skeleton=1, zero target weight I/O, zero LayerRing/MappedExperts),
  // reserves VAs + probes exact packed object bytes (phase=3), probes hardware speeds, solves the initial prefill
  // placement from Tier::Disk via UnifiedPlanner, materializes all weights in a single sequential file sweep directly
  // into their final VRAM/Pinned/Pageable slabs (phase=2), seeds RoundCosts from equations, and publishes phase=0.
  bool load_unified(const plan::KvTiers& tiers, const interfaces::ModelOptions& base_mo,
                    const std::vector<std::string>& later_drafters,
                    const std::string& clean_backend_opts, int vdev_abi, int vquant_abi,
                    int dw_abi, int session_limit, bool requested_trees, bool ahead_started,
                    std::string* err);
  // What the calibration's scratch sequence timed at its end (a state through host memory and back): the request
  // plans' seed of a move's state (setup_request_plans).
  spec::ScratchTimes calib_times_;
  bool joint_lowered_ = false;
  bool load_backend(std::string* err);
  bool build_and_calibrate_plans(double* t_plans, double* t_rounds, std::string* err);
  // Times every round plan on the lowered plans (spec::time_rounds) and seeds the chooser's costs (RoundCosts): the
  // one place round_ms_, round_timed_, round_ms_per_token_ and costs_chosen_ are set, for both load paths.
  bool time_load_rounds(std::string* err, const spec::CalibrationBindings* bindings = nullptr);
  bool time_bound_load_rounds(std::string* err);
  // Seeds RoundCosts directly from ExactStepWorkModel + HardwareSpeeds + solved decode layout (<1 ms, zero dummy
  // calibration passes); RoundCosts::observe() refines every round's exact latency online during real generation.
  bool seed_unified_round_costs(const plan::UnifiedPlan& decode_plan, const interfaces::ResourceManifest& manifest,
                                std::string* err);
  void refresh_cold_layer_caps();
  bool layer_major_passes(std::string* err);  // after the elastic fit: prefill_rows_like
  bool round_refused(int rc, std::string* err);
  size_t plain_round() const;  // plain decoding's round among plans_.rounds (SIZE_MAX: none)
  // The prompt the load's rounds are timed on (build_and_calibrate_plans) and its prefill warm-up runs on, its last 64
  // tokens at most.
  std::vector<int32_t> calibration_prompt() const;
  // What the calibration's scratch sequence must leave the device (the memory plan's reserve), and what it lacked.
  uint64_t scratch_keep_ = 0, scratch_short_ = 0;
  // The calibration prompt's prefill timed once warm (spec::time_rounds, warm_rounds: its rows in one pass): a prompt
  // pass's cost beside its rows' (the request plans' price of a pass, plan_seed_link).
  double calib_pass_ms_ = 0;
  int calib_pass_rows_ = 0;
  // Of the workspace, what narrower prefill passes keep on the device (memory()'s workspace_kept: the shared buffers'
  // memory a session's strata pool maps), read at each request plan's estimate and move.
  mutable uint64_t ws_kept_ = 0;
  // The plans lowered and their rounds timed (build_and_calibrate_plans), again after each step of what the backend
  // keeps only to run faster (a second copy of the head: the same output, slower; e.g. an 8 GB card beside a desktop)
  // is given back, where lowering finds no room for the prefill buffers; the time over every pass in lower_ms_ and
  // timed_ms_.
  bool lower_and_time(std::string* err);
  // One step of what the backend keeps for speed given back (flyx_backend_api::trim, counted in given_back_), the
  // plans freed to be lowered again; false when nothing is left to give.
  bool give_back();
  bool plan_memory(plan::KvTiers* tiers, int session_limit, int* asked_ctx, std::string* err);
  // What widen_prefill prices passes the ladder shortened by, where they would take room the session's placement
  // holds: the model's shape (plan::request_cost), the split's resident experts a layer, the bytes every prefill pass
  // streams over the link whole (the dense layers left in host memory) and the rows the passes had before the cut.
  struct PassPrice {
    plan::MemorySizeCalculator shape;
    int experts = 0;
    double streamed_bytes = 0;
    int rows = 0;
    uint64_t prefill_row_bytes = 0;
    uint64_t session_row_bytes = 0;
    plan::LinkModel link;
    plan::PassCompute compute;
  };
  bool widen_prefill(const plan::KvTiers& tiers, int keep_sessions, int& retry_rows, int most_rows,
                     const PassPrice* restore = nullptr);
  // What this load's attempts saw passes of so many rows take: the shared workspace (memory(), once their plans were
  // lowered) and a whole session at the load's context beside them (account()'s), the least seen for each (a plan
  // lowered after a wider one in the same open reports the wider's buffers).  widen_prefill prices wider passes by
  // them rather than by scaling the workspace it has.
  std::map<int, uint64_t> whole_session_at_;
  void log_memory_plan(int asked_ctx) const;
  // FLYX_KV_AUTO's measured switch (prepare_strata_advice): the rounds as the load timed them; `dir` keeps the
  // record directory's name alive for the call.
  flyx_strata_request strata_request(std::string* dir) const;

  EngineOptions opt_;
  ModelFile file_;
  Tokenizer tok_;
  ChatTemplate chat_;
  std::shared_ptr<const ThinkingBudget::Refusals> thinking_refusals_[2];  // without calls, with
  std::unique_ptr<os::DynLib> lib_;
  const flyx_backend_api* api_ = nullptr;
  std::string backend_name_;
  flyx_device_info device_{};
  bool roomy_ = false;
  std::unique_ptr<interfaces::Model> model_;          // the file as blocks, with the drafters in use
  flyx_bmodel* bm_ = nullptr;
  mutable const flyx_bmodel* cached_prefill_launch_bm_ = nullptr;
  mutable int cached_prefill_launch_rows_ = 0;
  int prefill_align_ = 1, prefill_chunk_ = 1024;
  mutable std::atomic<int> per_request_forced_rows_{0};  // bench per-request forced width (0: none), see above
  bool has_full_width_sample_ = true;
  int unmerged_chunk_ = 0;  // The load's own chunk where wider passes join it (prefill_base()).
  bool layer_major_widened_ = false;  // layer_major_passes widened prefill_chunk_ beyond the plain-pass workspace fit
  int prefill_cap_ = 0;  // the elastic load's cap on prefill passes of an automatic size (0: none)
  int cost_rows_ = 0;    // the cost fit's prefill pass rows (cost_fit=on, core/plan/load_fit.h; 0: the automatic size)
  // The backend's wider automatic prefill passes for the load's target on this device (its estimate's, ABI 88), which
  // prefill_chunk_for and max_auto_prefill_rows take: the target alone's, so plain decoding and every drafter's load
  // take one rule; none without an estimate.
  WidePrefill wide_prefill_;
  plan::Plans plans_;
  std::string drafter_ = "none";            // drafter(): the model's drafters whose rounds the plans have
  std::string active_draft_weights_;        // effective drafter weights precision (nvfp4/q8/exact, or empty)
  std::vector<LoadAdjustment> load_adjustments_;  // automatic VRAM adjustments applied during load()
  std::vector<double> round_ms_;            // measured cost of each round plan (core/speculation)
  std::vector<bool> round_timed_;           // ... whether each was timed (not time_rounds' 1.0 stand-in)
  std::vector<double> lookup_ms_;           // measured cost of each lookup plan (core/speculation)
  std::vector<double> round_ms_per_token_;  // ... more for every token of context past round_ms_at_
  mutable SharedTokens round_tokens_;
  mutable RoundCosts round_costs_, lookup_costs_;  // round_costs(), lookup_costs()
  bool costs_chosen_ = false;                       // ... learned (build_and_calibrate_plans)
  mutable std::mutex generations_mu_;               // a generation's beginning and end, while_sole_generation
  mutable std::atomic<int> generations_{0};         // generations(), generation_epoch()
  mutable std::atomic<uint64_t> generation_epoch_{0};
  int round_ms_at_ = 0, round_ms_again_at_ = 0;
  uint64_t files_id_ = 0;  // the model's files by name, size and time (flyx_strata_request::plan_id)
  // The backend library's file by path, size and time (a backend linked into the core: "built in" and the core's), and
  // the core's own file (the executable, or the library a binding loaded).
  std::string backend_build_, core_build_;
  // Measures H2D pinned staging rate (ABI 65 link_rate) once per load when the load actually moves weights or K/V over
  // the host-device link; skipped on fully resident loads.
  void measure_link_rate();
  double link_bytes_per_ms_ = 0;  // measured H2D pinned staging rate (ABI 65 link_rate; 0 = fallback)
  bool link_rate_probed_ = false;
  uint64_t refit_vram_paid_ = 0;    // total persistent VRAM charged across Attempt 1 open+lower+probe (pre-open credit)
  uint64_t measure_vram_paid_ = 0;  // persistent VRAM charged specifically by probe prefill() calls (post-open credit)
  // Cached pass-compute curve metadata for runtime staleness detection (self-heals noisy/stale records).
  std::mutex pass_compute_mu_;
  bool pass_compute_from_cache_ = false;
  std::string pass_compute_cache_dir_;
  std::string pass_compute_cache_key_;
  plan::PassCompute pass_compute_cached_;
  plan::MemorySizeCalculator pass_compute_shape_;
  int pass_compute_experts_ = 0;
  double pass_compute_streamed_bytes_ = 0;
  double pass_compute_rate_ = 0;
  int pass_compute_stale_streak_ = 0;
  int pass_compute_stale_dir_ = 0;
  // Opt-in shadow wall samples (FLYX_USE_NEW_PLANNER only): scoped whole-pass
  // timings recorded in the probe loop with their real timed identity.
  // Generation-checked via shadow_version_ (bumped on retry/reopen).
  // Generation-checked via shadow_version_ (bumped on retry/reopen).
  struct NewPlannerWallSample {
    uint64_t load_attempt_id = 0;
    int rows = 0;
    double ms = 0;
    std::string candidate_id;
  };
  std::vector<NewPlannerWallSample> new_planner_wall_quotes_;
  uint64_t new_planner_load_attempt_ = 0;
  void invalidate_new_planner_wall_quotes() {
    ++new_planner_load_attempt_;
    ++shadow_version_;
    new_planner_wall_quotes_.clear();
    // A retry or reopen must not leak stale load placement state: the next
    // shadow quote re-resolves and re-records it, else stays unavailable.
    shadow_snapshot_.valid = false;
    shadow_snapshot_.gpu_layers = -1;
    shadow_snapshot_.gpu_experts_per_layer = -1;
    if (plan::use_new_planner() && plan_shadow_) plan_shadow_->advance_shadow_version(true);
    resource_plan_bm_ = nullptr;
    active_resource_phase_ = -1;
    backend_weight_bytes_by_key_.clear();
    load_kv_geometry_.clear();  // the closed or replaced model's: a reopen asks its own
  }
  // ONE owned, generation-checked snapshot for shadow (P6). Bumped on retry/
  // reopen, live apply, borrow/return, and request-boundary
  // residency change. Default path never touches it.
  ShadowSnapshot shadow_snapshot_;
  std::atomic<uint64_t> shadow_version_{0};
  double strata_spent_ms_ = 0;  // the load's time measuring AUTO's switch so far (flyx_strata_request::spent_ms)
  double lower_ms_ = 0, timed_ms_ = 0;      // the load's lowering and timing of the plans, over every pass
  uint64_t given_back_ = 0;                 // bytes the backend gave back at load (trim)
  std::vector<int> round_trunks_;
  std::vector<int32_t> eos_;
  int model_max_new_ = 0;  // the model file's own (default_max_new_tokens)
  Grammar grammar_;
  std::mutex grammar_mu_;
  mutable vision::VisionCache vision_cache_;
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
  // Serializes session sizing and reservation with replanning and borrow transfers. A permanent move can
  // reenter it to attach the replacement sequence. Pending allocations keep their width after reserving.
  mutable std::recursive_mutex session_mu_;
  std::atomic<int> session_allocations_{0};
  // The committed sessions' budget (exec::CommittedSessionBills): N from the load's session limit, the owners the
  // Session side notes, and B1/Bn cached per sizing.  session_bills_mu_ is a leaf: taken after session_mu_ (tried) and
  // never held while another engine lock is taken.
  std::atomic<int> committed_sessions_{1};
  std::atomic<int> paged_owners_{0};
  struct SessionBillCache {
    bool valid = false;
    uint64_t epoch = 0;  // session_bill_epoch_ the bills were probed at
    exec::CommittedSessionBills bills;
  };
  mutable std::mutex session_bills_mu_;
  mutable SessionBillCache session_bills_;
  // The two dry builds (OWNER, OFF) of `layout`; false with *err where seq_size refused even the layout as given.
  bool probe_session_bills(const flyx_seq_layout& layout, exec::CommittedSessionBills* out, std::string* err) const;
  void store_session_bills(const exec::CommittedSessionBills& bills, uint64_t epoch) const;
  void invalidate_session_bills() const;
  std::atomic<uint64_t> host_mapped_{0};
  uint64_t host_weight_bytes_ = 0;  // host_weight_bytes()
  LoadReads::Record load_reads_;    // load_reads()
  std::unique_ptr<PlanShadow> plan_shadow_;
  // Step 4 planner components (initialized ONLY when FLYX_USE_NEW_PLANNER is ON).
  std::unique_ptr<exec::PlanTraceWriter> step4_plan_trace_;
  std::unique_ptr<exec::LiveMeasurementSink> step4_sink_;
  std::unique_ptr<exec::PlanPricesManager> step4_prices_mgr_;
  bool new_planner_speed_injected_ = false;
  std::string step4_cache_dir_;
  exec::StartupCacheIdentity step4_cache_id_;
  exec::RoundDistribution step4_round_dist_;
  std::vector<plan::DecodeRoundMeasurement> step4_decode_timings_;
  std::vector<plan::OffloadPlan> step4_captured_graphs_;
  mutable std::atomic<uint64_t> step4_next_unit_id_{1};
  mutable std::atomic<uint64_t> step4_next_gen_id_{1};
  struct Step4PrefillPlanKey {
    int rows = 0;
    interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
    bool own_row_buffers = false;
    bool operator==(const Step4PrefillPlanKey&) const = default;
  };
  struct Step4RoundPlanKey {
    int width = 0;
    int drafter = -1;
    bool given = false;
    bool tree = false;
    bool adaptive = false;
    interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    bool operator==(const Step4RoundPlanKey&) const = default;
  };
  mutable std::mutex step4_cache_mu_;
  std::vector<std::pair<Step4PrefillPlanKey, flyx_plan*>> step4_prefill_plan_cache_;
  std::vector<std::pair<Step4RoundPlanKey, flyx_plan*>> step4_round_plan_cache_;
  std::shared_ptr<const plan::MemoryTable> step4_runtime_table_;
  std::optional<plan::BakedState> step4_runtime_baked_;
  std::optional<plan::PlanFacts> step4_layout_facts_;
  std::optional<plan::PlanFacts> step4_loan_facts_;
  plan::PassDtypes step4_runtime_dtypes_{};
  int step4_moe_prefill_min_rows_ = 0;
  int step4_gdn_round_max_rows_ = 0;
  plan::SpeedTable new_planner_speed_;
  std::vector<std::pair<std::string, std::string>> new_planner_stage_kernels_;
  std::vector<plan::LayerResidency> loaded_layer_residency_;
  std::vector<int32_t> loaded_kv_device_positions_;
  std::vector<int32_t> loaded_kv_copy_host_;
  struct NewPlannerState {
    bool initialized = false;
    std::unique_ptr<plan::MemoryTable> table;
    std::optional<plan::PlanPrices> single_plan_prices;
    plan::ChosenCandidate active;
    int gpu_layers = 0;
    uint64_t epoch = 0;
    std::string quote_id;
    uint64_t last_backend_epoch = 0;
    plan::KvTiers tiers{};
    flyx_seq_layout current_layout{};
    std::vector<int32_t> kv_dev_pos;
    std::vector<int32_t> kv_copy_host;
    std::vector<plan::LayerResidency> layer_residency;
    std::vector<NewPlannerLayerMeta> layer_meta;
    plan::MemorySizeCalculator shape_calc{};
    int n_layers = 0;
    int max_experts = 0;
    bool has_device_budget = false;
    bool exact_load = false;
    bool whole_layers_fixed = false;  // backend ability: a layer the load kept whole cannot give experts up
    bool pinned_load = false;
    int vdev_abi = 0;
    int vquant_abi = 0;
    int dw_abi = 0;
    std::string open_opts_text;
    struct DeferredReturn {
      plan::MemoryReservation fence;
      plan::MemoryNeeded::CandidateQuote source_quote;
      plan::MemoryNeeded::CandidateQuote target_quote;
      plan::ChosenCandidate source_active;
      plan::ChosenCandidate target_active;
      int source_gpu_layers = 0;
      int target_gpu_layers = 0;
      flyx_seq_layout source_layout{};
      flyx_seq_layout target_layout{};
      std::vector<int32_t> source_kv_dev_pos;
      std::vector<int32_t> source_kv_copy_host;
      std::vector<int32_t> target_kv_dev_pos;
      std::vector<int32_t> target_kv_copy_host;
      std::vector<plan::LayerResidency> source_layer_residency;
      std::vector<plan::LayerResidency> target_layer_residency;
      int source_rows_per_pass = 0;
      int target_rows_per_pass = 0;
      std::vector<int32_t> target_next_tokens;
      // Temporary wide plan owned by an active Section 3 loan; freed before grow-back.
      flyx_plan* temp_plan = nullptr;
    };
    std::optional<DeferredReturn> deferred_return;
    std::optional<flyx_memory_info> last_verified_memory;
  };
  NewPlannerState new_planner_;
  std::atomic<uint64_t> deferred_return_fence_bytes_{0};
  std::optional<plan::MemoryTable::AvailableMemory> new_planner_live_available(bool has_device_budget) const;
  std::vector<int32_t> new_planner_layer_experts(int cap, const std::vector<plan::LayerResidency>& layers,
                                                   int max_experts, const std::vector<NewPlannerLayerMeta>& meta) const;
  // Moves the residency to `layers`' own per-layer expert counts where they differ between layers and the backend takes
  // them (flyx_backend_abilities::per_layer_expert_counts: set_expert_residency_layers); else to `uniform_experts` a
  // layer (set_expert_residency).  Returns as set_expert_residency does.
  int new_planner_set_residency(int uniform_experts, const std::vector<plan::LayerResidency>& layers,
                                flyx_residency_cost* out) const;
  flyx_open_options new_planner_build_open_opts(int gpu_layers, int gpu_experts, int ctx,
                                                interfaces::ColdExpertPath cold_path, interfaces::PrefillOrder order,
                                                const plan::KvTiers& tiers, int vdev_abi, int vquant_abi, int dw_abi,
                                                const std::string& clean_backend_opts, std::string* opts_storage,
                                                std::optional<uint64_t> sized_host_room = std::nullopt) const;
  bool new_planner_verify_expert_split(int expected_cap, const std::vector<plan::LayerResidency>& layers,
                                       std::string* why) const;
  plan::MemoryTable::ObservedCandidateSizing new_planner_observe_post_open_sizing(
      const plan::QuoteRequest& q, const plan::MemoryTable::SizingInputs& inputs,
      std::optional<int> prior_layers, std::optional<int> prior_experts, uint64_t prior_ws,
      bool temporary_row_buffers = false) const;
  void trace_plan_event(const std::string& json_line) const;
  static std::string trace_json_escape(const std::string& s);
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
  uint64_t pre_load_ram_available_ = 0;  // os::system_memory().available captured before legacy host weights load
  std::optional<plan::HandPlan> hand_plan_;
  std::unordered_set<uint64_t> session_pinned_keys_;
  std::unordered_set<uint64_t> decode_off_gpu_keys_;
  std::unordered_set<uint64_t> session_resident_keys_;
  // ABI 109: exact backend-packed weight object sizes reported at load-time set_resource_plan (phase 2/3),
  // keyed by ResourceObject::key so UnifiedPlanner / Walk / StreamArena match CUDA K-quant/IQ/bf16 packing.
  std::unordered_map<uint64_t, uint64_t> backend_weight_bytes_by_key_;
  std::string resource_plan_error_;
  std::vector<LayerShape> default_resource_layers_;
  mutable std::recursive_mutex resource_plan_mu_;
  const flyx_bmodel* resource_plan_bm_ = nullptr;
  int active_resource_phase_ = -1;
  int active_prefill_res_rows_ = 0;
  int64_t active_prefill_res_pos_ = 0;
  bool active_prefill_pos_invariant_ = false;
  int active_prefill_res_sub_ = 0;
  interfaces::PrefillOrder active_prefill_res_order_ = interfaces::PrefillOrder::pass_by_pass;
  std::vector<LayerShape> active_prefill_res_layers_;
  struct CachedDecodeResourcePlan {
    bool valid = false;
    const flyx_bmodel* bm = nullptr;
    int64_t context = 0;
    bool speculation = false;
    bool kv_fp8 = false;
    bool kv_draft = false;
    uint32_t active_classes_mask = 0;
    uint64_t vmm_granule_bytes = 0;
    std::vector<LayerShape> layers;
    plan::FlatResourcePlan flat;
    std::vector<uint64_t> host_read_keys;
  };
  struct CachedPrefillResourcePlan {
    bool valid = false;
    const flyx_bmodel* bm = nullptr;
    int width = 0;
    interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
    int sub_rows = 0;
    int64_t pos_begin = 0;
    bool pos_invariant = false;
    int64_t context = 0;
    bool speculation = false;
    bool kv_fp8 = false;
    bool kv_draft = false;
    bool has_hand_plan = false;
    uint32_t active_classes_mask = 0;
    uint64_t vmm_granule_bytes = 0;
    size_t session_pinned_count = 0;
    std::vector<LayerShape> layers;
    plan::FlatResourcePlan flat;
  };
  CachedDecodeResourcePlan cached_decode_plan_;
  CachedPrefillResourcePlan cached_prefill_plan_;

  // Unified 2D offload planner + single-source hardware probe registry + exact step work + compiled PlanAllocator.
  exec::HardwareProbeRegistry hw_probe_registry_;
  plan::HardwareSpeeds hardware_speeds_;
  std::shared_ptr<const plan::ExactStepWorkModel> step_work_model_;
  plan::SpeedFeedbackQueue speed_feedback_;
  plan::ExpertHeatTable expert_heat_;
  std::map<int, int> phys_to_first_visit_;
  std::map<int, int> phys_expert_count_;
  std::map<int, std::vector<uint64_t>> last_router_hits_by_phys_;
  plan::UnifiedPlanner unified_planner_;
  exec::PlanAllocator plan_allocator_;
  std::map<std::tuple<int, int, int>, flyx_plan*> unified_prefill_plans_;
  std::optional<plan::PrefillBudgets> steady_decode_budgets_;
  bool unified_manifest_ready_ = false;
  // The tree's prefill and decode manifests use the primary session's K/V geometry, including when an
  // explicit expert placement selects the legacy weight loader. Other routes keep static sizing.
  bool unified_manifest_load_ = false;
  bool packed_experts_at_publish_ = false;
  // The load's immutable K/V geometry snapshot (refresh_load_kv_geometry): what build_adjusted_manifest gives a request
  // that names no geometry.  Dropped whenever the backend model is closed (invalidate_new_planner_wall_quotes).
  LoadKvGeometry load_kv_geometry_;
};

// Registers a backend linked directly into the executable (used by standalone single-file builds).
// Looked up before dynamic libraries unless --backend-dir / FLYX_BACKEND_DIR is explicitly set.
void register_builtin_backend(const char* name, flyx_backend_entry_fn entry);

std::string fit_refusal_reason(const std::string& resource, const std::string& detail);

bool open_from_quote(const plan::MemoryNeeded::CandidateQuote& winner,
                     const std::function<int()>& open_once, std::string* refuse_reason);

struct NewPlannerOpenedState {
  flyx_seq_size session{};
  uint64_t model_device_weights = 0;
  uint64_t model_device_workspace = 0;
  std::optional<uint64_t> device_total_room;
  std::optional<uint64_t> device_free;
  std::optional<uint64_t> host_pinned_free;
  std::optional<uint64_t> host_pageable_free;
  std::optional<uint64_t> host_total_free;
  int prefill_align = 1;
  int observed_gpu_layers = -1;
  std::optional<plan::ChosenCandidate> active_candidate;
  std::string applied_quote_id;
  uint64_t applied_epoch = 0;
};

struct NewPlannerLoadRequest {
  const plan::MemoryTable* table = nullptr;
  plan::MemoryTable::CandidatesToQuote candidates;
  flyx_seq_layout base_layout{};
  plan::SpeedTable speed;
  plan::LayerWorkFn layer_work;
  plan::LayerWorkIntoFn layer_work_into;
  std::vector<std::pair<std::string, std::string>> stage_kernels;
  std::optional<int> buffer_count;
  plan::PassDtypes dtypes;
  std::vector<plan::LayerStatic> layer_static;
  std::vector<bool> layer_has_kv;
  std::optional<plan::LayerWorkBranchPointsFn> branch_points;
  plan::PassRules split_rules;
  int workload_rows = 0;             // <= 0 defaults to min(base_rows, ctx_max)
  int workload_context_length = 0;   // context position for initial unit lookup
  // Cold-boot hardware startup probe mode (real backend with ABI 90 startup probe, no cached
  // kernel series yet): open R0 from choose_residency first, then measure missing scopes on the
  // open backend and build PlanPrices immediately after open.
  bool defer_pricing_until_post_open = false;
  // Canonical identifier of the active model-level drafter choice (e.g.
  // "dflash2", "mtp", "none"). Combined with MemoryTable active/demoted
  // drafters to require a demonstrably different drafter choice on OOM.
  std::string drafter_choice;
  // One open attempt for the winning admission; called exactly once per
  // drafter choice tried (never retries a narrower placement on the same
  // drafter set, and never retries terminal non-OOM backend errors).
  std::function<int(const plan::MemoryNeeded::CandidateQuote&, std::optional<uint64_t> pinned_room)> open_once;
  // Required teardown invoked whenever post-open readiness, alignment, or
  // real opened bill verification fails after open_once returned success.
  std::function<void()> teardown_open;
  // Required post-open observation hook: queries the real opened backend for
  // its alignment, session bill, device memory, live post-open room, and
  // active placement/epoch.
  std::function<std::optional<NewPlannerOpenedState>(const plan::MemoryNeeded::CandidateQuote& winner,
                                                     std::string* reason)>
      observe_opened;
  // Live resource snapshot queried directly in core/exec (never via core/plan forwarding).
  std::function<std::optional<plan::MemoryTable::AvailableMemory>()> live_snapshot;
  // Fresh sizing of the issued request, collected under the load admission barrier.
  std::function<plan::MemoryTable::ObservedCandidateSizing(const plan::QuoteRequest&,
                                                           const plan::MemoryTable::SizingInputs&)>
      observe_sizing;
  // Per-layer readiness facts queried directly in core/exec via api_->layer_ready.
  std::function<bool(int layer, std::string* reason)> check_layer;
  // Optional model-level drafter-ladder advancement on genuine OOM only.
  std::function<bool(NewPlannerLoadRequest* next, std::string* refused_label)> advance_drafter;
  // Borrow targets validated against check_borrow_target_for_step_b.
  std::optional<std::string> borrow_target;
  // Plan trace file (offload-plan.md Section 8, JSONL, off by default).
  std::string plan_trace_path;
  // Capability & budget flags bound by Engine::load_with_new_planner.
  bool pinned_open_capable = true;
  bool has_device_budget = false;
};
struct NewPlannerLoadResult {
  bool ok = false;
  std::string quote_id;
  std::string candidate_id;
  std::string refuse_reason;
  plan::MemoryNeeded::CandidateQuote winner;
  std::optional<plan::OffloadPlan> picked_plan;
  std::optional<plan::PlanPrices> built_prices;
  std::optional<NewPlannerOpenedState> observed_after_open;
  // Drafter ladder record: refused drafters with their named reasons.
  std::vector<std::pair<std::string, std::string>> refused_drafters;
  int open_calls = 0;
};
NewPlannerLoadResult run_new_planner_load(const NewPlannerLoadRequest& req);

uint64_t estimate_borrow_cold_expert_bytes(const flyx_model_desc& d, int gpu_experts_per_layer,
                                          uint64_t offload_total);

}  // namespace flyx
