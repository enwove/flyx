// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/engine.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "core/exec/load_ask.h"
#include "core/exec/plans.h"
#include "core/exec/session_room.h"
#include "core/interfaces/options.h"
#include "core/os/env.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"

namespace flyx {

namespace {

// The inputs each kind of quantized weight takes, PREFILL/DECODE as --activations names them (one name: the same in
// both), e.g. "GGML blocks q8, MXFP4 experts mxfp8/q8"; empty for a model of floating-point weights alone.
std::string activations_summary(const flyx_model_desc& d) {
  std::vector<std::pair<std::string, std::string>> kinds;  // kind, mode, in the order first met
  auto add = [&](const std::string& kind, const std::string& mode) {
    for (const auto& k : kinds)
      if (k.first == kind && k.second == mode) return;
    kinds.emplace_back(kind, mode);
  };
  for (int i = 0; i < d.n_weights; ++i) {
    const flyx_weight& w = d.weights[i];
    if (!w.t) continue;
    const int32_t dt = w.t->dtype;
    const bool nvfp4 = dt == FLYX_DT_NVFP4 || dt == FLYX_DT_GGML_NVFP4;
    if (nvfp4) {
      add(w.t->ndim == 3 ? "NVFP4 experts" : "NVFP4", w.activations == FLYX_ACT_NVFP4_BF16 ? "nvfp4/bf16" : "bf16");
    } else if (flyx_block_values(dt)) {
      const char* mode = w.activations == FLYX_ACT_Q8         ? "q8"
                         : w.activations == FLYX_ACT_BF16     ? "bf16"
                         : w.activations == FLYX_ACT_MXFP8    ? "mxfp8"
                         : w.activations == FLYX_ACT_MXFP8_Q8 ? "mxfp8/q8"
                                                              : "exact";
      add(dt == FLYX_DT_GGML_MXFP4 ? "MXFP4" : "GGML blocks", mode);
    }
  }
  // MXFP4 weights taking what the other GGML blocks take are told among them
  auto blocks_take = [&](const std::string& mode) {
    for (const auto& k : kinds)
      if (k.first == "GGML blocks" && k.second == mode) return true;
    return false;
  };
  std::string out;
  for (const auto& [kind, mode] : kinds) {
    if (kind == "MXFP4" && blocks_take(mode)) continue;
    out += (out.empty() ? "" : ", ") + (kind == "MXFP4" ? std::string("MXFP4 experts") : kind) + " " + mode;
  }
  return out;
}

// Keep backend option validation at open. Only the effective values reach the planner.
int kv_option_value(const std::string& text, int fallback) {
  if (text.empty()) return fallback;
  char* end = nullptr;
  const long long value = std::strtoll(text.c_str(), &end, 10);
  return *end == 0 && value >= 0 && value <= INT_MAX ? int(value) : fallback;
}

// A model file read from disk on a thread of its own while the load runs (ModelFile::read_ahead): the backend's
// upload then finds its bytes in memory instead of reading each page as it first touches it (the 27B's 2-bit file
// from an uncached NVMe disk: 2.6 GB/s by page faults, 6 GB/s read ahead). Only for files that fit
// in the memory available, so that reading ahead does not push out what the upload has yet to read.
class ReadAhead {
 public:
  void start(const ModelFile& file) {
    // When the OS supports unbuffered direct reads (LoadReads), only prefetch into the OS page cache if the file
    // fits in half of available RAM so page-cache population never collides with host weight slabs.
    const uint64_t limit = os::load_reads_unbuffered() ? (available_ / 2u) : available_;
    if (!thread_.joinable() && available_ && file.bytes() < limit) {
      stop_ = false;
      thread_ = std::thread([this, &file] { file.read_ahead(stop_); });
    }
  }
  ~ReadAhead() { stop(); }
  void stop() {
    if (thread_.joinable()) {
      stop_ = true;
      thread_.join();
    }
  }
  // Whether this load read the file ahead (it fits in the memory available: the file cache keeps it).
  bool started() const { return thread_.joinable() || stop_; }
  // For the load's report.
  std::string what() const {
    return started() ? "read ahead" : "not read ahead: " + gb(available_) + " of memory available";
  }

 private:
  const uint64_t available_ = os::system_memory().available;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

// The names of a model's drafters that draft a block of rows (every one but an MTP layer), "+" between them.
std::string block_drafters_of(const interfaces::Model& m) {
  std::string names;
  for (int d = 0; d < m.drafters(); ++d)
    if (std::string_view(m.drafter_name(d)) != interfaces::drafter_mode_word(interfaces::DrafterMode::kMtp))
      names += (names.empty() ? "" : "+") + std::string(m.drafter_name(d));
  return names;
}

// The file opened with other drafters than the options name; null where it cannot be, or has no ModelTree so.
std::unique_ptr<interfaces::Model> open_with(const ModelFile& file, const interfaces::ModelOptions& options) {
  std::string why;
  auto model = interfaces::open_model(file, options, &why);
  return model && model->model_tree() ? std::move(model) : nullptr;
}

using LoadSetupModels = plan::SetupModels<std::unique_ptr<interfaces::Model>>;

// What --auto took, and what it left out, where that is not what the options name.
void say_setup(const std::string& auto_level, const std::string& reason, const plan::PromptPrecision& prompt,
               const LoadSetupModels& models, const interfaces::Model& loaded) {
  if (!reason.empty()) log::info("flyx: --auto %s: %s", auto_level.c_str(), reason.c_str());
  if (!prompt.why.empty())
    log::info("flyx: --auto %s: prompt attention in e4m3%s where the GPU and backend options allow it, %s",
              auto_level.c_str(), prompt.mxfp8 ? " and prompt experts' inputs in MXFP8" : "", prompt.why.c_str());
  if (models.in() == plan::SetupDrafters::kNoBlockDrafters)
    log::info("flyx: drafter %s left out by --auto, as its line says (naming it with --drafter keeps it)",
              block_drafters_of(*models.parked(plan::SetupDrafters::kEvery)).c_str());
  if (models.in() == plan::SetupDrafters::kNoMtpLayer)
    log::info("flyx: MTP layer left out beside drafter %s by --auto, as its line says (--drafter all keeps it)",
              block_drafters_of(loaded).c_str());
}

}  // namespace

bool recommended_drafters(const nlohmann::json& d, std::vector<std::string>* out) {
  out->clear();
  interfaces::DrafterMode mode;
  if (d.is_string()) {
    if (!interfaces::parse_drafter_mode(d.get_ref<const std::string&>(), &mode)) return false;
    out->push_back(d.get<std::string>());
    return true;
  }
  if (!d.is_array() || d.empty()) return false;
  for (const auto& w : d) {
    const bool named = w.is_string() && interfaces::parse_drafter_mode(w.get_ref<const std::string&>(), &mode) &&
                       mode != interfaces::DrafterMode::kAuto && mode != interfaces::DrafterMode::kAll &&
                       mode != interfaces::DrafterMode::kNone;
    if (!named || std::find(out->begin(), out->end(), w.get<std::string>()) != out->end()) {
      out->clear();
      return false;
    }
    out->push_back(w.get<std::string>());
  }
  return true;
}

// The settings measured best for a model file (its header's "recommended": flyx pack --recommended), under every other
// word: its drafter when neither the caller nor the environment named one (nor a drafter file to draft with).  Only
// the drafter: backend options stay the caller's and the environment's, so a downloaded file changes no rounding.
bool apply_recommended(const nlohmann::json& h, EngineOptions* o) {
  const auto rec = h.is_object() ? h.find("recommended") : h.end();
  if (!h.is_object() || rec == h.end() || !rec->is_object()) return false;
  const auto drafter = rec->find("drafter");
  std::vector<std::string> words;
  if (!o->speculative || !o->drafter.empty() || !o->drafter_files.empty() || drafter == rec->end() ||
      !recommended_drafters(*drafter, &words))
    return false;
  o->drafter = words[0];
  log::info("flyx: the model file recommends drafter %s", o->drafter.c_str());
  return true;
}

Engine::~Engine() { close_model(); }

void Engine::close_model() {
  // Plans are released against the backend that created them, before their model.
  clear_unified_runtime();
  plan::free_plans(api_, &plans_);
  if (bm_) {
    api_->close(bm_);
    bm_ = nullptr;
  }
  cached_prefill_launch_bm_ = nullptr;
  cached_prefill_launch_rows_ = 0;
  context_read_rows_ = 0;
  draft_pick_rows_ = 0;
  draft_share_ = 1.0;
  draft_layouts_apart_ = false;
  draft_layouts_[0] = draft_layouts_[1] = {};
  layout_solve_ms_ = 0.0;
  draft_rental_ = {};
  decode_sessions_ = 1;
  sessions_rental_ = {};
  {
    std::lock_guard<std::mutex> lock(concurrency_mu_);
    concurrency_ = {};
  }
  {
    std::lock_guard<std::mutex> lock(decoded_mu_);
    decoded_ = timed_ = {};
    generation_tokens_ = 0.0;
    generations_decoded_ = 0;
  }
  active_resource_phase_ = -1;
  load_kv_geometry_.clear();
  active_draft_weights_.clear();
  drafter_ = "none";
  decode_shape_ = {};
  bound_pass_rows_ = 0;
  budget_ = plan::Budget{};
  ledger_.set_budget(0);
  host_ledger_.set_budget(0);
  host_pageable_budget_ = 0;
}

void apply_environment(EngineOptions* o) {
  if (o->backend.empty()) o->backend = os::getenv_str(env::kBackend);
  if (o->backend_dir.empty()) o->backend_dir = os::getenv_str(env::kBackendDir);
  if (o->drafter.empty()) o->drafter = os::getenv_str(env::kDrafter);
  if (o->activations.empty()) o->activations = os::getenv_str(env::kActivations);
  const std::string env_opts = os::getenv_str(env::kBackendOptions);
  if (!env_opts.empty()) o->backend_options = o->backend_options.empty() ? env_opts : env_opts + "," + o->backend_options;
  if (const auto v = os::env_bool(env::kChatNative)) o->chat_native = *v;
  if (!o->lookup_given)
    if (const auto v = os::env_bool(env::kLookup)) o->lookup = *v;
  if (!o->draft_trees_given)
    if (const auto v = os::env_bool(env::kDraftTrees)) {
      o->draft_trees = *v;
      o->draft_trees_given = true;
    }
  if (!o->adaptive_given)
    if (const auto v = os::env_bool(env::kAdaptive)) o->adaptive = *v;
  if (const auto v = os::env_bool(env::kLearnCosts)) o->learn_costs = *v;
  if (const std::string v = os::getenv_str(env::kLoadReads); v == "off") o->load_reads = -1;
  else if (v == "on") o->load_reads = 1;
  else if (v == "auto") o->load_reads = 0;
  if (const std::string v = os::getenv_str(env::kDecodeStream); v == "all") {
    o->decode_stream = o->decode_stream_all = true;
  } else if (const auto b = os::env_bool(env::kDecodeStream)) {
    o->decode_stream = *b;
    o->decode_stream_all = false;
  }
  if (o->decode_experts < 0) o->decode_experts = os::env_int(env::kDecodeExperts, -1, -1, 1 << 20);
}

namespace {

std::mutex& builtin_backends_mu() {
  static std::mutex mu;
  return mu;
}

std::vector<std::pair<std::string, flyx_backend_entry_fn>>& builtin_backends() {
  static std::vector<std::pair<std::string, flyx_backend_entry_fn>> list;
  return list;
}

flyx_backend_entry_fn find_builtin_backend(const std::string& name) {
  std::lock_guard<std::mutex> lock(builtin_backends_mu());
  for (const auto& [n, fn] : builtin_backends())
    if (n == name) return fn;
  return nullptr;
}

}  // namespace

bool open_backend(const EngineOptions& opt, std::unique_ptr<os::DynLib>* out_lib, const flyx_backend_api** out_api,
                  flyx_device_info* out_info, std::string* err) {
  std::string dir = opt.backend_dir.empty() ? os::executable_dir() : opt.backend_dir;
  // The backend asked for; else the build's own: cuda where it ships one, cpu_ref (the float64 reference) where it
  // has none.  A cuda backend that is there but cannot run on this machine (no GPU, a GPU before sm_80, a driver too
  // old) is an error, not the reference in its place: a real model on cpu_ref takes minutes a token.
  std::vector<std::string> names;
  std::string want = opt.backend;
  if (!want.empty()) names = {want};
  else names = {"cuda", "cpu_ref"};
  std::string tried;
  auto unusable = [&](const std::string& n) {
    *err = "the " + n + " backend is not usable here:" + tried +
           "\n(--backend cpu_ref runs the float64 reference instead: for checking, far too slow for a real model)";
    return false;
  };
  for (const auto& n : names) {
    if (opt.backend_dir.empty()) {
      if (auto entry = find_builtin_backend(n)) {
        const flyx_backend_api* api = entry();
        if (!flyx_backend_abi_compatible(api)) {
          tried += "\n  built-in " + n + ": incompatible backend ABI";
          if (want.empty() && n == names.front()) return unusable(n);
          continue;
        }
        flyx_device_info info{};
        if (api->probe(&info) != 0) {
          tried += "\n  built-in " + n + ": " + api->last_error();
          if (want.empty() && n == names.front()) return unusable(n);
          continue;
        }
        if (!api->prefill_ex) {
          tried += "\n  built-in " + n + ": backend does not provide prefill_ex";
          if (want.empty() && n == names.front()) return unusable(n);
          continue;
        }
        if (!api->read_logprobs || !api->score_head) {
          tried += "\n  built-in " + n + ": backend does not provide read_logprobs/score_head";
          if (want.empty() && n == names.front()) return unusable(n);
          continue;
        }
        *out_lib = nullptr;
        *out_api = api;
        *out_info = info;
        return true;
      }
    }
    // build tree (bin/), release package (bin/ -> ../lib/flyx, lib/ -> flyx/), wheel (_lib/flyx)
    const std::string file = "libflyx-" + n + os::kDynLibSuffix;
    std::vector<std::string> paths = {dir + "/" + file, dir + "/../lib/flyx/" + file, dir + "/flyx/" + file,
                                      dir + "/backends/" + file};
    std::string failures;
    for (const auto& path : paths) {
      std::string e;
      auto lib = std::make_unique<os::DynLib>();
      if (!lib->open(path, &e)) {
        // A missing dependency can produce the same loader error as a missing backend library.
        std::error_code ec;
        if (std::filesystem::status(os::to_path(path), ec).type() != std::filesystem::file_type::not_found)
          failures += "\n  " + path + ": " + e;
        continue;
      }
      auto entry = reinterpret_cast<flyx_backend_entry_fn>(lib->symbol(FLYX_BACKEND_ENTRY));
      const flyx_backend_api* api = entry ? entry() : nullptr;
      if (!flyx_backend_abi_compatible(api)) {
        failures += "\n  " + path + ": incompatible backend ABI";
        continue;
      }
      flyx_device_info info{};
      if (api->probe(&info) != 0) {
        failures += "\n  " + path + ": " + api->last_error();
        continue;
      }
      if (!api->prefill_ex) {
        failures += "\n  " + path + ": backend does not provide prefill_ex";
        continue;
      }
      if (!api->read_logprobs || !api->score_head) {
        failures += "\n  " + path + ": backend does not provide read_logprobs/score_head";
        continue;
      }
      *out_lib = std::move(lib);
      *out_api = api;
      *out_info = info;
      return true;
    }
    tried += failures.empty() ? "\n  " + file + " not found in backend paths relative to " + dir : failures;
    // The build's cuda backend is there and does not run here (on Windows, Smart App Control once refused an
    // unsigned libflyx-cuda.dll, and a real model then ran on the reference, a minute a 6000-token prefill).
    if (want.empty() && n == names.front() && !failures.empty()) return unusable(n);
  }
  *err = "no usable backend" + tried;
  return false;
}

bool probe_device(const EngineOptions& o, std::string* backend, flyx_device_info* info, std::string* err) {
  static std::mutex mu;
  static std::unique_ptr<os::DynLib> kept;  // never unloaded: a CUDA runtime is not to be loaded twice
  std::lock_guard<std::mutex> lock(mu);
  EngineOptions opt = o;
  apply_environment(&opt);
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  if (!open_backend(opt, &lib, &api, info, err)) return false;
  *backend = api->name;
  if (!kept) kept = std::move(lib);
  return true;
}

void register_builtin_backend(const char* name, flyx_backend_entry_fn entry) {
  if (!name || !*name || !entry) return;
  std::lock_guard<std::mutex> lock(builtin_backends_mu());
  auto& list = builtin_backends();
  for (auto& [n, fn] : list) {
    if (n == name) {
      fn = entry;
      return;
    }
  }
  list.emplace_back(name, entry);
}

bool Engine::load_backend(std::string* err) {
  flyx_device_info info{};
  if (!open_backend(opt_, &lib_, &api_, &info, err)) return false;  // lib_ stays loaded for the engine's lifetime
  if (opt_.verbose) log::info("flyx: backend %s on %s", api_->name, info.name);
  backend_name_ = api_->name;
  device_ = info;
  return true;
}

Grammar& Engine::grammar() {
  std::lock_guard<std::mutex> lock(grammar_mu_);
  if (!grammar_) {
    std::vector<int32_t> markers;  // the special tokens the chat format writes replies with
    for (const std::string& text : chat_.reply_tokens())
      if (const int32_t id = tok_.added_id(text); tok_.special(id)) markers.push_back(id);
    auto grammar = std::make_unique<Grammar>();
    grammar->init(tok_, grammar_vocab_, eos_, markers);
    grammar_ = std::move(grammar);
  }
  return *grammar_;
}

// The load's own prompt or plain decoding's round failed on the device (the calibration's first round, or its
// warm-up's): the attempt fails, out of memory (the elastic load makes room) or with the backend's error, rather than
// load a model whose every request would fail the same way (Inkling-2-Mini NVFP4 in 256-row prefill passes: "unknown
// error" at load, then a 500 for every request).
std::vector<int32_t> Engine::calibration_prompt() const {
  std::vector<int32_t> prompt = tok_.encode("The quick brown fox jumps over the lazy dog. In the beginning was the word, and "
                                            "the word was with the engine, and the engine was fast. When the evening "
                                            "came, the travellers");
  if (prompt.size() > 64) prompt.erase(prompt.begin(), prompt.end() - 64);
  return prompt;
}

size_t Engine::plain_round() const {
  for (size_t i = 0; i < plans_.widths.size(); ++i)
    if (plans_.widths[i] == 0 && plans_.drafters[i] < 0) return i;
  return SIZE_MAX;
}

bool Engine::round_refused(int rc, std::string* err) {
  plans_.oom = rc == FLYX_ERR_OOM;
  if (rc == FLYX_ERR_DEVICE) {  // whichever round found it: the backend's message names the first error
    const char* why = api_->last_error ? api_->last_error() : nullptr;
    *err = std::string("timing the rounds at load: ") + (why && *why ? why : "the GPU's context failed: restart flyx");
    return false;
  }
  *err = std::string("running the prompt's prefill in ") + std::to_string(prefill_chunk_) +
         "-row passes and plain decoding's round at load: " +
         (scratch_short_ ? "its sequence leaves the device " + std::to_string((scratch_short_ + (1 << 20) - 1) >> 20) +
                               " MiB short of the " + std::to_string(scratch_keep_ >> 20) + " MiB it keeps free"
                         : std::string(api_->last_error()));
  return false;
}

// The layers the backend can give the expert cache (flyx_backend_api::expert_cache_layers), once it packed the experts.
void Engine::refresh_expert_cache_layers() {
  expert_cache_layers_.clear();
  if (!expert_cache_) return;
  for (const flyx_expert_cache_layer& l : exec::expert_cache_layers(*api_, bm_))
    expert_cache_layers_.push_back(l.layer);
  expert_cache_ = !expert_cache_layers_.empty();
}

bool Engine::host_pinned(uint64_t* usage, uint64_t* cap) const {
  *usage = *cap = 0;
  return !api_ || !api_->host_pinned || api_->host_pinned(usage, cap) == 0;
}

// The model before closed and what it left forgotten; opt_ from here on `opt` with what the environment says.
void Engine::begin_load(const EngineOptions& opt, int session_limit) {
  close_model();
  dense_cpu_fits_.clear();
  packed_cpu_mlp_bytes_.clear();
  bound_round_graphs_.store(FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH);
  bound_lent_graph_bytes_.store(0);
  graph_own_sessions_most_.store(0);
  graph_batch_sessions_most_.store(0);
  plan_allocator_.set_on_decode_bound(
      [this](uint32_t round_graphs, uint64_t lent_graph_bytes) { note_decode_bound(round_graphs, lent_graph_bytes); });
  unified_manifest_load_ = false;
  resource_vmm_cost_.reset();
  hand_plan_.reset();
  grammar_.reset();  // a new tokenizer also invalidates every compiled tag and mask
  prefill_nodes_.clear();  // the next model's prefill program
  opt_ = opt;
  // The sessions this load commits to (N = max(1, the limit)): every budget from here prices them (prefill_budgets, the
  // end of the unified load); a closed model's bills go with it.
  sessions_.reset(session_limit);
  bump_decode_state_epoch();
  unmerged_chunk_ = 0;
  qsa_auto_rounded_sink_ = 0;
  workspace_at_.clear();
  apply_environment(&opt_);
  placement_ = exec::placement_options(opt_.backend_options);
}

bool Engine::read_load_options(LoadAsk* ask, std::string* err) {
  if (!interfaces::parse_vision_device(opt_.vision_device, &ask->vision_device, &opt_.vision_device, err)) return false;
  if (!interfaces::parse_vision_quant(opt_.vision_quant, &ask->vision_quant, &opt_.vision_quant, err)) return false;
  if (opt_.vision_max_tokens < 0)
    return *err = "invalid --vision-max-tokens (must be >= 0)", false;
  if (!opt_.vision) opt_.mmproj_file.clear();
  if (!interfaces::parse_kv_method(opt_.kv_method, &ask->kv_method, err)) return false;
  if (opt_.draft_trees && ask->reads_copy())
    return *err = "--draft-trees: strata attention reads chains of drafts only", false;
  return true;
}

// The options given among the backend's that the engine reads itself, taken out of them into `ask` and opt_.
bool Engine::take_backend_keys(LoadAsk* ask, std::string* err) {
  std::string& text = ask->backend_options;
  text = opt_.backend_options;
  const auto take = [&](const char* key) {
    std::string value = interfaces::backend_opt_get(text, key);
    if (!value.empty()) text = interfaces::backend_opt_strip(text, key);
    return value;
  };
  // draft_weights goes to the backend as flyx_open_options::draft_weights (ABI 48); an invalid value stays, so that the
  // backend reports its normal option error.
  if (const std::string value = interfaces::backend_opt_get(text, "draft_weights");
      value.empty() || interfaces::parse_draft_weights(value, &ask->draft_weights, nullptr, nullptr))
    text = interfaces::backend_opt_strip(text, "draft_weights");
  // Legacy backend keys take precedence over the typed request once. An elastic retry can then pass disk
  // without a stale vision=gpu overriding it at open.
  if (const std::string value = take("vision");
      !value.empty() && !interfaces::parse_vision_device(value, &ask->vision_device, &opt_.vision_device, err))
    return false;
  if (const std::string value = take("vision_quant");
      !value.empty() && !interfaces::parse_vision_quant(value, &ask->vision_quant, &opt_.vision_quant, err))
    return false;
  if (const std::string value = take("ple");
      !value.empty() && !interfaces::parse_ple_placement(value, &opt_.ple_placement, err))
    return false;
  if (const std::string value = take("ple_hot_mb"); !value.empty()) {
    int mib = 0;
    const char* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, mib);
    if (parsed.ec != std::errc{} || parsed.ptr != end || mib < 0)
      return *err = "ple_hot_mb requires a nonnegative integer MiB count", false;
    opt_.ple_hot_bytes = uint64_t(mib) << 20;
  }
  return true;
}

// The model's file and those named beside it: its drafters', its LoRA adapter's, its vision projector's.
bool Engine::open_files(const std::string& path, std::string* err) {
  if (!file_.open(path, err, opt_.allow_path, opt_.shards)) return false;
  apply_recommended(file_.header(), &opt_);
  for (const std::string& f : opt_.drafter_files)
    if (!file_.add(f, err, opt_.allow_path, ModelFile::CompanionRole::Drafter)) return false;
  if (!opt_.lora_file.empty() && !file_.add(opt_.lora_file, err, opt_.allow_path, ModelFile::CompanionRole::Lora))
    return false;
  if (!opt_.vision || opt_.mmproj_file.empty()) return true;
  // Said here, not as a companion the model's build finds no use for (which it names as no drafter it takes).
  const std::vector<std::string> vision = interfaces::vision_architectures();
  if (std::find(vision.begin(), vision.end(), file_.arch()) == vision.end())
    return *err = "--mmproj " + opt_.mmproj_file + ": this build reads no vision projector beside a " +
                  file_.arch() + " model (it serves text only): load it without one",
           false;
  return file_.add(opt_.mmproj_file, err, opt_.allow_path, ModelFile::CompanionRole::Projector);
}

// The file's tokenizer and chat template.
bool Engine::load_text(std::string* err) {
  if (!tok_.load(file_, err)) return false;
  // Chat: a file without a usable template still runs raw prompts; a template
  // the caller gave must work.
  std::string chat_err;
  if (!chat_.load(file_, opt_.chat_template, &chat_err, opt_.chat_native)) {
    if (!opt_.chat_template.empty()) return *err = chat_err, false;
    if (opt_.verbose) log::warn("flyx: no chat: %s", chat_err.c_str());
  }
  // What a spent thinking budget refuses, as the tokenizer has it: the vocabulary read once, here, so that preparing a
  // request (on the scheduler's thread) reads none of it.
  for (bool calls : {false, true}) {
    const interfaces::SpentBudget* rule = chat_.spent_budget(calls);
    thinking_refusals_[calls ? 1 : 0] =
        rule ? std::make_shared<const ThinkingBudget::Refusals>(
                   *rule, tok_.n_tokens(), [&tok = tok_](int32_t id) -> std::string_view { return tok.token_bytes(id); })
             : nullptr;
  }
  return true;
}

// The model as the options name it (`mo`, given the device's part of them).
bool Engine::open_load_model(const interfaces::ModelOptions& mo, bool drafters_unnamed, std::string* err) {
  model_ = interfaces::open_model(file_, mo, err);
  if (!model_) return false;
  // A drafter the unified CUDA load has no ModelTree for: one AUTO chose (a companion `flyx pack` bundled or the Hub
  // gave) is dropped, so the model loads without it; one the caller named is refused at the load's tree check.
  if (unified_manifest_load_ && model_->drafters() > 0 && !model_->model_tree() && drafters_unnamed) {
    interfaces::ModelOptions plain = mo;
    plain.drafter = "none";
    if (auto without = open_with(file_, plain)) {
      const std::string why = model_->model_tree_refusal();
      std::string names;
      for (int d = 0; d < model_->drafters(); ++d) names += (d ? "+" : "") + std::string(model_->drafter_name(d));
      log::info("flyx: drafter %s left out: the CUDA load has no ModelTree with it%s; naming it with --drafter refuses",
                names.c_str(), (why.empty() ? std::string() : " (" + why + ")").c_str());
      model_ = std::move(without);
    }
  }
  return true;
}

// What the setups --auto may take depend on, but for the drafters it may leave out.
plan::SetupFacts Engine::setup_facts(const LoadAsk& ask) const {
  const bool strata = ask.reads_copy(), kv_auto = ask.kv_method.kind == interfaces::KvMethodKind::kAuto;
  const bool switch_given = !interfaces::backend_opt_get(ask.backend_options, "strata_from").empty();
  plan::SetupFacts facts;
  facts.level = opt_.auto_level;
  // The records name a model by the architecture it opens as, which its file may name otherwise (qwen4moe).
  facts.model = plan::model_shape(interfaces::canonical_architecture(file_.arch()), *model_);
  facts.ctx = asked_ctx();
  facts.kv_given = opt_.kv != FLYX_KV_DEFAULT;
  facts.kv = facts.kv_given ? opt_.kv_format() : model_->default_kv_format();
  // Reads through the copy the caller asked for: --kv-method strata, or under auto a switch of their own below the
  // context (--kv-gpu with K/V in host memory, strata_from).
  facts.copy_named =
      strata ||
      (kv_auto && ((opt_.kv_gpu >= 0 && opt_.kv_gpu < facts.ctx && opt_.kv_ram != 0) || switch_given));
  facts.copy_allowed = kv_auto && opt_.kv_gpu < 0 && opt_.kv_ram != 0 && !switch_given;
  // Trees nobody asked for, only where the controller chooses the width: a pinned one (--width N) drafts the drafter's
  // chain of N unless trees are asked for (its tree of N, plans.h build), so no tree round would need the exact K/V
  // below.
  facts.draft_trees_given = opt_.draft_trees;
  facts.draft_trees = opt_.draft_trees || (!opt_.draft_trees_given && opt_.speculative && opt_.width < 0 &&
                                           model_->draft_trees_by_default() && !strata);
  return facts;
}

// The K/V caches' method follows the setup (`copy`: reads through the low-bit copy): a tree round reads its context
// exactly.
void Engine::set_kv_method(const LoadAsk& ask, bool copy) {
  kv_config_ = {};
  kv_config_.gpu = opt_.kv_gpu;
  kv_config_.ram = opt_.kv_ram;
  kv_config_.copy_gpu = opt_.kv_copy_gpu;
  if (opt_.draft_trees || ask.kv_method.kind == interfaces::KvMethodKind::kExact) return;
  const auto option = [&](const char* key, int fallback) {
    return kv_option_value(interfaces::backend_opt_get(ask.backend_options, key), fallback);
  };
  const int bits = ask.kv_method.bits;
  kv_config_.method = ask.reads_copy() ? FLYX_KV_STRATA : FLYX_KV_AUTO;
  kv_config_.method_arg = bits;
  if (const int start = ask.reads_copy() ? -1 : option("strata_from", -1); start >= 0)
    kv_config_.strata_from = start == 0 ? FLYX_STRATA_AT_ZERO : start;
  kv_config_.take_indexer(interfaces::KvIndexerSpec::pair_indexer(
      "strata-" + std::to_string(bits) + "bit", bits, option("strata_denom", kv_storage::strata_default_denom(bits)),
      option("strata_least", kv_storage::kStrataLeast), option("strata_most", kv_storage::kStrataMost),
      option("strata_recent", 0)));
  kv_config_.split_open = copy;
  if (copy) kv_config_.split_at(std::min(kLeastExactKv, asked_ctx()));
}

// What ends a reply and bounds it: the file's stop ids and the chat format's own (harmony's <|return|> and <|call|>),
// the special tokens the vocabulary holds for them, where the template loaded is that format's alone.
void Engine::take_reply_ends() {
  eos_ = file_.eos_ids();
  for (const std::string& text : chat_.stop_tokens()) {
    const int32_t id = tok_.added_id(text);
    if (tok_.special(id) && std::find(eos_.begin(), eos_.end(), id) == eos_.end()) eos_.push_back(id);
  }
  model_max_new_ = file_.max_new_tokens();
  grammar_vocab_ = model_->desc().vocab;
}

bool Engine::load(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit) {
  begin_load(opt, session_limit);
  LoadAsk ask;
  if (!read_load_options(&ask, err)) return false;
  host_keep_.reset(opt_.verbose);
  if (!open_files(path, err)) return false;
  ReadAhead ahead;
  if (!interfaces::ple_table(file_)) ahead.start(file_);
  // The device before the model: the inputs NVFP4 weights take depend on it.
  if (!load_text(err) || !load_backend(err)) return false;
  unified_manifest_load_ = backend_name_ == "cuda";
  if (!take_backend_keys(&ask, err)) return false;
  ask.read_ahead = ahead.started();

  interfaces::ModelOptions mo;
  mo.drafter = opt_.drafter;
  mo.speculative = opt_.speculative;
  mo.vision = opt_.vision;
  mo.activations = opt_.activations;
  mo.fp4_inputs = device_.fp4_inputs != 0;
  interfaces::DrafterMode named = interfaces::DrafterMode::kAuto;
  const bool drafters_unnamed =
      interfaces::parse_drafter_mode(opt_.drafter, &named) && named == interfaces::DrafterMode::kAuto;
  if (!open_load_model(mo, drafters_unnamed, err)) return false;
  // Block drafters nobody named (a drafter file, one packed with the model or found beside it): --auto keeps them where
  // the model drafts nothing without them and they cost it nothing on the GPU, or where the rounds of both, as measured
  // on the model (plan::draft_records), give more tokens a second with them (plan::SetupSearch).  without_blocks: the
  // model without them, which drafts with its MTP layer alone where it has one; blocks_alone: the block drafters
  // without that layer, the model opened as --drafter names them, where their rounds were measured too.
  std::unique_ptr<interfaces::Model> without_blocks, blocks_alone;
  const std::string blocks = block_drafters_of(*model_);
  if (unified_manifest_load_ && opt_.speculative && drafters_unnamed && !blocks.empty()) {
    interfaces::ModelOptions without = mo;
    without.block_drafters = false;
    without_blocks = open_with(file_, without);
  }
  if (const char* note = model_->load_note()) log::info("flyx: %s", note);
  plan::SetupFacts facts = setup_facts(ask);
  plan::DraftTokens draft_tokens;
  if (without_blocks) {
    draft_tokens = plan::offered_draft_tokens(facts.model, model_->drafter(),
                                              without_blocks->drafters() > 0 ? without_blocks->drafter() : "", blocks);
    if (draft_tokens.alone > 0) {
      interfaces::ModelOptions alone = mo;
      alone.drafter = blocks;
      blocks_alone = open_with(file_, alone);
      if (!blocks_alone) draft_tokens.alone = 0;
    }
  }
  facts.block_drafters_offered = without_blocks != nullptr;
  facts.mtp_layer_offered = blocks_alone != nullptr;
  plan::SetupSearch setups(plan::load_setups(facts), facts.ctx, draft_tokens);
  // The one the setup opens is model_, the others wait.
  LoadSetupModels models(std::move(without_blocks), std::move(blocks_alone));

  if (opt_.vision && !opt_.mmproj_file.empty() && !model_->vision())
    return *err = "--mmproj " + opt_.mmproj_file + ": file is not a supported vision projector (mmproj)", false;
  if (const std::string modes = activations_summary(model_->desc()); !modes.empty())
    log::info("flyx: activations (prefill/decode): %s%s", modes.c_str(),
              device_.fp4_inputs == 0 && modes.find("NVFP4 bf16") != std::string::npos
                  ? " (no FP4 tensor cores on this GPU)"
                  : "");
  take_reply_ends();
  // Token bytes, markers and stop ids are now fixed. Finish the CPU work before publishing the
  // engine, including on failed loads. An optional warm-up must not prevent serving plain text.
  std::future<void> vocab;
  if (opt_.prepare_reply_vocab && chat_.writes_reply_grammars())
    vocab = std::async([this] { grammar(); });

  // Each setup --auto may take is opened and solved, no weight read, until one is taken: that one loads.
  const EngineOptions opened_with = opt_;  // what load_unified starts from (it settles the context)
  const auto named_flag = [&](const char* key) -> std::optional<bool> {
    const auto value = interfaces::backend_opt_get(ask.backend_options, key);
    if (value.empty()) return std::nullopt;
    return value == "1";  // the backend validates the option
  };
  const plan::PromptOverrides overrides{named_flag("flash_fp8"), named_flag("moe_pass_mxfp8")};
  bool loaded = false;
  plan::PromptPrecision prompt;
  while (const plan::LoadSetup* setup = loaded ? nullptr : setups.next()) {
    models.swap_in(*setup, model_);
    decode_shape_.pool_fragment_room = compute_decode_pool_fragment_room();  // a setup passed over cleared it
    opt_ = opened_with;
    opt_.kv = setup->kv.format == kv_storage::KvFormat::nvfp4 ? FLYX_KV_NVFP4
              : setup->kv.format == kv_storage::KvFormat::fp8 ? FLYX_KV_FP8
                                                              : FLYX_KV_16;
    opt_.draft_trees = setup->draft_trees;
    prompt = plan::prompt_precision(facts.level, facts.model, setup->kv, {facts.kv, false}, facts.ctx, overrides);
    load_kv_geometry_.clear();
    set_kv_method(ask, setup->kv.copy);
    std::string why;
    loaded = load_unified(ask, prompt, &setups, &why);
    if (!loaded && setups.undecided()) setups.refuse(plan::SetupSearch::Refusal::kLoad, std::move(why));
  }
  if (loaded) say_setup(plan::auto_level_name(opt_.auto_level), setups.reason(), prompt, models, *model_);
  else *err = setups.refusal();
  if (vocab.valid()) {
    try {
      vocab.get();
    } catch (const std::exception& ex) {
      log::warn("flyx: preparing the reply vocabulary: %s", ex.what());
    }
  }
  return loaded;
}

std::string Engine::round_name(size_t i) const {
  const int d = plans_.drafters[i];
  const std::string width = std::to_string(plans_.widths[i]);
  return d < 0 ? width : std::string(model_->drafter_name(d)) + (plans_.drafter_trees[i] ? " tree " : " ") + width;
}

}  // namespace flyx
