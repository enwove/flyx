// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/engine.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/exec/budget.h"
#include "core/exec/generation.h"
#include "core/exec/hardware_probe_registry.h"
#include "core/exec/input_prep.h"
#include "core/exec/unified_session_capacity.h"
#include "core/plan/load_placement.h"
#include "core/exec/load_manifests.h"
#include "core/exec/plans.h"
#include "core/interfaces/atomic_file.h"
#include "core/interfaces/options.h"
#include "core/interfaces/target_blocks.h"
#include "core/modelfile/load_reads.h"
#include "core/os/env.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/budget.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/file_fit.h"
#include "core/plan/host_keep.h"
#include "core/plan/pageable_stage.h"
#include "core/plan/pool_layout.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "core/plan/walk_index.h"
#include "core/plan/walk_projection.h"
#include "core/resources/core_ledger.h"
#include "core/speculation/calibrate.h"

namespace flyx {

namespace {
// Where --auto reads K/V in host memory through its low-bit copy: the positions the GPU keeps at least, read exactly.
constexpr int kLeastExactKv = 4096;

// Where --ple auto keeps a table it can read from its file (plan::auto_table_placement): whole in host memory where
// that and the page-locked memory hold it beside every weight and the host memory the K/V may take (`host_kv`), so a
// pass reads its rows there rather than from the file, else read from the file through its row cache.  On WDDM memory
// the page-locked room the load leaves is not known before the open (on native Windows the device memory it allocates
// counts against the commit limit page-locked memory comes from), so the table stays in its file there.
int auto_file_table_placement(const flyx_model_desc& d, uint64_t table_bytes, const flyx_device_info& dev,
                              const plan::FitRoom& room, uint64_t host_kv) {
  if (plan::wddm_device_memory(os::gpu_memory_paged(), dev.reserve_floor)) return FLYX_PLE_DISK;
  uint64_t total = 0;
  for (int i = 0; i < d.n_weights; ++i)
    for (const flyx_tensor_view* t : {d.weights[i].t, d.weights[i].scale, d.weights[i].scale2})
      if (t) total += t->nbytes;
  return plan::auto_table_placement({total, table_bytes, 0}, room, host_kv);
}

// The host memory the QSA layers' K/V takes where the backend hosts it (flyx_backend_api::qsa_host_bytes_per_position,
// under the open's options and K/V format), for `sessions` sessions of `ctx` positions: none where the backend hosts no
// QSA layer, all of it where it cannot size them.
uint64_t qsa_host_kv_bytes(const flyx_backend_api& api, const flyx_model_desc& d, const char* options, int32_t kv_format,
                           int ctx, int sessions) {
  if (!api.qsa_host_bytes_per_position) return 0;
  flyx_open_options o{};
  o.options = options;
  o.max_ctx = ctx;
  o.kv_format = kv_format;
  uint64_t per_position = 0;
  if (api.qsa_host_bytes_per_position(&d, &o, &per_position) != 0) return UINT64_MAX;
  const uint64_t positions = uint64_t(std::max(ctx, 1)) * uint64_t(std::max(sessions, 1));
  return per_position > UINT64_MAX / positions ? UINT64_MAX : per_position * positions;
}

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

int32_t to_abi_vision_device(interfaces::VisionDeviceMode m) {
  switch (m) {
    case interfaces::VisionDeviceMode::kDisk: return FLYX_VISION_DEV_DISK;
    case interfaces::VisionDeviceMode::kHost: return FLYX_VISION_DEV_HOST;
    case interfaces::VisionDeviceMode::kGpu: return FLYX_VISION_DEV_GPU;
    case interfaces::VisionDeviceMode::kAuto: return FLYX_VISION_DEV_AUTO;
  }
  return FLYX_VISION_DEV_DISK;
}

int32_t to_abi_vision_quant(interfaces::VisionQuantMode m) {
  switch (m) {
    case interfaces::VisionQuantMode::kQ8: return FLYX_VISION_QUANT_Q8;
    case interfaces::VisionQuantMode::kExact: return FLYX_VISION_QUANT_EXACT;
    case interfaces::VisionQuantMode::kNvfp4: return FLYX_VISION_QUANT_NVFP4;
  }
  return FLYX_VISION_QUANT_Q8;
}

int32_t to_abi_draft_weights(interfaces::DraftWeightsMode m) {
  switch (m) {
    case interfaces::DraftWeightsMode::kAuto: return FLYX_DRAFT_WEIGHTS_AUTO;
    case interfaces::DraftWeightsMode::kNvfp4: return FLYX_DRAFT_WEIGHTS_NVFP4;
    case interfaces::DraftWeightsMode::kQ8: return FLYX_DRAFT_WEIGHTS_Q8;
    case interfaces::DraftWeightsMode::kExact: return FLYX_DRAFT_WEIGHTS_EXACT;
  }
  return FLYX_DRAFT_WEIGHTS_AUTO;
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

// The bytes of the model's files an open copies: the views its description binds that lie in the files' mappings, each
// once, less a table it reads rows of on demand after the load (on_demand: a PLE / n-gram table on the disk or in
// hybrid placement), which the open never reads whole.
uint64_t open_file_bytes(const flyx_model_desc& d, const std::vector<const os::MappedFile*>& files,
                         const flyx_tensor_view* on_demand) {
  auto mapped = [&](const void* p) {
    const auto at = reinterpret_cast<uintptr_t>(p);
    for (const os::MappedFile* f : files) {
      const auto base = reinterpret_cast<uintptr_t>(f->data());
      if (base && at >= base && at - base < f->size()) return true;
    }
    return false;
  };
  std::unordered_set<const void*> seen;
  uint64_t n = 0;
  for (int i = 0; i < d.n_weights; ++i) {
    const flyx_tensor_view* v = d.weights[i].t;
    if (!v || !v->data || (on_demand && v->data == on_demand->data) || !mapped(v->data)) continue;
    if (seen.insert(v->data).second)
      n = v->nbytes > UINT64_MAX - n ? UINT64_MAX : n + v->nbytes;  // saturates: a huge count stays huge
  }
  return n;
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

int first_qsa_sink(const flyx_model_desc& d) {
  int sink = INT32_MAX;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_ATTN) continue;
    const auto& a = d.blocks[i].attn;
    if (!a.has_indexer || a.group_size <= 0 || a.token_budget < a.group_size || a.kv < 0 || a.kv >= d.n_states ||
        d.states[a.kv].draft)
      continue;
    sink = std::min(sink, (a.token_budget / a.group_size + 1) * a.group_size);
  }
  return sink == INT32_MAX ? 0 : sink;
}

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

void Engine::rebuild_dense_cpu_fits() {
  dense_cpu_fits_.clear();
  if (placement_.disable_dense_cpu || !model_ || hardware_speeds_.cold_layer_caps.empty()) return;
  const flyx_model_desc& d = model_->desc();
  if (d.n_blocks <= 0 || !d.blocks || d.n_weights <= 0 || !d.weights) return;

  const std::vector<char> beside = interfaces::blocks_beside_target_layers(d);

  std::vector<int32_t> run_blocks;
  if (!prefill_nodes_.empty()) {
    run_blocks.reserve(prefill_nodes_.size());
    for (const flyx_node& n : prefill_nodes_) {
      if (n.kind == FLYX_NODE_RUN && n.block >= 0 && n.block < d.n_blocks) run_blocks.push_back(n.block);
    }
  } else {
    const std::vector<flyx_node> prog = model_->prefill_program();
    run_blocks.reserve(prog.size());
    for (const flyx_node& n : prog) {
      if (n.kind == FLYX_NODE_RUN && n.block >= 0 && n.block < d.n_blocks) run_blocks.push_back(n.block);
    }
  }
  if (run_blocks.empty()) {
    run_blocks.reserve(size_t(d.n_blocks));
    for (int32_t i = 0; i < d.n_blocks; ++i) run_blocks.push_back(i);
  }

  auto weight_bytes = [&](int w) -> uint64_t {
    if (w < 0 || w >= d.n_weights || !d.weights[w].t) return 0;
    uint64_t b = d.weights[w].t->nbytes;
    if (d.weights[w].scale) b += d.weights[w].scale->nbytes;
    if (d.weights[w].scale2) b += d.weights[w].scale2->nbytes;
    return b;
  };

  std::unordered_map<int32_t, int> opener_to_phys;
  std::unordered_set<int> seen_phys;
  int next_phys = 0;
  int cur_phys = -1;
  const auto& caps = hardware_speeds_.cold_layer_caps;
  for (int32_t bi : run_blocks) {
    const flyx_block& blk = d.blocks[bi];
    if (blk.kind == FLYX_BLOCK_ATTN || blk.kind == FLYX_BLOCK_REL_ATTN || blk.kind == FLYX_BLOCK_GDN) {
      auto [it, ins] = opener_to_phys.emplace(bi, next_phys);
      if (ins) ++next_phys;
      cur_phys = it->second;
      continue;
    }
    if (blk.kind != FLYX_BLOCK_MLP || beside[size_t(bi)]) continue;
    int p = cur_phys;
    if (p < 0) {
      auto [it, ins] = opener_to_phys.emplace(bi, next_phys);
      if (ins) ++next_phys;
      p = it->second;
    }
    if (p < 0 || size_t(p) >= caps.size() || !seen_phys.insert(p).second) continue;
    const uint32_t c = caps[size_t(p)];
    if ((c & FLYX_COLD_CAP_DENSE_MLP_CPU) == 0) continue;
    const auto& f = blk.mlp;
    uint64_t mlp_bytes = weight_bytes(f.gate) + weight_bytes(f.up) + weight_bytes(f.down);
    // Once placed, the bytes its packing gives the MLP, which the decode dense ring leaves on the host
    // (flyx_res_layout::out_object_cpu_mlp_bytes): a layer whose packing has no such span has no CPU path.
    if (!packed_cpu_mlp_bytes_.empty()) {
      const auto packed = packed_cpu_mlp_bytes_.find(p);
      mlp_bytes = packed == packed_cpu_mlp_bytes_.end() ? 0 : packed->second;
    }
    if (mlp_bytes == 0 || f.hidden <= 0 || f.inter <= 0) continue;
    plan::DenseCpuFit fit;
    fit.physical_layer = p;
    fit.mlp_bytes = mlp_bytes;
    fit.mlp_flops_per_row = 6.0 * double(f.hidden) * double(f.inter);
    fit.hidden = f.hidden;
    fit.executable = true;
    fit.bit_exact = (c & FLYX_COLD_CAP_DENSE_MLP_EXACT) != 0;
    dense_cpu_fits_.push_back(fit);
  }
}

void Engine::begin_round_prices(int context) {
  std::vector<int> block_drafts(size_t(model_->drafters()));
  for (size_t d = 0; d < block_drafts.size(); ++d) block_drafts[d] = model_->block_drafts(int(d));
  prices_.begin(plans_, block_drafts, context);
  scratch_keep_ = scratch_short_ = 0;
  if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0 && mi.total)
    scratch_keep_ = plan::effective_device_reserve(mi.total, os::gpu_memory_paged(), opt_.vram_reserve,
                                                   mi.reserve_floor);
}

void Engine::seed_unified_round_costs(const plan::UnifiedPlan& decode_plan,
                                      const interfaces::ResourceManifest& manifest) {
  begin_round_prices(/*context=*/64);
  // The drafter layout entered and the other one both on the layers the published cache serves, so that what
  // weigh_draft_layout weighs between them is where the drafter's weights are, not two sets of cache layers.
  const std::vector<int>& cache_layers = plan_allocator_.expert_cache_live_layers();
  const LayoutRoundPrices seeded = price_layout_rounds(decode_plan, manifest, prices_.at, cache_layers);
  install_round_prices(seeded);
  if (draft_layouts_apart_) {
    const int here = draft_share_ > 0.0 ? 1 : 0;
    price_draft_layout(draft_layouts_[here], decode_plan, manifest, prices_.at, cache_layers, &seeded);
    // The layout not entered is held until now, for this price alone.
    if (const plan::UnifiedPlan other = std::exchange(draft_layouts_[1 - here].plan, {}); other.ok && other.manifest)
      price_draft_layout(draft_layouts_[1 - here], other, *other.manifest, prices_.at, cache_layers);
  }
  if (opt_.verbose) {
    const size_t plain = plain_round();
    const std::vector<double>& ms = prices_.ms;
    const double plain_ms = plain < ms.size() ? ms[plain] : (ms.empty() ? 0.0 : ms[0]);
    log::info("flyx: seeded %zu round cost prior(s) from equations (plain %.2f ms, online learning %s)", ms.size(),
              plain_ms, opt_.learn_costs ? "on" : "off");
  }
}

Engine::LayoutRoundPrices Engine::price_layout_rounds(const plan::UnifiedPlan& decode_plan,
                                                      const interfaces::ResourceManifest& manifest, int context,
                                                      const std::vector<int>& cache_layers, int sessions) const {
  // The target's share of a round: the decode placement's layers priced as the planner prices them
  // (plan::price_decode_round: heat-skewed distinct expert reads, the CPU/GPU split's overlap, native sparse K/V).
  // RoundCosts::observe() learns any context growth online.
  const double hbm_bpms = std::max(hardware_speeds_.gpu_hbm_bytes_per_ms, 50.0e6);
  const double launch_ms = std::max(hardware_speeds_.gpu_launch_overhead_ms, 0.002);
  plan::DecodeRoundModel round_model;
  round_model.manifest = decode_plan.manifest ? decode_plan.manifest.get() : &manifest;
  if (decode_plan.ok && round_model.manifest == decode_plan.manifest.get()) {
    round_model.walk = &decode_plan.walk_plan;
    round_model.locations = &decode_plan.object_locations;
  }
  if (step_work_model_) round_model.estimate = step_work_model_->make_planner_callback();
  round_model.heat = &expert_heat_;
  round_model.speeds = &hardware_speeds_;
  round_model.dense_cpu = &dense_cpu_fits_;
  round_model.cache_layers = &cache_layers;
  round_model.tree = model_->model_tree();
  std::map<int, double> target_prices;  // by verified rows
  const auto target = [&](int verify_rows) -> double {
    const int r = std::max(1, verify_rows);
    if (const auto it = target_prices.find(r); it != target_prices.end()) return it->second;
    double ms = 0.05;
    const plan::DecodeRoundPrice near = plan::price_decode_round(round_model, r, context);
    if (near.ok) ms = std::max(0.05, near.ms);
    return target_prices.emplace(r, ms).first->second;
  };
  // Every one of `sessions` sessions' rounds of `rows` rows once: where the layout's rounds share a launch, as many as
  // a launch of FLYX_MAX_ROWS rows holds go out together, the weights read once for them; else one after another.
  const int together = sessions;
  const bool shared = together > 1 && plan::rounds_share_launch(decode_plan);
  const auto target_all = [&](int rows) -> double {
    const int r = std::max(1, rows);
    if (!shared) return double(together) * target(r);
    const int per_launch = std::max(1, FLYX_MAX_ROWS / r);
    const int full = together / per_launch, rest = together % per_launch;
    return double(full) * target(per_launch * r) + (rest > 0 ? target(rest * r) : 0.0);
  };

  // The drafters' weights where the placement keeps them (plan::price_drafter_reads): every round reads those their
  // context step reads, a plain or a lookup round too, but those whose context step may wait where the backend keeps
  // the taps (context_read_rows_): a round of no drafts reads them once in so many of its rows.  A drafted round reads
  // every part in each of its steps, and each step the routed experts of a drafter's own expert layer (an MTP's) it
  // touches.
  // A manifest with none (a drafter whose weights the target's description holds): its MoE MTP's from the
  // description, from device memory.
  plan::DrafterReadPrice drafter = plan::price_drafter_reads(round_model);
  if (drafter.bytes <= 0.0) {
    double bytes = 0.0;
    const flyx_model_desc& d = model_->desc();
    for (int i = 0; i < d.n_blocks; ++i) {
      const auto& b = d.blocks[i];
      if (b.kind != FLYX_BLOCK_MTP || b.mtp.mlp < 0 || b.mtp.mlp >= d.n_blocks) continue;
      const auto& mb = d.blocks[b.mtp.mlp];
      if (mb.kind != FLYX_BLOCK_MOE) continue;
      for (int w : {mb.moe.gate_up, mb.moe.gate, mb.moe.up, mb.moe.down})
        if (w >= 0 && w < d.n_weights && d.weights[w].t) bytes += double(d.weights[w].t->nbytes);
    }
    drafter.draft_ms = drafter.draft_hbm_ms = bytes / hbm_bpms;
  }
  auto predict_draft_ms = [&](int drafter_idx, int width) -> double {
    if (drafter_idx < 0 || width <= 0) return 0.0;
    const bool seq = model_->drafts_sequentially(drafter_idx);
    // A step of a sequential MoE MTP reads its attention and ~top_k/E of its experts where they are among its parts;
    // where they are an expert layer of their own, its parts whole and the experts it touches (experts_ms).  A block
    // drafter's pass reads all of its weights once, and each row more of its block costs 4% of a pass from device
    // memory.
    const double share = seq && !drafter.own_experts ? 0.12 : 1.0;
    const double least_ms = double(8ull << 20) / hbm_bpms;
    const double step_ms = std::max(drafter.draft_ms * share, least_ms) + 12.0 * launch_ms;
    if (seq) return double(width) * (step_ms + drafter.experts_ms);
    return step_ms + 0.04 * double(width) * (std::max(drafter.draft_hbm_ms * share, least_ms) + 12.0 * launch_ms);
  };

  auto undrafted_context_ms = [&](int rows) {
    if (context_read_rows_ <= 0) return drafter.context_ms;
    return drafter.context_ms - drafter.waiting_ms + drafter.waiting_ms * double(rows) / double(context_read_rows_);
  };
  LayoutRoundPrices out;
  for (size_t i = 0; i < plans_.widths.size(); ++i) {
    const int w = plans_.widths[i];
    const bool drafts = plans_.drafters[i] >= 0 && w > 0;
    const double context_ms = drafts ? drafter.context_ms : undrafted_context_ms(w + 1);
    out.ms.push_back(std::max(0.05, target_all(w + 1) +
                                        double(together) * (context_ms + predict_draft_ms(plans_.drafters[i], w))));
  }
  for (const int k : plans_.given_widths)
    out.lookup_ms.push_back(target_all(k + 1) + double(together) * undrafted_context_ms(k + 1));
  return out;
}

void Engine::install_round_prices(const LayoutRoundPrices& p) {
  prices_.ms = p.ms;
  prices_.timed.assign(p.ms.size(), true);
  prices_.lookup_ms = p.lookup_ms;
  prices_.finish(plans_, /*strict=*/true);
  round_prices_epoch_.fetch_add(1);
}

double Engine::layout_rate(const LayoutRoundPrices& p, const plan::DecodedMix& mix, int sessions) const {
  double chain = 0.0;
  for (size_t i = 0; i < p.ms.size(); ++i) {
    if (plans_.drafter_trees[i]) continue;
    chain = std::max(chain, SpecController::layout_tokens(prices_.tokens, plans_.drafters[i], plans_.widths[i]) / p.ms[i]);
  }
  return plan::mixed_rate(mix, double(sessions) * chain, p.ms, p.lookup_ms, sessions);
}

double Engine::quoted_rate(const plan::UnifiedPlan& layout, int context) const {
  if (!layout.ok || !layout.manifest) return 0.0;
  return layout_rate(price_layout_rounds(layout, *layout.manifest, context, layout.expert_cache_layers), {}, 1);
}

void Engine::price_draft_layout(DraftLayout& d, const plan::UnifiedPlan& plan,
                                const interfaces::ResourceManifest& manifest, int context,
                                const std::vector<int>& cache_layers, const LayoutRoundPrices* one) const {
  d.sessions = decode_sessions_.load();
  d.prices = one ? *one : price_layout_rounds(plan, manifest, context, cache_layers);
  d.together = d.sessions > 1 ? price_layout_rounds(plan, manifest, context, cache_layers, d.sessions) : d.prices;
}

double Engine::draft_layout_rate(const DraftLayout& d, const plan::DecodedMix& mix) const {
  return layout_rate(d.together, mix, d.sessions);
}

void Engine::note_decoded(const plan::DecodedMix& mix) const {
  std::lock_guard<std::mutex> lock(decoded_mu_);
  decoded_.add(mix);
  if (mix.ms > 0.0) timed_.add(mix);
  generation_tokens_ += mix.tokens;
  ++generations_decoded_;
}

double Engine::tokens_per_generation() const {
  std::lock_guard<std::mutex> lock(decoded_mu_);
  return generations_decoded_ > 0 ? generation_tokens_ / double(generations_decoded_) : 0.0;
}

void Engine::note_decoding(double now_ms, int decoding) {
  std::lock_guard<std::mutex> lock(concurrency_mu_);
  concurrency_.note(now_ms, decoding);
}

bool Engine::weigh_decode_layouts(const std::function<plan::PlanRequest()>& request, int budget) {
  plan::DecodedMix mix, timed;
  {
    std::lock_guard<std::mutex> lock(decoded_mu_);
    std::swap(mix, decoded_);
    std::swap(timed, timed_);
  }
  if (mix.tokens <= 0.0) return false;  // nothing decoded since the last weighing
  const double ahead = std::min(tokens_per_generation(), double(std::max(budget, 0)));
  int together = 0;
  {
    std::lock_guard<std::mutex> lock(concurrency_mu_);
    together = concurrency_.take();
  }
  // The sessions first: a move there weighs the drafters' layouts again for them.  None measured (no scheduler counts
  // them: the C API's generations): the layouts stay solved for one.
  if (together > 0 && together != decode_sessions_.load()) {
    if (weigh_decode_sessions(request(), together, mix, ahead)) return true;
  } else {
    sessions_rental_.forget();  // the current layout is the one for them
  }
  return weigh_draft_layout(mix, timed, ahead);
}

bool Engine::weigh_decode_sessions(const plan::PlanRequest& request, int together, const plan::DecodedMix& mix,
                                   double ahead) {
  const int current = decode_sessions_.load();
  plan::PlanRequest here = request, there = request;
  here.state.decode_sessions = current;
  there.state.decode_sessions = together;
  const int64_t post_ctx = request.work.post_ctx();
  const plan::UnifiedPlan from = unified_planner_.solve_decode_layout(here, post_ctx);
  plan::UnifiedPlan to = unified_planner_.solve_decode_layout(there, post_ctx);
  if (!from.ok || !to.ok || !from.manifest || !to.manifest) return false;
  // Both for the sessions that decoded together (the tokens a millisecond of all of them), on the layers the published
  // expert cache serves (seed_unified_round_costs').
  const std::vector<int>& cache_layers = plan_allocator_.expert_cache_live_layers();
  const double rate = layout_rate(price_layout_rounds(from, *from.manifest, 64, cache_layers, together), mix, together);
  const double other = layout_rate(price_layout_rounds(to, *to.manifest, 64, cache_layers, together), mix, together);
  const double move_ms = plan::layout_move_ms(from, to, hardware_speeds_, dense_cpu_fits_) + layout_solve_ms_;
  const bool move = sessions_rental_.leave(mix.tokens, rate, other, move_ms, ahead);
  if (opt_.verbose)
    log::info("flyx: %d session%s decoding together: the layout for %d %.1f tokens/s, for %d %.1f tokens/s: lost %.1f "
              "of a %.1f ms move, %.0f tokens ahead%s",
              together, together == 1 ? "" : "s", current, 1000.0 * rate, together, 1000.0 * other,
              move ? move_ms : sessions_rental_.lost_ms(), move_ms, ahead, move ? ": moving" : "");
  if (!move) return false;
  decode_sessions_ = together;
  bump_decode_state_epoch();
  price_decode_layout(there, post_ctx, &to);
  return true;
}

void Engine::price_decode_layout(const plan::PlanRequest& request, int64_t post_ctx, plan::UnifiedPlan* layout) {
  const std::vector<int>& cache_layers = plan_allocator_.expert_cache_live_layers();
  draft_rental_ = {};
  if (has_drafter()) choose_draft_layouts(request, post_ctx, layout, &cache_layers);
  if (draft_layouts_apart_) {
    install_round_prices(draft_layouts_[draft_share_ > 0.0 ? 1 : 0].prices);
  } else {
    install_round_prices(price_layout_rounds(*layout, *layout->manifest, prices_.at, cache_layers));
  }
}

bool Engine::weigh_draft_layout(const plan::DecodedMix& mix, const plan::DecodedMix& timed, double ahead) {
  if (!draft_layouts_apart_) return false;
  const int here = draft_share_ > 0.0 ? 1 : 0, there = 1 - here;
  DraftLayout& in = draft_layouts_[here];
  const DraftLayout& out = draft_layouts_[there];
  // A generation timed decoded alone: its rounds at a session's prices of them.
  in.times.note(timed.ms, plan::rounds_ms(timed, in.prices.ms, in.prices.lookup_ms, 1));
  const double here_factor = in.times.factor(out.times), there_factor = out.times.factor(in.times);
  const double rate = draft_layout_rate(in, mix) / here_factor;
  const double other = draft_layout_rate(out, mix) / there_factor;
  const double move_ms = in.move_ms + layout_solve_ms_;
  const bool move = draft_rental_.leave(mix.tokens, rate, other, move_ms, ahead);
  if (opt_.verbose)
    log::info("flyx: drafter weights %s (%.1f tokens/s, %.2fx its prices), else %s (%.1f tokens/s, %.2fx): lost %.1f "
              "of a %.1f ms move, %.0f tokens ahead%s",
              here ? "held" : "in host memory", 1000.0 * rate, here_factor, here ? "in host memory" : "held",
              1000.0 * other, there_factor, move ? move_ms : draft_rental_.lost_ms(), move_ms, ahead,
              move ? ": moving" : "");
  if (!move) return false;
  draft_share_ = double(there);
  install_round_prices(draft_layouts_[there].prices);
  return true;
}

// The rounds' costs the speculation chooser starts from, timed on this load's lowered plans (a host backend's; CUDA
// seeds them from its measured rates, seed_unified_round_costs): never a placeholder, so a chooser never compares
// widths it has no cost for.
bool Engine::time_load_rounds(std::string* err) {
  begin_round_prices(/*context=*/0);
  // The rounds are timed where this prompt ends, on the drafts that follow it.  Prose, not a count: after "1, 2, 3, 4,
  // 5, 6," the drafts are digits and commas, and a sparse-MoE target routes a round of those few tokens to few experts,
  // so its wide rounds timed cheap (Inkling-2-Mini: 2 -> 3 drafts +0.7 ms timed, +1.5 ms on chat prompts).  A tokenizer
  // that makes more than 64 tokens of it keeps its end.
  std::vector<int32_t> prompt = calibration_prompt();
  std::vector<std::string> labels, given_labels;
  for (size_t i = 0; i < plans_.widths.size(); ++i) labels.push_back(round_name(i));
  for (int k : plans_.given_widths) given_labels.push_back(std::to_string(k));
  // Every round runs at load, timed where the costs choose among them: a kernel's first launch loads its module, and
  // the first request of a process waited for that (the 27B's 2-bit file, plain decoding: 200 to 350 ms of its first
  // rounds).  Their scratch sequence leaves the device the reserve the memory plan keeps (checked after this): those
  // modules and the driver's other allocations need room.
  if (plans_.widths.size() > 1 || !plans_.given.empty()) {
    // Every round timed once at the prompt's context, the costs their choice was measured with (timed twice and again
    // after a longer context, Qwen3.5-4B NVFP4's rounds, plain decoding and MTP 1 to 7, took 3.8 s of a 5.6 s load
    // instead of 1.2 of 3.1, the costs at 1024 tokens within 0.4 ms of those at 64).
    std::vector<spec::TimedGroup> groups = {{&plans_.rounds, &labels, "round", &prices_.ms, &prices_.timed}};
    if (!plans_.given.empty()) groups.push_back({&plans_.given, &given_labels, "lookup round", &prices_.lookup_ms});
    if (const int rc = spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, prompt, groups, opt_.verbose,
                                         plain_round(), scratch_keep_, &scratch_short_))
      return round_refused(rc, err);
    prices_.at = static_cast<int>(prompt.size());
  } else if (const int rc = spec::warm_rounds(api_, bm_, plans_.prefill, prefill_chunk_, plans_.rounds, prompt,
                                              plain_round(), scratch_keep_, &scratch_short_)) {
    return round_refused(rc, err);
  }
  // A round can find the device lost with no status saying so here: a round whose failure keeps its
  // stand-in passes on its own status.  Nothing more runs on such a device.
  if (std::string lost; device_failed(&lost)) return round_refused(FLYX_ERR_DEVICE, err);
  // The costs the controller chooses by from here: these timings, then what the rounds read teach (RoundCosts).
  prices_.finish(plans_, /*strict=*/false);
  return true;
}

// None where the options fix the hosting (qsa_host) or an exact store, the context stays within the sink, there is no
// device, or --kv-ram 0 keeps every position on the GPU.  Else the store the backend sizes for the hosted positions:
// none (no QSA cache it would host) never rounds, and an automatic store rounds where the backend sizes it otherwise
// than an exact one (it resolves auto to exact over FP8 K/V or head sizes its packed stores do not take).  A size the
// backend does not give cannot rule a rounded store out.
int Engine::qsa_auto_rounding_sink() const {
  const flyx_model_desc& target = model_->desc();
  const int ctx = opt_.max_ctx;
  const auto qsa_host = interfaces::backend_opt_get(loaded_open_text_, "qsa_host");
  const auto qsa_store = interfaces::backend_opt_get(loaded_open_text_, "qsa_host_store");
  const int sink = first_qsa_sink(target);
  if (!(sink > 0 && ctx > sink && device_.mem_total > 0 && opt_.kv_ram != 0 &&
        (qsa_host.empty() || qsa_host == "auto") && qsa_store != "exact" && qsa_store != "0"))
    return 0;
  bool rounds = true;
  flyx_open_options opened = loaded_open_;
  opened.options = loaded_open_text_.c_str();
  opened.max_ctx = ctx;
  uint64_t bytes = 0;
  if (api_->qsa_host_bytes_per_position && api_->qsa_host_bytes_per_position(&target, &opened, &bytes) == 0) {
    rounds = bytes > 0;
    if (rounds && (qsa_store.empty() || qsa_store == "auto")) {
      // The backend resolves auto to either an exact or a packed store. Ask it to size both.
      const std::string base = interfaces::backend_opt_strip(loaded_open_text_, "qsa_host_store");
      const std::string exact = base.empty() ? "qsa_host_store=exact" : base + ",qsa_host_store=exact";
      opened.options = exact.c_str();
      uint64_t exact_bytes = 0;
      if (api_->qsa_host_bytes_per_position(&target, &opened, &exact_bytes) == 0) rounds = bytes != exact_bytes;
    }
  }
  return rounds ? sink : 0;
}

bool Engine::host_pinned(uint64_t* usage, uint64_t* cap) const {
  *usage = *cap = 0;
  return !api_ || !api_->host_pinned || api_->host_pinned(usage, cap) == 0;
}

bool Engine::load(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit) {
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
  interfaces::VisionDeviceMode vdev = interfaces::VisionDeviceMode::kDisk;
  interfaces::VisionQuantMode vquant = interfaces::VisionQuantMode::kQ8;
  if (!interfaces::parse_vision_device(opt_.vision_device, &vdev, &opt_.vision_device, err)) return false;
  if (!interfaces::parse_vision_quant(opt_.vision_quant, &vquant, &opt_.vision_quant, err)) return false;
  if (opt_.vision_max_tokens < 0)
    return *err = "invalid --vision-max-tokens (must be >= 0)", false;
  if (!opt_.vision) opt_.mmproj_file.clear();
  interfaces::KvMethodSpec kv_method;
  if (!interfaces::parse_kv_method(opt_.kv_method, &kv_method, err)) return false;
  if (opt_.draft_trees && kv_method.kind == interfaces::KvMethodKind::kStrata)
    return *err = "--draft-trees: strata attention reads chains of drafts only", false;
  host_keep_.reset(opt_.verbose);
  if (!file_.open(path, err, opt_.allow_path, opt_.shards)) return false;
  apply_recommended(file_.header(), &opt_);
  for (const std::string& f : opt_.drafter_files)
    if (!file_.add(f, err, opt_.allow_path, ModelFile::CompanionRole::Drafter)) return false;
  if (!opt_.lora_file.empty() && !file_.add(opt_.lora_file, err, opt_.allow_path, ModelFile::CompanionRole::Lora))
    return false;
  if (opt_.vision && !opt_.mmproj_file.empty()) {
    // Said here, not as a companion the model's build finds no use for (which it names as no drafter it takes).
    const std::vector<std::string> vision = interfaces::vision_architectures();
    if (std::find(vision.begin(), vision.end(), file_.arch()) == vision.end())
      return *err = "--mmproj " + opt_.mmproj_file + ": this build reads no vision projector beside a " +
                    file_.arch() + " model (it serves text only): load it without one",
             false;
    if (!file_.add(opt_.mmproj_file, err, opt_.allow_path, ModelFile::CompanionRole::Projector)) return false;
  }
  const auto* ple = interfaces::ple_table(file_);
  ReadAhead ahead;
  if (!ple) ahead.start(file_);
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
  // The device first: the inputs NVFP4 weights take depend on it.
  if (!load_backend(err)) return false;
  unified_manifest_load_ = backend_name_ == "cuda";

  const std::string initial_backend_opts = opt_.backend_options;
  const std::string req_dw_raw = interfaces::backend_opt_get(initial_backend_opts, "draft_weights");
  interfaces::DraftWeightsMode req_dw = interfaces::DraftWeightsMode::kAuto;
  const bool req_dw_valid =
      req_dw_raw.empty() || interfaces::parse_draft_weights(req_dw_raw, &req_dw, nullptr, nullptr);
  // Strip valid draft_weights= from the opaque options string and pass it via typed flyx_open_options::draft_weights
  // (ABI 48); leave invalid values intact so the backend reports its normal option error.
  std::string clean_backend_opts =
      req_dw_valid ? interfaces::backend_opt_strip(initial_backend_opts, "draft_weights") : initial_backend_opts;
  interfaces::DraftWeightsMode cur_dw = req_dw;

  // Legacy backend keys take precedence over the typed request once. An elastic retry can then pass disk
  // without a stale vision=gpu overriding it at open.
  for (const char* key : {"vision", "vision_quant"}) {
    const std::string value = interfaces::backend_opt_get(clean_backend_opts, key);
    if (value.empty()) continue;
    if (std::string_view(key) == "vision") {
      if (!interfaces::parse_vision_device(value, &vdev, &opt_.vision_device, err)) return false;
    } else if (!interfaces::parse_vision_quant(value, &vquant, &opt_.vision_quant, err)) {
      return false;
    }
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, key);
  }

  for (const char* key : {"ple", "ple_hot_mb"}) {
    const auto value = interfaces::backend_opt_get(clean_backend_opts, key);
    if (value.empty()) continue;
    if (std::string_view(key) == "ple") {
      if (!interfaces::parse_ple_placement(value, &opt_.ple_placement, err)) return false;
    } else {
      int mib = 0;
      const char* end = value.data() + value.size();
      const auto parsed = std::from_chars(value.data(), end, mib);
      if (parsed.ec != std::errc{} || parsed.ptr != end || mib < 0) {
        *err = "ple_hot_mb requires a nonnegative integer MiB count";
        return false;
      }
      opt_.ple_hot_bytes = uint64_t(mib) << 20;
    }
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, key);
  }

  interfaces::ModelOptions mo;
  mo.drafter = opt_.drafter;
  mo.speculative = opt_.speculative;
  mo.vision = opt_.vision;
  mo.activations = opt_.activations;
  mo.fp4_inputs = device_.fp4_inputs != 0;
  model_ = interfaces::open_model(file_, mo, err);
  if (!model_) return false;
  // A drafter the unified CUDA load has no ModelTree for: one AUTO chose (a companion `flyx pack` bundled or the Hub
  // gave) is dropped, so the model loads without it; one the caller named is refused at the load's tree check.
  interfaces::DrafterMode drafter_mode = interfaces::DrafterMode::kAuto;
  const bool drafters_unnamed =
      interfaces::parse_drafter_mode(opt_.drafter, &drafter_mode) && drafter_mode == interfaces::DrafterMode::kAuto;
  if (unified_manifest_load_ && model_->drafters() > 0 && !model_->model_tree() && drafters_unnamed) {
    const std::string why = model_->model_tree_refusal();
    interfaces::ModelOptions plain = mo;
    plain.drafter = "none";
    std::string plain_err;
    if (auto without = interfaces::open_model(file_, plain, &plain_err); without && without->model_tree()) {
      std::string names;
      for (int d = 0; d < model_->drafters(); ++d) names += (d ? "+" : "") + std::string(model_->drafter_name(d));
      const std::string note = "drafter " + names + " left out: the CUDA load has no ModelTree with it" +
                               (why.empty() ? std::string() : " (" + why + ")") + "; naming it with --drafter refuses";
      log::info("flyx: %s", note.c_str());
      model_ = std::move(without);
    }
  }
  // Block drafters nobody named (a drafter file, one packed with the model or found beside it): --auto keeps them where
  // the model drafts nothing without them and they cost it nothing on the GPU, or where the rounds of both, as measured
  // on the model (plan::draft_records), give more tokens a second with them (plan::SetupSearch).  other_model: the
  // model without them, which drafts with its MTP layer alone where it has one.
  const auto block_drafters_of = [](const interfaces::Model& m) {
    std::string names;
    for (int d = 0; d < m.drafters(); ++d)
      if (std::string_view(m.drafter_name(d)) != interfaces::drafter_mode_word(interfaces::DrafterMode::kMtp))
        names += (names.empty() ? "" : "+") + std::string(m.drafter_name(d));
    return names;
  };
  std::unique_ptr<interfaces::Model> other_model;
  if (unified_manifest_load_ && opt_.speculative && drafters_unnamed && !block_drafters_of(*model_).empty()) {
    interfaces::ModelOptions without = mo;
    without.block_drafters = false;
    std::string why;
    if (auto m = interfaces::open_model(file_, without, &why); m && m->model_tree()) other_model = std::move(m);
  }
  if (const char* note = model_->load_note()) log::info("flyx: %s", note);
  const bool strata = kv_method.kind == interfaces::KvMethodKind::kStrata;
  // The records name a model by the architecture it opens as, which its file may name otherwise (qwen4moe).
  const std::string arch = interfaces::canonical_architecture(file_.arch());
  plan::SetupFacts facts;
  facts.level = opt_.auto_level;
  facts.model = plan::model_shape(arch, *model_);
  facts.ctx = asked_ctx();
  facts.kv_given = opt_.kv != FLYX_KV_DEFAULT;
  facts.kv = facts.kv_given ? opt_.kv_format() : model_->default_kv_format();
  // Reads through the copy the caller asked for: --kv-method strata, or under auto a switch of their own below the
  // context (--kv-gpu with K/V in host memory, strata_from).
  const bool switch_named = kv_method.kind == interfaces::KvMethodKind::kAuto &&
                            ((opt_.kv_gpu >= 0 && opt_.kv_gpu < facts.ctx && opt_.kv_ram != 0) ||
                             !interfaces::backend_opt_get(clean_backend_opts, "strata_from").empty());
  facts.copy_named = strata || switch_named;
  facts.copy_allowed = kv_method.kind == interfaces::KvMethodKind::kAuto && opt_.kv_gpu < 0 && opt_.kv_ram != 0 &&
                       interfaces::backend_opt_get(clean_backend_opts, "strata_from").empty();
  // Trees nobody asked for, only where the controller chooses the width: a pinned one (--width N) drafts the drafter's
  // chain of N unless trees are asked for (its tree of N, plans.h build), so no tree round would need the exact K/V
  // below.
  facts.draft_trees_given = opt_.draft_trees;
  facts.draft_trees = opt_.draft_trees || (!opt_.draft_trees_given && opt_.speculative && opt_.width < 0 &&
                                           model_->draft_trees_by_default() && !strata);
  facts.block_drafters_offered = other_model != nullptr;
  plan::DraftTokens draft_tokens;
  std::unique_ptr<interfaces::Model> alone_model;  // the block drafters without the MTP layer beside them
  if (other_model) {
    const std::string blocks = block_drafters_of(*model_);
    draft_tokens = plan::offered_draft_tokens(facts.model, model_->drafter(),
                                              other_model->drafters() > 0 ? other_model->drafter() : "", blocks);
    // Beside an MTP layer, the block drafters alone where their rounds were measured too: the model opened as
    // --drafter names them.
    if (draft_tokens.alone > 0) {
      interfaces::ModelOptions alone = mo;
      alone.drafter = blocks;
      std::string why;
      if (auto m = interfaces::open_model(file_, alone, &why); m && m->model_tree()) alone_model = std::move(m);
      else draft_tokens.alone = 0;
    }
  }
  facts.mtp_layer_offered = alone_model != nullptr;
  plan::SetupSearch setups(plan::load_setups(facts), facts.ctx, draft_tokens);
  // The model with every drafter, without the block drafters, without the MTP layer beside them: the one the setup
  // opens is model_, the others wait.
  plan::SetupModels<std::unique_ptr<interfaces::Model>> setup_models(std::move(other_model), std::move(alone_model));
  // The K/V caches' method follows the setup: a tree round reads its context exactly.
  const auto configure_kv = [&](bool copy) {
    kv_config_ = {};
    auto& tiers = kv_config_;
    tiers.gpu = opt_.kv_gpu;
    tiers.ram = opt_.kv_ram;
    tiers.copy_gpu = opt_.kv_copy_gpu;
    const bool exact = opt_.draft_trees;
    if (!exact && kv_method.kind != interfaces::KvMethodKind::kExact) {
      tiers.method = strata ? FLYX_KV_STRATA : FLYX_KV_AUTO;
      tiers.method_arg = kv_method.bits;
      if (!strata) {
        const int start = kv_option_value(interfaces::backend_opt_get(clean_backend_opts, "strata_from"), -1);
        if (start >= 0) tiers.strata_from = start == 0 ? FLYX_STRATA_AT_ZERO : start;
      }
      auto option = [&](const char* key, int fallback) {
        return kv_option_value(interfaces::backend_opt_get(clean_backend_opts, key), fallback);
      };
      const int bits = kv_method.bits;
      kv_config_.take_indexer(interfaces::KvIndexerSpec::pair_indexer(
          "strata-" + std::to_string(bits) + "bit", bits,
          option("strata_denom", kv_storage::strata_default_denom(bits)),
          option("strata_least", kv_storage::kStrataLeast), option("strata_most", kv_storage::kStrataMost),
          option("strata_recent", 0)));
      tiers.split_open = copy;
      if (copy) tiers.split_at(std::min(kLeastExactKv, asked_ctx()));
    }
  };
  if (opt_.vision && !opt_.mmproj_file.empty() && !model_->vision())
    return *err = "--mmproj " + opt_.mmproj_file + ": file is not a supported vision projector (mmproj)", false;
  if (const std::string modes = activations_summary(model_->desc()); !modes.empty())
    log::info("flyx: activations (prefill/decode): %s%s", modes.c_str(),
              device_.fp4_inputs == 0 && modes.find("NVFP4 bf16") != std::string::npos
                  ? " (no FP4 tensor cores on this GPU)"
                  : "");
  eos_ = file_.eos_ids();
  // The chat format's own reply ends beside the file's (harmony's <|return|> and <|call|>), the special tokens the
  // vocabulary holds for them: where the template loaded is that format's alone.
  for (const std::string& text : chat_.stop_tokens()) {
    const int32_t id = tok_.added_id(text);
    if (tok_.special(id) && std::find(eos_.begin(), eos_.end(), id) == eos_.end()) eos_.push_back(id);
  }
  model_max_new_ = file_.max_new_tokens();
  grammar_vocab_ = model_->desc().vocab;

  // Token bytes, markers and stop ids are now fixed. Finish the CPU work before publishing the
  // engine, including on failed loads. An optional warm-up must not prevent serving plain text.
  std::future<void> vocab;
  if (opt_.prepare_reply_vocab && chat_.writes_reply_grammars())
    vocab = std::async([this] { grammar(); });
  // Each setup --auto may take is opened and solved, no weight read, until one is taken: that one loads.
  const EngineOptions opened_with = opt_;  // what load_unified starts from (it settles the context)
  bool loaded = false;
  const auto named_flag = [&](const char* key) -> std::optional<bool> {
    const auto value = interfaces::backend_opt_get(clean_backend_opts, key);
    if (value.empty()) return std::nullopt;
    return value == "1";  // the backend validates the option
  };
  const plan::PromptOverrides overrides{named_flag("flash_fp8"), named_flag("moe_pass_mxfp8")};
  plan::PromptPrecision prompt;
  while (const plan::LoadSetup* setup = loaded ? nullptr : setups.next()) {
    setup_models.swap_in(*setup, model_);
    decode_shape_.pool_fragment_room = compute_decode_pool_fragment_room();  // a setup passed over cleared it
    opt_ = opened_with;
    opt_.kv = setup->kv.format == kv_storage::KvFormat::nvfp4 ? FLYX_KV_NVFP4
              : setup->kv.format == kv_storage::KvFormat::fp8 ? FLYX_KV_FP8
                                                              : FLYX_KV_16;
    opt_.draft_trees = setup->draft_trees;
    prompt = plan::prompt_precision(facts.level, facts.model, setup->kv, {facts.kv, false}, facts.ctx, overrides);
    load_kv_geometry_.clear();
    configure_kv(setup->kv.copy);
    std::string why;
    loaded = load_unified(clean_backend_opts, to_abi_vision_device(vdev), to_abi_vision_quant(vquant),
                          to_abi_draft_weights(cur_dw), prompt, ahead.started(), &setups, &why);
    if (!loaded && setups.undecided()) setups.refuse(plan::SetupSearch::Refusal::kLoad, std::move(why));
  }
  if (!loaded) *err = setups.refusal();
  else if (const std::string reason = setups.reason(); !reason.empty())
    log::info("flyx: --auto %s: %s", plan::auto_level_name(opt_.auto_level), reason.c_str());
  if (loaded && !prompt.why.empty())
    log::info("flyx: --auto %s: prompt attention in e4m3%s where the GPU and backend options allow it, %s",
              plan::auto_level_name(opt_.auto_level), prompt.mxfp8 ? " and prompt experts' inputs in MXFP8" : "",
              prompt.why.c_str());
  if (loaded && setup_models.in() == plan::SetupDrafters::kNoBlockDrafters)
    log::info("flyx: drafter %s left out by --auto, as its line says (naming it with --drafter keeps it)",
              block_drafters_of(*setup_models.parked(plan::SetupDrafters::kEvery)).c_str());
  if (loaded && setup_models.in() == plan::SetupDrafters::kNoMtpLayer)
    log::info("flyx: MTP layer left out beside drafter %s by --auto, as its line says (--drafter all keeps it)",
              block_drafters_of(*model_).c_str());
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

namespace {
// The frozen decode budget already paid for the configured fixed arenas. Automatic
// concurrency can open more sessions after load. Live prefill budgets see those in free
// memory directly and must not charge them again.
void debit_extra_arenas(plan::PrefillBudgets& budget, const flyx_seq_size& size,
                        size_t sessions, int committed) {
  if (sessions <= size_t(committed)) return;
  const size_t extra = sessions - size_t(committed);
  const auto debit = [extra](uint64_t& room, uint64_t bytes) {
    if (room) room = bytes > (room - 1) / extra ? 1 : room - bytes * extra;
  };
  debit(budget.device_bytes, plan::session_device_bill(size, true));
  debit(budget.pinned_bytes, size.pinned);
  debit(budget.ram_bytes, size.host);
}
}  // namespace

// A solved decode layout against the budgets it was solved in.
static plan::ContextFit decode_layout_fit(const plan::UnifiedPlan& layout, const plan::PrefillBudgets& budget,
                                           bool before_weights = false) {
  using plan::ContextFit;
  using plan::CtxLimit;
  const auto& walk = layout.walk_result;
  if (!layout.manifest || !walk.valid)
    return ContextFit::unsized(layout.error.empty() ? "cannot size the full decode layout" : layout.error);
  const uint64_t device = plan::walk_device_need(walk);
  // With the sessions' graph room the solve lent it: its rounds capture no graphs of it.
  const uint64_t device_budget = budget.device_bytes ? budget.device_bytes + layout.lent_graph_bytes : 0;
  if (device_budget && device > device_budget)
    return ContextFit::shortage(CtxLimit::kGpu, "decode VRAM", device, device_budget);
  if (!layout.ok) return ContextFit::unsized(layout.error.empty() ? "cannot solve decode layout" : layout.error);
  const uint64_t pinned = before_weights ? plan::quoted_load_pinned_bytes(layout) : walk.host_peak_bytes;
  if (budget.pinned_bytes && pinned > budget.pinned_bytes)
    return ContextFit::shortage(CtxLimit::kHost, "pinned decode RAM", pinned, budget.pinned_bytes);
  const uint64_t ram = pinned + std::min(UINT64_MAX - pinned, walk.private_pageable_bytes);
  if (budget.ram_bytes && ram > budget.ram_bytes)
    return ContextFit::shortage(CtxLimit::kHost, "decode RAM", ram, budget.ram_bytes);
  return {};
}

plan::ContextFit Engine::check_shared_kv_fit(int end, const Session* reuse, const std::vector<KvForecast>& running,
                                             KvForecast* incoming, const plan::SessionPlan* requested,
                                             const SessionChange& change) {
  using plan::ContextFit;
  using plan::CtxLimit;
  *incoming = {};
  if (!unified_manifest_load_ || !api_->kv_pool_usage || !steady_decode_budgets_) return {};

  std::lock_guard<std::recursive_mutex> lock(resource_plan_mu());
  const auto& plan_in = requested ? *requested : full_session_;
  const bool continuing = reuse && reuse->capacity() >= plan_in.layout.max_ctx;
  const uint64_t id = reuse ? reuse->plan_session_id() : 0;
  auto work = make_unified_work_batch(1, 0, true);
  work.max_ctx = continuing ? reuse->capacity() : plan_in.layout.max_ctx;
  const int64_t demand_end = work.decode_demand_end(end);
  flyx_kv_pool_usage all{}, current{};
  if (api_->kv_pool_usage(bm_, 0, 0, &all) != 0) return ContextFit::unsized("cannot query shared KV pool usage");
  current = all;
  if (id && api_->kv_pool_usage(bm_, id, demand_end, &current) != 0)
    return ContextFit::unsized("cannot query session KV pool usage");

  interfaces::BoundModelTree bound;
  if (continuing) {
    bound.session.kv_geometry = reuse->kv_geometry();
    incoming->demand_device = std::max(current.demand_live, current.demand_target);
  } else if (work.max_ctx != full_session_.layout.max_ctx || plan_in.size.demand_device) {
    // A short sequence can have different KV homes, index groups and arena thresholds.
    // Quote its actual layout, at the requested end, without creating a sequence.
    auto layout = plan_in.layout;
    layout.paged_kv = FLYX_PAGED_KV_SESSION;
    layout.demand_end = demand_end;
    flyx_seq_size size{};
    std::string why;
    if (!query_seq_geometry(api_, bm_, layout, &size, &bound.session.kv_geometry, &why))
      return ContextFit::unsized(why.empty() ? "cannot query session K/V geometry" : why);
    incoming->demand_device = size.demand_device;
  } else {
    bound.session.kv_geometry = load_kv_geometry_.get();
  }
  bound.session.context_cap = work.max_ctx;

  plan::PrefillBudgets held{current.other_device, current.other_pinned,
                            current.other_pinned + current.other_pageable};
  auto add = [](uint64_t& total, uint64_t n) { total += std::min(UINT64_MAX - total, n); };
  auto difference = [](uint64_t a, uint64_t b) { return a - std::min(a, b); };
  for (const uint64_t peer : change.leaving) {
    flyx_kv_pool_usage others{};
    if (api_->kv_pool_usage(bm_, peer, 0, &others) != 0) return ContextFit::unsized("cannot query idle session KV pool usage");
    const uint64_t pinned = difference(all.other_pinned, others.other_pinned);
    const uint64_t pageable = difference(all.other_pageable, others.other_pageable);
    held.device_bytes = difference(held.device_bytes, difference(all.other_device, others.other_device));
    held.pinned_bytes = difference(held.pinned_bytes, pinned);
    held.ram_bytes = difference(held.ram_bytes, pinned + pageable);
  }
  add(held.device_bytes, incoming->demand_device);
  // A peer's physical pages are already in held. Only add the still-unmapped part
  // of its forecast. Simulated peers at load have no session ID and no live pages.
  for (const auto& r : running) {
    flyx_kv_pool_usage others = all;
    if (r.session_id && api_->kv_pool_usage(bm_, r.session_id, 0, &others) != 0)
      return ContextFit::unsized("cannot query peer session KV pool usage");
    const uint64_t device = difference(all.other_device, others.other_device);
    const uint64_t pinned = difference(all.other_pinned, others.other_pinned);
    const uint64_t pageable = difference(all.other_pageable, others.other_pageable);
    add(held.device_bytes, difference(r.pages.device_bytes, difference(device, others.demand_live)));
    add(held.device_bytes, difference(r.demand_device, others.demand_live));
    add(held.pinned_bytes, difference(r.pages.pinned_bytes, pinned));
    add(held.ram_bytes, difference(r.pages.ram_bytes, pinned + pageable));
  }
  auto budget = *steady_decode_budgets_;
  const size_t sessions = std::max(running.size() + 1, size_t(ledger_.reservations("session")) -
                                                           change.leaving.size() + size_t(change.made));
  debit_extra_arenas(budget, full_session_.size, sessions, sessions_.committed());
  auto debit = [](uint64_t& room, uint64_t bytes) {
    if (!room) return true;  // unbounded
    if (bytes >= room) return false;
    room -= bytes;
    return true;
  };
  if (!debit(budget.device_bytes, held.device_bytes))
    return ContextFit::shortage(CtxLimit::kGpu, "decode VRAM", held.device_bytes, budget.device_bytes);
  if (!debit(budget.pinned_bytes, held.pinned_bytes))
    return ContextFit::shortage(CtxLimit::kHost, "pinned decode RAM", held.pinned_bytes, budget.pinned_bytes);
  if (!debit(budget.ram_bytes, held.ram_bytes))
    return ContextFit::shortage(CtxLimit::kHost, "decode RAM", held.ram_bytes, budget.ram_bytes);

  // The same sparse spans and placement choices as decode, including FP8 scales and draft copies.
  const auto loop = make_unified_loop_context();
  plan::PlanRequest request = exec::make_plan_request(loop, &bound, work);
  request.state = exec::snapshot_runtime_state(loop, work);
  request.state.budgets = budget;
  request.state.decode_budgets = budget;
  request.state.graph_room = graph_room_state(sessions);
  const auto candidate = unified_planner_.solve_decode_layout(request, end, /*use_cache=*/false);
  if (auto fit = decode_layout_fit(candidate, budget); !fit.fits()) return fit;

  incoming->round_ms = candidate.exec_ms;
  incoming->holds_layers = plan::holds_every_layer(candidate);
  if (!incoming->holds_layers) {
    // No CPU MLPs: a prompt pass streams the dense layers off the device, whose further rows cost the GPU's work alone.
    plan::DecodeRoundModel rows;
    rows.manifest = candidate.manifest.get();
    rows.walk = &candidate.walk_plan;
    rows.locations = &candidate.object_locations;
    rows.estimate = loop.estimate_step_work;
    rows.heat = &expert_heat_;
    rows.speeds = &hardware_speeds_;
    const int wide = std::max(2, prefill_base());
    const auto one = plan::price_decode_round(rows, 1, end), pass = plan::price_decode_round(rows, wide, end);
    if (one.ok && pass.ok) incoming->prompt_row_ms = std::max(0.0, pass.ms - one.ms) / (wide - 1);
  }
  const auto& layout = candidate.walk_plan;
  const uint64_t gran = std::max<uint64_t>(1, candidate.walk_granule_bytes);
  const plan::WalkIndex index(*candidate.manifest);
  for (const auto& obj : candidate.manifest->objects) {
    if (obj.scope != interfaces::ObjectScope::session || !obj.persistent) continue;
    const auto keep = layout.keep[obj.id];
    if (keep != plan::Keep::resident && keep != plan::Keep::host_read) continue;
    const uint64_t bytes = index.committed_bytes(size_t(obj.id), gran);
    const uint64_t mapped = ((bytes + gran - 1) / gran) * gran;
    if (keep == plan::Keep::resident) {
      incoming->pages.device_bytes += mapped;
    } else {
      incoming->pages.ram_bytes += mapped;
      if (!plan::host_copy_pageable(layout, size_t(obj.id))) incoming->pages.pinned_bytes += mapped;
    }
  }
  return {};
}

bool Engine::fits_shared_kv(int end, const Session* reuse, const std::vector<KvForecast>& running,
                            KvForecast* incoming, const plan::SessionPlan* requested,
                            const SessionChange& change) {
  return check_shared_kv_fit(end, reuse, running, incoming, requested, change).fits();
}

int Engine::priced_bound_pass_rows(const plan::UnifiedPlan& decode, const interfaces::BoundModelTree* bound_model,
                                   int64_t post_ctx) {
  if (!api_->seq_size || !decode.ok || !steady_decode_budgets_ || !model_) return 0;
  std::lock_guard<std::recursive_mutex> lock(resource_plan_mu());
  flyx_seq_layout none = full_session_.layout;
  none.bound_pass_rows = 0;
  flyx_seq_size none_size{};
  if (api_->seq_size(bm_, &none, &none_size) != 0) return 0;
  // Every session keeps the room, and it never takes what the full-context sessions the load holds without it need
  // (BoundPassSessionPromise): priced for those sessions or the ones the decode layouts are solved for, the more.
  plan::BoundPassSessionPromise promise;
  promise.decode_budget = steady_decode_budgets_->device_bytes;
  promise.held_bytes = decode.held_peak_bytes;
  promise.holds_every_weight = plan::holds_every_weight(decode);
  promise.session_bytes = none_size.device;
  promise.bill_bytes = plan::session_device_bill(none_size, true);
  promise.committed_sessions = std::max(1, sessions_.committed());
  promise.decode_sessions = sessions_.limit() == 0 ? 2 : std::max(1, sessions_.limit());
  promise.ceiling = sessions_.limit() > 0 ? sessions_.limit() : kDefaultSessions;
  const int full_sessions = promise.full_sessions();
  const uint64_t sessions = uint64_t(std::max(full_sessions, promise.decode_sessions));
  // No pass is wider than an explicit prefill_chunk, one on the bound layout neither.
  const int widest = std::min(opt_.prefill_chunk > 0 ? prefill_chunk_ : INT_MAX,
                              prefill_pass_rows_cap(std::min(backend_max_prefill_rows(), std::max(opt_.max_ctx, 1)),
                                                    load_kv_geometry_.get().get()));
  const exec::LoopContext loop = make_unified_loop_context();
  const auto vmm = resource_vmm_cost_;
  std::vector<plan::BoundPassWidthQuote> quotes;
  // Before any publish has run, what one costs past its copies (exec::PublishOverhead) is timed here: solving a
  // prompt's own layout, with the decode layout it returns to, is what the two publishes solve.  Each width's is the
  // median of three solves from nothing, so that the same load keeps the same width.  On a planner of its own, its
  // manifests built first by a narrower pass, so that the engine's caches keep only what its rounds solve; the
  // prompt's own layout solved as without the room (the whole budget, no bound layout borrowed).  A publish timed
  // so leaves out its mapping: what the prompt's own layout maps past the decode layout is priced beside it
  // (plan::own_layout_vmm_ms); one observed has it in.  Its move back to the decode layout is the planner's price of
  // that layout (plan::OwnLayoutExtras).
  std::optional<plan::UnifiedPlanner> own_planner;
  if (publish_overhead_.observed_swaps == 0) own_planner.emplace();
  const uint64_t decode_need = plan::walk_device_need(decode.walk_result);
  // What a decoded token costs on a layout.  Where no round plan drafts, the round the solve prices.  A drafter's
  // rounds run at the width the speculation chooser picks and give more than a token each, where the solve prices one
  // round at the expected width (WorkBatch::round_width's verify rows and draft steps): the layout's round plans
  // priced as the chooser starts from them (price_layout_rounds: each plan's verify rows and draft steps, the
  // drafters' reads where the layout keeps them), at the tokens the sessions' acceptance expects of each
  // (SpecController::layout_tokens, a tree rated as none), the round giving the most tokens a millisecond
  // (plan::decoded_token_price).  On its residents, without the expert cache: a cache layer without heat is priced
  // blind to how many experts it holds (cache_serves), and what the room costs is the residents it takes.
  std::vector<double> round_tokens;
  if (std::any_of(plans_.drafters.begin(), plans_.drafters.end(), [](int d) { return d >= 0; }))
    for (size_t i = 0; i < plans_.widths.size(); ++i)
      round_tokens.push_back(plans_.drafter_trees[i] ? 0.0
                                                     : SpecController::layout_tokens(prices_.tokens, plans_.drafters[i],
                                                                                     plans_.widths[i]));
  const auto token_price = [&](const plan::UnifiedPlan& layout, int context) {
    plan::DecodedTokenPrice p;
    if (!round_tokens.empty() && layout.manifest)
      p = plan::decoded_token_price(
          price_layout_rounds(layout, *layout.manifest, context, /*cache_layers=*/{}).ms, round_tokens);
    if (p.round < 0) p.ms = layout.exec_ms;
    return p;
  };
  constexpr int kStart = 64;  // the context a layout solved at the start of a session is priced at
  const plan::DecodedTokenPrice base = token_price(decode, kStart);
  std::vector<double> publish_ms;
  std::vector<plan::OwnLayoutExtras> own_extras;
  std::vector<plan::PlanRequest> kept_rounds;
  // Widths from two rounds' rows, doubling.
  for (int rows = 2 * FLYX_MAX_ROWS; rows <= widest; rows *= 2) {
    flyx_seq_layout kept = none;
    kept.bound_pass_rows = rows;
    flyx_seq_size size{};
    if (api_->seq_size(bm_, &kept, &size) != 0) break;
    const uint64_t each = plan::session_device_bill(size, true) - std::min(plan::session_device_bill(size, true),
                                                                            plan::session_device_bill(none_size, true));
    if (each == 0) break;  // the backend keeps no room for such passes (no paged runtime, or no such passes at all)
    plan::BoundPassWidthQuote q;
    q.rows = rows;
    q.device_bytes = each * sessions;
    plan::PrefillBudgets budgets = *steady_decode_budgets_;
    const std::optional<uint64_t> room_budget = promise.budget_with_room(each);
    if (!room_budget) break;
    budgets.device_bytes = *room_budget;
    // The rounds' pageable expert stage covers such a pass's routed groups (WorkBatch::bound_pass_rows).
    plan::WorkBatch round = make_unified_work_batch(1, 0, true);
    round.bound_pass_rows = rows;
    plan::PlanRequest req = exec::make_plan_request(loop, bound_model, round);
    req.state = exec::snapshot_runtime_state(loop, round);
    req.state.budgets = budgets;
    req.state.decode_budgets = budgets;
    const plan::UnifiedPlan kept_layout = unified_planner_.solve_decode_layout(req, post_ctx, /*use_cache=*/false);
    if (!kept_layout.ok) break;
    q.token_ms = token_price(kept_layout, kStart).ms;
    plan::PlanRequest pass = req;
    pass.work = make_unified_work_batch(rows, 0, false);
    pass.work.bound_pass_rows = rows;
    plan::OwnLayoutExtras extras;
    if (own_planner) {
      plan::PlanRequest own = pass;
      own.work.bound_pass_rows = 0;
      own.state.active_phase = 0;
      own.state.budgets = *steady_decode_budgets_;
      own.state.decode_budgets = own.state.budgets;
      if (quotes.empty()) {
        plan::PlanRequest first = own;
        first.work = make_unified_work_batch(FLYX_MAX_ROWS, 0, false);
        (void)own_planner->plan(first);
      }
      // Solved from nothing each time (the solved layouts dropped, the manifests kept), as a prompt's two publishes
      // solve the two layouts, three times: their median (plan::publish_from_solves_ms).
      std::vector<double> solves_ms;
      plan::UnifiedPlan own_layout;
      for (int i = 0; i < 3; ++i) {
        own_planner->clear_cache();
        const double t0 = os::now_ms();
        own_layout = own_planner->plan(own);
        if (!own_layout.ok) break;
        solves_ms.push_back(os::now_ms() - t0);
      }
      if (own_layout.ok) {
        pass.publish_overhead_ms = plan::publish_from_solves_ms(std::move(solves_ms));
        if (vmm && vmm->granule_bytes > 0)
          extras.maps_ms = plan::own_layout_vmm_ms(plan::walk_device_need(own_layout.walk_result), decode_need,
                                                   vmm->granule_bytes,
                                                   vmm->map_ms_per_granule + vmm->access_ms_per_granule +
                                                       vmm->unmap_ms_per_granule);
        extras.move_back_ms = own_layout.move_to_decode_ms;
      }
    }
    publish_ms.push_back(pass.publish_overhead_ms);
    own_extras.push_back(extras);
    kept_rounds.push_back(std::move(req));
    if (const auto saved = plan::bound_pass_saving_ms(kept_layout, pass, rows)) q.saved_ms = *saved + extras.ms();
    quotes.push_back(q);
  }
  const int tokens = plan::DecodeLayoutAmortization{}.bound_pass_tokens;
  // The end of the served context, with a width's room and without any: a decoded token on the decode layout there, and
  // the passes of a prompt that fills it.  That prompt is solved as the loop solves one, on a planner of its own (the
  // engine's caches keep only what its rounds solve), the room of the sessions its budgets bill taken off them.  Its
  // last kFullRows rows are solved, where the K/V is largest, and each solve is bounded: a longer prompt has a manifest
  // and a walk more for every pass, and where the host's RAM holds it at no width, the search goes on to ever narrower
  // passes.  A prompt unsolved within the bound counts as one that fits at no width.
  // The K/V a session maps outside the manifest as it grows (the MTP layer's) comes off them too: at the start of a
  // session it is empty, and no session is open here to report it.
  const int full_ctx = std::max(opt_.max_ctx, 1);
  constexpr int kFullRows = 262144;
  constexpr size_t kFullWalks = 1024, kFullStayPasses = 256;
  const int full_rows = std::min(full_ctx, kFullRows);
  const auto less = [](plan::PrefillBudgets b, uint64_t bytes) {
    if (b.device_bytes > 0) b.device_bytes = b.device_bytes > bytes ? b.device_bytes - bytes : 1;  // 0: unbounded
    return b;
  };
  const uint64_t full_demand = none_size.demand_device;
  const auto full_token_ms = [&](plan::PlanRequest round) {
    round.state.budgets = less(round.state.budgets, full_demand);
    round.state.decode_budgets = round.state.budgets;
    const plan::UnifiedPlan layout = unified_planner_.solve_decode_layout(round, full_ctx, /*use_cache=*/false);
    return layout.ok ? token_price(layout, full_ctx).ms : std::numeric_limits<double>::infinity();
  };
  plan::UnifiedPlanner full_planner;
  const auto full_prompt = [&](int rows, uint64_t room, const plan::PrefillBudgets& decode_budgets) {
    plan::WorkBatch work = make_unified_work_batch(full_rows, full_ctx - full_rows, false);
    work.bound_pass_rows = rows;
    plan::PlanRequest req = exec::make_plan_request(loop, bound_model, work);
    req.state = exec::snapshot_runtime_state(loop, work);
    req.state.active_phase = 0;
    req.prefill_policy.max_walks = kFullWalks;
    req.prefill_policy.max_stay_passes = kFullStayPasses;
    // No sub-batch is wider than an explicit prefill_chunk.
    if (opt_.prefill_chunk > 0) req.state.max_prefill_rows = std::min(req.state.max_prefill_rows, prefill_chunk_);
    const uint64_t taken = room + full_demand;
    req.state.budgets = less(req.state.budgets, taken);
    req.state.decode_budgets = less(decode_budgets, full_demand);
    req.budget_for_shape = [live = req.budget_for_shape, less,
                            taken](const plan::HandPlanShape& shape) -> std::optional<plan::PrefillBudgets> {
      const auto b = live(shape);
      return b ? std::optional(less(*b, taken)) : std::nullopt;
    };
    const plan::UnifiedPlan prompt = full_planner.plan(req);
    std::optional<plan::HandPlanShape> shape;
    if (prompt.ok) shape = prompt.shape;
    if (shape && opt_.prefill_chunk > 0)
      shape->pass_rows = std::min(shape->pass_rows > 0 ? shape->pass_rows : full_rows, prefill_chunk_);
    return shape;
  };
  std::optional<double> bare_token_ms;
  const auto full_token_extra_ms = [&](size_t i) {
    if (!bare_token_ms) {
      plan::PlanRequest bare = kept_rounds[i];
      bare.work.bound_pass_rows = 0;
      bare.state.budgets = *steady_decode_budgets_;
      bare_token_ms = full_token_ms(bare);
    }
    return std::isfinite(*bare_token_ms) ? full_token_ms(kept_rounds[i]) - *bare_token_ms : 0.0;
  };
  std::optional<plan::HandPlanShape> bare_prompt;
  const auto narrows_full_prompt = [&](size_t i) {
    if (!bare_prompt) bare_prompt = full_prompt(0, 0, *steady_decode_budgets_);
    if (!bare_prompt) return false;
    const uint64_t each = quotes[i].device_bytes / sessions;
    const auto prompt = full_prompt(quotes[i].rows, each * uint64_t(promise.committed_sessions),
                                    kept_rounds[i].state.budgets);
    return !prompt || plan::narrower_prompt_passes(*prompt, *bare_prompt, full_rows);
  };
  const int rows = plan::settle_bound_pass_rows(quotes, base.ms, tokens, full_token_extra_ms, narrows_full_prompt);
  if (opt_.verbose) {
    std::string table;
    for (size_t i = 0; i < quotes.size(); ++i) {
      const auto& q = quotes[i];
      const plan::OwnLayoutExtras extras = i < own_extras.size() ? own_extras[i] : plan::OwnLayoutExtras{};
      char one[280];
      std::snprintf(one, sizeof one,
                    "%s%d rows: %.1f MiB, a token %.3f ms, saves %s (a publish %.1f ms, maps %.1f ms, the move back "
                    "%.1f ms)%s",
                    table.empty() ? "" : "; ", q.rows, double(q.device_bytes) / 1048576.0, q.token_ms,
                    q.saved_ms ? (std::to_string(int(*q.saved_ms + 0.5)) + " ms").c_str() : "(not on the layout)",
                    i < publish_ms.size() ? publish_ms[i] : 0.0, extras.maps_ms, extras.move_back_ms,
                    q.narrows_prompt ? ", narrows a full context's prompt" : "");
      table += one;
    }
    char by[96] = "the solve's round";
    if (base.round >= 0)
      std::snprintf(by, sizeof by, "round %s: %.2f tokens", round_name(size_t(base.round)).c_str(),
                    round_tokens[size_t(base.round)]);
    log::info("flyx: prompt passes on the bound decode layout: room for %d rows in each of %llu sessions (%d at full "
              "context without it; a token %.3f ms without it (%s), weighed over %d tokens): %s",
              rows, static_cast<unsigned long long>(sessions), full_sessions, base.ms, by, tokens,
              table.empty() ? "no width priced" : table.c_str());
  }
  return rows;
}

bool Engine::keep_bound_pass_rows(int rows, std::string* err) {
  if (rows > 0) {
    // None where the backend's sessions keep no room for such passes: a session's bill the same with it (seq_size).
    std::lock_guard lock(session_mu_);
    const auto bill = [&](int room) {
      flyx_seq_layout layout = full_session_.layout;
      layout.bound_pass_rows = room;
      flyx_seq_size size{};
      return api_->seq_size(bm_, &layout, &size) == 0 ? plan::session_device_bill(size, true) : 0;
    };
    if (bill(rows) <= bill(0)) rows = 0;
  }
  if (rows > prefill_chunk_ && !plans_.bound &&
      plan::lower_bound_prefill(api_, bm_, *model_, rows, &plans_.bound) != 0) {
    const char* detail = api_->last_error ? api_->last_error() : nullptr;
    plans_.bound = nullptr;
    return *err = std::string("bound prefill plan: ") + (detail && *detail ? detail : "refused"), false;
  }
  std::lock_guard lock(session_mu_);
  if (full_session_.layout.bound_pass_rows != rows) {
    const int was = std::exchange(bound_pass_rows_, rows);
    if (!take_context(opt_.max_ctx, err)) return bound_pass_rows_ = was, false;
  }
  return true;
}

plan::SessionPlan Engine::plan_for_capacity(int capacity) const {
  std::lock_guard lock(session_mu_);
  // ABI 56 permits draft windows and their rollback policy to depend on the sequence capacity.
  if (model_->drafters() > 0) return full_session_;
  const auto shorter = plan::plan_for_capacity(api_, bm_, full_session_, capacity,
                                              ledger_.budget() ? budget_.sessions_room : UINT64_MAX, host_room(),
                                              host_pageable_budget_);
  if (qsa_rounds(full_session_.layout) != qsa_rounds(shorter.layout)) return full_session_;
  return shorter;
}

bool Engine::session_plan(const flyx_seq_layout& layout, plan::SessionPlan* out, std::string* err) const {
  std::lock_guard lock(session_mu_);
  const flyx_seq_layout& loaded = full_session_.layout;
  if (layout.method != loaded.method || layout.method_arg != loaded.method_arg ||
      layout.strata_from != loaded.strata_from)
    return *err = "another K/V method, copy or AUTO switch than the loaded sessions'", false;
  *out = {};
  out->layout = layout;
  out->sizing_epoch = session_bill_epoch_;
  if (api_->seq_size(bm_, &layout, &out->size) != 0) {
    const char* detail = api_->last_error();
    return *err = std::string("seq_size: ") + (detail && *detail ? detail : "refused"), false;
  }
  return true;
}

bool Engine::reserve_session(const plan::SessionPlan& plan, Lease* gpu, Lease* host, Lease* pageable, std::string* err) {
  static std::atomic<uint64_t> next_id{1};
  const auto owner = std::to_string(next_id++);
  std::lock_guard lock(session_mu_);
  if (plan.size.host_mapped > plan.size.host) {
    *err = "backend session bill has host_mapped exceeding host";
    return false;
  }
  const uint64_t unmapped = plan.size.host - plan.size.host_mapped;
  const uint64_t pg_used = host_unmapped_in_use();
  const uint64_t pg_avail = host_pageable_budget_ > pg_used ? host_pageable_budget_ - pg_used : 0;
  // A zero host budget means no host bytes (the device ledger also supports an unknown budget).
  if (plan.size.host > host_ledger_.available() || unmapped > pg_avail) {
    *err = "not enough host memory for another session's K/V and checkpoints (--kv-ram)";
    return false;
  }
  const uint64_t session_dev_bill = plan::session_device_bill(plan.size, unified_manifest_ready_);
  // The device lease and its in-flight count appear together to session_counts(): a refusal below drops the lease
  // before the lock is given back.
  const auto counts = sessions_.lock_counts();
  Lease device = ledger_.reserve("session", owner, session_dev_bill, err);
  if (!device) {
    *err = "not enough GPU memory for another session: " + *err;
    return false;
  }
  Lease total_host = host_ledger_.reserve("session", owner, plan.size.host, err);
  if (!total_host) return false;
  *pageable = pageable_ledger_.reserve("session", owner, unmapped, err);
  if (!*pageable) return false;
  *host = std::move(total_host);
  *gpu = std::move(device);
  host_mapped_.fetch_add(plan.size.host_mapped);
  sessions_.build_began();  // the caller's build ends it (Session)
  note_graph_sessions();
  bump_decode_state_epoch();
  return true;
}

void Engine::note_decode_bound(uint32_t round_graphs, uint64_t lent_graph_bytes) {
  bound_round_graphs_.store(round_graphs);
  bound_lent_graph_bytes_.store(lent_graph_bytes);
  note_graph_sessions();
}

void Engine::note_graph_sessions() {
  // Read after the write it follows (a publish's bits, an admission's lease): of a publish and an admission side by
  // side, one reads the other's.
  const uint32_t round_graphs = bound_round_graphs_.load();
  if (round_graphs == 0) return;
  const int leased = int(ledger_.reservations("session"));
  const auto raise = [leased](std::atomic<int>& most_of) {
    int most = most_of.load();
    while (leased > most && !most_of.compare_exchange_weak(most, leased)) {
    }
    return leased > most;
  };
  const bool own = (round_graphs & FLYX_ROUND_GRAPHS_OWN) && raise(graph_own_sessions_most_);
  const bool batch = (round_graphs & FLYX_ROUND_GRAPHS_BATCH) && raise(graph_batch_sessions_most_);
  if (own || batch) bump_decode_state_epoch();
}

plan::RuntimeStateSnapshot::GraphRoom Engine::graph_room_state(size_t sessions) const {
  const exec::CommittedSessionBills bills = committed_session_bills();
  const uint64_t graph_device = bills.known ? bills.graph_device : full_session_.size.graph_device;
  const uint64_t graph_batch_device = bills.known ? bills.graph_batch_device : full_session_.size.graph_batch_device;
  const uint64_t n = std::max<uint64_t>(sessions, uint64_t(std::max(1, sessions_.committed())));
  plan::RuntimeStateSnapshot::GraphRoom room;
  room.own = n * graph_device;
  room.batch = n * graph_batch_device;
  room.own_taken = uint64_t(std::max(0, graph_own_sessions_most_.load())) * graph_device;
  room.batch_taken = uint64_t(std::max(0, graph_batch_sessions_most_.load())) * graph_batch_device;
  return room;
}

namespace {

// Native WDDM reports a backend floor, WSL signals paged memory. Session
// admission and the steady plan must agree on how much of that floor is paid.
struct SessionKeep {
  uint64_t kept = 0, session = 0;
  bool wddm = false;
};
SessionKeep session_keep(uint64_t total, int64_t user_reserve, uint64_t live_floor, uint64_t device_floor,
                         uint64_t granularity) {
  const bool gpu_paged = os::gpu_memory_paged();
  SessionKeep k;
  k.wddm = plan::wddm_device_memory(gpu_paged, std::max(live_floor, device_floor));
  k.kept = exec::session_device_reserve(total, gpu_paged, user_reserve, live_floor, device_floor, granularity);
  k.session = plan::session_room_device_reserve(k.kept, k.wddm, user_reserve >= 0);
  return k;
}

}  // namespace

void Engine::note_paged_owner(bool live) {
  sessions_.note_owner(live);
  bump_decode_state_epoch();
}

bool Engine::probe_session_bills(const flyx_seq_layout& layout, exec::CommittedSessionBills* out,
                                 std::string* err, bool at_capacity) const {
  *out = {};
  if (!api_ || !bm_ || !api_->seq_size) return *err = "no backend model to size sessions", false;
  flyx_seq_layout shared = layout;
  shared.paged_kv = FLYX_PAGED_KV_SESSION;
  flyx_seq_size fixed{};
  if (api_->seq_size(bm_, &shared, &fixed) != 0) {
    const char* detail = api_->last_error ? api_->last_error() : nullptr;
    return *err = std::string("seq_size: ") + (detail && *detail ? detail : "refused"), false;
  }
  // Only the fixed arena is committed per session. The walk prices one active prefix at capacity.
  // Linear demand buffers outside the manifest also need to fit once, never once per idle session.
  auto active = fixed;
  if (at_capacity && fixed.demand_device)
    active.unpaged_device += fixed.demand_device;
  *out = exec::committed_session_bills(active, fixed);
  return true;
}

void Engine::invalidate_session_bills() const {
  sessions_.forget_bills();
  bump_decode_state_epoch();
}

exec::CommittedSessionBills Engine::committed_session_bills() const {
  std::unique_lock<std::recursive_mutex> admission(session_mu_, std::try_to_lock);
  if (!admission.owns_lock()) {
    // Busy: the last sizing's bills (a width change that bumped the epoch is priced at the next call that gets in).
    return sessions_.bills().value_or(exec::CommittedSessionBills{});
  }
  if (full_session_.layout.max_ctx <= 0) return {};  // no loaded layout: nothing committed to size
  const uint64_t epoch = session_bill_epoch_;
  if (const auto stored = sessions_.bills(epoch)) return *stored;
  exec::CommittedSessionBills bills;
  std::string why;
  if (!probe_session_bills(full_session_.layout, &bills, &why)) {
    if (opt_.verbose) log::warn("flyx: the committed sessions' bills: %s", why.c_str());
    return {};
  }
  sessions_.store_bills(bills, epoch);
  return bills;
}

int Engine::sessions_that_fit() const {
  std::lock_guard lock(session_mu_);
  uint64_t n = ledger_.budget() && budget_.session_bytes ? ledger_.available() / budget_.session_bytes : 1 << 20;
  if (budget_.session_host_bytes)
    n = std::min(n, host_ledger_.available() / budget_.session_host_bytes);
  const uint64_t unmapped = budget_.session_host_bytes > budget_.session_host_mapped
                                ? budget_.session_host_bytes - budget_.session_host_mapped
                                : 0;
  if (unmapped) {
    const uint64_t pg_used = host_unmapped_in_use();
    const uint64_t pg_avail = host_pageable_budget_ > pg_used ? host_pageable_budget_ - pg_used : 0;
    n = std::min(n, pg_avail / unmapped);
  }
  return static_cast<int>(std::min<uint64_t>(n, std::numeric_limits<int>::max()));
}

std::string Engine::memory_report() const {
  std::lock_guard lock(session_mu_);
  std::string r;
  if (unified_manifest_load_ && budget_.paged_device > 0) {
    r = "paged GPU " + gb(budget_.paged_device) + " | sessions room " + gb(ledger_.available()) + " of " +
        gb(ledger_.budget());
  } else {
    r = ledger_.report();
  }
  r += " | one session (" + std::to_string(opt_.max_ctx) + " tokens) " + gb(budget_.session_bytes);
  if (budget_.layout.device_positions < opt_.max_ctx)
    r += " on the GPU (K/V of " + std::to_string(budget_.layout.device_positions) + " tokens) and " +
         gb(budget_.session_host_bytes) + " in host memory";
  return r;
}

int Engine::image_token_budget_for(int max_ctx, int vision_max_tokens, int model_max_tokens,
                                   const std::string& detail) {
  const int avail = std::max(256, prompt_limit(max_ctx) - 256);
  // The most the model's image processor gives an image (its own resolution), within the prompt's room.
  const int most = model_max_tokens > 0 ? std::min(model_max_tokens, avail) : avail;
  std::string norm;
  if (!interfaces::normalize_image_detail(detail, &norm, nullptr)) norm = "auto";
  int budget = 0;
  if (norm == "low") {
    budget = std::min(256, most);
  } else if (norm == "high") {
    budget = most;
  } else {
    // Within half the prompt's room.  Kept per image, independent of the conversation's image count, so adding an
    // image on a later turn never changes earlier turns' VisionCache keys or invalidates their KV/GDN prefix cache.
    budget = std::min(most, std::max(256, avail / 2));
  }
  if (vision_max_tokens > 0) budget = std::min(budget, vision_max_tokens);
  return std::max(16, budget);
}

int Engine::image_token_budget(const std::string& detail, size_t /*n_images*/) const {
  const interfaces::VisionAdapter* adapter = model_ ? model_->vision() : nullptr;
  return image_token_budget_for(opt_.max_ctx, opt_.vision_max_tokens, adapter ? adapter->max_tokens() : 0, detail);
}

int32_t Engine::image_full_embeds(const interfaces::ImageInput& img, int max_tokens, int32_t n_embeds) const {
  std::string detail;
  if (!interfaces::normalize_image_detail(img.detail, &detail, nullptr)) return n_embeds;
  vision::VisionGrant grant;
  if (!vision_cache_.granted({img.sha256, detail, max_tokens}, &grant) || grant.budget >= max_tokens) return n_embeds;
  return std::max(grant.full_embeds, n_embeds);
}

bool Engine::encode_image(const interfaces::ImageInput& img, int max_tokens,
                          std::shared_ptr<const vision::CachedVision>* out, std::string* err,
                          bool* client_error) const {
  auto fail_client = [&](const std::string& msg) {
    if (client_error) *client_error = true;
    *err = msg;
    return false;
  };
  auto fail_internal = [&](const std::string& msg) {
    if (client_error) *client_error = false;
    *err = msg;
    return false;
  };
  if (!has_vision()) return fail_client("this model has no vision encoder loaded (pass --mmproj <mmproj.gguf>)");
  std::string norm_detail;
  if (!interfaces::normalize_image_detail(img.detail, &norm_detail, err)) {
    if (client_error) *client_error = true;
    return false;
  }
  const vision::VisionCacheKey key{img.sha256, norm_detail, max_tokens};
  if (vision_cache_.get(key, out)) return true;

  // Beat 0 of input preparation (core/exec/input_prep.h): the encoder's weights read ahead where the backend keeps them
  // off the device (vision=disk), beside the CPU's decode and preprocessing of the image below.
  input_prep::prefetch_vision(api_, bm_);
  const double t_enc0 = os::now_ms();
  interfaces::RgbImage rgb;
  if (!vision::decode_image_bytes(img.bytes.data(), img.bytes.size(), &rgb, err, model_->vision()->alpha_background())) {
    if (client_error) *client_error = true;
    return false;
  }
  rgb.sha256 = img.sha256;

  interfaces::PreparedMedia pm;
  int budget = max_tokens;  // the budget pm was preprocessed at
  auto prepare = [&](int b) {
    if (!model_->vision()->preprocess(rgb, b, &pm, err)) return false;
    if (pm.n_patches <= 0 || pm.patch_dim <= 0 || pm.tokens.empty() || pm.n_embeds <= 0) {
      *err = "vision preprocess produced empty output";
      return false;
    }
    budget = b;
    return true;
  };
  // An image the GPU's memory capped before is encoded again (its embeddings evicted) at no more than the budget it
  // got then, so a conversation that holds it keeps its tokens while the memory holds that many patches.
  vision::VisionGrant grant;
  const bool granted = vision_cache_.granted(key, &grant) && grant.budget < max_tokens;
  if (!prepare(granted ? grant.budget : max_tokens)) {
    if (client_error) *client_error = true;
    return false;
  }
  const int full_embeds = granted ? grant.full_embeds : pm.n_embeds;
  // The image takes no more patches than the encoder's buffers hold now (vision_room: the prefill workspace it borrows
  // and the device's free memory), so a long context's load encodes it at fewer tokens instead of failing the request.
  // The patches follow the tokens (the adapters keep both to the budget), so the budget that leaves `room` patches is
  // the tokens in that proportion, one fewer at least: each pass takes fewer, and it stops where the adapter gives no
  // fewer (a floor of its own).
  auto room_now = [&]() -> int64_t {
    int32_t room = 0;
    return api_->vision_room && api_->vision_room(plans_.vision, &room) == 0 ? room : INT64_MAX;
  };
  auto fit_to = [&](int64_t room) {
    while (pm.n_patches > room && pm.n_embeds > 1) {
      const int before = pm.n_embeds;
      const int64_t b = std::min<int64_t>(before - 1, int64_t(before) * room / pm.n_patches);
      if (!prepare(int(std::max<int64_t>(1, b)))) return false;
      if (pm.n_embeds >= before) break;
    }
    return true;
  };
  int64_t room = room_now();  // the encoder's room as last measured
  int64_t cap = INT64_MAX;    // after an encode refused for memory: 7/8 of its patches
  int refused = 0;
  if (!fit_to(room)) return fail_internal(*err);
  const double t_pre = os::now_ms();

  const int out_h = model_->vision()->out_hidden() > 0 ? model_->vision()->out_hidden() : model_->desc().hidden;
  auto cv = std::make_shared<vision::CachedVision>();
  int32_t got_rows = 0;
  for (;;) {
    flyx_vision_input vi{};
    vi.patches = pm.patches.data();
    vi.n_patches = pm.n_patches;
    vi.patch_dim = pm.patch_dim;
    vi.grid_thw = pm.grid_thw.empty() ? nullptr : pm.grid_thw.data();
    vi.n_grids = static_cast<int32_t>(pm.grid_thw.size() / 3);
    vi.cu_seqlens = pm.cu_seqlens.size() >= 2 ? pm.cu_seqlens.data() : nullptr;
    vi.n_segs = pm.cu_seqlens.size() >= 2 ? static_cast<int32_t>(pm.cu_seqlens.size() - 1) : 0;
    cv->embeds.assign(size_t(pm.n_embeds) * size_t(out_h), 0.0f);
    const int rc = api_->encode_vision(plans_.vision, &vi, cv->embeds.data(), pm.n_embeds, &got_rows);
    if (rc == 0) break;
    // Refused for memory all the same: taken since it was measured, or an allocation the measure does not count.  The
    // refusal comes before any of the encoder's work, so another try costs a preprocess: measured again, and at most
    // 7/8 of the patches refused (the measure may not have moved).
    const std::string why = api_->last_error();
    const int before = pm.n_embeds;
    if (rc != FLYX_ERR_OOM || before <= 1) return fail_internal("encode_vision: " + why);
    ++refused;
    room = room_now();
    cap = pm.n_patches - std::max<int64_t>(1, pm.n_patches / 8);
    if (!fit_to(std::min(room, cap))) return fail_internal(*err);
    if (pm.n_embeds >= before) return fail_internal("encode_vision: " + why);
  }
  if (got_rows != pm.n_embeds)
    return fail_internal("encode_vision: produced " + std::to_string(got_rows) + " rows, expected " +
                         std::to_string(pm.n_embeds));
  if (pm.n_embeds < full_embeds) {
    // Its budget is kept: an encode after the cache evicts it asks no more (granted above).
    vision_cache_.grant(key, {budget, full_embeds});
    std::string held;
    if (room != INT64_MAX)
      held = "the vision encoder's buffers hold " + std::to_string(room) +
             " patches now (the prefill workspace and free GPU memory)";
    if (refused)
      held += std::string(held.empty() ? "" : "; ") + std::to_string(refused) + " encode" +
              (refused > 1 ? "s" : "") + " refused for memory all the same, the last tried again at " +
              std::to_string(cap) + " patches at most";
    if (held.empty() || (granted && budget == grant.budget && !refused && pm.n_patches <= room))
      held = "as it was when the GPU's memory first capped it (kept for this image while the model stays loaded)";
    log::warn("flyx: image %dx%d encoded at %d of %d tokens (%d patches)%s: %s", rgb.width, rgb.height, pm.n_embeds,
              full_embeds, pm.n_patches, pm.n_embeds <= 1 ? ", so the model all but does not see it" : "",
              held.c_str());
  }
  if (opt_.verbose) {
    const double t_end = os::now_ms();
    log::info("flyx: vision encode %dx%d -> %d patches -> %d tokens: %.1f ms (preprocess %.1f ms, ViT %.1f ms)",
              rgb.width, rgb.height, pm.n_patches, got_rows, t_end - t_enc0, t_pre - t_enc0, t_end - t_pre);
  }
  cv->tokens = std::move(pm.tokens);
  cv->embed_offsets = std::move(pm.embed_offsets);
  cv->n_embeds = pm.n_embeds;
  cv->full_embeds = full_embeds;
  cv->grid_thw = std::move(pm.grid_thw);
  cv->out_hidden = out_h;
  vision_cache_.put(key, cv);
  *out = std::move(cv);
  return true;
}

std::string fit_refusal_reason(const std::string& resource, const std::string& detail) {
  const std::string res = resource.empty() ? "unknown_room" : resource;
  if (detail.empty()) return res + ": no further detail";
  return res + ": " + detail;
}

bool unified_load_reads_offered(int load_reads, bool unbuffered, bool ahead_started, bool cpu_cold,
                                uint64_t copied_bytes, uint64_t pinned_bytes, uint64_t pageable_bytes,
                                uint64_t available_bytes) {
  if (load_reads > 0) return true;
  if (load_reads < 0 || !unbuffered || ahead_started || cpu_cold) return false;
  auto sat_add = [](uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; };
  const uint64_t need = sat_add(sat_add(copied_bytes, pinned_bytes), pageable_bytes);
  return need > available_bytes;
}


namespace {
// Check typed options and effective backend options (environment first, last key wins).
std::string unsupported_load_option(const EngineOptions& opt) {
  const auto value = [&](const char* key) { return interfaces::backend_opt_get(opt.backend_options, key); };
  if (const auto v = value("expert_profile"); !v.empty() && v != "0")
    return "expert_profile expects 0 (keep no record of this machine's expert routes). Remove it to keep one.";
  return {};
}
}  // namespace

// CUDA needs rates before packing. The host can seed prices after timing its loaded rounds.
void Engine::initialize_load_prices() {
  step_work_model_ = plan::ExactStepWorkModel::from_model(*model_, opt_.kv_format());
  exec::HardwareProbeRequest hpr;
  hpr.api = api_;
  hpr.bmodel = bm_;
  hpr.model = model_.get();
  hpr.step_work = step_work_model_.get();
  hpr.vmm_cost = resource_vmm_cost_;
  hpr.plain_round_ms = prices_.first_timed_ms();
  const std::string profile_dir = os::strata_profile_dir();
  if (interfaces::strata_cache_enabled(profile_dir, opt_.backend_options))
    hpr.cache_dir = profile_dir + "/plan_cache";
  hardware_speeds_ = exec::probe_hardware(hpr);
  rebuild_dense_cpu_fits();
}

int Engine::asked_ctx() const {
  const int trained = model_->trained_ctx();
  const int ceiling = trained > 0 ? std::min(trained, interfaces::kMaxContext) : interfaces::kMaxContext;
  return opt_.ctx_max || (!opt_.ctx_given && opt_.max_ctx == 0) ? ceiling : opt_.max_ctx;
}

flyx_seq_size Engine::loaded_session_size(flyx_seq_size size, int ctx) const {
  if (kv_config_.gpu < 0 || (api_->kv_pool_usage && (size.paged || size.demand_device)))
    size.device = plan::session_device_bill(size, true);
  if (size.device_positions == INT32_MAX) size.device_positions = ctx;
  return size;
}

// Only the session changes with the context: the open model, its drafters and any weight already placed stay.
bool Engine::take_context(int ctx, std::string* err) {
  const flyx_seq_layout layout = context_layout(ctx);
  flyx_seq_size size{};
  if (!api_->seq_size || api_->seq_size(bm_, &layout, &size) != 0)
    return *err = "cannot size a session of " + std::to_string(ctx) + " tokens: " + backend_message("seq_size failed"),
           false;
  if (!refresh_load_kv_geometry(layout, err)) return false;
  opt_.max_ctx = ctx;
  size = loaded_session_size(size, ctx);
  full_session_ = {layout, size, ++session_bill_epoch_};
  budget_.layout = layout;
  budget_.session_bytes = size.device;
  budget_.session_host_bytes = size.host;
  budget_.session_host_mapped = size.host_mapped;
  qsa_auto_rounded_sink_ = qsa_auto_rounding_sink();
  invalidate_session_bills();
  return true;
}

bool Engine::settle_context(const char* when, plan::ContextFit (Engine::*check)(), std::string* err) {
  const int wanted = opt_.max_ctx;
  plan::ContextFit bound = (this->*check)();
  if (bound.fits()) return true;
  if (bound.state == plan::ContextFit::State::short_of_memory && !opt_.ctx_max)
    return *err = "--ctx " + std::to_string(wanted) + " does not fit" + when + ". " + bound.why, false;
  // Each try sizes a session and solves a layout, about 10 ms on a large MoE: a context within 1/4096 of the longest
  // is taken for it.
  int lo = 0, hi = wanted;
  while (bound.state == plan::ContextFit::State::short_of_memory && hi - lo > std::max(1, lo / 4096)) {
    const int mid = lo + (hi - lo) / 2;
    if (!take_context(mid, err)) return false;
    plan::ContextFit fit = (this->*check)();
    if (fit.fits()) {
      lo = mid;
    } else {
      hi = mid;
      bound = std::move(fit);
    }
  }
  if (bound.state == plan::ContextFit::State::unknown) return *err = bound.why, false;
  if (!lo) return *err = std::string("no context fits the selected model") + when + ". " + bound.why, false;
  if (opt_.max_ctx != lo && !take_context(lo, err)) return false;
  budget_.ctx_limit = bound.limit;
  unified_planner_.clear_cache();
  log::info("flyx: --ctx max selected %d tokens%s (upper bound %d): %s", lo, when, wanted, bound.why.c_str());
  return true;
}

// Before a weight is read: the whole session and the steady decode layout at the end of the context, on the budgets
// the open model leaves.
plan::ContextFit Engine::context_fits_before_weights() {
  using plan::ContextFit;
  using plan::CtxLimit;
  std::string why;
  flyx_memory_info memory{};
  if (api_->memory && api_->memory(bm_, &memory) != 0)
    return ContextFit::unsized(backend_message("memory() failed after unified open"));
  uint64_t pinned_used = 0, pinned_cap = 0;
  if (!host_pinned(&pinned_used, &pinned_cap)) return ContextFit::unsized("cannot query pinned host capacity");
  exec::CommittedSessionBills bills;
  if (!probe_session_bills(full_session_.layout, &bills, &why, /*at_capacity=*/true)) return ContextFit::unsized(why);
  sessions_.store_bills(bills, full_session_.sizing_epoch);
  const auto pending = exec::pending_sessions(bills, session_counts().committed, 0, false);
  if (pending.host > host_ledger_.available())
    return ContextFit::shortage(CtxLimit::kHost, "session RAM", pending.host, host_ledger_.available());
  if (pending.unmapped > host_pageable_budget_)
    return ContextFit::shortage(CtxLimit::kHost, "session process memory", pending.unmapped, host_pageable_budget_);
  if (const uint64_t room = pinned_cap - std::min(pinned_cap, pinned_used); pinned_cap && pending.pinned > room)
    return ContextFit::shortage(CtxLimit::kHost, "pinned session RAM", pending.pinned, room);
  if (memory.total == 0) return {};
  if (const uint64_t room = memory.free - std::min(memory.free, budget_.device_reserve); pending.device > room)
    return ContextFit::shortage(CtxLimit::kGpu, "session VRAM", pending.device, room);
  if (!unified_manifest_load_) return {};

  // With demand paging the initial bucket alone says nothing about whether the last token fits.
  // Quote the steady layout at the end of this context. The planner bills the owner's paged K/V
  // and movable weights, while prefill_budgets deducts the session arenas exactly once.
  const interfaces::BoundModelTree bound = full_context_binding();
  const auto loop = make_unified_loop_context();
  // The solver places the full speculative round at the supplied end position. Starting
  // it at ctx - 1 here would count the extra rows again in the manifest's context.
  plan::PlanRequest request = exec::make_plan_request(loop, &bound, make_unified_work_batch(1, 0, true));
  request.state = exec::snapshot_runtime_state(loop, request.work);
  request.state.weights_on_disk = true;
  const auto& budget = request.state.budgets;
  if (!budget.device_bytes) {
    plan::PrefillBudgets checked;
    if (!prefill_budgets({}, &checked, &why)) return ContextFit::unsized(why);
    return ContextFit::shortage(CtxLimit::kGpu,
                                "no decode VRAM remains after reserving session memory and device headroom");
  }
  const plan::UnifiedPlan end = unified_planner_.solve_decode_layout(request, opt_.max_ctx, /*use_cache=*/false);
  plan::ContextFit fit = decode_layout_fit(end, budget, /*before_weights=*/true);
  if (!fit.fits()) return fit;
  // What the setup being opened does at the end of the context, for --auto (plan::SetupSearch::take).
  const int ctx = opt_.max_ctx, on_gpu = std::min(ctx, full_session_.layout.device_positions);
  load_quote_.end_ms = end.exec_ms;
  load_quote_.end_off_gpu = plan::bytes_off_gpu(end);
  load_quote_.end_rate = quoted_rate(end, ctx);
  load_quote_.all_on_gpu = plan::holds_weights_and_kv(end) && on_gpu >= ctx;
  if (opt_.verbose) {
    const auto mib = [](uint64_t bytes) { return double(bytes) / 1048576.0; };
    log::info("flyx: load quote at %d tokens, %d of them on the GPU: %.2f ms a round, %.1f MiB of weights off the GPU, "
              "%.1f of %.1f MiB taken beside a session of %.1f",
              ctx, on_gpu, end.exec_ms, mib(plan::weight_bytes_off_gpu(end)),
              mib(plan::walk_device_need(end.walk_result)), mib(budget.device_bytes), mib(pending.device));
  }
  return fit;
}

interfaces::BoundModelTree Engine::full_context_binding() const {
  interfaces::BoundModelTree bound;
  bound.session.kv_geometry = load_kv_geometry_.get();
  bound.session.context_cap = opt_.max_ctx;
  return bound;
}

// With the weights placed: admission's own check of a request that fills the context, on the budgets the placement
// left.  Those can be under what the load was planned on (CUDA graphs, draft heads, the experts' gather scratch, other
// processes).
plan::ContextFit Engine::context_fits_after_weights() {
  KvForecast forecast;
  return check_shared_kv_fit(opt_.max_ctx, nullptr, {}, &forecast, nullptr);
}

// Whatever else leaves the GPU for them (the embedding table costs a round nothing), each split checked before the
// weights are read.
bool Engine::split_load_kv(std::string* err) {
  if (!kv_config_.split_open) return true;
  const int ctx = opt_.max_ctx;
  const auto split = [&](int positions) -> std::optional<bool> {
    kv_config_.split_at(positions);
    if (!take_context(ctx, err)) return std::nullopt;
    plan::ContextFit fit = context_fits_before_weights();
    if (fit.state == plan::ContextFit::State::unknown) return *err = std::move(fit.why), std::nullopt;
    return fit.fits();
  };
  int kept = std::min(kLeastExactKv, ctx);
  const auto least = split(kept);
  if (!least) return false;
  const double least_ms = load_quote_.end_ms;
  for (int over = ctx; *least && over - kept > kLeastExactKv / 4;) {
    const int mid = kept + (over - kept) / 2;
    const auto ok = split(mid);
    if (!ok) return false;
    (*ok && load_quote_.end_ms <= least_ms * 1.001 ? kept : over) = mid;
  }
  kv_config_.split_at(kept);
  return take_context(ctx, err);
}

struct Engine::LoadResources {
  interfaces::ManifestRequest primary;
  exec::LoadManifests shapes;
  std::unordered_map<uint64_t, uint64_t> max_obj_bytes;
  uint64_t max_ws_bytes = 0;

  void absorb(const interfaces::ResourceManifest& m) {
    for (const auto& o : m.objects) {
      const uint64_t key = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
      auto& slot = max_obj_bytes[key];
      slot = std::max(slot, o.bytes);
    }
    for (const auto& step : m.steps) max_ws_bytes = std::max(max_ws_bytes, step.workspace_bytes());
  }
};

// The manifests the load placed its weights from, and where they went.
struct Engine::PlacedWeights {
  bool stated = false;  // false: the backend or the model states no resources, and nothing below is set
  LoadResources resources;
  plan::LoadPlacement placement;
  plan::KeySet off_gpu_keys;  // decode_off_gpu_keys_ as the placement left it
  // The load solves and publishes for the primary (owner) session, whose geometry is the snapshot this load took, but
  // no session exists yet.  This tree-less binding (valid() false: every other request field still comes from the work
  // batch, as with a null bound model) keys the planner's and the allocator's caches on that snapshot, so that the
  // owner session's first request hits them (equal content under a new pointer interns to the same key; OFF and short
  // sessions key apart by content).
  interfaces::BoundModelTree primary;
  const interfaces::BoundModelTree* binding() const { return primary.session.kv_geometry ? &primary : nullptr; }
};

// What the loaded model leaves its sessions.
struct Engine::LoadRoom {
  flyx_memory_info live{};  // total 0: the backend reports no device memory
  exec::SessionCounts counts;
  exec::CommittedSessionBills bills;
  exec::CommittedRoom committed;
};

bool Engine::load_unified(const std::string& clean_backend_opts, int vdev_abi, int vquant_abi, int dw_abi,
                          const plan::PromptPrecision& prompt, bool ahead_started, plan::SetupSearch* setups,
                          std::string* err) {
  const auto& tiers = kv_config_;
  const double t_load0 = os::now_ms();
  load_reads_ = LoadReads::Record{};

  auto fail_load = [&](const std::string& r) {
    close_model();
    return *err = r, false;
  };

  if (generations() != 0)
    return fail_load(fit_refusal_reason("unknown_room", "unified load requires no active generations"));

  if (const auto why = unsupported_load_option(opt_); !why.empty()) return fail_load(why);
  // Only device slots need a bound VA geometry. Host caches have exactly max_ctx entries and
  // no device round headroom. The reference backend validates the same manifests with static sizes.
  if (unified_manifest_load_ && (!flyx_backend_has_resource_plan(api_) || !api_->seq_kv_geometry))
    return fail_load("unified CUDA loading requires resource plan entry points and seq_kv_geometry. Use a matching CUDA backend.");

  const int target_ctx = asked_ctx();
  opt_.ctx_max = opt_.ctx_max || (!opt_.ctx_given && opt_.max_ctx == 0);
  if (target_ctx <= 0 || target_ctx > interfaces::kMaxContext)
    return fail_load("invalid context length " + std::to_string(target_ctx));
  opt_.max_ctx = target_ctx;

  const auto* ple = interfaces::ple_table(file_);
  const uint64_t ple_host_room =
      plan::ple_host_room(os::host_memory(), opt_.host_reserved, opt_.ram_reserve, host_keep_.profile());
  // Auto keeps a table with no file to read whole on the host, and one it can read where auto_file_table_placement
  // says (DISK reads rows through a row cache of ple_hot_bytes, none at 0).
  int ple_placement = opt_.ple_placement;
  if (ple && ple_placement == FLYX_PLE_AUTO && !ple->read_at) {
    ple_placement = FLYX_PLE_HOST;
  } else if (ple && ple_placement == FLYX_PLE_AUTO) {
    plan::FitRoom room;
    room.host = ple_host_room;
    room.ple_hot_bytes = opt_.ple_hot_bytes;
    // What the load may pin: --backend-opt pinned_host_mb where given, never more than the backend says the process
    // may still pin, and none where it cannot tell and nothing is given.
    uint64_t pinned_usage = 0, pinned_cap = 0;
    const bool pinned_known = host_pinned(&pinned_usage, &pinned_cap);
    if (placement_.pinned_host_mb >= 0)
      room.pinned = std::min<uint64_t>(uint64_t(placement_.pinned_host_mb), UINT64_MAX >> 20) << 20;
    else if (!pinned_known)
      room.pinned = 0;
    if (pinned_known && pinned_cap)
      room.pinned = std::min(room.pinned, pinned_cap - std::min(pinned_cap, pinned_usage));
    // The host memory the K/V may take after the open, as the options plan it: --kv-ram's bytes, which bound the host
    // K/V of every session; else what the load leaves, where positions past --kv-gpu go to host memory (--kv-ram auto)
    // or a context read through its low-bit copy keeps its exact K/V there (--kv-method strata, or auto's switch set
    // inside the context); else, unless --kv-ram 0 keeps every position on the GPU, the K/V of the QSA layers the
    // backend may host, for every session the load holds at the whole context.  Not counted: the K/V a layout puts in
    // host memory where a context's K/V outgrows the GPU on its own, which only the open sizes.
    const bool kv_tier_on_host = tiers.gpu >= 0 && tiers.gpu < target_ctx && tiers.ram < 0;
    const bool kv_copy_read = tiers.force_indexed(target_ctx).value_or(false);
    uint64_t host_kv = 0;
    if (tiers.ram > 0)
      host_kv = uint64_t(tiers.ram);
    else if (kv_tier_on_host || kv_copy_read)
      host_kv = UINT64_MAX;
    else if (tiers.ram != 0)
      host_kv = qsa_host_kv_bytes(*api_, model_->desc(), clean_backend_opts.c_str(), int32_t(opt_.kv_format()),
                                  target_ctx, sessions_.limit() > 0 ? sessions_.limit() : kDefaultSessions);
    ple_placement = auto_file_table_placement(model_->desc(), ple->nbytes, device_, room, host_kv);
  }
  // The selected model, including its drafters, is fixed before backend open.
  std::string open_text = clean_backend_opts;
  if (unified_manifest_load_) {
    // Leave omitted expert options unset. The planner can use measured CPU work on cache misses,
    // while an explicit mapped path must keep them on the GPU.
    // Honor an explicit --prefill-chunk (including 256) by keeping the lowered prefill width on hosted QSA sessions.
    if (opt_.prefill_chunk > 0 && interfaces::backend_opt_get(open_text, "qsa_rows_cap").empty())
      open_text += ",qsa_rows_cap=0";
    // A table auto keeps in host memory but the backend finds no page-locked room for at bind is read from its file, as
    // auto places one past the page-locked room, rather than copied whole into pageable memory (--ple host's copy).
    if (ple && ple->read_at && opt_.ple_placement == FLYX_PLE_AUTO && ple_placement == FLYX_PLE_HOST &&
        interfaces::backend_opt_get(open_text, "ple_unpinned").empty())
      open_text += ",ple_unpinned=file";
  }
  flyx_open_options open_oo{};
  open_oo.options = open_text.c_str();
  open_oo.max_ctx = target_ctx;
  open_oo.verbose = opt_.verbose;
  open_oo.ple_placement = ple_placement;
  open_oo.ple_hot_bytes = opt_.ple_hot_bytes;
  open_oo.ple_host_room = ple_host_room;
  open_oo.lock_auto_from = tiers.method == FLYX_KV_AUTO;
  open_oo.auto_from = tiers.open_auto_from();
  open_oo.kv_format = int32_t(opt_.kv_format());
  open_oo.vision_device = vdev_abi;
  open_oo.vision_quant = vquant_abi;
  open_oo.draft_weights = dw_abi;
  open_oo.prompt_attention = prompt.e4m3 ? FLYX_PROMPT_ATTENTION_E4M3 : FLYX_PROMPT_ATTENTION_OWN;
  open_oo.prompt_experts = prompt.mxfp8 ? FLYX_PROMPT_EXPERTS_MXFP8 : FLYX_PROMPT_EXPERTS_OWN;
  // The backend's CPU pools follow the process's core ledger (its quota and the leases beside them); the ledger is
  // process-lived, so its cap word and brand outlive the model.
  const resources::CoreLedger& cores = resources::CoreLedger::process();
  open_oo.cpu_cap = cores.cap();
  open_oo.cpu_brand = cores.brand().c_str();
  open_oo.cpu_quota_milli = cores.quota_milli();
  const double t_skel0 = os::now_ms();
  if (unified_manifest_load_ && !model_->model_tree()) {
    const std::string why = model_->model_tree_refusal();
    return fail_load("unified CUDA loading requires a ModelTree for " + file_.arch() +
                     (why.empty() ? std::string() : " (" + why + ")") +
                     ". Use --backend cpu_ref for reference execution.");
  }
  open_oo.round_rows =
      plan::expected_round_rows(*model_, opt_.speculative, opt_.width, opt_.adaptive, opt_.draft_trees);
  if (const int opened = api_->open(&model_->desc(), &open_oo, &bm_); opened != 0) {
    const std::string why = backend_message("unified backend open failed");
    // A plain refusal (-1: not device or host memory, nor a failed device) is taken as the K/V format's: another
    // format's open differs in that alone.
    if (opened == -1) setups->refuse(plan::SetupSearch::Refusal::kFormat, why);
    return fail_load(why);
  }
  if (!bm_) return fail_load("unified backend open returned no model");
  const double t_skel_ms = os::now_ms() - t_skel0;
  if (flyx_backend_abilities ab{}; flyx_backend_query_abilities(api_, bm_, &ab) == 0) {
    context_read_rows_ = ab.context_read_rows;
    // The manifests the planner keeps from before the open price a pick as a read of the whole head.
    if (ab.draft_pick_rows != draft_pick_rows_) unified_planner_.clear_cache();
    draft_pick_rows_ = ab.draft_pick_rows;
  }

  if (model_->drafters() > 0 && api_->draft_weights) {
    if (const char* dw = api_->draft_weights(bm_); dw && *dw) active_draft_weights_ = dw;
  }

  // Validate prefill width and alignment against the open handle.
  const int actual_align = std::max(1, int(api_->prefill_align(bm_)));
  if (opt_.prefill_chunk > 0) {
    std::string width_why;
    if (plan::user_prefill_width_refused(api_, bm_, opt_.prefill_chunk, &width_why)) {
      return fail_load(width_why);
    }
    prefill_chunk_ = std::max(actual_align, opt_.prefill_chunk / actual_align * actual_align);
  } else {
    const int backend_max = backend_max_prefill_rows();
    const int cap_rows = backend_max > 0 ? std::min(target_ctx, backend_max) : target_ctx;
    const int raw_base = std::min(256, std::max(1, cap_rows));
    prefill_chunk_ = raw_base >= actual_align ? (raw_base / actual_align * actual_align) : std::max(1, raw_base);
  }
  prefill_align_ = actual_align;
  unmerged_chunk_ = 0;

  // 2. Lower execution plans on the open handle.
  {
    std::string lower_err;
    if (!plan::build(api_, bm_, *model_, prefill_chunk_, opt_.width, opt_.lookup && opt_.speculative,
                     opt_.draft_trees, &plans_, &lower_err, opt_.adaptive)) {
      return fail_load(lower_err);
    }
  }
  for (const size_t i : opt_.cycle) {
    if (i < plans_.widths.size()) continue;
    std::string why = "--cycle " + std::to_string(i) + ": the rounds are";
    for (size_t k = 0; k < plans_.widths.size(); ++k)
      why += (k ? ", " : " ") + std::to_string(k) + " (" + round_name(k) + ")";
    return fail_load(why);
  }
  drafter_ = model_->drafter();
  if (drafter_ == "none") active_draft_weights_.clear();
  decode_shape_.round_width = compute_unified_decode_round_width();
  decode_shape_.lookup_width = 0;
  for (const int k : plans_.given_widths)
    if (k < FLYX_MAX_ROWS) decode_shape_.lookup_width = std::max(decode_shape_.lookup_width, k);
  decode_shape_.sequential_draft_steps = compute_sequential_draft_steps();
  decode_shape_.widest_round_rows = plans_.widest_round_rows();

  // 3. The session's layout at the upper bound; reserve VAs + probe exact packed object bytes (phase=3).  The room for
  // prompt passes on the bound decode layout: a width the options fix, no wider than an explicit prefill_chunk; a
  // priced one is kept once the decode layout is solved (enter_load_layout).
  bound_pass_rows_ = std::min(std::max(opt_.bound_pass_rows, 0), opt_.prefill_chunk > 0 ? prefill_chunk_ : INT_MAX);
  loaded_open_ = open_oo;
  loaded_open_.options = nullptr;
  loaded_open_text_ = open_text;
  std::string load_err;
  if (tiers.method != FLYX_KV_READ_ALL && tiers.gpu >= 0 && tiers.gpu < target_ctx && tiers.copy_gpu >= 0 &&
      api_->seq_size) {
    flyx_seq_layout probe_layout = context_layout(target_ctx);
    probe_layout.copy_host = INT32_MAX;
    flyx_seq_size probe_sz{};
    if (api_->seq_size(bm_, &probe_layout, &probe_sz) == 0 && probe_sz.copies > 0)
      kv_config_.copy_host = std::max(0, probe_sz.copies - tiers.copy_gpu);
  }
  if (!reserve_load_resource_vas(context_layout(target_ctx), &load_err)) return fail_load(load_err);

  // 4. The unpaged session and the skeleton's memory: the ledgers and budgets of the placement (phase=2).
  budget_ = plan::Budget{};
  if (!take_context(target_ctx, &load_err)) return fail_load(load_err);
  flyx_memory_info post_lower_mi{};
  bool have_post_lower_mi = false;
  if (api_->memory) {
    if (api_->memory(bm_, &post_lower_mi) != 0)
      return fail_load(backend_message("memory() failed after unified open"));
    have_post_lower_mi = true;
  }
  uint64_t final_device_reserve = 0;
  uint64_t final_total_room = 0;
  if (have_post_lower_mi && post_lower_mi.total > 0) {
    final_device_reserve = session_keep(post_lower_mi.total, opt_.vram_reserve, post_lower_mi.reserve_floor,
                                        device_.reserve_floor, post_lower_mi.granularity)
                               .session;
    final_total_room = post_lower_mi.total > final_device_reserve ? post_lower_mi.total - final_device_reserve : 0;
  }
  budget_.device_reserve = final_device_reserve;
  if (have_post_lower_mi && post_lower_mi.total > 0) {
    ledger_.set_budget(final_total_room);
    std::string lease_why;
    budget_.weights = ledger_.reserve("weights", "engine", post_lower_mi.weights, &lease_why);
    budget_.workspace = ledger_.reserve("workspace", "engine", post_lower_mi.workspace, &lease_why);
    budget_.sessions_room = ledger_.available();
  } else {
    ledger_.set_budget(0);
  }
  const auto host = plan::kv_host_budget(os::host_memory(), tiers.ram, opt_.host_reserved, opt_.ram_reserve,
                                         host_keep_.profile());
  host_ledger_.set_budget(host.total);
  host_pageable_budget_ = host.pageable;
  budget_.host_budget = host.total;
  prices_.clear();
  if (unified_manifest_load_) initialize_load_prices();

  wanted_ctx_ = target_ctx;
  load_quote_ = {};
  if (!split_load_kv(&load_err) || !settle_context("", &Engine::context_fits_before_weights, &load_err))
    return fail_load(load_err);
  if (kv_config_.split_open && opt_.max_ctx != target_ctx) {
    // A shorter context than asked: the split again beside it, and its quote.
    if (!split_load_kv(&load_err)) return fail_load(load_err);
    if (plan::ContextFit fit = context_fits_before_weights(); !fit.fits()) return fail_load(fit.why);
  }
  load_quote_.ctx = opt_.max_ctx;
  load_quote_.kv_on_gpu = kv_config_.split_open ? kv_config_.gpu : opt_.max_ctx;
  invalidate_session_bills();  // Publication prices the starting footprint of demand-paged caches.
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    load_pass_rows_ = prefill_chunk_;
    room_at_load_ = budget_.sessions_room;
  }

  // 5. Place all weights in one sequential disk sweep, directly into their final VRAM/pinned/pageable slabs (phase=2).
  // A host backend already has all its weights. Time its actual rounds without a device packing pass.
  if (!unified_manifest_load_) {
    setups->take(load_quote_);
    std::string why;
    if (!time_load_rounds(&why)) return fail_load(why);
  }
  std::unique_ptr<LoadReads> pack_reads;
  if (unified_manifest_load_) {
    const bool unbuffered = os::load_reads_unbuffered();
    uint64_t copied = 0;
    if (opt_.load_reads == 0 && unbuffered && !ahead_started) {
      const bool table_on_demand = ple && open_oo.ple_placement == FLYX_PLE_DISK;
      copied = open_file_bytes(model_->desc(), file_.mapped_files(), table_on_demand ? ple : nullptr);
    }
    const uint64_t host_est = copied > device_.mem_free ? copied - device_.mem_free : 0;
    if (unified_load_reads_offered(opt_.load_reads, unbuffered, ahead_started, /*cpu_cold=*/false,
                                   copied, host_est, 0, os::host_memory().available)) {
      pack_reads = std::make_unique<LoadReads>(
          file_.mapped_files(), opt_.load_reads > 0 ? LoadReads::Probe::none : LoadReads::Probe::timed);
    }
  }
  PlacedWeights placed;
  const bool ok = place_load_weights(pack_reads ? pack_reads->abi() : nullptr,
                                     unified_manifest_load_ ? setups : nullptr, &placed, &load_err);
  if (pack_reads) {
    load_reads_ = pack_reads->record();
    const LoadReads::Report& r = load_reads_.report;
    if (opt_.verbose && (r.reads || r.resident || r.failed))
      log::info("flyx: load reads (unified materialize): %s", pack_reads->what().c_str());
    pack_reads.reset();
  }
  if (!ok) return fail_load(load_err);
  // 6. The decode layout, the context and the sessions' room, settled on the memory the weights left.
  LoadRoom room;
  if (!settle_load(placed, &room, &load_err)) return fail_load(load_err);
  if (opt_.verbose && room.live.total > 0) {
    const auto mib = [](uint64_t bytes) { return double(bytes) / double(1ull << 20); };
    log::info("flyx: unified load done in %.2fs (skeleton %.0f ms; GPU room %.1f MiB, need %.1f MiB, "
              "free %.1f MiB, paged %.1f MiB)",
              (os::now_ms() - t_load0) / 1000.0, t_skel_ms, mib(room.committed.room.room), mib(room.committed.need),
              mib(room.live.free), mib(room.live.paged_device));
  }
  return true;
}

bool Engine::refresh_load_kv_geometry(const flyx_seq_layout& layout, std::string* err) {
  if (!unified_manifest_load_) {
    load_kv_geometry_.clear();  // another route's manifests keep the static sizing
    return true;
  }
  // Query the common paged layout independent of the active session, asked whether or not a resource plan made its
  // slots yet, so the answer never depends on which pages exist now.
  flyx_seq_layout owner = layout;
  owner.paged_kv = FLYX_PAGED_KV_SESSION;
  std::string why;
  if (owner.max_ctx <= 0) {
    why = "no session layout to ask the K/V geometry of (max_ctx " + std::to_string(owner.max_ctx) + ")";
  } else {
    bool asked = false;
    if (load_kv_geometry_.refresh(api_, bm_, owner, &why, &asked)) {
      if (asked && opt_.verbose) {
        const auto g = load_kv_geometry_.get();
        log::info("flyx: session K/V geometry (owner of the paged slots) at %d tokens: kv_cap %lld, rows_cap %d, "
                  "wide_rows %d, %zu caches",
                  owner.max_ctx, (long long)g->kv_cap, g->rows_cap, g->wide_rows, g->cache_home.size());
      }
      return true;
    }
  }
  if (err) *err = "session K/V geometry: " + why;
  return false;
}

bool Engine::read_hand_plan(std::string* err) {
  if (opt_.resource_plan_file.empty()) return true;
  plan::HandPlan hand_plan;
  if (!plan::load_hand_plan_file(opt_.resource_plan_file, &hand_plan, err)) return false;
  hand_plan_ = std::move(hand_plan);
  return true;
}

// What the backend reports while it reserves or places a layout: its VMM costs, active classes and packed sizes.
struct Engine::LayoutReport {
  flyx_res_vmm_cost vmm{};
  uint32_t active_classes = ~0u;
  std::vector<uint64_t> object_bytes;
  std::vector<uint64_t> cpu_mlp_bytes, lead_bytes;  // place_weights alone fills them

  LayoutReport(size_t objects, flyx_res_layout* layout)
      : object_bytes(objects, 0), cpu_mlp_bytes(objects, 0), lead_bytes(objects, 0) {
    layout->out_vmm_cost = &vmm;
    layout->out_active_classes_mask = &active_classes;
    layout->out_object_bytes = objects ? object_bytes.data() : nullptr;
    layout->out_object_cpu_mlp_bytes = objects ? cpu_mlp_bytes.data() : nullptr;
    layout->out_object_lead_bytes = objects ? lead_bytes.data() : nullptr;
  }
  LayoutReport(const LayoutReport&) = delete;
};

void Engine::take_layout_report(const plan::FlatResourcePlan& flat, const LayoutReport& report, int phase) {
  record_backend_object_bytes(flat, report.object_bytes);
  if (phase == 2) {
    // The packing's own split of each layer's dense object, which rebuild_dense_cpu_fits takes for its MLP's bytes and
    // build_adjusted_manifest for the parts the decode dense ring copies.
    packed_cpu_mlp_bytes_.clear();
    packed_lead_bytes_.clear();
    for (size_t i = 0; i < flat.objects.size(); ++i) {
      const flyx_res_object& fo = flat.objects[i];
      if (fo.kind != FLYX_RES_OBJ_DENSE_WEIGHTS || fo.owner_kind != FLYX_RES_OWNER_LAYER) continue;
      packed_cpu_mlp_bytes_[fo.owner_index] = report.cpu_mlp_bytes[i];
      packed_lead_bytes_[fo.owner_index] = report.lead_bytes[i];
    }
  }
  resource_active_classes_mask_ = report.active_classes;
  active_resource_phase_ = phase;
  plan::VmmCostModel vmm;
  vmm.granule_bytes = report.vmm.granule_bytes;
  vmm.map_ms_per_granule = report.vmm.map_ms_per_granule;
  vmm.unmap_ms_per_granule = report.vmm.unmap_ms_per_granule;
  vmm.access_ms_per_granule = report.vmm.access_ms_per_granule;
  if (vmm.valid()) resource_vmm_cost_ = vmm;
}

// Reservation and publication need the same shapes, each sized from the layout current at that phase.
bool Engine::build_load_resources(const flyx_seq_layout& layout, const char* phase, LoadResources& out,
                                  std::string* err) {
  auto refuse = [&](const std::string& why) {
    log::warn("flyx: %s refused: %s", phase, why.c_str());
    return *err = std::string(phase) + ": " + why, false;
  };
  if (std::string why; !refresh_load_kv_geometry(layout, &why)) return refuse(why);
  const int context = opt_.max_ctx;

  auto& req = out.primary;
  req.kv_geometry = load_kv_geometry_.get();
  const auto* geometry = req.kv_geometry.get();
  const int capacity_rows = load_capacity_round_rows(geometry);
  // A hosted QSA ring bounds a single pass, never the context.
  const int width = prefill_pass_rows_cap(std::min(std::max(context, 1), backend_max_prefill_rows()), geometry);
  req.rows = req.pass_rows = width;
  req.context = std::max(context, width);
  req.speculation = has_drafter();
  req.kv_format = opt_.kv_format();
  req.kv_draft = uses_kv_indexer();
  req.expert_group = default_expert_group_size();

  auto& shapes = out.shapes;
  shapes = exec::build_load_manifests(
      req, /*tree_route=*/unified_manifest_load_ && model_->model_tree() != nullptr,
      exec::load_lbl_sub_rows(width, req.context), capacity_rows,
      [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); });
  if (!shapes.error.empty()) return refuse(shapes.error);
  if (!shapes.stated) return true;
  if (opt_.verbose && !shapes.lbl_refusal.empty())
    log::info("flyx: %s without the layer-by-layer prefill: %s", phase, shapes.lbl_refusal.c_str());
  if (opt_.verbose && !shapes.capacity_refusal.empty())
    log::info("flyx: %s takes the 1-row decode round (%d rows refused: %s)", phase, capacity_rows,
              shapes.capacity_refusal.c_str());
  out.absorb(shapes.prefill);
  out.absorb(shapes.lbl);
  out.absorb(shapes.decode);
  return true;
}

bool Engine::reserve_load_resource_vas(const flyx_seq_layout& layout, std::string* err) {
  if (!read_hand_plan(err)) return false;
  if (!flyx_backend_has_resource_plan(api_)) return true;

  LoadResources resources;
  if (!build_load_resources(layout, "load VA reservation", resources, err)) return false;
  if (!resources.shapes.stated) return true;
  const auto& manifest = resources.shapes.prefill;

  plan::WalkOptions wopt;
  wopt.vmm = resource_vmm_cost_;
  const plan::WalkPlan floor_wp = plan::floor_plan(manifest);
  const plan::WalkResult wr = plan::walk(manifest, floor_wp, wopt);
  if (!wr.valid) {
    *err = std::string("load VA reservation walk failed: ") + (wr.error ? wr.error : "invalid resource walk");
    log::warn("flyx: %s", err->c_str());
    return false;
  }

  plan::FlatResourcePlan flat = plan::flatten_resource_plan(
      manifest, wr, resources.primary, resources.max_ws_bytes, &resources.max_obj_bytes, &floor_wp);
  flyx_res_layout res_layout = flat.make_layout();
  LayoutReport report(flat.objects.size(), &res_layout);
  plan_allocator_.invalidate();  // an external publish: whatever the allocator bound no longer holds
  if (api_->reserve_resources(bm_, &res_layout) != 0) {
    *err = "reserve_resources: " + backend_message("reserve_resources failed");
    log::warn("flyx: %s", err->c_str());
    return false;
  }
  take_layout_report(flat, report, /*phase=*/3);
  return true;
}

namespace {

// One manual pass's walk plan, exactly as PlanAllocator::prepare binds a manual-origin plan: the file's rules
// replayed on this pass's own manifest (an explicit manual source, never inferred), then completed with the
// session's host-tier facts by stable key (pinned for another phase's in-place reads, tiers fixed at load
// restored, a resident another phase moves off the device keeps its host copy unless it is single_copy).
// Load-time validation and every manual prefill publish share this judgement; what differs is only the facts
// known at each point (load runs before the fixed tiers are seeded, a publish after they are).
bool project_hand_plan_walk(const plan::HandPlan& hand, const interfaces::ResourceManifest& target,
                            bool target_kv_indexed, const plan::HostTierFacts& facts, plan::WalkPlan* out,
                            std::string* err) {
  plan::WalkPlan rules;
  if (!plan::build_hand_plan_walk(hand, target, &rules, err)) return false;
  plan::WalkSource src;
  src.phase = 0;
  src.walk_plan = &rules;
  src.manifest = &target;
  src.shape = hand.shape;
  src.kv_indexed = target_kv_indexed;
  src.hand_plan = &hand;  // the explicit manual origin: facts complete its residents' moves_off by key
  const plan::PassProjection proj = plan::project_pass_walk_plan(src, target, target_kv_indexed, facts);
  if (!proj.ok) {
    if (err) *err = proj.error;
    return false;
  }
  *out = proj.wp;
  return true;
}

}  // namespace

exec::CommittedRoom Engine::committed_room_at(const flyx_memory_info& live,
                                              const exec::CommittedSessionBills& bills,
                                              const exec::SessionCounts& counts) const {
  plan::SessionRoomInputs base;
  base.total = live.total;
  // Less the unspent room the decode pool may still grow into past `live.paged_device` (bytes already held past
  // `decode_budget` have already reduced `live.free`): an expert swap's, not a session's.
  // The bound decode layout's pool may also hold the sessions' graph room its weights took (its rounds capture no graphs
  // of it).  As far as the pool holds it past the steady budget now and the sessions leased now hold that room, their
  // leases count it and free has it less: it is added back once.
  const uint64_t lent = bound_lent_graph_bytes_.load();
  const uint64_t steady = steady_decode_budgets_ ? steady_decode_budgets_->device_bytes : 0;
  const uint64_t pool_past_steady = steady && live.paged_device > steady ? live.paged_device - steady : 0;
  const uint64_t leased_lent =
      std::min({lent, pool_past_steady,
                graph_room_state(ledger_.reservations("session")).lent(bound_round_graphs_.load())});
  const uint64_t decode_budget = steady ? steady + lent : 0;
  const uint64_t rem_frag =
      plan::remaining_decode_pool_fragment_room(decode_pool_fragment_room(), live.paged_device, decode_budget);
  base.free = live.free - std::min(live.free, rem_frag) + leased_lent;
  base.reserve =
      session_keep(live.total, opt_.vram_reserve, live.reserve_floor, device_.reserve_floor, live.granularity).session;
  base.leased = ledger_.used();
  return exec::committed_session_room(base, bills, counts);
}

// The heat the load's placement and its decode layout are solved with: the model's prior, then this machine's profile.
void Engine::seed_expert_heat(const interfaces::ResourceManifest& manifest) {
  expert_heat_.clear();
  prompt_touch_.clear();
  phys_to_first_visit_.clear();
  phys_expert_count_.clear();
  last_router_hits_by_phys_.clear();
  if (const auto* tree = model_->model_tree()) {
    expert_heat_.seed_from_model_tree(*tree);
  }
  if (!expert_heat_.has_any_signal()) {
    expert_heat_.seed_from_manifest(manifest);
  }
  int target_visits = 0;
  for (const auto& st : manifest.steps) {
    if (st.kind == interfaces::StepKind::layer && st.physical_layer >= 0 && st.visit >= 0) {
      phys_to_first_visit_.try_emplace(st.physical_layer, st.visit);
      target_visits = std::max(target_visits, st.visit + 1);
    }
  }
  for (const auto& o : manifest.objects) {
    if (o.kind == interfaces::ObjectKind::expert_group && o.owner.kind == interfaces::OwnerKind::layer &&
        o.owner.index >= 0 && o.expert_count > 0) {
      int& cnt = phys_expert_count_[o.owner.index];
      cnt = std::max(cnt, int(o.expert_first + o.expert_count));
    }
  }
  // A drafter's routed layer (an MTP's experts, which no layer step reads) answers router_hits and expert_prior_scores
  // at the count of target visits, past the target's layers.
  for (const auto& [phys, count] : phys_expert_count_) {
    if (count > 0 && phys_to_first_visit_.try_emplace(phys, target_visits).second) break;
  }
  // This machine's decode expert profile (expert_prior_scores, ABI 113): where the backend holds routes its earlier
  // user requests decoded through a layer, their blend with the model's prior (the backend's own, mixed there once)
  // replaces the layer's seeded prior before any decode layout is solved below; every other layer keeps the seed above.
  if (flyx_backend_has_expert_prior_scores(api_)) {
    int applied = 0;
    for (const auto& [phys, visit] : phys_to_first_visit_) {
      const auto eit = phys_expert_count_.find(phys);
      if (eit == phys_expert_count_.end() || eit->second <= 0) continue;
      std::vector<double> scores(size_t(eit->second), 0.0);
      if (api_->expert_prior_scores(bm_, visit, scores.data(), eit->second) != 0) continue;
      double sum = 0.0;
      bool valid = true;
      for (const double p : scores) {
        valid = valid && std::isfinite(p) && p >= 0.0;
        sum += p;
      }
      if (!valid || !(sum > 0.0)) continue;
      expert_heat_.set_layer_prior(phys, scores, /*empirical_decode=*/true);
      ++applied;
    }
    if (opt_.verbose)
      log::info("flyx: expert heat seeded from this machine's decode expert profile in %d of %zu layers", applied,
                phys_expert_count_.size());
  }
}

// What a hand-written plan fixes of the load: where its weights go, and the room its own pass takes.
struct Engine::HandLoad {
  plan::LoadReservation reservation;
  std::optional<plan::HandLoadPlacement> placement;
};

static constexpr const char* kNoManifestForHandPlan =
    "hand plan file specified, but this model does not expose a resource manifest";

// Validate a hand-written plan file at load: walk its own shape's manifest (detail on, for the refusal's
// by-kind breakdown) and refuse it if the peak live bytes, pinned union, or private pageable RAM exceed the
// budgets the engine already knows.
bool Engine::check_hand_plan(LoadResources* resources, HandLoad* out, std::string* err) const {
  const interfaces::ResourceManifest check_m =
      build_adjusted_manifest(plan::hand_plan_request(*hand_plan_, resources->primary));
  resources->absorb(check_m);
  if (!exec::manifest_stated(check_m)) {
    return *err = check_m.refusal.empty() ? kNoManifestForHandPlan
                                          : "hand plan shape refused by the model: " + check_m.refusal,
           false;
  }
  plan::WalkPlan wp;
  {
    // The same projection a manual publish binds (project_hand_plan_walk), with the facts known at load: the
    // decode-default pinned/off-GPU sets above. The fixed host tiers are seeded only by the load walk below,
    // so the allocator reports none here; the publish after seeding re-projects with them.
    plan::HostTierFacts facts;
    facts.session_pinned_keys = &session_pinned_keys_;
    facts.other_phase_off_gpu_keys = &decode_off_gpu_keys_;
    facts.fixed = plan_allocator_.host_tiers_fixed();
    facts.fixed_pageable_keys = &plan_allocator_.host_pageable_keys();
    if (!project_hand_plan_walk(*hand_plan_, check_m, /*target_kv_indexed=*/false, facts, &wp, err)) return false;
  }
  out->placement = plan::hand_load_placement(check_m, wp, decode_layout_published_, decode_off_gpu_keys_);
  plan::PrefillBudgets hand_budgets;
  if (!prefill_budgets(hand_plan_->shape, &hand_budgets, err)) return false;
  plan::WalkOptions detail;
  detail.detail = true;
  detail.vmm = resource_vmm_cost_;
  if (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0) {
    detail.held_granule_bytes = resource_vmm_cost_->granule_bytes;
  }
  detail.stream_arena_kind_mask = resource_active_classes_mask_;
  detail.include_workspace_in_arena = true;
  detail.include_lent_in_arena = true;
  detail.pack_resident_weights_in_pool = true;
  detail.carried_prefill_bytes = hand_budgets.carried_prefill_bytes;
  const plan::WalkResult check_wr = plan::walk(check_m, wp, detail);
  if (!check_wr.valid)
    return *err = std::string("hand plan walk failed: ") + (check_wr.error ? check_wr.error : "invalid manifest"), false;
  if (!plan::check_hand_plan_fit(check_wr, check_m, hand_budgets, err)) return false;
  out->reservation = {check_wr.host_peak_bytes, check_wr.stream_arena_bytes, check_wr.held_peak_bytes};
  if (opt_.verbose) {
    log::info(
        "flyx: hand plan '%s' validated: held peak %.1f MiB (step %d, arena %.1f MiB, waste %.1f MiB), "
        "logical peak %.1f MiB (step %d), pinned peak %.1f MiB (step %d, stage_ring %.1f MiB), "
        "private pageable %.1f MiB, other-phase host %.1f MiB, pull_ahead=%d, stage_ahead=%d "
        "[budgets: dev %.1f MiB, pin %.1f MiB, ram %.1f MiB]",
        opt_.resource_plan_file.c_str(), double(check_wr.held_peak_bytes) / double(1ull << 20),
        check_wr.held_peak_step, double(check_wr.stream_arena_bytes) / double(1ull << 20),
        double(check_wr.arena_packing_waste_bytes) / double(1ull << 20),
        double(check_wr.peak_bytes) / double(1ull << 20), check_wr.peak_step,
        double(check_wr.host_peak_bytes) / double(1ull << 20), check_wr.host_peak_step,
        double(check_wr.stage_ring_bytes) / double(1ull << 20),
        double(check_wr.private_pageable_bytes) / double(1ull << 20),
        double(check_wr.other_phase_host_bytes) / double(1ull << 20), wp.pull_ahead, wp.stage_ahead,
        double(hand_budgets.device_bytes) / double(1ull << 20),
        double(hand_budgets.pinned_bytes) / double(1ull << 20),
        double(hand_budgets.ram_bytes) / double(1ull << 20));
  }
  return true;
}

exec::AllocateRequest Engine::load_allocate_request(const plan::UnifiedPlan& plan, const plan::WorkBatch& work,
                                                    const interfaces::BoundModelTree* binding) const {
  exec::AllocateRequest request;
  request.api = api_;
  request.bmodel = bm_;
  request.bound_model = binding;
  request.plan = &plan;
  request.work = work;
  request.include_lent_in_arena = plan.phase == 0;
  request.dense_cpu_fits = &dense_cpu_fits_;
  if (steady_decode_budgets_) request.device_budget_ceiling_bytes = steady_decode_budgets_->device_bytes;
  if (plan.phase == 1 && steady_decode_budgets_) request.decode_budgets = *steady_decode_budgets_;
  request.active_classes_mask = resource_active_classes_mask_;
  request.vmm_cost = resource_vmm_cost_;
  if (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0)
    request.held_granule_bytes = resource_vmm_cost_->granule_bytes;
  request.build_manifest = [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); };
  return request;
}

// With a hand plan the first request runs its prefill pass, so the load ends in that plan rather than in decode.
bool Engine::enter_hand_prefill(const plan::UnifiedPlan& decode, const interfaces::BoundModelTree* binding,
                                std::string* err) {
  const auto refuse = [&](const std::string& why) {
    return *err = "initial hand prefill resource plan failed: " + why, false;
  };
  if (!unified_loop_available() || !decode.ok)
    return refuse(decode.error.empty() ? "no unified decode layout to return to" : decode.error);
  decode_layout_published_ = !decode.layers.empty();
  plan_allocator_.seed_last_decode_keys(decode.resident_keys);
  const plan::WorkBatch work = make_unified_work_batch(hand_plan_->shape.rows, /*pos_begin=*/0, /*is_decode_round=*/false);
  const exec::LoopContext loop = make_unified_loop_context();
  plan::PlanRequest request = exec::make_plan_request(loop, binding, work);
  request.state = exec::snapshot_runtime_state(loop, work);
  const plan::UnifiedPlan prefill = unified_planner_.plan(request);
  if (!prefill.ok || prefill.phase != 0)
    return refuse(prefill.error.empty() ? "hand plan solve failed" : prefill.error);
  exec::AllocateRequest allocate = load_allocate_request(prefill, work, binding);
  // Only a prefill bind carries the live-budget query: prepare() checks its actual pass shape before touching the
  // backend. A steady decode round was solved against the steady budgets and its fast path makes no query.
  allocate.budget_for_shape = loop.budget_for_shape;
  const exec::PreparedExecution bound = plan_allocator_.prepare(allocate);
  if (!bound.ok) return refuse(bound.error);
  active_resource_phase_ = 0;
  return true;
}

void Engine::log_load_decode_layout(const plan::UnifiedPlan& decode, const plan::WorkBatch& work) const {
  if (!hardware_speeds_.cold_layer_caps.empty()) {
    int eligible = 0, exact = 0, whole = 0, dense_exec = 0, dense_exact = 0;
    for (int layer = 0; layer < int(hardware_speeds_.cold_layer_caps.size()); ++layer) {
      const auto caps = hardware_speeds_.cold_layer_caps[size_t(layer)];
      exact += (caps & FLYX_COLD_CAP_CPU_EXACT) != 0;
      whole += (caps & FLYX_COLD_CAP_CPU_WHOLE) != 0;
      eligible += hardware_speeds_.cold_cpu_auto_eligible(layer);
      dense_exec += (caps & FLYX_COLD_CAP_DENSE_MLP_CPU) != 0;
      dense_exact += (caps & FLYX_COLD_CAP_DENSE_MLP_EXACT) != 0;
    }
    log::info("flyx: cold CPU policy: allowed=%d forced=%d experts(exact=%d whole=%d auto_eligible=%d) "
              "dense_mlp(exec=%d exact=%d fits=%zu), %zu CPU candidate objects",
              int(work.allow_host_compute), int(work.force_host_compute), exact, whole, eligible,
              dense_exec, dense_exact, dense_cpu_fits_.size(), decode.host_compute_keys.size());
    int pass_copies = 0;
    for (const uint32_t caps : hardware_speeds_.cold_layer_caps)
      pass_copies += (caps & FLYX_COLD_CAP_PASS_GATHER) != 0;
    // (tests/e2e/pass_gather_test.cpp reads this line)
    log::info("flyx: prompt passes copy the cold experts of %d layers; the others' read in place at %.1f GB/s "
              "(0: unmeasured, priced as copies)",
              pass_copies, hardware_speeds_.pass_host_read_bytes_per_ms / 1e6);
  }
  if (decode.ok) {
    int min_exp = INT32_MAX, max_exp = 0, dense_gpu = 0, n_layers = 0, cpu_cold_layers = 0;
    for (size_t li = 1; li + 1 < decode.layers.size(); ++li) {
      ++n_layers;
      if (decode.layers[li].dense_on_device) ++dense_gpu;
      if (decode.layers[li].cold_on_cpu) ++cpu_cold_layers;
      min_exp = std::min(min_exp, decode.layers[li].resident_experts);
      max_exp = std::max(max_exp, decode.layers[li].resident_experts);
    }
    if (min_exp == INT32_MAX) min_exp = 0;
    const uint64_t solve_budget = steady_decode_budgets_ ? steady_decode_budgets_->device_bytes : 0;
    const auto& lays = decode.layers;
    log::info("flyx: unified decode layout solved from walk (kv=%s, cold=%s): %d/%d dense on GPU, embed %s, head %s, "
              "experts/layer %d..%d, held peak %.1f MiB, budget %.1f MiB (slack %.1f MiB, sessions' graph room %.1f MiB "
              "past it)",
              decode.kv_indexed ? "strata" : "exact", cpu_cold_layers > 0 ? "cpu" : "gpu_host_read",
              dense_gpu, n_layers, lays.size() > 1 && lays.front().dense_on_device ? "GPU" : "host",
              lays.size() > 1 && lays.back().dense_on_device ? "GPU" : "host", min_exp, max_exp,
              double(decode.held_peak_bytes) / double(1ull << 20),
              double(solve_budget) / double(1ull << 20),
              double(solve_budget > decode.held_peak_bytes ? solve_budget - decode.held_peak_bytes : 0) /
                  double(1ull << 20),
              double(decode.lent_graph_bytes) / double(1ull << 20));
  }
}

// The steady decode layout at the start of a context, on the memory as it is: before the weights are read
// (`weights_on_disk`) it decides where they go; after, `load.placement` says what is resident.  A newly loaded engine
// starts at one token of active K/V: sizing the initial residency for max_ctx / 4 strands GiB of empty K/V space under
// --ctx max and forces multi-GiB expert relocation on the first short prompt.
plan::UnifiedPlan Engine::solve_load_decode(const PlacedWeights& load, bool weights_on_disk, plan::WorkBatch* work) {
  forget_decode_budgets();
  *work = make_unified_work_batch(/*rows=*/1, /*pos_begin=*/0, /*is_decode_round=*/true);
  const exec::LoopContext loop = make_unified_loop_context();
  plan::PlanRequest request = exec::make_plan_request(loop, load.binding(), *work);
  request.state = exec::snapshot_runtime_state(loop, *work);
  request.state.weights_on_disk = weights_on_disk;
  const double solve_at = os::now_ms();
  plan::UnifiedPlan decode = unified_planner_.solve_decode_layout(request, /*post_ctx=*/1);
  layout_solve_ms_ = os::now_ms() - solve_at;
  // The drafters' layouts are weighed where the load decides where the weights go and again once they lie there: the
  // backend says which dense layers the CPU runs only of weights it holds (rebuild_dense_cpu_fits), and a layout
  // leaving such layers off the device rounds cheaper with them on the CPU than read over the link.
  plan::UnifiedPlan other = choose_draft_layouts(request, /*post_ctx=*/1, &decode, /*cache_layers=*/nullptr);
  work->draft_share = draft_share_.load();
  work->round_width = layout_round_width(work->draft_share);
  if (decode.ok || !weights_on_disk) {
    steady_decode_budgets_ = request.state.budgets;
    follow_at_ms_.store(0.0, std::memory_order_relaxed);
  }
  bump_decode_state_epoch();
  if (decode.ok) {
    if (!decode.layers.empty()) decode_layout_published_ = true;
    decode.update_pinned_reads(session_pinned_keys_);
    decode_off_gpu_keys_.insert(decode.off_gpu_keys.begin(), decode.off_gpu_keys.end());
    // The other drafters' layout: every weight it leaves off the device keeps its host copy too, and stays pinned where
    // it reads it in place, so a move to it (weigh_draft_layout) finds it there.
    if (other.ok) {
      plan::KeySet pinned;
      other.update_pinned_reads(pinned);
      session_pinned_keys_.insert(pinned.begin(), pinned.end());
      decode_off_gpu_keys_.insert(other.off_gpu_keys.begin(), other.off_gpu_keys.end());
    }
  }
  return decode;
}

plan::UnifiedPlan Engine::choose_draft_layouts(const plan::PlanRequest& request, int64_t post_ctx,
                                               plan::UnifiedPlan* decode, const std::vector<int>* cache_layers) {
  draft_layouts_apart_ = false;
  draft_layouts_[0].plan = draft_layouts_[1].plan = {};
  draft_layouts_[0].times = draft_layouts_[1].times = {};  // solved anew: what replies took in the last ones tells none
  if (!decode->ok || !has_drafter()) return {};
  const int here = request.work.draft_share > 0.0 ? 1 : 0;
  plan::PlanRequest there = request;
  there.work.draft_share = double(1 - here);
  there.work.round_width = layout_round_width(there.work.draft_share);
  plan::UnifiedPlan other = unified_planner_.solve_decode_layout(there, post_ctx);
  if (!other.ok) return {};
  // Where the held one keeps on the device all the other keeps there, it serves every round as well or better: one.
  const plan::UnifiedPlan& held_plan = here ? *decode : other;
  const plan::UnifiedPlan& in_host_plan = here ? other : *decode;
  int best = 1;
  if (!plan::holds_all_of(held_plan, in_host_plan)) {
    draft_layouts_apart_ = true;
    DraftLayout& held = draft_layouts_[1];
    DraftLayout& in_host = draft_layouts_[0];
    // Before a layout is published, each on the layers its solve gave the expert cache.  Priced without them, a fresh
    // load's rounds read every cold expert they route to over the bus, a cost both layouts share that hides what the
    // drafter's place makes them differ by.
    price_draft_layout(held, held_plan, *held_plan.manifest, /*context=*/64,
                       cache_layers ? *cache_layers : held_plan.expert_cache_layers);
    price_draft_layout(in_host, in_host_plan, *in_host_plan.manifest, /*context=*/64,
                       cache_layers ? *cache_layers : in_host_plan.expert_cache_layers);
    held.move_ms = plan::layout_move_ms(held_plan, in_host_plan, hardware_speeds_, dense_cpu_fits_);
    in_host.move_ms = plan::layout_move_ms(in_host_plan, held_plan, hardware_speeds_, dense_cpu_fits_);
    const double held_rate = draft_layout_rate(held, {}), read_rate = draft_layout_rate(in_host, {});
    best = read_rate > held_rate ? 0 : 1;
    if (opt_.verbose)
      log::info("flyx: drafter weights held: %.1f tokens/s, in host memory: %.1f tokens/s (by the acceptance a "
                "session starts from), a move %.1f / %.1f ms: decoding with them %s",
                1000.0 * held_rate, 1000.0 * read_rate, held.move_ms, in_host.move_ms,
                best ? "held" : "in host memory");
  }
  if (best != here) {
    draft_share_ = double(best);
    std::swap(*decode, other);
  }
  if (!draft_layouts_apart_) return {};
  // Priced on its own solve's layers, it is priced again once a layout is published (seed_unified_round_costs).
  if (!cache_layers) draft_layouts_[1 - best].plan = other;
  return other;
}

bool Engine::place_load_weights(const flyx_file_reads* pack_reads, plan::SetupSearch* setups, PlacedWeights* out,
                                std::string* err) {
  session_pinned_keys_.clear();
  decode_off_gpu_keys_.clear();
  if (!flyx_backend_has_resource_plan(api_)) return true;

  LoadResources& resources = out->resources;
  if (!build_load_resources(budget_.layout, "load resource manifest", resources, err)) return false;
  const auto& shapes = resources.shapes;
  if (!shapes.stated) {
    if (hand_plan_) return *err = kNoManifestForHandPlan, false;
    return true;
  }
  out->stated = true;
  const auto& primary_req = resources.primary;
  out->primary.session.kv_geometry = primary_req.kv_geometry;
  const auto& manifest = shapes.prefill;

  seed_expert_heat(manifest);

  // Query default decode residency once before validating any hand plan:
  // 1. Any weight kept Keep::resident across both the prefill plan and default decode never leaves the GPU
  //    and needs NO host copy (solver branch); weights that decode moves off GPU (`decode_off_gpu_keys`)
  //    keep a host copy across prefill too (`moves_off_device_in_other_phase`).
  // 2. Any object decode accesses directly from the GPU (`Keep::host_read`) must stay pinned for the entire
  //    session (`session_pinned_keys_`) so prefill/decode transitions never re-tier.
  decode_layout_published_ = false;
  active_resource_phase_ = -1;
  // Whether the decode rounds may replace the experts a layout keeps on the device (RuntimeStateSnapshot::expert_cache):
  // a backend that runs the cache answers both of its callbacks.
  flyx_expert_cache_stats cache{};
  expert_cache_ = api_->expert_cache_stats && api_->expert_cache_layers &&
                  api_->expert_cache_stats(bm_, &cache) == 0 && cache.enabled;
  expert_cache_layers_.clear();  // (any layer whose experts qualify, until they are packed)
  plan::UnifiedPlan pre_decode_plan;
  if (unified_manifest_load_ && hardware_speeds_.valid()) {
    // Skeleton load: solve steady decode layout on live free VRAM before phase=2 so Stage 1 places all decode-resident
    // weights directly into their final monotonic shared-pool slots (dual-copy prefix [0..D_dual) + single-copy suffix).
    plan::WorkBatch work;
    pre_decode_plan = solve_load_decode(*out, /*weights_on_disk=*/true, &work);
    if (pre_decode_plan.ok && pre_decode_plan.manifest) {
      load_quote_.start_ms = pre_decode_plan.exec_ms;
      load_quote_.start_off_gpu = plan::bytes_off_gpu(pre_decode_plan);
      load_quote_.start_rate = quoted_rate(pre_decode_plan, /*context=*/64);
    }
  }
  // Nothing was read yet: a setup --auto passes over ends here, and Engine::load opens the next one.
  if (setups && !setups->take(load_quote_)) return *err = "another setup is tried", false;

  std::optional<HandLoad> hand;
  if (hand_plan_ && !check_hand_plan(&resources, &hand.emplace(), err)) return false;

  plan::LoadPlacementInput load{manifest, resources.max_obj_bytes, decode_off_gpu_keys_, session_pinned_keys_,
                                expert_heat_, phys_expert_count_};
  load.options.vmm = resource_vmm_cost_;
  load.full_device_kv = budget_.layout.device_positions >= budget_.layout.max_ctx;
  load.explicit_pinned_mb = placement_.pinned_host_mb;
  // shapes.lbl reserves VA up to full max_ctx; walking a full-context LBL manifest for load-time pinned headroom
  // would bill tens of GiB of row_result scratch and wipe out dual-copy / spill host weights. Size load-time LBL
  // headroom for a two-pass LBL width (2 * max_prefill, the smallest width where LBL avoids a second weight sweep
  // over pass_by_pass), clamped to max_ctx.
  interfaces::ResourceManifest lbl_headroom_manifest;
  if (!shapes.lbl.objects.empty() && !shapes.lbl.steps.empty()) {
    const int64_t hr_cap = std::min<int64_t>(std::max<int64_t>(primary_req.context, primary_req.rows),
                                             2 * int64_t(std::max(primary_req.rows, 1)));
    const int hr_rows = int(std::min<int64_t>(hr_cap, INT32_MAX));
    if (primary_req.context <= hr_rows) {
      load.lbl_manifest = &shapes.lbl;
    } else {
      interfaces::ManifestRequest hr_req = primary_req;
      hr_req.order = interfaces::ManifestOrder::layer_by_layer;
      hr_req.rows = hr_rows;
      hr_req.pass_rows = hr_rows;
      const int sub_cap = shapes.lbl_sub_rows > 0 ? shapes.lbl_sub_rows : std::max(primary_req.rows, 1);
      hr_req.sub_rows = std::min(sub_cap, hr_rows);
      lbl_headroom_manifest = build_adjusted_manifest(hr_req);
      if (exec::manifest_stated(lbl_headroom_manifest) && !lbl_headroom_manifest.steps.empty()) {
        load.lbl_manifest = &lbl_headroom_manifest;
      }
    }
  }
  load.hand = hand ? &*hand->placement : nullptr;
  if (!load.hand) {
    if (!prefill_budgets({0, interfaces::ManifestOrder::pass_by_pass, 0, 0}, &load.budgets, err)) return false;
  }
  auto& placement = out->placement;
  placement = plan::plan_load_placement(load, pre_decode_plan.ok ? &pre_decode_plan : nullptr);
  if (!placement.error.empty()) return *err = placement.error, false;
  if (opt_.verbose)
    log::info("flyx: load placement: %zu weights direct (%zu dual-copy, %zu single-copy), %zu spilled, "
              "held %.1f MiB, pinned %.1f MiB (budgets: dev %.1f pin %.1f ram %.1f MiB)",
              placement.direct_weights, placement.dual_copy_weights, placement.single_copy_keys.size(),
              placement.spilled, double(placement.walk.held_peak_bytes) / (1ull << 20),
              double(placement.walk.host_peak_bytes) / (1ull << 20),
              double(load.budgets.device_bytes) / (1ull << 20),
              double(load.budgets.pinned_bytes) / (1ull << 20),
              double(load.budgets.ram_bytes) / (1ull << 20));
  plan::FlatResourcePlan flat = plan::flatten_resource_plan(
      manifest, placement.walk, primary_req, resources.max_ws_bytes, &resources.max_obj_bytes, &placement.plan, nullptr,
      &placement.pool_layout);
  flyx_res_layout layout = flat.make_layout();
  plan::set_load_reservation(layout, hand ? &hand->reservation : nullptr,
                              pre_decode_plan.ok ? pre_decode_plan.held_peak_bytes : 0);
  LayoutReport report(flat.objects.size(), &layout);
  std::vector<uint8_t> actual_host_pageable(flat.objects.size(), uint8_t(0xFFu));
  layout.out_object_host_tier = actual_host_pageable.empty() ? nullptr : actual_host_pageable.data();
  // ABI 114: the reads the open was given, for this call's packing of the experts it deferred alone.
  layout.file_reads = pack_reads;
  plan_allocator_.invalidate();
  if (api_->place_weights(bm_, &layout) != 0) {
    *err = "place_weights: " + backend_message("place_weights failed");
    log::warn("flyx: %s", err->c_str());
    return false;
  }
  take_layout_report(flat, report, /*phase=*/2);
  refresh_expert_cache_layers();
  for (size_t i = 0; i < flat.objects.size(); ++i) {
    const uint8_t live = actual_host_pageable[i];
    if (live > 1u) continue;
    const flyx_res_object& fo = flat.objects[i];
    if (!plan::is_weight_object_kind(static_cast<interfaces::ObjectKind>(fo.kind))) continue;
    if (live == 1u) {
      placement.pinned.erase(fo.key);
      placement.pageable.insert(fo.key);
    } else {
      placement.pageable.erase(fo.key);
    }
  }
  unified_planner_.clear_cache();
  plan_allocator_.clear();
  session_pinned_keys_ = std::move(placement.pinned);
  plan_allocator_.seed_host_pageable_keys(placement.pageable,
                                          unified_manifest_load_ && placement.single_copy_experts);
  // The experts the placement packed into the GPU's pool stay there by the planner's swap hysteresis, instead of a
  // load-time retire and copy between the two layouts.
  plan::KeySet placed = placement.dual_copy_keys;
  placed.insert(placement.single_copy_keys.begin(), placement.single_copy_keys.end());
  plan_allocator_.seed_last_decode_keys(placed);
  if (unified_manifest_load_) {
    plan_allocator_.seed_bound_weights(manifest, flat, resource_active_classes_mask_, &report.object_bytes);
    plan_allocator_.seed_decode_pool_layout(manifest, placement.pool_layout, &report.object_bytes);
  }
  unified_manifest_ready_ = true;
  // The published plan made the paged K/V slots an OWNER quote binds: the bills are priced again (before it, the quote
  // found none).
  invalidate_session_bills();

  if (unified_manifest_load_) {
    // The publish bound the weights: what the backend knows of them now, before the decode layout is solved.
    exec::read_backend_facts(*api_, bm_, &hardware_speeds_);
    rebuild_dense_cpu_fits();
  } else {
    initialize_load_prices();
  }

  out->off_gpu_keys = decode_off_gpu_keys_;
  return true;
}

// Windows counts what a process maps some milliseconds after the call returns, and the process's own use at once: until
// then the device reads freer than it is, and other programs seem to hold that much less than `before` the mapping (774
// MiB on an RTX 5070 Ti: 300 to 500 of them not counted yet, for 12 to 31 ms).  Past kMost they hold less indeed.
void Engine::wait_for_mapped(const plan::GpuHeld& before) const {
  constexpr double kMost = 100.0;  // ms
  const double until = os::now_ms() + kMost;
  while (before.runtime_known && os::now_ms() < until) {
    flyx_memory_info mi{};
    if (api_->memory(bm_, &mi) != 0) return;
    if (const plan::GpuHeld now = plan::held_of(mi); !now.runtime_known || now.others >= before.others) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// Solve the decode layout for the weights as they lie, price its rounds and enter it (a hand plan: its prefill pass).
// Stage 1 lands directly in the steady decode layout whose weights were already placed in monotonic shared-pool slots
// (dual-copy prefix [0..D_dual) + single-copy suffix): zero default-prefill relocation churn.  The first real request
// slides the prefill watermark [0..W) on demand.  `compact`: publish strictly within the budget, without the pool's
// room for expert swaps, so that no hole an earlier publish left is kept.
bool Engine::enter_load_layout(const PlacedWeights& load, bool compact, std::string* err) {
  decode_off_gpu_keys_ = load.off_gpu_keys;
  plan_allocator_.set_other_phase_off_gpu_keys(decode_off_gpu_keys_);
  plan::UnifiedPlan decode;
  plan::WorkBatch work;
  if (hardware_speeds_.valid()) {
    decode = solve_load_decode(load, /*weights_on_disk=*/false, &work);
    // The room every session keeps for prompt passes on its bound decode layout: the options' (kept since the load's
    // start), else priced on the layout just solved.  Where the width kept changes, the sessions' bytes and the decode
    // plans' stage change with it, and the layout is solved again with them (and with the planner's state the quotes
    // left), its solve timed as the one of the layout decoding runs in.  A compact publish keeps the room the first one
    // kept.
    if (!compact) {
      const int was = bound_pass_rows_;
      const int rows = opt_.bound_pass_rows >= 0 ? was
                       : decode.ok                ? priced_bound_pass_rows(decode, load.binding(), /*post_ctx=*/1)
                                                  : 0;
      if (std::string why; !keep_bound_pass_rows(rows, &why))
        log::warn("flyx: no room kept for prompt passes of %d rows on the bound decode layout: %s", rows, why.c_str());
      if (bound_pass_rows_ != was) decode = solve_load_decode(load, /*weights_on_disk=*/false, &work);
    }
    if (opt_.verbose) log_load_decode_layout(decode, work);
  } else {
    forget_decode_budgets();
  }
  if (unified_manifest_load_) {
    if (!unified_loop_available() || !decode.ok)
      return *err = decode.error.empty() ? "unified decode layout unavailable" : decode.error, false;
    if (!step_work_model_ || !step_work_model_->valid())
      return *err = "unified load did not initialize round costs", false;
  }
  plan_allocator_.set_other_phase_off_gpu_keys(decode_off_gpu_keys_);
  plan_allocator_.seed_session_keys(session_pinned_keys_, decode_off_gpu_keys_);
  decode_shape_.pool_fragment_room = compute_decode_pool_fragment_room();
  const uint64_t swap_room = decode_pool_fragment_room();
  plan_allocator_.set_decode_pool_fragment_bytes(swap_room);
  if (opt_.verbose && swap_room > 0)
    log::info("flyx: decode pool room past its plan for expert swaps: %.1f MiB",
              double(swap_room) / double(1ull << 20));
  if (hand_plan_) {
    // Priced as solved: the hand plan's prefill pass is entered, no decode layout published.
    if (unified_manifest_load_) seed_unified_round_costs(decode, load.resources.shapes.prefill);
    return enter_hand_prefill(decode, load.binding(), err);
  }
  if (!decode.ok) return true;  // a host backend's rounds were timed: it needs no layout

  const auto& placement = load.placement;
  if ((!placement.dual_copy_keys.empty() || !placement.single_copy_keys.empty()) && decode.manifest)
    plan::apply_load_ownership(*decode.manifest, placement.dual_copy_keys, placement.single_copy_keys,
                               &decode.walk_plan);
  exec::PreparedExecution entered;
  {
    // Compact the retry decode layout strictly within its budget without spending swap fragment room on stale holes;
    // restore on scope exit even on exception so steady-state expert swaps keep their headroom.
    struct RestoreDecodePoolFragment {
      exec::PlanAllocator& alloc;
      uint64_t bytes;
      ~RestoreDecodePoolFragment() { alloc.set_decode_pool_fragment_bytes(bytes); }
    } restore_frag{plan_allocator_, swap_room};
    if (compact) plan_allocator_.set_decode_pool_fragment_bytes(0);
    exec::AllocateRequest request = load_allocate_request(decode, work, load.binding());
    request.expert_cache = expert_cache_;  // (the publish learns which layers' caches it made live)
    flyx_memory_info before{};
    const bool read = api_->memory && api_->memory(bm_, &before) == 0;
    entered = plan_allocator_.prepare(request);
    if (read && entered.ok) wait_for_mapped(plan::held_of(before));
  }
  if (!entered.ok) return *err = "initial unified decode layout failed: " + entered.error, false;
  active_resource_phase_ = 1;
  // Priced once published, on the layers its expert cache serves (seed_unified_round_costs).
  if (unified_manifest_load_) seed_unified_round_costs(decode, load.resources.shapes.prefill);
  return true;
}

bool Engine::read_load_room(LoadRoom* out, std::string* err) const {
  *out = {};
  if (!api_->memory) return true;
  out->counts = session_counts();
  if (api_->memory(bm_, &out->live) != 0) return *err = backend_message("memory() failed after placing the weights"), false;
  if (out->live.total == 0) return true;
  if (std::string why; !probe_session_bills(full_session_.layout, &out->bills, &why))
    return *err = "the committed sessions' bills after placing the weights: " + why, false;
  out->committed = committed_room_at(out->live, out->bills, out->counts);
  return true;
}

// Refuse a load that leaves the sessions it commits to too little memory; otherwise the ledgers take what it leaves.
bool Engine::take_load_room(const LoadRoom& load, std::string* err) {
  const auto& [live, counts, bills, committed] = load;
  const plan::SessionRoomInputs& in = committed.in;
  const plan::SessionRoom& room = committed.room;
  const auto refuse = [&](const char* resource, const std::string& detail) {
    return *err = fit_refusal_reason(resource, detail), false;
  };
  const auto sessions_text = [](const exec::PendingSessions& p, uint64_t first, uint64_t additional) {
    const int n = p.sessions;
    std::string t = std::to_string(n) + " session" + (n == 1 ? "" : "s");
    if (p.owner_taken || first == additional) return t + " of " + gb(p.owner_taken ? additional : first);
    if (n == 1) return t + " of " + gb(first);
    return t + " (the first " + gb(first) + ", each other " + gb(additional) + ")";
  };
  if (!committed.fits()) {
    const std::string held = plan::held_note(plan::held_of(live));
    return refuse(
        "vram", "the load leaves its sessions too little GPU memory: " +
                    sessions_text(committed.pending, bills.first_device, bills.additional_device) +
                    " at " + std::to_string(full_session_.layout.max_ctx) + " tokens need " +
                    gb(committed.need) + ", " + gb(in.free) + " free less " + gb(in.reserve) +
                    " kept free (the larger of --vram-reserve and the device's floor) leaves " + gb(room.room) +
                    ", " + gb(committed.shortfall) + " short" + (held.empty() ? "" : " (" + held + ")"));
  }
  const exec::PendingSessions host_pending =
      exec::pending_sessions(bills, counts.committed, counts.leased, counts.paged_owners > 0);
  if (const uint64_t avail = host_ledger_.available(); host_pending.host > avail)
    return refuse(
        "combined_host", "the load leaves its sessions too little host memory: " +
                             sessions_text(host_pending, bills.first_host, bills.additional_host) +
                             " need " + gb(host_pending.host) + " of it, " + gb(avail) + " left of " +
                             gb(host_ledger_.budget()) + " (--kv-ram GB gives more)");
  const uint64_t pg_used = host_unmapped_in_use();
  const uint64_t pg_avail = host_pageable_budget_ > pg_used ? host_pageable_budget_ - pg_used : 0;
  if (host_pending.unmapped > pg_avail)
    return refuse(
        "pageable_host", "the load leaves its sessions too little process memory: " +
                             sessions_text(host_pending, bills.first_unmapped, bills.additional_unmapped) +
                             " need " + gb(host_pending.unmapped) + " of it, " + gb(pg_avail) + " left");
  if (uint64_t pinned_usage = 0, pinned_cap = 0;
      api_->host_pinned && api_->host_pinned(&pinned_usage, &pinned_cap) == 0 && pinned_cap > 0) {
    const uint64_t pinned_room = pinned_cap > pinned_usage ? pinned_cap - pinned_usage : 0;
    if (committed.pending.pinned > pinned_room)
      return refuse(
          "pinned_host", "the load leaves its sessions too little page-locked host memory: " +
                             sessions_text(committed.pending, bills.first_pinned, bills.additional_pinned) +
                             " pin " + gb(committed.pending.pinned) + ", " + gb(pinned_usage) + " held of " +
                             gb(pinned_cap) + " the process may pin");
  }
  sessions_.store_bills(bills, full_session_.sizing_epoch);
  budget_.device_reserve = in.reserve;
  budget_.paged_device = live.paged_device;
  budget_.held = plan::held_of(live);
  ledger_.set_budget(room.ledger_budget);
  budget_.sessions_room = ledger_.available();
  std::lock_guard<std::mutex> lock(plan_mu_);
  room_at_load_ = budget_.sessions_room;
  return true;
}

bool Engine::follow_device_memory() {
  const auto due = [&] { return os::now_ms() >= follow_at_ms_.load(std::memory_order_relaxed); };
  if (due()) {
    std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
    if (due()) take_device_memory();  // no other session has while this one waited
  }
  return device_budget_moved();
}

void Engine::take_device_memory() {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!steady_decode_budgets_) return;
  const double began = os::now_ms();
  // The sessions opened past those the load committed to are in the live figure, and off the budget at each solve.
  const plan::PrefillBudgets held = *steady_decode_budgets_;
  plan::PrefillBudgets solved = held, live;
  debit_extra_arenas(solved, full_session_.size, ledger_.reservations("session"), sessions_.committed());
  PrefillBudgetSnapshot now;
  if (capture_prefill_budget_snapshot(&now)) {
    now.quiet = true;
    prefill_budgets_from_snapshot(now, {0, interfaces::ManifestOrder::pass_by_pass, 0, 0}, &live);
  }
  double ended = os::now_ms();
  if (const int64_t move = plan::device_budget_move(solved.device_bytes, live.device_bytes)) {
    // What leaves the device goes to host memory, so both budgets are taken as they are now.
    plan::PrefillBudgets& budget = *steady_decode_budgets_;
    budget.device_bytes = move < 0 && uint64_t(-move) >= held.device_bytes ? 1 : held.device_bytes + uint64_t(move);
    budget.pinned_bytes = live.pinned_bytes;
    budget.ram_bytes = live.ram_bytes;
    bump_decode_state_epoch();
    const plan::ContextFit fit = context_fits_after_weights();
    if (opt_.verbose)
      log::info("flyx: other programs %s %.1f MiB of the GPU's memory: decode budget %.1f MiB -> %.1f MiB%s%s",
                move < 0 ? "took" : "gave back", std::abs(double(move)) / double(1ull << 20),
                double(held.device_bytes) / double(1ull << 20), double(budget.device_bytes) / double(1ull << 20),
                fit.fits() ? "" : ", kept as it was: ", fit.why.c_str());
    if (fit.fits()) {
      device_budget_moved_.store(true, std::memory_order_release);
      const exec::LoopContext loop = make_unified_loop_context();
      const interfaces::BoundModelTree bound = full_context_binding();
      plan::PlanRequest request = exec::make_plan_request(loop, &bound, make_unified_work_batch(1, 0, true));
      request.state = exec::snapshot_runtime_state(loop, request.work);
      plan::UnifiedPlan layout = unified_planner_.solve_decode_layout(request, /*post_ctx=*/1);
      if (layout.ok && layout.manifest) price_decode_layout(request, /*post_ctx=*/1, &layout);
    } else {
      budget = held;
      bump_decode_state_epoch();
    }
    // More taken is followed at the next reading; after a move back, or one refused, the next waits for its cost too,
    // so memory that comes and goes moves the layouts no more often than their share.
    if (move > 0 || !fit.fits()) ended = os::now_ms();
  }
  follow_at_ms_.store(ended + (ended - began) / kFollowShare, std::memory_order_relaxed);
}

void Engine::forget_decode_budgets() {
  steady_decode_budgets_.reset();
  device_budget_moved_.store(false, std::memory_order_release);
  follow_at_ms_.store(HUGE_VAL, std::memory_order_relaxed);
  bump_decode_state_epoch();
}

// The budgets the layouts are solved on, as the published layout left them: scratch it dropped (unused gather rows) is
// room to use, and mappings it kept are room already spent, which a layout solved on the older figure would grow into.
// A budget of 1 is compute_prefill_budgets' known "no room" and counts; 0 is unknown and keeps the older figure.
void Engine::sync_steady_decode_budgets() {
  plan::PrefillBudgets now;
  if (!steady_decode_budgets_ || !prefill_budgets({0, interfaces::ManifestOrder::pass_by_pass, 0, 0}, &now, nullptr))
    return;
  auto& steady = *steady_decode_budgets_;
  const uint64_t before = steady.device_bytes;
  steady.device_bytes = plan::synced_steady_decode_device_bytes(steady.device_bytes, now.device_bytes);
  steady.pinned_bytes = plan::synced_steady_decode_device_bytes(steady.pinned_bytes, now.pinned_bytes);
  steady.ram_bytes = plan::synced_steady_decode_device_bytes(steady.ram_bytes, now.ram_bytes);
  bump_decode_state_epoch();
  if (opt_.verbose && steady.device_bytes != before)
    log::info("flyx: steady decode budget after publish: frozen %.1f MiB -> %.1f MiB",
              double(before) / double(1ull << 20), double(steady.device_bytes) / double(1ull << 20));
}

// With the weights placed, everything that depends on the memory they left: the decode layout, the budgets later layouts
// are solved on, the context and the sessions' room.
bool Engine::settle_load(const PlacedWeights& placed, LoadRoom* room, std::string* err) {
  if (placed.stated) {
    if (!enter_load_layout(placed, /*compact=*/false, err)) return false;
    if (active_resource_phase_ == 1) {
      // The publish may have enabled scratch every session then holds (the cold experts' gather: hundreds of MiB where
      // experts are large), which the layout was solved without.  Where the sessions no longer fit beside it, solve and
      // publish it once more with their new bills instead of refusing the load.  The load still allocates a little
      // before its end (a 2 MiB page measured): kLoadTail is kept for it.
      constexpr uint64_t kLoadTail = 16ull << 20;
      if (!read_load_room(room, err)) return false;
      room->live.free -= std::min(room->live.free, kLoadTail);
      if (room->live.total > 0) room->committed = committed_room_at(room->live, room->bills, room->counts);
      if (!room->committed.fits()) {
        if (opt_.verbose)
          log::info("flyx: the published decode layout leaves the sessions %.1f MiB short: solving it again",
                    double(room->committed.shortfall) / double(1ull << 20));
        invalidate_session_bills();
        if (!enter_load_layout(placed, /*compact=*/true, err)) return false;
        invalidate_session_bills();
      }
    }
    // On the sessions' bills from before the publish (or fresh post-retry bills after a compact retry):
    // steady_headroom_pad already keeps room for the scratch pass 1 enabled.
    sync_steady_decode_budgets();
    (void)read_router_hits(/*commit=*/true);
    // The publish made the paged K/V slots a session's quote binds: it is sized again (before it, the quote found none).
    if (!take_context(opt_.max_ctx, err)) return false;
  }
  return settle_context(" after loading weights", &Engine::context_fits_after_weights, err) &&
         read_load_room(room, err) && (room->live.total == 0 || take_load_room(*room, err));
}

void Engine::note_resource_phase(int phase) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  active_resource_phase_ = phase;
}

bool Engine::capture_prefill_budget_snapshot(PrefillBudgetSnapshot* out, int fallback_ctx, std::string* err) const {
  if (!out) return false;
  *out = {};
  if (!api_ || !bm_) {
    if (err) *err = "engine has no open backend model";
    return false;
  }
  // A refused backend query is never read as 0 bytes: the call fails with what failed, and the backend's message when
  // it gave one (last_error may be missing, null or empty).
  auto backend_failure = [this](std::string what) {
    const char* le = api_->last_error ? api_->last_error() : nullptr;
    if (le && *le) what += std::string(": ") + le;
    return what;
  };
  // Live arenas already reduce free memory. Charge only outstanding fixed arenas here.
  // The walk prices the current session's pages and kv_pool_usage covers its peers.
  exec::PendingSessions pending;
  if (api_->seq_size) {
    const exec::SessionCounts counts = session_counts();
    exec::CommittedSessionBills bills = committed_session_bills();
    if (!bills.known) {
      // No loaded sessions' layout (or none sized yet while admission holds session_mu_): the budget's layout, or one
      // of the options', sized now and not kept.
      flyx_seq_layout sl = budget_.layout;
      if (sl.max_ctx <= 0) sl = context_layout(std::max<int32_t>({opt_.max_ctx, fallback_ctx, 1}));
      std::string why;
      (void)probe_session_bills(sl, &bills, &why);  // refused: nothing pending, as a refused seq_size was before
    }
    pending = exec::pending_sessions(bills, counts.committed, exec::sessions_in_live_free(counts),
                                     counts.paged_owners > 0);
  }
  plan::PrefillBudgetInputs& in = out->base_inputs;
  flyx_memory_info mi{};
  if (api_->memory && api_->memory(bm_, &mi) != 0) {
    if (err) *err = backend_failure("backend memory query failed");
    return false;
  }
  in.device_total_bytes = mi.total;
  in.device_free_bytes = mi.free;
  // The reserve is one bound (compute_prefill_budgets: the larger of --vram-reserve and this floor), the live floor and
  // the device's as the end of the load takes them, never a sum.
  in.device_reserve_floor_bytes = std::max(mi.reserve_floor, device_.reserve_floor);
  in.device_reserve_override_bytes = opt_.vram_reserve;
  in.device_granularity_bytes = mi.granularity;
  in.gpu_memory_paged = os::gpu_memory_paged();
  in.live_paged_pool_device_bytes = mi.paged_device;
  in.live_paged_pinned_bytes = mi.paged_pinned;
  in.live_paged_host_bytes = mi.paged_pinned + mi.paged_pageable;

  in.pending_unpaged_session_device_bytes = pending.device;
  in.pending_session_pinned_host_bytes = pending.pinned;
  // The pinned part comes off the RAM in compute_prefill_budgets; the rest of the sessions' host bytes (pageable) is
  // RAM too, taken off the RAM pool below: their host bytes once, never pinned and host both.
  const uint64_t pending_pageable_host = pending.host > pending.pinned ? pending.host - pending.pinned : 0;

  const SessionKeep keep =
      session_keep(mi.total, opt_.vram_reserve, mi.reserve_floor, device_.reserve_floor, mi.granularity);
  out->kept_reserve_bytes = keep.kept;
  out->device_wddm = keep.wddm;
  out->decode_pool_fragment_bytes = decode_pool_fragment_room();
  out->explicit_pinned_mb = placement_.pinned_host_mb;
  out->reclaimable_device_bytes = mi.reclaimable_device;
  out->pending_session_device_bytes = pending.device;

  if (api_->host_pinned) {
    uint64_t usage = 0, cap = 0;
    if (api_->host_pinned(&usage, &cap) == 0) {
      in.pinned_usage_bytes = usage;
      in.pinned_cap_bytes = cap;
    }
  }
  in.ram_available_bytes = os::system_memory().available;
  in.ram_keep_bytes = plan::ram_keep(os::host_memory(), opt_.ram_reserve, host_keep_.profile());
  // The pending sessions' pageable host bytes off the RAM pool compute_prefill_budgets sums (the available figure, then
  // the paged host bytes it adds to it), the available figure kept nonzero so the RAM stays checked.
  if (in.ram_available_bytes > 0 && pending_pageable_host > 0) {
    uint64_t rest = pending_pageable_host;
    const auto take = [&rest](uint64_t* from, uint64_t keep_floor) {
      const uint64_t t = std::min(rest, *from > keep_floor ? *from - keep_floor : 0);
      *from -= t;
      rest -= t;
    };
    take(&in.ram_available_bytes, 1);
    take(&in.live_paged_host_bytes, 0);
  }
  return true;
}

bool Engine::prefill_budgets_from_snapshot(const PrefillBudgetSnapshot& snap, const plan::HandPlanShape& shape,
                                           plan::PrefillBudgets* out, std::string* err) const {
  if (!out) return false;
  *out = {};
  if (!api_ || !bm_) {
    if (err) *err = "engine has no open backend model";
    return false;
  }
  auto backend_failure = [this](std::string what) {
    const char* le = api_->last_error ? api_->last_error() : nullptr;
    if (le && *le) what += std::string(": ") + le;
    return what;
  };
  plan::PrefillBudgetInputs in = snap.base_inputs;
  // Always keep steady headroom whatever the platform and the sessions. On WDDM / paged GPU memory, once a session
  // opens its unpaged device allocation is already subtracted from mi.free, so dropping the pad lets post-prefill
  // decode layout expand into the DXGI local-segment cliff (silent WDDM page-out thrashing and OOM on the next
  // prompt's seq_new / cuMemSetAccess). On every platform the pad's dynamic part covers allocations between this
  // budget and the next session/graph allocation (gather scratch, graphs, retained prefill mappings), which no
  // reserve source removes: without it the walk held peak filled the budget exactly while the physical pool ran past
  // it, and the load's tail session-room check refused a load its own budgets had admitted (seen with an explicit
  // reserve on Windows, and on a headless Linux GPU, which has neither paged memory nor a live reserve floor). The pad
  // is priced as a gap over what the reserve already keeps (plan::steady_headroom_pad): the reserve stays the larger
  // of --vram-reserve and the device floor, and an explicit reserve above the 768 MiB WDDM allocation floor owes no
  // floor gap.
  {
    // A decode budget also leaves out the room its pool may take past what the plan packs
    // (decode_pool_fragment_room): the PlanAllocator lets a decode layout use it on top of this budget.
    const uint64_t frag = shape.rows == 0 ? snap.decode_pool_fragment_bytes : 0;
    const uint64_t pad =
        plan::steady_headroom_pad(snap.kept_reserve_bytes, snap.device_wddm, opt_.vram_reserve >= 0) + frag;
    uint64_t& sessions_device = in.pending_unpaged_session_device_bytes;
    sessions_device = sessions_device > UINT64_MAX - pad ? UINT64_MAX : sessions_device + pad;
    if (opt_.verbose && shape.rows == 0 && !snap.quiet)
      log::info("flyx: steady decode budget: free %.1f MiB paged_device %.1f MiB reclaimable %.1f MiB reserve "
                "kept %.1f MiB pending sessions %.1f MiB (steady pad %.1f MiB)",
                double(in.device_free_bytes) / double(1ull << 20),
                double(in.live_paged_pool_device_bytes) / double(1ull << 20),
                double(snap.reclaimable_device_bytes) / double(1ull << 20),
                double(snap.kept_reserve_bytes) / double(1ull << 20),
                double(snap.pending_session_device_bytes) / double(1ull << 20), double(pad) / double(1ull << 20));
  }

  uint64_t carried_in_arena_bytes = 0;
  if (shape.rows > 0 && (api_->prefill_carried_workspace || api_->prefill_workspace) && model_) {
    const int pass_rows =
        (shape.pass_rows > 0 && shape.pass_rows < shape.rows) ? shape.pass_rows : shape.rows;
    const interfaces::PrefillOrder ord = shape.order == interfaces::ManifestOrder::layer_by_layer
                                             ? interfaces::PrefillOrder::layer_by_layer
                                             : interfaces::PrefillOrder::pass_by_pass;
    const int sub_rows = ord == interfaces::PrefillOrder::layer_by_layer
                             ? (shape.sub_rows > 0 ? std::min(shape.sub_rows, pass_rows) : pass_rows)
                             : 0;
    if (prefill_nodes_.empty()) prefill_nodes_ = model_->prefill_program();
    flyx_program prog{};
    prog.phase = FLYX_PHASE_PREFILL;
    prog.nodes = prefill_nodes_.data();
    prog.n_nodes = uint32_t(prefill_nodes_.size());
    prog.max_rows = pass_rows;
    prog.temporary = 1;
    prog.order = ord == interfaces::PrefillOrder::layer_by_layer ? FLYX_PROGRAM_ORDER_LAYER_BY_LAYER
                                                                 : FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    prog.sub_rows = sub_rows;
    uint64_t ws_bytes = 0, carried_per_row = 0;
    const auto quote_fn = api_->prefill_carried_workspace ? api_->prefill_carried_workspace : api_->prefill_workspace;
    if (quote_fn(bm_, &prog, &ws_bytes, &carried_per_row) != 0) {
      // No quote is no 0-byte workspace: the backend cannot price this shape (e.g. a layer-major layout it does not
      // run), so the shape has no budget and a planner callback answers nullopt for it.
      if (err) {
        *err = backend_failure("backend refused the prefill workspace quote for rows=" + std::to_string(shape.rows) +
                               " pass_rows=" + std::to_string(pass_rows) +
                               (ord == interfaces::PrefillOrder::layer_by_layer ? " layer_by_layer" : " pass_by_pass") +
                               " sub_rows=" + std::to_string(sub_rows));
      }
      return false;
    }
    // The permanent prefill plan is lowered pass by pass.
    const bool fits_perm =
        ord == interfaces::PrefillOrder::pass_by_pass && pass_rows <= prefill_chunk_ &&
        plans_.prefill != nullptr;
    const int eff_sub_rows =
        (ord == interfaces::PrefillOrder::layer_by_layer && sub_rows > 0 && sub_rows < pass_rows) ? sub_rows : 0;
    const std::tuple<int, int, int> plan_key{pass_rows, int(ord), eff_sub_rows};
    const bool already_lowered =
        fits_perm || (unified_prefill_plans_.find(plan_key) != unified_prefill_plans_.end());
    // When the paged runtime owns prefill workspace in the streaming arena (ABI 123), wide temporary prefill plans
    // carve their carried row buffers directly from stream_arena [0, carried_prefill_bytes) — 0 bytes allocated
    // outside DevicePool and no kPrefillRemapPad tax.
    const bool carried_in_arena = flyx_backend_has_resource_plan(api_) && api_->prefill_carried_workspace != nullptr &&
                                  (resource_active_classes_mask_ & plan::kWorkspaceClassBit) != 0u && !fits_perm;
    if (carried_in_arena) {
      in.pending_prefill_carried_device_bytes = 0;
      carried_in_arena_bytes = ws_bytes;
    } else if (already_lowered) {
      // The carried workspace for this exact prefill shape is already live in VRAM (already deducted from mi.free);
      // do not subtract its quote a second time on subsequent passes of a multi-pass prefill.
      in.pending_prefill_carried_device_bytes = 0;
    } else {
      // Lowering a new temporary prefill plan releases any previously cached temporary plan first.
      const uint64_t prev_ws = unified_prefill_plans_.empty() ? 0 : unified_prefill_plan_ws_bytes_;
      in.pending_prefill_carried_device_bytes =
          plan::prefill_workspace_growth(ws_bytes, prev_ws, snap.device_wddm);
    }
  }

  *out = plan::compute_prefill_budgets(in);
  out->pinned_bytes = plan::pinned_budget_limit(out->pinned_bytes, snap.explicit_pinned_mb);
  out->carried_prefill_bytes = carried_in_arena_bytes;
  return true;
}

bool Engine::prefill_budgets(const plan::HandPlanShape& shape, plan::PrefillBudgets* out, std::string* err) const {
  PrefillBudgetSnapshot snap;
  if (!capture_prefill_budget_snapshot(&snap, shape.rows, err)) {
    if (out) *out = {};
    return false;
  }
  return prefill_budgets_from_snapshot(snap, shape, out, err);
}


void Engine::clear_unified_runtime() {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (api_) {
    for (auto& [key, p] : unified_prefill_plans_) {
      if (p) api_->plan_free(p);
    }
  }
  unified_prefill_plans_.clear();
  unified_prefill_plan_ws_bytes_ = 0;
  forget_decode_budgets();
  expert_heat_.clear();
  publish_overhead_ = {};
  prompt_touch_.clear();
  phys_to_first_visit_.clear();
  phys_expert_count_.clear();
  last_router_hits_by_phys_.clear();
  unified_planner_.clear_cache();
  plan_allocator_.clear();
  backend_weight_bytes_by_key_.clear();
  {
    std::lock_guard<std::mutex> lock(workspace_floors_mu_);
    workspace_floors_.clear();
  }
  unified_manifest_ready_ = false;
  invalidate_session_bills();
}

std::optional<interfaces::ResourceManifest> Engine::build_adjusted_manifest_quoted(
    const interfaces::ManifestRequest& req) const {
  bool unquoted = false;
  interfaces::ResourceManifest m = adjusted_manifest(req, &unquoted);
  if (unquoted) return std::nullopt;
  return m;
}

interfaces::ResourceManifest Engine::adjusted_manifest(const interfaces::ManifestRequest& req, bool* unquoted) const {
  if (!model_) return {};
  interfaces::ManifestGenOptions opts{};
  opts.force_q8_workspace = exec::draft_needs_q8_workspace(
      active_draft_weights_, interfaces::backend_opt_get(opt_.backend_options, "draft_weights"));
  opts.draft_pick_rows = draft_pick_rows_;
  // Every caller (the load's shapes, the planners, hand plans) builds through here.  A request that names no K/V
  // geometry gets the load's snapshot (the primary session's, refresh_load_kv_geometry); one that names its own, a
  // session's off the paged slots among them, keeps it.  No backend call: the snapshot was asked at load.
  const interfaces::ManifestRequest bound = with_default_kv_geometry(req, load_kv_geometry_.get());
  interfaces::ResourceManifest m =
      model_->model_tree() ? model_->generate_tree_manifest(bound, opts).manifest : model_->resource_manifest(bound);
  // The backend's own prefill carve can exceed the model's generic sizing of an op (a backend option the model
  // does not name); its floor lands here, before the object adjustment below and before every early return, so
  // the walk and the arena pack the workspace the pass will actually carve. Pure host, asked once per width;
  // no hook (or no open model to ask) leaves the manifest as generated, and a refusal is the manifest's refusal.
  if (bm_ && flyx_backend_has_prefill_workspace_minimum(api_)) {
    const exec::PrefillWorkspaceMinimumFn minimum =
        [this, unquoted](int32_t rows, int32_t enclosing_rows, int32_t step_kind, uint64_t* out_bytes) {
          const std::tuple<int32_t, int32_t, int32_t> key{rows, enclosing_rows, step_kind};
          {
            std::lock_guard<std::mutex> lock(workspace_floors_mu_);
            if (const auto it = workspace_floors_.find(key); it != workspace_floors_.end()) {
              *out_bytes = it->second;
              return 0;
            }
          }
          if (unquoted) {
            *unquoted = true;
            return -1;
          }
          const int rc = api_->prefill_workspace_minimum(bm_, rows, enclosing_rows, step_kind, out_bytes);
          if (rc == 0) {
            std::lock_guard<std::mutex> lock(workspace_floors_mu_);
            workspace_floors_.emplace(key, *out_bytes);
          }
          return rc;
        };
    std::string why;
    if (!exec::apply_prefill_workspace_minimums(m, bound, minimum, &why)) {
      // A quoted build calls no backend: it leaves a refusal to the caller's own build, which gives the backend's
      // message with it.
      if (unquoted) {
        *unquoted = true;
        return {};
      }
      const char* detail = api_->last_error ? api_->last_error() : nullptr;
      // A refusal states no objects or steps (resource_manifest.h): return only the refusal, never the generated
      // manifest stamped with it, so nothing prices, walks or publishes the refused shape's data.
      return exec::refused_manifest(why + (detail && *detail ? std::string(": ") + detail : std::string()));
    }
  }
  // The bytes the backend bound for an object where they differ from the model's (larger for padded weight layouts, or
  // smaller when adapters are carved outside paged slabs, weights are natively packed or an F32 file's experts held in
  // bf16), its uses' read and in-place bytes and a draft step's reads of it (draft_step_bytes) scaled with them.
  auto take_backend_bytes = [this](interfaces::ResourceManifest& m) {
    if (backend_weight_bytes_by_key_.empty() || m.objects.empty()) return;
    std::vector<uint64_t> old_bytes(m.objects.size(), 0);
    bool any_changed = false;
    for (size_t i = 0; i < m.objects.size(); ++i) {
      auto& o = m.objects[i];
      old_bytes[i] = o.bytes;
      const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
      auto it = backend_weight_bytes_by_key_.find(k);
      if (it != backend_weight_bytes_by_key_.end() && it->second > 0 && it->second != o.bytes) {
        if (o.draft_step_bytes == o.bytes || old_bytes[i] == 0) {
          o.draft_step_bytes = o.draft_step_bytes > 0 ? it->second : 0;
        } else if (o.draft_step_bytes > 0) {
          o.draft_step_bytes = std::min(
              it->second, uint64_t(std::ceil(double(o.draft_step_bytes) * double(it->second) / double(old_bytes[i]))));
        }
        o.bytes = it->second;
        any_changed = true;
      }
    }
    if (!any_changed) return;
    for (auto& st : m.steps) {
      for (auto& u : st.uses) {
        if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
        const uint64_t ob = old_bytes[size_t(u.object)];
        const uint64_t nb = m.objects[size_t(u.object)].bytes;
        if (nb == ob) continue;
        if (ob == 0 || u.bytes == ob) {
          u.bytes = nb;
        } else if (u.bytes > 0) {
          u.bytes = std::min(nb, uint64_t(std::ceil(double(u.bytes) * double(nb) / double(ob))));
        }
        if (ob > 0) {
          if (u.read_in_place_bytes == ob) {
            u.read_in_place_bytes = nb;
          } else if (u.read_in_place_bytes > 0) {  // a sliced pass's experts may read more than the object once
            u.read_in_place_bytes = uint64_t(std::ceil(double(u.read_in_place_bytes) * double(nb) / double(ob)));
          }
        }
      }
    }
  };
  take_backend_bytes(m);
  for (auto& o : m.objects) {
    if (o.kind != interfaces::ObjectKind::dense_weights || o.owner.kind != interfaces::OwnerKind::layer) continue;
    const auto packed = packed_lead_bytes_.find(o.owner.index);
    if (packed != packed_lead_bytes_.end()) o.lead_bytes = packed->second;
  }
  // A prompt pass's experts read in place: the share of them a pass of its rows touches, measured on earlier passes of
  // its size.
  if (bound.phase == interfaces::ManifestPhase::prefill) plan::price_measured_expert_touch(&m, prompt_touch_);
  return m;
}

bool Engine::record_backend_object_bytes(const plan::FlatResourcePlan& flat,
                                         const std::vector<uint64_t>& actual_bytes) {
  bool changed = false;
  const size_t n = std::min(flat.objects.size(), actual_bytes.size());
  for (size_t i = 0; i < n; ++i) {
    const auto& fo = flat.objects[i];
    if (actual_bytes[i] == 0) continue;
    const uint64_t k = fo.key;
    if (k == 0) continue;
    // Keep existing entries synchronized if a later probe reports actual_bytes[i] == fo.bytes after an earlier
    // probe recorded a different size for the same key.
    if (actual_bytes[i] == fo.bytes) {
      if (auto it = backend_weight_bytes_by_key_.find(k);
          it != backend_weight_bytes_by_key_.end() && it->second != actual_bytes[i]) {
        it->second = actual_bytes[i];
        changed = true;
      }
      continue;
    }
    uint64_t& slot = backend_weight_bytes_by_key_[k];
    if (slot != actual_bytes[i]) {
      slot = actual_bytes[i];
      changed = true;
    }
  }
  return changed;
}

bool Engine::unified_loop_available() const {
  return bm_ && model_ && flyx_backend_has_resource_plan(api_) && unified_manifest_ready_ && hardware_speeds_.valid();
}

exec::LoopContext Engine::make_unified_loop_context(uint64_t session_id, int64_t prefill_end) {
  exec::LoopContext ctx;
  ctx.api = api_;
  ctx.bmodel = bm_;
  ctx.model = model_.get();
  ctx.planner = &unified_planner_;
  ctx.allocator = &plan_allocator_;
  ctx.speeds = &hardware_speeds_;
  ctx.feedback_queue = &speed_feedback_;
  ctx.expert_heat = &expert_heat_;
  ctx.publish_overhead = &publish_overhead_;
  ctx.prompt_touch = &prompt_touch_;
  ctx.hand_plan_override = hand_plan_ ? &*hand_plan_ : nullptr;
  ctx.model_name = model_file().arch();
  ctx.dense_cpu_fits = dense_cpu_fits_;
  if (step_work_model_) ctx.estimate_step_work = step_work_model_->make_planner_callback();
  // Engine-owned facts only: the allocator's fields (active phase/layout/layers, host tiers, active_weights) are
  // written once by exec::snapshot_runtime_state, never from the engine's own resource phase.
  // The widest single pass is settled once, here, from the load's geometry snapshot: the lambda below runs per
  // step and only copies this scalar, never rescans the geometry's homes.
  const int snapshot_max_prefill_rows =
      prefill_pass_rows_cap(backend_max_prefill_rows(), load_kv_geometry_.get().get());
  // Live memory adds the entire reusable pool back. Keep other sessions' mapped pages
  // out of that credit, including while a prefill is split into independently priced passes.
  struct SolveBudgetScope {
    bool active = false;
    bool snap_captured = false;
    bool snap_ok = false;
    PrefillBudgetSnapshot snap{};
    struct KvEntry {
      int64_t end = 0;
      bool ok = false;
      flyx_kv_pool_usage usage{};
    };
    std::array<KvEntry, 4> kv_cache{};
    size_t kv_count = 0;
    void reset(bool on) {
      active = on;
      snap_captured = false;
      snap_ok = false;
      kv_count = 0;
    }
  };
  auto solve_scope = std::make_shared<SolveBudgetScope>();
  const auto available = [this, session_id, solve_scope](plan::PrefillBudgets b, int64_t end) {
    if (!session_id || !api_->kv_pool_usage) return b;
    flyx_kv_pool_usage usage{};
    bool ok = false;
    if (solve_scope->active) {
      bool found = false;
      for (size_t i = 0; i < solve_scope->kv_count; ++i) {
        if (solve_scope->kv_cache[i].end == end) {
          ok = solve_scope->kv_cache[i].ok;
          usage = solve_scope->kv_cache[i].usage;
          found = true;
          break;
        }
      }
      if (!found) {
        ok = (api_->kv_pool_usage(bm_, session_id, end, &usage) == 0);
        if (solve_scope->kv_count < solve_scope->kv_cache.size()) {
          solve_scope->kv_cache[solve_scope->kv_count++] = {end, ok, usage};
        }
      }
    } else {
      ok = (api_->kv_pool_usage(bm_, session_id, end, &usage) == 0);
    }
    if (!ok) return plan::PrefillBudgets{1, 1, 1};
    // Zero is the solver's unlimited sentinel. An exhausted pool must still constrain a solve.
    auto deduct = [](uint64_t& room, uint64_t used) {
      if (room) room = room > used ? room - used : 1;
    };
    deduct(b.device_bytes, usage.other_device);
    deduct(b.device_bytes, std::max(usage.demand_live, usage.demand_target));
    deduct(b.pinned_bytes, usage.other_pinned);
    deduct(b.ram_bytes, usage.other_pinned);
    deduct(b.ram_bytes, usage.other_pageable);
    return b;
  };
  const auto budget_for = [this, solve_scope](const plan::HandPlanShape& sh, plan::PrefillBudgets* out) -> bool {
    if (solve_scope->active) {
      if (!solve_scope->snap_captured) {
        solve_scope->snap_ok = capture_prefill_budget_snapshot(&solve_scope->snap, sh.rows, nullptr);
        solve_scope->snap_captured = true;
      }
      if (!solve_scope->snap_ok) return false;
      return prefill_budgets_from_snapshot(solve_scope->snap, sh, out, nullptr);
    }
    return prefill_budgets(sh, out, nullptr);
  };
  const bool pageable_weights_only = (placement_.pinned_host_mb == 0);
  ctx.decode_state_epoch = [this]() -> uint64_t { return decode_state_epoch(); };
  ctx.set_prefill_budget_scope = [solve_scope](bool active) { solve_scope->reset(active); };
  ctx.snapshot_state = [this, snapshot_max_prefill_rows, pageable_weights_only, available,
                        budget_for](const plan::WorkBatch& work) -> plan::RuntimeStateSnapshot {
    plan::RuntimeStateSnapshot st;
    st.active_classes_mask = resource_active_classes_mask_;
    st.vmm_cost = resource_vmm_cost_;
    st.max_prefill_rows = snapshot_max_prefill_rows;
    st.pageable_weights_only = pageable_weights_only;
    st.decode_streamed_weights = opt_.decode_stream;
    st.decode_stream_all = opt_.decode_stream && opt_.decode_stream_all;
    st.expert_cache = expert_cache_;
    st.expert_cache_layers = expert_cache_layers_;
    st.decode_experts = opt_.decode_experts;
    st.decode_sessions = decode_sessions_.load();
    st.graph_room = graph_room_state(ledger_.reservations("session"));
    st.min_shape_rows = 512;
    st.allow_layer_by_layer = (api_ && api_->prefill_workspace != nullptr);
    st.include_lent_in_arena = true;
    st.stage_ring_floor_bytes = plan_allocator_.stage_ring_bytes();
    if (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0) {
      st.held_granule_bytes = resource_vmm_cost_->granule_bytes;
    }
    if (steady_decode_budgets_) {
      // Always provide the load-time steady decode budget for decode layout so wide prefill solves decode layout against the exact
      // decode budget (instant decode_layout_cache hit + exact transition cost) and steady decode never flaps on WDDM jitter.
      st.decode_budgets = available(*steady_decode_budgets_, work.decode_demand_end(work.post_ctx()));
      if (api_->kv_pool_usage)
        debit_extra_arenas(*st.decode_budgets, full_session_.size, ledger_.reservations("session"),
                           sessions_.committed());
    }
    if (work.is_decode_round && steady_decode_budgets_) {
      st.budgets = *st.decode_budgets;
    } else {
      plan::HandPlanShape sh;
      sh.rows = work.is_decode_round ? 0 : std::max(work.rows, 1);
      sh.pass_rows = sh.rows;
      plan::PrefillBudgets b;
      if (budget_for(sh, &b)) st.budgets = available(b, work.post_ctx());
    }
    return st;
  };
  ctx.budget_for_shape = [available, budget_for, prefill_end](const plan::HandPlanShape& sh) -> std::optional<plan::PrefillBudgets> {
    plan::PrefillBudgets b;
    if (budget_for(sh, &b)) return available(b, prefill_end);
    return std::nullopt;
  };
  ctx.build_manifest = [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); };
  ctx.build_manifest_ahead = [this](const interfaces::ManifestRequest& mr) {
    return build_adjusted_manifest_quoted(mr);
  };
  ctx.reusable_tree_manifest = model_ && model_->model_tree();
  return ctx;
}

int Engine::compute_unified_decode_round_width() const {
  if (!has_drafter() || !model_) return 0;
  const int exp_w = std::max(
      0, plan::expected_round_rows(*model_, opt_.speculative, opt_.width, opt_.adaptive, opt_.draft_trees) - 1);
  int max_w = 0;
  for (size_t i = 0; i < plans_.widths.size() && i < plans_.drafters.size(); ++i) {
    if (plans_.drafters[i] >= 0 && plans_.widths[i] > max_w) max_w = plans_.widths[i];
  }
  return max_w > 0 ? std::min(exp_w, max_w) : exp_w;
}

int Engine::compute_sequential_draft_steps() const {
  if (!has_drafter() || !model_) return 0;
  int steps = 0;
  for (int d = 0; d < model_->drafters(); ++d) {
    if (!model_->drafts_sequentially(d)) continue;
    int own = plan::expected_draft_rows(*model_, d, opt_.speculative, opt_.width, opt_.adaptive, opt_.draft_trees);
    int widest = 0;  // the widest round plan of this drafter
    for (size_t i = 0; i < plans_.widths.size() && i < plans_.drafters.size(); ++i)
      if (plans_.drafters[i] == d) widest = std::max(widest, plans_.widths[i]);
    if (widest > 0) own = std::min(own, widest);
    steps = std::max(steps, own);
  }
  return steps;
}

uint64_t Engine::compute_decode_pool_fragment_room(const flyx_model_desc& d) {
  if (!d.blocks || d.n_blocks <= 0 || !d.weights || d.n_weights <= 0) return 0;
  std::vector<uint64_t> largest;  // per physical routed bank: an expert's bytes (its share of each expert tensor)
  std::unordered_set<int> seen_weights;
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    if (b.kind != FLYX_BLOCK_MOE || b.moe.n_experts <= 1) continue;
    uint64_t bytes = 0;
    for (int w : {b.moe.gate_up, b.moe.gate, b.moe.up, b.moe.down}) {
      if (w >= 0 && w < d.n_weights && d.weights[w].t && seen_weights.insert(w).second)
        bytes += (uint64_t(d.weights[w].t->nbytes) + uint64_t(b.moe.n_experts) - 1) / uint64_t(b.moe.n_experts);
    }
    if (bytes > 0) largest.push_back(bytes);
  }
  return plan::decode_pool_fragment_bytes(largest);
}

uint64_t Engine::compute_decode_pool_fragment_room() const {
  if (decode_pool_fragment_room_override_) return *decode_pool_fragment_room_override_;
  return model_ ? compute_decode_pool_fragment_room(model_->desc()) : 0;
}

uint64_t Engine::decode_pool_fragment_room() const { return decode_shape_.pool_fragment_room; }

int Engine::default_expert_group_size() const {
  if (hand_plan_) return hand_plan_->expert_group_size > 0 ? hand_plan_->expert_group_size : 8;
  if (!opt_.resource_plan_file.empty()) return 8;
  return (model_ && model_->model_tree()) ? 1 : 8;
}

// Preview and ingest must see the same deltas. Only an ingest advances the shared baseline.
plan::RouterHits Engine::read_router_hits(bool commit) {
  plan::RouterHits hits;
  if (!api_ || !bm_ || !flyx_backend_has_router_hits(api_)) return hits;
  for (const auto& [phys, visit] : phys_to_first_visit_) {
    const auto eit = phys_expert_count_.find(phys);
    if (eit == phys_expert_count_.end() || eit->second <= 0) continue;
    const int E = eit->second;
    std::vector<uint64_t> cur(size_t(E), 0);
    uint64_t distinct = 0, cold_rows = 0;
    if (api_->router_hits(bm_, visit, &distinct, &cold_rows, cur.data(), E) != 0) {
      if (!commit) return {};
      continue;
    }
    const auto prev = last_router_hits_by_phys_.find(phys);
    auto& delta = hits[phys];
    delta.reserve(cur.size());
    const bool known = prev != last_router_hits_by_phys_.end() && prev->second.size() == cur.size();
    for (size_t i = 0; i < cur.size(); ++i) {
      const bool valid = known && cur[i] >= prev->second[i];
      if (!valid && !commit) return {};  // wait for a fresh baseline after a counter reset
      delta.push_back(valid ? cur[i] - prev->second[i] : cur[i]);
    }
    if (commit) last_router_hits_by_phys_[phys] = std::move(cur);
  }
  return hits;
}

exec::DecodeRoutes Engine::sample_decode_routes(int rounds) {
  // The caller holds resource_plan_mu_ through the preview solve. Counters are per model.
  const uint64_t epoch = generation_epoch();
  if (generations() != 1) return {};
  return {read_router_hits(/*commit=*/false), rounds, epoch, plan_allocator_.epoch()};
}

void Engine::clear_active_decode_heat() {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  expert_heat_.clear_active_decode();
}

bool Engine::ingest_router_hits(bool is_decode, bool mid_decode, int pass_rows) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!api_ || !bm_ || !flyx_backend_has_router_hits(api_) || phys_to_first_visit_.empty()) return false;
  // A decode on a layout with every expert on the device moves none: its routes come off the counters (the next
  // prompt's reading is its own) and shift no heat; nor do the routes a mid-decode check took in while the reply's
  // layout lacked experts (a decode budget grows where another session lets go of memory), which left in the table
  // would weigh in the next prompt's layout.
  if (is_decode && plan_allocator_.keeps_every_expert()) {
    (void)read_router_hits(/*commit=*/true);
    const uint64_t version = expert_heat_.version();
    expert_heat_.clear_active_decode();
    return expert_heat_.version() != version;
  }
  const double ingest_t0 = os::now_ms();
  std::unordered_map<int, std::unordered_set<int>> active_res_by_phys;
  if (is_decode && opt_.verbose) {
    for (const auto& lr : plan_allocator_.active_layers()) {
      if (lr.physical_layer < 0 || lr.resident_expert_ids.empty()) continue;
      auto& s = active_res_by_phys[lr.physical_layer];
      if (s.empty()) s.insert(lr.resident_expert_ids.begin(), lr.resident_expert_ids.end());
    }
  }
  uint64_t total_delta_routes = 0;
  uint64_t hot_delta_routes = 0;
  int updated_layers = 0;
  const uint64_t prev_ver = expert_heat_.version();
  for (const auto& [phys, delta] : read_router_hits(/*commit=*/true)) {
    const uint64_t layer_sum = std::accumulate(delta.begin(), delta.end(), uint64_t(0));
    if (const auto it = active_res_by_phys.find(phys); it != active_res_by_phys.end()) {
      for (int e : it->second)
        if (size_t(e) < delta.size()) hot_delta_routes += delta[size_t(e)];
    }
    if (layer_sum == 0 && !(is_decode && !mid_decode && expert_heat_.has_active_decode(phys))) continue;
    total_delta_routes += layer_sum;
    if (!is_decode && pass_rows > 0) prompt_touch_.observe(phys, pass_rows, delta);
    const bool moved = !is_decode ? expert_heat_.observe_prompt(phys, delta)
                                  : (mid_decode ? expert_heat_.observe_active_decode(phys, delta)
                                                : expert_heat_.observe_decode(phys, delta));
    if (moved) ++updated_layers;
  }
  if (opt_.verbose && total_delta_routes > 0) {
    if (is_decode) {
      const double hit_pct = 100.0 * double(hot_delta_routes) / double(total_delta_routes);
      log::info("flyx: expert heat (%s): hit_rate=%.2f%% (%llu/%llu routes), shifted=%d layers, version=%llu->%llu",
                mid_decode ? "decode-mid" : "decode", hit_pct, static_cast<unsigned long long>(hot_delta_routes),
                static_cast<unsigned long long>(total_delta_routes), updated_layers,
                static_cast<unsigned long long>(prev_ver),
                static_cast<unsigned long long>(expert_heat_.version()));
    } else {
      log::info("flyx: expert heat (%s): observed=%llu routes, shifted=%d layers, version=%llu->%llu (%.1f ms)",
                "prompt", static_cast<unsigned long long>(total_delta_routes), updated_layers,
                static_cast<unsigned long long>(prev_ver),
                static_cast<unsigned long long>(expert_heat_.version()), os::now_ms() - ingest_t0);
    }
  }
  return expert_heat_.version() != prev_ver;
}

plan::WorkBatch Engine::make_unified_work_batch(int rows, int64_t pos_begin, bool is_decode_round,
                                                uint64_t session_id) const {
  plan::WorkBatch wb;
  wb.rows = std::max(rows, 1);
  wb.pos_begin = std::max<int64_t>(pos_begin, 0);
  wb.max_ctx = std::max<int64_t>(opt_.max_ctx, 1);
  wb.session_id = session_id;
  wb.draft_share = draft_share_.load();
  wb.round_width = layout_round_width(wb.draft_share);
  wb.widest_round_rows = decode_shape_.widest_round_rows;
  wb.bound_pass_rows = bound_pass_rows_;
  wb.is_decode_round = is_decode_round;
  wb.kv_format = opt_.kv_format();
  wb.kv_draft = uses_kv_indexer();
  wb.force_kv_indexed = kv_config_.force_indexed(opt_.max_ctx);
  wb.kv_indexer = kv_config_.indexer;
  wb.speculation = has_drafter();
  wb.context_read_rows = context_read_rows_;
  // A sequential drafter's round runs a step a draft, as many as it drafts; a block drafter's, one pass.
  if (wb.speculation) wb.draft_steps = std::max(wb.draft_steps, decode_shape_.sequential_draft_steps);
  wb.expert_group_size = default_expert_group_size();
  wb.allow_host_compute = placement_.allow_host_compute;
  wb.force_host_compute = placement_.force_host_compute && !hardware_speeds_.plans_no_cpu_work();
  return wb;
}

flyx_plan* Engine::acquire_unified_prefill_plan(const plan::HandPlanShape& shape, std::string* err, bool* oom) {
  if (oom) *oom = false;
  if (!api_ || !bm_) {
    if (err) *err = "acquire_unified_prefill_plan: engine is not loaded";
    return nullptr;
  }
  const int width = (shape.pass_rows > 0 && shape.pass_rows < shape.rows) ? shape.pass_rows : shape.rows;
  const interfaces::PrefillOrder order =
      (shape.order == interfaces::ManifestOrder::layer_by_layer) ? interfaces::PrefillOrder::layer_by_layer
                                                                 : interfaces::PrefillOrder::pass_by_pass;
  // layer_by_layer with no sub-batch narrower than the pass (a hand plan's 128-row sub-batches on a 64-row pass) is
  // one sub-batch a visit (HandPlanShape::sub_rows): lowered as such, never refused for a missing sub_rows.
  const int sub_rows = order != interfaces::PrefillOrder::layer_by_layer      ? 0
                       : (shape.sub_rows > 0 && shape.sub_rows < width) ? shape.sub_rows
                                                                          : width;

  // Reuse the permanent (pass-by-pass) prefill plan whenever pass_by_pass fits within its lowered max_rows
  // (0 lowering cost!).
  if (order == interfaces::PrefillOrder::pass_by_pass && width <= prefill_chunk_ &&
      plans_.prefill) {
    return plans_.prefill;
  }

  const std::tuple<int, int, int> key{width, int(order), sub_rows};
  if (auto it = unified_prefill_plans_.find(key); it != unified_prefill_plans_.end() && it->second) {
    return it->second;
  }

  // Keep at most one wide temporary prefill plan resident at a time so carried workspaces from an earlier width
  // never stack in VRAM alongside a newly lowered width.
  if (!unified_prefill_plans_.empty()) {
    for (auto& [k, p] : unified_prefill_plans_) {
      if (p) api_->plan_free(p);
    }
    unified_prefill_plans_.clear();
    unified_prefill_plan_ws_bytes_ = 0;
  }
  flyx_plan* lowered = nullptr;
  if (!lower_temporary_prefill(width, order, sub_rows, &lowered, err, oom) || !lowered) {
    return nullptr;
  }
  unified_prefill_plans_[key] = lowered;
  unified_prefill_plan_ws_bytes_ = 0;
  if ((api_->prefill_carried_workspace || api_->prefill_workspace) && model_) {
    if (prefill_nodes_.empty()) prefill_nodes_ = model_->prefill_program();
    flyx_program prog{};
    prog.phase = FLYX_PHASE_PREFILL;
    prog.nodes = prefill_nodes_.data();
    prog.n_nodes = uint32_t(prefill_nodes_.size());
    prog.max_rows = width;
    prog.temporary = 1;
    prog.order = order == interfaces::PrefillOrder::layer_by_layer ? FLYX_PROGRAM_ORDER_LAYER_BY_LAYER
                                                                   : FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    prog.sub_rows = sub_rows > 0 ? sub_rows : (order == interfaces::PrefillOrder::layer_by_layer ? width : 0);
    uint64_t ws_q = 0, cpr = 0;
    const auto qfn = api_->prefill_workspace ? api_->prefill_workspace : api_->prefill_carried_workspace;
    if (qfn(bm_, &prog, &ws_q, &cpr) == 0) unified_prefill_plan_ws_bytes_ = ws_q;
  }
  return lowered;
}

bool Engine::lower_temporary_prefill(int width, interfaces::PrefillOrder order, int sub_rows, flyx_plan** out,
                                     std::string* err, bool* oom) {
  *out = nullptr;
  if (oom) *oom = false;
  auto refuse = [&](std::string why) {
    if (err) *err = std::move(why);
    return false;
  };
  auto backend_error = [&](const char* what) {
    const char* detail = api_->last_error ? api_->last_error() : nullptr;
    return std::string(what) + ": " + (detail && *detail ? detail : "failed");
  };
  if (width < 1) return refuse("shape width must be at least 1");
  const bool lbl = order == interfaces::PrefillOrder::layer_by_layer;
  if (lbl && sub_rows < 1) return refuse("layer_by_layer needs an explicit sub_rows");
  if (!lbl && sub_rows != 0 && sub_rows != width)
    return refuse("pass_by_pass takes sub_rows 0 or equal to the width (the same thing)");
  if (prefill_nodes_.empty()) prefill_nodes_ = model_->prefill_program();
  flyx_program prog{FLYX_PHASE_PREFILL, 0, width, int32_t(prefill_nodes_.size()), prefill_nodes_.data()};
  prog.cold_path = FLYX_PROGRAM_COLD_AUTO;
  prog.order = lbl ? FLYX_PROGRAM_ORDER_LAYER_BY_LAYER : FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  prog.sub_rows = lbl ? std::min(sub_rows, width) : 0;  // a sub-pass wider than the pass is the pass
  // Row buffers of its own (flyx_program::temporary): the quote below prices the buffers lower allocates, with the
  // pass rings its passes past a session's sliding-window ring room take.
  prog.temporary = 1;
  // The pass's workspace must fit beside what the device holds now (less the reserve) before it is lowered.
  if (api_->prefill_workspace && api_->memory) {
    uint64_t workspace = 0, carried_per_row = 0;
    if (const int rc = api_->prefill_workspace(bm_, &prog, &workspace, &carried_per_row); rc != 0) {
      if (oom) *oom = (rc == FLYX_ERR_OOM || rc == FLYX_ERR_HOST_OOM);
      return refuse(backend_error("prefill_workspace"));
    }
    flyx_memory_info live{};
    if (const int rc = api_->memory(bm_, &live); rc != 0) {
      if (oom) *oom = (rc == FLYX_ERR_OOM || rc == FLYX_ERR_HOST_OOM);
      return refuse(backend_error("prefill device memory"));
    }
    if (live.total) {
      const uint64_t reserve = plan::paged_prefill_device_reserve(live.total, os::gpu_memory_paged(), opt_.vram_reserve,
                                                                  live.reserve_floor, live.granularity);
      const uint64_t effective_free = live.free + live.reclaimable_device;
      const uint64_t room = std::min(live.free, effective_free - std::min(effective_free, reserve));
      if (workspace > room)
        return refuse("prefill workspace shortfall " + std::to_string(workspace - room) + " B: needs " +
                      std::to_string(workspace) + " B with " + std::to_string(room) + " B available (" +
                      std::to_string(live.free) + " B physical free, " + std::to_string(reserve) +
                      " B device reserve after residency change)");
    }
  }
  if (const int rc = api_->lower(bm_, &prog, out); rc != 0) {
    if (oom) *oom = (rc == FLYX_ERR_OOM || rc == FLYX_ERR_HOST_OOM);
    return refuse(backend_error("lower prefill"));
  }
  return true;
}

void Engine::release_unified_prefill_plans() {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (unified_prefill_plans_.empty()) return;
  if (api_) {
    for (auto& [k, p] : unified_prefill_plans_) {
      if (p) api_->plan_free(p);
    }
  }
  unified_prefill_plans_.clear();
  unified_prefill_plan_ws_bytes_ = 0;
}

}  // namespace flyx
