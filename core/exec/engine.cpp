// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/engine.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <thread>

#include "core/exec/generation.h"
#include "core/interfaces/options.h"
#include "core/os/env.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/budget.h"
#include "core/plan/joint_fit.h"
#include "core/plan/load_fit.h"
#include "core/plan/residency_fitter.h"
#include "core/resources/core_ledger.h"
#include "core/speculation/calibrate.h"

namespace flyx {

namespace {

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

// Require meaningful VRAM savings (>= 128 MiB and >= 10% of drafter weights) before elastic loading steps
// draft_weights down to NVFP4 — avoids spurious downgrades on already-4-bit GGUF drafters like Q4_K_M.
bool meaningful_draft_savings(const flyx_load_estimate& est) {
  constexpr uint64_t kMinSavingsBytes = 128ull << 20;
  return est.draft_compact_savings >= kMinSavingsBytes &&
         est.draft_compact_savings * 10 >= est.draft_weights_bytes;
}

bool set_kv_method(const EngineOptions& opt, plan::KvTiers* tiers, std::string* err) {
  interfaces::KvMethodSpec spec;
  if (!interfaces::parse_kv_method(opt.kv_method, &spec, err)) return false;
  if (spec.kind == interfaces::KvMethodKind::kExact) return true;
  const bool strata = spec.kind == interfaces::KvMethodKind::kStrata;
  if (opt.draft_trees && strata)
    return *err = "--draft-trees: strata attention reads chains of drafts only", false;
  // Trees of drafts read every position even in auto mode.
  if (!opt.draft_trees) tiers->method = strata ? FLYX_KV_STRATA : FLYX_KV_AUTO;
  tiers->method_arg = spec.bits;
  return true;
}

// A model file read from disk on a thread of its own while the load runs (ModelFile::read_ahead): the backend's
// upload then finds its bytes in memory instead of reading each page as it first touches it (the 27B's 2-bit file
// from an uncached NVMe disk: 2.6 GB/s by page faults, 6 GB/s read ahead). Only for files that fit
// in the memory available, so that reading ahead does not push out what the upload has yet to read.
class ReadAhead {
 public:
  void start(const ModelFile& file) {
    if (!thread_.joinable() && available_ && file.bytes() < available_) {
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
  // For the load's report.
  std::string what() const {
    return (thread_.joinable() || stop_) ? "read ahead" : "not read ahead: " + gb(available_) + " of memory available";
  }

 private:
  const uint64_t available_ = os::system_memory().available;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

// The context a round's cost is measured at a second time (its cost per token of context from the two): 1024
// tokens, a multiple of the prefill alignment (a checkpoint there brings the scratch sequence back), where the
// context takes it; 0: none (a context too short to tell).
int long_calibration(int max_ctx, int align) {
  const int at = std::min(1024, max_ctx - 640) / align * align;
  return at >= 256 ? at : 0;
}

std::string model_drafters_str(const interfaces::Model& m) {
  std::string out;
  for (int d = 0; d < m.drafters(); ++d) out += (out.empty() ? "" : "+") + std::string(m.drafter_name(d));
  return out;
}

std::string nvfp4_adjustment(const interfaces::Model& m) {
  const char* title = nullptr;
  int companions = 0;
  for (int d = 0; d < m.drafters(); ++d) {
    if (std::string_view(m.drafter_name(d)) == "mtp") continue;
    ++companions;
    title = m.drafter_title(d);
  }
  const std::string subject = companions == 1 ? std::string(title) + " drafter" : "Drafter";
  return subject + " weights quantized to NVFP4 (4-bit) to save VRAM";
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
// "drafter" is a drafter word or a list of them, fastest first: the load drafts with the first, and the others are
// tried in turn when it gets a shorter context than asked (*later; Engine::load keeps the longest).
bool apply_recommended(const nlohmann::json& h, EngineOptions* o, std::vector<std::string>* later) {
  const auto rec = h.is_object() ? h.find("recommended") : h.end();
  if (!h.is_object() || rec == h.end() || !rec->is_object()) return false;
  const auto drafter = rec->find("drafter");
  std::vector<std::string> words;
  if (!o->speculative || !o->drafter.empty() || !o->drafter_files.empty() || drafter == rec->end() ||
      !recommended_drafters(*drafter, &words))
    return false;
  o->drafter = words[0];
  std::string applied = " drafter " + words[0];
  for (size_t i = 1; i < words.size(); ++i) {
    applied += (i == 1 ? " (then " : ", ") + words[i];
    if (later) later->push_back(words[i]);
  }
  log::info("flyx: the model file's recommended settings:%s%s", applied.c_str(),
            words.size() > 1 ? " for a longer context)" : "");
  return true;
}

Engine::~Engine() {
  if (api_) {
    plans_.free(api_);
    if (bm_) api_->close(bm_);
  }
}

void apply_environment(EngineOptions* o) {
  if (o->backend.empty()) o->backend = os::getenv_str(env::kBackend);
  if (o->backend_dir.empty()) o->backend_dir = os::getenv_str(env::kBackendDir);
  if (o->drafter.empty()) o->drafter = os::getenv_str(env::kDrafter);
  if (o->activations.empty()) o->activations = os::getenv_str(env::kActivations);
  const std::string env_opts = os::getenv_str(env::kBackendOptions);
  if (!env_opts.empty()) o->backend_options = o->backend_options.empty() ? env_opts : env_opts + "," + o->backend_options;
  if (!o->chat_native_given)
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
  if (!o->learn_costs_given)
    if (const auto v = os::env_bool(env::kLearnCosts)) o->learn_costs = *v;
  if (const auto v = os::env_bool(env::kPlanShadow)) o->plan_shadow = *v;
  if (const std::string plan = os::getenv_str(env::kPlan); plan == "live")
    o->plan_live = o->plan_shadow = true;
  else if (plan == "off")
    o->plan_shadow = o->plan_live = false;
  if (const std::string v = os::getenv_str(env::kWidePrefill); v == "all") o->wide_prefill_cpu = true;
  else if (v == "mapped") o->wide_prefill_cpu = false;
  if (o->plan_calibration.empty()) o->plan_calibration = os::getenv_str(env::kPlanCalibration);
}

namespace {

// Plain decoding's cost fit decision (cost_fit and cost_switch), kept between loads of this user beside the switch's
// measurements (os::strata_profile_dir): one file a key, the key's text on its first line, the decision on its second.
// A load of the same target, device, options, context and estimate takes it: a drafter's or prompt lookup's its switch
// without fitting the target alone first, plain decoding's its split, passes and switch without the ladder's attempts
// and the fit.  A stale record (free memory moved the estimate: the key) is a miss.
struct CostRecord {
  bool pick = false;  // a split the fit took (else the load's own, kept)
  int experts = -1, rows = 0, strata_from = -1;
};
std::string cost_record_path(const std::string& dir, const std::string& key) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (const char c : key) h = (h ^ uint8_t(c)) * 1099511628211ull;
  char name[48];
  std::snprintf(name, sizeof(name), "/costfit-%016llx.txt", static_cast<unsigned long long>(h));
  return dir + name;
}
bool load_cost_record(const std::string& key, CostRecord* out) {
  const std::string dir = os::strata_profile_dir();
  if (dir.empty() || key.empty()) return false;
  std::ifstream f(os::to_path(cost_record_path(dir, key)));
  std::string k, v;
  if (!std::getline(f, k) || k != key || !std::getline(f, v)) return false;
  int pick = 0;
  CostRecord r;
  if (std::sscanf(v.c_str(), "%d %d %d %d", &pick, &r.experts, &r.rows, &r.strata_from) != 4 || r.strata_from < 0)
    return false;
  r.pick = pick != 0;
  *out = r;
  return true;
}
void store_cost_record(const std::string& key, const CostRecord& r) {
  const std::string dir = os::strata_profile_dir();
  if (dir.empty() || key.empty() || r.strata_from < 0) return;
  std::error_code ec;
  std::filesystem::create_directories(os::to_path(dir), ec);
  const std::string path = cost_record_path(dir, key), tmp = path + ".tmp";
  {
    std::ofstream f(os::to_path(tmp), std::ios::trunc);
    if (!f) return;
    f << key << '\n' << (r.pick ? 1 : 0) << ' ' << r.experts << ' ' << r.rows << ' ' << r.strata_from << '\n';
    if (!f) return;
  }
  std::filesystem::rename(os::to_path(tmp), os::to_path(path), ec);
  if (ec) std::filesystem::remove(os::to_path(tmp), ec);
}

// What the joint fit reads of a model (core/plan/joint_fit.h): its decode round's MoE visits (looped layers count each
// visit), their routed experts and an expert's mean bytes over them, the low-bit copy's bytes a position and state
// (none for exact K/V), its full-attention states and the estimate's exact K/V bytes a position.
plan::JointShape joint_shape(const interfaces::Model& model, const flyx_load_estimate& est, int method, int bits) {
  plan::JointShape s;
  const flyx_model_desc& d = model.desc();
  double experts = 0;
  for (const flyx_node& n : model.round_program(0, -1, false)) {
    if (n.block < 0 || n.block >= d.n_blocks || d.blocks[n.block].kind != FLYX_BLOCK_MOE) continue;
    const flyx_moe_block& f = d.blocks[n.block].moe;
    if (f.n_experts <= 0) continue;
    double bytes = 0;
    for (int w : {f.gate_up, f.down, f.separate_gate_up ? f.gate : -1, f.separate_gate_up ? f.up : -1})
      if (w >= 0 && w < d.n_weights && d.weights[w].t) bytes += double(d.weights[w].t->nbytes);
    ++s.moe_visits;
    s.topk = f.top_k;
    s.experts = std::max(s.experts, f.n_experts);
    experts += bytes / f.n_experts;
  }
  if (s.moe_visits) s.expert_bytes = experts / s.moe_visits;
  for (int i = 0; i < d.n_states; ++i) {
    const flyx_state& st = d.states[i];
    if (st.kind == FLYX_STATE_KV && !st.draft && st.window == 0) s.states += std::max(1, st.layers);
  }
  s.copy_bytes = method == FLYX_KV_READ_ALL ? 0 : plan::copy_position_bytes(d, bits ? bits : 2);
  s.kv_bytes = est.target_kv_bytes_per_position;
  return s;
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
        if (!api || api->abi_version != FLYX_BACKEND_ABI_VERSION || api->struct_size < sizeof(flyx_backend_api)) {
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
      if (!api || api->abi_version != FLYX_BACKEND_ABI_VERSION || api->struct_size < sizeof(flyx_backend_api)) {
        failures += "\n  " + path + ": incompatible backend ABI";
        continue;
      }
      flyx_device_info info{};
      if (api->probe(&info) != 0) {
        failures += "\n  " + path + ": " + api->last_error();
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
  if (!grammar_.ready()) {
    std::vector<int32_t> markers;  // the special tokens the chat format writes replies with
    for (const std::string& text : chat_.reply_tokens())
      if (const int32_t id = tok_.added_id(text); tok_.special(id)) markers.push_back(id);
    grammar_.init(tok_, model_->desc().vocab, eos_, markers);
  }
  return grammar_;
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
  *err = std::string("running the prompt's prefill in ") + std::to_string(prefill_chunk_) +
         "-row passes and plain decoding's round at load: " +
         (scratch_short_ ? "its sequence leaves the device " + std::to_string((scratch_short_ + (1 << 20) - 1) >> 20) +
                               " MiB short of the " + std::to_string(scratch_keep_ >> 20) + " MiB it keeps free"
                         : std::string(api_->last_error()));
  return false;
}

bool Engine::build_and_calibrate_plans(double* t_plans, double* t_rounds, std::string* err) {
  // Prefill passes run whole multiples of the backend's alignment (numerics.md: K).
  prefill_align_ = std::max(1, int(api_->prefill_align(bm_)));
  unmerged_chunk_ = 0;  // passes widen again (widen_prefill) from this attempt's own size, its workspace measured anew
  workspace_at_.clear();
  int chunk = opt_.prefill_chunk > 0 ? opt_.prefill_chunk : cost_rows_ > 0 ? cost_rows_ : auto_prefill_chunk();
  if (prefill_cap_ > 0) chunk = std::min(chunk, prefill_cap_);
  prefill_chunk_ = std::max(prefill_align_, chunk / prefill_align_ * prefill_align_);

  // Lookup rounds are speculation too: none when the caller asks for plain decoding.
  if (!plan::build(api_, bm_, *model_, prefill_chunk_, opt_.width, opt_.lookup && opt_.speculative, opt_.draft_trees,
                   &plans_, err, opt_.adaptive))
    return false;
  // A drafter whose rounds the backend runs at no width is not in use: named by the caller, the load fails (as a
  // drafter's refused round does, plans.h); chosen by default, the rounds are the ones without it.
  const int refused = plans_.refused_drafter;
  if (refused >= 0 && opt_.drafter == model_->drafter_name(refused))
    return *err = "--drafter " + opt_.drafter + ": the backend does not run its rounds (" + plans_.refused + ")",
           false;
  // A measurement's rounds (--cycle) are indices into these plans: one past them is refused here, by the rounds there
  // are, not left to index past them on every reply.
  for (const size_t i : opt_.cycle)
    if (i >= plans_.widths.size()) {
      *err = "--cycle " + std::to_string(i) + ": the rounds are";
      for (size_t k = 0; k < plans_.widths.size(); ++k)
        *err += (k ? ", " : " ") + std::to_string(k) + " (" + round_name(k) + ")";
      return false;
    }
  drafter_.clear();
  for (int d = 0; d < model_->drafters(); ++d)
    if (d != refused) drafter_ += (drafter_.empty() ? "" : "+") + std::string(model_->drafter_name(d));
  if (drafter_.empty()) drafter_ = "none";
  round_ms_.assign(plans_.widths.size(), 1.0);
  round_timed_.assign(plans_.widths.size(), false);
  round_ms_per_token_.assign(plans_.widths.size(), 0.0);
  round_tokens_.resize(plans_.widths.size());
  round_ms_at_ = round_ms_again_at_ = 0;
  round_trunks_.assign(plans_.widths.size(), 0);
  // A tree's trunk: the chain one pass of its drafter's block makes (ops/draft/ref.h); a drafter that drafts nothing
  // but trees has none.
  for (size_t i = 0; i < plans_.widths.size(); ++i)
    if (plans_.drafter_trees[i]) {
      const int chain = model_->block_drafts(plans_.drafters[i]);
      round_trunks_[i] = model_->drafts_trees(plans_.drafters[i])
                             ? -1
                             : std::min(plans_.widths[i], chain > 0 ? chain : plans_.widths[i]);
    }
  *t_plans = os::now_ms();
  // The rounds are timed where this prompt ends, on the drafts that follow it.  Prose, not a count: after "1, 2, 3, 4,
  // 5, 6," the drafts are digits and commas, and a sparse-MoE target routes a round of those few tokens to few experts,
  // so its wide rounds timed cheap (Inkling-2-Mini: 2 -> 3 drafts +0.7 ms timed, +1.5 ms on chat prompts).  A tokenizer
  // that makes more than 64 tokens of it keeps its end, and the longer context below ends with it too.
  std::vector<int32_t> prompt = calibration_prompt();
  std::vector<std::string> labels, given_labels;
  for (size_t i = 0; i < plans_.widths.size(); ++i) labels.push_back(round_name(i));
  for (int k : plans_.given_widths) given_labels.push_back(std::to_string(k));
  // Every round runs at load, timed where the costs choose among them: a kernel's first launch loads its module, and
  // the first request of a process waited for that (the 27B's 2-bit file, plain decoding: 200 to 350 ms of its first
  // rounds).  Their scratch sequence leaves the device the reserve the memory plan keeps (checked after this): those
  // modules and the driver's other allocations need room.
  scratch_keep_ = scratch_short_ = 0;
  calib_pass_ms_ = 0;
  calib_pass_rows_ = static_cast<int>(prompt.size());
  if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0 && mi.total)
    scratch_keep_ = std::max<uint64_t>(plan::effective_device_reserve(mi.total, os::gpu_memory_paged(),
                                                                      opt_.vram_reserve, device_.reserve_floor),
                                       mi.reserve_floor);
  lookup_ms_.clear();
  if (plans_.widths.size() > 1 || !plans_.given.empty()) {
    // Where a drafter's state follows its own rounds only (DV's canvas: its warm-up among the rounds), the controller
    // enters and leaves it by the rounds' costs at the context they run at: every round timed
    // twice, the faster kept, and again after a longer context.  Other models' rounds are timed once at the prompt's
    // context, the costs their choice was measured with: timed so too, Qwen3.5-4B NVFP4's (plain decoding and MTP 1 to
    // 7) took 3.8 s of a 5.6 s load instead of 1.2 of 3.1, the costs at 1024 tokens within 0.4 ms of those at 64.
    bool restarting = false;
    for (size_t i = 0; i < plans_.widths.size(); ++i)
      restarting = restarting || (plans_.drafters[i] >= 0 && plans_.widths[i] == 0);
    std::vector<spec::TimedGroup> groups = {
        {&plans_.rounds, &labels, "round", &round_ms_, restarting ? 2 : 1, &round_timed_}};
    if (!plans_.given.empty()) groups.push_back({&plans_.given, &given_labels, "lookup round", &lookup_ms_});
    if (const int rc = spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, prompt, groups, opt_.verbose,
                                         plain_round(), scratch_keep_, &scratch_short_, &calib_pass_ms_))
      return round_refused(rc, err);
    round_ms_at_ = static_cast<int>(prompt.size());
    // And after a longer context: a round's attention reads every key, the more the more rows it has (DV's 32 verify
    // rows and 32 canvas rows a round of 31).  Its cost per token of context past the first.
    const int longer = restarting ? long_calibration(opt_.max_ctx, prefill_align_) : 0;
    if (longer > round_ms_at_ && !prompt.empty()) {
      std::vector<int32_t> context;  // the prompt repeated, its last copy whole: both timings draft after its end
      context.reserve(static_cast<size_t>(longer) + prompt.size());
      while (static_cast<int>(context.size()) < longer) context.insert(context.end(), prompt.begin(), prompt.end());
      context.erase(context.begin(), context.end() - longer);
      const std::string what = "round at " + std::to_string(longer) + " tokens";
      std::vector<bool> timed_again;  // the last time_at's rounds that were timed
      auto time_at = [&](const std::vector<int32_t>& tokens, const std::string& label) {
        std::vector<double> ms;
        spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, tokens,
                          {{&plans_.rounds, &labels, label.c_str(), &ms, 2, &timed_again}}, opt_.verbose, SIZE_MAX,
                          scratch_keep_);
        return ms;
      };
      std::vector<double> at = time_at(context, what);
      // Timings another program's work disturbed would steer the choice for the engine's life (a busy CPU delays a
      // round's launch or its wait now and then, by a round's time or more: plain decoding once timed 14.6 ms at 1024
      // tokens against 4.4 at 64): timed again, twice at most, the faster of each timing kept, until they are what a
      // device takes (spec::costs_plausible); else said, the output the same either way.
      size_t plain = plans_.widths.size();
      for (size_t i = 0; i < plans_.widths.size(); ++i)
        if (plans_.widths[i] == 0 && plans_.drafters[i] < 0) plain = i;
      bool plausible = plain == plans_.widths.size() || spec::costs_plausible(round_ms_, at, plain);
      for (int again = 0; again < 2 && !plausible; ++again) {
        // A timing that failed again is no measurement (time_rounds' 1.0): the round keeps the one it has.
        const std::vector<double> near = time_at(prompt, "round (again)");
        const std::vector<bool> near_timed = timed_again;
        const std::vector<double> far = time_at(context, what + " (again)");
        for (size_t i = 0; i < at.size(); ++i) {
          if (near_timed[i]) round_ms_[i] = round_timed_[i] ? std::min(round_ms_[i], near[i]) : near[i];
          round_timed_[i] = round_timed_[i] || near_timed[i];
          if (timed_again[i]) at[i] = std::min(at[i], far[i]);
        }
        plausible = spec::costs_plausible(round_ms_, at, plain);
      }
      if (!plausible)
        log::warn("flyx: the rounds' costs timed at load disagree with each other (another program busy on this "
                  "machine?): rounds may be chosen where they do not pay; the output is the same");
      for (size_t i = 0; i < at.size(); ++i)
        round_ms_per_token_[i] = std::max(0.0, (at[i] - round_ms_[i]) / (longer - round_ms_at_));
      round_ms_again_at_ = longer;
    }
  } else if (const int rc = spec::warm_rounds(api_, bm_, plans_.prefill, prefill_chunk_, plans_.rounds, prompt,
                                              plain_round(), scratch_keep_, &scratch_short_, &calib_pass_ms_)) {
    return round_refused(rc, err);
  }
  // The costs the controller chooses by from here: these timings, then what the rounds read teach (RoundCosts),
  // where they choose (one plan and no lookup: nothing timed, nothing to learn).  A drafter's wider chain costs no
  // less than its next narrower one; so does a lookup round of more drafts (given_widths ascend).
  costs_chosen_ = plans_.widths.size() > 1 || !plans_.given.empty();
  std::vector<int> narrower(plans_.widths.size(), -1), lookup_narrower(lookup_ms_.size(), -1);
  for (size_t i = 0; i < plans_.widths.size(); ++i) {
    const int d = plans_.drafters[i];
    if (d < 0 || plans_.drafter_trees[i]) continue;
    for (size_t j = 0; j < plans_.widths.size(); ++j)
      if (plans_.drafters[j] == d && !plans_.drafter_trees[j] && plans_.widths[j] < plans_.widths[i] &&
          (narrower[i] < 0 || plans_.widths[j] > plans_.widths[size_t(narrower[i])]))
        narrower[i] = int(j);
  }
  for (size_t k = 1; k < lookup_narrower.size(); ++k) lookup_narrower[k] = int(k - 1);
  round_costs_.reset(round_ms_, &round_ms_per_token_, round_ms_at_, &narrower);
  lookup_costs_.reset(lookup_ms_, nullptr, round_ms_at_, &lookup_narrower);
  *t_rounds = os::now_ms();
  return true;
}

bool Engine::lower_and_time(std::string* err) {
  for (;;) {
    const double t0 = os::now_ms();
    double t_plans = 0, t_rounds = 0;
    if (build_and_calibrate_plans(&t_plans, &t_rounds, err)) {
      lower_ms_ += t_plans - t0;
      timed_ms_ += t_rounds - t_plans;
      return true;
    }
    lower_ms_ += os::now_ms() - t0;
    if (!plans_.oom) return false;
    if (!give_back()) {  // out of GPU memory with nothing left to give back: what would make room (as the budget's)
      flyx_memory_info mi{};
      const bool has_others =
          api_->memory && api_->memory(bm_, &mi) == 0 && mi.total > 0 && plan::closable(plan::held_of(mi));
      *err += ". " + plan::oom_fix_advice(has_others, model_->drafters() > 0);
      return false;
    }
  }
}

// Passes of 4096 rows where the weights leave the device 16 GB or more, 2048 from 8 GB, else 1024: the K/V and the
// passes' buffers (about 1.5 GB for the 27B at 4096 rows) still fit beside them, and a prompt's rows take fewer
// passes, each reading every weight once and each a prefix checkpoint for the server.  An RTX PRO 6000 (96 GB),
// QUASAR's NVFP4 27B through the server: a 3.6K-token prompt 350-390 -> 295 ms.  The same bits at any pass length
// (numerics.md: K).
int Engine::auto_prefill_chunk() const {
  flyx_memory_info info{};
  if (!api_->memory || api_->memory(bm_, &info) != 0 || info.total == 0) return 1024;
  const double free_gb = double(info.free) / 1e9;
  return free_gb >= 16 ? 4096 : free_gb >= 8 ? 2048 : 1024;
}

// Spend only the room left after placing the experts, K/V and the sessions the load planned, on passes of at most
// `most_rows`.
bool Engine::widen_prefill(const plan::KvTiers& tiers, int session_limit, int& retry_rows, int most_rows) {
  flyx_seq_size before{};
  if (!budget_.workspace.bytes() || api_->seq_size(bm_, &budget_.layout, &before) != 0 || !before.device) return true;
  auto host = tiers;
  if (host.ram == 0) host.ram = -1;  // Even an all-device K/V can have compulsory host checkpoints.
  const uint64_t host_room = plan::host_budget(host);
  uint64_t sessions = std::min<uint64_t>(session_limit > 0 ? session_limit : 2,
                                         budget_.sessions_room / before.device);
  if (before.host) sessions = std::min(sessions, host_room / before.host);
  if (!sessions) return true;
  const uint64_t spare = budget_.sessions_room - sessions * before.device;
  // Use the same upper bound as the automatic pass size, in whole passes of the load's own size: prefill_end joins
  // them, so a prompt's passes still end where the load's do (the same bits, numerics.md: K), and the width follows
  // the spare room a pass at a time rather than by halving (halving made the first token 10-11% slower between
  // neighbouring splits, NVFP4 at 84 and 86 experts per layer).  The workspace is taken to grow with the rows (its
  // fixed part too, which errs toward narrower), then the actual workspace and sequence bills are verified with the
  // unchanged layout; a refusal (a reload) retries a quarter narrower, a whole pass at least: halving there left NVFP4
  // at 85 experts with 2,048-row passes where 3,072 fit (its first token 12% slower than at 84 or 86 experts).
  const int base = prefill_chunk_;
  const int most = std::min(opt_.max_ctx, retry_rows ? retry_rows : most_rows) / base;
  const double fits = 1.0 + double(spare) / double(budget_.workspace.bytes());
  const int rows = base * std::max(1, int(std::min<double>(most, fits)));
  if (rows <= base) return true;
  retry_rows = std::max(base, rows - std::max(base, rows / 4 / base * base));
  workspace_at_[base] = budget_.workspace.bytes();
  flyx_plan* wide = nullptr;
  if (plan::lower_prefill(api_, bm_, *model_, rows, &wide) != 0) return false;
  if (!plan::refit_workspace(api_, bm_, tiers, sessions, host_room, &ledger_, &budget_)) {
    api_->plan_free(wide);
    return false;
  }
  api_->plan_free(plans_.prefill);
  plans_.prefill = wide;
  unmerged_chunk_ = prefill_chunk_;
  prefill_chunk_ = rows;
  workspace_at_[rows] = budget_.workspace.bytes();
  return true;
}

int Engine::prefill_end(int pos, int tokens, int next_cut, int most) const {
  const int start = pos / prefill_align_ * prefill_align_;
  const int limit = start + std::min(most > 0 ? std::min(most, prefill_chunk_) : prefill_chunk_, tokens - start);
  if (!unmerged_chunk_) return limit;
  int end = start + std::min(unmerged_chunk_, tokens - start);
  // Class K covers passes longer than a round. Preserve each original short tail, including
  // one created by a checkpoint or a reused prefix. Only the last joined pass can contain a cut.
  while (end - pos > FLYX_MAX_ROWS && end < limit && end < next_cut) {
    const int next = end + std::min(unmerged_chunk_, tokens - end);
    if (next > limit || std::min(next, next_cut) - end <= FLYX_MAX_ROWS) break;
    end = next;
  }
  return end;
}

bool Engine::give_back() {
  const uint64_t freed = api_->trim ? api_->trim(bm_, 1) : 0;
  given_back_ += freed;
  if (freed) plans_.free(api_);
  return freed > 0;
}

bool Engine::plan_memory(plan::KvTiers* tiers, int session_limit, int* asked_ctx, std::string* err) {
  // Whether most of the matrices' values are BF16 (what the budget suggests when a session does not fit).
  double bf16 = 0, all = 0;
  for (int i = 0; i < model_->desc().n_weights; ++i) {
    const flyx_tensor_view* t = model_->desc().weights[i].t;
    if (!t || t->ndim != 2) continue;
    const double n = double(t->shape[0]) * double(t->shape[1]);
    all += n;
    if (t->dtype == FLYX_DT_BF16) bf16 += n;
  }
  if (plans_.refused_drafter >= 0)
    log::warn("flyx: drafter %s: the backend does not run its rounds (%s); decoding as without it (plain "
              "decoding%s)",
              model_->drafter_name(plans_.refused_drafter), plans_.refused.c_str(),
              plans_.given.empty() ? "" : " and lookup rounds");
  else if (!plans_.refused.empty())
    log::warn("flyx: drafter %s: rounds of %d drafts at most (the backend does not run the others: %s)",
              drafter_.c_str(), plans_.widest(), plans_.refused.c_str());
  if (opt_.ctx_max) opt_.max_ctx = model_->trained_ctx() > 0 ? model_->trained_ctx() : kCtxMaxUnnamed;
  *asked_ctx = opt_.max_ctx;
  // A file that drafts trees already locked AUTO to exact attention before preflight.
  const bool trees =
      std::find(plans_.drafter_trees.begin(), plans_.drafter_trees.end(), true) != plans_.drafter_trees.end();
  if (trees && tiers->method != FLYX_KV_READ_ALL)
    return *err = drafter_ + ": strata attention reads chains of drafts only", false;
  // The model file's pages the load read are cached, not used: on Windows they count as available only once the
  // process lets go of them, and the host memory K/V may take is measured next.
  os::release_working_set();
  auto current_floor = [&]() -> uint64_t {
    uint64_t f = device_.reserve_floor;
    if (api_ && api_->memory && bm_) {
      flyx_memory_info mi{};
      if (api_->memory(bm_, &mi) == 0) f = std::max(f, mi.reserve_floor);
    }
    return f;
  };
  device_.reserve_floor = current_floor();
  tiers->gpu = opt_.kv_gpu;
  tiers->ram = opt_.kv_ram;
  tiers->copy_gpu = opt_.kv_copy_gpu;
  tiers->reserved = opt_.host_reserved;
  tiers->vram_reserve = opt_.vram_reserve;
  tiers->min_vram_reserve = device_.reserve_floor;
  tiers->ram_reserve = opt_.ram_reserve;
  tiers->gpu_paged = os::gpu_memory_paged();
  // --ctx max: the longest the GPU and host memory hold, or with no host memory for K/V the longest the GPU holds.
  const int min_ctx = opt_.ctx_max ? 1024 : opt_.ctx_given ? 0 : kMinFittedCtx;
  // Not even one session fits (in any layout account() takes, its K/V in host memory or its context shrunk
  // included): one step of what the backend keeps for speed, and the budget again.  Only when nothing is left to give
  // is it an error.  The K/V of the context asked for comes before the copies only the target's rounds read to run
  // faster (flyx_memory_info::speed) too: where a session of it fits on the GPU without them, they go, a step at a
  // time, rather than its positions past what fits beside them to host memory, read over the bus every step.  With
  // the copies first, a tenth of a GB other programs held or let go of at load decided where the K/V went: Qwen3.5-4B
  // NVFP4 at 40960 tokens on an RTX 5060 Ti, with 0.1 GB more free, kept its certified head (0.64 GB) and 6144
  // positions on the GPU and decoded a 35K-token prompt at 41 tok/s, against 82 with the head given back and every
  // position there (the head alone: 127 against 106 tok/s on short prompts).  An explicit --kv-gpu keeps the copies.
  // So do the low-bit copies of a long context: one in host memory crosses the bus whole every round past the switch
  // (Inkling-2-Mini at 1M positions: 604 MB a layer, 22 ms on PCIe 4 x16), where those copies save a part of a
  // millisecond; where their room keeps one more of them on the GPU, they go (plan::speed_frees_copies).
  const int asked = opt_.max_ctx;
  auto speed_in_the_way = [&] {
    flyx_memory_info mi{};
    if (tiers->gpu >= 0 || ledger_.budget() == 0 || !api_->memory || api_->memory(bm_, &mi) != 0 || mi.speed == 0)
      return false;
    if (budget_.whole_bytes > budget_.sessions_room && budget_.whole_bytes - budget_.sessions_room <= mi.speed)
      return true;
    const int bits = budget_.layout.method_arg ? budget_.layout.method_arg : 2;
    const uint64_t copy_round = plan::copy_position_bytes(model_->desc(), bits) * uint64_t(budget_.layout.max_ctx);
    return plan::speed_frees_copies(api_, bm_, *tiers, budget_, mi.speed, copy_round);
  };
  for (;;) {
    for (;;) {
      tiers->strata_from = FLYX_STRATA_INHERIT;  // placed with the open's switch; frozen once it is placed
      const bool placed = plan::account(api_, bm_, model_->drafters() > 0, 2 * bf16 > all, &opt_.max_ctx, min_ctx,
                                        *tiers, &ledger_, &budget_, err, opt_.ctx_max);
      if (placed && !speed_in_the_way()) break;
      const std::string why = *err;
      if (!give_back()) {
        if (placed) break;
        *err = why;
        if (given_back_) *err += " (" + gb(given_back_) + " the backend kept for speed already given back)";
        return false;
      }
      opt_.max_ctx = asked;  // account() may have fitted a shorter one
      if (!lower_and_time(err)) {
        budget_.oom = plans_.oom;
        return false;
      }
      const uint64_t f = current_floor();
      if (f > tiers->min_vram_reserve) device_.reserve_floor = tiers->min_vram_reserve = f;
    }
    // One switch for the load before any second session (which places at it), short session or public session.
    std::string strata_dir;
    const flyx_strata_request measure = strata_request(&strata_dir);
    const double freeze_t0 = os::now_ms();
    plan::freeze_auto_switch(api_, bm_, tiers, &budget_, &measure, &ledger_, session_limit);
    // The load's probe time, every pass and reopen of it; the kernels' first launches (warm_ms) apart, a cost the
    // backend pays once and not measurement.
    const double warm = budget_.switch_measured ? std::max(0.0, budget_.switch_report.warm_ms) : 0.0;
    strata_spent_ms_ += std::max(0.0, os::now_ms() - freeze_t0 - warm);
    if (session_limit != 1) plan::fit_second_session(api_, bm_, *tiers, ledger_, &budget_, session_limit == 0);
    tiers->strata_from = budget_.layout.strata_from;  // the pair's, where fit_second_session placed one
    const uint64_t f = current_floor();
    if (f <= tiers->min_vram_reserve) break;
    // Backend's reserve floor grew lazily (e.g., CUDA VMM fell back to paged allocation); replan with the new floor,
    // for the context asked for.
    device_.reserve_floor = tiers->min_vram_reserve = f;
    opt_.max_ctx = asked;
  }
  if (given_back_)
    log::info("flyx: %s of GPU memory the backend kept only for speed given back so that a session fits (the same "
              "output, a little slower; -v says what)", gb(given_back_).c_str());
  return true;
}

flyx_strata_request Engine::strata_request(std::string* dir) const {
  flyx_strata_request r{};
  r.round_at = round_ms_at_;
  r.plan_id = files_id_;
  r.spent_ms = strata_spent_ms_;
  // Plain decoding's round and a drafter's widest chain (the most rows its verify rounds take), as timed at load; none
  // timed (one plan, no lookup: nothing chooses among them) leaves the backend nothing to price the switch against.
  size_t plain = plans_.widths.size(), wide = plans_.widths.size();
  for (size_t i = 0; i < plans_.widths.size(); ++i) {
    if (plans_.widths[i] == 0 && plans_.drafters[i] < 0) plain = i;
    else if (plans_.drafters[i] >= 0 && !plans_.drafter_trees[i] && plans_.widths[i] > 0 &&
             plans_.widths[i] + 1 <= FLYX_MAX_ROWS && (wide == plans_.widths.size() || plans_.widths[i] > plans_.widths[wide]))
      wide = i;
  }
  const auto timed = [&](size_t i) {
    return costs_chosen_ && i < round_ms_.size() && i < round_timed_.size() && round_timed_[i] ? round_ms_[i] : 0.0;
  };
  if (plain < plans_.widths.size()) {
    r.rows[r.n_widths] = 1;
    r.round_ms[r.n_widths++] = timed(plain);
    if (wide < plans_.widths.size()) {
      r.rows[r.n_widths] = plans_.widths[wide] + 1;
      r.round_ms[r.n_widths++] = timed(wide);
    }
  }
  *dir = os::strata_profile_dir();
  r.cache_dir = dir->c_str();
  return r;
}

void Engine::log_memory_plan(int asked_ctx) const {
  if (flyx_seq_size size{};
      budget_.layout.method != FLYX_KV_READ_ALL && api_->seq_size(bm_, &budget_.layout, &size) == 0) {
    // The load's switch, frozen (plan::freeze_auto_switch), and where it came from.
    const std::string why = budget_.switch_note.empty() ? "" : " (the switch: " + budget_.switch_note + ")";
    if (budget_.layout.method == FLYX_KV_AUTO && size.strata_from < opt_.max_ctx) {
      const int bits = budget_.layout.method_arg ? budget_.layout.method_arg : 2;
      if (size.strata_from > 0)
        log::info("flyx: K/V read exactly up to %d tokens, then through a %d-bit copy, the positions each "
                  "token attends to most read exactly%s", size.strata_from, bits, why.c_str());
      else
        log::info("flyx: K/V read through a %d-bit copy, the positions each token attends to most read exactly%s",
                  bits, why.c_str());
    } else if (budget_.layout.method == FLYX_KV_AUTO && !why.empty()) {
      log::info("flyx: K/V read exactly at every position%s", why.c_str());
    }
    // The backend's preparation of its advice: what it measured or found, and the time the load spent on it.
    if (const flyx_strata_report& r = budget_.switch_report; budget_.switch_measured) {
      const char* source = r.source == FLYX_STRATA_MEASURED ? "measured"
                           : r.source == FLYX_STRATA_CACHED ? "profile cache"
                           : r.source == FLYX_STRATA_PINNED ? "explicit"
                                                            : "placement rule";
      const std::string at = size.strata_from < opt_.max_ctx ? std::to_string(size.strata_from) : "none";
      // The kernels' first launches apart: a one-time module load is not the probe's time.
      const double warm = std::clamp(r.warm_ms, 0.0, r.wall_ms);
      const std::string loaded =
          warm >= 0.5 ? ", its kernels loaded first in " + std::to_string(int(warm + 0.5)) + " ms" : "";
      log::info("flyx: AUTO switch %s (%s: %d depths in %.0f ms%s; %s)", at.c_str(), source, r.points,
                r.wall_ms - warm, loaded.c_str(), r.note);
    }
    if (budget_.layout.copy_host > 0 && size.copies > 0) {
      const int hosted = std::min(budget_.layout.copy_host, size.copies);
      log::info("flyx: the copy of %d of the %d layers in host memory", hosted, size.copies);
      // Each crosses the bus whole every round past the switch: its bytes grow with the conversation.
      const int bits = budget_.layout.method_arg ? budget_.layout.method_arg : 2;
      if (const uint64_t per = plan::copy_position_bytes(model_->desc(), bits); per > 0) {
        const uint64_t at_ctx = uint64_t(hosted) * per * uint64_t(opt_.max_ctx);
        log::info("flyx: a round past the switch copies them to the GPU: %s at %d tokens, %.2f MB for every 1,000 "
                  "tokens of the conversation", gb(at_ctx).c_str(), opt_.max_ctx,
                  double(uint64_t(hosted) * per) * 1000.0 / 1e6);
      }
    }
  }
  if (const int dev = budget_.layout.device_positions; dev == 0) {
    log::info("flyx: context %d tokens: K/V in host memory, read over the bus every step (%s of host memory "
              "a session with its checkpoints)",
              opt_.max_ctx, gb(budget_.session_host_bytes).c_str());
  } else if (dev < opt_.max_ctx) {
    log::info("flyx: context %d tokens: K/V of the first %d on the GPU, the rest in host memory, read over "
              "the bus once a conversation passes %d tokens (%s of host memory a session with its "
              "checkpoints)",
              opt_.max_ctx, dev, dev, gb(budget_.session_host_bytes).c_str());
  }
  // Positions read exactly past the GPU's part cross the bus every round, up to the switch (all of them without one).
  if (const int dev = budget_.layout.device_positions; dev < opt_.max_ctx) {
    if (flyx_seq_size sz{}; api_->seq_size(bm_, &budget_.layout, &sz) == 0 && sz.host_mapped > 0) {
      const bool exact = budget_.layout.method == FLYX_KV_READ_ALL;
      const int end = exact ? opt_.max_ctx : std::min(sz.strata_from, opt_.max_ctx);
      if (end > dev) {
        const uint64_t round = sz.host_mapped / uint64_t(opt_.max_ctx - dev) * uint64_t(end - dev);
        log::info("flyx: a round reads the K/V of positions %d to %d over the bus while it reads them exactly: about "
                  "%s a round at %d tokens", dev, end, gb(round).c_str(), end);
        // The bus is some 16 times slower than the GPU's memory (an RTX 5060 Ti's PCIe 5.0 x8: about 26 GB/s against
        // 448): a sixteenth of the weights over it makes a round twice as long as the weights alone make it.
        constexpr uint64_t kBusSlower = 16;
        if (const uint64_t weights = budget_.weights.bytes(); weights > 0 && round >= weights / kBusSlower) {
          if (exact)
            log::warn("flyx: that is %.0f%% of the %s of weights a round reads from the GPU: decoding past %d tokens "
                      "runs much slower (--kv-method auto reads the K/V past the GPU's part through a low-bit copy)",
                      100.0 * double(round) / double(weights), gb(weights).c_str(), dev);
          else
            log::warn("flyx: that is %.0f%% of the %s of weights a round reads from the GPU: decoding from %d to %d "
                      "tokens runs much slower than past %d (--backend-opt strata_from=N switches at N)",
                      100.0 * double(round) / double(weights), gb(weights).c_str(), dev, end, end);
        }
      }
    }
  }
  if (opt_.ctx_max && model_->trained_ctx() <= 0)
    log::info("flyx: --ctx max: the model's file names no context of its own; %d tokens at most",
              kCtxMaxUnnamed);
  if (opt_.ctx_max && opt_.max_ctx == asked_ctx)
    log::info("flyx: --ctx max: context %d tokens, the model's own", opt_.max_ctx);
  else if (opt_.ctx_max)
    log::info("flyx: --ctx max: context %d tokens, the longest %s (the model's own: %d)", opt_.max_ctx,
              budget_.layout.device_positions < opt_.max_ctx ? "the GPU and host memory hold" : "the GPU holds",
              asked_ctx);
  else if (opt_.max_ctx != asked_ctx)
    log::info("flyx: context %d tokens, the longest whose session fits in GPU memory (%d does not; --ctx "
              "sets it)", opt_.max_ctx, asked_ctx);
  if (budget_.auto_exact && budget_.layout.device_positions < opt_.max_ctx)  // auto kept exact
    log::info("flyx: --kv-method auto reads every position exactly here: with its copy %s; decoding past "
              "%d tokens reads the K/V past them over the bus every step (a shorter --ctx keeps the copy)",
              budget_.copy_note.c_str(), budget_.layout.device_positions);
  if (!budget_.tier_note.empty() && opt_.kv_ram != 0)
    log::info("flyx: K/V not in host memory: %s", budget_.tier_note.c_str());
  if (const std::string why = plan::ctx_limit_note(budget_); !why.empty()) {
    if (ctx_short()) log::warn("flyx: the context is short (%d tokens): %s", opt_.max_ctx, why.c_str());
    else log::info("flyx: %s", why.c_str());
  }
  if (opt_.verbose) log::info("flyx: memory: %s", memory_report().c_str());
}

bool Engine::load(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit) {
  if (load_impl(path, opt, err, session_limit)) return true;
  if (!joint_lowered_) return false;
  // The joint fit's split did not load (a host or device short of what the session needs beside the experts it moved
  // off the GPU): the load as without the joint fit, once.
  const std::string first = err ? *err : std::string();
  EngineOptions again = opt;
  again.backend_options = interfaces::backend_opt_strip(again.backend_options, "joint_fit");
  again.backend_options += std::string(again.backend_options.empty() ? "" : ",") + "joint_fit=off";
  log::warn("flyx: the joint fit's split did not load (%s); loading as without it", first.c_str());
  return load_impl(path, again, err, session_limit);
}

bool Engine::load_impl(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit) {
  opt_ = opt;
  joint_lowered_ = false;
  strata_spent_ms_ = 0;  // one probe budget for the whole load, its retries and reopens included
  load_adjustments_.clear();
  unmerged_chunk_ = prefill_cap_ = 0;
  active_draft_weights_.clear();
  apply_environment(&opt_);
  interfaces::VisionDeviceMode vdev = interfaces::VisionDeviceMode::kDisk;
  interfaces::VisionQuantMode vquant = interfaces::VisionQuantMode::kQ8;
  if (!interfaces::parse_vision_device(opt_.vision_device, &vdev, &opt_.vision_device, err)) return false;
  if (!interfaces::parse_vision_quant(opt_.vision_quant, &vquant, &opt_.vision_quant, err)) return false;
  if (opt_.vision_max_tokens < 0)
    return *err = "invalid --vision-max-tokens (must be >= 0)", false;
  if (!opt_.vision) opt_.mmproj_file.clear();
  plan::KvTiers tiers;
  if (!set_kv_method(opt_, &tiers, err)) return false;
  // The load's steps, for its report (verbose): file, tokenizer and chat, backend, model, open, plans, rounds, memory.
  double t[7] = {os::now_ms()};
  if (!file_.open(path, err, opt_.allow_path)) return false;
  std::vector<std::string> later_drafters;  // the file's other recommended drafters, tried for a longer context
  const bool recommended = apply_recommended(file_.header(), &opt_, &later_drafters);
  const std::string first_drafter = opt_.drafter;  // the file's first recommended drafter, when it recommends one
  std::string listed = first_drafter;  // the list as the file gives it ("dflash2+mtp"), for the load's report
  for (const std::string& d : later_drafters) listed += "+" + d;
  const bool a_list = !later_drafters.empty();
  for (const std::string& f : opt_.drafter_files)
    if (!file_.add(f, err, opt_.allow_path, ModelFile::CompanionRole::Drafter)) return false;
  if (!opt_.lora_file.empty() && !file_.add(opt_.lora_file, err, opt_.allow_path, ModelFile::CompanionRole::Lora))
    return false;
  if (opt_.vision && !opt_.mmproj_file.empty())
    if (!file_.add(opt_.mmproj_file, err, opt_.allow_path, ModelFile::CompanionRole::Projector)) return false;
  {  // The files' identity for the backend's records of measurements: names, sizes and times, no weight read.  Every
     // file mapped (a split GGUF's shards, a drafter directory's) and the paths given (a directory's config.json).
    std::vector<std::string> files = file_.mapped_paths();
    files.push_back(path);
    files.insert(files.end(), opt_.drafter_files.begin(), opt_.drafter_files.end());
    if (!opt_.lora_file.empty()) files.push_back(opt_.lora_file);
    for (size_t i = 0, n = files.size(); i < n; ++i)
      if (std::error_code ec; std::filesystem::is_directory(os::to_path(files[i]), ec))
        files.push_back(files[i] + "/config.json");
    std::string id;
    for (const std::string& f : files) {
      std::error_code ec;
      const auto size = std::filesystem::file_size(os::to_path(f), ec);
      const auto time = std::filesystem::last_write_time(os::to_path(f), ec);
      id += f + "|" + std::to_string(ec ? 0 : uint64_t(size)) + "|" +
            std::to_string(ec ? 0 : int64_t(time.time_since_epoch().count())) + ";";
    }
    files_id_ = 1469598103934665603ull;  // FNV-1a
    for (const char c : id) files_id_ = (files_id_ ^ uint8_t(c)) * 1099511628211ull;
  }
  const auto* ple = interfaces::ple_table(file_);
  ReadAhead ahead;
  if (!ple) ahead.start(file_);
  t[1] = os::now_ms();
  if (!tok_.load(file_, err)) return false;
  // Chat: a file without a usable template still runs raw prompts; a template
  // the caller gave must work.
  std::string chat_err;
  if (!chat_.load(file_, opt_.chat_template, &chat_err, opt_.chat_native)) {
    if (!opt_.chat_template.empty()) return *err = chat_err, false;
    if (opt_.verbose) log::warn("flyx: no chat: %s", chat_err.c_str());
  }
  t[2] = os::now_ms();
  // The device first: the inputs NVFP4 weights take depend on it.
  if (!load_backend(err)) return false;
  t[3] = os::now_ms();

  const int initial_max_ctx = opt_.max_ctx;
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
  // A recommended drafter the file does not open with (a file packed elsewhere): the next, else none.
  for (size_t i = 0; !model_ && recommended && i <= later_drafters.size(); ++i) {
    log::warn("flyx: the model file's recommended drafter %s does not open: %s", mo.drafter.c_str(), err->c_str());
    mo.drafter = opt_.drafter = i < later_drafters.size() ? later_drafters[i] : "none";
    model_ = interfaces::open_model(file_, mo, err);
    if (model_ && i < later_drafters.size())
      later_drafters.erase(later_drafters.begin(), later_drafters.begin() + i + 1);
    else if (model_) later_drafters.clear();
  }
  if (!model_) return false;
  if (const char* note = model_->load_note()) log::info("flyx: %s", note);
  const bool requested_trees = opt_.draft_trees;
  if (opt_.vision && !opt_.mmproj_file.empty() && !model_->vision())
    return *err = "--mmproj " + opt_.mmproj_file + ": file is not a supported vision projector (mmproj)", false;
  if (opt_.verbose && device_.fp4_inputs == 0 && opt_.activations.empty()) {
    int nvfp4 = 0;
    for (int i = 0; i < model_->desc().n_weights; ++i) {
      const flyx_tensor_view* w = model_->desc().weights[i].t;
      nvfp4 += w && (w->dtype == FLYX_DT_NVFP4 || w->dtype == FLYX_DT_GGML_NVFP4);
    }
    if (nvfp4)
      log::info("flyx: %d NVFP4 weights take bf16 inputs on this GPU (no FP4 tensor cores)", nvfp4);
  }
  eos_ = file_.eos_ids();
  model_max_new_ = file_.max_new_tokens();

  const bool orig_has_vision = model_->vision() != nullptr;
  const std::string orig_drafters_str = model_drafters_str(*model_);
  const bool gpu_paged = os::gpu_memory_paged();
  const uint64_t vram_floor = device_.reserve_floor;
  if (opt_.vram_reserve >= 0 && uint64_t(opt_.vram_reserve) < vram_floor) {
    log::info("flyx: --vram-reserve %s clamped to backend floor %s",
              gb(uint64_t(opt_.vram_reserve)).c_str(), gb(vram_floor).c_str());
  }
  auto device_reserve = [&](uint64_t total_vram) {
    return plan::effective_device_reserve(total_vram, gpu_paged, opt_.vram_reserve, vram_floor);
  };

  auto upsert_adj = [&](const std::string& kind, const std::string& from, const std::string& to,
                        const std::string& detail) {
    for (LoadAdjustment& a : load_adjustments_) {
      if (a.kind == kind) {
        a.to = to;
        a.detail = detail;
        return;
      }
    }
    load_adjustments_.push_back({kind, from, to, detail});
  };
  auto erase_adj = [&](const std::string& kind) {
    load_adjustments_.erase(
        std::remove_if(load_adjustments_.begin(), load_adjustments_.end(),
                       [&](const LoadAdjustment& a) { return a.kind == kind; }),
        load_adjustments_.end());
  };

  auto query_vram = [&](uint64_t* free_out, uint64_t* total_out) {
    *free_out = device_.mem_free;
    *total_out = device_.mem_total;
    flyx_device_stats ds{};
    if (device_stats(&ds) && ds.mem_total > 0) {
      *total_out = ds.mem_total;
      *free_out = ds.mem_total > ds.mem_used ? ds.mem_total - ds.mem_used : 0;
    }
  };

  int ple_placement = opt_.ple_placement;
  int auto_from = opt_.kv_gpu >= 0 && opt_.kv_ram != 0 ? opt_.kv_gpu : INT32_MAX;
  int resident_experts = opt_.gpu_experts, resident_layers = opt_.gpu_layers;
  for (auto [key, cap] : {std::pair{"gpu_experts", &resident_experts}, {"gpu_layers", &resident_layers}}) {
    const auto value = interfaces::backend_opt_get(clean_backend_opts, key);
    if (value.empty()) continue;
    int parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || parsed < 0)
      return *err = std::string("invalid GPU residency cap: ") + key, false;
    if (*cap < 0) *cap = parsed;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, key);
  }
  // joint_fit=auto|on|off (taken from the backend options, as gpu_experts is): whether the load fits expert residency
  // and the session's K/V together (core/plan/joint_fit.h).  auto (the default) and off: never, the load the elastic
  // fit's, whose placement freezes today's AUTO switch (so today's tokens); per-request plans serve a long request at
  // its boundary (core/exec/request_plans.cpp).  on: the joint fit, whose placement freezes another switch.
  bool joint_on = false;
  if (const auto mode = interfaces::backend_opt_get(clean_backend_opts, "joint_fit"); !mode.empty()) {
    if (mode == "on") joint_on = true;
    else if (mode == "off") joint_on = false;
    else if (mode != "auto") return *err = "invalid joint_fit: " + mode + " (auto, on or off)", false;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "joint_fit");
  }
  // cost_fit=on|off (a backend option, as joint_fit): where the opened load's cold experts run on the CPU path, whose
  // resident count no request boundary moves, the load takes the split and prompt pass rows a request of its context
  // runs fastest on, a short request's speed kept (core/plan/load_fit.h); one reopen at that split.  off (the default):
  // the elastic fit's.
  bool cost_fit_on = false;
  if (const auto mode = interfaces::backend_opt_get(clean_backend_opts, "cost_fit"); !mode.empty()) {
    if (mode == "on") cost_fit_on = true;
    else if (mode != "off") return *err = "invalid cost_fit: " + mode + " (on or off)", false;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "cost_fit");
  }
  // cost_fit_long=W (0 to 1): the cost fit's prior, the long request's weight against a chat's (plan::LoadFitGuard).
  double cost_long = plan::LoadFitGuard{}.long_weight;
  if (const auto w = interfaces::backend_opt_get(clean_backend_opts, "cost_fit_long"); !w.empty()) {
    char* end = nullptr;
    cost_long = std::strtod(w.c_str(), &end);
    if (!end || *end || !(cost_long >= 0 && cost_long <= 1))
      return *err = "invalid cost_fit_long: " + w + " (0 to 1)", false;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "cost_fit_long");
  }
  cost_rows_ = 0;
  // cost_switch=on|off (with cost_fit=on): the AUTO switch follows the split the cost fit chooses: each candidate's
  // where its session's exact K/V stops fitting the GPU (or earlier, where the load's measured attention reads the copy
  // faster), priced with it (exact attention below it, the copy past it: measure_attention), pinned (strata_from) for
  // the reopened load.  A drafter's load takes the switch plain decoding's would (the target alone, fitted first: one
  // switch, the same tokens).  off (the default): the switch the experts-first estimate freezes, as without the cost
  // fit (today's tokens).
  bool cost_switch_on = false;
  if (const auto mode = interfaces::backend_opt_get(clean_backend_opts, "cost_switch"); !mode.empty()) {
    if (mode == "on") cost_switch_on = true;
    else if (mode != "off") return *err = "invalid cost_switch: " + mode + " (on or off)", false;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "cost_switch");
  }
  // plan_switch=auto|on|off (a backend option, as joint_fit): per-request plans (core/exec/request_plans.cpp).  auto
  // and on: where they apply (mapped experts, no --gpu-experts or K/V tiers given); off: the load's plan throughout.
  bool plan_switch = true;
  if (const auto mode = interfaces::backend_opt_get(clean_backend_opts, "plan_switch"); !mode.empty()) {
    if (mode == "off") plan_switch = false;
    else if (mode != "auto" && mode != "on") return *err = "invalid plan_switch: " + mode + " (auto, on or off)", false;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "plan_switch");
  }
  const bool fit_experts = resident_experts < 0, fit_layers = resident_layers < 0;
  // The cold-expert path the backend picks for itself (expert_path auto, neither of the older expert_direct and
  // expert_hybrid given): beside a named drafter its pick must load (take_mapped_path, below).
  const bool cold_path_auto = [&] {
    const std::string path = interfaces::backend_opt_get(clean_backend_opts, "expert_path");
    return (path.empty() || path == "auto") && interfaces::backend_opt_get(clean_backend_opts, "expert_direct").empty() &&
           interfaces::backend_opt_get(clean_backend_opts, "expert_hybrid").empty();
  }();
  bool cold_path_mapped = false;  // the load gave auto's CPU path up for the GPU's bits, beside the named drafter
  auto make_open_options = [&]() {
    flyx_open_options oo{};
    oo.gpu_experts_plus_one = flyx_encode_cap(resident_experts);
    oo.gpu_layers_plus_one = flyx_encode_cap(resident_layers);
    oo.max_ctx = ple && opt_.ctx_max
                     ? (model_->trained_ctx() > 0 ? model_->trained_ctx() : kCtxMaxUnnamed)
                     : opt_.max_ctx;
    oo.verbose = opt_.verbose;
    oo.ple_placement = ple_placement;
    oo.ple_hot_bytes = opt_.ple_hot_bytes;
    const auto mem = os::system_memory();
    oo.ple_host_room =
        plan::ResidencyFitter::ple_host_room(mem.total, mem.available, opt_.host_reserved, opt_.ram_reserve);
    oo.lock_auto_from = tiers.method == FLYX_KV_AUTO;
    oo.auto_from = auto_from;
    oo.kv_fp8 = opt_.kv == FLYX_KV_FP8 ? 1 : 0;
    oo.options = clean_backend_opts.c_str();
    oo.vision_device = to_abi_vision_device(vdev);
    oo.vision_quant = to_abi_vision_quant(vquant);
    oo.draft_weights = to_abi_draft_weights(cur_dw);
    const resources::CoreLedger& cores = resources::CoreLedger::process();
    oo.cpu_cap = cores.cap();
    oo.cpu_brand = cores.brand().c_str();
    oo.cpu_quota_milli = cores.quota_milli();
    return oo;
  };

  // The joint fit's split for the target (core/plan/joint_fit.h), and the target's estimate there: plain decoding's
  // split, AUTO's switch and a drafter's start beside CPU experts.
  std::optional<int> joint_split;
  std::optional<flyx_load_estimate> joint_estimate;
  const int joint_ctx = opt_.ctx_max ? (model_->trained_ctx() > 0 ? model_->trained_ctx() : kCtxMaxUnnamed) : opt_.max_ctx;
  auto joint_host_room = [&] {
    const auto ram = os::system_memory();
    return plan::ResidencyFitter::host_room(ram.total, ram.available, opt_.host_reserved, opt_.ram_reserve);
  };
  // Of the splits `model`'s weights fit at (resident experts a layer, the other axis as asked), the one whose rounds of
  // `rows` rows move the fewest bytes over the link at the session's context, its K/V and low-bit copies placed beside
  // it as account() places them; nullopt where the model has no expert axis or no split fits.
  auto joint_fit_of = [&](const interfaces::Model& model, int rows, int method, int bits,
                          std::vector<plan::JointCandidate>* all) -> std::optional<std::pair<int, flyx_load_estimate>> {
    const uint64_t room = device_.mem_free - std::min(device_.mem_free, device_reserve(device_.mem_total));
    const auto oo = make_open_options();
    flyx_load_estimate whole{};
    if (api_->estimate_load(&model.desc(), &oo, device_.mem_free, device_.mem_total, &whole) != 0 ||
        whole.experts_per_layer <= 0 || !whole.target_kv_bytes_per_position)
      return std::nullopt;
    // The host memory the split's offloaded weights may take beside the session's exact K/V at the context (every
    // position of it, the most a session keeps there): a split that moves more weights to the host than that leaves
    // the session no room at a long context.
    const uint64_t room_host = joint_host_room();
    const uint64_t session_host = uint64_t(std::max(1, joint_ctx)) * whole.target_kv_bytes_per_position;
    const uint64_t host = room_host - std::min(room_host, session_host);
    auto estimate_at = [&](int experts) -> std::optional<flyx_load_estimate> {
      auto opts = make_open_options();
      opts.gpu_experts_plus_one = flyx_encode_cap(experts);  // every split asked by its count, whatever the load's now
      flyx_load_estimate est{};
      if (api_->estimate_load(&model.desc(), &opts, device_.mem_free, device_.mem_total, &est) != 0 ||
          est.offload_pinned_bytes > host || est.offload_pageable_bytes > host - est.offload_pinned_bytes)
        return std::nullopt;
      return est;
    };
    const plan::JointShape shape = joint_shape(model, whole, method, bits);
    if (shape.moe_visits == 0 || shape.experts <= 0) return std::nullopt;  // no routed experts a round reads
    plan::JointRequest req;
    req.ctx = joint_ctx;
    req.rows = rows;
    req.room = room;
    const auto best = plan::joint_fit(
        shape, req, 0, whole.experts_per_layer,
        [&](int n) -> std::optional<plan::JointWeights> {
          const auto e = estimate_at(n);
          if (!e) return std::nullopt;
          return plan::JointWeights{e->weights_bytes, e->min_runtime_bytes};
        },
        all);
    if (!best) return std::nullopt;
    const auto est = estimate_at(best->experts);
    if (!est) return std::nullopt;
    return std::pair{best->experts, *est};
  };
  // "N resident experts a layer (M fit): c copies on the GPU, h in host memory, D positions; a round's link bytes
  // at the three lengths, against the split with the most experts".
  auto joint_text = [&](const std::vector<plan::JointCandidate>& all, int chosen) {
    const plan::JointCandidate* most = nullptr;
    const plan::JointCandidate* at = nullptr;
    for (const auto& c : all) {
      if (c.fits && !most) most = &c;
      if (c.experts == chosen) at = &c;
    }
    if (!most || !at) return std::string();
    int lengths[3];
    plan::joint_lengths(joint_ctx, lengths);
    char s[512];
    std::snprintf(s, sizeof(s),
                  "%d resident experts a layer (%d fit): %d copies on the GPU, %d in host memory, %d positions; a "
                  "round's link bytes at %d / %d / %d tokens %.0f / %.0f / %.0f MB (at %d: %.0f / %.0f / %.0f MB)",
                  at->experts, most->experts, at->copies_gpu, at->copies_host, at->device_positions, lengths[0],
                  lengths[1], lengths[2], at->bytes[0] / 1e6, at->bytes[1] / 1e6, at->bytes[2] / 1e6, most->experts,
                  most->bytes[0] / 1e6, most->bytes[1] / 1e6, most->bytes[2] / 1e6);
    return std::string(s);
  };

  // Resolve target arithmetic from the same text-only, drafter-free description as plain decoding.
  // This is a metadata open. No device allocations or timing runs are needed to set the contract.
  {
    std::unique_ptr<interfaces::Model> plain;
    if (model_->drafters() || model_->vision()) {
      interfaces::ModelOptions base = mo;
      base.drafter = "none";
      base.speculative = false;
      base.vision = false;
      plain = interfaces::open_model(file_, base, err);
      if (!plain) return false;
    }
    const auto& target = plain ? *plain : *model_;
    uint64_t weights = 0;
    for (int i = 0; i < target.desc().n_weights; ++i)
      if (const auto* w = target.desc().weights[i].t) weights += w->nbytes;
    roomy_ = device_.mem_free >= weights && device_.mem_free - weights >= 32000000000ull;
    if (opt_.kv == FLYX_KV_DEFAULT)
      opt_.kv = roomy() || !target.kv_fp8_by_default() ? FLYX_KV_16 : FLYX_KV_FP8;
    if (target.file_drafts_trees() && tiers.method == FLYX_KV_AUTO) tiers.method = FLYX_KV_READ_ALL;
    // The target's joint split: plain decoding's rows, the target's weights (an explicit --gpu-experts keeps its own).
    if (joint_on && opt_.elastic_load && fit_experts && api_->estimate_load && device_.mem_total) {
      std::vector<plan::JointCandidate> all;
      if (const auto j = joint_fit_of(target, 1, tiers.method, tiers.method_arg, &all)) {
        joint_split = j->first;
        joint_estimate = j->second;
        if (opt_.verbose) log::info("flyx: joint fit for the target: %s", joint_text(all, j->first).c_str());
      }
    }
    if (tiers.method == FLYX_KV_AUTO) {
      tiers.allow_auto_exact = false;
      // The open's switch, every layout's until the load freezes one (plan::freeze_auto_switch): the exact target
      // K/V that fits beside the plain weights and runtime, as the estimate before ABI 60 counted it (its sliding
      // windows' K/V a position too).  account() places the session with it; the backend's advice for the placement
      // it then has is no later.  An explicit GPU cap or strata_from selects its own switch.  Of the target alone,
      // never a drafter's.
      if (opt_.kv_gpu < 0 && opt_.kv_ram != 0 && api_->estimate_load && device_.mem_total) {
        const auto oo = make_open_options();
        flyx_load_estimate base{};
        if (api_->estimate_load(&target.desc(), &oo, device_.mem_free, device_.mem_total, &base) == 0 &&
            base.target_kv_bytes_per_position) {
          // An elastic load fits its weights first: where every weight resident leaves no room, the room is the one
          // the target's own fit leaves (its split, as plain decoding's load fits it), not none: priced at every weight
          // resident, an offloaded model's switch would be 0 and every context read through the copy.
          const uint64_t device_room =
              device_.mem_free - std::min(device_.mem_free, device_reserve(device_.mem_total));
          if (joint_estimate) {
            base = *joint_estimate;  // the room the target's joint split leaves
          } else if (opt_.elastic_load && (fit_experts || fit_layers) &&
                     (base.min_runtime_bytes > device_room || base.weights_bytes > device_room - base.min_runtime_bytes)) {
            using Caps = plan::ResidencyFitter::Caps;
            const Caps limits{fit_experts ? base.experts_per_layer : 0, fit_layers ? base.dense_layers : 0};
            const Caps before{resident_experts < 0 ? base.experts_per_layer : resident_experts,
                              resident_layers < 0 ? base.dense_layers : resident_layers};
            auto at = [&](Caps trial) -> std::optional<flyx_load_estimate> {
              auto opts = make_open_options();
              if (trial[0] != before[0]) opts.gpu_experts_plus_one = flyx_encode_cap(trial[0]);
              if (trial[1] != before[1]) opts.gpu_layers_plus_one = flyx_encode_cap(trial[1]);
              flyx_load_estimate est{};
              if (api_->estimate_load(&target.desc(), &opts, device_.mem_free, device_.mem_total, &est) != 0 ||
                  est.min_runtime_bytes > device_room || est.weights_bytes > device_room - est.min_runtime_bytes)
                return std::nullopt;
              return est;
            };
            auto host_room = [&] {
              const auto ram = os::system_memory();
              return plan::ResidencyFitter::host_room(ram.total, ram.available, opt_.host_reserved, opt_.ram_reserve);
            };
            plan::ResidencyFitter target_fit;
            if (const auto cap = target_fit.fit_weights(before, limits, false, at, host_room, [] {}))
              if (const auto fitted = at(*cap)) base = *fitted;
          }
          uint64_t room = device_.mem_free;
          for (uint64_t held : {base.weights_bytes, base.min_runtime_bytes, device_reserve(device_.mem_total)})
            room -= std::min(room, held);
          const uint64_t position = base.target_kv_bytes_per_position + base.window_kv_bytes_per_position;
          auto_from = int(std::min<uint64_t>(INT32_MAX, room / position));
        }
      }
    }
  }

  auto query_estimate = [&](uint64_t free_vram, uint64_t total_vram, flyx_load_estimate* out) -> bool {
    *out = {};
    if (!api_->estimate_load) return false;
    const flyx_open_options oo = make_open_options();
    return api_->estimate_load(&model_->desc(), &oo, free_vram, total_vram, out) == 0;
  };

  if (orig_has_vision && vdev == interfaces::VisionDeviceMode::kAuto) {
    uint64_t free_vram = 0, total_vram = 0;
    query_vram(&free_vram, &total_vram);
    flyx_load_estimate est{};
    if (query_estimate(free_vram, total_vram, &est)) {
      if (est.vision_device == FLYX_VISION_DEV_GPU) {
        vdev = interfaces::VisionDeviceMode::kGpu;
        opt_.vision_device = "gpu";
      } else if (est.vision_device == FLYX_VISION_DEV_DISK) {
        vdev = interfaces::VisionDeviceMode::kDisk;
        opt_.vision_device = "disk";
      }
    }
  }

  // A drafter the caller named explicitly is never skipped: a load that cannot keep it
  // fails, as one without elastic loading does.  auto and all leave the drafters to the load.
  interfaces::DrafterMode asked_drafter = interfaces::DrafterMode::kAuto;
  // Not once the file's recommended drafters all failed to load and the load went on without one.
  bool drafter_named = interfaces::parse_drafter_mode(opt_.drafter, &asked_drafter) &&
                             asked_drafter != interfaces::DrafterMode::kAuto &&
                             asked_drafter != interfaces::DrafterMode::kAll &&
                             asked_drafter != interfaces::DrafterMode::kNone;

  // Ordered VRAM degradation ladder (each step preserves identical target output tokens):
  //   1) vision_device: gpu -> disk (frees 100% vision VRAM while keeping multimodal)
  //   2) draft_weights -> nvfp4 (when backend estimates meaningful VRAM savings >= 128 MiB and >= 10%)
  //   3) try the least expensive single-drafter alternative offered by the model
  //   4) drop remaining neural drafters, keeping zero-VRAM prompt lookup (or plain decoding if lookup is off)
  // Steps 3 and 4 only for drafters the load chose (drafter_named: none).
  auto step_down = [&](bool comfort_only, const flyx_load_estimate* est, uint64_t free_vram, uint64_t total_vram) -> bool {
    if (!comfort_only && orig_has_vision && vdev == interfaces::VisionDeviceMode::kGpu) {
      vdev = interfaces::VisionDeviceMode::kDisk;
      opt_.vision_device = "disk";
      upsert_adj("vision_device", "gpu", "disk", "Vision encoder moved from GPU to disk (0 VRAM; multimodal kept)");
      return true;
    }
    if (req_dw_valid && cur_dw != interfaces::DraftWeightsMode::kNvfp4 && est && meaningful_draft_savings(*est) &&
        (!comfort_only || req_dw == interfaces::DraftWeightsMode::kAuto)) {
      cur_dw = interfaces::DraftWeightsMode::kNvfp4;
      upsert_adj("draft_weights", interfaces::draft_weights_name(req_dw), "nvfp4", nvfp4_adjustment(*model_));
      return true;
    }
    if (comfort_only || drafter_named) return false;
    // Price the model's single-drafter alternatives before giving up speculation.
    std::unique_ptr<interfaces::Model> best;
    uint64_t best_bytes = UINT64_MAX;
    for (const auto& mode : model_->drafter_fallbacks()) {
      interfaces::ModelOptions subset = mo;
      subset.drafter = mode;
      std::string why;
      auto candidate = interfaces::open_model(file_, subset, &why);
      if (!candidate) continue;
      flyx_load_estimate estimate{};
      auto oo = make_open_options();
      if (req_dw == interfaces::DraftWeightsMode::kAuto) oo.draft_weights = FLYX_DRAFT_WEIGHTS_AUTO;
      uint64_t bytes = UINT64_MAX;
      if (api_->estimate_load &&
          api_->estimate_load(&candidate->desc(), &oo, free_vram, total_vram, &estimate) == 0)
        bytes = estimate.weights_bytes;
      if (!best || bytes < best_bytes) {
        best = std::move(candidate);
        best_bytes = bytes;
      }
    }
    if (best) {
      std::string skipped;
      for (int d = 0; d < model_->drafters(); ++d)
        if (std::string_view(model_->drafter_name(d)) != best->drafter_name(0))
          skipped += (skipped.empty() ? "" : "+") + std::string(model_->drafter_title(d));
      model_ = std::move(best);
      opt_.drafter = model_->drafter_name(0);
      if (req_dw == interfaces::DraftWeightsMode::kAuto) {
        erase_adj("draft_weights");
        cur_dw = req_dw;
      } else if (cur_dw == interfaces::DraftWeightsMode::kNvfp4) {
        upsert_adj("draft_weights", interfaces::draft_weights_name(req_dw), "nvfp4", nvfp4_adjustment(*model_));
      }
      upsert_adj("drafter", orig_drafters_str, opt_.drafter,
                 skipped + " drafter skipped due to tight VRAM; running with " + model_->drafter_title(0));
      return true;
    }
    if (model_->drafters() > 0) {
      interfaces::ModelOptions mo_none = mo;
      mo_none.drafter = "none";
      std::string none_err;
      if (auto plain_model = interfaces::open_model(file_, mo_none, &none_err)) {
        opt_.drafter = "none";
        model_ = std::move(plain_model);
        erase_adj("draft_weights");
        cur_dw = req_dw;
        const bool lookup_active = opt_.lookup && opt_.speculative;
        const std::string detail = "Speculative drafter (" + orig_drafters_str +
                                   ") skipped due to tight VRAM; " +
                                   (lookup_active ? "running with prompt lookup" : "running plain decoding");
        upsert_adj("drafter", orig_drafters_str, "none", detail);
        return true;
      }
    }
    return false;
  };

  // Past every other step, prefill passes of fewer rows (an automatic size only), down to kElasticMinPrefill: a
  // session's buffers are sized by them as the passes' own are, and a round's graphs are sized on such a session.
  // A prompt goes slower; its rows give a longer pass's bits but in a last pass of 16 rows or fewer, which computes
  // as a round (numerics.md: K).  So not beside a drafter the caller named: plain decoding, fitting with longer
  // passes, would give such a prompt other tokens, and a drafter never changes them (AGENTS.md rule 4); that load
  // fails with the reason, as one that cannot keep the drafter does.
  // Once plain decoding's split has failed beside a named drafter, the load still fails, but first finds the splits to
  // name: the one plain decoding loads at (the target alone, through the usual retries: Probe::plain) and then, from
  // there, the drafter's own (Probe::drafter), which both fit (--gpu-experts N).
  enum class Probe { none, plain, drafter };
  Probe probe = Probe::none;
  bool probe_split = false;  // probe == Probe::drafter: fit_weights may leave plain decoding's split
  int plain_loaded = -1;     // the split plain decoding loaded at (-1: every expert)
  std::unique_ptr<interfaces::Model> drafter_model;  // the model with its drafter, while the target loads alone
  struct ProbeState {
    int resident_layers, prefill_cap, ple_placement;
    interfaces::VisionDeviceMode vdev;
    std::string vision_device;
    std::vector<LoadAdjustment> adjustments;
  };
  std::optional<ProbeState> before_probe;
  // cost_switch beside a drafter (below): the model with its drafter while the target fits alone, and the fit's state
  // the drafter's load starts from.
  struct CostProbeState {
    int resident_experts, resident_layers, prefill_cap, ple_placement;
    interfaces::VisionDeviceMode vdev;
    std::string vision_device;
    std::vector<LoadAdjustment> adjustments;
  };
  std::unique_ptr<interfaces::Model> cost_drafted;
  std::optional<CostProbeState> cost_before;
  std::string cost_key;           // plain decoding's cost fit record (cost_switch): its key, "" where none is kept
  std::string cost_key_own;       // ... a drafter's or prompt lookup's own load's (its split and passes at that switch)
  bool cost_from_record = false;  // the load took its decision from the record: no fit, no check
  bool cost_own_hit = false;      // ... its own (a drafter's or prompt lookup's) decision
  bool kept_for_drafter = false;
  int passes_before_cut = 0;  // the passes' rows before the ladder first shortened them (0: not shortened)
  auto smaller_prefill = [&] {
    // Passes the cost fit priced stay: its split already gave the experts it judged them worth (shed more instead).
    if (opt_.prefill_chunk > 0 || cost_rows_ > 0) return false;
    // The size a pass then takes (a whole multiple of the alignment, as build_and_calibrate_plans makes it): a
    // retry only for fewer rows.
    const int cap = std::max(kElasticMinPrefill, prefill_chunk_ / 2);
    const int next = std::max(prefill_align_, cap / prefill_align_ * prefill_align_);
    if (next >= prefill_chunk_) return false;
    if (drafter_named && probe != Probe::plain && !cost_drafted)  // as plain decoding's load
      return kept_for_drafter = true, false;
    std::string from = std::to_string(prefill_chunk_);
    for (const LoadAdjustment& a : load_adjustments_)
      if (a.kind == "prefill_chunk") from = a.from;
    if (!passes_before_cut) passes_before_cut = prefill_chunk_;
    prefill_cap_ = next;
    const std::string to = std::to_string(next);
    upsert_adj("prefill_chunk", from, to,
               "Prefill passes of " + to + " rows instead of " + from + " (a slower prompt)");
    return true;
  };

  // Query the backend for physical sizes. A host-memory limit is checked after choosing the largest
  // feasible GPU partition, which also minimizes the amount we need to keep in RAM.
  plan::ResidencyFitter fitter;
  // The host memory a session keeps whatever the split (its checkpoints, at the shortest context this load accepts,
  // its K/V on the GPU), from the first attempt whose weights opened: the fit leaves it room beside the weights it
  // moves off the GPU, so it does not pick a split whose session then finds no host memory at the end of the load.
  uint64_t session_host_least = 0;
  // Where a split leaves cold experts to the CPU's own arithmetic (flyx_load_estimate::cpu_experts) the tokens depend
  // on the split, so beside a neural drafter the target keeps the split plain decoding fits from its own weights
  // (AGENTS.md rule 4, numerics.md), as it keeps plain decoding's K/V precision: the drafter fits beside it or goes
  // down its own ladder, and a load that names it fails, as one that cannot keep a named drafter does.
  std::optional<int> plain_experts;
  bool kept_split_for_drafter = false;
  // fits: the split the drafter loaded at, its own (-1: none found).
  auto split_for_drafter = [&](int fits) {
    const auto split = [](int n) {
      return n < 0 ? std::string("every expert resident") : std::to_string(n) + " resident experts per layer";
    };
    std::string s = " Beside --drafter " + opt_.drafter + ", the target keeps the split plain decoding loads at";
    if (probe == Probe::drafter)  // found by loading the target alone here: plain decoding's own load can differ
      s += ", " + split(plain_loaded) + " here (by this load's own attempts, which a load of plain decoding alone can "
           "settle elsewhere from, as free memory differs)";
    else if (probe == Probe::plain)  // plain decoding's own load failed: it names no split
      s += " (plain decoding does not load here either)";
    else
      s += " (" + split(plain_experts.value_or(-1)) + " by the load's estimate)";
    s += ": another split would leave other experts to the CPU, whose arithmetic makes the tokens depend on it.";
    if (fits >= 0)
      s += " --gpu-experts " + std::to_string(fits) + " fits both and gives both the same tokens.";
    else
      s += " --gpu-experts N gives both one split.";
    return s;
  };
  // Where the backend picked the CPU path itself (cold_path_auto) and a named drafter's load would fail on plain
  // decoding's split (above), the load takes a path whose tokens no split moves (the GPU's bits): the hybrid under the
  // q8 rounds (the owner's choice of 2026-11-30: of those the nearest to the CPU path's speed), or under the rounds the
  // options name, and the mapped path where those are the tensor cores' (mma: the hybrid hands no gate|up to the CPU
  // under them).  Plain decoding gives the same tokens with the same options (Gate 4 per path; the plan is
  // drafter-aware, RFC 3.8).  It starts over from the state the first attempt had.
  struct StartState {
    int resident_experts, resident_layers, prefill_cap, ple_placement;
    interfaces::VisionDeviceMode vdev;
    std::string vision_device;
    std::vector<LoadAdjustment> adjustments;
    interfaces::DraftWeightsMode dw;
  };
  std::optional<StartState> start;
  auto take_mapped_path = [&](const std::string& why) {
    if (!cold_path_auto || cold_path_mapped || !drafter_named || !start) return false;
    cold_path_mapped = true;
    if (probe == Probe::plain && drafter_model) model_ = std::move(drafter_model);
    resident_experts = start->resident_experts;
    resident_layers = start->resident_layers;
    prefill_cap_ = start->prefill_cap;
    ple_placement = start->ple_placement;
    vdev = start->vdev;
    opt_.vision_device = start->vision_device;
    load_adjustments_ = start->adjustments;
    cur_dw = start->dw;
    probe = Probe::none;
    probe_split = kept_for_drafter = kept_split_for_drafter = false;
    plain_loaded = -1;
    before_probe.reset();
    plain_experts.reset();
    fitter = plan::ResidencyFitter{};
    session_host_least = 0;
    const std::string rounds = interfaces::backend_opt_get(clean_backend_opts, "moe_nvfp4_rounds"),
                      vec = interfaces::backend_opt_get(clean_backend_opts, "moe_vec");
    const bool mma = rounds == "mma" || (rounds.empty() && vec == "0");
    const std::string path = mma ? "mapped" : "hybrid";
    const std::string extra =
        "expert_path=" + path + (mma || !rounds.empty() || !vec.empty() ? "" : ",moe_nvfp4_rounds=q8");
    clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + extra;
    upsert_adj("expert_path", "auto", path,
               "Cold experts on the " + path + " path (" + extra + ", the GPU's bits) beside --drafter " +
                   opt_.drafter + ": the CPU path would keep plain decoding's split, " + why +
                   " (plain decoding gives these tokens with " + extra + ")");
    log::info("flyx: %s beside --drafter %s, not auto's CPU path: plain decoding's split %s", extra.c_str(),
              opt_.drafter.c_str(), why.c_str());
    return true;
  };
  auto split_name = [](int n) {
    return n < 0 ? std::string("every expert resident") : std::to_string(n) + " resident experts per layer";
  };
  auto fit_weights = [&](const flyx_load_estimate& current, uint64_t free, uint64_t total, bool retry,
                         uint64_t shortfall) {
    auto host_room = [&] {
      const auto ram = os::system_memory();
      const uint64_t r =
          plan::ResidencyFitter::host_room(ram.total, ram.available, opt_.host_reserved, opt_.ram_reserve);
      return r == UINT64_MAX ? r : r - std::min(r, session_host_least);
    };
    auto reclaim = [&] {
      ahead.stop();
      file_.release_pages();
    };
    const uint64_t room = free - std::min(free, device_reserve(total));
    using Caps = plan::ResidencyFitter::Caps;
    const Caps limits{fit_experts ? current.experts_per_layer : 0, fit_layers ? current.dense_layers : 0};
    const Caps before{resident_experts < 0 ? current.experts_per_layer : resident_experts,
                      resident_layers < 0 ? current.dense_layers : resident_layers};
    auto estimate_at = [&](const interfaces::Model& model, Caps trial, const flyx_load_estimate& from,
                           uint64_t less) -> std::optional<flyx_load_estimate> {
      auto opts = make_open_options();
      if (trial[0] != before[0]) opts.gpu_experts_plus_one = flyx_encode_cap(trial[0]);
      if (trial[1] != before[1]) opts.gpu_layers_plus_one = flyx_encode_cap(trial[1]);
      flyx_load_estimate est{};
      if (api_->estimate_load(&model.desc(), &opts, free, total, &est) != 0 ||
          est.weights_bytes >= from.weights_bytes || from.weights_bytes - est.weights_bytes < less ||
          est.min_runtime_bytes > room || est.weights_bytes > room - est.min_runtime_bytes)
        return std::nullopt;
      return est;
    };
    const bool beside_drafter = fit_experts && model_->drafters() > 0 && !probe_split;
    if (beside_drafter && !plain_experts) {
      // Plain decoding's fit: the same model and options without a drafter, from the same free memory.
      plain_experts = before[0];
      interfaces::ModelOptions base = mo;
      base.drafter = "none";
      base.speculative = false;
      std::string why;
      if (auto plain = interfaces::open_model(file_, base, &why)) {
        const auto opts = make_open_options();
        flyx_load_estimate whole{};
        if (api_->estimate_load(&plain->desc(), &opts, free, total, &whole) == 0 &&
            (whole.min_runtime_bytes > room || whole.weights_bytes > room - whole.min_runtime_bytes)) {
          plan::ResidencyFitter target_only;
          const auto cap = target_only.fit_weights(
              before, limits, false, [&](Caps trial) { return estimate_at(*plain, trial, whole, 0); }, host_room,
              reclaim);
          if (cap) plain_experts = (*cap)[0];
        }
      }
    }
    auto probe = [&](Caps trial) -> std::optional<flyx_load_estimate> {
      auto est = estimate_at(*model_, trial, current, shortfall);
      if (est && beside_drafter && est->cpu_experts && trial[0] != *plain_experts) {
        kept_split_for_drafter = true;
        return std::nullopt;
      }
      return est;
    };
    auto cap = fitter.fit_weights(before, limits, retry && !shortfall, probe, host_room, reclaim);
    if (!cap) return false;
    if ((*cap)[0] != before[0]) {
      resident_experts = (*cap)[0];
      const auto n = std::to_string(resident_experts);
      upsert_adj("gpu_experts", "all", n,
                 n + " resident experts per layer on average, remaining weights in host memory");
    }
    if ((*cap)[1] != before[1]) {
      resident_layers = (*cap)[1];
      const auto n = std::to_string(resident_layers);
      upsert_adj("gpu_layers", "all", n,
                 n + " target layers resident on GPU, remaining linear weights streamed from RAM");
    }
    return true;
  };

  // Plain decoding's own load, the target alone, in the drafter's place (Probe::plain): the split it settles at here
  // and, from there, the drafter's own, which the failed load names.
  auto begin_plain_probe = [&] {
    interfaces::ModelOptions base = mo;
    base.drafter = "none";
    base.speculative = false;
    std::string why;
    auto plain = interfaces::open_model(file_, base, &why);
    if (!plain) return false;
    before_probe = ProbeState{resident_layers, prefill_cap_, ple_placement, vdev, opt_.vision_device, load_adjustments_};
    drafter_model = std::move(model_);
    model_ = std::move(plain);
    probe = Probe::plain;
    fitter = plan::ResidencyFitter{};  // retries as plain decoding's own load takes them
    session_host_least = 0;
    return true;
  };
  // What an attempt whose weights opened lacks for its plans and a session, measured on that open model.  Passes longer
  // than the least (kept for a named drafter, or the caller's size) are lowered again at the least prefill rows
  // (kElasticMinPrefill; no reload) and the session placed beside them, the passes' buffers at the rows that did not
  // fit taken as the least rows' workspace scaled to them (a pass's buffers grow with its rows; scaling the workspace's
  // fixed part too errs toward a few experts fewer, never too few bytes); passes at the least are measured as they are.
  // Where no session is placed (not even the reserve, or its fixed state), the deficit is the reserve's and the least a
  // session keeps on the GPU.  0: not known (the least rows do not lower).
  auto measure_shortfall = [&](plan::KvTiers at, int sessions) -> uint64_t {
    const int rows = prefill_chunk_, cap = prefill_cap_;
    const bool relower = rows > kElasticMinPrefill;
    std::string why;
    bool lowered_least = !relower && plans_.prefill != nullptr;  // at the least rows already: the plans as they are
    if (relower) {
      plans_.free(api_);
      prefill_cap_ = kElasticMinPrefill;
      lowered_least = lower_and_time(&why);
    }
    uint64_t need = 0;
    if (lowered_least) {
      flyx_memory_info mi{};
      const bool known = api_->memory && api_->memory(bm_, &mi) == 0 && mi.total;
      const uint64_t least = known ? mi.workspace : 0;
      int asked = 0;
      const bool placed = plan_memory(&at, sessions, &asked, &why);
      uint64_t session = placed ? 0 : budget_.ctx_need_more;
      if (!placed && !session && known && opt_.ctx_given && !opt_.ctx_max && api_->memory(bm_, &mi) == 0) {
        // Not even the reserve, or a session's fixed state, beside the weights and these passes (no context to cut):
        // the room the reserve and the least a session of the context asked for keeps on the GPU (its K/V and copies
        // in host memory) lack.  A context the load chooses (--ctx max, the default) is left to the load estimate's
        // own session, as before: sized for a 1,024-token session, Q2_K_XL at 8 GB free went to 90 experts and then
        // to a 1,024-token context (the plan's GPU-only fallback says no shortfall to trade for), where the
        // estimate's 82 experts hold all 1M of it.
        const flyx_seq_layout in_host{initial_max_ctx, 0, at.method, at.method_arg, INT32_MAX, FLYX_STRATA_INHERIT};
        flyx_seq_size s{};
        const uint64_t keep = std::max<uint64_t>(device_reserve(mi.total), mi.reserve_floor);
        if (api_->seq_size(bm_, &in_host, &s) == 0 && keep + s.device > mi.free) session = keep + s.device - mi.free;
      }
      if (least && (placed || session))
        need = session + (relower ? least / uint64_t(prefill_chunk_) * uint64_t(rows - prefill_chunk_) : 0);
    }
    if (relower) {
      plans_.free(api_);
      prefill_cap_ = cap;
      prefill_chunk_ = rows;
    }
    return need;
  };
  // Whether this load's splits leave cold experts to the CPU's own arithmetic (flyx_load_estimate::cpu_experts), where
  // the split changes the tokens: one expert fewer than every one, as the estimate prices it.
  auto cpu_path = [&] {
    flyx_load_estimate whole{}, fewer{};
    auto oo = make_open_options();
    if (api_->estimate_load(&model_->desc(), &oo, device_.mem_free, device_.mem_total, &whole) != 0 ||
        whole.experts_per_layer <= 0)
      return false;
    oo.gpu_experts_plus_one = flyx_encode_cap(whole.experts_per_layer - 1);
    return api_->estimate_load(&model_->desc(), &oo, device_.mem_free, device_.mem_total, &fewer) == 0 &&
           fewer.cpu_experts != 0;
  };
  int context_trades = 0;  // reopens at a smaller split for the context asked for (below)

  // The cost fit's pick on the opened model (core/plan/load_fit.h): the split, pass rows and (cost_switch) AUTO switch
  // of the candidate it chooses, experts -1 where the load's own stay.  `now` the estimate of the opened split, `at` the
  // tiers its session was placed with, `cut_from` the automatic pass rows the ladder shortened (0: none).  *check (when
  // given): what the plan the reopen places is priced against, the load's own (cost_check below).
  struct CostPick {
    int experts = -1, rows = 0, strata_from = -1;  // strata_from -1: the load's switch stays
  };
  struct CostCheck {
    plan::JointShape shape;
    plan::LinkModel link;
    plan::LoadFitGuard guard;
    plan::LoadFitCandidate incumbent;
    int ctx = 0;
  };
  // A round's attention by depth, measured once a load (cost_switch, measure_attention), and plain decoding's round
  // timed where the load timed none (one plan): what the guard's measures are a share of.
  plan::AttentionCost cost_attention;
  bool cost_attention_tried = false;
  double cost_round_ms = 0;
  int cost_round_at = 0;
  auto cost_fit = [&](const flyx_load_estimate& now, uint64_t free, uint64_t total, const flyx_plan_facts& facts,
                      const plan::KvTiers& at, int resident, int cut_from, bool switch_follows,
                      CostCheck* check) -> CostPick {
    const CostPick keep;
    const int ctx = budget_.layout.max_ctx;
    const int have = resident < 0 ? now.experts_per_layer : resident;
    const uint64_t ws_now = budget_.workspace.bytes();
    plan::JointShape shape = joint_shape(*model_, now, budget_.layout.method, budget_.layout.method_arg);
    if (shape.moe_visits == 0 || shape.experts <= 0 || !ws_now || prefill_chunk_ <= 0 || ctx <= 0) return keep;
    // The placement's routing profile at a decoded token's rows to a wide pass's (uniform routing where none).
    if (api_->expert_cold_routes) {
      for (int r = 1; r <= 4096; r *= 2) {
        std::vector<double> t(size_t(shape.experts) + 1);
        const int n = api_->expert_cold_routes(bm_, r, t.data(), int(t.size()));
        if (n <= 0) {
          shape.cold_rows.clear();
          shape.cold_touched.clear();
          break;
        }
        t.resize(size_t(n));
        shape.cold_rows.push_back(r);
        shape.cold_touched.push_back(std::move(t));
      }
    }
    // The profile's routes against this load's own calibration rounds, logged: the decode profile the placement ranks
    // by can come from other text than a user's (Inkling-2-Mini NVFP4 at 262,144 on an RTX 5070 Ti: 10 cold pairs a
    // round measured at 110 experts against 6.8 the profile gave, 21.8 at 91 against 14.7; a wikitext chat three times
    // the town prompt's).  Not applied: the calibration's rounds are the load's (a drafter's or prompt lookup's add
    // their own), and the choice must be plain decoding's whatever else the load runs; the guard prices the routes at
    // uniform routing's too, the more of the two (load_fit.h).
    double route_scale = 1;
    if (facts.decode_pairs >= 1024 && !shape.cold_touched.empty() && shape.moe_visits > 0 && shape.topk > 0) {
      const auto& one = shape.cold_touched.front();  // a decoded token's (one row)
      const double predicted = one[size_t(std::clamp(have, 0, int(one.size()) - 1))] / (double(shape.moe_visits) * shape.topk);
      const double measured = double(facts.decode_cold) / double(facts.decode_pairs);
      if (predicted > 0) route_scale = std::clamp(measured / predicted, plan::kColdLeast, plan::kColdMost);
    }
    // The link at its measured copy rate; a decoded token's cold experts at the CPU's dot rate, priced as link bytes
    // (cold_cost: the link's rate over the dots'); a pass's own time from the calibration's warm pass, less its rows'
    // cold banks (the per-request plans' seed, plan_seed_link).
    plan::LinkModel link;
    if (double rate = 0; api_->host_copy_rate && api_->host_copy_rate(bm_, &rate) == 0 && rate > 0)
      link.bytes_per_ms = rate;
    else if (facts.link > 0)
      link.bytes_per_ms = facts.link / 1e3;
    if (link.bytes_per_ms <= 0) return keep;
    const double dot = facts.cpu_dot[facts.cpu_gpu_order ? 1 : 0];
    if (dot > 0) link.cold_cost = link.bytes_per_ms * 1e3 / dot;
    if (calib_pass_ms_ > 0 && calib_pass_rows_ > 0)
      link.pass_ms = std::max(0.0, calib_pass_ms_ - plan::round_cold_bytes(shape, calib_pass_rows_, have) /
                                                        link.bytes_per_ms);
    // Plain decoding's round, timed here (the same way whatever else the load times): the guard's measures are its
    // share.
    if (cost_round_ms <= 0) {
      const size_t i = plain_round();
      if (i < plans_.rounds.size()) {
        const std::vector<flyx_plan*> one{plans_.rounds[i]};
        const std::vector<std::string> label{"plain decoding (the cost fit's)"};
        std::vector<double> ms;
        std::vector<bool> timed;
        const std::vector<int32_t> prompt = calibration_prompt();
        if (spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, prompt,
                              {{&one, &label, "round", &ms, 2, &timed}}, opt_.verbose, 0, scratch_keep_) == 0 &&
            !timed.empty() && timed[0] && !ms.empty() && ms[0] > 0) {
          cost_round_ms = ms[0];
          cost_round_at = int(prompt.size());
        }
      }
    }
    // A round's attention by depth, exact and through the copy (the switch's price): from the timed round's depth, a
    // depth four times the last's, to the context's.
    if (switch_follows && !cost_attention_tried && api_->measure_attention) {
      cost_attention_tried = true;
      std::vector<int32_t> depths;
      for (int d = std::max(64, cost_round_at); d + FLYX_MAX_ROWS < ctx; d = d < 1024 ? 1024 : d * 4) depths.push_back(d);
      std::vector<flyx_attention_point> points(depths.size());
      const int got =
          depths.empty() ? 0 : api_->measure_attention(bm_, depths.data(), int(depths.size()), 0, points.data());
      for (int k = 0; k < got; ++k) {
        cost_attention.depths.push_back(points[size_t(k)].depth);
        cost_attention.exact_ms.push_back(points[size_t(k)].exact_ms);
        cost_attention.strata_ms.push_back(points[size_t(k)].strata_ms);
      }
      // The probe times one layer of each attention shape eagerly; a whole round through the copy takes more beside
      // it, as much as the host makes it (an RTX 5070 Ti's 4K request read exactly ran 1.9 ms a round faster on a
      // Ryzen 9 5900XT, 0.7 on a 9800X3D, 0.3 on a Ryzen 9 7900X, where the probe gives 0.1).  So plain decoding's
      // whole round is timed at a chat's depth (4,096 positions, the calibration prompt repeated; its own 41 where
      // that does not run) both ways, every key on the device, and the copy's prices move by the difference the probe
      // does not see there.
      const size_t i = plain_round();
      if (got >= 2 && cost_round_at > 0 && i < plans_.rounds.size() && api_->seq_new_in) {
        const std::vector<flyx_plan*> one{plans_.rounds[i]};
        const std::vector<int32_t> base = calibration_prompt();
        std::vector<int32_t> prompt;
        const int deep = std::min(4096, ctx / 2);
        while (!base.empty() && int(prompt.size()) < deep) prompt.insert(prompt.end(), base.begin(), base.end());
        if (int(prompt.size()) > deep) prompt.erase(prompt.begin(), prompt.end() - deep);
        double both[2] = {0, 0};
        for (int copy = 0; copy < 2; ++copy) {
          const flyx_seq_layout l{0, INT32_MAX, FLYX_KV_AUTO, budget_.layout.method_arg, 0,
                                  copy ? FLYX_STRATA_AT_ZERO : INT32_MAX};
          const std::vector<std::string> label{copy ? "plain decoding through the copy (the cost fit's)"
                                                    : "plain decoding read exactly (the cost fit's)"};
          std::vector<double> ms;
          std::vector<bool> timed;
          if (spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, prompt,
                                {{&one, &label, "round", &ms, 2, &timed}}, opt_.verbose, 0, scratch_keep_, nullptr,
                                nullptr, &l) == 0 &&
              !timed.empty() && timed[0] && !ms.empty())
            both[copy] = ms[0];
        }
        if ((both[0] <= 0 || both[1] <= 0) && prompt.size() > base.size()) {  // no room for the deeper one
          prompt = base;
          for (int copy = 0; copy < 2; ++copy) {
            const flyx_seq_layout l{0, INT32_MAX, FLYX_KV_AUTO, budget_.layout.method_arg, 0,
                                    copy ? FLYX_STRATA_AT_ZERO : INT32_MAX};
            const std::vector<std::string> label{"plain decoding (the cost fit's, short)"};
            std::vector<double> ms;
            std::vector<bool> timed;
            both[copy] = spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, prompt,
                                           {{&one, &label, "round", &ms, 2, &timed}}, opt_.verbose, 0, scratch_keep_,
                                           nullptr, nullptr, &l) == 0 && !timed.empty() && timed[0] && !ms.empty()
                             ? ms[0]
                             : 0;
          }
        }
        if (both[0] > 0 && both[1] > 0) {
          const int timed_at = int(prompt.size());
          const double unseen =
              (both[1] - both[0]) - (cost_attention.at(timed_at, true) - cost_attention.at(timed_at, false));
          for (double& v : cost_attention.strata_ms) v = std::max(0.0, v + unseen);
          log::info("flyx: cost fit: plain decoding's round at %d positions %.2f ms read exactly, %.2f ms through the "
                    "copy (%+.2f ms beside the probe's)", timed_at, both[0], both[1], unseen);
        }
      }
      std::string text;
      for (size_t k = 0; k < cost_attention.depths.size(); ++k) {
        char s[96];
        std::snprintf(s, sizeof(s), "%s%d: %.2f / %.2f", k ? ", " : "", cost_attention.depths[k],
                      cost_attention.exact_ms[k], cost_attention.strata_ms[k]);
        text += s;
      }
      log::info("flyx: cost fit: a round's attention exact / through the copy (ms, by depth): %s",
                got > 0 ? text.c_str() : "not measured");
    }
    const int copy_from = cost_attention.copy_pays_from();
    // A candidate's switch where it follows the split: where its session's exact K/V stops fitting the GPU, no later
    // than where the copy reads faster (as measured).
    auto switch_of = [&](const plan::PlanPoint& p) { return std::min({p.device_positions, copy_from, ctx}); };
    // A split's device and host bytes (the backend's estimate), and the session each candidate leaves room for: the
    // sessions' room the load has, moved by the weights the split gives back or takes and by the passes' buffers
    // (taken to grow with their rows, the fixed part too: it errs toward narrower), placed as account() places it at
    // the switch this load froze.
    std::map<int, std::pair<uint64_t, uint64_t>> held;
    auto weights_at = [&](int n) -> const std::pair<uint64_t, uint64_t>* {
      if (auto it = held.find(n); it != held.end()) return &it->second;
      auto opts = make_open_options();
      opts.gpu_experts_plus_one = flyx_encode_cap(n);
      flyx_load_estimate e{};
      if (api_->estimate_load(&model_->desc(), &opts, free, total, &e) != 0) return nullptr;
      return &(held[n] = {e.weights_bytes, e.offload_pinned_bytes + e.offload_pageable_bytes});
    };
    const auto* now_w = weights_at(have);
    if (!now_w) return keep;
    const auto base_w = *now_w;
    auto place = [&](int n, int rows) {
      plan::LoadFitCandidate c;
      const auto* w = weights_at(n);
      if (!w) return c;
      const int64_t ws = int64_t(double(ws_now) * double(rows) / double(prefill_chunk_));
      const int64_t grows = int64_t(w->first) - int64_t(base_w.first) + ws - int64_t(ws_now);
      const int64_t room = int64_t(budget_.sessions_room) - grows;
      const uint64_t more_host = w->second > base_w.second ? w->second - base_w.second : 0;
      if (room <= 0 || more_host >= budget_.host_budget) return c;
      flyx_seq_layout l{};
      flyx_seq_size s{};
      if (!plan::place_in_room(api_, bm_, at, budget_, uint64_t(room), budget_.host_budget - more_host, &l, &s, ctx,
                               budget_.layout.strata_from))
        return c;
      c.point.experts = n;
      c.point.device_positions = std::min(l.device_positions, l.max_ctx);
      c.point.hosted = l.method == FLYX_KV_READ_ALL ? 0 : std::min(l.copy_host, s.copies);
      c.point.strata_from = switch_follows ? switch_of(c.point) : s.strata_from;
      c.point.rows = rows;
      c.fits = true;
      return c;
    };
    // The load's own first (the incumbent, at the switch it froze: today's plan), then each width from the passes the
    // ladder cut (or the load's) to 4,096 rows with the splits from the load's down: past a split whose session hosts
    // no copy and reads every position below the switch on the GPU, fewer experts only add cold reads.  Where the
    // switch follows the split, the load's own split at its own switch too.
    std::vector<plan::LoadFitCandidate> cands{place(have, prefill_chunk_)};
    if (!cands[0].fits) return keep;
    {
      flyx_seq_size sz{};
      if (api_->seq_size(bm_, &budget_.layout, &sz) == 0) cands[0].point.strata_from = sz.strata_from;
    }
    // Where the switch follows the split, fewer experts move it on (rows below it read exactly) until the device's part
    // holds the chat the prior prices: past that, they too only add cold reads.
    const int chat_held = switch_follows ? std::min(ctx, plan::LoadFitGuard{}.chat_end) : 0;
    std::vector<int> widths;
    for (int r : {std::max(cut_from, prefill_chunk_), 1024, 2048, 4096}) {
      const int align = std::max(1, prefill_align_);
      const int a = std::max(align, r / align * align);
      if (a >= prefill_chunk_ && a <= ctx && std::find(widths.begin(), widths.end(), a) == widths.end())
        widths.push_back(a);
    }
    for (int rows : widths)
      for (int n = have; n >= std::max(1, have - 64); --n) {
        if (n == have && rows == prefill_chunk_ && !switch_follows) continue;
        const plan::LoadFitCandidate c = place(n, rows);
        if (!c.fits) continue;
        cands.push_back(c);
        if (c.point.hosted == 0 && c.point.device_positions >= std::min(ctx, std::max(c.point.strata_from, chat_held)))
          break;
      }
    plan::LoadFitGuard guard;
    guard.long_weight = cost_long;
    guard.round_ms = cost_round_ms;
    guard.round_at = cost_round_at;
    // A drafter's and prompt lookup's verify rounds: their rows (load_fit.h).
    for (size_t i = 0; i < plans_.widths.size() && i < plans_.drafters.size(); ++i)
      if (plans_.drafters[i] >= 0 && plans_.widths[i] > 0)
        guard.round_rows = std::max(guard.round_rows, std::min(FLYX_MAX_ROWS, plans_.widths[i] + 1));
    for (int k : plans_.given_widths) guard.round_rows = std::max(guard.round_rows, std::min(FLYX_MAX_ROWS, k + 1));
    std::vector<plan::LoadFitPriced> priced;
    const int pick = plan::choose_load_fit(shape, link, cands, 0, ctx, guard, &priced, cost_attention);
    if (pick < 0) return keep;
    if (check && pick != 0) *check = CostCheck{shape, link, guard, cands[0], ctx};
    const auto text = [&](int i) {
      const plan::PlanPoint& p = cands[size_t(i)].point;
      const plan::LoadFitPriced& c = priced[size_t(i)];
      char s[640];
      std::snprintf(s, sizeof(s),
                    "%d experts, %d-row passes, %d of the copies hosted, %d positions on the GPU, the switch at %d: a "
                    "fresh %d-token request %.1f s (prompt %.1f s); a chat to %d tokens %.2f s (fresh prompt %.0f ms, "
                    "turns' %.0f ms, %.2f ms a token, the first turn's %.2f, the last's %.2f; at uniform routing "
                    "%.2f, %.2f, %.2f)",
                    p.experts, p.rows, p.hosted, p.device_positions, p.strata_from, ctx, c.full.total() / 1e3,
                    c.full.prefill_ms / 1e3, guard.chat_end, c.chat_ms / 1e3, c.fresh_prefill_ms, c.turns_prefill_ms,
                    c.chat_ms_per_token, c.first_ms_per_token, c.last_ms_per_token, c.chat_uniform, c.first_uniform,
                    c.last_uniform);
      return std::string(s);
    };
    log::info("flyx: cost fit (%zu candidates; the link %.1f GB/s, the CPU's dots %.1f GB/s; the calibration's rounds "
              "route %.2fx the profile's, not applied; a plain round %.2f ms at %d positions; the long request "
              "weighed %.2f): %s %s", cands.size(), link.bytes_per_ms / 1e6, dot / 1e9, route_scale, cost_round_ms,
              cost_round_at, guard.long_weight, pick == 0 ? "keeps" : "takes", text(pick).c_str());
    if (pick != 0) log::info("flyx: cost fit: the load's own: %s", text(0).c_str());
    if (opt_.verbose) {  // how the pick moves with the prior
      std::string by;
      for (double w : {0.0, 0.01, 0.1, 0.5, 1.0}) {
        plan::LoadFitGuard g = guard;
        g.long_weight = w;
        const int k = plan::choose_load_fit(shape, link, cands, 0, ctx, g, nullptr, cost_attention);
        if (k >= 0)
          by += " " + std::to_string(w).substr(0, 4) + ": " + std::to_string(cands[size_t(k)].point.experts) + "/" +
                std::to_string(cands[size_t(k)].point.rows) + "/" + std::to_string(cands[size_t(k)].point.strata_from);
      }
      log::info("flyx: cost fit by the long request's weight (experts/rows/switch):%s", by.c_str());
    }
    if (pick == 0) return keep;
    const plan::PlanPoint& p = cands[size_t(pick)].point;
    return CostPick{p.experts, p.rows, switch_follows ? p.strata_from : -1};
  };

  // The fit before the first open, its drafter's (below); a later drafter of the file's list (#114) fits again from
  // the caller's caps (restart_fit).
  const int caps_experts = resident_experts, caps_layers = resident_layers;
  start = StartState{resident_experts, resident_layers, prefill_cap_, ple_placement, vdev, opt_.vision_device,
                     load_adjustments_, cur_dw};
  auto fit_before_open = [&] {
    // Beside a drafter, where a split would leave experts to the CPU, the split plain decoding keeps is the target's joint
    // split: plain decoding's own load takes it (below), and fit_weights holds the drafter to it.
    if (joint_split && model_->drafters() > 0) plain_experts = *joint_split;

    // Pre-flight backend-reported VRAM check (avoids wasting seconds uploading weights that cannot fit).
    if (opt_.elastic_load && api_->estimate_load) {
      uint64_t free_vram = 0, total_vram = 0;
      query_vram(&free_vram, &total_vram);
      if (total_vram > 0 && free_vram > 0) {
        const uint64_t reserve = device_reserve(total_vram);
        for (;;) {
          flyx_load_estimate est{};
          if (!query_estimate(free_vram, total_vram, &est)) break;
          uint64_t room = free_vram - std::min(reserve, free_vram);
          if (est.min_runtime_bytes > room || est.weights_bytes > room - est.min_runtime_bytes) {
            if (!step_down(/*comfort_only=*/false, &est, free_vram, total_vram) &&
                !fit_weights(est, free_vram, total_vram, false, 0)) {
              // The estimate already finds no room for plain decoding's split beside the drafter: no upload tries it.
              if (kept_split_for_drafter && plain_experts &&
                  take_mapped_path(split_name(*plain_experts) + " by the load's estimate, which leaves it no room"))
                continue;
              break;
            }
            continue;
          }
          room -= est.min_runtime_bytes + est.weights_bytes;
          if (req_dw == interfaces::DraftWeightsMode::kAuto && cur_dw == interfaces::DraftWeightsMode::kAuto &&
              meaningful_draft_savings(est) && est.comfort_margin_bytes > room) {
            if (step_down(/*comfort_only=*/true, &est, free_vram, total_vram)) continue;
          }
          break;
        }
      }
    }
    // The joint fit (core/plan/joint_fit.h): fewer experts than the weights' fit where the session's K/V and low-bit
    // copies beside them save the rounds more link bytes.  Plain decoding takes the target's split.  A drafter's load
    // takes its own where the split changes no token (mapped experts: its weights and the rows its rounds verify);
    // beside CPU experts it keeps plain decoding's (fit_weights, above).
    if (opt_.elastic_load && fit_experts && joint_split && api_->estimate_load) {
      int split = *joint_split;
      std::vector<plan::JointCandidate> all;
      if (model_->drafters() > 0) {
        flyx_load_estimate whole{}, fewer{};
        const auto oo = make_open_options();
        bool cpu = false;
        if (api_->estimate_load(&model_->desc(), &oo, device_.mem_free, device_.mem_total, &whole) == 0 &&
            whole.experts_per_layer > 0) {
          auto opts = oo;
          opts.gpu_experts_plus_one = flyx_encode_cap(whole.experts_per_layer - 1);
          cpu = api_->estimate_load(&model_->desc(), &opts, device_.mem_free, device_.mem_total, &fewer) == 0 &&
                fewer.cpu_experts;
        }
        // One row's cold experts, as plain decoding's: uniform routing counts a drafter's rows as if each chose its own,
        // where consecutive tokens route much alike (a marginal NVFP4 expert saves a DSpark w3 round on PCIe 5.0 x16
        // 3.0-4.4 ms a GB, RFC 1.5: about 0.19 link bytes a byte of residency, against 0.45 at four independent rows
        // and 0.13 at one), so it would keep experts whose room the copies make better use of.
        if (!cpu)
          if (const auto j = joint_fit_of(*model_, 1, tiers.method, tiers.method_arg, &all)) split = j->first;
      }
      if (resident_experts < 0 || split < resident_experts) {
        flyx_load_estimate whole{};
        const auto oo = make_open_options();
        const bool whole_known =
            api_->estimate_load(&model_->desc(), &oo, device_.mem_free, device_.mem_total, &whole) == 0;
        if (whole_known && split < whole.experts_per_layer) {
          resident_experts = split;
          joint_lowered_ = true;
          const auto n = std::to_string(split);
          upsert_adj("gpu_experts", "all", n,
                     n + " resident experts per layer on average, the rest of the GPU for the context's K/V and its "
                         "low-bit copies");
          if (opt_.verbose && !all.empty()) log::info("flyx: joint fit beside the drafter: %s", joint_text(all, split).c_str());
        }
      }
    }
  };
  // cost_switch beside a drafter or prompt lookup: the target alone first, with plain decoding's plans alone (no
  // lookup rounds, whose buffers take room), fitted as plain decoding's own load fits it (its cost fit, the reopen at
  // the split it picks and the check of the plan placed there), whose switch the load then takes, pinned: one switch
  // for plain decoding, prompt lookup and a drafter, so the same tokens (AGENTS.md rule 4).  The load's own split and
  // passes are its own fit's, at that switch.
  bool cost_lookup = false;  // the caller's prompt lookup, off while the target fits alone
  // The record's key: the target's file, the device, the context asked, the K/V's options, the backend's options and
  // the target's own estimate's switch (the free memory the load starts from, as the estimate reads it).
  if (cost_fit_on && cost_switch_on && opt_.elastic_load && fit_experts && opt_.prefill_chunk <= 0 &&
      interfaces::backend_opt_get(clean_backend_opts, "strata_from").empty()) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(os::to_path(path), ec);
    const auto time = ec ? 0 : int64_t(std::filesystem::last_write_time(os::to_path(path), ec).time_since_epoch().count());
    char head[512];
    std::snprintf(head, sizeof(head),
                  "flyx cost fit 1|%s|%llu|%lld|%s|%llu|ctx %d%s|kv %d/%d gpu %d ram %lld copy %d|vram %lld ram %lld|"
                  "auto_from %d|", path.c_str(), static_cast<unsigned long long>(ec ? 0 : size),
                  static_cast<long long>(time), device_.name, static_cast<unsigned long long>(device_.mem_total),
                  initial_max_ctx, opt_.ctx_max ? " max" : "", tiers.method, tiers.method_arg, opt_.kv_gpu,
                  static_cast<long long>(opt_.kv_ram), opt_.kv_copy_gpu, static_cast<long long>(opt_.vram_reserve),
                  static_cast<long long>(opt_.ram_reserve), auto_from);
    cost_key = head + clean_backend_opts;
  }
  const bool plain_only = model_->drafters() == 0 && !(opt_.lookup && opt_.speculative);
  if (!cost_key.empty() && !plain_only)
    cost_key_own = cost_key + "|drafter " + opt_.drafter + " " + std::to_string(model_->drafters()) + "|lookup " +
                   std::to_string(int(opt_.lookup && opt_.speculative));
  if (CostRecord own; !cost_key_own.empty() && load_cost_record(cost_key_own, &own)) {
    // A drafter's or prompt lookup's load as recorded: plain decoding's switch, its own split and passes.
    const auto recorded = std::to_string(own.strata_from);
    clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + "strata_from=" + recorded;
    cost_from_record = true;
    cost_own_hit = true;
    if (own.pick) {
      resident_experts = own.experts;
      cost_rows_ = own.rows;
      const auto ns = std::to_string(own.experts);
      upsert_adj("gpu_experts", "all", ns, ns + " resident experts per layer on average (the cost fit, as recorded)");
      // (No model is open yet: the automatic pass size is not known here, so the adjustment says "auto".)
      upsert_adj("prefill_chunk", "auto", std::to_string(own.rows),
                 "Prefill passes of " + std::to_string(own.rows) + " rows (the cost fit, as recorded)");
    }
    upsert_adj("strata_from", "auto", recorded,
               "K/V read exactly up to " + recorded + " tokens, plain decoding's switch (the cost fit, as recorded)");
    log::info("flyx: cost fit: this load's decision as recorded: %s, the switch at %s",
              own.pick ? ("a split of " + std::to_string(own.experts) + " experts, " + std::to_string(own.rows) +
                          "-row passes").c_str()
                       : "its own split",
              recorded.c_str());
  } else if (CostRecord r; !cost_key.empty() && load_cost_record(cost_key, &r)) {
    // A drafter's or prompt lookup's load takes plain decoding's switch from it; plain decoding's load its split,
    // passes and switch, without the ladder's attempts or the fit.
    const auto recorded = std::to_string(r.strata_from);
    clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + "strata_from=" + recorded;
    cost_from_record = true;
    if (plain_only && r.pick) {
      resident_experts = r.experts;
      cost_rows_ = r.rows;
      const auto ns = std::to_string(r.experts);
      upsert_adj("gpu_experts", "all", ns,
                 ns + " resident experts per layer on average, the rest of the GPU for the context's low-bit copies "
                      "and K/V (the cost fit, as recorded)");
      upsert_adj("prefill_chunk", "auto", std::to_string(r.rows),
                 "Prefill passes of " + std::to_string(r.rows) + " rows (the cost fit, as recorded)");
      upsert_adj("strata_from", "auto", recorded,
                 "K/V read exactly up to " + recorded + " tokens, where the cost fit's split keeps it on the GPU (as "
                 "recorded)");
    } else if (!plain_only) {
      upsert_adj("strata_from", "auto", recorded,
                 "K/V read exactly up to " + recorded + " tokens, plain decoding's switch (the cost fit, as recorded)");
    }
    log::info("flyx: cost fit: plain decoding's decision as recorded for this target, device, options and context: %s",
              r.pick ? ("a split of " + std::to_string(r.experts) + " experts, " + std::to_string(r.rows) +
                        "-row passes, the switch at " + recorded).c_str()
                     : ("its own split, the switch at " + recorded).c_str());
  } else if (!cost_key.empty() && !plain_only && auto_from < initial_max_ctx) {  // a switch that matters: a copy
    interfaces::ModelOptions base = mo;
    base.drafter = "none";
    base.speculative = false;
    std::string why;
    if (auto plain = interfaces::open_model(file_, base, &why)) {
      cost_before = CostProbeState{resident_experts, resident_layers, prefill_cap_, ple_placement, vdev,
                                   opt_.vision_device, load_adjustments_};
      cost_drafted = std::move(model_);
      model_ = std::move(plain);
      cost_lookup = opt_.lookup;
      opt_.lookup = false;  // plain decoding's own plans alone (their workspace is the room the fit prices)
      log::info("flyx: cost switch: the target alone first, for the switch plain decoding's load takes");
    }
  }
  fit_before_open();
  t[4] = os::now_ms();
  int retry_wide_rows = 0;
  bool joint_placed = false;  // the joint fit has priced this load's real placement once (below)
  // the cost fit has priced this load once (below), or the record decided it
  bool cost_placed = (cost_from_record && plain_only) || cost_own_hit;
  std::optional<CostCheck> cost_check;  // what the plan the cost fit's reopen places is priced against
  // Plain decoding's decision (the probe's included, which loads the target alone without lookup), for the record.
  auto record_cost = [&](const CostRecord& r) {
    const bool plain = model_->drafters() == 0 && !(opt_.lookup && opt_.speculative);
    store_cost_record(plain ? cost_key : cost_key_own, r);  // an empty key keeps nothing
  };
  bool cost_switch_pinned = false;      // the cost fit pinned the switch (strata_from) for its reopen
  plan::KvTiers loaded_tiers = tiers;  // the attempt that loaded

  // The file's recommended drafters (the caller naming none), the longest context first: past the first, each in turn
  // while the GPU is what cut the context the load got short of the one asked (host memory, or --kv-gpu naming the
  // GPU's part, would cut any drafter's alike); the load keeps the drafter of the longest, the earlier of equal ones
  // (the faster: the list's order).  A drafter that cannot load at all is passed over; when none loads, none drafts
  // (prompt lookup), as for a file recommending none.  flyx bench (no elastic load) takes the first as named.
  struct Drafted {
    std::string drafter;
    int ctx = 0;
    interfaces::DraftWeightsMode dw = interfaces::DraftWeightsMode::kAuto;
    std::vector<LoadAdjustment> adjustments;
    interfaces::VisionDeviceMode vdev = interfaces::VisionDeviceMode::kDisk;
    std::string vision_device;
    int ple_placement = 0;
  };
  std::vector<Drafted> drafted;  // the loads made so far, one per drafter of the list
  size_t next_drafter = 0;
  bool settled = !recommended || !opt_.elastic_load;  // the drafter is the load's: no other is tried
  auto tear_down = [&] {
    plans_.free(api_);
    if (bm_) {
      api_->close(bm_);
      bm_ = nullptr;
    }
    budget_ = plan::Budget{};
    ledger_.set_budget(0);
  };
  auto draft_with = [&](const std::string& drafter, interfaces::DraftWeightsMode dw,
                        const std::vector<LoadAdjustment>& adjustments) {
    interfaces::ModelOptions with = mo;
    with.drafter = drafter;
    std::string why;
    auto next = interfaces::open_model(file_, with, &why);
    if (!next) return false;
    model_ = std::move(next);
    opt_.drafter = drafter;
    cur_dw = dw;
    load_adjustments_ = adjustments;
    return true;
  };
  // The next drafter of the list that opens, else back to the longest loaded, else none (true: a load to make).  Each
  // drafter's load has the AUTO probe's whole budget: a load set aside spends none of the one kept.
  auto next_or_longest = [&]() -> bool {
    strata_spent_ms_ = 0;
    std::vector<LoadAdjustment> kept = load_adjustments_;
    std::erase_if(kept, [](const LoadAdjustment& a) { return a.kind == "draft_weights"; });
    while (next_drafter < later_drafters.size())
      if (draft_with(later_drafters[next_drafter++], req_dw, kept)) return true;
    settled = true;  // the load to make is the last
    const Drafted* longest = nullptr;
    for (const Drafted& d : drafted)
      if (!longest || d.ctx > longest->ctx) longest = &d;
    if (!longest) {
      if (!draft_with("none", req_dw, kept)) return false;
      drafter_named = false;  // none, chosen by the load: it may shorten prefill passes as for any file
      upsert_adj("drafter", listed, "none",
                 "Speculative drafter (" + listed + ") skipped due to tight VRAM; " +
                     (opt_.lookup && opt_.speculative ? "running with prompt lookup" : "running plain decoding"));
      return true;
    }
    const Drafted back = *longest;
    vdev = back.vdev;
    opt_.vision_device = back.vision_device;
    ple_placement = back.ple_placement;
    return draft_with(back.drafter, back.dw, back.adjustments);
  };
  // Another drafter of the file's list: the fit's state back at its start (the caller's caps, no probe, no retry, the
  // placed joint step not taken), the drafter's own fit before its open.  The splits and prefill passes the drafter
  // before found are its own: the next drafter's weights fit apart.
  auto restart_fit = [&] {
    resident_experts = caps_experts;
    resident_layers = caps_layers;
    fitter = plan::ResidencyFitter{};
    probe = Probe::none;
    probe_split = false;
    plain_loaded = -1;
    drafter_model.reset();
    before_probe.reset();
    kept_for_drafter = false;
    kept_split_for_drafter = false;
    plain_experts.reset();
    session_host_least = 0;
    retry_wide_rows = 0;
    joint_placed = false;
    context_trades = 0;
    std::erase_if(load_adjustments_,
                  [](const LoadAdjustment& x) { return x.kind == "gpu_experts" || x.kind == "gpu_layers"; });
    fit_before_open();
  };
  auto advance = [&]() -> bool {
    if (!next_or_longest()) return false;
    restart_fit();
    return true;
  };
  // The mapped path in place of auto's CPU path beside a named drafter (take_mapped_path): the fit's state back at its
  // start as for another drafter, and the fit before the open again, the drafter's own joint split where no split
  // moves a token.
  auto restart_mapped = [&](const std::string& why) {
    if (!take_mapped_path(why)) return false;
    retry_wide_rows = 0;
    joint_placed = false;
    context_trades = 0;
    fit_before_open();
    return true;
  };

  int asked_ctx = 0;
  for (;;) {
    opt_.draft_trees = requested_trees || (!opt_.draft_trees_given && opt_.speculative &&
                                           model_->draft_trees_by_default() && tiers.method != FLYX_KV_STRATA);
    const bool trees_by_switch = opt_.draft_trees && !opt_.draft_trees_given && tiers.method == FLYX_KV_AUTO;
    opt_.max_ctx = initial_max_ctx;
    plan::KvTiers attempt_tiers = tiers;
    auto oo = make_open_options();
    if (ple) {
      if (oo.ple_placement == FLYX_PLE_AUTO) {
        flyx_load_estimate est{};
        uint64_t free = 0, total = 0;
        query_vram(&free, &total);
        if (api_->estimate_load && api_->estimate_load(&model_->desc(), &oo, free, total, &est) != 0)
          return *err = std::string("PLE placement: ") + api_->last_error(), false;
        oo.ple_placement = est.ple_placement ? est.ple_placement :
            interfaces::host_ple_placement(ple->nbytes, ple->read_at != nullptr, oo.ple_host_room, oo.ple_hot_bytes);
      }
      if (oo.ple_placement == FLYX_PLE_GPU || oo.ple_placement == FLYX_PLE_HOST) ahead.start(file_);
    }

    std::string attempt_err;
    bool ok = true;
    bool oom = false;
    // Passes widen into the room the load leaves (widen_prefill, below) where the split leaves mapped experts on the
    // host (a pass reads the cold ones over the link once) and where every weight is on the device: by the same rule,
    // so a split of all experts does not prefill in narrower passes than one expert fewer (Q2_K_XL on an RTX 5070 Ti:
    // 127 experts 4,096-row passes, 128 the automatic 1,024, the first token 11% slower).
    bool wide_prefill = false;
    if (!opt_.prefill_chunk && (!prefill_cap_ || retry_wide_rows > prefill_cap_) && probe != Probe::plain) {
      // Probe before open: the load estimate tests its host backing against available pinned RAM.
      flyx_load_estimate est{};
      uint64_t free = 0, total = 0;
      query_vram(&free, &total);
      if (query_estimate(free, total, &est)) {
        // Mapped experts read a pass's cold banks over the link once a pass; the CPU path stages every cold bank for
        // every pass (hybrid_moe.cpp: streamed_prefill), so fewer, wider passes save it more.  Where the split moves the
        // CPU path's tokens (cpu_experts) it widens only where asked (FLYX_WIDE_PREFILL=all): its tokens at another pass
        // size are another plan's (pass rows are part of the per-request plan, RFC 3.8).
        const bool mapped = resident_experts >= 0 && resident_experts < est.experts_per_layer &&
                            (est.cpu_experts ? opt_.wide_prefill_cpu : est.offload_pinned_bytes != 0);
        const bool resident = !est.offload_pinned_bytes && !est.offload_pageable_bytes;
        wide_prefill = mapped || resident;
      }
    }
    uint64_t attempt_free = 0, attempt_total = 0;  // the device before this attempt's open (a fit after it opened)
    query_vram(&attempt_free, &attempt_total);
    bool opened = false;  // the weights fit: what ran short came after them
    if (const int rc = api_->open(&model_->desc(), &oo, &bm_); rc != 0) {
      attempt_err = std::string("backend open: ") + api_->last_error();
      ok = false;
      oom = rc == FLYX_ERR_OOM;
    }
    t[5] = os::now_ms();
    opened = ok;
    if (ok && trees_by_switch) {
      const int ctx = opt_.ctx_max ? (model_->trained_ctx() > 0 ? model_->trained_ctx() : kCtxMaxUnnamed)
                                   : opt_.max_ctx;
      // The layout's device positions do not move the switch: the open locked it (lock_auto_from) to auto_from, the
      // target-only K/V on the GPU (or --kv-gpu), unless a backend option's strata_from replaces it; either way it is
      // the one a session of any placement this attempt gets reads, as with --drafter none.
      const flyx_seq_layout all_on_gpu{ctx, ctx, FLYX_KV_AUTO, attempt_tiers.method_arg, 0, FLYX_STRATA_INHERIT};
      flyx_seq_size size{};
      opt_.draft_trees = api_->seq_size(bm_, &all_on_gpu, &size) == 0 && size.strata_from >= ctx;
      if (opt_.draft_trees) attempt_tiers.method = FLYX_KV_READ_ALL;
      else
        log::info("flyx: %s drafts chains alone (K/V read through a low-bit copy from %d tokens on, which trees of "
                  "drafts never read)", model_->drafter(), size.strata_from);
    }
    if (ok) {
      lower_ms_ = timed_ms_ = 0;
      given_back_ = 0;
      ok = lower_and_time(&attempt_err);
      oom = !ok && plans_.oom;
    }
    bool lowered = ok;
    if (ok) {
      ok = plan_memory(&attempt_tiers, session_limit, &asked_ctx, &attempt_err);
      oom = !ok && budget_.oom;
    }
    // What this attempt lacks where its weights opened but its plans (a prefill pass's buffers, a round's graphs) or
    // its session did not fit beside them, the session's shortfall is not known, and the ladder's next step is the
    // split (the passes at their least, their size the caller's, or kept for a named drafter): measured on the open
    // model (measure_shortfall), so the split goes down once by it instead of a reload for one expert, then two, four.
    uint64_t measured_shortfall = 0;
    const bool passes_kept = opt_.prefill_chunk > 0 || cost_rows_ > 0 || prefill_chunk_ <= kElasticMinPrefill ||
                             (drafter_named && probe != Probe::plain && !cost_drafted);
    if (!ok && oom && opened && opt_.elastic_load && (fit_experts || fit_layers) && passes_kept &&
        (!lowered || !budget_.ctx_need_more)) {
      measured_shortfall = measure_shortfall(attempt_tiers, session_limit);
      if (measured_shortfall)
        log::info("flyx: %s at %d-row prefill passes beside this split's weights: measured on the open model, the "
                  "load lacks %s of GPU memory for them and a session",
                  lowered ? "no session fits" : "the plans do not fit", prefill_chunk_, gb(measured_shortfall).c_str());
    }
    // A context the GPU cut short (--ctx max, or the default context) where fewer resident experts or layers would hold
    // the whole of it: the split goes down by the shortfall and the load opens there (twice at most).  Mapped experts
    // only, where the split changes no token: on the CPU path plain decoding's split would then depend on the context.
    // --ctx max on Inkling-2-Mini NVFP4 (an RTX 5070 Ti) kept 105 experts and cut the context to 1,024 tokens, 0.10 GB
    // short of the model's 1M.
    bool reopen = false;
    if (ok && opt_.elastic_load && (fit_experts || fit_layers) && (opt_.ctx_max || !opt_.ctx_given) &&
        context_trades < 2 && probe == Probe::none && opt_.max_ctx < asked_ctx &&
        budget_.ctx_limit == plan::CtxLimit::kGpu && budget_.ctx_need_more > 0 && api_->estimate_load &&
        !cpu_path()) {
      flyx_load_estimate est{};
      const int had = opt_.max_ctx;
      if (query_estimate(attempt_free, attempt_total, &est) &&
          fit_weights(est, attempt_free, attempt_total, true, budget_.ctx_need_more)) {
        ++context_trades;
        // Host memory short of the whole context: the shortfall is the GPU's for the longest it holds.
        const std::string reach =
            budget_.ctx_host_cap > 0
                ? "at least " + std::to_string(budget_.ctx_host_cap) + " tokens, the longest host memory holds"
                : std::string("all of it");
        log::info("flyx: context %d tokens of %d asked: %s more GPU memory holds %s; %s", had, asked_ctx,
                  gb(budget_.ctx_need_more).c_str(), reach.c_str(),
                  load_adjustments_.empty() ? "a smaller split" : load_adjustments_.back().detail.c_str());
        attempt_err = "the context asked for";
        ok = false;
        reopen = true;
      }
    }
    // The joint fit again, on the session this load placed: the backend's own placement (plan::place_in_room) of the
    // room each split with fewer experts would leave, priced as before (core/plan/joint_fit.h), where the session it
    // placed hosts copies or reads exact positions over the bus.  The estimate's session leaves out what a real one
    // holds besides its K/V (window rings, a drafter's caches, the rounds' workspace), so a split it chose can still
    // host copies after the retries.  Once a load, and only where the split changes no token (mapped experts): the CPU
    // path keeps plain decoding's split.  It reopens at the split it picks.
    if (ok && joint_on && !joint_placed && probe == Probe::none && opt_.elastic_load && fit_experts &&
        api_->estimate_load && budget_.layout.max_ctx > 0) {
      joint_placed = true;
      flyx_load_estimate now{};
      uint64_t free = 0, total = 0;
      query_vram(&free, &total);
      if (query_estimate(free, total, &now) && now.experts_per_layer > 0 && !now.cpu_experts) {
        flyx_seq_size placed{};
        const int have = resident_experts < 0 ? now.experts_per_layer : resident_experts;
        const plan::JointShape shape = joint_shape(*model_, now, budget_.layout.method, budget_.layout.method_arg);
        plan::JointRequest req;
        req.ctx = budget_.layout.max_ctx;
        req.rows = 1;
        if (shape.moe_visits > 0 && api_->seq_size(bm_, &budget_.layout, &placed) == 0) {
          double bytes[3];
          const double current = plan::joint_bytes(shape, req, have, std::min(budget_.layout.device_positions,
                                                                              budget_.layout.max_ctx),
                                                   std::min(budget_.layout.copy_host, placed.copies),
                                                   placed.strata_from, bytes);
          // A split's device bytes (weights and runtime) and the host bytes its offloaded weights take.
          auto weights_at = [&](int experts) -> std::optional<std::pair<uint64_t, uint64_t>> {
            auto opts = make_open_options();
            opts.gpu_experts_plus_one = flyx_encode_cap(experts);
            flyx_load_estimate e{};
            if (api_->estimate_load(&model_->desc(), &opts, free, total, &e) != 0) return std::nullopt;
            return std::pair<uint64_t, uint64_t>{e.weights_bytes + e.min_runtime_bytes,
                                                 e.offload_pinned_bytes + e.offload_pageable_bytes};
          };
          const auto held = weights_at(have);
          double least = current;
          std::vector<std::pair<int, double>> priced;  // fewer experts, the most first
          for (int n = have - 1; held && n >= 0; --n) {
            const auto w = weights_at(n);
            if (!w || w->first >= held->first) continue;
            const uint64_t more_host = w->second - std::min(w->second, held->second);
            flyx_seq_layout l{};
            flyx_seq_size s{};
            if (more_host >= budget_.host_budget ||
                !plan::place_in_room(api_, bm_, attempt_tiers, budget_, budget_.sessions_room + (held->first - w->first),
                                     budget_.host_budget - more_host, &l, &s))
              break;
            const int hosted = std::min(l.copy_host, s.copies);
            const int d = std::min(l.device_positions, l.max_ctx);
            const double b = plan::joint_bytes(shape, req, n, d, hosted, s.strata_from, bytes);
            priced.emplace_back(n, b);
            least = std::min(least, b);
            if (hosted == 0 && d >= std::min(l.max_ctx, s.strata_from)) break;  // fewer experts only add cold reads
          }
          if (least < current * (1.0 - plan::kJointGain)) {
            for (const auto& [n, b] : priced) {
              if (b > least * (1.0 + plan::kJointTie)) continue;
              if (opt_.verbose)
                log::info("flyx: joint fit on the placed session: %d resident experts a layer instead of %d (a round's "
                          "link bytes %.0f MB against %.0f MB, the context's mean)", n, have, b / 1e6, current / 1e6);
              resident_experts = n;
              joint_lowered_ = true;
              const auto ns = std::to_string(n);
              upsert_adj("gpu_experts", "all", ns,
                         ns + " resident experts per layer on average, the rest of the GPU for the context's K/V and "
                              "its low-bit copies");
              ok = false;
              attempt_err = "the joint fit's split";
              break;
            }
            if (!ok) {
              plans_.free(api_);
              if (bm_) {
                api_->close(bm_);
                bm_ = nullptr;
              }
              budget_ = plan::Budget{};
              ledger_.set_budget(0);
              continue;
            }
          }
        }
      }
    }
    // The cost fit (cost_fit=on, core/plan/load_fit.h), once a load, on the session it placed: where the cold experts
    // run on the CPU path (the backend's facts; under q8x the estimate does not say), whose resident count no request
    // boundary moves, the split and pass rows a fresh request of the context runs fastest on, a short request's speed
    // kept, priced as the per-request plans price a request: cold experts by the placement's routing profile
    // (expert_cold_routes), the prompt's cold banks and exact host K/V at the measured copy rate, decode's cold experts
    // at the CPU's dot rate, hosted copies' scans at the link's.  The switch stays the one this load froze (the target's
    // own estimate: auto_from), or with cost_switch=on follows the split it picks, pinned for the reopen (a drafter's
    // load takes the target's, fitted alone first: cost_drafted).  It reopens at the split it picks, with those passes
    // (cost_rows_: the ladder sheds experts, not passes, from there).
    if (ok && cost_fit_on && !joint_on && !cost_placed && probe == Probe::none && opt_.elastic_load && fit_experts &&
        opt_.prefill_chunk <= 0 && api_->plan_facts && api_->estimate_load && budget_.layout.max_ctx > 0) {
      cost_placed = true;
      flyx_plan_facts facts{};
      flyx_load_estimate now{};
      uint64_t free = 0, total = 0;
      query_vram(&free, &total);
      if (api_->plan_facts(bm_, &facts) == 0 && facts.path == 3 && query_estimate(free, total, &now) &&
          now.experts_per_layer > 0) {
        // The switch follows the split where the session keeps a copy at all (its switch before the context).
        flyx_seq_size held{};
        const bool switch_follows = cost_switch_on &&
                                    interfaces::backend_opt_get(clean_backend_opts, "strata_from").empty() &&
                                    api_->seq_size(bm_, &budget_.layout, &held) == 0 &&
                                    held.strata_from < budget_.layout.max_ctx;
        CostCheck check;
        const auto pick = cost_fit(now, free, total, facts, attempt_tiers, resident_experts, passes_before_cut,
                                   switch_follows, &check);
        if (pick.experts < 0) {  // the load's own plan kept: its switch, for the record
          flyx_seq_size sz{};
          if (api_->seq_size(bm_, &budget_.layout, &sz) == 0)
            record_cost(CostRecord{false, resident_experts < 0 ? now.experts_per_layer : resident_experts,
                                   prefill_chunk_, std::min(sz.strata_from, budget_.layout.max_ctx)});
        }
        if (pick.experts >= 0) {
          const bool fewer = pick.experts != (resident_experts < 0 ? now.experts_per_layer : resident_experts);
          cost_check = check;
          resident_experts = pick.experts;
          cost_rows_ = pick.rows;
          prefill_cap_ = 0;
          passes_before_cut = 0;
          erase_adj("prefill_chunk");
          if (fewer) {
            const auto ns = std::to_string(pick.experts);
            upsert_adj("gpu_experts", "all", ns,
                       ns + " resident experts per layer on average, the rest of the GPU for the context's low-bit "
                            "copies and K/V (the cost fit)");
          }
          if (pick.rows != auto_prefill_chunk())
            upsert_adj("prefill_chunk", std::to_string(auto_prefill_chunk()), std::to_string(pick.rows),
                       "Prefill passes of " + std::to_string(pick.rows) + " rows (the cost fit)");
          if (pick.strata_from >= 0) {
            const auto pinned = std::to_string(pick.strata_from);
            clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "strata_from");
            clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + "strata_from=" + pinned;
            cost_switch_pinned = true;
            upsert_adj("strata_from", "auto", pinned,
                       "K/V read exactly up to " + pinned + " tokens, where the cost fit's split keeps it on the GPU");
          }
          plans_.free(api_);
          if (bm_) {
            api_->close(bm_);
            bm_ = nullptr;
          }
          budget_ = plan::Budget{};
          ledger_.set_budget(0);
          continue;
        }
      }
    }
    // The plan the cost fit's reopen placed, priced against the load's own as the fit priced it (the same prior, guard
    // and measured rates): the reopen's room is not the fit's estimate of it (the passes' buffers at their rows, a
    // copy the wider prefill workspace pools), so its placement can differ.  Where it no longer holds the guard or the
    // gain, the load's own plan again (its split, passes and switch).
    if (ok && cost_check && probe == Probe::none) {
      const CostCheck c = *cost_check;
      cost_check.reset();
      flyx_seq_size sz{};
      if (api_->seq_size(bm_, &budget_.layout, &sz) == 0) {
        plan::LoadFitCandidate placed;
        const int ctx = budget_.layout.max_ctx;
        placed.point = plan::PlanPoint{resident_experts < 0 ? c.incumbent.point.experts : resident_experts,
                                       std::min(budget_.layout.device_positions, ctx),
                                       budget_.layout.method == FLYX_KV_READ_ALL
                                           ? 0
                                           : std::min(budget_.layout.copy_host, sz.copies),
                                       std::min(sz.strata_from, ctx), prefill_chunk_};
        placed.fits = true;
        std::vector<plan::LoadFitPriced> priced;
        const int verdict = plan::choose_load_fit(c.shape, c.link, {c.incumbent, placed}, 0, c.ctx, c.guard,
                                                  &priced, cost_attention);
        const plan::PlanPoint& p = placed.point;
        log::info("flyx: cost fit: the reopened plan: %d experts, %d-row passes, %d of the copies hosted, %d positions "
                  "on the GPU, the switch at %d: %s", p.experts, p.rows, p.hosted, p.device_positions, p.strata_from,
                  verdict == 1 ? "kept" : "the guard or the gain does not hold on it: back to the load's own");
        record_cost(verdict == 1 ? CostRecord{true, p.experts, p.rows, p.strata_from}
                                 : CostRecord{false, c.incumbent.point.experts, c.incumbent.point.rows,
                                              c.incumbent.point.strata_from});
        if (verdict != 1) {
          const plan::PlanPoint& own = c.incumbent.point;
          resident_experts = own.experts;
          cost_rows_ = own.rows;
          prefill_cap_ = 0;
          passes_before_cut = 0;
          if (cost_switch_pinned) {
            clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "strata_from");
            cost_switch_pinned = false;
            erase_adj("strata_from");
          }
          const auto ns = std::to_string(own.experts);
          upsert_adj("gpu_experts", "all", ns, ns + " resident experts per layer on average, remaining weights in host "
                                                    "memory");
          erase_adj("prefill_chunk");
          if (own.rows != auto_prefill_chunk())
            upsert_adj("prefill_chunk", std::to_string(auto_prefill_chunk()), std::to_string(own.rows),
                       "Prefill passes of " + std::to_string(own.rows) + " rows instead of " +
                           std::to_string(auto_prefill_chunk()) + " (a slower prompt)");
          plans_.free(api_);
          if (bm_) {
            api_->close(bm_);
            bm_ = nullptr;
          }
          budget_ = plan::Budget{};
          ledger_.set_budget(0);
          continue;
        }
      }
    }
    // The target alone fitted (cost_switch beside a drafter): its switch, plain decoding's, pinned for the drafter's
    // load, which fits from the caller's caps again.
    if (ok && cost_drafted && probe == Probe::none) {
      flyx_seq_size sz{};
      const int plain_switch =
          api_->seq_size(bm_, &budget_.layout, &sz) == 0 ? std::min(sz.strata_from, budget_.layout.max_ctx) : -1;
      plans_.free(api_);
      if (bm_) {
        api_->close(bm_);
        bm_ = nullptr;
      }
      budget_ = plan::Budget{};
      ledger_.set_budget(0);
      model_ = std::move(cost_drafted);
      opt_.lookup = cost_lookup;
      const CostProbeState b = *cost_before;
      cost_before.reset();
      resident_experts = b.resident_experts;
      resident_layers = b.resident_layers;
      prefill_cap_ = b.prefill_cap;
      ple_placement = b.ple_placement;
      vdev = b.vdev;
      opt_.vision_device = b.vision_device;
      load_adjustments_ = b.adjustments;
      clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "strata_from");
      if (plain_switch >= 0) {
        const auto handed = std::to_string(plain_switch);
        clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + "strata_from=" + handed;
        upsert_adj("strata_from", "auto", handed,
                   "K/V read exactly up to " + handed + " tokens, plain decoding's switch (the cost fit)");
      }
      log::info("flyx: cost switch: plain decoding's switch at %d; the drafter's load takes it", plain_switch);
      cost_placed = false;
      cost_switch_pinned = false;
      cost_round_ms = 0;
      cost_round_at = 0;
      cost_rows_ = 0;
      passes_before_cut = 0;
      retry_wide_rows = 0;
      joint_placed = false;
      context_trades = 0;
      fitter = plan::ResidencyFitter{};
      session_host_least = 0;
      fit_before_open();
      continue;
    }
    if (ok && probe == Probe::plain) {
      // Plain decoding's split: given back, and the drafter's own fit next, from there.
      plain_loaded = resident_experts;
      plans_.free(api_);
      if (bm_) {
        api_->close(bm_);
        bm_ = nullptr;
      }
      budget_ = plan::Budget{};
      ledger_.set_budget(0);
      model_ = std::move(drafter_model);
      resident_layers = before_probe->resident_layers;
      prefill_cap_ = before_probe->prefill_cap;
      retry_wide_rows = 0;
      ple_placement = before_probe->ple_placement;
      vdev = before_probe->vdev;
      opt_.vision_device = before_probe->vision_device;
      load_adjustments_ = before_probe->adjustments;
      if (plain_loaded >= 0) {  // the split the drafter now starts from, plain decoding's
        const auto n = std::to_string(plain_loaded);
        upsert_adj("gpu_experts", "all", n,
                   n + " resident experts per layer on average, remaining weights in host memory");
      }
      probe = Probe::drafter;
      probe_split = true;
      fitter = plan::ResidencyFitter{};
      session_host_least = 0;  // the drafter's session, from its own first attempt
      continue;
    }
    // Passes the ladder shortened before the split went down (the shortening came first, its room then freed by the
    // split) widen back toward their automatic size into the room the load leaves, as mapped experts' do past it:
    // Qwen3.8-27B with streamed layers kept 256-row passes and prefilled 18% slower than at the same split given.
    const bool restore = passes_before_cut > prefill_chunk_;
    bool retry_prefill = false;
    if (ok && (wide_prefill || restore) && asked_ctx == opt_.max_ctx &&
        prefill_chunk_ < std::min(opt_.max_ctx, 4096) &&
        !widen_prefill(attempt_tiers, session_limit, retry_wide_rows, wide_prefill ? 4096 : passes_before_cut)) {
      // A wider plan can replace the backend's shared scratch even when lowering fails.
      // Reopen at the proven size and placement. If an intermediate pass remains, check its exact bill too.
      prefill_cap_ = prefill_chunk_;
      retry_prefill = true;
      ok = false;
    }
    if (ok && probe_split) {
      // The drafter loaded at a split this load's retries found, which fails the load below, unless the mapped path
      // can take it.
      const std::string why =
          resident_experts != plain_loaded
              ? split_name(plain_loaded) + ", where the drafter fits only " + split_name(resident_experts)
              : split_name(plain_loaded) + " by this load's own attempts, where plain decoding's own load can settle "
                                           "elsewhere";
      if (cold_path_auto && !cold_path_mapped && drafter_named) {
        tear_down();
        if (restart_mapped(why)) continue;
      }
    }
    // A drafter of the file's list that stands only on a split this load found by loading the target alone (the
    // refusal below the loop) is passed over for the next; one the caller named, or the last, is refused there.
    if (ok && probe_split && !settled) {
      tear_down();
      log::warn("flyx: the model file's drafter %s loads only beside a split found by probing; trying the next",
                opt_.drafter.c_str());
      if (advance()) continue;
    }
    if (ok && !settled) {
      int longest = 0;
      for (const Drafted& d : drafted) longest = std::max(longest, d.ctx);
      const bool longer = opt_.max_ctx > longest;
      drafted.push_back(
          {opt_.drafter, opt_.max_ctx, cur_dw, load_adjustments_, vdev, opt_.vision_device, ple_placement});
      // --kv-gpu caps the GPU's part only where the K/V past it went to host memory (else all of it is there).
      const bool gpu_cut = opt_.max_ctx < asked_ctx && budget_.ctx_limit == plan::CtxLimit::kGpu &&
                           (opt_.kv_gpu < 0 || budget_.layout.device_positions >= opt_.max_ctx);
      const bool last = !gpu_cut || next_drafter == later_drafters.size();
      if (!(last && longer)) {
        tear_down();
        advance();  // a later drafter, or back to the longest: this one at least
        continue;
      }
      settled = true;
    }
    if (ok && a_list && opt_.drafter != first_drafter && opt_.drafter != "none") {
      std::string others;
      for (const Drafted& d : drafted)
        if (d.drafter != opt_.drafter)
          others += (others.empty() ? "" : ", ") + d.drafter + " " + std::to_string(d.ctx);
      upsert_adj("drafter", first_drafter, opt_.drafter,
                 "Drafter " + opt_.drafter + " for the longest context (" + std::to_string(opt_.max_ctx) +
                     " tokens; " + (others.empty() ? first_drafter + " does not load" : others) +
                     "): the model file's recommended drafters, in order");
    }
    if (ok) {
      loaded_tiers = attempt_tiers;
      break;
    }

    if (!retry_prefill && !reopen && (!opt_.elastic_load || !oom)) {
      if (probe == Probe::plain && drafter_model) model_ = std::move(drafter_model);
      *err = attempt_err;
      return false;
    }
    const uint64_t shortfall = measured_shortfall ? measured_shortfall : budget_.ctx_need_more;
    if (bm_ && opened && !session_host_least) {
      const int least_ctx = opt_.ctx_max     ? 1024
                            : opt_.ctx_given ? initial_max_ctx
                                             : std::min(initial_max_ctx, kMinFittedCtx);
      // Placed whole (INT32_MAX, as account() and #113's tiered() place a session that fits): a device part ending at
      // the context is a layout in tiers to the CUDA backend, its copies staged through host memory, which would bill
      // host bytes such a session never keeps.
      const flyx_seq_layout on_gpu{least_ctx, INT32_MAX, attempt_tiers.method, attempt_tiers.method_arg, 0,
                                   FLYX_STRATA_INHERIT};
      flyx_seq_size size{};
      if (api_->seq_size(bm_, &on_gpu, &size) == 0) session_host_least = size.host;
    }
    // Tear down partial GPU allocations before stepping down a tier and retrying.
    plans_.free(api_);
    if (bm_) {
      api_->close(bm_);
      bm_ = nullptr;
    }
    budget_ = plan::Budget{};
    ledger_.set_budget(0);

    if (retry_prefill || reopen) continue;
    retry_wide_rows = 0;
    if (ple && ple_placement == FLYX_PLE_AUTO && oo.ple_placement == FLYX_PLE_GPU) {
      ahead.stop();
      // Off the device: the backend's placement for no free VRAM where it gives one (its host room leaves the
      // offloaded weights theirs), else the table's room alone.
      flyx_load_estimate off_device{};
      ple_placement = query_estimate(0, 0, &off_device) && off_device.ple_placement &&
                              off_device.ple_placement != FLYX_PLE_GPU
                          ? off_device.ple_placement
                          : interfaces::host_ple_placement(ple->nbytes, ple->read_at != nullptr, oo.ple_host_room,
                                                           oo.ple_hot_bytes);
      upsert_adj("ple", "gpu", "off-device", "moved PLE table off device after a VRAM allocation failure");
      continue;
    }
    uint64_t free_vram = 0, total_vram = 0;
    query_vram(&free_vram, &total_vram);
    flyx_load_estimate est{};
    const bool have_est = query_estimate(free_vram, total_vram, &est);
    const auto fits = [&] { return have_est && total_vram && fit_weights(est, free_vram, total_vram, true, shortfall); };
    bool fitted = step_down(/*comfort_only=*/false, have_est ? &est : nullptr, free_vram, total_vram) ||
                  (opened && smaller_prefill()) || fits();
    // Plain decoding's own load first: the target alone, from the split it was held to.
    if (!fitted && kept_split_for_drafter && probe == Probe::none) fitted = begin_plain_probe();
    if (!fitted && kept_split_for_drafter && plain_experts &&
        restart_mapped(probe == Probe::plain ? std::string("where plain decoding does not load either")
                                             : split_name(*plain_experts) + ", which leaves it no room"))
      continue;
    if (!fitted) {
      if (probe == Probe::plain && drafter_model) model_ = std::move(drafter_model);
      // The file's next drafter before the error (#114), from the fit's start (advance).
      if (!settled && advance()) {
        log::warn("flyx: tight VRAM during load (%s); retrying with the model file's drafter %s", attempt_err.c_str(),
                  opt_.drafter.c_str());
        continue;
      }
      *err = attempt_err;
      if (kept_for_drafter)
        *err += " Beside --drafter " + opt_.drafter + ", prefill passes stay " + std::to_string(prefill_chunk_) +
                " rows: shorter ones could make its tokens differ from plain decoding's.";
      if ((kept_split_for_drafter && plain_experts) || probe == Probe::plain)  // plain decoding's own load failed too
        *err += split_for_drafter(-1);
      if (fitter.host_limited())
        *err += " Host memory limits it too: the weights that would leave the GPU need more than the " +
                std::to_string(fitter.last_host_room() >> 20) + " MiB the available RAM leaves them (less --ram-reserve" +
                (session_host_least ? ", the host reservation and the " + std::to_string(session_host_least >> 20) +
                                          " MiB a session keeps there)."
                                    : " and the host reservation).");
      return false;
    }
    log::warn("flyx: tight VRAM during load (%s); retrying with: %s", attempt_err.c_str(),
              probe == Probe::plain && !load_adjustments_.size()     ? "the target alone, for plain decoding's split"
              : load_adjustments_.empty()                            ? "the same split"
                                                                     : load_adjustments_.back().detail.c_str());
  }

  if (probe_split) {
    // A split found by loading the target in this process does not stand: plain decoding's own load, in a process
    // with a few tens of MB more or less free memory, can settle at another (Inkling-2-Mini NVFP4 at 512K beside
    // DSpark on an RTX 5070 Ti: 109 here, 118 alone), and a drafter at the split found here would then decode with
    // other experts on the CPU.  The load fails naming the split the drafter fits, which --gpu-experts gives both.
    *err = "Not enough VRAM for the target's experts at plain decoding's split beside the drafter." +
           split_for_drafter(resident_experts);
    plans_.free(api_);
    if (bm_) {
      api_->close(bm_);
      bm_ = nullptr;
    }
    budget_ = plan::Budget{};
    ledger_.set_budget(0);
    return false;
  }

  // Record effective active drafter weight precision directly from the backend (ABI 48).
  if (drafter_ != "none" && api_->draft_weights) {
    if (const char* dw = api_->draft_weights(bm_); dw && *dw) active_draft_weights_ = dw;
  }

  if (opt_.verbose && has_vision()) log::info("flyx: vision encoder loaded");
  full_session_.layout = budget_.layout;
  if (api_->seq_size(bm_, &full_session_.layout, &full_session_.size) != 0) {
    *err = api_->last_error();
    return false;
  }
  budget_.session_bytes = full_session_.size.device;
  budget_.session_host_bytes = full_session_.size.host;
  budget_.session_host_mapped = full_session_.size.host_mapped;
  // --kv-ram 0 disables KV offload. All-device layouts can still have mandatory host checkpoint slabs.
  plan::KvTiers host = tiers;
  host.ram = opt_.kv_ram == 0 ? -1 : opt_.kv_ram;
  host.reserved = opt_.host_reserved;
  host.ram_reserve = opt_.ram_reserve;
  host_ledger_.set_budget(opt_.kv_ram == 0 ? plan::host_budget(host) : budget_.host_budget);
  if (full_session_.size.host_mapped > full_session_.size.host ||
      (ledger_.budget() && full_session_.size.device > budget_.sessions_room)) {
    *err = "backend session bill exceeds the planned device or mapped-host budget";
    return false;
  }
  if (full_session_.size.host > host_room()) {
    *err = "not enough host memory for the session's K/V and checkpoints (" + gb(full_session_.size.host) + ", " +
           gb(host_room()) + " left" +
           (resident_experts >= 0 || resident_layers >= 0 ? " beside the weights the GPU leaves there)" : ")");
    return false;
  }
  wanted_ctx_ = asked_ctx;
  setup_request_plans(loaded_tiers, resident_experts, fit_experts, plan_switch, make_open_options(), clean_backend_opts,
                      session_limit);
  if (opt_.verbose)
    log::info("flyx: prefill passes of %d rows, %.1f MiB shared workspace", prefill_chunk_,
              double(budget_.workspace.bytes()) / (1 << 20));
  log_memory_plan(asked_ctx);
  if (!load_adjustments_.empty()) {
    log::warn("flyx: adjusted load for available VRAM:");
    for (const LoadAdjustment& a : load_adjustments_) log::warn("flyx:   - %s", a.detail.c_str());
    const std::string dw_tag = active_draft_weights_.empty() ? "" : (" (" + active_draft_weights_ + ")");
    log::warn("flyx: active config: drafter=%s%s, vision=%s, context=%d", drafter_.c_str(), dw_tag.c_str(),
              has_vision() ? opt_.vision_device.c_str() : "off", opt_.max_ctx);
  }
  if (opt_.plan_shadow && api_->plan_facts && api_->estimate_load) {
    // The chooser's candidates and their layouts (shadow mode: it logs, the load's plan runs).
    std::unique_ptr<interfaces::Model> plain_target;
    PlanShadow::LoadState ps;
    ps.api = api_;
    ps.bm = bm_;
    ps.model = model_.get();
    ps.tiers = tiers;
    ps.budget = &budget_;
    ps.free_vram = device_.mem_free;
    ps.total_vram = device_.mem_total;
    ps.device_reserve = device_reserve(device_.mem_total);
    ps.prefill_chunk = prefill_chunk_;
    ps.prefill_align = prefill_align_;
    ps.max_ctx = opt_.max_ctx;
    ps.resident_experts = resident_experts;
    ps.has_drafter = model_->drafters() > 0 && opt_.speculative;
    ps.cpu_split_refused = cold_path_mapped;
    ps.live = opt_.plan_live;
    ps.calibration_file = opt_.plan_calibration;
    ps.verbose = opt_.verbose;
    ps.estimate = [&](const std::string& extra, bool plain, flyx_load_estimate* out) {
      const interfaces::Model* m = model_.get();
      if (plain && (model_->drafters() > 0 || model_->vision())) {
        if (!plain_target) {
          interfaces::ModelOptions base = mo;
          base.drafter = "none";
          base.speculative = false;
          base.vision = false;
          std::string why;
          plain_target = interfaces::open_model(file_, base, &why);
        }
        if (!plain_target) return false;
        m = plain_target.get();
      }
      flyx_open_options oo = make_open_options();
      const std::string opts = clean_backend_opts.empty() ? extra : clean_backend_opts + "," + extra;
      oo.options = opts.c_str();
      *out = {};
      return api_->estimate_load(&m->desc(), &oo, device_.mem_free, device_.mem_total, out) == 0;
    };
    plan_shadow_ = std::make_unique<PlanShadow>();
    if (!plan_shadow_->init(ps)) plan_shadow_.reset();
  }
  t[6] = os::now_ms();
  if (opt_.verbose)
    log::info("flyx: load %.2f s: file %.2f s (%s), tokenizer and chat template %.2f s, backend library "
              "%.2f s, model %.2f s, backend open %.2f s, plans %.2f s, rounds timed %.2f s, memory %.2f s",
              (t[6] - t[0]) / 1000, (t[1] - t[0]) / 1000, ahead.what().c_str(), (t[2] - t[1]) / 1000,
              (t[3] - t[2]) / 1000, (t[4] - t[3]) / 1000, (t[5] - t[4]) / 1000, lower_ms_ / 1000, timed_ms_ / 1000,
              std::max(0.0, t[6] - t[5] - lower_ms_ - timed_ms_) / 1000);
  return true;
}

std::string Engine::round_name(size_t i) const {
  const int d = plans_.drafters[i];
  const std::string width = std::to_string(plans_.widths[i]);
  if (d >= 0 && plans_.widths[i] == 0) return std::string(model_->drafter_name(d)) + " warm-up";
  return d < 0 ? width : std::string(model_->drafter_name(d)) + (plans_.drafter_trees[i] ? " tree " : " ") + width;
}

plan::SessionPlan Engine::plan_for_capacity(int capacity) const {
  // ABI 56 permits draft windows and their rollback policy to depend on the sequence capacity.
  if (model_->drafters() > 0) return full_session_;
  return plan::plan_for_capacity(api_, bm_, full_session_, capacity,
                                 ledger_.budget() ? budget_.sessions_room : UINT64_MAX, host_room());
}

void Engine::setup_request_plans(const plan::KvTiers& tiers, int resident_experts, bool fit_experts, bool requested,
                                 const flyx_open_options& open, const std::string& open_text, int session_limit) {
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    dyn_ = DynamicPlans{};
    plan_weights_.clear();
  }
  auto off = [&](const char* why) {
    dyn_.off_why = why;
    if (opt_.verbose) log::info("flyx: per-request plans off: %s", why);
  };
  if (!requested) return off("plan_switch=off");
  if (!api_->set_expert_residency || !api_->estimate_load) return off("the backend moves no expert residency");
  if (!fit_experts) return off("--gpu-experts gives the split");
  if (opt_.kv_gpu >= 0 || opt_.kv_copy_gpu >= 0) return off("--kv-gpu or --kv-copy-gpu gives the K/V's placement");
  if (!opt_.elastic_load) return off("the elastic load is off");
  dyn_.open = open;
  dyn_.open_text = open_text;
  dyn_.estimate_free = device_.mem_free;
  dyn_.estimate_total = device_.mem_total;
  flyx_open_options o = open;
  o.options = dyn_.open_text.c_str();
  flyx_load_estimate est{}, whole{};
  if (api_->estimate_load(&model_->desc(), &o, dyn_.estimate_free, dyn_.estimate_total, &est) != 0 ||
      est.experts_per_layer <= 0)
    return off("the model has no expert axis");
  if (est.cpu_experts) return off("cold experts on the CPU: the split changes the tokens");
  // The CPU path keeps its cold experts in its own slots and host copies; the backend moves mapped experts' residency
  // alone (set_expert_residency), so a plan there would park the session only to be refused.  Under q8x the CPU path
  // gives the GPU's bits at every split, so the estimate's cpu_experts does not say it is loaded: the backend's facts
  // do.
  if (flyx_plan_facts facts{}; api_->plan_facts && api_->plan_facts(bm_, &facts) == 0 && facts.path == 3)
    return off("cold experts on the CPU path: the backend moves mapped experts' residency alone");
  o.gpu_experts_plus_one = flyx_encode_cap(-1);
  if (api_->estimate_load(&model_->desc(), &o, dyn_.estimate_free, dyn_.estimate_total, &whole) != 0) whole = est;
  dyn_.shape = joint_shape(*model_, est, budget_.layout.method, budget_.layout.method_arg);
  if (dyn_.shape.moe_visits == 0 || dyn_.shape.experts <= 0) return off("no routed experts a round reads");
  dyn_.tiers = tiers;
  dyn_.experts = dyn_.load_experts = resident_experts >= 0 ? resident_experts : est.experts_per_layer;
  dyn_.high = std::min(dyn_.shape.experts, std::max(whole.experts_per_layer, dyn_.experts));
  dyn_.base_rows = prefill_base();
  // As many full-context sessions as the load's widening keeps (widen_prefill: --sessions N, else 2, at most what the
  // sessions' room holds), each at the load's placement: a candidate's own placement takes all the room it is given
  // (more positions on the GPU), so it cannot be the measure (at --ctx 1048576 it refused every wider pass).
  dyn_.planned = session_limit > 0 ? session_limit : 2;
  if (const uint64_t one = full_session_.size.device) {
    const uint64_t kept = std::min<uint64_t>(uint64_t(dyn_.planned), budget_.sessions_room / one);
    dyn_.planned = int(kept);
    dyn_.planned_room = kept * one;
  }
  dyn_.widths = opt_.prefill_chunk <= 0 && budget_.workspace.bytes() > 0;
  if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0 && !workspace_at_.count(prefill_chunk_))
    workspace_at_[prefill_chunk_] = mi.workspace;
  dyn_.on = true;
  plan_refresh_routes();
  plan_seed_link();
  if (opt_.verbose)
    log::info("flyx: per-request plans on: %d of %d experts a layer resident, at most %d (policy: %.0f%% of a request "
              "and %.0fx the switch over %d requests); wider prompt passes leave %d full-context sessions %.2f GB",
              dyn_.experts, dyn_.shape.experts, dyn_.high, dyn_.policy.min_gain * 100, dyn_.policy.cost_factor,
              dyn_.policy.horizon, dyn_.planned, double(dyn_.planned_room) / 1e9);
}

bool Engine::session_plan(const flyx_seq_layout& layout, plan::SessionPlan* out, std::string* err) const {
  const flyx_seq_layout& loaded = full_session_.layout;
  if (layout.method != loaded.method || layout.method_arg != loaded.method_arg ||
      layout.strata_from != loaded.strata_from)
    return *err = "another K/V method, copy or AUTO switch than the loaded sessions'", false;
  *out = {};
  out->layout = layout;
  if (api_->seq_size(bm_, &layout, &out->size) != 0) {
    const char* detail = api_->last_error();
    return *err = std::string("seq_size: ") + (detail && *detail ? detail : "refused"), false;
  }
  return true;
}

bool Engine::reserve_session(const plan::SessionPlan& plan, Lease* gpu, Lease* host, std::string* err) {
  static std::atomic<uint64_t> next_id{1};
  const auto owner = std::to_string(next_id++);
  std::lock_guard<std::mutex> lock(session_mu_);
  // A zero host budget means no host bytes (the device ledger also supports an unknown budget).
  if (plan.size.host > host_ledger_.available()) {
    *err = "not enough host memory for another session's K/V and checkpoints (--kv-ram)";
    return false;
  }
  Lease device = ledger_.reserve("session", owner, plan.size.device, err);
  if (!device) {
    *err = "not enough GPU memory for another session: " + *err;
    return false;
  }
  *host = host_ledger_.reserve("session", owner, plan.size.host, err);
  if (!*host) return false;
  *gpu = std::move(device);
  host_mapped_.fetch_add(plan.size.host_mapped);
  return true;
}

int Engine::sessions_that_fit() const {
  uint64_t n = ledger_.budget() && budget_.session_bytes ? ledger_.available() / budget_.session_bytes : 1 << 20;
  if (budget_.session_host_bytes)
    n = std::min(n, host_ledger_.available() / budget_.session_host_bytes);
  return static_cast<int>(std::min<uint64_t>(n, std::numeric_limits<int>::max()));
}

std::string Engine::memory_report() const {
  std::string r = ledger_.report() + " | one session (" + std::to_string(opt_.max_ctx) + " tokens) " +
                  gb(budget_.session_bytes);
  if (budget_.layout.device_positions < opt_.max_ctx)
    r += " on the GPU (K/V of " + std::to_string(budget_.layout.device_positions) + " tokens) and " +
         gb(budget_.session_host_bytes) + " in host memory";
  return r;
}

int Engine::image_token_budget_for(int max_ctx, int vision_max_tokens, const std::string& detail) {
  const int avail = std::max(256, prompt_limit(max_ctx) - 256);
  std::string norm;
  if (!interfaces::normalize_image_detail(detail, &norm, nullptr)) norm = "auto";
  int budget = 0;
  if (norm == "low") {
    budget = std::min(256, avail);
  } else if (norm == "high") {
    budget = std::min(4096, avail);
  } else {
    // Keep per-image auto budget independent of conversation image count so adding an image on a later
    // turn never changes earlier turns' VisionCache keys or invalidates their KV/GDN prefix cache.
    budget = std::min(2048, std::max(256, avail / 2));
  }
  if (vision_max_tokens > 0) budget = std::min(budget, vision_max_tokens);
  return std::max(16, budget);
}

int Engine::image_token_budget(const std::string& detail, size_t /*n_images*/) const {
  return image_token_budget_for(opt_.max_ctx, opt_.vision_max_tokens, detail);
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

  const double t_enc0 = os::now_ms();
  interfaces::RgbImage rgb;
  if (!vision::decode_image_bytes(img.bytes.data(), img.bytes.size(), &rgb, err, model_->vision()->alpha_background())) {
    if (client_error) *client_error = true;
    return false;
  }
  rgb.sha256 = img.sha256;

  interfaces::PreparedMedia pm;
  if (!model_->vision()->preprocess(rgb, max_tokens, &pm, err)) {
    if (client_error) *client_error = true;
    return false;
  }
  if (pm.n_patches <= 0 || pm.patch_dim <= 0 || pm.tokens.empty() || pm.n_embeds <= 0)
    return fail_client("vision preprocess produced empty output");
  const double t_pre = os::now_ms();

  flyx_vision_input vi{};
  vi.patches = pm.patches.data();
  vi.n_patches = pm.n_patches;
  vi.patch_dim = pm.patch_dim;
  vi.grid_thw = pm.grid_thw.empty() ? nullptr : pm.grid_thw.data();
  vi.n_grids = static_cast<int32_t>(pm.grid_thw.size() / 3);
  vi.cu_seqlens = pm.cu_seqlens.size() >= 2 ? pm.cu_seqlens.data() : nullptr;
  vi.n_segs = pm.cu_seqlens.size() >= 2 ? static_cast<int32_t>(pm.cu_seqlens.size() - 1) : 0;

  const int expected_rows = pm.n_embeds;
  const int out_h = model_->vision()->out_hidden() > 0 ? model_->vision()->out_hidden() : model_->desc().hidden;
  auto cv = std::make_shared<vision::CachedVision>();
  cv->embeds.resize(size_t(expected_rows) * size_t(out_h));
  int32_t got_rows = 0;
  if (api_->encode_vision(plans_.vision, &vi, cv->embeds.data(), expected_rows, &got_rows) != 0)
    return fail_internal(std::string("encode_vision: ") + api_->last_error());
  if (got_rows != expected_rows)
    return fail_internal("encode_vision: produced " + std::to_string(got_rows) + " rows, expected " +
                         std::to_string(expected_rows));
  if (opt_.verbose) {
    const double t_end = os::now_ms();
    log::info("flyx: vision encode %dx%d -> %d patches -> %d tokens: %.1f ms (preprocess %.1f ms, ViT %.1f ms)",
              rgb.width, rgb.height, pm.n_patches, got_rows, t_end - t_enc0, t_pre - t_enc0, t_end - t_pre);
  }
  cv->tokens = std::move(pm.tokens);
  cv->embed_offsets = std::move(pm.embed_offsets);
  cv->n_embeds = pm.n_embeds;
  cv->grid_thw = std::move(pm.grid_thw);
  cv->out_hidden = out_h;
  vision_cache_.put(key, cv);
  *out = std::move(cv);
  return true;
}

}  // namespace flyx
