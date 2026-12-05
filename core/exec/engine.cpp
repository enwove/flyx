// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/engine.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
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

#include "core/exec/generation.h"
#include "core/interfaces/atomic_file.h"
#include "core/interfaces/options.h"
#include "core/modelfile/load_reads.h"
#include "core/os/env.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/budget.h"
#include "core/plan/joint_fit.h"
#include "core/plan/load_fit.h"
#include "core/plan/pass_width.h"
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

std::mutex g_open_model_mu;
OpenModelFn g_open_model_override;

std::unique_ptr<interfaces::Model> open_model_desc(const ModelFile& file, const interfaces::ModelOptions& mo,
                                                   std::string* err) {
  OpenModelFn fn;
  {
    std::lock_guard<std::mutex> lock(g_open_model_mu);
    fn = g_open_model_override;
  }
  if (fn) return fn(file, mo, err);
  return interfaces::open_model(file, mo, err);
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
    if (seen.insert(v->data).second) n += v->nbytes;
  }
  return n;
}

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
// tried in turn when it gets a shorter context than asked or streams target layers from RAM (*later; Engine::load
// keeps the longest context, then the most target layers on the GPU).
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
            words.size() > 1 ? " for a longer context or more target layers on the GPU)" : "");
  return true;
}

Engine::~Engine() {
  if (api_) {
    if (loan_.wide_plan) {
      api_->plan_free(loan_.wide_plan);
      loan_.wide_plan = nullptr;
    }
    loan_.ws_lease.release();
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
    if (const auto v = os::env_bool(env::kLookup)) {
      o->lookup = *v;
      o->lookup_given = true;
    }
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
  if (const std::string v = os::getenv_str(env::kLoadReads); v == "off") o->load_reads = -1;
  else if (v == "on") o->load_reads = 1;
  else if (v == "auto") o->load_reads = 0;
  if (o->plan_calibration.empty()) o->plan_calibration = os::getenv_str(env::kPlanCalibration);
}

namespace {

// A session's room past the load estimate's (the round graphs' room, which only the plans lowered size), as a load that
// reopened for it measured it, kept between loads of a configuration in the strata profile cache's directory: a file a
// configuration, named by its key's hash, holding the key and the bytes.  A key that is not the file's, or a file that
// does not read, is none.
std::string session_room_path(const std::string& dir, const std::string& key) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (const char c : key) h = (h ^ uint8_t(c)) * 1099511628211ull;
  char name[48];
  std::snprintf(name, sizeof(name), "/session-room-%016llx.txt", static_cast<unsigned long long>(h));
  return dir + name;
}

constexpr size_t kMaxCacheFileBytes = 64u << 10;  // key + one number is < 1 KiB; larger files are not cache records

std::optional<uint64_t> read_session_room(const std::string& dir, const std::string& key) {
  if (dir.empty() || key.empty()) return std::nullopt;
  const auto text = interfaces::read_small_file(os::to_path(session_room_path(dir, key)), kMaxCacheFileBytes);
  if (!text) return std::nullopt;
  std::istringstream in(*text);
  std::string stored;
  uint64_t bytes = 0;
  if (!std::getline(in, stored)) return std::nullopt;
  if (!stored.empty() && stored.back() == '\r') stored.pop_back();
  if (stored != key || !(in >> bytes)) return std::nullopt;
  return bytes;
}

void write_session_room(const std::string& dir, const std::string& key, uint64_t bytes) {
  if (dir.empty() || key.empty()) return;
  interfaces::write_file_atomic(os::to_path(session_room_path(dir, key)),
                                key + "\n" + std::to_string(bytes) + "\n");
}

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
bool load_cost_record(const std::string& dir, const std::string& key, CostRecord* out) {
  if (dir.empty() || key.empty()) return false;
  const auto text = interfaces::read_small_file(os::to_path(cost_record_path(dir, key)), kMaxCacheFileBytes);
  if (!text) return false;
  std::istringstream f(*text);
  std::string k, v;
  if (!std::getline(f, k)) return false;
  if (!k.empty() && k.back() == '\r') k.pop_back();
  if (k != key || !std::getline(f, v)) return false;
  if (!v.empty() && v.back() == '\r') v.pop_back();
  int pick = 0;
  CostRecord r;
  if (std::sscanf(v.c_str(), "%d %d %d %d", &pick, &r.experts, &r.rows, &r.strata_from) != 4 || r.strata_from < 0)
    return false;
  r.pick = pick != 0;
  if (r.pick && (r.experts < 0 || r.rows <= 0)) return false;
  *out = r;
  return true;
}
void store_cost_record(const std::string& dir, const std::string& key, const CostRecord& r) {
  if (dir.empty() || key.empty() || r.strata_from < 0) return;
  if (r.pick && (r.experts < 0 || r.rows <= 0)) return;
  std::ostringstream out;
  out << key << '\n' << (r.pick ? 1 : 0) << ' ' << r.experts << ' ' << r.rows << ' ' << r.strata_from << '\n';
  interfaces::write_file_atomic(os::to_path(cost_record_path(dir, key)), out.str());
}

constexpr int kPassComputeSamples = 2;
constexpr double kPassComputeMaxSpread = 0.25;
constexpr double kPassComputeBudgetMs = 4000.0;
constexpr size_t kMaxPassComputePoints = 32;
constexpr int kMaxPassComputeRows = 1 << 20;
constexpr double kMaxPassComputeMs = 600000.0;
constexpr uint64_t kRefitVramCreditCapBytes = 128ull << 20;
constexpr int kPassComputeStaleStreak = 3;
constexpr double kPassComputeStaleMinMs = 25.0;
constexpr double kPassComputeStaleRelDiff = 0.40;

std::string sanitize_key_field(std::string s) {
  for (char& c : s) {
    if (c == '\r' || c == '\n' || c == '|') c = ' ';
  }
  return s;
}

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

// 0 when fully resident; otherwise 1..8 (octile of offloaded fraction) so distinct offload regimes never share a
// pass-compute cache entry whose DMA-compute overlap differs.
int offload_bucket(int active, int total) {
  if (total <= 0 || active < 0 || active >= total) return 0;
  const int offloaded = total - active;
  return 1 + int((7ll * offloaded) / total);
}

std::string pass_compute_path(const std::string& dir, const std::string& key) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (const char c : key) h = (h ^ uint8_t(c)) * 1099511628211ull;
  char name[48];
  std::snprintf(name, sizeof(name), "/pass-compute-%016llx.txt", static_cast<unsigned long long>(h));
  return dir + name;
}

std::optional<plan::PassCompute> read_pass_compute(const std::string& dir, const std::string& key) {
  if (dir.empty() || key.empty()) return std::nullopt;
  const auto text = interfaces::read_small_file(os::to_path(pass_compute_path(dir, key)), kMaxCacheFileBytes);
  if (!text) return std::nullopt;
  std::istringstream in(*text);
  std::string stored;
  if (!std::getline(in, stored)) return std::nullopt;
  if (!stored.empty() && stored.back() == '\r') stored.pop_back();
  if (stored != key) return std::nullopt;
  plan::PassCompute out;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    std::istringstream ls(line);
    int rows = 0;
    double ms = 0;
    std::string extra;
    if (!(ls >> rows >> ms) || (ls >> extra)) return std::nullopt;
    if (rows <= 0 || rows > kMaxPassComputeRows || !std::isfinite(ms) || ms < 0 || ms > kMaxPassComputeMs)
      return std::nullopt;
    if (out.has(rows) || out.points.size() >= kMaxPassComputePoints) return std::nullopt;
    out.set(rows, ms);
  }
  if (out.empty()) return std::nullopt;
  return out;
}

void write_pass_compute(const std::string& dir, const std::string& key, const plan::PassCompute& c) {
  if (dir.empty() || key.empty() || c.empty() || c.points.size() > kMaxPassComputePoints) return;
  std::string body = key + "\n";
  for (const auto& pt : c.points) {
    if (pt.rows <= 0 || pt.rows > kMaxPassComputeRows || !std::isfinite(pt.ms) || pt.ms < 0 ||
        pt.ms > kMaxPassComputeMs)
      return;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%d %.17g\n", pt.rows, pt.ms);
    body += buf;
  }
  interfaces::write_file_atomic(os::to_path(pass_compute_path(dir, key)), body);
}

// The drafter-free load's answer (Engine::PlainLoad), kept between loads beside the pass-compute records: what a
// drafted or lookup load of a QSA MoE model needs of plain decoding's own load (its QSA K/V store, its experts'
// arithmetic), and the free GPU and host memory a later load takes it at.  A drafted load copies the store (rounded:
// qsa_host=1, else qsa_host_store=exact) and, where the experts' arithmetic is not the CPU's, only that: the expert
// count then names the split in messages (ExpertArithmetic::matches), and a record of CPU arithmetic is never taken.
// The bounds rest on the placement premise: where plain decoding's placement (its weights and workspace) still fits
// beside its session, it is the placement plain decoding makes, so the store follows the session's layout alone.  How
// far that reaches is the backend's own pricing of the session (seq_size) against what the placement left
// (plain_probe_bounds).  Where the process's page-locked memory is capped (Windows' WDDM budget), the session's place
// follows the cap too: a session that pins past it is not placed (--ctx max steps down, a load of a given context falls
// back to the GPU's), so a shorter context may sit on the GPU whole and read every position exactly.  pin_need is what
// that load pins, its own pins and its session's, beside what the process held before it opened; 0 where no cap moves
// the answer (nothing capped it, or a store that does not round).  runtime: what that load held of the GPU past its
// weights and workspace (Engine::MemoryBounds), for a drafted load's open to give the free memory plain decoding's would
// place at (UINT64_MAX: not known).
struct PlainProbeRecord {
  bool rounded_qsa = false;
  int experts = -1;  // -1: the load reported no expert arithmetic
  bool cpu_arithmetic = false;
  uint64_t vram_lo = 0, vram_hi = 0, ram_lo = 0, ram_hi = 0, pin_need = 0, runtime = UINT64_MAX;
  bool holds(uint64_t vram_now, uint64_t ram_now) const {
    return vram_lo <= vram_now && vram_now <= vram_hi && ram_lo <= ram_now && ram_now <= ram_hi;
  }
};

// Whether the cap on the process's page-locked memory (cap_now, 0: none) leaves a drafter-free load room for pin_need
// beside what the process held before it opened (usage_before).
bool pins_hold(uint64_t pin_need, uint64_t usage_before, uint64_t cap_now) {
  return pin_need == 0 || cap_now == 0 || (cap_now >= usage_before && cap_now - usage_before >= pin_need);
}

std::string plain_probe_path(const std::string& dir, const std::string& key) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (const char c : key) h = (h ^ uint8_t(c)) * 1099511628211ull;
  char name[48];
  std::snprintf(name, sizeof(name), "/plain-probe-%016llx.txt", static_cast<unsigned long long>(h));
  return dir + name;
}

std::optional<PlainProbeRecord> read_plain_probe(const std::string& dir, const std::string& key) {
  if (dir.empty() || key.empty()) return std::nullopt;
  const auto text = interfaces::read_small_file(os::to_path(plain_probe_path(dir, key)), kMaxCacheFileBytes);
  if (!text) return std::nullopt;
  std::istringstream in(*text);
  std::string stored, line;
  if (!std::getline(in, stored)) return std::nullopt;
  if (!stored.empty() && stored.back() == '\r') stored.pop_back();
  if (stored != key || !std::getline(in, line)) return std::nullopt;
  std::istringstream ls(line);
  PlainProbeRecord r;
  int rounded = 0, cpu = 0;
  std::string extra;
  if (!(ls >> rounded >> r.experts >> cpu >> r.vram_lo >> r.vram_hi >> r.ram_lo >> r.ram_hi >> r.pin_need >>
        r.runtime) ||
      (ls >> extra) ||
      (rounded != 0 && rounded != 1) || (cpu != 0 && cpu != 1) || r.experts < -1 || r.vram_lo > r.vram_hi ||
      r.ram_lo > r.ram_hi)
    return std::nullopt;
  r.rounded_qsa = rounded == 1;
  r.cpu_arithmetic = cpu == 1;
  return r;
}

std::string plain_probe_text(const std::string& key, const PlainProbeRecord& r) {
  char line[224];
  std::snprintf(line, sizeof(line), "%d %d %d %llu %llu %llu %llu %llu %llu\n", r.rounded_qsa ? 1 : 0, r.experts,
                r.cpu_arithmetic ? 1 : 0, static_cast<unsigned long long>(r.vram_lo),
                static_cast<unsigned long long>(r.vram_hi), static_cast<unsigned long long>(r.ram_lo),
                static_cast<unsigned long long>(r.ram_hi), static_cast<unsigned long long>(r.pin_need),
                static_cast<unsigned long long>(r.runtime));
  return key + "\n" + line;
}

void write_plain_probe(const std::string& dir, const std::string& key, const std::string& text) {
  if (dir.empty() || key.empty() || text.empty()) return;
  interfaces::write_file_atomic(os::to_path(plain_probe_path(dir, key)), text);
}

void forget_plain_probe(const std::string& dir, const std::string& key) {
  if (dir.empty() || key.empty()) return;
  std::error_code ec;
  std::filesystem::remove(os::to_path(plain_probe_path(dir, key)), ec);
}

// Every load option a drafter-free load reads (the environment's applied), for the key of its kept answer: a change of
// any of them is another load.  The drafter's own fields are the caller's (a drafter-free load clears them).
std::string load_options_key(EngineOptions o) {
  apply_environment(&o);
  std::ostringstream k;
  auto list = [&](const std::vector<std::string>& v) {
    for (const std::string& s : v) k << sanitize_key_field(s) << ";";
  };
  k << "ctx " << o.max_ctx << " " << o.ctx_given << " " << o.ctx_max << "|backend " << sanitize_key_field(o.backend)
    << " " << sanitize_key_field(o.backend_dir) << "|drafter " << o.speculative << " " << sanitize_key_field(o.drafter)
    << " ";
  list(o.drafter_files);
  k << "|new " << o.max_new_tokens << "|shards ";
  list(o.shards);
  k << "|lora " << sanitize_key_field(o.lora_file) << "|mmproj " << sanitize_key_field(o.mmproj_file) << "|quality "
    << o.prefer_quality << "|vision " << o.vision << " " << sanitize_key_field(o.vision_device) << " "
    << sanitize_key_field(o.vision_quant) << " " << o.vision_max_tokens << "|ple " << o.ple_placement << " "
    << o.ple_hot_bytes << "|prefill " << o.prefill_chunk << "|kv " << o.kv << " " << o.kv_gpu << " " << o.kv_ram << " "
    << sanitize_key_field(o.kv_method) << " " << o.kv_copy_gpu << "|reserve " << o.host_reserved << " "
    << o.vram_reserve << " " << o.ram_reserve << "|split " << o.gpu_experts << " " << o.gpu_layers << "|joint "
    << sanitize_key_field(o.joint_fit) << "|plans " << sanitize_key_field(o.plan_switch) << " " << o.plan_shadow << " "
    << o.plan_live << " " << sanitize_key_field(o.plan_calibration) << "|width " << o.width << " cycle";
  for (const size_t c : o.cycle) k << " " << c;
  k << "|options " << sanitize_key_field(o.backend_options) << "|act " << sanitize_key_field(o.activations)
    << "|chat " << sanitize_key_field(o.chat_template) << " " << o.chat_native << "|rounds " << o.lookup << " "
    << o.draft_trees << " " << o.adaptive << " " << o.learn_costs << "|elastic " << o.elastic_load << " "
    << o.wide_prefill_cpu;
  return k.str();
}

// What the joint fit reads of a model (core/plan/joint_fit.h): its decode round's MoE visits (looped layers count each
// visit), their routed experts and an expert's mean bytes over them, the low-bit copy's bytes a position and state
// (none for exact K/V), its full-attention states and the estimate's exact K/V bytes a position, of them the QSA
// layers' (their K/V `kv_fp8` or binary16, and their index keys).  `kv_fp8` has no default: a call that left it out
// priced FP8 K/V's QSA layers as binary16 (#140's cost_fit, before 00744d73).
plan::JointShape joint_shape(const interfaces::Model& model, const flyx_load_estimate& est, int method, int bits,
                             bool kv_fp8, std::string_view options) {
  const flyx_model_desc& d = model.desc();
  plan::JointShape s = plan::joint_cache_shape(d, est, method, bits, kv_fp8, options);
  double experts = 0;
  for (const flyx_node& n : model.round_program(0, -1, false)) {
    if (n.block < 0 || n.block >= d.n_blocks) continue;
    if (d.blocks[n.block].kind == FLYX_BLOCK_MOE) {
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
  }
  if (s.moe_visits) s.expert_bytes = experts / s.moe_visits;
  return s;
}

// Three short diverse prompts (prose, code, technical Q&A) for offload drafter acceptance calibration so acceptance
// is not measured on a single prompt genre.
std::vector<std::vector<int32_t>> make_calibration_prompts(const Tokenizer& tok) {
  static constexpr const char* kTexts[3] = {
      "The quick brown fox jumps over the lazy dog. In the beginning was the word, and "
      "the word was with the engine, and the engine was fast. When the evening "
      "came, the travellers",
      "def binary_search(items, target):\n"
      "    lo, hi = 0, len(items) - 1\n"
      "    while lo <= hi:\n"
      "        mid = (lo + hi) // 2\n"
      "        if items[mid] == target:\n"
      "            return mid\n",
      "Question: Why does caching reduce memory bandwidth pressure in a processor?\n"
      "Answer: Because frequently accessed data stays close to the execution units, avoiding",
  };
  std::vector<std::vector<int32_t>> prompts;
  prompts.reserve(3);
  const int vocab = std::max(1, tok.n_tokens());
  for (int p = 0; p < 3; ++p) {
    std::vector<int32_t> ids = tok.encode(kTexts[p]);
    if (ids.size() > 64) ids.erase(ids.begin(), ids.end() - 64);
    if (ids.size() < 4) {
      ids.clear();
      for (int k = 0; k < 16; ++k) ids.push_back((1 + p * 7 + k) % vocab);
    }
    prompts.push_back(std::move(ids));
  }
  return prompts;
}

// The fewest bytes one expert takes in any expert plane the target's rounds read (a routed expert tensor's bytes over
// its experts); 0 where there is none.
uint64_t expert_plane_stride(const interfaces::Model& model) {
  const flyx_model_desc& d = model.desc();
  uint64_t least = 0;
  for (const flyx_node& n : model.round_program(0, -1, false)) {
    if (n.block < 0 || n.block >= d.n_blocks || d.blocks[n.block].kind != FLYX_BLOCK_MOE) continue;
    const flyx_moe_block& f = d.blocks[n.block].moe;
    if (f.n_experts <= 0) continue;
    for (int w : {f.gate_up, f.down, f.separate_gate_up ? f.gate : -1, f.separate_gate_up ? f.up : -1})
      if (w >= 0 && w < d.n_weights && d.weights[w].t)
        if (const uint64_t s = d.weights[w].t->nbytes / uint64_t(f.n_experts); s && (!least || s < least)) least = s;
  }
  return least;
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
                  flyx_device_info* out_info, std::string* err, std::string* out_path) {
  if (out_path) out_path->clear();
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
      if (out_path) *out_path = path;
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
  std::string path;
  if (!open_backend(opt_, &lib_, &api_, &info, err, &path)) return false;  // lib_ stays loaded for the engine's lifetime
  // The build a measured figure was taken with (the measuring caches' keys): the library's file by path, size and
  // modification time, as files_id_ names the model's files.  A backend linked into the core (the standalone
  // executable) is the core's own file: one build of it is not the next.
  auto file_build = [](const std::string& file) {
    if (file.empty()) return std::string("?");
    std::error_code ec;
    const auto at = os::to_path(file);
    const auto size = std::filesystem::file_size(at, ec);
    const auto time = ec ? std::filesystem::file_time_type{} : std::filesystem::last_write_time(at, ec);
    return file + " " + (ec ? std::string("?") : std::to_string(size) + " " +
                                                 std::to_string(time.time_since_epoch().count()));
  };
  core_build_ = file_build(os::own_module_path());
  backend_build_ = path.empty() ? "built in " + core_build_ : file_build(path);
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

// Layer-major prompt passes (a backend option, prefill_rows_like): the passes the load settled on (the automatic size,
// a retry's cap, the widening into the room left, or --prefill-chunk) become as many rows as take the buffers those
// plain passes take, at most an anchor interval (a disk or prompt-prefix checkpoint comes at a pass's start).  Once,
// after the elastic fit, whose retries and widening reason in plain passes; the buffers take no more memory than the
// fit verified.  The same bits (numerics.md: K).
bool Engine::layer_major_passes(std::string* err) {
  if (!api_->prefill_rows_like || prefill_base() <= FLYX_MAX_ROWS) return true;
  int rows = std::min(int(api_->prefill_rows_like(bm_, prefill_chunk_, opt_.prefill_chunk > 0)), kAnchorTokens);
  rows = rows / prefill_align_ * prefill_align_;
  if (rows <= prefill_chunk_) return true;
  flyx_plan* wide = nullptr;
  if (plan::lower_prefill(api_, bm_, *model_, rows, &wide) != 0) {
    log::warn("flyx: layer-major prompt passes of %d rows did not lower (%s): passes of %d rows", rows,
              api_->last_error(), prefill_chunk_);
    if (plan::lower_prefill(api_, bm_, *model_, prefill_chunk_, &wide) != 0)  // the buffers the plan had
      return *err = std::string("prefill plan: ") + api_->last_error(), false;
    rows = prefill_chunk_;
  }
  api_->plan_free(plans_.prefill);
  plans_.prefill = wide;
  const bool widened = rows > prefill_chunk_;
  if (opt_.verbose && widened)
    log::info("flyx: layer-major prompt passes of up to %d rows in the memory of %d-row passes", rows, prefill_chunk_);
  if (widened) {
    // Keep the pre-widening round-tail grid (prefill_base): prefill_rows_like() sizes layer-major passes against
    // workspace that includes drafter tap buffers, so clearing unmerged_chunk_ shifts <= FLYX_MAX_ROWS tails
    // between plain and drafted loads (Gate 4 / Class K).
    unmerged_chunk_ = prefill_base();
    prefill_chunk_ = rows;
    layer_major_widened_ = true;
    workspace_at_.clear();
    if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0 && mi.workspace)
      workspace_at_[prefill_chunk_] = mi.workspace;
  } else {
    prefill_chunk_ = rows;
  }
  return true;
}

bool Engine::build_and_calibrate_plans(double* t_plans, double* t_rounds, std::string* err) {
  // Prefill passes run whole multiples of the backend's alignment (numerics.md: K).
  prefill_align_ = std::max(1, int(api_->prefill_align(bm_)));
  unmerged_chunk_ = 0;  // passes widen again (widen_prefill) from this attempt's own size, its workspace measured anew
  layer_major_widened_ = false;
  workspace_at_.clear();
  int chunk = opt_.prefill_chunk > 0 ? opt_.prefill_chunk : cost_rows_ > 0 ? cost_rows_ : auto_prefill_chunk();
  if (prefill_cap_ > 0) chunk = std::min(chunk, prefill_cap_);
  prefill_chunk_ = std::max(prefill_align_, chunk / prefill_align_ * prefill_align_);

  // Lookup rounds are speculation too: none when the caller asks for plain decoding.
  if (!plan::build(api_, bm_, *model_, prefill_chunk_, opt_.width, opt_.lookup && opt_.speculative, opt_.draft_trees,
                   &plans_, err, opt_.adaptive, lookup_max_width_))
    return false;
  if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0 && mi.workspace) {
    auto [at, fresh] = workspace_at_.emplace(prefill_chunk_, mi.workspace);
    if (!fresh) at->second = std::min(at->second, mi.workspace);
  }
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
  round_ms_se_.assign(plans_.widths.size(), 0.0);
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
  if (!calibrate_round_timings(err)) return false;
  *t_rounds = os::now_ms();
  return true;
}

bool Engine::calibrate_round_timings(std::string* err) {
  round_ms_.assign(plans_.widths.size(), 1.0);
  round_ms_se_.assign(plans_.widths.size(), 0.0);
  round_timed_.assign(plans_.widths.size(), false);
  round_ms_per_token_.assign(plans_.widths.size(), 0.0);
  round_ms_at_ = round_ms_again_at_ = 0;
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
  if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0 && mi.total) {
    scratch_keep_ = plan::effective_device_reserve(mi.total, os::gpu_memory_paged(), opt_.vram_reserve,
                                                    mi.reserve_floor, measure_vram_paid_);
  }
  lookup_ms_.clear();
  lookup_ms_se_.clear();
  lookup_timed_.clear();
  if (plans_.widths.size() > 1 || !plans_.given.empty()) {
    // Where a drafter's state follows its own rounds only (DV's canvas: its warm-up among the rounds), the controller
    // enters and leaves it by the rounds' costs at the context they run at: every round timed
    // twice, the faster kept, and again after a longer context.  Other models' rounds are timed once at the prompt's
    // context, the costs their choice was measured with: timed so too, Qwen3.5-4B NVFP4's (plain decoding and MTP 1 to
    // 7) took 3.8 s of a 5.6 s load instead of 1.2 of 3.1, the costs at 1024 tokens within 0.4 ms of those at 64.
    bool restarting = false;
    for (size_t i = 0; i < plans_.widths.size(); ++i)
      restarting = restarting || (plans_.drafters[i] >= 0 && plans_.widths[i] == 0);
    // When offloading weights with a drafter or prompt lookup under elastic loading, time kOffloadTimingReps (5)
    // independent repetitions and keep the sample mean + sample-mean SE so offload policy uses a matching Student-t
    // guard.  Not beside a kept MTP (mtp_kept_): no offload evaluation reads the timings, so they are timed as on a
    // load without one.
    const bool offload_multi = offloading_weights_ && (model_->drafters() > 0 || !plans_.given.empty()) &&
                               opt_.elastic_load && opt_.width < 0 && opt_.cycle.empty() &&
                               !(mtp_kept_ && model_->drafters() > 0);
    const int reps = offload_multi ? std::max(restarting ? 2 : 1, spec::kOffloadTimingReps) : (restarting ? 2 : 1);
    std::vector<spec::TimedGroup> groups = {{&plans_.rounds, &labels, "round", &round_ms_, reps, &round_timed_,
                                             offload_multi ? &round_ms_se_ : nullptr, 3}};
    std::vector<int32_t> lookup_drafts;
    if (!plans_.given.empty()) {
      if (!prompt.empty()) {
        // Feed diverse prose tokens from the calibration prompt (instead of repeated token 0) so sparse-MoE lookup
        // rounds route distinct tokens across experts as in real prompt lookup.
        lookup_drafts.reserve(FLYX_MAX_WIDE_ROWS);
        for (int i = 0; i < FLYX_MAX_WIDE_ROWS; ++i)
          lookup_drafts.push_back(prompt[size_t(i) % prompt.size()]);
      }
      const int lookup_reps = offload_multi ? spec::kOffloadTimingReps : 1;
      groups.push_back({&plans_.given, &given_labels, "lookup round", &lookup_ms_, lookup_reps, &lookup_timed_,
                        offload_multi ? &lookup_ms_se_ : nullptr, 3, &plans_.given_widths,
                        lookup_drafts.empty() ? nullptr : &lookup_drafts});
    }
    if (const int rc = spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, prompt, groups, opt_.verbose,
                                         plain_round(), scratch_keep_, &scratch_short_, &calib_pass_ms_, nullptr,
                                         &calib_times_))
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
      size_t plain = plans_.widths.size();
      for (size_t i = 0; i < plans_.widths.size(); ++i)
        if (plans_.widths[i] == 0 && plans_.drafters[i] < 0) plain = i;
      const bool plausible = spec::time_rounds_at_long_context(
          api_, bm_, plans_.prefill, prefill_chunk_, plans_.rounds, labels, prompt, context, plain, reps, opt_.verbose,
          scratch_keep_, &round_ms_, offload_multi ? &round_ms_se_ : nullptr, &round_timed_, &round_ms_per_token_);
      if (!plausible)
        log::warn("flyx: the rounds' costs timed at load disagree with each other (another program busy on this "
                  "machine?): rounds may be chosen where they do not pay; the output is the same");
      round_ms_again_at_ = longer;
    }
  } else if (const int rc = spec::warm_rounds(api_, bm_, plans_.prefill, prefill_chunk_, plans_.rounds, prompt,
                                              plain_round(), scratch_keep_, &scratch_short_, &calib_pass_ms_,
                                              &calib_times_)) {
    return round_refused(rc, err);
  }
  // A round can find the device's context failed with no status saying so here: the timings at a longer context
  // (time_at, and their retimings) keep none, and a round whose failure keeps its stand-in passes on its own status.
  // Nothing more runs on such a device.
  if (std::string lost; device_failed(&lost)) return round_refused(FLYX_ERR_DEVICE, err);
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
int Engine::max_auto_prefill_rows() const {
  return device_.max_prefill_rows > 0 ? std::min(kAutoMaxPrefillRows, int(device_.max_prefill_rows))
                                      : kAutoMaxPrefillRows;
}

int Engine::auto_prefill_chunk() const {
  const int cap = max_auto_prefill_rows();
  flyx_memory_info info{};
  if (!api_->memory || api_->memory(bm_, &info) != 0 || info.total == 0) return std::min(1024, cap);
  return auto_prefill_rows(info.free, cap);
}

int Engine::auto_prefill_rows(uint64_t free_after_weights, int max_rows) {
  const int cap = max_rows > 0 ? std::min(kAutoMaxPrefillRows, max_rows) : kAutoMaxPrefillRows;
  const double free_gb = double(free_after_weights) / 1e9;
  const int rows = free_gb >= 16 ? kAutoMaxPrefillRows : free_gb >= 8 ? 2048 : 1024;
  return std::min(rows, cap);
}

// Spend only the room left after placing the experts, K/V and `keep_sessions` full-context sessions, on passes of at
// most `most_rows`.  `restore`: passes the ladder shortened before the split went down (their rows before the cut,
// restore->rows) may also take room the sessions' placement holds, priced (below).
bool Engine::widen_prefill(const plan::KvTiers& tiers, int keep_sessions, int& retry_rows, int most_rows,
                           const PassPrice* restore) {
  flyx_seq_size before{};
  if (!budget_.workspace.bytes() || api_->seq_size(bm_, &budget_.layout, &before) != 0 || !before.device) return true;
  auto host = tiers;
  if (host.ram == 0) {
    host.ram = -1;  // Even an all-device K/V can have compulsory host checkpoints (cudaHostAlloc, not cuMemCreate).
    host.pageable_host = true;
  }
  const os::HostMemory hmem = host.ram < 0 ? os::host_memory() : os::HostMemory{};
  const uint64_t host_room = plan::host_budget(host, hmem);
  const uint64_t host_pg_room = plan::host_pageable_budget(host, hmem);
  uint64_t sessions = std::min<uint64_t>(std::max(1, keep_sessions), budget_.sessions_room / before.device);
  if (before.host) sessions = std::min(sessions, host_room / before.host);
  const uint64_t before_unmapped = before.host > before.host_mapped ? before.host - before.host_mapped : 0;
  if (before_unmapped) sessions = std::min(sessions, host_pg_room / before_unmapped);
  if (!sessions) return true;
  const uint64_t spare = budget_.sessions_room - sessions * before.device;
  // Use the same upper bound as the automatic pass size (max_auto_prefill_rows()), in whole passes of the load's own
  // size: prefill_end joins them, so a prompt's passes still end where the load's do (the same bits, numerics.md: K),
  // and the width follows the spare room a pass at a time rather than by halving.  The workspace is taken to grow with
  // the rows (its fixed part too, which errs toward narrower), then the actual workspace and sequence bills are verified
  // with the unchanged layout; a refusal (a reload) retries narrower by 1 / kWidenBackoffDivisor (a whole base pass at
  // least) so intermediate pass multiples are checked before halving.
  const int cap = std::min(most_rows, max_auto_prefill_rows());
  const int base = prefill_chunk_;
  const int most = std::min(opt_.max_ctx, retry_rows ? std::min(retry_rows, cap) : cap) / base;
  const double fits = 1.0 + double(spare) / double(budget_.workspace.bytes());
  int rows = base * std::max(1, int(std::min<double>(most, fits)));
  // Passes the ladder shortened (restore): the split it then took down freed room the session's placement took (the
  // placer gives one session all the room it holds: more of its K/V positions or low-bit copies on the GPU), so
  // spare room alone never widens them (Qwen3.8-27B Q4_K_M at --ctx 4096, 58 of 64 layers: 256-row passes beside
  // 2,048 positions on the GPU).  Up to their rows before the cut, a wider pass also takes the sessions' room, each
  // session placed again in what the passes leave (account()'s placement, at the load's frozen switch: the same
  // tokens), where the reference requests (plan::reference_spans: a 3,584-token fresh prompt and a 512-token reply,
  // at a conversation's start, middle and end) cost less link time with it: their prompts in fewer passes (each
  // streams the layers left in host memory and reads the cold experts and the K/V before it in host memory once,
  // plan::request_cost's prefill) against their rounds reading what then stays in host memory (the K/V below the
  // switch, the hosted copies past it); the link's rate prices both alike.  Positions past the switch cost no round (a
  // round reads the copy there), so they go first.  The 27B's do not pay: its positions come in steps of 2,048 there, so 512-row passes would
  // leave none, and its rounds would read the 1,377 below the switch (39.5 MB) over the link.
  flyx_seq_layout layout = budget_.layout;  // the sessions' placement beside the passes chosen
  const int ctx = layout.max_ctx;
  auto cost = [&](int r, const flyx_seq_layout& l, const flyx_seq_size& s) {
    // Named fields: positional ones put the QSA layers' bytes in `rows` once PlanPoint took it (r prices the passes).
    const plan::PlanPoint p{.experts = restore->experts,
                            .device_positions = std::min(l.device_positions, ctx),
                            .hosted = std::min(l.copy_host, s.copies),
                            .strata_from = std::min(s.strata_from, ctx),
                            .qsa_round = double(s.qsa_round_bytes),
                            .qsa_prompt = double(s.qsa_prompt_bytes),
                            .max_ctx = ctx};
    return plan::reference_cost(restore->shape, p, ctx, r, restore->streamed_bytes, restore->link,
                                restore->compute.empty() ? nullptr : &restore->compute);
  };
  const double base_cost = restore ? cost(base, layout, before) : 0;
  if (restore && restore->rows > rows) {
    // A wider pass's room: its workspace as an attempt of this load saw it (else on the line through the widest one
    // seen, else this one's scaled, its fixed part too), and as much more a session as the whole session at the
    // context was seen to take beside it (its buffers sized by the passes': rings of sliding windows, staging),
    // falling back to the backend estimate's per-row session growth when whole_session_at_ has no entry for r.  The
    // backend's bills, checked once the wider plan is lowered (refit_workspace), decide; a refusal reloads a quarter
    // narrower, as for the spare room's passes.
    const uint64_t ws = budget_.workspace.bytes();
    const auto widest = workspace_at_.empty() ? workspace_at_.end() : std::prev(workspace_at_.end());
    auto workspace_at = [&](int r) -> uint64_t {
      if (const auto at = workspace_at_.find(r); at != workspace_at_.end()) return std::max(at->second, ws);
      if (widest != workspace_at_.end() && widest->first > base && widest->second > ws)
        return ws + (widest->second - ws) / uint64_t(widest->first - base) * uint64_t(r - base);
      if (restore->prefill_row_bytes > 0) return ws + uint64_t(r - base) * restore->prefill_row_bytes;
      return ws / uint64_t(base) * uint64_t(r);
    };
    auto session_more = [&](int r) -> uint64_t {
      const auto a = whole_session_at_.find(base), b = whole_session_at_.find(r);
      if (a != whole_session_at_.end() && b != whole_session_at_.end())
        return b->second - std::min(b->second, a->second);
      return r > base && restore->session_row_bytes > 0 ? uint64_t(r - base) * restore->session_row_bytes : 0;
    };
    double least = cost(rows, layout, before);
    auto where = [&](const flyx_seq_layout& l, const flyx_seq_size& s) {
      return std::to_string(std::min(l.device_positions, ctx)) + " positions on the GPU, " +
             std::to_string(std::min(l.copy_host, s.copies)) + " of " + std::to_string(s.copies) +
             " layers' copies in host memory";
    };
    std::string priced = std::to_string(rows) + " rows " + std::to_string(int(least)) + " ms (" +
                         where(layout, before) + ")";
    for (int r = std::min(most, restore->rows / base) * base; r > rows; r -= base) {
      const uint64_t grow = workspace_at(r) - ws;
      if (grow >= budget_.sessions_room) continue;
      const uint64_t each = (budget_.sessions_room - grow) / sessions;
      if (session_more(r) >= each) continue;
      flyx_seq_layout l{};
      flyx_seq_size s{};
      if (!plan::place_in_room(api_, bm_, tiers, budget_, each - session_more(r), host_room / sessions, &l, &s, ctx,
                               layout.strata_from, host_pg_room / sessions))
        continue;
      const double c = cost(r, l, s);
      priced += ", " + std::to_string(r) + " rows " + std::to_string(int(c)) + " ms (" + where(l, s) + ")";
      if (c < least) least = c, rows = r, layout = l;
    }
    if (opt_.verbose)
      log::info("flyx: prefill passes priced against the session's room (the reference requests' %s): %s",
                restore->compute.empty() ? "link time" : "link + compute time", priced.c_str());
  }
  if (rows <= base) return true;
  retry_rows = std::max(base, rows - std::max(base, rows / kWidenBackoffDivisor / base * base));
  workspace_at_[base] = budget_.workspace.bytes();
  flyx_plan* wide = nullptr;
  if (plan::lower_prefill(api_, bm_, *model_, rows, &wide) != 0) return false;
  const flyx_seq_layout kept = budget_.layout;
  budget_.layout = layout;
  bool refitted = plan::refit_workspace(api_, bm_, tiers, sessions, host_room, &ledger_, &budget_, host_pg_room);
  if (!refitted && restore && budget_.sessions_room > 0) {
    // If post-lowering session or workspace bills slightly exceeded the pre-lowering estimate, re-place K/V into the
    // live post-lowering sessions_room (where seq_size reflects the lowered wide pass) and accept only if it still
    // beats staying at the pre-widen baseline.
    flyx_seq_layout l2{};
    flyx_seq_size s2{};
    const uint64_t each_live = budget_.sessions_room / sessions;
    if (plan::place_in_room(api_, bm_, tiers, budget_, each_live, host_room / sessions, &l2, &s2, kept.max_ctx,
                            kept.strata_from, host_pg_room / sessions) &&
        s2.device <= each_live && s2.host <= host_room / sessions && s2.host_mapped <= s2.host &&
        s2.host - s2.host_mapped <= host_pg_room / sessions && cost(rows, l2, s2) < base_cost) {
      budget_.layout = l2;
      refitted = plan::refit_workspace(api_, bm_, tiers, sessions, host_room, &ledger_, &budget_, host_pg_room);
    }
  }
  if (!refitted) {
    budget_.layout = kept;
    api_->plan_free(wide);
    return false;
  }
  // Re-expand K/V placement into the actual post-lowering sessions_room (keeping frozen strata_from) so a
  // conservative pre-lowering workspace estimate never strands GPU K/V capacity.
  if (restore && (budget_.layout.device_positions < budget_.layout.max_ctx || budget_.layout.copy_host > 0)) {
    flyx_seq_layout expanded{};
    flyx_seq_size exp_size{};
    const uint64_t each_after = budget_.sessions_room / sessions;
    if (plan::place_in_room(api_, bm_, tiers, budget_, each_after, host_room / sessions, &expanded, &exp_size,
                            budget_.layout.max_ctx, budget_.layout.strata_from, host_pg_room / sessions) &&
        exp_size.device <= each_after && exp_size.host <= host_room / sessions &&
        exp_size.host_mapped <= exp_size.host && exp_size.host - exp_size.host_mapped <= host_pg_room / sessions &&
        (expanded.copy_host < budget_.layout.copy_host ||
         (expanded.copy_host == budget_.layout.copy_host &&
          expanded.device_positions > budget_.layout.device_positions))) {
      budget_.layout = expanded;
      budget_.session_bytes = exp_size.device;
      budget_.session_host_bytes = exp_size.host;
      budget_.session_host_mapped = exp_size.host_mapped;
    }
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
  // process lets go of them, and the host memory K/V may take is measured next.  The CUDA backend lets go of each
  // range once it has copied it, during the open; this takes what is left (all of it for a backend that reads its
  // weights in place).
  os::release_working_set();
  tiers->gpu = opt_.kv_gpu;
  tiers->ram = opt_.kv_ram;
  tiers->copy_gpu = opt_.kv_copy_gpu;
  tiers->reserved = opt_.host_reserved;
  // Discovery's reserve applies to the weight fit. Session accounting uses the latest backend reserve so a
  // transient OS budget gap can recede while the allocator's floor continues to apply.
  tiers->vram_reserve = opt_.vram_reserve;
  tiers->vram_reserve_paid = measure_vram_paid_;
  tiers->ram_reserve = opt_.ram_reserve;
  tiers->gpu_paged = os::gpu_memory_paged();
  if (const auto ws = workspace_at_.find(prefill_chunk_); ws != workspace_at_.end())
    tiers->min_workspace = ws->second;
  else
    tiers->min_workspace = 0;
  // --ctx max: the longest the GPU and host memory hold, or with no host memory for K/V the longest the GPU holds.
  const int min_ctx = opt_.ctx_max ? plan::kLeastCtx : opt_.ctx_given ? 0 : kMinFittedCtx;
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
  if (!plans_.prefill) {
    if (!lower_and_time(err)) {
      budget_.oom = plans_.oom;
      return false;
    }
  }
  bool retried_lower_reserve = false;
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
    flyx_memory_info mi{};
    if (!api_->memory || api_->memory(bm_, &mi) != 0 || !mi.total) break;
    const uint64_t live = plan::effective_device_reserve(mi.total, tiers->gpu_paged, tiers->vram_reserve,
                                                         mi.reserve_floor, tiers->vram_reserve_paid);
    if (live == budget_.device_reserve) break;
    // Replan for a newly required reserve. Retry a lower reserve once, so a fluctuating OS budget cannot keep
    // restarting placement just to recover room.
    if (live < budget_.device_reserve && std::exchange(retried_lower_reserve, true)) break;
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
  return load_with_expert_fit(path, opt, err, session_limit, nullptr);
}

bool Engine::load_with_expert_fit(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit,
                                  std::optional<ExpertArithmetic>* expert_fit) {
  PlainLoad plain_load;
  auto opened = [&] {
    write_plain_probe(plain_load.cache_dir, plain_load.cache_key, plain_load.record);
    return true;
  };
  if (load_impl(path, opt, err, session_limit, /*warn_deprecated=*/true, plain_load, expert_fit)) return opened();
  if (plain_load.cached) {
    // A load that took plain decoding's answer from an earlier load's record and failed: the record goes, and the
    // load runs again as without it, the target alone first.
    log::warn("flyx: the load from this machine's record of plain decoding's load failed (%s); loading the target "
              "alone first", err ? err->c_str() : "");
    forget_plain_probe(plain_load.cache_dir, plain_load.cache_key);
    plain_load = PlainLoad{};
    plain_load.no_cache = true;
    if (load_impl(path, opt, err, session_limit, /*warn_deprecated=*/false, plain_load, expert_fit)) return opened();
  }
  if (!joint_lowered_) return false;
  // The joint fit's split did not load (a host or device short of what the session needs beside the experts it moved
  // off the GPU): the load as without the joint fit, once.
  const std::string first = err ? *err : std::string();
  EngineOptions again = opt;
  again.joint_fit = "off";
  again.backend_options = interfaces::backend_opt_strip(again.backend_options, "joint_fit");
  log::warn("flyx: the joint fit's split did not load (%s); loading as without it", first.c_str());
  // No record here: it is keyed with the joint fit on, whose split did not load, and a later load taking it would
  // fail the same way before falling back.
  return load_impl(path, again, err, session_limit, /*warn_deprecated=*/false, plain_load, expert_fit);
}

// Where this drafter-free load's answer holds (PlainProbeRecord).  The answer is the QSA store's rounding (qsa_rounds)
// and the experts' arithmetic; a drafted load copies the count only with the CPU's arithmetic, whose record is never
// taken.  A rounded store reads every position past the sink rounded wherever it lies (layers.cpp: qsa_prepare), so
// the store follows whether the session keeps any position in host memory, not how many; a store that never rounds
// here (qsa_auto_rounded_sink_ 0: an exact store, FP8 K/V, or the options) follows no placement at all.  The bounds
// take the placement premise (the record's) with the backend's own prices of one session at the context placed:
// further sessions take what it leaves and change neither its layout's rounding nor the weights.
//   GPU, down: to where the session still fits beside the placement with every position in host memory (seq_size,
//     its copies there too), where no split takes the CPU's arithmetic and that session fits the page-locked room as
//     well (a placement made at less memory may hold fewer experts: any split's tokens are then the store's); else to
//     where it fits as placed.
//   GPU, up: a rounded store to just short of the room for every position on the GPU, the copies plan_memory gives back
//     for it counted (flyx_memory_info::speed: one byte more, it could keep them all there and read them exactly); a
//     store that never rounds, without end.
//   Host: the host room beside what the load holds and that session's host part, down; up without end where no split
//     takes the CPU's arithmetic (more host memory only lengthens a context the GPU cannot hold), else as far as down.
//   Page-locked (a rounded store, where the process's are capped): the load's own pins (at the most a split of no
//     resident expert takes, where the GPU's bound reaches placements of fewer experts) and that session's beside what
//     the process held before the load opened (pinned_before): with them pinned, the session is placed as here.
// Elsewhere (auto's cold-expert path chosen from this machine's measured rates, which no free memory bounds; a store
// that reads every position exactly because the GPU holds them all, where less room would round; a session the backend
// does not price) every session the load plans, as many as the caller allows (where it sets none, the most a load
// plans), and a rounded store not past the free memory it was measured at.
Engine::MemoryBounds Engine::plain_probe_bounds(uint64_t ram_now, int session_limit, uint64_t pinned_before) const {
  auto times = [](uint64_t n, uint64_t bytes) { return bytes && n > UINT64_MAX / bytes ? UINT64_MAX : n * bytes; };
  auto past = [](uint64_t a, uint64_t b) { return a - std::min(a, b); };
  auto plus = [](uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; };
  const plan::Budget& b = budget_;
  // The free GPU memory the placement was made at: the open's own report (its budget and the reserve beside it,
  // init_device_budget), not the device's probe before it, which another program's memory freed in between leaves
  // stale (Qwen4-35B UD-IQ4_XS: a probe at 1.6 GB, 163 experts placed at 15 GB, bounds from 1.34 GB).
  const uint64_t vram_then = ledger_.budget() ? ledger_.budget() + b.device_reserve : device_.mem_free;
  const bool rounded = qsa_rounds(kv_layout());
  const bool never_rounds = qsa_auto_rounded_sink_ == 0;
  // The estimate at a split (-1: the load's own) with the options the load fitted at.
  auto estimate_at = [&](int experts, flyx_load_estimate* out) {
    *out = {};
    if (!api_->estimate_load || !model_) return false;
    flyx_open_options o = loaded_open_;
    o.options = loaded_open_text_.c_str();
    if (experts >= 0) o.gpu_experts_plus_one = flyx_encode_cap(experts);
    return api_->estimate_load(&model_->desc(), &o, device_.mem_free, device_.mem_total, out) == 0;
  };
  flyx_load_estimate own{};
  const bool estimated = estimate_at(-1, &own);
  const int experts = estimated ? own.experts_per_layer : 0;
  // Auto's path chosen from the machine's rates wherever a split leaves experts cold: the estimate reports the rates it
  // chose by (flyx_load_estimate::link_rate, cold_dot_rate), at one expert fewer than every one.
  bool by_rates = !estimated;
  if (estimated && experts > 0) {
    flyx_load_estimate cold{};
    by_rates = !estimate_at(experts - 1, &cold) || cold.link_rate > 0 || cold.cold_dot_rate > 0;
  }
  // Whether any split takes the CPU's arithmetic: a mapping past the pinned budget or under the driver's granularity
  // falls back to it (offload_plan.cpp), and fewer resident experts only add host pages, so none does where neither one
  // resident expert nor none does.  Asked while this load holds its own pins, which a load at another free memory need
  // not: a narrower answer, never a wider one.
  bool cpu_reachable = by_rates;
  for (const int at : {0, 1})
    if (!cpu_reachable && at < experts) {
      flyx_load_estimate e{};
      cpu_reachable = !estimate_at(at, &e) || e.cpu_experts != 0;
    }
  const flyx_seq_layout& l = kv_layout();
  const flyx_seq_layout least_l{l.max_ctx, 0, l.method, l.method_arg, INT32_MAX, l.strata_from};
  const flyx_seq_layout whole_l{l.max_ctx, l.max_ctx, l.method, l.method_arg, INT32_MAX, l.strata_from};
  flyx_seq_size least{}, whole{};
  const bool sized = api_->seq_size && bm_ && api_->seq_size(bm_, &least_l, &least) == 0 &&
                     api_->seq_size(bm_, &whole_l, &whole) == 0;
  const uint64_t room = b.sessions_room;
  // What this load holds of the GPU past its weights and workspace: the device's free memory and the process's, less
  // the free figure the bounds are on.  A drafted load's open holds more there (its rounds' graphs among it), so its own
  // budget sits below plain decoding's at the same free memory; with this, its figures give plain decoding's.
  flyx_memory_info mi{};
  const bool reported = api_->memory && bm_ && api_->memory(bm_, &mi) == 0;
  MemoryBounds out;
  if (reported && mi.process && ledger_.budget() && plus(mi.free, mi.process) >= vram_then)
    out.runtime = plus(mi.free, mi.process) - vram_then;
  // The page-locked memory the process holds now and its cap (0: none).  Not known: no record holds under a cap.
  uint64_t pinned_now = 0, pin_cap = 0;
  const bool pins_known = host_pinned(&pinned_now, &pin_cap);
  const bool capped = !pins_known || pin_cap != 0;
  // What a rounded store's load pins beside what the process held before it opened: its own pins (fewer_experts more
  // where the bounds reach placements of fewer resident experts) and the session's at the layout the bounds keep.
  auto pin_need = [&](const flyx_seq_size& session, uint64_t fewer_experts) -> uint64_t {
    if (!rounded || !capped) return 0;
    if (!pins_known) return UINT64_MAX;
    return std::max<uint64_t>(1, plus(plus(past(pinned_now, pinned_before), fewer_experts), session.pinned));
  };
  if (!by_rates && sized && (rounded || never_rounds)) {
    // Every position in host memory pins the most a session of the context does; where that does not fit the room the
    // process may still pin, a placement at less memory than this one's would not be placed as here.
    const bool down_to_least =
        !cpu_reachable && plus(host_in_use(), least.host) <= host_room() && (!capped || least.pinned_short == 0);
    const flyx_seq_size& kept = down_to_least ? least : full_session_.size;
    // A placement of fewer resident experts, as far down as the bounds reach, pins their host pages too (none fewer than
    // this one where the bound is the session as placed: the fitter keeps the split it chose there).
    uint64_t fewer_experts = 0;
    if (down_to_least && capped && experts > 0) {
      flyx_load_estimate none{};
      fewer_experts = estimate_at(0, &none) ? past(none.offload_pinned_bytes, own.offload_pinned_bytes) : UINT64_MAX;
    }
    out.vram_lo = past(vram_then, past(room, kept.device));
    // plan_memory gives back the copies only the target's rounds read before it puts any position of the context in
    // host memory (speed_in_the_way), so a load whose room falls short of every position by that much or less gives
    // them back and reads every position exactly.  Where it would keep them (an explicit --kv-gpu), a narrower bound:
    // a probe more, never other tokens.
    const uint64_t speed = reported ? mi.speed : 0;
    const uint64_t short_of_all = past(whole.device, plus(room, speed));
    out.vram_hi = never_rounds   ? UINT64_MAX
                  : short_of_all ? plus(vram_then, short_of_all - 1)
                                 : vram_then;  // held in host memory with room for all: the options' choice
    const uint64_t ram_slack = past(host_room(), plus(host_in_use(), kept.host));
    out.ram_lo = past(ram_now, ram_slack);
    out.ram_hi = cpu_reachable ? plus(ram_now, ram_slack) : UINT64_MAX;
    out.pin_need = pin_need(kept, fewer_experts);
    return out;
  }
  const uint64_t planned =
      session_limit > 0 ? uint64_t(session_limit) : uint64_t(std::max(kDefaultSessions, kOffloadDefaultSessions));
  const uint64_t ram_slack = past(host_room(), plus(host_in_use(), times(planned, full_session_.size.host)));
  out.vram_lo = past(vram_then, past(room, times(planned, b.session_bytes)));
  out.vram_hi = rounded ? vram_then : UINT64_MAX;
  out.ram_lo = past(ram_now, ram_slack);
  out.ram_hi = plus(ram_now, ram_slack);
  out.pin_need = pin_need(full_session_.size, 0);
  return out;
}

bool Engine::host_pinned(uint64_t* usage, uint64_t* cap) const {
  *usage = *cap = 0;
  return !api_ || !api_->host_pinned || api_->host_pinned(usage, cap) == 0;
}

bool Engine::plain_record_holds_open(const PlainLoad& plain_load, std::string* why) const {
  const MemoryBounds& r = plain_load.bounds;
  auto past = [](uint64_t a, uint64_t b) { return a - std::min(a, b); };
  auto plus = [](uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; };
  // The free GPU memory plain decoding's load would place at now: the device's free memory and this process's, less
  // what that load held past its weights and workspace.  Memory another program took or let go of between the device's
  // probe and this open moves it.  Where either load's process memory is not told, the probe's check stands alone.
  flyx_memory_info mi{};
  std::string vram_note = "not measured";
  if (r.runtime != UINT64_MAX && api_->memory && bm_ && api_->memory(bm_, &mi) == 0 && mi.process) {
    const uint64_t vram = past(plus(mi.free, mi.process), r.runtime);
    vram_note = gb(vram) + " GPU memory free for plain decoding's load, the record's " + gb(r.vram_lo) + " to " +
                (r.vram_hi == UINT64_MAX ? std::string("any") : gb(r.vram_hi));
    if (vram < r.vram_lo || vram > r.vram_hi) return *why = vram_note, false;
  }
  // The cap now beside what the process held before this load opened: this load's own pins are not plain decoding's.
  uint64_t usage = 0, cap = 0;
  const bool known = host_pinned(&usage, &cap);
  const std::string cap_note = known ? cap ? gb(cap) : std::string("no cap") : std::string("a cap not known");
  const std::string pin_note = !r.pin_need ? std::string("page-locked memory: any")
                                           : "page-locked memory: " + cap_note + " the process may hold, " +
                                                 gb(plain_load.pinned_before) + " held before this load, the record's " +
                                                 gb(r.pin_need) + " beside it";
  if (known ? !pins_hold(r.pin_need, plain_load.pinned_before, cap) : r.pin_need != 0)
    return *why = pin_note, false;
  *why = vram_note + "; " + pin_note;
  return true;
}

void Engine::measure_link_rate() {
  if (link_rate_probed_ || !api_ || !api_->link_rate) return;
  link_rate_probed_ = true;
  const double t0 = os::now_ms();
  double measured = 0;
  if (api_->link_rate(&measured) == 0 && std::isfinite(measured) && measured > 0) {
    link_bytes_per_ms_ = measured;
    log::info("flyx: host-to-device link rate %.1f GB/s (measured in %.1f ms)", link_bytes_per_ms_ / 1e6,
              os::now_ms() - t0);
  } else {
    log::info("flyx: host-to-device link rate unavailable (%s, %.1f ms); falling back to %.1f GB/s",
              api_->last_error() ? api_->last_error() : "failed", os::now_ms() - t0,
              plan::kDefaultLinkBytesPerMs / 1e6);
  }
}

bool Engine::load_impl(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit,
                       bool warn_deprecated, PlainLoad& plain_load, std::optional<ExpertArithmetic>* expert_fit) {
  // A model a failed load left open (its exits after the open: the session's bill, host memory, its size), which
  // load()'s retry without the joint fit comes back with: closed before this load opens another, else both would hold
  // the device and pinned memory, and this load's fit would count what the first holds.
  if (api_) {
    plans_.free(api_);
    if (bm_) {
      api_->close(bm_);
      bm_ = nullptr;
    }
    budget_ = plan::Budget{};
    ledger_.set_budget(0);
    host_pageable_budget_ = 0;
  }
  opt_ = opt;
  joint_lowered_ = false;
  link_bytes_per_ms_ = 0;
  link_rate_probed_ = false;
  strata_spent_ms_ = 0;  // one probe budget for the whole load, its retries and reopens included
  load_adjustments_.clear();
  unmerged_chunk_ = prefill_cap_ = 0;
  qsa_auto_rounded_sink_ = 0;
  layer_major_widened_ = false;
  workspace_at_.clear();
  whole_session_at_.clear();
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
  host_keep_profile_ = plan::HostKeepProfile{};
  host_keep_measured_.store(false);
  host_keep_session_pending_ = false;
  host_keep_profile_.exec_working_set = plan::sample_exec_working_set(os::host_memory());
  // The load's steps, for its report (verbose): file, tokenizer and chat, backend, model, open, plans, rounds, memory.
  double t[7] = {os::now_ms()};
  if (!file_.open(path, err, opt_.allow_path, opt_.shards)) return false;
  std::vector<std::string> later_drafters;  // the file's other recommended drafters (tried: the drafter loop below)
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
  lookup_max_width_ = -1;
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
  refit_vram_paid_ = 0;
  measure_vram_paid_ = 0;
  auto base_device_reserve = [&](uint64_t total_vram) {
    return plan::effective_device_reserve(total_vram, gpu_paged, opt_.vram_reserve, vram_floor);
  };
  auto device_reserve = [&](uint64_t total_vram) {
    const uint64_t base = base_device_reserve(total_vram);
    return base > refit_vram_paid_ ? base - refit_vram_paid_ : 0;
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
  int fit_dense_layers = 0;  // the target's layers the fit could stream (its estimate's dense_layers), once it ran
  for (auto [key, flag, cap] : {std::tuple{"gpu_experts", "--gpu-experts", &resident_experts},
                                std::tuple{"gpu_layers", "--gpu-layers", &resident_layers}}) {
    const auto value = interfaces::backend_opt_get(clean_backend_opts, key);
    if (value.empty()) continue;
    int parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || parsed < 0)
      return *err = std::string("invalid GPU residency cap: ") + key, false;
    if (warn_deprecated)
      log::warn("flyx: --backend-opt %s=%s is deprecated; use %s %s", key, value.c_str(), flag, value.c_str());
    if (*cap < 0) *cap = parsed;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, key);
  }
  // Engine policy options (--joint-fit, --plan-switch).  Deprecated --backend-opt spellings are accepted with a
  // warning when the engine option is unset and stripped before forwarding to the backend.
  auto resolve_policy = [&](const char* key, const char* flag, const std::string& field,
                            interfaces::EnginePolicyMode* mode_out) -> bool {
    interfaces::EnginePolicyMode mode = interfaces::EnginePolicyMode::kAuto;
    if (!field.empty() && !interfaces::parse_engine_policy(flag, field, &mode, nullptr, err)) return false;
    if (const auto legacy = interfaces::backend_opt_get(clean_backend_opts, key); !legacy.empty()) {
      interfaces::EnginePolicyMode legacy_mode = interfaces::EnginePolicyMode::kAuto;
      if (!interfaces::parse_engine_policy(key, legacy, &legacy_mode, nullptr, err)) return false;
      if (warn_deprecated)
        log::warn("flyx: --backend-opt %s=%s is deprecated; use %s %s", key, legacy.c_str(), flag, legacy.c_str());
      if (field.empty()) mode = legacy_mode;
      clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, key);
    }
    *mode_out = mode;
    return true;
  };
  interfaces::EnginePolicyMode joint_mode = interfaces::EnginePolicyMode::kAuto;
  interfaces::EnginePolicyMode switch_mode = interfaces::EnginePolicyMode::kAuto;
  if (!resolve_policy("joint_fit", "--joint-fit", opt_.joint_fit, &joint_mode)) return false;
  if (!resolve_policy("plan_switch", "--plan-switch", opt_.plan_switch, &switch_mode)) return false;
  const bool joint_on = joint_mode == interfaces::EnginePolicyMode::kOn;
  const bool plan_switch = switch_mode != interfaces::EnginePolicyMode::kOff;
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
  const std::string req_qsa_stage = interfaces::backend_opt_get(clean_backend_opts, "qsa_stage");
  const bool qsa_stage_auto = req_qsa_stage.empty() || req_qsa_stage == "auto";
  const bool fit_experts = resident_experts < 0, fit_layers = resident_layers < 0;
  // The cold-expert path the backend picks for itself (expert_path auto, neither of the older expert_direct and
  // expert_hybrid given): beside a named drafter its pick must load (take_mapped_path, below).
  const bool cold_path_auto = [&] {
    const std::string path = interfaces::backend_opt_get(clean_backend_opts, "expert_path");
    return (path.empty() || path == "auto") && interfaces::backend_opt_get(clean_backend_opts, "expert_direct").empty() &&
           interfaces::backend_opt_get(clean_backend_opts, "expert_hybrid").empty();
  }();
  bool cold_path_mapped = false;  // the load gave auto's CPU path up for the GPU's bits, beside the named drafter
  tiers.pageable_host = backend_name_ == "cpu_ref" || device_.mem_total == 0;
  const os::HostMemory init_host = os::host_memory();
  host_keep_dir_ = os::strata_profile_dir();
  host_keep_cache_on_ = plan::host_keep_cache_enabled(host_keep_dir_, clean_backend_opts);
  host_keep_max_extra_ = init_host.host_total / 2;
  host_keep_session_pending_ = false;
  host_keep_cold_ = true;
  host_keep_alloc_extra_ = host_keep_alloc_ppm_ = 0;
  host_keep_measured_.store(false, std::memory_order_relaxed);
  host_keep_key_ = plan::host_keep_key(os::os_release(), os::gpu_driver_version(), opt_.backend, backend_build_,
                                       device_.name, init_host);
  if (host_keep_cache_on_) {
    if (const auto cached = plan::read_host_keep(host_keep_dir_, host_keep_key_, host_keep_max_extra_)) {
      const uint64_t exec_ws = host_keep_profile_.exec_working_set;
      host_keep_profile_ = *cached;
      host_keep_profile_.exec_working_set = exec_ws;
      host_keep_cold_ = false;
      if (opt_.verbose)
        log::info("flyx: host_keep profile loaded (%s extra, pin overhead %.2f%%, cgroup_kernel=%d)",
                  gb(host_keep_profile_.measured_extra).c_str(),
                  double(host_keep_profile_.pin_overhead_ppm) / 10000.0,
                  host_keep_profile_.cgroup_kernel_accounted ? 1 : 0);
    }
  }
  auto planned_lookup_counts = [&](bool lookup_on, int lookup_cap) -> std::pair<int32_t, uint8_t> {
    if (!opt_.speculative || !lookup_on || lookup_cap == 0) return {-1, 0};
    int32_t narrow = 0;
    for (int w : plan::given_widths())
      if (w > 0 && w <= FLYX_MAX_ROWS - 1 && (lookup_cap < 0 || w <= lookup_cap)) ++narrow;
    int wide = 0;
    if (lookup_cap < 0 || lookup_cap >= FLYX_MAX_ROWS - 1) {
      for (int w : plan::wide_given_widths())
        if (w > FLYX_MAX_ROWS - 1 && (lookup_cap < 0 || w <= lookup_cap)) ++wide;
    }
    return {narrow > 0 ? narrow : -1, uint8_t(std::min(wide, 3))};
  };
  auto default_draft_trees = [&](const interfaces::Model* m) {
    return requested_trees || (!opt_.draft_trees_given && opt_.speculative && m && m->draft_trees_by_default() &&
                               tiers.method != FLYX_KV_STRATA);
  };
  auto expected_round_rows = [&](const interfaces::Model& m) {
    return plan::expected_round_rows(m, opt_.speculative, opt_.width, opt_.adaptive);
  };
  auto make_open_options = [&](const interfaces::Model& for_model) {
    flyx_open_options oo{};
    oo.gpu_experts_plus_one = flyx_encode_cap(resident_experts);
    oo.gpu_layers_plus_one = flyx_encode_cap(resident_layers);
    oo.max_ctx = ple && opt_.ctx_max
                     ? (model_->trained_ctx() > 0 ? model_->trained_ctx() : kCtxMaxUnnamed)
                     : opt_.max_ctx;
    oo.verbose = opt_.verbose;
    oo.ple_placement = ple_placement;
    oo.ple_hot_bytes = opt_.ple_hot_bytes;
    const auto mem = os::host_memory();
    oo.ple_host_room =
        plan::ResidencyFitter::ple_host_room(mem, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
    oo.lock_auto_from = tiers.method == FLYX_KV_AUTO;
    oo.auto_from = auto_from;
    oo.kv_fp8 = opt_.kv == FLYX_KV_FP8 ? 1 : 0;
    oo.options = clean_backend_opts.c_str();
    oo.vision_device = to_abi_vision_device(vdev);
    oo.vision_quant = to_abi_vision_quant(vquant);
    oo.draft_weights = to_abi_draft_weights(cur_dw);
    oo.device_reserve = device_reserve(device_.mem_total);
    oo.device_reserve_set = 1;
    const auto [lk_narrow, lk_wide] = planned_lookup_counts(opt_.lookup && opt_.speculative, lookup_max_width_);
    oo.lookup_plans = lk_narrow;
    oo.lookup_wide_plans = lk_wide;
    oo.round_fixed_width = opt_.width == 0 ? -1 : (opt_.width > 0 ? opt_.width : 0);
    oo.round_adaptive_off = opt_.adaptive ? 0 : 1;
    const interfaces::Model* plan_model = &for_model;
    if (plan_model && opt_.speculative) {
      const flyx_model_desc& dsc = plan_model->desc();
      const int nd = plan_model->drafters();
      const bool plan_trees =
          (bm_ && plan_model == model_.get()) ? opt_.draft_trees : default_draft_trees(plan_model);
      for (int d = 0; d < nd && oo.n_round_drafters < 4; ++d) {
        const std::vector<int> widths = plan_model->draft_widths(d);
        if (widths.empty()) continue;
        int32_t kind = 0;
        const auto prog = plan_model->round_program(widths.front(), d, false);
        for (const flyx_node& node : prog) {
          if (node.kind == FLYX_NODE_DRAFT && node.block >= 0 && node.block < dsc.n_blocks) {
            kind = dsc.blocks[node.block].kind;
            break;
          }
        }
        if (!kind && dsc.blocks) {
          int seen = 0;
          for (int i = 0; i < dsc.n_blocks; ++i) {
            const int32_t k = dsc.blocks[i].kind;
            if (k == FLYX_BLOCK_MTP || k == FLYX_BLOCK_DFLASH2 || k == FLYX_BLOCK_DSPINE ||
                k == FLYX_BLOCK_DSPARK || k == FLYX_BLOCK_EAGLE4 || k == FLYX_BLOCK_DV) {
              if (seen++ == d) {
                kind = k;
                break;
              }
            }
          }
        }
        if (!kind) continue;
        flyx_round_drafter_plan& p = oo.round_drafters[oo.n_round_drafters++];
        p.block_kind = uint8_t(kind);
        p.n_widths = uint8_t(std::min<size_t>(widths.size(), 8));
        for (int i = 0; i < p.n_widths; ++i) p.widths[i] = uint8_t(std::clamp(widths[size_t(i)], 0, 255));
        const std::vector<int> cps = plan_model->adaptive_checkpoints(d);
        if (cps.size() > 1) {
          p.adaptive_checkpoints = uint8_t(std::min<size_t>(cps.size(), 255));
          p.adaptive_max_width = uint8_t(std::clamp(cps.back(), 0, 255));
        }
        if (plan_trees && opt_.width < 0 && !plan_model->drafts_trees(d)) {
          for (int tw : plan::draft_tree_widths()) {
            if (plan_model->widest_trees(d) && tw != FLYX_MAX_ROWS - 1) continue;
            if (p.n_tree_widths < 3) p.tree_widths[p.n_tree_widths++] = uint8_t(std::clamp(tw, 0, 255));
          }
        }
      }
    }
    const resources::CoreLedger& cores = resources::CoreLedger::process();
    oo.cpu_cap = cores.cap();
    oo.cpu_brand = cores.brand().c_str();
    oo.cpu_quota_milli = cores.quota_milli();
    oo.round_rows = expected_round_rows(for_model);
    return oo;
  };
  using Fitter = plan::ResidencyFitter;
  auto mapped_only_pinned = [&](const interfaces::Model& model, flyx_open_options opts, int all_layers,
                                uint64_t free, uint64_t total) {
    opts.gpu_layers_plus_one = flyx_encode_cap(all_layers);
    flyx_load_estimate est{};
    return api_->estimate_load(&model.desc(), &opts, free, total, &est) == 0 && Fitter::maps_experts(est)
               ? est.offload_pinned_bytes
               : UINT64_MAX;
  };
  auto offload_host = [&](const interfaces::Model& model, const flyx_load_estimate& est,
                          const flyx_open_options& opts, uint64_t free, uint64_t total, bool split_pools) {
    const int layers = opts.gpu_layers_plus_one ? int(opts.gpu_layers_plus_one - 1) : est.dense_layers;
    // A reopen needs the allocator split even when the current host ceilings happen to be equal.
    uint64_t mapped = UINT64_MAX;
    if (split_pools && Fitter::maps_experts(est) && layers < est.dense_layers)
      mapped = mapped_only_pinned(model, opts, est.dense_layers, free, total);
    return Fitter::classify_offload(est, {0, layers}, {0, est.dense_layers}, mapped);
  };
  struct WeightEstimate {
    uint64_t device;
    Fitter::OffloadHostBytes host;
  };

  // The joint fit's split for the target (core/plan/joint_fit.h), and the target's estimate there: plain decoding's
  // split, AUTO's switch and a drafter's start beside CPU experts.
  std::optional<int> joint_split;
  std::optional<flyx_load_estimate> joint_estimate;
  const int joint_ctx = opt_.ctx_max ? (model_->trained_ctx() > 0 ? model_->trained_ctx() : kCtxMaxUnnamed) : opt_.max_ctx;
  auto physical_host_rooms = [&] {
    const auto ram = os::host_memory();
    return plan::ResidencyFitter::host_rooms(ram, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
  };
  auto joint_routes = [&](const interfaces::Model& model, const flyx_open_options& opened, int rows,
                          plan::JointShape* shape) {
    if (!api_->estimate_cold_routes || shape->experts <= 0) return;
    std::vector<double> touched(size_t(shape->experts) + 1);
    const int n = api_->estimate_cold_routes(&model.desc(), &opened, rows, touched.data(), int(touched.size()));
    if (n != int(touched.size()) ||
        !std::all_of(touched.begin(), touched.end(), [](double v) { return std::isfinite(v) && v >= 0; }))
      return;
    shape->cold_rows.push_back(rows);
    shape->cold_touched.push_back(std::move(touched));
    if (opt_.verbose) log::info("flyx: joint fit: pricing %d-row decode from the persisted expert routes", rows);
  };
  // Of the splits `model`'s weights fit at (resident experts a layer, the other axis as asked), the one whose rounds of
  // `rows` rows move the fewest bytes over the link at the session's context, its K/V and low-bit copies placed beside
  // it as account() places them; nullopt where the model has no expert axis or no split fits.
  // Note: `rows` is the correlated routing count for the joint cost model; backend path selection prices `model`'s own
  // verify round width via make_open_options(model) so estimates match the open options.
  auto joint_fit_of = [&](const interfaces::Model& model, int rows, int method, int bits,
                          std::vector<plan::JointCandidate>* all, bool require_same_arithmetic = false)
      -> std::optional<std::pair<int, flyx_load_estimate>> {
    const uint64_t room = device_.mem_free - std::min(device_.mem_free, base_device_reserve(device_.mem_total));
    const auto oo = make_open_options(model);
    flyx_load_estimate whole{};
    if (api_->estimate_load(&model.desc(), &oo, device_.mem_free, device_.mem_total, &whole) != 0 ||
        whole.experts_per_layer <= 0 || !whole.target_kv_bytes_per_position)
      return std::nullopt;
    plan::JointShape shape = joint_shape(model, whole, method, bits, opt_.kv == FLYX_KV_FP8, clean_backend_opts);
    if (shape.moe_visits == 0 || shape.experts <= 0) return std::nullopt;  // no routed experts a round reads
    joint_routes(model, oo, rows, &shape);
    const auto host = physical_host_rooms();
    using FitEstimate = std::pair<flyx_load_estimate, plan::ResidencyFitter::HostRoom>;
    auto estimate_at = [&](int experts) -> std::optional<FitEstimate> {
      auto opts = make_open_options(model);
      opts.gpu_experts_plus_one = flyx_encode_cap(experts);  // every split asked by its count, whatever the load's now
      flyx_load_estimate est{};
      if (api_->estimate_load(&model.desc(), &opts, device_.mem_free, device_.mem_total, &est) != 0 ||
          (require_same_arithmetic && est.cpu_experts))
        return std::nullopt;
      const auto hb = offload_host(model, est, opts, device_.mem_free, device_.mem_total, host.pinned > host.pageable);
      if (!host.fits(hb.pool_pinned, hb.non_pool)) return std::nullopt;
      return FitEstimate{est, host.minus(hb.non_pool).minus_mapped(hb.pool_pinned)};
    };
    plan::JointRequest req;
    req.ctx = joint_ctx;
    req.rows = rows;
    req.room = room;
    if (opt_.kv_ram == 0) req.min_positions = joint_ctx;
    else req.max_positions = opt_.kv_gpu;
    req.max_device_copies = opt_.kv_copy_gpu;
    const auto best = plan::joint_fit(
        0, whole.experts_per_layer,
        [&](int n) -> std::optional<plan::JointCandidate> {
          const auto estimate = estimate_at(n);
          if (!estimate) return std::nullopt;
          const auto& [e, host_left] = *estimate;
          auto candidate = plan::joint_candidate(shape, req, n, {e.weights_bytes, e.min_runtime_bytes});
          if (!candidate.fits) return candidate;
          const auto bill = plan::joint_host_bill(shape, e, std::max(1, req.ctx), candidate);
          // Only mapped K/V data can reuse driver-pool pages. The scales, QSA and hosted copies use ordinary RAM.
          const uint64_t mapped = tiers.pageable_host ? 0 : bill.ordinary_mapped;
          candidate.fits = host_left.capped(opt_.kv_ram).fits(mapped, bill.ordinary - mapped + bill.qsa + bill.copies);
          return candidate;
        },
        all);
    if (!best) return std::nullopt;
    const auto est = estimate_at(best->experts);
    if (!est) return std::nullopt;
    return std::pair{best->experts, est->first};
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

  // Whether the target alone is fully resident under automatic fitting yet cannot fit full-GPU K/V beside its
  // automatic wide pass (and host K/V tiering is allowed): computed from the target alone so plain decoding and any
  // named drafter make identical pass-boundary choices (Gate 4), and unconstrained resident loads skip the probe.
  bool target_resident_auto = false;
  const auto& plain_probe_experts = plain_load.experts;
  // Resolve target arithmetic from the same text-only, drafter-free description as plain decoding.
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
    constexpr uint64_t kRoomyBytes = 32000000000ull;  // free beside the text weights: roomy()
    roomy_ = device_.mem_free >= weights && device_.mem_free - weights >= kRoomyBytes;
    // The K/V's precision follows the free memory (binary16 only where roomy, else FP8): the plain-probe record's bounds.
    const bool kv_by_room = opt_.kv == FLYX_KV_DEFAULT && target.kv_fp8_by_default();
    if (opt_.kv == FLYX_KV_DEFAULT)
      opt_.kv = roomy() || !target.kv_fp8_by_default() ? FLYX_KV_16 : FLYX_KV_FP8;
    const auto qsa_host = interfaces::backend_opt_get(clean_backend_opts, "qsa_host");
    const auto qsa_store = interfaces::backend_opt_get(clean_backend_opts, "qsa_host_store");
    const int sink = first_qsa_sink(target.desc());
    bool rounds = false;
    if (sink > 0 && joint_ctx > sink && device_.mem_total > 0 && opt_.kv_ram != 0 &&
        (qsa_host.empty() || qsa_host == "auto") && qsa_store != "exact" && qsa_store != "0") {
      // An unavailable estimate cannot rule out a rounded store.
      rounds = true;
      flyx_load_estimate est{};
      auto oo = make_open_options(target);
      oo.max_ctx = joint_ctx;
      if (api_->estimate_load && api_->estimate_load(&target.desc(), &oo, device_.mem_free, device_.mem_total, &est) == 0) {
        rounds = est.qsa_host_bytes_per_position > 0;
        if (rounds && (qsa_store.empty() || qsa_store == "auto")) {
          // The backend resolves auto to either an exact or a packed store. Ask it to size both.
          const std::string base = interfaces::backend_opt_strip(clean_backend_opts, "qsa_host_store");
          const std::string exact = base.empty() ? "qsa_host_store=exact" : base + ",qsa_host_store=exact";
          oo.options = exact.c_str();
          flyx_load_estimate exact_est{};
          if (api_->estimate_load(&target.desc(), &oo, device_.mem_free, device_.mem_total, &exact_est) == 0)
            rounds = est.qsa_host_bytes_per_position != exact_est.qsa_host_bytes_per_position;
        }
      }
    }
    if (rounds) qsa_auto_rounded_sink_ = sink;
    const auto& desc = target.desc();
    const bool qsa_experts = sink > 0 && device_.mem_total > 0 &&
        std::any_of(desc.blocks, desc.blocks + desc.n_blocks, [](const auto& b) { return b.kind == FLYX_BLOCK_MOE; });
    if ((rounds || qsa_experts) && (model_->drafters() > 0 || (opt_.speculative && opt_.lookup))) {
      // Draft weights and lookup gather buffers can move the K/V boundary and the expert split independently.
      // A retry without joint fitting still uses plain decoding with the caller's joint-fit setting.
      if (!plain_load.probed) {
        EngineOptions target_options = opt;
        target_options.drafter = "none";
        target_options.drafter_files.clear();
        target_options.speculative = target_options.lookup = false;
        // The answer an earlier load of the same files, device, builds and options measured here, where this load's
        // free GPU and host memory are within the record's bounds (PlainProbeRecord).  Where the CPU does the cold
        // experts' arithmetic, plain decoding's split is the tokens' and the target loads alone as before.
        const std::string probe_dir = os::strata_profile_dir();
        if (interfaces::strata_cache_enabled(probe_dir, clean_backend_opts)) {
          plain_load.cache_dir = probe_dir;
          plain_load.cache_key =
              "flyx plain probe 3|files " + std::to_string(files_id_) + "|backend " +
              sanitize_key_field(backend_name_) + "|device " + sanitize_key_field(device_.name) + " " +
              std::to_string(device_.mem_total) + " sm " + std::to_string(device_.sm_major) + "." +
              std::to_string(device_.sm_minor) + " sms " + std::to_string(device_.sm_count) + "|driver " +
              sanitize_key_field(os::gpu_driver_version()) + "|abi " + std::to_string(FLYX_BACKEND_ABI_VERSION) +
              "|build " + sanitize_key_field(backend_build_) + "|core " + sanitize_key_field(core_build_) +
              "|ram " + std::to_string(os::host_memory().total) + "|sessions " + std::to_string(session_limit) +
              "|load " + load_options_key(target_options) + "|opened " + sanitize_key_field(clean_backend_opts);
        }
        const uint64_t ram_now = os::host_memory().available;
        // The page-locked memory the process holds before this load opens and its cap (0: none): a record of a
        // rounded store holds where the cap leaves room for what plain decoding's load pins (PlainProbeRecord).
        uint64_t pinned_before = 0, pin_cap = 0;
        const bool pins_known = host_pinned(&pinned_before, &pin_cap);
        auto range = [](uint64_t lo, uint64_t hi) {
          return "from " + gb(lo) + (hi == UINT64_MAX ? std::string(" up") : " to " + gb(hi));
        };
        auto pins = [&](uint64_t need) {
          if (!need) return std::string("any");
          return gb(need) + " beside " + gb(pinned_before) + " held, of " +
                 (pins_known ? pin_cap ? gb(pin_cap) : std::string("no cap") : std::string("a cap not known"));
        };
        std::optional<PlainProbeRecord> kept;
        if (!plain_load.no_cache) kept = read_plain_probe(plain_load.cache_dir, plain_load.cache_key);
        const bool pins_fit =
            kept && (pins_known ? pins_hold(kept->pin_need, pinned_before, pin_cap) : kept->pin_need == 0);
        if (kept && !kept->cpu_arithmetic && kept->holds(device_.mem_free, ram_now) && pins_fit) {
          plain_load.rounded_qsa = kept->rounded_qsa;
          if (kept->experts >= 0) plain_load.experts = ExpertArithmetic{kept->experts, kept->cpu_arithmetic};
          plain_load.probed = plain_load.cached = true;
          plain_load.bounds = {kept->vram_lo, kept->vram_hi, kept->ram_lo, kept->ram_hi, kept->pin_need, kept->runtime};
          plain_load.pinned_before = pinned_before;
          if (opt_.verbose)
            log::info("flyx: plain decoding's load from this machine's record (%s, QSA K/V %s; %s GPU memory free, "
                      "the record's %s; %s host memory free, the record's %s; page-locked: %s): the target is not "
                      "loaded alone first",
                      kept->experts >= 0 ? (std::to_string(kept->experts) + " resident experts a layer").c_str()
                                         : "its experts",
                      kept->rounded_qsa ? "rounded in host memory" : "exact", gb(device_.mem_free).c_str(),
                      range(kept->vram_lo, kept->vram_hi).c_str(), gb(ram_now).c_str(),
                      range(kept->ram_lo, kept->ram_hi).c_str(), pins(kept->pin_need).c_str());
        } else {
          if (kept && opt_.verbose)
            log::info("flyx: this machine's record of plain decoding's load does not hold here (%s; %s GPU memory free, "
                      "the record's %s; %s host memory free, the record's %s; page-locked: %s): the target loads alone "
                      "first",
                      kept->cpu_arithmetic ? "the CPU's arithmetic"
                      : pins_fit           ? "free memory past its bounds"
                                           : "page-locked memory short of what it pins",
                      gb(device_.mem_free).c_str(), range(kept->vram_lo, kept->vram_hi).c_str(), gb(ram_now).c_str(),
                      range(kept->ram_lo, kept->ram_hi).c_str(), pins(kept->pin_need).c_str());
          Engine target_engine;
          if (!target_engine.load_with_expert_fit(path, target_options, err, session_limit, &plain_load.experts))
            return false;
          plain_load.rounded_qsa = target_engine.qsa_rounds(target_engine.kv_layout());
          plain_load.probed = true;
          PlainProbeRecord r;
          r.rounded_qsa = plain_load.rounded_qsa;
          r.experts = plain_load.experts ? plain_load.experts->experts : -1;
          r.cpu_arithmetic = plain_load.experts && plain_load.experts->cpu_arithmetic;
          const MemoryBounds bounds = target_engine.plain_probe_bounds(ram_now, session_limit, pinned_before);
          r.vram_lo = bounds.vram_lo;
          r.vram_hi = bounds.vram_hi;
          r.ram_lo = bounds.ram_lo;
          r.ram_hi = bounds.ram_hi;
          r.pin_need = bounds.pin_need;
          r.runtime = bounds.runtime;
          // Where the caller leaves the K/V's precision to the free memory (roomy: binary16, else FP8, whose store never
          // rounds), the key holds the caller's choice, not the precision: the record holds on the side of the
          // threshold it was measured on.
          if (kv_by_room) {
            const uint64_t roomy_from = weights > UINT64_MAX - kRoomyBytes ? UINT64_MAX : weights + kRoomyBytes;
            if (target_engine.roomy())
              r.vram_lo = std::max(r.vram_lo, roomy_from);
            else
              r.vram_hi = std::min(r.vram_hi, roomy_from - 1);
          }
          plain_load.record = plain_probe_text(plain_load.cache_key, r);
          if (opt_.verbose)
            log::info("flyx: plain decoding's load recorded (%s, QSA K/V %s, the %s arithmetic): it holds at GPU memory "
                      "free %s, host memory free %s and page-locked memory %s",
                      r.experts >= 0 ? (std::to_string(r.experts) + " resident experts a layer").c_str() : "its experts",
                      r.rounded_qsa ? "rounded in host memory" : "exact", r.cpu_arithmetic ? "CPU's" : "GPU's",
                      range(r.vram_lo, r.vram_hi).c_str(), range(r.ram_lo, r.ram_hi).c_str(),
                      (r.pin_need ? gb(r.pin_need) + " beside what the process held before it" : std::string("of any cap"))
                          .c_str());
        }
      }
      if (rounds) {
        const bool rounded = plain_load.rounded_qsa;
        const char* const key = rounded ? "qsa_host" : "qsa_host_store";
        clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, key);
        if (!clean_backend_opts.empty()) clean_backend_opts += ',';
        clean_backend_opts += rounded ? "qsa_host=1" : "qsa_host_store=exact";
        qsa_auto_rounded_sink_ = 0;
      }
    }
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
        const auto oo = make_open_options(target);
        flyx_load_estimate base{};
        if (api_->estimate_load(&target.desc(), &oo, device_.mem_free, device_.mem_total, &base) == 0 &&
            base.target_kv_bytes_per_position) {
          // An elastic load fits its weights first: where every weight resident leaves no room, the room is the one
          // the target's own fit leaves (its split, as plain decoding's load fits it), not none: priced at every weight
          // resident, an offloaded model's switch would be 0 and every context read through the copy.
          const uint64_t device_room =
              device_.mem_free - std::min(device_.mem_free, base_device_reserve(device_.mem_total));
          if (joint_estimate) {
            base = *joint_estimate;  // the room the target's joint split leaves
          } else if (opt_.elastic_load && (fit_experts || fit_layers) &&
                     (base.min_runtime_bytes > device_room || base.weights_bytes > device_room - base.min_runtime_bytes)) {
            using Caps = plan::ResidencyFitter::Caps;
            const Caps limits{fit_experts ? base.experts_per_layer : 0, fit_layers ? base.dense_layers : 0};
            const Caps before{resident_experts < 0 ? base.experts_per_layer : resident_experts,
                              resident_layers < 0 ? base.dense_layers : resident_layers};
            auto at = [&](Caps trial) -> std::optional<flyx_load_estimate> {
              auto opts = make_open_options(target);
              if (trial[0] != before[0]) opts.gpu_experts_plus_one = flyx_encode_cap(trial[0]);
              if (trial[1] != before[1]) opts.gpu_layers_plus_one = flyx_encode_cap(trial[1]);
              flyx_load_estimate est{};
              if (api_->estimate_load(&target.desc(), &opts, device_.mem_free, device_.mem_total, &est) != 0 ||
                  est.min_runtime_bytes > device_room || est.weights_bytes > device_room - est.min_runtime_bytes)
                return std::nullopt;
              return est;
            };
            auto host_room = [&] {
              const auto ram = os::host_memory();
              return plan::ResidencyFitter::host_rooms(ram, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
            };
            auto mapped_pinned = [&](int experts) -> uint64_t {
              auto opts = make_open_options(target);
              opts.gpu_experts_plus_one = flyx_encode_cap(experts);
              return mapped_only_pinned(target, opts, base.dense_layers, device_.mem_free, device_.mem_total);
            };
            plan::ResidencyFitter target_fit;
            if (const auto cap = target_fit.fit_weights(before, limits, false, at, host_room, [] {}, mapped_pinned))
              if (const auto fitted = at(*cap)) base = *fitted;
          }
          auto_from = plan::auto_kv_switch(base, device_room);
        }
      }
    }
    if (opt_.elastic_load && !opt_.prefill_chunk && opt_.kv_ram != 0 && api_->estimate_load &&
        device_.mem_total > 0 && device_.mem_free > 0) {
      auto oo = make_open_options(target);
      oo.max_ctx = joint_ctx;
      flyx_load_estimate t{};
      if (api_->estimate_load(&target.desc(), &oo, device_.mem_free, device_.mem_total, &t) == 0 &&
          t.session_bytes > 0 && !t.cpu_experts && !t.offload_pinned_bytes && !t.offload_pageable_bytes &&
          (fit_experts || t.experts_per_layer == 0) && (fit_layers || t.dense_layers == 0) &&
          t.target_kv_bytes_per_position > 0) {
        const int max_rows = max_auto_prefill_rows();
        const int min_pf = std::min(kElasticMinPrefill, max_rows);
        const int t_wide = auto_prefill_rows(device_.mem_free - std::min(device_.mem_free, t.weights_bytes), max_rows);
        if (min_pf < std::min(t_wide, joint_ctx)) {
          auto target_rt = [&](int rows) -> uint64_t {
            const int64_t sess =
                std::max<int64_t>(0, int64_t(t.session_bytes) + int64_t(rows - 256) * int64_t(t.session_row_bytes));
            return uint64_t(sess) + t.prefill_fixed_bytes + uint64_t(std::max(rows, 0)) * t.prefill_row_bytes;
          };
          const uint64_t t_room = device_.mem_free - std::min(device_.mem_free, base_device_reserve(device_.mem_total));
          const uint64_t t_rt_min = target_rt(min_pf);
          const uint64_t t_rt_wide = target_rt(t_wide);
          if (t_rt_min <= t_room && t.weights_bytes <= t_room - t_rt_min) {
            const int want_kv_pos = opt_.kv_gpu >= 0 ? std::min(joint_ctx, opt_.kv_gpu) : std::max(0, joint_ctx);
            const uint64_t avail_at_wide =
                (t_rt_wide <= t_room && t.weights_bytes <= t_room - t_rt_wide) ? (t_room - t_rt_wide - t.weights_bytes)
                                                                               : 0;
            const uint64_t want_sessions = session_limit > 0 ? uint64_t(session_limit) : 1ull;
            const uint64_t per_sess_avail = avail_at_wide / want_sessions;
            target_resident_auto =
                want_kv_pos > 0 && uint64_t(want_kv_pos) > per_sess_avail / t.target_kv_bytes_per_position;
          }
        }
      }
    }
  }
  const std::string base_backend_opts = clean_backend_opts;

  // The load's estimates, at the context the load fits its weights beside (joint_ctx; shortened under --ctx max where
  // even minimum GPU weights do not hold joint_ctx and whole weights do not fit on the GPU).
  int fit_ctx = joint_ctx;
  auto estimate_options = [&](const interfaces::Model& for_model) {
    flyx_open_options oo = make_open_options(for_model);
    oo.max_ctx = fit_ctx;
    return oo;
  };
  auto query_estimate = [&](uint64_t free_vram, uint64_t total_vram, flyx_load_estimate* out) -> bool {
    *out = {};
    if (!api_->estimate_load) return false;
    const flyx_open_options oo = estimate_options(*model_);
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
  const bool user_drafter_file = opt_.drafter.empty() && !opt_.drafter_files.empty() && !opt_.drafter_files_auto;
  // Not once the file's recommended drafters all failed to load and the load went on without one.
  bool drafter_named = (interfaces::parse_drafter_mode(opt_.drafter, &asked_drafter) &&
                        asked_drafter != interfaces::DrafterMode::kAuto &&
                        asked_drafter != interfaces::DrafterMode::kAll &&
                        asked_drafter != interfaces::DrafterMode::kNone) ||
                       user_drafter_file;
  // The model's own MTP drafter, the load's choice, beside routed experts the fit may move off the GPU: fitted as one
  // the caller names (the split sheds experts for it, its prompt passes kept, the cold-expert path its tokens need)
  // instead of dropped before an expert moves (step_down's step 4).  Only where no split holds it does it go, as the
  // last drafter of a file's list does (next_or_longest: none, reported as skipped).  Whether it then pays is the
  // speculation chooser's call each round (width 0 drafts nothing); the offload evaluation measures neither it nor
  // prompt lookup beside it at load (check_drafter, check_lookup: lookup is the runtime gate's call, lookup_pays), so
  // keeping it adds no load time.  Forced MTP measured that way on Qwen4-35B-A3B UD-IQ4_XS on a
  // 16 GB card: 169 tok/s against 164 for plain decoding with every freed expert (PR #175).
  const bool mtp_kept = !drafter_named && !recommended && opt_.elastic_load && opt_.speculative && fit_experts &&
                        asked_drafter != interfaces::DrafterMode::kNone && model_->drafters() == 1 &&
                        std::string_view(model_->drafter_name(0)) == "mtp" && expert_plane_stride(*model_) > 0;
  mtp_kept_ = mtp_kept;
  if (mtp_kept) {
    drafter_named = true;
    listed = model_->drafter_name(0);
  }

  // What a split's load takes beside its weights, by the load estimate: the session at the context (its buffers follow
  // the passes' rows) and the shared prefill buffers the backend sizes on the model's shapes
  // (flyx_load_estimate::session_bytes, ABI 63), at the rows
  // the fit prices: the caller's passes, the automatic ones a named drafter keeps, else the least (kElasticMinPrefill:
  // the split is priced at the least passes, which wider ones then widen from by the room left, widen_prefill); where
  // the backend sizes none, its min_runtime_bytes.
  auto fit_rows = [&](const flyx_load_estimate& e, uint64_t free) {
    if (opt_.prefill_chunk > 0) return opt_.prefill_chunk;
    const int max_rows = max_auto_prefill_rows();
    return drafter_named && !target_resident_auto
               ? auto_prefill_rows(free - std::min(free, e.weights_bytes), max_rows)
               : std::min(kElasticMinPrefill, max_rows);
  };
  // What a session takes past the estimate's, measured on an open of this load (the round graphs' room, which only
  // the plans lowered size: 17-29 MB on an RTX 5070 Ti, Inkling-2-Mini NVFP4 to Qwen3.8-27B), once measured.
  uint64_t session_extra = 0;
  bool extra_measured = false;  // an open of this load measured it (the fit again at most once for it)
  bool refitted = false;        // the fit ran again for it (what the cache keeps for the next load)
  uint64_t room_kept = 0;        // measured on an open whose context was traded: kept for the next load alone
  std::optional<uint64_t> room_cached;  // what the cache gave this load
  std::optional<uint64_t> room_final;   // measured on the open the load kept (before widen_prefill)
  uint64_t room_final_deadband = 0;     // backend-reported allocator granularity jitter bound (2 * mi.granularity)
  std::string room_key;          // the cache's key for this load's session room (dense loads only), "" without one
  std::vector<std::pair<std::string, uint64_t>> pending_room_writes;  // records measured under earlier drafters
  const std::string strata_dir = os::strata_profile_dir();
  const std::string room_dir =
      interfaces::strata_cache_enabled(strata_dir, clean_backend_opts) ? strata_dir : std::string();
  // Active gather-buffer row count (1..FLYX_MAX_ROWS, 1 for plain decoding with R==1 gather): exact
  // counterpart of CUDA ExpertAddressSpace::gather_rows() for the current model, drafter, and lookup width cap.
  auto needed_gather_rows = [&](const interfaces::Model& m, bool lookup_on, int lookup_cap) -> int {
    if (!opt_.speculative) return 1;
    int rows = 1;
    if (m.drafters() > 0 && opt_.width != 0) {
      const bool trees = (bm_ && &m == model_.get()) ? opt_.draft_trees : default_draft_trees(&m);
      if (trees && opt_.width < 0) {
        rows = FLYX_MAX_ROWS;
      } else {
        for (int d = 0; d < m.drafters(); ++d) {
          const auto drafts = m.draft_widths(d);
          if (drafts.empty()) continue;
          if (m.drafts_trees(d)) {
            rows = FLYX_MAX_ROWS;
            break;
          }
          const int w = opt_.width > 0 ? std::min(opt_.width, drafts.back()) : drafts.back();
          if (w > 0) rows = std::max(rows, std::min(FLYX_MAX_ROWS, w + 1));
        }
      }
    }
    if (lookup_on && lookup_cap != 0) {
      for (int w : plan::given_widths()) {
        if (lookup_cap > 0 && w > lookup_cap) continue;
        rows = std::max(rows, std::min(FLYX_MAX_ROWS, w + 1));
      }
    }
    return rows;
  };
  plan::PassCompute pass_compute;
  std::string pass_compute_key;
  bool pass_compute_measured = false;
  bool pass_compute_loaded_from_disk = false;
  int compute_least = 0, compute_wide = 0;
  bool price_widths_ran = false;
  struct WidthPricingInput {
    flyx_load_estimate estimate;
    uint64_t free, total;
    int experts, cut_from;
    std::string options;
  };
  std::optional<WidthPricingInput> width_pricing_input;
  // The estimate's session beside passes of `rows` rows (0 where the backend sizes none): with the expert gather
  // buffers for the widest round this load lowers (ABI 64: R * gather_row_bytes for R >= 1),
  // and what an open measured past it.
  auto session_at = [&](const flyx_load_estimate& e, int rows) -> int64_t {
    if (!e.session_bytes) return 0;
    const int gather_rows = needed_gather_rows(*model_, opt_.lookup, lookup_max_width_);
    const int64_t gather = int64_t(gather_rows) * int64_t(e.gather_row_bytes);
    return std::max<int64_t>(0, int64_t(e.session_bytes) + int64_t(rows - 256) * int64_t(e.session_row_bytes)) +
           gather;
  };
  auto runtime_at = [&](const flyx_load_estimate& e, int rows) -> uint64_t {
    if (!e.session_bytes) return e.min_runtime_bytes;
    return uint64_t(session_at(e, rows)) + std::max(session_extra, e.graph_room_bytes) + e.prefill_fixed_bytes +
           uint64_t(std::max(rows, 0)) * e.prefill_row_bytes;
  };
  // The cache record value to persist for the current room_key, if any.  A refit or context trade keeps the largest
  // measure; a cached record without refit raises immediately, and lowers whenever the drop exceeds the backend's
  // allocator granularity deadband (2 * mi.granularity: absorbs arena/piece rounding jitter across adjacent splits
  // without trapping stale excess values).
  auto compute_room_write = [&]() -> std::optional<uint64_t> {
    if (room_key.empty()) return std::nullopt;
    const bool fitted_again = refitted || room_kept > session_extra;
    if (fitted_again) return std::max({session_extra, room_kept, room_final.value_or(0)});
    if (room_cached && room_final && *room_final != *room_cached) {
      const bool raise = *room_final > *room_cached;
      const bool lower = *room_cached > *room_final && (*room_cached - *room_final) > room_final_deadband;
      if (raise || lower) return *room_final;
    }
    return std::nullopt;
  };
  auto save_pending_room = [&] {
    if (const auto keep = compute_room_write()) {
      for (auto& [k, v] : pending_room_writes) {
        if (k == room_key) {
          v = *keep;
          return;
        }
      }
      pending_room_writes.emplace_back(room_key, *keep);
    }
  };
  // Caller residency caps kept across drafter transitions (restart_fit) and canonical room_key queries.
  const int caps_experts = resident_experts, caps_layers = resident_layers;
  // A dense load (no expert to move in place) takes the session's room past the estimate from the cache, where an
  // earlier load of this configuration reopened for it; a key that does not match, or a file that does not read, leaves
  // it to be measured as before.  Re-run whenever the active drafter changes so each drafter keeps its own record,
  // querying estimate_load at caller caps so the key is canonical across drafter transitions.
  auto init_room_cache = [&] {
    session_extra = 0;
    extra_measured = false;
    refitted = false;
    room_kept = 0;
    room_cached.reset();
    room_final.reset();
    room_final_deadband = 0;
    room_key.clear();
    if (!opt_.elastic_load || !fit_layers || !api_->estimate_load || room_dir.empty()) return;
    flyx_open_options oo = estimate_options(*model_);
    oo.gpu_experts_plus_one = flyx_encode_cap(caps_experts);
    oo.gpu_layers_plus_one = flyx_encode_cap(caps_layers);
    flyx_load_estimate e{};
    if (api_->estimate_load(&model_->desc(), &oo, device_.mem_free, device_.mem_total, &e) != 0 || !e.session_bytes ||
        e.experts_per_layer != 0)
      return;
    const std::string lookup_key =
        opt_.speculative && opt_.lookup
            ? (lookup_max_width_ > 0 ? "lookup" + std::to_string(lookup_max_width_) + " " : "lookup ")
            : "";
    room_key = "flyx session room 1|files " + std::to_string(files_id_) + "|device " + device_.name + " " +
               std::to_string(device_.mem_total) + " sm " + std::to_string(device_.sm_major) + "." +
               std::to_string(device_.sm_minor) + "|abi " + std::to_string(FLYX_BACKEND_ABI_VERSION) + "|build " +
               backend_build_ + "|ctx " +
               std::to_string(joint_ctx) + "|kv " + std::to_string(opt_.kv) + " " + std::to_string(tiers.method) +
               ":" + std::to_string(tiers.method_arg) + "|rounds " + lookup_key + opt_.drafter + "|options " +
               clean_backend_opts + "|estimate " + std::to_string(e.session_bytes) + " " +
               std::to_string(e.session_row_bytes) + " " + std::to_string(e.gather_row_bytes);
    for (const auto& [k, v] : pending_room_writes) {
      if (k == room_key) {
        session_extra = v;
        room_cached = v;
        extra_measured = true;
        return;
      }
    }
    if (const auto cached = read_session_room(room_dir, room_key)) {
      session_extra = *cached;
      room_cached = *cached;
      log::info("flyx: a session takes %s more GPU memory than the load's estimate, from the cache of an earlier "
                "load of this configuration (%s)", gb(session_extra).c_str(), room_dir.c_str());
    }
  };
  std::function<void()> refresh_cost_for_drafter;
  auto on_drafter_changed = [&] {
    save_pending_room();
    init_room_cache();
    pass_compute.points.clear();
    pass_compute_key.clear();
    pass_compute_measured = false;
    pass_compute_loaded_from_disk = false;
    if (refresh_cost_for_drafter) refresh_cost_for_drafter();
  };

  // Ordered VRAM degradation ladder (each step preserves identical target output tokens):
  //   1) vision_device: gpu -> disk (frees 100% vision VRAM while keeping multimodal)
  //   2) draft_weights -> nvfp4 (when backend estimates meaningful VRAM savings >= 128 MiB and >= 10%)
  //   3) try the least expensive single-drafter alternative offered by the model
  //   4) drop remaining neural drafters, keeping zero-VRAM prompt lookup (or plain decoding if lookup is off)
  // Steps 3 and 4 only for drafters the load chose (drafter_named: none; a kept MTP counts as named, mtp_kept).
  std::set<std::string> drafters_left;  // the drafters step_down left, as model_->drafter() names them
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
    // Price the model's single-drafter alternatives before giving up speculation: none the load already left (a
    // fallback's own fallbacks may name the drafters it replaced).
    drafters_left.insert(model_->drafter());
    std::unique_ptr<interfaces::Model> best;
    uint64_t best_bytes = UINT64_MAX;
    for (const auto& mode : model_->drafter_fallbacks()) {
      interfaces::ModelOptions subset = mo;
      subset.drafter = mode;
      std::string why;
      auto candidate = interfaces::open_model(file_, subset, &why);
      if (!candidate || drafters_left.count(candidate->drafter())) continue;
      flyx_load_estimate estimate{};
      auto oo = make_open_options(*candidate);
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
      on_drafter_changed();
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
        on_drafter_changed();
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
  bool plain_loaded_cpu = false;  // and whether that load left its cold experts to the CPU's arithmetic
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
  int target_switch = -1;  // the switch pinned for every attempt (strata_from): plain decoding's, recorded or fitted
  bool kept_for_drafter = false;
  int passes_before_cut = 0;  // the passes' rows before the ladder first shortened them (0: not shortened)
  bool priced_cut = false;    // prefill_cap_ came from resident_auto pricing (spare room may still widen to 4,096)
  // least: to kElasticMinPrefill rows at once (the split's shortfall at them measured: no width between fits).
  // Passes the cost fit priced stay: its split already gave the experts it judged them worth (shed more instead).
  auto smaller_prefill = [&](bool least = false) {
    if (opt_.prefill_chunk > 0 || cost_rows_ > 0) return false;
    // The size a pass then takes (a whole multiple of the alignment, as build_and_calibrate_plans makes it): a
    // retry only for fewer rows.
    const int min_pf = std::min(kElasticMinPrefill, max_auto_prefill_rows());
    const int cap = least ? min_pf : std::max(min_pf, prefill_chunk_ / 2);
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
  // Where the last fit found no split because host memory held none of those the GPU holds (fitter.host_limited()):
  // the split it stopped and its bytes, against the room the available memory left them.
  auto host_short_note = [&] {
    const auto& h = fitter.host_short();
    std::string split;
    if (h.axes[0]) split = std::to_string(h.split[0]) + " resident experts a layer";
    if (h.axes[1]) split += (split.empty() ? "" : " and ") + std::to_string(h.split[1]) + " resident layers";
    if (h.cpu_path) split += ", the CPU computing the other experts";
    return "the split with the most on the GPU that fits it (" + split + ") needs " + std::to_string(h.bytes >> 20) +
           " MiB of host memory for the weights off the GPU, more than the " +
           std::to_string(fitter.last_host_room() >> 20) + " MiB the available RAM leaves them (less --ram-reserve" +
           (session_host_least ? ", the host reservation and the " + std::to_string(session_host_least >> 20) +
                                     " MiB a session keeps there)"
                               : " and the host reservation)");
  };
  // Where a split leaves cold experts to the CPU's own arithmetic (flyx_load_estimate::cpu_experts) the tokens depend
  // on the split, so beside a neural drafter the target keeps the split plain decoding fits from its own weights
  // (AGENTS.md rule 4, numerics.md), as it keeps plain decoding's K/V precision: the drafter fits beside it or goes
  // down its own ladder, and a load that names it fails, as one that cannot keep a named drafter does.
  std::optional<ExpertArithmetic> plain_experts = plain_probe_experts;
  auto guards_spec_experts = [&] {
    return model_->drafters() > 0 || (plain_probe_experts && opt_.speculative && opt_.lookup);
  };
  auto matches_plain_experts = [&](const flyx_load_estimate& est, int experts) {
    const bool cpu = est.cpu_experts != 0;
    return plain_experts ? plain_experts->matches({experts, cpu}) : !cpu;
  };
  auto can_keep_plain_experts = [&](const flyx_load_estimate& est, int experts) {
    // A credit for other models' pins can change the estimate's arithmetic at the same split.
    return plain_probe_experts ? !plain_probe_experts->cpu_arithmetic || experts == plain_probe_experts->experts
                               : matches_plain_experts(est, experts);
  };
  bool kept_split_for_drafter = false;
  // fits: the split the drafter loaded at, its own (-1: none found).
  auto split_for_drafter = [&](int fits) {
    const auto split = [](int n) {
      return n < 0 ? std::string("every expert resident") : std::to_string(n) + " resident experts per layer";
    };
    std::string s = opt_.drafter == "none" && opt_.lookup && opt_.speculative
                        ? " With prompt lookup, the target keeps the split plain decoding loads at"
                        : " Beside --drafter " + opt_.drafter + ", the target keeps the split plain decoding loads at";
    if (probe == Probe::drafter)  // found by loading the target alone here: plain decoding's own load can differ
      s += ", " + split(plain_loaded) + " here (by this load's own attempts, which a load of plain decoding alone can "
           "settle elsewhere from, as free memory differs)";
    else if (probe == Probe::plain)  // plain decoding's own load failed: it names no split
      s += " (plain decoding does not load here either)";
    else if (plain_probe_experts)
      s += " (" + split(plain_probe_experts->experts) + " in the target-only QSA load)";
    else
      s += " (" + split(plain_experts ? plain_experts->experts : -1) + " by the load's estimate)";
    s += ": changing which experts use the CPU's arithmetic would change the tokens.";
    if (fits >= 0 && (!fit_layers || fit_dense_layers == 0))
      s += " --gpu-experts " + std::to_string(fits) + " fits both and gives both the same tokens.";
    else
      s += " The expert count and the cold-expert path must agree between the two loads.";
    return s;
  };
  // Where the backend picked the CPU path itself (cold_path_auto) and a named drafter's load would fail on plain
  // decoding's split (above), the load takes a path whose tokens no split moves (expert_path=exact: the GPU's bits;
  // the backend picks which, from the kernels the options name).  Plain decoding gives the same tokens with the same
  // options (Gate 4 per path; the plan is drafter-aware, RFC 3.8).  It starts over from the state the first attempt had.
  struct StartState {
    int resident_experts, resident_layers, prefill_cap, ple_placement;
    interfaces::VisionDeviceMode vdev;
    std::string vision_device;
    std::vector<LoadAdjustment> adjustments;
    interfaces::DraftWeightsMode dw;
  };
  std::optional<StartState> start;
  // Plain decoding's own cold-expert arithmetic, as this load knows it: its own load's (the probe's), else the
  // target-only QSA load's, else the estimate's.
  auto plain_cpu_known = [&] {
    return probe_split           ? plain_loaded_cpu
           : plain_probe_experts ? plain_probe_experts->cpu_arithmetic
                                 : plain_experts && plain_experts->cpu_arithmetic;
  };
  // Where plain decoding's arithmetic is the CPU's, the GPU's bits beside the drafter give other tokens than plain
  // decoding with the same options (Gate 4): the load fails naming a split instead, or takes the file's next drafter.
  auto mapped_path_refused = [&] {
    return cold_path_auto && !cold_path_mapped && drafter_named && start && plain_cpu_known();
  };
  // The loop's fast failure: where this drafter can go no further, the load takes the file's next drafter or fails
  // with it.
  std::string fast_fail_err;
  // The mapped path taken on the estimate's word alone (no load of plain decoding yet, neither the probe's nor the
  // target-only QSA load's) holds only as far as that estimate is the device's: an estimated split can disagree with
  // the allocator, and plain decoding's own load, short of the room the estimate gave it, would then settle at a split
  // on auto's CPU path, whose tokens the GPU's bits beside the drafter do not give (Gate 4).  The drafter's own
  // attempts test it: one refused for memory at the split that estimate fit says it is not the device's here, and
  // plain decoding's own load decides instead (doubt_mapped_path).  Where they stand, the estimate keeps its word and
  // no upload of the target alone takes the CPU path for it.
  bool mapped_by_estimate = false;  // cold_path_mapped stands on the estimate's word alone
  bool estimate_doubted = false;    // a refused attempt contradicted that word: the mapped path never stands on it again
  auto take_mapped_path = [&](const std::string& why) {
    const bool by_estimate = probe == Probe::none && !probe_split && !plain_probe_experts;
    if (!cold_path_auto || cold_path_mapped || !drafter_named || !start || plain_cpu_known() ||
        (by_estimate && estimate_doubted))
      return false;
    cold_path_mapped = true;
    mapped_by_estimate = by_estimate;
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
    plain_loaded_cpu = false;
    before_probe.reset();
    plain_experts = plain_probe_experts;
    fitter = plan::ResidencyFitter{};
    session_host_least = 0;
    const std::string extra = "expert_path=exact";
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "expert_path");
    clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + extra;
    upsert_adj("expert_path", "auto", "exact",
               "Cold experts on a path whose tokens no split moves (" + extra + ", the GPU's bits) beside --drafter " +
                   opt_.drafter + ": the CPU path would keep plain decoding's split, " + why +
                   " (plain decoding gives these tokens with " + extra + ")");
    log::info("flyx: %s beside --drafter %s, not auto's CPU path: plain decoding's split %s", extra.c_str(),
              opt_.drafter.c_str(), why.c_str());
    return true;
  };
  auto split_name = [](int n) {
    return n < 0 ? std::string("every expert resident") : std::to_string(n) + " resident experts per layer";
  };
  // held: the host bytes the open placement keeps (a fit while the model is open), which its reopen gives back first:
  // the live room is already short of them, so they count as room for the split that replaces them.
  auto fit_weights = [&](const flyx_load_estimate& current, uint64_t free, uint64_t total, bool retry,
                         uint64_t shortfall, const plan::ResidencyFitter::OffloadHostBytes& held = {}) {
    auto host_room = [&] {
      const auto ram = os::host_memory();
      return plan::ResidencyFitter::with_released(
                 plan::ResidencyFitter::host_rooms(ram, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_), held)
          .minus(session_host_least);
    };
    auto reclaim = [&] {
      ahead.stop();
      file_.release_pages();
    };
    const uint64_t room = free - std::min(free, device_reserve(total));
    using Caps = plan::ResidencyFitter::Caps;
    const Caps limits{fit_experts ? current.experts_per_layer : 0, fit_layers ? current.dense_layers : 0};
    fit_dense_layers = current.dense_layers;
    const Caps before{resident_experts < 0 ? current.experts_per_layer : resident_experts,
                      resident_layers < 0 ? current.dense_layers : resident_layers};
    auto estimate_at = [&](const interfaces::Model& model, Caps trial, const flyx_load_estimate& from,
                           uint64_t less) -> std::optional<flyx_load_estimate> {
      auto opts = estimate_options(model);
      if (trial[0] != before[0]) opts.gpu_experts_plus_one = flyx_encode_cap(trial[0]);
      if (trial[1] != before[1]) opts.gpu_layers_plus_one = flyx_encode_cap(trial[1]);
      flyx_load_estimate est{};
      if (api_->estimate_load(&model.desc(), &opts, free, total, &est) != 0 ||
          est.weights_bytes >= from.weights_bytes || from.weights_bytes - est.weights_bytes < less)
        return std::nullopt;
      if (const uint64_t runtime = runtime_at(est, fit_rows(est, free));
          runtime > room || est.weights_bytes > room - runtime)
        return std::nullopt;
      return est;
    };
    auto mapped_pinned_for = [&](const interfaces::Model& model, int dense_layers) {
      return [&, dense_layers](int experts) -> uint64_t {
        auto opts = estimate_options(model);
        opts.gpu_experts_plus_one = flyx_encode_cap(experts);
        return mapped_only_pinned(model, opts, dense_layers, free, total);
      };
    };
    const bool beside_drafter = (fit_experts || plain_probe_experts) && guards_spec_experts() && !probe_split;
    if (beside_drafter && !plain_experts) {
      // Plain decoding's fit: the same model and options without a drafter, from the same free memory.
      plain_experts = ExpertArithmetic{before[0], false};
      interfaces::ModelOptions base = mo;
      base.drafter = "none";
      base.speculative = false;
      std::string why;
      if (auto plain = interfaces::open_model(file_, base, &why)) {
        const auto opts = estimate_options(*plain);
        flyx_load_estimate whole{};
        const bool known = api_->estimate_load(&plain->desc(), &opts, free, total, &whole) == 0;
        if (known) plain_experts->cpu_arithmetic = whole.cpu_experts != 0;
        const uint64_t runtime = runtime_at(whole, fit_rows(whole, free));
        if (known && (runtime > room || whole.weights_bytes > room - runtime)) {
          plan::ResidencyFitter target_only;
          const auto cap = target_only.fit_weights(
              before, limits, false, [&](Caps trial) { return estimate_at(*plain, trial, whole, 0); }, host_room,
              reclaim, mapped_pinned_for(*plain, whole.dense_layers));
          if (cap) {
            const auto at_cap = estimate_at(*plain, *cap, whole, 0);
            plain_experts = ExpertArithmetic{(*cap)[0], at_cap && at_cap->cpu_experts != 0};
          }
        }
      }
    }
    auto probe = [&](Caps trial) -> std::optional<flyx_load_estimate> {
      auto est = estimate_at(*model_, trial, current, shortfall);
      if (est && beside_drafter && !can_keep_plain_experts(*est, trial[0])) {
        kept_split_for_drafter = true;
        return std::nullopt;
      }
      return est;
    };
    auto cap = fitter.fit_weights(before, limits, retry && !shortfall, probe, host_room, reclaim,
                                  mapped_pinned_for(*model_, current.dense_layers));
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
  auto open_plain_model = [&](std::string* why) {
    interfaces::ModelOptions base = mo;
    base.drafter = "none";
    base.speculative = false;
    return interfaces::open_model(file_, base, why);
  };
  auto start_plain_probe = [&](std::unique_ptr<interfaces::Model> plain) {
    before_probe = ProbeState{resident_layers, prefill_cap_, ple_placement, vdev, opt_.vision_device, load_adjustments_};
    drafter_model = std::move(model_);
    model_ = std::move(plain);
    probe = Probe::plain;
    fitter = plan::ResidencyFitter{};  // retries as plain decoding's own load takes them
    session_host_least = 0;
  };
  auto begin_plain_probe = [&] {
    std::string why;
    auto plain = open_plain_model(&why);
    if (!plain) return false;
    start_plain_probe(std::move(plain));
    return true;
  };
  // The mapped path the estimate alone gave (mapped_by_estimate), after an attempt of the drafter's load on it was
  // refused for memory (its weights, its plans or a session the GPU limits; not host memory's context): given back
  // (auto's path, the fit's state at its start), and plain decoding's own load next, as where the drafter's split
  // leaves plain decoding's (begin_plain_probe).  It decides: on the CPU path the load fails naming the split both fit;
  // in the GPU's bits the mapped path comes back on its word (the drafter's probe).
  auto doubt_mapped_path = [&](const std::string& why) {
    // Not while the cost fit loads the target alone first (cost_drafted holds the drafter's model): that attempt is not
    // the drafter's.
    if (!mapped_by_estimate || !cold_path_mapped || probe != Probe::none || cost_drafted) return false;
    // Plain decoding's model before any state moves.  Without its load nothing says which arithmetic plain decoding's
    // split takes, and the estimate that said so was just contradicted: the load fails rather than go on with the
    // drafter on either path (the loop's fast failure: a file's next drafter, else this error).
    std::string open_why;
    auto plain = open_plain_model(&open_why);
    if (!plain) {
      fast_fail_err = "the device refused the drafter's load on the mapped path the load's estimate gave (" + why +
                      "), and plain decoding's own load, which says which arithmetic its split takes, could not open "
                      "the model (" + open_why + ")";
      return true;
    }
    cold_path_mapped = mapped_by_estimate = false;
    estimate_doubted = true;
    resident_experts = start->resident_experts;
    resident_layers = start->resident_layers;
    prefill_cap_ = start->prefill_cap;
    ple_placement = start->ple_placement;
    vdev = start->vdev;
    opt_.vision_device = start->vision_device;
    load_adjustments_ = start->adjustments;
    cur_dw = start->dw;
    kept_split_for_drafter = true;  // the drafter's fit left plain decoding's split, as when the path was taken
    plain_experts = plain_probe_experts;
    fitter = plan::ResidencyFitter{};
    session_host_least = 0;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "expert_path");  // auto's (cold_path_auto)
    log::warn("flyx: tight VRAM during load (%s); retrying with: the target alone, for plain decoding's split (auto's "
              "cold-expert path again beside --drafter %s: the estimate that kept that split off the CPU path does not "
              "hold here)",
              why.c_str(), opt_.drafter.c_str());
    start_plain_probe(std::move(plain));
    return true;
  };
  // What an attempt whose weights opened lacks for its plans and a session, measured on that open model.  Passes longer
  // than the least (kept for a named drafter, or the caller's size) are lowered again at the least prefill rows
  // (kElasticMinPrefill; no reload) and the session placed beside them, the passes' buffers at the rows that did not
  // fit taken as the least rows' workspace scaled to them (a pass's buffers grow with its rows; scaling the workspace's
  // fixed part too errs toward a few experts fewer, never too few bytes); passes at the least are measured as they are.
  // Where no session is placed (not even the reserve, or its fixed state), the deficit is the reserve's and the least a
  // session keeps on the GPU.  0: not known (the least rows do not lower).
  // *at_least (where given): what passes of the least rows alone lack beside the session; 0 where they and a session
  // fit at this split.  Lowering fewer rows keeps the shared buffers a wider plan of this open made, so the room the
  // session was placed in is short by the wider buffers less the least rows' (taken as the wider ones scaled to the
  // rows, their fixed part too: the split may come out a step large, and the next attempt measures again).  Plans
  // lowered at the least rows whose calibration ran short count as lowered here: the session is what is measured.
  auto measure_shortfall = [&](plan::KvTiers at, int sessions, uint64_t* at_least = nullptr) -> uint64_t {
    const int rows = prefill_chunk_, cap = prefill_cap_;
    const int min_pf = std::min(kElasticMinPrefill, max_auto_prefill_rows());
    const bool relower = rows > min_pf;
    std::string why;
    bool lowered_least = !relower && plans_.prefill != nullptr;  // at the least rows already: the plans as they are
    if (at_least) *at_least = 0;
    uint64_t wide = 0;  // the shared buffers the wider plan made
    if (flyx_memory_info mi{}; relower && api_->memory && api_->memory(bm_, &mi) == 0) wide = mi.workspace;
    if (relower) {
      plans_.free(api_);
      prefill_cap_ = min_pf;
      lowered_least = lower_and_time(&why) || (at_least && plans_.prefill != nullptr);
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
        const uint64_t keep = plan::effective_device_reserve(mi.total, gpu_paged, opt_.vram_reserve,
                                                              mi.reserve_floor, measure_vram_paid_);
        if (api_->seq_size(bm_, &in_host, &s) == 0 && keep + s.device > mi.free) session = keep + s.device - mi.free;
      }
      if (least && (placed || session))
        need = session + (relower ? least / uint64_t(prefill_chunk_) * uint64_t(rows - prefill_chunk_) : 0);
      if (at_least && least && session) {
        const uint64_t kept = wide && least >= wide ? wide - wide / uint64_t(rows) * uint64_t(prefill_chunk_) : 0;
        *at_least = session - std::min(session, kept);
      }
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
    auto oo = make_open_options(*model_);
    if (api_->estimate_load(&model_->desc(), &oo, device_.mem_free, device_.mem_total, &whole) != 0 ||
        whole.experts_per_layer <= 0)
      return false;
    oo.gpu_experts_plus_one = flyx_encode_cap(whole.experts_per_layer - 1);
    return api_->estimate_load(&model_->desc(), &oo, device_.mem_free, device_.mem_total, &fewer) == 0 &&
           fewer.cpu_experts != 0;
  };
  int context_trades = 0;  // reopens at a smaller split for the context asked for (below)

  // A split of mapped experts fitted at the least passes (`least` rows) where the automatic ones (`wide`) do not fit
  // beside it: each wider width up to `wide`, doubling, at the most experts that fit beside it (the estimate's session
  // and pass buffers), priced against it on the reference requests (plan::cheapest_width, plan::reference_spans: a
  // 3,584-token fresh prompt and a 512-token reply; their passes' cold expert reads against their rounds'), and the
  // cheapest taken; the restore then widens the
  // passes into what the session's placement leaves (widen_prefill).  Qwen3.8 Flash-Next UD-IQ1_S at --ctx 4096 on an
  // RTX 5070 Ti: 168 experts and 256-row passes, its 3K prompt 17.9 s, or 163 at 512 rows, 11.0 s, decode 24.3 and
  // 23.0 tokens/s.  Not on the CPU path (its passes' cost is not link bytes, and the split changes its tokens).
  auto with_qsa_stage = [](const std::string& base) {
    const std::string stripped = interfaces::backend_opt_strip(base, "qsa_stage");
    return stripped.empty() ? std::string("qsa_stage=1") : stripped + ",qsa_stage=1";
  };
  auto has_all_widths = [](const plan::PassCompute& c, int least, int wide) {
    if (least <= 0 || wide <= least) return true;
    for (int r = least; r <= wide; r *= 2)
      if (!c.has(r)) return false;
    return true;
  };
  auto price_widths = [&](const flyx_load_estimate& est, uint64_t free_vram, uint64_t total_vram, int least,
                          int wide, bool vary_rows) {
    const plan::JointShape shape =
        joint_shape(*model_, est, tiers.method, tiers.method_arg, opt_.kv == FLYX_KV_FP8, clean_backend_opts);
    const uint64_t room = free_vram - std::min(free_vram, device_reserve(total_vram));
    const bool offloaded = fit_experts && resident_experts >= 0 && resident_experts < est.experts_per_layer &&
                           Fitter::maps_experts(est) && shape.moe_visits > 0;
    auto device_positions = [&](const flyx_load_estimate& e, int rows) {
      int positions = fit_ctx;
      if (opt_.kv_ram != 0) {
        if (opt_.kv_gpu >= 0) positions = std::min(positions, opt_.kv_gpu);
        if (e.target_kv_bytes_per_position) {
          const uint64_t left = room - std::min(room, e.weights_bytes + runtime_at(e, rows));
          positions = int(std::min(uint64_t(positions), left / e.target_kv_bytes_per_position));
        }
      }
      return positions;
    };
    auto hosts_qsa = [&](const flyx_load_estimate& e, int rows) {
      return e.qsa_host_bytes_per_position && shape.hosts_qsa(device_positions(e, rows), fit_ctx);
    };
    const bool qsa_hosted = hosts_qsa(est, least);
    const bool try_staging = qsa_stage_auto && !shape.qsa_stage &&
                             (qsa_hosted || (offloaded && hosts_qsa(est, wide)));
    if (!offloaded && !try_staging) return;

    const std::string staged_opts = try_staging ? with_qsa_stage(clean_backend_opts) : std::string();
    auto at_opt = [&](int n, bool staged) -> std::optional<flyx_load_estimate> {
      auto opts = estimate_options(*model_);
      if (n >= 0) opts.gpu_experts_plus_one = flyx_encode_cap(n);
      if (staged) opts.options = staged_opts.c_str();
      flyx_load_estimate e{};
      if (api_->estimate_load(&model_->desc(), &opts, free_vram, total_vram, &e) != 0) return std::nullopt;
      return e;
    };
    auto fits = [&](const flyx_load_estimate& e, int rows) {
      const uint64_t runtime = runtime_at(e, rows);
      return runtime <= room && e.weights_bytes <= room - runtime;
    };
    std::vector<plan::PassWidth> widths;
    const ExpertArithmetic before_widths{resident_experts < 0 ? est.experts_per_layer : resident_experts,
                                          est.cpu_experts != 0};
    auto add_width = [&](int n, int rows, bool staged, const flyx_load_estimate& e) {
      // The staging workspace can move experts past the pin budget and onto a different dot product.
      if (guards_spec_experts()) {
        if (plain_probe_experts && plain_probe_experts->cpu_arithmetic && n != plain_probe_experts->experts)
          return false;
        const auto guarded = plain_probe_experts ? before_widths : plain_experts.value_or(before_widths);
        if (!guarded.matches({n, e.cpu_experts != 0})) return false;
      }
      const int positions = device_positions(e, rows);
      const bool hosted = e.qsa_host_bytes_per_position && shape.hosts_qsa(positions, fit_ctx);
      widths.push_back({n, rows, staged, hosted, positions});
      return hosted;
    };
    if (offloaded) {
      // When one expert's plane is smaller than a VMM page (e.g. 819 KiB vs 2 MiB), dropping a single expert can
      // leave every layer's page count unchanged (weights_bytes == est.weights_bytes). Walk downward until pages
      // are actually freed, and price wider widths using actual freed bytes instead of returning early.
      int drop_n = resident_experts - 1;
      std::optional<flyx_load_estimate> fewer;
      while (drop_n >= 0) {
        fewer = at_opt(drop_n, false);
        if (!fewer || fewer->weights_bytes < est.weights_bytes) break;
        --drop_n;
      }
      double per_expert = 0.0;
      if (fewer && drop_n >= 0 && fewer->weights_bytes < est.weights_bytes) {
        uint64_t freed = est.weights_bytes - fewer->weights_bytes;
        uint64_t step = uint64_t(resident_experts - drop_n);
        // Use the average freed bytes across [0, resident_experts] for the initial guess when available so a
        // partial-layer page boundary at drop_n does not skew the starting split for wider passes.
        if (drop_n > 0) {
          if (const auto zero = at_opt(0, false); zero && zero->weights_bytes < est.weights_bytes) {
            freed = est.weights_bytes - zero->weights_bytes;
            step = uint64_t(resident_experts);
          }
        }
        per_expert = double(freed) / double(step);
      } else if (!try_staging && !qsa_hosted) {
        return;
      }
      const int max_rows = vary_rows ? wide : least;
      auto fit_experts_for = [&](int start_n, int max_n, int rows, bool staged)
          -> std::optional<std::pair<int, flyx_load_estimate>> {
        int n = std::clamp(start_n, 0, max_n);
        auto e = at_opt(n, staged);
        while (e && !fits(*e, rows) && n > 0) e = at_opt(--n, staged);
        if (!e || !fits(*e, rows)) return std::nullopt;
        while (n < max_n) {
          const auto up = at_opt(n + 1, staged);
          if (!up || !fits(*up, rows)) break;
          ++n;
          e = up;
        }
        return std::pair{n, *e};
      };
      const auto est_stg = try_staging ? at_opt(resident_experts, true) : std::nullopt;
      const uint64_t stg_more =
          est_stg && runtime_at(*est_stg, least) > runtime_at(est, least)
              ? runtime_at(*est_stg, least) - runtime_at(est, least)
              : 0;
      for (int rows = least; rows <= max_rows; rows *= 2) {
        int n = resident_experts;
        auto at_width = est;
        if (rows > least && !fits(est, rows)) {
          if (per_expert <= 0.0 || drop_n < 0) break;
          const uint64_t r_wide = runtime_at(est, rows), r_least = runtime_at(est, least);
          const uint64_t more = r_wide > r_least ? r_wide - r_least : 0;
          const uint64_t drop = uint64_t(std::ceil(double(more) / per_expert));
          const int guess = std::min(drop_n, drop < uint64_t(resident_experts) ? resident_experts - int(drop) : 0);
          const auto fitted = fit_experts_for(guess, drop_n, rows, false);
          if (!fitted) break;
          n = fitted->first;
          at_width = fitted->second;
        }
        const bool hosted = add_width(n, rows, shape.qsa_stage, at_width);
        if (hosted && est_stg) {
          if (n == resident_experts && fits(*est_stg, rows)) {
            add_width(n, rows, true, *est_stg);
          } else if (const auto at_n = n < resident_experts ? at_opt(n, true) : std::nullopt;
                     at_n && fits(*at_n, rows)) {
            add_width(n, rows, true, *at_n);
          } else if (per_expert > 0.0 && stg_more > 0 && drop_n >= 0) {
            const int max_stg = std::min(n, drop_n);
            const uint64_t drop = uint64_t(std::ceil(double(stg_more) / per_expert));
            const int guess = std::min(max_stg, drop < uint64_t(n) ? n - int(drop) : 0);
            if (const auto n_stg = fit_experts_for(guess, max_stg, rows, true))
              add_width(n_stg->first, rows, true, n_stg->second);
          }
        }
      }
    } else {
      const int rows = opt_.prefill_chunk > 0 ? opt_.prefill_chunk : wide;
      if (!hosts_qsa(est, rows)) return;
      const auto est_stg = at_opt(-1, true);
      if (!est_stg || !fits(*est_stg, rows)) return;
      add_width(before_widths.experts, rows, false, est);
      add_width(before_widths.experts, rows, true, *est_stg);
    }
    if (widths.size() < 2) return;
    price_widths_ran = true;
    measure_link_rate();
    std::vector<double> costs;
    plan::LinkModel link;
    link.bytes_per_ms = link_bytes_per_ms_;
    if (api_->qsa_fetch_rate && std::any_of(widths.begin(), widths.end(), [](const plan::PassWidth& w) {
          return w.qsa_hosted && !w.qsa_stage;
        })) {
      const auto opts = estimate_options(*model_);
      double fetch = 0;
      if (api_->qsa_fetch_rate(&model_->desc(), &opts, &fetch) == 0 && std::isfinite(fetch) && fetch > 0)
        link.qsa_fetch_bytes_per_ms = fetch;
    }
    const int pick = plan::cheapest_width(shape, widths, fit_ctx, &costs, link,
                                          pass_compute.empty() ? nullptr : &pass_compute);
    if (opt_.verbose) {
      std::string all;
      for (size_t i = 0; i < widths.size(); ++i)
        all += (i ? ", " : "") + std::to_string(widths[i].experts) + " experts at " +
               std::to_string(widths[i].rows) + " rows" + (widths[i].qsa_stage ? " +qsa_stage" : "") + " " +
               std::to_string(int(costs[i])) + " ms";
      plan::RequestSpan spans[3];
      plan::reference_spans(fit_ctx, least, spans);
      const double rate_gb_s = (link.bytes_per_ms > 0 ? link.bytes_per_ms : plan::kDefaultLinkBytesPerMs) / 1e6;
      log::info("flyx: prefill passes priced against resident experts (a %d-token fresh prompt and a %d-token reply, "
                "uniform routing at %.1f GB/s%s%s, unstaged QSA fetch %.2f GB/s%s): %s",
                spans[0].begin - spans[0].reused, spans[0].end - spans[0].begin, rate_gb_s,
                link.bytes_per_ms > 0 ? "" : " fallback", pass_compute.empty() ? "" : " + measured compute",
                (link.qsa_fetch_bytes_per_ms > 0 ? link.qsa_fetch_bytes_per_ms : rate_gb_s * 1e6) / 1e6,
                link.qsa_fetch_bytes_per_ms > 0 ? " measured" : " at the link's", all.c_str());
    }
    if (pick <= 0) return;
    const plan::PassWidth w = widths[size_t(pick)];
    if (w.qsa_stage && try_staging) {
      clean_backend_opts = staged_opts;
      upsert_adj("qsa_stage", "auto", "1", "QSA prefill host K/V staged on GPU (released for decode)");
    }
    // When keeping all resident_experts wins (a wider pass already fits in slack without dropping experts), leave
    // prefill_cap_ at least and passes_before_cut at wide so widen_prefill widens at resident_experts while pricing
    // against the actual session's K/V placement and keep_sessions.
    if (!offloaded || w.experts == resident_experts) return;
    resident_experts = w.experts;
    const auto n = std::to_string(w.experts);
    upsert_adj("gpu_experts", "all", n,
               n + " resident experts per layer on average, remaining weights in host memory (for prefill passes of " +
                   std::to_string(w.rows) + " rows" + (w.qsa_stage ? ", QSA staging" : "") + ")");
    if (vary_rows) {
      if (w.rows >= wide) {
        prefill_cap_ = 0;
        passes_before_cut = 0;
        erase_adj("prefill_chunk");
      } else {
        prefill_cap_ = w.rows;
        upsert_adj("prefill_chunk", std::to_string(wide), std::to_string(w.rows),
                   "Prefill passes of " + std::to_string(w.rows) + " rows instead of " + std::to_string(wide) +
                       " (a slower prompt)");
      }
    }
  };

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
    plan::JointShape shape =
        joint_shape(*model_, now, budget_.layout.method, budget_.layout.method_arg, opt_.kv == FLYX_KV_FP8,
                    clean_backend_opts);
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
    const auto host = physical_host_rooms();
    std::map<int, WeightEstimate> held;
    auto weights_at = [&](int n) -> const WeightEstimate* {
      if (auto it = held.find(n); it != held.end()) return &it->second;
      auto opts = make_open_options(*model_);
      opts.gpu_experts_plus_one = flyx_encode_cap(n);
      flyx_load_estimate e{};
      if (api_->estimate_load(&model_->desc(), &opts, free, total, &e) != 0 || e.cpu_experts) return nullptr;
      return &(held[n] = {e.weights_bytes, offload_host(*model_, e, opts, free, total, /*split_pools=*/true)});
    };
    const auto* now_w = weights_at(have);
    if (!now_w) return keep;
    const auto base_w = *now_w;
    auto place = [&](int n, int rows) {
      plan::LoadFitCandidate c;
      const auto* w = weights_at(n);
      if (!w) return c;
      const int64_t ws = int64_t(double(ws_now) * double(rows) / double(prefill_chunk_));
      const int64_t grows = int64_t(w->device) - int64_t(base_w.device) + ws - int64_t(ws_now);
      const int64_t room = int64_t(budget_.sessions_room) - grows;
      const auto host_left = Fitter::host_after_reopen(host, base_w.host, w->host, at.ram);
      if (room <= 0 || !host_left) return c;
      flyx_seq_layout l{};
      flyx_seq_size s{};
      if (!plan::place_in_room(api_, bm_, at, budget_, uint64_t(room), host_left->pinned, &l, &s, ctx,
                               budget_.layout.strata_from, host_left->pageable))
        return c;
      c.point.experts = n;
      c.point.device_positions = std::min(l.device_positions, l.max_ctx);
      c.point.hosted = l.method == FLYX_KV_READ_ALL ? 0 : std::min(l.copy_host, s.copies);
      c.point.strata_from = switch_follows ? switch_of(c.point) : s.strata_from;
      c.point.rows = rows;
      c.point.qsa_round = double(s.qsa_round_bytes);
      c.point.qsa_prompt = double(s.qsa_prompt_bytes);
      c.point.max_ctx = l.max_ctx;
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
      for (int n = have; n >= 0; --n) {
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
  start = StartState{resident_experts, resident_layers, prefill_cap_, ple_placement, vdev, opt_.vision_device,
                     load_adjustments_, cur_dw};
  // The drafter is the load's: no other is tried.  A kept MTP (mtp_kept) is a list of one, none after it.
  bool settled = !(recommended || mtp_kept) || !opt_.elastic_load;
  // Where the estimate already puts plain decoding's split on the CPU's arithmetic (or the target-only QSA load did)
  // and leaves it no room beside a drafter the load chose (a kept MTP, a file's list), no split keeps the drafter's
  // tokens plain decoding's and the mapped path is refused (mapped_path_refused): the load takes the file's next
  // drafter at once (the loop's fast failure; none after a kept MTP), without uploading the weights for plain
  // decoding's own load and the drafter's probe, which would end there too.  A drafter the caller named keeps the
  // probes: they find the split its refusal names (--gpu-experts N), one both loads take, which an estimate cannot.
  auto drop_by_estimate = [&] {
    if (settled || probe != Probe::none || !mapped_path_refused()) return false;
    fast_fail_err = "no room beside the drafter for plain decoding's split, " +
                    split_name(plain_experts ? plain_experts->experts : -1) +
                    " by the load's estimate, whose cold experts take the CPU's arithmetic";
    return true;
  };
  auto fit_before_open = [&] {
    fit_ctx = joint_ctx;
    fast_fail_err.clear();
    compute_least = compute_wide = 0;
    price_widths_ran = false;
    width_pricing_input.reset();
    priced_cut = false;
    // Beside a drafter, where a split would leave experts to the CPU, the split plain decoding keeps is the target's joint
    // split: plain decoding's own load takes it (below), and fit_weights holds the drafter to it.
    if (!plain_probe_experts && joint_split && joint_estimate && model_->drafters() > 0 && !cold_path_mapped)
      plain_experts = ExpertArithmetic{*joint_split, joint_estimate->cpu_experts != 0};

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
          const uint64_t runtime = runtime_at(est, fit_rows(est, free_vram));
          if (runtime > room || est.weights_bytes > room - runtime) {
            if (step_down(/*comfort_only=*/false, &est, free_vram, total_vram) ||
                fit_weights(est, free_vram, total_vram, false, 0))
              continue;
            // The estimate already finds no room for plain decoding's split beside the drafter: no upload tries it.
            if (kept_split_for_drafter && plain_experts &&
                take_mapped_path(split_name(plain_experts->experts) + " by the load's estimate, which leaves it no room"))
              continue;
            if (kept_split_for_drafter && plain_experts && drop_by_estimate()) return;
            // Neither stepping down optional components nor offloading weights fits fit_ctx.  Where the backend's
            // session estimate scales with context (e.g., GPU-resident K/V on QSA models), find the longest context
            // that fits at the minimum host-feasible GPU weights: fail fast on an explicit --ctx N naming that max,
            // shorten fit_ctx under --ctx max so it never trails an explicit --ctx N, and under default context
            // shorten fit_ctx when whole weights do not fit on the GPU either.
            const bool ple_may_move = ple && ple_placement == FLYX_PLE_AUTO && est.ple_placement == FLYX_PLE_GPU;
            if (est.session_bytes && fit_ctx > plan::kLeastCtx && !ple_may_move &&
                !(kept_split_for_drafter && probe == Probe::none)) {
              auto est_for = [&](int ctx, int exp_cap, int lay_cap) -> std::optional<flyx_load_estimate> {
                flyx_open_options oo = make_open_options(*model_);
                oo.max_ctx = ctx;
                if (exp_cap >= 0) oo.gpu_experts_plus_one = flyx_encode_cap(exp_cap);
                if (lay_cap >= 0) oo.gpu_layers_plus_one = flyx_encode_cap(lay_cap);
                flyx_load_estimate e{};
                if (api_->estimate_load(&model_->desc(), &oo, free_vram, total_vram, &e) != 0) return std::nullopt;
                return e;
              };
              auto host_avail_now = [&] {
                const auto ram = os::host_memory();
                return plan::ResidencyFitter::host_rooms(ram, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_)
                    .minus(session_host_least);
              };
              plan::ResidencyFitter::HostRoom hrooms = host_avail_now();
              auto classify_for = [&](const flyx_load_estimate& e, int exp_cap, int lay_cap) {
                const int exp = exp_cap < 0 ? e.experts_per_layer : exp_cap;
                const int lay = lay_cap < 0 ? e.dense_layers : lay_cap;
                uint64_t mapped_only = UINT64_MAX;
                if (hrooms.pinned > hrooms.pageable && Fitter::maps_experts(e) && lay < e.dense_layers) {
                  if (const auto em = est_for(plan::kLeastCtx, exp, e.dense_layers); em && Fitter::maps_experts(*em))
                    mapped_only = em->offload_pinned_bytes;
                }
                return plan::ResidencyFitter::classify_offload(e, {exp, lay}, {e.experts_per_layer, e.dense_layers},
                                                               mapped_only);
              };
              bool reclaimed = false;
              auto host_ok = [&](const flyx_load_estimate& e, int exp_cap, int lay_cap) {
                const auto hb = classify_for(e, exp_cap, lay_cap);
                if (hrooms.fits(hb.pool_pinned, hb.non_pool)) return true;
                if (!reclaimed) {
                  reclaimed = true;
                  ahead.stop();
                  file_.release_pages();
                  hrooms = host_avail_now();
                  const auto hb2 = classify_for(e, exp_cap, lay_cap);
                  return hrooms.fits(hb2.pool_pinned, hb2.non_pool);
                }
                return false;
              };
              const bool beside_drafter = fit_experts && guards_spec_experts() && !probe_split;
              int min_exp = resident_experts, min_lay = resident_layers;
              bool host_capped = false;
              // A split the backend cannot make leaves its experts on the GPU, and its estimate is the one with every
              // expert resident beside the same dense layers (CUDA, where the cold experts' host pages, with any
              // offloaded dense layer's, exceed what the driver may pin and no CPU path takes them: offload_plan.cpp;
              // a split it makes can come out a little above it near full residency, with the mapping's own buffers).
              // Host memory takes no such split: taking one as host-feasible put the least split at no resident
              // expert, or at no resident dense layer beside the experts' split, and blamed the GPU (Flash-Next
              // UD-IQ1_S on a 16 GB GPU with 20 GiB of RAM free: experts 291 a layer, then dense layers 0, past the
              // pinned budget together).
              std::optional<flyx_load_estimate> e_whole;
              int e_whole_lay = INT_MIN;
              auto offloads = [&](const flyx_load_estimate& e, int exp_cap, int lay_cap) {
                if (exp_cap < 0 || exp_cap >= e.experts_per_layer) return true;
                if (!e_whole || e_whole_lay != lay_cap) {
                  e_whole = est_for(plan::kLeastCtx, e.experts_per_layer, lay_cap);
                  e_whole_lay = lay_cap;
                }
                return !e_whole || e.weights_bytes != e_whole->weights_bytes;
              };
              if (fit_experts && est.experts_per_layer > 0) {
                const int cur = resident_experts < 0 ? est.experts_per_layer : resident_experts;
                const auto e0 = est_for(plan::kLeastCtx, 0, min_lay);
                if (e0 && beside_drafter && !can_keep_plain_experts(*e0, 0)) {
                  min_exp = plain_experts ? plain_experts->experts : cur;
                } else if (e0 && offloads(*e0, 0, min_lay) && host_ok(*e0, 0, min_lay)) {
                  min_exp = 0;
                } else {
                  int lo = 0, hi = cur, best = cur;
                  while (lo <= hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if (auto em = est_for(plan::kLeastCtx, mid, min_lay);
                        em && offloads(*em, mid, min_lay) && host_ok(*em, mid, min_lay) &&
                        (!beside_drafter || can_keep_plain_experts(*em, mid))) {
                      best = mid;
                      hi = mid - 1;
                    } else {
                      lo = mid + 1;
                    }
                  }
                  min_exp = best;
                  if (min_exp > 0) host_capped = true;
                }
              }
              if (fit_layers && est.dense_layers > 0) {
                const int cur = resident_layers < 0 ? est.dense_layers : resident_layers;
                const auto e0 = est_for(plan::kLeastCtx, min_exp, 0);
                if (e0 && offloads(*e0, min_exp, 0) && host_ok(*e0, min_exp, 0)) {
                  min_lay = 0;
                } else {
                  int lo = 0, hi = cur, best = cur;
                  while (lo <= hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if (auto em = est_for(plan::kLeastCtx, min_exp, mid);
                        em && offloads(*em, min_exp, mid) && host_ok(*em, min_exp, mid)) {
                      best = mid;
                      hi = mid - 1;
                    } else {
                      lo = mid + 1;
                    }
                  }
                  min_lay = best;
                  if (min_lay > 0) host_capped = true;
                }
              }
              // Whether what the driver may pin, not the host room, stopped the split: the next split down fits the
              // host room, but the backend does not make it.
              bool pin_capped = false;
              if (host_capped) {
                auto refused = [&](int exp_cap, int lay_cap) {
                  const auto e = est_for(plan::kLeastCtx, exp_cap, lay_cap);
                  return e && !offloads(*e, exp_cap, lay_cap) && host_ok(*e, exp_cap, lay_cap);
                };
                pin_capped = (fit_experts && min_exp > 0 && min_exp <= est.experts_per_layer &&
                              refused(min_exp - 1, min_lay)) ||
                             (fit_layers && min_lay > 0 && min_lay <= est.dense_layers && refused(min_exp, min_lay - 1));
              }
              auto fits_est = [&](const flyx_load_estimate& e) {
                const uint64_t rt = runtime_at(e, fit_rows(e, free_vram));
                return rt <= room && e.weights_bytes <= room - rt && host_ok(e, min_exp, min_lay);
              };
              const auto e_min_least = est_for(plan::kLeastCtx, min_exp, min_lay);
              const auto e_min_full = est_for(fit_ctx, min_exp, min_lay);
              // Distinguish true GPU-resident K/V growth (e.g. QSA) from both tiny per-token non-KV metadata (such as
              // CUDA's 4 B/token oracle array or FP8 scale vectors on host-tierable models) and bounded sliding-window
              // K/V rings (window_kv_bytes_per_position).  Sliding-window layers (target and draft alike, e.g. DSpark)
              // stay GPU-resident and grow up to `window + span` before capping as a fixed ring, so probing below the
              // window (e.g. --ctx 4096 on Inkling-2-Mini with 40 SWA layers and window 4096) would falsely treat
              // bounded SWA growth as unbounded GPU-only global K/V and fast-fail shorter contexts where longer
              // contexts load.
              int max_swa_window = 0;
              const flyx_model_desc& desc = model_->desc();
              for (int i = 0; i < desc.n_states; ++i)
                if (desc.states[i].kind == FLYX_STATE_KV && desc.states[i].window > max_swa_window)
                  max_swa_window = desc.states[i].window;
              int probe_lo = plan::kLeastCtx, probe_hi = fit_ctx;
              const int swa_span = std::max<int>(4096, std::max(opt_.prefill_chunk, max_auto_prefill_rows()) + 1024);
              if (max_swa_window > 0 && max_swa_window <= (INT_MAX / 2) - swa_span) {
                probe_lo = std::max<int>(plan::kLeastCtx, max_swa_window + swa_span);
                probe_hi = probe_lo + std::max<int>(plan::kLeastCtx, 4096);
              } else if (e_min_full && e_min_full->window_kv_bytes_per_position > 0) {
                probe_lo = std::max<int>(plan::kLeastCtx, 4096 + swa_span);
                probe_hi = probe_lo + std::max<int>(plan::kLeastCtx, 4096);
              }
              const auto e_probe_lo = probe_lo == plan::kLeastCtx ? e_min_least : est_for(probe_lo, min_exp, min_lay);
              const auto e_probe_hi = probe_hi == fit_ctx ? e_min_full : est_for(probe_hi, min_exp, min_lay);
              const uint64_t sess_growth = e_probe_lo && e_probe_hi &&
                                                   e_probe_hi->session_bytes > e_probe_lo->session_bytes
                                               ? e_probe_hi->session_bytes - e_probe_lo->session_bytes
                                               : 0;
              const uint64_t per_tok = sess_growth / uint64_t(probe_hi - probe_lo);
              const uint64_t kv_thresh =
                  std::max<uint64_t>(128, e_min_full ? e_min_full->target_kv_bytes_per_position / 2 : 0);
              const bool gpu_only_kv =
                  e_min_least && e_min_full && e_probe_lo && e_probe_hi && per_tok >= kv_thresh;
              // Also where host memory held none of the splits the GPU holds (the fit above: host_limited) with K/V
              // the GPU keeps only part of (QSA's host store, tiered K/V): the split the open takes, below.
              const bool host_split_only = !gpu_only_kv && fitter.host_limited() && e_min_least && e_min_full;
              if (gpu_only_kv || host_split_only) {
                int max_fit_ctx = 0;
                if (gpu_only_kv && fits_est(*e_min_least)) {
                  int lo = 1, hi = (fit_ctx - 1) / plan::kLeastCtx;
                  while (lo <= hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if (auto em = est_for(mid * plan::kLeastCtx, min_exp, min_lay); em && fits_est(*em)) {
                      max_fit_ctx = mid * plan::kLeastCtx;
                      lo = mid + 1;
                    } else {
                      hi = mid - 1;
                    }
                  }
                }
                const bool offloaded =
                    (fit_experts && min_exp >= 0 && min_exp < e_min_full->experts_per_layer) ||
                    (fit_layers && min_lay >= 0 && min_lay < e_min_full->dense_layers);
                const int min_rows = (opt_.prefill_chunk > 0 || (drafter_named && probe != Probe::plain))
                                         ? fit_rows(*e_min_full, free_vram)
                                         : std::min(kElasticMinPrefill, max_auto_prefill_rows());
                const uint64_t cached_slack =
                    (!extra_measured && session_extra > e_min_full->graph_room_bytes)
                        ? session_extra - e_min_full->graph_room_bytes
                        : 0;
                // Host memory stops fit_ctx where the GPU would hold it with the split host memory cannot take: the
                // device weights with no resident expert (dense layer) past those host memory keeps there, along the
                // backend's one-step slope at the split (it prices a split past what it may pin as the whole weights:
                // offloads).  Where even that leaves the context too little, the GPU stops it, and host memory only
                // the longest context.
                auto host_stops_ctx = [&]() {
                  auto step = [&](bool experts) -> uint64_t {
                    const int n = experts ? e_min_full->experts_per_layer : e_min_full->dense_layers;
                    const int at = experts ? min_exp : min_lay;
                    const int lo = at < n ? at : at - 1;
                    if (lo < 0) return 0;
                    const auto a = experts ? est_for(fit_ctx, lo, min_lay) : est_for(fit_ctx, min_exp, lo);
                    const auto b = experts ? est_for(fit_ctx, lo + 1, min_lay) : est_for(fit_ctx, min_exp, lo + 1);
                    return a && b && b->weights_bytes > a->weights_bytes ? b->weights_bytes - a->weights_bytes : 0;
                  };
                  uint64_t freed = 0;
                  if (fit_experts && min_exp > 0) freed += uint64_t(min_exp) * step(true);
                  if (fit_layers && min_lay > 0) freed += uint64_t(min_lay) * step(false);
                  const uint64_t w0 = e_min_full->weights_bytes > freed ? e_min_full->weights_bytes - freed : 0;
                  const uint64_t rt = runtime_at(*e_min_full, fit_rows(*e_min_full, free_vram));
                  return rt <= room && w0 <= room - rt;
                };
                auto format_fast_fail = [&](bool host_reason) {
                  const uint64_t sess_need =
                      uint64_t(session_at(*e_min_full, min_rows)) + std::max(session_extra, e_min_full->graph_room_bytes);
                  const uint64_t prefill_min =
                      e_min_full->prefill_fixed_bytes + uint64_t(min_rows) * e_min_full->prefill_row_bytes;
                  const uint64_t after_weights =
                      room > e_min_full->weights_bytes + prefill_min ? room - e_min_full->weights_bytes - prefill_min : 0;
                  std::string msg;
                  if (host_reason) {
                    const auto hb = classify_for(*e_min_full, min_exp, min_lay);
                    const uint64_t off_need = hb.pool_pinned + hb.non_pool;
                    const uint64_t hroom = hrooms.limiting(hb.pool_pinned, hb.non_pool);
                    msg = "Not enough host memory for " + std::to_string(fit_ctx) +
                          "-token context (offloaded weights need " + gb(off_need) + ", " + gb(hroom) +
                          " available).";
                  } else if (host_capped && host_stops_ctx()) {
                    // Host memory, not the GPU, stops the split: it takes no more of the weights than this, and what
                    // stays on the GPU leaves the session too little.
                    const auto hb = classify_for(*e_min_full, min_exp, min_lay);
                    msg = "Not enough host memory for " + std::to_string(fit_ctx) + "-token context: " +
                          (pin_capped ? "what the GPU driver may pin of it takes " : "it takes ") +
                          gb(hb.pool_pinned + hb.non_pool) + " of the weights at most (" +
                          gb(hrooms.limiting(hb.pool_pinned, hb.non_pool)) + " available), which leaves " +
                          gb(e_min_full->weights_bytes) + " of them on the GPU and " + gb(after_weights) +
                          " of its memory for the context, which needs " + gb(sess_need) + ".";
                  } else {
                    msg = "Not enough VRAM for " + std::to_string(fit_ctx) + "-token context (needs " + gb(sess_need) +
                          ", " + gb(after_weights) + " free after weights).";
                  }
                  if (max_fit_ctx > 0) {
                    msg += " Max supported context: " + std::to_string(max_fit_ctx) + " tokens";
                    if (offloaded)
                      msg += host_capped ? " (with weight offloading, limited by host RAM)" : " (with weight offloading)";
                    msg += ".";
                  } else {
                    msg += host_capped
                               ? " Even a " + std::to_string(plan::kLeastCtx) +
                                     "-token context does not fit (host RAM limits further weight offloading)."
                               : " Even a " + std::to_string(plan::kLeastCtx) +
                                     "-token context does not fit on this GPU.";
                  }
                  return msg;
                };
                if (host_split_only) {
                  // K/V the GPU keeps only part of: after the open the placement trades its GPU positions for host
                  // memory, so the context's estimate refuses nothing here, nor does host memory read before the
                  // model's pages are (it can grow during the read: #132).  Where the least split host memory takes
                  // fits the GPU beside the least context, the open takes it, and the session's placement decides the
                  // context; the whole weights failed on the GPU first (Flash-Next UD-IQ1_S at --ctx 1048576 on a 16 GB
                  // GPU: "Not enough VRAM while loading weights (16.61 GB GPU)").
                  const uint64_t need_least = e_min_least->weights_bytes + runtime_at(*e_min_least, min_rows);
                  const uint64_t least_deficit = need_least > room ? need_least - room : 0;
                  const uint64_t est_slack =
                      std::min<uint64_t>(64ull << 20, e_min_least->weights_bytes / 16) + cached_slack;
                  if (least_deficit <= est_slack) {
                    if (fit_experts && min_exp >= 0 && min_exp < e_min_least->experts_per_layer &&
                        min_exp != resident_experts) {
                      resident_experts = min_exp;
                      const auto n = std::to_string(resident_experts);
                      upsert_adj("gpu_experts", "all", n,
                                 n + " resident experts per layer on average, remaining weights in host memory");
                    }
                    if (fit_layers && min_lay >= 0 && min_lay < e_min_least->dense_layers &&
                        min_lay != resident_layers) {
                      resident_layers = min_lay;
                      const auto n = std::to_string(resident_layers);
                      upsert_adj("gpu_layers", "all", n,
                                 n + " target layers resident on GPU, remaining linear weights streamed from RAM");
                    }
                  }
                  break;
                }
                if (opt_.ctx_given && !opt_.ctx_max) {
                  if (fits_est(*e_min_full)) continue;  // reclaimed host pages made fit_ctx feasible
                  const uint64_t need_min = e_min_full->weights_bytes + runtime_at(*e_min_full, min_rows);
                  const uint64_t vram_deficit = need_min > room ? need_min - room : 0;
                  // Allow borderline deficits within estimate_load's arena rounding (<=64 MiB) + cached session_extra
                  // to proceed to open() + give_back() + plan_memory() rather than falsely rejecting a fitting load.
                  const uint64_t est_slack =
                      std::min<uint64_t>(64ull << 20, e_min_full->weights_bytes / 16) + cached_slack;
                  const bool host_fail = !host_ok(*e_min_full, min_exp, min_lay);
                  if (host_fail || vram_deficit > est_slack)
                    fast_fail_err = format_fast_fail(host_fail && vram_deficit <= est_slack);
                  break;
                }
                if (opt_.ctx_max) {
                  if (max_fit_ctx > 0) {
                    fit_ctx = max_fit_ctx;
                    continue;
                  }
                  const uint64_t need_least = e_min_least->weights_bytes + runtime_at(*e_min_least, min_rows);
                  const uint64_t least_deficit = need_least > room ? need_least - room : 0;
                  const uint64_t est_slack =
                      std::min<uint64_t>(64ull << 20, e_min_least->weights_bytes / 16) + cached_slack;
                  const bool host_fail = !host_ok(*e_min_least, min_exp, min_lay);
                  if (host_fail || least_deficit > est_slack)
                    fast_fail_err = format_fast_fail(host_fail && least_deficit <= est_slack);
                  break;
                }
                // Default context (no --ctx given): keep whole weights on GPU if they fit at plan::kLeastCtx tokens
                // (plan_memory picks the longest GPU context beside them); only when whole weights exceed VRAM do we
                // offload at max_fit_ctx.
                const auto e_cur_least = est_for(plan::kLeastCtx, resident_experts, resident_layers);
                if (!e_cur_least || !fits_est(*e_cur_least)) {
                  if (max_fit_ctx > 0) {
                    fit_ctx = max_fit_ctx;
                    continue;
                  }
                  const uint64_t need_least = e_min_least->weights_bytes + runtime_at(*e_min_least, min_rows);
                  const uint64_t least_deficit = need_least > room ? need_least - room : 0;
                  const uint64_t est_slack =
                      std::min<uint64_t>(64ull << 20, e_min_least->weights_bytes / 16) + cached_slack;
                  const bool host_fail = !host_ok(*e_min_least, min_exp, min_lay);
                  if (host_fail || least_deficit > est_slack)
                    fast_fail_err = format_fast_fail(host_fail && least_deficit <= est_slack);
                }
              }
            }
            break;
          }
          room -= runtime + est.weights_bytes;
          if (req_dw == interfaces::DraftWeightsMode::kAuto && cur_dw == interfaces::DraftWeightsMode::kAuto &&
              meaningful_draft_savings(est) && est.comfort_margin_bytes > room) {
            if (step_down(/*comfort_only=*/true, &est, free_vram, total_vram)) continue;
          }
          // The split stands at the least passes; where the automatic passes do not fit beside it and a session, the
          // first open lowers the least (the ladder's cut, made here rather than by a reload a width), and the room
          // the session's placement leaves widens them back as priced (widen_prefill).  Where the fit took weights
          // off the GPU (dense layers streamed, experts mapped), or kept every weight resident under automatic fitting,
          // too: wider passes take what the session's placement would hold (its K/V positions and low-bit copies on the
          // GPU), which price_widths and the restore price with link + measured compute time; taking them unpriced
          // wherever they happen to fit made one configuration load two ways (Qwen3.8-27B Q4_K_M at --ctx 32768, 59 of
          // 64 layers: 1,024-row passes and 14 of 16 layers' copies in host memory, or 256-row passes with all copies
          // and 2,048 positions on the GPU, by a few MB of free memory).  Not where cold experts run on the CPU (no
          // price: their passes' cost is not link bytes), nor on a split the caller gave.
          const int least = fit_rows(est, free_vram),
                    wide = auto_prefill_rows(free_vram - std::min(free_vram, est.weights_bytes),
                                             max_auto_prefill_rows());
          const bool link_prices_experts = est.cold_path != plan::kCpuPath && !est.cpu_experts;
          const bool fit_off_gpu =
              link_prices_experts &&
              ((fit_layers && resident_layers >= 0 && resident_layers < est.dense_layers) ||
               (fit_experts && resident_experts >= 0 && resident_experts < est.experts_per_layer));
          const bool resident_auto = target_resident_auto && link_prices_experts;
          const int effective_wide = std::min(wide, fit_ctx);
          if (est.session_bytes && !opt_.prefill_chunk && (!drafter_named || resident_auto) && least < effective_wide &&
              !prefill_cap_ && (runtime_at(est, wide) - runtime > room || fit_off_gpu || resident_auto)) {
            prefill_cap_ = least;
            passes_before_cut = wide;
            priced_cut = resident_auto;
            upsert_adj("prefill_chunk", std::to_string(wide), std::to_string(least),
                       "Prefill passes of " + std::to_string(least) + " rows instead of " + std::to_string(wide) +
                           " (a slower prompt)");
            if (link_prices_experts && api_->link_rate) {
              compute_least = least;
              compute_wide = effective_wide;
              const int exp_bucket = offload_bucket(resident_experts, est.experts_per_layer);
              const int lay_bucket = offload_bucket(resident_layers, est.dense_layers);
              const std::string next_key =
                  "flyx pass compute 2|files " + std::to_string(files_id_) + "|backend " +
                  sanitize_key_field(backend_name_) + "|device " + sanitize_key_field(device_.name) + " " +
                  std::to_string(device_.mem_total) + " sm " + std::to_string(device_.sm_major) + "." +
                  std::to_string(device_.sm_minor) + " sms " + std::to_string(device_.sm_count) + "|driver " +
                  sanitize_key_field(os::gpu_driver_version()) + "|abi " +
                  std::to_string(FLYX_BACKEND_ABI_VERSION) + "|build " + sanitize_key_field(backend_build_) +
                  "|kv " + std::to_string(opt_.kv) + "|act " + sanitize_key_field(opt_.activations) + "|drafter " +
                  sanitize_key_field(opt_.drafter) + ":" + interfaces::draft_weights_name(cur_dw) + "|offload " +
                  std::to_string(exp_bucket) + ":" + std::to_string(lay_bucket) + "|opts " +
                  sanitize_key_field(clean_backend_opts);
              if (next_key != pass_compute_key) {
                pass_compute_key = next_key;
                pass_compute.points.clear();
                pass_compute_measured = false;
                pass_compute_loaded_from_disk = false;
                if (const auto cached = read_pass_compute(room_dir, pass_compute_key)) {
                  pass_compute = *cached;
                  pass_compute_loaded_from_disk = true;
                  if (opt_.verbose) {
                    std::string pts;
                    for (const auto& pt : pass_compute.points)
                      pts += (pts.empty() ? "" : ", ") + std::to_string(pt.rows) + "r=" +
                             std::to_string(int(std::lround(pt.ms))) + "ms";
                    log::info("flyx: prefill pass compute (%s) from cache %s", pts.c_str(), room_dir.c_str());
                  }
                }
              }
            }
            if (link_prices_experts) {
              width_pricing_input = WidthPricingInput{est, free_vram, total_vram, resident_experts, wide,
                                                      clean_backend_opts};
              price_widths(est, free_vram, total_vram, least, effective_wide, /*vary_rows=*/true);
            } else if (qsa_stage_auto) {
              price_widths(est, free_vram, total_vram, least, effective_wide, /*vary_rows=*/false);
            }
          } else if (est.session_bytes && qsa_stage_auto) {
            price_widths(est, free_vram, total_vram, least, effective_wide, /*vary_rows=*/false);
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
      if (guards_spec_experts() && plain_experts && plain_experts->cpu_arithmetic) {
        split = plain_experts->experts;
      } else if (model_->drafters() > 0 && joint_estimate && !joint_estimate->cpu_experts) {
        // One row's cold experts, as plain decoding's: uniform routing counts a drafter's rows as if each chose its own,
        // where consecutive tokens route much alike (a marginal NVFP4 expert saves a DSpark w3 round on PCIe 5.0 x16
        // 3.0-4.4 ms a GB, RFC 1.5: about 0.19 link bytes a byte of residency, against 0.45 at four independent rows
        // and 0.13 at one), so it would keep experts whose room the copies make better use of.
        const auto j = joint_fit_of(*model_, 1, tiers.method, tiers.method_arg, &all,
                                    /*require_same_arithmetic=*/true);
        if (!j) return;  // keep the weight fit when no joint candidate preserves the target's arithmetic
        split = j->first;
      }
      if (resident_experts < 0 || split < resident_experts) {
        flyx_load_estimate whole{};
        const auto oo = make_open_options(*model_);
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
  init_room_cache();
  // cost_switch beside a drafter or prompt lookup: the target alone first, with plain decoding's plans alone (no
  // lookup rounds, whose buffers take room), fitted as plain decoding's own load fits it (its cost fit, the reopen at
  // the split it picks and the check of the plan placed there), whose switch the load then takes, pinned: one switch
  // for plain decoding, prompt lookup and a drafter, so the same tokens (AGENTS.md rule 4).  The load's own split and
  // passes are its own fit's, at that switch.
  bool cost_lookup = false;  // the caller's prompt lookup, off while the target fits alone
  const bool req_lookup = opt_.lookup;
  const int req_lookup_max_width = lookup_max_width_;
  // The record's key: the request prior, target file, device, context asked, K/V and backend options, and the
  // target's own estimate's switch (the free memory the load starts from, as the estimate reads it).
  const bool cost_switch_eligible = cost_fit_on && cost_switch_on && opt_.elastic_load && fit_experts &&
                                    opt_.prefill_chunk <= 0 &&
                                    interfaces::backend_opt_get(clean_backend_opts, "strata_from").empty();
  if (cost_switch_eligible && !room_dir.empty()) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(os::to_path(path), ec);
    const auto time = ec ? 0 : int64_t(std::filesystem::last_write_time(os::to_path(path), ec).time_since_epoch().count());
    std::ostringstream key;
    key << "flyx cost fit 5|cost_fit_long=" << std::hexfloat << cost_long << std::defaultfloat << '|' << path << '|'
        << (ec ? 0 : size) << '|' << time << '|' << device_.name << '|' << device_.mem_total << "|ctx "
        << initial_max_ctx << (opt_.ctx_max ? " max" : "") << "|kv " << tiers.method << '/' << tiers.method_arg
        << " dtype " << opt_.kv << " gpu " << opt_.kv_gpu << " ram " << opt_.kv_ram << " copy " << opt_.kv_copy_gpu
        << "|vram " << opt_.vram_reserve << " ram " << opt_.ram_reserve << "|auto_from " << auto_from << '|'
        << clean_backend_opts;
    cost_key = key.str();
  }
  // A drafter's or prompt lookup's own record's key ("" for plain decoding's load, or where none is kept).
  const auto own_cost_key = [&]() -> std::string {
    const bool plain_now = model_->drafters() == 0 && !(opt_.lookup && opt_.speculative);
    if (cost_key.empty() || plain_now) return {};
    return cost_key + "|drafter " + opt_.drafter + " " + std::to_string(model_->drafters()) + "|lookup " +
           std::to_string(int(opt_.lookup && opt_.speculative)) + "|rows " +
           std::to_string(plan::expected_round_rows(*model_, opt_.speculative, opt_.width, opt_.adaptive)) +
           "|width " + std::to_string(opt_.width) + "|adapt " + std::to_string(int(opt_.adaptive));
  };
  // the cost fit has priced this load once (below), or the record decided it
  bool cost_placed = false;
  std::optional<CostCheck> cost_check;  // what the plan the cost fit's reopen places is priced against
  bool cost_switch_pinned = false;      // the cost fit pinned the switch (strata_from) for its reopen
  auto apply_cost_records = [&]() -> bool {
    const bool plain_now = model_->drafters() == 0 && !(opt_.lookup && opt_.speculative);
    if (CostRecord own; !cost_key_own.empty() && load_cost_record(room_dir, cost_key_own, &own)) {
      // A drafter's or prompt lookup's load as recorded: plain decoding's switch, its own split and passes.
      const auto recorded = std::to_string(own.strata_from);
      clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "strata_from");
      clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + "strata_from=" + recorded;
      target_switch = own.strata_from;
      cost_from_record = true;
      cost_own_hit = true;
      cost_placed = true;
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
      return true;
    }
    if (CostRecord r; !cost_key.empty() && load_cost_record(room_dir, cost_key, &r)) {
      // A drafter's or prompt lookup's load takes plain decoding's switch from it; plain decoding's load its split,
      // passes and switch, without the ladder's attempts or the fit.
      const auto recorded = std::to_string(r.strata_from);
      clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "strata_from");
      clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + "strata_from=" + recorded;
      target_switch = r.strata_from;
      cost_from_record = true;
      cost_placed = plain_now;
      if (plain_now && r.pick) {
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
      } else if (!plain_now) {
        upsert_adj("strata_from", "auto", recorded,
                   "K/V read exactly up to " + recorded + " tokens, plain decoding's switch (the cost fit, as recorded)");
      }
      log::info("flyx: cost fit: plain decoding's decision as recorded for this target, device, options and context: %s",
                r.pick ? ("a split of " + std::to_string(r.experts) + " experts, " + std::to_string(r.rows) +
                          "-row passes, the switch at " + recorded).c_str()
                       : ("its own split, the switch at " + recorded).c_str());
      return true;
    }
    return false;
  };
  cost_key_own = own_cost_key();
  const bool plain_only = model_->drafters() == 0 && !(opt_.lookup && opt_.speculative);
  if (!apply_cost_records() && cost_switch_eligible && !plain_only &&
      auto_from < initial_max_ctx) {  // a switch that matters: a copy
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
  opt_.draft_trees = default_draft_trees(model_.get());
  refresh_cost_for_drafter = [&] {
    const bool had_own_hit = cost_own_hit;
    if (cost_drafted) {
      cost_drafted.reset();
      cost_before.reset();
      opt_.lookup = cost_lookup;
    }
    cost_key_own = own_cost_key();
    cost_from_record = false;
    cost_own_hit = false;
    cost_placed = false;
    cost_check.reset();
    cost_switch_pinned = false;
    cost_rows_ = 0;
    cost_round_ms = 0;
    cost_round_at = 0;
    erase_adj("prefill_chunk");
    if (had_own_hit) {
      resident_experts = caps_experts;
      erase_adj("gpu_experts");
    }
    if (target_switch < 0 && interfaces::backend_opt_get(base_backend_opts, "strata_from").empty()) {
      clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "strata_from");
      erase_adj("strata_from");
    }
    apply_cost_records();
  };
  fit_before_open();
  t[4] = os::now_ms();
  int retry_wide_rows = 0;
  bool joint_placed = false;  // the joint fit has priced this load's real placement once (below)
  // Plain decoding's decision (the probe's included, which loads the target alone without lookup), for the record.
  auto record_cost = [&](const CostRecord& r) {
    const bool plain = model_->drafters() == 0 && !(opt_.lookup && opt_.speculative);
    store_cost_record(room_dir, plain ? cost_key : cost_key_own, r);  // an empty key keeps nothing
  };
  plan::KvTiers loaded_tiers = tiers;  // the attempt that loaded

  // The file's recommended drafters (the caller naming none), the longest context first: past the first, each in turn
  // while memory cut the context the load got short of the one asked (the GPU's; or host memory's, unless --kv-gpu
  // and --kv-ram fixed both parts of the K/V, which cut any drafter's alike), or while the fit streamed some of the
  // target's layers from RAM to reach it; the load keeps the drafter of the longest, of equal ones the one with the
  // most target layers on the GPU (every layer a token streams over the bus costs it more than the drafters' speeds
  // differ: Qwen3.8-27B UD-IQ4_XS on a headless 16 GB card, DSpine at 115 tok/s with 57 of 64 layers on the GPU, MTP
  // at 164 with all of them), then the earlier (the faster: the list's order).  A drafter that does not open or load at
  // all is passed over, as is one the backend refuses once another loaded; when none loads, none drafts (prompt
  // lookup), as for a file recommending none.  A load without the elastic fit takes the first as named.
  struct Drafted {
    std::string drafter;
    int ctx = 0;
    int layers = INT_MAX;  // the target layers on the GPU where the fit streamed the rest (INT_MAX: all of them)
    interfaces::DraftWeightsMode dw = interfaces::DraftWeightsMode::kAuto;
    std::vector<LoadAdjustment> adjustments;
    interfaces::VisionDeviceMode vdev = interfaces::VisionDeviceMode::kDisk;
    std::string vision_device;
    int ple_placement = 0;
    bool lookup = true;
    int lookup_max_width = -1;
    bool restored = false;  // loaded again as the best: at most once
  };
  std::vector<Drafted> drafted;  // the loads made so far, one per drafter of the list
  size_t next_drafter = 0;
  std::unique_ptr<interfaces::Model> next_model;  // later_drafters[next_drafter]'s, opened ahead (next_opens)
  // settled (above): the drafter is the load's, no other tried.
  bool restoring = false;  // the list tried: the best loaded is loading again
  std::vector<std::string> offload_drafter_checked;
  std::vector<std::string> offload_lookup_checked;
  std::vector<std::string> offload_slow_drafters;
  auto tear_down = [&] {
    plans_.free(api_);
    if (bm_) {
      api_->close(bm_);
      bm_ = nullptr;
    }
    budget_ = plan::Budget{};
    ledger_.set_budget(0);
  };
  auto open_drafter = [&](const std::string& drafter, std::string* why_out = nullptr) {
    interfaces::ModelOptions with = mo;
    with.drafter = drafter;
    std::string why;
    auto next = open_model_desc(file_, with, &why);
    if (!next && why_out) *why_out = std::move(why);
    return next;
  };
  auto take_drafter = [&](std::unique_ptr<interfaces::Model> next, const std::string& drafter,
                          interfaces::DraftWeightsMode dw, const std::vector<LoadAdjustment>& adjustments) {
    model_ = std::move(next);
    opt_.drafter = drafter;
    cur_dw = dw;
    load_adjustments_ = adjustments;
  };
  auto draft_with = [&](const std::string& drafter, interfaces::DraftWeightsMode dw,
                        const std::vector<LoadAdjustment>& adjustments, std::string* why_out = nullptr) {
    auto next = open_drafter(drafter, why_out);
    if (!next) return false;
    take_drafter(std::move(next), drafter, dw, adjustments);
    return true;
  };
  // Whether a drafter of the list not yet tried opens: the next that does, opened, the ones before it passed over.
  auto next_opens = [&] {
    while (!next_model && next_drafter < later_drafters.size())
      if (!(next_model = open_drafter(later_drafters[next_drafter]))) ++next_drafter;
    return next_model != nullptr;
  };
  // What a drafter's own cost fit decided beside it (its passes, its switch where it pinned one): not another's.
  auto cost_fit_own = [&](const LoadAdjustment& a) {
    return (cost_rows_ > 0 && a.kind == "prefill_chunk") || (cost_switch_pinned && a.kind == "strata_from");
  };
  // The next drafter of the list that opens, else back to the best loaded (each once), else none (true: a load to
  // make).  Each drafter's load has the AUTO probe's whole budget: a load set aside spends none of the one kept.
  auto next_or_longest = [&](std::string* why_out = nullptr) -> bool {
    strata_spent_ms_ = 0;
    std::vector<LoadAdjustment> kept = load_adjustments_;
    std::erase_if(kept, [&](const LoadAdjustment& a) {
      return a.kind == "draft_weights" || a.kind == "lookup" || cost_fit_own(a);
    });
    if (next_opens()) {
      take_drafter(std::move(next_model), later_drafters[next_drafter++], req_dw, kept);
      opt_.lookup = req_lookup;
      lookup_max_width_ = req_lookup_max_width;
      return true;
    }
    std::string restore_why;
    for (;;) {
      Drafted* longest = nullptr;
      for (Drafted& d : drafted)
        if (!d.restored && (!longest || d.ctx > longest->ctx || (d.ctx == longest->ctx && d.layers > longest->layers)))
          longest = &d;
      if (!longest) break;
      longest->restored = true;
      const Drafted back = *longest;
      std::string why;
      if (!draft_with(back.drafter, back.dw, back.adjustments, &why)) {
        if (restore_why.empty() && !why.empty()) restore_why = std::move(why);
        continue;
      }
      restoring = true;  // its load can fail where it loaded before (free memory moved): the next best then
      vdev = back.vdev;
      opt_.vision_device = back.vision_device;
      ple_placement = back.ple_placement;
      opt_.lookup = back.lookup;
      lookup_max_width_ = back.lookup_max_width;
      // Re-evaluate offload pruning on the final settled reload so in-place pruned drafter/lookup widths are not
      // restored.
      offload_drafter_checked.clear();
      offload_lookup_checked.clear();
      return true;
    }
    std::string why;
    if (!draft_with("none", req_dw, kept, &why)) {
      if (why_out) *why_out = !why.empty() ? std::move(why) : std::move(restore_why);
      return false;
    }
    settled = true;  // the load to make is the last
    opt_.lookup = req_lookup;
    lookup_max_width_ = req_lookup_max_width;
    drafter_named = false;  // none, chosen by the load: it may shorten prefill passes as for any file
    upsert_adj("drafter", listed, "none",
               "Speculative drafter (" + listed + ") skipped due to tight VRAM; " +
                   (opt_.lookup && opt_.speculative ? "running with prompt lookup" : "running plain decoding"));
    return true;
  };
  // The options every attempt opens with: the caller's, the switch pinned for the load (plain decoding's, whatever
  // the drafter), and the mapped path where this drafter's load took it (take_mapped_path).
  auto fit_options = [&] {
    std::string o = base_backend_opts;
    if (target_switch >= 0 && interfaces::backend_opt_get(o, "strata_from").empty())
      o += std::string(o.empty() ? "" : ",") + "strata_from=" + std::to_string(target_switch);
    if (cold_path_mapped) {
      o = interfaces::backend_opt_strip(o, "expert_path");
      o += std::string(o.empty() ? "" : ",") + "expert_path=exact";
    }
    return o;
  };
  // Another drafter of the file's list: the fit's state back at its start (the caller's caps, no probe, no retry, the
  // placed joint step not taken), the drafter's own fit before its open.  The splits, cold-expert path and cost fit the
  // drafter before found are its own: the next drafter's weights fit apart.
  auto restart_fit = [&](bool drafter_changed = false) {
    resident_experts = caps_experts;
    resident_layers = caps_layers;
    fitter = plan::ResidencyFitter{};
    probe = Probe::none;
    probe_split = false;
    plain_loaded = -1;
    plain_loaded_cpu = false;
    drafter_model.reset();
    before_probe.reset();
    kept_for_drafter = false;
    kept_split_for_drafter = false;
    plain_experts = plain_probe_experts;
    session_host_least = 0;
    retry_wide_rows = 0;
    prefill_cap_ = 0;
    passes_before_cut = 0;
    joint_placed = false;
    joint_lowered_ = false;
    context_trades = 0;
    const std::string frozen_strata = interfaces::backend_opt_get(clean_backend_opts, "strata_from");
    if (drafter_changed) {
      cold_path_mapped = mapped_by_estimate = false;
      cost_key_own = own_cost_key();
      cost_placed = false;
      cost_check.reset();
      cost_switch_pinned = false;
      cost_rows_ = 0;
      cost_round_ms = 0;
      cost_round_at = 0;
    }
    clean_backend_opts = fit_options();
    if (!frozen_strata.empty() && interfaces::backend_opt_get(clean_backend_opts, "strata_from").empty())
      clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + "strata_from=" + frozen_strata;
    std::erase_if(load_adjustments_, [&](const LoadAdjustment& x) {
      return x.kind == "gpu_experts" || x.kind == "gpu_layers" || x.kind == "prefill_chunk" ||
             x.kind == "qsa_stage" || (drafter_changed && x.kind == "expert_path");
    });
    if (drafter_changed) {
      start = StartState{resident_experts, resident_layers, prefill_cap_, ple_placement, vdev, opt_.vision_device,
                         load_adjustments_, cur_dw};
      on_drafter_changed();
    }
    opt_.draft_trees = default_draft_trees(model_.get());
    fit_before_open();
  };
  auto advance = [&](std::string* why_out = nullptr) -> bool {
    if (!next_or_longest(why_out)) return false;
    restart_fit(/*drafter_changed=*/true);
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
  flyx_open_options opened_options{};
  std::string opened_backend_opts;
  std::optional<ExpertArithmetic> opened_expert_fit;
  for (;;) {
    if (!fast_fail_err.empty()) {
      const std::string why = fast_fail_err;  // advance fits the next drafter anew, which clears it
      if (!settled && advance()) {
        log::warn("flyx: tight VRAM during load (%s); retrying with the model file's drafter %s", why.c_str(),
                  opt_.drafter.c_str());
        continue;
      }
      *err = why;
      return false;
    }
    opt_.draft_trees = default_draft_trees(model_.get());
    const bool trees_by_switch = opt_.draft_trees && !opt_.draft_trees_given && tiers.method == FLYX_KV_AUTO;
    opt_.max_ctx = initial_max_ctx;
    plan::KvTiers attempt_tiers = tiers;
    auto oo = make_open_options(*model_);
    bool ple_host_by_auto = false;  // AUTO's estimate put the table in host memory
    if (ple) {
      if (oo.ple_placement == FLYX_PLE_AUTO) {
        flyx_load_estimate est{};
        uint64_t free = 0, total = 0;
        query_vram(&free, &total);
        if (api_->estimate_load && api_->estimate_load(&model_->desc(), &oo, free, total, &est) != 0)
          return *err = std::string("PLE placement: ") + api_->last_error(), false;
        oo.ple_placement = est.ple_placement ? est.ple_placement :
            interfaces::host_ple_placement(ple->nbytes, ple->read_at != nullptr, oo.ple_host_room, oo.ple_hot_bytes);
        ple_host_by_auto = oo.ple_placement == FLYX_PLE_HOST;
      }
      if (oo.ple_placement == FLYX_PLE_GPU || oo.ple_placement == FLYX_PLE_HOST) ahead.start(file_);
    }

    std::string attempt_err;
    bool ok = true;
    bool oom = false;
    // Passes widen into the room the load leaves (widen_prefill, below) where the split leaves mapped experts on the
    // host (a pass reads the cold ones over the link once) and where every weight is on the device (so a split of all
    // experts does not prefill narrower than one expert fewer).  A fully resident model with --sessions unset keeps
    // room for the default session cap (kDefaultSessions) first and widens only into what remains beyond it, so
    // non-offloading servers keep their original default full_context_sessions.
    bool wide_prefill = false;
    bool fully_resident = false;
    offloading_weights_ = false;
    uint64_t open_pinned = 0, open_pageable = 0, open_est_weights = 0;
    bool open_cpu_experts = false;  // the estimate leaves cold experts to the CPU path
    opened_expert_fit.reset();
    {
      // Probe before open: the load estimate tests its host backing against available pinned RAM.
      flyx_load_estimate est{};
      uint64_t free = 0, total = 0;
      query_vram(&free, &total);
      if (query_estimate(free, total, &est)) {
        // Check the final options after width pricing, joint fitting and any cached cost-fit decision.
        const int experts = resident_experts < 0 ? est.experts_per_layer : resident_experts;
        if (est.experts_per_layer > 0) opened_expert_fit = ExpertArithmetic{experts, est.cpu_experts != 0};
        if (fit_experts && !plain_probe_experts && probe == Probe::none && guards_spec_experts() && plain_experts &&
            !matches_plain_experts(est, experts)) {
          // An estimated split can disagree with the allocator. Keep the diagnostic probe that finds a split
          // the caller can explicitly give both loads, without accepting an automatic mismatch, except where plain
          // decoding's split is the CPU's by the estimate, the mapped path is refused and the drafter is the load's
          // choice: it goes at once (drop_by_estimate).
          if (experts != plain_experts->experts) {
            kept_split_for_drafter = true;
            if (drop_by_estimate() || begin_plain_probe()) continue;
          }
          if (restart_mapped(split_name(plain_experts->experts) + ", whose arithmetic the retained placement changes"))
            continue;
          fast_fail_err =
              "The placement beside the drafter changes the cold experts' CPU arithmetic." + split_for_drafter(-1);
          continue;
        }
        open_pinned = est.offload_pinned_bytes;
        open_pageable = est.offload_pageable_bytes;
        open_est_weights = est.weights_bytes;
        offloading_weights_ =
            (resident_experts >= 0 && est.experts_per_layer > 0 && resident_experts < est.experts_per_layer) ||
            (resident_layers >= 0 && est.dense_layers > 0 && resident_layers < est.dense_layers);
        open_cpu_experts = est.cpu_experts != 0;
        if (!opt_.prefill_chunk && (!prefill_cap_ || priced_cut || retry_wide_rows > prefill_cap_) &&
            probe != Probe::plain) {
          // Mapped experts read a pass's cold banks over the link once a pass; the CPU path stages every cold bank for
          // every pass (hybrid_moe.cpp: streamed_prefill). Widen the CPU path only with FLYX_WIDE_PREFILL=all.
          const bool widen_offload = Fitter::maps_experts(est) || (est.cold_path == plan::kCpuPath && opt_.wide_prefill_cpu);
          fully_resident = !est.offload_pinned_bytes && !est.offload_pageable_bytes;
          wide_prefill = widen_offload || fully_resident;
        }
      }
    }
    if (!link_rate_probed_ && api_->link_rate) {
      bool uses_link = opt_.kv_gpu >= 0 && opt_.kv_gpu < fit_ctx && opt_.kv_ram != 0;
      if (!uses_link && api_->estimate_load) {
        uint64_t free = 0, total = 0;
        query_vram(&free, &total);
        flyx_load_estimate est{};
        if (query_estimate(free, total, &est)) {
          uses_link = est.offload_pinned_bytes > 0 ||
                      (resident_experts >= 0 && est.experts_per_layer > 0 && resident_experts < est.experts_per_layer) ||
                      (resident_layers >= 0 && est.dense_layers > 0 && resident_layers < est.dense_layers);
        }
      }
      if (uses_link) measure_link_rate();
    }
    uint64_t attempt_free = 0, attempt_total = 0;  // the device before this attempt's open (a fit after it opened)
    query_vram(&attempt_free, &attempt_total);
    oo.device_reserve = device_reserve(attempt_total);
    int open_rows = opt_.prefill_chunk > 0
                        ? opt_.prefill_chunk
                        : auto_prefill_rows(attempt_free - std::min(attempt_free, open_est_weights),
                                            max_auto_prefill_rows());
    if (prefill_cap_ > 0) open_rows = std::min(open_rows, prefill_cap_);
    oo.prefill_rows = open_rows;
    const os::HostMemory before_open = os::host_memory();
    opened_backend_opts = clean_backend_opts;
    bool opened = false;  // the weights fit: what ran short came after them
    // A table AUTO places in host memory is pinned where page-locked memory has room for it at bind and otherwise read
    // from its file; one the options keep in host memory is copied whole into pageable memory (CUDA's bind.cpp).  So
    // the open gets AUTO back, the same estimate's choice with that fallback; the engine counts the table as HOST.
    flyx_open_options open_oo = oo;
    if (ple_host_by_auto) open_oo.ple_placement = FLYX_PLE_AUTO;
    // A model file core does not read ahead, whose bytes the open copies do not fit beside what the load keeps in host
    // memory either, is read from the disk past the file cache where the system says that pays
    // (os::load_reads_unbuffered): the file cache would not keep it for the next load, and a range it does hold is
    // declined (LoadReads' probe).  The bytes counted are the views the open binds, not a table it reads rows of on
    // demand later or a companion this load does not bind.  Not where cold experts take the CPU path: CUDA packs their
    // archive from the mapping, whose page reads wait behind unbuffered reads of the same file in flight
    // (load_reads.h), a load these reads were not measured on.  FLYX_LOAD_READS=off never, =on on every load with
    // every range from the disk (a file just written is in the file cache, so the probe would decline all of a test
    // model's ranges).
    std::unique_ptr<LoadReads> file_reads;
    if (opt_.load_reads > 0) {
      file_reads = std::make_unique<LoadReads>(file_.mapped_files(), LoadReads::Probe::none);
    } else if (opt_.load_reads == 0 && os::load_reads_unbuffered() && !ahead.started() && !open_cpu_experts) {
      const bool table_on_demand = ple && (open_oo.ple_placement == FLYX_PLE_DISK ||
                                           open_oo.ple_placement == FLYX_PLE_HYBRID);
      const uint64_t copied = open_file_bytes(model_->desc(), file_.mapped_files(), table_on_demand ? ple : nullptr);
      if (copied + open_pinned + open_pageable > before_open.available)
        file_reads = std::make_unique<LoadReads>(file_.mapped_files());
    }
    open_oo.file_reads = file_reads ? file_reads->abi() : nullptr;
    if (const int rc = api_->open(&model_->desc(), &open_oo, &bm_); rc != 0) {
      attempt_err = std::string("backend open: ") + api_->last_error();
      ok = false;
      oom = rc == FLYX_ERR_OOM;
    }
    load_reads_ = LoadReads::Record{};
    if (file_reads) {
      load_reads_ = file_reads->record();
      const LoadReads::Report& r = load_reads_.report;
      if (opt_.verbose && (r.reads || r.resident || r.failed)) log::info("flyx: load reads: %s", file_reads->what().c_str());
      file_reads.reset();
    }
    t[5] = os::now_ms();
    opened = ok;
    // The arithmetic bind applied, where it can differ from the estimate's: plain decoding's own load's (Probe::plain)
    // is the one the drafter's tokens must keep.
    if (ok && (expert_fit || plain_probe_experts || probe == Probe::plain) && api_->plan_apply) {
      flyx_cold_state actual{};
      if (api_->plan_apply(bm_, nullptr, &actual) == 0 && actual.expert_arithmetic != FLYX_EXPERT_ARITHMETIC_UNKNOWN) {
        const bool cpu = actual.expert_arithmetic == FLYX_EXPERT_ARITHMETIC_SPLIT_DEPENDENT;
        if (opened_expert_fit) opened_expert_fit->cpu_arithmetic = cpu;
        else if (resident_experts >= 0) opened_expert_fit = ExpertArithmetic{resident_experts, cpu};
      }
    }
    if (ok && plain_probe_experts && probe == Probe::none && guards_spec_experts() &&
        (!opened_expert_fit || !plain_probe_experts->matches(*opened_expert_fit))) {
      api_->close(bm_);
      bm_ = nullptr;
      if (restart_mapped(split_name(plain_probe_experts->experts) + ", whose arithmetic the retained placement changes"))
        continue;
      fast_fail_err =
          "The placement beside speculation could not preserve the cold experts' CPU arithmetic." + split_for_drafter(-1);
      continue;
    }
    if (ok) host_weight_bytes_ = open_pinned + open_pageable;
    if (ok && plan::observe_open(&host_keep_profile_, before_open, os::host_memory(), open_pinned, open_pageable) &&
        host_keep_cache_on_ && host_keep_profile_.has_measurement)
      plan::write_host_keep(host_keep_dir_, host_keep_key_, host_keep_profile_, host_keep_max_extra_);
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
      const os::HostMemory before_lower = os::host_memory();
      ok = lower_and_time(&attempt_err);
      if (ok) plan::observe_lower(&host_keep_profile_, before_lower, os::host_memory());
      oom = !ok && plans_.oom;
    }
    bool lowered = ok;
    bool host_ctx_oom = false;
    bool refit = false;
    bool compute_refit = false;
    uint64_t probe_prefill_delta = 0;
    // Measure each candidate pass width's compute time C(rows) once per model/device/options when not yet cached,
    // subtracting the link model's transfer time at the measured pinned rate. A partial expert split must be able to
    // lend residency on the actual open: a placement-invariant CPU path can still refuse to move any expert.
    if (ok && api_->link_rate && !pass_compute_measured && probe == Probe::none && opt_.elastic_load &&
        compute_least > 0 && compute_wide > compute_least && !has_all_widths(pass_compute, compute_least, compute_wide)) {
      pass_compute_measured = true;
      flyx_load_estimate now{};
      flyx_residency_cost capability{};
      if (api_->estimate_load && query_estimate(attempt_free, attempt_total, &now) &&
          now.cold_path != plan::kCpuPath && !now.cpu_experts &&
          (!api_->set_expert_residency || resident_experts < 0 || resident_experts >= now.experts_per_layer ||
           api_->set_expert_residency(bm_, -1, &capability) == 0)) {
        const plan::JointShape shape =
            joint_shape(*model_, now, attempt_tiers.method, attempt_tiers.method_arg, opt_.kv == FLYX_KV_FP8,
                        clean_backend_opts);
        double streamed_bytes = 0;
        if (resident_layers >= 0 && now.dense_layers > resident_layers) {
          if (now.offload_stream_bytes > 0) {
            streamed_bytes = double(now.offload_stream_bytes);
          } else {
            auto every = make_open_options(*model_);
            every.gpu_layers_plus_one = flyx_encode_cap(now.dense_layers);
            flyx_load_estimate all{};
            if (api_->estimate_load(&model_->desc(), &every, attempt_free, attempt_total, &all) == 0) {
              const uint64_t off = now.offload_pinned_bytes + now.offload_pageable_bytes;
              streamed_bytes = double(off - std::min(off, all.offload_pinned_bytes + all.offload_pageable_bytes));
            }
          }
        }
        const int active_experts = resident_experts >= 0 ? resident_experts : now.experts_per_layer;
        int temp_experts = active_experts;
        bool moved_experts = false;
        bool residency_failed = false;
        auto lend_expert = [&] {
          if (!fit_experts || temp_experts <= 0 || !api_->set_expert_residency) return false;
          flyx_residency_cost cost{};
          const int rc = api_->set_expert_residency(bm_, temp_experts - 1, &cost);
          // An error other than a room refusal can leave the address space unusable before publishing any pages.
          residency_failed = rc < 0 && rc != FLYX_ERR_OOM;
          moved_experts |= rc == 0 || cost.pages > 0;
          if (rc != 0) return false;
          --temp_experts;
          return true;
        };
        flyx_memory_info before_compute{};
        const bool have_probe_memory = api_->memory && api_->memory(bm_, &before_compute) == 0;
        const std::vector<int32_t> tok_buf = probe_pass_tokens(compute_wide);
        plan::PassCompute probed;
        bool grew_workspace = false;
        bool probe_failed = false;
        bool probe_noisy = false;
        const double t_comp = os::now_ms();
        for (int r = compute_least; r <= compute_wide; r *= 2) {
          if (r > compute_least && (os::now_ms() - t_comp) >= kPassComputeBudgetMs) {
            probe_failed = true;
            break;
          }
          flyx_plan* temp_plan = nullptr;
          flyx_plan* use_plan = nullptr;
          if (r <= prefill_chunk_) {
            use_plan = plans_.prefill;
          } else {
            grew_workspace = true;
            int rc = plan::lower_prefill(api_, bm_, *model_, r, &temp_plan);
            while (rc != 0 && lend_expert())
              rc = plan::lower_prefill(api_, bm_, *model_, r, &temp_plan);
            if (rc != 0 || !temp_plan) {
              probe_failed = true;
              break;
            }
            use_plan = temp_plan;
          }
          flyx_seq* seq = nullptr;
          flyx_memory_info mi_before_seq{};
          bool have_before_seq = false;
          for (;;) {
            have_before_seq = api_->memory && api_->memory(bm_, &mi_before_seq) == 0 && mi_before_seq.total;
            const int rc = api_->seq_new(bm_, r + FLYX_MAX_ROWS, &seq);
            bool tight = false;
            if (rc == 0 && seq && scratch_keep_ && api_->memory) {
              flyx_memory_info mi{};
              if (api_->memory(bm_, &mi) == 0 && mi.total && mi.free < scratch_keep_) tight = true;
            }
            if (rc == 0 && seq && !tight) break;
            if (seq) {
              api_->seq_free(seq);
              seq = nullptr;
            }
            if (!lend_expert()) break;
          }
          if (!seq) {
            if (temp_plan) api_->plan_free(temp_plan);
            probe_failed = true;
            break;
          }
          flyx_gen_params g{};
          flyx_round_result rr{};
          bool pass_ok = (api_->rewind(seq, 0, 0) >= 0 && api_->prefill(use_plan, seq, tok_buf.data(), r, &g) == 0 &&
                          api_->read(seq, &rr) == 0);
          double samples[kPassComputeSamples + 1];
          int n_samples = 0;
          auto time_one = [&](double* out_ms) -> bool {
            if (api_->rewind(seq, 0, 0) < 0) return false;
            const double t0 = os::now_ms();
            if (api_->prefill(use_plan, seq, tok_buf.data(), r, &g) != 0 || api_->read(seq, &rr) != 0) return false;
            *out_ms = os::now_ms() - t0;
            return true;
          };
          for (int rep = 0; pass_ok && rep < kPassComputeSamples; ++rep) {
            double dt = 0.0;
            if (!time_one(&dt)) {
              pass_ok = false;
              break;
            }
            samples[n_samples++] = dt;
          }
          auto spread_ok = [](double a, double b) {
            const double lo = std::min(a, b), hi = std::max(a, b);
            return (hi - lo) <= 1.0 || hi <= lo * (1.0 + kPassComputeMaxSpread);
          };
          // If the two timed samples disagree beyond kPassComputeMaxSpread (e.g., a single OS scheduling hiccup),
          // take one tie-breaker sample and check whether the two fastest samples agree.
          if (pass_ok && n_samples >= 2 && !spread_ok(samples[0], samples[1])) {
            double dt = 0.0;
            if (!time_one(&dt)) {
              pass_ok = false;
            } else {
              samples[n_samples++] = dt;
            }
          }
          api_->seq_free(seq);
          // Measure persistent prefill-module VRAM delta only after seq_free() and minus tracked weights/workspace
          // growth so non-persistent sequence buffers cannot inflate measure_vram_paid_.
          flyx_memory_info mi_after_seq{};
          if (have_before_seq && api_->memory && api_->memory(bm_, &mi_after_seq) == 0 && mi_after_seq.total &&
              mi_before_seq.free > mi_after_seq.free) {
            const uint64_t w_grow =
                mi_after_seq.weights > mi_before_seq.weights ? mi_after_seq.weights - mi_before_seq.weights : 0;
            const uint64_t ws_grow =
                mi_after_seq.workspace > mi_before_seq.workspace ? mi_after_seq.workspace - mi_before_seq.workspace : 0;
            const uint64_t tracked = w_grow + ws_grow;
            const uint64_t drop = mi_before_seq.free - mi_after_seq.free;
            if (drop > tracked) probe_prefill_delta += drop - tracked;
          }
          if (temp_plan) api_->plan_free(temp_plan);
          if (!pass_ok || n_samples < 2) {
            probe_failed = true;
            break;
          }
          std::sort(samples, samples + n_samples);
          const double best_ms = samples[0];
          if (!std::isfinite(best_ms) || best_ms < 0) {
            probe_failed = true;
            break;
          }
          if (!spread_ok(samples[0], samples[1])) probe_noisy = true;
          const double link_bytes = plan::round_cold_bytes(shape, r, temp_experts) + streamed_bytes;
          if (link_bytes > 0) measure_link_rate();
          const double rate = link_bytes_per_ms_ > 0 ? link_bytes_per_ms_ : plan::kDefaultLinkBytesPerMs;
          const double link_ms = link_bytes / rate;
          probed.set(r, std::max(0.0, best_ms - link_ms));
        }
        const bool complete = !probe_failed && has_all_widths(probed, compute_least, compute_wide);
        if (complete) {
          pass_compute = std::move(probed);
          pass_compute_loaded_from_disk = false;
          if (!probe_noisy) write_pass_compute(room_dir, pass_compute_key, pass_compute);
          if (opt_.verbose) {
            std::string pts;
            for (const auto& pt : pass_compute.points)
              pts += (pts.empty() ? "" : ", ") + std::to_string(pt.rows) + "r=" +
                     std::to_string(int(std::lround(pt.ms))) + "ms";
            log::info("flyx: prefill pass compute (%s) measured in %.0f ms%s", pts.c_str(), os::now_ms() - t_comp,
                      probe_noisy       ? " (noisy; not cached)"
                      : room_dir.empty() ? ""
                                         : (", cached to " + room_dir).c_str());
          }
        }
        bool changed = false;
        if (complete && price_widths_ran && width_pricing_input) {
          // Reprice the original candidates against the original VRAM, before the probe took any of it.
          const auto& input = *width_pricing_input;
          const int had_experts = resident_experts, had_cap = prefill_cap_, had_cut = passes_before_cut;
          std::string had_options = std::exchange(clean_backend_opts, input.options);
          const auto had_adjustments = load_adjustments_;
          resident_experts = input.experts;
          prefill_cap_ = compute_least;
          passes_before_cut = input.cut_from;
          price_widths(input.estimate, input.free, input.total, compute_least, compute_wide, /*vary_rows=*/true);
          if (joint_lowered_ && (resident_experts < 0 || resident_experts > had_experts))
            resident_experts = had_experts;
          changed = resident_experts != had_experts || prefill_cap_ != had_cap ||
                    interfaces::backend_opt_get(clean_backend_opts, "qsa_stage") !=
                        interfaces::backend_opt_get(had_options, "qsa_stage");
          resident_experts = had_experts;
          prefill_cap_ = had_cap;
          passes_before_cut = had_cut;
          clean_backend_opts = std::move(had_options);
          load_adjustments_ = had_adjustments;
        }
        bool restored = !residency_failed;
        if (!changed && restored && grew_workspace) {
          // All wider plans and scratch sequences are gone. Lower the open's own width again so its workspace
          // follows it down before reclaiming the expert pages.
          flyx_plan* base = nullptr;
          restored = plan::lower_prefill(api_, bm_, *model_, prefill_chunk_, &base) == 0 && base;
          if (base) api_->plan_free(base);
        }
        if (!changed && restored && moved_experts) {
          flyx_residency_cost cost{};
          restored = api_->set_expert_residency(bm_, active_experts, &cost) == 0;
        }
        if (!changed && restored && have_probe_memory && (grew_workspace || moved_experts)) {
          flyx_memory_info after{};
          restored = api_->memory(bm_, &after) == 0 && after.workspace == before_compute.workspace &&
                     after.weights == before_compute.weights;
        }
        if (changed || !restored) {
          workspace_at_.clear();
          whole_session_at_.clear();
          refit = true;
          compute_refit = true;
          ok = false;
          attempt_err = changed ? "repricing pass widths with measured compute"
                                : "restoring clean backend state after pass-compute probe";
        } else if (probe_prefill_delta && !measure_vram_paid_ && attempt_total) {
          const uint64_t base = plan::effective_device_reserve(attempt_total, gpu_paged, opt_.vram_reserve, vram_floor);
          measure_vram_paid_ = std::min({probe_prefill_delta, base / 2, kRefitVramCreditCapBytes});
        }
      }
    }
    if (ok) {
      attempt_tiers.host_keep_profile = host_keep_profile_;
      ok = plan_memory(&attempt_tiers, session_limit, &asked_ctx, &attempt_err);
      if (opt_.kv_ram < 0 && budget_.ctx_limit == plan::CtxLimit::kHost) {
        const uint64_t before_host = budget_.host_budget;
        const uint64_t before_pg = budget_.host_pageable_budget;
        ahead.stop();
        file_.release_pages();
        os::release_working_set();
        plan::KvTiers probe_tiers = attempt_tiers;
        probe_tiers.ram = opt_.kv_ram;
        probe_tiers.reserved = opt_.host_reserved;
        probe_tiers.ram_reserve = opt_.ram_reserve;
        const auto after_rel = os::host_memory();
        if (plan::host_budget(probe_tiers, after_rel) > before_host ||
            plan::host_pageable_budget(probe_tiers, after_rel) > before_pg) {
          opt_.max_ctx = initial_max_ctx;
          attempt_err.clear();
          ok = plan_memory(&attempt_tiers, session_limit, &asked_ctx, &attempt_err);
        }
      }
      oom = !ok && budget_.oom;
      host_ctx_oom = !ok && budget_.oom && budget_.ctx_limit == plan::CtxLimit::kHost;
      if (budget_.whole_bytes) {
        auto [at, fresh] = whole_session_at_.emplace(prefill_chunk_, budget_.whole_bytes);
        if (!fresh) at->second = std::min(at->second, budget_.whole_bytes);
      }
    }
    // What this attempt lacks where its weights opened but its plans (a prefill pass's buffers, a round's graphs) or
    // its session did not fit beside them, the session's shortfall is not known, and the ladder's next step is the
    // split (the passes at their least, their size the caller's, or kept for a named drafter): measured on the open
    // model (measure_shortfall), so the split goes down once by it instead of a reload for one expert, then two, four.
    // A fit the estimate's session priced (ABI 63) whose plans lowered but whose session found no room: the session at
    // this open's passes against the estimate's (it lacks the round graphs' room, which only the plans lowered size),
    // and where the open's is larger, the fit and the passes' pricing again from the caller's caps with the
    // difference counted, once, in the same load: the width priced kept for an expert fewer, where the ladder halved
    // the passes (Inkling-2-Mini NVFP4 at --ctx 32768 on an RTX 5070 Ti: 105 experts at 512 rows 20 MB short, then 105
    // at 256 rows, its prompt 5.2 s instead of 2.9).
    bool timings_stale = false;
    const flyx_seq_layout least{fit_ctx, 0, attempt_tiers.method, attempt_tiers.method_arg, INT32_MAX,
                                FLYX_STRATA_INHERIT};
    // The session's bytes on this open past the estimate's (the least session at the load's context beside these
    // passes), plus any fixed model/workspace bytes the open actually holds past what estimate_load predicted.
    // Using backend-reported mi.weights - trimmable + mi.workspace (rather than attempt_free - mi.free) makes the
    // measurement immune to external processes allocating or freeing VRAM during open() and excludes all optional
    // trimmable copies (mi.trimmable: target head copies in mi.speed plus draft-head copies h.draft/h.coarse/markov).
    // nullopt: not measured.
    auto measure_extra = [&](flyx_load_estimate* now, flyx_seq_size* open) -> std::optional<int64_t> {
      if (!query_estimate(attempt_free, attempt_total, now) || !now->session_bytes || !budget_.sessions_room ||
          api_->seq_size(bm_, &least, open) != 0)
        return std::nullopt;
      flyx_memory_info mi{};
      if (!api_->memory || api_->memory(bm_, &mi) != 0) return std::nullopt;
      const uint64_t trimmable = std::min(mi.weights, std::max(mi.speed, mi.trimmable));
      const int64_t estimated = session_at(*now, prefill_chunk_);
      const int64_t est_fixed = int64_t(now->weights_bytes) + int64_t(now->prefill_fixed_bytes) +
                                int64_t(prefill_chunk_) * int64_t(now->prefill_row_bytes);
      const int64_t actual_fixed = int64_t(mi.weights - trimmable) + int64_t(mi.workspace);
      return int64_t(open->device) - estimated + std::max<int64_t>(0, actual_fixed - est_fixed);
    };
    // The host bytes the open model's split of `experts` resident experts a layer keeps there (nullopt: no estimate).
    auto offload_at = [&](int experts) -> std::optional<plan::ResidencyFitter::OffloadHostBytes> {
      auto oo_at = estimate_options(*model_);
      oo_at.gpu_experts_plus_one = flyx_encode_cap(experts);
      flyx_load_estimate e{};
      if (api_->estimate_load(&model_->desc(), &oo_at, attempt_free, attempt_total, &e) != 0) return std::nullopt;
      return offload_host(*model_, e, oo_at, attempt_free, attempt_total, true);
    };
    // Whether host memory takes a residency step of the open model from `from` to `next` resident experts a layer,
    // beside the session's host bytes: the step's own bytes in the room now (the open model's host pages already out
    // of it), and every step since `start` in the room measured there (`start_room`; a room that does not follow the
    // pages).  Bytes no estimate gives refuse nothing.
    auto host_takes_step = [&](const plan::ResidencyFitter::HostRoom& start_room, int start, int from, int next) {
      const auto off_start = offload_at(start), off_from = offload_at(from), off_next = offload_at(next);
      if (!off_start || !off_from || !off_next) return true;
      const uint64_t sess_host = std::max(session_host_least, budget_.session_host_bytes);
      const uint64_t budget_unmapped =
          budget_.session_host_bytes - std::min(budget_.session_host_bytes, budget_.session_host_mapped);
      const uint64_t sess_pg = std::max(session_host_least, budget_unmapped);
      auto fits = [&](const plan::ResidencyFitter::HostRoom& r, const plan::ResidencyFitter::OffloadHostBytes& was,
                      const plan::ResidencyFitter::OffloadHostBytes& now) {
        if ((r.pinned != UINT64_MAX && sess_host > r.pinned) || (r.pageable != UINT64_MAX && sess_pg > r.pageable))
          return false;
        const plan::ResidencyFitter::HostRoom left{
            r.pinned == UINT64_MAX ? UINT64_MAX : r.pinned - sess_host,
            r.pageable == UINT64_MAX ? UINT64_MAX : r.pageable - sess_pg,
        };
        auto more = [](uint64_t a, uint64_t b) { return b > a ? b - a : 0; };
        return left.fits(more(was.pool_pinned, now.pool_pinned), more(was.non_pool, now.non_pool));
      };
      return fits(start_room, *off_start, *off_next) && fits(physical_host_rooms(), *off_from, *off_next);
    };
    if (!ok && oom && !host_ctx_oom && opened && lowered && !extra_measured && opt_.elastic_load &&
        (fit_experts || fit_layers) && probe == Probe::none) {
      flyx_load_estimate now{};
      flyx_seq_size open{};
      if (const auto measured = measure_extra(&now, &open)) {
        const int64_t extra = *measured;
        const uint64_t counted_extra = std::max(session_extra, now.graph_room_bytes);
        extra_measured = true;
        if (extra > int64_t(session_extra)) {
          session_extra = uint64_t(extra);
          // Where the split maps experts, the room taken back in place: an expert a layer at a time to host memory
          // (set_expert_residency, as a request plan moves them: each plane by the split's change, the warm start's
          // placement kept; the split changes no token), until what the moves freed, as the backend reports it, covers
          // what the session lacks and it is placed (Inkling-2-Mini NVFP4 at --ctx 4096 with prompt lookup: 7.5 s of a
          // 14 s load went to the reopen for 0.11 GB).
          uint64_t lack = open.device > budget_.sessions_room ? open.device - budget_.sessions_room : 0;
          flyx_memory_info held{};
          if (fit_experts && resident_experts > 0 && api_->set_expert_residency && !now.cpu_experts && lack &&
              api_->memory && api_->memory(bm_, &held) == 0) {
            const int have = resident_experts;
            const uint64_t before = held.weights;
            uint64_t moved = 0;
            const double t0 = os::now_ms();
            const auto room_start = physical_host_rooms();
            int to = have;
            while (!ok && to > 0) {
              // An expert a layer more in host memory only where it holds them (--ram-reserve and the session's host
              // bytes kept), as the context trade's steps (below).
              if (!host_takes_step(room_start, have, to, to - 1)) break;
              flyx_residency_cost cost{};
              if (api_->set_expert_residency(bm_, to - 1, &cost) != 0 || api_->memory(bm_, &held) != 0) break;
              --to;
              moved += cost.bytes;
              const uint64_t freed = before - std::min(before, held.weights);
              if (freed < lack) continue;  // not yet what the session lacks
              std::string why;
              if ((ok = plan_memory(&attempt_tiers, session_limit, &asked_ctx, &why))) break;
              // Still no room: what the session lacks at the room this placement left; none (it is not the GPU's
              // room that is short): the fit again.
              flyx_seq_size again{};
              if (api_->seq_size(bm_, &least, &again) != 0 || again.device <= budget_.sessions_room) break;
              lack = freed + (again.device - budget_.sessions_room);
            }
            if (to < have) {
              resident_experts = to;
              timings_stale = true;
              offloading_weights_ = true;
              const auto n = std::to_string(to);
              upsert_adj("gpu_experts", "all", n,
                         n + " resident experts per layer on average, remaining weights in host memory (" +
                             std::to_string(have - to) + " fewer at load, in place, for a session's room)");
              log::info("flyx: a session beside %d-row passes takes %s more GPU memory than the load's estimate left "
                        "it (the round graphs' room, sized once the plans are lowered): %d resident experts a layer "
                        "instead of %d, moved in place in %.0f ms (%.0f MB, %s freed)%s",
                        prefill_chunk_, gb(session_extra).c_str(), to, have, os::now_ms() - t0, double(moved) / 1e6,
                        gb(before - std::min(before, held.weights)).c_str(),
                        ok ? "" : "; the session still finds no room: the fit again");
            }
            if (ok) {
              oom = false;
              attempt_err.clear();
              if (budget_.whole_bytes) {
                auto [at, fresh] = whole_session_at_.emplace(prefill_chunk_, budget_.whole_bytes);
                if (!fresh) at->second = std::min(at->second, budget_.whole_bytes);
              }
            }
          }
          // Only re-run fit_before_open() when the measured extra actually exceeds what runtime_at() already counted
          // (max(session_extra, graph_room_bytes)); otherwise fall through to measure_shortfall without a futile reopen.
          if (!ok && extra > int64_t(counted_extra)) {
            refit = refitted = true;
            log::info("flyx: a session beside %d-row passes takes %s more GPU memory than the load's estimate left it, "
                      "measured on this open (the round graphs' room, sized once the plans are lowered): the fit again "
                      "with it%s",
                      prefill_chunk_, gb(session_extra).c_str(),
                      room_key.empty() ? "" : ", kept for the next load of this configuration");
          }
        }
      }
    }
    uint64_t measured_shortfall = 0;
    const bool passes_kept = opt_.prefill_chunk > 0 || cost_rows_ > 0 ||
                             prefill_chunk_ <= std::min(kElasticMinPrefill, max_auto_prefill_rows()) ||
                             (drafter_named && probe != Probe::plain && !cost_drafted);
    // Passes the ladder would shorten next: where even the least of them and a session lack room at this split, no
    // width between fits either, so the passes go to the least at once and the split down by what they lack there: one
    // reload where halving took one per width before the split moved (Qwen3.8-27B Q4_K_M at --ctx 4096, an RTX 5070 Ti:
    // 61 layers at 1,024, 512 and 256 rows, then 58; qwen4exp UD-IQ1_S: 168 experts at 1,024 and 512, then 163).
    bool to_least = false;
    if (!refit && !ok && oom && !host_ctx_oom && opened && opt_.elastic_load && (fit_experts || fit_layers) &&
        (!lowered || !budget_.ctx_need_more)) {
      const int rows = prefill_chunk_;
      uint64_t at_least = 0;
      measured_shortfall = passes_kept ? measure_shortfall(attempt_tiers, session_limit)
                                       : (measure_shortfall(attempt_tiers, session_limit, &at_least), at_least);
      // Where neither the plans nor a session could be measured (the calibration's scratch sequence ran short at the
      // least passes too), what that sequence lacked (its bytes and the reserve past the free memory, which its
      // refusal or its room measured): the split goes down by it at once, where the fitter's backoff took one expert,
      // then two, four, eight (Inkling-2-Mini NVFP4 beside DSpark at --ctx 32768 on an RTX 5070 Ti: 101, 100, 98, 94,
      // then 86, where 94 was 73 MiB short and an expert is about 110 MiB).
      if (!measured_shortfall && scratch_short_) measured_shortfall = scratch_short_;
      to_least = !passes_kept && measured_shortfall;
      if (to_least)
        log::info("flyx: %s at %d-row prefill passes beside this split's weights, and at %d rows the load lacks %s of "
                  "GPU memory for them and a session: the passes go to %d rows and the split down at once",
                  lowered ? "no session fits" : "the plans do not fit", rows, kElasticMinPrefill,
                  gb(measured_shortfall).c_str(), kElasticMinPrefill);
      else if (measured_shortfall)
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
      const int had_experts = resident_experts;
      const int had_layers = resident_layers;
      // Where the cache keeps this configuration's session room (a dense load), what the session took past the
      // estimate on this open is what the next load's fit counts from the start, so it opens once at the split this
      // trade reaches (the synthetic Qwen4 27B Q4_K at the default 8,192 tokens: 47 layers, the context cut to 7,168
      // for 0.02 GB, the trade to 46 on every load).  This load trades as before.
      std::optional<int64_t> trade_extra;
      if (!room_key.empty() && !extra_measured) {
        flyx_load_estimate now{};
        flyx_seq_size open{};
        trade_extra = measure_extra(&now, &open);
      }
      // The model is open: the host bytes its split keeps go back before a reopen places another (fit_weights' held).
      if (query_estimate(attempt_free, attempt_total, &est) &&
          fit_weights(est, attempt_free, attempt_total, true, budget_.ctx_need_more,
                      offload_host(*model_, est, estimate_options(*model_), attempt_free, attempt_total, true))) {
        if (trade_extra && *trade_extra > int64_t(room_kept)) room_kept = uint64_t(*trade_extra);
        ++context_trades;
        const int target_ctx = budget_.ctx_host_cap > 0 ? budget_.ctx_host_cap : asked_ctx;
        const uint64_t need_more = budget_.ctx_need_more;
        // Host memory short of the whole context: the shortfall is the GPU's for the longest it holds.
        const std::string reach =
            budget_.ctx_host_cap > 0
                ? "at least " + std::to_string(budget_.ctx_host_cap) + " tokens, the longest host memory holds"
                : std::string("all of it");
        const std::string kept =
            room_kept > session_extra
                ? " (a session takes " + gb(room_kept) + " more GPU memory than the load's estimate, measured on this "
                  "open: kept for the next load of this configuration)"
                : std::string();
        // Where mapped experts are already active (had_experts > 0) and fit_weights did not also lower dense layers,
        // reclaim the needed VRAM in place via set_expert_residency and re-run plan_memory instead of tearing down and
        // reopening the model.
        bool in_place = false;
        flyx_memory_info held{};
        if (fit_experts && had_experts > 0 && resident_experts < had_experts && resident_layers == had_layers &&
            api_->set_expert_residency && !est.cpu_experts && api_->memory && api_->memory(bm_, &held) == 0) {
          const uint64_t before = held.weights;
          const auto ram_start = os::host_memory();
          const auto hroom_start =
              plan::ResidencyFitter::host_rooms(ram_start, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
          // Past the fit's split, each step's host bytes (fit_weights checked the steps to it): what the steps since
          // the trade began add, never the whole offload again (the room measured now is already short of what the
          // open split keeps there).
          auto host_allows_step = [&](int from_exp, int next_exp) {
            if (next_exp >= resident_experts) return true;
            return host_takes_step(hroom_start, had_experts, from_exp, next_exp);
          };
          uint64_t moved = 0;
          const double t0 = os::now_ms();
          int to = had_experts;
          int next = resident_experts;
          bool last_plan_ok = false;
          while (to > 0) {
            if (!host_allows_step(to, next)) break;
            flyx_residency_cost cost{};
            if (api_->set_expert_residency(bm_, next, &cost) != 0) {
              // A step the backend stopped part way leaves the pages it moved where they went: back to the split the
              // last plan placed the session beside, else no plan of this placement stands (the load reopens).
              flyx_residency_cost back{};
              if (api_->set_expert_residency(bm_, to, &back) != 0) last_plan_ok = false;
              api_->memory(bm_, &held);
              break;
            }
            if (api_->memory(bm_, &held) != 0) break;
            to = next;
            moved += cost.bytes;
            std::string why;
            opt_.max_ctx = initial_max_ctx;
            last_plan_ok = plan_memory(&attempt_tiers, session_limit, &asked_ctx, &why);
            if (last_plan_ok && (opt_.max_ctx >= target_ctx || budget_.ctx_limit != plan::CtxLimit::kGpu ||
                                 budget_.ctx_need_more == 0)) {
              in_place = true;
              break;
            }
            next = to - 1;
          }
          // Keep valid in-place progress when further stepping stopped (e.g., hit to == 0, host RAM limit, or
          // set_expert_residency refusal) rather than tearing down to reopen at the disproven resident_experts split.
          if (!in_place && last_plan_ok && opt_.max_ctx >= had && plans_.prefill) in_place = true;
          if (in_place) {
            resident_experts = to;
            if (to < had_experts) {
              timings_stale = true;
              offloading_weights_ = true;
            }
            const auto n = std::to_string(to);
            upsert_adj("gpu_experts", "all", n,
                       n + " resident experts per layer on average, remaining weights in host memory (" +
                           std::to_string(had_experts - to) + " fewer at load, in place, for context)");
            if (budget_.whole_bytes) {
              auto [at, fresh] = whole_session_at_.emplace(prefill_chunk_, budget_.whole_bytes);
              if (!fresh) at->second = std::min(at->second, budget_.whole_bytes);
            }
            log::info("flyx: context %d tokens of %d asked: %s more GPU memory holds %s; %d resident experts a layer "
                      "instead of %d, moved in place in %.0f ms (%.0f MB, %s freed)%s",
                      had, asked_ctx, gb(need_more).c_str(), reach.c_str(), to, had_experts, os::now_ms() - t0,
                      double(moved) / 1e6, gb(before - std::min(before, held.weights)).c_str(), kept.c_str());
          }
        }
        if (!in_place) {
          log::info("flyx: context %d tokens of %d asked: %s more GPU memory holds %s; %s%s", had, asked_ctx,
                    gb(need_more).c_str(), reach.c_str(),
                    load_adjustments_.empty() ? "a smaller split" : load_adjustments_.back().detail.c_str(),
                    kept.c_str());
          attempt_err = "the context asked for";
          ok = false;
          reopen = true;
        }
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
        plan::JointShape shape =
            joint_shape(*model_, now, budget_.layout.method, budget_.layout.method_arg, opt_.kv == FLYX_KV_FP8,
                        clean_backend_opts);
        plan::JointRequest req;
        req.ctx = budget_.layout.max_ctx;
        req.rows = 1;
        if (shape.moe_visits > 0 && api_->seq_size(bm_, &budget_.layout, &placed) == 0) {
          joint_routes(*model_, oo, req.rows, &shape);
          double bytes[3];
          const double current = plan::joint_bytes(shape, req, have, std::min(budget_.layout.device_positions,
                                                                              budget_.layout.max_ctx),
                                                   std::min(budget_.layout.copy_host, placed.copies),
                                                   placed.strata_from, bytes);
          // A split's device bytes (weights and runtime) and the host bytes its offloaded weights take.
          const auto host = physical_host_rooms();
          auto weights_at = [&](int experts) -> std::optional<WeightEstimate> {
            auto opts = make_open_options(*model_);
            opts.gpu_experts_plus_one = flyx_encode_cap(experts);
            flyx_load_estimate e{};
            if (api_->estimate_load(&model_->desc(), &opts, free, total, &e) != 0 || e.cpu_experts) return std::nullopt;
            return WeightEstimate{e.weights_bytes + e.min_runtime_bytes,
                                  offload_host(*model_, e, opts, free, total, /*split_pools=*/true)};
          };
          const auto held = weights_at(have);
          double least = current;
          std::vector<std::pair<int, double>> priced;  // fewer experts, the most first
          for (int n = have - 1; held && n >= 0; --n) {
            const auto w = weights_at(n);
            if (!w || w->device >= held->device) continue;
            const auto host_left = Fitter::host_after_reopen(host, held->host, w->host, attempt_tiers.ram);
            flyx_seq_layout l{};
            flyx_seq_size s{};
            if (!host_left ||
                !plan::place_in_room(api_, bm_, attempt_tiers, budget_, budget_.sessions_room + (held->device - w->device),
                                     host_left->pinned, &l, &s, 0, FLYX_STRATA_ADVISE, host_left->pageable))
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
    // run on the placement-invariant CPU path (q8x), whose resident count no request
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
      if (api_->plan_facts(bm_, &facts) == 0 && facts.path == plan::kCpuPath && query_estimate(free, total, &now) &&
          now.experts_per_layer > 0 && !now.cpu_experts) {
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
                                       std::min(sz.strata_from, ctx), prefill_chunk_, double(sz.qsa_round_bytes),
                                       double(sz.qsa_prompt_bytes), ctx};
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
      int plain_switch = -1;
      if (api_->seq_size(bm_, &budget_.layout, &sz) == 0) {
        plain_switch = std::min(sz.strata_from, budget_.layout.max_ctx);
      } else {
        // Reuse an already-validated explicit switch if present; otherwise fail before teardown so the drafter
        // cannot reopen at its own unfrozen precision boundary.
        const std::string pinned = interfaces::backend_opt_get(clean_backend_opts, "strata_from");
        int parsed = -1;
        if (!pinned.empty() && std::sscanf(pinned.c_str(), "%d", &parsed) == 1 && parsed >= 0) {
          plain_switch = std::min(parsed, budget_.layout.max_ctx);
        } else if (budget_.layout.strata_from > 0) {
          plain_switch = std::min(budget_.layout.strata_from, budget_.layout.max_ctx);
        } else if (budget_.layout.strata_from == FLYX_STRATA_AT_ZERO) {
          plain_switch = 0;
        } else {
          const std::string detail = api_->last_error() ? api_->last_error() : "seq_size failed";
          tear_down();
          model_ = std::move(cost_drafted);
          opt_.lookup = cost_lookup;
          *err = "cost switch: failed to query plain target's K/V switch: " + detail;
          return false;
        }
      }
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
        target_switch = plain_switch;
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
      plain_loaded_cpu = plain_loaded >= 0 && opened_expert_fit && opened_expert_fit->cpu_arithmetic;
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
    // Measure the kept open's session extra BEFORE widen_prefill() changes prefill_chunk_ and budget_.sessions_room:
    // widening runs at a wider pass width whose scratch/workspace can diverge from the linear estimate at fit_rows.
    // Skip the measurement altogether on a cold cache without refit/trade, which never writes a record.
    std::optional<uint64_t> measured_final;
    uint64_t measured_deadband = 0;
    if (ok && probe == Probe::none && !room_key.empty() &&
        (room_cached || refitted || room_kept > session_extra)) {
      flyx_load_estimate now{};
      flyx_seq_size open{};
      if (const auto measured = measure_extra(&now, &open)) {
        measured_final = uint64_t(std::max<int64_t>(0, *measured));
        flyx_memory_info mi{};
        if (api_->memory && api_->memory(bm_, &mi) == 0 && mi.granularity > 0)
          measured_deadband = 2 * mi.granularity;
      }
    }
    // Passes the ladder shortened before the split went down (the shortening came first, its room then freed by the
    // split) widen back toward their automatic size into the room the load leaves, as mapped experts' do past it:
    // Qwen3.8-27B with streamed layers kept 256-row passes and prefilled 18% slower than at the same split given.
    // The sessions' placement took that room, so widen_prefill prices taking it back (PassPrice); not where cold
    // experts run on the CPU, whose passes' cost is not link bytes.
    const bool restore = passes_before_cut > prefill_chunk_;
    std::optional<PassPrice> price;
    if (ok && restore && api_->estimate_load) {
      uint64_t free = 0, total = 0;
      query_vram(&free, &total);
      flyx_load_estimate now{};
      if (query_estimate(free, total, &now) && !now.cpu_experts) {
        PassPrice p;
        p.shape = joint_shape(*model_, now, budget_.layout.method, budget_.layout.method_arg, opt_.kv == FLYX_KV_FP8,
                              clean_backend_opts);
        p.experts = resident_experts >= 0 ? resident_experts : now.experts_per_layer;
        p.rows = passes_before_cut;
        p.prefill_row_bytes = now.prefill_row_bytes;
        p.session_row_bytes = now.session_row_bytes;
        p.compute = pass_compute;
        // The layers left in host memory, streamed whole every pass: the split's offloaded bytes past every layer's.
        if (resident_layers >= 0 && now.dense_layers > resident_layers) {
          if (now.offload_stream_bytes > 0) {
            p.streamed_bytes = double(now.offload_stream_bytes);
          } else {
            auto every = make_open_options(*model_);
            every.gpu_layers_plus_one = flyx_encode_cap(now.dense_layers);
            flyx_load_estimate all{};
            if (api_->estimate_load(&model_->desc(), &every, free, total, &all) == 0) {
              const uint64_t off = now.offload_pinned_bytes + now.offload_pageable_bytes;
              p.streamed_bytes = double(off - std::min(off, all.offload_pinned_bytes + all.offload_pageable_bytes));
            }
          }
        }
        const bool price_uses_link = (now.experts_per_layer > 0 && p.experts < now.experts_per_layer) ||
                                     p.streamed_bytes > 0 || budget_.layout.device_positions < opt_.max_ctx ||
                                     budget_.layout.copy_host > 0;
        if (price_uses_link) measure_link_rate();
        p.link.bytes_per_ms = link_bytes_per_ms_;
        price = p;
      }
    }
    bool retry_prefill = false;
    const int keep_sessions =
        session_limit > 0 ? session_limit : fully_resident ? kDefaultSessions : kOffloadDefaultSessions;
    const int max_auto = max_auto_prefill_rows();
    if (ok && (wide_prefill || restore) && (asked_ctx == opt_.max_ctx || priced_cut) &&
        prefill_chunk_ < std::min(opt_.max_ctx, max_auto)) {
      if (!widen_prefill(attempt_tiers, keep_sessions, retry_wide_rows,
                         wide_prefill ? max_auto : std::min(passes_before_cut, max_auto), price ? &*price : nullptr)) {
        // A wider plan can replace the backend's shared scratch even when lowering fails.
        // Reopen at the proven size and placement. If an intermediate pass remains, check its exact bill too.
        prefill_cap_ = prefill_chunk_;
        priced_cut = false;
        retry_prefill = true;
        ok = false;
      } else if (restore) {
        if (prefill_chunk_ >= passes_before_cut) {
          erase_adj("prefill_chunk");
        } else {
          upsert_adj("prefill_chunk", std::to_string(passes_before_cut), std::to_string(prefill_chunk_),
                     "Prefill passes of " + std::to_string(prefill_chunk_) + " rows instead of " +
                         std::to_string(passes_before_cut) + " (a slower prompt)");
        }
      }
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
    if (ok && measured_final) {
      room_final = measured_final;
      room_final_deadband = measured_deadband;
    }
    // A drafter of the file's list that stands only on a split this load found by loading the target alone (the
    // refusal below the loop) is passed over for the next; one the caller named, or the last, is refused there.
    if (ok && probe_split && !settled) {
      tear_down();
      log::warn("flyx: the model file's drafter %s loads only beside a split found by probing; trying the next",
                opt_.drafter.empty() ? listed.c_str() : opt_.drafter.c_str());
      std::string why;
      if (advance(&why)) continue;
      *err = why.empty() ? "failed to open next recommended drafter descriptor" : why;
      return false;
    }
    // A kept MTP loaded on this attempt: the offload evaluation below measures neither it nor prompt lookup beside it.
    const bool kept_mtp_loaded = mtp_kept && model_->drafters() > 0;
    // If in-place set_expert_residency reduced resident experts after initial calibration, refresh round and lookup
    // timings at the post-move residency before offload evaluation and runtime adaptive scheduling use them.  Not beside
    // a kept MTP: no evaluation reads them there, and its rounds keep the costs timed at load, as on a load without the
    // offload evaluation.
    if (ok && timings_stale && !probe_split && !kept_mtp_loaded &&
        (plans_.widths.size() > 1 || !plans_.given.empty())) {
      const auto prev_round_ms = round_ms_;
      const auto prev_round_se = round_ms_se_;
      const auto prev_round_timed = round_timed_;
      const auto prev_round_mpt = round_ms_per_token_;
      const int prev_at = round_ms_at_;
      const int prev_again_at = round_ms_again_at_;
      const auto prev_lookup_ms = lookup_ms_;
      const auto prev_lookup_se = lookup_ms_se_;
      const auto prev_lookup_timed = lookup_timed_;
      const bool prev_chosen = costs_chosen_;
      const double t_re = os::now_ms();
      std::string re_err;
      if (calibrate_round_timings(&re_err)) {
        timed_ms_ += os::now_ms() - t_re;
      } else {
        round_ms_ = prev_round_ms;
        round_ms_se_ = prev_round_se;
        round_timed_ = prev_round_timed;
        round_ms_per_token_ = prev_round_mpt;
        round_ms_at_ = prev_at;
        round_ms_again_at_ = prev_again_at;
        lookup_ms_ = prev_lookup_ms;
        lookup_ms_se_ = prev_lookup_se;
        lookup_timed_ = prev_lookup_timed;
        costs_chosen_ = prev_chosen;
      }
      timings_stale = false;
    }
    // Evaluate whether the active drafter and/or prompt lookup actually beat plain decoding while offloading weights.
    // On tight VRAM where experts or dense layers are offloaded, speculative verification reads more cold weights per
    // round, and both neural drafters and wide-round gather buffers displace resident target weights.
    const std::string lookup_state_tag = opt_.lookup ? std::to_string(lookup_max_width_) : "off";
    const std::string drafter_eval_key = drafter_ + "|lookup=" + lookup_state_tag;
    const std::string lookup_eval_key = drafter_ + "|lookup=" + lookup_state_tag;
    // A kept MTP (mtp_kept) stays whatever it would measure: no acceptance rounds, no pricing, no refit for it.  Prompt
    // lookup beside it is not evaluated either: whether a lookup round pays is the runtime gate's call (lookup_pays).
    const bool check_drafter =
        model_->drafters() > 0 && !mtp_kept &&
        std::find(offload_drafter_checked.begin(), offload_drafter_checked.end(), drafter_eval_key) ==
            offload_drafter_checked.end();
    const bool check_lookup =
        !plans_.given.empty() && !kept_mtp_loaded &&
        std::find(offload_lookup_checked.begin(), offload_lookup_checked.end(), lookup_eval_key) ==
            offload_lookup_checked.end();
    if (ok && !probe_split && opt_.elastic_load && opt_.width < 0 && opt_.cycle.empty() && api_->estimate_load &&
        (check_drafter || check_lookup)) {
      flyx_load_estimate cur_est{};
      uint64_t free_now = 0, total_now = 0;
      query_vram(&free_now, &total_now);
      const uint64_t eval_free = attempt_free ? attempt_free : free_now;
      const uint64_t eval_total = attempt_total ? attempt_total : total_now;
      if (query_estimate(eval_free, eval_total, &cur_est)) {
        const bool off_exp =
            resident_experts >= 0 && cur_est.experts_per_layer > 0 && resident_experts < cur_est.experts_per_layer;
        const bool off_lay =
            resident_layers >= 0 && cur_est.dense_layers > 0 && resident_layers < cur_est.dense_layers;
        const size_t plain_idx = plain_round();
        if ((off_exp || off_lay) && plain_idx < round_ms_.size() && round_timed_[plain_idx] &&
            round_ms_[plain_idx] > 0.0) {
          const double plain_ms = round_ms_[plain_idx];
          const double plain_se =
              plain_idx < round_ms_se_.size() && round_ms_se_[plain_idx] > 0.0 ? round_ms_se_[plain_idx] : 0.0;
          const uint64_t one_sess =
              budget_.session_bytes ? budget_.session_bytes
                                    : uint64_t(std::max<int64_t>(0, session_at(cur_est, prefill_chunk_)));
          uint64_t max_sess = (one_sess > 0 && budget_.sessions_room > 0)
                                  ? (budget_.sessions_room / one_sess)
                                  : uint64_t(std::max(1, keep_sessions));
          if (budget_.session_host_bytes > 0)
            max_sess = std::min(max_sess, budget_.host_budget / budget_.session_host_bytes);
          const uint64_t one_pageable =
              budget_.session_host_bytes > budget_.session_host_mapped
                  ? budget_.session_host_bytes - budget_.session_host_mapped
                  : 0;
          if (one_pageable > 0 && budget_.host_pageable_budget != UINT64_MAX)
            max_sess = std::min(max_sess, budget_.host_pageable_budget / one_pageable);
          const int eval_sessions = int(std::clamp<uint64_t>(max_sess, 1, uint64_t(std::max(1, keep_sessions))));
          auto gpu_footprint = [&](const flyx_load_estimate& e, int gather_rows) -> uint64_t {
            uint64_t rt = e.min_runtime_bytes;
            if (e.session_bytes) {
              const int64_t gather = gather_rows >= 1 ? int64_t(gather_rows) * int64_t(e.gather_row_bytes) : 0;
              const int64_t sess =
                  std::max<int64_t>(0, int64_t(e.session_bytes) +
                                           int64_t(prefill_chunk_ - 256) * int64_t(e.session_row_bytes)) +
                  gather;
              rt = uint64_t(eval_sessions) * (uint64_t(sess) + e.graph_room_bytes) + e.prefill_fixed_bytes +
                   uint64_t(std::max(prefill_chunk_, 0)) * e.prefill_row_bytes;
            }
            return e.weights_bytes + rt;
          };
          // Candidate cold-expert pricing matches the planned operation:
          // - kInPlace: true in-place residency migration without reopening (FLYX_COLD_BYTES_IN_PLACE).
          // - kFreshTargetOnly: tear_down() + restart_fit() opening a drafter-free target (FLYX_COLD_BYTES_FRESH_TARGET).
          // - kFreshFull: tear_down() + restart_fit() retaining drafter(s) (FLYX_COLD_BYTES_FRESH_FULL).
          enum class ReclaimPricing { kInPlace, kFreshTargetOnly, kFreshFull };
          // Estimate plain decoding latency on `target_m` after reclaiming VRAM down to `cand_gather_rows` and
          // `cand_lookup` relative to `target_fp` (symmetric footprint comparison without one-sided extra).
          auto estimate_reclaimed_plain = [&](const interfaces::Model& target_m, uint64_t target_fp,
                                              int cand_gather_rows, std::pair<int32_t, uint8_t> cand_lookup,
                                              ReclaimPricing pricing, int* out_exp, int* out_lay) -> double {
            int cand_exp = resident_experts;
            int cand_lay = resident_layers;
            auto base_oo = make_open_options(target_m);
            base_oo.lookup_plans = cand_lookup.first;
            base_oo.lookup_wide_plans = cand_lookup.second;
            if (off_exp && resident_experts >= 0 && base_oo.gpu_experts_plus_one == 0)
              base_oo.gpu_experts_plus_one = flyx_encode_cap(resident_experts);
            if (off_lay && resident_layers >= 0 && base_oo.gpu_layers_plus_one == 0)
              base_oo.gpu_layers_plus_one = flyx_encode_cap(resident_layers);
            flyx_load_estimate base_cur{};
            if (api_->estimate_load(&target_m.desc(), &base_oo, eval_free, eval_total, &base_cur) != 0) {
              if (out_exp) *out_exp = cand_exp;
              if (out_lay) *out_lay = cand_lay;
              return plain_ms;
            }
            flyx_load_estimate after_exp = base_cur;
            if (off_exp && fit_experts && !cur_est.cpu_experts) {
              int lo = resident_experts, hi = cur_est.experts_per_layer;
              while (lo <= hi) {
                const int mid = lo + (hi - lo) / 2;
                auto opts = base_oo;
                opts.gpu_experts_plus_one = flyx_encode_cap(mid);
                flyx_load_estimate e{};
                if (api_->estimate_load(&target_m.desc(), &opts, eval_free, eval_total, &e) == 0 &&
                    gpu_footprint(e, cand_gather_rows) <= target_fp) {
                  cand_exp = mid;
                  after_exp = e;
                  lo = mid + 1;
                } else {
                  hi = mid - 1;
                }
              }
            }
            flyx_load_estimate best_e = after_exp;
            if (off_lay && fit_layers) {
              int lo = resident_layers, hi = cur_est.dense_layers;
              while (lo <= hi) {
                const int mid = lo + (hi - lo) / 2;
                auto opts = base_oo;
                if (cand_exp >= 0) opts.gpu_experts_plus_one = flyx_encode_cap(cand_exp);
                opts.gpu_layers_plus_one = flyx_encode_cap(mid);
                flyx_load_estimate e{};
                if (api_->estimate_load(&target_m.desc(), &opts, eval_free, eval_total, &e) == 0 &&
                    gpu_footprint(e, cand_gather_rows) <= target_fp) {
                  cand_lay = mid;
                  best_e = e;
                  lo = mid + 1;
                } else {
                  hi = mid - 1;
                }
              }
            }
            if (out_exp) *out_exp = cand_exp;
            if (out_lay) *out_lay = cand_lay;
            const int cand_mode = (pricing == ReclaimPricing::kFreshTargetOnly)
                                      ? FLYX_COLD_BYTES_FRESH_TARGET
                                      : (pricing == ReclaimPricing::kFreshFull ? FLYX_COLD_BYTES_FRESH_FULL
                                                                               : FLYX_COLD_BYTES_IN_PLACE);
            const bool may_deconcentrate = (pricing == ReclaimPricing::kFreshTargetOnly) && (&target_m != model_.get()) &&
                                           off_exp && !cur_est.cpu_experts && cand_exp >= resident_experts &&
                                           api_->expert_cold_bytes != nullptr;
            if (cand_exp <= resident_experts && cand_lay <= resident_layers && !may_deconcentrate) return plain_ms;
            double mapped_rate = 0.0;
            double cold_host_share = -1.0;
            double resident_visit_ms = 0.0;
            double cold_bytes_per_token = -1.0;
            double resident_ms_per_token = 0.0;
            bool resident_ms_valid = false;
            if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0) {
              mapped_rate = mi.mapped_read_bytes_per_ms;
              cold_host_share = mi.mapped_cold_host_share;
              resident_visit_ms = mi.mapped_resident_visit_ms;
              cold_bytes_per_token = mi.mapped_cold_bytes_per_token;
              resident_ms_per_token = mi.mapped_resident_ms_per_token;
              resident_ms_valid = mi.mapped_resident_ms_valid != 0;
            }
            flyx_plan_facts pf{};
            const bool have_pf = api_->plan_facts && api_->plan_facts(bm_, &pf) == 0 && pf.path > 0;
            const bool cur_est_path_resolved =
                cur_est.cold_pad == FLYX_ESTIMATE_COLD_PATH_RESOLVED && cur_est.cold_path > 0;
            const int cold_path = have_pf ? pf.path : (cur_est_path_resolved ? cur_est.cold_path : 0);
            const bool cand_has_cold_experts =
                cur_est.experts_per_layer > 0 && cand_exp >= 0 && cand_exp < cur_est.experts_per_layer;
            const bool cand_path_resolved =
                best_e.cold_pad == FLYX_ESTIMATE_COLD_PATH_RESOLVED && best_e.cold_path > 0;
            const int cand_cold_path = cand_path_resolved ? best_e.cold_path : 0;
            // Withhold expert reclaim credit whenever the active cold path is unknown (cold_path == 0), or while the
            // candidate still has cold experts and its resolved executable cold_path is unknown/unresolved or differs
            // from the active cold_path (e.g., CPU at drafted multi-row width vs hybrid on a 1-row plain reopen).
            const bool path_mismatch =
                cold_path <= 0 || (cand_has_cold_experts && (!cand_path_resolved || cand_cold_path != cold_path));
            const double cpu_dot_rate = [&]() -> double {
              if (have_pf) {
                const double r = pf.cpu_dot[pf.cpu_gpu_order ? 1 : 0];
                if (r > 0.0) return r / 1e3;
              }
              return cur_est.cold_dot_rate > 0.0 ? cur_est.cold_dot_rate / 1e3 : 0.0;
            }();
            const bool need_dma =
                cand_lay > resident_layers ||
                (!path_mismatch && (cand_exp > resident_experts || may_deconcentrate) && cold_path == 1 &&
                 mapped_rate <= 0.0);
            if (need_dma) measure_link_rate();
            const double dma_rate = link_bytes_per_ms_ > 0.0 ? link_bytes_per_ms_ : plan::kDefaultLinkBytesPerMs;
            const plan::JointShape shape = joint_shape(target_m, cur_est, attempt_tiers.method, attempt_tiers.method_arg,
                                                       opt_.kv == FLYX_KV_FP8, clean_backend_opts);
            auto moe_routed_proj_bytes_per_token = [&]() -> std::pair<double, double> {
              const flyx_model_desc& td = target_m.desc();
              double gu_sum = 0.0, dn_sum = 0.0;
              for (const flyx_node& n : target_m.round_program(0, -1, false)) {
                if (n.kind != FLYX_NODE_RUN || n.block < 0 || n.block >= td.n_blocks) continue;
                if (td.blocks[n.block].kind != FLYX_BLOCK_MOE) continue;
                const flyx_moe_block& f = td.blocks[n.block].moe;
                if (f.n_experts <= 0) continue;
                auto weight_bytes = [&](int w) -> double {
                  if (w < 0 || w >= td.n_weights || !td.weights) return 0.0;
                  double b = 0.0;
                  if (td.weights[w].t) b += double(td.weights[w].t->nbytes);
                  if (td.weights[w].scale) b += double(td.weights[w].scale->nbytes);
                  return b;
                };
                const double gu =
                    f.separate_gate_up ? (weight_bytes(f.gate) + weight_bytes(f.up)) : weight_bytes(f.gate_up);
                const double dn = weight_bytes(f.down);
                const double factor = double(std::max(1, f.top_k)) / double(f.n_experts);
                gu_sum += factor * gu;
                dn_sum += factor * dn;
              }
              return {gu_sum, dn_sum};
            };
            const auto [routed_gu_bytes, routed_dn_bytes] = moe_routed_proj_bytes_per_token();
            const double routed_total_bytes = routed_gu_bytes + routed_dn_bytes;
            auto moe_routed_bytes_per_token = [&]() -> double { return routed_total_bytes; };
            // Choose the rate matching the active cold-expert path: CPU cold experts (path == 3, including bit-exact
            // q8x where cpu_experts == 0) use the measured CPU dot rate (abstain if unmeasured); hybrid (path == 2)
            // uses the active 1-row hybrid mode, hybrid_dot[rounds], mapped_rate, and offloaded projection split
            // (mode 1: mandatory mapped down + overlapped gate|up; mode 2: overlapped whole pairs), withholding when
            // required inputs are missing; mapped (path == 1) uses measured mapped reads with PCIe DMA fallback;
            // unknown path (0) withholds.
            double exp_rate = 0.0;
            const double hybrid_dot_rate =
                (have_pf && pf.rounds >= 0 && pf.rounds < 3 && pf.hybrid_dot[pf.rounds] > 0.0)
                    ? pf.hybrid_dot[pf.rounds] / 1e3
                    : 0.0;
            if (cold_path == 3) {
              exp_rate = cpu_dot_rate;
            } else if (cold_path == 2) {
              const int hmode = have_pf ? pf.hybrid_mode : 0;
              if ((hmode == 1 || hmode == 2) && mapped_rate > 0.0 && hybrid_dot_rate > 0.0) {
                const double gu_frac =
                    routed_total_bytes > 0.0 ? std::clamp(routed_gu_bytes / routed_total_bytes, 0.0, 1.0) : (2.0 / 3.0);
                const double a = 1.0 / mapped_rate;
                const double b = 1.0 / hybrid_dot_rate;
                const double par = (a * b) / (a + b);
                // Mode 1 runs gate|up in parallel on GPU+CPU then down on GPU after hybrid_wait(); mode 2 overlaps
                // whole pairs.
                const double t = hmode == 2 ? par : (a * (1.0 - gu_frac) + par * gu_frac);
                if (t > 0.0) exp_rate = 1.0 / t;
              }
            } else if (cold_path == 1) {
              exp_rate = mapped_rate > 0.0 ? mapped_rate : dma_rate;
            }
            // When measure_reads() timed an all-device 1-row MoE visit, mapped_resident_ms_per_token gives a direct
            // shape-matched hardware lower bound on non-offload GPU work (fallback: moe_visits * resident_visit_ms for
            // backends reporting only per-visit time). Otherwise (streamed dense layers or backends without
            // measure_reads()), apply a documented 90% fallback heuristic safety floor so plain_ms_est stays positive.
            constexpr double kFallbackReclaimShare = 0.9;
            const double measured_floor_ms =
                resident_ms_valid
                    ? std::max(0.0, resident_ms_per_token)
                    : (resident_ms_per_token > 0.0
                           ? resident_ms_per_token
                           : ((resident_visit_ms > 0.0 && shape.moe_visits > 0)
                                  ? double(shape.moe_visits) * resident_visit_ms
                                  : 0.0));
            const double max_reclaim_ms =
                measured_floor_ms > 0.0 ? std::max(0.0, plain_ms - measured_floor_ms)
                                        : kFallbackReclaimShare * plain_ms;
            double saved_ms = 0.0;
            if (!path_mismatch && (cand_exp > resident_experts || (may_deconcentrate && cold_path != 3)) &&
                exp_rate > 0.0) {
              double exp_saved_ms = 0.0;
              double exp_cold_frac = 1.0;
              if (shape.moe_visits > 0 && shape.experts > 0 && shape.expert_bytes > 0) {
                if (shape.experts > resident_experts)
                  exp_cold_frac = double(cand_exp - resident_experts) / double(shape.experts - resident_experts);
                bool used_cold_curve = false;
                bool withheld_mapped = false;
                if (cold_path == 3 && api_->expert_cold_routes && cand_exp <= shape.experts) {
                  std::vector<double> routes(size_t(shape.experts) + 1, 0.0);
                  const int nr = api_->expert_cold_routes(bm_, 1, routes.data(), int(routes.size()));
                  if (nr > cand_exp && resident_experts >= 0 && resident_experts < nr) {
                    const double cur_r = std::max(0.0, routes[size_t(resident_experts)]);
                    const double cand_r = std::max(0.0, routes[size_t(cand_exp)]);
                    const double saved_r = std::max(0.0, cur_r - cand_r);
                    exp_cold_frac = cur_r > 0.0 ? std::clamp(saved_r / cur_r, 0.0, 1.0) : 0.0;
                    exp_saved_ms = (saved_r * double(shape.expert_bytes)) / exp_rate;
                    used_cold_curve = true;
                  }
                } else if (cold_path == 1 || cold_path == 2) {
                  if (api_->expert_cold_bytes && cand_exp <= shape.experts && resident_experts >= 0) {
                    std::vector<flyx_cold_bytes_point> cur_curve(size_t(shape.experts) + 1, flyx_cold_bytes_point{});
                    const int nb_cur = api_->expert_cold_bytes(bm_, FLYX_COLD_BYTES_IN_PLACE, cur_curve.data(),
                                                               int(cur_curve.size()));
                    bool have_both = false;
                    flyx_cold_bytes_point cur_pt{}, cand_pt{};
                    if (cand_mode != FLYX_COLD_BYTES_IN_PLACE) {
                      std::vector<flyx_cold_bytes_point> cand_curve(size_t(shape.experts) + 1, flyx_cold_bytes_point{});
                      const int nb_cand = api_->expert_cold_bytes(bm_, cand_mode, cand_curve.data(),
                                                                  int(cand_curve.size()));
                      if (nb_cur > resident_experts && nb_cand > cand_exp && cand_exp >= 0) {
                        cur_pt = cur_curve[size_t(resident_experts)];
                        cand_pt = cand_curve[size_t(cand_exp)];
                        have_both = true;
                      }
                    } else if (nb_cur > cand_exp && resident_experts < nb_cur) {
                      cur_pt = cur_curve[size_t(resident_experts)];
                      cand_pt = cur_curve[size_t(cand_exp)];
                      have_both = true;
                    }
                    if (have_both && cur_pt.total >= 0.0 && cand_pt.total >= 0.0) {
                      const double cur_b = cur_pt.total;
                      if (cold_path == 2) {
                        const auto bucket_sum = [](const flyx_cold_bytes_point& p) {
                          return std::max(0.0, p.mapped_only) + std::max(0.0, p.hybrid_gu) +
                                 std::max(0.0, p.hybrid_gu_down) + std::max(0.0, p.hybrid_whole);
                        };
                        const bool buckets_ok = (cur_pt.total <= 0.0 || bucket_sum(cur_pt) > 0.0) &&
                                                (cand_pt.total <= 0.0 || bucket_sum(cand_pt) > 0.0);
                        if (buckets_ok && mapped_rate > 0.0 && hybrid_dot_rate > 0.0) {
                          const double a = 1.0 / mapped_rate;
                          const double b = 1.0 / hybrid_dot_rate;
                          const double par = (a * b) / (a + b);
                          auto hybrid_point_ms = [&](const flyx_cold_bytes_point& p) {
                            return a * (std::max(0.0, p.mapped_only) + std::max(0.0, p.hybrid_gu_down)) +
                                   par * (std::max(0.0, p.hybrid_gu) + std::max(0.0, p.hybrid_whole));
                          };
                          const double cur_ms = hybrid_point_ms(cur_pt);
                          const double cand_ms = hybrid_point_ms(cand_pt);
                          const double raw_saved_ms = std::max(0.0, cur_ms - cand_ms);
                          const double scale =
                              (cur_b > 0.0 && cold_bytes_per_token > cur_b) ? (cold_bytes_per_token / cur_b) : 1.0;
                          exp_saved_ms = raw_saved_ms * scale;
                          exp_cold_frac = cur_ms > 0.0 ? std::clamp(raw_saved_ms / cur_ms, 0.0, 1.0) : 0.0;
                          used_cold_curve = true;
                        }
                      } else {
                        const double cand_b = cand_pt.total;
                        const double saved_b = std::max(0.0, cur_b - cand_b);
                        exp_cold_frac = cur_b > 0.0 ? std::clamp(saved_b / cur_b, 0.0, 1.0) : 0.0;
                        const double effective_cur_b =
                            cold_bytes_per_token >= 0.0 ? std::max(cur_b, cold_bytes_per_token) : cur_b;
                        exp_saved_ms = (exp_cold_frac * effective_cur_b) / exp_rate;
                        used_cold_curve = true;
                      }
                    }
                  }
                  if (!used_cold_curve) {
                    // Mapped/hybrid path without a usable cold-byte curve (null optional expert_cold_bytes callback,
                    // missing or negative-sentinel endpoint, or missing per-bucket hybrid breakdown): withhold
                    // mapped/hybrid credit instead of falling back to ideal per-expert stepping across page plateaus.
                    exp_cold_frac = 0.0;
                    exp_saved_ms = 0.0;
                    withheld_mapped = true;
                  }
                }
                const bool have_measured_cold =
                    !used_cold_curve && !withheld_mapped &&
                    (cold_bytes_per_token >= 0.0 || (cold_host_share >= 0.0 && cold_host_share <= 1.0));
                if (have_measured_cold) {
                  // Price actual warm-placed cold traffic from placement histograms / observed decode hits instead
                  // of uniform routing (0.0 is a measured zero cold traffic; < 0 is unmeasured). When the model
                  // supplies an expert_prior, weight the promoted slice of the sorted cold tail instead of a flat tail.
                  if (const auto prior_frac = plan::prior_cold_reclaim_fraction(
                          target_m.desc(), target_m.round_program(0, -1, false), resident_experts, cand_exp)) {
                    exp_cold_frac = *prior_frac;
                  }
                  double cold_total_bytes = cold_bytes_per_token;
                  if (cold_total_bytes < 0.0) {
                    const double routed_bytes = moe_routed_bytes_per_token();
                    const double base_routed =
                        routed_bytes > 0.0 ? routed_bytes
                                           : double(shape.moe_visits) * double(shape.topk) * double(shape.expert_bytes);
                    cold_total_bytes = cold_host_share * base_routed;
                  }
                  exp_saved_ms = std::clamp(exp_cold_frac, 0.0, 1.0) * (cold_total_bytes / exp_rate);
                } else if (!used_cold_curve && !withheld_mapped) {
                  const double routed_bytes = moe_routed_bytes_per_token();
                  const double base_routed =
                      routed_bytes > 0.0 ? routed_bytes
                                         : double(shape.moe_visits) * double(shape.topk) * double(shape.expert_bytes);
                  const double exp_saved_bytes =
                      base_routed * (double(cand_exp - resident_experts) / double(shape.experts));
                  exp_saved_ms = exp_saved_bytes / exp_rate;
                }
              } else if (base_cur.offload_pinned_bytes > after_exp.offload_pinned_bytes) {
                const double exp_saved_bytes = double(base_cur.offload_pinned_bytes - after_exp.offload_pinned_bytes);
                exp_saved_ms = exp_saved_bytes / exp_rate;
                exp_cold_frac = exp_saved_bytes / double(base_cur.offload_pinned_bytes);
              }
              saved_ms += std::min(exp_saved_ms, std::clamp(exp_cold_frac, 0.0, 1.0) * max_reclaim_ms);
            }
            const bool have_stream_bytes = after_exp.offload_stream_bytes > 0 || best_e.offload_stream_bytes > 0;
            const uint64_t after_exp_off =
                have_stream_bytes ? after_exp.offload_stream_bytes
                                  : (after_exp.offload_pinned_bytes + after_exp.offload_pageable_bytes);
            const uint64_t best_off = have_stream_bytes
                                          ? best_e.offload_stream_bytes
                                          : (best_e.offload_pinned_bytes + best_e.offload_pageable_bytes);
            if (cand_lay > resident_layers && after_exp_off > best_off) {
              const double lay_saved_bytes = double(after_exp_off - best_off);
              const double lay_saved_ms = lay_saved_bytes / dma_rate;
              double lay_frac = 1.0;
              if (cand_lay < cur_est.dense_layers) {
                if (have_stream_bytes) {
                  lay_frac = after_exp_off > 0 ? lay_saved_bytes / double(after_exp_off) : 1.0;
                } else {
                  auto all_lay_opts = base_oo;
                  if (cand_exp >= 0) all_lay_opts.gpu_experts_plus_one = flyx_encode_cap(cand_exp);
                  all_lay_opts.gpu_layers_plus_one = flyx_encode_cap(cur_est.dense_layers);
                  flyx_load_estimate all_lay_e{};
                  if (api_->estimate_load(&target_m.desc(), &all_lay_opts, eval_free, eval_total, &all_lay_e) == 0) {
                    const uint64_t all_lay_off = all_lay_e.offload_pinned_bytes + all_lay_e.offload_pageable_bytes;
                    const uint64_t lay_total = after_exp_off > all_lay_off ? after_exp_off - all_lay_off : 0;
                    lay_frac = lay_total > 0 ? lay_saved_bytes / double(lay_total) : 1.0;
                  } else if (cur_est.dense_layers > resident_layers) {
                    lay_frac = double(cand_lay - resident_layers) / double(cur_est.dense_layers - resident_layers);
                  }
                }
              }
              saved_ms += std::min(lay_saved_ms, std::clamp(lay_frac, 0.0, 1.0) * max_reclaim_ms);
            }
            saved_ms = std::min(saved_ms, max_reclaim_ms);
            return plain_ms - saved_ms;
          };

          const int cur_gather_rows = needed_gather_rows(*model_, opt_.lookup, lookup_max_width_);
          const uint64_t target_fp = gpu_footprint(cur_est, cur_gather_rows);

          bool restarted_from_drafter = false;
          bool pruned_drafter_adj_this_pass = false;
          std::optional<LoadAdjustment> prev_drafter_adj_before_prune;
          if (check_drafter) {
            offload_drafter_checked.push_back(drafter_eval_key);
            double plain_ms_est = plain_ms;
            {
              interfaces::ModelOptions mo_plain = mo;
              mo_plain.drafter = "none";
              mo_plain.speculative = false;
              std::string why;
              if (auto plain_m = interfaces::open_model(file_, mo_plain, &why)) {
                const int no_spec_gather_rows = needed_gather_rows(*plain_m, false, 0);
                int plain_gather_rows = no_spec_gather_rows;
                std::pair<int32_t, uint8_t> plain_lookup_plans{-1, 0};
                if (opt_.speculative && opt_.lookup) {
                  if (opt_.lookup_given) {
                    plain_gather_rows = needed_gather_rows(*plain_m, true, lookup_max_width_);
                    plain_lookup_plans = planned_lookup_counts(true, lookup_max_width_);
                  } else if ((cur_est.gather_row_bytes > 0 || cur_est.graph_room_bytes > 0) && !plans_.given.empty()) {
                    // Check what lookup width cap (if any) would survive without the neural drafter so
                    // disabling a slow drafter gets credit for reclaiming gather/graph VRAM when lookup also loses.
                    const double t0 = estimate_reclaimed_plain(*plain_m, target_fp, no_spec_gather_rows, {-1, 0},
                                                               ReclaimPricing::kFreshTargetOnly, nullptr, nullptr);
                    std::vector<double> t_cap(plans_.given_widths.size(), plain_ms);
                    for (size_t k = 0; k < plans_.given_widths.size(); ++k) {
                      const int w = plans_.given_widths[k];
                      if (w > 0 && w <= FLYX_MAX_ROWS - 1) {
                        t_cap[k] = estimate_reclaimed_plain(*plain_m, target_fp, needed_gather_rows(*plain_m, true, w),
                                                            planned_lookup_counts(true, w),
                                                            ReclaimPricing::kFreshTargetOnly, nullptr, nullptr);
                      }
                    }
                    const auto lv = spec::evaluate_offload_lookup(plans_.given_widths, lookup_ms_, lookup_ms_se_,
                                                                  lookup_timed_, plain_ms, plain_se, true, t0, t_cap);
                    plain_gather_rows =
                        lv.keep_any ? needed_gather_rows(*plain_m, true, lv.max_narrow_width) : no_spec_gather_rows;
                    plain_lookup_plans =
                        lv.keep_any ? planned_lookup_counts(true, lv.max_narrow_width) : std::pair<int32_t, uint8_t>{-1, 0};
                  } else {
                    plain_gather_rows = needed_gather_rows(*plain_m, true, lookup_max_width_);
                    plain_lookup_plans = planned_lookup_counts(true, lookup_max_width_);
                  }
                }
                plain_ms_est = estimate_reclaimed_plain(*plain_m, target_fp, plain_gather_rows, plain_lookup_plans,
                                                        ReclaimPricing::kFreshTargetOnly, nullptr, nullptr);
              }
            }

            spec::OffloadAcceptStats accept_stats;
            const auto prompts = make_calibration_prompts(tok_);
            if (spec::measure_drafter_acceptance(api_, bm_, plans_.prefill, prefill_chunk_, prompts, plans_,
                                                 model_->drafters(), scratch_keep_, &accept_stats)) {
              const spec::OffloadDrafterEval ev = spec::evaluate_offload_drafter(
                  plans_.widths, plans_.drafters, plans_.drafter_trees, round_trunks_, round_ms_, round_ms_se_,
                  round_timed_, plain_idx, plain_ms_est, model_->drafters(), accept_stats);
              // A drafter named for this load (--drafter, --drafter-file, a tier's drafter) is kept whatever it
              // measures.  (A kept MTP is never measured here: check_drafter.)
              const bool user_named_drafter =
                  (!recommended && drafter_named) || (!opt_.drafter_files.empty() && !opt_.drafter_files_auto);
              double best_ms_tok = std::numeric_limits<double>::infinity();
              for (double v : ev.best_ms_per_tok_per_drafter)
                if (v > 0.0 && std::isfinite(v) && v < best_ms_tok) best_ms_tok = v;
              if (!std::isfinite(best_ms_tok)) best_ms_tok = 0.0;
              if (ev.drafters_beating_reclaimed == 0) {
                char rate_buf[160];
                if (plain_ms_est + 1e-6 < plain_ms) {
                  std::snprintf(rate_buf, sizeof(rate_buf),
                                "best %.1f ms/tok vs plain %.1f ms/tok (est. %.1f ms/tok without drafter)", best_ms_tok,
                                plain_ms, plain_ms_est);
                } else {
                  std::snprintf(rate_buf, sizeof(rate_buf), "best %.1f ms/tok vs plain %.1f ms/tok", best_ms_tok,
                                plain_ms);
                }
                const bool has_unrestored =
                    std::any_of(drafted.begin(), drafted.end(), [](const Drafted& d) { return !d.restored; });
                if (user_named_drafter) {
                  log::warn("flyx: drafter %s is slower than plain decoding while offloading weights (%s); "
                            "keeping it as named (pass --drafter none for faster decoding)",
                            drafter_.c_str(), rate_buf);
                } else if (!settled && (next_opens() || has_unrestored)) {
                  const std::string prev = drafter_;
                  offload_slow_drafters.push_back(prev);
                  log::info("flyx: drafter %s is slower than plain decoding while offloading weights (%s); "
                            "trying next recommended drafter",
                            prev.c_str(), rate_buf);
                  tear_down();
                  std::string why;
                  if (advance(&why)) {
                    restarted_from_drafter = true;
                  } else {
                    *err = why.empty() ? "failed to restore recommended drafter descriptor" : why;
                    return false;
                  }
                } else {
                  const std::string prev = drafter_;
                  log::info("flyx: disabling drafter %s while offloading weights (%s)", prev.c_str(), rate_buf);
                  tear_down();
                  std::vector<LoadAdjustment> kept = load_adjustments_;
                  std::erase_if(kept, [](const LoadAdjustment& a) {
                    return a.kind == "draft_weights" || a.kind == "lookup";
                  });
                  std::string why;
                  if (!draft_with("none", req_dw, kept, &why)) {
                    *err = why.empty() ? "failed to open plain model descriptor while disabling slow drafter" : why;
                    return false;
                  }
                  opt_.lookup = req_lookup;
                  lookup_max_width_ = req_lookup_max_width;
                  drafter_named = false;
                  settled = true;
                  upsert_adj("drafter", prev, "none",
                             "Speculative drafter (" + prev + ") disabled while offloading weights (" + rate_buf +
                                 ")");
                  restart_fit(/*drafter_changed=*/true);
                  restarted_from_drafter = true;
                }
              } else if (!user_named_drafter && ev.dropped_any) {
                // Keep only rounds not proven slower than plain decoding at the current split; free dropped plans
                // and update adaptive plans and drafter_ to match the surviving rounds.
                std::vector<int> kept_widths, kept_drafters, kept_trunks;
                std::vector<bool> kept_trees, kept_timed;
                std::vector<flyx_plan*> kept_rounds;
                std::vector<double> kept_ms, kept_se, kept_ms_per_tok;
                for (size_t i = 0; i < plans_.rounds.size(); ++i) {
                  if (ev.keep_round[i]) {
                    kept_widths.push_back(plans_.widths[i]);
                    kept_drafters.push_back(plans_.drafters[i]);
                    kept_trees.push_back(plans_.drafter_trees[i]);
                    kept_rounds.push_back(plans_.rounds[i]);
                    kept_ms.push_back(round_ms_[i]);
                    kept_se.push_back(i < round_ms_se_.size() ? round_ms_se_[i] : 0.0);
                    kept_timed.push_back(round_timed_[i]);
                    kept_ms_per_tok.push_back(i < round_ms_per_token_.size() ? round_ms_per_token_[i] : 0.0);
                    kept_trunks.push_back(round_trunks_[i]);
                  } else if (plans_.rounds[i]) {
                    api_->plan_free(plans_.rounds[i]);
                  }
                }
                plans_.widths = std::move(kept_widths);
                plans_.drafters = std::move(kept_drafters);
                plans_.drafter_trees = std::move(kept_trees);
                plans_.rounds = std::move(kept_rounds);
                round_ms_ = std::move(kept_ms);
                round_ms_se_ = std::move(kept_se);
                round_timed_ = std::move(kept_timed);
                round_ms_per_token_ = std::move(kept_ms_per_tok);
                round_trunks_ = std::move(kept_trunks);
                round_tokens_.resize(plans_.widths.size());

                // Update per-drafter adaptive plans so no pruned width remains reachable through adaptive execution.
                for (int d = 0; d < model_->drafters(); ++d) {
                  const size_t ud = size_t(d);
                  if (ud >= plans_.adaptive.size() || !plans_.adaptive[ud]) continue;
                  std::vector<int> filtered;
                  if (ud < plans_.adaptive_checkpoints.size()) {
                    for (int cp : plans_.adaptive_checkpoints[ud]) {
                      bool found = false;
                      for (size_t i = 0; i < plans_.widths.size(); ++i)
                        if (plans_.drafters[i] == d && !plans_.drafter_trees[i] && plans_.widths[i] == cp) {
                          found = true;
                          break;
                        }
                      if (found) filtered.push_back(cp);
                    }
                  }
                  if (ud < plans_.adaptive_checkpoints.size() && filtered == plans_.adaptive_checkpoints[ud]) continue;
                  api_->plan_free(plans_.adaptive[ud]);
                  plans_.adaptive[ud] = nullptr;
                  if (ud < plans_.adaptive_checkpoints.size()) plans_.adaptive_checkpoints[ud].clear();
                  if (filtered.size() >= 2 && filtered.size() <= FLYX_MAX_STOP_BUCKETS) {
                    auto rnd = model_->round_program(filtered.back(), d, false);
                    flyx_program rp{FLYX_PHASE_ROUND,
                                    filtered.back(),
                                    filtered.back() + 1,
                                    static_cast<int32_t>(rnd.size()),
                                    rnd.data(),
                                    static_cast<int32_t>(filtered.size()),
                                    filtered.data(),
                                    model_->draft_steps_cheap(d) ? 1 : 0};
                    flyx_plan* plan = nullptr;
                    if (api_->lower(bm_, &rp, &plan) == 0 && plan) {
                      plans_.adaptive[ud] = plan;
                      if (ud < plans_.adaptive_checkpoints.size())
                        plans_.adaptive_checkpoints[ud] = std::move(filtered);
                    }
                  }
                }

                costs_chosen_ = plans_.widths.size() > 1 || !plans_.given.empty();
                std::vector<int> narrower(plans_.widths.size(), -1);
                for (size_t i = 0; i < plans_.widths.size(); ++i) {
                  const int d = plans_.drafters[i];
                  if (d < 0 || plans_.drafter_trees[i]) continue;
                  for (size_t j = 0; j < plans_.widths.size(); ++j)
                    if (plans_.drafters[j] == d && !plans_.drafter_trees[j] && plans_.widths[j] < plans_.widths[i] &&
                        (narrower[i] < 0 || plans_.widths[j] > plans_.widths[size_t(narrower[i])]))
                      narrower[i] = int(j);
                }
                round_costs_.reset(round_ms_, &round_ms_per_token_, round_ms_at_, &narrower);

                const std::string prev_drafter = drafter_;
                drafter_.clear();
                for (int d = 0; d < model_->drafters(); ++d) {
                  if (ev.widest_kept_per_drafter[size_t(d)] > 0)
                    drafter_ += (drafter_.empty() ? "" : "+") + std::string(model_->drafter_name(d));
                }
                if (drafter_.empty()) drafter_ = "none";
                if (drafter_ != prev_drafter) {
                  for (const auto& a : load_adjustments_)
                    if (a.kind == "drafter") prev_drafter_adj_before_prune = a;
                  pruned_drafter_adj_this_pass = true;
                  log::info("flyx: pruned slow offloaded drafter(s): %s -> %s", prev_drafter.c_str(), drafter_.c_str());
                  upsert_adj("drafter", prev_drafter, drafter_,
                             "Dropped offloaded drafter(s) slower than plain decoding; keeping " + drafter_);
                } else {
                  std::string caps;
                  for (int d = 0; d < model_->drafters(); ++d) {
                    if (ev.widest_kept_per_drafter[size_t(d)] > 0)
                      caps += (caps.empty() ? "" : ", ") + std::string(model_->drafter_name(d)) + " <= " +
                              std::to_string(ev.widest_kept_per_drafter[size_t(d)]);
                  }
                  log::info("flyx: capped offloaded draft widths to rounds faster than plain decoding (%s)",
                            caps.c_str());
                }
              } else if (user_named_drafter && ev.dropped_any) {
                std::string caps;
                for (int d = 0; d < model_->drafters(); ++d) {
                  if (ev.widest_kept_per_drafter[size_t(d)] > 0)
                    caps += (caps.empty() ? "" : ", ") + std::string(model_->drafter_name(d)) + " <= " +
                            std::to_string(ev.widest_kept_per_drafter[size_t(d)]);
                }
                log::warn("flyx: some draft rounds of %s are slower than plain decoding while offloading weights "
                          "(fastest surviving: %s); keeping all of its widths as named",
                          drafter_.c_str(), caps.empty() ? "none" : caps.c_str());
              }
            }
          }
          if (restarted_from_drafter) continue;

          // Evaluate prompt lookup under weight offload: wide lookup rounds allocate up to FLYX_MAX_ROWS gather
          // buffers (displacing resident experts) and activate far more cold experts per round than plain decoding.
          const std::string cur_lookup_key =
              drafter_ + "|lookup=" + (opt_.lookup ? std::to_string(lookup_max_width_) : "off");
          if (!plans_.given.empty() &&
              std::find(offload_lookup_checked.begin(), offload_lookup_checked.end(), cur_lookup_key) ==
                  offload_lookup_checked.end()) {
            offload_lookup_checked.push_back(cur_lookup_key);
            auto restore_pruned_drafter_adj = [&] {
              if (!pruned_drafter_adj_this_pass) return;
              std::erase_if(load_adjustments_, [](const LoadAdjustment& a) { return a.kind == "drafter"; });
              if (prev_drafter_adj_before_prune) load_adjustments_.push_back(*prev_drafter_adj_before_prune);
            };
            // Lookup refits that reclaim VRAM call tear_down() + restart_fit(): price drafter-free reopens with the
            // dry-run fresh-target curve (mode 1) and drafter-retaining reopens with the dry-run fresh-full curve (mode 2).
            const ReclaimPricing lookup_pricing =
                model_->drafters() == 0 ? ReclaimPricing::kFreshTargetOnly : ReclaimPricing::kFreshFull;
            const int no_lookup_rows = needed_gather_rows(*model_, false, 0);
            int no_lookup_exp = resident_experts, no_lookup_lay = resident_layers;
            const double plain_ms_no_lookup = estimate_reclaimed_plain(*model_, target_fp, no_lookup_rows, {-1, 0},
                                                                       lookup_pricing, &no_lookup_exp, &no_lookup_lay);
            std::vector<double> plain_ms_at_cap(plans_.given_widths.size(), plain_ms);
            std::vector<int> cap_exp(plans_.given_widths.size(), resident_experts);
            std::vector<int> cap_lay(plans_.given_widths.size(), resident_layers);
            for (size_t k = 0; k < plans_.given_widths.size(); ++k) {
              const int w = plans_.given_widths[k];
              if (w > 0 && w <= FLYX_MAX_ROWS - 1) {
                const int rows = needed_gather_rows(*model_, true, w);
                plain_ms_at_cap[k] = estimate_reclaimed_plain(*model_, target_fp, rows, planned_lookup_counts(true, w),
                                                              lookup_pricing, &cap_exp[k], &cap_lay[k]);
              }
            }
            const spec::OffloadLookupEval lev =
                spec::evaluate_offload_lookup(plans_.given_widths, lookup_ms_, lookup_ms_se_, lookup_timed_, plain_ms,
                                              plain_se, true, plain_ms_no_lookup, plain_ms_at_cap);
            const bool user_requested_lookup = opt_.lookup_given && opt_.lookup;
            if (!lev.keep_any) {
              char rate_buf[192];
              if (plain_ms_no_lookup + 1e-6 < plain_ms) {
                std::snprintf(rate_buf, sizeof(rate_buf),
                              "best hit %.1f ms/tok (blended %.1f ms/tok) vs plain %.1f ms/tok "
                              "(est. %.1f ms/tok without lookup)",
                              lev.best_hit_ms_per_tok, lev.best_blended_ms_per_tok, plain_ms, plain_ms_no_lookup);
              } else {
                std::snprintf(rate_buf, sizeof(rate_buf), "best hit %.1f ms/tok vs plain %.1f ms/tok",
                              lev.best_hit_ms_per_tok, plain_ms);
              }
              if (user_requested_lookup) {
                log::warn("flyx: prompt lookup is slower than plain decoding while offloading weights (%s); "
                          "keeping it as requested (pass --no-lookup for faster decoding)",
                          rate_buf);
              } else {
                log::info("flyx: disabling prompt lookup while offloading weights (%s)", rate_buf);
                opt_.lookup = false;
                lookup_max_width_ = 0;
                const bool reclaims_vram = no_lookup_exp > resident_experts || no_lookup_lay > resident_layers ||
                                           (cur_est.gather_row_bytes > 0 && no_lookup_rows < cur_gather_rows);
                if (reclaims_vram) restore_pruned_drafter_adj();
                for (auto& a : load_adjustments_) {
                  if (a.kind == "drafter") {
                    const std::string from = "running with prompt lookup";
                    if (const size_t pos = a.detail.find(from); pos != std::string::npos)
                      a.detail.replace(pos, from.size(), "running plain decoding");
                  }
                }
                upsert_adj("lookup", "on", "off",
                           "Prompt lookup disabled while offloading weights (" + std::string(rate_buf) + ")");
                if (reclaims_vram) {
                  save_pending_room();
                  init_room_cache();
                  tear_down();
                  restart_fit();
                  continue;
                }
                for (flyx_plan* p : plans_.given)
                  if (p) api_->plan_free(p);
                plans_.given.clear();
                plans_.given_widths.clear();
                lookup_ms_.clear();
                lookup_ms_se_.clear();
                lookup_timed_.clear();
                costs_chosen_ = plans_.widths.size() > 1;
                lookup_costs_.reset(lookup_ms_, nullptr, round_ms_at_, nullptr);
              }
            } else if (lev.dropped_any && !user_requested_lookup) {
              int prev_max_narrow = 0;
              for (int w : plans_.given_widths)
                if (w <= FLYX_MAX_ROWS - 1) prev_max_narrow = std::max(prev_max_narrow, w);
              const int cap_rows = needed_gather_rows(*model_, true, lev.max_narrow_width);
              bool cap_reclaims_weights = false;
              for (size_t k = 0; k < plans_.given_widths.size(); ++k) {
                if (plans_.given_widths[k] == lev.max_narrow_width) {
                  cap_reclaims_weights = cap_exp[k] > resident_experts || cap_lay[k] > resident_layers;
                  break;
                }
              }
              const bool reclaims_vram =
                  lev.max_narrow_width < prev_max_narrow &&
                  (cap_reclaims_weights || (cur_est.gather_row_bytes > 0 && cap_rows < cur_gather_rows));
              if (reclaims_vram) {
                log::info("flyx: capping prompt lookup width from %d to %d while offloading weights to reclaim "
                          "gather-buffer VRAM",
                          prev_max_narrow, lev.max_narrow_width);
                lookup_max_width_ = lev.max_narrow_width;
                upsert_adj("lookup", "on", "max " + std::to_string(lev.max_narrow_width),
                           "Prompt lookup capped to width " + std::to_string(lev.max_narrow_width) +
                               " while offloading weights");
                restore_pruned_drafter_adj();
                save_pending_room();
                init_room_cache();
                tear_down();
                restart_fit();
                continue;
              }
              // Prune slow lookup widths in-place without reopening.
              if (lev.max_narrow_width < prev_max_narrow) {
                lookup_max_width_ = lev.max_narrow_width;
                upsert_adj("lookup", "on", "max " + std::to_string(lev.max_narrow_width),
                           "Prompt lookup capped to width " + std::to_string(lev.max_narrow_width) +
                               " while offloading weights");
              }
              std::vector<int> kept_gw;
              std::vector<flyx_plan*> kept_gp;
              std::vector<double> kept_lms, kept_lse;
              std::vector<bool> kept_lt;
              for (size_t k = 0; k < plans_.given.size(); ++k) {
                if (lev.keep_width[k]) {
                  kept_gw.push_back(plans_.given_widths[k]);
                  kept_gp.push_back(plans_.given[k]);
                  kept_lms.push_back(lookup_ms_[k]);
                  kept_lse.push_back(k < lookup_ms_se_.size() ? lookup_ms_se_[k] : 0.0);
                  kept_lt.push_back(k < lookup_timed_.size() ? lookup_timed_[k] : false);
                } else if (plans_.given[k]) {
                  api_->plan_free(plans_.given[k]);
                }
              }
              plans_.given_widths = std::move(kept_gw);
              plans_.given = std::move(kept_gp);
              lookup_ms_ = std::move(kept_lms);
              lookup_ms_se_ = std::move(kept_lse);
              lookup_timed_ = std::move(kept_lt);
              std::vector<int> lookup_narrower(lookup_ms_.size(), -1);
              for (size_t k = 1; k < lookup_narrower.size(); ++k) lookup_narrower[k] = int(k - 1);
              lookup_costs_.reset(lookup_ms_, nullptr, round_ms_at_, &lookup_narrower);
              log::info("flyx: capped offloaded prompt lookup width to <= %d",
                        plans_.given_widths.empty() ? 0 : plans_.given_widths.back());
            } else if (lev.dropped_any && user_requested_lookup) {
              log::warn("flyx: wide prompt lookup rounds (> %d) are slower than plain decoding while offloading "
                        "weights; keeping all lookup widths as requested (pass --no-lookup for faster decoding)",
                        lev.max_narrow_width);
            }
          }
        }
      }
    }
    // A kept MTP that loaded stays: its context and layers are not weighed against none's (no list to choose from),
    // as a drafter the caller names is not.
    if (ok && mtp_kept && !settled) settled = true;
    if (ok && !settled) {
      // Streamed: the fit, not the caller (--gpu-layers), left some of the target's layers in RAM.
      const int layers =
          caps_layers < 0 && resident_layers >= 0 && resident_layers < fit_dense_layers ? resident_layers : INT_MAX;
      if (restoring) {  // the best loaded again: reported as it loaded now
        for (Drafted& d : drafted)
          if (d.drafter == opt_.drafter) {
            d.ctx = opt_.max_ctx;
            d.layers = layers;
            d.lookup = opt_.lookup;
            d.lookup_max_width = lookup_max_width_;
          }
      } else {
        bool best = true;  // past every drafter loaded before: a longer context, or as long with more layers on the GPU
        for (const Drafted& d : drafted)
          best = best && (opt_.max_ctx > d.ctx || (opt_.max_ctx == d.ctx && layers > d.layers));
        std::vector<LoadAdjustment> adjustments = load_adjustments_;
        std::erase_if(adjustments, cost_fit_own);  // a load again fits its cost anew
        drafted.push_back({opt_.drafter, opt_.max_ctx, layers, cur_dw, adjustments, vdev, opt_.vision_device,
                           ple_placement, opt_.lookup, lookup_max_width_});
        // Memory cut the context: the GPU (--kv-gpu caps its part only where the K/V past it went to host memory, else
        // all of it is there), or host memory unless --kv-gpu and --kv-ram both fixed their parts of the K/V (else a
        // smaller drafter leaves the GPU room for more of it, or host memory more beside the weights the fit moved).
        const bool cut =
            opt_.max_ctx < asked_ctx &&
            ((budget_.ctx_limit == plan::CtxLimit::kGpu &&
              (opt_.kv_gpu < 0 || budget_.layout.device_positions >= opt_.max_ctx)) ||
             (budget_.ctx_limit == plan::CtxLimit::kHost &&
              !(opt_.kv_gpu >= 0 && opt_.kv_ram > 0 && budget_.layout.device_positions >= opt_.kv_gpu)));
        const bool last = !(cut || layers != INT_MAX) || !next_opens();
        if (!(last && best)) {
          tear_down();
          std::string why;
          if (!advance(&why)) {
            *err = why.empty() ? "failed to restore recommended drafter descriptor" : why;
            return false;
          }
          continue;
        }
      }
      settled = true;
    }
    if (ok && a_list && opt_.drafter != first_drafter && opt_.drafter != "none") {
      // "dflash2 91136", or "dspine 262144 (57 layers on the GPU)" where the fit streamed the rest.
      const auto on_gpu = [](int layers) {
        if (layers == INT_MAX) return std::string();
        return " (" + std::to_string(layers) + (layers == 1 ? " layer" : " layers") + " on the GPU)";
      };
      std::string others;
      int layers = INT_MAX;
      bool by_layers = false;  // another got as long a context: the layers on the GPU chose
      for (const Drafted& d : drafted)
        if (d.drafter != opt_.drafter) {  // one loaded again before this one (restored) did not load then
          others += (others.empty() ? "" : ", ") + d.drafter + " " + std::to_string(d.ctx) + on_gpu(d.layers) +
                    (d.restored ? ", not loading again" : "");
          by_layers = by_layers || (d.ctx == opt_.max_ctx && !d.restored);
        } else {
          layers = d.layers;
        }
      for (const std::string& slow : offload_slow_drafters)
        if (slow != opt_.drafter)
          others += (others.empty() ? "" : ", ") + slow + " slower while offloading";
      upsert_adj("drafter", first_drafter, opt_.drafter,
                 "Drafter " + opt_.drafter + " for the longest context" +
                     (by_layers ? " with the most target layers on the GPU" : "") + " (" +
                     std::to_string(opt_.max_ctx) + " tokens" + on_gpu(layers) + "; " +
                     (others.empty() ? first_drafter + " does not load" : others) +
                     "): the model file's recommended drafters, in order");
    }
    if (ok) {
      loaded_tiers = attempt_tiers;
      opened_options = oo;
      opened_options.options = opened_backend_opts.c_str();
      break;
    }

    if (!retry_prefill && !reopen && !refit && (!opt_.elastic_load || !oom)) {
      if (probe == Probe::plain && drafter_model) model_ = std::move(drafter_model);
      // A drafter of the file's list the backend refuses where another loaded with the same options: its own refusal
      // (a drafter it does not run), passed over.  Before any loaded, the options may be what it refuses: the error.
      // Not where the device's context failed: no other drafter loads on it either.
      std::string lost;
      if (!settled && (!drafted.empty() || !offload_slow_drafters.empty()) && !device_failed(&lost)) {
        const std::string passed = opt_.drafter;
        tear_down();
        std::string why;
        if (advance(&why)) {
          log::warn("flyx: the model file's drafter %s does not load (%s); retrying with %s", passed.c_str(),
                    attempt_err.c_str(), opt_.drafter.c_str());
          continue;
        }
        *err = why.empty() ? attempt_err : why;
        return false;
      }
      *err = attempt_err;
      return false;
    }
    const uint64_t shortfall = measured_shortfall ? measured_shortfall : budget_.ctx_need_more;
    if (bm_ && opened && !session_host_least) {
      const int least_ctx = opt_.ctx_max     ? plan::kLeastCtx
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
    if (refit) {
      // A cold pass-compute probe runs open()/lower_and_time() (loading decode/runtime modules X that a warm load also
      // pays before plan_memory()) plus prefill() (lazily loading prefill modules Y that a warm load pays out of
      // device_reserve() on its first prompt).  Across tear_down(), both X and Y persist in the CUDA context:
      //   - fit_before_open() sees free = F0 - X - Y, vs F0 on a warm load -> credit X + Y (refit_vram_paid_).
      //   - plan_memory() / scratch_keep_ see free = F0 - X - Y - W, vs F0 - X - W on a warm load -> credit only Y
      //     (measure_vram_paid_, measured across the probe's prefill calls and clamped to X + Y and cap).
      // Both stages then budget identical room and leave identical post-prefill headroom as a warm load.
      if (compute_refit && !refit_vram_paid_ && !measure_vram_paid_) {
        uint64_t after_free = 0, after_total = 0;
        query_vram(&after_free, &after_total);
        if (attempt_free > after_free && after_total > 0) {
          const uint64_t total_drop = attempt_free - after_free;
          const uint64_t base = plan::effective_device_reserve(after_total, gpu_paged, opt_.vram_reserve, vram_floor);
          const uint64_t cap = std::min<uint64_t>(base / 2, kRefitVramCreditCapBytes);
          refit_vram_paid_ = std::min(total_drop, cap);
          measure_vram_paid_ = std::min({probe_prefill_delta, total_drop, cap});
          if (opt_.verbose) {
            log::info("flyx: pass-compute refit VRAM credit: %.1f MiB pre-open, %.1f MiB post-open (observed %.1f / %.1f MiB)",
                      double(refit_vram_paid_) / double(1ull << 20), double(measure_vram_paid_) / double(1ull << 20),
                      double(total_drop) / double(1ull << 20), double(probe_prefill_delta) / double(1ull << 20));
          }
        }
      }
      prefill_cap_ = 0;
      passes_before_cut = 0;
      erase_adj("prefill_chunk");
      restart_fit();
      continue;
    }
    retry_wide_rows = 0;
    // The device refused the drafter's load on the mapped path the estimate alone gave (its weights, plans or a session
    // the GPU limits; not host memory's context): plain decoding's own load decides (doubt_mapped_path), before any
    // other step down.
    if (!host_ctx_oom && doubt_mapped_path(attempt_err)) continue;
    if (!host_ctx_oom && ple && ple_placement == FLYX_PLE_AUTO && oo.ple_placement == FLYX_PLE_GPU) {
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
    // Moving weights from GPU to host RAM cannot reduce net host RAM usage when host memory capped the context.
    const auto fits = [&] {
      return !host_ctx_oom && have_est && total_vram && fit_weights(est, free_vram, total_vram, true, shortfall);
    };
    bool fitted = step_down(/*comfort_only=*/false, have_est ? &est : nullptr, free_vram, total_vram);
    // The least passes measured short (to_least), or the session shortfall exceeds everything shrinking prefill down to
    // kElasticMinPrefill could free: jump straight to the least passes with a smaller split instead of halving prefill
    // across multiple opens.
    const uint64_t max_prefill_savings =
        have_est && prefill_chunk_ > kElasticMinPrefill && (est.session_bytes || host_ctx_oom)
            ? uint64_t(prefill_chunk_ - kElasticMinPrefill) *
                  (host_ctx_oom ? est.prefill_row_bytes : est.prefill_row_bytes + est.session_row_bytes)
            : (host_ctx_oom ? 0 : UINT64_MAX);
    const bool prefill_insufficient = opened && lowered && shortfall > max_prefill_savings;
    if (!fitted && opened && (to_least || prefill_insufficient)) {
      const auto adjustments = load_adjustments_;
      const int cap = prefill_cap_, before_cut = passes_before_cut;
      fitted = smaller_prefill(/*least=*/true) && fits();
      if (!fitted) load_adjustments_ = adjustments, prefill_cap_ = cap, passes_before_cut = before_cut;
    }
    if (!fitted && host_ctx_oom && opened && !prefill_insufficient) fitted = smaller_prefill(/*least=*/true);
    if (!fitted) fitted = (!prefill_insufficient && !host_ctx_oom && opened && smaller_prefill()) || fits();
    // Plain decoding's own load first: the target alone, from the split it was held to.
    if (!fitted && kept_split_for_drafter && probe == Probe::none && !plain_probe_experts)
      fitted = begin_plain_probe();
    if (!fitted && kept_split_for_drafter && plain_experts &&
        restart_mapped(probe == Probe::plain ? std::string("where plain decoding does not load either")
                                             : split_name(plain_experts->experts) + ", which leaves it no room"))
      continue;
    if (!fitted) {
      if (probe == Probe::plain && drafter_model) model_ = std::move(drafter_model);
      // The file's next drafter before the error (#114), from the fit's start (advance).
      if (!settled && advance()) {
        log::warn("flyx: tight VRAM during load (%s); retrying with the model file's drafter %s", attempt_err.c_str(),
                  opt_.drafter.c_str());
        continue;
      }
      // Where host memory, not the GPU, stopped the fit (fitter.host_limited(): splits the GPU holds, none that host
      // memory takes), the error leads with it, naming the split it stopped with its own bytes; the last attempt's
      // own shortfall follows (an open of weights the fit could not lower: Flash-Next UD-IQ1_S at --ctx 1048576 on a
      // 16 GB GPU with 11.6 GiB of host room said only "Not enough VRAM while loading weights (16.61 GB GPU)" first).
      *err = fitter.host_limited() ? "Not enough host memory for " + std::to_string(initial_max_ctx) +
                                         "-token context: " + host_short_note() + ". The last attempt: " + attempt_err
                                   : attempt_err;
      if (kept_for_drafter)
        *err += " Beside --drafter " + opt_.drafter + ", prefill passes stay " + std::to_string(prefill_chunk_) +
                " rows: shorter ones could make its tokens differ from plain decoding's.";
      if ((kept_split_for_drafter && plain_experts) || probe == Probe::plain)  // plain decoding's own load failed too
        *err += split_for_drafter(-1);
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

  // The room a refit measured, for the next load of this configuration (dense loads; mapped experts take theirs back in
  // place on the same open).
  // The cache's record: where this load fit again (a refit, a context traded), the most it measured; where it took a
  // record, raise immediately or lower only when no external VRAM free occurred and the drop is at least one resident
  // layer, so stale excess heals without oscillating across adjacent splits.  Records measured under earlier drafters
  // of this load are persisted under their own keys as well.
  const auto keep_final = compute_room_write();
  for (const auto& [k, v] : pending_room_writes) {
    if (k == room_key && keep_final) continue;
    write_session_room(room_dir, k, v);
  }
  if (keep_final) {
    const bool fitted_again = refitted || room_kept > session_extra;
    write_session_room(room_dir, room_key, *keep_final);
    if (room_cached && !fitted_again)
      log::info("flyx: the session room kept for this configuration %s to %s, as measured on this open",
                *keep_final < *room_cached ? "lowered" : "raised", gb(*keep_final).c_str());
  }

  // Record effective active drafter weight precision directly from the backend (ABI 48).
  if (drafter_ != "none" && api_->draft_weights) {
    if (const char* dw = api_->draft_weights(bm_); dw && *dw) active_draft_weights_ = dw;
  }

  if (opt_.verbose && has_vision()) log::info("flyx: vision encoder loaded");
  if (!layer_major_passes(err)) return false;
  full_session_.layout = budget_.layout;
  full_session_.sizing_epoch = ++session_bill_epoch_;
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
  host.host_keep_profile = host_keep_profile_;
  if (opt_.kv_ram == 0) host.pageable_host = true;
  const os::HostMemory host_now = os::host_memory();
  host_ledger_.set_budget(opt_.kv_ram == 0 ? plan::host_budget(host, host_now) : budget_.host_budget);
  // Unmapped host allocations (checkpoints, pageable KV, host copies, SnapshotStore) cannot reuse a warm
  // cuMemCreate(HOST) driver pool; bound them separately by pageable host room.
  host_pageable_budget_ =
      opt_.kv_ram == 0 ? host_ledger_.budget() : std::min(host_ledger_.budget(), budget_.host_pageable_budget);
  if (full_session_.size.host_mapped > full_session_.size.host ||
      (ledger_.budget() && full_session_.size.device > budget_.sessions_room)) {
    *err = "backend session bill exceeds the planned device or mapped-host budget";
    return false;
  }
  const uint64_t full_unmapped = full_session_.size.host - full_session_.size.host_mapped;
  if (full_session_.size.host > host_room() || full_unmapped > host_pageable_room()) {
    const uint64_t left = full_session_.size.host > host_room() ? host_room() : host_pageable_room();
    *err = "not enough host memory for the session's K/V and checkpoints (" + gb(full_session_.size.host) + ", " +
           gb(left) + " left" +
           (resident_experts >= 0 || resident_layers >= 0 ? " beside the weights the GPU leaves there)" : ")");
    return false;
  }
  // A record of plain decoding's load was taken before this open, by the device's probe and the page-locked memory then:
  // checked again at what the open measured (memory another program took or let go of in between), before any session
  // or request plan.  Where it no longer holds, the load fails as one that took the record (load(): the record goes and
  // the target loads alone first).
  if (plain_load.cached) {
    std::string why;
    if (!plain_record_holds_open(plain_load, &why)) {
      *err = "the record no longer holds at this open (" + why + ")";
      return false;
    }
    if (opt_.verbose) log::info("flyx: the record of plain decoding's load holds at this open (%s)", why.c_str());
  }
  wanted_ctx_ = asked_ctx;
  if (budget_.layout.device_positions < opt_.max_ctx ||
      (budget_.layout.copy_host > 0 && full_session_.size.copies > 0)) {
    measure_link_rate();
  }
  loaded_open_ = make_open_options(*model_);
  loaded_open_text_ = clean_backend_opts;
  loaded_open_.options = nullptr;
  setup_request_plans(loaded_tiers, resident_experts, fit_experts, plan_switch, make_open_options(*model_),
                      opened_options, session_limit);
  {
    double load_streamed_bytes = 0;
    flyx_load_estimate now{};
    bool have_now = false;
    if (api_->estimate_load && ((!pass_compute.empty()) || resident_layers >= 0)) {
      uint64_t free = 0, total = 0;
      query_vram(&free, &total);
      have_now = query_estimate(free, total, &now) && !now.cpu_experts;
      if (have_now && resident_layers >= 0 && now.dense_layers > resident_layers) {
        if (now.offload_stream_bytes > 0) {
          load_streamed_bytes = double(now.offload_stream_bytes);
        } else {
          auto every = make_open_options(*model_);
          every.gpu_layers_plus_one = flyx_encode_cap(now.dense_layers);
          flyx_load_estimate all{};
          if (api_->estimate_load(&model_->desc(), &every, free, total, &all) == 0) {
            const uint64_t off = now.offload_pinned_bytes + now.offload_pageable_bytes;
            load_streamed_bytes = double(off - std::min(off, all.offload_pinned_bytes + all.offload_pageable_bytes));
          }
        }
      }
    }
    {
      std::lock_guard<std::mutex> plan_lock(plan_mu_);
      dyn_.streamed_bytes = load_streamed_bytes;
    }
    std::lock_guard<std::mutex> lock(pass_compute_mu_);
    pass_compute_from_cache_ = false;
    pass_compute_cache_dir_.clear();
    pass_compute_cache_key_.clear();
    pass_compute_cached_.points.clear();
    pass_compute_shape_ = {};
    pass_compute_experts_ = 0;
    pass_compute_streamed_bytes_ = 0;
    pass_compute_rate_ = plan::kDefaultLinkBytesPerMs;
    pass_compute_stale_streak_ = 0;
    pass_compute_stale_dir_ = 0;
    if (pass_compute_loaded_from_disk && !room_dir.empty() && !pass_compute_key.empty() && !pass_compute.empty() &&
        have_now) {
      pass_compute_shape_ = joint_shape(*model_, now, budget_.layout.method, budget_.layout.method_arg,
                                       opt_.kv == FLYX_KV_FP8, opened_options.options);
      pass_compute_experts_ = resident_experts >= 0 ? resident_experts : now.experts_per_layer;
      pass_compute_streamed_bytes_ = load_streamed_bytes;
      pass_compute_rate_ = link_bytes_per_ms_ > 0 ? link_bytes_per_ms_ : plan::kDefaultLinkBytesPerMs;
      pass_compute_cache_dir_ = room_dir;
      pass_compute_cache_key_ = pass_compute_key;
      pass_compute_cached_ = pass_compute;
      pass_compute_from_cache_ = true;
    }
  }
  if (opt_.verbose)
    log::info("flyx: prefill passes of %d rows, %.1f MiB shared workspace", prefill_chunk_,
              double(budget_.workspace.bytes()) / (1 << 20));
  log_memory_plan(asked_ctx);
  if (!load_adjustments_.empty()) {
    log::warn("flyx: adjusted load for available VRAM:");
    for (const LoadAdjustment& a : load_adjustments_) log::warn("flyx:   - %s", a.detail.c_str());
    const std::string dw_tag = active_draft_weights_.empty() ? "" : (" (" + active_draft_weights_ + ")");
    const std::string lookup_tag = !opt_.speculative || !opt_.lookup
                                       ? "off"
                                       : (lookup_max_width_ > 0 ? "max " + std::to_string(lookup_max_width_) : "on");
    log::warn("flyx: active config: drafter=%s%s, lookup=%s, vision=%s, context=%d", drafter_.c_str(), dw_tag.c_str(),
              lookup_tag.c_str(), has_vision() ? opt_.vision_device.c_str() : "off", opt_.max_ctx);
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
    ps.prefill_chunk = prefill_chunk_;
    ps.prefill_align = prefill_align_;
    ps.max_ctx = opt_.max_ctx;
    ps.resident_experts = resident_experts;
    ps.has_drafter = model_->drafters() > 0 && opt_.speculative;
    ps.kv_fp8 = opt_.kv == FLYX_KV_FP8;
    ps.cuda_storage = backend_name_ == "cuda";
    ps.compact_hosted_copies = interfaces::backend_opt_get(clean_backend_opts, "strata_compact") == "1" &&
                               interfaces::backend_opt_get(clean_backend_opts, "strata_scan") != "cores";
    const std::string user_switch = interfaces::backend_opt_get(initial_backend_opts, "strata_from");
    if (budget_.layout.method == FLYX_KV_AUTO && opt_.kv_gpu < 0 && opt_.kv_ram != 0 && device_.mem_total &&
        (user_switch.empty() || user_switch == "-1")) {
      ps.auto_switch_room = device_.mem_free - std::min(device_.mem_free, base_device_reserve(device_.mem_total));
      const auto pinned = interfaces::backend_opt_get(clean_backend_opts, "strata_from");
      ps.loaded_switch_pinned = !pinned.empty() && pinned != "-1";
    }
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
      flyx_open_options oo = make_open_options(*m);
      const std::string opts = clean_backend_opts.empty() ? extra : clean_backend_opts + "," + extra;
      oo.options = opts.c_str();
      *out = {};
      return api_->estimate_load(&m->desc(), &oo, device_.mem_free, device_.mem_total, out) == 0;
    };
    plan_shadow_ = std::make_unique<PlanShadow>();
    if (!plan_shadow_->init(ps)) plan_shadow_.reset();
  }
  // A device whose context failed on the way (a step that went on without it: the request plans' residency probe, which
  // turns the plans off) fails the load saying so.  Before, the load reported the model ready, and every request was
  // then refused for memory: memory() answers the failure, so no room was ever counted.
  if (std::string lost; device_failed(&lost)) {
    *err = "the GPU failed during the load: " + lost;
    return false;
  }
  t[6] = os::now_ms();
  if (opt_.verbose)
    log::info("flyx: load %.2f s: file %.2f s (%s), tokenizer and chat template %.2f s, backend library "
              "%.2f s, model %.2f s, backend open %.2f s, plans %.2f s, rounds timed %.2f s, memory %.2f s",
              (t[6] - t[0]) / 1000, (t[1] - t[0]) / 1000, ahead.what().c_str(), (t[2] - t[1]) / 1000,
              (t[3] - t[2]) / 1000, (t[4] - t[3]) / 1000, (t[5] - t[4]) / 1000, lower_ms_ / 1000, timed_ms_ / 1000,
              std::max(0.0, t[6] - t[5] - lower_ms_ - timed_ms_) / 1000);
  if (expert_fit) {
    // The mapped residency moves keep the open's arithmetic and may change the resident count.
    if (opened_expert_fit && resident_experts >= 0) opened_expert_fit->experts = resident_experts;
    *expert_fit = opened_expert_fit;
  }
  return true;
}

std::string Engine::round_name(size_t i) const {
  const int d = plans_.drafters[i];
  const std::string width = std::to_string(plans_.widths[i]);
  if (d >= 0 && plans_.widths[i] == 0) return std::string(model_->drafter_name(d)) + " warm-up";
  return d < 0 ? width : std::string(model_->drafter_name(d)) + (plans_.drafter_trees[i] ? " tree " : " ") + width;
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

void Engine::setup_request_plans(const plan::KvTiers& tiers, int resident_experts, bool fit_experts, bool requested,
                                 const flyx_open_options& estimate, const flyx_open_options& opened, int session_limit) {
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    dyn_ = DynamicPlans{};
    plan_weights_.clear();
  }
  auto off = [&](const char* why) {
    dyn_.off_why = why;
    if (opt_.verbose) log::info("flyx: per-request plans off: %s", why);
  };
  if (!requested) return off("--plan-switch off");
  if (!api_->set_expert_residency || !api_->estimate_load) return off("the backend moves no expert residency");
  if (!fit_experts) return off("--gpu-experts gives the split");
  if (opt_.kv_gpu >= 0 || opt_.kv_copy_gpu >= 0) return off("--kv-gpu or --kv-copy-gpu gives the K/V's placement");
  if (!opt_.elastic_load) return off("the elastic load is off");
  dyn_.open = estimate;
  dyn_.open_text = estimate.options;
  dyn_.open.options = dyn_.open_text.c_str();
  dyn_.estimate_free = device_.mem_free;
  dyn_.estimate_total = device_.mem_total;
  flyx_open_options o = dyn_.open;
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
  dyn_.shape = joint_shape(*model_, est, budget_.layout.method, budget_.layout.method_arg, opt_.kv == FLYX_KV_FP8,
                           opened.options);
  if (dyn_.shape.moe_visits == 0 || dyn_.shape.experts <= 0) return off("no routed experts a round reads");
  dyn_.prefill_fixed_bytes = est.prefill_fixed_bytes;
  dyn_.prefill_row_bytes = est.prefill_row_bytes;
  dyn_.session_row_bytes = est.session_row_bytes;
  dyn_.tiers = tiers;
  dyn_.experts = dyn_.load_experts = resident_experts >= 0 ? resident_experts : est.experts_per_layer;
  dyn_.high = std::min(dyn_.shape.experts, std::max(whole.experts_per_layer, dyn_.experts));
  dyn_.base_rows = prefill_base();
  // As many full-context sessions as the load plans (--sessions N, else kOffloadDefaultSessions, at most what the
  // sessions' room holds), each at the load's placement: admission sizes a new or grown session by it.
  dyn_.planned = session_limit > 0 ? session_limit : kOffloadDefaultSessions;
  auto cap_sessions = [&](uint64_t bytes, uint64_t room) {
    if (bytes) dyn_.planned = int(std::min<uint64_t>(uint64_t(dyn_.planned), room / bytes));
  };
  const auto& one = full_session_.size;
  if (ledger_.budget()) cap_sessions(one.device, budget_.sessions_room);
  cap_sessions(one.host, host_room());
  cap_sessions(one.host - one.host_mapped, host_pageable_budget_);
  // Whether this load's residency moves at all, asked only (-1: nothing moves): a load that maps no expert (every
  // expert resident, the default where the model fits; residency changes off) refuses every move, each one after its
  // session's whole state went to host memory and back (plan_move).
  flyx_residency_cost probe{};
  if (const int rc = api_->set_expert_residency(bm_, -1, &probe); rc != 0)
    return off(rc == 2 ? "the load maps no expert whose residency moves (every expert resident, or residency changes "
                         "off)"
                       : "the backend refused a residency change at load");
  // The load's figures the residency changes are set from (plan_follow_weights), taken before the seed moves anything.
  flyx_memory_info held{};
  api_->memory(bm_, &held);
  dyn_.weights_at_load = held.weights;
  note_weight_bytes(dyn_.experts, held.weights);
  dyn_.lease_at_load = budget_.weights.bytes();
  dyn_.workspace_at_load = budget_.workspace.bytes();
  dyn_.room_at_load = budget_.sessions_room;
  dyn_.host_at_load = host_ledger_.budget();  // --kv-ram 0: the host's spare memory, not budget_.host_budget (0)
  dyn_.host_pageable_at_load = host_pageable_budget_;
  dyn_.widths = opt_.prefill_chunk <= 0 && !layer_major_widened_ && budget_.workspace.bytes() > 0;
  if (!workspace_at_.count(prefill_chunk_)) workspace_at_[prefill_chunk_] = held.workspace;
  plan_refresh_routes();
  // The residency seed's step: past one device piece (flyx_memory_info::granularity) in every expert plane.  A plane's
  // pages move by whole pieces, so a step of fewer experts than a piece holds of the plane an expert takes least of
  // moves none of that plane's pages (Flash-Next's 512 experts a layer: a 2 MiB piece holds several of a plane), and
  // the seed timed a call's fixed cost against no bytes.  1 where the backend reports no granularity or the model no
  // expert planes.
  int seed_step = 1;
  if (const uint64_t stride = expert_plane_stride(*model_); held.granularity > 0 && stride > 0)
    seed_step = int(std::min<uint64_t>(uint64_t(std::max(1, dyn_.shape.experts)), (held.granularity + stride - 1) / stride));
  std::string seed_err;
  if (!plan_seed_link(seed_step, held.granularity, opened, &seed_err)) return off(seed_err.c_str());
  dyn_.on = true;
  if (opt_.verbose) {
    const double rate_gb_s =
        (dyn_.link.bytes_per_ms > 0 ? dyn_.link.bytes_per_ms : plan::kDefaultLinkBytesPerMs) / 1e6;
    log::info("flyx: per-request plans on: %d of %d experts a layer resident, at most %d, link %.1f GB/s%s "
              "(policy: %.0f%% of a request and %.0fx the switch over %d requests); a plan leaves %d full-context "
              "sessions %.2f GB, each %.1f KB more a pass row",
              dyn_.experts, dyn_.shape.experts, dyn_.high, rate_gb_s,
              dyn_.link.bytes_per_ms > 0 ? "" : " fallback", dyn_.policy.min_gain * 100, dyn_.policy.cost_factor,
              dyn_.policy.horizon, dyn_.planned, double(dyn_.planned) * double(one.device) / 1e9,
              dyn_.session_row_bytes / 1e3);
  }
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
  Lease device = ledger_.reserve("session", owner, plan.size.device, err);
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
  return true;
}

namespace {

// Real CUDA sessions always include host checkpoint bytes (FLYX_CHECKPOINTS * ckp_slot_bytes) in flyx_seq_size::host
// even when all K/V positions and copies reside on the GPU. Only sessions with actual host K/V (device-mapped host
// K/V, host-resident positions past device_positions, or host-resident StrataFlux copies) should drive host_keep
// observation and sealing.
bool session_has_host_kv(const plan::SessionPlan& plan) {
  if (plan.size.host == 0) return false;
  const int dev_pos = std::min(plan.layout.device_positions, plan.size.device_positions);
  return plan.size.host_mapped > 0 || (plan.layout.max_ctx > 0 && dev_pos < plan.layout.max_ctx) ||
         (plan.layout.copy_host > 0 && plan.size.copies > 0);
}

}  // namespace

std::optional<os::HostMemory> Engine::begin_host_keep_measure(const plan::SessionPlan& plan) {
  if (!session_has_host_kv(plan) || host_keep_measured_.load(std::memory_order_acquire)) return std::nullopt;
  std::lock_guard<std::mutex> lock(host_keep_mu_);
  // Measure only when this session actually places K/V or copies in host memory and is the sole live host allocation;
  // GPU-only sessions (even with positive host checkpoint bytes) must neither seal host_keep_measured_ nor overwrite
  // the per-machine cached profile.
  if (host_keep_measured_.load(std::memory_order_relaxed) || host_in_use() != plan.size.host) return std::nullopt;
  return os::host_memory();
}

void Engine::observe_session_alloc(const plan::SessionPlan& plan, const os::HostMemory& before) {
  if (!session_has_host_kv(plan)) return;
  const os::HostMemory after = os::host_memory();
  std::lock_guard<std::mutex> lock(host_keep_mu_);
  if (host_keep_measured_.load(std::memory_order_relaxed) || host_in_use() != plan.size.host) return;
  plan::SessionObservation obs;
  const bool changed = plan::observe_first_session(&host_keep_profile_, before, after, plan.size.host,
                                                   plan.size.host_mapped, /*allow_decrease=*/false, 0, 0, &obs);
  if (changed && host_keep_cache_on_)
    plan::write_host_keep(host_keep_dir_, host_keep_key_, host_keep_profile_, host_keep_max_extra_);
  if (changed && opt_.verbose)
    log::info("flyx: host_keep session alloc (%s extra, pin overhead %.2f%%, cgroup_kernel=%d)",
              gb(host_keep_profile_.measured_extra).c_str(),
              double(host_keep_profile_.pin_overhead_ppm) / 10000.0,
              host_keep_profile_.cgroup_kernel_accounted ? 1 : 0);
  host_keep_before_alloc_ = before;
  host_keep_alloc_extra_ = obs.extra;
  host_keep_alloc_ppm_ = obs.pin_overhead_ppm;
  host_keep_planned_host_ = plan.size.host;
  host_keep_planned_mapped_ = plan.size.host_mapped;
  host_keep_session_pending_ = true;
}

void Engine::observe_first_request(uint64_t snapshot_reserved) {
  if (host_keep_measured_.load(std::memory_order_acquire)) return;
  const os::HostMemory after = os::host_memory();
  std::lock_guard<std::mutex> lock(host_keep_mu_);
  if (!host_keep_session_pending_ || host_keep_planned_host_ == 0) return;
  // Bound observation strictly to the first completed request so a long-lived single-session server never
  // ratchets measured_extra upward over subsequent requests; also skip updating if another session or a parked
  // SnapshotStore conversation modified host allocations during the first request.
  host_keep_session_pending_ = false;
  host_keep_measured_.store(true, std::memory_order_release);
  if (host_in_use() != host_keep_planned_host_ || snapshot_reserved > 0) return;
  const uint64_t prev_extra = host_keep_profile_.measured_extra;
  const uint64_t prev_ppm = host_keep_profile_.pin_overhead_ppm;
  const bool prev_cg = host_keep_profile_.cgroup_kernel_accounted;
  const bool changed = plan::observe_first_session(&host_keep_profile_, host_keep_before_alloc_, after,
                                                   host_keep_planned_host_, host_keep_planned_mapped_,
                                                   /*allow_decrease=*/true, host_keep_alloc_extra_,
                                                   host_keep_alloc_ppm_);
  const bool cold_updated = host_keep_cold_ && host_keep_profile_.has_measurement &&
                            (host_keep_profile_.measured_extra != prev_extra ||
                             host_keep_profile_.pin_overhead_ppm != prev_ppm ||
                             host_keep_profile_.cgroup_kernel_accounted != prev_cg);
  host_keep_cold_ = false;
  if (changed || cold_updated) {
    if (host_keep_cache_on_)
      plan::write_host_keep(host_keep_dir_, host_keep_key_, host_keep_profile_, host_keep_max_extra_);
    if (opt_.verbose)
      log::info("flyx: host_keep measured (%s extra, pin overhead %.2f%%, cgroup_kernel=%d)",
                gb(host_keep_profile_.measured_extra).c_str(),
                double(host_keep_profile_.pin_overhead_ppm) / 10000.0,
                host_keep_profile_.cgroup_kernel_accounted ? 1 : 0);
  }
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

std::vector<int32_t> Engine::probe_pass_tokens(int n) const {
  std::vector<int32_t> seed = tok_.encode(
      "In numerical linear algebra, dense matrix multiplication achieves peak throughput when tile "
      "dimensions align with tensor-core warp shapes and shared memory bank layouts. Consider a "
      "sparse mixture-of-experts transformer layer routing each token to k=8 of 128 specialists "
      "across 48 blocks: at batch width 256, 512, or 1024 rows, grouped GEMM launch overhead and "
      "quantization scale unpacking amortize differently across FP4 and BF16 kernels. "
      "Meanwhile, PCIe Gen5 x16 pinned host-to-device DMA sustains roughly 50.6 GB/s, whereas a "
      "Gen4 x8 link delivers closer to 24 GB/s. For a long-context session holding 32,768 tokens "
      "in paged key-value cache slabs, placing hot positions in VRAM while streaming cold weights "
      "requires balancing transfer latency against per-pass compute. "
      "def schedule_passes(tokens: int, width: int, cold_bytes: float, rate_gbps: float) -> float:\n"
      "    passes = (tokens + width - 1) // width\n"
      "    return passes * (cold_bytes / (rate_gbps * 1e6))\n"
      "Historians studying medieval trade routes noted how Venetian merchants reconciled silver "
      "florins, Florentine ledgers, and Baltic amber shipments across seasonal convoys. In "
      "contrast, modern oceanic telemetry buoys log salinity, barometric pressure (1013.25 hPa), "
      "thermocline depth, and dissolved oxygen every ninety seconds via low-orbit satellites. "
      "Botanists classifying alpine lichens along granite ridges above 3,400 meters catalog "
      "crustose colonies thriving under intense ultraviolet radiation and freeze-thaw cycles. "
      "Architects restoring timber-framed guildhalls combine mortise-and-tenon joinery with "
      "ultrasonic tomography to detect hidden heartwood decay without disturbing painted plaster. "
      "SELECT region, COUNT(*) AS active_nodes, AVG(latency_ms) FROM telemetry_2026 "
      "WHERE status = 'healthy' AND packet_loss < 0.002 GROUP BY region ORDER BY 3 ASC; "
      "Finally, acoustic engineers tuning concert halls measure reverberation decay RT60 across "
      "octave bands from 63 Hz to 8 kHz, adjusting suspended oak canopies and pleated velvet "
      "draperies so orchestral strings remain warm while percussion stays crisp and articulate.");
  if (seed.empty()) seed.push_back(0);
  std::vector<int32_t> tokens;
  tokens.reserve(size_t(std::max(0, n)) + seed.size());
  while (int(tokens.size()) < n) tokens.insert(tokens.end(), seed.begin(), seed.end());
  tokens.resize(size_t(std::max(0, n)));
  return tokens;
}

void Engine::observe_prefill_compute(int prompt_tokens, double prefill_ms) {
  if (prompt_tokens <= 0 || !std::isfinite(prefill_ms) || prefill_ms <= 0 || prefill_chunk_ <= 0) return;
  int active_experts = -1;
  {
    std::lock_guard<std::mutex> plan_lock(plan_mu_);
    active_experts = dyn_.experts;
  }
  std::lock_guard<std::mutex> lock(pass_compute_mu_);
  if (!pass_compute_from_cache_ || pass_compute_cache_dir_.empty() || pass_compute_cache_key_.empty() ||
      pass_compute_cached_.empty())
    return;
  // Per-request residency moves change cold-expert link traffic away from pass_compute_experts_.
  if (active_experts >= 0 && active_experts != pass_compute_experts_) return;
  // Only compare prompts within the depth range the load-time probe itself measured at pos = 0:
  // shorter prompts are dominated by fixed overhead, while longer prompts accumulate quadratic
  // attention past the probe's single-pass depth and would falsely invalidate a valid curve.
  const int min_probed = pass_compute_cached_.points.front().rows;
  const int max_probed = pass_compute_cached_.points.back().rows;
  if (prompt_tokens < min_probed || prompt_tokens > max_probed) return;
  const int width = prefill_chunk_;
  const int full_passes = prompt_tokens / width;
  const int rem = prompt_tokens % width;
  double expected_ms = 0;
  bool any_clamped_zero = false;
  auto pass_ms = [&](int rows) {
    const double compute_ms = pass_compute_cached_.at(rows);
    if (compute_ms <= 0) any_clamped_zero = true;
    const double link_bytes =
        plan::round_cold_bytes(pass_compute_shape_, rows, pass_compute_experts_) + pass_compute_streamed_bytes_;
    return compute_ms + link_bytes / pass_compute_rate_;
  };
  if (full_passes > 0) expected_ms += double(full_passes) * pass_ms(width);
  if (rem > 0) expected_ms += pass_ms(rem);
  if (!std::isfinite(expected_ms) || expected_ms <= 0) return;
  const double diff = prefill_ms - expected_ms;
  const double thresh = std::max(kPassComputeStaleMinMs, kPassComputeStaleRelDiff * std::max(prefill_ms, expected_ms));
  if (std::abs(diff) <= thresh) {
    pass_compute_stale_streak_ = 0;
    pass_compute_stale_dir_ = 0;
    return;
  }
  // When cached compute was clamped to 0 ms (hidden behind overlapped DMA), a faster actual prefill
  // reflects DMA overlap rather than a stale compute curve; still allow upward invalidation.
  if (diff < 0 && any_clamped_zero) {
    pass_compute_stale_streak_ = 0;
    pass_compute_stale_dir_ = 0;
    return;
  }
  const int dir = diff > 0 ? 1 : -1;
  if (dir == pass_compute_stale_dir_) {
    ++pass_compute_stale_streak_;
  } else {
    pass_compute_stale_dir_ = dir;
    pass_compute_stale_streak_ = 1;
  }
  if (pass_compute_stale_streak_ >= kPassComputeStaleStreak) {
    std::error_code ec;
    std::filesystem::remove(os::to_path(pass_compute_path(pass_compute_cache_dir_, pass_compute_cache_key_)), ec);
    log::info("flyx: invalidated stale pass-compute cache after %d prompts (expected %.0f ms, actual %.0f ms)",
              pass_compute_stale_streak_, expected_ms, prefill_ms);
    pass_compute_from_cache_ = false;
    pass_compute_stale_streak_ = 0;
    pass_compute_stale_dir_ = 0;
  }
}

OpenModelFn set_open_model_for_test(OpenModelFn fn) {
  std::lock_guard<std::mutex> lock(g_open_model_mu);
  OpenModelFn prev = std::move(g_open_model_override);
  g_open_model_override = std::move(fn);
  return prev;
}

}  // namespace flyx
