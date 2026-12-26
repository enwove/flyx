// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "apps/flyx-server/model_host.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <optional>
#include <thread>

#include "apps/common/defaults.h"
#include "apps/common/numbers.h"
#include "apps/flyx-server/drafter_speeds.h"
#include "apps/flyx-server/http_util.h"
#include "core/interfaces/options.h"
#include "core/modelfile/modelfile.h"
#include "core/os/env.h"
#include "core/os/os.h"
#include "core/os/path.h"

namespace flyx::server {

namespace {

namespace fs = std::filesystem;

using os::to_path;

// An error about a model, with the model named once: a reason from the model file already names it (ModelFile::open's
// "<path> holds ..."), one from elsewhere is given it.
std::string naming(const std::string& model, const std::string& why) {
  return why.find(model) != std::string::npos ? why : model + ": " + why;
}

std::mutex& settings_mutex() {
  static std::mutex mu;
  return mu;
}

// serve.json held by this process's threads (settings_mutex) and by every other flyx server sharing the file
// (serve.json.lock, as drafter_speeds.cpp keeps its file), so that one's read-modify-replace never writes back what
// another has just changed: a LAN setting turned off coming back on, a saved model undone.  Reads take it too, and
// open the file only when they have it: on Windows a replace fails while another process holds the file open.  A
// writer waits 5 s for it at most, a reader (telemetry's, a second) 1 s: it has the settings last read to fall back on.
class SettingsLock {
 public:
  explicit SettingsLock(int wait_ms) : guard_(settings_mutex()) {
    const std::string path = ModelHost::settings_path();
    if (path.empty()) {  // no file to share
      held_ = true;
      return;
    }
    std::error_code ec;
    fs::create_directories(to_path(path).parent_path(), ec);
    file_.emplace(path + ".lock");
    for (int waited = 0;; waited += 25) {
      const os::FileLock::Result r = file_->try_lock(&why_);
      if (r == os::FileLock::Result::kLocked) {
        held_ = true;
        return;
      }
      if (r == os::FileLock::Result::kError) return;
      if (waited >= wait_ms) {
        why_ = path + ".lock: held by another flyx server for " + std::to_string(wait_ms / 1000) + " s";
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
  }
  bool held() const { return held_; }
  const std::string& why() const { return why_; }

 private:
  std::lock_guard<std::mutex> guard_;
  std::optional<os::FileLock> file_;
  bool held_ = false;
  std::string why_;
};
constexpr int kSettingsWriteWaitMs = 5000, kSettingsReadWaitMs = 1000;

// The settings as this process last read or wrote them (under settings_mutex): what a reader is given while
// serve.json cannot be read.
ojson& last_known_settings() {
  static ojson root = ojson::object();
  return root;
}

// Why the settings could not be read, on standard error once a reason (telemetry reads them every second).
void say_settings_problem(const std::string& why) {
  static std::string said;
  if (why == said) return;
  std::fprintf(stderr, "flyx-server: %s\n", why.c_str());
  std::fflush(stderr);
  said = why;
}

// serve.json's object, under SettingsLock: an empty one while there is no file.  false, with *err, for a file that
// is there but cannot be read, is not JSON, or holds no object: a save then leaves its bytes as they are (the last
// model, the network settings in it are not thrown away for an empty object).
bool read_settings_locked(ojson* root, std::string* err) {
  *root = ojson::object();
  const std::string path = ModelHost::settings_path();
  if (path.empty()) return true;
  const fs::path p = to_path(path);
  std::error_code ec;
  const fs::file_status st = fs::status(p, ec);
  if (st.type() == fs::file_type::not_found) return true;
  const std::string keep = " (left as it is: mend or remove it to save settings)";
  if (ec) return *err = path + ": " + ec.message() + keep, false;
  std::string text;
  if (!read_whole_file(path, &text)) return *err = path + ": cannot be read" + keep, false;
  ojson j = ojson::parse(text, nullptr, /*allow_exceptions=*/false);
  if (j.is_discarded()) return *err = path + ": not JSON" + keep, false;
  if (!j.is_object()) return *err = path + ": holds no JSON object" + keep, false;
  *root = std::move(j);
  return true;
}

// The settings for a reader holding `lock`: the file's, else the ones this process last read or wrote, *why saying
// why not (the lock not had: the file is then not opened; the file unreadable).
ojson read_settings_with(const SettingsLock& lock, std::string* why) {
  std::string err;
  ojson root;
  if (!lock.held()) err = "could not read settings from " + ModelHost::settings_path() + ": " + lock.why();
  else if (read_settings_locked(&root, &err)) return last_known_settings() = std::move(root);
  say_settings_problem(err);
  if (why) *why = err;
  return last_known_settings();
}

ojson read_settings(std::string* why = nullptr) {
  SettingsLock lock(kSettingsReadWaitMs);
  return read_settings_with(lock, why);
}

bool write_settings_locked(const ojson& root, std::string* err) {
  const fs::path p = to_path(ModelHost::settings_path());
  if (p.empty()) return true;
  std::error_code ec;
  fs::create_directories(p.parent_path(), ec);
  fs::path tmp = p;
  tmp += "." + std::to_string(os::process_id()) + ".tmp";
  std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
  f << root.dump(2) << "\n";
  f.close();
  if (f) fs::rename(tmp, p, ec);
  if (!f || ec) {
    const std::string cause = ec ? ": " + ec.message() : "";
    fs::remove(tmp, ec);
    if (err) *err = "could not save settings to " + ModelHost::settings_path() + cause;
    return false;
  }
  return true;
}

// serve.json's object as it is now, `change` applied and written back under SettingsLock; `committed`, with what
// was written, before the lock is let go.  Nothing is written where the file cannot be read as an object.
bool update_settings(const std::function<void(ojson&)>& change, std::string* err,
                     const std::function<void(const ojson&)>& committed = {}) {
  SettingsLock lock(kSettingsWriteWaitMs);
  if (!lock.held()) {
    if (err) *err = "could not save settings to " + ModelHost::settings_path() + ": " + lock.why();
    return false;
  }
  ojson root;
  std::string why;
  if (!read_settings_locked(&root, &why)) {
    if (err) *err = "could not save settings: " + why;
    return false;
  }
  change(root);
  if (!write_settings_locked(root, err)) return false;
  last_known_settings() = root;
  if (committed) committed(root);
  return true;
}

// A served scheduler's end: set once it is destroyed (its worker joined, its engine and the backend's model closed),
// on whichever thread let go of it last.  A weak pointer expires as that owner starts the destructor, before any of
// the memory comes back.
struct Teardown {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
};

struct SignalTeardown {
  std::shared_ptr<Teardown> teardown;
  void operator()(Scheduler* s) const {
    delete s;
    {
      std::lock_guard<std::mutex> lock(teardown->mu);
      teardown->done = true;
    }
    teardown->cv.notify_all();
  }
};

// A model's requests end, and its memory comes back once the last of them lets go of it: returns when it has.
void retire(std::shared_ptr<Scheduler> old) {
  if (!old) return;
  old->close();
  const SignalTeardown* signal = std::get_deleter<SignalTeardown>(old);
  const std::shared_ptr<Teardown> teardown = signal ? signal->teardown : nullptr;
  std::weak_ptr<Scheduler> gone = old;
  old.reset();
  if (!teardown) {  // not one ModelHost::open made: only its last owner is known to have let go
    while (!gone.expired()) os::sleep_ms(50);
    return;
  }
  std::unique_lock<std::mutex> lock(teardown->mu);
  for (int i = 0; !teardown->cv.wait_for(lock, std::chrono::milliseconds(50), [&] { return teardown->done; }); ++i)
    if (i == 100) {
      std::fprintf(stderr, "flyx-server: waiting for the last model's requests to end\n");
      std::fflush(stderr);
    }
}

ojson drafters_json(const std::vector<apps::DrafterSource>& ds, const char* where) {
  ojson out = ojson::array();
  for (const apps::DrafterSource& d : ds)
    out.push_back({{"kind", d.kind}, {where, d.from}, {"size", d.size ? ojson(*d.size) : ojson(nullptr)}});
  return out;
}

bool drafter_active(std::string_view active, std::string_view kind) {
  if (active.empty() || active == "none") return false;
  size_t i = 0;
  while (i < active.size()) {
    size_t j = active.find('+', i);
    if (j == std::string_view::npos) j = active.size();
    if (active.substr(i, j - i) == kind) return true;
    i = j + 1;
  }
  return false;
}

// ModelInfo::unreserved, as the load's log and /v1/load's notes say it.
std::string unreserved_note(const std::string& why) {
  return "no session reserved at load (" + why +
         "): the first request makes its own, and is refused if that memory is refused again then";
}

// The model a drafter's speeds are kept under (drafter_speeds.h): a Hub name as named, else its file's absolute path.
std::string speed_model(const std::string& named, const std::string& path) {
  std::error_code ec;
  hub::Name n;
  return !fs::exists(to_path(named), ec) && hub::parse_name(named, &n) ? named
                                                                         : os::from_path(fs::absolute(to_path(path), ec));
}

void save_settings(const ModelHost::Want& w) {
  // A local model may be relaunched from another directory. Keep Hub names as requested
  // so their revision and quantization still go through the normal fetch path.
  auto remember_path = [](const std::string& spec) {
    const fs::path path = to_path(spec);
    std::error_code ec;
    if (path.is_absolute() || !fs::exists(path, ec)) return spec;
    const auto full = fs::absolute(path, ec);
    return ec ? spec : os::from_path(full);
  };
  ojson last = want_json(w);
  last["model"] = remember_path(w.model);
  for (size_t i = 0; i < w.drafters.size(); ++i) last["drafters"][i] = remember_path(w.drafters[i]);
  if (!w.eo.mmproj_file.empty()) last["mmproj"] = remember_path(w.eo.mmproj_file);
  if (!w.eo.lora_file.empty()) last["lora"] = remember_path(w.eo.lora_file);
  for (size_t i = 0; i < w.eo.shards.size(); ++i) last["shards"][i] = remember_path(w.eo.shards[i]);
  std::string err;
  if (!update_settings([&](ojson& root) { root["last"] = std::move(last); }, &err)) {
    std::fprintf(stderr, "flyx-server: could not save the last model: %s\n", err.c_str());
    std::fflush(stderr);
  }
}

}  // namespace

bool read_chunks(const ChunkSource& src, std::string* text) {
  text->clear();
  char chunk[1 << 14];
  for (;;) {
    const size_t got = src.read(chunk, sizeof chunk);
    text->append(chunk, got);
    if (got < sizeof chunk) break;  // the end, or an error: which, the stream's own state says
  }
  return !src.error() && src.at_end();
}

bool read_whole_file(const std::string& path, std::string* text) {
#if defined(_WIN32)
  std::FILE* f = _wfopen(to_path(path).c_str(), L"rb");
#else
  std::FILE* f = std::fopen(path.c_str(), "rb");
#endif
  if (!f) return false;
  const bool whole = read_chunks({[f](char* b, size_t n) { return std::fread(b, 1, n, f); },
                                  [f] { return std::ferror(f) != 0; }, [f] { return std::feof(f) != 0; }},
                                 text);
  std::fclose(f);
  return whole;
}

ojson want_json(const ModelHost::Want& w) {
  return {{"model", w.model},
          {"drafters", w.drafters},
          {"ctx", w.eo.ctx_given ? (w.eo.ctx_max ? ojson("max") : ojson(w.eo.max_ctx)) : ojson(nullptr)},
          {"drafter", w.eo.drafter},
          {"speculative", w.eo.speculative},
          {"prefer", w.eo.prefer_quality ? "quality" : "context"},
          {"auto", plan::auto_level_name(w.eo.auto_level)},
          {"workload", w.eo.workload.kind ? ojson(plan::workload_kind_name(*w.eo.workload.kind)) : ojson(nullptr)},
          // "auto": none, the workload's own weight, whatever the server's --first-output-weight
          {"first_output_weight", w.eo.workload.first_output_weight ? ojson(*w.eo.workload.first_output_weight)
                                                                     : ojson("auto")},
          {"kv", w.eo.kv == FLYX_KV_FP8 ? ojson("fp8")
                 : w.eo.kv == FLYX_KV_NVFP4 ? ojson("nvfp4")
                 : w.eo.kv == FLYX_KV_16 ? ojson("16")
                 : ojson("auto")},
          {"kv_ram", w.eo.kv_ram < 0 ? ojson("auto") : ojson(double(w.eo.kv_ram) / 1e9)},
          {"kv_gpu", w.eo.kv_gpu < 0 ? ojson("auto") : ojson(w.eo.kv_gpu)},
          {"vram_reserve", w.eo.vram_reserve < 0 ? ojson("auto") : ojson(double(w.eo.vram_reserve) / 1e9)},
          {"ram_reserve", w.eo.ram_reserve < 0 ? ojson("auto") : ojson(double(w.eo.ram_reserve) / 1e9)},
          {"width", w.eo.width < 0 ? ojson(nullptr) : ojson(w.eo.width)},
          {"draft_trees", w.eo.draft_trees_given ? ojson(w.eo.draft_trees) : ojson(nullptr)},  // null: the drafter's default
          {"lookup", w.eo.lookup_given ? ojson(w.eo.lookup) : ojson(nullptr)},  // null: the server's own
          {"draft_head", str_or_null(w.draft_head)},
          {"draft_weights", str_or_null(w.draft_weights)},
          {"mmproj", str_or_null(w.eo.mmproj_file)},
          {"lora", str_or_null(w.eo.lora_file)},
          {"shards", w.eo.shards},
          {"vision", w.eo.vision},
          {"vision_device", w.eo.vision_device.empty() ? ojson("disk") : ojson(w.eo.vision_device)},
          {"vision_quant", w.eo.vision_quant.empty() ? ojson("q8") : ojson(w.eo.vision_quant)},
          {"vision_max_tokens", w.eo.vision_max_tokens > 0 ? ojson(w.eo.vision_max_tokens) : ojson(nullptr)},
          {"name", w.name}};
}

namespace {

// Reads a load request's fields into what it wants.  A field that is absent or null leaves the server's own setting,
// but where its reader says what else null asks for.
class WantReader {
 public:
  WantReader(const ojson& j, const EngineOptions& base, std::string* err) : j_(j), err_(err) {
    out_.eo = base;
    eo_.drafter_files.clear();
    eo_.mmproj_file.clear();
    eo_.lora_file.clear();
    eo_.shards.clear();
  }

  bool read(ModelHost::Want* w) {
    if (!files() || !context() || !precision() || !workload() || !memory() || !vision() || !drafting()) return false;
    *w = std::move(out_);
    return true;
  }

 private:
  // A field's value taken by `take`, which is false where it is not `what`.
  template <class Take>
  bool field(const char* key, const std::string& what, Take take) {
    const auto it = j_.find(key);
    if (it == j_.end() || it->is_null() || take(*it)) return true;
    *err_ = std::string("\"") + key + "\": " + what;
    return false;
  }
  bool null(const char* key) const { return j_.contains(key) && j_[key].is_null(); }

  // The kinds of values.
  static auto text(std::string* dst) {
    return [dst](const ojson& v) { return v.is_string() && (*dst = v.get<std::string>(), true); };
  }
  static auto texts(std::vector<std::string>* dst) {  // empty ones left out
    return [dst](const ojson& v) {
      if (!v.is_array()) return false;
      for (const auto& item : v) {
        if (!item.is_string()) return false;
        if (const auto& s = item.get_ref<const std::string&>(); !s.empty()) dst->push_back(s);
      }
      return true;
    };
  }
  static auto flag(bool* dst, bool* given = nullptr) {
    return [dst, given](const ojson& v) {
      if (!v.is_boolean()) return false;
      *dst = v.get<bool>();
      if (given) *given = true;
      return true;
    };
  }
  static bool whole(const ojson& v, int64_t least, int64_t most, int* dst) {
    if (!v.is_number_integer() || v.get<int64_t>() < least || v.get<int64_t>() > most) return false;
    *dst = v.get<int>();
    return true;
  }
  static auto gigabytes(int64_t* dst) {  // -1: "auto"
    return [dst](const ojson& v) {
      if (v == "auto") return *dst = -1, true;
      return v.is_number() && apps::gb_to_bytes(v.get<double>(), dst);
    };
  }

  bool files() {
    if (!j_.is_object() || !j_.contains("model") || !text(&out_.model)(j_["model"]) || out_.model.empty())
      return *err_ = "\"model\": a path or a Hugging Face name (org/name:QUANT) is needed", false;
    return field("shards", "a list of paths of the model's other files", texts(&eo_.shards)) &&  // on this machine
           field("drafters", "a list of paths or Hub names", texts(&out_.drafters)) &&
           field("name", "model id string", text(&out_.name)) &&
           field("lora", "a LoRA adapter's path (PEFT directory or patch-packed-1 .safetensors file) or Hugging "
                         "Face name, or null", text(&eo_.lora_file));
  }

  // "max", null or 0: the model's own, or the longest the GPU and host memory hold; "max" says so itself.
  bool context() {
    if (!j_.contains("ctx")) return true;
    int tokens = 0;
    bool most = false;
    if (!field("ctx", "tokens, a whole number, or \"max\"",
               [&](const ojson& v) { return (most = v == "max") || whole(v, 0, apps::kMaxCtx, &tokens); }))
      return false;
    eo_.ctx_max = tokens == 0;
    eo_.ctx_given = most || tokens > 0;
    if (tokens > 0) eo_.max_ctx = tokens;
    return true;
  }

  bool precision() {
    return field("prefer", "context or quality",
                 [&](const ojson& v) {
                   eo_.prefer_quality = v == "quality";
                   return v == "context" || v == "quality";
                 }) &&
           field("auto", "default or aggressive",
                 [&](const ojson& v) {
                   return v.is_string() && plan::parse_auto_level(v.get_ref<const std::string&>(), &eo_.auto_level);
                 }) &&
           field("kv", "fp8, nvfp4, 16 or auto", [&](const ojson& v) {
             if (v == "") return true;
             for (const auto& [word, kv] : {std::pair{"fp8", FLYX_KV_FP8}, {"nvfp4", FLYX_KV_NVFP4},
                                            {"16", FLYX_KV_16}, {"auto", FLYX_KV_DEFAULT}})
               if (v == word) return eo_.kv = kv, true;  // "auto": the engine's default, whatever the server's --kv
             return false;
           });
  }

  bool workload() {
    const auto weight = j_.find("first_output_weight");
    plan::WorkloadChoice posted;
    if (weight != j_.end() && *weight == "auto") {
      ojson kind_only = ojson::object();
      if (const auto kind = j_.find("workload"); kind != j_.end()) kind_only["workload"] = *kind;
      if (!read_workload(kind_only, &posted, err_)) return false;
      eo_.workload.first_output_weight.reset();
    } else if (!read_workload(j_, &posted, err_)) {
      return false;
    }
    if (posted.kind) eo_.workload.kind = posted.kind;
    if (posted.first_output_weight) eo_.workload.first_output_weight = posted.first_output_weight;
    return true;
  }

  bool memory() {
    return field("kv_ram", "GB of host memory, or \"auto\"", gigabytes(&eo_.kv_ram)) &&
           field("kv_gpu", "positions, a whole number, or \"auto\"",
                 [&](const ojson& v) {
                   if (v == "auto") return eo_.kv_gpu = -1, true;  // as many as fit, whatever the server's --kv-gpu
                   return whole(v, 0, INT32_MAX, &eo_.kv_gpu);
                 }) &&
           field("vram_reserve", "GB to keep free, or \"auto\"", gigabytes(&eo_.vram_reserve)) &&
           field("ram_reserve", "GB to keep free, or \"auto\"", gigabytes(&eo_.ram_reserve));
  }

  // A projector named turns vision on where the request does not say.
  bool vision() {
    if (!field("mmproj", "path to vision projector GGUF", text(&eo_.mmproj_file))) return false;
    eo_.vision = eo_.vision || !eo_.mmproj_file.empty();
    if (!field("vision", "true or false", flag(&eo_.vision))) return false;
    if (!eo_.vision) eo_.mmproj_file.clear();
    const auto word = [&](auto parse, std::string* dst) {
      return [this, parse, dst](const ojson& v) {
        return v.is_string() && parse(v.get_ref<const std::string&>(), nullptr, dst, err_);
      };
    };
    if (null("vision_max_tokens")) eo_.vision_max_tokens = 0;  // as many as the image asks for
    return field("vision_device", "disk, host, gpu or auto",
                 word(interfaces::parse_vision_device, &eo_.vision_device)) &&
           field("vision_quant", "q8, exact or nvfp4", word(interfaces::parse_vision_quant, &eo_.vision_quant)) &&
           field("vision_max_tokens", "16 to " + std::to_string(apps::kMaxCtx) + ", or null for auto",
                 [&](const ojson& v) {
                   return whole(v, v == 0 ? 0 : 16, apps::kMaxCtx, &eo_.vision_max_tokens);
                 });
  }

  bool drafting() {
    return field("drafter", interfaces::drafter_mode_words(),
                 [&](const ojson& v) {
                   interfaces::DrafterMode mode = interfaces::DrafterMode::kAuto;
                   return text(&eo_.drafter)(v) && interfaces::parse_drafter_mode(eo_.drafter, &mode);
                 }) &&
           field("speculative", "true or false", flag(&eo_.speculative)) &&
           field("width", "drafts verified a round, 0 to 64, or null to choose each round",
                 [&](const ojson& v) { return whole(v, 0, apps::kMaxDraftWidth, &eo_.width); }) &&
           field("draft_trees", "true or false", flag(&eo_.draft_trees, &eo_.draft_trees_given)) &&
           field("lookup", "true or false", flag(&eo_.lookup, &eo_.lookup_given)) &&
           backend_option("draft_head", "pick or full", &out_.draft_head,
                          [](const std::string& v, std::string* to) {
                            *to = v == "full" ? v : "";
                            return v == "full" || v == "pick";
                          }) &&
           backend_option("draft_weights", "auto, nvfp4, q8 or exact", &out_.draft_weights,
                          [](const std::string& v, std::string* to) {
                            if (!interfaces::parse_draft_weights(v, nullptr, to, nullptr)) return false;
                            if (*to == "auto") to->clear();
                            return true;
                          });
  }

  // A drafter's option of the CUDA backend (--backend-opt KEY=VALUE), over the server's command line.  Null or the
  // default, which `parse` gives as empty: the option is taken away, as it is from cpu_ref, which knows none of them.
  template <class Parse>
  bool backend_option(const char* key, const char* what, std::string* to, Parse parse) {
    if (!j_.contains(key)) return true;
    to->clear();
    if (!field(key, what, [&](const ojson& v) { return v.is_string() && parse(v.get<std::string>(), to); }))
      return false;
    eo_.backend_options = to->empty() || eo_.backend == "cpu_ref"
                              ? interfaces::backend_opt_strip(eo_.backend_options, key)
                              : interfaces::backend_opt_set(eo_.backend_options, key, *to);
    return true;
  }

  const ojson& j_;
  std::string* err_;
  ModelHost::Want out_;
  EngineOptions& eo_ = out_.eo;
};

}  // namespace

bool want_from_json(const ojson& j, const EngineOptions& base, ModelHost::Want* w, std::string* err) {
  return WantReader(j, base, err).read(w);
}

std::string ModelHost::settings_path() {
  const std::string base = os::config_dir();
  return base.empty() ? "" : base + "/flyx/serve.json";
}

bool ModelHost::remembered(Want* w, const EngineOptions& base) {
  const ojson s = read_settings();
  std::string err;
  return s.is_object() && s.contains("last") && want_from_json(s["last"], base, w, &err);
}

std::string ModelHost::remembered_hub_endpoint() {
  const ojson s = read_settings();
  if (s.is_object() && s.contains("hub_endpoint") && s["hub_endpoint"].is_string())
    return s["hub_endpoint"].get<std::string>();
  return "";
}

bool ModelHost::save_hub_endpoint(const std::string& endpoint, std::string* err) {
  return update_settings(
      [&](ojson& root) {
        if (endpoint.empty()) root.erase("hub_endpoint");
        else root["hub_endpoint"] = endpoint;
      },
      err);
}

bool ModelHost::load_last() {
  const ojson s = read_settings();
  return !(s.is_object() && s.contains("load_last") && s["load_last"] == false);
}

bool ModelHost::save_load_last(bool on, std::string* err) {
  if (settings_path().empty()) return *err = "no configuration directory available to save settings", false;
  return update_settings([on](ojson& root) { root["load_last"] = on; }, err);
}

bool ModelHost::lan_access() { return read_network_settings().lan_access; }

bool ModelHost::remote_manage() { return read_network_settings().remote_manage; }

namespace {
ModelHost::NetworkSettingsSnapshot snapshot_of(const ojson& root,
                                               const std::function<bool()>& read_live_remote_manage) {
  ModelHost::NetworkSettingsSnapshot snap;
  if (root.is_object()) {
    snap.lan_access = root.contains("lan_access") && root["lan_access"] == true;
    snap.remote_manage = root.contains("remote_manage") && root["remote_manage"] == true;
  }
  snap.live_remote_manage = read_live_remote_manage ? read_live_remote_manage() : snap.remote_manage;
  return snap;
}
}  // namespace

ModelHost::NetworkSettingsSnapshot ModelHost::read_network_settings(
    const std::function<bool()>& read_live_remote_manage) {
  SettingsLock lock(kSettingsReadWaitMs);
  std::string why;
  const ojson root = read_settings_with(lock, &why);
  NetworkSettingsSnapshot snap = snapshot_of(root, read_live_remote_manage);
  snap.error = why;
  return snap;
}

bool ModelHost::save_network_settings(std::optional<bool> lan_access, std::optional<bool> remote_manage,
                                      const std::function<void(bool)>& on_remote_manage_committed,
                                      NetworkSettingsSnapshot* out_snapshot, std::string* err,
                                      const std::function<bool()>& read_live_remote_manage) {
  if (settings_path().empty()) {
    *err = "no configuration directory available to save network settings";
    return false;
  }
  return update_settings(
      [&](ojson& root) {
        if (lan_access.has_value()) root["lan_access"] = *lan_access;
        if (remote_manage.has_value()) root["remote_manage"] = *remote_manage;
      },
      err,
      [&](const ojson& root) {
        if (remote_manage.has_value() && on_remote_manage_committed) on_remote_manage_committed(*remote_manage);
        if (out_snapshot) *out_snapshot = snapshot_of(root, read_live_remote_manage);
      });
}

ModelHost::~ModelHost() {
  stop_ = true;
  if (worker_.joinable()) worker_.join();
}

ModelHost::Served ModelHost::served() const {
  std::lock_guard<std::mutex> lock(mu_);
  return served_;
}

void ModelHost::cancel() { stop_ = true; }

bool ModelHost::try_begin_locked(std::string* err) {
  if (busy_) return *err = "a model is being loaded (" + target_ + ")", false;
  busy_ = true;
  return true;
}

void ModelHost::reset_load_state_locked(const std::string& state, const std::string& target) {
  state_ = state;
  target_ = target;
  error_.clear();
  notes_.clear();
  progress_ = {};
  since_ms_ = os::now_ms();
}

bool ModelHost::unload(std::string* err) {
  std::shared_ptr<Scheduler> old;
  std::string name;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!try_begin_locked(err)) return false;
    old = std::move(served_.sched);
    name = served_.name;
    served_ = {}, fetched_ = {};
    reset_load_state_locked("none", "");
  }
  BusyGuard guard(this);
  if (old) {
    std::fprintf(stderr, "flyx-server: unloading %s\n", name.c_str());
    std::fflush(stderr);
  }
  retire(std::move(old));
  return true;
}

bool ModelHost::with_files_in_use(const std::function<void(const std::vector<std::string>&)>& fn, std::string* err) {
  std::vector<std::string> in_use;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!try_begin_locked(err)) return false;
    if (served_.sched) {
      in_use.push_back(fetched_.model);
      in_use.insert(in_use.end(), fetched_.drafters.begin(), fetched_.drafters.end());
      if (!fetched_.mmproj.empty()) in_use.push_back(fetched_.mmproj);
      if (!fetched_.lora.empty()) in_use.push_back(fetched_.lora);
      in_use.insert(in_use.end(), fetched_.shards.begin(), fetched_.shards.end());
    }
  }
  BusyGuard guard(this);
  fn(in_use);
  return true;
}

std::shared_ptr<Scheduler> ModelHost::open(const std::string& model, const apps::Fetched& f,
                                           const EngineOptions& options, double* load_s, std::string* err) const {
  EngineOptions eo = options;
  eo.drafter_files = f.drafters;
  eo.mmproj_file = f.mmproj;
  eo.lora_file = f.lora;
  eo.shards = f.shards;
  std::fprintf(stderr, "flyx-server: loading %s\n", f.model.c_str());
  std::fflush(stderr);
  const double t0 = os::now_ms();
  // Each request that runs to its end and drafts counts for the speed of the Hub drafters the model drafts with
  // (drafting: once loaded, the kinds the engine drafts with), by model: a Hub name as named, a path made absolute.
  SchedulerOptions so = so_;
  std::vector<std::pair<std::string, std::string>> hub_drafters;  // repository, kind
  std::error_code ec;
  for (const apps::DrafterSource& d : f.drafter_sources) {
    hub::Name n;
    if (d.kind != "mtp" && !fs::exists(to_path(d.from), ec) && hub::parse_name(d.from, &n))
      hub_drafters.push_back({n.repo, d.kind});
  }
  const std::string model_key = speed_model(model, f.model);
  auto drafting = std::make_shared<std::vector<std::string>>();  // filled once the engine says what it drafts with
  auto drafting_mu = std::make_shared<std::mutex>();
  if (eo.speculative && !hub_drafters.empty())
    so.on_finished = [model_key, drafting, drafting_mu](const RequestRecord& r) {
      if (r.status == "cancelled" || r.status == "error" || r.drafted <= 0) return;
      std::lock_guard<std::mutex> lock(*drafting_mu);
      add_drafter_speed(model_key, *drafting, r.output_tokens, r.decode_ms);
    };
  std::shared_ptr<Scheduler> sched;
  try {
    // A deleter that says when it is gone, for retire() to wait on before the next model loads.
    sched = std::shared_ptr<Scheduler>(new Scheduler(f.model, eo, so, telemetry_), SignalTeardown{std::make_shared<Teardown>()});
  } catch (const std::exception& e) {
    // A model file no check foresaw: a load that failed with its reason, not the end of the server.
    *err = e.what();
    std::fprintf(stderr, "flyx-server: %s\n", naming(f.model, *err).c_str());
    std::fflush(stderr);
    return nullptr;
  }
  if (!sched->ok(err)) {
    std::fprintf(stderr, "flyx-server: %s\n", naming(f.model, *err).c_str());
    std::fflush(stderr);
    return nullptr;
  }
  if (so.on_finished && sched->engine()) {  // the Hub drafters among those the engine drafts with ("mtp+dspark")
    const std::string_view active = sched->engine()->drafter();
    std::lock_guard<std::mutex> lock(*drafting_mu);
    for (const auto& [repo, kind] : hub_drafters)
      if (drafter_active(active, kind)) drafting->push_back(repo);
  }
  *load_s = (os::now_ms() - t0) / 1000;
  return sched;
}

bool ModelHost::start(const Want& w, std::string* err) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!try_begin_locked(err)) return false;
  stop_ = false;
  reset_load_state_locked("fetching", w.model);
  if (worker_.joinable()) worker_.join();  // the last one is done: it let go of busy_ as it ended
  worker_ = std::thread([this, w] {
    BusyGuard guard(this);
    std::string e;
    try {
      work(w, &e);
    } catch (const std::exception& ex) {  // e.g. no memory for what a Hub listing declared
      std::fprintf(stderr, "flyx-server: %s: %s\n", w.model.c_str(), ex.what());
      std::fflush(stderr);
      std::lock_guard<std::mutex> lock(mu_);
      error_ = w.model + ": " + ex.what(), state_ = served_.sched ? "ready" : "failed";
    }
  });
  return true;
}

bool ModelHost::run(const Want& w, std::string* err) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!try_begin_locked(err)) return false;
    stop_ = false;
    reset_load_state_locked("fetching", w.model);
  }
  BusyGuard guard(this);
  return work(w, err);
}

bool ModelHost::work(const Want& w, std::string* err) {
  apps::Fetched f;
  auto logged = apps::make_progress_logger("flyx-server", 5000, [this](const hub::Progress& p) {
    std::lock_guard<std::mutex> lock(mu_);
    progress_ = p;
  });
  const apps::TierChoice tier{w.eo.prefer_quality, [&w] { return apps::this_machine(w.eo); }};
  if (!apps::fetch_model(w.model, w.drafters, apps::wants_mtp(w.eo), logged, &stop_, &f, err, w.eo.mmproj_file,
                         w.eo.vision, apps::wants_dspark(w.eo, w.drafters), w.eo.lora_file, w.eo.allow_path,
                         w.eo.shards, tier)) {
    std::fprintf(stderr, "flyx-server: %s: %s\n", w.model.c_str(), err->c_str());
    std::fflush(stderr);
    std::lock_guard<std::mutex> lock(mu_);
    error_ = *err, state_ = served_.sched ? "ready" : "failed";
    return false;
  }
  for (const std::string& n : f.notes) std::fprintf(stderr, "flyx-server: %s\n", n.c_str());
  if (!f.notes.empty()) std::fflush(stderr);
  // A file no load can take, refused while the model served is still served: a drafter alone (ModelFile::open would
  // refuse it only after the model served had been given up, leaving none).
  if (holds_drafter_alone(f.model, w.eo.allow_path)) {
    *err = f.model + " holds a drafter alone, not a model: draft with it beside a model (--drafter-file)";
    std::fprintf(stderr, "flyx-server: %s\n", err->c_str());
    std::fflush(stderr);
    std::lock_guard<std::mutex> lock(mu_);
    error_ = *err, state_ = served_.sched ? "ready" : "failed";
    return false;
  }
  // Unload the model served now so its GPU memory is free before the new one loads.
  std::shared_ptr<Scheduler> old;
  {
    std::lock_guard<std::mutex> lock(mu_);
    state_ = "loading", notes_ = f.notes;
    old = std::move(served_.sched);
    served_ = {}, fetched_ = {};
  }
  const bool switching = old != nullptr;
  retire(std::move(old));
  std::string why;
  double load_s = 0;
  // The drafting flyx-tiers.json measured the tier with, for this load alone: the settings kept say what was asked.
  EngineOptions eo = w.eo;
  if (const std::string note = apps::take_tier_drafter(f, !w.drafters.empty(), &eo); !note.empty()) {
    std::fprintf(stderr, "flyx-server: %s\n", note.c_str());
    std::fflush(stderr);
  }
  auto sched = open(w.model, f, eo, &load_s, &why);
  if (!sched) {
    std::fprintf(stderr, "flyx-server: %s did not load: none served\n", w.model.c_str());
    std::fflush(stderr);
    std::lock_guard<std::mutex> lock(mu_);
    *err = error_ = switching ? naming(w.model, why) : why;
    state_ = "failed";
    return false;
  }
  const std::string name = !w.name.empty() ? w.name : f.name;
  auto sampling = std::make_shared<const apps::SamplingDefaults>(
      apps::sampling_defaults(sched->model_header(), sampling_cli_));
  log_loaded(*sched, name, load_s);
  std::fprintf(stderr, "flyx-server: sampling_defaults %s\n", sampling->log_text().c_str());
  std::fflush(stderr);
  {
    std::lock_guard<std::mutex> lock(mu_);
    served_ = {sched, name, std::move(sampling)}, fetched_ = std::move(f);
    state_ = "ready", last_ = w;
    last_.eo.allow_path = {};
  }
  save_settings(w);
  return true;
}

ojson ModelHost::status() const {
  // A slow settings drive must not hold up requests for the model already in memory.
  const ojson s = read_settings();
  std::shared_ptr<Scheduler> active_sched;
  {
    std::lock_guard<std::mutex> lock(mu_);
    active_sched = served_.sched;
  }
  ModelInfo active_model;
  bool has_active = false;
  if (active_sched) {
    TelemetrySnapshot snap;
    flyx_device_stats dev{};
    bool dev_ok = false;
    active_sched->telemetry(&snap, &dev, &dev_ok);
    if (snap.loaded) active_model = std::move(snap.model), has_active = true;
  }
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<apps::DrafterSource> active_drafters;
  if (served_.sched) {
    for (const apps::DrafterSource& d : fetched_.drafter_sources)
      if (!has_active || drafter_active(active_model.drafter, d.kind)) active_drafters.push_back(d);
  }
  std::vector<std::string> notes = notes_;
  if (served_.sched && has_active && !active_model.unreserved.empty())
    notes.push_back(unreserved_note(active_model.unreserved));
  ojson j = {{"state", state_},
             {"model", served_.sched ? ojson(served_.name) : ojson(nullptr)},
             {"target", str_or_null(target_)},
             {"error", str_or_null(error_)},
             {"notes", notes},
             {"fallback", ojson(nullptr)},
             {"degraded", ojson::array()},
             {"drafters", drafters_json(active_drafters, "from")},
             {"suggested", served_.sched
                               ? known_drafters_json(speed_model(last_.model, fetched_.model), fetched_.suggested)
                               : ojson::array()},
             {"vision_projector",
              served_.sched && served_.sched->has_vision() && !fetched_.mmproj_source.empty()
                  ? ojson({{"from", fetched_.mmproj_source},
                           {"size", fetched_.mmproj_size ? ojson(*fetched_.mmproj_size) : ojson(nullptr)}})
                  : ojson(nullptr)}};
  if (busy_) j["elapsed_s"] = (os::now_ms() - since_ms_) / 1000;
  if (state_ == "fetching")
    j["progress"] = {{"file", progress_.file}, {"done", progress_.done}, {"total", progress_.total},
                     {"bytes_per_s", progress_.bytes_per_s}, {"checking", progress_.checking}};
  if (served_.sched) j["loaded"] = want_json(last_);
  // The file served, absolute: what a library row of it is, whatever name or path the load was given ("loaded" keeps
  // that, for a reload).
  if (served_.sched && !fetched_.model.empty()) {
    std::error_code ec;
    const fs::path file = fs::absolute(to_path(fetched_.model), ec).lexically_normal();
    j["loaded_file"] = ec ? ojson(nullptr) : ojson(os::from_path(file));
  }
  j["remembered"] = s.is_object() && s.contains("last") ? s["last"] : ojson(nullptr);
  return j;
}

void log_loaded(const Scheduler& sched, const std::string& name, double load_s) {
  TelemetrySnapshot snap;
  flyx_device_stats dev{};
  bool dev_ok = false;
  sched.telemetry(&snap, &dev, &dev_ok);
  const ModelInfo& m = snap.model;
  const std::string dw = m.draft_weights.empty() ? "" : (m.draft_weights + ", ");
  std::fprintf(stderr, "flyx-server: %s on %s (%s), context %d, drafter %s (%sup to %d per round), loaded in %.1f s\n",
               name.c_str(), m.device.c_str(), m.backend.c_str(), m.max_ctx, m.drafter.c_str(), dw.c_str(), m.width,
               load_s);
  std::fprintf(stderr, "flyx-server: memory: %s; up to %d session%s\n", m.memory.c_str(),
               m.max_sessions, m.max_sessions == 1 ? "" : "s");
  std::fprintf(stderr, "flyx-server: workload %s\n", m.workload_text.c_str());
  if (m.vision) {
    std::fprintf(stderr, "flyx-server: vision: %s (%s)%s\n", m.vision_device.c_str(), m.vision_quant.c_str(),
                 m.vision_max_tokens > 0 ? (" max " + std::to_string(m.vision_max_tokens) + " tok/img").c_str() : "");
  }
  if (!m.unreserved.empty()) std::fprintf(stderr, "flyx-server: %s\n", unreserved_note(m.unreserved).c_str());
  std::fprintf(stderr, "flyx-server: chat template: %s\n",
               !m.chat_ok ? "none (chat endpoints answer 400)"
               : m.chat_native
                   ? (m.chat_format + " (its own renderer)").c_str()
                   : (m.chat_format + " (Jinja engine)").c_str());
  std::fflush(stderr);
}

}  // namespace flyx::server
