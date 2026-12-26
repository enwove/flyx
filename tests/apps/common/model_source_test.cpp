// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// apps/common/model_source: the DSpark drafter published beside a model, taken by default (wants_dspark): the one a
// GGUF on disk has beside it (dspark_beside: its name, then its header), and the default dspark-*.gguf of the model's
// repository, here a Hugging Face cache read offline.  Neither replaces a drafter that was named.  A Hub GGUF's
// drafter kind, uncached, from its first bytes read by ranged requests of a Hub on this machine (where libcurl is
// missing, not tested).
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#include "apps/common/engine_flags.h"
#include "apps/common/model_source.h"
#include "core/modelfile/readers.h"
#include "core/os/env.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "httplib/httplib.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"

namespace fs = std::filesystem;
using flyx::os::from_path;
using flyx::os::to_path;

namespace {

void set_env(const char* k, const std::string& v) {
#if defined(_WIN32)
  _wputenv_s(to_path(k).c_str(), to_path(v).c_str());
#else
  if (v.empty()) unsetenv(k);
  else setenv(k, v.c_str(), 1);
#endif
}

// A GGUF of metadata alone (no tensors): general.architecture, and for a drafter whether it is DSpark's.
void write_gguf(const fs::path& path, const std::string& arch, int markov = -1) {
  std::string b = "GGUF";
  auto u32 = [&](uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); };
  auto u64 = [&](uint64_t v) { b.append(reinterpret_cast<const char*>(&v), 8); };
  auto str = [&](const std::string& s) { u64(s.size()), b += s; };
  u32(3);
  u64(0);                  // tensors
  u64(markov < 0 ? 1 : 2);  // entries
  str("general.architecture"), u32(8), str(arch);
  if (markov >= 0) str("dflash.has_markov_context"), u32(7), b += char(markov);
  fs::create_directories(path.parent_path());
  std::ofstream(path, std::ios::binary) << b;
}

flyx::EngineOptions options(bool speculative, const std::string& drafter) {
  flyx::EngineOptions eo;
  eo.speculative = speculative;
  eo.drafter = drafter;
  return eo;
}

bool fetched(const std::string& model, const std::vector<std::string>& drafters, bool want_dspark,
             flyx::apps::Fetched* f, std::string* err) {
  return flyx::apps::fetch_model(model, drafters, false, {}, nullptr, f, err, "", false, want_dspark);
}

// A GGUF as a Hub repository holds it: general.architecture, a DSpark drafter's Markov flag (markov >= 0), an MTP
// layer count (mtp > 0), `strings` entries of a tokenizer's table of strings and `floats` of a table of 32-bit values,
// then `tail` bytes standing for the tensors.
std::string hub_gguf(const std::string& arch, int markov, uint32_t mtp, size_t strings, size_t floats, size_t tail) {
  std::string b = "GGUF";
  auto u32 = [&](uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); };
  auto u64 = [&](uint64_t v) { b.append(reinterpret_cast<const char*>(&v), 8); };
  auto str = [&](const std::string& s) { u64(s.size()), b += s; };
  u32(3);
  u64(0);
  u64(1 + (markov >= 0) + (mtp > 0) + (strings > 0) + (floats > 0));
  str("general.architecture"), u32(8), str(arch);
  if (strings) {
    str("tokenizer.ggml.tokens"), u32(9), u32(8), u64(strings);
    for (size_t i = 0; i < strings; ++i) str("tok" + std::to_string(i));
  }
  if (floats) str("tokenizer.ggml.scores"), u32(9), u32(6), u64(floats), b.append(floats * 4, '\0');
  if (markov >= 0) str("dflash.has_markov_context"), u32(7), b += char(markov);
  if (mtp > 0) str(arch + ".nextn_predict_layers"), u32(4), u32(mtp);
  return b.append(tail, '\0');
}

// A Hub on this machine (HF_ENDPOINT) with one repository of GGUFs, answering ranges of them (206), or each request
// with the whole file (200) where it serves no ranges; the requests for the files' bytes and the bytes they asked for,
// counted.
struct RangedHub {
  static constexpr const char* kRepo = "acme/Drafters-GGUF";
  const std::string commit = std::string(40, 'e');
  std::map<std::string, std::string> files;
  httplib::Server http;
  int port = 0;
  std::thread serving;
  std::atomic<int> requests{0};
  std::atomic<uint64_t> asked{0};
  std::atomic<bool> no_ranges{false};

  explicit RangedHub(std::map<std::string, std::string> held) : files(std::move(held)) {
    const std::string listing = std::string("/api/models/") + kRepo + "/revision/main";
    http.Get(listing, [this](const httplib::Request&, httplib::Response& res) {
      nlohmann::json sib = nlohmann::json::array();
      int n = 0;
      for (const auto& [path, content] : files) {
        const std::string id = std::string(63, '0') + char('1' + n++);
        sib.push_back({{"rfilename", path}, {"size", content.size()}, {"blobId", id.substr(24)},
                       {"lfs", {{"sha256", id}, {"size", content.size()}}}});
      }
      res.set_content(nlohmann::json({{"sha", commit}, {"siblings", sib}}).dump(), "application/json");
    });
    const std::string resolve = std::string("/") + kRepo + R"(/resolve/([0-9a-f]+)/(.*))";
    http.Get(resolve, [this](const httplib::Request& q, httplib::Response& res) {
      ++requests;
      const auto it = files.find(q.matches[2].str());
      if (it == files.end()) return void(res.status = 404);
      unsigned long long a = 0, b = it->second.size() - 1;
      if (no_ranges) const_cast<httplib::Request&>(q).ranges.clear();  // else httplib answers with the range (206)
      else std::sscanf(q.get_header_value("Range").c_str(), "bytes=%llu-%llu", &a, &b);
      asked += b - a + 1;
      res.set_content(it->second, "application/octet-stream");
    });
    port = http.bind_to_any_port("127.0.0.1");
    serving = std::thread([this] { http.listen_after_bind(); });
    http.wait_until_ready();
  }
  ~RangedHub() {
    http.stop();
    serving.join();
  }
};

// Whether this build's HTTP client is here: WinHTTP on Windows, else libcurl, loaded where it is installed.
bool http_client() {
#if defined(_WIN32)
  return true;
#else
  return dlopen("libcurl.so.4", RTLD_NOW) || dlopen("libcurl.4.dylib", RTLD_NOW);
#endif
}

// What GET /v1/hub/drafter says of a Hub name whose GGUF is not in the cache: the kind its header says, read from the
// file's first bytes (one ranged request of 64 KiB, or of the whole of a shorter file; where the metadata runs on, a
// tokenizer's tables, the rest of the first 16 MiB, or of a shorter file, in one more), never from its name; none
// where they do not come.  hub::gguf_metadata, which reads them, gives none for metadata past 16 MiB, and asks
// nothing where the policy refuses the file's place in the cache.
void ranged_kinds(const fs::path& tmp) {
  if (!http_client()) {
    std::printf("skip: no libcurl here, a Hub GGUF's kind by ranges not tested\n");
    return;
  }
  constexpr uint64_t kHead = 64u << 10, kMost = 16u << 20;
  RangedHub hub({{"Tokenizer-Q8_0.gguf", hub_gguf("dflash", 0, 0, 400000, 0, 12u << 20)},
                 {"Shorter-Q8_0.gguf", hub_gguf("dflash", 0, 0, 10000, 0, 256u << 10)},
                 {"Tiny-Q8_0.gguf", hub_gguf("dflash", 1, 0, 0, 0, 1000)},
                 {"Markov-Q8_0.gguf", hub_gguf("dflash", 1, 0, 0, 0, 256u << 10)},
                 {"Layers-Q8_0.gguf", hub_gguf("qwen35", -1, 1, 0, 0, 256u << 10)},
                 {"Long-Q8_0.gguf", hub_gguf("dflash", 1, 0, 1100000, 0, 0)},
                 {"Wide-Q8_0.gguf", hub_gguf("dflash", 1, 0, 0, 5u << 20, 0)}});
  set_env("HF_ENDPOINT", "http://127.0.0.1:" + std::to_string(hub.port));
  set_env("HF_TOKEN", "");
  set_env("HF_HOME", from_path(tmp / "home"));
  set_env("HF_HUB_CACHE", from_path(tmp / "cache"));
  flyx::hub::Repo r;
  std::string err;
  check(flyx::hub::describe(RangedHub::kRepo, "main", &r, &err) && !r.from_cache, "the drafters' repository: " + err);
  // What `read` gives, the requests it took and the bytes they asked for kept in `cost`.
  std::string cost;
  const auto counted = [&](auto read) {
    const int requests = hub.requests;
    const uint64_t bytes = hub.asked;
    const std::string got = read();
    cost = std::to_string(hub.requests - requests) + " requests, " + std::to_string(hub.asked - bytes) + " bytes";
    return got;
  };
  // The kind of the file named.
  const auto kind = [&](const std::string& file) {
    flyx::hub::Name n;
    return counted([&] { return flyx::hub::parse_name(r.id + ":" + file, &n) ? flyx::apps::drafter_kind(r, n) : "?"; });
  };
  const auto took = [](int requests, uint64_t bytes) {
    return std::to_string(requests) + " requests, " + std::to_string(bytes) + " bytes";
  };
  const std::string &shorter = hub.files.at("Shorter-Q8_0.gguf"), &tiny = hub.files.at("Tiny-Q8_0.gguf");
  check(hub.files.at("Tokenizer-Q8_0.gguf").size() > kMost + kHead, "the tokenized drafter's file runs past 16 MiB");
  check(shorter.size() < kMost && flyx::gguf_metadata_bytes(shorter) > kHead && tiny.size() < kHead,
        "a tokenizer's table past 64 KiB in a file shorter than 16 MiB, and a file shorter than 64 KiB");
  std::string k = kind("Markov-Q8_0.gguf");
  check(k == "dspark" && cost == took(1, kHead),
        "a DSpark drafter by its Markov flag, its header in one request of 64 KiB: " + k + ", " + cost);
  k = kind("Layers-Q8_0.gguf");
  check(k == "mtp" && cost == took(1, kHead), "a GGUF of MTP layers: mtp, one request of 64 KiB: " + k + ", " + cost);
  k = kind("Tokenizer-Q8_0.gguf");
  check(k == "dflash2" && cost == took(2, kMost),
        "DFlash2's header past 64 KiB, a tokenizer's table in it: the rest of the first 16 MiB in one more request: " +
            k + ", " + cost);
  k = kind("Shorter-Q8_0.gguf");
  check(k == "dflash2" && cost == took(2, shorter.size()),
        "a tokenizer's table past 64 KiB in a file shorter than 16 MiB: the rest of the file in one more request: " +
            k + ", " + cost);
  k = kind("Tiny-Q8_0.gguf");
  check(k == "dspark" && cost == took(1, tiny.size()),
        "a file shorter than 64 KiB: all of it in one request: " + k + ", " + cost);
  k = kind("Long-Q8_0.gguf");
  check(k.empty() && cost == took(2, kMost),
        "a table of strings running past 16 MiB: none, after two requests: " + cost);
  // What hub::gguf_metadata reads of the file at `path`, refused by `allow_path` where it is given.
  const auto metadata = [&](const std::string& path, const flyx::PathAllowFn& allow_path = {}) {
    const auto f =
        std::find_if(r.files.begin(), r.files.end(), [&](const flyx::hub::RepoFile& x) { return x.path == path; });
    return f == r.files.end() ? "?" : counted([&] { return flyx::hub::gguf_metadata(r, *f, allow_path); });
  };
  std::string m = metadata("Long-Q8_0.gguf");
  check(m.empty() && cost == took(2, kMost),
        "hub::gguf_metadata of it: none, not the 16 MiB read: " + std::to_string(m.size()) + " bytes, " + cost);
  m = metadata("Markov-Q8_0.gguf", [](std::string_view) { return false; });
  check(m.empty() && cost == took(0, 0), "a policy that refuses the file's place in the cache: none, nothing asked: " +
                                             std::to_string(m.size()) + " bytes, " + cost);
  k = kind("Wide-Q8_0.gguf");
  check(k.empty() && cost == took(1, kHead),
        "a table of fixed-size values the first 64 KiB say runs past 16 MiB: none, no second request: " + cost);
  hub.no_ranges = true;
  k = kind("Markov-Q8_0.gguf");
  check(k.empty() && cost.starts_with("1 requests"), "a mirror that answers no range, the whole file: none: " + cost);
  k = kind("Tiny-Q8_0.gguf");
  check(k == "dspark" && cost == took(1, tiny.size()),
        "from it, a file shorter than 64 KiB: its kind, the whole file being all that was asked for: " + k + ", " +
            cost);
  hub.no_ranges = false;
  set_env("HF_HUB_OFFLINE", "1");
  k = kind("Markov-Q8_0.gguf");
  check(k.empty() && cost == took(0, 0), "offline: none, nothing asked: " + cost);
  set_env("HF_HUB_OFFLINE", "");
  set_env("HF_ENDPOINT", "");
  set_env("HF_HOME", "");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const fs::path assets = to_path(argv[1]);
  auto fixture = [&](const char* file, const fs::path& dst) {
    fs::create_directories(dst.parent_path());
    fs::copy_file(assets / file, dst, fs::copy_options::overwrite_existing);
  };
  flyx::test::print_passes = true;
  // When a DSpark drafter is taken without being named: the default (auto) with no drafter file, dspark, all.
  const std::vector<std::string> none, one = {"dflash2-drafter"};
  using flyx::apps::wants_dspark;
  check(wants_dspark(options(true, ""), none) && wants_dspark(options(true, "dspark"), none) &&
            wants_dspark(options(true, "all"), none) && wants_dspark(options(true, "dspark"), one) &&
            wants_dspark(options(true, "all"), one),
        "a DSpark drafter is taken by default, and with --drafter dspark or all");
  check(!wants_dspark(options(true, ""), one) && !wants_dspark(options(true, "mtp"), none) &&
            !wants_dspark(options(true, "dflash2"), none) && !wants_dspark(options(true, "none"), none) &&
            !wants_dspark(options(false, ""), none) && !wants_dspark(options(true, "bogus"), none),
        "and not beside a named drafter file in auto, nor with mtp, dflash2, none, --no-spec");

  const fs::path tmp = fs::temp_directory_path() / ("flyx-model-source-test-" + std::to_string(flyx::os::process_id()));
  std::error_code ec;
  fs::remove_all(tmp, ec);

  // On disk: the model's name without its quantization, then the header, choose.
  const fs::path dir = tmp / "models";
  const fs::path model = dir / "Ink-Tiny-UD-Q4_K_M.gguf", other = dir / "Other-Q4_K_M.gguf";
  const fs::path drafter = dir / "dspark-Ink-Tiny-Q8_0.gguf";
  fixture("tiny_inkling2_bf16.gguf", model);
  write_gguf(other, "inkling2_loop");
  fixture("dspark-tiny-q8.gguf", drafter);
  write_gguf(dir / "dspark-Ink-Tiny-A.gguf", "dflash", 0);   // a DFlash2 drafter by its header
  write_gguf(dir / "dspark-Ink-TinyX-Q8_0.gguf", "dflash", 1);  // another model's name
  write_gguf(dir / "dspark-Ink-Tiny-B.txt", "dflash", 1);       // not a GGUF by its name
  flyx::apps::Fetched f;
  std::string err;
  check(fetched(from_path(other), {}, true, &f, &err) && f.drafters.empty() &&
            fetched(from_path(drafter), {}, true, &f, &err) && f.drafters.empty(),
        "none beside a model no DSpark drafter is named after (nor beside a drafter)");
  bool ok = fetched(from_path(model), {}, true, &f, &err);
  check(ok && f.drafters == std::vector<std::string>{from_path(drafter)} && f.drafter_sources.size() == 1 &&
            f.drafter_sources[0].kind == "dspark" && f.drafter_sources[0].from == from_path(drafter) &&
            f.drafter_sources[0].size == fs::file_size(drafter),
        "fetch_model attaches it to the model on disk" + (ok ? "" : ": " + err));
  ok = fetched(from_path(model), {}, false, &f, &err);
  check(ok && f.drafters.empty() && f.drafter_sources.empty(), "not when it is not wanted");
  auto loads_dspark = [&] {
    flyx::EngineOptions eo;
    eo.backend = "cpu_ref";
    eo.drafter_files = f.drafters;
    flyx::Engine engine;
    return engine.load(f.model, eo, &err) && std::string(engine.drafter()) == "dspark";
  };
  const auto alternate = dir / "dspark-Ink-Tiny-Q8_0_Alternate.gguf";
  fixture("dspark-tiny-bf16.gguf", alternate);
  fixture("dspark_excess_heads.gguf", drafter);  // valid Markov header, incompatible DSpark dimensions
  ok = fetched(from_path(model), {}, true, &f, &err);
  check(ok && f.drafters == std::vector<std::string>{from_path(alternate)} && loads_dspark(),
        "local discovery retries a target-incompatible drafter and loads DSpark: " + err);
  const fs::path named = tmp / "elsewhere" / "dspark-mine.gguf";
  write_gguf(named, "dflash", 1);
  ok = fetched(from_path(model), {from_path(named)}, true, &f, &err);
  check(ok && f.drafters == std::vector<std::string>{from_path(named)} && f.drafter_sources.size() == 1 &&
            f.drafter_sources[0].kind == "dspark",
        "a DSpark drafter named is the one taken, none other beside it");

  // A repository in the Hugging Face cache, read offline: the default dspark-*.gguf beside its GGUFs.
  set_env("HF_HUB_CACHE", from_path(tmp / "cache"));
  set_env("HF_HUB_OFFLINE", "1");
  auto cached_repo = [&](const std::string& name, const std::vector<std::pair<std::string, int>>& dsparks) {
    const std::string commit(40, 'c');
    const fs::path repo = tmp / "cache" / ("models--acme--" + name);
    fs::create_directories(repo / "refs");
    std::ofstream(repo / "refs" / "main", std::ios::binary) << commit;
    const fs::path snap = repo / "snapshots" / commit;
    fixture("tiny_inkling2_bf16.gguf", snap / "Ink-Tiny-Q4_K_M.gguf");
    for (const auto& [file, markov] : dsparks) {
      if (markov == 1) fixture("dspark-tiny-q8.gguf", snap / file);
      else write_gguf(snap / file, "dflash", markov);
    }
    return "acme/" + name;
  };
  const std::string repo = cached_repo("Ink-Tiny-GGUF", {{"dspark-Ink-Tiny-Q8_0.gguf", 1}, {"dspark-Ink-Tiny-Z.gguf", 1}});
  ok = fetched(repo + ":Q4_K_M", {}, true, &f, &err);
  check(ok && fs::path(to_path(f.model)).filename() == "Ink-Tiny-Q4_K_M.gguf" && f.drafters.size() == 1 &&
            fs::path(to_path(f.drafters[0])).filename() == "dspark-Ink-Tiny-Q8_0.gguf" &&
            f.drafter_sources.size() == 1 && f.drafter_sources[0].kind == "dspark" &&
            f.drafter_sources[0].from == repo + "/dspark-Ink-Tiny-Q8_0.gguf",
        "fetch_model attaches the repository's default DSpark file" + (ok ? "" : ": " + err));
  ok = fetched(repo + ":Q4_K_M", {}, false, &f, &err);
  check(ok && f.drafters.empty(), "not when it is not wanted (" + std::string(ok ? "" : err) + ")");
  {  // a repository of packed files (flyx pack) beside a DSpark file: a tier takes none beside it, one found would
     // count as named and keep the file's recommended drafter out
    const std::string commit(40, 'c');
    const fs::path cached = tmp / "cache" / "models--acme--Ink-Tiny-flyx";
    fs::create_directories(cached / "refs");
    std::ofstream(cached / "refs" / "main", std::ios::binary) << commit;
    const fs::path snap = cached / "snapshots" / commit;
    fixture("dspark-tiny-q8.gguf", snap / "dspark-Ink-Tiny-Q8_0.gguf");
    flyx::ModelFile gguf;
    check(gguf.open(from_path(model), &err) &&
              flyx::modelfile::write_packed(gguf, {}, from_path(snap / "Ink-Tiny-Q4_K_M.flyx"), &err),
          "the model packed: " + err);
    ok = fetched("acme/Ink-Tiny-flyx:Q4_K_M", {}, true, &f, &err);
    check(ok && fs::path(to_path(f.model)).filename() == "Ink-Tiny-Q4_K_M.flyx" && f.drafters.empty(),
          "a packed file: no DSpark drafter taken beside it" + (ok ? "" : ": " + err));
  }
  {  // a repository of .flyx tiers with a flyx-tiers.json: a name without a tier takes the one it picks for the card
    const std::string commit(40, 'c');
    const fs::path cached = tmp / "cache" / "models--acme--Ink-Tiers-flyx";
    fs::create_directories(cached / "refs");
    std::ofstream(cached / "refs" / "main", std::ios::binary) << commit;
    const fs::path snap = cached / "snapshots" / commit;
    fs::create_directories(snap);
    flyx::ModelFile gguf;
    check(gguf.open(from_path(model), &err) &&
              flyx::modelfile::write_packed(gguf, {}, from_path(snap / "Ink-Tiny-Q4_K_M.flyx"), &err) &&
              flyx::modelfile::write_packed(gguf, {}, from_path(snap / "Ink-Tiny-Q8_0.flyx"), &err),
          "two tiers packed: " + err);
    const auto manifest = [&](const std::string& text) {
      std::ofstream(snap / "flyx-tiers.json", std::ios::binary | std::ios::trunc) << text;
    };
    manifest(R"({"format": 1, "rams": [16, 32], "smaller": "acme/Ink-Smaller-flyx", "cards": [
        {"vram_gb": 16, "card_mib": 16303, "headless": false,
         "quality": {"file": "Ink-Tiny-Q8_0.flyx", "drafter": "mtp", "ctx": {"16": 4096, "32": 8192}},
         "long_context": {"file": "Ink-Tiny-Q4_K_M.flyx", "drafter": "none", "ctx": {"16": 16384, "32": 32768}}}]})");
    const auto tiered = [&](const std::string& name, uint64_t gpu_mib, bool prefer_quality) {
      const flyx::apps::TierChoice tier{prefer_quality, [gpu_mib] {
                                          return flyx::apps::Machine{gpu_mib, true, 32ull << 30, {}};
                                        }};
      return flyx::apps::fetch_model(name, {}, false, {}, nullptr, &f, &err, "", false, false, "", {}, {}, tier);
    };
    const auto file_of = [&] { return from_path(fs::path(to_path(f.model)).filename()); };
    ok = tiered("acme/Ink-Tiers-flyx", 16303, false);
    check(ok && file_of() == "Ink-Tiny-Q4_K_M.flyx" && !f.notes.empty() &&
              f.notes[0] == "16 GB card (16303 MiB, a display on it), 32 GB RAM: Q4_K_M, 32768 tokens, no drafter "
                            "(long context; --prefer quality: Q8_0, 8192 tokens)",
          "no tier named: the manifest's long-context tier, and why" + (ok ? ": " + f.notes[0] : ": " + err));
    check(ok && f.tier_drafter == "none", "a pick measured decoding plainly: none to draft with: " + f.tier_drafter);
    ok = tiered("acme/Ink-Tiers-flyx", 16303, true);
    check(ok && file_of() == "Ink-Tiny-Q8_0.flyx", "--prefer quality: its quality tier" + (ok ? "" : ": " + err));
    check(ok && f.tier_drafter == "mtp", "the quality pick's drafter, as measured on the card: " + f.tier_drafter);
    ok = tiered("acme/Ink-Tiers-flyx", 8151, false);
    check(!ok && err.find("this card (8151 MiB) is smaller than the smallest this repository was measured for "
                          "(16303 MiB); try acme/Ink-Smaller-flyx") != std::string::npos &&
              err.find("holds several .flyx files: name one") != std::string::npos &&
              err.find("acme/Ink-Tiers-flyx:Q8_0") != std::string::npos,
          "a card too small: the smaller repository named, the tiers listed: " + err);
    ok = tiered("acme/Ink-Tiers-flyx", 0, false);
    check(!ok && err.find("holds several .flyx files: name one") != std::string::npos,
          "no GPU: a tier is to be named, as without a manifest: " + err);
    ok = flyx::apps::fetch_model("acme/Ink-Tiers-flyx", {}, false, {}, nullptr, &f, &err, "", false, false);
    check(!ok && err.find("holds several .flyx files: name one") != std::string::npos,
          "no machine to choose by (flyx tokenize): a tier is to be named: " + err);
    manifest(R"({"format": 2, "cards": []})");
    ok = tiered("acme/Ink-Tiers-flyx:Q8_0", 16303, false);
    check(ok && file_of() == "Ink-Tiny-Q8_0.flyx", "a tier named: the manifest is not read" + (ok ? "" : ": " + err));
    check(ok && f.tier_drafter.empty(), "a tier named: no drafter from the manifest: " + f.tier_drafter);
    ok = tiered("acme/Ink-Tiers-flyx", 16303, false);
    check(!ok && err.starts_with("acme/Ink-Tiers-flyx: flyx-tiers.json: format 2, and this flyx reads format 1. ") &&
              err.find("acme/Ink-Tiers-flyx:Q4_K_M") != std::string::npos,
          "a manifest of another format refused, the tiers listed: " + err);
    manifest(R"({"format": 1, "rams": [16], "cards": [{"vram_gb": 16, "card_mib": 16303, "headless": false,
        "long_context": {"file": "Ink-Tiny-Q2_K.flyx", "drafter": "mtp", "ctx": {"16": 16384}}}]})");
    ok = tiered("acme/Ink-Tiers-flyx", 16303, false);
    check(!ok && err.find("flyx-tiers.json picks Ink-Tiny-Q2_K.flyx for this machine (16 GB card") !=
                     std::string::npos &&
              err.find("which is not in the cache, and the Hub is not reached") != std::string::npos &&
              err.find("acme/Ink-Tiers-flyx:Q8_0") != std::string::npos,
          "from the cache: a pick not fetched refused, not another tier served; the cached tiers listed: " + err);
    manifest(R"({"format": 1, "rams": [16], "cards": [{"vram_gb": 16, "card_mib": 16303, "headless": false,
        "long_context": {"file": "sub/Ink-Tiny-Q2_K.flyx", "drafter": "mtp", "ctx": {"16": 16384}}}]})");
    ok = tiered("acme/Ink-Tiers-flyx", 16303, false);
    check(!ok && err.find("names sub/Ink-Tiny-Q2_K.flyx, which is no .flyx tier at the repository's top") !=
                     std::string::npos,
          "from the cache: a file that is no .flyx at the top refused: " + err);

    // No GPU: the manifest is not read (a CPU-only load chooses nothing by it), a broken one included.
    manifest(R"({"format": 2, "cards": []})");
    ok = tiered("acme/Ink-Tiers-flyx", 0, false);
    check(!ok && err.find("holds several .flyx files: name one") != std::string::npos &&
              err.find("format 2") == std::string::npos,
          "no GPU: the manifest not read, a tier to be named: " + err);
    // A backend that did not open: its reason, not a bare request to name a tier.
    const flyx::apps::TierChoice unprobed{false, [] {
                                            flyx::apps::Machine m;
                                            m.probe_error = "libcudart.so.13: cannot open shared object file";
                                            return m;
                                          }};
    ok = flyx::apps::fetch_model("acme/Ink-Tiers-flyx", {}, false, {}, nullptr, &f, &err, "", false, false, "", {}, {},
                                 unprobed);
    check(!ok && err.find("no backend opened to tell it (libcudart.so.13: cannot open shared object file)") !=
                     std::string::npos &&
              err.find("holds several .flyx files: name one") != std::string::npos,
          "a backend that did not open: why, then the tiers listed: " + err);

    // From the cache with one tier fetched (another listed by the manifest only): the manifest still chooses, its
    // drafter included, rather than the one cached file served as a repository's only tier.
    fs::remove(snap / "Ink-Tiny-Q4_K_M.flyx");
    manifest(R"({"format": 1, "rams": [16, 32], "cards": [
        {"vram_gb": 16, "card_mib": 16303, "headless": false,
         "quality": {"file": "Ink-Tiny-Q8_0.flyx", "drafter": "mtp", "ctx": {"16": 4096, "32": 8192}},
         "long_context": {"file": "Ink-Tiny-Q4_K_M.flyx", "drafter": "none", "ctx": {"16": 16384, "32": 32768}}}]})");
    ok = tiered("acme/Ink-Tiers-flyx", 16303, true);
    check(ok && file_of() == "Ink-Tiny-Q8_0.flyx" && f.tier_drafter == "mtp" && !f.notes.empty(),
          "from the cache, one tier fetched: the manifest's pick and its drafter, the tier it names not fetched "
          "no refusal" + (ok ? ": " + f.tier_drafter : ": " + err));
    ok = tiered("acme/Ink-Tiers-flyx", 16303, false);
    check(!ok && err.find("picks Ink-Tiny-Q4_K_M.flyx for this machine") != std::string::npos &&
              err.find("Name a tier (acme/Ink-Tiers-flyx:QUANT); it has:\n  acme/Ink-Tiers-flyx:Q8_0") !=
                  std::string::npos,
          "from the cache, the pick not fetched and one other tier: refused, that tier listed: " + err);
    // From the cache with no tier at the top (one in a directory): the manifest picks, and its pick is refused
    // rather than the file in the directory served.
    fs::create_directories(snap / "sub");
    fs::rename(snap / "Ink-Tiny-Q8_0.flyx", snap / "sub" / "Ink-Tiny-Q8_0.flyx");
    ok = tiered("acme/Ink-Tiers-flyx", 16303, true);
    check(!ok && err.find("picks Ink-Tiny-Q8_0.flyx for this machine") != std::string::npos &&
              err.find("No name loads its .flyx file, sub/Ink-Tiny-Q8_0.flyx: download it and run it by its path") !=
                  std::string::npos,
          "from the cache, a file in a directory alone: the manifest's pick refused, not that file served: " + err);
    // The pick beside a file whose name differs from it in case alone (a case-sensitive file system holds both):
    // refused, saying so, neither served.  A case-insensitive one keeps one file: nothing to check there.
    fs::copy_file(snap / "sub" / "Ink-Tiny-Q8_0.flyx", snap / "Ink-Tiny-Q8_0.flyx");
    std::ofstream(snap / "ink-tiny-q8_0.flyx", std::ios::binary) << "x";
    size_t top = 0;
    for (const auto& e : fs::directory_iterator(snap)) top += e.path().extension() == ".flyx";
    if (top == 2) {
      ok = tiered("acme/Ink-Tiers-flyx", 16303, true);
      check(!ok && err.find("picks Ink-Tiny-Q8_0.flyx for this machine") != std::string::npos &&
                err.find("which is one name with another of its paths on a case-insensitive file system: neither is "
                         "served") !=
                    std::string::npos,
            "from the cache, the pick beside a name that differs in case alone: refused, saying so: " + err);
    }
    // From the cache, with the Hub's paths that are one name on a case-insensitive file system kept beside it
    // (flyx-aliased/<commit>), the cache holding one spelling of each: a repository of its own each.
    const auto aliased_repo = [&](const std::string& name, const std::string& record, const std::string& tier,
                                  const std::string& manifest_name, const std::string& pick) {
      const fs::path dir = tmp / "cache" / ("models--acme--" + name), at = dir / "snapshots" / commit;
      fs::create_directories(dir / "refs");
      fs::create_directories(dir / "flyx-aliased");
      fs::create_directories(at);
      std::ofstream(dir / "refs" / "main", std::ios::binary) << commit;
      std::ofstream(dir / "flyx-aliased" / commit, std::ios::binary) << record;
      flyx::ModelFile packed;
      check(packed.open(from_path(model), &err) &&
                flyx::modelfile::write_packed(packed, {}, from_path(at / tier), &err),
            name + ": its tier packed: " + err);
      std::ofstream(at / manifest_name, std::ios::binary)
          << R"({"format": 1, "rams": [16], "cards": [{"vram_gb": 16, "card_mib": 16303, "headless": false,
                 "long_context": {"file": ")" + pick + R"(", "drafter": "mtp", "ctx": {"16": 16384}}}]})";
      return "acme/" + name;
    };
    // The manifest the Hub lists beside FLYX-TIERS.JSON, the cache holding that: neither read, nor its tier served
    // as by a repository with no manifest.
    ok = tiered(aliased_repo("Ink-Cased-Manifest-flyx", R"(["FLYX-TIERS.JSON","flyx-tiers.json"])",
                             "Ink-Tiny-Q4_K_M.flyx", "FLYX-TIERS.JSON", "Ink-Tiny-Q4_K_M.flyx"),
                16303, false);
    check(!ok && err.find("flyx-tiers.json is one name with another of its paths on a case-insensitive file system: "
                          "neither is read") != std::string::npos,
          "from the cache, a manifest one name with another: refused, not taken as no manifest: " +
              (ok ? file_of() : err));
    // The pick beside Ink-Tiny-Q8_0.flyx. (Win32's trailing dot), the cache's one .flyx file: refused, and no word
    // of running it by its path (that is for a file no name loads alone, in a directory).
    ok = tiered(aliased_repo("Ink-Dotted-flyx", R"(["Ink-Tiny-Q8_0.flyx","Ink-Tiny-Q8_0.flyx."])",
                             "Ink-Tiny-Q8_0.flyx", "flyx-tiers.json", "Ink-Tiny-Q8_0.flyx"),
                16303, false);
    check(!ok && err.find("which is one name with another of its paths on a case-insensitive file system") !=
                     std::string::npos &&
              err.find("run it by its path") == std::string::npos &&
              err.find("Ink-Tiny-Q8_0.flyx  (") != std::string::npos,
          "from the cache, the pick one name with a path that is no .flyx: refused, no run-by-path hint: " + err);
  }
  const std::string plain = cached_repo("Ink-Plain-GGUF", {{"dspark-Ink-Tiny-Q8_0.gguf", 0}});
  ok = fetched(plain + ":Q4_K_M", {}, true, &f, &err);
  bool said = false;
  for (const std::string& n : f.notes) said = said || n.find("is not a DSpark drafter") != std::string::npos;
  check(ok && f.drafters.empty() && said, "a dspark-*.gguf whose header is not a DSpark drafter's is not taken");
  const std::string fallback = cached_repo("Ink-Fallback-GGUF", {{"dspark-Ink-Tiny-Q8_0_Alternate.gguf", 1}});
  flyx::hub::Repo fr;
  check(flyx::hub::in_cache(fallback, "main", &fr), "fallback snapshot exists");
  const fs::path fd = to_path(flyx::hub::snapshot_dir(fr));
  fixture("dspark_excess_heads.gguf", fd / "dspark-Ink-Tiny-Q8_0.gguf");
  std::ofstream(fd / "dspark-Ink-Tiny-Q8_0_A.gguf", std::ios::binary) << "GGUF";
  ok = fetched(fallback + ":Q4_K_M", {}, true, &f, &err);
  const auto noted = [&](std::string_view why) {
    return std::any_of(f.notes.begin(), f.notes.end(), [&](const auto& note) { return note.find(why) != note.npos; });
  };
  check(ok && f.drafter_sources.size() == 1 &&
            f.drafter_sources.front().from == fallback + "/dspark-Ink-Tiny-Q8_0_Alternate.gguf" &&
            noted("invalid DSpark drafter dimensions") && noted("Q8_0_A.gguf is not a DSpark drafter") && loads_dspark(),
        "Hub discovery retries an incompatible drafter and a truncated header, then loads DSpark: " + err);

  // A companion one name with another of the repository's paths on a case-insensitive file system (the Hub's paths
  // kept beside the cache, flyx-aliased/<commit>, the cache holding one spelling): no name serves it (fetch refuses
  // it), so the load passes it over for the next of its kind, as GET /v1/hub/files lists none.
  const auto aliased_companions = [&](const std::string& name, const std::string& record,
                                      const std::vector<std::string>& mtps, const std::vector<std::string>& dsparks,
                                      const std::vector<std::string>& projectors = {}) {
    const std::string at = cached_repo(name, {});
    flyx::hub::Repo cr;
    check(flyx::hub::in_cache(at, "main", &cr), name + " is in the cache");
    const fs::path snap = to_path(flyx::hub::snapshot_dir(cr));
    const fs::path records = snap.parent_path().parent_path() / "flyx-aliased";
    for (const std::string& m : mtps) write_gguf(snap / m, "inkling2_loop");
    for (const std::string& d : dsparks) fixture("dspark-tiny-q8.gguf", snap / d);
    for (const std::string& p : projectors) write_gguf(snap / p, "clip");
    fs::create_directories(records);
    std::ofstream(records / cr.commit, std::ios::binary) << record;
    return at;
  };
  const std::string mtp_repo =
      aliased_companions("Ink-Aliased-MTP-GGUF", R"(["MTP/mtp-Ink-Tiny-Q4_0.gguf","MTP/MTP-INK-TINY-Q4_0.GGUF"])",
                         {"MTP/mtp-Ink-Tiny-Q4_0.gguf", "MTP/mtp-Ink-Tiny-Q8_0.gguf"}, {});
  ok = flyx::apps::fetch_model(mtp_repo + ":Q4_K_M", {}, true, {}, nullptr, &f, &err, "", false, false);
  check(ok && f.drafters.size() == 1 && to_path(f.drafters[0]).filename() == "mtp-Ink-Tiny-Q8_0.gguf" &&
            f.drafter_sources.size() == 1 && f.drafter_sources[0].kind == "mtp" &&
            f.drafter_sources[0].from == mtp_repo + "/MTP/mtp-Ink-Tiny-Q8_0.gguf",
        "an MTP file one name with another: passed over for the next" + (ok ? "" : ": " + err));
  const std::string lone_mtp =
      aliased_companions("Ink-Aliased-Lone-MTP-GGUF", R"(["MTP/mtp-Ink-Tiny-Q4_0.gguf","MTP/MTP-INK-TINY-Q4_0.GGUF"])",
                         {"MTP/mtp-Ink-Tiny-Q4_0.gguf"}, {});
  ok = flyx::apps::fetch_model(lone_mtp + ":Q4_K_M", {}, true, {}, nullptr, &f, &err, "", false, false);
  check(ok && f.drafters.empty() && f.drafter_sources.empty(),
        "the only MTP file one name with another: the model loads without it" + (ok ? "" : ": " + err));
  const std::string dspark_repo =
      aliased_companions("Ink-Aliased-DSpark-GGUF", R"(["DSPARK-INK-TINY-Q8_0.GGUF","dspark-Ink-Tiny-Q8_0.gguf"])", {},
                         {"dspark-Ink-Tiny-Q8_0.gguf", "dspark-Ink-Tiny-Z.gguf"});
  ok = fetched(dspark_repo + ":Q4_K_M", {}, true, &f, &err);
  check(ok && f.drafter_sources.size() == 1 && f.drafter_sources[0].kind == "dspark" &&
            f.drafter_sources[0].from == dspark_repo + "/dspark-Ink-Tiny-Z.gguf",
        "the default DSpark file one name with another: passed over for the next" + (ok ? "" : ": " + err));
  // The projector the repository prefers (BF16 before F16, hub::mmproj_file) one name with another: the F16 one.
  const std::string mmproj_repo =
      aliased_companions("Ink-Aliased-Mmproj-GGUF", R"(["MMPROJ-INK-TINY-BF16.GGUF","mmproj-Ink-Tiny-BF16.gguf"])", {},
                         {}, {"mmproj-Ink-Tiny-BF16.gguf", "mmproj-Ink-Tiny-F16.gguf"});
  ok = flyx::apps::fetch_model(mmproj_repo + ":Q4_K_M", {}, false, {}, nullptr, &f, &err, "", true, false);
  check(ok && to_path(f.mmproj).filename() == "mmproj-Ink-Tiny-F16.gguf" &&
            f.mmproj_source == mmproj_repo + "/mmproj-Ink-Tiny-F16.gguf",
        "the preferred projector one name with another: passed over for the next" + (ok ? "" : ": " + err));

  // A remote listing and a cold snapshot. Local blobs stand in for completed transfers to keep this test offline.
  const auto split_repo = cached_repo("Ink-Split-GGUF", {});
  const std::string first = "dspark-Ink-Q8_0-00001-of-00002.gguf", second = "dspark-Ink-Q8_0-00002-of-00002.gguf";
  flyx::hub::Repo cold;
  check(flyx::hub::in_cache(split_repo, "main", &cold), "split model cache exists");
  cold.from_cache = false;
  const auto snap = to_path(flyx::hub::snapshot_dir(cold));
  const auto blobs = snap.parent_path().parent_path() / "blobs";
  const std::string id1(40, 'a'), id2(40, 'b');
  fixture("dspark-tiny-q8.gguf", blobs / id1);
  write_gguf(blobs / id2, "dflash");
  cold.files.push_back({second, fs::file_size(blobs / id2), "", id2});
  cold.files.push_back({first, fs::file_size(blobs / id1), "", id1});
  const auto choices = flyx::apps::hub_ggufs(cold);
  const auto* split = flyx::apps::preferred_companion(choices, "dspark");
  std::vector<std::string> paths;
  check(split && !split->cached && split->choice.file.path == first && split->choice.parts.size() == 2 &&
            flyx::hub::fetch(cold, split->choice.parts, &paths, {}, nullptr, &err) &&
            fs::exists(snap / first) && fs::exists(snap / second), "cold snapshot receives both DSpark shards");
  uint64_t fetched_bytes = 0;
  ok = flyx::apps::fetch_model(split_repo + ":Q4_K_M", {}, false,
                              [&](const flyx::hub::Progress& p) { fetched_bytes = p.total; },
                              nullptr, &f, &err, "", false, true);
  const auto total = fs::file_size(blobs / id1) + fs::file_size(blobs / id2);
  check(ok && f.drafters.size() == 1 && to_path(f.drafters.front()) == snap / first &&
            f.drafter_sources.size() == 1 && f.drafter_sources.front().size == total && fetched_bytes == total,
        "auto-fetch requests and reports the complete split");

  const auto neutral_repo = cached_repo("Ink-Neutral-GGUF", {{"helper-Q8_0.gguf", 1}});
  ok = fetched(neutral_repo + ":Q4_K_M", {}, true, &f, &err);
  check(ok && f.drafter_sources.size() == 1 && f.drafter_sources.front().from == neutral_repo + "/helper-Q8_0.gguf",
        "a cached Markov header identifies a neutral-name companion");

  // The repository's MTP file (MTP/mtp-*.gguf, where unsloth keeps a GGUF's MTP layer) for a GGUF without the layer,
  // unless an MTP drafter is named: Gemma 4's assistant, a directory whose config makes it --drafter's mtp, is the one
  // taken (both would be refused as two MTP drafters).
  {
    const std::string commit(40, 'f');
    const fs::path repo_dir = tmp / "cache" / "models--acme--Gem-Tiny-GGUF", snap = repo_dir / "snapshots" / commit;
    fs::create_directories(repo_dir / "refs");
    std::ofstream(repo_dir / "refs" / "main", std::ios::binary) << commit;
    write_gguf(snap / "Gem-Tiny-Q4_K_M.gguf", "gemma4");
    write_gguf(snap / "MTP" / "mtp-Gem-Tiny-Q8_0.gguf", "gemma4-assistant");
    const fs::path assistant = tmp / "gemma4-assistant";
    fs::create_directories(assistant);
    std::ofstream(assistant / "config.json", std::ios::binary) << R"({"architectures": ["Gemma4AssistantForCausalLM"]})";
    check(flyx::apps::drafter_kind(from_path(assistant)) == "mtp", "Gemma 4's assistant's directory: --drafter mtp");
    auto with_mtp = [&](const std::vector<std::string>& named) {
      return flyx::apps::fetch_model("acme/Gem-Tiny-GGUF:Q4_K_M", named, /*want_mtp=*/true, {}, nullptr, &f, &err, "",
                                     false, false);
    };
    ok = with_mtp({});
    check(ok && f.drafters.size() == 1 && fs::path(to_path(f.drafters[0])).filename() == "mtp-Gem-Tiny-Q8_0.gguf" &&
              f.drafter_sources.size() == 1 && f.drafter_sources[0].kind == "mtp",
          "a GGUF without the MTP layer takes its repository's MTP file" + (ok ? "" : ": " + err));
    ok = with_mtp({from_path(assistant)});
    check(ok && f.drafters == std::vector<std::string>{from_path(assistant)} && f.drafter_sources.size() == 1 &&
              f.drafter_sources[0].kind == "mtp",
          "Gemma 4's assistant named: the one MTP drafter taken, not the repository's MTP file beside it" +
              (ok ? "" : ": " + err));
  }

  flyx::hub::Repo generic;
  generic.id = "acme/Generic";
  generic.commit = std::string(40, 'd');
  generic.info.gguf_architecture = "dflash";
  generic.files = {{"helper.gguf", 0, "", ""}};
  auto listing = flyx::apps::hub_ggufs(generic);
  check(listing.size() == 1 && !listing[0].cached && listing[0].cls.kind == "drafter" &&
            listing[0].cls.drafter_kind.empty(), "uncached dflash GGUF is a selectable drafter of unknown type");
  // What GET /v1/hub/drafter says of a name the dashboard was given: the selected file's own kind, as its header says
  // (offline here: none until the file is in the cache; online, its first bytes read from the Hub, ranged_kinds),
  // never DFlash2 for the repository's architecture.
  flyx::hub::Name generic_name;
  check(flyx::hub::parse_name(generic.id, &generic_name) && flyx::apps::drafter_kind(generic, generic_name).empty(),
        "offline, a Hub name's uncached dflash GGUF is of unknown kind, not DFlash2 by its repository's architecture");
  write_gguf(to_path(flyx::hub::snapshot_dir(generic)) / "helper.gguf", "dflash", 1);
  listing = flyx::apps::hub_ggufs(generic);
  check(listing.size() == 1 && listing[0].cached && listing[0].cls.drafter_kind == "dspark",
        "cached selection uses the same file's Markov header");
  check(flyx::apps::drafter_kind(generic, generic_name) == "dspark", "and so does the Hub name's kind once cached");
  {
    flyx::hub::Repo plain_dflash = generic;
    plain_dflash.id = "acme/Generic-DFlash2";
    flyx::hub::Name n;
    write_gguf(to_path(flyx::hub::snapshot_dir(plain_dflash)) / "helper.gguf", "dflash", 0);
    check(flyx::hub::parse_name(plain_dflash.id, &n) && flyx::apps::drafter_kind(plain_dflash, n) == "dflash2",
          "a cached dflash GGUF without the Markov flag is DFlash2's");
    flyx::hub::Repo named = generic;
    named.id = "acme/Named-DSpark";
    named.files = {{"dspark-Ink-Q8_0.gguf", 0, "", ""}};
    check(flyx::hub::parse_name(named.id, &n) && flyx::apps::drafter_kind(named, n).empty(),
          "an uncached dspark-*.gguf is of unknown kind too: no kind from a name");
    // What a picked companion may tell a load (GET /v1/hub/files' drafter_kind): the cached header's kind alone; the
    // list's kind of an uncached file can be its name's guess.
    const auto named_listing = flyx::apps::hub_ggufs(named);
    check(named_listing.size() == 1 && named_listing[0].cls.drafter_kind == "dspark" &&
              named_listing[0].header_drafter_kind().empty(),
          "a misleadingly named uncached companion: listed as its name says, the list naming no mode for a load");
    check(listing.size() == 1 && listing[0].header_drafter_kind() == "dspark",
          "a cached one: the mode its header says");
    // A repository with a drafter's config (DFlash2) and a GGUF of another kind beside it, the GGUF named: the
    // selected file's own header (Markov: DSpark), not the repository's config.
    flyx::hub::Repo mixed = generic;
    mixed.id = "acme/Mixed-Drafters";
    mixed.architectures = {"DFlash2DraftModel"};
    mixed.files = {{"config.json", 0, "", ""}, {"model.safetensors", 0, "", ""}, {"dspark-Mixed-Q8_0.gguf", 0, "", ""}};
    flyx::hub::Name whole, gguf_named;
    check(flyx::hub::parse_name(mixed.id, &whole) && flyx::hub::parse_name(mixed.id + ":dspark-Mixed-Q8_0.gguf", &gguf_named),
          "the mixed repository's names parse");
    check(flyx::apps::drafter_kind(mixed, gguf_named).empty(), "its uncached GGUF named: unknown, not its config's DFlash2");
    write_gguf(to_path(flyx::hub::snapshot_dir(mixed)) / "dspark-Mixed-Q8_0.gguf", "dflash", 1);
    check(flyx::apps::drafter_kind(mixed, gguf_named) == "dspark", "cached: its own header's DSpark");
    check(flyx::apps::drafter_kind(mixed, whole) == "dflash2",
          "the repository named alone selects its config and safetensors: the config's DFlash2");
    // A cached mtp-*.gguf whose header is an ordinary model's, no MTP layers in it: listed as MTP by its name, but
    // neither GET /v1/hub/files' drafter_kind nor GET /v1/hub/drafter tells a load it is one.
    flyx::hub::Repo mtp_named = generic;
    mtp_named.id = "acme/Mtp-Named";
    mtp_named.files = {{"mtp-Tiny-Q8_0.gguf", 0, "", ""}};
    write_gguf(to_path(flyx::hub::snapshot_dir(mtp_named)) / "mtp-Tiny-Q8_0.gguf", "qwen35");
    const auto mtp_listing = flyx::apps::hub_ggufs(mtp_named);
    flyx::hub::Name mtp_name;
    check(mtp_listing.size() == 1 && mtp_listing[0].cached && mtp_listing[0].cls.drafter_kind == "mtp" &&
              mtp_listing[0].header_drafter_kind().empty(),
          "a cached mtp-*.gguf with no MTP layers: MTP by its name in the list, no mode for a load");
    check(flyx::hub::parse_name(mtp_named.id + ":mtp-Tiny-Q8_0.gguf", &mtp_name) &&
              flyx::apps::drafter_kind(mtp_named, mtp_name).empty(),
          "and the Hub name's kind the same: none");
    // The same file in a folder of this machine (GET /v1/hub/dir, the --models-dir part of /v1/hub/cached): listed as
    // MTP by its name, its drafter_mode, what a load is told, none; a header that proves its kind gives the mode.
    const fs::path folder = tmp / "plain-mtp";
    write_gguf(folder / "mtp-Plain-Q8_0.gguf", "qwen35");
    write_gguf(folder / "dspark-Plain-Q8_0.gguf", "dflash", 1);
    const auto here = flyx::apps::scan_model_dirs({from_path(folder)}, 1);
    const auto at = [&](const char* file) {
      for (const auto& m : here)
        if (m.file == file) return m;
      return flyx::apps::LocalModel{};
    };
    check(at("mtp-Plain-Q8_0.gguf").kind == "drafter" && at("mtp-Plain-Q8_0.gguf").drafter_kind == "mtp" &&
              at("mtp-Plain-Q8_0.gguf").drafter_mode.empty(),
          "a local mtp-*.gguf with no MTP layers: MTP in the list, no mode for a load");
    check(at("dspark-Plain-Q8_0.gguf").drafter_kind == "dspark" && at("dspark-Plain-Q8_0.gguf").drafter_mode == "dspark",
          "a local DSpark GGUF whose header says so: that mode");
  }
  // A LoRA adapter of a repository listed as the Hub lists it (fetch_lora_in), its files' blobs standing in for the
  // transfers as above: a config longer than a load reads (modelfile::kPeftConfigMaxBytes) is refused by its listed
  // size before either file is fetched, the weights' blob there to be taken; one within it comes with its weights.
  {
    flyx::hub::Repo lora;
    lora.id = "acme/Tiny-LoRA";
    lora.revision = "main";
    lora.commit = std::string(40, 'e');
    const fs::path lsnap = to_path(flyx::hub::snapshot_dir(lora));
    const fs::path lblobs = lsnap.parent_path().parent_path() / "blobs";
    const std::string cfg_id(40, '1'), weights_id(40, '2'), config = R"({"peft_type": "LORA", "r": 8})";
    fs::create_directories(lblobs);
    std::ofstream(lblobs / cfg_id, std::ios::binary) << config;
    std::ofstream(lblobs / weights_id, std::ios::binary) << std::string(64, 'w');
    lora.files = {{"adapters/big/adapter_config.json", flyx::modelfile::kPeftConfigMaxBytes + 1, "", cfg_id},
                  {"adapters/big/adapter_model.safetensors", 64, "", weights_id},
                  {"adapters/small/adapter_config.json", config.size(), "", cfg_id},
                  {"adapters/small/adapter_model.safetensors", 64, "", weights_id}};
    int progressed = 0;
    std::string path;
    const auto counted = [&](const flyx::hub::Progress&) { ++progressed; };
    ok = flyx::apps::fetch_lora_in(lora, lora.id + ":big", "big", counted, nullptr, &path, &err);
    check(!ok && err.find("more than an adapter's config holds (16 MiB)") != std::string::npos && progressed == 0 &&
              !fs::exists(lsnap / "adapters" / "big"),
          "an adapter's config listed past 16 MiB is refused before either file is fetched: " + err);
    ok = flyx::apps::fetch_lora_in(lora, lora.id + ":small", "small", counted, nullptr, &path, &err);
    check(ok && to_path(path) == lsnap / "adapters" / "small" &&
              fs::file_size(lsnap / "adapters" / "small" / "adapter_config.json") == config.size() &&
              fs::file_size(lsnap / "adapters" / "small" / "adapter_model.safetensors") == 64,
          "one within it is fetched with its weights" + (ok ? std::string() : ": " + err));
    // Expose the cached LoRA snapshot via refs/main so offline fetch_lora can resolve its Hub name.
    const fs::path lrefs = lsnap.parent_path().parent_path() / "refs";
    fs::create_directories(lrefs);
    std::ofstream(lrefs / "main", std::ios::binary) << lora.commit;
    ok = flyx::apps::fetch_lora("'" + lora.id + ":small'", {}, nullptr, &path, &err);
    check(ok && to_path(path) == lsnap / "adapters" / "small",
          "single-quoted Hub LoRA name resolves via fallback" + (ok ? std::string() : ": " + err));
  }

  // A local adapter named by one of the two files PEFT saves: their directory, the current one for a bare file name
  // (never an empty path, which would load no adapter and let the base model answer in its name); any other file is
  // refused, and fetch_model never turns an adapter asked for into none.
  {
    const fs::path adir = tmp / "bare-lora";
    fs::create_directories(adir);
    std::ofstream(adir / "adapter_config.json", std::ios::binary) << R"({"peft_type":"LORA","r":8})";
    std::ofstream(adir / "adapter_model.safetensors", std::ios::binary) << std::string(64, 'w');
    std::ofstream(adir / "notes.txt", std::ios::binary) << "not an adapter";
    const fs::path cwd = fs::current_path();
    fs::current_path(adir);
    std::string p;
    for (const std::string file : {"adapter_model.safetensors", "adapter_config.json"}) {
      p.clear();
      ok = flyx::apps::fetch_lora(file, {}, nullptr, &p, &err);
      check(ok && !p.empty() && fs::equivalent(to_path(p), adir, ec),
            "a bare " + file + " is its directory, the current one: " + (ok ? p : err));
      p.clear();
      ok = flyx::apps::fetch_lora(from_path(adir / file), {}, nullptr, &p, &err);
      check(ok && to_path(p) == adir, "a path to " + file + " is its directory: " + (ok ? p : err));
    }
    for (const std::string file : {std::string("notes.txt"), from_path(adir / "notes.txt")}) {
      p = "untouched";
      ok = flyx::apps::fetch_lora(file, {}, nullptr, &p, &err);
      check(!ok && p == "untouched" && err.find("not a LoRA adapter") != std::string::npos,
            "another file is refused, not its directory taken: " + err);
    }
    ok = flyx::apps::fetch_model(from_path(model), {}, false, {}, nullptr, &f, &err, "", false, false,
                                 "adapter_model.safetensors");
    check(ok && !f.lora.empty() && fs::equivalent(to_path(f.lora), adir, ec),
          "fetch_model keeps the adapter a bare file name asks for: " + (ok ? f.lora : err));
    ok = flyx::apps::fetch_model(from_path(model), {}, false, {}, nullptr, &f, &err, "", false, false, "notes.txt");
    check(!ok && err.find("not a LoRA adapter") != std::string::npos,
          "and refuses a load whose adapter is no adapter: " + err);
#if defined(_WIN32)
    // A volume that ignores case: the two files spelled otherwise are the same files, so their directory.
    for (const std::string file : {"ADAPTER_CONFIG.JSON", "Adapter_Model.SafeTensors"}) {
      p.clear();
      ok = flyx::apps::fetch_lora(file, {}, nullptr, &p, &err);
      check(ok && p == ".", "a bare " + file + " is the current directory on Windows: " + (ok ? p : err));
      p.clear();
      ok = flyx::apps::fetch_lora(from_path(adir / file), {}, nullptr, &p, &err);
      check(ok && to_path(p) == adir, "and a path to it, its directory: " + (ok ? p : err));
    }
#endif
    // The remote path policy on the sibling compared with the file named (its identity is looked at through its
    // links): the policy is asked of it first, and a sibling it denies is not compared.
    const std::string config_sibling = from_path(adir / "adapter_config.json");
    std::vector<std::string> asked;
    const auto deny_config = [&](std::string_view q) {
      asked.emplace_back(q);
      return q != config_sibling;
    };
    p.clear();
    ok = flyx::apps::fetch_lora(from_path(adir / "adapter_model.safetensors"), {}, nullptr, &p, &err, deny_config);
    check(ok && to_path(p) == adir && std::find(asked.begin(), asked.end(), config_sibling) != asked.end(),
          "the policy is asked of each sibling before it is compared (its weights file named: taken)");
#if defined(_WIN32)
    // A spelling of the config that is not the sibling's own: the sibling, denied, is not compared, so not taken.
    ok = flyx::apps::fetch_lora(from_path(adir / "ADAPTER_CONFIG.JSON"), {}, nullptr, &p, &err, deny_config);
    check(!ok && err.find("remote path policy") != std::string::npos,
          "a denied sibling is not looked at through the name typed: " + err);
#endif
    fs::current_path(cwd);
  }

  // Leading ~ expansion (HOME and USERPROFILE) and outer single-quote fallback (cmd.exe paste).
  {
    const std::string saved_home = flyx::os::getenv_str("HOME");
    const std::string saved_profile = flyx::os::getenv_str("USERPROFILE");
    const fs::path fake_home = tmp / "home";
    const fs::path home_model = fake_home / "models" / "Home-Tiny-Q4_K_M.gguf";
    const fs::path home_lora = fake_home / "adapters" / "tiny-lora";
    write_gguf(home_model, "inkling2_loop");
    fs::create_directories(home_lora);
    std::ofstream(home_lora / "adapter_config.json", std::ios::binary) << R"({"peft_type":"LORA","r":8})";

    set_env("HOME", from_path(fake_home));
    ok = fetched("~/models/Home-Tiny-Q4_K_M.gguf", {}, false, &f, &err);
    check(ok && fs::weakly_canonical(to_path(f.model), ec) == fs::weakly_canonical(home_model, ec),
          "fetch_model expands ~/ via HOME" + (ok ? std::string() : ": " + err));
#if defined(_WIN32)
    ok = fetched("~\\models\\Home-Tiny-Q4_K_M.gguf", {}, false, &f, &err);
    check(ok && fs::weakly_canonical(to_path(f.model), ec) == fs::weakly_canonical(home_model, ec),
          "fetch_model expands ~\\ via HOME" + (ok ? std::string() : ": " + err));
#endif
    std::string lora_path;
    ok = flyx::apps::fetch_lora("~/adapters/tiny-lora", {}, nullptr, &lora_path, &err);
    check(ok && fs::weakly_canonical(to_path(lora_path), ec) == fs::weakly_canonical(home_lora, ec),
          "fetch_lora expands ~/ via HOME" + (ok ? std::string() : ": " + err));

    // When HOME is empty, USERPROFILE is used.
    set_env("HOME", "");
    set_env("USERPROFILE", from_path(fake_home));
    ok = fetched("~/models/Home-Tiny-Q4_K_M.gguf", {}, false, &f, &err);
    check(ok && fs::weakly_canonical(to_path(f.model), ec) == fs::weakly_canonical(home_model, ec),
          "fetch_model expands ~/ via USERPROFILE when HOME is unset" + (ok ? std::string() : ": " + err));

    // Outer single-quote fallback for local paths (including ~/) and Hub specs.
    ok = fetched("'" + from_path(model) + "'", {}, false, &f, &err);
    check(ok && f.model == from_path(model),
          "fetch_model strips outer single quotes around a local path" + (ok ? std::string() : ": " + err));
    ok = fetched("'~/models/Home-Tiny-Q4_K_M.gguf'", {}, false, &f, &err);
    check(ok && fs::weakly_canonical(to_path(f.model), ec) == fs::weakly_canonical(home_model, ec),
          "fetch_model strips outer single quotes and expands ~/" + (ok ? std::string() : ": " + err));
    ok = fetched("'" + repo + ":Q4_K_M'", {}, false, &f, &err);
    check(ok && fs::path(to_path(f.model)).filename() == "Ink-Tiny-Q4_K_M.gguf",
          "fetch_model strips outer single quotes around a Hub name" + (ok ? std::string() : ": " + err));
    ok = flyx::apps::fetch_lora("'" + from_path(home_lora) + "'", {}, nullptr, &lora_path, &err);
    check(ok && fs::weakly_canonical(to_path(lora_path), ec) == fs::weakly_canonical(home_lora, ec),
          "fetch_lora strips outer single quotes around a local directory" + (ok ? std::string() : ": " + err));
    for (const std::string bad : {"''", "'", "'no-such-file'"}) {
      ok = fetched(bad, {}, false, &f, &err);
      check(!ok && err.find(bad + ": no such file, and not a Hugging Face name") != std::string::npos,
            "invalid quoted spec still reports crisp error: " + err);
    }

    // Remote path policy must be checked on tilde-expanded and single-quote-stripped paths before probing disk.
    auto deny_expanded_home = [&](std::string_view p) {
      return p.find(from_path(fake_home)) == std::string_view::npos;
    };
    auto deny_unc_after_unquote = [](std::string_view p) {
      return !p.starts_with("\\\\") && !p.starts_with("//");
    };
    ok = flyx::apps::fetch_model("~/models/Home-Tiny-Q4_K_M.gguf", {}, false, {}, nullptr, &f, &err, "", true, true, "",
                                 deny_expanded_home);
    check(!ok && err.find("remote path policy") != std::string::npos,
          "fetch_model checks allow_path on tilde-expanded path before disk access: " + err);
    ok = flyx::apps::fetch_model("'~/models/Home-Tiny-Q4_K_M.gguf'", {}, false, {}, nullptr, &f, &err, "", true, true,
                                 "", deny_expanded_home);
    check(!ok && err.find("remote path policy") != std::string::npos,
          "fetch_model checks allow_path on single-quoted tilde-expanded path before disk access: " + err);
    ok = flyx::apps::fetch_model("'\\\\attacker\\share\\model.gguf'", {}, false, {}, nullptr, &f, &err, "", true, true,
                                 "", deny_unc_after_unquote);
    check(!ok && err.find("remote path policy") != std::string::npos,
          "fetch_model checks allow_path on single-quote-stripped UNC path before disk access: " + err);
    ok = flyx::apps::fetch_lora("'\\\\attacker\\share\\lora'", {}, nullptr, &lora_path, &err, deny_unc_after_unquote);
    check(!ok && err.find("remote path policy") != std::string::npos,
          "fetch_lora checks allow_path on single-quote-stripped UNC path before disk access: " + err);

    set_env("HOME", saved_home);
    set_env("USERPROFILE", saved_profile);
  }
  // expand_user_path and scan_model_dirs: nested non-HF layouts, mixed/unsupported files, tilde, symlinks + cycles.
  {
    const std::string home = flyx::os::home_dir();
    if (!home.empty()) {
      check(flyx::apps::expand_user_path("~") == home, "expand_user_path(\"~\") returns home_dir");
      check(flyx::apps::expand_user_path("~/") == home && flyx::apps::expand_user_path("~///") == home,
            "expand_user_path(\"~/\") and \"~///\" return home_dir");
      const fs::path expected = to_path(home) / "models";
      check(to_path(flyx::apps::expand_user_path("~/models")) == expected,
            "expand_user_path(\"~/models\") expands tilde");
#if defined(_WIN32)
      check(to_path(flyx::apps::expand_user_path("~//models")) == expected &&
                to_path(flyx::apps::expand_user_path("~\\\\models")) == expected,
            "expand_user_path strips repeated slashes after ~ instead of escaping home");
#else
      check(to_path(flyx::apps::expand_user_path("~//models")) == expected,
            "expand_user_path strips repeated slashes after ~ instead of escaping home");
      check(flyx::apps::expand_user_path("~\\models") == "~\\models",
            "expand_user_path preserves literal backslash after ~ on POSIX");
#endif
      check(flyx::apps::expand_user_path("/abs/models") == "/abs/models",
            "expand_user_path leaves non-tilde paths untouched");
    }
#if !defined(_WIN32)
    // POSIX path preservation: backslashes are literal filename characters, and symlink/.. follows the real parent.
    {
      const fs::path plain_dir = tmp / "posix_dir";
      const fs::path slash_dir = tmp / "posix_dir\\";
      const fs::path target_sub = tmp / "real_parent" / "child";
      const fs::path link_path = tmp / "link_to_child";
      fs::create_directories(plain_dir);
      fs::create_directories(slash_dir);
      fs::create_directories(target_sub);
      std::error_code sym_ec;
      fs::create_directory_symlink(target_sub, link_path, sym_ec);
      check(flyx::apps::canonical_model_dir(from_path(plain_dir)) !=
                flyx::apps::canonical_model_dir(from_path(slash_dir)),
            "canonical_model_dir keeps /dir and /dir\\ distinct on POSIX");
      if (!sym_ec) {
        const std::string via_link_parent = flyx::apps::canonical_model_dir(from_path(link_path) + "/..");
        const std::string lexical_parent = flyx::apps::canonical_model_dir(from_path(tmp));
        const std::string real_parent = flyx::apps::canonical_model_dir(from_path(tmp / "real_parent"));
        std::error_code eq_ec;
        const bool resolves_real = fs::equivalent(to_path(via_link_parent), to_path(real_parent), eq_ec) && !eq_ec;
        check(via_link_parent != lexical_parent && resolves_real,
              "canonical_model_dir preserves symlink/.. (resolving to real parent, not lexical parent): " +
                  via_link_parent);
      }
    }
#endif
    const fs::path scan_root = tmp / "scan_root";
    const fs::path nested = scan_root / "Author" / "Model" / "Nested-Q4_K_M.gguf";
    const fs::path unsupported = scan_root / "Other" / "Unsupported-Q4.gguf";
    const fs::path ext_dir = tmp / "external_models";
    const fs::path linked_model = ext_dir / "Linked-Q4_K_M.gguf";
    const fs::path hidden_target = scan_root / "z-real";
    const fs::path hidden_target_model = hidden_target / "Real-Q4_K_M.gguf";
    const fs::path deep_target = scan_root / "z-deep-real";
    const fs::path deep_target_model = deep_target / "sub" / "Deep-Q4_K_M.gguf";
    write_gguf(nested, "qwen35");
    write_gguf(unsupported, "some_future_arch");
    write_gguf(linked_model, "qwen3");
    write_gguf(hidden_target_model, "qwen3");
    write_gguf(deep_target_model, "qwen3");
    std::ofstream(scan_root / "README.txt", std::ios::binary) << "ignore me";

    // Create directory symlinks: external target, cycle, hidden alias to z-real, and deep alias to z-deep-real.
    std::error_code sym_ec;
    fs::create_directory_symlink(ext_dir, scan_root / "linked", sym_ec);
    const bool symlinks_ok = !sym_ec;
    if (symlinks_ok) {
      std::error_code e1, e2, e3;
      fs::create_directory_symlink(scan_root, scan_root / "Author" / "loop", e1);
      fs::create_directory_symlink(hidden_target, scan_root / ".alias-hidden", e2);
      fs::create_directories(scan_root / "a" / "b" / "c", e3);
      fs::create_directory_symlink(deep_target, scan_root / "a" / "b" / "c" / "deep-link", e3);
    }

    const auto found = flyx::apps::scan_model_dirs({from_path(scan_root), from_path(tmp / "does_not_exist")}, 4);
    bool saw_nested = false, saw_unsupported = false, saw_linked = false, saw_hidden_real = false,
         saw_deep_real = false;
    for (const auto& m : found) {
      const fs::path p = to_path(m.path);
      if (p.filename() == "Nested-Q4_K_M.gguf") saw_nested = true;
      if (p.filename() == "Unsupported-Q4.gguf") saw_unsupported = true;
      if (p.filename() == "Linked-Q4_K_M.gguf") saw_linked = true;
      if (p.filename() == "Real-Q4_K_M.gguf") saw_hidden_real = true;
      if (p.filename() == "Deep-Q4_K_M.gguf") saw_deep_real = true;
    }
    check(saw_nested && saw_unsupported,
          "scan_model_dirs finds nested GGUFs and does not break on unsupported architectures or non-GGUF files");
    const std::string want_root = flyx::apps::canonical_model_dir(from_path(scan_root));
    check(!found.empty(), "scan_model_dirs found at least one entry");
    for (const auto& m : found) {
      check(m.root == want_root, "scan_model_dirs stamps LocalModel::root with canonical root: " + m.root);
    }
    if (symlinks_ok) {
      check(saw_linked, "scan_model_dirs follows directory symlinks and survives symlink cycles");
      check(saw_hidden_real, "excluded hidden symlink does not prevent scanning its real target directory");
      check(saw_deep_real, "deep symlink visit does not prevent shallower scan of its real target directory");
    }

    // Security regression: scan_model_dirs with allow_path + ScanFs must NEVER call any target-following filesystem
    // operation (is_directory, weakly_canonical, is_regular_file, file_size, last_write_time, classify_gguf) on a
    // blocked symlink/reparse root or child entry.
    {
      std::vector<std::string> touched_blocked;
      auto record_if_blocked = [&](const fs::path& p, const char* op) {
        const std::string s = from_path(p);
        if (s.find("to_unc") != std::string::npos || s.find("blocked_root") != std::string::npos)
          touched_blocked.push_back(std::string(op) + ":" + s);
      };
      flyx::apps::ScanFs fake_fs;
      fake_fs.is_directory = [&](const fs::path& p, std::error_code&) {
        record_if_blocked(p, "is_directory");
        const std::string s = from_path(p);
        return s == "/safe" || s == "/safe/sub";
      };
      fake_fs.weakly_canonical = [&](const fs::path& p, std::error_code&) {
        record_if_blocked(p, "weakly_canonical");
        return p;
      };
      fake_fs.for_each_dir_entry = [&](const fs::path& p, const std::function<bool(const fs::path&)>& visit,
                                       std::error_code&) {
        record_if_blocked(p, "for_each_dir_entry");
        const std::string s = from_path(p);
        std::vector<fs::path> entries;
        if (s == "/safe") entries = {fs::path("/safe/to_unc_dir"), fs::path("/safe/to_unc_file.gguf"), fs::path("/safe/sub")};
        else if (s == "/safe/sub") entries = {fs::path("/safe/sub/good-Q4_K_M.gguf")};
        for (const auto& e : entries)
          if (!visit(e)) break;
      };
      fake_fs.is_regular_file = [&](const fs::path& p, std::error_code&) {
        record_if_blocked(p, "is_regular_file");
        return from_path(p) == "/safe/sub/good-Q4_K_M.gguf";
      };
      fake_fs.file_size = [&](const fs::path& p, std::error_code&) -> uint64_t {
        record_if_blocked(p, "file_size");
        return 1024;
      };
      fake_fs.last_write_time = [&](const fs::path& p, std::error_code&) -> fs::file_time_type {
        record_if_blocked(p, "last_write_time");
        return fs::file_time_type::clock::now();
      };
      fake_fs.classify_gguf = [&](const std::string& p, const std::string&, uint64_t,
                                  fs::file_time_type) -> flyx::apps::GgufClassification {
        record_if_blocked(to_path(p), "classify_gguf");
        return {"gguf", "", "", -1};
      };
      auto allow = [](std::string_view p) {
        return p.find("to_unc") == std::string_view::npos && p.find("blocked_root") == std::string_view::npos;
      };
      const auto gated = flyx::apps::scan_model_dirs({"/blocked_root", "/safe"}, 4, allow, &fake_fs);
      check(touched_blocked.empty(),
            "scan_model_dirs never invokes target-following fs ops on blocked roots/children (touched=" +
                std::to_string(touched_blocked.size()) + ")");
      check(gated.size() == 1 && gated[0].file == "good-Q4_K_M.gguf",
            "scan_model_dirs still discovers allowed siblings when blocked links are skipped");
    }

    // Streamed entry cap: scan_model_dirs stops iterating huge directories immediately at max_entries.
    {
      int yielded = 0;
      flyx::apps::ScanFs cap_fs;
      cap_fs.is_directory = [](const fs::path& p, std::error_code&) { return from_path(p) == "/big"; };
      cap_fs.weakly_canonical = [](const fs::path& p, std::error_code&) { return p; };
      cap_fs.for_each_dir_entry = [&](const fs::path& p, const std::function<bool(const fs::path&)>& visit,
                                      std::error_code&) {
        if (from_path(p) != "/big") return;
        for (int i = 0; i < 200; ++i) {
          ++yielded;
          if (!visit(fs::path("/big/file_" + std::to_string(i) + ".txt"))) break;
        }
      };
      cap_fs.is_regular_file = [](const fs::path&, std::error_code&) { return true; };
      cap_fs.file_size = [](const fs::path&, std::error_code&) -> uint64_t { return 1; };
      cap_fs.last_write_time = [](const fs::path&, std::error_code&) { return fs::file_time_type::clock::now(); };
      (void)flyx::apps::scan_model_dirs({"/big"}, 4, {}, &cap_fs, /*max_entries=*/10);
      check(yielded == 10,
            "scan_model_dirs streams directory entries and halts at max_entries (yielded=" + std::to_string(yielded) + ")");
    }

    // Dependent-path allow_path enforcement across dspark_beside, split GGUF shards, LoRA PEFT dirs, and drafter dirs.
    {
      // 1. dspark_beside skips sibling DSpark files blocked by allow_path.
      auto deny_dspark = [](std::string_view p) { return p.find("dspark-") == std::string_view::npos; };
      check(flyx::apps::fetch_model(from_path(model), {}, false, {}, nullptr, &f, &err, "", false, true, "", deny_dspark)
                && f.drafters.empty(),
            "dspark_beside refuses sibling drafter blocked by allow_path");

      // 2. Split GGUF shard 2 blocked by allow_path fails ModelFile::open before mapping shard 2.
      const fs::path split_dir = tmp / "split_guard";
      const fs::path shard1 = split_dir / "demo-00001-of-00002.gguf";
      const fs::path shard2 = split_dir / "demo-00002-of-00002.gguf";
      auto write_split_gguf = [](const fs::path& p, uint32_t split_no, uint32_t split_count) {
        std::string b = "GGUF";
        auto u32 = [&](uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); };
        auto u64 = [&](uint64_t v) { b.append(reinterpret_cast<const char*>(&v), 8); };
        auto str = [&](const std::string& s) { u64(s.size()), b += s; };
        u32(3);
        u64(0);  // tensors
        u64(3);  // metadata keys
        str("general.architecture"), u32(8), str("qwen3");
        str("split.no"), u32(4), u32(split_no);
        str("split.count"), u32(4), u32(split_count);
        fs::create_directories(p.parent_path());
        std::ofstream(p, std::ios::binary) << b;
      };
      write_split_gguf(shard1, 0, 2);
      write_split_gguf(shard2, 1, 2);
      flyx::ModelFile mf;
      std::string open_err;
      auto deny_shard2 = [](std::string_view p) { return p.find("00002-of-00002") == std::string_view::npos; };
      check(!mf.open(from_path(shard1), &open_err, deny_shard2) &&
                open_err.find("remote path policy") != std::string::npos,
            "ModelFile::open blocks split GGUF shard 2 rejected by allow_path: " + open_err);

      // 3. LoRA PEFT directory: ModelFile::add blocks adapter_model.safetensors rejected by allow_path.
      const fs::path lora_dir = tmp / "lora_guard";
      fs::create_directories(lora_dir);
      std::ofstream(lora_dir / "adapter_config.json", std::ios::binary)
          << R"({"peft_type":"LORA","r":4,"lora_alpha":8})";
      std::ofstream(lora_dir / "adapter_model.safetensors", std::ios::binary) << "stub";
      std::string add_err;
      auto deny_adapter_weights = [](std::string_view p) {
        return p.find("adapter_model.safetensors") == std::string_view::npos;
      };
      check(!mf.add(from_path(lora_dir), &add_err, deny_adapter_weights) &&
                add_err.find("remote path policy") != std::string::npos,
            "ModelFile::add blocks LoRA adapter weights rejected by allow_path: " + add_err);

      // 4. Drafter directory: drafter_source_kind and ModelFile::add respect allow_path for config.json and shards.
      const fs::path drafter_dir = tmp / "drafter_guard";
      fs::create_directories(drafter_dir);
      std::ofstream(drafter_dir / "config.json", std::ios::binary)
          << R"({"architectures":["DFlash2DraftModel"],"dflash_config":{}})";
      std::ofstream(drafter_dir / "model.safetensors", std::ios::binary) << "stub";
      auto deny_config = [](std::string_view p) { return p.find("config.json") == std::string_view::npos; };
      auto deny_shard = [](std::string_view p) { return p.find("model.safetensors") == std::string_view::npos; };
      check(flyx::drafter_source_kind(from_path(drafter_dir)) == "dflash2",
            "drafter_source_kind reads allowed drafter directory");
      check(flyx::drafter_source_kind(from_path(drafter_dir), deny_config).empty(),
            "drafter_source_kind skips config.json rejected by allow_path");
      add_err.clear();
      check(!mf.add(from_path(drafter_dir), &add_err, deny_shard) &&
                add_err.find("remote path policy") != std::string::npos,
            "ModelFile::add blocks drafter safetensors shard rejected by allow_path: " + add_err);

      // 5. Comma-separated --shard entries expand leading "~" on every item and enforce allow_path after expansion.
      const fs::path fake_home = tmp / "fake_home";
      const fs::path shard_a = fake_home / "a.gguf", shard_b = fake_home / "sub" / "b.gguf";
      write_gguf(shard_a, "qwen4moe");
      write_gguf(shard_b, "qwen4moe");
      const std::string saved_home = flyx::os::getenv_str("HOME");
      set_env("HOME", from_path(fake_home));
      flyx::EngineOptions eo;
      check(flyx::apps::engine_flag("--shard", [] { return std::string("~/a.gguf,~/sub/b.gguf"); }, &eo) &&
                eo.shards == std::vector<std::string>{"~/a.gguf", "~/sub/b.gguf"},
            "engine_flag splits comma-separated --shard entries");
      // A file in a folder whose name has a comma: the value names it, so it is that one path, not a list.
      const fs::path comma_dir = fake_home / "local, tables", comma_shard = comma_dir / "ple.gguf";
      write_gguf(comma_shard, "qwen4moe");
      for (const char* flag : {"--shard", "--ple-file"}) {
        flyx::EngineOptions one;
        const std::string literal = from_path(comma_shard);
        check(flyx::apps::engine_flag(flag, [&] { return literal; }, &one) &&
                  one.shards == std::vector<std::string>{literal},
              std::string(flag) + " takes a path with a comma that names a file whole: " + literal);
        one.shards.clear();
        check(flyx::apps::engine_flag(flag, [] { return std::string("~/local, tables/ple.gguf"); }, &one) &&
                  one.shards == std::vector<std::string>{"~/local, tables/ple.gguf"},
              std::string(flag) + " takes it whole with its \"~\" too");
      }
      flyx::apps::Fetched sf;
      std::string serr;
      const bool s_ok =
          flyx::apps::fetch_model(from_path(model), {}, false, {}, nullptr, &sf, &serr, "", false, false, "", {},
                                  eo.shards);
      check(s_ok && sf.shards.size() == 2 && to_path(sf.shards[0]) == shard_a && to_path(sf.shards[1]) == shard_b,
            "fetch_model expands ~ on every comma-separated --shard entry: " + serr);
      serr.clear();
      auto deny_sub = [](std::string_view p) { return p.find("fake_home") == std::string_view::npos; };
      check(!flyx::apps::fetch_model(from_path(model), {}, false, {}, nullptr, &sf, &serr, "", false, false, "",
                                     deny_sub, eo.shards) &&
                serr.find("remote path policy") != std::string::npos,
            "fetch_model enforces allow_path on tilde-expanded --shard entries: " + serr);
      set_env("HOME", saved_home);
    }
  }
  set_env("HF_HUB_OFFLINE", "");
  ranged_kinds(tmp / "ranged");
  set_env("HF_HUB_CACHE", "");
  fs::remove_all(tmp, ec);

  // The drafting a load takes from flyx-tiers.json (flyx run's and flyx serve's): only where it drafts and names none.
  {
    using flyx::apps::take_tier_drafter;
    flyx::apps::Fetched tiered;
    tiered.tier_drafter = "mtp";
    set_env("FLYX_DRAFTER", "");
    flyx::EngineOptions eo;
    check(take_tier_drafter(tiered, false, &eo) ==
                  "drafting with mtp, as flyx-tiers.json measured this tier on this card" &&
              eo.drafter == "mtp" && eo.speculative,
          "nothing named: the manifest's drafter");
    tiered.tier_drafter = "none";
    eo = {};
    check(take_tier_drafter(tiered, false, &eo) ==
                  "decoding plainly (--no-spec), as flyx-tiers.json measured this tier on this card" &&
              !eo.speculative && eo.drafter.empty(),
          "a pick measured with --no-spec: no drafting, prompt lookup included (as --no-spec, not --drafter none)");
    eo = {};
    eo.speculative = false;
    check(take_tier_drafter(tiered, false, &eo).empty() && eo.drafter.empty(), "--no-spec: nothing taken, nor logged");
    tiered.tier_drafter = "mtp";
    eo = {};
    eo.drafter = "dspine";
    check(take_tier_drafter(tiered, false, &eo).empty() && eo.drafter == "dspine",
          "--drafter named: it, not the manifest's");
    eo = {};
    check(take_tier_drafter(tiered, true, &eo).empty() && eo.drafter.empty() && eo.speculative,
          "a drafter file named: the manifest's not taken");
    set_env("FLYX_DRAFTER", "mtp");
    check(take_tier_drafter(tiered, false, &eo).empty() && eo.drafter.empty(),
          "FLYX_DRAFTER set: the manifest's not taken");
    set_env("FLYX_DRAFTER", "");
    tiered.tier_drafter.clear();
    check(take_tier_drafter(tiered, false, &eo).empty() && eo.drafter.empty() && eo.speculative,
          "no tier chosen by a manifest: nothing");
  }
  return flyx::test::finish("model_source_test");
}
