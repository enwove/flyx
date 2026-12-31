// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// core/hub: SHA-256 against FIPS 180-4's examples on both of its paths; Hub names; which files a name
// picks in a repository; a cache with two snapshots of a repository (both listed, the old commit's file loaded by
// name@commit offline, files deleted with their blobs only where no other snapshot reads them); and fetching from a
// fake Hub on this machine (HF_ENDPOINT): the files in huggingface_hub's cache layout, found again without a request and offline, a fetch cut short going on with the pieces it lacks, a
// corrupted piece refused by the hash, a storage address that stops working; an adapter's files read without a fetch
// (GET /v1/hub/lora), from the cache only where an entry is its blob; a GGUF's first bytes, as far as its metadata
// reaches, read without the file by ranged requests (GET /v1/hub/drafter).  Skipped (77) where libcurl is missing.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "core/hub/hub.h"
#include "core/hub/hub_internal.h"
#include "core/hub/sha256.h"
#include "core/modelfile/modelfile.h"
#include "core/os/env.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "httplib/httplib.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"
#include "tests/common/ranged_hub.h"
#if defined(_WIN32)
#include <windows.h>
#endif

namespace fs = std::filesystem;
using flyx::hub::Sha256;
using flyx::os::from_path;
using flyx::os::to_path;

namespace {

struct TestDirectory {
  fs::path path;
  TestDirectory() {
    const auto base = fs::canonical(fs::temp_directory_path());
    const auto prefix = "flyx-hub-test-" + std::to_string(flyx::os::process_id()) + "-";
    for (unsigned i = 0;; ++i) {
      path = base / (prefix + std::to_string(i));
      std::error_code ec;
      if (fs::create_directory(path, ec)) return;  // only a directory we created will be removed
      if (ec && ec != std::errc::file_exists) throw fs::filesystem_error("create test directory", path, ec);
    }
  }
  TestDirectory(const TestDirectory&) = delete;
  TestDirectory& operator=(const TestDirectory&) = delete;
  ~TestDirectory() {
    std::error_code ec;
    fs::remove_all(path, ec);
    if (ec) std::fprintf(stderr, "could not remove test directory %s\n", from_path(path).c_str());
  }
};

void set_env(const char* k, const std::string& v) {
#if defined(_WIN32)
  _wputenv_s(to_path(k).c_str(), to_path(v).c_str());
#else
  if (v.empty()) unsetenv(k);
  else setenv(k, v.c_str(), 1);
#endif
}

std::string sha(const std::string& s, bool portable) {
  Sha256 h(portable);
  h.update(s.data(), s.size());
  return h.hex();
}

void hashes() {
  const std::pair<std::string, const char*> known[] = {
      {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
      {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
      {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
       "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
      {std::string(1000000, 'a'), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"}};
  for (bool portable : {true, false})
    for (const auto& [in, want] : known)
      check(sha(in, portable) == want, std::string("sha256 of ") + std::to_string(in.size()) + " bytes, " +
                                           (portable ? "plain C++" : Sha256::accelerated() ? "SHA instructions" : "default"));
  std::mt19937 rng(7);
  std::string data(3 << 20, '\0');
  for (char& c : data) c = char(rng());
  Sha256 pieces;
  for (size_t at = 0, n = 1; at < data.size(); at += n, n = n * 3 + 1) pieces.update(data.data() + at, std::min(n, data.size() - at));
  check(pieces.hex() == sha(data, true) && sha(data, false) == sha(data, true),
        "3 MB in uneven pieces, both paths: one digest");
}

void names() {
  flyx::hub::Name n;
  check(flyx::hub::parse_name("unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS", &n) && n.repo == "unsloth/Qwen3.8-27B-GGUF" &&
            n.quant == "UD-IQ3_XXS" && n.revision == "main",
        "org/name:QUANT");
  check(flyx::hub::parse_name("https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2", &n) && n.repo == "z-lab/Qwen3.8-27B-DFlash2" &&
            n.quant.empty(),
        "a huggingface.co address");
  check(flyx::hub::parse_name("hf.co/a-b/c.d_e:Q4_K_M@v1.2", &n) && n.repo == "a-b/c.d_e" && n.quant == "Q4_K_M" &&
            n.revision == "v1.2",
        "hf.co/org/name:QUANT@revision");
  for (const char* path : {"/home/me/model.gguf", "C:\\models\\x.gguf", "D:/models/x.gguf", "model.gguf", "a/b/c",
                           "../x", "org/..", "./x", "", "org/name:", "org/na me"})
    check(!flyx::hub::parse_name(path, &n), std::string("not a Hub name: \"") + path + "\"");
  // An adapter's name: a folder of the repository after ':', a path of names.
  check(flyx::hub::parse_adapter_name("org/name:adapters/tools@v2", &n) && n.repo == "org/name" &&
            n.quant == "adapters/tools" && n.revision == "v2",
        "org/name:FOLDER/FOLDER@revision, an adapter's");
  check(flyx::hub::parse_adapter_name("https://hf.co/org/name", &n) && n.repo == "org/name" && n.quant.empty(),
        "an adapter at a repository's top");
  for (const char* bad : {"org/name:a/../b", "org/name:/a", "org/name:a//b", "org/name:a/", "org/name:", "org/name:.x",
                          "/home/me/lora", "org/name:a b"})
    check(!flyx::hub::parse_adapter_name(bad, &n), std::string("not an adapter's name: \"") + bad + "\"");
  // A repository's adapters: each folder with an adapter_config.json, named by its whole path (two folders of one
  // last name apart), its weights beside it or a pickle.
  const std::vector<flyx::hub::RepoFile> files = {
      {"adapter_config.json", 1}, {"adapter_model.safetensors", 2}, {"r6/fp8/adapter_config.json", 1},
      {"r6/fp8/adapter_model.safetensors", 2}, {"r7/fp8/adapter_config.json", 1}, {"r7/fp8/adapter_model.bin", 2},
      {"other_adapter_config.json", 1}, {"README.md", 1}};
  const auto folders = flyx::hub::adapter_folders("org/name", files);
  check(folders.size() == 3 && folders[0].name == "org/name" && folders[0].weights &&
            folders[1].name == "org/name:r6/fp8" && folders[1].weights && folders[2].folder == "r7/fp8" &&
            !folders[2].weights && folders[2].pickle,
        "a repository's adapter folders");
  {  // a file too large for read_text is refused by its listed size, before the cache or the Hub is asked
    flyx::hub::Repo r;
    r.id = "org/name", r.commit = std::string(40, 'a');
    std::string text, err;
    check(!flyx::hub::read_text(r, {"adapter_config.json", 3u << 30}, 64u << 10, &text, &err) &&
              err.find("more than 65536") != std::string::npos && text.empty(),
          "read_text refuses a 3 GB adapter_config.json: " + err);
  }
  // Endpoint normalization, override, source reporting, and mirror URL parsing.
  std::string norm, ep_err;
  check(flyx::hub::normalize_endpoint("hf-mirror.com/", &norm, &ep_err) && norm == "https://hf-mirror.com",
        "normalize_endpoint adds https:// and strips trailing slash");
  check(flyx::hub::normalize_endpoint("http://127.0.0.1:8080/hf/", &norm, &ep_err) &&
            norm == "http://127.0.0.1:8080/hf",
        "normalize_endpoint keeps explicit http:// and path prefix");
  check(flyx::hub::normalize_endpoint("http://[::1]:8080/", &norm, &ep_err) && norm == "http://[::1]:8080",
        "normalize_endpoint keeps IPv6 literal host");
  check(flyx::hub::normalize_endpoint("   ", &norm, &ep_err) && norm.empty(),
        "normalize_endpoint treats blank as reset");
  for (const char* bad : {"ftp://hf-mirror.com", "javascript:alert(1)", "https://hf-mirror.com?a=1",
                          "https://hf-mirror.com#x", "https://user@hf-mirror.com", "https://", "https://bad host"})
    check(!flyx::hub::normalize_endpoint(bad, &norm, &ep_err),
          std::string("normalize_endpoint rejects invalid URL: ") + bad);
  check(flyx::hub::set_endpoint("hf-mirror.com", &ep_err) && flyx::hub::endpoint() == "https://hf-mirror.com" &&
            flyx::hub::resolve_endpoint().source == "setting",
        "set_endpoint overrides endpoint() and reports source=setting");
  check(flyx::hub::parse_name("https://hf-mirror.com/org/model-GGUF:Q4_K_M", &n) && n.repo == "org/model-GGUF" &&
            n.quant == "Q4_K_M",
        "parse_name strips configured custom mirror URL");
  check(flyx::hub::parse_name("hf-mirror.com/org/model-GGUF:Q8_0", &n) && n.repo == "org/model-GGUF" &&
            n.quant == "Q8_0",
        "parse_name strips configured custom mirror host without scheme");
  check(flyx::hub::set_endpoint("", &ep_err) && flyx::hub::resolve_endpoint().source != "setting",
        "set_endpoint(\"\") clears custom override");
}

void hub_settings() {
  using namespace flyx::hub;
  auto check_endpoint = [](const std::string& url, const std::string& source) {
    const auto setting = resolve_endpoint();
    check(setting.value == url && setting.source == source, "endpoint from " + source + ": " + url);
  };
  set_env("HF_ENDPOINT", "");
  check_endpoint(kDefaultEndpoint, "default");
  set_env("HF_ENDPOINT", "///");
  check_endpoint(kDefaultEndpoint, "default");
  set_env("HF_ENDPOINT", "https://env.test/hub///");
  check_endpoint("https://env.test/hub", "HF_ENDPOINT");
  check(set_endpoint("mirror.test/"), "set runtime mirror over HF_ENDPOINT");
  check_endpoint("https://mirror.test", "setting");
  const auto before_reset = resolve_endpoint();
  check(set_endpoint("  "), "blank runtime mirror resets to HF_ENDPOINT");
  check_endpoint("https://env.test/hub", "HF_ENDPOINT");
  check(before_reset.value == "https://mirror.test" && before_reset.source == "setting",
        "a snapshot retains its value and source after reset");

  std::atomic<bool> started{false}, stop{false};
  std::thread writer([&] {
    do {
      set_endpoint("mirror.test");
      started = true;
      set_endpoint("");
    } while (!stop);
  });
  while (!started) std::this_thread::yield();
  bool consistent = true;
  for (int i = 0; i < 2000; ++i) {
    const auto setting = resolve_endpoint();
    consistent &= (setting.source == "setting" && setting.value == "https://mirror.test") ||
                  (setting.source == "HF_ENDPOINT" && setting.value == "https://env.test/hub");
  }
  stop = true;
  writer.join();
  check(consistent, "concurrent overrides and resets always report a matching endpoint and source");
  set_env("HF_ENDPOINT", "");

  auto check_cache = [](const std::string& dir, const std::string& source) {
    const auto cache = resolve_cache_dir();
    check(cache.value == from_path(to_path(dir).make_preferred()) && cache.source == source,
          "cache directory from " + source + ": " + dir);
  };
  set_env("HF_HUB_CACHE", "cache/direct");
  set_env("HF_HOME", "cache/hf");
  set_env("XDG_CACHE_HOME", "cache/xdg");
  check_cache("cache/direct", "HF_HUB_CACHE");
  set_env("HF_HUB_CACHE", "");
  check_cache("cache/hf/hub", "HF_HOME");
  set_env("HF_HOME", "");
  check_cache("cache/xdg/huggingface/hub", "XDG_CACHE_HOME");
  set_env("XDG_CACHE_HOME", "");
  check_cache(flyx::os::home_dir() + "/.cache/huggingface/hub", "default");

  // HF_TOKEN is only sent over HTTPS to the default Hub or an explicit HF_ENDPOINT override, never to http:// or a runtime mirror.
  set_env("HF_TOKEN", "hf_secret_unit_token");
  const auto has_bearer = [](const std::vector<std::string>& hdrs) {
    for (const auto& h : hdrs)
      if (h == "Authorization: Bearer hf_secret_unit_token") return true;
    return false;
  };
  check(has_bearer(detail::auth_headers({kDefaultEndpoint, "default"})),
        "auth_headers attaches Bearer token for default HTTPS Hub");
  check(has_bearer(detail::auth_headers({"https://env.mirror.test", "HF_ENDPOINT"})),
        "auth_headers attaches Bearer token for HTTPS HF_ENDPOINT");
  check(detail::auth_headers({"http://127.0.0.1:8080", "HF_ENDPOINT"}).empty(),
        "auth_headers omits Bearer token for plaintext http:// HF_ENDPOINT");
  check(detail::auth_headers({"https://evil.mirror.test", "setting"}).empty(),
        "auth_headers omits Bearer token for runtime setting mirror");
  check(has_bearer(detail::auth_headers({kDefaultEndpoint, "setting"})),
        "auth_headers attaches Bearer token if runtime setting equals default HTTPS Hub");
  set_env("HF_TOKEN", "");
}

flyx::hub::RepoFile file(const std::string& path, uint64_t size, const std::string& sha256 = "ab") {
  return {path, size, sha256, "cd"};
}

void choices() {
  flyx::hub::Repo r;
  r.id = "unsloth/Qwen3.8-27B-GGUF";
  r.files = {file("BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf", 50), file("BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf", 5),
             file("MTP/mtp-Qwen3.8-27B-Q4_0.gguf", 2), file("Qwen3.8-27B-Q4_0.gguf", 16),
             file("Qwen3.8-27B-UD-IQ3_XXS.gguf", 11), file("Qwen3.8-27B-IQ3_XXS.gguf", 10), file("mmproj-F16.gguf", 1),
             file("imatrix_unsloth.gguf", 1), file("README.md", 1, "")};
  std::map<std::string, flyx::hub::GgufChoice> got;
  for (const auto& c : flyx::hub::gguf_choices(r)) got[c.quant] = c;
  check(got.size() == 4 && got.count("Q4_0") && got.count("UD-IQ3_XXS") && got.count("IQ3_XXS") && got["BF16"].split &&
            got["BF16"].complete && got["BF16"].parts.size() == 2 && got["BF16"].total_size == 55,
        "GGUF choices: Q4_0, UD-IQ3_XXS, IQ3_XXS and the complete 2-part split BF16 (total size 55); no projector, matrix or MTP file");
  std::vector<flyx::hub::RepoFile> files;
  std::string err;
  flyx::hub::Name n{r.id, "IQ3_XXS"};
  check(flyx::hub::select(r, n, &files, &err) && files[0].path == "Qwen3.8-27B-IQ3_XXS.gguf", ":IQ3_XXS, the exact one");
  n.quant = "ud-iq3_xxs";
  check(flyx::hub::select(r, n, &files, &err) && files[0].path == "Qwen3.8-27B-UD-IQ3_XXS.gguf", ":ud-iq3_xxs, any case");
  n.quant = "Q8_0";
  check(!flyx::hub::select(r, n, &files, &err) && err.find(":UD-IQ3_XXS") != std::string::npos,
        "a quantization it lacks: the ones it has listed");
  n.quant = "BF16";
  check(flyx::hub::select(r, n, &files, &err) && files.size() == 2 &&
            files[0].path == "BF16/Qwen3.8-27B-BF16-00001-of-00002.gguf" &&
            files[1].path == "BF16/Qwen3.8-27B-BF16-00002-of-00002.gguf",
        "a complete split model selects all shards in order");
  // Incomplete split model (missing part 2 of 3) is refused with an informative error.
  flyx::hub::Repo inc;
  inc.id = "org/partial-GGUF";
  inc.files = {file("model-Q8_0-00001-of-00003.gguf", 10), file("model-Q8_0-00003-of-00003.gguf", 10)};
  const auto inc_choices = flyx::hub::gguf_choices(inc);
  check(inc_choices.size() == 1 && inc_choices[0].split && !inc_choices[0].complete,
        "incomplete split GGUF is marked incomplete");
  check(!flyx::hub::select(inc, {inc.id, "Q8_0"}, &files, &err) && err.find("incomplete") != std::string::npos,
        "incomplete split model is refused");
  flyx::hub::Repo companion_split;
  companion_split.id = "org/companion";
  companion_split.files = {file("MTP/layer-00002-of-00002.gguf", 4), file("MTP/layer-00001-of-00002.gguf", 7)};
  check(flyx::hub::select(companion_split, {companion_split.id, "layer-00001-of-00002.gguf"}, &files, &err) &&
            files.size() == 2 && files[0].path == companion_split.files[1].path,
        "an explicit split companion selects all shards starting at shard 1");
  companion_split.files.pop_back();
  check(!flyx::hub::select(companion_split, {companion_split.id, "layer-00002-of-00002.gguf"}, &files, &err) &&
            err.find("incomplete") != std::string::npos, "an explicit incomplete companion is refused");
  // Single complete split model in a repo can be selected without :QUANT.
  flyx::hub::Repo lone_split;
  lone_split.id = "org/split-only";
  lone_split.files = {file("m-BF16-00002-of-00002.gguf", 5), file("m-BF16-00001-of-00002.gguf", 50)};
  check(flyx::hub::select(lone_split, {lone_split.id}, &files, &err) && files.size() == 2 &&
            files[0].path == "m-BF16-00001-of-00002.gguf" && files[1].path == "m-BF16-00002-of-00002.gguf",
        "a lone split GGUF is selected in shard order without naming a quant");
  n.quant = "";
  check(!flyx::hub::select(r, n, &files, &err) && err.find("several") != std::string::npos, "no quantization named: which?");
  {  // a repository of .flyx files packed from GGUFs (flyx pack), a quantization each, chosen as GGUFs are
    flyx::hub::Repo tiers;
    tiers.id = "acme/Qwen3.8-27B-flyx";
    tiers.files = {file("Qwen3.8-27B-NVFP4.flyx", 17), file("Qwen3.8-27B-UD-IQ3_XXS.flyx", 11),
                   file("Qwen3.8-27B-IQ4_XS.flyx", 15), file("README.md", 1, "")};
    auto picked = [&](const std::string& quant) {
      return flyx::hub::select(tiers, {tiers.id, quant}, &files, &err) && files.size() == 1 ? files[0].path : "";
    };
    check(picked("NVFP4") == "Qwen3.8-27B-NVFP4.flyx", ".flyx files: :NVFP4");
    check(picked("iq4_xs") == "Qwen3.8-27B-IQ4_XS.flyx", ".flyx files: :iq4_xs, any case");
    check(picked("IQ3_XXS") == "Qwen3.8-27B-UD-IQ3_XXS.flyx", ".flyx files: :IQ3_XXS, the tag a lone UD-IQ3_XXS ends with");
    check(picked("Qwen3.8-27B-NVFP4.flyx") == "Qwen3.8-27B-NVFP4.flyx", ".flyx files: a file named");
    check(picked("Q8_0").empty() && err.find("no .flyx file for \"Q8_0\"") != std::string::npos &&
              err.find(tiers.id + ":IQ4_XS") != std::string::npos,
          ".flyx files: a quantization not there, the ones there listed (" + err + ")");
    check(picked("").empty() && err.find("several .flyx files") != std::string::npos,
          ".flyx files: none named, which? (" + err + ")");
    tiers.files.push_back(file("aux/mmproj-Q8_0.flyx", 1));
    tiers.files.push_back(file("mmproj-F16.gguf", 1));
    check(picked("Q8_0").empty() && err.find("no .flyx file") != std::string::npos,
          ".flyx files: one in a directory is no tier (" + err + ")");
    check(picked("mmproj-F16.gguf") == "mmproj-F16.gguf", ".flyx files: a GGUF beside them named by its file name");
    tiers.files.push_back(file("Qwen3.8-27B-NVFP4-v2.flyx", 17));
    tiers.files.push_back(file("Other-NVFP4.flyx", 17));
    check(picked("NVFP4").empty() && err.find("names several .flyx files") != std::string::npos &&
              err.find("Other-NVFP4.flyx") != std::string::npos,
          ".flyx files: a quantization two files carry is ambiguous (" + err + ")");
    check(picked("Other-NVFP4.flyx") == "Other-NVFP4.flyx", ".flyx files: then named by its file name");
    {  // the names a refusal lists load: a quantization two files carry by its file name, the revision asked kept
      flyx::hub::select(tiers, {tiers.id, "", "v2"}, &files, &err);
      check(err.find("name one (" + tiers.id + ":QUANT@v2)") != std::string::npos &&
                err.find(tiers.id + ":IQ4_XS@v2  (") != std::string::npos &&
                err.find(tiers.id + ":Qwen3.8-27B-NVFP4.flyx@v2  (") != std::string::npos &&
                err.find(tiers.id + ":NVFP4  (") == std::string::npos,
            ".flyx files: the listing's names, @v2 kept (" + err + ")");
      flyx::hub::select(tiers, {tiers.id}, &files, &err);
      check(err.find(tiers.id + ":IQ4_XS  (") != std::string::npos && err.find('@') == std::string::npos,
            ".flyx files: no @ for main (" + err + ")");
    }
    {  // only in directories: no name loads one, and the listing says so rather than offering names that fail
      flyx::hub::Repo nested;
      nested.id = "acme/Nested-flyx";
      nested.files = {file("a/Tiny-Q8_0.flyx", 1), file("b/Tiny-Q4_K_M.flyx", 1)};
      check(!flyx::hub::select(nested, {nested.id}, &files, &err) &&
                err.find("holds several .flyx files, and no name loads one:") != std::string::npos &&
                err.find("\n  a/Tiny-Q8_0.flyx  (") != std::string::npos &&
                err.find("0.0 GB; no name loads it: in a directory)") != std::string::npos &&
                err.find(nested.id + ":") == std::string::npos,
            ".flyx files: several in directories alone, listed by path, no name offered (" + err + ")");
      // two files whose names differ in case alone: neither loads (a case-insensitive cache keeps one of them), both
      // listed with why; another tier still does
      flyx::hub::Repo cased;
      cased.id = "acme/Cased-flyx";
      cased.files = {file("Tiny-Q8_0.flyx", 1), file("tiny-q8_0.flyx", 1), file("Tiny-Q4_K_M.flyx", 1)};
      for (const std::string& f : {"Tiny-Q8_0.flyx", "tiny-q8_0.flyx", "Q8_0"})
        check(!flyx::hub::select(cased, {cased.id, f}, &files, &err) &&
                  err.find("Tiny-Q8_0.flyx  (0.0 GB; no name loads it: beside tiny-q8_0.flyx, the same name on a "
                           "case-insensitive file system)") != std::string::npos &&
                  err.find(cased.id + ":Q4_K_M  (") != std::string::npos,
              ".flyx files: names that differ in case alone load neither (" + f + ": " + err + ")");
      check(flyx::hub::select(cased, {cased.id, "Q4_K_M"}, &files, &err) && files.size() == 1 &&
                files[0].path == "Tiny-Q4_K_M.flyx",
            ".flyx files: beside names that differ in case alone, another tier loads (" + err + ")");
      // a quantization that is another tier's file name: that tier by its file name, as select() reads the name
      flyx::hub::Repo clash;
      clash.id = "acme/Clash-flyx";
      clash.files = {file("Q8_0.flyx", 1), file("Tiny-Q8_0.flyx.flyx", 1)};
      for (const flyx::hub::FlyxTier& t : flyx::hub::flyx_tiers(clash))
        check(flyx::hub::select(clash, {clash.id, t.selector}, &files, &err) && files.size() == 1 &&
                  files[0].path == t.file.path,
              ".flyx files: each tier's selector loads it (" + t.selector + " -> " + t.file.path + ": " + err + ")");
      // a file name no name loads (case) asked for: refused as that, not read as a third file's quantization, whose
      // selector is its file name
      flyx::hub::Repo third;
      third.id = "acme/Third-flyx";
      third.files = {file("Q8_0.flyx", 1), file("q8_0.flyx", 1), file("Tiny-Q8_0.flyx.flyx", 1)};
      for (const std::string& f : {"Q8_0.flyx", "q8_0.flyx", "Q8_0.FLYX"})
        check(!flyx::hub::select(third, {third.id, f, "release"}, &files, &err) &&
                  err.find(third.id + ":" + f + " is ") != std::string::npos &&
                  err.find("which no name loads: beside ") != std::string::npos &&
                  err.find(third.id + ":Tiny-Q8_0.flyx.flyx@release  (") != std::string::npos,
              ".flyx files: a file name no name loads refused, not another's quantization (" + f + ": " + err + ")");
      const auto third_tiers = flyx::hub::flyx_tiers(third);
      check(third_tiers.size() == 1 && third_tiers[0].selector == "Tiny-Q8_0.flyx.flyx" &&
                flyx::hub::select(third, {third.id, third_tiers[0].selector}, &files, &err) && files.size() == 1 &&
                files[0].path == "Tiny-Q8_0.flyx.flyx",
            ".flyx files: a quantization that is a file's name at the top: the tier by its file name (" + err + ")");
      // Win32 names a path with trailing spaces or dots as the one without: such a sibling, a tier or not, stands
      // for the tier's file in the cache, so neither loads
      for (const std::string& alias : {"tiny-q8_0.flyx ", "Tiny-Q8_0.flyx.", "TINY-Q8_0.flyx. ."}) {
        flyx::hub::Repo dotted;
        dotted.id = "acme/Dotted-flyx";
        dotted.files = {file("Tiny-Q8_0.flyx", 1), file(alias, 1), file("Tiny-Q4_K_M.flyx", 1)};
        check(!flyx::hub::select(dotted, {dotted.id, "Q8_0"}, &files, &err) &&
                  err.find("Tiny-Q8_0.flyx  (0.0 GB; no name loads it: beside " + alias + ", the same name") !=
                      std::string::npos &&
                  flyx::hub::flyx_tiers(dotted).size() == 1,
              ".flyx files: a sibling with trailing spaces or dots no tier beside it (\"" + alias + "\": " + err + ")");
      }
      // the repository's one .flyx file, beside a path of its name that is no .flyx: no file a bare name serves
      flyx::hub::Repo lone;
      lone.id = "acme/Lone-flyx";
      lone.files = {file("Tiny-Q8_0.flyx", 1), file("Tiny-Q8_0.flyx.", 1)};
      check(!flyx::hub::select(lone, {lone.id}, &files, &err) &&
                err.find("no name loads one:\n  Tiny-Q8_0.flyx  (0.0 GB; no name loads it: beside Tiny-Q8_0.flyx., ") !=
                    std::string::npos,
            ".flyx files: a lone file one name with another path served by no name (" + err + ")");
    }
    {  // a file no name can take (a space) is no tier: its quantization is no other's, listed once
      flyx::hub::Repo spaced;
      spaced.id = "acme/Tiny-flyx";
      spaced.files = {file("Tiny-Q8_0.flyx", 1), file("Alternate model-Q8_0.flyx", 1), file("Tiny-Q4_K_M.FLYX", 1)};
      flyx::hub::select(spaced, {spaced.id}, &files, &err);
      size_t q8 = 0;
      for (size_t at = err.find(":Q8_0  ("); at != std::string::npos; at = err.find(":Q8_0  (", at + 1)) ++q8;
      check(q8 == 1 &&
                err.find("\n  Alternate model-Q8_0.flyx  (0.0 GB; no name loads it: a name no name can take)") !=
                    std::string::npos &&
                err.find(spaced.id + ":Q4_K_M  (") != std::string::npos,
            ".flyx files: a name no name can take no tier but listed with why, .FLYX one (" + err + ")");
      flyx::hub::Repo mixed = spaced;  // and one in a directory: every .flyx file listed, how it loads or why not
      mixed.files.push_back(file("old/Tiny-Q2_K.flyx", 1));
      check(!flyx::hub::select(mixed, {mixed.id}, &files, &err) &&
                err.find("\n  old/Tiny-Q2_K.flyx  (0.0 GB; no name loads it: in a directory)") != std::string::npos &&
                err.find("\n  Alternate model-Q8_0.flyx  (") != std::string::npos &&
                err.find(mixed.id + ":Q8_0  (") != std::string::npos,
            ".flyx files: a bare name's refusal lists the files no name loads too (" + err + ")");
      check(flyx::hub::select(spaced, {spaced.id, "Q8_0"}, &files, &err) && files.size() == 1 &&
                files[0].path == "Tiny-Q8_0.flyx",
            ".flyx files: :Q8_0 the tier's, not ambiguous with a file no name can take (" + err + ")");
    }
    {  // the tiers the dashboard lists, each by the name that loads it: its quantization, else its file name
      const auto listed = flyx::hub::flyx_tiers(tiers);
      std::string got;
      for (const auto& t : listed) {
        got += t.selector + " ";
        check(picked(t.selector) == t.file.path, "flyx_tiers: " + t.selector + " loads " + t.file.path);
      }
      check(got == "Qwen3.8-27B-NVFP4.flyx UD-IQ3_XXS IQ4_XS NVFP4-v2 Other-NVFP4.flyx ",
            "flyx_tiers: the top's files in order, a quantization two carry by file name (" + got + ")");
      flyx::hub::Repo with_gguf = tiers;
      with_gguf.files.push_back(file("Qwen3.8-27B-Q4_K_M.gguf", 16));
      check(flyx::hub::flyx_tiers(with_gguf).empty(), "flyx_tiers: none beside a GGUF model (select reads the GGUF)");
      flyx::hub::Repo with_checkpoint = tiers;
      with_checkpoint.files.push_back(file("config.json", 1));
      with_checkpoint.files.push_back(file("model.safetensors", 1));
      check(flyx::hub::flyx_tiers(with_checkpoint).empty(),
            "flyx_tiers: none beside config.json and safetensors (select reads those)");
      flyx::hub::Repo odd = tiers;
      odd.files = {file("model.flyx", 1), file("Mini-Q4_K_M.gguf.flyx", 1), file("with space-Q8_0.flyx", 1)};
      std::string odd_got;
      for (const auto& t : flyx::hub::flyx_tiers(odd)) {
        odd_got += t.selector + " ";
        check(flyx::hub::select(odd, {odd.id, t.selector}, &files, &err) && files.size() == 1 &&
                  files[0].path == t.file.path,
              "flyx_tiers: " + t.selector + " loads " + t.file.path + " (" + err + ")");
      }
      check(odd_got == "model.flyx Mini-Q4_K_M.gguf.flyx ",
            "flyx_tiers: by file name with no quantization or one ending .gguf; none a name cannot take (" + odd_got +
                ")");
    }
    // Files in directories only: the one is what a name without a quantization picks, and a quantization finds none.
    tiers.files = {file("aux/Other-Q8_0.flyx", 1)};
    check(picked("F16").empty() &&
              err.find("no .flyx file for \"F16\" a name loads; it has:\n  aux/Other-Q8_0.flyx  (") !=
                  std::string::npos,
          ".flyx files: none at the top, a quantization finds none (" + err + ")");
    check(picked("") == "aux/Other-Q8_0.flyx", ".flyx files: none at the top, the one in a directory unnamed");
    tiers.files = {file("Base-F16.flyx", 1), file("aux/Other-Q8_0.flyx", 1)};
    check(picked("") == "Base-F16.flyx", ".flyx files: one at the top, a name without a quantization picks it");
  }
  check(flyx::hub::mtp_file(r) && flyx::hub::mtp_file(r)->path == "MTP/mtp-Qwen3.8-27B-Q4_0.gguf", "the MTP file");
  check(flyx::hub::mmproj_file(r) && flyx::hub::mmproj_file(r)->path == "mmproj-F16.gguf", "the mmproj file");
  {
    check(flyx::hub::select(r, {r.id, "mmproj-F16.gguf"}, &files, &err) && files.size() == 1 &&
              files[0].path == "mmproj-F16.gguf",
          "select resolves repo:mmproj-F16.gguf companion directly");
    check(flyx::hub::select(r, {r.id, "mtp-Qwen3.8-27B-Q4_0.gguf"}, &files, &err) && files.size() == 1 &&
              files[0].path == "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
          "select resolves repo:mtp-*.gguf companion by basename");
    flyx::hub::Repo df;
    df.id = "org/model-DFlash2-GGUF";
    df.info.gguf_architecture = "dflash";
    df.files = {file("Model-DFlash2-Draft-BF16.gguf", 5)};
    check(flyx::hub::select(df, {df.id, "Model-DFlash2-Draft-BF16.gguf"}, &files, &err) && files.size() == 1 &&
              files[0].path == "Model-DFlash2-Draft-BF16.gguf",
          "select resolves repo:file.gguf directly for dflash GGUF drafter repos");
  }
  // mmproj_gguf_name edge cases (subfolders, imatrix, MTP, negative qualifiers) and precision ranking.
  check(flyx::hub::mmproj_gguf_name("mmproj-BF16.gguf") && flyx::hub::mmproj_gguf_name("mmproj/vision.gguf") &&
            flyx::hub::mmproj_gguf_name("qwen-mmproj-f16.gguf") &&
            !flyx::hub::mmproj_gguf_name("imatrix_mmproj.gguf") && !flyx::hub::mmproj_gguf_name("MTP/mmproj.gguf") &&
            !flyx::hub::mmproj_gguf_name("Qwen3-no-mmproj-Q4_K_M.gguf") &&
            !flyx::hub::mmproj_gguf_name("Qwen3-without-mmproj-Q8_0.gguf"),
        "mmproj_gguf_name handles subfolders and excludes imatrix/MTP/no-mmproj");
  check(flyx::hub::model_gguf_name("Qwen3-no-mmproj-Q4_K_M.gguf") && !flyx::hub::model_gguf_name("mmproj/vision.gguf"),
        "model_gguf_name keeps no-mmproj models and excludes mmproj/ subfolders");
  {
    flyx::hub::Repo vr;
    vr.id = "org/vlm-GGUF";
    vr.files = {file("mmproj-Q8_0.gguf", 1), file("mmproj-F32.gguf", 4), file("mmproj/mmproj-F16.gguf", 2),
                file("mmproj-BF16.gguf", 2)};
    check(flyx::hub::mmproj_file(vr) && flyx::hub::mmproj_file(vr)->path == "mmproj-BF16.gguf",
          "mmproj_file prefers BF16 over F16/F32/Q8_0");
    vr.files = {file("mmproj-Q8_0.gguf", 1), file("mmproj-F32.gguf", 4), file("mmproj/mmproj-F16.gguf", 2)};
    check(flyx::hub::mmproj_file(vr) && flyx::hub::mmproj_file(vr)->path == "mmproj/mmproj-F16.gguf",
          "mmproj_file prefers F16 over F32/Q8_0 (including mmproj/ subfolder)");
    vr.files = {file("mmproj-Q8_0.gguf", 1), file("mmproj-F32.gguf", 4)};
    check(flyx::hub::mmproj_file(vr) && flyx::hub::mmproj_file(vr)->path == "mmproj-F32.gguf",
          "mmproj_file prefers F32 over Q8_0");
  }
  flyx::hub::Repo one;
  one.id = "x/y";
  one.files = {file("llama-2-7b.Q4_K_M.gguf", 4)};
  check(flyx::hub::gguf_choices(one)[0].quant == "Q4_K_M" && flyx::hub::select(one, {one.id}, &files, &err),
        "a lone GGUF, its quantization after a dot; named without one");
  flyx::hub::Repo d;
  d.id = "z-lab/Qwen3.8-27B-DFlash2";
  d.architectures = {"DFlash2DraftModel"};
  d.files = {file("config.json", 1, ""), file("model.safetensors", 3), file("assets/figure.png", 1), file("README.md", 1, "")};
  check(flyx::hub::select(d, {d.id}, &files, &err) && files.size() == 2 && files[0].path == "config.json" &&
            files[1].path == "model.safetensors",
        "a drafter's repository: its config and safetensors");
  d.id = "Qwen/Qwen3-0.6B", d.architectures = {"Qwen3ForCausalLM"};
  const bool picked = flyx::hub::select(d, {d.id}, &files, &err);
  check(!picked && err.find("transformers checkpoint") != std::string::npos,
        "a transformers checkpoint is no drafter: says what flyx reads (" + err + ")");
}

std::string read_all(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// ---- a cache with two snapshots of one repository --------------------------------------------------------------
// As the cache holds them: the blob by its id, an entry for it in each snapshot that has it (a link, else a hard link,
// else a copy, as hub::fetch places them where links are not allowed).
void put(const fs::path& repo, const std::string& commit, const std::string& path, const std::string& content) {
  const fs::path blob = repo / "blobs" / sha(content, true), entry = repo / "snapshots" / commit / path;
  fs::create_directories(blob.parent_path());
  fs::create_directories(entry.parent_path());
  if (!fs::exists(blob)) std::ofstream(blob, std::ios::binary) << content;
  std::error_code ec;
  fs::create_symlink(fs::relative(blob, entry.parent_path()), entry, ec);
  if (ec) ec.clear(), fs::create_hard_link(blob, entry, ec);
  if (ec) fs::copy_file(blob, entry);
}

void cache_snapshots(const fs::path& tmp) {
  check(flyx::hub::quant_in_name("Qwen3.8-27B-UD-IQ2_S.gguf") == "UD-IQ2_S" && flyx::hub::quant_in_name("model.gguf").empty() &&
            flyx::hub::quant_in_name("x-Q4_K_M-00001-of-00002.gguf") == "Q4_K_M",
        "a quantization from a file's name, none where it names none");
  check(flyx::hub::model_gguf_name("a/x-Q4_0.gguf") && !flyx::hub::model_gguf_name("MTP/x.gguf") &&
            !flyx::hub::model_gguf_name("a/mtp/x.gguf") && !flyx::hub::model_gguf_name("mtp-x.gguf") &&
            !flyx::hub::model_gguf_name("mmproj-F16.gguf") && flyx::parse_split_gguf_name("x-00001-of-00002.gguf"),
        "model GGUFs by name: no MTP layers, projectors; split parts told");
  const std::string part = "dir-of-models/x-Q4_K_M-000002-of-000003.GGuF";
  check(flyx::gguf_header_path(part) == "dir-of-models/x-Q4_K_M-000001-of-000003.GGuF" &&
            flyx::hub::quant_in_name(part) == "Q4_K_M",
        "the Hub and the local reader agree on a six-digit shard and preserve extension case");
  for (const char* invalid : {"x-00000-of-00002.gguf", "x-00003-of-00002.gguf", "x-00001-of-00001.gguf",
                              "x-0001-of-0002.gguf", "x-00001-of-000002.gguf", "x-00a01-of-00002.gguf",
                              "x-00001-of-00002.gguf/index.gguf", "x-0000000001-of-0000000002.gguf"})
    check(!flyx::parse_split_gguf_name(invalid), std::string("not a split GGUF: ") + invalid);
  // DSpark files are companions of the models beside them. The default is independent of the listing order.
  check(flyx::hub::dspark_gguf_name("dspark-Inkling-2-Mini-Q8_0.gguf") && flyx::hub::dspark_gguf_name("DSpark/x.gguf") &&
            flyx::hub::dspark_gguf_name("a/dspark/x-BF16.gguf") && !flyx::hub::dspark_gguf_name("dspark-imatrix.gguf") &&
            !flyx::hub::dspark_gguf_name("Inkling-2-Mini-Q4_K_M.gguf") && !flyx::hub::dspark_gguf_name("dspark-x.bin") &&
            !flyx::hub::model_gguf_name("dspark-Inkling-2-Mini-Q8_0.gguf") && !flyx::hub::model_gguf_name("dspark/x.gguf") &&
            !flyx::hub::model_gguf_name("old_support/x-Q4_0.gguf"),
        "DSpark GGUFs by name: no models; nor what a repository keeps under old_support/");
  {
    flyx::hub::Repo ir;
    ir.id = "acme/Inkling-GGUF";
    ir.files = {file("Inkling-Q4_K_M.gguf", 9), file("dspark-Inkling-Q8_0_Old.gguf", 402278560),
                file("dspark/dspark-Inkling-BF16.gguf", 647792800), file("dspark-Inkling-Q8_0.gguf", 503889952)};
    for (int order = 0; order < 2; ++order) {
      std::vector<flyx::hub::RepoFile> drafters;
      for (const auto& f : ir.files)
        if (flyx::hub::dspark_gguf_name(f.path)) drafters.push_back(f);
      const auto ranked = flyx::hub::ranked_dspark_paths(drafters);
      check(ranked.size() == 3 && ranked[0] == "dspark-Inkling-Q8_0.gguf" && flyx::hub::gguf_choices(ir).size() == 1,
            "the canonical DSpark quantization precedes its smaller suffixed variant in either listing order");
      std::reverse(ir.files.begin(), ir.files.end());
    }
    std::vector<flyx::hub::RepoFile> picked;
    std::string why;
    check(flyx::hub::select(ir, {ir.id, "dspark-Inkling-Q8_0.gguf"}, &picked, &why) && picked.size() == 1 &&
              picked[0].path == "dspark-Inkling-Q8_0.gguf",
          "select resolves repo:dspark-*.gguf companion directly (--drafter-file ORG/NAME:dspark-*.gguf)");
  }
  const std::string old_c = "1111111111111111111111111111111111111111", new_c = "2222222222222222222222222222222222222222";
  const fs::path repo = tmp / "models--acme--two-GGUF";
  const std::string q4(5000, 'q'), iq2(3000, 'i'), q8(9000, '8');
  put(repo, old_c, "two-Q4_K_M.gguf", q4);
  put(repo, old_c, "two-IQ2_S.gguf", iq2);  // only in the old snapshot: the repository moved on
  put(repo, new_c, "two-Q4_K_M.gguf", q4);
  put(repo, new_c, "two-Q8_0.gguf", q8);
  fs::create_directories(repo / "refs");
  std::ofstream(repo / "refs" / "main", std::ios::binary) << new_c;
  set_env("HF_HUB_CACHE", from_path(tmp));
  const auto snaps = flyx::hub::cached();
  check(snaps.size() == 2 && snaps[0].commit == new_c && snaps[0].current && snaps[1].commit == old_c &&
            !snaps[1].current && snaps[1].files.size() == 2 && snaps[0].files.size() == 2,
        "every snapshot: refs/main's first, then the old one with the file only it has");
  flyx::hub::Repo r;
  std::string err;
  set_env("HF_HUB_OFFLINE", "1");
  flyx::hub::Name n;
  std::vector<flyx::hub::RepoFile> files;
  std::vector<std::string> paths;
  const bool old_ok = flyx::hub::parse_name("acme/two-GGUF:IQ2_S@" + old_c, &n) &&
                      flyx::hub::describe(n.repo, n.revision, &r, &err) && flyx::hub::select(r, n, &files, &err) &&
                      flyx::hub::fetch(r, files, &paths, nullptr, nullptr, &err);
  check(old_ok && r.commit == old_c && read_all(to_path(paths[0])) == iq2,
        "org/name:QUANT@commit: the old snapshot's file, offline" + (old_ok ? "" : ": " + err));
  check(flyx::hub::describe("acme/two-GGUF", "main", &r, &err) && r.commit == new_c && flyx::hub::gguf_choices(r).size() == 2,
        "  and main is the new snapshot");
  set_env("HF_HUB_OFFLINE", "");
  uint64_t freed = 0;
  bool ok = flyx::hub::remove_cached("acme/two-GGUF", old_c, {"two-Q4_K_M.gguf"}, &freed, &err);
  check(ok && !fs::exists(fs::symlink_status(repo / "snapshots" / old_c / "two-Q4_K_M.gguf")) &&
            read_all(repo / "snapshots" / new_c / "two-Q4_K_M.gguf") == q4,
        "deleting a file the newer snapshot has too: the newer one still reads it" + (ok ? "" : ": " + err));
  ok = flyx::hub::remove_cached("acme/two-GGUF", old_c, {"two-IQ2_S.gguf"}, &freed, &err);
  check(ok && freed >= iq2.size() && !fs::exists(repo / "blobs" / sha(iq2, true)),
        "deleting a file only one snapshot has: its blob goes, its bytes freed (" + std::to_string(freed) + ")");  // a copy and its blob: twice
  check(!flyx::hub::remove_cached("acme/two-GGUF", new_c, {"../../../x.gguf"}, &freed, &err) &&
            !flyx::hub::remove_cached("acme/two-GGUF", new_c, {"none.gguf"}, &freed, &err),
        "nothing outside the snapshot, nothing it lacks");
  {
    // A snapshot may contain a standalone copy. Two model files can share their size and both outer megabytes.
    const fs::path copy = repo / "snapshots" / new_c / "copied.gguf";
    const std::string data((2u << 20) + 1, 'a');
    std::string other = data;
    other[1u << 20] = 'b';
    const fs::path other_blob = repo / "blobs" / sha(other, true);
    const fs::path partial = repo / "blobs" / (sha(data, true) + ".incomplete");
    std::ofstream(copy, std::ios::binary) << data;
    std::ofstream(other_blob, std::ios::binary) << other;
    ok = flyx::hub::remove_cached("acme/two-GGUF", new_c, {"copied.gguf"}, &freed, &err);
    check(ok && !fs::exists(copy) && freed == data.size() && fs::exists(other_blob),
          "deleting a standalone copy keeps a different blob with identical ends");
    std::ofstream(copy, std::ios::binary) << data;
    std::ofstream(partial, std::ios::binary) << data;
    ok = flyx::hub::remove_cached("acme/two-GGUF", new_c, {"copied.gguf"}, &freed, &err);
    check(ok && freed == data.size() && fs::exists(partial), "a partial download with matching bytes is kept");
    const fs::path own_blob = repo / "blobs" / sha(data, true);
    std::ofstream(copy, std::ios::binary) << data;
    std::ofstream(own_blob, std::ios::binary) << data;
    ok = flyx::hub::remove_cached("acme/two-GGUF", new_c, {"copied.gguf"}, &freed, &err);
    check(ok && !fs::exists(own_blob) && fs::exists(other_blob) && freed == 2 * data.size(),
          "a standalone copy and its matching unreferenced blob are both reclaimed");
  }
  {
    // Dangling symlinks and symlinks to partial/directory entries inside blobs/ must not abort removal or delete
    // partial files when removing cached snapshot entries.
    std::error_code sec;
    const fs::path snap = repo / "snapshots" / new_c;
    const fs::path missing_blob = repo / "blobs" / std::string(64, 'e');
    const fs::path part_blob = repo / "blobs" / (std::string(64, 'f') + ".flyx-part");
    std::ofstream(part_blob, std::ios::binary) << "partial";
    const fs::path dangling = snap / "dangling.gguf";
    const fs::path sibling = snap / "sibling.gguf";
    const fs::path part_link = snap / "part_link.gguf";
    std::ofstream(sibling, std::ios::binary) << "sibling";
    fs::create_symlink(fs::path("../../blobs") / missing_blob.filename(), dangling, sec);
    if (!sec) {
      fs::create_symlink(fs::path("../../blobs") / part_blob.filename(), part_link, sec);
      err.clear();
      ok = flyx::hub::remove_cached("acme/two-GGUF", new_c, {"dangling.gguf", "sibling.gguf"}, &freed, &err);
      check(ok && !fs::exists(fs::symlink_status(dangling)) && !fs::exists(fs::symlink_status(sibling)),
            "dangling symlink does not abort remove_cached or leave remaining shards: " + err);
      err.clear();
      ok = flyx::hub::remove_cached("acme/two-GGUF", new_c, {"part_link.gguf"}, &freed, &err);
      check(ok && !fs::exists(fs::symlink_status(part_link)) && fs::exists(part_blob),
            "symlink to .flyx-part only removes symlink and keeps partial blob: " + err);
    }
    fs::remove(part_blob, sec);
    fs::remove(sibling, sec);
  }
  {
    // Path traversal / invalid revision validation across parse_name(), describe(), and fetch().
    flyx::hub::Name bad_n;
    check(!flyx::hub::parse_name("acme/two-GGUF@.", &bad_n) && !flyx::hub::parse_name("acme/two-GGUF@.hidden", &bad_n),
          "parse_name rejects '.' and leading-dot revisions");
    flyx::hub::Repo bad_r;
    err.clear();
    check(!flyx::hub::describe("acme/two-GGUF", "../../other", &bad_r, &err) &&
              err.find("revision") != std::string::npos,
          "describe rejects path-traversal revision: " + err);
    const fs::path escape_target = repo.parent_path() / "escaped_ref";
    std::ofstream(escape_target, std::ios::binary) << "keep";
    flyx::hub::Repo evil;
    evil.id = "acme/two-GGUF";
    evil.commit = new_c;
    evil.revision = "../../escaped_ref";
    std::vector<std::string> out_paths;
    check(!flyx::hub::fetch(evil, {}, &out_paths, nullptr, nullptr, &err) && read_all(escape_target) == "keep",
          "fetch rejects path-traversal revision without overwriting files outside cache");
    evil.revision = "main";
    check(!flyx::hub::fetch(evil, {file("../escape.gguf", 4, std::string(64, '1'))}, &out_paths, nullptr, nullptr, &err),
          "fetch rejects unsafe RepoFile path");
    evil.id = "../bad/repo";
    check(!flyx::hub::fetch(evil, {}, &out_paths, nullptr, nullptr, &err), "fetch rejects invalid repo id");
    evil.id = "acme/two-GGUF";
    evil.commit = "not-a-commit";
    check(!flyx::hub::fetch(evil, {}, &out_paths, nullptr, nullptr, &err), "fetch rejects invalid commit");
    std::error_code sec;
    fs::remove(escape_target, sec);
  }
}

// ---- a drafter's kind from a cached config ----------------------------------------------------------------------
// Its config's architecture: Tencent's DSpineDraftModel is DSpine, z-lab's DFlashDraftModel DFlash; Google's
// Gemma4AssistantForCausalLM and Gemma4UnifiedAssistantForCausalLM are Gemma 4's assistant, its MTP drafter, which
// --drafter calls mtp.
void cached_drafter_kinds(const fs::path& tmp) {
  const std::string commit = "3333333333333333333333333333333333333333";
  const std::pair<const char*, const char*> cases[] = {{"DSpine", "DSpineDraftModel"},
                                                       {"DFlash", "DFlashDraftModel"},
                                                       {"Gemma-Assistant", "Gemma4AssistantForCausalLM"},
                                                       {"Gemma-E-Assistant", "Gemma4UnifiedAssistantForCausalLM"}};
  for (const auto& [name, arch] : cases) {
    const std::string dir = std::string("models--acme--") + name;
    const std::string config = std::string(R"({"architectures": [")") + arch + R"("], "dflash_config": {}})";
    put(tmp / dir, commit, "config.json", config);
    fs::create_directories(tmp / dir / "refs");
    std::ofstream(tmp / dir / "refs" / "main", std::ios::binary) << commit;
  }
  set_env("HF_HUB_CACHE", from_path(tmp));
  flyx::hub::Repo spine, flash;
  check(flyx::hub::in_cache("acme/DSpine", "main", &spine) && flyx::hub::drafter_kind(spine) == "dspine",
        "a DSpineDraftModel: DSpine");
  check(flyx::hub::in_cache("acme/DFlash", "main", &flash) && flyx::hub::drafter_kind(flash) == "dflash",
        "a DFlashDraftModel: DFlash");
  for (const char* name : {"acme/Gemma-Assistant", "acme/Gemma-E-Assistant"}) {
    flyx::hub::Repo assistant;
    check(flyx::hub::in_cache(name, "main", &assistant) && flyx::hub::is_drafter(assistant) &&
              flyx::hub::drafter_kind(assistant) == "mtp",
          std::string(name) + ": Gemma 4's assistant, --drafter mtp");
  }
  const fs::path cfg = tmp / "models--acme--DFlash" / "snapshots" / commit / "config.json";
  for (bool oversized : {false, true}) {
    {
      std::ofstream file(cfg, std::ios::binary | std::ios::trunc);
      file << R"({"architectures":["DFlashDraftModel"],"x":)" << std::string(70, '[') << "0" << std::string(70, ']') << "}";
      if (oversized) {
        file.seekp(0);
        file << R"({"architectures":["DFlashDraftModel"]})" << std::string(16u << 20, ' ');
      }
    }
    flyx::hub::Repo bounded;
    check(flyx::hub::in_cache("acme/DFlash", "main", &bounded) && bounded.architectures.empty(),
          "cache inventory skips config beyond its size or depth limit");
  }
}

void cached_allow_path_guard() {
  auto norm = [](const fs::path& p) {
    std::string s = from_path(p);
    std::replace(s.begin(), s.end(), '\\', '/');
    return s;
  };
  std::vector<std::string> touched_blocked;
  auto record_if_blocked = [&](const fs::path& p, const char* op) {
    const std::string s = norm(p);
    if (s.find("blocked") != std::string::npos || s.find("evil") != std::string::npos)
      touched_blocked.push_back(std::string(op) + ":" + s);
  };
  const std::string root = "/hf_cache";
  const std::string commit_ok = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  const std::string commit_blocked = "blocked000000000000000000000000000000000";
  const std::string repo_ok = root + "/models--acme--good";
  const std::string snaps_ok = repo_ok + "/snapshots";
  const std::string snap_ok = snaps_ok + "/" + commit_ok;

  flyx::hub::CacheFs fake_fs;
  fake_fs.root = root;
  fake_fs.is_symlink = [](const fs::path&, std::error_code&) { return false; };  // the paths are not on the disk
  fake_fs.is_directory = [&](const fs::path& p, std::error_code&) {
    record_if_blocked(p, "is_directory");
    const std::string s = norm(p);
    return s == root || s == repo_ok || s == snaps_ok || s == snap_ok || s == snap_ok + "/sub";
  };
  fake_fs.is_regular_file = [&](const fs::path& p, std::error_code&) {
    record_if_blocked(p, "is_regular_file");
    const std::string s = norm(p);
    return s == snap_ok + "/good-Q4_K_M.gguf" || s == snap_ok + "/sub/extra.gguf";
  };
  fake_fs.file_size = [&](const fs::path& p, std::error_code&) -> uint64_t {
    record_if_blocked(p, "file_size");
    return 4096;
  };
  fake_fs.last_write_time = [&](const fs::path& p, std::error_code&) {
    record_if_blocked(p, "last_write_time");
    return fs::file_time_type::clock::now();
  };
  fake_fs.for_each_dir_entry = [&](const fs::path& p, const std::function<bool(const fs::path&)>& visit,
                                   std::error_code&) {
    record_if_blocked(p, "for_each_dir_entry");
    const std::string s = norm(p);
    std::vector<fs::path> entries;
    if (s == root) {
      entries = {p / "models--acme--blocked", p / "models--acme--good"};
    } else if (s == snaps_ok) {
      entries = {p / commit_blocked, p / commit_ok};
    } else if (s == snap_ok) {
      entries = {p / "evil_link.gguf", p / "evil_dir", p / "good-Q4_K_M.gguf", p / "sub"};
    } else if (s == snap_ok + "/sub") {
      entries = {p / "extra.gguf"};
    }
    for (const auto& e : entries)
      if (!visit(e)) break;
  };
  fake_fs.read_text = [&](const fs::path& p) -> std::string {
    record_if_blocked(p, "read_text");
    const std::string s = norm(p);
    if (s == repo_ok + "/refs/main") return commit_ok;
    if (s == snap_ok + "/config.json") return R"({"architectures":["DFlash2DraftModel"]})";
    return {};
  };

  auto allow = [](std::string_view p) {
    return p.find("blocked") == std::string_view::npos && p.find("evil") == std::string_view::npos;
  };
  const auto snaps = flyx::hub::cached(allow, fake_fs);
  check(touched_blocked.empty(),
        "hub::cached never invokes target-following fs ops on blocked repos/commits/entries (touched=" +
            std::to_string(touched_blocked.size()) + ")");
  check(snaps.size() == 1 && snaps[0].repo == "acme/good" && snaps[0].commit == commit_ok && snaps[0].current &&
            snaps[0].files.size() == 2 && snaps[0].architectures == std::vector<std::string>{"DFlash2DraftModel"},
        "hub::cached still enumerates allowed snapshot files and config.json when blocked entries are skipped");
  // Also verify blocked refs/main and config.json are never read.
  touched_blocked.clear();
  std::vector<std::string> reads;
  fake_fs.read_text = [&](const fs::path& p) -> std::string {
    reads.push_back(norm(p));
    return {};
  };
  auto deny_meta = [&](std::string_view p) {
    std::string s(p);
    std::replace(s.begin(), s.end(), '\\', '/');
    return allow(p) && s.find("refs/main") == std::string::npos && s.find("config.json") == std::string::npos;
  };
  const auto snaps2 = flyx::hub::cached(deny_meta, fake_fs);
  check(reads.empty() && snaps2.size() == 1 && !snaps2[0].current && snaps2[0].architectures.empty(),
        "hub::cached skips reading refs/main and config.json when blocked by allow_path");

  // Item 3 (deterministic CacheFs): directory symlinks are never descended into, while file symlinks to blobs still work.
  std::vector<std::string> descended_links;
  flyx::hub::CacheFs sym_fs = fake_fs;
  sym_fs.is_symlink = [&](const fs::path& p, std::error_code&) {
    const std::string s = norm(p);
    return s == snap_ok + "/dir_link" || s == snap_ok + "/good-Q4_K_M.gguf";
  };
  sym_fs.is_directory = [&](const fs::path& p, std::error_code&) {
    const std::string s = norm(p);
    return s == root || s == repo_ok || s == snaps_ok || s == snap_ok || s == snap_ok + "/dir_link";
  };
  sym_fs.is_regular_file = [&](const fs::path& p, std::error_code&) {
    const std::string s = norm(p);
    return s == snap_ok + "/good-Q4_K_M.gguf";
  };
  sym_fs.for_each_dir_entry = [&](const fs::path& p, const std::function<bool(const fs::path&)>& visit,
                                  std::error_code&) {
    const std::string s = norm(p);
    if (s == snap_ok + "/dir_link") {
      descended_links.push_back(s);
      visit(p / "leaked.gguf");
      return;
    }
    std::vector<fs::path> entries;
    if (s == root) entries = {p / "models--acme--good"};
    else if (s == snaps_ok) entries = {p / commit_ok};
    else if (s == snap_ok) entries = {p / "dir_link", p / "good-Q4_K_M.gguf"};
    for (const auto& e : entries)
      if (!visit(e)) break;
  };
  const auto sym_snaps = flyx::hub::cached({}, sym_fs);
  check(descended_links.empty() && sym_snaps.size() == 1 && sym_snaps[0].files.size() == 1 &&
            sym_snaps[0].files[0].path == "good-Q4_K_M.gguf",
        "hub::cached never descends into directory symlinks while preserving file symlinks to blobs");

  // Linked repo, snapshots, and commit roots are rejected in both hub::cached and detail::from_cache.
  for (const auto& [label, linked_root] : std::vector<std::pair<std::string, std::string>>{
           {"repo", repo_ok}, {"snapshots", snaps_ok}, {"commit", snap_ok}}) {
    std::vector<std::string> enumerated_under;
    flyx::hub::CacheFs root_link_fs = sym_fs;
    root_link_fs.is_symlink = [&](const fs::path& p, std::error_code&) {
      const std::string s = norm(p);
      return s == linked_root || s == snap_ok + "/good-Q4_K_M.gguf";
    };
    root_link_fs.for_each_dir_entry = [&](const fs::path& p, const std::function<bool(const fs::path&)>& visit,
                                          std::error_code&) {
      const std::string s = norm(p);
      if (s == linked_root || s == snap_ok) enumerated_under.push_back(s);
      std::vector<fs::path> entries;
      if (s == root) entries = {p / "models--acme--good"};
      else if (s == snaps_ok) entries = {p / commit_ok};
      else if (s == snap_ok) entries = {p / "good-Q4_K_M.gguf"};
      for (const auto& e : entries)
        if (!visit(e)) break;
    };
    const auto listed = flyx::hub::cached({}, root_link_fs);
    flyx::hub::Repo resolved;
    const bool got_main = flyx::hub::detail::from_cache("acme/good", "main", &resolved, {}, root_link_fs);
    const bool got_commit = flyx::hub::detail::from_cache("acme/good", commit_ok, &resolved, {}, root_link_fs);
    check(listed.empty() && !got_main && !got_commit && enumerated_under.empty(),
          "linked " + label + " root directory is rejected before enumerating snapshot entries");
  }
}

void secondary_cache_policy_and_traversal(const fs::path& tmp) {
  auto norm = [](std::string_view p) {
    std::string s(p);
    std::replace(s.begin(), s.end(), '\\', '/');
    return s;
  };
  const std::string commit_a = "1111111111111111111111111111111111111111";
  const std::string commit_b = "2222222222222222222222222222222222222222";
  // Item 2a: hub::describe offline fallback and hub::in_cache enforce allow_path.
  {
    const fs::path cache = tmp / "offline_policy";
    const fs::path repo = cache / "models--acme--policy-GGUF";
    put(repo, commit_a, "ok-Q4_K_M.gguf", "aaaa");
    put(repo, commit_a, "evil-Q8_0.gguf", "bbbb");
    fs::create_directories(repo / "refs");
    std::ofstream(repo / "refs" / "main", std::ios::binary) << commit_a;
    set_env("HF_HUB_CACHE", from_path(cache));
    set_env("HF_HUB_OFFLINE", "1");
    auto deny_evil = [&](std::string_view p) { return norm(p).find("evil") == std::string::npos; };
    auto deny_all = [](std::string_view) { return false; };
    flyx::hub::Repo r;
    std::string err;
    check(flyx::hub::describe("acme/policy-GGUF", "main", &r, &err, nullptr, deny_evil) && r.from_cache &&
              r.files.size() == 1 && r.files[0].path == "ok-Q4_K_M.gguf",
          "describe offline fallback filters denied snapshot entries via allow_path: " + err);
    r = {};
    check(!flyx::hub::describe("acme/policy-GGUF", "main", &r, &err, nullptr, deny_all),
          "describe offline fallback fails when allow_path denies cached repo");
    check(!flyx::hub::in_cache("acme/policy-GGUF", "main", &r, deny_all),
          "in_cache fails when allow_path denies cached repo");
    set_env("HF_HUB_OFFLINE", "");
  }
  // Item 2b: hub::fetch rejects derived cache paths before creating dirs or placing files.
  {
    const fs::path denied_cache = tmp / "denied_fetch_cache";
    set_env("HF_HUB_CACHE", from_path(denied_cache));
    flyx::hub::Repo r;
    r.id = "acme/fetch-denied";
    r.commit = commit_a;
    r.revision = "main";
    const auto f = file("m-Q4_K_M.gguf", 16, std::string(64, 'a'));
    std::vector<std::string> paths;
    std::string err;
    auto deny_file = [&](std::string_view p) { return norm(p).find("m-Q4_K_M.gguf") == std::string::npos; };
    check(!flyx::hub::fetch(r, {f}, &paths, nullptr, nullptr, &err, deny_file) &&
              err.find("remote path policy") != std::string::npos && paths.empty() && !fs::exists(denied_cache),
          "hub::fetch rejects denied destination path before creating cache dirs: " + err);
    err.clear();
    auto deny_blob = [&](std::string_view p) { return norm(p).find("/blobs/") == std::string::npos; };
    check(!flyx::hub::fetch(r, {f}, &paths, nullptr, nullptr, &err, deny_blob) &&
              err.find("remote path policy") != std::string::npos && paths.empty() && !fs::exists(denied_cache),
          "hub::fetch rejects denied blob path before creating cache dirs: " + err);
    // Item 1 (PR #74 follow-up): deny ONLY the PartialBlob progress .map path and verify no filesystem I/O occurs.
    err.clear();
    bool saw_part_data = false, saw_part_map = false;
    auto deny_only_map = [&](std::string_view p) {
      const std::string s = norm(p);
      if (s.ends_with(".flyx-part")) saw_part_data = true;
      if (s.ends_with(".flyx-part.map")) {
        saw_part_map = true;
        return false;
      }
      return true;
    };
    check(!flyx::hub::fetch(r, {f}, &paths, nullptr, nullptr, &err, deny_only_map) && saw_part_data && saw_part_map &&
              err.find("remote path policy") != std::string::npos && paths.empty() && !fs::exists(denied_cache),
          "hub::fetch rejects denied PartialBlob .map path before any filesystem I/O: " + err);
  }
  struct SharedRepo {
    fs::path blob, snap_a, snap_b;
  };
  auto make_shared_blob_repo = [&](const fs::path& repo, const std::string& payload, bool sym_b = false) {
    const std::string blob_id = sha(payload, true);
    const fs::path blob = repo / "blobs" / blob_id;
    const fs::path snap_a = repo / "snapshots" / commit_a;
    const fs::path snap_b = repo / "snapshots" / commit_b;
    fs::create_directories(blob.parent_path());
    fs::create_directories(snap_a);
    fs::create_directories(snap_b);
    std::ofstream(blob, std::ios::binary) << payload;
    fs::create_hard_link(blob, snap_a / "model.gguf");
    if (sym_b) {
      std::error_code sym_ec;
      fs::create_symlink(fs::path("../../blobs") / blob_id, snap_b / "model.gguf", sym_ec);
      if (sym_ec) fs::create_hard_link(blob, snap_b / "model.gguf");
    } else {
      fs::create_hard_link(blob, snap_b / "model.gguf");
    }
    return SharedRepo{blob, snap_a, snap_b};
  };
  // Item 2c: hub::remove_cached retains a shared/unverified blob when allow_path denies another snapshot entry,
  // and refuses to delete a denied target entry.
  {
    const fs::path cache = tmp / "remove_policy";
    const auto [blob, snap_a, snap_b] = make_shared_blob_repo(cache / "models--acme--shared-GGUF", "shared-model-bytes");
    set_env("HF_HUB_CACHE", from_path(cache));
    uint64_t freed = 0;
    std::string err;
    auto deny_b = [&](std::string_view p) { return norm(p).find(commit_b) == std::string::npos; };
    check(!flyx::hub::remove_cached("acme/shared-GGUF", commit_b, {"model.gguf"}, &freed, &err, deny_b) &&
              err.find("remote path policy") != std::string::npos && fs::exists(snap_b / "model.gguf"),
          "remove_cached refuses to remove entry denied by allow_path: " + err);
    err.clear();
    check(flyx::hub::remove_cached("acme/shared-GGUF", commit_a, {"model.gguf"}, &freed, &err, deny_b) &&
              !fs::exists(snap_a / "model.gguf") && fs::exists(blob) && fs::exists(snap_b / "model.gguf"),
          "remove_cached safely retains blob when allow_path denies another snapshot during reference scan: " + err);
  }
  // Item 2 (PR #74 follow-up): remove_cached independently rejects linked repo/snapshots/commit/blobs roots (CacheFs).
  {
    const fs::path cache = tmp / "rm_linked_root";
    const fs::path repo = cache / "models--acme--rmroot";
    const fs::path snaps = repo / "snapshots";
    const fs::path snap = snaps / commit_a;
    const fs::path blobs = repo / "blobs";
    const std::string payload = "do-not-delete-external";
    const fs::path blob = blobs / sha(payload, true);
    fs::create_directories(snap);
    fs::create_directories(blobs);
    std::ofstream(blob, std::ios::binary) << payload;
    fs::create_hard_link(blob, snap / "victim.gguf");
    for (const auto& [label, target] : std::vector<std::pair<std::string, fs::path>>{
             {"repo", repo}, {"snapshots", snaps}, {"commit", snap}, {"blobs", blobs}}) {
      flyx::hub::CacheFs linked_fs;
      linked_fs.root = from_path(cache);
      const std::string linked_norm = norm(from_path(target));
      linked_fs.is_symlink = [&](const fs::path& p, std::error_code&) { return norm(from_path(p)) == linked_norm; };
      uint64_t freed = 0;
      std::string err;
      check(!flyx::hub::remove_cached("acme/rmroot", commit_a, {"victim.gguf"}, &freed, &err, {}, linked_fs) &&
                fs::exists(snap / "victim.gguf") && fs::exists(blob),
            "remove_cached rejects linked " + label + " root without deleting files: " + err);
    }
  }
  // Item 3 (PR #74 follow-up): remove_cached fails closed (retains blob) on symlink canonicalization or equivalent errors.
  {
    const fs::path cache = tmp / "remove_id_err";
    const std::string payload = "shared-identity-error-bytes";
    // 3a: symlink canonicalization error in another snapshot.
    {
      const auto [blob, snap_a, snap_b] =
          make_shared_blob_repo(cache / "models--acme--iderr-sym", payload, /*sym_b=*/true);
      bool canon_err_hit = false;
      const std::string other_entry = norm(from_path(snap_b / "model.gguf"));
      flyx::hub::CacheFs canon_err_fs;
      canon_err_fs.root = from_path(cache);
      canon_err_fs.is_symlink = [&](const fs::path& p, std::error_code& ec) {
        if (norm(from_path(p)) == other_entry) return true;
        const auto st = fs::symlink_status(p, ec);
        if (st.type() == fs::file_type::not_found) {
          ec.clear();
          return false;
        }
        return !ec && fs::is_symlink(st);
      };
      canon_err_fs.weakly_canonical = [&](const fs::path& p, std::error_code& ec) {
        if (norm(from_path(p)) == other_entry) {
          canon_err_hit = true;
          ec = std::make_error_code(std::errc::permission_denied);
          return fs::path{};
        }
        return fs::weakly_canonical(p, ec);
      };
      uint64_t freed = 0;
      std::string err;
      check(flyx::hub::remove_cached("acme/iderr-sym", commit_a, {"model.gguf"}, &freed, &err, {}, canon_err_fs) &&
                canon_err_hit && !fs::exists(snap_a / "model.gguf") && fs::exists(blob) &&
                read_all(snap_b / "model.gguf") == payload,
            "remove_cached retains blob when canonicalizing another snapshot symlink errors: " + err);
    }
    // 3b: regular-file identity (equivalent) error in another snapshot.
    {
      const auto [blob, snap_a, snap_b] = make_shared_blob_repo(cache / "models--acme--iderr-eq", payload);
      bool eq_err_hit = false;
      const std::string other_entry = norm(from_path(snap_b / "model.gguf"));
      flyx::hub::CacheFs eq_err_fs;
      eq_err_fs.root = from_path(cache);
      eq_err_fs.equivalent = [&](const fs::path& a, const fs::path& b, std::error_code& ec) {
        if (norm(from_path(a)) == other_entry || norm(from_path(b)) == other_entry) {
          eq_err_hit = true;
          ec = std::make_error_code(std::errc::io_error);
          return false;
        }
        return fs::equivalent(a, b, ec);
      };
      uint64_t freed = 0;
      std::string err;
      check(flyx::hub::remove_cached("acme/iderr-eq", commit_a, {"model.gguf"}, &freed, &err, {}, eq_err_fs) &&
                eq_err_hit && !fs::exists(snap_a / "model.gguf") && fs::exists(blob) &&
                read_all(snap_b / "model.gguf") == payload,
            "remove_cached retains blob when fs::equivalent errors on another snapshot entry: " + err);
    }
  }
  // Item 3 (real filesystem, when OS permits directory symlinks): external directory symlinks, ancestor cycles,
  // and linked repo/snapshots/commit roots are rejected in cached/in_cache/remove_cached.
  {
    const fs::path cache = tmp / "real_symlink";
    const fs::path outside = tmp / "outside_dir";
    const fs::path repo = cache / "models--acme--sym-GGUF";
    const fs::path snap = repo / "snapshots" / commit_a;
    fs::create_directories(outside);
    std::ofstream(outside / "secret.gguf", std::ios::binary) << "secret";
    put(repo, commit_a, "real-Q4_K_M.gguf", "ok");
    fs::create_directories(repo / "refs");
    std::ofstream(repo / "refs" / "main", std::ios::binary) << commit_a;
    std::error_code sec1, sec2;
    fs::create_directory_symlink(outside, snap / "ext_link", sec1);
    fs::create_directory_symlink(snap, snap / "cycle_link", sec2);
    if (!sec1 && !sec2) {
      const fs::path ext_repo = tmp / "ext_repo_target";
      put(ext_repo, commit_a, "leaked-repo.gguf", "x");
      fs::create_directories(ext_repo / "refs");
      std::ofstream(ext_repo / "refs" / "main", std::ios::binary) << commit_a;
      std::error_code lsec;
      fs::create_directory_symlink(ext_repo, cache / "models--acme--linked-repo", lsec);
      const fs::path linked_snaps_repo = cache / "models--acme--linked-snaps";
      fs::create_directories(linked_snaps_repo / "refs");
      std::ofstream(linked_snaps_repo / "refs" / "main", std::ios::binary) << commit_a;
      fs::create_directory_symlink(ext_repo / "snapshots", linked_snaps_repo / "snapshots", lsec);
      const fs::path linked_commit_repo = cache / "models--acme--linked-commit";
      fs::create_directories(linked_commit_repo / "snapshots");
      fs::create_directories(linked_commit_repo / "refs");
      std::ofstream(linked_commit_repo / "refs" / "main", std::ios::binary) << commit_a;
      fs::create_directory_symlink(outside, linked_commit_repo / "snapshots" / commit_a, lsec);

      set_env("HF_HUB_CACHE", from_path(cache));
      const auto listed = flyx::hub::cached();
      check(listed.size() == 1 && listed[0].repo == "acme/sym-GGUF" && listed[0].files.size() == 1 &&
                listed[0].files[0].path == "real-Q4_K_M.gguf",
            "hub::cached skips real directory symlinks, ancestor cycles, and linked repo/snapshots/commit roots");
      flyx::hub::Repo r;
      check(flyx::hub::in_cache("acme/sym-GGUF", "main", &r) && r.files.size() == 1 &&
                r.files[0].path == "real-Q4_K_M.gguf",
            "hub::in_cache skips real directory symlinks and ancestor cycles on disk");
      check(!flyx::hub::in_cache("acme/linked-repo", "main", &r) &&
                !flyx::hub::in_cache("acme/linked-snaps", "main", &r) &&
                !flyx::hub::in_cache("acme/linked-commit", "main", &r) &&
                !flyx::hub::in_cache("acme/linked-commit", commit_a, &r),
            "hub::in_cache rejects real linked repo, snapshots, and commit root directories");
      uint64_t freed = 0;
      std::string err;
      check(!flyx::hub::remove_cached("acme/linked-commit", commit_a, {"secret.gguf"}, &freed, &err) &&
                fs::exists(outside / "secret.gguf"),
            "hub::remove_cached refuses to delete external file through a real linked commit root: " + err);
    }
  }
  // Item 4: authoritative offline hub::in_cache and hub::describe return complete inventory > 16 dirs deep.
  {
    const fs::path cache = tmp / "d";
    const fs::path repo = cache / "models--a--b";
    std::string deep_rel;
    for (int i = 0; i < 18; ++i) deep_rel += "a/";
    deep_rel += "n-Q8_0.gguf";
    put(repo, commit_a, "root-Q4_K_M.gguf", "root");
    put(repo, commit_a, deep_rel, "deep");
    fs::create_directories(repo / "refs");
    std::ofstream(repo / "refs" / "main", std::ios::binary) << commit_a;
    set_env("HF_HUB_CACHE", from_path(cache));
    set_env("HF_HUB_OFFLINE", "1");
    flyx::hub::Repo r;
    std::string err;
    check(flyx::hub::describe("a/b", "main", &r, &err) && r.from_cache && r.files.size() == 2 &&
              r.files[0].path == deep_rel && r.files[1].path == "root-Q4_K_M.gguf",
          "offline hub::describe returns complete inventory nested > 16 directories deep: " + err);
    flyx::hub::Repo r2;
    check(flyx::hub::in_cache("a/b", "main", &r2) && r2.files.size() == 2,
          "hub::in_cache returns complete inventory nested > 16 directories deep");
    const auto bounded = flyx::hub::cached();
    check(bounded.size() == 1 && bounded[0].files.size() == 1 && bounded[0].files[0].path == "root-Q4_K_M.gguf",
          "interactive hub::cached keeps depth bound while offline describe/in_cache stays authoritative");
    set_env("HF_HUB_OFFLINE", "");
  }
}

// ---- the Hub's paths that are one name on a case-insensitive file system, kept beside the cache ------------------
void aliased_cache(const fs::path& tmp) {
  const std::string commit = "4444444444444444444444444444444444444444";
  set_env("HF_HUB_CACHE", from_path(tmp));
  set_env("HF_HUB_OFFLINE", "1");
  const fs::path repo = tmp / "models--acme--Cased-flyx", record = repo / "flyx-aliased" / commit;
  put(repo, commit, "TINY-Q8_0.FLYX", "third");
  fs::create_directories(repo / "refs");
  std::ofstream(repo / "refs" / "main", std::ios::binary) << commit;
  fs::create_directories(record.parent_path());
  const auto keep = [&](const std::string& text) { std::ofstream(record, std::ios::binary | std::ios::trunc) << text; };
  flyx::hub::Repo r;
  std::vector<flyx::hub::RepoFile> files;
  std::vector<std::string> paths;
  std::string err;
  // A record that cannot be read: the snapshot is not trusted (any file in it could stand for another), and so said.
  // A path alone, or one spelling twice, is one name with none: such a record is damaged too.
  for (const std::string& bad : {std::string("[\"Tiny-Q8_0.flyx\""), std::string("{}"), std::string("[\"../x\"]"),
                                 std::string(), std::string(R"(["Tiny-Q8_0.flyx"])"),
                                 std::string(R"(["Tiny-Q8_0.flyx","Tiny-Q8_0.flyx"])"),
                                 std::string(R"(["Tiny-Q8_0.flyx","tiny-q8_0.flyx","Q4_K_M.flyx"])")}) {
    keep(bad);
    check(!flyx::hub::describe("acme/Cased-flyx", "main", &r, &err) &&
              err.find("flyx-aliased") != std::string::npos && err.find("cannot be read") != std::string::npos &&
              flyx::hub::cached().empty(),
          "offline, a record of the names one that cannot be read (\"" + bad + "\"): the snapshot not trusted, not "
          "listed (" + err + ")");
  }
  // The Hub lists Tiny-Q8_0.flyx and tiny-q8_0.flyx; the cache holds a third spelling of that name.
  keep(R"(["Tiny-Q8_0.flyx","tiny-q8_0.flyx"])");
  check(flyx::hub::describe("acme/Cased-flyx", "main", &r, &err) && r.from_cache && r.files.size() == 1 &&
            r.files[0].path == "TINY-Q8_0.FLYX" && flyx::hub::is_aliased(r, "TINY-Q8_0.FLYX") &&
            !flyx::hub::select(r, {r.id}, &files, &err) &&
            err.find("holds several .flyx files, and no name loads one:\n  TINY-Q8_0.FLYX  (") != std::string::npos,
        "offline, a third spelling of two the Hub lists as one name: a bare name does not serve it (" + err + ")");
  check(!flyx::hub::fetch(r, r.files, &paths, {}, nullptr, &err) &&
            err.find("TINY-Q8_0.FLYX is the same name as another of its files") != std::string::npos,
        "  nor does fetching it by that spelling (" + err + ")");
  const auto listed = flyx::hub::cached();
  check(listed.size() == 1 && listed[0].aliased == std::vector<std::string>{"Tiny-Q8_0.flyx", "tiny-q8_0.flyx"},
        "the cache's listing (/v1/hub/cached) carries the names one, as the Hub's (/v1/hub/files) does");
  // Kept whole: written beside the snapshots, nothing else left there; nothing through a link.
  r.aliased = {"Q8_0.flyx", "Q8_0.flyx."};
  check(flyx::hub::detail::write_aliased(r, {}) &&
            read_all(record) == R"(["Q8_0.flyx","Q8_0.flyx."])" &&
            std::distance(fs::directory_iterator(record.parent_path()), fs::directory_iterator()) == 1,
        "the names one kept beside the snapshots, whole, nothing else left there");
  fs::remove_all(record.parent_path());
  std::error_code ec;
  fs::create_directories(tmp / "elsewhere");
  fs::create_directory_symlink(tmp / "elsewhere", record.parent_path(), ec);
  if (!ec)
    check(!flyx::hub::detail::write_aliased(r, {}) && fs::is_empty(tmp / "elsewhere") &&
              !flyx::hub::describe("acme/Cased-flyx", "main", &r, &err),
          "nothing kept through a link, and a snapshot whose record is one not trusted (" + err + ")");
  fs::remove(record.parent_path(), ec);
  // The repository itself a link: nothing kept through it either.
  flyx::hub::Repo linked;
  linked.id = "acme/Linked-flyx", linked.commit = commit, linked.aliased = {"Q8_0.flyx", "Q8_0.flyx."};
  fs::create_directories(tmp / "linked-elsewhere");
  fs::create_directory_symlink(tmp / "linked-elsewhere", tmp / "models--acme--Linked-flyx", ec);
  if (!ec)
    check(!flyx::hub::detail::write_aliased(linked, {}) && fs::is_empty(tmp / "linked-elsewhere"),
          "nothing kept where the repository is a link");
  // A listing with no such names: a record left there (damaged) is removed, and the snapshot trusted offline.
  r.id = "acme/Cased-flyx", r.commit = commit, r.aliased.clear();
  fs::create_directories(record.parent_path());
  keep("{}");
  check(!flyx::hub::describe("acme/Cased-flyx", "main", &r, &err), "a damaged record: the snapshot not trusted");
  r.id = "acme/Cased-flyx", r.commit = commit, r.aliased.clear();
  check(flyx::hub::detail::write_aliased(r, {}) && !fs::exists(record) &&
            flyx::hub::describe("acme/Cased-flyx", "main", &r, &err) && r.from_cache && r.aliased.empty(),
        "a listing with none of these names removes a damaged record; the snapshot then trusted (" + err + ")");
  check(flyx::hub::detail::write_aliased(r, {}) && !fs::exists(record),
        "  and with none there, nothing written");
  fs::create_directories(record.parent_path());
  std::ofstream(tmp / "kept-elsewhere", std::ios::binary) << "keep";
  fs::create_symlink(tmp / "kept-elsewhere", record, ec);
  if (!ec)
    check(flyx::hub::detail::write_aliased(r, {}) && !fs::exists(fs::symlink_status(record)) &&
              read_all(tmp / "kept-elsewhere") == "keep",
          "  a link there removed, what it names left");
  set_env("HF_HUB_OFFLINE", "");
}

// ---- Issue #170: Unicode case folding, canonical normalization, and default-ignorable aliasing -----------------
void unicode_aliased_cache(const fs::path& tmp) {
  using flyx::hub::detail::aliased_paths;
  using flyx::hub::detail::fs_key;

  // Non-ASCII case folding (NTFS/APFS), NFC vs NFD canonical equivalence (APFS/HFS+), and default-ignorable code
  // points (APFS/HFS+) all collapse to the same fs_key; distinct non-ASCII names stay distinct.
  const std::string cafe_nfc = "Caf\xC3\xA9-Q4_K_M.gguf";          // Café (U+00E9)
  const std::string cafe_upper = "CAF\xC3\x89-Q4_K_M.gguf";        // CAFÉ (U+00C9)
  const std::string cafe_nfd = "Cafe\xCC\x81-Q4_K_M.gguf";         // Cafe + U+0301
  const std::string cafe_upper_nfd = "CAFE\xCC\x81-Q4_K_M.gguf.";  // CAFE + U+0301 + Win32 trailing dot
  check(fs_key(cafe_nfc) == fs_key(cafe_upper) && fs_key(cafe_nfc) == fs_key(cafe_nfd) &&
            fs_key(cafe_nfc) == fs_key(cafe_upper_nfd),
        "fs_key folds non-ASCII case, NFC/NFD normalization, and trailing dots together");
  check(fs_key("\xCE\xA9-Q8_0.flyx") == fs_key("\xCF\x89-Q8_0.flyx"), "fs_key folds Greek case (Omega)");
  check(fs_key("\xCE\xA3.gguf") == fs_key("\xCF\x83.gguf") && fs_key("\xCE\xA3.gguf") == fs_key("\xCF\x82.gguf"),
        "fs_key folds Greek Sigma / sigma / final sigma");
  check(fs_key("\xD0\x9C\xD0\xB4.gguf") == fs_key("\xD0\xBC\xD0\x94.gguf"), "fs_key folds Cyrillic case");
  check(fs_key("stra\xC3\x9F" "e.safetensors") == fs_key("STRASSE.safetensors"), "fs_key folds sharp s to ss");
  check(fs_key("model.gguf") == fs_key("model.gguf.\xE2\x80\x8B") &&
            fs_key("model.gguf") == fs_key("mo\xE2\x80\x8B" "del.gguf"),
        "fs_key strips default-ignorable code points and newly exposed trailing dots");
  check(fs_key("Caf\xC3\xA9/model.safetensors") == fs_key("CAFE\xCC\x81/MODEL.safetensors"),
        "fs_key folds directory segments independently");
  check(fs_key(cafe_nfc) != fs_key("Cafe-Q4_K_M.gguf") && fs_key("\xCE\xB1.gguf") != fs_key("\xCE\xB2.gguf"),
        "distinct non-ASCII names keep distinct fs_keys");
  check(fs_key("\xFF/Foo.GGUF") == fs_key("\xFF/foo.gguf"),
        "invalid UTF-8 bytes fall back to ASCII folding without crashing");

  // Online-style aliased_paths + flyx-aliased/<commit> persistence + offline refusal for Unicode-colliding GGUFs,
  // .flyx files, and multi-file drafter safetensors.
  const std::string commit = "5555555555555555555555555555555555555555";
  set_env("HF_HUB_CACHE", from_path(tmp));
  set_env("HF_HUB_OFFLINE", "1");

  // 1) GGUF repo with Unicode case-colliding Q4_K_M files plus a clean Q8_0 file.
  {
    const fs::path repo = tmp / "models--acme--Unicode-GGUF";
    put(repo, commit, cafe_upper, "overwritten-bytes");
    put(repo, commit, "Other-Q8_0.gguf", "clean-q8-bytes");
    fs::create_directories(repo / "refs");
    std::ofstream(repo / "refs" / "main", std::ios::binary) << commit;
    flyx::hub::Repo listed;
    listed.id = "acme/Unicode-GGUF";
    listed.commit = commit;
    listed.files = {file(cafe_nfc, 17), file(cafe_upper, 17), file("Other-Q8_0.gguf", 14)};
    listed.aliased = aliased_paths(listed.files);
    check(listed.aliased == std::vector<std::string>{cafe_nfc, cafe_upper},
          "aliased_paths detects Unicode case-folded GGUF pair while leaving clean file unaliased");
    check(flyx::hub::detail::write_aliased(listed, {}), "write_aliased persists Unicode aliased pair");

    flyx::hub::Repo offline;
    std::string err;
    std::vector<flyx::hub::RepoFile> picked;
    std::vector<std::string> placed;
    check(flyx::hub::describe("acme/Unicode-GGUF", "main", &offline, &err) && offline.from_cache &&
              offline.aliased == std::vector<std::string>{cafe_nfc, cafe_upper},
          "offline describe trusts and restores Unicode flyx-aliased record (" + err + ")");
    check(flyx::hub::is_aliased(offline, cafe_nfc) && flyx::hub::is_aliased(offline, cafe_upper) &&
              flyx::hub::is_aliased(offline, cafe_nfd) && !flyx::hub::is_aliased(offline, "Other-Q8_0.gguf"),
          "is_aliased flags NFC, uppercase, and NFD spellings of the aliased GGUF");
    check(flyx::hub::select(offline, {offline.id, "Q4_K_M"}, &picked, &err) &&
              !flyx::hub::fetch(offline, picked, &placed, {}, nullptr, &err) &&
              err.find("is the same name as another of its files") != std::string::npos,
          "offline :Q4_K_M refuses the overwritten Unicode-aliased GGUF (" + err + ")");
    check(flyx::hub::select(offline, {offline.id, "Q8_0"}, &picked, &err) &&
              flyx::hub::fetch(offline, picked, &placed, {}, nullptr, &err) && placed.size() == 1 &&
              read_all(to_path(placed[0])) == "clean-q8-bytes",
          "offline :Q8_0 still serves the unaliased GGUF (" + err + ")");
  }

  // 2) Lone cached .flyx file whose other spelling differs only by Unicode case: refused by select() and fetch().
  {
    const fs::path repo = tmp / "models--acme--Unicode-flyx";
    const std::string upper_flyx = "\xCE\xA9-Q8_0.flyx", lower_flyx = "\xCF\x89-Q8_0.flyx";
    put(repo, commit, upper_flyx, "omega-bytes");
    fs::create_directories(repo / "refs");
    std::ofstream(repo / "refs" / "main", std::ios::binary) << commit;
    flyx::hub::Repo listed;
    listed.id = "acme/Unicode-flyx";
    listed.commit = commit;
    listed.files = {file(upper_flyx, 11), file(lower_flyx, 11)};
    listed.aliased = aliased_paths(listed.files);
    check(listed.aliased.size() == 2 && flyx::hub::detail::write_aliased(listed, {}),
          "write_aliased persists Greek-aliased .flyx pair");
    flyx::hub::Repo offline;
    std::vector<flyx::hub::RepoFile> picked;
    std::vector<std::string> placed;
    std::string err;
    check(flyx::hub::describe("acme/Unicode-flyx", "main", &offline, &err) && offline.from_cache &&
              !flyx::hub::select(offline, {offline.id}, &picked, &err) &&
              !flyx::hub::fetch(offline, offline.files, &placed, {}, nullptr, &err),
          "offline lone Unicode-aliased .flyx is refused by both select and fetch (" + err + ")");
  }

  // 3) Multi-file fetch (e.g. drafter config + two safetensors equal under NFC/NFD): refused before placing.
  {
    const std::string st_nfc = "model-\xC3\xA9.safetensors";
    const std::string st_nfd = "model-e\xCC\x81.safetensors";
    flyx::hub::Repo drafter;
    drafter.id = "acme/Unicode-Drafter";
    drafter.commit = commit;
    drafter.architectures = {"DFlashDraftModel"};
    drafter.files = {file("config.json", 32, sha("cfg", true)), file(st_nfc, 64, sha("a", true)),
                     file(st_nfd, 64, sha("b", true))};
    drafter.aliased = aliased_paths(drafter.files);
    check(drafter.aliased == std::vector<std::string>{st_nfc, st_nfd},
          "aliased_paths detects NFC vs NFD drafter safetensors collision");
    std::vector<flyx::hub::RepoFile> picked;
    std::vector<std::string> placed;
    std::string err;
    check(flyx::hub::select(drafter, {drafter.id}, &picked, &err) && picked.size() == 3,
          "select collects drafter config and both safetensors");
    // Even if r.aliased were empty on an in-memory Repo, fetch() must refuse colliding files in the batch.
    drafter.aliased.clear();
    check(!flyx::hub::fetch(drafter, picked, &placed, {}, nullptr, &err) &&
              err.find("is the same name as another of its files") != std::string::npos &&
              !fs::exists(tmp / "models--acme--Unicode-Drafter"),
          "multi-file fetch refuses NFC/NFD colliding safetensors before placing anything (" + err + ")");
  }

  set_env("HF_HUB_OFFLINE", "");
}

// ---- the room a fetch asks of the disk -------------------------------------------------------------------------
// detail::has_room with the free space given: a partial file a fetch resumes counts what it holds on disk.  A fetch
// cut short on a nearly full NTFS disk, whose partial file fetch_blob made its whole length (NTFS allocates all of
// it), goes on: it was refused for want of the room its partial file had reserved.
void fetch_room(const fs::path& tmp) {
  using flyx::hub::detail::has_room;
  set_env("HF_HUB_CACHE", from_path(tmp));  // the message names the cache
  fs::create_directories(tmp / "blobs");
  constexpr uint64_t kSize = 4u << 20;     // one piece
  constexpr uint64_t kFree = 1u << 20;     // less than the file
  const fs::path blob = tmp / "blobs" / std::string(64, 'a'), other = tmp / "blobs" / std::string(64, 'b');
  const fs::path data = fs::path(blob).concat(".flyx-part"), map = fs::path(blob).concat(".flyx-part.map");
  std::string err;
  check(!has_room("acme/room", {{blob, kSize}}, kFree, &err) && err.find("needs 0.0") != std::string::npos,
        "nothing of a file there: its length is needed (" + err + ")");
  // Its bytes written (random: no file system compresses them away), its one piece not marked in yet.
  std::mt19937 rng(5);
  std::string bytes(kSize, '\0');
  for (char& c : bytes) c = char(rng());
  std::ofstream(data, std::ios::binary) << bytes;
  std::ofstream(map, std::ios::binary).put(0);
  err.clear();
  check(has_room("acme/room", {{blob, kSize}}, kFree, &err),
        "a partial file that holds its length on disk, no piece in: nothing more is needed (" + err + ")");
  check(!has_room("acme/room", {{blob, kSize}, {other, kSize}}, kSize - 1, &err) &&
            has_room("acme/room", {{blob, kSize}, {other, kSize}}, kSize, &err),
        "  with another file to fetch: that one's length");
  std::ofstream(map, std::ios::binary).put(0).put(0);  // a map of another length: started over, so nothing held
  check(!has_room("acme/room", {{blob, kSize}}, kFree, &err),
        "a partial file a fetch does not resume (its map of another length) counts for nothing");
  // As fetch_blob makes it: its length set, nothing written.  On an ordinary NTFS file every cluster is allocated;
  // a sparse file (POSIX's ftruncate) holds none yet, so its length is still needed.
  fs::remove(data);
  std::ofstream(map, std::ios::binary).put(0);
  err.clear();
  {
    flyx::os::RandomAccessFile f;
    check(f.open(from_path(data), kSize, &err), "a partial file made its length: " + err);
  }
  const uint64_t held = flyx::os::disk_bytes(from_path(data));
#if defined(_WIN32)
  if (held >= kSize)
    check(has_room("acme/room", {{blob, kSize}}, kFree, &err),
          "Windows: a partial file made its length holds it on disk: its fetch needs nothing more (" + err + ")");
  else
    std::printf("note: %s holds %llu of %llu bytes (a compressed or sparse folder): not the NTFS case\n",
                from_path(data).c_str(), (unsigned long long)held, (unsigned long long)kSize);
#else
  if (held == 0)
    check(!has_room("acme/room", {{blob, kSize}}, kFree, &err),
          "a sparse partial file holding nothing yet: its length is still needed");
#endif
  set_env("HF_HUB_CACHE", "");
}

// ---- a fake Hub ------------------------------------------------------------------------------------------------
// A LoRA adapter's files as PEFT saves them (its config; its weights, a safetensors file of one tensor), and two
// folders' configs and weights that are one name on a case-insensitive file system.
std::map<std::string, std::string> adapter_files() {
  const std::string header = R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})";
  const uint64_t n = header.size();
  std::string weights(8, '\0');
  std::memcpy(weights.data(), &n, 8);
  weights += header + std::string(4, '\0');
  return {{"adapter_config.json", R"({"r": 8})"},
          {"adapter_model.safetensors", weights},
          {"Cased/adapter_config.json", "upper"},
          {"cased/adapter_config.json", "lower"},
          {"Cased/adapter_model.safetensors", weights},
          {"cased/adapter_model.safetensors", weights}};
}

struct FakeHub {
  const std::string commit = "0123456789abcdef0123456789abcdef01234567";
  std::map<std::string, std::string> files;  // path -> content
  const std::map<std::string, std::string> aliased = {
      {"Tiny-Q8_0.flyx", "upper Q8"}, {"tiny-q8_0.flyx", "lower q8"}, {"Tiny-Q4_K_M.flyx", "the Q4_K_M"}};
  // two files one name on a case-insensitive file system, and a third whose quantization is that name
  const std::map<std::string, std::string> cold = {
      {"Q8_0.flyx", "cold Q8"}, {"q8_0.flyx", "cold q8"}, {"Tiny-Q8_0.flyx.flyx", "cold tiny"}};
  const std::map<std::string, std::string>& flyx_repo(const std::string& name) const {
    return name == "Cold-flyx" ? cold : aliased;
  }
  const std::map<std::string, std::string> adapter = adapter_files();
  httplib::Server http;
  int port = 0;
  std::thread serving;
  std::atomic<int> storage{0};        // requests for file bytes
  std::atomic<bool> fail_late{false};  // pieces past the first: 404
  std::atomic<bool> corrupt{false};    // one byte of the second piece flipped
  std::atomic<int> sig{0};             // the signature the last redirect carried
  std::atomic<bool> expire_first{false};  // signature 1 stops working after the first request
  std::atomic<bool> saw_auth{false};      // whether any request carried an Authorization header
  std::atomic<bool> no_ranges{false};     // the storage answers every request with the whole file (200)
  std::atomic<uint64_t> most_sent{0};     // ... and the most bytes of one such answer that went out

  FakeHub() {
    std::mt19937 rng(11);
    std::string big(70u << 20, '\0');  // three pieces of 32 MB: 32, 32, 6
    for (char& c : big) c = char(rng());
    files["tiny-Q4_K_M.gguf"] = big;
    files["MTP/mtp-tiny-Q4_0.gguf"] = std::string(1000, 'm');
    files["config.json"] = "{}";
    http.Get("/api/models/acme/tiny-GGUF/revision/main", [this](const httplib::Request& q, httplib::Response& res) {
      if (q.has_header("Authorization")) saw_auth = true;
      nlohmann::json sib = nlohmann::json::array();
      for (const auto& [path, content] : files) {
        nlohmann::json f = {{"rfilename", path}, {"size", content.size()}, {"blobId", "00112233445566778899aabbccddeeff00112233"}};
        if (path != "config.json") f["lfs"] = {{"sha256", sha(content, true)}, {"size", content.size()}};
        sib.push_back(f);
      }
      res.set_content(nlohmann::json({{"sha", commit}, {"siblings", sib}, {"cardData", {{"base_model", "Qwen/Qwen3.8-27B"}}}}).dump(),
                      "application/json");
    });
    // .flyx files of which two are one on a case-insensitive file system (case), as Windows' and macOS's caches hold
    // one entry for both
    http.Get(R"(/api/models/acme/(Aliased-flyx|Cold-flyx)/revision/main)",
             [this](const httplib::Request& q, httplib::Response& res) {
      nlohmann::json sib = nlohmann::json::array();
      for (const auto& [path, content] : flyx_repo(q.matches[1].str())) {
        const std::string id = sha(content, true);
        sib.push_back({{"rfilename", path}, {"size", content.size()}, {"blobId", id.substr(0, 40)},
                       {"lfs", {{"sha256", id}, {"size", content.size()}}}});
      }
      res.set_content(nlohmann::json({{"sha", commit}, {"siblings", sib}}).dump(), "application/json");
    });
    http.Get("/api/models/acme/nullable-GGUF/revision/main", [this](const httplib::Request&, httplib::Response& res) {
      res.set_content(nlohmann::json({{"sha", commit},
                                      {"config", nullptr},
                                      {"cardData", nullptr},
                                      {"siblings", nlohmann::json::array({
                                                       {{"rfilename", "m-Q4_0.gguf"},
                                                        {"size", nullptr},
                                                        {"blobId", nullptr},
                                                        {"lfs", {{"sha256", nullptr}, {"size", 1234}}}},
                                                       "non-object",
                                                   })}})
                          .dump(),
                      "application/json");
    });
    http.Get(R"(/api/models/acme/none/revision/main)", [](const httplib::Request&, httplib::Response& res) { res.status = 404; });
    http.Get(R"(/api/models/acme/gated/revision/main)", [](const httplib::Request&, httplib::Response& res) { res.status = 403; });
    http.Get(R"(/api/models/acme/throttled/revision/main)", [](const httplib::Request&, httplib::Response& res) {
      res.status = 429;
      res.set_header("Retry-After", "42");
    });
    http.Get("/api/models", [this](const httplib::Request& q, httplib::Response& res) {
      if (q.has_header("Authorization")) saw_auth = true;
      const std::string cursor = q.get_param_value("cursor");
      if (cursor.empty()) {
        res.set_header("Link", "<http://127.0.0.1:" + std::to_string(port) +
                                   "/api/models?filter=gguf&cursor=page%2F2%2Btok%3D%3D>; rel=\"next\"");
        res.set_content(nlohmann::json::array({
                            {{"id", "acme/Inkling-2-Mini-GGUF"},
                             {"downloads", 9000},
                             {"likes", 120},
                             {"lastModified", "2026-11-20T00:00:00.000Z"},
                             {"gguf", {{"architecture", "inkling2_loop"}}}},
                            {{"id", "acme/Qwen3-27B-GGUF"},
                             {"downloads", 8000},
                             {"likes", 90},
                             {"gguf", {{"architecture", "qwen35"}}}},
                        })
                            .dump(),
                        "application/json");
      } else if (cursor == "page/2+tok==") {
        res.set_content(nlohmann::json::array({
                            {{"id", "acme/Third-Model-GGUF"},
                             {"downloads", 500},
                             {"likes", 10},
                             {"gguf", {{"architecture", "qwen3"}}}},
                        })
                            .dump(),
                        "application/json");
      } else {
        res.status = 400;
      }
    });
    http.Get(R"(/acme/tiny-GGUF/resolve/([0-9a-f]+)/(.*))", [this](const httplib::Request& q, httplib::Response& res) {
      res.status = 302;  // to the storage, an address relative to this host as the Hub gives
      res.set_header("Location", "/storage/" + q.matches[2].str() + "?sig=" + std::to_string(++sig));
    });
    http.Get(R"(/acme/(Aliased-flyx|Cold-flyx)/resolve/([0-9a-f]+)/(.*))",
             [this](const httplib::Request& q, httplib::Response& res) {
      ++storage;
      const auto& in = flyx_repo(q.matches[1].str());
      const auto it = in.find(q.matches[3].str());
      if (it == in.end()) return void(res.status = 404);
      res.set_content(it->second, "application/octet-stream");  // httplib answers the request's range of it
    });
    http.Get(R"(/storage/(.*))", [this](const httplib::Request& q, httplib::Response& res) {
      ++storage;
      const auto it = files.find(q.matches[1].str());
      if (it == files.end()) return void(res.status = 404);
      unsigned long long a = 0, b = it->second.size() - 1;
      if (std::sscanf(q.get_header_value("Range").c_str(), "bytes=%llu-%llu", &a, &b) != 2) a = 0, b = it->second.size() - 1;
      if (expire_first && q.get_param_value("sig") == "1" && !(a == 0 && b == 0)) return void(res.status = 403);
      if (no_ranges) {  // a mirror that does not serve ranges: the whole file (200), a MB at a time while it is read
        const_cast<httplib::Request&>(q).ranges.clear();  // else httplib answers with the range (206)
        const std::string& body = it->second;
        return res.set_content_provider(body.size(), "application/octet-stream",
                                        [this, &body](size_t offset, size_t length, httplib::DataSink& sink) {
          const size_t n = std::min<size_t>(length, 1u << 20);
          if (!sink.write(body.data() + offset, n)) return false;
          for (uint64_t most = most_sent; most < offset + n && !most_sent.compare_exchange_weak(most, offset + n);) {}
          return true;
        });
      }
      if (fail_late && a >= (32u << 20)) {  // after the first piece is under way
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        return void(res.status = 404);
      }
      // The whole file: httplib answers the request's range of it (206).
      if (!corrupt) return res.set_content(it->second, "application/octet-stream");
      std::string body = it->second;
      body[(32u << 20) + 100] ^= 1;  // in the second piece
      res.set_content(body, "application/octet-stream");
    });
    // A LoRA adapter's repository, its weights in LFS
    http.Get("/api/models/acme/Adapter-LoRA/revision/main", [this](const httplib::Request&, httplib::Response& res) {
      nlohmann::json sib = nlohmann::json::array();
      for (const auto& [path, content] : adapter) {
        const std::string id = sha(content, true);
        nlohmann::json f = {{"rfilename", path}, {"size", content.size()}, {"blobId", id.substr(0, 40)}};
        if (path.ends_with(".safetensors")) f["lfs"] = {{"sha256", id}, {"size", content.size()}};
        sib.push_back(f);
      }
      res.set_content(nlohmann::json({{"sha", commit}, {"siblings", sib}}).dump(), "application/json");
    });
    http.Get(R"(/acme/Adapter-LoRA/resolve/([0-9a-f]+)/(.*))",
             [this](const httplib::Request& q, httplib::Response& res) {
      ++storage;
      const auto it = adapter.find(q.matches[2].str());
      if (it == adapter.end()) return void(res.status = 404);
      res.set_content(it->second, "application/octet-stream");  // httplib answers the request's range of it
    });
    port = http.bind_to_any_port("127.0.0.1");
    serving = std::thread([this] { http.listen_after_bind(); });
    http.wait_until_ready();
  }
  ~FakeHub() {
    http.stop();
    serving.join();
  }
};

bool fetch_q4(const std::string& cache, std::string* path, std::string* err) {
  set_env("HF_HUB_CACHE", cache);
  flyx::hub::Repo r;
  std::vector<flyx::hub::RepoFile> files;
  std::vector<std::string> paths;
  if (!flyx::hub::describe("acme/tiny-GGUF", "main", &r, err) || !flyx::hub::select(r, {r.id, "Q4_K_M"}, &files, err) ||
      !flyx::hub::fetch(r, files, &paths, nullptr, nullptr, err))
    return false;
  *path = paths[0];
  return true;
}

#if defined(_WIN32)
// place() gives an entry its name once: a name made and deleted on the way (a link this user may not make) is one a
// scanner can keep from every step after it, and the fetch fails with "Access is denied".
void placed_once(const fs::path& tmp) {
  const fs::path blob = tmp / "blobs" / "id", snap = tmp / "snapshots";
  fs::create_directories(blob.parent_path());
  fs::create_directories(snap);
  std::ofstream(blob, std::ios::binary) << "weights";
  const HANDLE dir =
      CreateFileW(snap.c_str(), FILE_LIST_DIRECTORY, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                  OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED, nullptr);
  OVERLAPPED io{};
  io.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  alignas(DWORD) char events[4096];
  // Asked before place(): Windows keeps what happens from here on.
  const auto ask = [&] {
    return ReadDirectoryChangesW(dir, events, sizeof events, FALSE, FILE_NOTIFY_CHANGE_FILE_NAME, nullptr, &io, nullptr);
  };
  bool watched = dir != INVALID_HANDLE_VALUE && io.hEvent && ask();
  std::string err;
  const bool made = flyx::hub::detail::place(blob, snap / "entry", &err);
  std::ofstream(snap / "end") << "";
  int named = 0, deleted = 0;
  for (bool end = false; watched && !end;) {
    DWORD size = 0;
    watched = WaitForSingleObject(io.hEvent, 10000) == WAIT_OBJECT_0 && GetOverlappedResult(dir, &io, &size, FALSE) && size;
    for (DWORD at = 0; watched;) {
      const auto& e = *reinterpret_cast<const FILE_NOTIFY_INFORMATION*>(events + at);
      const std::wstring name(e.FileName, e.FileNameLength / sizeof(wchar_t));
      if (name == L"end") end = true;
      if (name == L"entry") ++(e.Action == FILE_ACTION_REMOVED ? deleted : named);
      if (!e.NextEntryOffset) break;
      at += e.NextEntryOffset;
    }
    if (watched && !end) watched = ask();
  }
  if (dir != INVALID_HANDLE_VALUE) {
    CancelIo(dir);
    CloseHandle(dir);
  }
  if (io.hEvent) CloseHandle(io.hEvent);
  check(made && flyx::hub::detail::has_size(snap / "entry", 7), "an entry placed (" + err + ")");
  check(watched && named == 1 && deleted == 0,
        "an entry's name made once, never deleted on the way (made " + std::to_string(named) + ", deleted " +
            std::to_string(deleted) + ")");
  std::error_code ec;  // (a scanner may still hold the name)
  check(!fs::exists(fs::path(blob).concat(".flyx-link"), ec), "nothing left of the link asked for beside the blob");
  if (fs::is_symlink(snap / "entry", ec))
    std::printf("note: links can be made here: not the case of a user without the right\n");
}
#endif

void fetching(const fs::path& tmp) {
  FakeHub hub;
  set_env("HF_ENDPOINT", "http://127.0.0.1:" + std::to_string(hub.port));
  set_env("HF_TOKEN", "");
  set_env("HF_HUB_OFFLINE", "");
  set_env("HF_HOME", from_path(tmp / "home"));
  std::string path, err;
  const std::string cache = from_path(tmp / "a");
  bool ok = fetch_q4(cache, &path, &err);
  check(ok && read_all(to_path(path)) == hub.files["tiny-Q4_K_M.gguf"],
        "a 70 MB file in three pieces, as the Hub holds it" + (ok ? "" : ": " + err));
  const fs::path repo = tmp / "a" / "models--acme--tiny-GGUF";
  const fs::path blob = repo / "blobs" / sha(hub.files["tiny-Q4_K_M.gguf"], true);
  std::error_code ec;
  const auto snapshot = to_path(path);
  const bool linked = fs::equivalent(snapshot, blob, ec);
  const bool copied = !linked && !ec && !fs::is_symlink(snapshot) && read_all(blob) == hub.files["tiny-Q4_K_M.gguf"];
  check(read_all(repo / "refs" / "main") == hub.commit &&
            snapshot == repo / "snapshots" / hub.commit / "tiny-Q4_K_M.gguf" && (linked || copied),
        "huggingface_hub's layout: refs/main, the blob by its sha256, the same file or a copy in the snapshot");
  check(hub.storage == 4, "one request for where it is, then three for the pieces: " + std::to_string(hub.storage.load()));
  int before = hub.storage;
  check(fetch_q4(cache, &path, &err) && hub.storage == before, "again: from the cache, no file requested");
  {
    flyx::hub::Repo next;
    next.id = "acme/tiny-GGUF";
    next.commit = std::string(40, 'a');
    const auto shared = file("tiny-Q4_K_M.gguf", hub.files["tiny-Q4_K_M.gguf"].size(), from_path(blob.filename()));
    std::vector<std::string> linked_paths;
    flyx::hub::Progress last;
    check(flyx::hub::fetch(next, {shared}, &linked_paths, [&](const auto& p) { last = p; }, nullptr, &err) &&
              last.total == shared.size && last.done == last.total && last.file == shared.path && hub.storage == before,
          "another revision reuses a cached blob and reports all of its bytes");
    int reports = 0;
    auto hit = [&](const flyx::hub::Progress& p) { ++reports; last = p; };
    check(flyx::hub::fetch(next, {shared}, &linked_paths, hit, nullptr, &err) && reports == 1 &&
              last.file == shared.path && last.total == shared.size && last.done == last.total &&
              !last.checking && !last.fetched && last.bytes_per_s == 0 && hub.storage == before,
          "an existing snapshot reports completion once without a transfer, nothing fetched");
    fs::remove(to_path(flyx::hub::snapshot_dir(next)) / shared.path);
    fs::remove(to_path(flyx::hub::snapshot_dir(next)));
  }
  {
    // A file the Hub keeps no SHA-256 of (no LFS: config.json): an entry that is no link is served where its bytes are
    // its blob's, else fetched again, never placed from a blob whose bytes differ from it.
    set_env("HF_HUB_CACHE", from_path(tmp / "config"));
    flyx::hub::Repo r;
    std::vector<std::string> placed;
    check(flyx::hub::describe("acme/tiny-GGUF", "main", &r, &err), "listed: " + err);
    const auto cfg =
        std::find_if(r.files.begin(), r.files.end(), [](const auto& f) { return f.path == "config.json"; });
    check(cfg != r.files.end() && cfg->sha256.empty() && flyx::hub::fetch(r, {*cfg}, &placed, {}, nullptr, &err) &&
              placed.size() == 1 && read_all(to_path(placed[0])) == "{}",
          "config.json, no SHA-256: fetched (" + err + ")");
    if (cfg != r.files.end() && placed.size() == 1) {
      const fs::path entry = to_path(placed[0]);
      const fs::path cfg_blob = tmp / "config" / "models--acme--tiny-GGUF" / "blobs" / cfg->blob_id;
      const auto copy_in = [&](const fs::path& at, const std::string& bytes) {
        fs::remove(at, ec);
        std::ofstream(at, std::ios::binary) << bytes;
      };
      const int at_first = hub.storage;
      copy_in(entry, "{}");
      check(flyx::hub::fetch(r, {*cfg}, &placed, {}, nullptr, &err) && read_all(entry) == "{}" &&
                !fs::is_symlink(entry) && hub.storage == at_first,
            "  a copy of its blob's bytes: served, not placed again, nothing requested (" + err + ")");
      copy_in(entry, "{]");
      check(flyx::hub::fetch(r, {*cfg}, &placed, {}, nullptr, &err) && read_all(entry) == "{}" &&
                hub.storage > at_first,
            "  bytes other than its blob's: fetched again, not placed from either (" + err + ")");
      const int at_second = hub.storage;
      copy_in(entry, "{}");
      copy_in(cfg_blob, "[]");
      check(flyx::hub::fetch(r, {*cfg}, &placed, {}, nullptr, &err) && read_all(entry) == "{}" &&
                read_all(cfg_blob) == "{}" && hub.storage > at_second,
            "  its blob damaged: fetched again, the entry not replaced by the blob's bytes (" + err + ")");
    }
    set_env("HF_HUB_CACHE", cache);
  }
  {
    // A snapshot an older flyx wrote holds Tiny-Q8_0.flyx with the other file's bytes (one entry for both where case
    // is not told apart). Listed online, both names are refused, and kept so: offline, the cache, which shows one of
    // them, refuses both too; the other tier loads.
    set_env("HF_HUB_CACHE", from_path(tmp / "aliased"));
    const fs::path aliased_repo = tmp / "aliased" / "models--acme--Aliased-flyx";
    put(aliased_repo, hub.commit, "Tiny-Q8_0.flyx", hub.aliased.at("tiny-q8_0.flyx"));
    put(aliased_repo, hub.commit, "Tiny-Q4_K_M.flyx", hub.aliased.at("Tiny-Q4_K_M.flyx"));
    std::vector<flyx::hub::RepoFile> picked;
    std::vector<std::string> placed;
    auto refused = [&](const flyx::hub::Repo& repo, const std::string& want) {
      return !flyx::hub::select(repo, {repo.id, want}, &picked, &err) &&
             err.find("which no name loads: beside ") != std::string::npos;
    };
    for (const bool offline : {false, true}) {
      set_env("HF_HUB_OFFLINE", offline ? "1" : "");
      flyx::hub::Repo listed;
      const int before_storage = hub.storage;
      const bool described = flyx::hub::describe("acme/Aliased-flyx", "main", &listed, &err);
      std::sort(listed.aliased.begin(), listed.aliased.end());
      const std::string where = offline ? "offline" : "online";
      check(described && listed.from_cache == offline &&
                listed.aliased == std::vector<std::string>{"Tiny-Q8_0.flyx", "tiny-q8_0.flyx"},
            where + ": the Hub's names one on a case-insensitive file system known (" + err + ")");
      check(described && refused(listed, "Tiny-Q8_0.flyx") && refused(listed, "tiny-q8_0.flyx") &&
                !flyx::hub::select(listed, {listed.id, "Q8_0"}, &picked, &err),
            where + ": neither of them loads by any name (" + err + ")");
      check(described && flyx::hub::select(listed, {listed.id, "Q4_K_M"}, &picked, &err) && picked.size() == 1 &&
                flyx::hub::fetch(listed, picked, &placed, {}, nullptr, &err) && placed.size() == 1 &&
                read_all(to_path(placed[0])) == hub.aliased.at("Tiny-Q4_K_M.flyx"),
            where + ": the other tier loads (" + err + ")");
      check(described && !flyx::hub::fetch(listed, {file("Tiny-Q8_0.flyx", 8, sha("lower q8", true))}, &placed, {},
                                           nullptr, &err) &&
                err.find("Tiny-Q8_0.flyx is the same name as another of its files") != std::string::npos &&
                hub.storage == before_storage,
            where + ": fetching either refused, nothing requested, the cached entry not served (" + err + ")");
    }
    set_env("HF_HUB_OFFLINE", "");
    flyx::hub::Repo fresh;
    // The names one cannot be kept (a cache that cannot be written, a policy) where a snapshot of the commit is:
    // listing refuses the repository, which offline would read as having none.
    const auto no_record = [](std::string_view p) { return std::string(p).find("flyx-aliased") == std::string::npos; };
    fs::remove_all(aliased_repo / "flyx-aliased");
    check(!flyx::hub::describe("acme/Aliased-flyx", "main", &fresh, &err, nullptr, no_record) &&
              err.find("cannot keep beside the cache") != std::string::npos,
          "the names one not kept beside a snapshot of the commit: listing refuses the repository (" + err + ")");
    check(flyx::hub::describe("acme/Aliased-flyx", "main", &fresh, &err) && !fresh.aliased.empty(),
          "listed again: " + err);
    fs::remove_all(aliased_repo);
    check(flyx::hub::describe("acme/Aliased-flyx", "main", &fresh, &err) && !fs::exists(aliased_repo),
          "a repository not in the cache: listing it writes nothing there (" + err + ")");
    set_env("HF_HUB_CACHE", cache);
  }
  {
    // An empty cache: a name refused online writes nothing, then another tier is fetched; the names that are one on a
    // case-insensitive file system are kept with what that fetch placed, so offline the refused name is refused still,
    // not read as the fetched tier's quantization.
    set_env("HF_HUB_CACHE", from_path(tmp / "cold"));
    const fs::path cold_repo = tmp / "cold" / "models--acme--Cold-flyx";
    std::vector<flyx::hub::RepoFile> picked;
    std::vector<std::string> placed;
    flyx::hub::Repo listed;
    check(flyx::hub::describe("acme/Cold-flyx", "main", &listed, &err) &&
              !flyx::hub::select(listed, {listed.id, "Q8_0.flyx"}, &picked, &err) &&
              err.find("which no name loads: beside ") != std::string::npos && !fs::exists(cold_repo),
          "an empty cache, online: :Q8_0.flyx refused, nothing written (" + err + ")");
    check(flyx::hub::select(listed, {listed.id, "Tiny-Q8_0.flyx.flyx"}, &picked, &err) &&
              flyx::hub::fetch(listed, picked, &placed, {}, nullptr, &err) && placed.size() == 1 &&
              read_all(to_path(placed[0])) == hub.cold.at("Tiny-Q8_0.flyx.flyx") &&
              fs::exists(cold_repo / "flyx-aliased" / hub.commit),
          "  then another tier fetched, the names one on a case-insensitive file system kept with it (" + err + ")");
    set_env("HF_HUB_OFFLINE", "1");
    const int before_offline = hub.storage;
    for (const std::string& rev : {std::string("main"), hub.commit}) {
      flyx::hub::Repo offline_repo;
      check(flyx::hub::describe("acme/Cold-flyx", rev, &offline_repo, &err) && offline_repo.from_cache &&
                !flyx::hub::select(offline_repo, {offline_repo.id, "Q8_0.flyx", rev}, &picked, &err) &&
                err.find("which no name loads: beside ") != std::string::npos && hub.storage == before_offline,
            "  offline (" + rev + "): :Q8_0.flyx refused, not the fetched tier read as its quantization (" + err + ")");
    }
    set_env("HF_HUB_OFFLINE", "");
  }
  {
    // A snapshot entry with another file's bytes of the same length (a case-insensitive file system's own folding,
    // Unicode's, put another path's file under its name): online it is no file of this revision's, for it is not
    // its blob: the file is fetched again and placed, its own bytes served.
    set_env("HF_HUB_CACHE", from_path(tmp / "swapped"));
    const fs::path swapped_repo = tmp / "swapped" / "models--acme--Aliased-flyx";
    const std::string right = hub.aliased.at("Tiny-Q4_K_M.flyx"), wrong(right.size(), 'w');
    put(swapped_repo, hub.commit, "Tiny-Q4_K_M.flyx", wrong);
    std::vector<flyx::hub::RepoFile> picked;
    std::vector<std::string> placed;
    flyx::hub::Repo listed;
    const int before_swap = hub.storage;
    check(flyx::hub::describe("acme/Aliased-flyx", "main", &listed, &err) &&
              flyx::hub::select(listed, {listed.id, "Q4_K_M"}, &picked, &err) &&
              flyx::hub::fetch(listed, picked, &placed, {}, nullptr, &err) && placed.size() == 1 &&
              read_all(to_path(placed[0])) == right && hub.storage > before_swap,
          "online, an entry of the file's length that is not its blob: fetched again, its own bytes (" + err + ")");
    const int fetched_once = hub.storage;
    check(flyx::hub::fetch(listed, picked, &placed, {}, nullptr, &err) && read_all(to_path(placed[0])) == right &&
              hub.storage == fetched_once,
          "  then its blob is the entry: served from the cache, nothing requested (" + err + ")");
    // A copy of the blob (as place() leaves where it can make no link): its SHA-256 the Hub's, served as it is, not
    // copied again at each load.
    const fs::path entry = to_path(placed[0]), blob = swapped_repo / "blobs" / sha(right, true);
    std::error_code ec;
    const auto copy_in = [&](const fs::path& at, const std::string& bytes) {
      fs::remove(at, ec);
      std::ofstream(at, std::ios::binary) << bytes;
    };
    copy_in(entry, right);
    check(flyx::hub::fetch(listed, picked, &placed, {}, nullptr, &err) && read_all(to_path(placed[0])) == right &&
              !fs::is_symlink(entry) && hub.storage == fetched_once,
          "  a copy of the file beside its blob: served, not placed again, nothing requested (" + err + ")");
    // Beside it a blob of its length that is damaged: the copy, the file's, is served, not replaced by the blob.
    copy_in(blob, wrong);
    check(flyx::hub::fetch(listed, picked, &placed, {}, nullptr, &err) && read_all(to_path(placed[0])) == right &&
              hub.storage == fetched_once,
          "  a copy of the file beside a damaged blob: the copy served, not the blob's bytes (" + err + ")");
    // Both of another file's bytes: fetched, the file's own bytes served.
    copy_in(entry, wrong);
    check(flyx::hub::fetch(listed, picked, &placed, {}, nullptr, &err) && read_all(to_path(placed[0])) == right &&
              read_all(blob) == right && hub.storage > fetched_once,
          "  an entry and a blob both damaged: fetched again (" + err + ")");
    const int fetched_twice = hub.storage;
    // A damaged entry, the blob the file's: placed from the blob, nothing requested.
    copy_in(entry, wrong);
    check(flyx::hub::fetch(listed, picked, &placed, {}, nullptr, &err) && read_all(to_path(placed[0])) == right &&
              hub.storage == fetched_twice,
          "  a damaged entry beside the file's blob: placed from it, nothing requested (" + err + ")");
    // The file itself with no blob (huggingface_hub's cache where it makes no link): its SHA-256 the Hub's, it becomes
    // the blob, nothing requested; another file's bytes of that length are fetched.
    fs::remove(entry, ec);
    fs::remove(blob, ec);
    std::ofstream(entry, std::ios::binary) << right;
    check(flyx::hub::fetch(listed, picked, &placed, {}, nullptr, &err) && read_all(to_path(placed[0])) == right &&
              hub.storage == fetched_twice && fs::equivalent(entry, blob, ec),
          "  the file itself with no blob: taken as its blob, nothing requested (" + err + ")");
    fs::remove(entry, ec);
    fs::remove(blob, ec);
    std::ofstream(entry, std::ios::binary) << wrong;
    check(flyx::hub::fetch(listed, picked, &placed, {}, nullptr, &err) && read_all(to_path(placed[0])) == right &&
              hub.storage > fetched_twice && !fs::exists(fs::path(blob).concat(".flyx-adopt")),
          "  another file's bytes there with no blob: fetched, nothing of it staged left (" + err + ")");
    set_env("HF_HUB_CACHE", cache);
  }
  set_env("HF_HUB_OFFLINE", "1");
  flyx::hub::Repo r;
  std::vector<std::string> paths;
  check(flyx::hub::describe("acme/tiny-GGUF", "main", &r, &err) && r.from_cache && r.commit == hub.commit &&
            flyx::hub::gguf_choices(r).size() == 1 && flyx::hub::gguf_choices(r)[0].quant == "Q4_K_M",
        "offline: the repository from the cache, its file by its own name");
  check(!flyx::hub::describe("acme/other", "main", &r, &err) && err.find("HF_HUB_OFFLINE") != std::string::npos,
        "offline, a repository not in the cache: says so");
  set_env("HF_HUB_OFFLINE", "");
  ok = flyx::hub::describe("acme/none", "main", &r, &err);
  check(!ok && err.find("not on the Hub") != std::string::npos, "a repository the Hub does not have: " + err);

  const std::string cut = from_path(tmp / "b");
  hub.fail_late = true;
  ok = fetch_q4(cut, &path, &err);
  check(!ok, "the pieces after the first fail: the fetch fails (" + err + ")");
  hub.fail_late = false;
  before = hub.storage;
  check(fetch_q4(cut, &path, &err) && read_all(to_path(path)) == hub.files["tiny-Q4_K_M.gguf"] &&
            hub.storage - before == 3,
        "again: on from where it stopped, the two pieces it lacked (" + std::to_string(hub.storage - before - 1) + ")");

  {
    const fs::path resume = tmp / "cancel";
    set_env("HF_HUB_CACHE", from_path(resume));
    flyx::hub::Repo request;
    request.id = "acme/tiny-GGUF";
    request.commit = hub.commit;
    const auto model = file("tiny-Q4_K_M.gguf", hub.files["tiny-Q4_K_M.gguf"].size(), from_path(blob.filename()));
    std::atomic<bool> stop{true};
    before = hub.storage;
    check(!flyx::hub::fetch(request, {model}, &paths, nullptr, &stop, &err) && err == "stopped" &&
              hub.storage == before && !fs::exists(resume), "a cancelled fetch makes no requests or cache files");
    stop = false;
    bool said_fetched = true;  // every report of a fetch that fetches says so
    auto cancel_check = [&](const flyx::hub::Progress& p) {
      said_fetched = said_fetched && p.fetched;
      if (p.checking) stop = true;
    };
    check(!flyx::hub::fetch(request, {model}, &paths, cancel_check, &stop, &err) && err == "stopped",
          "a cancellation during verification preserves the completed pieces");
    check(said_fetched, "  its progress says a file is being fetched");
    stop = false;
    before = hub.storage;
    check(flyx::hub::fetch(request, {model}, &paths, nullptr, &stop, &err) && hub.storage == before &&
              read_all(to_path(paths[0])) == hub.files[model.path],
          "verified locally on retry, without requesting the storage URL");
    const std::string mtp = "MTP/mtp-tiny-Q4_0.gguf";
    const auto layer = file(mtp, hub.files[mtp].size(), sha(hub.files[mtp], true));
    const auto partial = resume / "models--acme--tiny-GGUF" / "blobs" / (layer.sha256 + ".flyx-part");
    std::ofstream(partial, std::ios::binary) << std::string(layer.size, 'x');
    std::ofstream(fs::path(partial).concat(".map"), std::ios::binary).put(1).put(1);  // two flags for a one-piece file
    before = hub.storage;
    check(flyx::hub::fetch(request, {layer}, &paths, nullptr, nullptr, &err) && hub.storage == before + 1 &&
              read_all(to_path(paths[0])) == hub.files[mtp],
          "a wrong-sized bitmap counts no saved pieces and is fetched again");
  }

  hub.corrupt = true;
  check(!fetch_q4(from_path(tmp / "c"), &path, &err) && err.find("sha256") != std::string::npos,
        "a piece changed on the way: refused by the hash");
  hub.corrupt = false;
  check(!fs::exists(fs::path(tmp / "c" / "models--acme--tiny-GGUF" / "blobs" /
                             (sha(hub.files["tiny-Q4_K_M.gguf"], true) + ".flyx-part"))),
        "  and what came is deleted");
  {  // A mirror that answers a range with the whole file: refused at once, none of its answers read through
    hub.no_ranges = true;
    ok = fetch_q4(from_path(tmp / "no-ranges"), &path, &err);
    const uint64_t whole = hub.files["tiny-Q4_K_M.gguf"].size();
    check(!ok && err.find("does not serve ranges") != std::string::npos && hub.most_sent < whole,
          "a server that ignores ranges: refused, no answer read whole (" + err + "; " +
              std::to_string(hub.most_sent.load()) + " of " + std::to_string(whole) + " bytes went out at most)");
    flyx::hub::Repo request;
    request.id = "acme/tiny-GGUF";
    request.commit = hub.commit;
    const std::string mtp = "MTP/mtp-tiny-Q4_0.gguf";
    check(flyx::hub::fetch(request, {file(mtp, hub.files[mtp].size(), sha(hub.files[mtp], true))}, &paths, nullptr,
                           nullptr, &err) && read_all(to_path(paths[0])) == hub.files[mtp],
          "  a file of one piece still comes from it whole (" + err + ")");
    hub.no_ranges = false;
  }
  hub.sig = 0;
  hub.expire_first = true;
  ok = fetch_q4(from_path(tmp / "d"), &path, &err);
  check(ok && read_all(to_path(path)) == hub.files["tiny-Q4_K_M.gguf"],
        "the storage address stops working: the pieces go back to the Hub's address" + (ok ? "" : ": " + err));
  hub.expire_first = false;
  set_env("HF_HUB_CACHE", from_path(tmp / "a"));
  fs::create_directories(tmp / "a" / "models----bad" / "snapshots" / hub.commit);
  const auto cached = flyx::hub::cached();
  check(cached.size() == 1 && cached[0].repo == "acme/tiny-GGUF" && cached[0].files.size() == 1 &&
            cached[0].files[0].path == "tiny-Q4_K_M.gguf" && cached[0].current,
        "the cache's models: the repository and its file (malformed dirs skipped)");
  flyx::hub::Repo nullable;
  check(flyx::hub::describe("acme/nullable-GGUF", "main", &nullable, &err) && nullable.commit == hub.commit &&
            nullable.files.size() == 1 && nullable.files[0].path == "m-Q4_0.gguf" && nullable.files[0].size == 1234,
        "describe accepts null config/cardData/sibling fields: " + err);
  {
    std::vector<flyx::hub::Found> page1, page2;
    std::string next1, next2;
    const bool ok1 = flyx::hub::search("", "trending", 20, &page1, &err, "", &next1);
    check(ok1 && page1.size() == 2 && page1[0].id == "acme/Inkling-2-Mini-GGUF" &&
              page1[0].architecture == "inkling2_loop" && page1[1].architecture == "qwen35" && next1 == "page/2+tok==",
          "search parses gguf.architecture and Link rel=next cursor: " + err);
    const bool ok2 = flyx::hub::search("", "trending", 20, &page2, &err, next1, &next2);
    check(ok2 && page2.size() == 1 && page2[0].id == "acme/Third-Model-GGUF" && page2[0].architecture == "qwen3" &&
              next2.empty(),
          "search round-trips percent-encoded cursor to page 2: " + err);
  }
  {
    // Sum of missing file sizes overflowing uint64_t must saturate and be rejected by has_room() before any download.
    set_env("HF_HUB_CACHE", from_path(tmp / "overflow_room"));
    flyx::hub::Repo huge;
    huge.id = "acme/tiny-GGUF";
    huge.commit = hub.commit;
    const uint64_t half_plus = (UINT64_MAX / 2) + 1024;
    const auto f1 = file("huge1.gguf", half_plus, std::string(64, 'a'));
    const auto f2 = file("huge2.gguf", half_plus, std::string(64, 'b'));
    before = hub.storage;
    err.clear();
    check(!flyx::hub::fetch(huge, {f1, f2}, &paths, nullptr, nullptr, &err) &&
              err.find("free") != std::string::npos && hub.storage == before,
          "has_room saturates uint64_t sum instead of wrapping around: " + err);
  }
  {
    // Live fetch/search with HF_TOKEN set must never leak Authorization to plaintext http:// or runtime setting mirror.
    hub.saw_auth = false;
    set_env("HF_TOKEN", "hf_must_not_leak");
    std::vector<flyx::hub::Found> found;
    std::string next;
    check(flyx::hub::search("", "trending", 10, &found, &err, "", &next) && !hub.saw_auth,
          "search does not leak HF_TOKEN to plaintext http:// HF_ENDPOINT");
    std::string ep_err;
    check(flyx::hub::set_endpoint("http://127.0.0.1:" + std::to_string(hub.port), &ep_err),
          "set_endpoint to local FakeHub");
    flyx::hub::Repo described;
    check(flyx::hub::describe("acme/tiny-GGUF", "main", &described, &err) && !hub.saw_auth,
          "describe does not leak HF_TOKEN to runtime setting mirror");
    flyx::hub::set_endpoint("", &ep_err);
    set_env("HF_TOKEN", "");
  }
  {
    // Typed HubOutcome error classification (400/403/404/429 + Retry-After) without brittle string parsing.
    flyx::hub::Repo out_repo;
    flyx::hub::HubOutcome out;
    check(!flyx::hub::describe("acme/none", "main", &out_repo, &err, &out) && out.error == flyx::hub::HubError::kNotFound,
          "describe classifies 404 as kNotFound");
    out = {};
    check(!flyx::hub::describe("acme/gated", "main", &out_repo, &err, &out) &&
              out.error == flyx::hub::HubError::kUnauthorized,
          "describe classifies 403 as kUnauthorized");
    out = {};
    check(!flyx::hub::describe("acme/throttled", "main", &out_repo, &err, &out) &&
              out.error == flyx::hub::HubError::kRateLimited && out.retry_after == "42",
          "describe classifies 429 as kRateLimited and preserves Retry-After: " + out.retry_after);
    out = {};
    check(!flyx::hub::describe("acme/tiny-GGUF", "../../bad", &out_repo, &err, &out) &&
              out.error == flyx::hub::HubError::kInvalidName,
          "describe classifies invalid revision as kInvalidName");
    // RFC 9110 Retry-After sanitizer: delay-seconds (0, >86400) and HTTP-date preserved; injection/garbage dropped.
    check(flyx::hub::sanitize_retry_after("0") == "0", "sanitize_retry_after preserves 0");
    check(flyx::hub::sanitize_retry_after("  172800 ") == "172800",
          "sanitize_retry_after preserves delay-seconds > 86400 without truncation");
    check(flyx::hub::sanitize_retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == "Wed, 21 Oct 2015 07:28:00 GMT",
          "sanitize_retry_after preserves IMF-fixdate");
    check(flyx::hub::sanitize_retry_after("Sunday, 06-Nov-94 08:49:37 GMT") == "Sunday, 06-Nov-94 08:49:37 GMT",
          "sanitize_retry_after preserves obsolete rfc850-date");
    check(flyx::hub::sanitize_retry_after("Sun Nov  6 08:49:37 1994") == "Sun Nov  6 08:49:37 1994",
          "sanitize_retry_after preserves asctime-date");
    check(flyx::hub::sanitize_retry_after("-5").empty() &&
              flyx::hub::sanitize_retry_after("42\r\nX-Evil: 1").empty() &&
              flyx::hub::sanitize_retry_after("not-a-date").empty() &&
              flyx::hub::sanitize_retry_after("999999999999999999999").empty(),
          "sanitize_retry_after drops negative, CRLF-injected, malformed, and oversized values");
  }
}

// GET /v1/hub/lora's reads of an adapter's files without fetching them (read_text, safetensors_header): from the
// Hub's listing, the cache's entry where fetch would serve it as the file (a link to the file's blob), never another
// of the file's length; from the cache alone, the entry of its length; a file fetch refuses (one name with another of
// the repository's paths on a case-insensitive file system) refused, though the Hub has its bytes.
void previews(const fs::path& tmp) {
  FakeHub hub;
  set_env("HF_ENDPOINT", "http://127.0.0.1:" + std::to_string(hub.port));
  set_env("HF_TOKEN", "");
  set_env("HF_HUB_OFFLINE", "");
  set_env("HF_HUB_CACHE", from_path(tmp));
  constexpr uint64_t kMax = 64u << 10;
  flyx::hub::Repo r;
  std::string err, text, header;
  check(flyx::hub::describe("acme/Adapter-LoRA", "main", &r, &err) && !r.from_cache,
        "the adapter's repository, from the Hub: " + err);
  const auto file = [](const flyx::hub::Repo& in, const std::string& path) {
    for (const auto& f : in.files)
      if (f.path == path) return f;
    return flyx::hub::RepoFile{};
  };
  const auto config = file(r, "adapter_config.json"), weights = file(r, "adapter_model.safetensors");
  const std::string& config_text = hub.adapter.at("adapter_config.json");
  const std::string& st = hub.adapter.at("adapter_model.safetensors");
  const std::string st_header = st.substr(8, st.size() - 12);
  check(flyx::hub::read_text(r, config, kMax, &text, &err) && text == config_text &&
            flyx::hub::safetensors_header(r, weights, &header, &err) && header == st_header,
        "nothing cached: the Hub's config and header: " + err);
  // Entries of the files' lengths that are not their blobs (a case-insensitive file system's own folding put another
  // file's bytes under the name, or they were damaged): the Hub's bytes, not the entries'.
  const fs::path snap = to_path(flyx::hub::snapshot_dir(r));
  fs::create_directories(snap);
  std::string other_config = config_text, other_st = st;
  other_config.replace(other_config.find('8'), 1, "9");
  other_st.replace(other_st.find("F32"), 3, "F16");
  std::ofstream(snap / "adapter_config.json", std::ios::binary) << other_config;
  std::ofstream(snap / "adapter_model.safetensors", std::ios::binary) << other_st;
  text.clear(), header.clear();
  bool ok = flyx::hub::read_text(r, config, kMax, &text, &err);
  check(ok && text == config_text,
        "an entry of the config's length that is not its blob: the Hub's config, not the entry's (" + text + ")");
  ok = flyx::hub::safetensors_header(r, weights, &header, &err);
  check(ok && header == st_header,
        "an entry of the weights' length that is not their blob: the Hub's header, not the entry's (" + header + ")");
  // Fetched, the entries the files' blobs: read where they are, with no request (where the volume makes links).
  std::error_code ec;
  fs::remove(snap / "adapter_config.json", ec), fs::remove(snap / "adapter_model.safetensors", ec);
  std::vector<std::string> paths;
  check(flyx::hub::fetch(r, {config, weights}, &paths, {}, nullptr, &err) && paths.size() == 2,
        "the adapter fetched: " + err);
  const fs::path blobs = snap.parent_path().parent_path() / "blobs";
  const bool linked = fs::equivalent(snap / "adapter_config.json", blobs / config.blob_id, ec) && !ec &&
                      fs::equivalent(snap / "adapter_model.safetensors", blobs / sha(st, true), ec) && !ec;
  const int asked = hub.storage;
  text.clear(), header.clear();
  check(flyx::hub::read_text(r, config, kMax, &text, &err) && text == config_text &&
            flyx::hub::safetensors_header(r, weights, &header, &err) && header == st_header,
        "fetched: its config and header: " + err);
  if (linked) check(hub.storage == asked, "fetched: both read from the entries, the files' blobs, with no request");
  else std::printf("note: %s holds copies, not links: both read from the Hub\n", from_path(snap).c_str());
  // A path policy that refuses the blobs' paths: fetch refuses their load, so these reads refuse them too, in its
  // words, rather than read the Hub's bytes.
  const flyx::hub::PathAllowFn no_blobs = [](std::string_view p) {
    return to_path(std::string(p)).parent_path().filename() != "blobs";
  };
  std::string fetch_err;
  check(!flyx::hub::fetch(r, {config}, &paths, {}, nullptr, &fetch_err, no_blobs) &&
            fetch_err.find("path is not allowed by remote path policy") != std::string::npos,
        "the blobs' paths refused by the policy: fetch refuses the load: " + fetch_err);
  err.clear();
  ok = flyx::hub::read_text(r, config, kMax, &text, &err, no_blobs);
  check(!ok && err == fetch_err, "and read_text refuses the config in fetch's words: " + err);
  err.clear();
  ok = flyx::hub::safetensors_header(r, weights, &header, &err, no_blobs);
  check(!ok && err.find("path is not allowed by remote path policy") != std::string::npos &&
            err.find(sha(st, true)) != std::string::npos,
        "and safetensors_header refuses the weights, their blob named: " + err);
  // A folder's config and weights, each one name with another's on a case-insensitive file system: refused, as
  // fetch refuses them.
  check(!flyx::hub::read_text(r, file(r, "Cased/adapter_config.json"), kMax, &text, &err) &&
            err.find("is the same name as another of its files on a case-insensitive file system") != std::string::npos,
        "a config one name with another's on a case-insensitive file system: refused, as fetch refuses it: " + err);
  err.clear();
  check(!flyx::hub::safetensors_header(r, file(r, "Cased/adapter_model.safetensors"), &header, &err) &&
            err.find("is the same name as another of its files on a case-insensitive file system") != std::string::npos,
        "weights one name with another's on a case-insensitive file system: refused, as fetch refuses them: " + err);
  // Offline, from the cache: the entries of the files' lengths, as fetch serves them.
  set_env("HF_HUB_OFFLINE", "1");
  flyx::hub::Repo cached;
  check(flyx::hub::describe("acme/Adapter-LoRA", "main", &cached, &err) && cached.from_cache,
        "offline, the adapter from the cache: " + err);
  text.clear(), header.clear();
  check(flyx::hub::read_text(cached, file(cached, "adapter_config.json"), kMax, &text, &err) && text == config_text &&
            flyx::hub::safetensors_header(cached, file(cached, "adapter_model.safetensors"), &header, &err) &&
            header == st_header,
        "offline: its config and header from the cache: " + err);
  set_env("HF_HUB_OFFLINE", "");
  set_env("HF_HUB_CACHE", "");
}

// A Hub repository's GGUFs read without the files: gguf_prefix, the first 64 KiB in one ranged request (all of a
// shorter file); gguf_metadata, those, and where the metadata runs on past them (a tokenizer's tables) the rest of the
// first 16 MiB, or of a shorter file, in one more.  None for metadata past 16 MiB, from a mirror that answers no range
// (but for a file whose whole was asked for), offline, or where the policy refuses the file's place in the cache, the
// last two asking nothing.
void gguf_reads(const fs::path& tmp) {
  using flyx::test::hub_gguf;
  constexpr uint64_t kHead = 64u << 10, kMost = 16u << 20;
  flyx::test::RangedHub hub({{"Tokenizer-Q8_0.gguf", hub_gguf("dflash", 0, 0, 400000, 0, 12u << 20)},
                             {"Shorter-Q8_0.gguf", hub_gguf("dflash", 0, 0, 10000, 0, 256u << 10)},
                             {"Tiny-Q8_0.gguf", hub_gguf("dflash", 1, 0, 0, 0, 1000)},
                             {"Markov-Q8_0.gguf", hub_gguf("dflash", 1, 0, 0, 0, 256u << 10)},
                             {"Long-Q8_0.gguf", hub_gguf("dflash", 1, 0, 1100000, 0, 0)},
                             {"Wide-Q8_0.gguf", hub_gguf("dflash", 1, 0, 0, 5u << 20, 0)}});
  set_env("HF_ENDPOINT", "http://127.0.0.1:" + std::to_string(hub.port));
  set_env("HF_TOKEN", "");
  set_env("HF_HUB_OFFLINE", "");
  set_env("HF_HUB_CACHE", from_path(tmp));
  flyx::hub::Repo r;
  std::string err;
  check(flyx::hub::describe(flyx::test::RangedHub::kRepo, "main", &r, &err) && !r.from_cache,
        "the GGUFs' repository, from the Hub: " + err);
  // What gguf_metadata, or gguf_prefix where `prefix`, gives of the file at `path`; the requests that took and the
  // bytes they asked for in `cost`.
  std::string cost;
  const auto read = [&](const std::string& path, bool prefix = false, const flyx::hub::PathAllowFn& allow_path = {}) {
    const auto f =
        std::find_if(r.files.begin(), r.files.end(), [&](const flyx::hub::RepoFile& x) { return x.path == path; });
    if (f == r.files.end()) return std::string("?");
    const int requests = hub.requests;
    const uint64_t bytes = hub.asked;
    std::string got = prefix ? flyx::hub::gguf_prefix(r, *f, allow_path) : flyx::hub::gguf_metadata(r, *f, allow_path);
    cost = std::to_string(hub.requests - requests) + " requests, " + std::to_string(hub.asked - bytes) + " bytes";
    return got;
  };
  const auto took = [](int requests, uint64_t bytes) {
    return std::to_string(requests) + " requests, " + std::to_string(bytes) + " bytes";
  };
  const std::string &markov = hub.files.at("Markov-Q8_0.gguf"), &tokenizer = hub.files.at("Tokenizer-Q8_0.gguf"),
                    &shorter = hub.files.at("Shorter-Q8_0.gguf"), &tiny = hub.files.at("Tiny-Q8_0.gguf");
  check(tokenizer.size() > kMost + kHead, "the tokenized file runs past 16 MiB");
  check(shorter.size() < kMost && flyx::gguf_metadata_bytes(shorter) > kHead && tiny.size() < kHead,
        "a tokenizer's table past 64 KiB in a file shorter than 16 MiB, and a file shorter than 64 KiB");
  std::string got = read("Markov-Q8_0.gguf", true);
  check(got == markov.substr(0, kHead) && cost == took(1, kHead), "gguf_prefix: the first 64 KiB, one request: " + cost);
  got = read("Tiny-Q8_0.gguf", true);
  check(got == tiny && cost == took(1, tiny.size()), "gguf_prefix of a file shorter than 64 KiB: all of it: " + cost);
  got = read("Markov-Q8_0.gguf");
  check(got == markov.substr(0, kHead) && cost == took(1, kHead),
        "gguf_metadata of a header inside the first 64 KiB: those, no second request: " + cost);
  got = read("Tokenizer-Q8_0.gguf");
  check(got == tokenizer.substr(0, kMost) && cost == took(2, kMost),
        "a tokenizer's table past 64 KiB: the rest of the first 16 MiB in one more request: " + cost);
  got = read("Shorter-Q8_0.gguf");
  check(got == shorter && cost == took(2, shorter.size()),
        "a tokenizer's table past 64 KiB in a file shorter than 16 MiB: the rest of the file in one more request: " +
            cost);
  got = read("Tiny-Q8_0.gguf");
  check(got == tiny && cost == took(1, tiny.size()), "a file shorter than 64 KiB: all of it in one request: " + cost);
  got = read("Long-Q8_0.gguf");
  check(got.empty() && cost == took(2, kMost),
        "a table of strings running past 16 MiB: none, after two requests: " + std::to_string(got.size()) +
            " bytes, " + cost);
  got = read("Wide-Q8_0.gguf");
  check(got.empty() && cost == took(1, kHead),
        "a table of fixed-size values the first 64 KiB say runs past 16 MiB: none, no second request: " + cost);
  got = read("Markov-Q8_0.gguf", false, [](std::string_view) { return false; });
  check(got.empty() && cost == took(0, 0), "a policy that refuses the file's place in the cache: none, nothing asked: " +
                                               std::to_string(got.size()) + " bytes, " + cost);
  hub.no_ranges = true;
  got = read("Markov-Q8_0.gguf");
  check(got.empty() && cost.starts_with("1 requests"), "a mirror that answers no range, the whole file: none: " + cost);
  got = read("Tiny-Q8_0.gguf");
  check(got == tiny && cost == took(1, tiny.size()),
        "from it, a file shorter than 64 KiB: all of it, the whole file being what was asked for: " + cost);
  hub.no_ranges = false;
  set_env("HF_HUB_OFFLINE", "1");
  got = read("Markov-Q8_0.gguf");
  check(got.empty() && cost == took(0, 0), "offline: none, nothing asked: " + cost);
  set_env("HF_HUB_OFFLINE", "");
  set_env("HF_HUB_CACHE", "");
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc == 7 && std::string(argv[1]) == "--fetch") {  // child of check_concurrent_fetch.py
    flyx::hub::Repo r;
    r.id = "acme/parallel";
    r.commit = argv[2];
    flyx::hub::RepoFile f;
    f.path = argv[3];
    f.size = std::stoull(argv[5]);
    const std::string id = argv[4];
    if (id.size() == 64) f.sha256 = id;
    else f.blob_id = id;
    std::atomic<bool> stop{false};
    std::thread timer;
    const int cancel_ms = std::atoi(argv[6]);
    if (cancel_ms > 0) timer = std::thread([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(cancel_ms));
      stop = true;
    });
    std::vector<std::string> paths;
    std::string err;
    auto progress = [&](const flyx::hub::Progress& p) {
      if (cancel_ms == -1 && p.checking) stop = true;
    };
    const bool ok = flyx::hub::fetch(r, {f}, &paths, progress, &stop, &err);
    if (timer.joinable()) timer.join();
    if (!ok) std::fprintf(stderr, "%s\n", err.c_str());
    return ok ? 0 : 1;
  }
  hashes();
  names();
  hub_settings();
  choices();
  const TestDirectory tmp;
  cache_snapshots(tmp.path / "snapshots");
  cached_drafter_kinds(tmp.path / "kinds");
  cached_allow_path_guard();
  secondary_cache_policy_and_traversal(tmp.path / "p");
  aliased_cache(tmp.path / "aliased");
  unicode_aliased_cache(tmp.path / "unicode-aliased");
  fetch_room(tmp.path / "room");
#if defined(_WIN32)
  placed_once(tmp.path / "placed");
#endif
  if (!flyx::test::http_client()) {
    std::printf("skip: no libcurl here, fetching not tested\n");
    return flyx::test::failures ? flyx::test::finish("hub_test") : 77;
  }
  fetching(tmp.path / "fetch");
  previews(tmp.path / "previews");
  gguf_reads(tmp.path / "gguf");
  return flyx::test::finish("hub_test");
}
