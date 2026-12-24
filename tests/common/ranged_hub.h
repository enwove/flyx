// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A Hub on this machine with one repository of GGUFs read by ranges (hub::gguf_prefix, hub::gguf_metadata), the
// GGUFs as a Hub repository holds them, and whether this build's HTTP client is here.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <thread>
#include <utility>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#include "httplib/httplib.h"
#include "nlohmann/json.hpp"

namespace flyx::test {

// A GGUF as a Hub repository holds it: general.architecture, a DSpark drafter's Markov flag (markov >= 0), an MTP
// layer count (mtp > 0), `strings` entries of a tokenizer's table of strings and `floats` of a table of 32-bit values,
// then `tail` bytes standing for the tensors.
inline std::string hub_gguf(const std::string& arch, int markov, uint32_t mtp, size_t strings, size_t floats,
                            size_t tail) {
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
inline bool http_client() {
#if defined(_WIN32)
  return true;
#else
  return dlopen("libcurl.so.4", RTLD_NOW) || dlopen("libcurl.4.dylib", RTLD_NOW);
#endif
}

}  // namespace flyx::test
