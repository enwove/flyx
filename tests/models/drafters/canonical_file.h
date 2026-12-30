// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A .flyx file taken apart, and a block drafter put into one as the engine describes it (a "draft" config and
// "draft.*" tensors): the form of the drafter files published before python/convert kept drafters as published, which
// the engine goes on reading.
#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "models/drafters/directory.h"
#include "nlohmann/json.hpp"
#include "tests/core/modelfile/write_flyx.h"

namespace flyx::testing {

struct FlyxParts {
  nlohmann::json header;
  std::string data;
};

inline FlyxParts read_flyx_parts(const std::string& path) {
  std::ifstream in(std::filesystem::path(path), std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  uint64_t length = 0;
  std::memcpy(&length, bytes.data() + 16, 8);
  return {nlohmann::json::parse(bytes.substr(24, length)), bytes.substr((24 + length + 4095) / 4096 * 4096)};
}

inline bool write_flyx_parts(const std::string& path, const FlyxParts& f) {
  const std::string header = f.header.dump();
  return write_file(path, flyx_file(header, f.data, header.size(), f.header.contains("requires") ? 2 : 1));
}

// A file of a drafter alone, before its config and tensors.
inline FlyxParts drafter_parts() {
  return {{{"arch", "drafter"}, {"kind", "drafter"}, {"tensors", nlohmann::json::object()}}, ""};
}

inline void add_canonical(const models::drafters::DirectoryDraft& draft, FlyxParts* f) {
  f->header["draft"] = draft.config;
  for (const auto& [name, v] : draft.tensors) {
    f->data.resize((f->data.size() + 63) / 64 * 64, '\0');
    f->header["tensors"][name] = {{"dtype", v.dtype == FLYX_DT_BF16 ? "bf16" : v.dtype == FLYX_DT_F16 ? "f16" : "f32"},
                                  {"shape", std::vector<int64_t>(v.shape, v.shape + v.ndim)},
                                  {"offset", f->data.size()},
                                  {"nbytes", v.nbytes}};
    f->data.append(static_cast<const char*>(v.data), size_t(v.nbytes));
  }
}

}  // namespace flyx::testing
