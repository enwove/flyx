// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Self-contained F32 safetensors binary serializer: uint64 LE header length + 8-byte-aligned UTF-8 JSON header
// (with optional __metadata__ string map) + contiguous IEEE-754 float32 payloads.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace flyx::modelfile {

struct SafetensorsF32Tensor {
  std::string name;
  std::vector<int64_t> shape;
  const float* data = nullptr;
  size_t count = 0;
};

// Serialize `tensors` (all dtype F32) and optional string `metadata` into a complete safetensors byte buffer.
inline std::string serialize_safetensors_f32(const std::vector<SafetensorsF32Tensor>& tensors,
                                             const std::map<std::string, std::string>& metadata = {}) {
  nlohmann::ordered_json header = nlohmann::ordered_json::object();
  if (!metadata.empty()) {
    nlohmann::ordered_json meta = nlohmann::ordered_json::object();
    for (const auto& [k, v] : metadata) meta[k] = v;
    header["__metadata__"] = std::move(meta);
  }
  uint64_t offset = 0;
  for (const SafetensorsF32Tensor& t : tensors) {
    const uint64_t nbytes = static_cast<uint64_t>(t.count) * sizeof(float);
    nlohmann::ordered_json entry = nlohmann::ordered_json::object();
    entry["dtype"] = "F32";
    entry["shape"] = t.shape;
    entry["data_offsets"] = nlohmann::ordered_json::array({offset, offset + nbytes});
    header[t.name] = std::move(entry);
    offset += nbytes;
  }
  std::string hdr = header.dump();
  while ((hdr.size() & 7u) != 0) hdr.push_back(' ');

  const uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
  std::string out;
  out.resize(8u + hdr.size() + static_cast<size_t>(offset));
  uint8_t* dst = reinterpret_cast<uint8_t*>(out.data());
  for (int i = 0; i < 8; ++i) dst[i] = static_cast<uint8_t>((hdr_len >> (i * 8)) & 0xFFu);
  std::memcpy(dst + 8, hdr.data(), hdr.size());
  size_t at = 8u + hdr.size();
  for (const SafetensorsF32Tensor& t : tensors) {
    const size_t nbytes = t.count * sizeof(float);
    if (nbytes > 0 && t.data) std::memcpy(dst + at, t.data, nbytes);
    at += nbytes;
  }
  return out;
}

}  // namespace flyx::modelfile
