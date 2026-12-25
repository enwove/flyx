// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Self-contained F32 safetensors binary serializer: uint64 LE header length + 8-byte-aligned UTF-8 JSON header
// (with optional __metadata__ string map) + contiguous IEEE-754 float32 payloads.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <string>
#include <unordered_set>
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
// Rejects empty/reserved/duplicate tensor names, shape/count mismatches, null data on non-empty tensors,
// and uint64_t / size_t byte-offset overflows.
inline bool serialize_safetensors_f32(const std::vector<SafetensorsF32Tensor>& tensors,
                                      const std::map<std::string, std::string>& metadata, std::string* out,
                                      std::string* err = nullptr) {
  if (!out) {
    if (err) *err = "safetensors: null output buffer";
    return false;
  }
  out->clear();
  nlohmann::ordered_json header = nlohmann::ordered_json::object();
  if (!metadata.empty()) {
    nlohmann::ordered_json meta = nlohmann::ordered_json::object();
    for (const auto& [k, v] : metadata) meta[k] = v;
    header["__metadata__"] = std::move(meta);
  }
  std::unordered_set<std::string> seen_names;
  seen_names.reserve(tensors.size());
  uint64_t offset = 0;
  for (const SafetensorsF32Tensor& t : tensors) {
    if (t.name.empty()) {
      if (err) *err = "safetensors: empty tensor name";
      return false;
    }
    if (t.name == "__metadata__") {
      if (err) *err = "safetensors: reserved tensor name '__metadata__'";
      return false;
    }
    if (!seen_names.insert(t.name).second) {
      if (err) *err = "safetensors: duplicate tensor name '" + t.name + "'";
      return false;
    }
    if (t.count > 0 && !t.data) {
      if (err) *err = "safetensors: null data pointer for non-empty tensor '" + t.name + "'";
      return false;
    }
    if (static_cast<uint64_t>(t.count) > std::numeric_limits<uint64_t>::max() / sizeof(float)) {
      if (err) *err = "safetensors: tensor byte size overflow for '" + t.name + "'";
      return false;
    }
    uint64_t shape_elems = 1;
    for (int64_t d : t.shape) {
      if (d < 0) {
        if (err) *err = "safetensors: negative shape dimension for '" + t.name + "'";
        return false;
      }
      const uint64_t ud = static_cast<uint64_t>(d);
      if (ud != 0 && shape_elems > std::numeric_limits<uint64_t>::max() / ud) {
        if (err) *err = "safetensors: shape element count overflow for '" + t.name + "'";
        return false;
      }
      shape_elems *= ud;
    }
    if (shape_elems != static_cast<uint64_t>(t.count)) {
      if (err) *err = "safetensors: shape element count does not match data count for '" + t.name + "'";
      return false;
    }
    const uint64_t nbytes = static_cast<uint64_t>(t.count) * sizeof(float);
    if (nbytes > std::numeric_limits<uint64_t>::max() - offset) {
      if (err) *err = "safetensors: total payload byte offset overflow";
      return false;
    }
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
  if (hdr_len > std::numeric_limits<uint64_t>::max() - 8u ||
      offset > std::numeric_limits<uint64_t>::max() - (8u + hdr_len)) {
    if (err) *err = "safetensors: serialized total size overflow";
    return false;
  }
  const uint64_t total_u64 = 8u + hdr_len + offset;
  if (total_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    if (err) *err = "safetensors: serialized size exceeds addressable memory";
    return false;
  }
  const size_t total = static_cast<size_t>(total_u64);
  try {
    out->resize(total);
  } catch (const std::bad_alloc&) {
    out->clear();
    if (err) *err = "safetensors: output buffer allocation failed";
    return false;
  }
  uint8_t* dst = reinterpret_cast<uint8_t*>(out->data());
  for (int i = 0; i < 8; ++i) dst[i] = static_cast<uint8_t>((hdr_len >> (i * 8)) & 0xFFu);
  std::memcpy(dst + 8, hdr.data(), hdr.size());
  size_t at = 8u + hdr.size();
  for (const SafetensorsF32Tensor& t : tensors) {
    const size_t nbytes = static_cast<size_t>(static_cast<uint64_t>(t.count) * sizeof(float));
    if (nbytes > 0) std::memcpy(dst + at, t.data, nbytes);
    at += nbytes;
  }
  return true;
}

}  // namespace flyx::modelfile
