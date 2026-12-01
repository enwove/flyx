// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared bounded JSON, path-containment, and safetensors header/shard parsing utilities for directory readers
// (drafter_dir.cpp, peft_dir.cpp, hf_dir.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "core/modelfile/modelfile.h"
#include "core/modelfile/readers.h"
#include "nlohmann/json.hpp"

namespace flyx::modelfile {

// Maps a safetensors dtype string ("BF16", "F16", "F32", "F64", "I32", "I64", "U8", "F8_E4M3") to FLYX_DT_*, or -1.
int safetensors_dtype(std::string_view name);

// Truncates a name from an untrusted file to at most 120 bytes without splitting a UTF-8 code point.
std::string shown_name(std::string_view s);

// Scans a JSON object for duplicate top-level keys (which nlohmann::json::parse would silently overwrite).
// Returns true if a duplicate top-level key was found (setting *dup_key), false otherwise.
bool find_duplicate_top_level_key(std::string_view json_text, std::string* dup_key, std::string* parse_err = nullptr);

// Reads a text file up to `max_bytes`.
bool read_bounded_text_file(const std::filesystem::path& path, const std::string& label, uint64_t max_bytes,
                            std::string* out, std::string* err);

// Reads and parses a JSON file up to `max_bytes`, enforcing interfaces::json_depth_within and optional top-level
// duplicate-key rejection.
bool read_bounded_json_file(const std::filesystem::path& path, const std::string& label, uint64_t max_bytes,
                            nlohmann::json* out, std::string* err, bool reject_duplicate_top_keys = false);

// Verifies that `candidate` resolves (following symlinks) strictly inside `root`.
bool verify_path_contained(const std::filesystem::path& root, const std::filesystem::path& candidate,
                           const std::string& label, std::string* err);

// Validates a relative filename (rejecting absolute paths, drive letters, NUL bytes, and `..` traversal), checks
// `allow_path` before inspecting the filesystem, and verifies the resolved regular file stays inside `root`.
bool resolve_safe_dir_file(const std::filesystem::path& root, const std::string& dir_label,
                           const std::string& rel_name, const PathAllowFn& allow_path,
                           std::filesystem::path* out_path, std::string* err);

struct SafetensorsHeader {
  nlohmann::json entries;
  size_t data_start = 0;
  size_t data_size = 0;
};

// Parses and validates the 8-byte header length and JSON header of a mapped safetensors file:
//   * header length <= kSafetensorsHeaderMaxBytes (16 MiB) and within file size
//   * JSON nesting within interfaces::json_depth_within
//   * JSON object with no duplicate top-level keys
bool parse_safetensors_header(const uint8_t* data, size_t size, const std::string& label, SafetensorsHeader* out,
                              std::string* err);

struct SafetensorsEntry {
  std::string name;
  flyx_tensor_view view{};
  uint64_t off_begin = 0;
  uint64_t off_end = 0;
};

// Reads every tensor entry from a mapped safetensors shard, validating dtypes, ranks (<= 4), non-negative shapes,
// overflow-checked byte sizes, in-bounds offsets, and (when `reject_overlap` is true) non-overlapping data_offsets.
bool read_safetensors_shard(const os::MappedFile& file, const std::string& label, std::vector<SafetensorsEntry>* out,
                            std::string* err, bool reject_overlap = true);

}  // namespace flyx::modelfile
