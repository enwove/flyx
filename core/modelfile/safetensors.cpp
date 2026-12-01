// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/modelfile/safetensors.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_set>

#include "core/interfaces/json_depth.h"
#include "core/os/path.h"

namespace flyx::modelfile {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

int read_mapped_at(const void* f, uint64_t at, void* dst, size_t bytes) {
  return static_cast<const os::MappedFile*>(f)->read_at(at, dst, bytes) ? 0 : -1;
}

class TopLevelDuplicateDetector : public json::json_sax_t {
 public:
  std::string dup_key;
  std::string parse_err;

  bool null() override { return true; }
  bool boolean(bool) override { return true; }
  bool number_integer(number_integer_t) override { return true; }
  bool number_unsigned(number_unsigned_t) override { return true; }
  bool number_float(number_float_t, const string_t&) override { return true; }
  bool string(string_t&) override { return true; }
  bool binary(binary_t&) override { return true; }
  bool start_object(std::size_t) override {
    ++depth_;
    return true;
  }
  bool end_object() override {
    if (depth_ > 0) --depth_;
    return true;
  }
  bool start_array(std::size_t) override {
    ++depth_;
    return true;
  }
  bool end_array() override {
    if (depth_ > 0) --depth_;
    return true;
  }
  bool key(string_t& val) override {
    if (depth_ == 1) {
      if (!seen_.insert(val).second) {
        dup_key = val;
        return false;
      }
    }
    return true;
  }
  bool parse_error(std::size_t, const std::string&, const json::exception& ex) override {
    parse_err = ex.what();
    return false;
  }

 private:
  int depth_ = 0;
  std::unordered_set<std::string> seen_;
};

bool is_safe_relative_name(std::string_view rel) {
  if (rel.empty() || rel.find('\0') != std::string_view::npos) return false;
  if (rel[0] == '/' || rel[0] == '\\') return false;
  if (rel.size() >= 2 && std::isalpha(static_cast<unsigned char>(rel[0])) && rel[1] == ':') return false;
  size_t pos = 0;
  while (pos < rel.size()) {
    size_t next = rel.find_first_of("/\\", pos);
    const std::string_view comp = next == std::string_view::npos ? rel.substr(pos) : rel.substr(pos, next - pos);
    if (comp.empty() || comp == "." || comp == "..") return false;
    if (next == std::string_view::npos) break;
    pos = next + 1;
    if (pos == rel.size()) return false;  // trailing separator
  }
  return !os::to_path(std::string(rel)).is_absolute();
}

}  // namespace

int safetensors_dtype(std::string_view name) {
  if (name == "BF16") return FLYX_DT_BF16;
  if (name == "F16") return FLYX_DT_F16;
  if (name == "F32") return FLYX_DT_F32;
  if (name == "F64") return FLYX_DT_F64;
  if (name == "I32") return FLYX_DT_I32;
  if (name == "I64") return FLYX_DT_I64;
  if (name == "U8") return FLYX_DT_U8;
  if (name == "F8_E4M3") return FLYX_DT_F8E4M3;
  return -1;
}

std::string shown_name(std::string_view s) {
  if (s.size() <= 120) return std::string(s);
  size_t n = 117;
  while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
  return std::string(s.substr(0, n)) + "...";
}

bool find_duplicate_top_level_key(std::string_view json_text, std::string* dup_key, std::string* parse_err) {
  TopLevelDuplicateDetector sax;
  json::sax_parse(json_text.begin(), json_text.end(), &sax, json::input_format_t::json, /*strict=*/true);
  if (!sax.dup_key.empty()) {
    if (dup_key) *dup_key = std::move(sax.dup_key);
    return true;
  }
  if (!sax.parse_err.empty() && parse_err) *parse_err = std::move(sax.parse_err);
  return false;
}

bool read_bounded_text_file(const fs::path& path, const std::string& label, uint64_t max_bytes, std::string* out,
                            std::string* err) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  const std::streamoff size = f.tellg();
  if (!f || size < 0) return *err = "cannot read " + label, false;
  if (static_cast<uint64_t>(size) > max_bytes) {
    return *err = label + ": " + std::to_string(size) + " bytes, exceeds " + std::to_string(max_bytes) + "-byte limit",
           false;
  }
  f.seekg(0);
  out->assign(static_cast<size_t>(size), '\0');
  if (size > 0 && !f.read(out->data(), size)) return *err = "cannot read " + label, false;
  return true;
}

bool read_bounded_json_file(const fs::path& path, const std::string& label, uint64_t max_bytes, json* out,
                            std::string* err, bool reject_duplicate_top_keys) {
  std::string text;
  if (!read_bounded_text_file(path, label, max_bytes, &text, err)) return false;
  if (!interfaces::json_depth_within(text)) return *err = label + " nested too deeply", false;
  if (reject_duplicate_top_keys) {
    std::string dup, perr;
    if (find_duplicate_top_level_key(text, &dup, &perr))
      return *err = label + ": duplicate key " + shown_name(dup), false;
    if (!perr.empty()) return *err = label + ": " + perr, false;
  }
  try {
    *out = json::parse(text);
  } catch (const std::exception& e) {
    return *err = label + ": " + e.what(), false;
  }
  return true;
}

bool verify_path_contained(const fs::path& root, const fs::path& candidate, const std::string& label,
                           std::string* err) {
  std::error_code ec;
  const fs::path canon_root = fs::canonical(root, ec);
  if (ec) return *err = label + ": cannot resolve directory (" + ec.message() + ")", false;
  const fs::path canon_cand = fs::canonical(candidate, ec);
  if (ec) return *err = label + ": cannot resolve path (" + ec.message() + ")", false;
  if (canon_cand.root_name() != canon_root.root_name())
    return *err = label + ": path escapes model directory", false;
  const fs::path rel = canon_cand.lexically_relative(canon_root);
  if (rel.empty() || rel == "." || *rel.begin() == "..")
    return *err = label + ": path escapes model directory", false;
  return true;
}

bool resolve_safe_dir_file(const fs::path& root, const std::string& dir_label, const std::string& rel_name,
                           const PathAllowFn& allow_path, fs::path* out_path, std::string* err) {
  if (!is_safe_relative_name(rel_name))
    return *err = dir_label + ": unsafe relative path " + shown_name(rel_name), false;
  const fs::path candidate = root / os::to_path(rel_name);
  const std::string cand_str = os::from_path(candidate);
  if (allow_path && !allow_path(cand_str))
    return *err = cand_str + ": path is not allowed by remote path policy", false;
  if (!verify_path_contained(root, candidate, dir_label + ": " + shown_name(rel_name), err)) return false;
  std::error_code ec;
  if (!fs::is_regular_file(candidate, ec))
    return *err = dir_label + ": " + shown_name(rel_name) + " is not a regular file", false;
  *out_path = candidate;
  return true;
}

bool parse_safetensors_header(const uint8_t* data, size_t size, const std::string& label, SafetensorsHeader* out,
                              std::string* err) {
  if (size < 8) return *err = label + ": not a safetensors file", false;
  uint64_t hlen = 0;
  std::memcpy(&hlen, data, 8);
  if (hlen > kSafetensorsHeaderMaxBytes) {
    return *err = label + ": a header of " + std::to_string(hlen) +
                  " bytes, more than a safetensors header holds (16 MiB)",
           false;
  }
  if (hlen > size - 8) return *err = label + ": truncated header", false;
  const std::string_view hdr_sv(reinterpret_cast<const char*>(data + 8), static_cast<size_t>(hlen));
  if (!interfaces::json_depth_within(hdr_sv)) return *err = label + ": header JSON nested too deeply", false;
  std::string dup, perr;
  if (find_duplicate_top_level_key(hdr_sv, &dup, &perr))
    return *err = label + ": duplicate tensor " + shown_name(dup), false;
  if (!perr.empty()) return *err = label + ": " + perr, false;
  try {
    out->entries = json::parse(hdr_sv);
  } catch (const std::exception& e) {
    return *err = label + ": " + e.what(), false;
  }
  if (!out->entries.is_object()) return *err = label + ": header is not a JSON object", false;
  out->data_start = 8 + static_cast<size_t>(hlen);
  out->data_size = size - out->data_start;
  return true;
}

bool read_safetensors_shard(const os::MappedFile& file, const std::string& label, std::vector<SafetensorsEntry>* out,
                            std::string* err, bool reject_overlap) {
  SafetensorsHeader hdr;
  if (!parse_safetensors_header(file.data(), file.size(), label, &hdr, err)) return false;
  const uint8_t* p = file.data();
  out->clear();
  out->reserve(hdr.entries.size());
  for (auto it = hdr.entries.begin(); it != hdr.entries.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    const std::string key_shown = shown_name(it.key());
    const json& r = it.value();
    if (!r.is_object()) return *err = label + ": " + key_shown + ": tensor record is not a JSON object", false;
    const auto dt_it = r.find("dtype");
    const auto sh_it = r.find("shape");
    const auto of_it = r.find("data_offsets");
    if (dt_it == r.end() || !dt_it->is_string() || sh_it == r.end() || !sh_it->is_array() || of_it == r.end() ||
        !of_it->is_array() || of_it->size() != 2) {
      return *err = label + ": " + key_shown + ": malformed safetensors entry", false;
    }
    const int dtype = safetensors_dtype(dt_it->get_ref<const std::string&>());
    if (dtype < 0 || sh_it->size() > 4) {
      return *err = label + ": " + key_shown + ": unsupported dtype or rank", false;
    }
    std::vector<int64_t> shape;
    shape.reserve(sh_it->size());
    for (const json& d : *sh_it) {
      if (!d.is_number_integer()) return *err = label + ": " + key_shown + ": non-integer dimension", false;
      if (d.is_number_unsigned()) {
        const uint64_t u = d.get<uint64_t>();
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
          return *err = label + ": " + key_shown + ": dimension overflow", false;
        shape.push_back(static_cast<int64_t>(u));
      } else {
        const int64_t s = d.get<int64_t>();
        if (s < 0) return *err = label + ": " + key_shown + ": a negative dimension", false;
        shape.push_back(s);
      }
    }
    if (!(*of_it)[0].is_number_unsigned() || !(*of_it)[1].is_number_unsigned()) {
      return *err = label + ": " + key_shown + ": data_offsets must be non-negative integers", false;
    }
    const uint64_t off0 = (*of_it)[0].get<uint64_t>();
    const uint64_t off1 = (*of_it)[1].get<uint64_t>();
    if (off0 > off1 || off1 > hdr.data_size) {
      return *err = label + ": " + key_shown + ": outside the file (truncated download?)", false;
    }
    uint64_t want_bytes = 0;
    if (!plain_tensor_nbytes(dtype, shape, &want_bytes) || off1 - off0 != want_bytes) {
      return *err = label + ": " + key_shown + ": byte size does not match shape and dtype", false;
    }
    SafetensorsEntry entry;
    entry.name = it.key();
    entry.off_begin = off0;
    entry.off_end = off1;
    entry.view.dtype = dtype;
    entry.view.ndim = static_cast<int32_t>(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) entry.view.shape[i] = shape[i];
    entry.view.data = p + hdr.data_start + static_cast<size_t>(off0);
    entry.view.nbytes = off1 - off0;
    entry.view.file = &file;
    entry.view.file_offset = hdr.data_start + off0;
    entry.view.read_at = &read_mapped_at;
    out->push_back(std::move(entry));
  }
  if (reject_overlap && out->size() > 1) {
    struct Span {
      uint64_t begin, end;
      size_t idx;
    };
    std::vector<Span> spans;
    spans.reserve(out->size());
    for (size_t i = 0; i < out->size(); ++i) {
      if ((*out)[i].off_begin < (*out)[i].off_end) spans.push_back({(*out)[i].off_begin, (*out)[i].off_end, i});
    }
    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
      return a.begin != b.begin ? a.begin < b.begin : a.end < b.end;
    });
    for (size_t i = 1; i < spans.size(); ++i) {
      if (spans[i - 1].end > spans[i].begin) {
        return *err = label + ": overlapping tensor data_offsets between " + shown_name((*out)[spans[i - 1].idx].name) +
                      " and " + shown_name((*out)[spans[i].idx].name),
               false;
      }
    }
  }
  return true;
}

}  // namespace flyx::modelfile
