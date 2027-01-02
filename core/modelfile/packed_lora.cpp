// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A LoRA adapter packed in 4 and 8 bits (patch-packed-1): one safetensors file whose tensors are bytes and whose
// metadata says what they are: "shapes" gives each module's [out, in], "scales" the scale of those that have one.  A
// module has a pair of 4-bit tensors (A4, B4), a pair of 8-bit ones (A8, B8), or both, which the engine adds up; each
// is [rank, bytes of a row], a row its scales (BF16, one for every 64 values) and then its codes.
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "core/interfaces/json_depth.h"
#include "core/modelfile/lora_adapter.h"
#include "core/modelfile/readers.h"
#include "core/os/path.h"

namespace flyx::modelfile {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

using os::from_path;
using os::to_path;

// The file's metadata, an empty object where it has none.
const json& metadata(const SafetensorsFile& sf) {
  static const json none = json::object();
  const auto it = sf.header.find("__metadata__");
  return it != sf.header.end() && it->is_object() ? *it : none;
}

// A string of it, empty where there is none.
std::string metadata_text(const SafetensorsFile& sf, const std::string& key) {
  const auto it = metadata(sf).find(key);
  return it != metadata(sf).end() && it->is_string() ? it->get<std::string>() : "";
}

// A JSON object it holds as a string.
json metadata_object(const SafetensorsFile& sf, const std::string& key) {
  const std::string text = metadata_text(sf, key);
  if (!interfaces::json_depth_within(text)) throw std::runtime_error("__metadata__." + key + " nested too deeply");
  json object = json::parse(text, nullptr, /*allow_exceptions=*/false);
  if (!object.is_object()) throw std::runtime_error("__metadata__." + key + " must be a JSON object, as a string");
  return object;
}

bool is_packed_file(const fs::path& file) {
  SafetensorsFile sf;
  std::string why;
  return open_safetensors(from_path(file), &sf, &why) && metadata_text(sf, "format").starts_with("patch-packed-");
}

std::vector<fs::path> packed_files(const fs::path& dir, const PathAllowFn& allow_path) {
  std::vector<fs::path> files;
  std::error_code ec;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
    std::string ext = from_path(it->path().extension());
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    std::error_code not_read;
    if (ext == ".safetensors" && it->is_regular_file(not_read) &&
        (!allow_path || allow_path(from_path(it->path()))) && is_packed_file(it->path()))
      files.push_back(it->path());
  }
  std::sort(files.begin(), files.end());
  return files;
}

// A module's tensors in the file.
struct Packed {
  AdaptedLinear at;
  int64_t in = 0, out = 0;
  double scale = 1.0;
  std::map<std::string, flyx_tensor_view> halves;  // "A4", "B4", "A8", "B8"

  // The rank of its pair of `bits` ("4", "8"); 0: it has none.
  int rank(const std::string& bits) const {
    const auto a = halves.find("A" + bits), b = halves.find("B" + bits);
    if (a == halves.end() && b == halves.end()) return 0;
    if (a == halves.end() || b == halves.end())
      throw std::runtime_error("has " + (b == halves.end() ? a : b)->first + " alone");
    const int64_t ra = a->second.shape[0], rb = b->second.shape[0];
    if (ra != rb)
      throw std::runtime_error(a->first + " rank " + std::to_string(ra) + " != " + b->first + " rank " +
                               std::to_string(rb));
    return int(ra);
  }
};
using Modules = std::map<std::string, Packed>;  // by the name the file gives them

// A module named in "shapes", with its [out, in].
Packed read_module(const std::string& name, const json& shape) {
  Packed m;
  m.at = adapted_linear(name, name);
  if (m.at.expert_stack())
    throw std::runtime_error("routed expert stack adapters are not supported in patch-packed-1");
  if (!shape.is_array() || shape.size() != 2 || !read_bounded_int(shape[0], 1, 1 << 24, &m.out) ||
      !read_bounded_int(shape[1], 1, 1 << 20, &m.in))
    throw std::runtime_error("its entry in __metadata__.shapes must be [out, in]");
  return m;
}

Modules read_modules(const SafetensorsFile& sf) {
  Modules modules;
  std::set<std::string> places;
  const json shapes = metadata_object(sf, "shapes");
  if (shapes.empty()) throw std::runtime_error("__metadata__.shapes names no linear");
  for (auto it = shapes.begin(); it != shapes.end(); ++it) {
    Packed m = reading(shown(it.key()), [&] { return read_module(it.key(), it.value()); });
    if (!places.insert(m.at.place()).second)
      throw std::runtime_error(shown(it.key()) + ": a second " + m.at.place() + " in __metadata__.shapes");
    modules.emplace(it.key(), std::move(m));
  }
  return modules;
}

void read_scales(const SafetensorsFile& sf, Modules* modules) {
  if (metadata(sf).value("scales", json()).is_null()) return;  // every one 1
  const json scales = metadata_object(sf, "scales");
  for (auto it = scales.begin(); it != scales.end(); ++it) {
    const auto m = modules->find(it.key());
    if (m == modules->end())
      throw std::runtime_error(shown(it.key()) + ": a scale of a module missing from __metadata__.shapes");
    if (!it->is_number() || !usable_scale(it->get<double>()))
      throw std::runtime_error(shown(it.key()) + ": its scale must be a finite nonzero float");
    m->second.scale = it->get<double>();
  }
}

// A tensor of the file, "<module>.A4": added to its module's.
void read_half(const SafetensorsFile& sf, const std::string& name, const json& entry, Modules* modules) {
  const size_t dot = std::min(name.rfind('.'), name.size());
  const std::string half = name.substr(std::min(dot + 1, name.size()));
  if (half != "A4" && half != "B4" && half != "A8" && half != "B8")
    throw std::runtime_error("expected <module>. and A4, B4, A8 or B8");
  const auto m = modules->find(name.substr(0, dot));
  if (m == modules->end()) throw std::runtime_error("its module is missing from __metadata__.shapes");
  if (dtype_name(entry) != "U8") throw std::runtime_error("packed tensor dtype must be U8");
  const std::vector<int64_t> shape = tensor_shape(entry);
  if (shape.size() != 2 || shape[0] < 1 || shape[0] > kMaxLoraRank)
    throw std::runtime_error("shape " + shown(shape) + " must be [1..4096, row_bytes]");
  const int dtype = half[1] == '4' ? FLYX_DT_LORA_Q4_64 : FLYX_DT_LORA_Q8_64;
  const int64_t values = half[0] == 'A' ? m->second.in : m->second.out;
  const int64_t row_bytes = flyx_lora_packed_row_bytes(dtype, values);
  if (shape[1] != row_bytes)
    throw std::runtime_error("byte width " + std::to_string(shape[1]) + ", expected " + std::to_string(row_bytes) +
                             " for " + std::to_string(values) + " values");
  flyx_tensor_view v{};
  std::string why;
  if (!fill_safetensors_view(sf, entry, dtype, {shape[0], values}, &v, &why)) throw std::runtime_error(why);
  m->second.halves.emplace(half, v);
}

// Adds a module's tensors to the companion: the 4-bit pair as lora_a and lora_b with the 8-bit one beside it as
// lora_a8 and lora_b8, or the only pair as lora_a and lora_b.
AdaptedLinears::Module add_module(const Packed& m, ModelFile::Contents* out) {
  const int r4 = m.rank("4"), r8 = m.rank("8");
  if (r4 + r8 < 1 || r4 + r8 > kMaxLoraRank)
    throw std::runtime_error("combined rank " + std::to_string(r4 + r8) + " must be in 1..4096");
  const auto add_pair = [&](const std::string& bits, const std::string& suffix) {
    out->add("target." + m.at.place() + ".lora_a" + suffix, m.halves.at("A" + bits));
    out->add("target." + m.at.place() + ".lora_b" + suffix, m.halves.at("B" + bits));
  };
  add_pair(r4 ? "4" : "8", "");
  if (r4 && r8) add_pair("8", "8");
  return {r4 ? r4 : r8, r4 ? r8 : 0, m.scale};
}

void read_packed_file(const SafetensorsFile& sf, const std::string& file_name, ModelFile::Contents* out) {
  for (const auto& [key, value] : {std::pair{"format", "patch-packed-1"}, std::pair{"block", "64"}})
    if (const std::string is = metadata_text(sf, key); is != value)
      throw std::runtime_error(std::string(key) + " \"" + shown(is) + "\" is not supported (expected \"" + value +
                               "\")");
  Modules modules = read_modules(sf);
  read_scales(sf, &modules);
  for (auto it = sf.header.begin(); it != sf.header.end(); ++it)
    if (it.key() != "__metadata__")
      reading(shown(it.key()), [&] { read_half(sf, it.key(), it.value(), &modules); });
  *out = {};
  AdaptedLinears linears;
  for (const auto& [name, m] : modules)
    linears.add(m.at, reading(shown(name), [&, &m = m] { return add_module(m, out); }));
  out->name_tensors();
  linears.describe({{"rank", 0}, {"scale", 1.0}, {"alpha", 1.0}, {"rslora", false}, {"packed", true}}, /*each=*/true,
                   {{"lora", file_name}}, out);
}

}  // namespace

bool is_packed_lora(const std::string& path, const PathAllowFn& allow_path) {
  if (allow_path && !allow_path(path)) return false;
  std::error_code ec;
  if (fs::is_directory(to_path(path), ec))
    return !is_peft_dir(path) && !packed_files(to_path(path), allow_path).empty();
  return fs::is_regular_file(to_path(path), ec) && is_packed_file(to_path(path));
}

bool read_packed_lora(const std::string& path, std::vector<std::unique_ptr<os::MappedFile>>* maps,
                      ModelFile::Contents* out, std::string* err, const PathAllowFn& allow_path) {
  if (!require_allowed_path(allow_path, path, err)) return false;
  fs::path file = to_path(path);
  std::error_code ec;
  if (fs::is_directory(file, ec)) {
    const std::vector<fs::path> files = packed_files(file, allow_path);
    if (files.size() != 1)
      return *err = path + ": directory contains " + std::to_string(files.size()) +
                    " patch-packed-1 .safetensors files; pass one file path directly",
             false;
    file = files[0];
  }
  SafetensorsFile sf;
  if (!open_safetensors(from_path(file), &sf, err)) return false;
  try {
    read_packed_file(sf, from_path(file.filename()), out);
  } catch (const std::exception& e) {
    return *err = from_path(file) + ": " + e.what(), false;
  }
  maps->push_back(std::move(sf.map));
  return true;
}

}  // namespace flyx::modelfile
