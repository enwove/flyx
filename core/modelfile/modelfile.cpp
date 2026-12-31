// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/modelfile/modelfile.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#include "core/interfaces/json_depth.h"
#include "core/modelfile/readers.h"
#include "core/os/path.h"

namespace flyx {

namespace modelfile {

void bind_file_reads(flyx_tensor_view* v, const os::MappedFile* file, uint64_t file_offset) {
  v->file = file;
  v->file_offset = file_offset;
  v->read_at = [](const void* f, uint64_t at, void* dst, size_t bytes) {
    return static_cast<const os::MappedFile*>(f)->read_direct(at, dst, bytes) ? 0 : -1;
  };
  // Only where the pages are read with many in flight (os::DirectFile::batch_reads_in_flight): elsewhere a batch
  // would read one page after another, slower than a reader pool's concurrent read_at calls.
  if (!os::DirectFile::batch_reads_in_flight()) {
    v->read_batch = nullptr;
    return;
  }
  v->read_batch = [](const void* f, const flyx_page_read* reqs, size_t count) {
    if (count == 0) return 0;
    if (!reqs) return -1;
    thread_local std::vector<os::DirectFile::PageRead> pages;
    pages.resize(count);
    for (size_t i = 0; i < count; ++i) pages[i] = {reqs[i].offset, reqs[i].dst, reqs[i].bytes};
    return static_cast<const os::MappedFile*>(f)->read_direct_batch(pages.data(), count) ? 0 : -1;
  };
}

bool is_config_dir(const std::string& path, const char* config_file, const PathAllowFn& allow_path) {
  namespace fs = std::filesystem;
  const fs::path root = os::to_path(path);
  const fs::path cfg = root / config_file;
  if (allow_path && (!allow_path(path) || !allow_path(os::from_path(cfg)))) return false;
  std::error_code ec;
  return fs::is_directory(root, ec) && fs::is_regular_file(cfg, ec);
}

bool read_bounded_text_file(const std::filesystem::path& file, uint64_t max_bytes, const std::string& what,
                            const std::string& limit_desc, std::string* out, std::string* err) {
  std::ifstream f(file, std::ios::binary | std::ios::ate);
  const std::streamoff fsz = f.tellg();
  if (!f || fsz < 0) return *err = "cannot read " + what, false;
  if (uint64_t(fsz) > max_bytes)
    return *err = what + ": " + std::to_string(fsz) + " bytes, " + limit_desc, false;
  f.seekg(0);
  out->assign(size_t(fsz), '\0');
  if (fsz > 0 && !f.read(out->data(), fsz)) return *err = "cannot read " + what, false;
  return true;
}

bool read_bounded_json_file(const std::filesystem::path& file, uint64_t max_bytes, const std::string& what,
                            const std::string& limit_desc, nlohmann::json* out, std::string* err) {
  std::string text;
  if (!read_bounded_text_file(file, max_bytes, what, limit_desc, &text, err)) return false;
  if (!interfaces::json_depth_within(text)) return *err = what + " nested too deeply", false;
  try {
    *out = nlohmann::json::parse(text);
  } catch (const std::exception& e) {
    return *err = e.what(), false;
  }
  return true;
}

bool open_safetensors(const std::string& path, SafetensorsFile* out, std::string* err) {
  auto map = std::make_unique<os::MappedFile>();
  if (!map->open(path, err)) return false;
  const uint8_t* p = map->data();
  const size_t size = map->size();
  if (size < 8) return *err = path + ": not a safetensors file", false;
  uint64_t hlen = 0;
  std::memcpy(&hlen, p, 8);
  // Bounded before it is parsed, as the Hub's read of it is (hub::safetensors_header).
  if (hlen > kSafetensorsHeaderMaxBytes)
    return *err = path + ": a header of " + std::to_string(hlen) + " bytes, more than a safetensors header holds (16 MiB)",
           false;
  if (hlen > size - 8) return *err = path + ": truncated header", false;
  const std::string_view hdr(reinterpret_cast<const char*>(p + 8), size_t(hlen));
  if (!interfaces::json_depth_within(hdr)) return *err = path + ": header JSON nested too deeply", false;
  try {
    out->header = nlohmann::json::parse(hdr);
  } catch (const std::exception& e) {
    return *err = path + ": " + e.what(), false;
  }
  if (!out->header.is_object()) return *err = path + ": header is not a JSON object", false;
  out->data_start = 8 + size_t(hlen);
  out->data_size = size - out->data_start;
  out->map = std::move(map);
  return true;
}

bool read_safetensors_shape(const nlohmann::json& entry, std::vector<int64_t>* out, std::string* err) {
  out->clear();
  if (!entry.is_object()) return *err = "tensor entry is not a JSON object", false;
  const auto it = entry.find("shape");
  if (it == entry.end() || !it->is_array()) return *err = "shape must be a list of integers", false;
  out->reserve(it->size());
  for (const auto& d : *it) {
    if (!d.is_number_integer()) return *err = "shape must be a list of integers", false;
    if (d.is_number_unsigned() && d.get<uint64_t>() > uint64_t(INT64_MAX))
      return *err = "shape dimension out of range", false;
    out->push_back(d.get<int64_t>());
  }
  return true;
}

bool fill_safetensors_view(const SafetensorsFile& sf, const nlohmann::json& entry, int dtype,
                           const std::vector<int64_t>& shape, flyx_tensor_view* out, std::string* err) {
  if (!entry.is_object()) return *err = "tensor entry is not a JSON object", false;
  const auto off_it = entry.find("data_offsets");
  if (off_it == entry.end() || !off_it->is_array() || off_it->size() != 2)
    return *err = "data_offsets must be two non-negative integers", false;
  uint64_t offsets[2];
  for (size_t i = 0; i < 2; ++i) {
    const auto& el = (*off_it)[i];
    if (el.is_number_unsigned()) {
      offsets[i] = el.get<uint64_t>();
    } else if (el.is_number_integer() && el.get<int64_t>() >= 0) {
      offsets[i] = uint64_t(el.get<int64_t>());
    } else {
      return *err = "data_offsets must be two non-negative integers", false;
    }
  }
  if (dtype < 0 || shape.size() > 4 || offsets[0] > offsets[1] || offsets[1] > sf.data_size)
    return *err = "unsupported dtype or rank, or outside the file (truncated download?)", false;
  flyx_tensor_view v{};
  v.dtype = dtype;
  v.ndim = int32_t(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] < 0) return *err = "a negative dimension", false;
    v.shape[i] = shape[i];
  }
  uint64_t want = 0;
  if (!plain_tensor_nbytes(v.dtype, shape, &want) || offsets[1] - offsets[0] != want)
    return *err = "byte size does not match shape and dtype", false;
  v.data = sf.map->data() + sf.data_start + offsets[0];
  v.nbytes = offsets[1] - offsets[0];
  *out = v;
  return true;
}

}  // namespace modelfile

namespace {

bool read(std::vector<std::unique_ptr<os::MappedFile>>* maps, const std::string& path, ModelFile::Contents* c,
          std::string* err, bool need_tokenizer, const PathAllowFn& allow_path,
          std::vector<modelfile::Bundled>* bundled = nullptr, const std::vector<std::string>& shards = {}) {
  if (!modelfile::require_allowed_path(allow_path, path, err)) return false;
  maps->clear();
  maps->push_back(std::make_unique<os::MappedFile>());
  os::MappedFile* first = maps->back().get();
  if (!first->open(path, err)) return false;
  *c = {};
  if (modelfile::is_flyx(first->data(), first->size())) {
    if (!shards.empty()) return *err = path + ": files beside a model (--shard) go with a GGUF model", false;
    return modelfile::read_flyx(*first, path, c, err, bundled);
  }
  if (modelfile::is_gguf(first->data(), first->size()))
    return modelfile::read_gguf(maps, path, c, err, need_tokenizer, allow_path, shards);
  *err = path + ": not a model file this build reads (.flyx or .gguf)";
  return false;
}

}  // namespace

std::string drafter_source_kind(const std::string& path, const PathAllowFn& allow_path) {
  if (allow_path && !allow_path(path)) return "";
  return modelfile::is_drafter_dir(path, allow_path) ? modelfile::drafter_dir_kind(path, allow_path)
                                                     : modelfile::flyx_draft_kind(path);
}

bool holds_drafter_alone(const std::string& path, const PathAllowFn& allow_path) {
  if (allow_path && !allow_path(path)) return false;
  if (modelfile::is_drafter_dir(path, allow_path)) return true;
  // The header is the file's word: a key of another type than expected is read as absent, never thrown on.
  nlohmann::json h;
  if (modelfile::peek_flyx_header(path, &h)) {
    const auto kind = h.find("kind");
    return kind != h.end() && kind->is_string() && kind->get_ref<const std::string&>() == "drafter";
  }
  const GgufPeek g = gguf_peek(path, allow_path);
  return g.valid && g.arch == "dflash";  // a block drafter's GGUF (DFlash2, DSpark), as file_type refuses it
}

bool ModelFile::open(const std::string& path, std::string* err, const PathAllowFn& allow_path,
                     const std::vector<std::string>& shards) {
  companions_.clear();
  maps_.clear();
  bundled_ = 0;
  if (!modelfile::require_allowed_path(allow_path, path, err)) return false;
  if (holds_drafter_alone(path, allow_path))
    return *err = path + " holds a drafter alone, not a model: give it beside the model (--drafter-file)", false;
  std::vector<modelfile::Bundled> bundled;
  if (!read(&maps_, path, &c_, err, /*need_tokenizer=*/true, allow_path, &bundled, shards)) return false;
  if (c_.header.is_object()) c_.header.erase("companions");  // add() lists them; what a file put there is not one
  for (auto& b : bundled) {  // in this file's mapping: the companions own no mapping of their own
    auto more = std::make_unique<Companion>();
    more->role = b.role;
    more->c = std::move(b.c);
    c_.header["companions"].push_back(more->c.header);
    companions_.push_back(std::move(more));
  }
  bundled_ = int(companions_.size());
  return true;
}

bool ModelFile::add(const std::string& path, std::string* err, const PathAllowFn& allow_path) {
  return add(path, err, allow_path, CompanionRole::Any);
}

bool ModelFile::add(const std::string& path, std::string* err, const PathAllowFn& allow_path, CompanionRole role) {
  if (!modelfile::require_allowed_path(allow_path, path, err)) return false;
  auto more = std::make_unique<Companion>();
  if (modelfile::is_peft_dir(path, allow_path)) {  // before is_drafter_dir: some adapter directories carry a config.json too
    if (role == CompanionRole::Drafter || role == CompanionRole::Projector)
      return *err = path + ": LoRA adapter requires --lora", false;
    if (!modelfile::read_peft_dir(path, &more->maps, &more->c, err, allow_path)) return false;
  } else if (modelfile::is_packed_lora(path, allow_path)) {
    if (role == CompanionRole::Drafter || role == CompanionRole::Projector)
      return *err = path + ": LoRA adapter requires --lora", false;
    if (!modelfile::read_packed_lora(path, &more->maps, &more->c, err, allow_path)) return false;
  } else if (modelfile::is_drafter_dir(path, allow_path)) {
    if (!modelfile::read_drafter_dir(path, &more->maps, &more->c, err, allow_path)) return false;
  } else {
    if (!read(&more->maps, path, &more->c, err, /*need_tokenizer=*/false, allow_path)) return false;
  }
  const auto kind = more->c.header.find("kind");
  const bool lora = kind != more->c.header.end() && *kind == "lora";
  if (role == CompanionRole::Lora && !lora) return *err = path + ": not a LoRA adapter", false;
  if (lora && (role == CompanionRole::Drafter || role == CompanionRole::Projector))
    return *err = path + ": LoRA adapter requires --lora", false;
  // A vision projector (mmproj: every architecture's is a "clip" GGUF) only as one, never as a drafter: the models find
  // a projector by what it holds, so a file in the other's place would open and be packed under the wrong role.
  const bool projector = more->c.header.is_object() && more->c.header.value("arch", "") == "clip";
  if (role == CompanionRole::Drafter && projector) return *err = path + ": a vision projector, not a drafter", false;
  if (role == CompanionRole::Projector && !projector) return *err = path + ": not a vision projector", false;
  more->role = lora ? CompanionRole::Lora : role;
  c_.header["companions"].push_back(more->c.header);
  companions_.push_back(std::move(more));
  return true;
}

void ModelFile::remove_last_companion() {
  c_.header.at("companions").erase(companions_.size() - 1);
  companions_.pop_back();
}

const flyx_tensor_view* ModelFile::tensor(const std::string& name) const {
  const Contents* c = &c_;
  std::string_view key = name;
  if (key.compare(0, std::char_traits<char>::length(kCompanion), kCompanion) == 0) {  // "companion/<i>/<name>"
    key.remove_prefix(std::char_traits<char>::length(kCompanion));
    const size_t slash = key.find('/');
    if (slash == std::string_view::npos || slash == 0 || slash > 6) return nullptr;
    int i = 0;
    for (char ch : key.substr(0, slash)) {
      if (ch < '0' || ch > '9') return nullptr;
      i = 10 * i + (ch - '0');
    }
    if (i >= companions()) return nullptr;
    c = &companions_[size_t(i)]->c;
    key.remove_prefix(slash + 1);
  }
  auto it = c->index.find(std::string(key));
  return it == c->index.end() ? nullptr : &c->tensors[it->second];
}

std::string_view ModelFile::blob(const std::string& name) const {
  auto it = c_.blobs.find(name);
  return it == c_.blobs.end() ? std::string_view() : it->second;
}

std::vector<std::string> ModelFile::own_paths() const {
  std::vector<std::string> out;
  for (const auto& m : maps_) out.push_back(m->path());
  return out;
}

std::vector<const os::MappedFile*> ModelFile::mapped_files() const {
  std::vector<const os::MappedFile*> out;
  for (const auto& m : maps_) out.push_back(m.get());
  for (const auto& c : companions_)
    for (const auto& m : c->maps) out.push_back(m.get());
  return out;
}

uint64_t ModelFile::bytes() const {
  uint64_t n = 0;
  for (const auto& m : maps_) n += m->size();
  for (const auto& c : companions_)
    for (const auto& m : c->maps) n += m->size();
  return n;
}

void ModelFile::read_ahead(const std::atomic<bool>& stop) const {
  constexpr size_t kPiece = size_t(64) << 20;
  auto ahead = [&](const os::MappedFile& m) {
    for (size_t o = 0; o < m.size() && !stop; o += kPiece) m.read_ahead(o, kPiece);
  };
  for (const auto& m : maps_) ahead(*m);
  for (const auto& c : companions_)
    for (const auto& m : c->maps) ahead(*m);
}

std::vector<int32_t> ModelFile::eos_ids() const {
  std::vector<int32_t> out;
  if (c_.header.is_object() && c_.header.contains("generation") && c_.header["generation"].is_object()) {
    const auto& g = c_.header["generation"];
    if (g.contains("eos_ids") && g["eos_ids"].is_array()) {
      for (const auto& id : g["eos_ids"])
        if (id.is_number_integer()) out.push_back(id.get<int32_t>());
    }
  }
  return out;
}

int ModelFile::max_new_tokens() const {
  if (!c_.header.is_object() || !c_.header.contains("generation") || !c_.header["generation"].is_object()) return 0;
  const auto& g = c_.header["generation"];
  const auto it = g.find("max_new_tokens");
  if (it == g.end() || !it->is_number_integer()) return 0;
  const int64_t n = it->get<int64_t>();
  return n > 0 && n <= INT32_MAX ? static_cast<int>(n) : 0;
}

PackedPeek packed_peek(const std::string& path, const PathAllowFn& allow_path) {
  PackedPeek out;
  if (allow_path && !allow_path(path)) return out;
  nlohmann::json h;
  if (!modelfile::peek_flyx_header(path, &h) || !h.contains("gguf") || !h["gguf"].is_object()) return out;
  // A packed file's header requires the "gguf" part (format 2, read_flyx): a "gguf" key alone makes none.
  const auto requires_ = h.find("requires");
  if (requires_ == h.end() || !requires_->is_array() ||
      std::find(requires_->begin(), requires_->end(), nlohmann::json("gguf")) == requires_->end())
    return out;
  // A string or object field of a header object, empty when it is absent or of another type.
  auto str = [](const nlohmann::json& o, const char* k) {
    const auto it = o.find(k);
    return it != o.end() && it->is_string() ? it->get<std::string>() : std::string();
  };
  auto obj = [](const nlohmann::json& o, const char* k) -> const nlohmann::json& {
    static const nlohmann::json none = nlohmann::json::object();
    const auto it = o.find(k);
    return it != o.end() && it->is_object() ? *it : none;
  };
  // A GGUF header's MTP layers (<arch>.nextn_predict_layers), 0 when it says none.
  auto mtp_layers = [&](const nlohmann::json& one) {
    const auto& g = obj(one, "gguf");
    const auto it = g.find(str(one, "arch") + ".nextn_predict_layers");
    return it != g.end() && it->is_number_integer() ? it->get<int64_t>() : 0;
  };
  out.packed = true;
  if (mtp_layers(h) > 0) out.drafters.push_back("mtp");
  const auto bundled = h.find("bundled");
  if (bundled == h.end() || !bundled->is_array()) return out;
  for (const auto& b : *bundled) {
    if (!b.is_object()) continue;
    const std::string role = str(b, "role");
    out.projector = out.projector || role == "projector";
    if (role != "drafter") continue;
    const auto& bh = obj(b, "header");
    // A drafter's own config names it as --drafter does (Gemma 4's assistant: "mtp", its header's draft kind
    // "gemma4_mtp"; the block drafters by their kinds).
    const std::string word = modelfile::config_drafter_kind(obj(b, "directory_config"));
    std::string kind;
    if (str(bh, "arch") == "dflash") {  // llama.cpp's: a Markov head is DSpark's
      const auto& g = obj(bh, "gguf");
      const auto markov = g.find("dflash.has_markov_context");
      kind = markov != g.end() && markov->is_boolean() && markov->get<bool>() ? "dspark" : "dflash2";
    } else if (mtp_layers(bh) > 0) {
      kind = "mtp";
    } else if (!word.empty()) {
      kind = word;
    } else if (!obj(bh, "draft").empty()) {
      kind = str(obj(bh, "draft"), "kind");
    }
    out.drafters.push_back(kind);
  }
  return out;
}

ModelOrigin model_origin(const std::string& path, const PathAllowFn& allow_path) {
  ModelOrigin out;
  if (allow_path && !allow_path(path)) return out;
  if (const GgufPeek p = gguf_peek(path, allow_path); p.valid) return out.base_models = p.base_models, out;
  nlohmann::json h;
  if (!modelfile::peek_flyx_header(path, &h) || !h.contains("source") || !h["source"].is_object()) return out;
  const nlohmann::json& src = h["source"];
  if (src.contains("repo") && src["repo"].is_string()) out.repo = src["repo"].get<std::string>();
  if (src.contains("base_models") && src["base_models"].is_array())
    for (const auto& r : src["base_models"])
      if (r.is_string()) out.base_models.push_back(r.get<std::string>());
  return out;
}

}  // namespace flyx
