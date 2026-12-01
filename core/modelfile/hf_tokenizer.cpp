// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/modelfile/hf_tokenizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/interfaces/json_depth.h"
#include "core/modelfile/readers.h"
#include "core/modelfile/safetensors.h"
#include "core/os/path.h"

namespace flyx::modelfile {

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

using os::from_path;

// Exact pre-tokenizer split expressions implemented by core/tokenizer/tokenizer.cpp.
constexpr std::string_view kQwen35Split =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr std::string_view kQwen2Split =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr std::string_view kLlama3Split =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr std::string_view kMiniCpm5Numbers = R"(\p{N}{1,3})";
constexpr std::string_view kMiniCpm5Split =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr std::string_view kGpt4oSplit =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

constexpr std::array<int16_t, 324> make_gpt2_byte_table() {
  std::array<int16_t, 324> table{};
  for (int16_t& v : table) v = -1;
  int extra = 256;
  for (int b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
    table[static_cast<size_t>(printable ? b : extra++)] = static_cast<int16_t>(b);
  }
  return table;
}

constexpr std::array<int16_t, 324> kGpt2ByteTable = make_gpt2_byte_table();

bool decode_gpt2_token(std::string_view encoded, std::vector<uint8_t>* out) {
  const auto* p = reinterpret_cast<const uint8_t*>(encoded.data());
  const size_t n = encoded.size();
  for (size_t i = 0; i < n;) {
    const uint8_t c0 = p[i];
    int cp = -1;
    if (c0 < 0x80) {
      cp = c0;
      ++i;
    } else if ((c0 & 0xE0) == 0xC0 && i + 1 < n) {
      const uint8_t c1 = p[i + 1];
      if ((c1 & 0xC0) != 0x80) return false;
      cp = ((c0 & 0x1F) << 6) | (c1 & 0x3F);
      if (cp < 0x80) return false;
      i += 2;
    } else {
      return false;
    }
    if (cp < 0 || cp >= static_cast<int>(kGpt2ByteTable.size()) || kGpt2ByteTable[static_cast<size_t>(cp)] < 0)
      return false;
    out->push_back(static_cast<uint8_t>(kGpt2ByteTable[static_cast<size_t>(cp)]));
  }
  return true;
}

void write_u32(uint8_t* dst, uint32_t v) { std::memcpy(dst, &v, 4); }

void add_blob(ModelFile::Contents* out, const std::string& name, std::string_view data) {
  auto& buf = out->owned[name];
  buf.assign(reinterpret_cast<const uint8_t*>(data.data()), reinterpret_cast<const uint8_t*>(data.data() + data.size()));
  out->blobs[name] = std::string_view(reinterpret_cast<const char*>(buf.data()), buf.size());
}

bool parse_normalizer(const json& tj, std::string* out_norm, std::string* err) {
  const auto it = tj.find("normalizer");
  if (it == tj.end() || it->is_null()) {
    *out_norm = "none";
    return true;
  }
  if (!it->is_object()) return *err = "tokenizer.json: normalizer must be null or an object", false;
  const std::string type = it->contains("type") && (*it)["type"].is_string() ? (*it)["type"].get<std::string>() : "";
  if (type == "NFC") {
    *out_norm = "nfc";
    return true;
  }
  if (type == "Sequence") {
    const auto ns = it->find("normalizers");
    if (ns != it->end() && ns->is_array()) {
      if (ns->empty()) {
        *out_norm = "none";
        return true;
      }
      if (ns->size() == 1 && (*ns)[0].is_object() && (*ns)[0].value("type", "") == "NFC") {
        *out_norm = "nfc";
        return true;
      }
    }
  }
  return *err = "tokenizer.json: unsupported normalizer '" + shown_name(type) + "' (supported: null, NFC)", false;
}

bool parse_split_regex(const json& step, std::string* regex, std::string* err) {
  if (!step.is_object()) return *err = "tokenizer.json: pre_tokenizer step is not an object", false;
  const std::string type = step.contains("type") && step["type"].is_string() ? step["type"].get<std::string>() : "";
  const std::string behavior =
      step.contains("behavior") && step["behavior"].is_string() ? step["behavior"].get<std::string>() : "";
  const bool invert = step.contains("invert") && step["invert"].is_boolean() && step["invert"].get<bool>();
  if (type != "Split" || behavior != "Isolated" || invert) {
    return *err = "tokenizer.json: unsupported pre_tokenizer step '" + shown_name(type) + "'", false;
  }
  const auto pat = step.find("pattern");
  if (pat == step.end() || !pat->is_object() || !pat->contains("Regex") || !(*pat)["Regex"].is_string()) {
    return *err = "tokenizer.json: Split pre_tokenizer step requires pattern.Regex string", false;
  }
  *regex = (*pat)["Regex"].get<std::string>();
  return true;
}

bool parse_pretokenizer(const json& tj, std::string* out_pre, std::string* err) {
  const auto it = tj.find("pre_tokenizer");
  if (it == tj.end() || !it->is_object()) return *err = "tokenizer.json: missing pre_tokenizer object", false;
  const std::string type = it->contains("type") && (*it)["type"].is_string() ? (*it)["type"].get<std::string>() : "";
  if (type != "Sequence" || !it->contains("pretokenizers") || !(*it)["pretokenizers"].is_array() ||
      (*it)["pretokenizers"].size() < 2) {
    return *err = "tokenizer.json: unsupported pre_tokenizer '" + shown_name(type) +
                  "' (expected Sequence ending with ByteLevel)",
           false;
  }
  const json& seq = (*it)["pretokenizers"];
  const json& bl = seq.back();
  if (!bl.is_object() || bl.value("type", "") != "ByteLevel" ||
      (bl.contains("add_prefix_space") && bl["add_prefix_space"].is_boolean() && bl["add_prefix_space"].get<bool>()) ||
      (bl.contains("use_regex") && bl["use_regex"].is_boolean() && bl["use_regex"].get<bool>())) {
    return *err = "tokenizer.json: unsupported ByteLevel pre_tokenizer step (add_prefix_space and use_regex must be false)",
           false;
  }
  std::vector<std::string> splits;
  splits.reserve(seq.size() - 1);
  for (size_t i = 0; i + 1 < seq.size(); ++i) {
    std::string rx;
    if (!parse_split_regex(seq[i], &rx, err)) return false;
    splits.push_back(std::move(rx));
  }
  if (splits.size() == 1) {
    if (splits[0] == kQwen35Split) return *out_pre = "qwen35", true;
    if (splits[0] == kQwen2Split) return *out_pre = "qwen2", true;
    if (splits[0] == kLlama3Split) return *out_pre = "llama3", true;
    if (splits[0] == kGpt4oSplit) return *out_pre = "gpt-4o", true;
  } else if (splits.size() == 2 && splits[0] == kMiniCpm5Numbers && splits[1] == kMiniCpm5Split) {
    return *out_pre = "minicpm5", true;
  }
  return *err = "tokenizer.json: unsupported pre_tokenizer split regex (supported: qwen35, qwen2, llama3, minicpm5, gpt-4o)",
         false;
}

bool parse_post_processor(const json& tj, std::vector<int32_t>* prefix_ids, std::string* err) {
  prefix_ids->clear();
  const auto it = tj.find("post_processor");
  if (it == tj.end() || it->is_null()) return true;
  if (!it->is_object()) return *err = "tokenizer.json: post_processor must be null or an object", false;

  std::vector<const json*> steps;
  if (it->value("type", "") == "Sequence") {
    const auto ps = it->find("processors");
    if (ps == it->end() || !ps->is_array())
      return *err = "tokenizer.json: Sequence post_processor missing processors array", false;
    for (const json& p : *ps) steps.push_back(&p);
  } else {
    steps.push_back(&*it);
  }

  const json* tmpl = nullptr;
  for (const json* s : steps) {
    if (!s->is_object()) return *err = "tokenizer.json: post_processor entry is not an object", false;
    const std::string type = s->contains("type") && (*s)["type"].is_string() ? (*s)["type"].get<std::string>() : "";
    if (type == "ByteLevel") continue;
    if (type != "TemplateProcessing" || tmpl != nullptr) {
      return *err = "tokenizer.json: unsupported post_processor '" + shown_name(type) + "'", false;
    }
    tmpl = s;
  }
  if (!tmpl) return true;

  const auto single_it = tmpl->find("single");
  const auto spec_it = tmpl->find("special_tokens");
  if (single_it == tmpl->end() || !single_it->is_array() || single_it->empty() || spec_it == tmpl->end() ||
      !spec_it->is_object()) {
    return *err = "tokenizer.json: malformed TemplateProcessing post_processor", false;
  }
  const json& single = *single_it;
  const json& specials = *spec_it;
  const json& last = single.back();
  if (!last.is_object() || !last.contains("Sequence") || !last["Sequence"].is_object() ||
      last["Sequence"].value("id", "") != "A") {
    return *err = "tokenizer.json: unsupported post_processor (only prefix special tokens before sequence A are supported)",
           false;
  }
  for (size_t i = 0; i + 1 < single.size(); ++i) {
    const json& piece = single[i];
    if (!piece.is_object() || !piece.contains("SpecialToken") || !piece["SpecialToken"].is_object() ||
        !piece["SpecialToken"].contains("id") || !piece["SpecialToken"]["id"].is_string()) {
      return *err = "tokenizer.json: unsupported TemplateProcessing piece before sequence A", false;
    }
    const std::string name = piece["SpecialToken"]["id"].get<std::string>();
    const auto sp = specials.find(name);
    if (sp == specials.end() || !sp->is_object() || !sp->contains("ids") || !(*sp)["ids"].is_array()) {
      return *err = "tokenizer.json: TemplateProcessing references unknown special token '" + shown_name(name) + "'",
             false;
    }
    for (const json& id_val : (*sp)["ids"]) {
      if (!id_val.is_number_integer()) return *err = "tokenizer.json: non-integer post_processor token id", false;
      const int64_t id = id_val.get<int64_t>();
      if (id < 0 || id > INT32_MAX) return *err = "tokenizer.json: post_processor token id out of range", false;
      prefix_ids->push_back(static_cast<int32_t>(id));
    }
  }
  return true;
}

bool read_optional_dir_json(const fs::path& root, const std::string& dir, const char* filename,
                            const PathAllowFn& allow_path, json* out, bool* present, std::string* err) {
  *present = false;
  const fs::path p = root / filename;
  const std::string ps = from_path(p);
  if (allow_path && !allow_path(ps))
    return *err = ps + ": path is not allowed by remote path policy", false;
  std::error_code ec;
  if (!fs::exists(p, ec)) return true;
  if (!verify_path_contained(root, p, dir + ": " + filename, err)) return false;
  if (!fs::is_regular_file(p, ec)) return *err = dir + ": " + filename + " is not a regular file", false;
  if (!read_bounded_json_file(p, dir + ": " + filename, interfaces::kMaxConfigBytes, out, err)) return false;
  if (!out->is_object()) return *err = dir + ": " + filename + " is not a JSON object", false;
  *present = true;
  return true;
}

bool read_optional_dir_text(const fs::path& root, const std::string& dir, const char* filename,
                            const PathAllowFn& allow_path, std::string* out, bool* present, std::string* err) {
  *present = false;
  const fs::path p = root / filename;
  const std::string ps = from_path(p);
  if (allow_path && !allow_path(ps))
    return *err = ps + ": path is not allowed by remote path policy", false;
  std::error_code ec;
  if (!fs::exists(p, ec)) return true;
  if (!verify_path_contained(root, p, dir + ": " + filename, err)) return false;
  if (!fs::is_regular_file(p, ec)) return *err = dir + ": " + filename + " is not a regular file", false;
  if (!read_bounded_text_file(p, dir + ": " + filename, interfaces::kMaxConfigBytes, out, err)) return false;
  *present = true;
  return true;
}

void collect_eos_ids(const json& obj, std::set<int32_t>* ids, int32_t n_tokens) {
  if (!obj.is_object()) return;
  const auto it = obj.find("eos_token_id");
  if (it == obj.end() || it->is_null()) return;
  auto push_one = [&](const json& v) {
    if (!v.is_number_integer()) return;
    const int64_t id = v.get<int64_t>();
    if (id >= 0 && id < n_tokens) ids->insert(static_cast<int32_t>(id));
  };
  if (it->is_array()) {
    for (const json& v : *it) push_one(v);
  } else {
    push_one(*it);
  }
}

json generation_sampling_from(const json& gen_cfg) {
  static constexpr const char* kKeys[] = {"temperature",       "top_p",       "top_k",
                                          "do_sample",         "presence_penalty", "frequency_penalty",
                                          "min_p",             "repetition_penalty", "typical_p"};
  json result = json::object();
  if (!gen_cfg.is_object()) return result;
  for (const char* key : kKeys) {
    const auto it = gen_cfg.find(key);
    if (it == gen_cfg.end()) continue;
    if (it->is_boolean() || it->is_number_integer()) {
      result[key] = *it;
    } else if (it->is_number_float()) {
      const double v = it->get<double>();
      result[key] = std::isfinite(v) ? *it : json(nullptr);
    } else {
      result[key] = nullptr;
    }
  }
  return result;
}

std::string extract_token_string(const json& tok_cfg, const char* key) {
  if (!tok_cfg.is_object()) return "";
  const auto it = tok_cfg.find(key);
  if (it == tok_cfg.end() || it->is_null()) return "";
  if (it->is_string()) return it->get<std::string>();
  if (it->is_object() && it->contains("content") && (*it)["content"].is_string())
    return (*it)["content"].get<std::string>();
  return "";
}

}  // namespace

bool read_hf_tokenizer(const fs::path& root, const std::string& dir, const json& text_cfg, ModelFile::Contents* out,
                       std::string* err, const PathAllowFn& allow_path) {
  const fs::path tok_path = root / "tokenizer.json";
  const std::string tok_path_str = from_path(tok_path);
  if (allow_path && !allow_path(tok_path_str))
    return *err = tok_path_str + ": path is not allowed by remote path policy", false;

  std::error_code ec;
  if (!fs::exists(tok_path, ec)) {
    for (const char* sp_file : {"tokenizer.model", "spiece.model"}) {
      const fs::path sp = root / sp_file;
      if ((!allow_path || allow_path(from_path(sp))) && fs::is_regular_file(sp, ec)) {
        return *err = dir + ": SentencePiece-only tokenizer (" + sp_file +
                      ") without tokenizer.json is not supported",
               false;
      }
    }
    return *err = dir + ": missing tokenizer.json", false;
  }
  if (!verify_path_contained(root, tok_path, dir + ": tokenizer.json", err)) return false;
  if (!fs::is_regular_file(tok_path, ec)) return *err = dir + ": tokenizer.json is not a regular file", false;

  json tj;
  if (!read_bounded_json_file(tok_path, dir + ": tokenizer.json", kMaxFlyxHeaderBytes, &tj, err)) return false;
  if (!tj.is_object()) return *err = dir + ": tokenizer.json is not a JSON object", false;

  std::string normalizer, pretokenizer;
  std::vector<int32_t> prefix_ids;
  if (!parse_normalizer(tj, &normalizer, err)) return false;
  if (!parse_pretokenizer(tj, &pretokenizer, err)) return false;
  if (!parse_post_processor(tj, &prefix_ids, err)) return false;

  const auto model_it = tj.find("model");
  if (model_it == tj.end() || !model_it->is_object())
    return *err = dir + ": tokenizer.json missing model object", false;
  const json& model = *model_it;
  const std::string model_type =
      model.contains("type") && model["type"].is_string() ? model["type"].get<std::string>() : "";
  if (model_type != "BPE") {
    return *err = dir + ": tokenizer.json: unsupported tokenizer model type '" + shown_name(model_type) +
                  "' (only byte-level BPE is supported)",
           false;
  }
  if (model.contains("byte_fallback") && model["byte_fallback"].is_boolean() && model["byte_fallback"].get<bool>())
    return *err = dir + ": tokenizer.json: byte_fallback is not supported", false;
  if (model.contains("dropout") && !model["dropout"].is_null()) {
    if (!model["dropout"].is_number() || model["dropout"].get<double>() != 0.0)
      return *err = dir + ": tokenizer.json: BPE dropout is not supported", false;
  }
  for (const char* subword_key : {"continuing_subword_prefix", "end_of_word_suffix"}) {
    if (model.contains(subword_key) && !model[subword_key].is_null()) {
      if (!model[subword_key].is_string() || !model[subword_key].get<std::string>().empty())
        return *err = dir + ": tokenizer.json: " + subword_key + " is not supported", false;
    }
  }
  bool ignore_merges = false;
  if (model.contains("ignore_merges") && !model["ignore_merges"].is_null()) {
    if (!model["ignore_merges"].is_boolean())
      return *err = dir + ": tokenizer.json: ignore_merges must be a boolean", false;
    ignore_merges = model["ignore_merges"].get<bool>();
  }

  const auto vocab_it = model.find("vocab");
  const auto merges_it = model.find("merges");
  if (vocab_it == model.end() || !vocab_it->is_object() || vocab_it->empty())
    return *err = dir + ": tokenizer.json: missing or empty model.vocab", false;
  if (merges_it == model.end() || !merges_it->is_array())
    return *err = dir + ": tokenizer.json: missing model.merges array", false;

  constexpr int64_t kMaxTokens = 1 << 24;
  int64_t max_id = -1;
  std::unordered_map<std::string_view, uint32_t> vocab_ids;
  vocab_ids.reserve(vocab_it->size() * 2);
  for (auto it = vocab_it->begin(); it != vocab_it->end(); ++it) {
    if (!it.value().is_number_integer())
      return *err = dir + ": tokenizer.json: non-integer vocab token id", false;
    const int64_t id = it.value().get<int64_t>();
    if (id < 0 || id >= kMaxTokens)
      return *err = dir + ": tokenizer.json: vocab token id out of range", false;
    max_id = std::max(max_id, id);
    vocab_ids.emplace(std::string_view(it.key()), static_cast<uint32_t>(id));
  }

  struct AddedEntry {
    int32_t id = 0;
    std::string content;
    bool special = false;
  };
  std::vector<AddedEntry> added_entries;
  std::unordered_set<int32_t> added_id_set;
  std::unordered_set<int32_t> special_id_set;
  std::unordered_map<std::string, int32_t> added_by_content;
  if (const auto ait = tj.find("added_tokens"); ait != tj.end() && !ait->is_null()) {
    if (!ait->is_array()) return *err = dir + ": tokenizer.json: added_tokens must be an array", false;
    added_entries.reserve(ait->size());
    for (const json& a : *ait) {
      if (!a.is_object() || !a.contains("id") || !a["id"].is_number_integer() || !a.contains("content") ||
          !a["content"].is_string()) {
        return *err = dir + ": tokenizer.json: malformed added_tokens entry", false;
      }
      const int64_t id64 = a["id"].get<int64_t>();
      if (id64 < 0 || id64 >= kMaxTokens)
        return *err = dir + ": tokenizer.json: added token id out of range", false;
      const int32_t id = static_cast<int32_t>(id64);
      const bool special = a.contains("special") && a["special"].is_boolean() && a["special"].get<bool>();
      const std::string content = a["content"].get<std::string>();
      max_id = std::max(max_id, id64);
      added_id_set.insert(id);
      if (special) special_id_set.insert(id);
      added_by_content[content] = id;
      added_entries.push_back({id, content, special});
    }
  }

  if (max_id < 0) return *err = dir + ": tokenizer.json: empty vocabulary", false;
  const int32_t n_tokens = static_cast<int32_t>(max_id + 1);

  for (int32_t pid : prefix_ids) {
    if (!special_id_set.count(pid)) {
      return *err = dir + ": tokenizer.json: post_processor prefix token " + std::to_string(pid) +
                    " is not a special added token",
             false;
    }
  }

  // Decode vocabulary tokens into raw byte strings (added tokens keep their raw UTF-8 content).
  std::vector<std::vector<uint8_t>> tok_bytes(static_cast<size_t>(n_tokens));
  std::vector<bool> seen_vocab_id(static_cast<size_t>(n_tokens), false);
  for (auto it = vocab_it->begin(); it != vocab_it->end(); ++it) {
    const size_t id = static_cast<size_t>(it.value().get<int64_t>());
    if (seen_vocab_id[id]) return *err = dir + ": tokenizer.json: duplicate vocab id " + std::to_string(id), false;
    seen_vocab_id[id] = true;
    if (added_id_set.count(static_cast<int32_t>(id))) continue;
    if (!decode_gpt2_token(it.key(), &tok_bytes[id])) {
      return *err = dir + ": tokenizer.json: token " + std::to_string(id) +
                    " is outside the GPT-2 byte-level BPE alphabet",
             false;
    }
  }
  for (const AddedEntry& a : added_entries) {
    auto& dst = tok_bytes[static_cast<size_t>(a.id)];
    dst.assign(reinterpret_cast<const uint8_t*>(a.content.data()),
               reinterpret_cast<const uint8_t*>(a.content.data() + a.content.size()));
  }

  // Pack tokenizer.vocab: uint32_t offsets[n_tokens + 1] + concatenated token bytes.
  auto& vocab_buf = out->owned["tokenizer.vocab"];
  const size_t offsets_bytes = (static_cast<size_t>(n_tokens) + 1) * 4;
  size_t total_token_bytes = 0;
  for (const auto& tb : tok_bytes) {
    if (total_token_bytes > UINT32_MAX - tb.size())
      return *err = dir + ": tokenizer.json: vocabulary byte table exceeds 4 GiB", false;
    total_token_bytes += tb.size();
  }
  vocab_buf.resize(offsets_bytes + total_token_bytes);
  uint32_t cursor = 0;
  write_u32(vocab_buf.data(), 0);
  for (size_t i = 0; i < static_cast<size_t>(n_tokens); ++i) {
    const auto& tb = tok_bytes[i];
    if (!tb.empty()) std::memcpy(vocab_buf.data() + offsets_bytes + cursor, tb.data(), tb.size());
    cursor += static_cast<uint32_t>(tb.size());
    write_u32(vocab_buf.data() + (i + 1) * 4, cursor);
  }
  out->blobs["tokenizer.vocab"] =
      std::string_view(reinterpret_cast<const char*>(vocab_buf.data()), vocab_buf.size());

  // Pack tokenizer.merges: uint32_t triples (left_id, right_id, merged_id) in rank order.
  const size_t n_merges = merges_it->size();
  auto& merges_buf = out->owned["tokenizer.merges"];
  merges_buf.resize(n_merges * 12);
  std::unordered_set<uint64_t> seen_merges;
  seen_merges.reserve(n_merges * 2);
  std::string joined;
  joined.reserve(64);
  for (size_t idx = 0; idx < n_merges; ++idx) {
    const json& m = (*merges_it)[idx];
    std::string_view left, right;
    if (m.is_string()) {
      const std::string_view s = m.get_ref<const std::string&>();
      const size_t sp = s.find(' ');
      if (sp == std::string_view::npos || sp == 0 || sp + 1 == s.size())
        return *err = dir + ": tokenizer.json: malformed BPE merge at index " + std::to_string(idx), false;
      left = s.substr(0, sp);
      right = s.substr(sp + 1);
    } else if (m.is_array() && m.size() == 2 && m[0].is_string() && m[1].is_string()) {
      left = m[0].get_ref<const std::string&>();
      right = m[1].get_ref<const std::string&>();
      if (left.empty() || right.empty())
        return *err = dir + ": tokenizer.json: empty BPE merge token at index " + std::to_string(idx), false;
    } else {
      return *err = dir + ": tokenizer.json: unsupported BPE merge format at index " + std::to_string(idx), false;
    }
    joined.clear();
    joined.append(left);
    joined.append(right);
    const auto ia = vocab_ids.find(left);
    const auto ib = vocab_ids.find(right);
    const auto ic = vocab_ids.find(std::string_view(joined));
    if (ia == vocab_ids.end() || ib == vocab_ids.end() || ic == vocab_ids.end()) {
      return *err = dir + ": tokenizer.json: BPE merge at index " + std::to_string(idx) +
                    " references missing vocabulary token",
             false;
    }
    const uint64_t pair_key = (static_cast<uint64_t>(ia->second) << 32) | static_cast<uint64_t>(ib->second);
    if (!seen_merges.insert(pair_key).second) {
      return *err = dir + ": tokenizer.json: duplicate BPE merge at index " + std::to_string(idx), false;
    }
    uint8_t* dst = merges_buf.data() + idx * 12;
    write_u32(dst, ia->second);
    write_u32(dst + 4, ib->second);
    write_u32(dst + 8, ic->second);
  }
  out->blobs["tokenizer.merges"] =
      std::string_view(reinterpret_cast<const char*>(merges_buf.data()), merges_buf.size());

  // Pack tokenizer.added blob.
  json added_json = json::array();
  for (const AddedEntry& a : added_entries) {
    added_json.push_back({{"id", a.id}, {"content", a.content}, {"special", a.special}});
  }
  add_blob(out, "tokenizer.added", added_json.dump());

  json tok_info = {{"pretokenizer", pretokenizer},
                   {"normalizer", normalizer},
                   {"ignore_merges", ignore_merges},
                   {"n_tokens", n_tokens},
                   {"n_merges", n_merges}};
  if (!prefix_ids.empty()) tok_info["prefix_ids"] = prefix_ids;
  out->header["tokenizer"] = std::move(tok_info);

  // Optional sidecar files: tokenizer_config.json, chat_template.jinja, generation_config.json.
  json tok_cfg = json::object();
  bool has_tok_cfg = false;
  if (!read_optional_dir_json(root, dir, "tokenizer_config.json", allow_path, &tok_cfg, &has_tok_cfg, err))
    return false;

  json gen_cfg = json::object();
  bool has_gen_cfg = false;
  if (!read_optional_dir_json(root, dir, "generation_config.json", allow_path, &gen_cfg, &has_gen_cfg, err))
    return false;

  std::string chat_template;
  bool has_template_file = false;
  if (!read_optional_dir_text(root, dir, "chat_template.jinja", allow_path, &chat_template, &has_template_file, err))
    return false;
  if (!has_template_file && has_tok_cfg && tok_cfg.contains("chat_template")) {
    const json& ct = tok_cfg["chat_template"];
    if (ct.is_string()) {
      chat_template = ct.get<std::string>();
    } else if (ct.is_array()) {
      for (const json& item : ct) {
        if (item.is_object() && item.value("name", "") == "default" && item.contains("template") &&
            item["template"].is_string()) {
          chat_template = item["template"].get<std::string>();
          break;
        }
      }
    }
  }
  if (!chat_template.empty()) add_blob(out, "chat_template.jinja", chat_template);

  json chat = json::object();
  if (has_tok_cfg) {
    const std::string bos = extract_token_string(tok_cfg, "bos_token");
    const std::string eos = extract_token_string(tok_cfg, "eos_token");
    if (!bos.empty()) chat["bos_token"] = bos;
    if (!eos.empty()) chat["eos_token"] = eos;
  }
  out->header["chat"] = std::move(chat);

  std::set<int32_t> eos_set;
  if (has_gen_cfg) collect_eos_ids(gen_cfg, &eos_set, n_tokens);
  collect_eos_ids(text_cfg, &eos_set, n_tokens);
  if (has_tok_cfg) {
    collect_eos_ids(tok_cfg, &eos_set, n_tokens);
    const std::string eos_str = extract_token_string(tok_cfg, "eos_token");
    if (!eos_str.empty()) {
      if (const auto it = added_by_content.find(eos_str); it != added_by_content.end()) eos_set.insert(it->second);
    }
  }
  for (const char* well_known : {"<|im_end|>", "<|endoftext|>"}) {
    if (const auto it = added_by_content.find(well_known); it != added_by_content.end()) eos_set.insert(it->second);
  }
  json eos_json = json::array();
  for (int32_t id : eos_set) eos_json.push_back(id);
  json generation = {{"eos_ids", std::move(eos_json)}};
  if (has_gen_cfg && gen_cfg.contains("max_new_tokens") && gen_cfg["max_new_tokens"].is_number_integer()) {
    const int64_t mnt = gen_cfg["max_new_tokens"].get<int64_t>();
    if (mnt > 0 && mnt <= INT32_MAX) generation["max_new_tokens"] = mnt;
  }
  if (has_gen_cfg) {
    json sampling = generation_sampling_from(gen_cfg);
    if (!sampling.empty()) generation["sampling"] = std::move(sampling);
  }
  out->header["generation"] = std::move(generation);
  return true;
}

}  // namespace flyx::modelfile
