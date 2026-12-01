// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "apps/common/sampling_defaults.h"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <string_view>
#include <utility>

namespace flyx::apps {
namespace {
using json = nlohmann::json;
using Origin = SamplingOrigin;

std::string str(const json& obj, const char* key) {
  auto it = obj.find(key);
  return it != obj.end() && it->is_string() ? it->get<std::string>() : "";
}

std::string lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

std::pair<const std::string_view*, const std::string_view*> official_checkpoints(std::string_view arch) {
  static constexpr std::string_view q35[] = {
      "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B",
      "Qwen/Qwen3.5-35B-A3B", "Qwen/Qwen3.5-122B-A10B", "Qwen/Qwen3.5-397B-A17B"};
  static constexpr std::string_view q3[] = {
      "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B",
      "Qwen/Qwen3-32B", "Qwen/Qwen3-30B-A3B", "Qwen/Qwen3-235B-A22B"};
  if (arch == "qwen35" || arch == "qwen35moe") return {std::begin(q35), std::end(q35)};
  if (arch == "qwen3" || arch == "qwen3moe") return {std::begin(q3), std::end(q3)};
  return {nullptr, nullptr};
}

std::string official_checkpoint(std::string_view arch, std::string_view candidate) {
  const auto [begin, end] = official_checkpoints(arch);
  if (begin && std::find(begin, end, candidate) != end) return std::string(candidate);
  return {};
}

// True when `own_name` is `official_name` or `official_name` followed only by pure post-training
// quantization tokens (e.g. Qwen3.5-4B-NVFP4, Qwen3.5-4B-FP4, Qwen3.5-4B-NVFP4-W4A4). Fine-tune,
// QAT, or Base suffixes (such as -Coder-NVFP4, -QUASAR-NVFP4, -Base-NVFP4) are rejected.
bool matches_quantized_name(std::string_view own_name, std::string_view official_name, std::string_view quant_format) {
  if (own_name == official_name) return true;
  if (own_name.size() <= official_name.size() || !own_name.starts_with(official_name)) return false;
  std::string_view tail = own_name.substr(official_name.size());
  if ((tail.front() != '-' && tail.front() != '_') || tail.back() == '-' || tail.back() == '_') return false;
  const std::string qfmt = lower_ascii(quant_format);
  static constexpr std::string_view kQuantTags[] = {"nvfp4", "fp4", "w4a4", "w4a16", "modelopt", "quantized"};
  size_t pos = 0;
  bool any_token = false;
  while (pos < tail.size()) {
    if (tail[pos] == '-' || tail[pos] == '_') {
      ++pos;
      continue;
    }
    const size_t end = tail.find_first_of("-_", pos);
    const std::string token = lower_ascii(tail.substr(pos, end == std::string_view::npos ? tail.size() - pos : end - pos));
    const bool known = (!qfmt.empty() && token == qfmt) ||
                       std::find(std::begin(kQuantTags), std::end(kQuantTags), token) != std::end(kQuantTags);
    if (!known) return false;
    any_token = true;
    pos = end;
  }
  return any_token;
}

std::string_view repo_model_name(std::string_view repo) {
  const size_t slash = repo.find('/');
  return slash == std::string_view::npos ? repo : repo.substr(slash + 1);
}

// Only the exact publisher checkpoint (or a pure quantization conversion of it) is evidence for its
// card. A GGUF conversion may identify that checkpoint by its own name and a matching upstream URL
// (as Unsloth does). A .flyx conversion from HF safetensors may identify it by exact source.repo,
// by a local directory matching the official name (with no conflicting base_models), or for a
// quantized .flyx by matching official name + pure quantization suffix and consistent provenance.
std::string profile_model(const json& h) {
  if (h.contains("lora") && !h["lora"].is_null()) return {};
  const std::string arch = str(h, "arch");
  std::string repo;
  auto s = h.find("source");
  if (s != h.end() && s->is_object()) repo = str(*s, "repo");
  auto g = h.find("gguf");
  if (g != h.end() && !str(*g, "general.finetune").empty()) return {};
  if (g != h.end()) {
    const auto name = str(*g, "general.name");
    const auto source = str(*g, "general.source.repo_url");
    constexpr std::string_view hub = "https://huggingface.co/";
    if (!name.empty() && !repo.empty() && repo != "Qwen/" + name) return {};
    if (!source.empty()) {
      if (!source.starts_with(hub) || (!repo.empty() && source.substr(hub.size()) != repo)) return {};
      repo = source.substr(hub.size());
      if (!name.empty() && repo != "Qwen/" + name) return {};
    } else if (repo.empty()) {
      if (name.empty() || !g->contains("general.base_model.count") || (*g)["general.base_model.count"] != 1) return {};
      repo = "Qwen/" + name;
      if (str(*g, "general.base_model.0.repo_url") != std::string(hub) + repo) return {};
    }
    return official_checkpoint(arch, repo);
  }

  if (s == h.end() || !s->is_object()) return {};
  std::vector<std::string> base_models;
  if (auto bm = s->find("base_models"); bm != s->end() && bm->is_array()) {
    for (const auto& entry : *bm) {
      if (!entry.is_string()) return {};
      base_models.push_back(entry.get<std::string>());
    }
  }
  std::string quant_format;
  if (auto q = h.find("quant"); q != h.end() && q->is_object()) quant_format = str(*q, "format");

  // 1. Explicit official publisher repo (--repo Qwen/Qwen3.5-4B).
  if (!repo.empty()) {
    if (const std::string exact = official_checkpoint(arch, repo); !exact.empty()) {
      if (base_models.empty() ||
          (base_models.size() == 1 && (base_models[0] == exact || base_models[0] == exact + "-Base")))
        return exact;
      return {};
    }
  }

  const std::string model = str(*s, "model");
  // 2. Quantized .flyx conversion (e.g. AxionML/Qwen3.5-4B-NVFP4 or local dir Qwen3.5-4B-NVFP4).
  if (!quant_format.empty()) {
    const std::string_view own_name = !repo.empty() ? repo_model_name(repo) : std::string_view(model);
    if (own_name.empty()) return {};
    if (!base_models.empty()) {
      if (base_models.size() != 1) return {};
      const std::string& base = base_models[0];
      if (const std::string exact = official_checkpoint(arch, base); !exact.empty())
        return matches_quantized_name(own_name, repo_model_name(exact), quant_format) ? exact : "";
      // A local quantization directory may retain the official model card's "<model>-Base" entry.
      constexpr std::string_view kBaseSuffix = "-Base";
      if (repo.empty() && base.size() > kBaseSuffix.size() && base.ends_with(kBaseSuffix)) {
        const std::string exact = official_checkpoint(arch, base.substr(0, base.size() - kBaseSuffix.size()));
        if (!exact.empty() && matches_quantized_name(own_name, repo_model_name(exact), quant_format)) return exact;
      }
      return {};
    }
    // A third-party repo without base_model provenance cannot inherit an official profile.
    if (!repo.empty()) return {};
    const auto [begin, end] = official_checkpoints(arch);
    for (const auto* it = begin; it != end; ++it)
      if (matches_quantized_name(own_name, repo_model_name(*it), quant_format)) return std::string(*it);
    return {};
  }

  // 3. Unquantized local directory conversion without --repo (e.g. hf download Qwen/Qwen3.5-4B --local-dir .../Qwen3.5-4B).
  if (repo.empty() && !model.empty()) {
    const std::string candidate = official_checkpoint(arch, "Qwen/" + model);
    if (!candidate.empty() &&
        (base_models.empty() || (base_models.size() == 1 && base_models[0] == candidate + "-Base")))
      return candidate;
  }
  return {};
}

SamplingFields profile(const std::string& model, SamplingMode mode, bool images) {
  if (model.empty()) return {};
  const bool q35 = model.starts_with("Qwen/Qwen3.5-");
  const bool is_08b = model == "Qwen/Qwen3.5-0.8B";
  if (mode == SamplingMode::NonThinking) {
    if (is_08b && !images) return {1.f, 1.f, 20, 2.f, {}};
    return {0.7f, 0.8f, 20, q35 ? 1.5f : 0.f, {}};
  }
  if (!q35 || mode == SamplingMode::ThinkingCoding || (is_08b && images)) return {0.6f, 0.95f, 20, 0.f, {}};
  return {1.f, 0.95f, 20, 1.5f, {}};
}

template <class T>
json describe_field(const SamplingValue<T>& field) {
  static constexpr const char* names[] = {"fallback", "model_profile", "model_metadata", "model_recommended", "cli", "request"};
  return {{"value", field.value}, {"origin", names[static_cast<int>(field.origin)]}};
}
}  // namespace

void ResolvedSampling::overlay(const SamplingFields& f, SamplingOrigin origin) {
  if (f.temperature) temperature = {sampling_float(*f.temperature), origin};
  if (f.top_k) top_k = {*f.top_k, origin};
  if (f.top_p) top_p = {*f.top_p == 0.f ? 1.f : *f.top_p, origin};
  if (f.presence_penalty) presence_penalty = {sampling_float(*f.presence_penalty), origin};
  if (f.frequency_penalty) frequency_penalty = {sampling_float(*f.frequency_penalty), origin};
}

SamplingParams ResolvedSampling::params() const {
  return {temperature.value, top_p.value, top_k.value, 0, presence_penalty.value, frequency_penalty.value};
}

json ResolvedSampling::describe() const {
  return {{"temperature", describe_field(temperature)}, {"top_k", describe_field(top_k)}, {"top_p", describe_field(top_p)},
          {"presence_penalty", describe_field(presence_penalty)}, {"frequency_penalty", describe_field(frequency_penalty)}};
}

const ResolvedSampling& SamplingDefaults::get(SamplingMode mode, bool images, bool explicit_profile) const {
  if (mode == SamplingMode::ThinkingCoding) return thinking_coding;
  if (mode == SamplingMode::NonThinking)
    return images && non_thinking_vision ? *non_thinking_vision : non_thinking;
  if (explicit_profile)
    return images && thinking_general_vision ? *thinking_general_vision : thinking_general;
  return images && thinking_vision ? *thinking_vision : thinking;
}

json SamplingDefaults::describe() const {
  json out = {{"thinking_profile", thinking_profile == SamplingMode::ThinkingCoding ? "thinking_coding" : "thinking"},
          {"profile_model", profile_model.empty() ? json(nullptr) : json(profile_model)}, {"warnings", warnings},
          {"thinking", thinking.describe()}, {"non_thinking", non_thinking.describe()}, {"thinking_coding", thinking_coding.describe()}};
  if (thinking_vision) out["thinking_vision"] = thinking_vision->describe();
  if (non_thinking_vision) out["non_thinking_vision"] = non_thinking_vision->describe();
  return out;
}

std::string SamplingDefaults::log_text() const {
  // An unknown GGUF key can include arbitrary bytes. A diagnostic must still be printable.
  return describe().dump(-1, ' ', false, json::error_handler_t::replace);
}

SamplingDefaults sampling_defaults(const json& header, const ChatSamplingOptions& cli, bool adapted) {
  SamplingDefaults out;
  auto file = read_model_sampling(header);
  if (!adapted) out.profile_model = profile_model(header);
  out.thinking_profile = cli.thinking_profile;
  out.warnings = std::move(file.warnings);
  auto resolve = [&](SamplingMode mode, const SamplingFields& recommendation, bool images = false) {
    ResolvedSampling r;
    if (mode == SamplingMode::NonThinking) r.temperature.value = 0.7f;
    r.overlay(file.gguf, Origin::ModelMetadata);
    r.overlay(file.generation, Origin::ModelMetadata);
    r.overlay(profile(out.profile_model, mode, images), Origin::ModelProfile);
    r.overlay(file.common, Origin::ModelRecommended);
    r.overlay(recommendation, Origin::ModelRecommended);
    r.overlay(cli, Origin::Cli);
    return r;
  };
  out.non_thinking = resolve(SamplingMode::NonThinking, file.non_thinking);
  out.thinking_coding = resolve(SamplingMode::ThinkingCoding, file.thinking_coding);
  out.thinking_general = resolve(SamplingMode::Thinking, file.thinking);
  const bool coding = out.thinking_profile == SamplingMode::ThinkingCoding;
  out.thinking = coding ? out.thinking_coding : out.thinking_general;
  if (out.profile_model == "Qwen/Qwen3.5-0.8B") {
    out.thinking_general_vision = resolve(SamplingMode::Thinking, file.thinking, true);
    out.thinking_vision = coding ? out.thinking_coding : *out.thinking_general_vision;
    out.non_thinking_vision = resolve(SamplingMode::NonThinking, file.non_thinking, true);
  }
  return out;
}
}  // namespace flyx::apps
