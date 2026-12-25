// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <limits>

#include "apps/common/sampling_defaults.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::apps;
using json = nlohmann::json;
using Origin = SamplingOrigin;
using Mode = SamplingMode;

namespace {
json gguf(std::string arch, std::string name) {
  return {{"arch", arch}, {"gguf", {{"general.architecture", arch}, {"general.name", name},
                                    {"general.base_model.count", 1},
                                    {"general.base_model.0.repo_url", "https://huggingface.co/Qwen/" + name}}}};
}

void check_row(const ResolvedSampling& r, float t, float p, int k, float presence, const char* message) {
  check(r.temperature.value == t && r.top_p.value == p && r.top_k.value == k && r.presence_penalty.value == presence,
        message);
}

void identities() {
  auto h = gguf("qwen35", "Qwen3.5-0.8B");
  auto d = sampling_defaults(h, {});
  check_row(d.thinking, 1, .95f, 20, 1.5f, "0.8B general thinking");
  check_row(d.non_thinking, 1, 1, 20, 2, "0.8B text without thinking");
  check_row(d.get(Mode::NonThinking, true), .7f, .8f, 20, 1.5f, "0.8B image without thinking");
  check_row(d.get(Mode::Thinking, true), .6f, .95f, 20, 0, "0.8B image with thinking");
  check_row(d.thinking_coding, .6f, .95f, 20, 0, "explicit precise coding");
  check(d.thinking.top_k.origin == Origin::ModelProfile, "profile origin");
  const json peft_companion = json::array({
      {{"arch", "lora"}, {"kind", "lora"}, {"lora", {{"rank", 8}}}, {"source", {{"lora", "my-adapter"}}}},
  });
  json gguf_4b = gguf("qwen35", "Qwen3.5-4B");
  auto base_gguf = sampling_defaults(gguf_4b, {});
  json gguf_4b_lora = gguf_4b;
  gguf_4b_lora["companions"] = peft_companion;
  auto lora_gguf = sampling_defaults(gguf_4b_lora, {});
  check(lora_gguf.profile_model == "Qwen/Qwen3.5-4B", "GGUF with runtime PEFT LoRA keeps profile_model");
  check(lora_gguf.thinking.temperature.origin == Origin::ModelProfile &&
            lora_gguf.thinking.presence_penalty.origin == Origin::ModelProfile,
        "GGUF with runtime PEFT LoRA keeps ModelProfile origin");
  check_row(lora_gguf.thinking, 1.f, .95f, 20, 1.5f, "GGUF with runtime PEFT LoRA thinking defaults");
  check(lora_gguf.warnings.empty(), "GGUF with runtime PEFT LoRA has no warnings");
  check(lora_gguf.describe() == base_gguf.describe(),
        "GGUF with runtime PEFT LoRA matches base sampling_defaults().describe()");
  json flyx_4b = {{"arch", "qwen35"}, {"source", {{"repo", "Qwen/Qwen3.5-4B"}}}};
  auto base_flyx = sampling_defaults(flyx_4b, {});
  json flyx_4b_lora = flyx_4b;
  flyx_4b_lora["companions"] = peft_companion;
  auto lora_flyx = sampling_defaults(flyx_4b_lora, {});
  check(lora_flyx.profile_model == "Qwen/Qwen3.5-4B", ".flyx with runtime PEFT LoRA keeps profile_model");
  check(lora_flyx.thinking.temperature.origin == Origin::ModelProfile &&
            lora_flyx.thinking.presence_penalty.origin == Origin::ModelProfile,
        ".flyx with runtime PEFT LoRA keeps ModelProfile origin");
  check_row(lora_flyx.thinking, 1.f, .95f, 20, 1.5f, ".flyx with runtime PEFT LoRA thinking defaults");
  check(lora_flyx.warnings.empty(), ".flyx with runtime PEFT LoRA has no warnings");
  check(lora_flyx.describe() == base_flyx.describe(),
        ".flyx with runtime PEFT LoRA matches base sampling_defaults().describe()");
  h["gguf"]["general.name"] = "Domain-Qwen3.5-0.8B";
  check_row(sampling_defaults(h, {}).thinking, .6f, .95f, 20, 0, "a base model URL alone cannot select a profile");
  h = gguf("qwen35", "Qwen3.5-0.8B");
  h["gguf"]["general.finetune"] = "domain-adapted";
  check(sampling_defaults(h, {}).profile_model.empty(), "a declared fine-tune cannot inherit the publisher profile");
  h["gguf"].erase("general.finetune");
  h["gguf"]["general.source.repo_url"] = "https://huggingface.co/acme/tune";
  check(sampling_defaults(h, {}).profile_model.empty(), "a conflicting source wins over a base-model record");
  h["source"]["repo"] = "Qwen/Qwen3.5-0.8B";
  check(sampling_defaults(h, {}).profile_model.empty(), "wrapper cannot hide a conflicting GGUF source");
  h.erase("source");
  h["gguf"].erase("general.name");
  h["gguf"]["general.source.repo_url"] = "https://huggingface.co/Qwen/Qwen3.5-0.8B";
  check(sampling_defaults(h, {}).profile_model == "Qwen/Qwen3.5-0.8B", "direct official source identifies target");
  h = {{"arch", "qwen3"}, {"source", {{"repo", "Qwen/Qwen3-8B"}}}};
  h["generation"]["sampling"] = {{"temperature", .6}, {"top_p", .95}, {"top_k", 20}};
  d = sampling_defaults(h, {});
  check_row(d.thinking, .6f, .95f, 20, 0, "official Qwen3 thinking");
  check_row(d.non_thinking, .7f, .8f, 20, 0, "official Qwen3 non-thinking");
  for (auto arch : {"gpt-oss", "llama", "qwen35"}) {
    d = sampling_defaults({{"arch", arch}}, {});
    check_row(d.thinking, .6f, .95f, 20, 0, "unverified model keeps thinking truncation");
    check_row(d.non_thinking, .7f, .95f, 20, 0, "unverified model keeps non-thinking truncation");
    check(d.thinking.temperature.origin == Origin::Fallback, "fallback origin");
  }
}

void precedence() {
  auto h = gguf("qwen35", "Qwen3.5-27B");
  auto& g = h["gguf"];
  g["general.sampling.temp"] = .6;
  g["general.sampling.top_k"] = 20;
  g["general.sampling.top_p"] = .95;
  auto d = sampling_defaults(h, {});
  check_row(d.thinking, 1.f, .95f, 20, 1.5f, "27B general thinking takes the complete profile");
  check_row(d.thinking_coding, .6f, .95f, 20, 0, "27B precise coding");
  check_row(d.non_thinking, .7f, .8f, 20, 1.5f, "27B non-thinking");
  check(d.thinking.temperature.origin == Origin::ModelProfile, "verified profile wins over flat GGUF");
  h["generation"]["sampling"] = {{"temperature", .3}, {"do_sample", false}, {"top_k", 11}};
  g["general.finetune"] = "domain";
  d = sampling_defaults(h, {});
  check_row(d.thinking, 0.f, .95f, 11, 0, "fine-tune inherits HF do_sample and top_k over flat GGUF (thinking)");
  check_row(d.non_thinking, 0.f, .95f, 11, 0, "fine-tune inherits HF do_sample and top_k over flat GGUF (non_thinking)");
  g.erase("general.finetune");
  auto& modes = h["recommended"]["sampling"];
  modes["default"] = {{"top_k", 0}, {"frequency_penalty", .5}, {"temperature", .4}};
  modes["thinking"] = {{"temperature", .8}, {"min_p", .08}};
  modes["non_thinking"] = {{"temperature", .9}};
  modes["thinking_coding"] = {{"temperature", .25}, {"presence_penalty", 0}};
  d = sampling_defaults(h, {});
  check_row(d.thinking, .8f, .95f, 0, 1.5f, "thinking recommendation and shared explicit zero");
  check_row(d.non_thinking, .9f, .8f, 0, 1.5f, "non-thinking recommendation");
  check_row(d.thinking_coding, .25f, .95f, 0, 0, "coding recommendation");
  check(d.thinking.frequency_penalty.value == .5f && d.thinking.frequency_penalty.origin == Origin::ModelRecommended &&
        d.warnings.size() == 1, "shared recommendation and unsupported setting diagnostic");
  ChatSamplingOptions cli;
  cli.thinking_profile = Mode::ThinkingCoding;
  auto coding = sampling_defaults(h, cli);
  check_row(coding.get(Mode::Thinking), .25f, .95f, 0, 0, "operator selects curated coding row");
  check_row(coding.get(Mode::Thinking, false, true), .8f, .95f, 0, 1.5f,
            "explicit thinking profile overrides operator thinking_coding");
  check_row(coding.get(Mode::NonThinking), .9f, .8f, 0, 1.5f, "operator leaves non-thinking selection alone");
  cli.temperature = .5f;
  auto coding_with_cli = sampling_defaults(h, cli);
  auto r = coding_with_cli.thinking;
  check(r.temperature.value == .5f && r.temperature.origin == Origin::Cli, "explicit CLI wins");
  check(coding_with_cli.get(Mode::Thinking, false, true).temperature.value == .5f &&
            coding_with_cli.get(Mode::Thinking, false, true).presence_penalty.value == 1.5f,
        "explicit thinking profile still inherits CLI numeric override");
  SamplingFields request;
  request.temperature = -0.f;
  r.overlay(request, Origin::Request);
  check(r.params().temperature == 0 && !std::signbit(r.params().temperature) &&
        r.describe()["temperature"]["origin"] == "request", "explicit request wins");
  check(d.thinking.temperature.value == .8f, "request left the loaded defaults untouched");

  // 0.8B vision row when switching back to explicit thinking under --sampling-profile thinking_coding.
  ChatSamplingOptions coding_only;
  coding_only.thinking_profile = Mode::ThinkingCoding;
  auto d08 = sampling_defaults(gguf("qwen35", "Qwen3.5-0.8B"), coding_only);
  check_row(d08.get(Mode::Thinking, false, false), .6f, .95f, 20, 0, "0.8B coding text row");
  check_row(d08.get(Mode::Thinking, false, true), 1.f, .95f, 20, 1.5f, "0.8B explicit general thinking text row");
  check_row(d08.get(Mode::Thinking, true, true), .6f, .95f, 20, 0, "0.8B explicit general thinking vision row");
}

void flyx_identities() {
  // Local BF16 directory conversion without --repo (README front matter lists Qwen/Qwen3.5-4B-Base).
  json bf16_local = {{"arch", "qwen35"},
                     {"source", {{"model", "Qwen3.5-4B"}, {"base_models", {"Qwen/Qwen3.5-4B-Base"}}}}};
  auto d = sampling_defaults(bf16_local, {});
  check(d.profile_model == "Qwen/Qwen3.5-4B", "local BF16 Qwen3.5-4B dir matches profile");
  check_row(d.thinking, 1.f, .95f, 20, 1.5f, "local BF16 Qwen3.5-4B thinking defaults");
  check_row(d.non_thinking, .7f, .8f, 20, 1.5f, "local BF16 Qwen3.5-4B non-thinking defaults");

  // Local BF16 directory without base_models (e.g. Qwen3.5-27B README has no base_model field).
  json bf16_27b = {{"arch", "qwen35"}, {"source", {{"model", "Qwen3.5-27B"}, {"base_models", json::array()}}}};
  check(sampling_defaults(bf16_27b, {}).profile_model == "Qwen/Qwen3.5-27B", "local BF16 27B dir matches profile");

  // Local Qwen3 BF16 directory conversion.
  json q3_local = {{"arch", "qwen3"}, {"source", {{"model", "Qwen3-8B"}, {"base_models", {"Qwen/Qwen3-8B-Base"}}}}};
  d = sampling_defaults(q3_local, {});
  check(d.profile_model == "Qwen/Qwen3-8B", "local BF16 Qwen3-8B dir matches profile");
  check_row(d.non_thinking, .7f, .8f, 20, 0, "local BF16 Qwen3-8B non-thinking defaults");

  // Local NVFP4 directory conversion (e.g. AxionML/Qwen3.5-4B-NVFP4 downloaded locally without --repo).
  json nvfp4_local = {{"arch", "qwen35"},
                      {"quant", {{"format", "nvfp4"}}},
                      {"source", {{"model", "Qwen3.5-4B-NVFP4"}, {"base_models", {"Qwen/Qwen3.5-4B"}}}}};
  d = sampling_defaults(nvfp4_local, {});
  check(d.profile_model == "Qwen/Qwen3.5-4B", "local NVFP4 Qwen3.5-4B dir matches profile");
  check_row(d.non_thinking, .7f, .8f, 20, 1.5f, "local NVFP4 Qwen3.5-4B non-thinking presence penalty is 1.5");

  // Quantized conversion with explicit third-party --repo and official base_model provenance.
  json nvfp4_repo = nvfp4_local;
  nvfp4_repo["source"]["repo"] = "AxionML/Qwen3.5-4B-NVFP4";
  check(sampling_defaults(nvfp4_repo, {}).profile_model == "Qwen/Qwen3.5-4B",
        "third-party NVFP4 repo with matching name and official base_model matches profile");

  // Local NVFP4 directory with no README base_models or retaining the official -Base entry.
  json nvfp4_no_readme = {{"arch", "qwen35"}, {"quant", {{"format", "nvfp4"}}}, {"source", {{"model", "Qwen3.5-4B-NVFP4"}}}};
  check(sampling_defaults(nvfp4_no_readme, {}).profile_model == "Qwen/Qwen3.5-4B",
        "local NVFP4 dir without README matches official name + quant suffix");
  json nvfp4_base_entry = nvfp4_no_readme;
  nvfp4_base_entry["source"]["base_models"] = {"Qwen/Qwen3.5-4B-Base"};
  check(sampling_defaults(nvfp4_base_entry, {}).profile_model == "Qwen/Qwen3.5-4B",
        "local NVFP4 dir retaining official -Base entry matches profile");

  // Rejections: third-party repos without provenance, fine-tunes, Base quantizations, merges, wrong arch, baked LoRA.
  json third_party_no_base = nvfp4_no_readme;
  third_party_no_base["source"]["repo"] = "acme/Qwen3.5-4B-NVFP4";
  check(sampling_defaults(third_party_no_base, {}).profile_model.empty(),
        "third-party quantized repo without base_models cannot inherit profile");

  for (const char* bad_name : {"Domain-Qwen3.5-4B-NVFP4", "Qwen3.5-4B-Coder-NVFP4", "Qwen3.5-4B-Base-NVFP4",
                               "Qwen3.5-4B-QUASAR-NVFP4", "Qwen3.5-4B-NVFP4-"}) {
    json bad = nvfp4_local;
    bad["source"]["model"] = bad_name;
    check(sampling_defaults(bad, {}).profile_model.empty(),
          std::string("quantized non-official name rejected: ") + bad_name);
  }

  json unquantized_finetune = {{"arch", "qwen35"},
                               {"source", {{"model", "Qwen3.5-4B"}, {"base_models", {"Qwen/Qwen3.5-4B"}}}}};
  check(sampling_defaults(unquantized_finetune, {}).profile_model.empty(),
        "unquantized local dir with base_model pointing to instruct checkpoint is treated as fine-tune");

  json multi_base = nvfp4_local;
  multi_base["source"]["base_models"] = {"Qwen/Qwen3.5-4B", "acme/helper"};
  check(sampling_defaults(multi_base, {}).profile_model.empty(), "multi-base merge cannot inherit profile");

  json conflicting_official = {{"arch", "qwen35"},
                               {"source", {{"repo", "Qwen/Qwen3.5-4B"}, {"base_models", {"acme/other"}}}}};
  check(sampling_defaults(conflicting_official, {}).profile_model.empty(),
        "official source.repo with conflicting base_models is rejected");

  json wrong_arch = nvfp4_local;
  wrong_arch["arch"] = "qwen3";
  check(sampling_defaults(wrong_arch, {}).profile_model.empty(), "wrong arch cannot match Qwen3.5 profile");

  json with_lora = bf16_local;
  with_lora["lora"] = {{"rank", 16}};
  check(sampling_defaults(with_lora, {}).profile_model.empty(), "baked-in LoRA cannot inherit publisher profile");
}

void other_metadata() {
  auto h = gguf("qwen35", "Qwen3.8-27B");
  auto& g = h["gguf"];
  g["general.sampling.temp"] = 1;
  g["general.sampling.top_k"] = 20;
  g["general.sampling.top_p"] = .95;
  check_row(sampling_defaults(h, {}).thinking, 1, .95f, 20, 0, "Qwen3.8 has its own metadata on qwen35");
  h["arch"] = "inkling2_loop";
  g["general.name"] = "Inkling-2-Mini";
  g["general.sampling.top_k"] = 0;
  g["general.sampling.top_p"] = 1;
  g["general.sampling.min_p"] = 0;
  g["general.sampling.penalty_repeat"] = 1;
  h["generation"]["sampling"] = {{"repetition_penalty", 1}, {"typical_p", 1}, {"presence_penalty", -0.0}};
  check(sampling_defaults(h, {}).warnings.empty(), "disabled unsupported controls load quietly");
  check(!std::signbit(*read_model_sampling(h).generation.presence_penalty), "file stores positive zero");
  g["general.sampling.penalty_repeat"] = 1.05;
  g["general.sampling.penalty_last_n"] = 64;
  auto d = sampling_defaults(h, {});
  check_row(d.thinking, 1, 1, 0, 0, "Inkling disables top-k");
  check(d.warnings.size() == 2 && d.thinking.top_k.origin == Origin::ModelMetadata, "inactive fields are diagnostic");
  h["generation"]["sampling"] = {{"temperature", std::numeric_limits<double>::quiet_NaN()}, {"top_k", 2.5},
                                  {"top_p", 7}, {"do_sample", "false"}};
  h["recommended"]["sampling"]["default"] = "malformed";
  d = sampling_defaults(h, {});
  check_row(d.non_thinking, 1, 1, 0, 0, "invalid optional fields inherit lower values");
  check(d.warnings.size() == 7, "each invalid field or map produces one load warning");
}
}  // namespace

int main() {
  identities();
  flyx_identities();
  precedence();
  other_metadata();
  return flyx::test::finish("sampling_defaults_test");
}
