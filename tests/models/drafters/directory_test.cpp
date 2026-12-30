// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Block drafters' configs as their authors publish them (models/drafters/directory.h, the one reader of them): the
// canonical config each layout gives, and what is refused of one, with the key it is refused for.  Configs written
// here, the tensors by name alone; the tiny drafters' files are drafter_dir_test's.
#include <cstdio>
#include <string>
#include <vector>

#include "core/modelfile/readers.h"
#include "models/drafters/directory.h"
#include "models/drafters/eagle4.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using nlohmann::json;

namespace {

// The names a drafter of this config has in its checkpoint.
std::vector<std::string> tensor_names(const json& config) {
  const std::string kind = modelfile::config_drafter_kind(config);
  const json& dc = config.value("dflash_config", config);
  const json& tl = config.value("transformer_layer_config", config);
  std::vector<std::string> names = {"fc.weight", "norm.weight"};
  std::vector<std::string> layer = {"input_layernorm", "post_attention_layernorm", "self_attn.q_proj", "self_attn.k_proj",
                                    "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                                    "mlp.down_proj"};
  if (kind == "eagle4") {
    layer.push_back("hidden_norm");
    names.insert(names.end(), {"lm_head.weight", "efficient_lm_head.weight", "efficient_lm_head_down_proj.weight"});
    const size_t taps = config["eagle_config"].value("eagle_aux_hidden_state_layer_ids", json::array()).size();
    for (size_t i = 0; i < taps; ++i) names.push_back("fc_norm." + std::to_string(i) + ".weight");
  } else {
    layer.insert(layer.end(), {"self_attn.q_norm", "self_attn.k_norm"});
    names.push_back("hidden_norm.weight");
    if (kind == "dspark") names.insert(names.end(), {"markov_head.markov_w1.weight", "markov_head.markov_w2.weight"});
    if (kind == "dflash2")
      names.insert(names.end(), {"candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook",
                                 "candidate_selector.hidden_projection.weight"});
  }
  for (int j = 0; j < tl.value("num_hidden_layers", 0); ++j) {
    const std::string p = "layers." + std::to_string(j) + ".";
    for (const std::string& n : layer) names.push_back(p + n + ".weight");
    if (kind == "dflash2" && dc.is_object())
      for (const char* c : {"attention_conv", "mlp_conv"})
        for (const char* n : {".base_kernel", ".kernel_projection.weight"}) names.push_back(p + c + n);
  }
  return names;
}

// The canonical config of a published one, checked against the target `t` where one is given; null with *err the
// reason where it is refused.
json read(const json& config, std::string* err, const models::drafters::TargetSpec* t = nullptr) {
  err->clear();
  ModelFile::Contents c;
  if (!modelfile::describe_drafter(config, &c, err)) return nullptr;
  try {
    const std::vector<std::string> names = tensor_names(config);
    for (const std::string& n : names) {
      flyx_tensor_view v{};
      v.name = n.c_str();
      v.dtype = FLYX_DT_BF16;
      c.tensors.push_back(v);
    }
    const json d = models::drafters::directory_draft(c).config;
    if (t) models::drafters::parse_eagle4_json(d, *t, 0);
    return d;
  } catch (const std::exception& e) {
    return *err = e.what(), nullptr;
  }
}

// read() of a config that must be taken; where it is not, a failure with the reason, and an empty object.
json taken(const json& config, const models::drafters::TargetSpec* t = nullptr) {
  std::string err;
  json d = read(config, &err, t);
  if (d.is_null()) check(false, "refused " + config.dump() + ": " + err), d = json::object();
  return d;
}

json edited(json config, const json& patch) {  // a null in the patch: the key left out
  config.merge_patch(patch);
  return config;
}

void refused(const json& config, const char* because, const std::string& what,
             const models::drafters::TargetSpec* t = nullptr) {
  std::string err;
  const bool read_it = !read(config, &err, t).is_null();
  check(!read_it && err.find(because) != std::string::npos, what + ": refused (" + (read_it ? "READ" : err) + ")");
}

const json kLayers = {{"hidden_size", 64},        {"intermediate_size", 128},  {"num_hidden_layers", 2},
                      {"num_attention_heads", 4}, {"num_key_value_heads", 2}, {"rms_norm_eps", 1e-6},
                      {"vocab_size", 100}};

// target_layer_ids as taps: the layers whose outputs the drafter reads, or, where the list reaches num_target_layers,
// the hidden states.
void dflash2() {
  // z-lab's for Qwen3.8-27B: five of 64 layers.
  const json zlab = edited(kLayers, {{"architectures", {"DFlash2DraftModel"}},
                                     {"is_causal", false},
                                     {"num_target_layers", 64},
                                     {"dflash_config",
                                      {{"block_size", 8}, {"mask_token_id", 3}, {"target_layer_ids", {5, 19, 33, 47, 61}}}}});
  json d = taken(zlab);
  check(d["taps"] == json({6, 20, 34, 48, 62}) && !d.contains("softcap") && !d.contains("softcap_mode") &&
            d["causal"] == false,
        "target_layer_ids below num_target_layers: the state after each layer, no soft cap, the block attending both "
        "ways");
  // RadixArk's for Qwen4-35B-A3B: causal sliding layers (without the key, sliding layers are causal, as z-lab's code
  // has it).
  json radix = edited(zlab, {{"layer_types", {"sliding_attention", "sliding_attention"}}, {"sliding_window", 2048}});
  check(taken(radix)["causal"] == false, "is_causal false, sliding layers: both ways");
  radix["is_causal"] = true;
  d = taken(radix);
  check(d["causal"] == true && d["window"] == 2048, "is_causal true: a causal block with its window");
  radix.erase("is_causal");
  check(taken(radix)["causal"] == true, "no is_causal, sliding layers: causal");
  refused(edited(radix, {{"sliding_window", nullptr}}), "all sliding with one window", "sliding layers without a window");
  // Inco's for Inkling-2-Mini: four of 48 visits' hidden states, the last the final norm's output.
  const json inco = edited(zlab, {{"num_target_layers", 48},
                                  {"dflash_config",
                                   {{"target_layer_ids", {5, 23, 41, 48}},
                                    {"final_logit_softcapping", 30.0},
                                    {"selector_softcap_mode", "after_correction"}}}});
  d = taken(inco);
  check(d["taps"] == json({5, 23, 41, 48}) && d["softcap"] == 30.0 && d["softcap_mode"] == "after_correction",
        "target_layer_ids that reach num_target_layers: the hidden states as numbered, the soft cap and its mode");
  refused(edited(inco, {{"dflash_config", {{"selector_softcap_mode", "sometimes"}}}}), "selector_softcap_mode",
          "a soft cap mode the engine does not run");
  refused(edited(inco, {{"dflash_config", {{"final_logit_softcapping", -1.0}}}}), "final_logit_softcapping",
          "a soft cap below zero");
  refused(edited(zlab, {{"dflash_config", {{"target_layer_ids", {5, 19.5}}}}}), "target_layer_ids [5,19.5]",
          "a target layer that is no integer");
  refused(edited(zlab, {{"num_key_value_heads", true}}), "num_key_value_heads true", "a boolean number of heads");
  refused(edited(zlab, {{"architectures", {"DFlash3DraftModel"}}}), "unsupported drafter architecture",
          "an architecture flyx does not read");

  // speculators' layout: a key whose value is null is the layers' own (draft_vocab_size, target_hidden_size).
  const json speculators = {{"speculators_model_type", "dflash2"}, {"transformer_layer_config", kLayers},
                            {"aux_hidden_state_layer_ids", {2, 5}}, {"block_size", 8}, {"mask_token_id", 3},
                            {"draft_vocab_size", 100}};
  const json whole = taken(speculators);
  check(whole["taps"] == json({2, 5}) && whole["target"]["vocab"] == 100 && whole["target"]["hidden"] == 64,
        "speculators' layout");
  json nulls = speculators;
  for (const char* k : {"draft_vocab_size", "target_hidden_size", "sample_from_anchor"}) nulls[k] = nullptr;
  check(taken(nulls) == whole, "speculators' \"draft_vocab_size\": null: the layers' vocabulary");
  refused(edited(speculators, {{"sample_from_anchor", true}}), "sample_from_anchor", "a block that drafts from its anchor");
  refused(edited(speculators, {{"draft_vocab_size", "100"}}), "draft_vocab_size \"100\"", "a vocabulary that is text");
}

// DeepSpec's Qwen3DSparkModel (flat) and SpecForge's DSparkDraftModel (some or all of it in dflash_config): one config.
void dspark() {
  const json base = {{"hidden_size", 4096},       {"num_hidden_layers", 5}, {"num_attention_heads", 32},
                     {"num_key_value_heads", 8},  {"head_dim", 128},        {"intermediate_size", 12288},
                     {"vocab_size", 248320},      {"rms_norm_eps", 1e-6},   {"rope_theta", 10000000.0},
                     {"num_target_layers", 48}};
  const json taps = {{"target_layer_ids", {1, 12, 23, 34, 45}}, {"mask_token_id", 248070}};
  const json head = {{"block_size", 16}, {"markov_rank", 64}, {"markov_head_type", "vanilla"}};
  const json flat = edited(edited(edited(base, {{"architectures", {"Qwen3DSparkModel"}}}), taps), head);
  const json nested = edited(edited(base, {{"architectures", {"DSparkDraftModel"}}, {"dflash_config", taps}}), head);
  const json all = edited(base, {{"architectures", {"DSparkDraftModel"}}, {"dflash_config", edited(taps, head)}});
  const json d = taken(flat);
  check(d["kind"] == "dspark" && d["taps"] == json({2, 13, 24, 35, 46}) && d["mask_token"] == 248070 &&
            d["block"] == 16 && d["sel_rank"] == 64 && d["sel_topk"] == 1024 && d["sel_gate"] == false &&
            d["draft_from"] == 0,
        "Qwen3DSparkModel");
  check(taken(nested) == d, "DSparkDraftModel, its taps in dflash_config: the same");
  check(taken(all) == d, "DSparkDraftModel, its head there too: the same");
  refused(edited(nested, {{"dflash_config", {{"target_layer_ids", {-1, 12}}}}}), "target layer -1", "a tap of the embedding");
  refused(edited(nested, {{"markov_head_type", "mlp"}}), "vanilla Markov head", "a Markov head of another type");
}

// EAGLE-Corp/Qwen3.8-27B-EAGLE4's config.json as published: its taps the outputs of target layers 3, 31 and 59, a
// window of 4096, 128 candidates of a rank-128 head.
void eagle4() {
  const json published = json::parse(R"({
    "architectures": ["LlamaForCausalLMEagle4"], "attention_bias": false, "attention_dropout": 0.0,
    "bos_token_id": 248044, "draft_vocab_size": 248320, "dtype": "bfloat16",
    "eagle_config": {"eagle_aux_hidden_state_layer_ids": [3, 31, 59], "use_aux_hidden_state": true},
    "efficient_lm_head_config": {"num_candidates": 128, "rank": 128, "type": "low_rank"},
    "eos_token_id": 248044, "fc_norm": true, "head_dim": 128, "hidden_act": "silu", "hidden_size": 5120,
    "initializer_range": 0.02, "intermediate_size": 16384, "layer_types": ["sliding_attention"],
    "max_position_embeddings": 262144, "mlp_bias": false, "model_type": "llama", "norm_output": true,
    "num_attention_heads": 40, "num_aux_hidden_states": 3, "num_hidden_layers": 1, "num_key_value_heads": 40,
    "pad_token_id": 248044, "pretraining_tp": 1, "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"}, "sliding_window": 4096,
    "target_hidden_size": 5120, "tie_word_embeddings": false, "transformers_version": "5.8.1",
    "use_cache": true, "use_sliding_window": true, "vocab_size": 248320, "torch_dtype": "bfloat16"})");
  models::drafters::TargetSpec t;
  t.hidden = 5120, t.vocab = 248320, t.layers = 64;
  const json d = taken(published, &t);
  check(d == json::parse(R"({"kind": "eagle4", "hidden": 5120, "layers": 1, "n_heads": 40, "n_kv": 40, "head_dim": 128,
          "inter": 16384, "eps": 1e-06, "rope_theta": 10000000.0, "window": 4096, "taps": [4, 32, 60],
          "cand_rank": 128, "n_cands": 128, "target": {"hidden": 5120, "vocab": 248320, "layers": null}})"),
        "the released EAGLE-4 drafter's config: " + d.dump());

  auto other = [&](int hidden, int vocab, int layers) {
    models::drafters::TargetSpec o = t;
    o.hidden = hidden, o.vocab = vocab, o.layers = layers;
    return o;
  };
  const auto narrow = other(2560, 248320, 64), words = other(5120, 151936, 64), shallow = other(5120, 248320, 32);
  refused(published, "another model", "a target of another width", &narrow);
  refused(published, "another model", "a target of another vocabulary", &words);
  refused(published, "tap after layer 32 of 32", "taps past the target's layers", &shallow);

  auto taps = [&](std::vector<int> ids) {
    json c = published;
    c["num_aux_hidden_states"] = ids.size();
    c["eagle_config"]["eagle_aux_hidden_state_layer_ids"] = ids;
    return c;
  };
  check(taken(taps({0, 1, 2, 3, 4, 5, 6, 7}), &t)["taps"] == json({1, 2, 3, 4, 5, 6, 7, 8}),
        "eight taps, the most the engine takes");
  refused(taps({0, 1, 2, 3, 4, 5, 6, 7, 8}), "9 taps (1..8)", "nine taps", &t);
  // The layers its config says it was made for: a tap strictly before the last.
  const auto four = other(5120, 248320, 4);
  auto made_for_four = [&](int id) { return edited(taps({id}), {{"num_target_layers", 4}}); };
  check(taken(made_for_four(2), &four)["taps"] == json({3}), "a tap after the third layer of 4");
  refused(made_for_four(3), "tap after layer 4 of 4", "a tap after the last of 4 layers", &four);
  refused(made_for_four(2), "another model", "a drafter that says it was made for 4 layers beside a model of 64", &t);

  // The loader's bounds.
  check(!taken(edited(published, {{"head_dim", 16384}}), &t).empty(), "head_dim 16384, the loader's most");
  refused(edited(published, {{"head_dim", 16386}}), "head_dim 16386", "head_dim 16386", &t);
  check(!taken(edited(published, {{"sliding_window", 2147483647}}), &t).empty(),
        "a window of 2147483647, the most a 32-bit index takes");
  refused(edited(published, {{"sliding_window", 2147483648}}), "window 2147483648", "a window of 2147483648", &t);
  const auto wide = other((1 << 20) + 2, 248320, 64);
  refused(edited(published, {{"hidden_size", wide.hidden}, {"target_hidden_size", wide.hidden}}), "invalid dimensions",
          "a width past the loader's 1 << 20", &wide);

  for (const json& theta : {json(0), json(0.0), json(-1.0), json(true)})
    refused(edited(published, {{"rope_parameters", {{"rope_theta", theta}}}}), "rope_parameters", "rope_theta " + theta.dump());
  for (const json& eps : {json(0), json(-1e-6), json(true)})
    refused(edited(published, {{"rms_norm_eps", eps}}), "rms_norm_eps", "rms_norm_eps " + eps.dump());

  struct Case {
    json patch;
    const char* because;
  };
  for (const Case& c : {
           Case{{{"num_hidden_layers", 2}}, "one layer"},
           Case{{{"num_hidden_layers", true}}, "one layer"},
           Case{{{"hidden_act", "gelu"}}, "hidden_act"},
           Case{{{"attention_bias", true}}, "biases"},
           Case{{{"mlp_bias", true}}, "biases"},
           Case{{{"tie_word_embeddings", true}}, "tied embeddings"},
           Case{{{"draft_vocab_size", 32000}}, "a draft vocabulary of its own"},
           Case{{{"target_hidden_size", 128}}, "a target width other than its own"},
           Case{{{"fc_norm", false}}, "fc_norm"},
           Case{{{"norm_output", false}}, "norm_output"},
           Case{{{"architectures", {"LlamaForCausalLMEagle3"}}}, "unsupported drafter architecture"},
           Case{{{"eagle_config", {{"use_aux_hidden_state", false}}}}, "use_aux_hidden_state"},
           Case{{{"eagle_config", {{"eagle_aux_hidden_state_layer_ids", {3, 1}}}}}, "increasing"},
           Case{{{"eagle_config", {{"eagle_aux_hidden_state_layer_ids", json::array()}}}}, "eagle_aux_hidden_state_layer_ids"},
           Case{{{"num_aux_hidden_states", 2}}, "num_aux_hidden_states"},
           Case{{{"efficient_lm_head_config", {{"type", "full"}}}}, "efficient_lm_head_config"},
           Case{{{"efficient_lm_head_config", {{"rank", true}}}}, "efficient_lm_head_config"},
           Case{{{"efficient_lm_head_config", {{"num_candidates", 0}}}}, "efficient_lm_head_config"},
           Case{{{"efficient_lm_head_config", nullptr}}, "efficient_lm_head_config"},
           Case{{{"rope_parameters", {{"rope_type", "yarn"}}}}, "rope_parameters"},
           Case{{{"rope_parameters", {{"factor", 4.0}}}}, "rope_parameters"},
           Case{{{"rope_is_neox_style", false}}, "NeoX"},
           Case{{{"sliding_window", nullptr}}, "a sliding layer without its window"},
           Case{{{"layer_types", {"full_attention", "full_attention"}}}, "layer_types (one)"},
           Case{{{"layer_types", {"full_attention"}}}, "layer type"},  // full beside use_sliding_window
       })
    refused(edited(published, c.patch), c.because, "an EAGLE-4 config with " + c.patch.dump());
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  dflash2();
  dspark();
  eagle4();
  return flyx::test::finish("drafter_configs_test");
}
