// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// --auto's choice of a load's setup (core/plan/auto_config.h) from given measurements and quotes: the model a record
// is of, which K/V formats a level allows, the order they are tried in, which one a machine's quotes take, where block
// drafters nobody named stay, and where the MTP layer beside them does, the engine's model for each setup and the
// rounds its drafters are weighed by; the records kept under the architecture a file opens as.
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/model.h"
#include "core/plan/auto_config.h"
#include "tests/common/check.h"

using namespace flyx::plan;
using flyx::interfaces::LayerBlocks;
using flyx::kv_storage::KvFormat;
using flyx::test::check;

namespace {

constexpr int kFull = 262144;
constexpr uint64_t kMiB = 1 << 20;
const ModelShape kModel{"arch", 5120, 64, 24, 4, 256, 0}, kKin{"arch", 2560}, kOther{"other", 5120};
// The models measured, as model_shape reads them.
const ModelShape kQwen38{"qwen35", 5120, 64, 24, 4, 256, 0}, kMuse{"muse-glimmer", 6656, 52, 32, 2, 128, 0},
                 kInkling2Mini{"inkling2_loop", 2304, 48, 24, 8, 128, 128},
                 kQwen4{"qwen4exp", 2048, 40, 16, 2, 256, 256}, kNano{"nemochonk", 3072, 40, 16, 1, 256, 512};

// A model as model_shape reads it: its blocks, and each layer's mixer and FFN among them.
class Described final : public flyx::interfaces::Model {
 public:
  Described(int hidden, std::vector<flyx_block> blocks, std::vector<LayerBlocks> layers)
      : blocks_(std::move(blocks)), layers_(std::move(layers)) {
    desc_.hidden = hidden;
    desc_.n_blocks = int32_t(blocks_.size());
    desc_.blocks = blocks_.data();
  }
  Described(const Described&) = delete;
  Described& operator=(const Described&) = delete;
  const flyx_model_desc& desc() const override { return desc_; }
  int target_layers() const override { return int(layers_.size()); }
  LayerBlocks layer_blocks(int layer) const override { return layers_[size_t(layer)]; }
  int drafters() const override { return 0; }
  const char* drafter_name(int) const override { return "none"; }
  const char* drafter() const override { return "none"; }
  std::vector<int> draft_widths(int) const override { return {}; }
  int block_drafts(int) const override { return 0; }
  int trained_ctx() const override { return 0; }
  KvFormat default_kv_format() const override { return KvFormat::fp8; }
  std::vector<flyx_node> prefill_program() const override { return {}; }
  std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }

 private:
  flyx_model_desc desc_{};
  std::vector<flyx_block> blocks_;
  std::vector<LayerBlocks> layers_;
};

flyx_block block_of(int32_t kind) {
  flyx_block b{};
  b.kind = kind;
  return b;
}

// window 0: over the whole context
flyx_block attention(int heads, int kv_heads, int head_dim, int window = 0) {
  flyx_block b = block_of(FLYX_BLOCK_ATTN);
  b.attn.n_heads = heads;
  b.attn.n_kv = kv_heads;
  b.attn.head_dim = head_dim;
  b.attn.window = window;
  return b;
}

flyx_block relative_attention(int heads, int kv_heads, int head_dim, int window = 0) {
  flyx_block b = block_of(FLYX_BLOCK_REL_ATTN);
  b.rel_attn.n_heads = heads;
  b.rel_attn.n_kv = kv_heads;
  b.rel_attn.head_dim = head_dim;
  b.rel_attn.window = window;
  return b;
}

// `layers` layers, every fourth of mixer 1 and the others of mixer 0, each with FFN 2.
std::vector<LayerBlocks> every_fourth(int layers) {
  std::vector<LayerBlocks> out;
  for (int l = 0; l < layers; ++l) out.push_back({l % 4 == 3 ? 1 : 0, 2});
  return out;
}

// Measured and checked to the full context; the other model of the architecture not checked, and worse.
constexpr KvSetup kFp8{KvFormat::fp8, false}, kCopy{KvFormat::fp8, true}, kNvfp4{KvFormat::nvfp4, false};
const std::vector<PrecisionRecord> kVerified = {{kModel, kNvfp4, 0.006, 0, 8192, kFull},
                                                {kKin, kNvfp4, 0.02, 0, 4096, 0}};
const std::vector<PrecisionRecord> kBoth = {{kModel, kNvfp4, 0.006, 0, 8192, kFull},
                                            {kModel, kCopy, 0.008, 0, kFull, kFull}};

SetupFacts facts(AutoLevel level = AutoLevel::kDefault) {
  SetupFacts f;
  f.level = level;
  f.model = kModel;
  f.ctx = kFull;
  f.copy_allowed = true;
  return f;
}

std::string names(const std::vector<SetupOption>& options) {
  std::string all;
  for (const SetupOption& o : options) all += (all.empty() ? "" : " | ") + setup_name(o.setup) + (o.fallback ? "?" : "");
  return all;
}

// off_start, off_end: what a round reads over the link where a conversation starts, and where the context ends.
SetupQuote quote(int ctx, double start_ms, double end_ms, bool all_on_gpu, uint64_t off_start = 0,
                 uint64_t off_end = 0) {
  return {ctx, ctx, start_ms, end_ms, off_start, off_end, all_on_gpu};
}

// A model's shape from its description: the measured models take their records, another model of the architecture
// as wide but of other layers or attention does not.
void test_model_shape() {
  const flyx_block gdn = block_of(FLYX_BLOCK_GDN), mlp = block_of(FLYX_BLOCK_MLP);
  // Qwen3.8-27B: gated delta nets, every fourth layer of attention.
  const Described qwen38(5120, {gdn, attention(24, 4, 256), mlp}, every_fourth(64));
  std::string arch = "qwen35";
  const ModelShape qwen38_shape = model_shape(arch, qwen38);
  arch[0] = 'x';
  check(qwen38_shape.arch == "qwen35", "the shape keeps the canonical name after the caller reuses its buffer");
  check(qwen38_shape == kQwen38, "Qwen3.8-27B's shape: its layers, and its attention's heads and head dim");
  check(kv_precision(AutoLevel::kDefault, qwen38_shape, kNvfp4, kFp8, kFull).verified,
        "Qwen3.8-27B's records, verified to its full context");
  const Described shallower(5120, {gdn, attention(24, 4, 256), mlp}, every_fourth(48));
  const ModelShape kin = model_shape("qwen35", shallower);
  check(!kv_precision(AutoLevel::kDefault, kin, kNvfp4, kFp8, kFull).allowed &&
            kv_precision(AutoLevel::kAggressive, kin, kNvfp4, kFp8, kFull).allowed,
        "another Qwen3.5 as wide, of fewer layers: its architecture's records, aggressive alone");
  // Muse-Glimmer-1.5-30B: sliding layers, every fourth over the whole context (the sliding ones given other heads here,
  // which the shape passes over).
  const flyx_block sliding = attention(16, 8, 64, 2048), global = attention(32, 2, 128);
  const Described muse(6656, {sliding, global, mlp}, every_fourth(52));
  const ModelShape muse_shape = model_shape("muse-glimmer", muse);
  check(muse_shape == kMuse && draft_tokens(muse_shape, "dflash2") > 0,
        "Muse-Glimmer-1.5-30B's shape, past its sliding layers: its DFlash2 rounds");
  const Described muse_kin(6656, {sliding, global, mlp}, every_fourth(40));
  check(draft_tokens(model_shape("muse-glimmer", muse_kin), "dflash2") == 0, "another Muse Glimmer's rounds: none");
  // The heads of the first layer over the whole context, past a sliding one of other heads; the most experts of any.
  flyx_block few = block_of(FLYX_BLOCK_MOE), many = block_of(FLYX_BLOCK_MOE);
  few.moe.n_experts = 16;
  many.moe.n_experts = 64;
  const Described relative(2048, {relative_attention(16, 8, 128, 1024), relative_attention(32, 4, 64), few, many, gdn},
                           {{0, 2}, {4, 3}, {1, 2}, {1, 3}});
  check(model_shape("arch", relative) == ModelShape{"arch", 2048, 4, 32, 4, 64, 64},
        "relative attention past a sliding layer and a gated delta net, two MoE layers");
}

void test_levels() {
  AutoLevel level = AutoLevel::kDefault;
  check(parse_auto_level("aggressive", &level) && level == AutoLevel::kAggressive && !parse_auto_level("fast", &level),
        "the levels' words");
  const auto allowed = [](AutoLevel l, ModelShape m, int ctx, const std::vector<PrecisionRecord>& r) {
    return kv_precision(l, m, kNvfp4, kFp8, ctx, r).allowed;
  };
  const auto kD = AutoLevel::kDefault, kA = AutoLevel::kAggressive;
  check(allowed(kD, kModel, kFull, kVerified) && !allowed(kD, kModel, kFull + 1, kVerified),
        "default: to the context verified and no further");
  check(allowed(kA, kModel, kFull + 1, kVerified), "aggressive: past it too");
  check(!allowed(kD, kKin, 1024, kVerified) && allowed(kA, kKin, 1024, kVerified),
        "a model measured but not verified: aggressive alone");
  check(!allowed(kD, {"arch", 64}, 1024, kVerified) && allowed(kA, {"arch", 64}, 1024, kVerified),
        "another model of the architecture: aggressive alone");
  for (int ModelShape::*field : {&ModelShape::layers, &ModelShape::heads, &ModelShape::kv_heads,
                                 &ModelShape::head_dim, &ModelShape::experts}) {
    ModelShape kin = kModel;
    kin.*field += 8;
    check(!allowed(kD, kin, 1024, kVerified) && allowed(kA, kin, 1024, kVerified),
          "as wide as the model verified, other layers, heads, K/V heads, head dim or experts: aggressive alone");
  }
  check(!allowed(kA, kOther, 1024, kVerified), "an architecture never measured: at no level");
  const std::vector<PrecisionRecord> lossy = {{kModel, kNvfp4, 0.012, 0, kFull, kFull}};
  const std::vector<PrecisionRecord> noisy = {{kModel, kNvfp4, 0.012, 0.013, kFull, kFull}};
  const std::vector<PrecisionRecord> worse = {{kModel, kNvfp4, 0.031, 0, kFull, kFull}};
  check(!allowed(kD, kModel, 1024, lossy) && allowed(kA, kModel, 1024, lossy), "default's loss is under 0.01");
  check(allowed(kD, kModel, 1024, noisy), "or within the model's own noise");
  check(!allowed(kA, kModel, 1024, worse), "aggressive's is under 0.03");
  // A loss is counted from the model's own format read exactly, measured in the same runs.
  const std::vector<PrecisionRecord> over_fp8 = {{kModel, kFp8, 0.014, 0.008, kFull, kFull},
                                                 {kModel, kNvfp4, 0.015, 0.008, kFull, kFull}};
  check(allowed(kD, kModel, 1024, over_fp8) && !allowed(kD, kModel, 1024, {over_fp8[1]}),
        "default: 0.001 over FP8, not the 0.015 against binary16");
  const std::string why = kv_precision(kD, kModel, kNvfp4, kFp8, 1024, over_fp8).why;
  check(why.find("0.0010 more than FP8 K/V") != std::string::npos, "the log names the loss and what it counts from");
  const std::vector<PrecisionRecord> copy_over = {{kModel, kFp8, 0.014, 0.008, kFull, kFull},
                                                  {kModel, kCopy, 0.025, 0.008, kFull, kFull}};
  check(!kv_precision(kD, kModel, kCopy, kFp8, 1024, copy_over).allowed &&
            kv_precision(kA, kModel, kCopy, kFp8, 1024, copy_over).allowed,
        "0.011 over FP8: aggressive alone");
  const std::vector<PrecisionRecord> texts = {{kModel, kFp8, 0.014, 0.008, kFull, kFull, "code"},
                                              {kModel, kNvfp4, 0.015, 0.008, kFull, kFull, "code"},
                                              {kModel, kFp8, 0.002, 0.002, kFull, kFull, "prose"},
                                              {kModel, kNvfp4, 0.013, 0.002, kFull, kFull, "prose"}};
  check(!allowed(kD, kModel, 1024, texts) &&
            kv_precision(kD, kModel, kNvfp4, kFp8, 1024, texts).why.find("0.0110 more than FP8 K/V on prose") !=
                std::string::npos,
        "a loss text by text: the largest, not the largest KL's");
  const std::vector<PrecisionRecord> kin_base = {{kKin, kFp8, 0.014, 0, kFull, 0}, {kKin, kNvfp4, 0.02, 0, kFull, 0},
                                                 {kModel, kFp8, 0.001, 0, kFull, kFull}};
  check(kv_precision(kA, {"arch", 64}, kNvfp4, kFp8, 1024, kin_base).why.find("0.0060 more") != std::string::npos,
        "another model's record: the base of its own runs");
  const auto whole = [](const ModelShape& m) {
    return !m.arch.empty() && m.hidden > 0 && m.layers > 0 && m.heads > 0 && m.kv_heads > 0 && m.head_dim > 0;
  };
  for (const PrecisionRecord& r : precision_records())
    check(r.kl > 0 && r.measured_ctx > 0 && r.verified_ctx >= 0 && whole(r.model),
          "a record is a measurement, of a model's whole shape");
  for (const DraftRecord& r : draft_records())
    check(r.tokens_per_round >= 1 && whole(r.model), "a drafter's record is a measurement, of a model's whole shape");
}

// Prompt passes' attention inputs in e4m3: allowed by the records of them over the K/V setup taken, which say nothing of
// the K/V setup itself, their loss counted from the model's own format with the backend's rounding.
void test_prompt_e4m3() {
  const auto kD = AutoLevel::kDefault, kA = AutoLevel::kAggressive;
  const std::vector<PrecisionRecord> records = {
      {kModel, kFp8, 0.014, 0.008, kFull, kFull, "code"},
      {kModel, kFp8, 0.032, 0.008, kFull, 0, "code", PromptInputs::kE4m3},
      {kModel, kFp8, 0.002, 0.002, kFull, kFull, "prose"},
      {kModel, kFp8, 0.006, 0.002, kFull, 0, "prose", PromptInputs::kE4m3}};
  const PromptPrecision a = prompt_precision(kA, kModel, kFp8, kFp8, 1024, {}, records);
  check(a.e4m3 && a.why.find("0.0180 more than FP8 K/V on code") != std::string::npos,
        "aggressive: 0.018 over FP8 read with the backend's rounding, the larger text's");
  check(!prompt_precision(kD, kModel, kFp8, kFp8, 1024, {}, records).e4m3, "default: not verified");
  check(!prompt_precision(kA, kModel, kNvfp4, kFp8, 1024, {}, records).e4m3, "over other K/V: not measured");
  check(!kv_precision(kA, kModel, kNvfp4, kFp8, 1024, records).allowed &&
            kv_precision(kA, kModel, kFp8, kFp8, 1024, records).why.find("e4m3") == std::string::npos,
        "a K/V setup's own verdict reads no record of e4m3 prompts");
  const std::vector<PrecisionRecord> worse = {{kModel, kFp8, 0.002, 0.002, kFull, kFull, "code"},
                                              {kModel, kFp8, 0.035, 0.002, kFull, 0, "code", PromptInputs::kE4m3}};
  check(!prompt_precision(kA, kModel, kFp8, kFp8, 1024, {}, worse).e4m3, "aggressive's is under 0.03");
  check(prompt_precision(kD, kQwen38, kFp8, kFp8, 262144).e4m3,
        "Qwen3.8-27B's records: e4m3 prompts over FP8 K/V, verified at its whole context");
  const PromptPrecision qwen = prompt_precision(kD, kQwen38, kNvfp4, kFp8, 262144);
  check(qwen.e4m3 && qwen.why.find("0.0025 more than FP8 K/V on prose") != std::string::npos,
        "and over NVFP4 K/V, their loss counted from FP8's");
  check(prompt_precision(kA, kQwen38, kCopy, kFp8, 262144).e4m3 &&
            !prompt_precision(kD, kQwen38, kCopy, kFp8, 262144).e4m3,
        "and through the 2-bit copy, whose recall and tasks were not run with them: aggressive only");
  const PromptPrecision inkling = prompt_precision(kA, kInkling2Mini, kFp8, kFp8, 262144);
  check(inkling.e4m3 && inkling.why.find("0.0003 less than FP8 K/V on prose") != std::string::npos &&
            !prompt_precision(kD, kInkling2Mini, kFp8, kFp8, 262144).e4m3,
        "Inkling-2-Mini's records: e4m3 prompts over FP8 K/V, closer to exact than FP8 alone, aggressive only");
  const PromptPrecision muse = prompt_precision(kA, kMuse, kNvfp4, kNvfp4, 262144);
  check(muse.e4m3 && muse.why.find("0.0007 more than NVFP4 K/V on prose") != std::string::npos,
        "Muse-Glimmer-1.5-30B's records: e4m3 prompts over its own NVFP4 K/V");
  const KvSetup own{KvFormat::binary16, false};
  const auto nano = prompt_precision(kA, kNano, own, own, 262144, {std::nullopt, false});
  check(nano.e4m3 && !nano.mxfp8 && nano.why.find("KL 0.0022 on code") != std::string::npos &&
            !prompt_precision(kD, kNano, own, own, 262144).e4m3,
        "Mistral 5 Nano's records: its index scores in e4m3 over its own binary16 K/V, aggressive only");
}

// ... and the routed experts' inputs in MXFP8 beside them: by the records of the two together alone.
void test_prompt_mxfp8() {
  const auto kD = AutoLevel::kDefault, kA = AutoLevel::kAggressive;
  const std::vector<PrecisionRecord> records = {
      {kModel, kFp8, 0.014, 0.008, kFull, kFull, "code"},
      {kModel, kFp8, 0.020, 0.008, kFull, 0, "code", PromptInputs::kE4m3},
      {kModel, kFp8, 0.026, 0.008, kFull, 0, "code", PromptInputs::kE4m3Mxfp8}};
  const auto a = prompt_precision(kA, kModel, kFp8, kFp8, 1024, {}, records);
  check(a.e4m3 && a.mxfp8 && a.why.find("0.0120 more than FP8 K/V on code") != std::string::npos,
        "aggressive: the joint rounding's loss over FP8 read with the backend's rounding");
  check(!prompt_precision(kD, kModel, kFp8, kFp8, 1024, {}, records).mxfp8, "default: not verified");
  const auto attention = prompt_precision(kA, kModel, kFp8, kFp8, 1024, {}, std::span(records).first(2));
  check(attention.e4m3 && !attention.mxfp8 && attention.why.find("0.0060 more") != std::string::npos,
        "e4m3 attention's records say nothing of MXFP8 experts");
  const auto joint_only = std::span(records).last(1);
  const auto unmeasured = prompt_precision(kA, kModel, kFp8, kFp8, 1024, {}, joint_only);
  check(!unmeasured.e4m3 && !unmeasured.mxfp8 && unmeasured.why.empty(),
        "a joint record alone allows neither automatic rounding");
  const auto forced = prompt_precision(kA, kModel, kFp8, kFp8, 1024, {true, std::nullopt}, joint_only);
  check(forced.e4m3 && forced.mxfp8 && forced.why.find("KL 0.0260") != std::string::npos,
        "named e4m3 lets the joint record decide MXFP8");

  const KvSetup own{KvFormat::binary16, false};
  const auto nano = prompt_precision(kA, kNano, own, own, kFull);
  check(nano.e4m3 && nano.mxfp8 && nano.why.find("KL 0.0023 on code") != std::string::npos &&
            !prompt_precision(kD, kNano, own, own, kFull).mxfp8,
        "Mistral 5 Nano's records: MXFP8 experts over its own binary16 K/V, aggressive only");
  const auto nano_fp8 = prompt_precision(kA, kNano, kFp8, own, kFull);
  check(nano_fp8.e4m3 && nano_fp8.mxfp8 && nano_fp8.why.find("KL 0.0030 on code") != std::string::npos &&
            !prompt_precision(kD, kNano, kFp8, own, kFull).mxfp8,
        "and over FP8 K/V");
  const auto off = prompt_precision(kA, kNano, kFp8, own, kFull, {false, std::nullopt});
  check(!off.e4m3 && !off.mxfp8 && off.why.empty(), "disabling e4m3 also disables automatic MXFP8");
  const auto experts = prompt_precision(kA, kNano, kFp8, own, kFull, {false, true});
  check(!experts.e4m3 && experts.mxfp8 && experts.why.empty(), "explicit MXFP8 alone wins without a joint KL claim");
}

void test_setups() {
  SetupFacts f = facts();
  check(names(load_setups(f, kVerified)) == "FP8 K/V | binary16 K/V? | NVFP4 K/V", "the least lossy first");
  check(names(load_setups(f, {})) == "FP8 K/V | binary16 K/V?", "nothing measured: nothing lossier");
  f.copy_named = true;
  f.copy_allowed = false;
  check(names(load_setups(f, kVerified)) == "FP8 K/V | binary16 K/V?", "strata reads named: no 4-bit K/V");
  f = facts();
  check(names(load_setups(f, kBoth)) ==
            "FP8 K/V | binary16 K/V? | NVFP4 K/V | FP8 K/V in host memory read through a 2-bit copy",
        "the copy measured: a setup of its own, after the setup that loses less");
  const std::vector<PrecisionRecord> copy_first = {{kModel, kNvfp4, 0.008, 0, 8192, kFull},
                                                   {kModel, kCopy, 0.006, 0, kFull, kFull}};
  check(names(load_setups(f, copy_first)) ==
            "FP8 K/V | binary16 K/V? | FP8 K/V in host memory read through a 2-bit copy | NVFP4 K/V",
        "the lossy setups in order of their measured loss");
  SetupFacts qwen38 = facts(AutoLevel::kAggressive);
  qwen38.model = kQwen38;
  check(names(load_setups(qwen38)) ==
            "FP8 K/V | binary16 K/V? | NVFP4 K/V | FP8 K/V in host memory read through a 2-bit copy",
        "Qwen3.8-27B's records, aggressive: NVFP4 K/V adds 0.0024 to FP8's KL, the copy 0.0105");
  qwen38.level = AutoLevel::kDefault;
  check(names(load_setups(qwen38)) == "FP8 K/V | binary16 K/V? | NVFP4 K/V",
        "and default: the copy's loss is past 0.01");
  f.kv_given = true;
  check(names(load_setups(f, kVerified)) == "FP8 K/V", "--kv named: that one, no fallback");
  check(names(load_setups(f, kBoth)) == "FP8 K/V | FP8 K/V in host memory read through a 2-bit copy",
        "--kv named: how it is read stays open");
  f = facts();
  f.kv = KvFormat::nvfp4;
  check(names(load_setups(f, kBoth)) == "NVFP4 K/V | FP8 K/V? | binary16 K/V?",
        "a model that starts from 4-bit K/V: the finer formats where it does not open");
  f = facts(AutoLevel::kAggressive);
  f.kv = KvFormat::binary16;
  f.model = kNano;
  f.copy_allowed = false;
  check(names(load_setups(f)) == "binary16 K/V | FP8 K/V",
        "Mistral 5 Nano, whose own K/V are binary16, aggressive: FP8, by its records");
  f.level = AutoLevel::kDefault;
  check(names(load_setups(f)) == "binary16 K/V", "and default: FP8 not verified");
  f = facts();
  f.draft_trees = true;
  f.kv_given = true;
  check(names(load_setups(f, kVerified)) == "FP8 K/V with draft trees | FP8 K/V", "trees by default may go");
  f.draft_trees_given = true;
  check(names(load_setups(f, kVerified)) == "FP8 K/V with draft trees", "trees asked for stay");

  f = facts();
  f.kv_given = true;
  f.block_drafters_offered = true;
  check(names(load_setups(f, kVerified)) == "FP8 K/V | FP8 K/V, no block drafter",
        "block drafters nobody named: each setup without them next");
  f.draft_trees = true;
  check(names(load_setups(f, kVerified)) == "FP8 K/V with draft trees | FP8 K/V | FP8 K/V, no block drafter",
        "trees by default are their drafters'");
  f.draft_trees_given = true;
  check(names(load_setups(f, kBoth)) == "FP8 K/V with draft trees | FP8 K/V with draft trees, no block drafter",
        "trees asked for: with the MTP layer too, and no copy");

  f = facts();
  f.kv_given = true;
  f.block_drafters_offered = true;
  f.mtp_layer_offered = true;
  check(names(load_setups(f, kVerified)) == "FP8 K/V | FP8 K/V, no MTP layer | FP8 K/V, no block drafter",
        "the MTP layer beside them measured: each setup with them also without it, next");
  f.draft_trees = true;
  check(names(load_setups(f, kVerified)) ==
            "FP8 K/V with draft trees | FP8 K/V with draft trees, no MTP layer | FP8 K/V | FP8 K/V, no MTP layer | FP8 "
            "K/V, no block drafter",
        "trees and chains alike");
}

// Opens every setup next() gives with its quote, `open` first (what the engine does to open it), and refuses what does
// not load as Engine::load refuses it: a setup without a quote, and one take() passes over where the search is still
// undecided() (its load fails: another setup is tried).  The setup taken.
LoadSetup walk(SetupSearch& search, const std::vector<std::pair<LoadSetup, SetupQuote>>& machine,
               const std::function<void(const LoadSetup&)>& open = {}) {
  while (const LoadSetup* s = search.next()) {
    const LoadSetup setup = *s;
    if (open) open(setup);
    const SetupQuote* q = nullptr;
    for (const auto& [at, quoted] : machine)
      if (at == setup) q = &quoted;
    if (!q) search.refuse(SetupSearch::Refusal::kLoad, setup_name(setup) + " does not fit");
    else if (search.take(*q)) return setup;
    else if (search.undecided()) search.refuse(SetupSearch::Refusal::kLoad, "another setup is tried");
  }
  return {};
}

// FP8 K/V in place of a model's own binary16: cheaper prompts, taken where its rounds are no slower.
void test_cheaper_prompts() {
  const LoadSetup own{{KvFormat::binary16, false}}, fp8{kFp8};
  const auto search = [](AutoLevel level, double loss) {
    SetupFacts f = facts(level);
    f.kv = KvFormat::binary16;
    f.copy_allowed = false;
    return SetupSearch(load_setups(f, std::vector<PrecisionRecord>{{kModel, kFp8, loss, 0, kFull, kFull, "code"}}), f.ctx);
  };
  const auto kA = AutoLevel::kAggressive;
  const SetupQuote base = quote(kFull, 10, 12, false);
  SetupSearch same = search(kA, 0.003);
  check(walk(same, {{own, base}, {fp8, quote(kFull, 10, 12, false)}}) == fp8, "rounds as fast: FP8");
  SetupSearch slower = search(kA, 0.003);
  check(walk(slower, {{own, base}, {fp8, quote(kFull, 10, 12.1, false)}}) == own, "rounds slower: the model's own");
  SetupSearch shorter = search(kA, 0.003);
  check(walk(shorter, {{own, base}, {fp8, quote(kFull / 2, 9, 11, false)}}) == own, "a shorter context: the model's own");
  SetupSearch lossy = search(kA, 0.02);
  check(walk(lossy, {{own, base}, {fp8, quote(kFull, 10, 12, false)}}) == own, "a loss past 0.01: faster rounds alone");
  SetupSearch by_default = search(AutoLevel::kDefault, 0.003);
  check(walk(by_default, {{own, base}, {fp8, quote(kFull, 10, 12, false)}}) == own, "default: faster rounds alone");
  SetupFacts qwen = facts(kA);
  qwen.model = kQwen38;
  const auto options = load_setups(qwen);
  check(std::none_of(options.begin(), options.end(), [](const SetupOption& o) { return o.cheaper_prompts; }),
        "a model whose own K/V are FP8: no setup is taken for its prompts");
}

void test_search() {
  const LoadSetup fp8{kFp8}, trees{kFp8, true}, nvfp4{kNvfp4}, wide{{KvFormat::binary16, false}},
      copy{kCopy};
  const auto search = [&](SetupFacts f = facts(), const std::vector<PrecisionRecord>& r = kVerified) {
    return SetupSearch(load_setups(f, r), f.ctx);
  };
  {
    SetupSearch s = search();
    check(walk(s, {{fp8, quote(kFull, 10, 12, true)}, {nvfp4, quote(kFull, 5, 6, true)}}) == fp8 && s.opened() == 1 &&
              s.chosen() && s.reason().empty(),
          "all on the GPU: the first setup, one open");
  }
  {
    SetupSearch s = search(facts(), {});
    check(walk(s, {{fp8, quote(kFull, 10, 40, false)}}) == fp8 && s.opened() == 1 && s.chosen() && s.reason().empty(),
          "nothing lossier measured, K/V off the GPU: the first setup, one open, no line (a fallback adds nothing)");
  }
  {
    SetupSearch s = search();
    check(walk(s, {{fp8, quote(kFull, 10, 40, false)}, {nvfp4, quote(kFull, 10, 14, true)}}) == nvfp4 &&
              s.opened() == 2 && s.reason().find("KL 0.0060") != std::string::npos,
          "K/V off the GPU: the smaller format where it keeps it there");
  }
  {
    SetupSearch s = search();
    check(walk(s, {{fp8, quote(kFull, 10, 40, false)}, {nvfp4, quote(kFull, 10, 39, false)}}) == fp8 &&
              s.opened() == 3,
          "no precision given for a gain of 2%: the first setup, opened again");
  }
  {
    SetupSearch s = search();
    check(walk(s, {{fp8, quote(90000, 10, 12, true)}, {nvfp4, quote(150000, 10, 13, true)}}) == nvfp4,
          "a context longer by far, rounds as fast");
  }
  {
    SetupSearch s = search();
    check(walk(s, {{fp8, quote(255000, 10, 12, true)}, {nvfp4, quote(kFull, 10, 12, true)}}) == fp8 &&
              s.opened() == 3 && s.reason().find("FP8 K/V (255000 tokens") != std::string::npos,
          "a context longer by less than 5%, rounds as fast: the first setup, opened again");
  }
  {
    SetupSearch s = search();
    check(walk(s, {{nvfp4, quote(kFull, 10, 14, true)}}) == nvfp4 && s.reason().find("does not fit") != std::string::npos,
          "the context fits the smaller format alone");
  }
  {
    SetupSearch s = search();
    walk(s, {});
    check(!s.chosen() && !s.undecided() && !s.next() && s.refusal() == "FP8 K/V does not fit" && s.opened() == 2,
          "nothing fits: the first setup's reason, binary16 not tried");
  }
  {
    SetupSearch s = search();
    check(walk(s, {{nvfp4, quote(kFull, 10, 14, true)}}) == nvfp4 && s.chosen(), "FP8 does not fit: NVFP4 taken");
    s.refuse(SetupSearch::Refusal::kLoad, "reading the weights failed");
    check(!s.chosen() && !s.undecided() && !s.next() && s.refusal() == "reading the weights failed",
          "the setup taken does not load: the search fails with that load's own reason");
  }
  {
    SetupSearch s = search();
    check(*s.next() == fp8, "FP8 first");
    s.refuse(SetupSearch::Refusal::kFormat, "no FP8 kernels");
    check(*s.next() == wide && !s.take(quote(kFull, 10, 40, false)) && *s.next() == nvfp4,
          "FP8 refused by the backend: binary16, then what is lossier");
  }
  {
    SetupSearch s = search(facts(), kBoth);
    s.next();
    s.refuse(SetupSearch::Refusal::kFormat, "no FP8 kernels");
    check(*s.next() == wide && !s.take(quote(kFull, 10, 40, false)) && *s.next() == nvfp4 &&
              !s.take(quote(kFull, 10, 39, false)) && *s.next() == wide,
          "a format refused is not tried again through its copy");
  }
  {
    SetupFacts f = facts();
    f.kv = KvFormat::nvfp4;
    SetupSearch s = search(f);
    check(*s.next() == nvfp4, "the model's 4-bit K/V first");
    s.refuse(SetupSearch::Refusal::kFormat, "no NVFP4 kernels");
    check(*s.next() == fp8, "then FP8");
    s.refuse(SetupSearch::Refusal::kFormat, "no FP8 kernels");
    check(*s.next() == wide && s.take(quote(kFull, 10, 40, false)), "then binary16");
  }
  {
    SetupSearch s = search(facts(), kBoth);
    SetupQuote split = quote(kFull, 10, 37, false);
    split.kv_on_gpu = 57344;
    check(walk(s, {{fp8, quote(kFull, 10, 160, false)}, {copy, split}, {nvfp4, quote(kFull, 10, 80, false)}}) == copy &&
              s.opened() == 3 && s.reason().find("57344 of them on the GPU") != std::string::npos,
          "the copy where it is the fastest");
  }
  {
    SetupSearch s = search(facts(), kBoth);
    SetupQuote split = quote(kFull, 10, 13.5, false);
    split.kv_on_gpu = 57344;
    check(walk(s, {{fp8, quote(kFull, 10, 40, false)}, {copy, split}, {nvfp4, quote(kFull, 10, 14, true)}}) == nvfp4 &&
              s.opened() == 2 && s.chosen(),
          "4-bit K/V all on the GPU: taken before the copy that loses more, its rounds within 5%");
  }
  SetupFacts with_trees = facts();
  with_trees.draft_trees = true;
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, quote(kFull, 10, 12, true)}, {fp8, quote(kFull, 8, 9, true)}}) == trees && s.opened() == 1,
          "every weight on the GPU beside the trees: trees");
  }
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, quote(kFull, 10, 12, false, 512 * kMiB)}, {fp8, quote(kFull, 8, 9, true)}}) == fp8 &&
              s.reason().find("draft trees left out") != std::string::npos,
          "weights off the GPU beside the trees, none with chains: chains");
  }
  // Some off the GPU with chains as well: whichever has the longer context or the faster rounds, the trees where
  // neither is better by 5%.
  const SetupQuote trees_off = quote(kFull, 10, 14, false, 500 * kMiB, 900 * kMiB);
  {
    SetupSearch s = search(with_trees, {});
    check(walk(s, {{trees, trees_off}, {fp8, quote(kFull, 10, 13, false, 400 * kMiB, 800 * kMiB)}}) == trees &&
              s.opened() == 3 && s.reason().find("draft trees left out") == std::string::npos,
          "weights off the GPU with chains too, their rounds 4% faster: trees, opened again");
  }
  {
    SetupSearch s = search(with_trees, {});
    check(walk(s, {{trees, trees_off}, {fp8, quote(kFull, 9, 12, false, 0, 400 * kMiB)}}) == fp8 && s.opened() == 2 &&
              s.reason().find("draft trees left out: with them 500 MiB more read over the link a round where a "
                              "conversation starts") != std::string::npos,
          "weights off the GPU with chains too, their rounds 12% faster: chains, the line saying what trees cost");
  }
  {
    SetupSearch s = search(with_trees, {});
    check(walk(s, {{trees, trees_off}, {fp8, quote(kFull, 9, 12, false, 500 * kMiB, 900 * kMiB)}}) == fp8 &&
              s.reason().find("draft trees left out: rounds of 10.5 ms with chains against 12.0") != std::string::npos,
          "as much off the GPU with chains, their rounds faster: chains, the line saying so");
  }
  {
    SetupSearch s = search(with_trees, {});
    check(walk(s, {{trees, trees_off}}) == trees && s.opened() == 3 && s.chosen(),
          "chains that do not load: the trees stand");
  }
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, trees_off}, {fp8, quote(kFull, 10, 14, false, 500 * kMiB, 900 * kMiB)},
                   {{kNvfp4, true}, quote(kFull, 9, 9, false, 100 * kMiB, 200 * kMiB)},
                   {nvfp4, quote(kFull, 9, 9, true)}}) == nvfp4 &&
              s.opened() == 4 && s.chosen(),
          "the trees kept in FP8, chains in NVFP4 holding everything and faster: those");
  }
}

// Block drafters nobody named stay where the model drafts nothing without them and they cost it nothing on the GPU,
// against the same caches without them, or where the rounds of both, measured on the model, give more tokens a second
// with them; beside the model's MTP layer a setup that holds everything with them is weighed so too.
void test_block_drafters() {
  const std::vector<DraftRecord> rounds = {
      {kModel, "dflash2", 3.6, "code"}, {kModel, "dflash2", 2.9, "prose"}, {kKin, "dflash2", 5, "code"}};
  check(draft_tokens(kModel, "dflash2", rounds) == 2.9 && draft_tokens(kModel, "mtp+dflash2", rounds) == 0 &&
            draft_tokens(kOther, "dflash2", rounds) == 0 && draft_tokens(kModel, "", rounds) == 1,
        "a round's tokens: the least measured on the model with those drafters, a token without one");
  ModelShape as_wide = kModel;
  as_wide.experts = 128;
  check(draft_tokens(as_wide, "dflash2", rounds) == 0, "another model of the architecture as wide: none measured");
  const LoadSetup fp8{kFp8}, fp8_mtp{kFp8, false, false}, nvfp4{kNvfp4}, nvfp4_mtp{kNvfp4, false, false}, copy{kCopy},
      copy_mtp{kCopy, false, false};
  SetupFacts f = facts();
  f.kv_given = true;
  f.block_drafters_offered = true;
  const auto search = [](const SetupFacts& facts) { return SetupSearch(load_setups(facts, kVerified), facts.ctx); };
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(kFull, 10, 12, true)}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8 &&
              s.opened() == 1 && s.reason().empty(),
          "all on the GPU beside them: kept, one open");
  }
  {
    SetupSearch s(load_setups(f, kVerified), f.ctx,
                  offered_draft_tokens(kMuse, "dflash2", "", "dflash2"));
    check(walk(s, {{fp8, quote(kFull, 10, 12, true)}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8 &&
              s.opened() == 1 && s.reason().empty(),
          "Muse Glimmer's rounds measured, no MTP layer: all on the GPU beside DFlash2, kept at one open");
  }
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(kFull, 10, 12, false, 800 * kMiB)}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8_mtp &&
              s.opened() == 2 &&
              s.reason().find("block drafters left out: with them 800 MiB more read over the link a round where a "
                              "conversation starts, their rounds not measured on the model") != std::string::npos,
          "weights pushed off the GPU: left out, the line saying their rounds were not measured");
  }
  {
    // Rounds nobody measured on the model, rated by the quotes at both ends of the context (Inkling-2-Mini NVFP4 with
    // DSpark on a 16 GB card: weights pushed off the GPU, and still more tokens a second with it).
    const auto rated = [](SetupQuote q, double start, double end) {
      q.start_rate = start;
      q.end_rate = end;
      return q;
    };
    const SetupQuote with = quote(kFull, 19, 24, false, 800 * kMiB), without = quote(kFull, 8, 10, false);
    SetupSearch pays = search(f);
    check(walk(pays, {{fp8, rated(with, 0.140, 0.120)}, {fp8_mtp, rated(without, 0.125, 0.100)}}) == fp8 &&
              pays.reason().find("block drafters kept: with them 800 MiB more read over the link a round where a "
                                 "conversation starts, 129 tokens/s against 111 by the acceptance a session starts "
                                 "from") != std::string::npos,
          "weights pushed off the GPU, rated faster with them by more than 5%: kept: " + pays.reason());
    SetupSearch even = search(f);
    check(walk(even, {{fp8, rated(with, 0.130, 0.102)}, {fp8_mtp, rated(without, 0.125, 0.100)}}) == fp8_mtp &&
              even.reason().find("block drafters left out") != std::string::npos &&
              even.reason().find("by the acceptance a session starts from") != std::string::npos,
          "rated within 5%: left out");
    SetupSearch shorter = search(f);
    check(walk(shorter, {{fp8, rated(quote(kFull / 2, 19, 24, false, 800 * kMiB), 0.140, 0.120)},
                         {fp8_mtp, rated(without, 0.125, 0.100)}}) == fp8_mtp,
          "rated faster on half the context: left out");
    SetupSearch one = search(f);
    check(walk(one, {{fp8, rated(with, 0.140, 0.120)}, {fp8_mtp, without}}) == fp8_mtp &&
              one.reason().find("not measured on the model") != std::string::npos,
          "one of the two not rated: as not measured");
    // The model's own measurements are not overruled by a rating.
    SetupSearch measured(load_setups(f, kVerified), f.ctx, offered_draft_tokens(kMuse, "dflash2", "", "dflash2"));
    check(walk(measured, {{fp8, rated(quote(kFull, 40, 60, false, 800 * kMiB), 0.140, 0.120)},
                          {fp8_mtp, rated(without, 0.125, 0.100)}}) == fp8_mtp,
          "measured rounds that do not pay: left out, whatever the rating");
  }
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(kFull, 10, 40, false, 0, 900 * kMiB)},
                   {fp8_mtp, quote(kFull, 8, 30, false, 0, 600 * kMiB)}}) == fp8_mtp &&
              s.reason().find("300 MiB more") != std::string::npos,
          "more of the model off the GPU where the context ends: left out");
  }
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(kFull, 10, 40, false, 0, 600 * kMiB)},
                   {fp8_mtp, quote(kFull, 8, 30, false, 0, 600 * kMiB)}}) == fp8 &&
              s.opened() == 3 && s.chosen(),
          "K/V off the GPU with them or without: kept, opened again");
  }
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(200000, 10, 12, true)}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8_mtp &&
              s.reason().find("a context of 200000 tokens, 262144 without them") != std::string::npos,
          "a shorter context: left out");
  }
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(252000, 10, 12, true)}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8 &&
              s.opened() == 3 && s.chosen(),
          "a context shorter by less than 5%, its positions all on the GPU: they cost nothing, kept, opened again");
  }
  {
    SetupSearch s = search(f);
    check(walk(s, {{fp8, quote(kFull, 10, 40, false, 0, 600 * kMiB)}}) == fp8 && s.chosen(),
          "the model without them does not open: they stay");
  }
  {
    SetupFacts lossier = facts();
    lossier.block_drafters_offered = true;
    SetupSearch s = search(lossier);
    check(walk(s, {{fp8, quote(kFull, 10, 12, false, 800 * kMiB)}, {fp8_mtp, quote(kFull, 8, 9, true)},
                   {nvfp4, quote(kFull, 9, 11, true)}, {nvfp4_mtp, quote(kFull, 7, 8, true)}}) == nvfp4 &&
              s.opened() == 3,
          "a lossier setup the level allows holds them: it drafts with them");
  }
  {
    SetupFacts lossier = facts();
    lossier.block_drafters_offered = true;
    SetupSearch s = search(lossier);
    check(walk(s, {{fp8, quote(kFull, 10, 40, false)}, {fp8_mtp, quote(kFull, 10, 40, false)},
                   {nvfp4, quote(kFull, 9, 13, false, 300 * kMiB)}, {nvfp4_mtp, quote(kFull, 8, 12, true)}}) == fp8 &&
              s.opened() == 5 && s.chosen(),
          "their rounds not measured, FP8 with them as long as NVFP4 without them: the one that keeps them, opened "
          "again");
  }
  {
    // The copy keeps fewer of its K/V positions on the GPU with them than without them: by more than 5%, a cost.
    SetupFacts lossier = facts();
    lossier.block_drafters_offered = true;
    const std::vector<PrecisionRecord> copy_only = {{kModel, kCopy, 0.008, 0, kFull, kFull}};
    SetupQuote without = quote(kFull, 10, 37, false), fewer = without, nearly = without;
    without.kv_on_gpu = 57344;
    fewer.kv_on_gpu = 50000;
    nearly.kv_on_gpu = 55000;
    SetupSearch left(load_setups(lossier, copy_only), lossier.ctx);
    check(walk(left, {{fp8, quote(kFull, 10, 160, false)}, {fp8_mtp, quote(kFull, 10, 150, false)}, {copy, fewer},
                      {copy_mtp, without}}) == fp8 &&
              left.opened() == 5 && left.chosen(),
          "the copy with them 50000 positions on the GPU, 57344 without: left out, and FP8 with them, as long, taken");
    SetupSearch kept(load_setups(lossier, copy_only), lossier.ctx);
    check(walk(kept, {{fp8, quote(kFull, 10, 160, false)}, {fp8_mtp, quote(kFull, 10, 150, false)}, {copy, nearly},
                      {copy_mtp, without}}) == copy &&
              kept.opened() == 5 && kept.chosen(),
          "the copy with them 55000 positions on the GPU, 57344 without: they cost nothing, kept");
  }
  {
    SetupSearch s(load_setups(f, kVerified), f.ctx, {3.5, 1});
    check(walk(s, {{fp8, quote(kFull, 20, 40, false, 0, 600 * kMiB)}, {fp8_mtp, quote(kFull, 8, 12, true)}}) == fp8 &&
              s.opened() == 3 &&
              s.reason().find("block drafters kept: with them 600 MiB more read over the link a round where the "
                              "context ends, 3.50 tokens a round in 30.0 ms against 1.00 in 10.0") != std::string::npos,
          "rounds measured that pay for what they cost the model: kept");
  }
  {
    SetupSearch s(load_setups(f, kVerified), f.ctx, {2, 1});
    check(walk(s, {{fp8, quote(kFull, 20, 40, false, 0, 600 * kMiB)}, {fp8_mtp, quote(kFull, 8, 12, true)}}) ==
                  fp8_mtp &&
              s.reason().find("block drafters left out: with them 600 MiB more") != std::string::npos &&
              s.reason().find("2.00 tokens a round in 30.0 ms against 1.00 in 10.0") != std::string::npos,
          "rounds measured that do not pay: left out");
  }
  {
    SetupSearch s(load_setups(f, kVerified), f.ctx, {3.5, 1});
    check(walk(s, {{fp8, quote(200000, 10, 12, true)}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8_mtp,
          "a shorter context: left out whatever their rounds give");
  }
  {
    SetupFacts lossier = facts();
    lossier.block_drafters_offered = true;
    SetupSearch s(load_setups(lossier, kVerified), lossier.ctx, {1.2, 1});
    check(walk(s, {{fp8, quote(kFull, 10, 12, false, 800 * kMiB)}, {fp8_mtp, quote(kFull, 8, 9, true)},
                   {nvfp4, quote(kFull, 9, 11, true)}, {nvfp4_mtp, quote(kFull, 7, 8, true)}}) == fp8_mtp,
          "a lossier setup that holds them, its rounds slower in tokens a second: not taken");
  }
  {
    SetupSearch s(load_setups(f, kVerified), f.ctx, {1.2, 1});
    check(walk(s, {{fp8, quote(kFull, 10, 40, false, 0, 600 * kMiB)},
                   {fp8_mtp, quote(kFull, 8, 30, false, 0, 600 * kMiB)}}) == fp8 &&
              s.opened() == 3 && s.chosen(),
          "no MTP layer, costing the model nothing: kept, though their rounds give fewer tokens a second");
  }
  // Beside the model's MTP layer, the rounds they would draft in are no plain decoding's: theirs and the MTP layer's,
  // both measured, decide, even where they cost the model nothing or hold everything.  Where either was not measured,
  // no setup keeps them, and none with them is opened (test_unmeasured_beside_mtp_layer).
  {
    SetupSearch s(load_setups(f, kVerified), f.ctx, {0, 1, 0, true});
    check(walk(s, {{fp8, quote(kFull, 10, 40, false, 0, 600 * kMiB)},
                   {fp8_mtp, quote(kFull, 8, 30, false, 0, 600 * kMiB)}}) == fp8_mtp &&
              s.opened() == 1 && s.chosen() &&
              s.reason() == "FP8 K/V, no block drafter (262144 tokens, 8.0 ms a round at the start, 30.0 at the end), "
                            "block drafters left out beside the MTP layer, not opened: the MTP layer's own rounds not "
                            "measured on the model",
          "beside an MTP layer whose rounds were not measured: left out unopened, the line saying so after one open");
  }
  {
    SetupSearch s(load_setups(f, kVerified), f.ctx, {0, 3.79, 0, true});
    check(walk(s, {{fp8, quote(kFull, 10, 12, true)}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8_mtp &&
              s.opened() == 1 && s.chosen() &&
              s.reason().find("block drafters left out beside the MTP layer, not opened: the rounds with them not "
                              "measured on the model") != std::string::npos,
          "beside the MTP layer's measured rounds, the rounds with them not measured: left out unopened");
  }
  {
    SetupSearch faster(load_setups(f, kVerified), f.ctx, {3.84, 3.79, 0, true});
    check(walk(faster, {{fp8, quote(kFull, 4, 4, true)}, {fp8_mtp, quote(kFull, 5, 5, true)}}) == fp8 &&
              faster.opened() == 3 && faster.chosen() &&
              faster.reason().find("block drafters kept: they cost the model nothing, 3.84 tokens a round in 4.0 ms "
                                   "against 3.79 in 5.0") != std::string::npos,
          "all on the GPU beside the MTP layer, both rounds measured and theirs faster: kept, opened again");
    SetupSearch slower(load_setups(f, kVerified), f.ctx, {3.84, 3.79, 0, true});
    check(walk(slower, {{fp8, quote(kFull, 6, 6, true)}, {fp8_mtp, quote(kFull, 5, 5, true)}}) == fp8_mtp &&
              slower.opened() == 2 && slower.chosen() &&
              slower.reason().find("block drafters left out: they cost the model nothing, 3.84 tokens a round in "
                                   "6.0 ms against 3.79 in 5.0") != std::string::npos,
          "all on the GPU beside the MTP layer, both rounds measured and theirs slower: left out");
  }
  SetupFacts lossier = facts();
  lossier.block_drafters_offered = true;
  {
    // Weighed where they held everything and the same caches without them hold it too: a lossier setup holds them no
    // better, and none is opened.
    SetupSearch s(load_setups(lossier, kVerified), lossier.ctx, {3.84, 3.79, 0, true});
    check(walk(s, {{fp8, quote(kFull, 6, 6, true)}, {fp8_mtp, quote(kFull, 5, 5, true)},
                   {nvfp4, quote(kFull, 4, 4, true)}, {nvfp4_mtp, quote(kFull, 3, 3, true)}}) == fp8_mtp &&
              s.opened() == 2 && s.chosen(),
          "left out beside the MTP layer where everything held with them and without: the search stops");
  }
  {
    // Left out for room beside a measured MTP layer, the same caches without them holding everything: the search goes
    // on (it stops there only where no setup keeps them), and a lossier setup that holds them is weighed by its rounds.
    SetupSearch s(load_setups(lossier, kVerified), lossier.ctx, {3.84, 3.79, 0, true});
    check(walk(s, {{fp8, quote(kFull, 10, 12, false, 800 * kMiB)}, {fp8_mtp, quote(kFull, 8, 9, true)},
                   {nvfp4, quote(kFull, 4, 4, true)}, {nvfp4_mtp, quote(kFull, 5, 5, true)}}) == nvfp4 &&
              s.opened() == 5 && s.chosen() &&
              s.reason().find("block drafters kept: they cost the model nothing, 3.84 tokens a round in 4.0 ms against "
                              "3.79 in 5.0") != std::string::npos,
          "short of room with them beside a measured MTP layer: a lossier setup holds them, their rounds pay there");
  }
  {
    // The same, their rounds not paying there either: NVFP4 was opened for their room alone, and without them it is
    // not taken over FP8 without them, which holds everything, however fast its rounds are quoted.
    SetupSearch s(load_setups(lossier, kVerified), lossier.ctx, {3.84, 3.79, 0, true});
    check(walk(s, {{fp8, quote(kFull, 10, 12, false, 800 * kMiB)}, {fp8_mtp, quote(kFull, 8, 9, true)},
                   {nvfp4, quote(kFull, 7, 9, true)}, {nvfp4_mtp, quote(kFull, 6, 7, true)}}) == fp8_mtp &&
              s.opened() == 5 && s.chosen() &&
              s.reason().starts_with("FP8 K/V, no block drafter (262144 tokens, 8.0 ms a round at the start, 9.0 at "
                                     "the end), block drafters left out: with them 800 MiB more"),
          "short of room with them beside a measured MTP layer, a lossier setup holding them but their rounds not "
          "paying there: without them the setup before, opened again, NVFP4 quoted faster");
  }
  {
    // The same caches without them do not load: with them they stand, and holding everything as the best so far they
    // end the search as a setup weighed so would, though a lossier one would pay.
    SetupSearch s(load_setups(lossier, kVerified), lossier.ctx, {3.84, 3.79, 0, true});
    bool lossier_opened = false;
    check(walk(s, {{fp8, quote(kFull, 6, 6, true)}, {nvfp4, quote(kFull, 4, 4, true)},
                   {nvfp4_mtp, quote(kFull, 5, 5, true)}},
               [&](const LoadSetup& setup) { lossier_opened = lossier_opened || setup.kv == kNvfp4; }) == fp8 &&
              s.opened() == 3 && s.chosen() && !lossier_opened &&
              s.reason().find("FP8 K/V, no block drafter left out: FP8 K/V, no block drafter does not fit") !=
                  std::string::npos,
          "beside the MTP layer, the caches without them not loading and with them holding everything: kept, the "
          "search stops, NVFP4 never opened");
  }
  {
    // Where no setup with them waits (weighed before), one without them that does not load ends nothing: the search
    // goes on past it.
    SetupSearch s(load_setups(lossier, kBoth), lossier.ctx);
    check(walk(s, {{fp8, quote(kFull, 10, 12, false, 800 * kMiB)}, {fp8_mtp, quote(kFull, 8, 9, true)},
                   {copy, quote(kFull, 6, 6, true)}}) == copy &&
              s.opened() == 5 && s.chosen(),
          "the lossier caches without them not loading, nothing with them waiting: the next setup holds them");
  }
  {
    // FP8's caches without them do not load, and FP8 with them, standing, leaves K/V off the GPU: it ends nothing, and
    // the search goes on to a lossier setup that holds them (beside a measured MTP layer, weighed by their rounds).
    SetupSearch s(load_setups(lossier, kVerified), lossier.ctx);
    check(walk(s, {{fp8, quote(kFull, 10, 40, false, 0, 600 * kMiB)}, {nvfp4, quote(kFull, 10, 14, true)}}) == nvfp4 &&
              s.opened() == 3 && s.chosen(),
          "FP8 without them not loading, with them K/V off the GPU: no end there, NVFP4 with them taken");
    SetupSearch beside(load_setups(lossier, kVerified), lossier.ctx, {3.84, 3.79, 0, true});
    check(walk(beside, {{fp8, quote(kFull, 10, 40, false, 0, 600 * kMiB)}, {nvfp4, quote(kFull, 10, 14, true)},
                        {nvfp4_mtp, quote(kFull, 9, 13, true)}}) == nvfp4_mtp &&
              beside.opened() == 4 && beside.chosen(),
          "the same beside a measured MTP layer: the search goes on, and NVFP4's rounds leave them out");
  }
  {
    // NVFP4's caches without them do not load, and NVFP4 with them, standing, holds everything but is not the best so
    // far (FP8 without them is faster): it ends nothing, and the copy is quoted, its setup without them taken.
    SetupSearch s(load_setups(lossier, kBoth), lossier.ctx, {3.84, 3.79, 0, true});
    check(walk(s, {{fp8, quote(kFull, 10, 40, false)}, {fp8_mtp, quote(kFull, 6, 6, false)},
                   {nvfp4, quote(kFull, 8, 8, true)}, {copy, quote(kFull, 3, 3, true)},
                   {copy_mtp, quote(kFull, 2, 2, true)}}) == copy_mtp &&
              s.opened() == 6 && s.chosen(),
          "NVFP4 without them not loading, with them holding everything but slower than the best: the search goes on "
          "to the copy");
  }
  {
    SetupSearch s = search(f);
    check(*s.next() == fp8, "with them first");
    s.refuse(SetupSearch::Refusal::kFormat, "no FP8 kernels for the drafter");
    check(*s.next() == fp8_mtp && s.take(quote(kFull, 8, 9, true)), "a format refused with them: tried without");
    check(s.reason() == "FP8 K/V, no block drafter (262144 tokens, 8.0 ms a round at the start, 9.0 at the end); FP8 "
                        "K/V left out: no FP8 kernels for the drafter",
          "no MTP layer: the line says they were refused, not left out unopened");
  }
  {
    // A setup that does not load leaves the fallbacks after it out, but for those of its own caches: FP8 and NVFP4 K/V
    // refused by their format (--backend-opt attention=head) and binary16 short of room with them, binary16 without
    // them is opened and taken.
    SetupSearch s = search(lossier);
    LoadSetup taken;
    while (const LoadSetup* p = s.next()) {
      const LoadSetup setup = *p;
      if (setup.kv.format != KvFormat::binary16)
        s.refuse(SetupSearch::Refusal::kFormat, "the option attention=head reads binary16 K/V caches only (--kv 16)");
      else if (setup.block_drafters)
        s.refuse(SetupSearch::Refusal::kLoad, setup_name(setup) + " does not fit");
      else if (s.take(quote(kFull, 12, 14, true)))
        taken = setup;
    }
    check(s.chosen() && taken == LoadSetup{{KvFormat::binary16, false}, false, false},
          "FP8 and NVFP4 refused by their format, binary16 short of room with them: binary16 without them taken");
  }
  // Draft trees nobody asked for beside them, which leave something off the GPU where the context ends: the same
  // caches with them in chains are quoted next.
  SetupFacts with_trees = f;
  with_trees.draft_trees = true;
  const LoadSetup trees{kFp8, true};
  const SetupQuote trees_off_at_end = quote(kFull, 10, 14, false, 0, 500 * kMiB);
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, trees_off_at_end}, {fp8, quote(kFull, 10, 12, true)},
                   {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8 &&
              s.opened() == 2 && s.chosen() &&
              s.reason().find("draft trees left out: with them 500 MiB more read over the link a round where the "
                              "context ends") != std::string::npos,
          "chains with them that leave nothing off the GPU: taken, the trees left out");
  }
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, quote(255000, 10, 12, true)}, {fp8, quote(kFull, 10, 12, true)}}) == fp8 &&
              s.opened() == 2 && s.chosen() &&
              s.reason().find("draft trees left out: with them not all of the model and its context on the GPU") !=
                  std::string::npos,
          "trees holding a context shorter by less than 5%, chains with them all of it: chains, the line saying why");
  }
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, trees_off_at_end}, {fp8, quote(kFull, 10, 13, false, 0, 200 * kMiB)},
                   {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8_mtp &&
              s.opened() == 3 &&
              s.reason().find("block drafters left out: with them 500 MiB more") != std::string::npos,
          "chains with them that leave something off too: the trees weighed against the caches without them");
  }
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, trees_off_at_end}, {fp8, quote(kFull, 8, 10, false, 0, 200 * kMiB)},
                   {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8_mtp &&
              s.opened() == 3 &&
              s.reason().find("block drafters left out: with them 200 MiB more") != std::string::npos,
          "chains with them faster than the trees, both leaving something off: the chains weighed against the caches "
          "without them");
  }
  {
    SetupSearch s = search(with_trees);
    check(walk(s, {{trees, trees_off_at_end}, {fp8_mtp, quote(kFull, 8, 9, true)}}) == fp8_mtp && s.opened() == 3 &&
              s.reason().find("block drafters left out: with them 500 MiB more") != std::string::npos,
          "chains with them that do not load: the trees weighed against the caches without them");
  }
  {
    SetupSearch s(load_setups(with_trees, kVerified), with_trees.ctx, {3.84, 3.79, 0, true});
    check(walk(s, {{trees, quote(kFull, 4, 4, true)}, {fp8, quote(kFull, 4, 4, true)},
                   {fp8_mtp, quote(kFull, 5, 5, true)}}) == trees &&
              s.opened() == 3 && s.chosen(),
          "trees with them holding everything beside the MTP layer: weighed against the caches without them, their "
          "chains not opened");
  }
  {
    SetupSearch s(load_setups(with_trees, kVerified), with_trees.ctx, {3.84, 3.79, 0, true});
    check(walk(s, {{trees, trees_off_at_end}, {fp8, quote(kFull, 4, 4, true)}, {fp8_mtp, quote(kFull, 5, 5, true)}}) ==
                  fp8 &&
              s.opened() == 4 && s.chosen() &&
              s.reason().find("block drafters kept: they cost the model nothing, 3.84 tokens a round in 4.0 ms against "
                              "3.79 in 5.0") != std::string::npos &&
              s.reason().find("draft trees left out: with them 500 MiB more read over the link a round where the "
                              "context ends") != std::string::npos,
          "trees with them leaving something off the GPU beside the MTP layer: their chains, holding everything, "
          "weighed against the caches without them and kept, opened again");
  }
}

// Beside an MTP layer whose rounds with the block drafters or without them were not measured, no setup keeps them: none
// with them is opened, and the search takes the setup, after as many opens, that the same load takes without them,
// the line saying once why they were left out.
void test_unmeasured_beside_mtp_layer() {
  const LoadSetup fp8{kFp8}, fp8_mtp{kFp8, false, false}, nvfp4{kNvfp4}, nvfp4_mtp{kNvfp4, false, false},
      copy_mtp{kCopy, false, false}, trees{kFp8, true};
  using Machine = std::vector<std::pair<LoadSetup, SetupQuote>>;
  SetupQuote split = quote(kFull, 10, 37, false);
  split.kv_on_gpu = 57344;
  struct Case {
    std::string what;
    Machine machine;                 // the setups with the block drafters and without them
    std::optional<LoadSetup> taken;  // none: nothing loads
    int opens = 0;
    const std::vector<PrecisionRecord>* records = &kVerified;
    bool trees = false;  // trees by default beside them (EAGLE-4's beside a gated delta net); the MTP layer's, none
  };
  const std::vector<Case> cases = {
      {"with them 600 MiB more read at the end, without them all on the GPU, NVFP4 holding everything faster",
       {{fp8, quote(kFull, 10, 14, false, 0, 600 * kMiB)}, {fp8_mtp, quote(kFull, 10, 12, true)},
        {nvfp4, quote(kFull, 9, 10, true)}, {nvfp4_mtp, quote(kFull, 9, 10, true)}},
       fp8_mtp, 1},
      {"all on the GPU with them and without, NVFP4 faster",
       {{fp8, quote(kFull, 6, 6, true)}, {fp8_mtp, quote(kFull, 5, 5, true)}, {nvfp4, quote(kFull, 4, 4, true)},
        {nvfp4_mtp, quote(kFull, 3, 3, true)}},
       fp8_mtp, 1},
      {"K/V off the GPU without them, NVFP4 keeping it there",
       {{fp8, quote(kFull, 10, 12, true)}, {fp8_mtp, quote(kFull, 10, 40, false)}, {nvfp4, quote(kFull, 10, 13, true)},
        {nvfp4_mtp, quote(kFull, 10, 14, true)}},
       nvfp4_mtp, 2},
      {"K/V off the GPU in either format, NVFP4 not 5% faster",
       {{fp8_mtp, quote(kFull, 10, 40, false)}, {nvfp4_mtp, quote(kFull, 10, 39, false)}}, fp8_mtp, 3},
      {"the caches without them do not load in FP8",
       {{fp8, quote(kFull, 6, 6, true)}, {nvfp4_mtp, quote(kFull, 10, 14, true)}}, nvfp4_mtp, 2},
      {"none of the caches without them loads", {{fp8, quote(kFull, 6, 6, true)}, {nvfp4, quote(kFull, 4, 4, true)}},
       std::nullopt, 2},
      {"the copy the fastest without them",
       {{fp8_mtp, quote(kFull, 10, 160, false)}, {copy_mtp, split}, {nvfp4_mtp, quote(kFull, 10, 80, false)}},
       copy_mtp, 3, &kBoth},
      {"draft trees by default beside them, holding everything",
       {{trees, quote(kFull, 4, 4, true)}, {fp8, quote(kFull, 5, 5, true)}, {fp8_mtp, quote(kFull, 6, 7, true)},
        {nvfp4_mtp, quote(kFull, 3, 3, true)}},
       fp8_mtp, 1, &kVerified, true},
  };
  for (const Case& c : cases)
    for (const DraftTokens& tokens : {DraftTokens{0, 1, 0, true}, DraftTokens{0, 3.79, 0, true}}) {
      SetupFacts offered = facts(), plain = facts();
      offered.block_drafters_offered = true;
      offered.draft_trees = c.trees;
      SetupSearch with(load_setups(offered, *c.records), offered.ctx, tokens);
      SetupSearch without(load_setups(plain, *c.records), plain.ctx);
      // The load without them quotes each setup as this one quotes the same caches without them: the same model.
      Machine own;
      for (const auto& [setup, q] : c.machine)
        if (!setup.block_drafters) own.push_back({{setup.kv, setup.draft_trees}, q});
      bool drafted = false;
      const LoadSetup a = walk(with, c.machine, [&](const LoadSetup& s) { drafted = drafted || s.block_drafters; });
      LoadSetup b = walk(without, own);
      b.block_drafters = false;
      const std::string note = std::string("block drafters left out beside the MTP layer, not opened: ") +
                               (tokens.without == 1 ? "the MTP layer's own rounds" : "the rounds with them") +
                               " not measured on the model";
      const std::string line = with.reason();
      const size_t at = line.find(note);
      const bool once = at != std::string::npos && line.find(note, at + 1) == std::string::npos;
      check(!drafted && with.chosen() == c.taken.has_value() && without.chosen() == c.taken.has_value() &&
                (!c.taken || (a == *c.taken && b == *c.taken && once)) && with.opened() == c.opens &&
                without.opened() == c.opens,
            c.what + " (the MTP layer's rounds " + (tokens.without == 1 ? "not measured" : "measured") +
                "): none with them opened, the setup and the opens of the load without them" +
                (c.taken ? ", the line saying once why" : ""));
    }
  // FP8 and NVFP4 K/V refused by the backend for their format (--backend-opt attention=head): binary16's fallback with
  // the block drafters is not opened either, and the load goes as the load without them goes, binary16 holding
  // everything or leaving K/V off the GPU, both lines ending on the same format left out.
  const LoadSetup wide{{KvFormat::binary16, false}}, wide_mtp{{KvFormat::binary16, false}, false, false};
  const std::string head_only = "the option attention=head reads binary16 K/V caches only (--kv 16)";
  for (const bool holds : {true, false}) {
    // Opens every setup next() gives: binary16 K/V quoted, any other format refused; the setup taken.
    const auto walk_binary16 = [&](SetupSearch& search, bool* drafted) {
      const SetupQuote q = holds ? quote(kFull, 12, 14, true) : quote(kFull, 12, 40, false);
      while (const LoadSetup* s = search.next()) {
        const LoadSetup setup = *s;
        if (drafted) *drafted = *drafted || setup.block_drafters;
        if (setup.kv.format != KvFormat::binary16) search.refuse(SetupSearch::Refusal::kFormat, head_only);
        else if (search.take(q)) return setup;
      }
      return LoadSetup{};
    };
    SetupFacts offered = facts();
    offered.block_drafters_offered = true;
    SetupSearch with(load_setups(offered, kBoth), offered.ctx, {0, 1, 0, true});
    SetupSearch without(load_setups(facts(), kBoth), kFull);
    bool drafted = false;
    const LoadSetup taken = walk_binary16(with, &drafted), own = walk_binary16(without, nullptr);
    const std::string left_out = std::string(holds ? "; FP8" : "; NVFP4") + " K/V left out: " + head_only;
    check(!drafted && with.chosen() && taken == wide_mtp && own == wide && with.opened() == (holds ? 2 : 4) &&
              without.opened() == with.opened() && with.reason().ends_with(left_out) &&
              without.reason().ends_with(left_out),
          std::string("FP8 and NVFP4 refused by their format, binary16 ") +
              (holds ? "holding everything" : "leaving K/V off the GPU") +
              ": none with them opened, binary16 taken after the opens of the load without them, the same format "
              "left out");
  }
}

// Beside the block drafters, the MTP layer stays where the rounds of the two, measured on the model, give more tokens a
// second than the block drafters' alone, against the same caches without it; where their records alone cannot, the
// setup with both is not opened.
void test_mtp_layer() {
  const LoadSetup every{kFp8}, alone{kFp8, false, true, false}, mtp{kFp8, false, false};
  SetupFacts f = facts();
  f.kv_given = true;
  f.block_drafters_offered = true;
  f.mtp_layer_offered = true;
  const DraftTokens tokens{4.2, 3.8, 3.9, true};
  const auto search = [&](DraftTokens t) { return SetupSearch(load_setups(f, kVerified), f.ctx, t); };
  // Holding everything, the setup kept of the two is weighed against the MTP layer alone too (test_block_drafters):
  // here its rounds pay against those.
  {
    SetupSearch s = search(tokens);
    check(walk(s, {{every, quote(kFull, 5.6, 5.8, false, 1880 * kMiB)}, {alone, quote(kFull, 4.4, 4.4, true)},
                   {mtp, quote(kFull, 5, 5, true)}}) == alone &&
              s.opened() == 4 && s.chosen() &&
              s.reason().find("FP8 K/V, no MTP layer (262144 tokens, 4.4 ms a round at the start, 4.4 at the end), MTP "
                              "layer left out beside the block drafters: with it 4.20 tokens a round in 5.7 ms against "
                              "3.90 in 4.4, block drafters kept: they cost the model nothing, 3.90 tokens a round in "
                              "4.4 ms against 3.80 in 5.0") != std::string::npos,
          "the MTP layer pushes weights off the GPU and its rounds do not pay: left out");
  }
  {
    SetupSearch s = search({4.6, 3.8, 3.9, true});
    check(walk(s, {{every, quote(kFull, 4.8, 4.8, true)}, {alone, quote(kFull, 4.4, 4.4, true)},
                   {mtp, quote(kFull, 5, 5, true)}}) == every &&
              s.opened() == 4 && s.chosen() &&
              s.reason().find("MTP layer kept beside the block drafters: 4.60 tokens a round in 4.8 ms against 3.90 in "
                              "4.4") != std::string::npos,
          "rounds with the MTP layer that pay for it: kept, opened again");
  }
  {
    SetupSearch s = search(tokens);
    check(walk(s, {{every, quote(kFull, 4.7, 4.7, true)}, {alone, quote(kFull, 4.4, 4.4, true)},
                   {mtp, quote(kFull, 5, 5, true)}}) == alone,
          "as many tokens a second: the fewer drafters");
  }
  {
    SetupSearch s = search(tokens);
    check(walk(s, {{every, quote(kFull, 4.8, 4.8, true)}, {mtp, quote(kFull, 5.5, 5.5, true)}}) == every &&
              s.chosen() && s.opened() == 4 &&
              s.reason().find("FP8 K/V, no MTP layer left out: FP8 K/V, no MTP layer does not fit") !=
                  std::string::npos,
          "the model without the MTP layer does not open: it stays");
  }
  {
    // Neither the caches without the MTP layer nor those without the block drafters load: the setup with both stands,
    // and holding everything as the best so far it ends the search, though a lossier one would pay.
    SetupFacts lossier = f;
    lossier.kv_given = false;
    const LoadSetup every4{kNvfp4}, alone4{kNvfp4, false, true, false}, mtp4{kNvfp4, false, false};
    SetupSearch s(load_setups(lossier, kVerified), lossier.ctx, tokens);
    bool lossier_opened = false;
    check(walk(s, {{every, quote(kFull, 4.8, 4.8, true)}, {every4, quote(kFull, 3, 3, true)},
                   {alone4, quote(kFull, 3, 3, true)}, {mtp4, quote(kFull, 3, 3, true)}},
               [&](const LoadSetup& setup) { lossier_opened = lossier_opened || setup.kv == kNvfp4; }) == every &&
              s.opened() == 4 && s.chosen() && !lossier_opened,
          "the models without the MTP layer and without the block drafters do not open: every drafter stays, the "
          "search stops");
  }
  {
    SetupSearch s = search(tokens);
    check(walk(s, {{every, quote(kFull, 5.6, 5.8, false, 1880 * kMiB)}, {alone, quote(kFull, 5, 5, false, 900 * kMiB)},
                   {mtp, quote(kFull, 4.2, 4.2, true)}}) == mtp &&
              s.opened() == 3 &&
              s.reason().find("block drafters left out: with them 900 MiB more read over the link a round where a "
                              "conversation starts, 3.90 tokens a round in 5.0 ms against 3.80 in 4.2") !=
                  std::string::npos,
          "weights off the GPU without the MTP layer too: against the model without the block drafters");
  }
  {
    SetupSearch s = search(tokens);
    check(walk(s, {{every, quote(kFull, 5.6, 5.8, false, 1880 * kMiB)}, {alone, quote(kFull, 4, 4, false, 100 * kMiB)},
                   {mtp, quote(kFull, 4.6, 4.6, true)}}) == alone &&
              s.opened() == 4 && s.chosen() &&
              s.reason().find("MTP layer left out beside the block drafters: with it 4.20 tokens a round in 5.7 ms "
                              "against 3.90 in 4.0, block drafters kept: with them 100 MiB more") != std::string::npos,
          "the block drafters alone pay where they push weights off the GPU: theirs, opened again");
  }
  {
    SetupSearch s = search(tokens);
    check(*s.next() == every, "every drafter first");
    s.refuse(SetupSearch::Refusal::kFormat, "no FP8 kernels for the drafter");
    check(*s.next() == mtp && s.take(quote(kFull, 4.2, 4.2, true)),
          "a format refused with the block drafters: refused without the MTP layer too");
  }
  {
    SetupSearch s = search({4, 3.8, 3.9, true});
    check(*s.next() == alone, "records of the two within 5% of the block drafters' alone: their twin first");
  }
  {
    SetupSearch s = search({4, 3.8, 3.9, true});
    check(walk(s, {{every, quote(kFull, 4.4, 4.4, true)}, {alone, quote(kFull, 4.4, 4.4, false, 1880 * kMiB)},
                   {mtp, quote(kFull, 5.5, 5.5, false, 1880 * kMiB)}}) == alone &&
              s.opened() == 3 && s.chosen() &&
              s.reason().find("FP8 K/V, no MTP layer (262144 tokens, 4.4 ms a round at the start, 4.4 at the end), MTP "
                              "layer left out beside the block drafters, not opened: 4.00 tokens a round with it against "
                              "3.90, not 5% more for a round that costs no less") != std::string::npos,
          "rounds of the two that cannot pay: never opened, three opens as without the MTP layer");
  }
  {
    // Qwen4-35B-A3B's records: the two never opened, the block drafters alone stay beside the MTP layer only for more
    // than 5% more tokens a second than the MTP layer's alone, where their context is not shorter by more than 5%.
    const DraftTokens qwen4{3.99, 3.79, 3.84, true};
    SetupSearch near = search(qwen4);
    check(walk(near, {{alone, quote(kFull, 4.4, 4.4, true)}, {mtp, quote(kFull, 4.5, 4.5, true)}}) == mtp &&
              near.opened() == 2 && near.chosen() &&
              near.reason().find("block drafters left out: they cost the model nothing, 3.84 tokens a round in 4.4 ms "
                                 "against 3.79 in 4.5") != std::string::npos,
          "the block drafters alone 3.6% more tokens a second than the MTP layer alone: left out");
    SetupSearch shorter = search(qwen4);
    check(walk(shorter, {{alone, quote(255000, 4, 4, true)}, {mtp, quote(kFull, 4.5, 4.5, true)}}) == alone &&
              shorter.opened() == 3 && shorter.chosen() &&
              shorter.reason().find("FP8 K/V, no MTP layer (255000 tokens") != std::string::npos &&
              shorter.reason().find("block drafters kept: they cost the model nothing, 3.84 tokens a round in 4.0 ms "
                                    "against 3.79 in 4.5") != std::string::npos,
          "the block drafters alone holding a context 2.7% shorter, their rounds paying: kept, opened again");
  }
  {
    // Qwen3.8-27B's records: the two never opened (4.60 against DFlash2's 4.82 alone), and DFlash2 alone, 3.7% more
    // tokens a round than the MTP layer's alone, stays only where its rounds are quoted more than 1.28% cheaper.
    const DraftTokens qwen38{4.60, 4.65, 4.82, true};
    SetupSearch dearer = search(qwen38);
    check(walk(dearer, {{alone, quote(kFull, 12.6, 18.2, true)}, {mtp, quote(kFull, 11.4, 17.0, true)}}) == mtp &&
              dearer.opened() == 2 && dearer.chosen() &&
              dearer.reason().find("block drafters left out: they cost the model nothing, 4.82 tokens a round in 15.4 "
                                   "ms against 4.65 in 14.2") != std::string::npos,
          "DFlash2's round quoted 8.5% dearer: the MTP layer alone");
    SetupSearch cheaper = search(qwen38);
    check(walk(cheaper, {{alone, quote(kFull, 11.4, 16.4, true)}, {mtp, quote(kFull, 11.4, 17.0, true)}}) == alone &&
              cheaper.opened() == 3 && cheaper.chosen() &&
              cheaper.reason().find("block drafters kept: they cost the model nothing, 4.82 tokens a round in 13.9 ms "
                                    "against 4.65 in 14.2") != std::string::npos,
          "DFlash2's round quoted 2.1% cheaper: kept, opened again");
    // The MTP layer's round quoted dearer instead (each of its draft steps reads its weights again): DFlash2's round
    // at 15.4 ms stays where the MTP layer's alone is quoted at 15.6 ms or more.
    SetupSearch steps = search(qwen38);
    check(walk(steps, {{alone, quote(kFull, 12.6, 18.2, true)}, {mtp, quote(kFull, 12.0, 19.2, true)}}) == alone &&
              steps.opened() == 3 && steps.chosen() &&
              steps.reason().find("block drafters kept: they cost the model nothing, 4.82 tokens a round in 15.4 ms "
                                  "against 4.65 in 15.6") != std::string::npos,
          "the MTP layer's round quoted 15.6 ms: DFlash2 alone kept, opened again");
    SetupSearch short_of = search(qwen38);
    check(walk(short_of, {{alone, quote(kFull, 12.6, 18.2, true)}, {mtp, quote(kFull, 12.0, 19.1, true)}}) == mtp &&
              short_of.opened() == 2 && short_of.chosen(),
          "the MTP layer's round quoted 15.55 ms: the MTP layer alone");
  }
  {
    // The same model with its own records, the K/V format left open: an RTX 5090's quotes at 256K beside 5.5 GB taken
    // by another program, where DFlash2 alone reads 242 MiB a round over the link where the context ends and the MTP
    // layer alone holds everything.  NVFP4 (and at aggressive the copy) is opened for DFlash2's room, its rounds leave
    // it out there too, and the load takes FP8 with the MTP layer alone, as without the drafter file, though NVFP4's
    // rounds are quoted faster.
    const ModelShape qwen38 = kQwen38;
    const KvSetup kv_copy{KvFormat::fp8, true};
    const LoadSetup alone4{kNvfp4, false, true, false}, mtp4{kNvfp4, false, false},
        alone_copy{kv_copy, false, true, false}, mtp_copy{kv_copy, false, false};
    SetupQuote alone_split = quote(kFull, 12.6, 18.2, false, 0, 242 * kMiB);
    SetupQuote mtp_split = quote(kFull, 11.4, 17.0, false);
    alone_split.kv_on_gpu = 193600;
    mtp_split.kv_on_gpu = 240976;
    const std::string taken =
        "FP8 K/V, no block drafter (262144 tokens, 11.4 ms a round at the start, 17.0 at the end), block drafters left "
        "out: with them 242 MiB more read over the link a round where the context ends, 4.82 tokens a round in 15.4 ms "
        "against 4.65 in 14.2; NVFP4 K/V, no block drafter: 262144 tokens, 11.4 ms a round at the start, 14.6 at the "
        "end";
    const std::string copy_quoted = "; FP8 K/V in host memory read through a 2-bit copy, no block drafter: 262144 "
                                    "tokens, 240976 of them on the GPU, 11.4 ms a round at the start, 17.0 at the end";
    for (const AutoLevel level : {AutoLevel::kDefault, AutoLevel::kAggressive}) {
      SetupFacts own = facts(level);
      own.model = qwen38;
      own.block_drafters_offered = true;
      own.mtp_layer_offered = true;
      SetupSearch s(load_setups(own), own.ctx, offered_draft_tokens(qwen38, "mtp+dflash2", "mtp", "dflash2"));
      const bool aggressive = level == AutoLevel::kAggressive;
      check(walk(s, {{alone, quote(kFull, 12.6, 18.2, false, 0, 242 * kMiB)},
                     {mtp, quote(kFull, 11.4, 17.0, true)},
                     {alone4, quote(kFull, 12.5, 16.1, true)},
                     {mtp4, quote(kFull, 11.4, 14.6, true)},
                     {alone_copy, alone_split},
                     {mtp_copy, mtp_split}}) == mtp &&
                s.opened() == (aggressive ? 7 : 5) && s.chosen() &&
                s.reason() == taken + (aggressive ? copy_quoted : ""),
            std::string("Qwen3.8-27B's records at ") + auto_level_name(level) +
                ", DFlash2 short of room in FP8 and left out by its rounds in the lossier caches: FP8 with the MTP "
                "layer alone, opened again");
      SetupFacts plain = facts(level);
      plain.model = qwen38;
      SetupSearch without(load_setups(plain), plain.ctx);
      check(walk(without, {{{kFp8}, quote(kFull, 11.4, 17.0, true)}, {{kNvfp4}, quote(kFull, 11.4, 14.6, true)}}) ==
                    LoadSetup{kFp8} &&
                without.opened() == 1 && without.chosen(),
            std::string("Qwen3.8-27B at ") + auto_level_name(level) + " without the drafter file: FP8, one open");
    }
  }
  {
    // The engine's models through that walk (SetupModels): each setup opened swaps in the model with its drafters, the
    // others wait in their places, and the load ends holding the block drafters alone (it logs the MTP layer left out).
    using Models = SetupModels<std::unique_ptr<std::string>>;
    const auto model = [](const char* drafters) { return std::make_unique<std::string>(drafters); };
    SetupSearch s = search({4, 3.8, 3.9, true});
    auto held = model("mtp+dflash2");
    Models models(model("mtp"), model("dflash2"));
    std::string opened;
    const auto open = [&](const LoadSetup& setup) {
      models.swap_in(setup, held);
      opened += (opened.empty() ? "" : ", ") + *held;
    };
    check(setup_drafters(every) == SetupDrafters::kEvery && setup_drafters(alone) == SetupDrafters::kNoMtpLayer &&
              setup_drafters(mtp) == SetupDrafters::kNoBlockDrafters,
          "a setup's model: every drafter, the block drafters alone, or none of the block drafters");
    check(walk(s,
               {{alone, quote(kFull, 4.4, 4.4, false, 1880 * kMiB)}, {mtp, quote(kFull, 5.5, 5.5, false, 1880 * kMiB)}},
               open) == alone &&
              opened == "dflash2, mtp, dflash2" && models.in() == SetupDrafters::kNoMtpLayer &&
              *models.parked(SetupDrafters::kEvery) == "mtp+dflash2" &&
              *models.parked(SetupDrafters::kNoBlockDrafters) == "mtp" && !models.parked(SetupDrafters::kNoMtpLayer),
          "the models a walk opens: the block drafters alone, without them, and alone again, every drafter parked");
    models.swap_in(every, held);
    check(*held == "mtp+dflash2" && models.in() == SetupDrafters::kEvery && !models.parked(SetupDrafters::kEvery) &&
              *models.parked(SetupDrafters::kNoBlockDrafters) == "mtp" &&
              *models.parked(SetupDrafters::kNoMtpLayer) == "dflash2",
          "every drafter swapped back in: each other model in its place");
  }
}

// A load's rounds from the records: the MTP layer's kept wherever they were measured, and whether the model drafts with
// it without the block drafters, its rounds measured or not.
void test_offered_draft_tokens() {
  const ModelShape qwen4 = kQwen4, muse = kMuse, qwen38 = kQwen38, qwen35{"qwen35", 2560};
  const auto same = [](DraftTokens t, double with, double without, double alone, bool mtp_layer) {
    return t.with == with && t.without == without && t.alone == alone && t.mtp_layer == mtp_layer;
  };
  check(same(offered_draft_tokens(qwen4, "mtp+dflash2", "mtp", "dflash2"), 3.99, 3.79, 3.84, true),
        "Qwen4-35B-A3B with DFlash2: the rounds of the two, of the MTP layer alone and of DFlash2 alone");
  check(same(offered_draft_tokens(qwen4, "mtp+dspark", "mtp", "dspark"), 0, 3.79, 0, true),
        "Qwen4-35B-A3B with a drafter not measured on it: the MTP layer's rounds all the same");
  check(same(offered_draft_tokens(muse, "dflash2", "", "dflash2"), 3.28, 1, 0, false),
        "Muse Glimmer with DFlash2: no MTP layer, a token a round without it");
  check(same(offered_draft_tokens(qwen38, "mtp+dflash2", "mtp", "dflash2"), 4.60, 4.65, 4.82, true),
        "Qwen3.8-27B with DFlash2: the rounds of the two, of the MTP layer alone and of DFlash2 alone");
  check(same(offered_draft_tokens(qwen35, "mtp+dflash2", "mtp", "dflash2"), 0, 1, 0, true),
        "a narrower Qwen3.5 with DFlash2: an MTP layer whose rounds were not measured drafts all the same");
  const std::vector<DraftRecord> with_both = {{kModel, "mtp+dflash2", 4.2, "code"}};
  check(same(offered_draft_tokens(kModel, "mtp+dflash2", "mtp", "dflash2", with_both), 0, 1, 0, true),
        "the rounds with them measured, the MTP layer's not: nothing to weigh them against");
  const std::vector<DraftRecord> each_alone = {{kModel, "mtp", 3.79, "code"}, {kModel, "dflash2", 3.84, "code"}};
  check(same(offered_draft_tokens(kModel, "mtp+dflash2", "mtp", "dflash2", each_alone), 0, 3.79, 0, true),
        "each alone measured, not the two together: the MTP layer's rounds, and not the block drafters' alone (no "
        "setup with them is weighed)");
  const std::vector<DraftRecord> blocks_alone = {{kModel, "dflash2", 3.0, "code"}};
  check(same(offered_draft_tokens(kModel, "mtp+dflash2", "mtp", "dflash2", blocks_alone), 0, 1, 0, true),
        "the block drafters' alone measured, the MTP layer's not: not taken");
  // EAGLE-4 and llama.cpp's DSpark GGUF draft in the MTP layer's place (models/model.h: choose_drafters): the model
  // drafts with them alone, and without them with its MTP layer.
  const std::vector<DraftRecord> in_its_place = {
      {kModel, "eagle4", 4.1, "code"}, {kModel, "dspark", 4.0, "code"}, {kModel, "mtp", 3.8, "code"}};
  check(same(offered_draft_tokens(kModel, "eagle4", "mtp", "eagle4", in_its_place), 4.1, 3.8, 0, true) &&
            same(offered_draft_tokens(kModel, "dspark", "mtp", "dspark", in_its_place), 4.0, 3.8, 0, true),
        "EAGLE-4, a DSpark GGUF in the MTP layer's place: their rounds against the MTP layer's alone, and no MTP layer "
        "beside them to leave out");
}

// The records are kept under the architecture a file opens as, the name the engine looks them up by: Qwen4-35B-A3B's
// rounds hold for its GGUF, whose general.architecture llama.cpp's converter writes as qwen4moe.
void test_record_names() {
  using flyx::interfaces::canonical_architecture;
  for (const PrecisionRecord& r : precision_records())
    check(canonical_architecture(r.model.arch) == r.model.arch, r.model.arch + ": a loss's record");
  for (const DraftRecord& r : draft_records())
    check(canonical_architecture(r.model.arch) == r.model.arch, r.model.arch + ": a round's record");
  ModelShape file = kQwen4;
  file.arch = canonical_architecture("qwen4moe");
  check(draft_tokens(file, "mtp+dflash2") > 0 && draft_tokens(file, "dflash2") > 0 && draft_tokens(file, "mtp") > 0,
        "Qwen4-35B-A3B's rounds for a file of qwen4moe");
}

}  // namespace

int main() {
  test_model_shape();
  test_levels();
  test_prompt_e4m3();
  test_prompt_mxfp8();
  test_setups();
  test_cheaper_prompts();
  test_search();
  test_block_drafters();
  test_unmeasured_beside_mtp_layer();
  test_mtp_layer();
  test_offered_draft_tokens();
  test_record_names();
  return flyx::test::finish("auto_config_test");
}
