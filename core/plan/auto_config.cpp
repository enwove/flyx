// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/auto_config.h"

#include <algorithm>
#include <cstdio>
#include <utility>

#include "core/interfaces/model.h"

namespace flyx::plan {
namespace {

using kv_storage::KvFormat;

// The models measured.  Qwen3.8-27B: 64 layers (48 gated delta nets, 16 of attention), 24 query heads over 4 K/V heads
// of 256, an MLP in each layer.  Muse-Glimmer-1.5-30B: 52 layers, 32 query heads over 2 K/V heads of 128, an MLP in
// each layer.  Inkling-2-Mini: 24 layers stored, its 12-layer core run three times (48 layers), 24 query heads over 8
// K/V heads of 128, 128 experts in each layer.  Qwen4-35B-A3B: 40 layers (30 gated delta nets, 10 of attention), 16
// query heads over 2 K/V heads of 256, 256 routed experts.  Mistral 5 Nano (NemoChonk-Nano-95B-A7B): 40 layers, 8
// of them attention with a sparse index (16 query heads over one K/V head of 256), 512 experts.
constexpr ModelShape kQwen38_27B{"qwen35", 5120, 64, 24, 4, 256, 0};
constexpr ModelShape kMuseGlimmer30B{"muse-glimmer", 6656, 52, 32, 2, 128, 0};
constexpr ModelShape kInkling2Mini{"inkling2_loop", 2304, 48, 24, 8, 128, 128};
constexpr ModelShape kQwen4_35B{"qwen4exp", 2048, 40, 16, 2, 256, 256};
constexpr ModelShape kMistral5Nano{"nemochonk", 3072, 40, 16, 1, 256, 512};

// Qwen3.8-27B: the 256K coding prompt and War and Peace, 8,192 positions from 236,000 tokens on.
constexpr PrecisionRecord kRecords[] = {
    {kQwen38_27B, {KvFormat::fp8, false}, 0.01431, 0.00777, 244192, 262144, "code"},
    {kQwen38_27B, {KvFormat::fp8, false}, 0.00245, 0.00201, 244192, 262144, "prose"},
    {kQwen38_27B, {KvFormat::fp8, true}, 0.02476, 0.00777, 244192, 262144, "code"},
    {kQwen38_27B, {KvFormat::fp8, true}, 0.00442, 0.00201, 244192, 262144, "prose"},
    {kQwen38_27B, {KvFormat::nvfp4, false}, 0.01493, 0.00777, 244192, 262144, "code"},
    {kQwen38_27B, {KvFormat::nvfp4, false}, 0.00487, 0.00201, 244192, 262144, "prose"},
    {kQwen38_27B, {KvFormat::fp8, false}, 0.00887, 0.00777, 244192, 262144, "code", PromptInputs::kE4m3},
    {kQwen38_27B, {KvFormat::fp8, false}, 0.00246, 0.00201, 244192, 262144, "prose", PromptInputs::kE4m3},
    {kQwen38_27B, {KvFormat::fp8, true}, 0.01241, 0.00777, 244192, 0, "code", PromptInputs::kE4m3},
    {kQwen38_27B, {KvFormat::fp8, true}, 0.00446, 0.00201, 244192, 0, "prose", PromptInputs::kE4m3},
    {kQwen38_27B, {KvFormat::nvfp4, false}, 0.01488, 0.00777, 244192, 262144, "code", PromptInputs::kE4m3},
    {kQwen38_27B, {KvFormat::nvfp4, false}, 0.00496, 0.00201, 244192, 262144, "prose", PromptInputs::kE4m3},
    // Inkling-2-Mini: the same texts and positions.
    {kInkling2Mini, {KvFormat::fp8, false}, 0.01060, 0, 244192, 0, "code"},
    {kInkling2Mini, {KvFormat::fp8, false}, 0.00301, 0, 244192, 0, "prose"},
    {kInkling2Mini, {KvFormat::fp8, false}, 0.01015, 0, 244192, 0, "code", PromptInputs::kE4m3},
    {kInkling2Mini, {KvFormat::fp8, false}, 0.00275, 0, 244192, 0, "prose", PromptInputs::kE4m3},
    // Muse-Glimmer-1.5-30B, whose own K/V are NVFP4: the same texts and positions.
    {kMuseGlimmer30B, {KvFormat::nvfp4, false}, 0.00946, 0, 244192, 0, "code"},
    {kMuseGlimmer30B, {KvFormat::nvfp4, false}, 0.00444, 0, 244192, 0, "prose"},
    {kMuseGlimmer30B, {KvFormat::nvfp4, false}, 0.00972, 0, 244192, 0, "code", PromptInputs::kE4m3},
    {kMuseGlimmer30B, {KvFormat::nvfp4, false}, 0.00511, 0, 244192, 0, "prose", PromptInputs::kE4m3},
    // Mistral 5 Nano over its own binary16 K/V, the index scores of its prompt passes in e4m3: the same texts and
    // positions, against the backend's own rounding (its experts on 8-bit inputs).
    {kMistral5Nano, {KvFormat::binary16, false}, 0.00224, 0, 244192, 0, "code", PromptInputs::kE4m3},
    {kMistral5Nano, {KvFormat::binary16, false}, 0.00172, 0, 244192, 0, "prose", PromptInputs::kE4m3},
    // ... and its prompt passes' experts on MXFP8 inputs beside them.
    {kMistral5Nano, {KvFormat::binary16, false}, 0.00232, 0, 244192, 0, "code", PromptInputs::kE4m3Mxfp8},
    {kMistral5Nano, {KvFormat::binary16, false}, 0.00179, 0, 244192, 0, "prose", PromptInputs::kE4m3Mxfp8},
    // ... and over FP8 K/V, against the same reference.
    {kMistral5Nano, {KvFormat::fp8, false}, 0.00280, 0, 244192, 0, "code"},
    {kMistral5Nano, {KvFormat::fp8, false}, 0.00188, 0, 244192, 0, "prose"},
    {kMistral5Nano, {KvFormat::fp8, false}, 0.00262, 0, 244192, 0, "code", PromptInputs::kE4m3},
    {kMistral5Nano, {KvFormat::fp8, false}, 0.00186, 0, 244192, 0, "prose", PromptInputs::kE4m3},
    {kMistral5Nano, {KvFormat::fp8, false}, 0.00299, 0, 244192, 0, "code", PromptInputs::kE4m3Mxfp8},
    {kMistral5Nano, {KvFormat::fp8, false}, 0.00199, 0, 244192, 0, "prose", PromptInputs::kE4m3Mxfp8},
};

// The 256K coding prompt, 512 tokens, the least of the runs.  Muse-Glimmer-1.5-30B with its DFlash2 drafter: UD-IQ3_XXS
// with the Q4_K_M drafter on an RTX 5080 3.28 to 3.57 a round; INT4-Q4_K with its own drafter: RTX 3090 3.68, RTX 4090
// 5.06, RTX 5090 4.06; NVFP4 on the RTX 5090 3.90.  Qwen4-35B-A3B NVFP4 with its MTP layer and the Q8_0 DFlash2 drafter
// on an RTX 5090: the two 3.99 and 4.06, DFlash2 alone 3.84 to 3.99, the MTP layer alone 3.79.  Qwen3.8-27B
// NVFP4-MTP-N4_0 with its MTP layer and the Q8_0 DFlash2 drafter on an RTX 5090, at both levels: the two 4.60 to 5.62,
// DFlash2 alone 4.82 to 5.44, the MTP layer alone 4.65 to 5.11.
constexpr DraftRecord kDraftRecords[] = {
    {kMuseGlimmer30B, "dflash2", 3.28, "code"},
    {kQwen4_35B, "mtp+dflash2", 3.99, "code"},
    {kQwen4_35B, "dflash2", 3.84, "code"},
    {kQwen4_35B, "mtp", 3.79, "code"},
    {kQwen38_27B, "mtp+dflash2", 4.60, "code"},
    {kQwen38_27B, "dflash2", 4.82, "code"},
    {kQwen38_27B, "mtp", 4.65, "code"},
};

std::string kv_name(const KvSetup& kv) {
  const char* format = kv.format == KvFormat::nvfp4 ? "NVFP4" : kv.format == KvFormat::fp8 ? "FP8" : "binary16";
  return std::string(format) + " K/V" + (kv.copy ? " in host memory read through a 2-bit copy" : "");
}

template <typename... Values>
std::string text(const char* format, Values... values) {
  char line[256];
  std::snprintf(line, sizeof line, format, values...);
  return line;
}

double mean_ms(const SetupQuote& q) { return (q.start_ms + q.end_ms) / 2; }

}  // namespace

bool parse_auto_level(std::string_view word, AutoLevel* out) {
  if (word == "default") *out = AutoLevel::kDefault;
  else if (word == "aggressive") *out = AutoLevel::kAggressive;
  else return false;
  return true;
}

const char* auto_level_name(AutoLevel level) { return level == AutoLevel::kAggressive ? "aggressive" : "default"; }

ModelShape model_shape(std::string_view arch, const interfaces::Model& model) {
  const flyx_model_desc& d = model.desc();
  ModelShape shape{arch, d.hidden, model.target_layers()};
  const auto block = [&](int32_t i) -> const flyx_block* { return i >= 0 && i < d.n_blocks ? &d.blocks[i] : nullptr; };
  const auto attention = [&](int heads, int kv_heads, int head_dim, int window) {
    if (window != 0 || shape.heads > 0) return;  // a sliding window, or a layer after the first over the whole context
    shape.heads = heads;
    shape.kv_heads = kv_heads;
    shape.head_dim = head_dim;
  };
  for (int layer = 0; layer < shape.layers; ++layer) {
    const interfaces::LayerBlocks blocks = model.layer_blocks(layer);
    if (const flyx_block* m = block(blocks.mixer); m && m->kind == FLYX_BLOCK_ATTN)
      attention(m->attn.n_heads, m->attn.n_kv, m->attn.head_dim, m->attn.window);
    else if (m && m->kind == FLYX_BLOCK_REL_ATTN)
      attention(m->rel_attn.n_heads, m->rel_attn.n_kv, m->rel_attn.head_dim, m->rel_attn.window);
    if (const flyx_block* f = block(blocks.ffn); f && f->kind == FLYX_BLOCK_MOE)
      shape.experts = std::max(shape.experts, int(f->moe.n_experts));
  }
  return shape;
}

std::span<const PrecisionRecord> precision_records() { return kRecords; }

std::span<const DraftRecord> draft_records() { return kDraftRecords; }

double draft_tokens(const ModelShape& model, std::string_view drafters, std::span<const DraftRecord> records) {
  if (drafters.empty()) return 1;
  double least = 0;
  for (const DraftRecord& r : records)
    if (r.model == model && r.drafters == drafters && (least == 0 || r.tokens_per_round < least))
      least = r.tokens_per_round;
  return least;
}

DraftTokens offered_draft_tokens(const ModelShape& model, std::string_view drafters, std::string_view others,
                                 std::string_view blocks, std::span<const DraftRecord> records) {
  DraftTokens tokens;
  tokens.mtp_layer = !others.empty();
  const double with = draft_tokens(model, drafters, records), without = draft_tokens(model, others, records);
  if (without > 0) tokens.without = without;
  if (with > 0 && without > 0) tokens.with = with;
  // Where they draft in the MTP layer's place (EAGLE-4, llama.cpp's DSpark GGUF), no MTP layer stands beside them to
  // leave out.
  const bool mtp_layer_beside = tokens.mtp_layer && drafters != blocks;
  if (tokens.with > 0 && mtp_layer_beside) tokens.alone = draft_tokens(model, blocks, records);
  return tokens;
}

namespace {

// The records of `kv` with the prompt passes' rounding `prompt`: this model's largest loss, else the architecture's,
// counted from `base` read with the backend's own rounding.
PrecisionVerdict precision(AutoLevel level, const ModelShape& model, const KvSetup& kv, PromptInputs prompt,
                           const KvSetup& base, int ctx, std::span<const PrecisionRecord> records) {
  const std::string name = kv_name(kv) + (prompt == PromptInputs::kOwn ? "" : ", prompt attention in e4m3") +
                           (prompt == PromptInputs::kE4m3Mxfp8 ? ", prompt experts in MXFP8" : "");
  const auto loss = [&](const PrecisionRecord& x) {
    for (const PrecisionRecord& b : records)
      if (b.kv == base && b.prompt == PromptInputs::kOwn && b.model == x.model && b.text == x.text)
        return x.kl - b.kl;
    return x.kl;
  };
  const PrecisionRecord* r = nullptr;
  for (const PrecisionRecord& x : records) {
    if (x.kv != kv || x.prompt != prompt || x.model.arch != model.arch) continue;
    const bool own = x.model == model, have_own = r && r->model == model;
    if (!r || (own && !have_own) || (own == have_own && loss(x) > loss(*r))) r = &x;
  }
  PrecisionVerdict v;
  if (!r) return v.why = name + " was not measured on this architecture", v;
  const double most = loss(*r);
  const bool own = r->model == model;
  v.verified = own && r->verified_ctx >= ctx;
  v.loss = most;
  v.allowed = level == AutoLevel::kAggressive ? most <= kAggressiveMostKl
                                              : v.verified && most <= std::max(kDefaultMostKl, r->noise_kl);
  const std::string over = most == r->kl ? ""
                           : most < 0    ? text(", %.4f less than %s", -most, kv_name(base).c_str())
                                         : text(", %.4f more than %s", most, kv_name(base).c_str());
  const std::string on = r->text.empty() ? "" : " on " + std::string(r->text);
  v.why = text("KL %.4f%s%s up to %d tokens%s%s", r->kl, over.c_str(), on.c_str(), r->measured_ctx,
               own ? "" : " on another model of the architecture", v.verified ? "" : ", not verified at this context");
  return v;
}

}  // namespace

PrecisionVerdict kv_precision(AutoLevel level, const ModelShape& model, const KvSetup& kv, const KvSetup& base, int ctx,
                              std::span<const PrecisionRecord> records) {
  return precision(level, model, kv, PromptInputs::kOwn, base, ctx, records);
}

PromptPrecision prompt_precision(AutoLevel level, const ModelShape& model, const KvSetup& kv, const KvSetup& base,
                                 int ctx, PromptOverrides named, std::span<const PrecisionRecord> records) {
  const auto attention = precision(level, model, kv, PromptInputs::kE4m3, base, ctx, records);
  PromptPrecision p;
  p.e4m3 = named.e4m3.value_or(attention.allowed);
  // No measurement justifies MXFP8 alone. An explicit request for it still wins.
  if (!p.e4m3) {
    p.mxfp8 = named.mxfp8.value_or(false);
    return p;
  }
  const auto both = precision(level, model, kv, PromptInputs::kE4m3Mxfp8, base, ctx, records);
  p.mxfp8 = named.mxfp8.value_or(both.allowed);
  if (!named.e4m3 || (p.mxfp8 && !named.mxfp8)) p.why = p.mxfp8 ? both.why : attention.why;
  return p;
}

std::string setup_name(const LoadSetup& setup) {
  return kv_name(setup.kv) + (setup.draft_trees ? " with draft trees" : "") +
         (setup.block_drafters ? "" : ", no block drafter") + (setup.mtp_layer ? "" : ", no MTP layer");
}

SetupDrafters setup_drafters(const LoadSetup& setup) {
  if (!setup.block_drafters) return SetupDrafters::kNoBlockDrafters;
  return setup.mtp_layer ? SetupDrafters::kEvery : SetupDrafters::kNoMtpLayer;
}

std::vector<SetupOption> load_setups(const SetupFacts& facts, std::span<const PrecisionRecord> records) {
  std::vector<SetupOption> out;
  const bool trees_optional = facts.draft_trees && !facts.draft_trees_given;
  const bool offered = facts.block_drafters_offered, twins = offered && facts.mtp_layer_offered;
  const auto add = [&](KvSetup kv, bool fallback, const std::string& why) {
    // With the block drafters, and where the MTP layer beside them is offered, its twin without it right after.
    const auto drafted = [&](bool trees, bool trees_offered) {
      out.push_back({{kv, trees}, fallback, trees_offered, offered, why});
      if (twins) out.push_back({{kv, trees, true, false}, fallback, trees_offered, offered, why});
    };
    // A tree round reads its context exactly.
    if (facts.draft_trees && !kv.copy) drafted(true, trees_optional);
    if (!facts.draft_trees || trees_optional) drafted(false, false);
    if (offered && !(facts.draft_trees_given && kv.copy))
      out.push_back({{kv, facts.draft_trees_given, false}, fallback, false, false, why});
  };
  // Those that lose precision, allowed by their measured loss, in order of it, the least first: SetupSearch takes a
  // later setup over one before it only for a longer context or faster rounds, which pay for the precision it gives.
  std::vector<std::pair<PrecisionVerdict, KvSetup>> lossy;
  const auto add_measured = [&](KvSetup kv) {
    if (auto v = kv_precision(facts.level, facts.model, kv, {facts.kv, false}, facts.ctx, records); v.allowed)
      lossy.emplace_back(std::move(v), kv);
  };
  add({facts.kv, false}, false, "");
  if (!facts.kv_given && facts.kv == KvFormat::nvfp4) add({KvFormat::fp8, false}, true, "");
  if (!facts.kv_given && facts.kv != KvFormat::binary16) add({KvFormat::binary16, false}, true, "");
  if (facts.copy_allowed) add_measured({facts.kv, true});
  if (!facts.kv_given && facts.kv != KvFormat::nvfp4 && !facts.copy_named) {
    if (facts.kv == KvFormat::binary16) add_measured({KvFormat::fp8, false});
    add_measured({KvFormat::nvfp4, false});
    if (facts.copy_allowed) add_measured({KvFormat::nvfp4, true});
  }
  std::stable_sort(lossy.begin(), lossy.end(),
                   [](const auto& a, const auto& b) { return a.first.loss < b.first.loss; });
  for (const auto& [verdict, kv] : lossy) {
    const size_t first = out.size();
    add(kv, false, verdict.why);
    const bool fp8_for_binary16 = facts.kv == KvFormat::binary16 && kv == KvSetup{KvFormat::fp8, false};
    if (facts.level == AutoLevel::kAggressive && fp8_for_binary16 && verdict.loss <= kDefaultMostKl)
      for (size_t i = first; i < out.size(); ++i) out[i].cheaper_prompts = true;
  }
  return out;
}

SetupSearch::SetupSearch(std::vector<SetupOption> options, int ctx, DraftTokens tokens)
    : options_(std::move(options)), ctx_(ctx), tokens_(tokens) {}

bool SetupSearch::more_to_try() const {
  return std::any_of(options_.begin() + std::ptrdiff_t(std::min(at_ + 1, options_.size())), options_.end(),
                     [](const SetupOption& o) { return !o.fallback; });
}

const LoadSetup* SetupSearch::next() {
  if (state_ != State::kSearching) return nullptr;
  // Block drafters that no setup keeps: the same caches without them.
  while (at_ < options_.size() && options_[at_].drafters_offered && !block_drafters_may_stay()) ++at_;
  if (at_ < options_.size() && twin_next() && !mtp_layer_may_pay()) ++at_;  // its twin, quoted alone
  if (at_ == options_.size()) keep_drafted();
  if (at_ == options_.size() && quoted_.empty()) return state_ = State::kFailed, nullptr;
  if (at_ == options_.size()) state_ = State::kReopening;
  open_ = true;
  ++opened_;
  return &options_[state_ == State::kReopening ? quoted_[best_].option : at_].setup;
}

std::string SetupSearch::drafters_cost(const SetupQuote& with, const SetupQuote& without) {
  const auto mib = [](uint64_t bytes) { return double(bytes) / 1048576.0; };
  if (with.ctx * (1 + kLongerCtx) < without.ctx)
    return text("a context of %d tokens, %d without them", with.ctx, without.ctx);
  if (with.kv_on_gpu * (1 + kLongerCtx) < without.kv_on_gpu)
    return text("%d positions of the K/V on the GPU, %d without them", with.kv_on_gpu, without.kv_on_gpu);
  if (with.start_off_gpu > without.start_off_gpu)
    return text("%.0f MiB more read over the link a round where a conversation starts",
                mib(with.start_off_gpu - without.start_off_gpu));
  if (with.end_off_gpu > without.end_off_gpu)
    return text("%.0f MiB more read over the link a round where the context ends",
                mib(with.end_off_gpu - without.end_off_gpu));
  return "";
}

double SetupSearch::tokens(const Tried& t) const {
  const LoadSetup& s = options_[t.option].setup;
  return !s.block_drafters ? tokens_.without : s.mtp_layer ? tokens_.with : tokens_.alone;
}

double SetupSearch::tokens_a_ms(const Tried& t) const {
  const SetupQuote& q = t.quote;
  if (tokens_.with == 0) return q.start_rate > 0 && q.end_rate > 0 ? 2 / (1 / q.start_rate + 1 / q.end_rate) : 0;
  const double ms = mean_ms(q);
  return ms > 0 ? tokens(t) / ms : 0;
}

bool SetupSearch::rated(const Tried& a, const Tried& b) const { return tokens_a_ms(a) > 0 && tokens_a_ms(b) > 0; }

bool SetupSearch::beats(const Tried& later, const Tried& best) const {
  const double ctx = later.quote.ctx, held = best.quote.ctx;
  if (ctx > held * (1 + kLongerCtx)) return true;
  if (held > ctx * (1 + kLongerCtx)) return false;
  // A round of other drafters is no round of these: the one that gives more tokens a second, and where the block
  // drafters' rounds were neither measured nor rated, the one that drafts with them (kept where they cost the model
  // nothing and it drafts nothing without them, or where the same caches do not load without them).
  const LoadSetup &l = options_[later.option].setup, &b = options_[best.option].setup;
  if (l.block_drafters != b.block_drafters || l.mtp_layer != b.mtp_layer)
    return rated(later, best) ? tokens_a_ms(later) > tokens_a_ms(best) * (1 + kFasterRound) : l.block_drafters;
  // Past a setup that holds everything without the block drafters, the lossier caches are opened for their room alone:
  // one that leaves them out too is not taken for its rounds.
  if (!l.block_drafters && holds_all(best.quote)) return false;
  const double ms = mean_ms(later.quote), least = mean_ms(best.quote);
  return ms > 0 && (ms < least * (1 - kFasterRound) || (options_[later.option].cheaper_prompts && ms <= least));
}

bool SetupSearch::twin_next() const {
  const LoadSetup& s = options_[at_].setup;
  if (!s.block_drafters || !s.mtp_layer || at_ + 1 >= options_.size()) return false;
  const LoadSetup& t = options_[at_ + 1].setup;
  return t.block_drafters && !t.mtp_layer && t.kv == s.kv && t.draft_trees == s.draft_trees;
}

bool SetupSearch::mtp_layer_may_pay() const { return tokens_.with > tokens_.alone * (1 + kFasterRound); }

bool SetupSearch::block_drafters_may_stay() const { return !tokens_.mtp_layer || tokens_.with > 0; }

SetupSearch::Tried SetupSearch::choose_twin(const Tried& with, Tried without) const {
  const std::string rates = text("%.2f tokens a round in %.1f ms against %.2f in %.1f", tokens(with),
                                 mean_ms(with.quote), tokens(without), mean_ms(without.quote));
  if (beats(with, without)) {
    Tried kept = with;
    kept.drafters = "MTP layer kept beside the block drafters: " + rates;
    return kept;
  }
  without.drafters = "MTP layer left out beside the block drafters: with it " + rates;
  return without;
}

bool SetupSearch::take(const SetupQuote& quote) {
  open_ = false;
  if (state_ == State::kReopening) return state_ = State::kChosen, true;
  // Beside the block drafters, the MTP layer: the same caches are quoted without it, its twin next.
  if (twin_next()) {
    twin_ = Tried{at_++, quote, ""};
    return false;
  }
  Tried tried{at_, quote, ""};
  if (twin_) tried = choose_twin(*std::exchange(twin_, std::nullopt), std::move(tried));
  else if (!options_[at_].setup.mtp_layer && !mtp_layer_may_pay())
    tried.drafters = text("MTP layer left out beside the block drafters, not opened: %.2f tokens a round with it "
                          "against %.2f, not %.0f%% more for a round that costs no less",
                          tokens_.with, tokens_.alone, kFasterRound * 100);
  else if (!options_[at_].setup.block_drafters && !block_drafters_may_stay())
    tried.drafters = std::string("block drafters left out beside the MTP layer, not opened: ") +
                     (tokens_.without == 1 ? "the MTP layer's own rounds" : "the rounds with them") +
                     " not measured on the model";
  return settle(std::move(tried));
}

bool SetupSearch::chains_next() const {
  if (at_ + 1 >= options_.size()) return false;
  const LoadSetup &s = options_[at_].setup, &next = options_[at_ + 1].setup;
  return next.block_drafters && !next.draft_trees && next.kv == s.kv;
}

SetupSearch::Tried SetupSearch::choose_trees(Tried trees, const Tried& chains) {
  if (!holds_all(chains.quote) && !beats(chains, trees)) return trees;
  const std::string cost = drafters_cost(trees.quote, chains.quote);
  left_out_ = "draft trees left out: " +
              (!cost.empty()              ? "with them " + cost
               : holds_all(chains.quote) ? std::string("with them not all of the model and its context on the GPU")
                                         : text("rounds of %.1f ms with chains against %.1f", mean_ms(chains.quote),
                                                mean_ms(trees.quote)));
  return chains;
}

bool SetupSearch::settle(Tried tried) {
  if (options_[tried.option].trees_offered && !holds_all(tried.quote) && chains_next()) {
    trees_ = std::move(tried);
    ++at_;
    return false;
  }
  return settle_drafters(trees_ ? choose_trees(*std::exchange(trees_, std::nullopt), tried) : std::move(tried));
}

bool SetupSearch::settle_drafters(Tried tried) {
  const SetupOption& option = options_[tried.option];
  // Block drafters that leave anything off the GPU, or that stand beside the model's MTP layer: the same caches are
  // quoted without them, the next of them.
  if (option.drafters_offered && (!holds_all(tried.quote) || tokens_.mtp_layer)) {
    drafted_ = std::move(tried);
    do ++at_;
    while (at_ < options_.size() && options_[at_].drafters_offered);
    return false;
  }
  // The block drafters held everything and were weighed by their rounds: a lossier setup holds them no better.
  const bool weighed_holding_all = drafted_ && holds_all(drafted_->quote);
  const KvSetup kv = option.setup.kv;
  enter(std::move(tried));
  const Tried& entry = quoted_.back();
  // The same caches' other setups (no draft trees, no block drafters) give nothing this one has not.
  size_t rest = at_ + 1;
  while (rest < options_.size() && options_[rest].setup.kv == kv) ++rest;
  options_.erase(options_.begin() + std::ptrdiff_t(at_ + 1), options_.begin() + std::ptrdiff_t(rest));
  // Short of its block drafters for room, a lossier setup may hold them, unless no setup keeps them.
  const bool nothing_to_gain =
      holds_all(entry.quote) &&
      (options_[entry.option].setup.block_drafters || weighed_holding_all || !block_drafters_may_stay());
  if (best_ + 1 == quoted_.size() && (nothing_to_gain || !more_to_try())) {
    if (entry.option == at_) return state_ = State::kChosen, true;
    at_ = options_.size();  // opened before this one (with its block drafters, or its MTP layer): next() opens it again
    return false;
  }
  do ++at_;
  while (at_ < options_.size() && options_[at_].fallback);
  return false;
}

void SetupSearch::enter(Tried tried) {
  if (drafted_) {  // `tried` holds the same caches without the block drafters
    const std::string cost = drafters_cost(drafted_->quote, tried.quote);
    const bool shorter = drafted_->quote.ctx * (1 + kLongerCtx) < tried.quote.ctx;
    // Beside the model's MTP layer, the rounds they would draft in are no plain decoding's: theirs, measured, decide.
    const bool only_adds = cost.empty() && !tokens_.mtp_layer;
    const bool both_rated = rated(*drafted_, tried);
    const bool pays =
        !shorter && both_rated && tokens_a_ms(*drafted_) > tokens_a_ms(tried) * (1 + kFasterRound);
    const std::string what = cost.empty() ? std::string("they cost the model nothing") : "with them " + cost;
    const std::string rates =
        !both_rated         ? std::string(", their rounds not measured on the model")
        : tokens_.with > 0 ? text(", %.2f tokens a round in %.1f ms against %.2f in %.1f", tokens(*drafted_),
                                  mean_ms(drafted_->quote), tokens(tried), mean_ms(tried.quote))
                           : text(", %.0f tokens/s against %.0f by the acceptance a session starts from",
                                  1000 * tokens_a_ms(*drafted_), 1000 * tokens_a_ms(tried));
    if (only_adds) {
      tried = *drafted_;
    } else if (pays) {
      const std::string why = "block drafters kept: " + what + rates;
      tried = *drafted_;
      tried.drafters = tried.drafters.empty() ? why : tried.drafters + ", " + why;
    } else {
      tried.drafters = "block drafters left out: " + what + rates;
    }
    drafted_.reset();
  }
  quoted_.push_back(std::move(tried));
  if (beats(quoted_.back(), quoted_[best_])) best_ = quoted_.size() - 1;
}

void SetupSearch::keep_drafted() {
  if (!drafted_) return;
  quoted_.push_back(*drafted_);
  drafted_.reset();
  if (beats(quoted_.back(), quoted_[best_])) best_ = quoted_.size() - 1;
}

void SetupSearch::refuse(Refusal kind, std::string why) {
  open_ = false;
  if (refusal_.empty()) refusal_ = why;
  if (state_ != State::kSearching) {  // the choice itself did not load
    refusal_ = std::move(why);
    state_ = State::kFailed;
    return;
  }
  const LoadSetup setup = options_[at_].setup;
  left_out_ = (kind == Refusal::kFormat ? kv_name(setup.kv) : setup_name(setup)) + " left out: " + why;
  // The same caches without the MTP layer do not load: with it they stand.
  if (twin_) {
    settle(*std::exchange(twin_, std::nullopt));
    return;
  }
  // The same caches with chains do not load, in any of their setups: the draft trees stand.
  if (trees_ && (kind == Refusal::kFormat || !chains_next())) {
    settle_drafters(*std::exchange(trees_, std::nullopt));
    return;
  }
  // The same caches without the block drafters do not load: the setup with them stands, and where it holds everything
  // and is the best so far, the search stops there as settle() stops it: next() opens it again.
  if (!options_[at_].drafters_offered && drafted_) {
    keep_drafted();
    if (best_ + 1 == quoted_.size() && holds_all(quoted_.back().quote)) {
      at_ = options_.size();
      return;
    }
  }
  ++at_;
  // A format refused takes all its setups with it (with block drafters: those that load them), and its fallback comes
  // next; else the fallback has nothing to add.
  const auto left = options_.begin() + std::ptrdiff_t(at_);
  if (kind == Refusal::kFormat)
    options_.erase(std::remove_if(left, options_.end(),
                                  [&](const SetupOption& o) {
                                    return o.setup.kv.format == setup.kv.format &&
                                           (o.setup.block_drafters || !setup.block_drafters);
                                  }),
                   options_.end());
  else
    while (at_ < options_.size() && options_[at_].fallback && options_[at_].setup.kv != setup.kv) ++at_;
}

std::string SetupSearch::reason() const {
  if (state_ != State::kChosen || (opened_ < 2 && left_out_.empty() && quoted_[best_].drafters.empty())) return "";
  const auto quote_text = [&](const Tried& t) {
    return text("%d tokens, ", t.quote.ctx) +
           (options_[t.option].setup.kv.copy ? text("%d of them on the GPU, ", t.quote.kv_on_gpu) : "") +
           text("%.1f ms a round at the start, %.1f at the end", t.quote.start_ms, t.quote.end_ms);
  };
  const Tried& best = quoted_[best_];
  std::string line = setup_name(options_[best.option].setup) + " (" + quote_text(best) + ")";
  if (!options_[best.option].why.empty()) line += ", " + options_[best.option].why;
  if (!best.drafters.empty()) line += ", " + best.drafters;
  for (size_t i = 0; i < quoted_.size(); ++i)
    if (i != best_) line += "; " + setup_name(options_[quoted_[i].option].setup) + ": " + quote_text(quoted_[i]);
  if (!left_out_.empty()) line += "; " + left_out_;
  return line;
}

}  // namespace flyx::plan
