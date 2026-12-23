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
// K/V heads of 128, 128 experts in each layer.
constexpr ModelShape kQwen38_27B{"qwen35", 5120, 64, 24, 4, 256, 0};
constexpr ModelShape kMuseGlimmer30B{"muse-glimmer", 6656, 52, 32, 2, 128, 0};
constexpr ModelShape kInkling2Mini{"inkling2_loop", 2304, 48, 24, 8, 128, 128};

// Qwen3.8-27B: the 256K coding prompt and War and Peace, 8,192 positions from 236,000 tokens on.
constexpr PrecisionRecord kRecords[] = {
    {kQwen38_27B, {KvFormat::fp8, false}, 0.01431, 0.00777, 244192, 262144, "code"},
    {kQwen38_27B, {KvFormat::fp8, false}, 0.00245, 0.00201, 244192, 262144, "prose"},
    {kQwen38_27B, {KvFormat::fp8, true}, 0.02476, 0.00777, 244192, 262144, "code"},
    {kQwen38_27B, {KvFormat::fp8, true}, 0.00442, 0.00201, 244192, 262144, "prose"},
    {kQwen38_27B, {KvFormat::nvfp4, false}, 0.01493, 0.00777, 244192, 262144, "code"},
    {kQwen38_27B, {KvFormat::nvfp4, false}, 0.00487, 0.00201, 244192, 262144, "prose"},
    {kQwen38_27B, {KvFormat::fp8, false}, 0.00887, 0.00777, 244192, 262144, "code", true},
    {kQwen38_27B, {KvFormat::fp8, false}, 0.00246, 0.00201, 244192, 262144, "prose", true},
    // Inkling-2-Mini: the same texts and positions.
    {kInkling2Mini, {KvFormat::fp8, false}, 0.01060, 0, 244192, 0, "code"},
    {kInkling2Mini, {KvFormat::fp8, false}, 0.00301, 0, 244192, 0, "prose"},
    {kInkling2Mini, {KvFormat::fp8, false}, 0.01015, 0, 244192, 0, "code", true},
    {kInkling2Mini, {KvFormat::fp8, false}, 0.00275, 0, 244192, 0, "prose", true},
};

// Muse-Glimmer-1.5-30B with its DFlash2 drafter: the 256K coding prompt, 512 tokens, the least of the runs (UD-IQ3_XXS
// with the Q4_K_M drafter on an RTX 5080: 3.28 to 3.57 a round; INT4-Q4_K with its own drafter: RTX 3090 3.68, RTX 4090
// 5.06, RTX 5090 4.06; NVFP4 on the RTX 5090 3.90).
constexpr DraftRecord kDraftRecords[] = {
    {kMuseGlimmer30B, "dflash2", 3.28, "code"},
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

namespace {

// The records of `kv` with the prompt passes' rounding `prompt_e4m3`: this model's largest loss, else the
// architecture's, counted from `base` read with the backend's own rounding.
PrecisionVerdict precision(AutoLevel level, const ModelShape& model, const KvSetup& kv, bool prompt_e4m3,
                           const KvSetup& base, int ctx, std::span<const PrecisionRecord> records) {
  const std::string name = kv_name(kv) + (prompt_e4m3 ? ", prompt attention in e4m3" : "");
  const auto loss = [&](const PrecisionRecord& x) {
    for (const PrecisionRecord& b : records)
      if (b.kv == base && !b.prompt_e4m3 && b.model == x.model && b.text == x.text) return x.kl - b.kl;
    return x.kl;
  };
  const PrecisionRecord* r = nullptr;
  for (const PrecisionRecord& x : records) {
    if (x.kv != kv || x.prompt_e4m3 != prompt_e4m3 || x.model.arch != model.arch) continue;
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
  return precision(level, model, kv, false, base, ctx, records);
}

PrecisionVerdict prompt_e4m3_precision(AutoLevel level, const ModelShape& model, const KvSetup& kv, const KvSetup& base,
                                       int ctx, std::span<const PrecisionRecord> records) {
  return precision(level, model, kv, true, base, ctx, records);
}

std::string setup_name(const LoadSetup& setup) {
  return kv_name(setup.kv) + (setup.draft_trees ? " with draft trees" : "") +
         (setup.block_drafters ? "" : ", no block drafter");
}

std::vector<SetupOption> load_setups(const SetupFacts& facts, std::span<const PrecisionRecord> records) {
  std::vector<SetupOption> out;
  const bool trees_optional = facts.draft_trees && !facts.draft_trees_given;
  const bool offered = facts.block_drafters_offered;
  const auto add = [&](KvSetup kv, bool fallback, const std::string& why) {
    // A tree round reads its context exactly.
    if (facts.draft_trees && !kv.copy) out.push_back({{kv, true}, fallback, trees_optional, offered, why});
    if (!facts.draft_trees || trees_optional) out.push_back({{kv, false}, fallback, false, offered, why});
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
    add_measured({KvFormat::nvfp4, false});
    if (facts.copy_allowed) add_measured({KvFormat::nvfp4, true});
  }
  std::stable_sort(lossy.begin(), lossy.end(),
                   [](const auto& a, const auto& b) { return a.first.loss < b.first.loss; });
  for (const auto& [verdict, kv] : lossy) add(kv, false, verdict.why);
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

double SetupSearch::tokens_a_ms(const Tried& t) const {
  const double ms = mean_ms(t.quote);
  return ms > 0 ? (options_[t.option].setup.block_drafters ? tokens_.with : tokens_.without) / ms : 0;
}

bool SetupSearch::beats(const Tried& later, const Tried& best) const {
  const double ctx = later.quote.ctx, held = best.quote.ctx;
  if (ctx > held * (1 + kLongerCtx)) return true;
  if (held > ctx * (1 + kLongerCtx)) return false;
  // A round with the block drafters is no round without them: the one that gives more tokens a second, and where their
  // rounds were not measured, the one that drafts with them (kept, they cost the model nothing).
  const bool drafts = options_[later.option].setup.block_drafters;
  if (drafts != options_[best.option].setup.block_drafters)
    return tokens_.with > 0 ? tokens_a_ms(later) > tokens_a_ms(best) * (1 + kFasterRound) : drafts;
  const double ms = mean_ms(later.quote), least = mean_ms(best.quote);
  return ms > 0 && ms < least * (1 - kFasterRound);
}

bool SetupSearch::take(const SetupQuote& quote) {
  open_ = false;
  if (state_ == State::kReopening) return state_ = State::kChosen, true;
  const SetupOption& option = options_[at_];
  if (option.needs_weights && quote.start_off_gpu) {
    left_out_ = "draft trees left out: beside them part of the model is read over the link";
    ++at_;
    return false;
  }
  // Block drafters that leave anything off the GPU: the same caches are quoted without them, the next of them.
  if (option.drafters_offered && !(quote.all_on_gpu && quote.ctx >= ctx_)) {
    drafted_ = Tried{at_, quote, ""};
    do ++at_;
    while (at_ < options_.size() && options_[at_].drafters_offered);
    return false;
  }
  enter({at_, quote, ""});
  const Tried& entry = quoted_.back();
  // The same caches' other setups (no draft trees, no block drafters) give nothing this one has not.
  size_t rest = at_ + 1;
  while (rest < options_.size() && options_[rest].setup.kv == option.setup.kv) ++rest;
  options_.erase(options_.begin() + std::ptrdiff_t(at_ + 1), options_.begin() + std::ptrdiff_t(rest));
  // Short of its block drafters, a lossier setup may hold them.
  const bool nothing_to_gain =
      entry.quote.all_on_gpu && entry.quote.ctx >= ctx_ && options_[entry.option].setup.block_drafters;
  if (best_ + 1 == quoted_.size() && (nothing_to_gain || !more_to_try())) {
    if (entry.option == at_) return state_ = State::kChosen, true;
    at_ = options_.size();  // with its block drafters, opened before this one: next() opens it again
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
    const std::string rates = text(", %.2f tokens a round in %.1f ms against %.2f in %.1f", tokens_.with,
                                   mean_ms(drafted_->quote), tokens_.without, mean_ms(tried.quote));
    if (cost.empty()) {
      tried = *drafted_;
    } else if (!shorter && tokens_.with > 0 && tokens_a_ms(*drafted_) > tokens_a_ms(tried) * (1 + kFasterRound)) {
      const std::string why = "block drafters kept: with them " + cost + rates;
      tried = *drafted_;
      tried.drafters = why;
    } else {
      tried.drafters = "block drafters left out: with them " + cost +
                       (tokens_.with > 0 ? rates : std::string(", their rounds not measured on the model"));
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
  keep_drafted();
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
  if (state_ != State::kChosen || (opened_ < 2 && left_out_.empty())) return "";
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
