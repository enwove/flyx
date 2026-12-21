// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/auto_config.h"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace flyx::plan {
namespace {

using kv_storage::KvFormat;

// Qwen3.8-27B: the 256K coding prompt and War and Peace, 8,192 positions from 236,000 tokens on.
constexpr PrecisionRecord kRecords[] = {
    {{"qwen35", 5120}, {KvFormat::fp8, false}, 0.01431, 0.00777, 244192, 262144, "code"},
    {{"qwen35", 5120}, {KvFormat::fp8, false}, 0.00245, 0.00201, 244192, 262144, "prose"},
    {{"qwen35", 5120}, {KvFormat::fp8, true}, 0.02476, 0.00777, 244192, 262144, "code"},
    {{"qwen35", 5120}, {KvFormat::fp8, true}, 0.00442, 0.00201, 244192, 262144, "prose"},
    {{"qwen35", 5120}, {KvFormat::nvfp4, false}, 0.01493, 0.00777, 244192, 262144, "code"},
    {{"qwen35", 5120}, {KvFormat::nvfp4, false}, 0.00487, 0.00201, 244192, 262144, "prose"},
    {{"muse-glimmer", 6656}, {KvFormat::nvfp4, false}, 0.0072, 0, 2048, 0},  // Muse-Glimmer-1.5-30B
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

std::span<const PrecisionRecord> precision_records() { return kRecords; }

PrecisionVerdict kv_precision(AutoLevel level, const ModelShape& model, const KvSetup& kv, const KvSetup& base, int ctx,
                              std::span<const PrecisionRecord> records) {
  const auto loss = [&](const PrecisionRecord& x) {
    for (const PrecisionRecord& b : records)
      if (b.kv == base && b.model == x.model && b.text == x.text) return x.kl - b.kl;
    return x.kl;
  };
  const PrecisionRecord* r = nullptr;  // this model's largest loss, else the architecture's
  for (const PrecisionRecord& x : records) {
    if (x.kv != kv || x.model.arch != model.arch) continue;
    const bool own = x.model == model, have_own = r && r->model == model;
    if (!r || (own && !have_own) || (own == have_own && loss(x) > loss(*r))) r = &x;
  }
  PrecisionVerdict v;
  if (!r) return v.why = kv_name(kv) + " was not measured on this architecture", v;
  const double most = loss(*r);
  const bool own = r->model == model;
  v.verified = own && r->verified_ctx >= ctx;
  v.loss = most;
  v.allowed = level == AutoLevel::kAggressive ? most <= kAggressiveMostKl
                                              : v.verified && most <= std::max(kDefaultMostKl, r->noise_kl);
  const std::string over = most != r->kl ? text(", %.4f more than %s", most, kv_name(base).c_str()) : "";
  const std::string on = r->text.empty() ? "" : " on " + std::string(r->text);
  v.why = text("KL %.4f%s%s up to %d tokens%s%s", r->kl, over.c_str(), on.c_str(), r->measured_ctx,
               own ? "" : " on another model of the architecture", v.verified ? "" : ", not verified at this context");
  return v;
}

std::string setup_name(const LoadSetup& setup) {
  return kv_name(setup.kv) + (setup.draft_trees ? " with draft trees" : "");
}

std::vector<SetupOption> load_setups(const SetupFacts& facts, std::span<const PrecisionRecord> records) {
  std::vector<SetupOption> out;
  const bool trees_optional = facts.draft_trees && !facts.draft_trees_given;
  const auto add = [&](KvSetup kv, bool fallback, const std::string& why) {
    // A tree round reads its context exactly.
    if (facts.draft_trees && !kv.copy) out.push_back({{kv, true}, fallback, trees_optional, why});
    if (!facts.draft_trees || trees_optional) out.push_back({{kv, false}, fallback, false, why});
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

SetupSearch::SetupSearch(std::vector<SetupOption> options, int ctx) : options_(std::move(options)), ctx_(ctx) {}

bool SetupSearch::more_to_try() const {
  return std::any_of(options_.begin() + std::ptrdiff_t(std::min(at_ + 1, options_.size())), options_.end(),
                     [](const SetupOption& o) { return !o.fallback; });
}

const LoadSetup* SetupSearch::next() {
  if (state_ != State::kSearching) return nullptr;
  if (at_ == options_.size() && quoted_.empty()) return state_ = State::kFailed, nullptr;
  if (at_ == options_.size()) state_ = State::kReopening;
  open_ = true;
  ++opened_;
  return &options_[state_ == State::kReopening ? quoted_[best_].option : at_].setup;
}

bool SetupSearch::beats(const Tried& later, const Tried& best) const {
  const double ctx = later.quote.ctx, held = best.quote.ctx;
  if (ctx > held * (1 + kLongerCtx)) return true;
  if (held > ctx * (1 + kLongerCtx)) return false;
  const double ms = mean_ms(later.quote), least = mean_ms(best.quote);
  return ms > 0 && ms < least * (1 - kFasterRound);
}

bool SetupSearch::take(const SetupQuote& quote) {
  open_ = false;
  if (state_ == State::kReopening) return state_ = State::kChosen, true;
  const SetupOption& option = options_[at_];
  if (option.needs_weights && !quote.weights_on_gpu) {
    left_out_ = "draft trees left out: beside them part of the weights is off the GPU";
    ++at_;
    return false;
  }
  quoted_.push_back({at_, quote});
  if (beats(quoted_.back(), quoted_[best_])) best_ = quoted_.size() - 1;
  // The same caches' other setups (no draft trees) give nothing this one has not.
  size_t rest = at_ + 1;
  while (rest < options_.size() && options_[rest].setup.kv == option.setup.kv) ++rest;
  options_.erase(options_.begin() + std::ptrdiff_t(at_ + 1), options_.begin() + std::ptrdiff_t(rest));
  const bool nothing_to_gain = quote.all_on_gpu && quote.ctx >= ctx_;
  if (best_ + 1 == quoted_.size() && (nothing_to_gain || !more_to_try())) return state_ = State::kChosen, true;
  do ++at_;
  while (at_ < options_.size() && options_[at_].fallback);
  return false;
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
  ++at_;
  // A format refused takes all its setups with it, and its fallback comes next; else the fallback has nothing to add.
  const auto left = options_.begin() + std::ptrdiff_t(at_);
  if (kind == Refusal::kFormat)
    options_.erase(std::remove_if(left, options_.end(),
                                  [&](const SetupOption& o) { return o.setup.kv.format == setup.kv.format; }),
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
  for (size_t i = 0; i < quoted_.size(); ++i)
    if (i != best_) line += "; " + setup_name(options_[quoted_[i].option].setup) + ": " + quote_text(quoted_[i]);
  if (!left_out_.empty()) line += "; " + left_out_;
  return line;
}

}  // namespace flyx::plan
