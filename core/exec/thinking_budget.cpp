// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/thinking_budget.h"

#include <algorithm>
#include <utility>

#include "core/interfaces/chat.h"

namespace flyx {

namespace {

// How much of `marker` the tokens end with after t, when they ended with `at` of it before.  The markers are a few
// tokens whose first does not come again in them (<think>, </think>, Inkling-2's control tokens, harmony's message
// headers and <|end|>), so a mismatch starts over, at the marker's first token where t is that.
size_t advance(const std::vector<int32_t>& marker, size_t at, int32_t t) {
  if (at < marker.size() && marker[at] == t) return at + 1;
  return !marker.empty() && marker[0] == t ? 1 : 0;
}

}  // namespace

ThinkingBudget::Refusals::Refusals(const interfaces::SpentBudget& r, int32_t n,
                                   std::function<std::string_view(int32_t)> f)
    : rule(r), text(std::move(f)), n_tokens(n) {
  // The tokens by their texts' first bytes, each in its byte's place (a counting sort, ids ascending in each).
  std::vector<bool> asks(size_t(std::max(n, 0)));
  for (int32_t id = 0; id < n; ++id)
    if (const std::string_view t = text(id); !t.empty()) {
      const auto b = static_cast<unsigned char>(t[0]);
      ++first[b + 1];
      if (rule.may_refuse(t)) asks[size_t(id)] = true, ++first_asked[b + 1];
    }
  for (size_t b = 0; b < 256; ++b) first[b + 1] += first[b], first_asked[b + 1] += first_asked[b];
  tokens.resize(first[256]);
  asked.resize(first_asked[256]);
  std::array<uint32_t, 257> at = first, at_asked = first_asked;
  for (int32_t id = 0; id < n; ++id)
    if (const std::string_view t = text(id); !t.empty()) {
      const auto b = static_cast<unsigned char>(t[0]);
      tokens[at[b]++] = id;
      if (asks[size_t(id)]) asked[at_asked[b]++] = id;
    }
}

ThinkingBudget::ThinkingBudget(std::vector<int32_t> open, std::vector<int32_t> close,
                               std::shared_ptr<const Refusals> refusals, int budget, bool inside,
                               const std::vector<int32_t>& prompt, std::vector<int32_t> stops)
    : open_(std::move(open)),
      close_(std::move(close)),
      refusals_(std::move(refusals)),
      stops_(std::move(stops)),
      budget_(budget),
      inside_(inside) {
  // The open marker's first tokens at the prompt's end: no more of them than leaves the marker unfinished.
  if (!inside_ && open_.size() > 1)
    for (size_t i = prompt.size() - std::min(prompt.size(), open_.size() - 1); i < prompt.size(); ++i)
      open_at_ = advance(open_, open_at_, prompt[i]);
}

int32_t ThinkingBudget::forced() const {
  if (!active() || !inside_ || spent_ < budget_) return -1;
  return close_[close_at_];
}

std::string_view ThinkingBudget::text(int32_t t) const {
  return t >= 0 && t < refusals_->n_tokens ? refusals_->text(t) : std::string_view();
}

bool ThinkingBudget::refuses(int32_t t) const {
  if (!refusing()) return false;
  if (std::binary_search(stops_.begin(), stops_.end(), t)) return !refusals_->rule.may_stop(after_);
  return refusals_->rule.refuses(after_, text(t));
}

void ThinkingBudget::refuse(uint32_t* mask, size_t words) const {
  if (!refusing()) return;
  const Refusals& r = *refusals_;
  using Hold = interfaces::SpentBudget::Hold;
  auto word = [&](int32_t t) -> uint32_t* { return t >= 0 && size_t(t) / 32 < words ? &mask[t / 32] : nullptr; };
  // A stop token is the reply's end, not text the rule reads: its bit as it came, then as may_stop() says.
  std::vector<bool> stop_was(stops_.size());
  for (size_t i = 0; i < stops_.size(); ++i)
    if (const uint32_t* w = word(stops_[i])) stop_was[i] = (*w >> (stops_[i] % 32) & 1u) != 0;
  auto clear = [&](int32_t t) {
    if (uint32_t* w = word(t)) *w &= ~(1u << (t % 32));
  };
  auto ask = [&](const std::vector<int32_t>& list, uint32_t from, uint32_t to) {
    for (uint32_t i = from; i < to; ++i)
      if (r.rule.refuses(after_, r.text(list[i]))) clear(list[i]);
  };
  if (r.rule.holds(after_, "") == Hold::kFree) {
    ask(r.asked, 0, r.first_asked[256]);
  } else {
    for (size_t b = 0; b < 256; ++b) {
      if (r.first[b] == r.first[b + 1]) continue;
      const char c = static_cast<char>(b);
      switch (r.rule.holds(after_, std::string_view(&c, 1))) {
        case Hold::kFree: ask(r.asked, r.first_asked[b], r.first_asked[b + 1]); break;
        case Hold::kAsk: ask(r.tokens, r.first[b], r.first[b + 1]); break;
        case Hold::kAll:
          for (uint32_t i = r.first[b]; i < r.first[b + 1]; ++i) clear(r.tokens[i]);
          break;
      }
    }
  }
  const bool may_stop = r.rule.may_stop(after_);
  for (size_t i = 0; i < stops_.size(); ++i)
    if (uint32_t* w = word(stops_[i])) {
      const uint32_t one = 1u << (stops_[i] % 32);
      *w = may_stop && stop_was[i] ? *w | one : *w & ~one;
    }
}

std::vector<int32_t> ThinkingBudget::refused() const {
  std::vector<int32_t> all;
  if (!refusing()) return all;
  const size_t n = size_t(std::max(refusals_->n_tokens, 0));
  std::vector<uint32_t> mask((n + 31) / 32, ~0u);
  refuse(mask.data(), mask.size());
  for (size_t t = 0; t < n; ++t)
    if (!(mask[t / 32] >> (t % 32) & 1u)) all.push_back(int32_t(t));
  return all;
}

bool ThinkingBudget::allows(int32_t t) const {
  const int32_t f = forced();
  return (f < 0 || t == f) && !refuses(t);
}

void ThinkingBudget::take(int32_t t, bool again) {
  if (!active()) return;
  if (!inside_) {
    if (refusals_) refusals_->rule.follow(&after_, text(t));
    open_at_ = advance(open_, open_at_, t);
    if (!open_.empty() && open_at_ == open_.size()) inside_ = true, open_at_ = 0, close_at_ = 0;
    return;
  }
  // The closing marker is not thinking, written by the model or by the budget: its tokens are held back while they
  // match it, and counted only where the match breaks (they were thinking after all).  Past the budget t is the
  // marker's next token: the budget's where the model chose another (again), else the model's own.
  const bool forcing = forced() >= 0;
  forced_now_ = forced_now_ || (forcing && again);
  const size_t at = advance(close_, close_at_, t);
  if (!forcing && at <= close_at_) {
    spent_ += int(close_at_);           // the tokens held back were not the marker
    if (at == 0) ++spent_;              // nor is t, unless it starts the marker again
  }
  close_at_ = at;
  if (close_at_ == close_.size()) {
    closed_early_ = closed_early_ || forced_now_;
    inside_ = false;
    close_at_ = open_at_ = 0;
    after_.clear();  // the reply goes on from here as the format's rule reads it
    forced_now_ = false;
  }
}

}  // namespace flyx
