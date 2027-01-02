// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The keys of a LoRA adapter's rank_pattern and alpha_pattern, matched as Hugging Face PEFT matches them (its
// get_pattern_key): re.match(rf"(.*\.)?({key})$", module), the first key of the table that does.
#pragma once

#include <algorithm>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flyx::modelfile {

// A key, a Python regular expression.  std::regex is not used: it recurses over the name and can take exponential
// time, and a key comes from a file someone else wrote.  A key of characters and wildcards alone ("layers.0.q_proj") is
// compared in place; any other is a state machine of bounded size that a name goes through once.
class ModulePattern {
 public:
  // Throws std::runtime_error with what it does not take: a lookaround, a back reference, a count past 64, ...
  explicit ModulePattern(std::string_view key);

  // `module`: a module's name, without line breaks.
  bool matches(std::string_view module) const;
  // Whether it stands for one name alone, and which.
  bool is_name() const { return first_.empty() && plain_.find(kAny) == std::string::npos; }
  const std::string& name() const { return plain_; }

 private:
  friend class PatternReader;
  using Chars = std::bitset<256>;
  static constexpr char kAny = '\0';

  // One way on from a state: over a character of sets_[set], or for free (at the name's start or end only).
  struct Step {
    enum When : uint8_t { always, at_start, at_end, over_char } when;
    int to;
    int set;
    int other;  // the state's next Step; -1: none
  };

  std::string plain_;       // a key of characters and wildcards (kAny), where there are no states
  std::vector<int> first_;  // each state's first Step; a name starts in state 0 and has to end in state 1
  std::vector<Step> steps_;
  std::vector<Chars> sets_;
};

// rank_pattern or alpha_pattern: the value of the first key that matches a module.
template <class T>
class PatternTable {
 public:
  explicit PatternTable(const std::vector<std::pair<std::string, T>>& entries) {
    for (const auto& [key, value] : entries) {
      ModulePattern pattern(key);
      if (pattern.is_name()) names_.try_emplace(pattern.name(), values_.size());
      else patterns_.emplace_back(values_.size(), std::move(pattern));
      values_.push_back(value);
    }
  }

  // Null: no key matches.
  const T* find(std::string_view module) const {
    size_t first = values_.size();
    for (std::string_view end = module; !names_.empty(); end.remove_prefix(end.find('.') + 1)) {  // past each dot
      if (const auto it = names_.find(std::string(end)); it != names_.end()) first = std::min(first, it->second);
      if (end.find('.') == std::string_view::npos) break;
    }
    for (const auto& [i, pattern] : patterns_) {
      if (i >= first) break;
      if (pattern.matches(module)) return &values_[i];
    }
    return first < values_.size() ? &values_[first] : nullptr;
  }

 private:
  std::vector<T> values_;
  std::unordered_map<std::string, size_t> names_;              // the first entry of each
  std::vector<std::pair<size_t, ModulePattern>> patterns_;  // with their entries
};

}  // namespace flyx::modelfile
