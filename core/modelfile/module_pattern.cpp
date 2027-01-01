// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/modelfile/module_pattern.h"

#include <algorithm>
#include <cctype>
#include <optional>
#include <stdexcept>

namespace flyx::modelfile {

namespace {

constexpr int kStart = 0, kEnd = 1;
constexpr int kMaxDepth = 64;      // of groups in groups
constexpr int kMaxRepeats = 64;    // of a counted repeat, each a copy of its states
constexpr size_t kMaxStates = 8192;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what + " in pattern"); }

bool is_digit(char c) { return c >= '0' && c <= '9'; }

}  // namespace

// Reads a key from left to right into the states of a pattern.
class PatternReader {
 public:
  PatternReader(std::string_view text, ModulePattern* out) : text_(text), out_(*out) {}

  void read() {
    state(), state();  // kStart, kEnd
    alternatives(kStart, kEnd);
    if (at_ < text_.size()) fail("unmatched ')'");
  }

 private:
  using Chars = ModulePattern::Chars;
  using Step = ModulePattern::Step;
  struct Repeat {
    int least = 1, most = 1;  // most -1: any number
  };

  // Each of these reads what stands at at_ and makes the states that lead from `from` to `to` over it.  No step they
  // make leads back to `from` or on from `to`.
  void alternatives(int from, int to) {
    do sequence(from, to);
    while (take('|'));
  }

  void sequence(int from, int to) {
    while (at_ < text_.size() && text_[at_] != '|' && text_[at_] != ')') {
      const int next = state();
      repeated(from, next);
      from = next;
    }
    step(from, to);
  }

  // An atom and how often it may come: a copy of its states for each time it is counted, read again from the text.
  void repeated(int from, int to) {
    const size_t text = at_;
    int in = state(), out = state();
    atom(in, out);
    const std::optional<Repeat> given = repeat();
    if (given && repeat()) fail("multiple repeat");
    const size_t after = at_;
    const Repeat n = given.value_or(Repeat{});
    const int copies = n.most < 0 ? std::max(n.least, 1) : n.most;
    for (int k = 0; k < copies; ++k) {
      if (k > 0) {
        in = state(), out = state();
        at_ = text;
        atom(in, out);
      }
      step(from, in);
      if (k >= n.least) step(from, to);
      from = out;
    }
    if (n.most < 0) step(out, in);
    step(from, to);
    at_ = after;
  }

  void atom(int from, int to) {
    const char c = text_[at_];
    if (repeat()) fail("nothing to repeat before a quantifier");
    ++at_;
    switch (c) {
      case '(': return group(from, to);
      case '^': return step(from, to, Step::at_start);
      case '$': return step(from, to, Step::at_end);
      case '.': return over(from, to, ~Chars());
      case '[': return over(from, to, char_class());
      case '\\':
        if (take('A')) return step(from, to, Step::at_start);
        if (take('Z')) return step(from, to, Step::at_end);
        return over(from, to, escaped());
      default: return over(from, to, one(c));
    }
  }

  void group(int from, int to) {
    if (take('?') && !take(':')) {
      const std::string_view rest = text_.substr(at_);
      for (const char* look : {"=", "!", "<=", "<!"})
        if (rest.starts_with(look)) fail("lookaround assertions (?= / (?! / (?<= / (?<! are not supported");
      fail("unsupported group syntax '(?'");
    }
    if (++depth_ >= kMaxDepth) fail("groups nested too deep");
    alternatives(from, to);
    --depth_;
    if (!take(')')) fail("unclosed '('");
  }

  // *, +, ?, {m}, {m,}, {,n} or {m,n}, with the '?' of a lazy one, which finds the same names.  None where none stands
  // at at_: a brace around anything else is a character.
  std::optional<Repeat> repeat() {
    Repeat n;
    if (take('*')) {
      n = {0, -1};
    } else if (take('+')) {
      n = {1, -1};
    } else if (take('?')) {
      n = {0, 1};
    } else {
      const size_t brace = at_;
      if (!take('{')) return {};
      const int least = number();
      const bool range = take(',');
      const int most = range ? number() : least;
      if (!take('}') || (!range && least < 0)) {
        at_ = brace;
        return {};
      }
      if (std::max(least, most) > kMaxRepeats) fail("repeat count exceeds limit (64)");
      if (most >= 0 && least > most) fail("min repeat greater than max repeat");
      n = {std::max(least, 0), most};
    }
    take('?');
    return n;
  }

  // -1: no digits.
  int number() {
    int n = -1;
    for (; at_ < text_.size() && is_digit(text_[at_]); ++at_)
      n = std::min(std::max(n, 0) * 10 + (text_[at_] - '0'), kMaxRepeats + 1);
    return n;
  }

  // What follows a '['.
  Chars char_class() {
    Chars set;
    const bool others = take('^');
    for (bool first = true; first || !take(']'); first = false) {
      const Chars low = class_char();
      set |= low;
      if (at_ + 1 >= text_.size() || text_[at_] != '-' || text_[at_ + 1] == ']') continue;
      ++at_;
      const Chars high = class_char();
      if (low.count() != 1 || high.count() != 1) fail("bad character range");
      bool inside = false, closed = false;
      for (size_t c = 0; c < set.size() && !closed; ++c) {
        inside = inside || low[c];
        closed = high[c];
        if (closed && !inside) fail("reversed character range");
        if (inside) set.set(c);
      }
    }
    return others ? ~set : set;
  }

  Chars class_char() {
    if (at_ >= text_.size()) fail("unterminated character class '['");
    return take('\\') ? escaped() : one(text_[at_++]);
  }

  // What follows a '\': \d, \w, \s, the characters outside them (\D, \W, \S), or one character.
  Chars escaped() {
    if (at_ >= text_.size()) fail("dangling trailing backslash");
    const char c = text_[at_++];
    const auto all = [&](auto in) {
      Chars set;
      for (int i = 0; i < 128; ++i) set[size_t(i)] = in(i);
      return std::isupper(static_cast<unsigned char>(c)) ? ~set : set;
    };
    switch (c) {
      case 'd': case 'D': return all([](int i) { return std::isdigit(i) != 0; });
      case 'w': case 'W': return all([](int i) { return std::isalnum(i) != 0 || i == '_'; });
      case 's': case 'S': return all([](int i) { return std::isspace(i) != 0; });
      case 't': return one('\t');
      case 'n': return one('\n');
      case 'r': return one('\r');
      default: break;
    }
    if (is_digit(c)) fail("backreferences are not supported");
    if (std::isalnum(static_cast<unsigned char>(c))) fail(std::string("unsupported escape '\\") + c + "'");
    return one(c);
  }

  static Chars one(char c) { return Chars().set(static_cast<unsigned char>(c)); }

  bool take(char c) {
    if (at_ >= text_.size() || text_[at_] != c) return false;
    ++at_;
    return true;
  }

  int state() {
    if (out_.first_.size() >= kMaxStates) fail("too many repeats");
    out_.first_.push_back(-1);
    return int(out_.first_.size()) - 1;
  }

  void step(int from, int to, Step::When when = Step::always, int set = -1) {
    int& first = out_.first_[size_t(from)];
    out_.steps_.push_back({when, to, set, first});
    first = int(out_.steps_.size()) - 1;
  }

  void over(int from, int to, const Chars& chars) {
    const auto it = std::find(out_.sets_.begin(), out_.sets_.end(), chars);
    const int set = int(it - out_.sets_.begin());
    if (it == out_.sets_.end()) out_.sets_.push_back(chars);
    step(from, to, Step::over_char, set);
  }

  const std::string_view text_;
  ModulePattern& out_;
  size_t at_ = 0;
  int depth_ = 0;
};

ModulePattern::ModulePattern(std::string_view key) {
  for (size_t i = 0; i < key.size(); ++i) {
    const bool quoted = key[i] == '\\' && i + 1 < key.size() && !std::isalnum(static_cast<unsigned char>(key[i + 1]));
    const char c = quoted ? key[++i] : key[i];
    if (c == kAny || (!quoted && std::string_view("\\^$|?*+()[]{}").find(c) != std::string_view::npos)) {
      plain_.clear();
      PatternReader(key, this).read();
      return;
    }
    plain_.push_back(c == '.' && !quoted ? kAny : c);
  }
}

bool ModulePattern::matches(std::string_view module) const {
  const auto may_start = [&](size_t at) { return at == 0 || module[at - 1] == '.'; };
  if (first_.empty()) {
    if (module.size() < plain_.size()) return false;
    const std::string_view end = module.substr(module.size() - plain_.size());
    return may_start(module.size() - plain_.size()) &&
           std::equal(plain_.begin(), plain_.end(), end.begin(), [](char p, char c) { return p == kAny || p == c; });
  }
  std::vector<int> here, next;                               // the states reached before module[at], and after it
  std::vector<size_t> reached(first_.size(), size_t(-1));  // the last place each state was reached at
  const auto reach = [&](std::vector<int>& states, int s, size_t at) {
    if (reached[size_t(s)] == at) return;
    reached[size_t(s)] = at;
    states.push_back(s);
  };
  const auto each_step = [&](int s, auto visit) {
    for (int i = first_[size_t(s)]; i >= 0; i = steps_[size_t(i)].other) visit(steps_[size_t(i)]);
  };
  for (size_t at = 0;; ++at) {
    if (may_start(at)) reach(here, kStart, at);
    for (size_t i = 0; i < here.size(); ++i)  // here grows
      each_step(here[i], [&](const Step& s) {
        if (s.when == Step::always || (s.when == Step::at_start && at == 0) ||
            (s.when == Step::at_end && at == module.size()))
          reach(here, s.to, at);
      });
    if (at == module.size()) return reached[kEnd] == at;
    for (const int from : here)
      each_step(from, [&](const Step& s) {
        if (s.when == Step::over_char && sets_[size_t(s.set)][static_cast<unsigned char>(module[at])])
          reach(next, s.to, at + 1);
      });
    here.swap(next);
    next.clear();
  }
}

}  // namespace flyx::modelfile
