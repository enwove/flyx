// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A LoRA adapter as Hugging Face PEFT saves it: adapter_config.json and adapter_model.safetensors in a directory.
// Read as a companion of the model it adapts (ModelFile::add): a "lora" description (rank, scale, optional per-module
// rank/scale overrides from rank_pattern / alpha_pattern, the linears it sits beside) and its tensors under the names
// a .flyx file gives a target's own adapters (target.L{l}.{attn,mlp,gdn,rel,moe}.<linear>.lora_{a,b},
// target.head.lora_{a,b}; python/convert/flyx_convert/lora.py), their bytes read in place in the file's own dtype
// (F32, BF16 or F16) and in the Hugging Face model's row order ("layout": "hf"): models/<arch> knows how its weights'
// rows sit against those, and which linears it runs one beside.
//
// Only what the engine can run as y = W x + scale b (a x) is read: plain LoRA on the linears of the decoder layers and
// on the head, and on a sparse MoE's routed experts as Tinker packs an adapter it trains (moe.gate / moe.up: one
// lora_A the experts share, a lora_B each; moe.down: a lora_A each, one lora_B they share), with optional per-module
// rank_pattern and alpha_pattern matching Hugging Face PEFT's first-match get_pattern_key order.  Anything else in the
// file (DoRA magnitudes, embedding adapters, modules saved whole, a vision tower's adapters) is refused by name, never
// left out: a model without it would decode another model.
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/interfaces/json_depth.h"
#include "core/modelfile/readers.h"
#include "core/os/path.h"

namespace flyx::modelfile {

namespace fs = std::filesystem;
using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

namespace {

using os::from_path;
using os::to_path;

constexpr const char* kConfig = "adapter_config.json";
constexpr const char* kWeights = "adapter_model.safetensors";
constexpr size_t kMaxPatternEntries = 16384;
constexpr size_t kMaxPatternKeyBytes = 256;
constexpr int kMaxRank = 4096;

// A string of a file as an error message or a listing shows it: at most its first 117 bytes and "...", cut between
// two UTF-8 characters (JSON's strings are UTF-8: a character cut in two would not dump).
std::string shown(const std::string& s) {
  if (s.size() <= 120) return s;
  size_t n = 117;
  while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
  return s.substr(0, n) + "...";
}

int lora_dtype_of(std::string_view s) {
  const int dt = safetensors_dtype_of(s);
  return (dt == FLYX_DT_BF16 || dt == FLYX_DT_F16 || dt == FLYX_DT_F32) ? dt : -1;
}

bool given(const ojson& c, const char* key) {
  if (!c.contains(key) || c[key].is_null()) return false;
  const ojson& v = c[key];
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_array() || v.is_object() || v.is_string()) return !v.empty();
  return true;
}

bool read_bounded_int(const ojson& v, int64_t lo, int64_t hi, int64_t* out) {
  if (!v.is_number_integer()) return false;
  if (v.is_number_unsigned()) {
    const uint64_t u = v.get<uint64_t>();
    if (hi < 0 || u > static_cast<uint64_t>(hi)) return false;
    const int64_t s = static_cast<int64_t>(u);
    if (s < lo) return false;
    *out = s;
    return true;
  }
  const int64_t s = v.get<int64_t>();
  if (s < lo || s > hi) return false;
  *out = s;
  return true;
}

bool read_bounded_text_file(const fs::path& file, uint64_t max_bytes, const std::string& what,
                            const std::string& limit_desc, std::string* out, std::string* err) {
  std::ifstream f(file, std::ios::binary | std::ios::ate);
  const std::streamoff fsz = f.tellg();
  if (!f || fsz < 0) return *err = "cannot read " + what, false;
  if (uint64_t(fsz) > max_bytes)
    return *err = what + ": " + std::to_string(fsz) + " bytes, " + limit_desc, false;
  f.seekg(0);
  out->assign(size_t(fsz), '\0');
  if (fsz > 0 && !f.read(out->data(), fsz)) return *err = "cannot read " + what, false;
  return true;
}

// ---- Bounded linear-time pattern matcher (HF PEFT get_pattern_key semantics) ------------------------------------
// Implements Python's `re.match(rf"(.*\.)?({pattern})$", module_key)` without std::regex (zero recursion, O(S*N)
// worst-case Thompson NFA, refusing lookarounds and backreferences at config parse time).  Literal keys use an O(1)
// hash table over dot-suffixes; unescaped-dot keys (e.g. "model.layers.0.self_attn.q_proj") use a fixed-length fast
// path; general regexes compile to a bounded Thompson NFA.

struct CharSet {
  uint64_t bits[4] = {};
  void set(unsigned char c) { bits[c >> 6] |= uint64_t(1) << (c & 63); }
  bool test(unsigned char c) const { return (bits[c >> 6] & (uint64_t(1) << (c & 63))) != 0; }
  void invert() {
    for (uint64_t& b : bits) b = ~b;
  }
  void add_range(unsigned char lo, unsigned char hi) {
    for (unsigned c = lo; c <= hi; ++c) set(static_cast<unsigned char>(c));
  }
  void add_digit() { add_range('0', '9'); }
  void add_word() {
    add_range('A', 'Z');
    add_range('a', 'z');
    add_range('0', '9');
    set('_');
  }
  void add_space() {
    for (unsigned char c : {' ', '\t', '\r', '\n', '\f', '\v'}) set(c);
  }
  void add_dot() {
    invert();
    bits[static_cast<unsigned char>('\n') >> 6] &= ~(uint64_t(1) << (static_cast<unsigned char>('\n') & 63));
  }
  void merge(const CharSet& o) {
    for (int i = 0; i < 4; ++i) bits[i] |= o.bits[i];
  }
};

struct PatternNfa {
  enum class Op : uint8_t { kCharSet, kSplit, kAnchorStart, kAnchorEnd, kAccept };
  struct State {
    Op op = Op::kSplit;
    int out1 = -1;
    int out2 = -1;
    int cs = -1;
  };
  std::vector<State> states;
  std::vector<CharSet> charsets;
  int start = 0;

  static constexpr size_t kMaxDepth = 64;
  static constexpr size_t kMaxAstNodes = 2048;
  static constexpr size_t kMaxStates = 2048;
  static constexpr int kMaxRepeatCount = 64;

  bool compile(std::string_view pat, std::string* err) {
    enum class NodeKind : uint8_t { kEmpty, kCharSet, kAnchorStart, kAnchorEnd, kConcat, kAlt, kRepeat };
    struct AstNode {
      NodeKind kind = NodeKind::kEmpty;
      int cs = -1;
      int sub = -1;
      int rep_min = 0, rep_max = 0;
      std::vector<int> children;
    };
    std::vector<AstNode> nodes;
    charsets.clear();
    states.clear();

    auto add_node = [&](AstNode n) -> int {
      if (nodes.size() >= kMaxAstNodes) return *err = "pattern is too complex", -1;
      nodes.push_back(std::move(n));
      return int(nodes.size()) - 1;
    };
    auto add_cs_node = [&](const CharSet& cs) -> int {
      const int idx = int(charsets.size());
      charsets.push_back(cs);
      AstNode n;
      n.kind = NodeKind::kCharSet;
      n.cs = idx;
      return add_node(std::move(n));
    };

    auto parse_shorthand = [](char e, CharSet* out) -> bool {
      *out = {};
      switch (e) {
        case 'd': out->add_digit(); return true;
        case 'D': out->add_digit(); out->invert(); return true;
        case 'w': out->add_word(); return true;
        case 'W': out->add_word(); out->invert(); return true;
        case 's': out->add_space(); return true;
        case 'S': out->add_space(); out->invert(); return true;
        default: return false;
      }
    };

    struct Frame {
      std::vector<int> alts;
      std::vector<int> seq;
      bool last_quantified = false;
    };
    std::vector<Frame> stack(1);

    auto push_atom = [&](int id) {
      stack.back().seq.push_back(id);
      stack.back().last_quantified = false;
    };

    auto flush_seq = [&](Frame& f) -> bool {
      if (f.seq.empty()) {
        const int id = add_node(AstNode{NodeKind::kEmpty});
        if (id < 0) return false;
        f.alts.push_back(id);
      } else if (f.seq.size() == 1) {
        f.alts.push_back(f.seq[0]);
      } else {
        AstNode n;
        n.kind = NodeKind::kConcat;
        n.children = std::move(f.seq);
        const int id = add_node(std::move(n));
        if (id < 0) return false;
        f.alts.push_back(id);
      }
      f.seq.clear();
      f.last_quantified = false;
      return true;
    };

    auto close_frame = [&](Frame& f) -> int {
      if (!flush_seq(f)) return -1;
      if (f.alts.size() == 1) return f.alts[0];
      AstNode n;
      n.kind = NodeKind::kAlt;
      n.children = std::move(f.alts);
      return add_node(std::move(n));
    };

    size_t i = 0;
    while (i < pat.size()) {
      const char c = pat[i];
      if (c == '(') {
        if (stack.size() >= kMaxDepth) return *err = "pattern nesting too deep", false;
        if (i + 1 < pat.size() && pat[i + 1] == '?') {
          if (i + 2 < pat.size() && pat[i + 2] == ':') {
            i += 3;
            stack.emplace_back();
          } else if (pat.substr(i).starts_with("(?=") || pat.substr(i).starts_with("(?!") ||
                     pat.substr(i).starts_with("(?<=") || pat.substr(i).starts_with("(?<!")) {
            return *err = "lookaround assertions (?= / (?! / (?<= / (?<! are not supported in pattern", false;
          } else {
            return *err = "unsupported group syntax '(?' in pattern", false;
          }
        } else {
          ++i;
          stack.emplace_back();
        }
      } else if (c == ')') {
        if (stack.size() <= 1) return *err = "unmatched ')' in pattern", false;
        const int grp = close_frame(stack.back());
        if (grp < 0) return false;
        stack.pop_back();
        push_atom(grp);
        ++i;
      } else if (c == '|') {
        if (!flush_seq(stack.back())) return false;
        ++i;
      } else if (c == '^') {
        const int id = add_node(AstNode{NodeKind::kAnchorStart});
        if (id < 0) return false;
        push_atom(id);
        ++i;
      } else if (c == '$') {
        const int id = add_node(AstNode{NodeKind::kAnchorEnd});
        if (id < 0) return false;
        push_atom(id);
        ++i;
      } else if (c == '.') {
        CharSet cs;
        cs.add_dot();
        const int id = add_cs_node(cs);
        if (id < 0) return false;
        push_atom(id);
        ++i;
      } else if (c == '[') {
        ++i;
        bool neg = false;
        if (i < pat.size() && pat[i] == '^') {
          neg = true;
          ++i;
        }
        CharSet cs;
        auto parse_class_atom = [&](bool* is_single, unsigned char* ch, CharSet* sub_cs) -> bool {
          if (i >= pat.size()) return *err = "unterminated character class '[' in pattern", false;
          if (pat[i] == '\\') {
            if (i + 1 >= pat.size()) return *err = "unterminated escape in character class", false;
            const char e = pat[++i];
            ++i;
            if (e >= '0' && e <= '9') return *err = "backreferences are not supported in pattern", false;
            if (parse_shorthand(e, sub_cs)) {
              *is_single = false;
              return true;
            }
            *is_single = true;
            if (e == 't') *ch = '\t';
            else if (e == 'n') *ch = '\n';
            else if (e == 'r') *ch = '\r';
            else if (!std::isalnum(static_cast<unsigned char>(e))) *ch = static_cast<unsigned char>(e);
            else return *err = std::string("unsupported escape '\\") + e + "' in character class", false;
            return true;
          }
          *is_single = true;
          *ch = static_cast<unsigned char>(pat[i++]);
          return true;
        };
        bool first = true;
        bool closed = false;
        while (i < pat.size()) {
          if (!first && pat[i] == ']') {
            ++i;
            closed = true;
            break;
          }
          first = false;
          bool s1 = false;
          unsigned char c1 = 0;
          CharSet cs1;
          if (!parse_class_atom(&s1, &c1, &cs1)) return false;
          if (i + 1 < pat.size() && pat[i] == '-' && pat[i + 1] != ']') {
            if (!s1) return *err = "bad character range in pattern", false;
            ++i;  // consume '-'
            bool s2 = false;
            unsigned char c2 = 0;
            CharSet cs2;
            if (!parse_class_atom(&s2, &c2, &cs2)) return false;
            if (!s2) return *err = "bad character range in pattern", false;
            if (c1 > c2) return *err = "reversed character range in pattern", false;
            cs.add_range(c1, c2);
          } else {
            if (s1) cs.set(c1);
            else cs.merge(cs1);
          }
        }
        if (!closed) return *err = "unterminated character class '[' in pattern", false;
        if (neg) cs.invert();
        const int id = add_cs_node(cs);
        if (id < 0) return false;
        push_atom(id);
      } else if (c == '*' || c == '+' || c == '?') {
        auto& seq = stack.back().seq;
        if (seq.empty()) return *err = "nothing to repeat before quantifier in pattern", false;
        if (stack.back().last_quantified)
          return *err = "multiple repeat in pattern", false;
        AstNode rep;
        rep.kind = NodeKind::kRepeat;
        rep.sub = seq.back();
        rep.rep_min = (c == '+') ? 1 : 0;
        rep.rep_max = (c == '?') ? 1 : -1;
        ++i;
        if (i < pat.size() && pat[i] == '?') ++i;  // non-greedy modifier: same full-match boolean result
        const int id = add_node(std::move(rep));
        if (id < 0) return false;
        seq.back() = id;
        stack.back().last_quantified = true;
      } else if (c == '{') {
        size_t j = i + 1;
        int m = 0, n = 0;
        bool has_m = false, has_comma = false, has_n = false;
        while (j < pat.size() && pat[j] >= '0' && pat[j] <= '9') {
          has_m = true;
          if (m <= kMaxRepeatCount) m = m * 10 + (pat[j] - '0');
          ++j;
        }
        if (j < pat.size() && pat[j] == ',') {
          has_comma = true;
          ++j;
          while (j < pat.size() && pat[j] >= '0' && pat[j] <= '9') {
            has_n = true;
            if (n <= kMaxRepeatCount) n = n * 10 + (pat[j] - '0');
            ++j;
          }
        }
        if (j < pat.size() && pat[j] == '}' && (has_m || (has_comma && has_n))) {
          auto& seq = stack.back().seq;
          if (seq.empty()) return *err = "nothing to repeat before '{...}' in pattern", false;
          if (stack.back().last_quantified)
            return *err = "multiple repeat in pattern", false;
          if (m > kMaxRepeatCount || (has_n && n > kMaxRepeatCount))
            return *err = "repeat count exceeds limit (64) in pattern", false;
          if (has_comma && has_n && m > n) return *err = "min repeat greater than max repeat in pattern", false;
          AstNode rep;
          rep.kind = NodeKind::kRepeat;
          rep.sub = seq.back();
          rep.rep_min = m;
          rep.rep_max = has_comma ? (has_n ? n : -1) : m;
          i = j + 1;
          if (i < pat.size() && pat[i] == '?') ++i;
          const int id = add_node(std::move(rep));
          if (id < 0) return false;
          seq.back() = id;
          stack.back().last_quantified = true;
        } else {
          CharSet cs;
          cs.set('{');
          const int id = add_cs_node(cs);
          if (id < 0) return false;
          push_atom(id);
          ++i;
        }
      } else if (c == '\\') {
        if (i + 1 >= pat.size()) return *err = "dangling trailing backslash in pattern", false;
        const char e = pat[++i];
        ++i;
        if (e >= '0' && e <= '9') return *err = "backreferences are not supported in pattern", false;
        CharSet cs;
        if (parse_shorthand(e, &cs)) {
          const int id = add_cs_node(cs);
          if (id < 0) return false;
          push_atom(id);
        } else if (e == 'A' || e == 'Z') {
          const int id = add_node(AstNode{e == 'A' ? NodeKind::kAnchorStart : NodeKind::kAnchorEnd});
          if (id < 0) return false;
          push_atom(id);
        } else if (e == 't' || e == 'n' || e == 'r' || !std::isalnum(static_cast<unsigned char>(e))) {
          const unsigned char lit = e == 't' ? '\t' : e == 'n' ? '\n' : e == 'r' ? '\r' : static_cast<unsigned char>(e);
          cs.set(lit);
          const int id = add_cs_node(cs);
          if (id < 0) return false;
          push_atom(id);
        } else {
          return *err = std::string("unsupported escape '\\") + e + "' in pattern", false;
        }
      } else {
        CharSet cs;
        cs.set(static_cast<unsigned char>(c));
        const int id = add_cs_node(cs);
        if (id < 0) return false;
        push_atom(id);
        ++i;
      }
    }
    if (stack.size() != 1) return *err = "unclosed '(' in pattern", false;
    const int root = close_frame(stack.back());
    if (root < 0) return false;

    // Iterative AST -> Thompson NFA compilation (zero recursion).
    auto new_state = [&]() -> int {
      if (states.size() >= kMaxStates) return *err = "pattern is too complex", -1;
      states.emplace_back();
      return int(states.size()) - 1;
    };
    start = new_state();
    const int accept = new_state();
    if (start < 0 || accept < 0) return false;
    states[size_t(accept)] = {Op::kAccept, -1, -1, -1};

    struct CompileTask {
      int node, entry, exit;
    };
    std::vector<CompileTask> work;
    work.push_back({root, start, accept});
    while (!work.empty()) {
      const CompileTask task = work.back();
      work.pop_back();
      const AstNode& n = nodes[size_t(task.node)];
      switch (n.kind) {
        case NodeKind::kEmpty:
          states[size_t(task.entry)] = {Op::kSplit, task.exit, -1, -1};
          break;
        case NodeKind::kCharSet:
          states[size_t(task.entry)] = {Op::kCharSet, task.exit, -1, n.cs};
          break;
        case NodeKind::kAnchorStart:
          states[size_t(task.entry)] = {Op::kAnchorStart, task.exit, -1, -1};
          break;
        case NodeKind::kAnchorEnd:
          states[size_t(task.entry)] = {Op::kAnchorEnd, task.exit, -1, -1};
          break;
        case NodeKind::kConcat: {
          int cur = task.entry;
          for (size_t k = 0; k < n.children.size(); ++k) {
            const int nxt = (k + 1 == n.children.size()) ? task.exit : new_state();
            if (nxt < 0) return false;
            work.push_back({n.children[k], cur, nxt});
            cur = nxt;
          }
          break;
        }
        case NodeKind::kAlt: {
          int cur = task.entry;
          for (size_t k = 0; k + 1 < n.children.size(); ++k) {
            const int b1 = new_state();
            const int b2 = new_state();
            if (b1 < 0 || b2 < 0) return false;
            states[size_t(cur)] = {Op::kSplit, b1, b2, -1};
            work.push_back({n.children[k], b1, task.exit});
            if (k + 2 == n.children.size()) work.push_back({n.children[k + 1], b2, task.exit});
            else cur = b2;
          }
          break;
        }
        case NodeKind::kRepeat: {
          if (n.rep_min == 0 && n.rep_max == 0) {
            states[size_t(task.entry)] = {Op::kSplit, task.exit, -1, -1};
          } else if (n.rep_max < 0) {
            if (n.rep_min == 0) {
              const int body = new_state();
              if (body < 0) return false;
              states[size_t(task.entry)] = {Op::kSplit, body, task.exit, -1};
              work.push_back({n.sub, body, task.entry});
            } else {
              int cur = task.entry;
              for (int k = 0; k + 1 < n.rep_min; ++k) {
                const int nxt = new_state();
                if (nxt < 0) return false;
                work.push_back({n.sub, cur, nxt});
                cur = nxt;
              }
              const int loop = new_state();
              if (loop < 0) return false;
              work.push_back({n.sub, cur, loop});
              states[size_t(loop)] = {Op::kSplit, cur, task.exit, -1};
            }
          } else {
            int cur = task.entry;
            for (int k = 0; k < n.rep_min; ++k) {
              const int nxt = (k + 1 == n.rep_min && n.rep_min == n.rep_max) ? task.exit : new_state();
              if (nxt < 0) return false;
              work.push_back({n.sub, cur, nxt});
              cur = nxt;
            }
            const int opt = n.rep_max - n.rep_min;
            for (int k = 0; k < opt; ++k) {
              const int body = new_state();
              const int nxt = (k + 1 == opt) ? task.exit : new_state();
              if (body < 0 || nxt < 0) return false;
              states[size_t(cur)] = {Op::kSplit, body, nxt, -1};
              work.push_back({n.sub, body, nxt});
              cur = nxt;
            }
          }
          break;
        }
      }
    }
    return true;
  }

  // Matches `re.match(rf"(.*\.)?({pattern})$", text)` in O(states.size() * text.size()).
  bool match(std::string_view text) const {
    const size_t S = states.size();
    std::vector<int> cur, next, work;
    std::vector<int> seen_eps(S, -1), seen_next(S, -1);
    cur.reserve(S);
    next.reserve(S);
    work.reserve(S);
    bool prefix_alive = true;
    for (size_t pos = 0; pos <= text.size(); ++pos) {
      const int gen = int(pos);
      auto add_eps = [&](int st) {
        if (st >= 0 && seen_eps[size_t(st)] != gen) {
          seen_eps[size_t(st)] = gen;
          work.push_back(st);
        }
      };
      work.clear();
      if (pos == 0 || (prefix_alive && text[pos - 1] == '.')) add_eps(start);
      for (int st : cur) add_eps(st);
      cur.clear();
      while (!work.empty()) {
        const int st = work.back();
        work.pop_back();
        const State& ns = states[size_t(st)];
        switch (ns.op) {
          case Op::kSplit:
            add_eps(ns.out1);
            add_eps(ns.out2);
            break;
          case Op::kAnchorStart:
            if (pos == 0) add_eps(ns.out1);
            break;
          case Op::kAnchorEnd:
            if (pos == text.size()) add_eps(ns.out1);
            break;
          case Op::kAccept:
            if (pos == text.size()) return true;
            break;
          case Op::kCharSet:
            cur.push_back(st);
            break;
        }
      }
      if (pos == text.size()) return false;
      const unsigned char c = static_cast<unsigned char>(text[pos]);
      if (c == '\n') prefix_alive = false;
      next.clear();
      for (int st : cur) {
        const State& ns = states[size_t(st)];
        if (charsets[size_t(ns.cs)].test(c) && ns.out1 >= 0 && seen_next[size_t(ns.out1)] != gen) {
          seen_next[size_t(ns.out1)] = gen;
          next.push_back(ns.out1);
        }
      }
      cur.swap(next);
    }
    return false;
  }
};

// Fast classification of a pattern: pure literal (including escaped punctuation like `\.`), fixed-length sequence of
// literals and `.` wildcards (common in per-layer rank_pattern configs), or general Thompson NFA.
enum class PatternKind : uint8_t { kLiteral, kFixedDot, kNfa };
struct CompiledPattern {
  PatternKind kind = PatternKind::kLiteral;
  std::string chars;
  std::vector<uint8_t> is_dot;
  PatternNfa nfa;

  bool compile(std::string_view pat, std::string* err) {
    chars.clear();
    is_dot.clear();
    bool has_dot = false;
    bool simple = true;
    for (size_t i = 0; i < pat.size(); ++i) {
      const char c = pat[i];
      if (c == '^' || c == '$' || c == '|' || c == '?' || c == '*' || c == '+' || c == '(' || c == ')' || c == '[' ||
          c == ']' || c == '{' || c == '}') {
        simple = false;
        break;
      }
      if (c == '.') {
        chars.push_back('.');
        is_dot.push_back(1);
        has_dot = true;
      } else if (c == '\\') {
        if (i + 1 >= pat.size()) {
          simple = false;
          break;
        }
        const char nx = pat[++i];
        if (std::isalnum(static_cast<unsigned char>(nx))) {
          simple = false;
          break;
        }
        chars.push_back(nx);
        is_dot.push_back(0);
      } else {
        chars.push_back(c);
        is_dot.push_back(0);
      }
    }
    if (simple) {
      kind = has_dot ? PatternKind::kFixedDot : PatternKind::kLiteral;
      return true;
    }
    kind = PatternKind::kNfa;
    return nfa.compile(pat, err);
  }

  bool match_non_literal(std::string_view text) const {
    if (kind == PatternKind::kFixedDot) {
      const size_t L = chars.size();
      if (text.size() < L) return false;
      const size_t start = text.size() - L;
      if (start > 0) {
        if (text[start - 1] != '.') return false;
        if (text.substr(0, start).find('\n') != std::string_view::npos) return false;
      }
      for (size_t k = L; k-- > 0;) {
        const char tc = text[start + k];
        if (is_dot[k]) {
          if (tc == '\n') return false;
        } else if (tc != chars[k]) {
          return false;
        }
      }
      return true;
    }
    return nfa.match(text);
  }
};

template <class T>
struct PatternMap {
  struct NonLiteral {
    size_t idx = 0;
    CompiledPattern pat;
  };
  std::vector<T> values;
  std::unordered_map<std::string, size_t> literal_first_idx;
  std::vector<NonLiteral> non_literal;

  bool build(const std::vector<std::pair<std::string, T>>& entries, const char* what, std::string* err) {
    values.clear();
    literal_first_idx.clear();
    non_literal.clear();
    values.reserve(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
      const std::string& key = entries[i].first;
      if (key.empty() || key.size() > kMaxPatternKeyBytes)
        return *err = std::string(what) + " key must be 1 to 256 bytes", false;
      CompiledPattern cp;
      std::string why;
      if (!cp.compile(key, &why))
        return *err = std::string(what) + "[\"" + shown(key) + "\"]: " + why, false;
      values.push_back(entries[i].second);
      if (cp.kind == PatternKind::kLiteral) literal_first_idx.try_emplace(std::move(cp.chars), i);
      else non_literal.push_back({i, std::move(cp)});
    }
    return true;
  }

  const T* find(std::string_view module_key) const {
    if (values.empty()) return nullptr;
    size_t best_idx = values.size();
    if (!literal_first_idx.empty()) {
      bool prefix_ok = true;
      for (size_t start = 0; start <= module_key.size(); ++start) {
        if (start == 0 || (prefix_ok && module_key[start - 1] == '.')) {
          const auto it = literal_first_idx.find(std::string(module_key.substr(start)));
          if (it != literal_first_idx.end() && it->second < best_idx) best_idx = it->second;
        }
        if (start < module_key.size() && module_key[start] == '\n') prefix_ok = false;
      }
    }
    for (const NonLiteral& entry : non_literal) {
      if (entry.idx >= best_idx) break;
      if (entry.pat.match_non_literal(module_key)) {
        best_idx = entry.idx;
        break;
      }
    }
    return best_idx < values.size() ? &values[best_idx] : nullptr;
  }
};

struct PatternMatcher {
  int global_rank = 0;
  double global_alpha = 8.0;
  bool rslora = false;
  PatternMap<int> ranks;
  PatternMap<double> alphas;

  bool build(const PeftConfig& cfg, std::string* err) {
    global_rank = cfg.rank;
    global_alpha = cfg.alpha;
    rslora = cfg.rslora;
    if (global_rank < 0 || global_rank > kMaxRank)
      return *err = "r " + std::to_string(global_rank) + ": a rank of 1 to 4096", false;
    if (!std::isfinite(global_alpha)) return *err = "lora_alpha must be a finite number", false;
    return ranks.build(cfg.rank_pattern, "rank_pattern", err) &&
           alphas.build(cfg.alpha_pattern, "alpha_pattern", err);
  }

  int rank_for(std::string_view module_key) const {
    if (const int* r = ranks.find(module_key)) return *r;
    return global_rank;
  }

  double alpha_for(std::string_view module_key) const {
    if (const double* a = alphas.find(module_key)) return *a;
    return global_alpha;
  }
};

// Parses adapter_config.json (ordered_json to preserve JSON insertion order for rank_pattern / alpha_pattern).
// Fills *out (including base and targets when JSON is an object, even if later validation throws).
void parse_peft_config(const ojson& c, PeftConfig* out) {
  if (!c.is_object()) throw std::runtime_error("not a JSON object");
  if (c.contains("base_model_name_or_path") && c["base_model_name_or_path"].is_string())
    out->base = shown(c["base_model_name_or_path"].get<std::string>());
  if (c.contains("target_modules") && c["target_modules"].is_string())
    out->targets = {shown(c["target_modules"].get<std::string>())};
  else if (c.contains("target_modules") && c["target_modules"].is_array())
    for (const ojson& t : c["target_modules"])
      if (t.is_string() && out->targets.size() < 64) out->targets.push_back(shown(t.get<std::string>()));

  const std::string type = c.value("peft_type", ojson()).is_string() ? c["peft_type"].get<std::string>() : "";
  if (type != "LORA") throw std::runtime_error("peft_type " + c.value("peft_type", ojson()).dump() + ": LORA is supported");
  if (given(c, "use_dora")) throw std::runtime_error("use_dora: DoRA adapters are not supported");
  if (given(c, "modules_to_save"))
    throw std::runtime_error("modules_to_save " + c["modules_to_save"].dump() + ": modules saved whole are not supported");
  if (given(c, "layer_replication")) throw std::runtime_error("layer_replication is not supported");
  if (given(c, "lora_bias")) throw std::runtime_error("lora_bias: adapters with a bias are not supported");
  if (given(c, "fan_in_fan_out")) throw std::runtime_error("fan_in_fan_out: Conv1D-style weights are not supported");
  // Plain LoRA tensors that mean something else: run on every token as plain LoRA, they would give other outputs.
  if (given(c, "alora_invocation_tokens"))
    throw std::runtime_error("alora_invocation_tokens: an activated LoRA (from its invocation tokens on) is not supported");
  if (given(c, "trainable_token_indices"))
    throw std::runtime_error("trainable_token_indices: adapters that retrain token embeddings are not supported");
  // Initializations that change the base's weights too (PiSSA, OLoRA, CorDA: the base less the adapter's start; LoftQ:
  // a quantized base): the adapter runs only beside that base, unless it was converted on saving (PEFT then writes
  // init_lora_weights true, with twice the rank).
  if (c.contains("init_lora_weights") && c["init_lora_weights"].is_string()) {
    const std::string init = c["init_lora_weights"].get<std::string>();
    for (const char* changed : {"pissa", "olora", "corda", "loftq"})
      if (init.starts_with(changed))
        throw std::runtime_error("init_lora_weights " + init + ": made for a base its initialization changed; " +
                                 "save it converted (path_initial_model_for_weight_conversion) to run it on the model");
  }

  // Validate rank_pattern (preserving JSON insertion order).
  std::vector<std::pair<std::string, int>> rank_pattern;
  int pat_min_rank = 0, pat_max_rank = 0;
  if (c.contains("rank_pattern") && !c["rank_pattern"].is_null()) {
    const ojson& rp = c["rank_pattern"];
    if (!rp.is_object()) throw std::runtime_error("rank_pattern must be a JSON object");
    if (rp.size() > kMaxPatternEntries)
      throw std::runtime_error("rank_pattern has more than " + std::to_string(kMaxPatternEntries) + " entries");
    rank_pattern.reserve(rp.size());
    for (auto it = rp.begin(); it != rp.end(); ++it) {
      const std::string& k = it.key();
      if (k.empty() || k.size() > kMaxPatternKeyBytes)
        throw std::runtime_error("rank_pattern key must be 1 to 256 bytes");
      int64_t rv = 0;
      if (!read_bounded_int(it.value(), 0, kMaxRank, &rv))
        throw std::runtime_error("rank_pattern[\"" + shown(k) + "\"]: a rank of 0 to 4096");
      CompiledPattern check_pat;
      std::string why;
      if (!check_pat.compile(k, &why))
        throw std::runtime_error("rank_pattern[\"" + shown(k) + "\"]: " + why);
      if (rv > 0) {
        pat_min_rank = pat_min_rank == 0 ? int(rv) : std::min(pat_min_rank, int(rv));
        pat_max_rank = std::max(pat_max_rank, int(rv));
      }
      rank_pattern.emplace_back(k, int(rv));
    }
  }

  // Validate alpha_pattern (preserving JSON insertion order).
  std::vector<std::pair<std::string, double>> alpha_pattern;
  bool any_nonzero_pat_alpha = false;
  if (c.contains("alpha_pattern") && !c["alpha_pattern"].is_null()) {
    const ojson& ap = c["alpha_pattern"];
    if (!ap.is_object()) throw std::runtime_error("alpha_pattern must be a JSON object");
    if (ap.size() > kMaxPatternEntries)
      throw std::runtime_error("alpha_pattern has more than " + std::to_string(kMaxPatternEntries) + " entries");
    alpha_pattern.reserve(ap.size());
    for (auto it = ap.begin(); it != ap.end(); ++it) {
      const std::string& k = it.key();
      if (k.empty() || k.size() > kMaxPatternKeyBytes)
        throw std::runtime_error("alpha_pattern key must be 1 to 256 bytes");
      if (!it.value().is_number())
        throw std::runtime_error("alpha_pattern[\"" + shown(k) + "\"]: must be a finite number");
      const double av = it.value().get<double>();
      if (!std::isfinite(av))
        throw std::runtime_error("alpha_pattern[\"" + shown(k) + "\"]: must be a finite number");
      CompiledPattern check_pat;
      std::string why;
      if (!check_pat.compile(k, &why))
        throw std::runtime_error("alpha_pattern[\"" + shown(k) + "\"]: " + why);
      if (av != 0.0) any_nonzero_pat_alpha = true;
      alpha_pattern.emplace_back(k, av);
    }
  }

  // Global r: in [1, 4096], or 0 when rank_pattern provides at least one positive rank.
  int64_t r = -1;
  const bool r_valid = c.contains("r") && read_bounded_int(c["r"], 0, kMaxRank, &r);
  if (!r_valid || (r == 0 && pat_max_rank == 0))
    throw std::runtime_error("r " + c.value("r", ojson()).dump() + ": a rank of 1 to 4096");

  // PEFT's default lora_alpha is 8.
  if (c.contains("lora_alpha") && !c["lora_alpha"].is_number())
    throw std::runtime_error("lora_alpha must be a number");
  const double alpha = c.contains("lora_alpha") ? c["lora_alpha"].get<double>() : 8.0;
  if (!std::isfinite(alpha)) throw std::runtime_error("lora_alpha must be a finite number");
  const ojson use_rslora = c.value("use_rslora", ojson());
  if (!use_rslora.is_null() && !use_rslora.is_boolean())
    throw std::runtime_error("use_rslora must be a boolean or null");
  const bool rslora = use_rslora == true;

  const int min_rank = r > 0 ? (pat_min_rank > 0 ? std::min(int(r), pat_min_rank) : int(r)) : pat_min_rank;
  const int max_rank = std::max(int(r), pat_max_rank);
  const double scale = r > 0 ? (rslora ? alpha / std::sqrt(double(r)) : alpha / double(r)) : 0.0;
  auto scale_ok = [&](double a, int rk) {
    const double s = rslora ? a / std::sqrt(double(rk)) : a / double(rk);
    return std::isfinite(float(s)) && float(s) != 0.f;
  };
  if (rank_pattern.empty() && alpha_pattern.empty()) {
    if (!scale_ok(alpha, int(r))) throw std::runtime_error("lora_alpha must give a finite nonzero float scale");
  } else if (alpha_pattern.empty()) {
    if (!scale_ok(alpha, min_rank) && !scale_ok(alpha, max_rank))
      throw std::runtime_error("lora_alpha must give a finite nonzero float scale");
  } else if (alpha == 0.0 && !any_nonzero_pat_alpha) {
    throw std::runtime_error("lora_alpha / alpha_pattern must give a finite nonzero float scale");
  }

  out->rank = int(r);
  out->scale = scale;
  out->alpha = alpha;
  out->rslora = rslora;
  out->rank_pattern = std::move(rank_pattern);
  out->alpha_pattern = std::move(alpha_pattern);
  out->min_rank = min_rank;
  out->max_rank = max_rank;
}

// A PEFT tensor name's layer (-1: the head), linear (as a .flyx file names it, "attn.q", "head"), side ('A' or 'B'),
// and module_key (with only optional leading "base_model.model." and trailing lora suffix stripped, matching HF PEFT's
// get_pattern_key input); false with `why` for a name the engine cannot run.
//   base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight                      (Qwen3, Llama)
//   base_model.model.model.language_model.layers.3.linear_attn.in_proj_qkv.lora_B.weight (Qwen3.5 / 3.8)
//   model.language_model.layers.3.linear_attn.in_proj_qkv.weight.lora_B.default          (the same, as some tools
//                                                                                        that extract a LoRA by SVD
//                                                                                        name it)
//   language_model.layers.3.attn.wq_du.lora_A.weight, ...mlp.experts.w1.lora_B.weight    (Inkling-2 as Tinker names
//                                                                                        its checkpoint's linears)
//   base_model.model.lm_head.lora_A.weight, language_model.lm_head.lora_B.weight         (the head)
bool is_word_char(char c) {
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
}

bool is_word(std::string_view s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), is_word_char);
}

// Matches `(?:lora_(A|B)(?:\.\w+)?\.weight|weight\.lora_(A|B)(?:\.\w+)?)$`.
bool parse_lora_suffix(std::string_view suf, char* side) {
  if (suf.starts_with("lora_") && suf.size() >= 6 && (suf[5] == 'A' || suf[5] == 'B')) {
    const char sd = suf[5];
    suf.remove_prefix(6);
    if (suf == ".weight" ||
        (suf.size() > 8 && suf.front() == '.' && suf.ends_with(".weight") && is_word(suf.substr(1, suf.size() - 8)))) {
      *side = sd;
      return true;
    }
    return false;
  }
  if (suf.starts_with("weight.lora_") && suf.size() >= 13 && (suf[12] == 'A' || suf[12] == 'B')) {
    const char sd = suf[12];
    suf.remove_prefix(13);
    if (suf.empty() || (suf.front() == '.' && is_word(suf.substr(1)))) {
      *side = sd;
      return true;
    }
  }
  return false;
}

const std::map<std::string, std::string>& lora_linear_map() {
  static const std::map<std::string, std::string> linears = {
      {"self_attn.q_proj", "attn.q"},        {"self_attn.gate_proj", "attn.gate"}, {"self_attn.k_proj", "attn.k"},
      {"self_attn.v_proj", "attn.v"},        {"self_attn.o_proj", "attn.o"},       {"mlp.gate_proj", "mlp.gate"},
      {"mlp.up_proj", "mlp.up"},             {"mlp.down_proj", "mlp.down"},        {"linear_attn.in_proj_qkv", "gdn.qkv"},
      {"linear_attn.in_proj_z", "gdn.z"},    {"linear_attn.in_proj_b", "gdn.b"},   {"linear_attn.in_proj_a", "gdn.a"},
      {"linear_attn.out_proj", "gdn.out"},
      // Inkling-2's relative attention (flyx_rel_attn_block) and routed experts (flyx_moe_block).
      {"attn.wq_du", "rel.q"},               {"attn.wk_dv", "rel.k"},              {"attn.wv_dv", "rel.v"},
      {"attn.wo_ud", "rel.o"},               {"attn.gate_attn", "rel.gate"},       {"attn.wr_du", "rel.rel"},
      {"mlp.experts.w1", "moe.gate"},        {"mlp.experts.w3", "moe.up"},         {"mlp.experts.w2", "moe.down"}};
  return linears;
}

bool parse_name(const std::string& name, int* layer, std::string* linear, char* side, std::string* module_key,
                std::string* why) {
  // Longer than any model's (the longest above is 85 bytes).
  if (name.size() > 256)
    return *why = "a name of " + std::to_string(name.size()) + " bytes, not a decoder layer's LoRA", false;
  const auto& linears = lora_linear_map();
  std::string_view sv = name;
  auto strip = [&](std::string_view pfx) {
    if (sv.starts_with(pfx)) sv.remove_prefix(pfx.size());
  };
  strip("base_model.model.");
  const std::string_view after_base = sv;
  strip("model.");
  strip("language_model.");
  strip("model.");
  bool matched = false;
  bool is_head = false;
  size_t suffix_with_dot_len = 0;
  std::string_view digits, mod, proj;
  if (sv.starts_with("lm_head.")) {
    const std::string_view suf = sv.substr(8);
    if (parse_lora_suffix(suf, side)) {
      matched = is_head = true;
      suffix_with_dot_len = suf.size() + 1;
    }
  } else if (sv.starts_with("layers.")) {
    std::string_view rest = sv.substr(7);
    size_t d = 0;
    while (d < rest.size() && rest[d] >= '0' && rest[d] <= '9') ++d;
    if (d > 0 && d < rest.size() && rest[d] == '.') {
      digits = rest.substr(0, d);
      rest.remove_prefix(d + 1);
      const size_t dot = rest.find('.');
      if (dot != std::string_view::npos) {
        mod = rest.substr(0, dot);
        if (mod == "self_attn" || mod == "attn" || mod == "mlp" || mod == "linear_attn") {
          rest.remove_prefix(dot + 1);
          auto try_proj = [&](size_t start) {
            const size_t dot2 = rest.find('.', start);
            if (dot2 == std::string_view::npos) return false;
            if (!is_word(rest.substr(start, dot2 - start))) return false;
            const std::string_view suf = rest.substr(dot2 + 1);
            if (!parse_lora_suffix(suf, side)) return false;
            proj = rest.substr(0, dot2);
            suffix_with_dot_len = suf.size() + 1;
            return true;
          };
          matched = (rest.starts_with("experts.") && try_proj(8)) || try_proj(0);
        }
      }
    }
  }
  if (!matched) {
    if (name.find("lora_magnitude_vector") != std::string::npos) *why = "a DoRA magnitude";
    else if (name.find("lora_embedding_") != std::string::npos) *why = "an embedding's adapter";
    else if (name.find("visual") != std::string::npos || name.find("vision") != std::string::npos)
      *why = "a vision tower's adapter";
    else if (name.find("embed_tokens") != std::string::npos) *why = "the embedding's adapter";
    else *why = "not a decoder layer's or the head's LoRA";
    return false;
  }
  *module_key = std::string(after_base.substr(0, after_base.size() - suffix_with_dot_len));
  if (is_head) return *layer = -1, *linear = "head", true;
  const std::string key = std::string(mod) + "." + std::string(proj);
  const auto it = linears.find(key);
  if (it == linears.end()) return *why = "an adapter on " + key + ", a linear flyx does not adapt", false;
  if (digits.size() > 5) return *why = "a layer past any model's", false;
  *layer = std::stoi(std::string(digits));
  *linear = it->second;
  return true;
}

std::string dims(const std::vector<int64_t>& shape) {
  std::string s;
  for (size_t i = 0; i < shape.size(); ++i) s += (i ? ", " : "[") + std::to_string(shape[i]);
  return s + "]";
}

// One tensor of the safetensors header as read_peft_dir reads it: a decoder layer's linear or the head, F32, BF16 or
// F16, lora_A [r_m, in] and lora_B [out, r_m]; a routed expert stack's in Tinker's packing, where the side the experts
// share is [1, r_m, in] or [1, out, r_m] (read as the matrix it holds) and the other one [E, r_m, in] or [E, out, r_m].
// false with `why` (its name first).
struct Tensor {
  int layer = 0, dtype = -1;  // layer -1: the head
  std::string linear;
  std::string module_key;
  char side = 0;
  int rank = 0;
  double scale = 0.0;
  std::vector<int64_t> shape;  // as read: the shared side of an expert stack without its leading 1
};

bool check_tensor(const std::string& key, const json& r, const PatternMatcher& matcher, Tensor* t, std::string* why) {
  const std::string name = shown(key);
  std::string no;
  if (!parse_name(key, &t->layer, &t->linear, &t->side, &t->module_key, &no)) return *why = name + ": " + no, false;
  if (!r.is_object() || !r.contains("dtype") || !r["dtype"].is_string())
    return *why = name + ": tensor entry missing string dtype", false;
  const std::string dtype = shown(r["dtype"].get<std::string>());
  t->dtype = lora_dtype_of(dtype);
  if (t->dtype < 0) return *why = name + ": dtype " + dtype + " (F32, BF16 or F16)", false;
  if (!read_safetensors_shape(r, &t->shape, &no)) return *why = name + ": " + no, false;
  const std::vector<int64_t> raw_shape = t->shape;
  for (int64_t d : t->shape)
    if (d <= 0) return *why = name + ": shape " + dims(t->shape) + " has an empty dimension", false;
  if (t->linear.starts_with("moe.")) {
    // gate and up: one lora_A shared, a lora_B per expert; down: a lora_A per expert, one lora_B shared.
    const bool shared = (t->side == 'A') == (t->linear != "moe.down");
    if (t->shape.size() != 3 || (shared && t->shape[0] != 1))
      return *why = name + ": shape " + dims(t->shape) + "; a routed expert stack's lora_" + t->side + " is " +
                    (shared ? "[1, " : "[experts, ") + (t->side == 'A' ? "r, in]" : "out, r]") +
                    " (gate and up share their lora_A, down its lora_B)",
             false;
    if (shared) t->shape.erase(t->shape.begin());
  } else if (t->shape.size() != 2) {
    return *why = name + ": shape " + dims(t->shape) + ", not a matrix", false;
  }
  const int r_m = matcher.rank_for(t->module_key);
  if (r_m == 0)
    return *why = name + ": resolved rank is 0 (module \"" + shown(t->module_key) + "\" is disabled by rank_pattern)",
           false;
  if (r_m < 1 || r_m > kMaxRank)
    return *why = name + ": resolved rank " + std::to_string(r_m) + " is not in 1 to 4096", false;
  const double alpha_m = matcher.alpha_for(t->module_key);
  const double scale_m = matcher.rslora ? alpha_m / std::sqrt(double(r_m)) : alpha_m / double(r_m);
  if (!std::isfinite(float(scale_m)) || float(scale_m) == 0.f)
    return *why = name + ": resolved lora_alpha gives a non-finite or zero float scale", false;
  if ((t->side == 'A' ? t->shape[t->shape.size() - 2] : t->shape.back()) != r_m)
    return *why = name + ": shape " + dims(raw_shape) + " is not of rank r = " + std::to_string(r_m) +
                  " (lora_A [r, in], lora_B [out, r])",
           false;
  t->rank = r_m;
  t->scale = scale_m;
  return true;
}

// A safetensors header's tensors as the adapter's: each one checked (check_tensor), and every decoder layer's linear
// with one lora_A and one lora_B of identical resolved (rank, scale), never a second of either (two spellings of one
// name) nor one alone.  The listing of a repository's adapters (peft_header_ok) and the load (read_peft_dir) both take
// this, so that one a listing calls loadable loads.  false with `why`.
struct ModuleRankScale {
  int rank = 0;
  double scale = 0.0;
};
struct Paired {
  std::vector<std::pair<std::string, Tensor>> tensors;  // the header's key and its tensor, in the header's order
  std::set<std::string> linears;                         // those it sits beside ("attn.q", "gdn.qkv", "head", ...)
  std::map<std::string, ModuleRankScale> modules;        // place(t) -> resolved (rank, scale)
  int layers = 0;                                        // one past its last layer (the head is none)
  int min_rank = 0;
  int max_rank = 0;
};

// Where a tensor sits: "L3.attn.q", "head".
std::string place(const Tensor& t) {
  return t.layer < 0 ? t.linear : "L" + std::to_string(t.layer) + "." + t.linear;
}

bool pair_tensors(const json& h, const PatternMatcher& matcher, Paired* out, std::string* why) {
  if (!h.is_object()) return *why = "not a JSON object", false;
  struct SideState {
    bool a = false;
    bool b = false;
    int rank = 0;
    double scale = 0.0;
  };
  std::map<std::string, SideState> sides;  // "L3.attn.q" -> lora_A/B presence and resolved (rank, scale)
  for (auto it = h.begin(); it != h.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    Tensor t;
    if (!check_tensor(it.key(), it.value(), matcher, &t, why)) return false;
    const std::string key = place(t);
    auto [sit, inserted] = sides.try_emplace(key);
    SideState& st = sit->second;
    bool& seen = t.side == 'A' ? st.a : st.b;
    if (seen) return *why = shown(it.key()) + ": a second lora_" + t.side + " on " + key, false;
    if (inserted) {
      st.rank = t.rank;
      st.scale = t.scale;
    } else if (st.rank != t.rank || st.scale != t.scale) {
      return *why = shown(it.key()) + ": lora_A and lora_B on " + key + " resolved to different rank or scale", false;
    }
    seen = true;
    out->linears.insert(t.linear);
    out->layers = std::max(out->layers, t.layer + 1);
    out->min_rank = out->min_rank == 0 ? t.rank : std::min(out->min_rank, t.rank);
    out->max_rank = std::max(out->max_rank, t.rank);
    out->tensors.emplace_back(it.key(), std::move(t));
  }
  if (sides.empty()) return *why = std::string("no LoRA tensors in ") + kWeights, false;
  for (const auto& [key, s] : sides) {
    if (!s.a || !s.b) return *why = key + " has lora_" + (s.a ? "A" : "B") + " alone", false;
    out->modules.emplace(key, ModuleRankScale{s.rank, s.scale});
  }
  return true;
}

}  // namespace

bool peft_config_ok(const std::string& text, PeftConfig* out, std::string* why) {
  try {
    if (!interfaces::json_depth_within(text)) throw std::runtime_error("nested too deeply");
    const ojson c = ojson::parse(text);
    parse_peft_config(c, out);
    return true;
  } catch (const std::exception& e) {
    *why = e.what();
    return false;
  }
}

bool peft_header_ok(const std::string& header, const PeftConfig& cfg, std::string* why,
                    std::vector<std::string>* linears, int* layers) {
  try {
    if (header.size() > kSafetensorsHeaderMaxBytes) throw std::runtime_error("a header of more than 16 MiB");
    if (!interfaces::json_depth_within(header)) throw std::runtime_error("nested too deeply");
    PatternMatcher matcher;
    if (!matcher.build(cfg, why)) return false;
    Paired p;
    if (!pair_tensors(json::parse(header), matcher, &p, why)) return false;
    if (linears) linears->assign(p.linears.begin(), p.linears.end());
    if (layers) *layers = p.layers;
    return true;
  } catch (const std::exception& e) {
    *why = e.what();
    return false;
  }
}

bool is_peft_dir(const std::string& path, const PathAllowFn& allow_path) {
  return is_config_dir(path, kConfig, allow_path);
}

bool read_peft_dir(const std::string& dir, std::vector<std::unique_ptr<os::MappedFile>>* maps,
                   ModelFile::Contents* out, std::string* err, const PathAllowFn& allow_path) {
  const fs::path root = to_path(dir);
  const fs::path weights = root / kWeights;
  const fs::path cfg_path = root / kConfig;
  const fs::path bin_path = root / "adapter_model.bin";
  if (!require_allowed_path(allow_path, dir, err) ||
      !require_allowed_path(allow_path, from_path(weights), err))
    return false;
  std::error_code ec;
  if (!fs::is_regular_file(weights, ec)) {
    if ((!allow_path || allow_path(from_path(bin_path))) && fs::is_regular_file(bin_path, ec))
      return *err = dir + ": adapter_model.bin (a pickle) is not read; save the adapter as safetensors", false;
    return *err = dir + ": no " + kWeights + " beside its " + kConfig, false;
  }
  if (!require_allowed_path(allow_path, from_path(cfg_path), err)) return false;
  try {
    std::string cfg_text, why;
    if (!read_bounded_text_file(cfg_path, kPeftConfigMaxBytes, kConfig,
                                "more than an adapter's config holds (16 MiB)", &cfg_text, &why))
      return *err = dir + ": " + why, false;
    if (!interfaces::json_depth_within(cfg_text))
      return *err = dir + ": " + kConfig + " nested too deeply", false;
    const ojson cfg_json = ojson::parse(cfg_text);
    PeftConfig cfg;
    parse_peft_config(cfg_json, &cfg);
    PatternMatcher matcher;
    if (!matcher.build(cfg, &why)) return *err = dir + ": " + why, false;

    SafetensorsFile sf;
    if (!open_safetensors(from_path(weights), &sf, err)) return false;
    Paired paired;
    if (!pair_tensors(sf.header, matcher, &paired, &why)) return *err = dir + ": " + why, false;

    *out = {};
    for (const auto& [key, t] : paired.tensors) {
      flyx_tensor_view v{};
      if (!fill_safetensors_view(sf, sf.header.at(key), t.dtype, t.shape, &v, &why))
        return *err = dir + ": " + shown(key) + ": " + why, false;
      const std::string name = "target." + place(t) + (t.side == 'A' ? ".lora_a" : ".lora_b");
      out->index[name] = out->tensors.size();
      out->names.push_back(name);
      out->tensors.push_back(v);
    }
    for (size_t i = 0; i < out->tensors.size(); ++i) out->tensors[i].name = out->names[i].c_str();
    json lora = {{"rank", cfg.rank},
                 {"scale", cfg.scale},
                 {"alpha", cfg.alpha},
                 {"rslora", cfg.rslora},
                 {"layout", "hf"},
                 {"layers", paired.layers},
                 {"linears", std::vector<std::string>(paired.linears.begin(), paired.linears.end())}};
    bool any_differs = cfg.rank == 0;
    for (const auto& [pl, info] : paired.modules) {
      if (info.rank != cfg.rank || float(info.scale) != float(cfg.scale)) {
        any_differs = true;
        break;
      }
    }
    if (any_differs) {
      json mods = json::object();
      for (const auto& [pl, info] : paired.modules)
        mods["target." + pl] = {{"rank", info.rank}, {"scale", info.scale}};
      lora["modules"] = std::move(mods);
      lora["min_rank"] = paired.min_rank;
      lora["max_rank"] = paired.max_rank;
    }
    out->arch = "lora";
    json source = {{"lora", from_path(root.filename().empty() ? root.parent_path().filename() : root.filename())}};
    if (cfg_json.contains("base_model_name_or_path") && cfg_json["base_model_name_or_path"].is_string())
      source["base_model"] = cfg_json["base_model_name_or_path"].get<std::string>();
    out->header = {{"arch", "lora"}, {"kind", "lora"}, {"lora", lora}, {"source", source}};
    maps->push_back(std::move(sf.map));
  } catch (const std::exception& e) {
    *err = dir + ": " + e.what();
    return false;
  }
  return true;
}

namespace {

bool has_safetensors_ext(const fs::path& p) {
  std::string ext = from_path(p.extension());
  for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return ext == ".safetensors";
}

bool peek_packed_lora_format(const fs::path& file, std::string* fmt_out) {
  std::ifstream f(file, std::ios::binary | std::ios::ate);
  const std::streamoff fsz = f.tellg();
  if (!f || fsz < 10) return false;
  f.seekg(0);
  uint64_t hlen = 0;
  if (!f.read(reinterpret_cast<char*>(&hlen), 8)) return false;
  if (hlen < 2 || hlen > kSafetensorsHeaderMaxBytes || hlen > uint64_t(fsz) - 8) return false;
  std::string hdr(size_t(hlen), '\0');
  if (!f.read(hdr.data(), std::streamsize(hlen))) return false;
  if (!interfaces::json_depth_within(hdr)) return false;
  const json h = json::parse(hdr, nullptr, false);
  if (h.is_discarded() || !h.is_object()) return false;
  const auto mit = h.find("__metadata__");
  if (mit == h.end() || !mit->is_object()) return false;
  const auto fit = mit->find("format");
  if (fit == mit->end() || !fit->is_string()) return false;
  const std::string& fmt = fit->get_ref<const std::string&>();
  if (!fmt.starts_with("patch-packed-")) return false;
  if (fmt_out) *fmt_out = fmt;
  return true;
}

void find_packed_lora_files(const fs::path& dir, const PathAllowFn& allow_path, std::vector<fs::path>* out,
                            bool* any_denied) {
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    std::error_code fe;
    if (!entry.is_regular_file(fe)) continue;
    const fs::path p = entry.path();
    if (!has_safetensors_ext(p)) continue;
    if (allow_path && !allow_path(from_path(p))) {
      if (any_denied) *any_denied = true;
      continue;
    }
    if (peek_packed_lora_format(p, nullptr)) out->push_back(p);
  }
  std::sort(out->begin(), out->end());
}

bool parse_packed_module(const std::string& name, int* layer, std::string* linear, std::string* why) {
  if (name.size() > 256)
    return *why = "a module name of " + std::to_string(name.size()) + " bytes, not a decoder linear", false;
  std::string_view sv = name;
  auto strip = [&](std::string_view pfx) {
    if (sv.starts_with(pfx)) sv.remove_prefix(pfx.size());
  };
  strip("base_model.model.");
  strip("model.");
  strip("language_model.");
  strip("model.");
  if (sv == "lm_head") {
    *layer = -1;
    *linear = "head";
    return true;
  }
  if (sv.starts_with("layers.")) {
    std::string_view rest = sv.substr(7);
    size_t d = 0;
    while (d < rest.size() && rest[d] >= '0' && rest[d] <= '9') ++d;
    if (d > 0 && d < rest.size() && rest[d] == '.') {
      const std::string_view digits = rest.substr(0, d);
      rest.remove_prefix(d + 1);
      const size_t dot = rest.find('.');
      if (dot != std::string_view::npos) {
        const std::string_view mod = rest.substr(0, dot);
        const std::string_view proj = rest.substr(dot + 1);
        if ((mod == "self_attn" || mod == "attn" || mod == "mlp" || mod == "linear_attn") &&
            (is_word(proj) || (proj.starts_with("experts.") && is_word(proj.substr(8))))) {
          const std::string key = std::string(mod) + "." + std::string(proj);
          const auto& linears = lora_linear_map();
          const auto it = linears.find(key);
          if (it == linears.end()) return *why = "an adapter on " + key + ", a linear flyx does not adapt", false;
          if (it->second.starts_with("moe."))
            return *why = "routed expert stack adapters (" + key + ") are not supported in patch-packed-1", false;
          if (digits.size() > 5) return *why = "a layer past any model's", false;
          *layer = std::stoi(std::string(digits));
          *linear = it->second;
          return true;
        }
      }
    }
  }
  if (name.find("visual") != std::string::npos || name.find("vision") != std::string::npos)
    *why = "a vision tower's adapter";
  else if (name.find("embed_tokens") != std::string::npos)
    *why = "the embedding's adapter";
  else
    *why = "not a decoder layer's or the head's linear";
  return false;
}

bool read_json_positive_dim(const json& v, int64_t hi, int64_t* out) {
  if (!v.is_number_integer()) return false;
  if (v.is_number_unsigned()) {
    const uint64_t u = v.get<uint64_t>();
    if (u == 0 || u > uint64_t(hi)) return false;
    *out = int64_t(u);
    return true;
  }
  const int64_t s = v.get<int64_t>();
  if (s <= 0 || s > hi) return false;
  *out = s;
  return true;
}

bool parse_packed_offsets(const SafetensorsFile& sf, const json& entry, uint64_t want_bytes,
                          const void** data_out, std::string* why) {
  const auto off_it = entry.find("data_offsets");
  if (off_it == entry.end() || !off_it->is_array() || off_it->size() != 2)
    return *why = "data_offsets must be two non-negative integers", false;
  uint64_t offsets[2];
  for (size_t i = 0; i < 2; ++i) {
    const auto& el = (*off_it)[i];
    if (el.is_number_unsigned()) offsets[i] = el.get<uint64_t>();
    else if (el.is_number_integer() && el.get<int64_t>() >= 0) offsets[i] = uint64_t(el.get<int64_t>());
    else return *why = "data_offsets must be two non-negative integers", false;
  }
  if (offsets[0] > offsets[1] || offsets[1] > sf.data_size)
    return *why = "data_offsets outside the file (truncated download?)", false;
  if (offsets[1] - offsets[0] != want_bytes)
    return *why = "byte size does not match packed shape", false;
  *data_out = sf.map->data() + sf.data_start + offsets[0];
  return true;
}

}  // namespace

bool is_packed_lora(const std::string& path, const PathAllowFn& allow_path) {
  if (allow_path && !allow_path(path)) return false;
  const fs::path p = to_path(path);
  std::error_code ec;
  if (fs::is_regular_file(p, ec)) return peek_packed_lora_format(p, nullptr);
  if (fs::is_directory(p, ec)) {
    if (fs::is_regular_file(p / kConfig, ec)) return false;
    std::vector<fs::path> files;
    find_packed_lora_files(p, allow_path, &files, nullptr);
    return !files.empty();
  }
  return false;
}

bool read_packed_lora(const std::string& path, std::vector<std::unique_ptr<os::MappedFile>>* maps,
                      ModelFile::Contents* out, std::string* err, const PathAllowFn& allow_path) {
  if (!require_allowed_path(allow_path, path, err)) return false;
  fs::path file_path = to_path(path);
  std::error_code ec;
  if (fs::is_directory(file_path, ec)) {
    std::vector<fs::path> files;
    bool denied = false;
    find_packed_lora_files(file_path, allow_path, &files, &denied);
    if (files.empty())
      return *err = path + (denied ? ": path is not allowed by remote path policy"
                                   : ": no patch-packed-1 .safetensors file in directory"),
             false;
    if (files.size() > 1)
      return *err = path + ": directory contains " + std::to_string(files.size()) +
                    " patch-packed-1 .safetensors files; pass one file path directly",
             false;
    file_path = files[0];
  }
  const std::string fpath = from_path(file_path);
  if (!require_allowed_path(allow_path, fpath, err)) return false;
  try {
    SafetensorsFile sf;
    if (!open_safetensors(fpath, &sf, err)) return false;
    const auto mit = sf.header.find("__metadata__");
    if (mit == sf.header.end() || !mit->is_object())
      return *err = fpath + ": missing __metadata__ object for patch-packed-1", false;
    const json& meta = *mit;
    const std::string fmt =
        meta.contains("format") && meta["format"].is_string() ? meta["format"].get<std::string>() : "";
    if (fmt != "patch-packed-1")
      return *err = fpath + ": format \"" + shown(fmt) + "\" is not supported (expected \"patch-packed-1\")", false;
    const std::string blk =
        meta.contains("block") && meta["block"].is_string() ? meta["block"].get<std::string>() : "";
    if (blk != "64")
      return *err = fpath + ": block \"" + shown(blk) + "\" is not supported (expected \"64\")", false;
    if (!meta.contains("shapes") || !meta["shapes"].is_string())
      return *err = fpath + ": __metadata__.shapes must be a JSON object string", false;
    const std::string& shapes_str = meta["shapes"].get_ref<const std::string&>();
    if (!interfaces::json_depth_within(shapes_str))
      return *err = fpath + ": __metadata__.shapes nested too deeply", false;
    const json shapes = json::parse(shapes_str);
    if (!shapes.is_object() || shapes.empty())
      return *err = fpath + ": __metadata__.shapes must be a non-empty JSON object", false;

    struct PackedMod {
      std::string pl;
      int layer = 0;
      std::string linear;
      int64_t out_dim = 0, in_dim = 0;
      double scale = 1.0;
      bool has_a4 = false, has_b4 = false, has_a8 = false, has_b8 = false;
      flyx_tensor_view a4{}, b4{}, a8{}, b8{};
    };
    std::map<std::string, PackedMod> mods;
    std::set<std::string> seen_places;
    for (auto it = shapes.begin(); it != shapes.end(); ++it) {
      const std::string& m = it.key();
      const json& dims_j = it.value();
      int layer = 0;
      std::string linear, why;
      if (!parse_packed_module(m, &layer, &linear, &why))
        return *err = fpath + ": " + shown(m) + ": " + why, false;
      if (!dims_j.is_array() || dims_j.size() != 2)
        return *err = fpath + ": shapes[\"" + shown(m) + "\"] must be [out, in]", false;
      int64_t out_dim = 0, in_dim = 0;
      if (!read_json_positive_dim(dims_j[0], 1LL << 24, &out_dim) ||
          !read_json_positive_dim(dims_j[1], 1LL << 20, &in_dim))
        return *err = fpath + ": shapes[\"" + shown(m) + "\"] has invalid dimensions", false;
      const std::string pl = layer < 0 ? linear : "L" + std::to_string(layer) + "." + linear;
      if (!seen_places.insert(pl).second)
        return *err = fpath + ": duplicate linear " + pl + " in __metadata__.shapes", false;
      PackedMod pm;
      pm.pl = pl;
      pm.layer = layer;
      pm.linear = std::move(linear);
      pm.out_dim = out_dim;
      pm.in_dim = in_dim;
      mods.emplace(m, std::move(pm));
    }

    if (meta.contains("scales") && !meta["scales"].is_null()) {
      if (!meta["scales"].is_string())
        return *err = fpath + ": __metadata__.scales must be a JSON object string", false;
      const std::string& scales_str = meta["scales"].get_ref<const std::string&>();
      if (!interfaces::json_depth_within(scales_str))
        return *err = fpath + ": __metadata__.scales nested too deeply", false;
      const json scales = json::parse(scales_str);
      if (!scales.is_object())
        return *err = fpath + ": __metadata__.scales must be a JSON object", false;
      for (auto it = scales.begin(); it != scales.end(); ++it) {
        const auto mit2 = mods.find(it.key());
        if (mit2 == mods.end())
          return *err = fpath + ": scales[\"" + shown(it.key()) + "\"] names a linear not in shapes", false;
        if (!it.value().is_number())
          return *err = fpath + ": scales[\"" + shown(it.key()) + "\"] must be a finite nonzero number", false;
        const double sc = it.value().get<double>();
        if (!std::isfinite(float(sc)) || float(sc) == 0.f)
          return *err = fpath + ": scales[\"" + shown(it.key()) + "\"] must give a finite nonzero float scale", false;
        mit2->second.scale = sc;
      }
    }

    for (auto it = sf.header.begin(); it != sf.header.end(); ++it) {
      if (it.key() == "__metadata__") continue;
      const std::string& key = it.key();
      const size_t dot = key.rfind('.');
      if (dot == std::string::npos || dot == 0)
        return *err = fpath + ": " + shown(key) + ": expected <module>.{A4,B4,A8,B8}", false;
      const std::string raw_mod = key.substr(0, dot);
      const std::string_view suf = std::string_view(key).substr(dot + 1);
      if (suf != "A4" && suf != "B4" && suf != "A8" && suf != "B8")
        return *err = fpath + ": " + shown(key) + ": unsupported tensor suffix (expected A4, B4, A8 or B8)", false;
      const auto mit2 = mods.find(raw_mod);
      if (mit2 == mods.end())
        return *err = fpath + ": " + shown(key) + ": module \"" + shown(raw_mod) + "\" missing from __metadata__.shapes",
               false;
      PackedMod& pm = mit2->second;
      const json& entry = it.value();
      if (!entry.is_object() || !entry.contains("dtype") || !entry["dtype"].is_string() ||
          entry["dtype"].get<std::string>() != "U8")
        return *err = fpath + ": " + shown(key) + ": packed tensor dtype must be U8", false;
      std::vector<int64_t> sh;
      std::string why;
      if (!read_safetensors_shape(entry, &sh, &why))
        return *err = fpath + ": " + shown(key) + ": " + why, false;
      if (sh.size() != 2 || sh[0] < 1 || sh[0] > kMaxRank || sh[1] <= 0)
        return *err = fpath + ": " + shown(key) + ": shape " + dims(sh) + " must be [1..4096, row_bytes]", false;
      const bool is_a = suf[0] == 'A';
      const bool is_4 = suf[1] == '4';
      const int32_t dt = is_4 ? FLYX_DT_LORA_Q4_64 : FLYX_DT_LORA_Q8_64;
      const int64_t dim = is_a ? pm.in_dim : pm.out_dim;
      const int64_t want_w = flyx_lora_packed_row_bytes(dt, dim);
      if (sh[1] != want_w)
        return *err = fpath + ": " + shown(key) + ": byte width " + std::to_string(sh[1]) + ", expected " +
                      std::to_string(want_w) + " for dim " + std::to_string(dim),
               false;
      const uint64_t want_bytes = uint64_t(sh[0]) * uint64_t(want_w);
      const void* ptr = nullptr;
      if (!parse_packed_offsets(sf, entry, want_bytes, &ptr, &why))
        return *err = fpath + ": " + shown(key) + ": " + why, false;
      flyx_tensor_view v{};
      v.dtype = dt;
      v.ndim = 2;
      v.shape[0] = sh[0];
      v.shape[1] = dim;
      v.data = ptr;
      v.nbytes = want_bytes;
      bool* seen = is_a ? (is_4 ? &pm.has_a4 : &pm.has_a8) : (is_4 ? &pm.has_b4 : &pm.has_b8);
      flyx_tensor_view* slot = is_a ? (is_4 ? &pm.a4 : &pm.a8) : (is_4 ? &pm.b4 : &pm.b8);
      if (*seen) return *err = fpath + ": duplicate tensor " + shown(key), false;
      *seen = true;
      *slot = v;
    }

    *out = {};
    std::set<std::string> linears;
    json mods_json = json::object();
    int layers = 0, min_rank = 0, max_rank = 0;
    auto push_view = [&](const std::string& name, const flyx_tensor_view& v) {
      out->index[name] = out->tensors.size();
      out->names.push_back(name);
      out->tensors.push_back(v);
    };
    for (const auto& [raw_mod, pm] : mods) {
      if (pm.has_a4 != pm.has_b4)
        return *err = fpath + ": " + shown(raw_mod) + " has " + (pm.has_a4 ? "A4" : "B4") + " alone", false;
      if (pm.has_a8 != pm.has_b8)
        return *err = fpath + ": " + shown(raw_mod) + " has " + (pm.has_a8 ? "A8" : "B8") + " alone", false;
      if (pm.has_a4 && pm.a4.shape[0] != pm.b4.shape[0])
        return *err = fpath + ": " + shown(raw_mod) + ": A4 rank " + std::to_string(pm.a4.shape[0]) +
                      " != B4 rank " + std::to_string(pm.b4.shape[0]),
               false;
      if (pm.has_a8 && pm.a8.shape[0] != pm.b8.shape[0])
        return *err = fpath + ": " + shown(raw_mod) + ": A8 rank " + std::to_string(pm.a8.shape[0]) +
                      " != B8 rank " + std::to_string(pm.b8.shape[0]),
               false;
      const int r4 = pm.has_a4 ? int(pm.a4.shape[0]) : 0;
      const int r8 = pm.has_a8 ? int(pm.a8.shape[0]) : 0;
      const int total_r = r4 + r8;
      if (total_r <= 0 || total_r > kMaxRank)
        return *err = fpath + ": " + shown(raw_mod) + ": combined rank " + std::to_string(total_r) +
                      " must be in 1..4096",
               false;
      const std::string base = "target." + pm.pl;
      if (r4 > 0) {
        push_view(base + ".lora_a", pm.a4);
        push_view(base + ".lora_b", pm.b4);
        if (r8 > 0) {
          push_view(base + ".lora_a8", pm.a8);
          push_view(base + ".lora_b8", pm.b8);
        }
        mods_json[base] = {{"rank", r4}, {"rank8", r8}, {"scale", pm.scale}};
      } else {
        // 8-bit-only linear: bind in primary (lora_a, lora_b, rank) with FLYX_DT_LORA_Q8_64 so a >= 0 always holds.
        push_view(base + ".lora_a", pm.a8);
        push_view(base + ".lora_b", pm.b8);
        mods_json[base] = {{"rank", r8}, {"rank8", 0}, {"scale", pm.scale}};
      }
      linears.insert(pm.linear);
      layers = std::max(layers, pm.layer + 1);
      min_rank = min_rank == 0 ? total_r : std::min(min_rank, total_r);
      max_rank = std::max(max_rank, total_r);
    }
    for (size_t i = 0; i < out->tensors.size(); ++i) out->tensors[i].name = out->names[i].c_str();
    json lora = {{"rank", 0},
                 {"scale", 1.0},
                 {"alpha", 1.0},
                 {"rslora", false},
                 {"layout", "hf"},
                 {"packed", true},
                 {"layers", layers},
                 {"linears", std::vector<std::string>(linears.begin(), linears.end())},
                 {"min_rank", min_rank},
                 {"max_rank", max_rank},
                 {"modules", std::move(mods_json)}};
    out->arch = "lora";
    json source = {{"lora", from_path(file_path.filename())}};
    out->header = {{"arch", "lora"}, {"kind", "lora"}, {"lora", std::move(lora)}, {"source", std::move(source)}};
    maps->push_back(std::move(sf.map));
  } catch (const std::exception& e) {
    *err = fpath + ": " + e.what();
    return false;
  }
  return true;
}

}  // namespace flyx::modelfile
