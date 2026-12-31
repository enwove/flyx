// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/tokenizer/pretokenize.h"

#include <array>
#include <cstdlib>
#include <cstring>

#include "core/tokenizer/utf8.h"
#include "utf8proc.h"

namespace flyx {
namespace {

enum Cls : uint8_t { kOther = 0, kL = 1, kM = 2, kN = 4, kWS = 8, kCRLF = 16, kLu = 32, kLl = 64, kLo = 128 };

bool is_white_space(int32_t c) {
  // Unicode White_Space property.
  return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

constexpr std::array<uint8_t, 128> make_ascii_cls() {
  std::array<uint8_t, 128> t{};
  for (int c = 0; c < 128; ++c) {
    uint8_t r = 0;
    if (c >= 'A' && c <= 'Z') r |= kL | kLu;
    if (c >= 'a' && c <= 'z') r |= kL | kLl;
    if (c >= '0' && c <= '9') r |= kN;
    if ((c >= 0x09 && c <= 0x0D) || c == 0x20) r |= kWS;
    if (c == '\r' || c == '\n') r |= kCRLF;
    t[static_cast<size_t>(c)] = r;
  }
  return t;
}

constexpr std::array<uint8_t, 128> kAsciiCls = make_ascii_cls();

inline uint8_t classify_category(utf8proc_propval_t cat, int32_t c) noexcept {
  uint8_t r = 0;
  switch (cat) {
    case UTF8PROC_CATEGORY_LU: case UTF8PROC_CATEGORY_LT:
      r |= kL | kLu; break;
    case UTF8PROC_CATEGORY_LL:
      r |= kL | kLl; break;
    case UTF8PROC_CATEGORY_LM: case UTF8PROC_CATEGORY_LO:
      r |= kL | kLo; break;
    case UTF8PROC_CATEGORY_MN: case UTF8PROC_CATEGORY_MC: case UTF8PROC_CATEGORY_ME:
      r |= kM; break;
    case UTF8PROC_CATEGORY_ND: case UTF8PROC_CATEGORY_NL: case UTF8PROC_CATEGORY_NO:
      r |= kN; break;
    default: break;
  }
  if (is_white_space(c)) r |= kWS;
  return r;
}

// True when a valid non-ASCII scalar cannot decompose, reorder, or compose as the second member of any pair under
// utf8proc_map(..., UTF8PROC_STABLE | UTF8PROC_COMPOSE) — matching third_party/utf8proc/utf8proc.c.
inline bool nfc_inert_non_ascii(int32_t uc, const utf8proc_property_t* p) noexcept {
  if (p->combining_class != 0) return false;
  if (p->decomp_seqindex != UINT16_MAX && p->decomp_type == 0) return false;
  if (p->comb_index >= 0x8000 && p->comb_index != UINT16_MAX) return false;
  if ((uc >= 0x1161 && uc <= 0x11C2) || (uc >= 0xAC00 && uc <= 0xD7A3)) return false;
  return true;
}

int32_t ascii_lower(int32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

// Matches (?i:'s|'t|'re|'ve|'m|'ll|'d) at position `p`; returns the end position (> p) on match, else `p`.
template <class CpAt>
inline size_t match_contraction(size_t p, size_t n, CpAt&& cp) {
  if (p + 1 < n && cp(p) == '\'') {
    const int32_t a = ascii_lower(cp(p + 1));
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return p + 2;
    if (p + 2 < n) {
      const int32_t b = ascii_lower(cp(p + 2));
      if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return p + 3;
    }
  }
  return p;
}

// Matches the shared whitespace tail rules: \s*[\r\n]+ | \s+(?!\S) | \s+ starting at `i` (where k(i) & kWS).
template <class ClsAt>
inline size_t match_whitespace(size_t i, size_t n, ClsAt&& k) {
  size_t r = i;
  size_t last_nl = SIZE_MAX;
  while (r < n && (k(r) & kWS)) {
    if (k(r) & kCRLF) last_nl = r;
    ++r;
  }
  if (last_nl != SIZE_MAX) return last_nl + 1;  // \s*[\r\n]+
  if (r == n) return r;                         // \s+(?!\S) at end of text
  if (r - i >= 2) return r - 1;                 // \s+(?!\S): leave one space for the next word
  return r;                                     // \s+
}

// Hand-written equivalent of the split regexes of the Qwen family, on the code points [begin, end) of s, which the
// regex sees as the whole text:
//   Qwen3.5   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N}
//             | ' '?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//   Qwen2     the same with \p{L}+ for the letters (marks are punctuation)
//   MiniCPM5  Qwen2's with \p{N}+ for the numbers
// Alternatives are tried in order at each position, with the same greedy and
// backtracking outcome a regex engine produces.  One state machine over either
// direct ASCII bytes or decoded UTF-8 code points.
struct SplitRules {
  bool marks_in_words;  // [\p{L}\p{M}]+, else \p{L}+
  bool number_runs;     // \p{N}+, else \p{N}
};

template <class CpAt, class ClsAt, class OffAt, class Emit>
void cut_words(std::string_view s, size_t begin, size_t end, SplitRules rules, CpAt&& cp, ClsAt&& k, OffAt&& off,
               Emit&& emit) {
  const size_t n = end;
  const uint8_t letters = rules.marks_in_words ? (kL | kM) : kL;
  auto LM = [&](size_t i) { return i < n && (k(i) & letters); };
  auto P = [&](size_t i) { return i < n && !(k(i) & (kWS | letters | kN)); };

  size_t i = begin;
  while (i < n) {
    const uint8_t ki = k(i);
    size_t e = 0;
    if (ki & kL) {
      // Letters cannot start a contraction or be a leading non-letter char: rule 2 matches [L|M]+ directly.
      e = i + 1;
      while (LM(e)) ++e;
    } else {
      // 1. contractions
      if (const size_t ce = match_contraction(i, n, cp); ce > i) e = ce;
      // 2. optional non-letter/number/newline char, then letters/marks
      if (!e) {
        const bool lead = !(ki & (kN | kCRLF));
        if (lead && LM(i + 1)) {
          e = i + 2;
          while (LM(e)) ++e;
        } else if (ki & letters) {
          e = i + 1;
          while (LM(e)) ++e;
        }
      }
      // 3. one number, or a run of them
      if (!e && (ki & kN)) {
        e = i + 1;
        while (rules.number_runs && e < n && (k(e) & kN)) ++e;
      }
      // 4. optional space, punctuation run, trailing newlines
      if (!e) {
        const size_t j = (cp(i) == ' ') ? i + 1 : i;
        if (P(j)) {
          e = j + 1;
          while (P(e)) ++e;
          while (e < n && (k(e) & kCRLF)) ++e;
        }
      }
      // 5-7. whitespace
      if (!e && (ki & kWS)) e = match_whitespace(i, n, k);
      if (!e) e = i + 1;
    }
    emit(s.substr(off(i), off(e) - off(i)));
    i = e;
  }
}

// Hand-written equivalent of the GPT-4o / o200k split regex used by Inkling-2:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | \p{N}{1,3} | ' '?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// and of Mistral's Tekken, the same letter runs without the contractions: `tekken` (Nemotron-H's) with \p{N} for
// \p{N}{1,3}; `tekken-num3` (NemoChonk's) with a run of numbers cut into threes from its right end (its first piece the
// run's length mod 3, or 3 when that is 0), the regex's \p{N}{1,3} that leaves the rest of the run a multiple of three.
struct Gpt4oRules {
  bool contractions;          // a letter run takes a following 's, 't, 're, 've, 'm, 'll or 'd (any case)
  size_t numbers;             // the most numbers a piece takes
  bool numbers_from_right;    // a run of numbers is cut into threes from its end, else from its start
};
constexpr Gpt4oRules kO200kRules{true, 3, false};
constexpr Gpt4oRules kTekkenRules{false, 1, false};
constexpr Gpt4oRules kTekkenNum3Rules{false, 3, true};

template <class CpAt, class ClsAt, class OffAt, class Emit>
void cut_cased_words(std::string_view s, size_t n, Gpt4oRules rules, CpAt&& cp, ClsAt&& k, OffAt&& off,
                     Emit&& emit) {
  constexpr uint8_t kUpper = kLu | kLo | kM;
  constexpr uint8_t kLower = kLl | kLo | kM;
  auto is_U = [&](size_t i) { return i < n && (k(i) & kUpper); };
  auto is_L = [&](size_t i) { return i < n && (k(i) & kLower); };
  auto P = [&](size_t i) { return i < n && !(k(i) & (kWS | kL | kN)); };
  auto contraction = [&](size_t p) -> size_t { return rules.contractions ? match_contraction(p, n, cp) : p; };
  // Single forward pass from `st` returning {alt1_end, alt2_end} (0 where an alternative fails).
  auto match_both = [&](size_t st) -> std::pair<size_t, size_t> {
    size_t u = st;
    size_t last_l = SIZE_MAX;
    while (is_U(u)) {
      if (k(u) & kLower) last_l = u;
      ++u;
    }
    if (is_L(u)) {
      size_t e = u;
      while (is_L(e)) ++e;
      const size_t r = contraction(e);
      return {r, r};
    }
    if (last_l != SIZE_MAX) return {contraction(last_l + 1), u > st ? contraction(u) : 0};
    return {0, u > st ? contraction(u) : 0};
  };

  size_t numbers_end = 0;  // end of the run of numbers being cut from its right end, measured at the run's start
  size_t i = 0;
  while (i < n) {
    size_t e = 0;
    const uint8_t ki = k(i);
    const bool lead = !(ki & (kL | kN | kCRLF));
    // 1-2. [^\r\n\p{L}\p{N}]? U* L+ contraction? | [^\r\n\p{L}\p{N}]? U+ L* contraction?
    if (lead && i + 1 < n) {
      const auto [a1, a2] = match_both(i + 1);
      if (a1) {
        e = a1;
      } else if (ki & kM) {  // rare Unicode combining mark at i can itself start alt1/alt2
        const auto [b1, b2] = match_both(i);
        e = b1 ? b1 : (a2 ? a2 : b2);
      } else {
        e = a2;
      }
    } else {
      const auto [a1, a2] = match_both(i);
      e = a1 ? a1 : a2;
    }
    // 3. \p{N}{1,3}, or one number: only this alternative takes one, so a run of them is cut here from its first one
    if (!e && (k(i) & kN)) {
      if (rules.numbers_from_right) {
        if (i >= numbers_end) {
          numbers_end = i + 1;
          while (numbers_end < n && (k(numbers_end) & kN)) ++numbers_end;
        }
        const size_t rest = numbers_end - i;
        e = i + (rest % 3 == 0 ? 3 : rest % 3);
      } else {
        e = i + 1;
        while (e < n && e - i < rules.numbers && (k(e) & kN)) ++e;
      }
    }
    // 4. ' '?[^\s\p{L}\p{N}]+[\r\n/]*
    if (!e) {
      const size_t j = (cp(i) == ' ') ? i + 1 : i;
      if (P(j)) {
        e = j;
        while (P(e)) ++e;
        while (e < n && ((k(e) & kCRLF) || cp(e) == '/')) ++e;
      }
    }
    // 5-7. whitespace
    if (!e && (ki & kWS)) e = match_whitespace(i, n, k);
    if (!e) e = i + 1;
    emit(s.substr(off(i), off(e) - off(i)));
    i = e;
  }
}

// The pieces of the n code points of s by the pre-tokenizer `kind`.  MiniCPM5: \p{N}{1,3} isolated first (a run of
// numbers cut into threes from the left), then the word split on each piece by itself, the groups of numbers included.
template <class CpAt, class ClsAt, class OffAt, class Emit>
void cut(std::string_view s, size_t n, Pretokenizer kind, CpAt&& cp, ClsAt&& k, OffAt&& off, Emit&& emit) {
  if (kind == Pretokenizer::kInkling2 || kind == Pretokenizer::kTekken || kind == Pretokenizer::kTekkenNum3) {
    const Gpt4oRules rules = kind == Pretokenizer::kInkling2 ? kO200kRules
                             : kind == Pretokenizer::kTekken ? kTekkenRules
                                                             : kTekkenNum3Rules;
    cut_cased_words(s, n, rules, cp, k, off, emit);
    return;
  }
  if (kind != Pretokenizer::kMiniCPM5) {
    cut_words(s, 0, n, {kind == Pretokenizer::kQwen35, false}, cp, k, off, emit);
    return;
  }
  size_t i = 0;
  while (i < n) {
    size_t e = i;
    if (k(i) & kN) {
      while (e < n && e - i < 3 && (k(e) & kN)) ++e;
    } else {
      while (e < n && !(k(e) & kN)) ++e;
    }
    cut_words(s, i, e, {false, true}, cp, k, off, emit);
    i = e;
  }
}

// SentencePiece's normalizer (Gemma 4's), the gemma4 pre-tokenizer's first step: each space written U+2581, into
// `out` (its buffer kept from one segment to the next).
void spaces_as_metaspace(std::string_view s, std::string* out) {
  out->clear();
  out->reserve(s.size() + s.size() / 4);
  const char* p = s.data();
  const char* const end = p + s.size();
  while (p < end) {
    const void* sp = std::memchr(p, ' ', static_cast<size_t>(end - p));
    if (!sp) {
      out->append(p, static_cast<size_t>(end - p));
      break;
    }
    const auto* q = static_cast<const char*>(sp);
    out->append(p, static_cast<size_t>(q - p));
    out->append("\xE2\x96\x81", 3);
    p = q + 1;
  }
}

}  // namespace

// The text's characters; whether NFC leaves the text as it is (valid UTF-8, every character inert).
bool TextSplitter::decode(std::string_view s) {
  auto& [codes, classes, places] = chars_;
  const auto* const p = reinterpret_cast<const uint8_t*>(s.data());
  const size_t n = s.size();
  codes.clear();
  classes.clear();
  places.clear();
  codes.reserve(n);
  classes.reserve(n);
  places.reserve(n + 1);
  bool inert = true;
  for (size_t i = 0; i < n;) {
    places.push_back(i);
    if (p[i] < 0x80) {
      codes.push_back(p[i]);
      classes.push_back(kAsciiCls[p[i]]);
      ++i;
      continue;
    }
    int32_t code = -1;
    const size_t bytes = decode_utf8_char(p + i, n - i, &code);
    codes.push_back(code);
    if (bytes == 0) {
      classes.push_back(kOther);
      inert = false;
      ++i;
      continue;
    }
    const utf8proc_property_t* prop = utf8proc_get_property(code);
    classes.push_back(classify_category(prop->category, code));
    inert = inert && nfc_inert_non_ascii(code, prop);
    i += bytes;
  }
  places.push_back(n);
  return inert;
}

void TextSplitter::cut_characters(std::string_view s) {
  cut(
      s, chars_.code.size(), kind_, [&](size_t i) { return chars_.code[i]; }, [&](size_t i) { return chars_.cls[i]; },
      [&](size_t i) { return chars_.at[i]; }, [&](std::string_view piece) { pieces_.push_back(piece); });
}

void TextSplitter::cut_newlines(std::string_view s) {  // by bytes: a newline is one byte, which no character holds
  for (size_t a = 0, b; a < s.size(); a = b) {
    b = s[a] == '\n' ? s.find_first_not_of('\n', a) : s.find('\n', a);
    if (b == std::string_view::npos) b = s.size();
    pieces_.push_back(s.substr(a, b - a));
  }
}

const std::vector<std::string_view>& TextSplitter::split(std::string_view text) {
  pieces_.clear();
  pieces_.reserve(text.size() / 4 + 8);
  if (kind_ == Pretokenizer::kGemma4) {
    spaces_as_metaspace(text, &normal_);
    cut_newlines(normal_);
  } else if (is_ascii(text)) {  // its bytes are its characters, and in NFC
    cut(
        text, text.size(), kind_, [&](size_t i) { return int32_t(uint8_t(text[i])); },
        [&](size_t i) { return kAsciiCls[uint8_t(text[i])]; }, [](size_t i) { return i; },
        [&](std::string_view piece) { pieces_.push_back(piece); });
  } else if (decode(text) || !nfc_) {
    cut_characters(text);
  } else {
    normal_ = to_nfc(text);
    decode(normal_);
    cut_characters(normal_);
  }
  return pieces_;
}

std::string to_nfc(std::string_view text) {
  utf8proc_uint8_t* out = nullptr;
  const utf8proc_ssize_t len = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
                                            static_cast<utf8proc_ssize_t>(text.size()), &out,
                                            static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
  if (len < 0 || !out) return std::string(text);
  std::string r(reinterpret_cast<char*>(out), static_cast<size_t>(len));
  free(out);
  return r;
}

std::vector<std::string> pretokenize(std::string_view text, Pretokenizer kind) {
  TextSplitter splitter(kind, /*nfc=*/false);
  const std::vector<std::string_view>& pieces = splitter.split(text);
  return {pieces.begin(), pieces.end()};
}

}  // namespace flyx
