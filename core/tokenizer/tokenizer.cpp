// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/tokenizer/tokenizer.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstring>
#include <mutex>
#include <shared_mutex>

#include "core/modelfile/modelfile.h"
#include "core/prefetch.h"
#include "core/resources/core_ledger.h"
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

// Single-pass inline UTF-8 decode + classification. If `all_nfc_inert` is non-null, tracks whether every byte sequence
// is valid UTF-8 and every non-ASCII code point is NFC-inert (allowing callers to skip utf8proc_map completely).
void decode_and_classify_utf8(std::string_view s, std::vector<int32_t>* cps, std::vector<uint8_t>* cls,
                              std::vector<size_t>* offs, bool* all_nfc_inert = nullptr) {
  const auto* p = reinterpret_cast<const uint8_t*>(s.data());
  const size_t n = s.size();
  cps->clear();
  cls->clear();
  offs->clear();
  cps->reserve(n);
  cls->reserve(n);
  offs->reserve(n + 1);
  bool inert = true;
  size_t i = 0;
  while (i < n) {
    const uint8_t b = p[i];
    if (b < 0x80) {
      cps->push_back(b);
      cls->push_back(kAsciiCls[b]);
      offs->push_back(i);
      ++i;
      continue;
    }
    int32_t cp = -1;
    const size_t step = decode_utf8_char(p + i, n - i, &cp);
    if (step == 0) {
      cps->push_back(-1);
      cls->push_back(kOther);
      offs->push_back(i);
      inert = false;
      ++i;
      continue;
    }
    const utf8proc_property_t* prop = utf8proc_get_property(cp);
    cps->push_back(cp);
    cls->push_back(classify_category(prop->category, cp));
    offs->push_back(i);
    if (inert && !nfc_inert_non_ascii(cp, prop)) inert = false;
    i += step;
  }
  offs->push_back(n);
  if (all_nfc_inert) *all_nfc_inert = inert;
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
void pretokenize_impl(std::string_view s, size_t begin, size_t end, SplitRules rules, CpAt&& cp, ClsAt&& k,
                      OffAt&& off, Emit&& emit) {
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
void pretokenize_gpt4o(std::string_view s, size_t n, Gpt4oRules rules, CpAt&& cp, ClsAt&& k, OffAt&& off,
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
void pretokenize_kind(std::string_view s, size_t n, Pretokenizer kind, CpAt&& cp, ClsAt&& k, OffAt&& off,
                      Emit&& emit) {
  if (kind == Pretokenizer::kInkling2 || kind == Pretokenizer::kTekken || kind == Pretokenizer::kTekkenNum3) {
    const Gpt4oRules rules = kind == Pretokenizer::kInkling2 ? kO200kRules
                             : kind == Pretokenizer::kTekken ? kTekkenRules
                                                             : kTekkenNum3Rules;
    pretokenize_gpt4o(s, n, rules, cp, k, off, emit);
    return;
  }
  if (kind != Pretokenizer::kMiniCPM5) {
    pretokenize_impl(s, 0, n, {kind == Pretokenizer::kQwen35, false}, cp, k, off, emit);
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
    pretokenize_impl(s, i, e, {false, true}, cp, k, off, emit);
    i = e;
  }
}

template <class Emit>
void pretokenize_spans(std::string_view s, Pretokenizer kind, bool ascii_known, Emit&& emit) {
  if (kind == Pretokenizer::kGemma4) {  // by bytes: a newline is one byte, which no other character holds
    const char* const p = s.data();
    const size_t n = s.size();
    for (size_t a = 0; a < n;) {
      size_t b = a + 1;
      if (p[a] == '\n') {
        while (b < n && p[b] == '\n') ++b;
      } else if (const void* nl = std::memchr(p + b, '\n', n - b)) {
        b = static_cast<size_t>(static_cast<const char*>(nl) - p);
      } else {
        b = n;
      }
      emit(s.substr(a, b - a));
      a = b;
    }
    return;
  }
  if (ascii_known || is_ascii(s)) {
    pretokenize_kind(
        s, s.size(), kind, [&](size_t i) { return static_cast<int32_t>(static_cast<unsigned char>(s[i])); },
        [&](size_t i) { return kAsciiCls[static_cast<unsigned char>(s[i])]; }, [](size_t i) { return i; }, emit);
    return;
  }
  std::vector<int32_t> cp;
  std::vector<uint8_t> cls;
  std::vector<size_t> off;
  decode_and_classify_utf8(s, &cp, &cls, &off);
  pretokenize_kind(
      s, cp.size(), kind, [&](size_t i) { return cp[i]; }, [&](size_t i) { return cls[i]; },
      [&](size_t i) { return off[i]; }, emit);
}

uint32_t rd32(const char* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

inline size_t merge_hash(uint64_t x) noexcept {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return static_cast<size_t>(x);
}

inline uint64_t hash_bytes(std::string_view sv) noexcept {
  const char* p = sv.data();
  size_t n = sv.size();
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t(n) * 0xbf58476d1ce4e5b9ULL);
  while (n >= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    h = (h ^ w) * 0x94d049bb133111ebULL;
    h ^= h >> 31;
    p += 8;
    n -= 8;
  }
  if (n >= 4) {
    uint32_t w;
    std::memcpy(&w, p, 4);
    h = (h ^ w) * 0x94d049bb133111ebULL;
    h ^= h >> 31;
    p += 4;
    n -= 4;
  }
  uint64_t tail = 0;
  for (size_t i = 0; i < n; ++i) tail |= uint64_t(static_cast<unsigned char>(p[i])) << (8 * i);
  h ^= tail;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return h;
}

inline uint32_t pack_le4(const char* p, size_t n) noexcept {
  if (n == 4) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
  }
  uint32_t v = static_cast<unsigned char>(p[0]);
  if (n >= 2) v |= uint32_t(static_cast<unsigned char>(p[1])) << 8;
  if (n == 3) v |= uint32_t(static_cast<unsigned char>(p[2])) << 16;
  return v;
}

inline uint32_t hash_le4(uint32_t k4, size_t n) noexcept {
  uint64_t h = (uint64_t(k4) | (uint64_t(n) << 32)) ^ 0x9e3779b97f4a7c15ULL;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return static_cast<uint32_t>(h ^ (h >> 32));
}

inline uint32_t hash_piece32(std::string_view sv) noexcept {
  const size_t n = sv.size();
  if (n <= 4 && n > 0) return hash_le4(pack_le4(sv.data(), n), n);
  const uint64_t h = hash_bytes(sv);
  return static_cast<uint32_t>(h ^ (h >> 32));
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

// NFC of a text that holds something NFC would change (a non-inert scalar or invalid UTF-8): utf8proc's, or the text
// as it is where utf8proc refuses it (invalid UTF-8).
std::string nfc_compose(std::string_view text) {
  utf8proc_uint8_t* out = nullptr;
  const utf8proc_ssize_t len = utf8proc_map(reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
                                            static_cast<utf8proc_ssize_t>(text.size()), &out,
                                            static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
  if (len < 0 || !out) return std::string(text);  // invalid UTF-8: leave as is
  std::string r(reinterpret_cast<char*>(out), static_cast<size_t>(len));
  free(out);
  return r;
}

}  // namespace

std::string Tokenizer::nfc(std::string_view text) {
  if (text.empty() || is_ascii(text)) return std::string(text);
  // Fast check: when every non-ASCII code point is valid UTF-8 and NFC-inert, utf8proc_map is the identity function.
  const auto* p = reinterpret_cast<const uint8_t*>(text.data());
  const size_t n = text.size();
  bool inert = true;
  for (size_t i = 0; i < n;) {
    while (i + 8 <= n) {
      uint64_t w;
      std::memcpy(&w, p + i, 8);
      if (w & 0x8080808080808080ULL) break;
      i += 8;
    }
    while (i < n && p[i] < 0x80) ++i;
    if (i >= n) break;
    int32_t cp = -1;
    const size_t step = decode_utf8_char(p + i, n - i, &cp);
    if (step == 0 || !nfc_inert_non_ascii(cp, utf8proc_get_property(cp))) {
      inert = false;
      break;
    }
    i += step;
  }
  return inert ? std::string(text) : nfc_compose(text);
}

std::vector<std::string> Tokenizer::pretokenize(std::string_view s, Pretokenizer kind) {
  std::vector<std::string> out;
  pretokenize_spans(s, kind, false, [&](std::string_view piece) { out.emplace_back(piece); });
  return out;
}

bool Tokenizer::load(const ModelFile& file, std::string* err) {
  const auto& h = file.header();
  if (!h.is_object() || !h.contains("tokenizer") || !h["tokenizer"].is_object()) {
    *err = "model file has no tokenizer";
    return false;
  }
  const auto& t = h["tokenizer"];
  const std::string pre = t.contains("pretokenizer") && t["pretokenizer"].is_string() ? t["pretokenizer"].get<std::string>() : "";
  const std::string normalizer = t.contains("normalizer") && t["normalizer"].is_string() ? t["normalizer"].get<std::string>() : "";
  // A vocabulary that names its byte tokens (byte_ids) is SentencePiece's: the gemma4 pipeline's, whose pre-tokenizer
  // writes each space U+2581 (SentencePiece's normalizer) in NFC's place.
  const bool byte_tokens = t.contains("byte_ids");
  if ((pre != "qwen35" && pre != "qwen4" && pre != "qwen2" && pre != "minicpm5" && pre != "inkling2" &&
       pre != "gpt-4o" && pre != "tekken" && pre != "tekken-num3" && pre != "gemma4") ||
      (normalizer != "nfc" && normalizer != "none") || (pre == "gemma4" && normalizer != "none") ||
      (pre == "gemma4") != byte_tokens) {
    // A pre-tokenizer splits text by its own expression: one read as another's would give other ids without a word.
    *err = "unsupported tokenizer pipeline (pre-tokenizer '" + pre + "', normalizer '" + normalizer + "', " +
           (byte_tokens ? "" : "no ") +
           "byte tokens named; this build splits text as qwen35, qwen4, qwen2, minicpm5, inkling2, gpt-4o, tekken or "
           "tekken-num3, with nfc or none, or as gemma4 with none and its byte tokens named)";
    return false;
  }
  ignore_merges_ = t.contains("ignore_merges") && t["ignore_merges"].is_boolean() && t["ignore_merges"].get<bool>();
  pretokenizer_ = pre == "qwen2"                           ? Pretokenizer::kQwen2
                  : pre == "minicpm5"                      ? Pretokenizer::kMiniCPM5
                  : (pre == "inkling2" || pre == "gpt-4o") ? Pretokenizer::kInkling2
                  : pre == "tekken"                        ? Pretokenizer::kTekken
                  : pre == "tekken-num3"                   ? Pretokenizer::kTekkenNum3
                  : pre == "gemma4"                        ? Pretokenizer::kGemma4
                                                           : Pretokenizer::kQwen35;
  normalize_nfc_ = normalizer == "nfc";
  symbols_by_text_ = byte_tokens;
  auto clear_state = [&] {
    token_data_.clear();
    token_off_.clear();
    n_tokens_ = 0;
    special_.clear();
    prefix_.clear();
    by_bytes_.clear();
    by_bytes_mask_ = 0;
    merges_.clear();
    merges_mask_ = 0;
    added_.clear();
    added_by_first_.clear();
    added_bucket_off_.fill(0);
    added_has_first_.fill(0);
    added_single_first_ = -1;
    for (auto& second : added_second_) second.fill(0);
    added_one_byte_.fill(0);
    std::fill(std::begin(byte_id_), std::end(byte_id_), -1);
    std::fill(std::begin(ascii_char_id_), std::end(ascii_char_id_), -1);
    metaspace_id_ = -1;
    piece_cache_slots_.clear();
    piece_cache_mask_ = 0;
    piece_cache_count_ = 0;
    piece_cache_keys_.clear();
    piece_cache_vals_.clear();
  };
  bool loaded = false;
  struct ResetOnFail {
    decltype(clear_state)& reset;
    bool& ok;
    ~ResetOnFail() {
      if (!ok) reset();
    }
  } guard{clear_state, loaded};
  clear_state();
  constexpr int64_t kMaxVocabTokens = 1 << 24;
  constexpr size_t kMergeRecordBytes = 12;
  const int64_t n64 = t.contains("n_tokens") && t["n_tokens"].is_number_integer() ? t["n_tokens"].get<int64_t>() : 0;
  auto vb = file.blob("tokenizer.vocab");
  if (n64 <= 0 || n64 > kMaxVocabTokens || vb.size() / 4 < static_cast<size_t>(n64) + 1) {
    *err = "tokenizer.vocab blob is truncated";
    return false;
  }
  const int n = static_cast<int>(n64);
  const size_t table_bytes = (static_cast<size_t>(n) + 1) * 4;
  const char* base = vb.data() + table_bytes;
  const size_t bytes = vb.size() - table_bytes;
  token_off_.resize(static_cast<size_t>(n) + 1);
  uint32_t prev_off = rd32(vb.data());
  token_off_[0] = prev_off;
  for (int i = 0; i < n; ++i) {
    const uint32_t cur_off = rd32(vb.data() + (static_cast<size_t>(i) + 1) * 4);
    if (prev_off > cur_off || cur_off > bytes) {  // the offsets are the file's: a token's bytes lie inside the blob
      token_off_.clear();
      *err = "tokenizer.vocab blob: token " + std::to_string(i) + " lies outside it";
      return false;
    }
    token_off_[static_cast<size_t>(i) + 1] = cur_off;
    prev_off = cur_off;
  }
  token_data_.resize(prev_off);
  if (prev_off > 0) std::memcpy(token_data_.data(), base, prev_off);
  n_tokens_ = n;
  auto ab = file.blob("tokenizer.added");
  auto added = nlohmann::json::parse(ab.begin(), ab.end(), nullptr, false);
  if (!added.is_array()) {
    *err = "tokenizer.added blob is not a JSON list";
    return false;
  }
  std::vector<uint8_t> is_added(static_cast<size_t>(n), 0);
  special_.assign(static_cast<size_t>(n), 0);
  for (const auto& a : added) {
    if (!a.is_object() || !a.contains("id") || !a["id"].is_number_integer() || !a.contains("content") ||
        !a["content"].is_string()) {
      *err = "tokenizer.added blob: an added token without an id or its content";
      return false;
    }
    const int64_t id64 = a["id"].get<int64_t>();
    if (id64 < 0 || id64 >= n) {
      *err = "tokenizer.added blob: added token id out of range";
      return false;
    }
    const int id = static_cast<int>(id64);
    const bool special = !a.contains("special") || (a["special"].is_boolean() && a["special"].get<bool>());
    added_.push_back({a["content"].get<std::string>(), id, special});
    is_added[static_cast<size_t>(id)] = 1;
    special_[static_cast<size_t>(id)] = special ? 1 : 0;
  }
  std::sort(added_.begin(), added_.end(),
            [](const Added& x, const Added& y) { return x.content.size() > y.content.size(); });
  // Group non-empty added tokens by first byte in CSR layout while preserving longest-first order within each bucket.
  std::array<uint32_t, 256> bucket_counts{};
  for (const auto& a : added_)
    if (!a.content.empty()) ++bucket_counts[static_cast<uint8_t>(a.content[0])];
  uint32_t total_added = 0;
  int unique_first = 0, single_first = -1;
  for (size_t b = 0; b < 256; ++b) {
    added_bucket_off_[b] = total_added;
    total_added += bucket_counts[b];
    if (bucket_counts[b] > 0) {
      added_has_first_[b] = 1;
      ++unique_first;
      single_first = static_cast<int>(b);
    }
  }
  added_bucket_off_[256] = total_added;
  added_single_first_ = (unique_first == 1) ? single_first : -1;
  added_by_first_.resize(total_added);
  std::array<uint32_t, 256> bucket_cursor{};
  for (size_t b = 0; b < 256; ++b) bucket_cursor[b] = added_bucket_off_[b];
  for (uint32_t idx = 0; idx < static_cast<uint32_t>(added_.size()); ++idx) {
    const std::string& c = added_[idx].content;
    if (c.empty()) continue;
    const uint8_t b0 = static_cast<uint8_t>(c[0]);
    added_by_first_[bucket_cursor[b0]++] = idx;
    if (c.size() == 1) {
      added_one_byte_[b0] = 1;
    } else {
      const uint8_t b1 = static_cast<uint8_t>(c[1]);
      added_second_[b0][b1 >> 6] |= uint64_t(1) << (b1 & 63);
    }
  }
  std::vector<int32_t> indexed_ids;
  if (symbols_by_text_) {  // the byte tokens <0x00>..<0xFF> by the header, the others by their text, spaces as U+2581
    const auto& bytes = t.at("byte_ids");
    if (!bytes.is_array() || bytes.size() != 256) {
      *err = "tokenizer.byte_ids: not the 256 byte tokens";
      return false;
    }
    std::vector<uint8_t> is_byte(size_t(n), 0);
    for (int b = 0; b < 256; ++b) {
      const int64_t id = bytes[size_t(b)].is_number_integer() ? bytes[size_t(b)].get<int64_t>() : -1;
      const std::string_view tok_sv = (id >= 0 && id < n) ? token_bytes(int32_t(id)) : std::string_view{};
      if (id < 0 || id >= n || is_added[size_t(id)] || tok_sv.size() != 1 ||
          static_cast<unsigned char>(tok_sv[0]) != static_cast<unsigned char>(b)) {
        *err = "tokenizer.byte_ids: " + bytes[size_t(b)].dump() + " is not the token of byte " + std::to_string(b);
        return false;
      }
      byte_id_[b] = int32_t(id);
      is_byte[size_t(id)] = 1;
    }
    indexed_ids.reserve(size_t(n) / 4);
    for (int i = 0; i < n; ++i) {
      if (is_added[size_t(i)] || is_byte[size_t(i)]) continue;
      const std::string_view text = token_bytes(i);
      if (text.empty()) continue;
      // The cut at newlines (Pretokenizer::kGemma4) merges as the whole text would only while no token joins a
      // newline to other text: a merge could make one across the cut.
      if (pretokenizer_ == Pretokenizer::kGemma4 && text.find('\n') != std::string_view::npos &&
          text.find_first_not_of('\n') != std::string_view::npos) {
        *err = "tokenizer.vocab: token " + std::to_string(i) +
               " mixes a newline with other text (the gemma4 pipeline cuts a text at its newlines)";
        return false;
      }
      // character_symbols() only looks up single valid UTF-8 characters (with ' ' mapped to U+2581).
      if (decode_utf8_char(reinterpret_cast<const uint8_t*>(text.data()), text.size()) == text.size())
        indexed_ids.push_back(i);
    }
  } else {
    if (ignore_merges_) indexed_ids.reserve(size_t(n));
    for (int i = 0; i < n; ++i) {
      if (is_added[size_t(i)]) continue;
      const std::string_view text = token_bytes(i);
      if (ignore_merges_ && !text.empty()) indexed_ids.push_back(i);
      if (text.size() == 1) byte_id_[static_cast<uint8_t>(text[0])] = i;
    }
    for (int b = 0; b < 256; ++b)
      if (byte_id_[b] < 0) {
        *err = "tokenizer has no token for byte " + std::to_string(b);
        return false;
      }
  }
  if (!indexed_ids.empty()) {
    static_assert(sizeof(BytesEntry) == 8);
    size_t cap = 16;
    while (cap / 2 < indexed_ids.size()) cap <<= 1;
    by_bytes_.resize(cap);
    std::memset(by_bytes_.data(), 0xFF, cap * sizeof(BytesEntry));
    by_bytes_mask_ = cap - 1;
    constexpr size_t kPrefetch = 16;
    struct PendingByte {
      uint32_t tag;
      int32_t id;
      size_t slot;
    };
    PendingByte ring[kPrefetch];
    auto prep_byte = [&](size_t idx) -> PendingByte {
      const int32_t id = indexed_ids[idx];
      const std::string_view key = token_lookup_key(id);
      const uint64_t h = hash_bytes(key);
      const uint32_t tag = static_cast<uint32_t>(h ^ (h >> 32));
      const size_t slot = static_cast<size_t>(h) & by_bytes_mask_;
      prefetch_write(&by_bytes_[slot]);
      return {tag, id, slot};
    };
    const size_t ni = indexed_ids.size();
    const size_t prime = std::min(kPrefetch, ni);
    for (size_t i = 0; i < prime; ++i) ring[i] = prep_byte(i);
    for (size_t i = 0; i < ni; ++i) {
      const PendingByte pb = ring[i & (kPrefetch - 1)];
      if (i + kPrefetch < ni) ring[i & (kPrefetch - 1)] = prep_byte(i + kPrefetch);
      const std::string_view key = token_lookup_key(pb.id);
      size_t slot = pb.slot;
      for (;;) {
        BytesEntry& e = by_bytes_[slot];
        if (e.id < 0) {
          e = {pb.tag, pb.id};
          break;
        }
        if (e.hash == pb.tag && token_lookup_key(e.id) == key) break;  // keep first (lowest id), matching emplace
        slot = (slot + 1) & by_bytes_mask_;
      }
    }
  }
  if (symbols_by_text_) {
    for (int b = 0; b < 128; ++b) {
      const char ch = static_cast<char>(b);
      const int32_t id = find_by_bytes(std::string_view(&ch, 1));
      ascii_char_id_[b] = id >= 0 ? id : byte_id_[b];
    }
    metaspace_id_ = find_by_bytes(std::string_view("\xE2\x96\x81", 3));
  }
  auto mb = file.blob("tokenizer.merges");
  if (mb.size() % kMergeRecordBytes != 0) {
    *err = "tokenizer.merges blob is truncated";
    return false;
  }
  const size_t nm = mb.size() / kMergeRecordBytes;
  if (nm > 0) {
    static_assert(sizeof(MergeEntry) == 16);
    size_t cap = 16;
    while (cap / 2 < nm) cap <<= 1;
    merges_.resize(cap);
    std::memset(merges_.data(), 0xFF, cap * sizeof(MergeEntry));
    merges_mask_ = cap - 1;
    constexpr size_t kPrefetch = 16;
    struct PendingMerge {
      uint64_t key;
      size_t slot;
      int32_t rank;
      int32_t merged;
      bool invalid;
    };
    PendingMerge ring[kPrefetch];
    const char* const mp = mb.data();
    const uint32_t un = static_cast<uint32_t>(n);
    auto prep_merge = [&](size_t r) -> PendingMerge {
      const uint32_t l = rd32(mp + 12 * r);
      const uint32_t rr = rd32(mp + 12 * r + 4);
      const uint32_t m = rd32(mp + 12 * r + 8);
      if (l >= un || rr >= un || m >= un) return {0, 0, static_cast<int32_t>(r), 0, true};
      const uint64_t key = (uint64_t(l) << 32) | rr;
      const size_t idx = merge_hash(key) & merges_mask_;
      prefetch_write(&merges_[idx]);
      return {key, idx, static_cast<int32_t>(r), static_cast<int32_t>(m), false};
    };
    const size_t prime = std::min(kPrefetch, nm);
    for (size_t r = 0; r < prime; ++r) ring[r] = prep_merge(r);
    for (size_t r = 0; r < nm; ++r) {
      const PendingMerge pm = ring[r & (kPrefetch - 1)];
      if (r + kPrefetch < nm) ring[r & (kPrefetch - 1)] = prep_merge(r + kPrefetch);
      if (pm.invalid) {  // a merge makes a token of this vocabulary
        *err = "tokenizer.merges blob: merge " + std::to_string(r) + " names a token the vocabulary does not have";
        return false;
      }
      size_t idx = pm.slot;
      for (;;) {
        MergeEntry& slot = merges_[idx];
        if (slot.key == UINT64_MAX) {
          slot = {pm.key, pm.rank, pm.merged};
          break;
        }
        if (slot.key == pm.key) break;  // keep first (lowest-rank) merge, matching unordered_map::emplace
        idx = (idx + 1) & merges_mask_;
      }
    }
  }
  // Each a special token: render_request writes a raw prompt's prefix as its tokens' text where special tokens are
  // read, which must give these tokens back.
  const nlohmann::json none = nlohmann::json::array();
  const auto& prefix = t.contains("prefix_ids") ? t["prefix_ids"] : none;
  if (!prefix.is_array()) {
    *err = "tokenizer.prefix_ids is not a list";
    return false;
  }
  for (const auto& id : prefix) {
    const int64_t v = id.is_number_integer() ? id.get<int64_t>() : -1;
    if (v < 0 || v >= n || !special_[size_t(v)]) {
      *err = "tokenizer.prefix_ids: " + id.dump() + " is not a special token of the vocabulary";
      return false;
    }
    prefix_.push_back(static_cast<int32_t>(v));
  }
  loaded = true;
  return true;
}

std::vector<int32_t> Tokenizer::encode_prompt(std::string_view text) const {
  std::vector<int32_t> ids = encode(text);
  ids.insert(ids.begin(), prefix_.begin(), prefix_.end());
  return ids;
}

int32_t Tokenizer::added_id(const std::string& content) const {
  for (const auto& a : added_)
    if (a.content == content) return a.id;
  return -1;
}

std::string_view Tokenizer::token_bytes(int32_t id) const noexcept {
  if (id < 0 || id >= n_tokens_) return {};
  const uint32_t a = token_off_[static_cast<size_t>(id)];
  const uint32_t b = token_off_[static_cast<size_t>(id) + 1];
  return b > a ? std::string_view(token_data_.data() + a, b - a) : std::string_view{};
}

std::string_view Tokenizer::token_lookup_key(int32_t id) const noexcept {
  const std::string_view text = token_bytes(id);
  return (symbols_by_text_ && text == " ") ? std::string_view("\xE2\x96\x81", 3) : text;
}

int32_t Tokenizer::find_by_bytes(std::string_view key) const noexcept {
  if (by_bytes_mask_ == 0) return -1;
  const uint64_t h = hash_bytes(key);
  const uint32_t tag = static_cast<uint32_t>(h ^ (h >> 32));
  size_t slot = static_cast<size_t>(h) & by_bytes_mask_;
  for (;;) {
    const BytesEntry& e = by_bytes_[slot];
    if (e.id < 0) return -1;
    if (e.hash == tag && token_lookup_key(e.id) == key) return e.id;
    slot = (slot + 1) & by_bytes_mask_;
  }
}

const Tokenizer::MergeEntry* Tokenizer::find_merge(int32_t left, int32_t right) const noexcept {
  if (merges_mask_ == 0) return nullptr;
  const uint64_t key = (uint64_t(uint32_t(left)) << 32) | uint32_t(right);
  size_t idx = merge_hash(key) & merges_mask_;
  for (;;) {
    const MergeEntry& e = merges_[idx];
    if (e.key == key) return &e;
    if (e.key == UINT64_MAX) return nullptr;
    idx = (idx + 1) & merges_mask_;
  }
}

const Tokenizer::PieceCacheSlot* Tokenizer::find_cached_piece(std::string_view key, uint32_t hash) const noexcept {
  if (piece_cache_mask_ == 0 || key.empty() || key.size() > kCachedPieceBytes) return nullptr;
  const uint16_t klen = static_cast<uint16_t>(key.size());
  size_t slot = static_cast<size_t>(hash) & piece_cache_mask_;
  if (klen <= 4) {
    const uint32_t k4 = pack_le4(key.data(), klen);
    for (;;) {
      const PieceCacheSlot& e = piece_cache_slots_[slot];
      if (e.key_len == 0) return nullptr;
      if (e.hash == hash && e.key_len == klen && e.key_off == k4) return &e;
      slot = (slot + 1) & piece_cache_mask_;
    }
  }
  for (;;) {
    const PieceCacheSlot& e = piece_cache_slots_[slot];
    if (e.key_len == 0) return nullptr;
    if (e.hash == hash && e.key_len == klen &&
        std::memcmp(piece_cache_keys_.data() + e.key_off, key.data(), klen) == 0)
      return &e;
    slot = (slot + 1) & piece_cache_mask_;
  }
}

void Tokenizer::insert_cached_piece(std::string_view key, uint32_t hash, const int32_t* vals, size_t nvals) const {
  if (piece_cache_count_ >= kCachedPieces || key.empty() || key.size() > kCachedPieceBytes || nvals == 0 ||
      nvals > UINT16_MAX)
    return;
  if (piece_cache_slots_.empty()) {
    constexpr size_t kInitCap = 4096;
    piece_cache_slots_.assign(kInitCap, PieceCacheSlot{});
    piece_cache_mask_ = kInitCap - 1;
    piece_cache_keys_.reserve(kInitCap * 8);
    piece_cache_vals_.reserve(kInitCap * 2);
  } else if ((piece_cache_count_ + 1) * 2 > piece_cache_slots_.size()) {
    const size_t new_cap = piece_cache_slots_.size() * 2;
    const size_t new_mask = new_cap - 1;
    std::vector<PieceCacheSlot> next(new_cap);
    for (const PieceCacheSlot& old : piece_cache_slots_) {
      if (old.key_len == 0) continue;
      size_t s = static_cast<size_t>(old.hash) & new_mask;
      while (next[s].key_len != 0) s = (s + 1) & new_mask;
      next[s] = old;
    }
    piece_cache_slots_.swap(next);
    piece_cache_mask_ = new_mask;
  }
  const uint16_t klen = static_cast<uint16_t>(key.size());
  const bool inline_key = klen <= 4;
  const uint32_t k4 = inline_key ? pack_le4(key.data(), klen) : 0;
  size_t slot = static_cast<size_t>(hash) & piece_cache_mask_;
  for (;;) {
    PieceCacheSlot& e = piece_cache_slots_[slot];
    if (e.key_len == 0) {
      uint32_t koff;
      if (inline_key) {
        koff = k4;
      } else {
        koff = static_cast<uint32_t>(piece_cache_keys_.size());
        piece_cache_keys_.insert(piece_cache_keys_.end(), key.data(), key.data() + klen);
      }
      uint32_t voff;
      if (nvals == 1) {
        voff = static_cast<uint32_t>(vals[0]);
      } else {
        voff = static_cast<uint32_t>(piece_cache_vals_.size());
        piece_cache_vals_.insert(piece_cache_vals_.end(), vals, vals + nvals);
      }
      e = {hash, koff, voff, klen, static_cast<uint16_t>(nvals)};
      ++piece_cache_count_;
      return;
    }
    if (e.hash == hash && e.key_len == klen &&
        (inline_key ? e.key_off == k4
                    : std::memcmp(piece_cache_keys_.data() + e.key_off, key.data(), klen) == 0))
      return;
    slot = (slot + 1) & piece_cache_mask_;
  }
}

// BPE on one piece: of the pairs side by side that have a merge, the one of lowest rank first, the leftmost of
// several, one merge at a time, until none has one.
//
// A word takes a pass over its symbols per merge: nothing to set up, and a word is a few symbols.  A pass per merge
// is n * n steps on a piece of n bytes, though, and a piece is as long as its letters run without a space (a
// megabyte of them would hold the thread that tokenizes for minutes).  So a longer piece keeps its pairs in a heap by
// (rank, place) and its symbols in a list, and a merge costs the two pairs it makes: n log n.  An entry whose two
// symbols are no longer the ones it was made for is a pair an earlier merge took apart: dropped when it comes up.
// Both give the same tokens (tests/core/tokenizer/merge_test.cpp); the heap is ahead from some 16 symbols on.
void Tokenizer::merge(std::vector<int32_t>* sym, MergeScratch& sc) const {
  const int32_t n = static_cast<int32_t>(sym->size());
  if (n < 2 || merges_mask_ == 0) return;
  constexpr int32_t kPassPerMerge = 32;
  if (n <= kPassPerMerge) {
    int32_t* s = sym->data();
    int32_t len = n;
    int32_t pair_rank[kPassPerMerge];
    int32_t pair_merged[kPassPerMerge];
    auto refresh = [&](int32_t i) {
      if (const MergeEntry* e = find_merge(s[i], s[i + 1])) {
        pair_rank[i] = e->rank;
        pair_merged[i] = e->merged;
      } else {
        pair_rank[i] = INT32_MAX;
      }
    };
    for (int32_t i = 0; i + 1 < len; ++i) refresh(i);
    while (len > 1) {
      int32_t best = INT32_MAX, at = -1;
      for (int32_t i = 0; i + 1 < len; ++i) {
        if (pair_rank[i] < best) {
          best = pair_rank[i];
          at = i;
        }
      }
      if (at < 0) break;
      s[at] = pair_merged[at];
      const int32_t tail_syms = len - (at + 2);
      if (tail_syms > 0) std::memmove(s + at + 1, s + at + 2, static_cast<size_t>(tail_syms) * sizeof(int32_t));
      --len;
      const int32_t tail_pairs = (len - 1) - (at + 1);
      if (tail_pairs > 0) {
        std::memmove(pair_rank + at + 1, pair_rank + at + 2, static_cast<size_t>(tail_pairs) * sizeof(int32_t));
        std::memmove(pair_merged + at + 1, pair_merged + at + 2, static_cast<size_t>(tail_pairs) * sizeof(int32_t));
      }
      if (at > 0) refresh(at - 1);
      if (at + 1 < len) refresh(at);
    }
    sym->resize(static_cast<size_t>(len));
    return;
  }
  std::vector<int32_t>& s = *sym;
  constexpr int32_t kGone = -1;  // a symbol merged into the one on its left; no token has this id
  sc.next.resize(static_cast<size_t>(n));
  sc.prev.resize(static_cast<size_t>(n));
  int32_t* const next = sc.next.data();
  int32_t* const prev = sc.prev.data();
  for (int32_t i = 0; i < n; ++i) {
    prev[i] = i - 1;
    next[i] = i + 1 < n ? i + 1 : -1;
  }
  std::vector<MergePair>& heap = sc.heap;
  heap.clear();
  if (heap.capacity() < static_cast<size_t>(n) * 2) heap.reserve(static_cast<size_t>(n) * 2);
  // Prime initial candidate pairs using an 8-slot prefetch ring over merges_, then build the min-heap in O(n).
  {
    constexpr size_t kPrefetch = 8;
    struct Pending {
      uint64_t key;
      size_t slot;
      int32_t i, l, r;
    };
    Pending ring[kPrefetch];
    const int32_t np = n - 1;
    auto prep = [&](int32_t i) -> Pending {
      const int32_t l = s[size_t(i)], r = s[size_t(i + 1)];
      const uint64_t key = (uint64_t(uint32_t(l)) << 32) | uint32_t(r);
      const size_t slot = merge_hash(key) & merges_mask_;
      prefetch_read(&merges_[slot]);
      return {key, slot, i, l, r};
    };
    const int32_t prime = std::min<int32_t>(static_cast<int32_t>(kPrefetch), np);
    for (int32_t i = 0; i < prime; ++i) ring[i] = prep(i);
    for (int32_t i = 0; i < np; ++i) {
      const Pending p = ring[i & (kPrefetch - 1)];
      if (i + static_cast<int32_t>(kPrefetch) < np) ring[i & (kPrefetch - 1)] = prep(i + static_cast<int32_t>(kPrefetch));
      size_t idx = p.slot;
      for (;;) {
        const MergeEntry& e = merges_[idx];
        if (e.key == p.key) {
          heap.push_back({e.rank, p.i, p.l, p.r, e.merged});
          break;
        }
        if (e.key == UINT64_MAX) break;
        idx = (idx + 1) & merges_mask_;
      }
    }
    std::make_heap(heap.begin(), heap.end(), std::greater<MergePair>{});
  }
  auto offer = [&](int32_t i) {  // the pair that starts at i, if it has a merge
    const int32_t j = next[i];
    if (j < 0) return;
    if (const MergeEntry* e = find_merge(s[size_t(i)], s[size_t(j)])) {
      heap.push_back({e->rank, i, s[size_t(i)], s[size_t(j)], e->merged});
      std::push_heap(heap.begin(), heap.end(), std::greater<MergePair>{});
    }
  };
  while (!heap.empty()) {
    std::pop_heap(heap.begin(), heap.end(), std::greater<MergePair>{});
    const MergePair p = heap.back();
    heap.pop_back();
    const int32_t j = next[p.at];
    if (s[size_t(p.at)] != p.left || j < 0 || s[size_t(j)] != p.right) continue;
    s[size_t(p.at)] = p.merged;
    s[size_t(j)] = kGone;
    const int32_t nj = next[j];
    next[p.at] = nj;
    if (nj >= 0) prev[nj] = p.at;
    if (prev[p.at] >= 0) offer(prev[p.at]);
    offer(p.at);
  }
  size_t kept = 0;
  for (int32_t i = 0; i >= 0; i = next[i]) s[kept++] = s[size_t(i)];  // i only grows: kept <= i
  s.resize(kept);
}

// A piece's symbols by their text: each UTF-8 character's token, else one byte token for each of its bytes (a byte
// that begins no character: its byte token).
void Tokenizer::character_symbols(std::string_view piece, std::vector<int32_t>* sym) const {
  const auto* p = reinterpret_cast<const uint8_t*>(piece.data());
  const size_t n = piece.size();
  size_t i = 0;
  while (i < n) {
    const uint8_t b = p[i];
    if (b < 0x80) {
      sym->push_back(ascii_char_id_[b]);
      ++i;
      continue;
    }
    if (b == 0xE2 && i + 2 < n && p[i + 1] == 0x96 && p[i + 2] == 0x81 && metaspace_id_ >= 0) {
      sym->push_back(metaspace_id_);
      i += 3;
      continue;
    }
    const size_t len = decode_utf8_char(p + i, n - i);
    if (len == 0) {  // not a character: the byte alone
      sym->push_back(byte_id_[b]);
      ++i;
      continue;
    }
    const int32_t id = find_by_bytes(piece.substr(i, len));
    if (id >= 0) {
      sym->push_back(id);
    } else {
      for (size_t k = 0; k < len; ++k) sym->push_back(byte_id_[p[i + k]]);
    }
    i += len;
  }
}

void Tokenizer::encode_uncached(std::string_view piece, std::vector<int32_t>* sym, MergeScratch& merge_scratch) const {
  sym->clear();
  if (symbols_by_text_) {
    sym->reserve(piece.size());
    character_symbols(piece, sym);
    merge(sym, merge_scratch);
    return;
  }
  if (ignore_merges_) {
    if (const int32_t id = find_by_bytes(piece); id >= 0) {
      sym->push_back(id);
      return;
    }
  }
  sym->reserve(piece.size());
  for (unsigned char b : piece) sym->push_back(byte_id_[b]);
  merge(sym, merge_scratch);
}

void Tokenizer::encode_pieces(const std::vector<std::string_view>& pieces, std::vector<int32_t>* out) const {
  if (pieces.empty()) return;
  // Fast path: one shared lock covers all already-cached pieces with zero heap allocations.
  size_t first_miss = pieces.size();
  struct PieceRef {
    // len == 0: miss index in `off` (UINT32_MAX => empty);
    // len == 1: single cached token id stored inline in `off` (avoids copying into resolved_vals);
    // len >= 2: span [off, off + len) inside `resolved_vals`.
    uint32_t off;
    uint32_t len;
  };
  struct UniqueMiss {
    std::string_view piece;
    uint32_t hash;
    uint32_t val_off;
    uint32_t val_len;
  };
  std::vector<PieceRef> refs;
  std::vector<int32_t> resolved_vals;
  std::vector<UniqueMiss> unique_misses;
  bool cache_has_room = false;
  {
    std::shared_lock<std::shared_mutex> rlock(cache_mu_);
    const size_t np = pieces.size();
    if (piece_cache_mask_ == 0) {
      first_miss = 0;
    } else {
      const PieceCacheSlot* const slots = piece_cache_slots_.data();
      const char* const keys = piece_cache_keys_.data();
      const int32_t* const vals = piece_cache_vals_.data();
      const size_t mask = piece_cache_mask_;
      for (size_t i = 0; i < np; ++i) {
        const std::string_view p = pieces[i];
        const size_t n = p.size();
        if (n == 0) continue;
        const PieceCacheSlot* hit = nullptr;
        if (n <= 4) {
          const uint32_t k4 = pack_le4(p.data(), n);
          const uint32_t h = hash_le4(k4, n);
          size_t slot = static_cast<size_t>(h) & mask;
          for (;;) {
            const PieceCacheSlot& e = slots[slot];
            if (e.key_len == 0) break;
            if (e.hash == h && e.key_len == n && e.key_off == k4) {
              hit = &e;
              break;
            }
            slot = (slot + 1) & mask;
          }
        } else if (n <= kCachedPieceBytes) {
          const uint64_t h64 = hash_bytes(p);
          const uint32_t h = static_cast<uint32_t>(h64 ^ (h64 >> 32));
          size_t slot = static_cast<size_t>(h) & mask;
          for (;;) {
            const PieceCacheSlot& e = slots[slot];
            if (e.key_len == 0) break;
            if (e.hash == h && e.key_len == n && std::memcmp(keys + e.key_off, p.data(), n) == 0) {
              hit = &e;
              break;
            }
            slot = (slot + 1) & mask;
          }
        }
        if (hit) {
          if (hit->val_len == 1) {
            out->push_back(static_cast<int32_t>(hit->val_off));
          } else {
            const int32_t* v = vals + hit->val_off;
            out->insert(out->end(), v, v + hit->val_len);
          }
          continue;
        }
        first_miss = i;
        break;
      }
    }
    if (first_miss == np) return;
    cache_has_room = piece_cache_count_ < kCachedPieces;

    const size_t rem = np - first_miss;
    refs.resize(rem);

    // Local open-addressed table deduplicating misses without std::unordered_map heap nodes.
    struct MissSlot {
      uint32_t hash = 0;
      uint32_t idx = UINT32_MAX;
    };
    std::vector<MissSlot> miss_table(64);
    size_t miss_mask = 63;
    auto intern_miss = [&](std::string_view p, uint32_t h) -> uint32_t {
      if ((unique_misses.size() + 1) * 2 > miss_table.size()) {
        const size_t ncap = miss_table.size() * 2;
        const size_t nmask = ncap - 1;
        std::vector<MissSlot> next(ncap);
        for (const MissSlot& old : miss_table) {
          if (old.idx == UINT32_MAX) continue;
          size_t s = static_cast<size_t>(old.hash) & nmask;
          while (next[s].idx != UINT32_MAX) s = (s + 1) & nmask;
          next[s] = old;
        }
        miss_table.swap(next);
        miss_mask = nmask;
      }
      size_t slot = static_cast<size_t>(h) & miss_mask;
      for (;;) {
        MissSlot& e = miss_table[slot];
        if (e.idx == UINT32_MAX) {
          const uint32_t id = static_cast<uint32_t>(unique_misses.size());
          unique_misses.push_back({p, h, 0, 0});
          e = {h, id};
          return id;
        }
        if (e.hash == h && unique_misses[e.idx].piece == p) return e.idx;
        slot = (slot + 1) & miss_mask;
      }
    };

    for (size_t i = first_miss; i < np; ++i) {
      const std::string_view p = pieces[i];
      if (p.empty()) {
        refs[i - first_miss] = {UINT32_MAX, 0};
        continue;
      }
      const uint32_t h = hash_piece32(p);
      if (const PieceCacheSlot* s = find_cached_piece(p, h)) {
        if (s->val_len == 1) {
          refs[i - first_miss] = {s->val_off, 1};
        } else {
          const uint32_t off = static_cast<uint32_t>(resolved_vals.size());
          const int32_t* v = piece_cache_vals_.data() + s->val_off;
          resolved_vals.insert(resolved_vals.end(), v, v + s->val_len);
          refs[i - first_miss] = {off, s->val_len};
        }
      } else {
        refs[i - first_miss] = {intern_miss(p, h), 0};
      }
    }
  }

  // Compute BPE merges for each unique missing piece outside any lock, reusing scratch buffers.
  std::vector<int32_t> scratch;
  scratch.reserve(64);
  MergeScratch merge_scratch;
  resolved_vals.reserve(resolved_vals.size() + unique_misses.size() * 2);
  for (UniqueMiss& um : unique_misses) {
    encode_uncached(um.piece, &scratch, merge_scratch);
    um.val_off = static_cast<uint32_t>(resolved_vals.size());
    um.val_len = static_cast<uint32_t>(scratch.size());
    resolved_vals.insert(resolved_vals.end(), scratch.begin(), scratch.end());
  }

  // Insert newly merged pieces once under an exclusive lock (skipped once the cache cap is reached).
  if (cache_has_room) {
    std::unique_lock<std::shared_mutex> wlock(cache_mu_);
    for (const UniqueMiss& um : unique_misses) {
      if (piece_cache_count_ >= kCachedPieces) break;
      if (um.piece.size() <= kCachedPieceBytes)
        insert_cached_piece(um.piece, um.hash, resolved_vals.data() + um.val_off, um.val_len);
    }
  }

  // Emit remaining pieces in order without holding any lock or re-probing any map.
  for (const PieceRef& ref : refs) {
    if (ref.len == 1) {
      out->push_back(static_cast<int32_t>(ref.off));
    } else if (ref.len > 1) {
      const int32_t* v = resolved_vals.data() + ref.off;
      out->insert(out->end(), v, v + ref.len);
    } else if (ref.off != UINT32_MAX) {
      const UniqueMiss& um = unique_misses[ref.off];
      const int32_t* v = resolved_vals.data() + um.val_off;
      if (um.val_len == 1) out->push_back(v[0]);
      else out->insert(out->end(), v, v + um.val_len);
    }
  }
}

// A text this long keeps a core busy for tens of milliseconds (a document's): its encoding holds a core of the
// process's ledger, so under a CPU quota the backend's CPU pools give it up meanwhile (core_ledger.h).
constexpr size_t kLeasedText = size_t(64) << 10;

std::vector<int32_t> Tokenizer::encode(std::string_view text, const std::vector<TextSpan>* literal) const {
  resources::CoreLedger::Lease core;
  if (text.size() >= kLeasedText) core = resources::CoreLedger::process().lease();
  std::vector<int32_t> out;
  out.reserve(text.size() / 3 + 16);
  std::vector<std::string_view> pieces;
  std::vector<int32_t> cp_buf;
  std::vector<uint8_t> cls_buf;
  std::vector<size_t> off_buf;
  std::string norm_buf;  // a segment normalized (Gemma 4's spaces, NFC), kept from one segment to the next
  size_t seg = 0, i = 0, li = 0;
  auto flush = [&](size_t end) {
    if (end <= seg) return;
    const std::string_view raw = text.substr(seg, end - seg);
    pieces.clear();
    if (pieces.capacity() < raw.size() / 4 + 8) pieces.reserve(raw.size() / 4 + 8);
    if (pretokenizer_ == Pretokenizer::kGemma4) {  // its spaces U+2581 first (the gemma4 pre-tokenizer's)
      spaces_as_metaspace(raw, &norm_buf);
      pretokenize_spans(norm_buf, pretokenizer_, /*ascii_known=*/false,
                        [&](std::string_view piece) { pieces.push_back(piece); });
      encode_pieces(pieces, &out);
      return;
    }
    if (is_ascii(raw)) {
      pretokenize_spans(raw, pretokenizer_, /*ascii_known=*/true,
                        [&](std::string_view piece) { pieces.push_back(piece); });
      encode_pieces(pieces, &out);
      return;
    }
    // Single-pass UTF-8 decode + classification + NFC-inertness check: when all scalars are already NFC-inert,
    // skip utf8proc_map and run pretokenize_kind directly on the decoded buffers without a second pass.
    bool all_nfc_inert = true;
    decode_and_classify_utf8(raw, &cp_buf, &cls_buf, &off_buf, normalize_nfc_ ? &all_nfc_inert : nullptr);
    if (!normalize_nfc_ || all_nfc_inert) {
      pretokenize_kind(
          raw, cp_buf.size(), pretokenizer_, [&](size_t k) { return cp_buf[k]; },
          [&](size_t k) { return cls_buf[k]; }, [&](size_t k) { return off_buf[k]; },
          [&](std::string_view piece) { pieces.push_back(piece); });
      encode_pieces(pieces, &out);
      return;
    }
    // Not NFC-inert (decode_and_classify_utf8 checked it as nfc() would): straight to utf8proc.
    norm_buf = nfc_compose(raw);
    decode_and_classify_utf8(norm_buf, &cp_buf, &cls_buf, &off_buf);
    pretokenize_kind(
        norm_buf, cp_buf.size(), pretokenizer_, [&](size_t k) { return cp_buf[k]; },
        [&](size_t k) { return cls_buf[k]; }, [&](size_t k) { return off_buf[k]; },
        [&](std::string_view piece) { pieces.push_back(piece); });
    encode_pieces(pieces, &out);
  };
  // Whether [b, e) lies inside one literal span (b only grows).
  auto written_by_template = [&](size_t b, size_t e) {
    if (!literal) return true;
    while (li < literal->size() && (*literal)[li].end <= b) ++li;
    return li < literal->size() && (*literal)[li].begin <= b && e <= (*literal)[li].end;
  };
  if (added_by_first_.empty()) {
    flush(text.size());
    return out;
  }
  while (i < text.size()) {
    if (added_single_first_ >= 0) {
      const void* found = std::memchr(text.data() + i, added_single_first_, text.size() - i);
      if (!found) break;
      i = static_cast<size_t>(static_cast<const char*>(found) - text.data());
    } else {
      const auto* p = reinterpret_cast<const uint8_t*>(text.data());
      const size_t len = text.size();
      while (i < len && !added_has_first_[p[i]]) ++i;
      if (i >= len) break;
    }
    const Added* hit = nullptr;
    const uint8_t b0 = static_cast<uint8_t>(text[i]);
    // A match needs a one-byte token b0, or a longer one whose second byte is text[i + 1]: where neither is, the
    // bucket would compare nothing equal (and written_by_template's cursor only follows the positions it is asked).
    if (!added_one_byte_[b0]) {
      const auto b1 = i + 1 < text.size() ? static_cast<uint8_t>(text[i + 1]) : uint8_t{0};
      if (i + 1 == text.size() || ((added_second_[b0][b1 >> 6] >> (b1 & 63)) & 1) == 0) {
        ++i;
        continue;
      }
    }
    const uint32_t begin = added_bucket_off_[b0], end = added_bucket_off_[b0 + 1];
    for (uint32_t bi = begin; bi < end; ++bi) {  // longest first within this starting byte
      const Added& a = added_[added_by_first_[bi]];
      if (text.compare(i, a.content.size(), a.content) == 0 &&
          (!a.special || written_by_template(i, i + a.content.size()))) {
        hit = &a;
        break;
      }
    }
    if (hit) {
      flush(i);
      out.push_back(hit->id);
      i += hit->content.size();
      seg = i;
    } else {
      ++i;
    }
  }
  flush(text.size());
  return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
  size_t total = 0;
  for (int32_t id : ids) total += token_bytes(id).size();
  std::string s(total, '\0');
  char* out = s.data();
  for (int32_t id : ids) {
    const std::string_view sv = token_bytes(id);
    if (!sv.empty()) {
      std::memcpy(out, sv.data(), sv.size());
      out += sv.size();
    }
  }
  return s;
}

std::string StreamDecoder::feed(const int32_t* ids, int n) {
  for (int i = 0; i < n; ++i) pending_ += tok_->token_bytes(ids[i]);
  // Emit everything up to the last complete UTF-8 character.
  size_t cut = pending_.size();
  size_t back = 0;
  while (back < 4 && back < pending_.size()) {
    unsigned char c = static_cast<unsigned char>(pending_[pending_.size() - 1 - back]);
    if ((c & 0xC0) != 0x80) {  // a lead byte or ASCII
      const int need = c < 0x80                   ? 1
                       : (c >= 0xC2 && c <= 0xDF) ? 2
                       : (c >= 0xE0 && c <= 0xEF) ? 3
                       : (c >= 0xF0 && c <= 0xF4) ? 4
                                                  : 1;
      if (static_cast<int>(back) + 1 < need) cut = pending_.size() - 1 - back;
      break;
    }
    ++back;
  }
  std::string out = pending_.substr(0, cut);
  pending_.erase(0, cut);
  return out;
}

std::string StreamDecoder::flush() {
  std::string out;
  out.swap(pending_);
  return out;
}

std::vector<int32_t> token_positions(const Tokenizer& tok, const std::vector<int32_t>& ids,
                                     const std::vector<size_t>& offsets) {
  std::vector<int32_t> out;
  size_t bytes = 0, k = 0;
  for (size_t off : offsets) {
    while (k < ids.size() && bytes + tok.token_bytes(ids[k]).size() <= off) bytes += tok.token_bytes(ids[k++]).size();
    out.push_back(static_cast<int32_t>(k));
  }
  return out;
}

}  // namespace flyx
