// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/tokenizer/tokenizer.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <functional>

#include "core/resources/core_ledger.h"
#include "core/tokenizer/utf8.h"

namespace flyx {

std::string_view Tokenizer::Tables::bytes(int32_t id) const noexcept {
  if (id < 0 || id >= size()) return {};
  return {text.data() + at[size_t(id)], at[size_t(id) + 1] - at[size_t(id)]};
}

std::string_view Tokenizer::Tables::key(int32_t id) const noexcept {
  const std::string_view b = bytes(id);
  return symbols_by_text && b == " " ? std::string_view("\xE2\x96\x81") : b;
}

int32_t Tokenizer::Tables::find(std::string_view s) const noexcept {
  const uint32_t h = hash_text(s);
  const TextSlot* t = by_text.find(h, [&](const TextSlot& o) { return o.text_hash == h && key(o.id) == s; });
  return t ? t->id : -1;
}

const Tokenizer::Merge* Tokenizer::Tables::merge(int32_t left, int32_t right) const noexcept {
  const uint64_t pair = pair_of(left, right);
  return merges.find(size_t(mix_bits(pair)), [&](const Merge& m) { return m.pair == pair; });
}

std::vector<int32_t> Tokenizer::encode_prompt(std::string_view text) const {
  std::vector<int32_t> ids = encode(text);
  ids.insert(ids.begin(), t_.prefix.begin(), t_.prefix.end());
  return ids;
}

// BPE on one piece: of the pairs side by side that have a merge, the one of lowest rank first, the leftmost of
// several, one merge at a time, until none has one.
//
// A word takes a pass over its symbols per merge (merge_word): nothing to set up, and a word is a few symbols.  A pass
// per merge is n * n steps on a piece of n bytes, though, and a piece is as long as its letters run without a space (a
// megabyte of them would hold the thread that tokenizes for minutes).  So a longer piece (merge_long) keeps its pairs
// in a heap by (rank, place) and its symbols in a list, and a merge costs the two pairs it makes: n log n.  An entry
// whose two symbols are no longer the ones it was made for is a pair an earlier merge took apart: dropped when it comes
// up.  Both give the same tokens (tests/core/tokenizer/merge_test.cpp); the heap is ahead from some 16 symbols on.
static constexpr int32_t kWordSymbols = 32;

void Tokenizer::merge_word(std::vector<int32_t>* sym) const {
  int32_t* const s = sym->data();
  int32_t len = int32_t(sym->size());
  int32_t rank[kWordSymbols], merged[kWordSymbols];  // of the pair that starts at each symbol
  const auto look = [&](int32_t i) {
    const Merge* m = t_.merge(s[i], s[i + 1]);
    rank[i] = m ? m->rank : INT32_MAX;
    merged[i] = m ? m->merged : -1;
  };
  for (int32_t i = 0; i + 1 < len; ++i) look(i);
  while (len > 1) {
    const int32_t at = int32_t(std::min_element(rank, rank + len - 1) - rank);
    if (rank[at] == INT32_MAX) break;
    s[at] = merged[at];
    std::copy(s + at + 2, s + len, s + at + 1);
    --len;
    if (at + 2 < len) {
      std::copy(rank + at + 2, rank + len, rank + at + 1);
      std::copy(merged + at + 2, merged + len, merged + at + 1);
    }
    if (at > 0) look(at - 1);
    if (at + 1 < len) look(at);
  }
  sym->resize(size_t(len));
}

void Tokenizer::merge_long(std::vector<int32_t>* sym, MergeScratch& scratch) const {
  constexpr int32_t kGone = -1;  // a symbol merged into the one on its left; no token has this id
  constexpr int32_t kAhead = 8;  // pairs whose merges are asked of memory before they are looked up
  std::vector<int32_t>& s = *sym;
  const int32_t n = int32_t(s.size());
  scratch.next.resize(size_t(n));
  scratch.prev.resize(size_t(n));
  int32_t* const next = scratch.next.data();
  int32_t* const prev = scratch.prev.data();
  for (int32_t i = 0; i < n; ++i) {
    prev[i] = i - 1;
    next[i] = i + 1 < n ? i + 1 : -1;
  }
  std::vector<Pair>& heap = scratch.heap;
  heap.clear();
  heap.reserve(size_t(n) * 2);
  const auto pair_at = [&](int32_t i) {  // the pair that starts at i, where it has a merge
    const int32_t j = next[i];
    const Merge* m = j < 0 ? nullptr : t_.merge(s[size_t(i)], s[size_t(j)]);
    if (m) heap.push_back({m->rank, i, s[size_t(i)], s[size_t(j)], m->merged});
    return m != nullptr;
  };
  for (int32_t i = 0; i + 1 < n; ++i) {
    if (i + kAhead + 1 < n)
      t_.merges.prefetch(size_t(mix_bits(pair_of(s[size_t(i + kAhead)], s[size_t(i + kAhead + 1)]))));
    pair_at(i);
  }
  std::make_heap(heap.begin(), heap.end(), std::greater<Pair>{});
  const auto offer = [&](int32_t i) {
    if (pair_at(i)) std::push_heap(heap.begin(), heap.end(), std::greater<Pair>{});
  };
  while (!heap.empty()) {
    std::pop_heap(heap.begin(), heap.end(), std::greater<Pair>{});
    const Pair p = heap.back();
    heap.pop_back();
    const int32_t j = next[p.at];
    if (s[size_t(p.at)] != p.left || j < 0 || s[size_t(j)] != p.right) continue;
    s[size_t(p.at)] = p.merged;
    s[size_t(j)] = kGone;
    const int32_t after = next[j];
    next[p.at] = after;
    if (after >= 0) prev[after] = p.at;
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
  for (size_t i = 0; i < n;) {
    if (p[i] < 0x80) {
      sym->push_back(t_.ascii_id[p[i++]]);
      continue;
    }
    if (p[i] == 0xE2 && i + 2 < n && p[i + 1] == 0x96 && p[i + 2] == 0x81 && t_.metaspace_id >= 0) {
      sym->push_back(t_.metaspace_id);
      i += 3;
      continue;
    }
    const size_t len = std::max<size_t>(decode_utf8_char(p + i, n - i), 1);  // (0: no character begins here)
    if (const int32_t id = len > 1 ? t_.find(piece.substr(i, len)) : -1; id >= 0) sym->push_back(id);
    else for (size_t k = 0; k < len; ++k) sym->push_back(t_.byte_id[p[i + k]]);
    i += len;
  }
}

void Tokenizer::encode_piece(std::string_view piece, std::vector<int32_t>* sym, MergeScratch& scratch) const {
  sym->clear();
  if (t_.ignore_merges && !t_.symbols_by_text)
    if (const int32_t id = t_.find(piece); id >= 0) {
      sym->push_back(id);
      return;
    }
  sym->reserve(piece.size());
  if (t_.symbols_by_text) character_symbols(piece, sym);
  else for (const char c : piece) sym->push_back(t_.byte_id[uint8_t(c)]);
  if (sym->size() > size_t(kWordSymbols)) merge_long(sym, scratch);
  else if (!sym->empty()) merge_word(sym);
}

// A text this long keeps a core busy for tens of milliseconds (a document's): its encoding holds a core of the
// process's ledger, so under a CPU quota the backend's CPU pools give it up meanwhile (core_ledger.h).
constexpr size_t kLeasedText = size_t(64) << 10;

std::vector<int32_t> Tokenizer::encode(std::string_view text, const std::vector<TextSpan>* literal) const {
  resources::CoreLedger::Lease core;
  if (text.size() >= kLeasedText) core = resources::CoreLedger::process().lease();
  std::vector<int32_t> out;
  out.reserve(text.size() / 3 + 16);
  TextSplitter splitter(t_.pretokenizer, t_.nfc);
  MergeScratch scratch;
  const PieceCache::Encode encode_new = [&](std::string_view piece, std::vector<int32_t>* ids) {
    encode_piece(piece, ids, scratch);
  };
  TemplateSpans written(literal);
  for (size_t begin = 0;;) {
    size_t at = begin;
    const AddedTokens::Token* const token = t_.added.next(text, &at, written);
    if (at > begin) pieces_.append(splitter.split(text.substr(begin, at - begin)), encode_new, &out);
    if (!token) return out;
    out.push_back(token->id);
    begin = at + token->content.size();
  }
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
