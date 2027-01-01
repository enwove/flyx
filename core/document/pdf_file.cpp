// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/pdf_file.h"

#include <algorithm>
#include <cstring>

#include "core/document/inflate.h"
#include "core/document/pdf_filters.h"

namespace flyx::document::pdf {
namespace {

constexpr long long kMaxObjects = 1 << 21;              // object numbers
constexpr size_t kMaxLoaded = 500000;                   // objects parsed and kept for one document
constexpr int kMaxNesting = 64;                         // objects loading other objects (object streams, lengths)
constexpr size_t kMaxPageObjects = 100000;              // pages in a page tree
constexpr uint64_t kMaxPageVisits = uint64_t(1) << 20;  // page-tree nodes visited (kids shared by many nodes)
constexpr size_t kMaxTrailerTries = 256;                // a damaged file's "trailer" dictionaries tried, the last first
constexpr size_t kTrailerWindow = size_t(1) << 16;      // the bytes one of them is read from

}  // namespace

bool Doc::open(std::string* err) {
  const bool chain = read_xref() && trailer_.find("Root");
  xref_read_ = true;
  if (!chain) {
    scan();
    adopt_scanned_trailer();
  }
  if (!b_->ok()) return false;
  if (encrypted()) return *err = "is encrypted (password-protected PDFs are not supported)", false;
  if (open_pages(err)) return true;
  if (!b_->ok() || adopted_) return false;
  pages.clear();
  scan();
  if (!adopt_scanned_trailer() || !b_->ok()) return false;
  if (encrypted()) return *err = "is encrypted (password-protected PDFs are not supported)", false;
  return open_pages(err);
}

const Obj& Doc::get(const Obj& o) {
  const Obj* cur = &o;
  for (int hop = 0; cur->t == Obj::kRef && hop < 16; ++hop) cur = &object(cur->ref);
  return cur->t == Obj::kRef ? kNull : *cur;
}

const Obj& Doc::at(const Obj& dict, std::string_view key) {
  if (!dict.dict() || !b_->step_fast(1 + dict.dict_size() / 8)) return kNull;
  const Obj* v = dict.find(key);
  return v ? get(*v) : kNull;
}

bool Doc::decode(const Obj& s, std::string* out, std::string* codec, std::string* why) {
  out->clear();
  if (codec) codec->clear();
  if (s.t != Obj::kStream) return *why = "not a stream", false;
  if (!b_->take(&b_->expand, s.stream_len(), Budget::kExpand)) return *why = "expands past the limit", false;
  const std::string_view raw_stream(reinterpret_cast<const char*>(p_ + s.stream_data()), s.stream_len());
  std::vector<const Obj*> filters, parms;
  const Obj& f = at(s, "Filter");
  const Obj& dp = at(s, s.find("DecodeParms") ? "DecodeParms" : "DP");
  if (f.t == Obj::kName) filters.push_back(&f);
  if (f.t == Obj::kArr)
    for (const auto& x : f.a) filters.push_back(&get(x));
  if (dp.t == Obj::kArr) {
    for (const auto& x : dp.a) parms.push_back(&get(x));
  } else {
    parms.push_back(&dp);
  }
  if (filters.empty()) {
    out->assign(raw_stream.data(), raw_stream.size());
    return true;
  }
  std::string cur;
  for (size_t k = 0; k < filters.size(); ++k) {
    const std::string_view src = k == 0 ? raw_stream : std::string_view(cur);
    const std::string& name = filters[k]->s;
    const Obj* parm = k < parms.size() ? parms[k] : nullptr;
    std::string next;
    const size_t limit = size_t(std::min<uint64_t>(b_->expand, kMaxStream));
    auto past = [&] {
      if (b_->ok()) b_->hit = Budget::kExpand;
      *why = "expands past the limit";
      return false;
    };
    if (name == "FlateDecode" || name == "Fl") {
      std::vector<uint8_t> bytes;
      const auto* in = reinterpret_cast<const uint8_t*>(src.data());
      Inflated r = inflate(in, src.size(), true, limit, &bytes, &b_->work);
      if (r == Inflated::kCorrupt && bytes.empty()) r = inflate(in, src.size(), false, limit, &bytes, &b_->work);
      if (r == Inflated::kWork) return b_->hit = Budget::kWork, *why = "too many blocks", false;
      if (r == Inflated::kLimit) return past();
      next.assign(reinterpret_cast<const char*>(bytes.data()), bytes.size());
      unpredict(parm, &next);
    } else if (name == "LZWDecode" || name == "LZW") {
      const Obj* early = parm && parm->dict() ? parm->find("EarlyChange") : nullptr;
      if (!b_->step(1 + src.size() / 16)) return *why = "too complex", false;
      if (!lzw(src, !early || num(*early, 1) != 0, &next, limit)) {
        if (next.size() >= limit) return past();
        return *why = "LZW data cannot be read", false;
      }
      unpredict(parm, &next);
    } else if (name == "ASCIIHexDecode" || name == "AHx") {
      ascii_hex(src, &next);
    } else if (name == "ASCII85Decode" || name == "A85") {
      if (!ascii85(src, &next)) return *why = "ASCII85 data cannot be read", false;
    } else if (name == "RunLengthDecode" || name == "RL") {
      if (!run_length(src, &next, limit)) return past();
    } else if (name == "DCTDecode" || name == "DCT" || name == "JPXDecode" || name == "CCITTFaxDecode" ||
               name == "CCF" || name == "JBIG2Decode") {
      if (k + 1 != filters.size() || !codec) return *why = "an image codec inside a stream", false;
      *codec = name == "DCT" ? "DCTDecode" : name == "CCF" ? "CCITTFaxDecode" : name;
      if (k == 0) out->assign(src.data(), src.size());
      else *out = std::move(cur);
      return true;
    } else {
      return *why = "uses the unsupported filter " + name, false;
    }
    if (next.size() > kMaxStream || !b_->take(&b_->expand, next.size(), Budget::kExpand)) return past();
    if (!b_->scan(src.size() + next.size())) return *why = "too complex", false;
    cur = std::move(next);
  }
  *out = std::move(cur);
  return true;
}

const std::string* Doc::form(const Obj& x) {
  auto [it, fresh] = forms_.try_emplace(&x, std::string(), true);
  std::string why;
  if (fresh && !decode(x, &it->second.first, nullptr, &why)) it->second.second = false;
  return it->second.second && !it->second.first.empty() ? &it->second.first : nullptr;
}

const Font* Doc::font(const Obj& resources, const std::string& name) {
  const Obj& fonts = at(resources, "Font");
  const Obj& dict = at(fonts, name);
  if (!dict.dict()) return nullptr;
  if (const auto it = fonts_.find(&dict); it != fonts_.end()) return it->second.get();
  auto f = std::make_unique<Font>();
  load_font(*this, dict, f.get());
  return (fonts_[&dict] = std::move(f)).get();
}

bool Doc::encrypted() const {
  if (const Obj* e = trailer_.find("Encrypt"); e && e->t != Obj::kNull) return true;
  static constexpr char kKey[] = "/Encrypt";
  return adopted_ && find_bytes(p_, p_ + n_, kKey, 8) != p_ + n_;
}

bool Doc::adopt_scanned_trailer() {
  if (!scanned_trailer_.find("Root")) return false;
  retired_.push_back(std::make_unique<Obj>(std::move(trailer_)));
  trailer_ = Obj{};
  trailer_.t = Obj::kDict;
  merge_trailer(scanned_trailer_);
  adopted_ = true;
  return true;
}

bool Doc::open_pages(std::string* err) {
  const Obj* root = trailer_.find("Root");
  if (!root) return *err = "has no document catalog (not a PDF, or damaged)", false;
  const Obj& catalog = get(*root);
  const Obj& tree = at(catalog, "Pages");
  std::unordered_set<const Obj*> seen;
  visits_ = 0;
  collect(tree, nullptr, 0, &seen);
  if (!b_->ok()) return false;
  if (pages.size() >= kMaxPageObjects) return *err = "has more than 100000 pages", false;
  if (visits_ > kMaxPageVisits) return *err = "has a page tree too large to read", false;
  if (pages.empty()) return *err = "has no pages (or its page tree is damaged)", false;
  return true;
}

void Doc::collect(const Obj& node, const Obj* resources, int depth, std::unordered_set<const Obj*>* seen) {
  if (!node.dict() || depth > kMaxDepth || pages.size() >= kMaxPageObjects || ++visits_ > kMaxPageVisits ||
      !b_->step())
    return;
  const Obj& own = at(node, "Resources");
  if (own.dict()) resources = &own;
  const Obj& kids = at(node, "Kids");
  const Obj* type = node.find("Type");
  const bool tree = kids.t == Obj::kArr && !(type && type->t == Obj::kName && type->s == "Page");
  if (!tree) {
    pages.push_back({&node, resources});
    return;
  }
  if (!seen->insert(&node).second) return;
  for (const auto& kid : kids.a) {
    if (!b_->ok() || visits_ > kMaxPageVisits) return;
    collect(get(kid), resources, depth + 1, seen);
  }
}

const Obj& Doc::object(int number) {
  if (number <= 0 || !b_->ok()) return kNull;
  if (const auto it = cache_.find(number); it != cache_.end()) return *it->second;
  if (failed_.count(number) || loading_.count(number) || loading_.size() >= size_t(kMaxNesting)) return kNull;
  if (cache_.size() >= kMaxLoaded) return b_->hit = Budget::kNodes, kNull;
  loading_.insert(number);
  auto obj = std::make_unique<Obj>();
  bool ok = load(number, obj.get());
  // A cross-reference whose offsets are wrong: the objects found in the file instead (the trailer stays).
  if (!ok && b_->ok() && !scanned_ && xref_read_ && loading_.size() == 1) {
    scan();
    ok = load(number, obj.get());
  }
  loading_.erase(number);
  if (!ok) {
    failed_.insert(number);
    return kNull;
  }
  return *(cache_[number] = std::move(obj));
}

bool Doc::load(int number, Obj* out) {
  const auto it = xref_.find(number);
  if (it == xref_.end() || it->second.type == 0) return false;
  if (it->second.type == 1) {
    // Where the cross-reference came from scanning the file, an object's tokens end where the next object found
    // starts (as the scan read them): a string left open in each of many objects is not read, and kept, to the end
    // of the file for every one of them.
    size_t tokens_end = SIZE_MAX;
    if (scanned_) {
      const auto after = std::upper_bound(starts_.begin(), starts_.end(), size_t(it->second.a));
      tokens_end = after == starts_.end() ? n_ : *after;
    }
    int found = 0;
    return it->second.a < n_ && indirect(size_t(it->second.a), &found, out, &b_->nodes, false, tokens_end) &&
           found == number;
  }
  ObjStm* stm = object_stream(int(it->second.a));
  if (!stm) return false;
  const ObjStm::Slot* slot = nullptr;
  if (it->second.b < stm->index.size() && stm->index[it->second.b].number == number &&
      stm->index[it->second.b].offset != std::string::npos) {
    slot = &stm->index[it->second.b];
  } else if (const auto w = stm->where.find(number); w != stm->where.end()) {
    slot = &stm->index[w->second];
  }
  if (!slot) return false;
  Lexer L{reinterpret_cast<const uint8_t*>(stm->data.data()), slot->end, slot->offset, b_, &b_->nodes};
  if (!L.value(out)) return false;
  if (out->t == Obj::kStream) out->t = Obj::kDict;  // object streams hold no streams
  return true;
}

Doc::ObjStm* Doc::object_stream(int number) {
  if (const auto it = streams_.find(number); it != streams_.end()) return it->second.get();
  auto stm = std::make_unique<ObjStm>();
  const Obj& s = object(number);
  std::string why;
  ObjStm* result = nullptr;
  if (s.t == Obj::kStream && decode(s, &stm->data, nullptr, &why)) {
    const int count = int(whole(at(s, "N"), 0, 0, 1000000));
    const size_t first = size_t(whole(at(s, "First"), 0, 0, 1ll << 40));
    Lexer L{reinterpret_cast<const uint8_t*>(stm->data.data()), std::min(first, stm->data.size())};
    for (int k = 0; k < count && b_->step() && b_->take(&b_->nodes, 1, Budget::kNodes); ++k) {
      long long objnum = 0, off = 0;
      if (!L.integer(&objnum) || !L.integer(&off)) break;
      stm->index.push_back({int(std::min<long long>(objnum, INT32_MAX)), first + size_t(off), 0});
    }
    // The slots by offset (the stream's order among equal ones): the first of an offset keeps it, ending where the
    // next offset starts.
    std::vector<std::pair<size_t, size_t>> by_offset;  // offset, slot
    by_offset.reserve(stm->index.size());
    for (size_t k = 0; k < stm->index.size(); ++k) by_offset.push_back({stm->index[k].offset, k});
    std::sort(by_offset.begin(), by_offset.end());
    for (size_t j = 0, next = 0; j < by_offset.size(); ++j) {
      const auto [offset, k] = by_offset[j];
      if ((j > 0 && by_offset[j - 1].first == offset) || offset >= stm->data.size()) {
        stm->index[k].offset = std::string::npos;
        continue;
      }
      next = std::max(next, j + 1);
      while (next < by_offset.size() && by_offset[next].first == offset) ++next;
      stm->index[k].end = next < by_offset.size() ? std::min(by_offset[next].first, stm->data.size())
                                                  : stm->data.size();
    }
    for (size_t k = 0; k < stm->index.size(); ++k)
      if (stm->index[k].offset != std::string::npos) stm->where.try_emplace(stm->index[k].number, k);
    result = stm.get();
  }
  streams_[number] = std::move(stm);
  return result;
}

size_t Doc::endstream_after(size_t from) {
  if (!endstreams_found_) {
    endstreams_found_ = true;
    b_->step(1 + n_ / 64);
    static constexpr char kEnd[] = "endstream";
    for (const uint8_t* q = p_; (q = find_bytes(q, p_ + n_, kEnd, 9)) != p_ + n_; ++q)
      endstreams_.push_back(size_t(q - p_));
  }
  const auto it = std::lower_bound(endstreams_.begin(), endstreams_.end(), from);
  return it == endstreams_.end() ? n_ : *it;
}

bool Doc::indirect(size_t offset, int* number, Obj* out, uint64_t* nodes, bool soft,
                   size_t tokens_end) {
  Lexer L{p_, std::min(n_, tokens_end), offset, b_, nodes, soft};
  long long num_v = 0, gen = 0;
  if (!L.integer(&num_v) || !L.integer(&gen) || L.word() != "obj") return false;
  *number = int(std::min<long long>(num_v, INT32_MAX));
  if (!L.value(out)) *out = Obj{};
  if (L.stopped()) return !soft ? false : out->dict();
  if (out->t != Obj::kDict) return true;
  const size_t after = L.i;
  if (L.word() != "stream") {
    L.i = after;
    return true;
  }
  size_t start = L.i;
  if (start < n_ && p_[start] == '\r') ++start;
  if (start < n_ && p_[start] == '\n') ++start;
  out->t = Obj::kStream;
  Obj::Dict& sd = out->ensure_dict();
  sd.data = start;
  const Obj* length = out->find("Length");
  double len = -1;
  if (length && length->t == Obj::kNum) len = length->n;
  else if (length && length->t == Obj::kRef) len = num(get(*length), -1);
  // Whether "endstream" follows `end` after a little white space: a fixed few bytes looked at, whatever lies there.
  auto ends_at = [&](size_t end) {
    static constexpr std::string_view kEnd = "endstream";
    size_t k = end;
    while (k < n_ && k - end < 32 && ws(p_[k])) ++k;
    return n_ - k >= kEnd.size() && std::memcmp(p_ + k, kEnd.data(), kEnd.size()) == 0 &&
           (k + kEnd.size() == n_ || !regular(p_[k + kEnd.size()]));
  };
  if (len >= 0 && double(start) + len <= double(n_) && ends_at(start + size_t(len))) {
    sd.len = size_t(len);
    return true;
  }
  // A wrong or missing /Length: the data runs to "endstream".
  size_t end = endstream_after(start);
  if (end > start && p_[end - 1] == '\n') --end;
  if (end > start && p_[end - 1] == '\r') --end;
  sd.len = end - start;
  return true;
}

void Doc::set(int number, Entry e, bool replace_free) {
  if (number <= 0 || number >= kMaxObjects) return;
  auto [it, fresh] = xref_.try_emplace(number, e);
  if (!fresh && replace_free && it->second.type == 0) it->second = e;
}

void Doc::merge_trailer(const Obj& t) {
  if (!t.d) return;
  Obj::Dict& dst = trailer_.ensure_dict();
  for (size_t k = 0; k < t.d->keys.size(); ++k)
    if (!trailer_.find(t.d->keys[k]) && t.d->keys[k] != "Prev" && t.d->keys[k] != "XRefStm") {
      dst.keys.push_back(t.d->keys[k]);
      dst.vals.push_back(t.d->vals[k]);
    }
}

bool Doc::read_xref() {
  trailer_ = Obj{};
  trailer_.t = Obj::kDict;
  static constexpr char kStart[] = "startxref";
  const size_t tail = n_ > 2048 ? n_ - 2048 : 0;
  const uint8_t* hit = nullptr;
  for (const uint8_t* q = p_ + tail; (q = find_bytes(q, p_ + n_, kStart, 9)) != p_ + n_; ++q) hit = q;
  if (!hit) return false;
  Lexer L{p_, n_, size_t(hit - p_) + 9};
  long long offset = 0;
  if (!L.integer(&offset)) return false;
  std::unordered_set<long long> visited;
  bool any = false;
  for (int sections = 0; sections < 64 && offset > 0 && size_t(offset) < n_ && visited.insert(offset).second;
       ++sections) {
    Obj trailer;
    if (!section(size_t(offset), &trailer)) return any;
    any = true;
    merge_trailer(trailer);
    if (const Obj* stm = trailer.find("XRefStm"); stm && stm->t == Obj::kNum) {
      Obj ignored;
      stream_section(size_t(whole(*stm, 0, 0, 1ll << 40)), &ignored, true);
    }
    const Obj* prev = trailer.find("Prev");
    offset = prev ? whole(*prev, 0, 0, 1ll << 40) : 0;
  }
  return any;
}

bool Doc::section(size_t offset, Obj* trailer) {
  Lexer L{p_, n_, offset, b_, &b_->nodes};
  const size_t at = L.i;
  if (L.word() != "xref") return stream_section(at, trailer, false);
  for (;;) {
    long long first = 0, count = 0;
    const size_t here = L.i;
    if (!L.integer(&first) || !L.integer(&count)) {
      L.i = here;
      break;
    }
    for (long long k = 0; k < count && !L.end(); ++k) {
      long long off = 0, gen = 0;
      if (!b_->step() || !L.integer(&off) || !L.integer(&gen)) return false;
      const std::string_view kind = L.word();
      if (first + k < kMaxObjects) set(int(first + k), {uint8_t(kind == "n" ? 1 : 0), uint64_t(off), 0});
    }
  }
  if (L.word() != "trailer" || !L.value(trailer) || trailer->t != Obj::kDict) return false;
  return true;
}

bool Doc::stream_section(size_t offset, Obj* trailer, bool supplement) {
  Obj s;
  int number = 0;
  if (offset >= n_ || !indirect(offset, &number, &s, &b_->nodes) || s.t != Obj::kStream) return false;
  const Obj* w = s.find("W");
  if (!w || w->t != Obj::kArr || w->a.size() < 3) return false;
  int width[3];
  for (int k = 0; k < 3; ++k) width[k] = int(whole(w->a[size_t(k)], 0, 0, 8));
  const size_t row = size_t(width[0] + width[1] + width[2]);
  std::string data, why;
  if (row == 0 || !decode(s, &data, nullptr, &why)) return false;
  std::vector<std::pair<long long, long long>> index;
  if (const Obj* idx = s.find("Index"); idx && idx->t == Obj::kArr) {
    for (size_t k = 0; k + 1 < idx->a.size(); k += 2)
      index.push_back({whole(idx->a[k], 0, 0, kMaxObjects), whole(idx->a[k + 1], 0, 0, kMaxObjects)});
  } else {
    index.push_back({0, whole(s.find("Size") ? *s.find("Size") : kNull, 0, 0, kMaxObjects)});
  }
  size_t at = 0;
  auto field = [&](int k, uint64_t dflt) {
    uint64_t v = 0;
    for (int b = 0; b < width[k]; ++b) v = v << 8 | uint8_t(data[at++]);
    return width[k] ? v : dflt;
  };
  for (const auto& [first, count] : index)
    for (long long k = 0; k < count && at + row <= data.size() && b_->step(); ++k) {
      const uint64_t type = field(0, 1), a = field(1, 0), b = field(2, 0);
      if (first + k >= 0 && first + k < kMaxObjects && type <= 2)
        set(int(first + k), {uint8_t(type), a, uint32_t(std::min<uint64_t>(b, UINT32_MAX))}, supplement);
    }
  *trailer = s;
  trailer->t = Obj::kDict;
  return true;
}

void Doc::scan() {
  if (scanned_) return;
  scanned_ = true;
  std::unordered_map<int, Entry> found;
  std::vector<size_t>& starts = starts_;
  static constexpr char kObj[] = "obj";
  if (!b_->scan(n_)) return;
  for (const uint8_t* q = p_; (q = find_bytes(q, p_ + n_, kObj, 3)) != p_ + n_; ++q) {
    const size_t at = size_t(q - p_);
    if (at + 3 < n_ && regular(p_[at + 3])) continue;
    size_t j = at;
    auto back_digits = [&] {
      const size_t end = j;
      while (j > 0 && p_[j - 1] >= '0' && p_[j - 1] <= '9') --j;
      return end - j;
    };
    auto back_space = [&] {
      const size_t end = j;
      while (j > 0 && ws(p_[j - 1])) --j;
      return end - j;
    };
    if (!back_space() || !back_digits() || !back_space()) continue;
    const size_t num_end = j;
    if (!back_digits() || (j > 0 && regular(p_[j - 1]))) continue;
    long long number = 0;
    for (size_t k = j; k < num_end; ++k) number = std::min<long long>(number * 10 + (p_[k] - '0'), kMaxObjects);
    if (number > 0 && number < kMaxObjects) {
      found[int(number)] = {1, j, 0};
      starts.push_back(j);
    }
    if (!b_->step()) return;
  }
  std::vector<size_t> trailers;
  static constexpr char kTrailer[] = "trailer";
  if (!b_->scan(n_)) return;
  for (const uint8_t* q = p_; (q = find_bytes(q, p_ + n_, kTrailer, 7)) != p_ + n_; ++q)
    trailers.push_back(size_t(q - p_));
  Obj last;
  for (size_t tried = 0; tried < kMaxTrailerTries && tried < trailers.size() && b_->ok(); ++tried) {
    const size_t from = trailers[trailers.size() - 1 - tried] + 7;
    uint64_t allowance = kMaxTransient;
    Lexer L{p_, std::min(n_, from + kTrailerWindow), from, b_, &allowance, true};
    Obj t;
    if (L.value(&t) && t.t == Obj::kDict && t.find("Root")) {
      last = std::move(t);
      break;
    }
  }
  xref_ = found;
  failed_.clear();
  std::vector<int> numbers;
  numbers.reserve(found.size());
  for (const auto& kv : found) numbers.push_back(kv.first);
  std::sort(numbers.begin(), numbers.end());
  std::unordered_map<int, Entry> packed;
  for (const int number : numbers) {
    if (!b_->ok()) return;
    // An object's tokens end where the next object found starts: a string left open in each of many objects is
    // read to that object's end, not to the end of the file.
    Obj o;
    int got = 0;
    uint64_t allowance = kMaxTransient;
    const size_t at = size_t(found[number].a);
    const auto after = std::upper_bound(starts.begin(), starts.end(), at);
    if (!indirect(at, &got, &o, &allowance, true, after == starts.end() ? n_ : *after) || !o.dict()) continue;
    const Obj* type = o.find("Type");
    if (!type || type->t != Obj::kName) continue;
    if (type->s == "Catalog" && !last.find("Root")) {
      last = Obj{};
      last.t = Obj::kDict;
      Obj ref;
      ref.t = Obj::kRef;
      ref.ref = number;
      Obj::Dict& ld = last.ensure_dict();
      ld.keys.push_back("Root");
      ld.vals.push_back(ref);
    } else if (type->s == "XRef" && !last.find("Root") && o.find("Root")) {
      last = o;
      last.t = Obj::kDict;
    } else if (type->s == "ObjStm") {
      if (ObjStm* stm = object_stream(number))
        for (size_t k = 0; k < stm->index.size(); ++k)
          if (stm->index[k].offset != std::string::npos)
            packed.try_emplace(stm->index[k].number, Entry{2, uint64_t(number), uint32_t(k)});
    }
  }
  for (const auto& [number, e] : packed) xref_.try_emplace(number, e);
  if (last.find("Root")) {
    scanned_trailer_ = std::move(last);
    scanned_trailer_.t = Obj::kDict;
  }
}

std::shared_ptr<const CMap> Doc::cmap(const Obj& stream) {
  if (stream.t != Obj::kStream) return nullptr;
  if (const auto it = cmaps_.find(&stream); it != cmaps_.end()) return it->second;
  std::string data, why;
  std::shared_ptr<CMap> m;
  if (decode(stream, &data, nullptr, &why)) {
    m = std::make_shared<CMap>();
    parse_cmap(data, m.get(), b_);
    if (m->empty() && m->space.empty()) m.reset();
  }
  return cmaps_[&stream] = m;
}

}  // namespace flyx::document::pdf
