// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/document.h"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <list>
#include <mutex>
#include <unordered_map>

#include "core/base64.h"
#include "core/document/formats.h"
#include "core/document/text.h"
#include "core/resources/core_ledger.h"
#include "core/document/zip.h"
#include "core/hub/sha256.h"
#include "core/os/os.h"
#include "core/tokenizer/utf8.h"

namespace flyx::document {
namespace {

enum class Kind { kText, kPdf, kDocx, kPptx, kXlsx };

std::string lower(std::string_view s) { return ascii_lower(s); }
std::string trim(std::string_view s) { return trim_blanks(s); }

std::string extension(std::string_view name) {
  const size_t slash = name.find_last_of("/\\");
  if (slash != std::string_view::npos) name = name.substr(slash + 1);
  const size_t dot = name.rfind('.');
  return dot == std::string_view::npos ? lower(name) : lower(name.substr(dot + 1));
}

bool text_media(std::string_view m) {
  static constexpr std::string_view kTypes[] = {
      "application/json",       "application/xml",          "application/yaml",      "application/x-yaml",
      "application/toml",       "application/javascript",   "application/x-javascript", "application/ecmascript",
      "application/sql",        "application/x-sh",         "application/x-python",  "application/csv",
      "application/x-ndjson",   "application/x-tex",        "application/rtf",       "application/x-httpd-php",
      "application/typescript", "application/graphql"};
  if (m.starts_with("text/")) return true;
  if (m.ends_with("+json") || m.ends_with("+xml")) return true;
  return std::find(std::begin(kTypes), std::end(kTypes), m) != std::end(kTypes);
}

bool text_extension(std::string_view ext) {
  static constexpr std::string_view kExt[] = {
      "txt",  "text", "md",   "markdown", "csv",  "tsv",   "json",   "jsonl", "ndjson", "xml",  "yaml", "yml",
      "toml", "ini",  "cfg",  "conf",     "log",  "py",    "js",     "mjs",   "cjs",    "ts",   "tsx",  "jsx",
      "c",    "h",    "cc",   "cpp",      "cxx",  "hpp",   "hh",     "java",  "kt",     "go",   "rs",   "rb",
      "php",  "sh",   "bash", "zsh",      "ps1",  "bat",   "sql",    "html",  "htm",    "css",  "scss", "tex",
      "rst",  "org",  "swift", "m",       "mm",   "cs",    "fs",     "scala", "lua",    "pl",   "r",    "jl",
      "dart", "vue",  "svelte", "proto",  "graphql", "gql", "cmake", "gradle", "properties", "env", "rtf", "srt",
      "vtt",  "diff", "patch", "cu",      "cuh",  "ipynb", "lock",   "mk",    "dockerfile", "makefile"};
  return std::find(std::begin(kExt), std::end(kExt), ext) != std::end(kExt);
}

void normalize_line_ends(std::string_view s, std::string* out) {
  out->clear();
  size_t cr = s.find('\r');
  if (cr == std::string_view::npos) {
    out->assign(s);
    return;
  }
  out->reserve(s.size());
  size_t i = 0;
  for (; cr != std::string_view::npos; cr = s.find('\r', i)) {
    out->append(s.data() + i, cr - i);
    out->push_back('\n');
    i = cr + (cr + 1 < s.size() && s[cr + 1] == '\n' ? 2 : 1);
  }
  out->append(s.data() + i, s.size() - i);
}

// A text file's bytes as UTF-8: a UTF-8 byte order mark dropped, UTF-16 with one transcoded; line ends as LF.
bool text_of(const std::vector<uint8_t>& b, std::string* out, std::string* err) {
  if (b.size() >= 2 && ((b[0] == 0xff && b[1] == 0xfe) || (b[0] == 0xfe && b[1] == 0xff))) {
    std::string s;
    const bool little = b[0] == 0xff;
    if (b.size() % 2) return *err = "is UTF-16 text of an odd length", false;
    s.reserve(b.size() / 2);
    auto unit = [&](size_t i) { return little ? uint32_t(b[i] | b[i + 1] << 8) : uint32_t(b[i] << 8 | b[i + 1]); };
    for (size_t i = 2; i + 1 < b.size(); i += 2) {
      uint32_t u = unit(i);
      if (u >= 0xd800 && u < 0xdc00) {
        i += 2;
        const uint32_t lo = i + 1 < b.size() ? unit(i) : 0;
        if (lo < 0xdc00 || lo >= 0xe000) return *err = "is UTF-16 text with an unpaired surrogate", false;
        u = 0x10000 + ((u - 0xd800) << 10) + (lo - 0xdc00);
      } else if (u >= 0xdc00 && u < 0xe000) {
        return *err = "is UTF-16 text with an unpaired surrogate", false;
      }
      if (u == 0) return *err = "holds NUL characters (binary data, not text)", false;
      put_utf8(u, &s);
    }
    if (s.find('\r') == std::string::npos) {
      *out = std::move(s);
    } else {
      normalize_line_ends(s, out);
    }
    return true;
  }
  const size_t start = b.size() >= 3 && b[0] == 0xef && b[1] == 0xbb && b[2] == 0xbf ? 3 : 0;
  const std::string_view raw =
      b.size() > start ? std::string_view(reinterpret_cast<const char*>(b.data()) + start, b.size() - start)
                       : std::string_view();
  size_t bad = 0;
  if (!valid_utf8(raw, &bad))
    return *err = "is not UTF-8 text (an invalid byte at offset " + std::to_string(bad + start) + ")", false;
  if (raw.find('\0') != std::string_view::npos) return *err = "holds NUL bytes (binary data, not text)", false;
  normalize_line_ends(raw, out);
  return true;
}

constexpr const char* kLegacy =
    "is a legacy binary Office file (.doc, .xls, .ppt), which is not read: save it as .docx, .xlsx or .pptx";

bool office(const Input& in, std::string_view media, Kind* kind, Zip* zip, std::string* err) {
  const auto& b = in.bytes;
  if (!(b.size() >= 4 && b[0] == 'P' && b[1] == 'K' && b[2] == 3 && b[3] == 4))
    return *err = "is not an Office Open XML file (no ZIP signature)", false;
  if (!zip->open(b.data(), b.size(), err)) return false;
  auto names = [&](std::string_view a, std::string_view b) {
    return media.find(a) != std::string_view::npos || media.find(b) != std::string_view::npos;
  };
  const bool word = names("wordprocessingml", "ms-word");
  const bool slides = names("presentationml", "ms-powerpoint");
  const bool sheet = names("spreadsheetml", "ms-excel");
  if (media.find("sheet.binary") != std::string_view::npos || zip->has("xl/workbook.bin"))
    return *err = "is an Excel binary workbook (.xlsb), which is not read: save it as .xlsx", false;
  if (word || (!slides && !sheet && zip->has("word/document.xml"))) return *kind = Kind::kDocx, true;
  if (slides || (!sheet && zip->has("ppt/presentation.xml"))) return *kind = Kind::kPptx, true;
  if (sheet || zip->has("xl/workbook.xml")) return *kind = Kind::kXlsx, true;
  return *err = "is a ZIP archive that is not a Word, PowerPoint or Excel file", false;
}

// What a file is: by the media type the client named, else by its name, else by its bytes.
// For Office Open XML files, populates *zip so the caller does not open and parse the ZIP directory a second time.
bool kind_of(const Input& in, Kind* kind, Zip* zip, std::string* err) {
  if (in.text) return *kind = Kind::kText, true;
  const std::string media = lower(trim(in.media_type.substr(0, in.media_type.find(';'))));
  const std::string ext = extension(in.name);
  const auto& b = in.bytes;
  const size_t head = std::min<size_t>(b.size(), 1024);
  static constexpr char kPdf[] = "%PDF-";
  const bool pdf_magic = std::search(b.begin(), b.begin() + std::ptrdiff_t(head), kPdf, kPdf + 5) !=
                         b.begin() + std::ptrdiff_t(head);
  const bool zip_magic = b.size() >= 4 && b[0] == 'P' && b[1] == 'K' && b[2] == 3 && b[3] == 4;
  if (media == "application/msword" || media == "application/vnd.ms-excel" || media == "application/vnd.ms-powerpoint")
    return *err = kLegacy, false;
  if (media == "application/pdf" || media == "application/x-pdf") return *kind = Kind::kPdf, true;
  if (media.starts_with("application/vnd.openxmlformats-officedocument.") || media.starts_with("application/vnd.ms-"))
    return office(in, media, kind, zip, err);
  if (media.starts_with("image/")) return *err = "is an image: send it as an image block", false;
  if (text_media(media)) return *kind = Kind::kText, true;
  if (!media.empty() && media != "application/octet-stream" && media != "application/zip" &&
      media != "binary/octet-stream")
    return *err = "has the media type '" + clip_utf8(media, 100) +
                  "', which is not read (PDF, Word, PowerPoint, Excel and text files are)",
           false;
  // No type named (or a generic one): the name, then the bytes.
  if (ext == "pdf" || pdf_magic) return *kind = Kind::kPdf, true;
  if (ext == "docx" || ext == "docm" || ext == "pptx" || ext == "pptm" || ext == "xlsx" || ext == "xlsm" ||
      ext == "xlsb" || zip_magic)
    return office(in, ext == "xlsb" ? "sheet.binary" : "", kind, zip, err);
  if (ext == "doc" || ext == "xls" || ext == "ppt") return *err = kLegacy, false;
  if (text_extension(ext) || media != "application/zip") return *kind = Kind::kText, true;
  return *err = "is not a file type that is read (PDF, Word, PowerPoint, Excel and text files are)", false;
}

// ---- the parse cache ----------------------------------------------------------------------------------------------

constexpr size_t kCacheEntries = 32;
constexpr size_t kCacheBytes = size_t(64) << 20;

struct Cache {
  struct Entry {
    std::string key;
    Body body;
    size_t bytes = 0;
  };
  std::mutex mu;
  std::list<Entry> lru;
  std::unordered_map<std::string, std::list<Entry>::iterator> index;
  size_t bytes = 0;
  int64_t parsed = 0, hits = 0;

  bool get(const std::string& key, Body* out) {
    std::lock_guard<std::mutex> lock(mu);
    const auto it = index.find(key);
    if (it == index.end()) return false;
    lru.splice(lru.begin(), lru, it->second);
    *out = it->second->body;
    ++hits;
    return true;
  }
  void put(const std::string& key, const Body& body) {
    size_t size = body.attrs.size();
    for (const auto& p : body.parts) size += p.text.size() + (p.image ? p.image->bytes.size() : 0);
    std::lock_guard<std::mutex> lock(mu);
    ++parsed;
    if (size > kCacheBytes / 2 || index.count(key)) return;
    lru.push_front({key, body, size});
    index[key] = lru.begin();
    bytes += size;
    while (lru.size() > kCacheEntries || bytes > kCacheBytes) {
      bytes -= lru.back().bytes;
      index.erase(lru.back().key);
      lru.pop_back();
    }
  }
};

Cache& cache() {
  static Cache c;
  return c;
}

// At most kMaxConcurrent documents are read at once in the process; a request with another waits for its turn (its
// reading's clock starts once it has one).
class Turns {
 public:
  void take() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return busy_ < kMaxConcurrent; });
    ++busy_;
  }
  void give() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      --busy_;
    }
    cv_.notify_one();
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  int busy_ = 0;
};

// A turn holds a core of the process's ledger as well (core/resources/core_ledger.h): under a CPU quota the backend's
// CPU pools give one up while a document is read beside them.
struct Turn {
  Turn() {
    turns().take();
    core = resources::CoreLedger::process().lease();
  }
  ~Turn() {
    core.release();
    turns().give();
  }
  resources::CoreLedger::Lease core;
  static Turns& turns() {
    static Turns t;
    return t;
  }
};

// Why a document was refused where its budget ran out.
std::string limit_message(const Budget& b) {
  switch (b.hit) {
    case Budget::kExpand: return "expands past its limits (64 MiB a stream or archive member, 256 MiB in all)";
    case Budget::kNodes: return "holds too many objects to read (more than 1048576)";
    case Budget::kContent:
      return "draws more than 512 MiB of page content (a form counted each time it is drawn)";
    case Budget::kWork: return "is too complex to read (more than 134217728 steps)";
    case Budget::kTime:
      return "is too complex to read (more than " + std::to_string(kMaxSeconds) + " seconds)";
    case Budget::kText: return "holds more than 16 MiB of text";
    case Budget::kDepth:
      return "nests its markup more than " + std::to_string(kMaxXmlDepth) + " levels deep, or its tables more than " +
             std::to_string(kMaxTableDepth);
    case Budget::kNone: break;
  }
  return "could not be read";
}

}  // namespace

bool Budget::step(uint64_t n) {
  if (!take(&work, n, kWork)) return false;
  since_clock_ += n;
  if (since_clock_ >= 4096) {
    since_clock_ = 0;
    if (deadline_ms > 0 && os::now_ms() > deadline_ms) return hit = kTime, false;
  }
  return true;
}

bool select_pages(std::string_view spec, int count, const char* unit, std::vector<int>* out, std::string* err) {
  out->clear();
  if (trim(spec).empty()) {
    for (int k = 1; k <= count; ++k) out->push_back(k);
    return true;
  }
  if (spec.size() > kMaxPagesSpec)
    return *err = std::string(unit) + "s is longer than " + std::to_string(kMaxPagesSpec) + " bytes", false;
  const std::string bad = std::string(unit) +
                          "s must be like \"1-5,8\" (numbers from 1, ranges low-high, \"3-\" to the end; got \"" +
                          clip_utf8(spec, 64) + "\")";
  std::vector<std::pair<long long, long long>> ranges;
  size_t start = 0;
  while (start <= spec.size()) {
    const size_t comma = std::min(spec.find(',', start), spec.size());
    const std::string item = trim(spec.substr(start, comma - start));
    start = comma + 1;
    if (item.empty()) return *err = bad, false;
    const size_t dash = item.find('-');
    auto number = [](std::string_view s, long long* v) {
      if (s.empty() || s.size() > 9) return false;
      *v = 0;
      for (const char c : s) {
        if (c < '0' || c > '9') return false;
        *v = *v * 10 + (c - '0');
      }
      return true;
    };
    long long lo = 0, hi = 0;
    if (dash == std::string::npos) {
      if (!number(item, &lo)) return *err = bad, false;
      hi = lo;
    } else {
      if (!number(trim(item.substr(0, dash)), &lo)) return *err = bad, false;
      const std::string rest = trim(item.substr(dash + 1));
      if (rest.empty()) hi = count;
      else if (!number(rest, &hi)) return *err = bad, false;
    }
    if (lo < 1 || hi < lo) return *err = bad, false;
    if (hi > count)
      return *err = std::string(unit) + " " + std::to_string(hi) + " is past the document's " + std::to_string(count) +
                    " " + unit + "s",
             false;
    ranges.push_back({lo, hi});
  }
  std::sort(ranges.begin(), ranges.end());
  long long next = 1;  // the first number not given yet
  for (const auto& [lo, hi] : ranges) {
    for (long long k = std::max(lo, next); k <= hi; ++k) out->push_back(int(k));
    next = std::max(next, hi + 1);
  }
  return true;
}

std::string tidy_text(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  size_t blank = 0;  // empty lines held back
  size_t i = 0;
  size_t next_cr = s.find('\r');
  if (next_cr == std::string_view::npos) {
    while (i <= s.size()) {
      const size_t lf = s.find('\n', i);
      const size_t end = lf == std::string_view::npos ? s.size() : lf;
      std::string_view line = s.substr(i, end - i);
      while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.remove_suffix(1);
      if (line.empty()) {
        ++blank;
      } else {
        if (!out.empty()) out += blank ? "\n\n" : "\n";
        out += line;
        blank = 0;
      }
      if (lf == std::string_view::npos) break;
      i = lf + 1;
    }
    return out;
  }
  size_t next_lf = s.find('\n');
  while (i <= s.size()) {
    if (next_cr < i) next_cr = s.find('\r', i);
    if (next_lf < i) next_lf = s.find('\n', i);
    const size_t end = std::min({next_cr, next_lf, s.size()});
    std::string_view line = s.substr(i, end - i);
    while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.remove_suffix(1);
    if (line.empty()) {
      ++blank;
    } else {
      if (!out.empty()) out += blank ? "\n\n" : "\n";
      out += line;
      blank = 0;
    }
    if (end >= s.size()) break;
    i = end + (s[end] == '\r' && end + 1 < s.size() && s[end + 1] == '\n' ? 2 : 1);
  }
  return out;
}

bool decode_base64(std::string_view in, std::vector<uint8_t>* out, std::string* err) {
  return flyx::decode_base64(in, out, err, {kMaxBytes, "larger than 64 MiB", /*strict=*/false, /*allow_empty=*/true});
}

bool parse_data_uri(std::string_view uri, std::vector<uint8_t>* bytes, std::string* media_type, std::string* err) {
  if (uri.size() < 5 || lower(uri.substr(0, 5)) != "data:")
    return *err = "must be a data: URI (remote URLs and local paths are not read)", false;
  const size_t comma = uri.find(',');
  if (comma == std::string_view::npos) return *err = "is a malformed data URI (no comma)", false;
  const std::string meta = lower(uri.substr(5, comma - 5));
  const std::string_view payload = uri.substr(comma + 1);
  const bool base64 = meta.size() >= 7 && meta.ends_with(";base64");
  *media_type = trim(meta.substr(0, meta.find(';')));
  if (media_type->empty()) *media_type = "text/plain";
  if (base64) return decode_base64(payload, bytes, err);
  bytes->clear();
  const size_t n = payload.size();
  const auto* src = reinterpret_cast<const uint8_t*>(payload.data());
  if (payload.find('%') == std::string_view::npos) {
    if (n > kMaxBytes) return *err = "larger than 64 MiB", false;
    bytes->assign(src, src + n);
    return true;
  }
  static constexpr auto kHexLut = [] {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    for (int c = '0'; c <= '9'; ++c) t[size_t(c)] = int8_t(c - '0');
    for (int c = 'a'; c <= 'f'; ++c) t[size_t(c)] = int8_t(c - 'a' + 10);
    for (int c = 'A'; c <= 'F'; ++c) t[size_t(c)] = int8_t(c - 'A' + 10);
    return t;
  }();
  const size_t cap = std::min(n, kMaxBytes);
  bytes->resize(cap);
  uint8_t* dst = bytes->data();
  size_t out_n = 0;
  for (size_t i = 0; i < n;) {
    const uint8_t c = src[i];
    if (c == '%' && i + 2 < n) {
      const int hi = kHexLut[src[i + 1]], lo = kHexLut[src[i + 2]];
      if (hi >= 0 && lo >= 0) {
        if (out_n >= kMaxBytes) return *err = "larger than 64 MiB", false;
        dst[out_n++] = uint8_t((hi << 4) | lo);
        i += 3;
        continue;
      }
    }
    if (out_n >= kMaxBytes) return *err = "larger than 64 MiB", false;
    dst[out_n++] = c;
    ++i;
  }
  bytes->resize(out_n);
  return true;
}

CacheStats cache_stats() {
  Cache& c = cache();
  std::lock_guard<std::mutex> lock(c.mu);
  return {c.parsed, c.hits, c.lru.size(), c.bytes};
}

namespace {

// The <document> element around `body` (its text defused), appended to *out; the request's quota spends its text
// (the markup and context included).  The context is measured before it is escaped, so a huge one is refused, not
// built.
bool wrap(std::string_view name, std::string_view attrs, std::string_view context,
          std::vector<interfaces::ContentPart> body, Quota* quota, std::vector<interfaces::ContentPart>* out,
          std::string* err) {
  static constexpr const char* kTooMuch = "the request's documents hold more than 16 MiB of text";
  if (escaped_size(context) > quota->text) return *err = kTooMuch, false;
  std::vector<interfaces::ContentPart> parts;
  std::string head = "<document";
  if (!name.empty()) head += " name=\"" + escape_markup(clip_utf8(name, kMaxName), true) + "\"";
  head += std::string(attrs) + ">\n";
  if (!context.empty()) head += "<context>" + escape_markup(context) + "</context>\n";
  parts.push_back(interfaces::ContentPart::make_text(head));
  for (auto& p : body) {
    if (p.kind == interfaces::ContentPart::kText) defuse_wrapper(&p.text);
    if (p.kind == interfaces::ContentPart::kText && parts.back().kind == interfaces::ContentPart::kText)
      parts.back().text += p.text;
    else
      parts.push_back(std::move(p));
  }
  if (parts.back().kind == interfaces::ContentPart::kText) {
    std::string& tail = parts.back().text;
    while (tail.size() >= 2 && tail.ends_with("\n\n")) tail.pop_back();
    if (!tail.ends_with("\n")) tail += "\n";
    tail += "</document>\n";
  } else {
    parts.push_back(interfaces::ContentPart::make_text("\n</document>\n"));
  }
  size_t text = 0;
  for (const auto& p : parts) text += p.text.size();
  if (text > quota->text) return *err = kTooMuch, false;
  quota->text -= text;
  for (auto& p : parts) out->push_back(std::move(p));
  return true;
}

}  // namespace

bool to_parts(const Input& in, const Options& opt, std::vector<interfaces::ContentPart>* out, std::string* err) {
  const std::string label =
      in.name.empty() ? "a document" : "document \"" + escape_markup(clip_utf8(in.name, 200), true) + "\"";
  auto fail = [&](const std::string& why) {
    *err = label + ": " + why;
    return false;
  };
  Quota alone;
  Quota& quota = opt.quota ? *opt.quota : alone;
  if (in.bytes.size() > kMaxBytes) return fail("larger than 64 MiB");
  if (in.bytes.size() > quota.bytes) return fail("the request's documents hold more than 64 MiB in all");
  quota.bytes -= in.bytes.size();
  Kind kind = Kind::kText;
  Zip office_zip;
  std::string why;
  if (!kind_of(in, &kind, &office_zip, &why)) return fail(why);
  Body body;
  if (kind == Kind::kText) {
    if (!in.pages.empty()) return fail("pages selects pages of a PDF or slides of a presentation, not of a text file");
    std::string text;
    if (!text_of(in.bytes, &text, &why)) return fail(why);
    body.text(text);
  } else {
    if (!in.pages.empty() && kind != Kind::kPdf && kind != Kind::kPptx)
      return fail("pages selects pages of a PDF or slides of a presentation, not parts of this file");
    // What the request still allows of page images is part of what was read (and of the cache's key): the same
    // request gives the same parts whether its documents are cached or not.
    const bool images = opt.vision && kind == Kind::kPdf;
    PdfOptions po;
    po.images = images;
    po.max_images = images ? quota.images : 0;
    po.max_image_bytes = images ? quota.image_bytes : 0;
    hub::Sha256 h;
    h.update(in.bytes.data(), in.bytes.size());
    static const char* const kKinds[] = {"text", "pdf", "docx", "pptx", "xlsx"};
    const std::string key = std::string(kKinds[int(kind)]) + ":" + h.hex() + ":" +
                            (images ? "vision " + std::to_string(po.max_images) + " " +
                                          std::to_string(po.max_image_bytes)
                                    : "text") +
                            ":" + trim(in.pages);
    if (!cache().get(key, &body)) {
      Turn turn;
      Budget b;
      b.deadline_ms = os::now_ms() + kMaxSeconds * 1000.0;
      bool ok = false;
      if (kind == Kind::kPdf) {
        ok = read_pdf(in.bytes.data(), in.bytes.size(), trim(in.pages), po, &b, &body, &why);
      } else {
        if (kind == Kind::kDocx) ok = read_docx(office_zip, &b, &body, &why);
        else if (kind == Kind::kPptx) ok = read_pptx(office_zip, trim(in.pages), &b, &body, &why);
        else if (kind == Kind::kXlsx) ok = read_xlsx(office_zip, &b, &body, &why);
      }
      if (!b.ok()) return fail(limit_message(b) + (why.empty() ? "" : " (" + why + ")"));
      if (!ok) return fail(why);
      if (body.text_bytes() > kMaxText) return fail("holds more than 16 MiB of text");
      cache().put(key, body);
    }
  }
  // What the request's documents take together: their text as wrapped (the markup, the context and the defused text),
  // and each page image sent (an image drawn on several pages, each time).
  if (body.text_bytes() > quota.text) return fail("the request's documents hold more than 16 MiB of text");
  if (body.images() > quota.images || body.image_bytes() > quota.image_bytes)
    return fail("the request's documents hold more page images than are sent");
  quota.images -= body.images();
  quota.image_bytes -= body.image_bytes();
  return wrap(in.name, body.attrs, in.context, std::move(body.parts), &quota, out, &why) || fail(why);
}

bool blocks_to_parts(std::string_view name, std::string_view context, std::vector<interfaces::ContentPart> body,
                     const Options& opt, std::vector<interfaces::ContentPart>* out, std::string* err) {
  Quota alone;
  Quota& quota = opt.quota ? *opt.quota : alone;
  const std::string label =
      name.empty() ? "a document" : "document \"" + escape_markup(clip_utf8(name, 200), true) + "\"";
  size_t text = 0;
  for (const auto& p : body) text += p.text.size();
  std::string why = "the request's documents hold more than 16 MiB of text";
  if (text > quota.text || !wrap(name, "", context, std::move(body), &quota, out, &why))
    return *err = label + ": " + why, false;
  return true;
}

}  // namespace flyx::document
