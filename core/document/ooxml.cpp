// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Office Open XML (ECMA-376): the text of Word documents (paragraphs, tables), PowerPoint presentations (the slides in
// the presentation's order) and Excel workbooks (each sheet's rows, shared strings resolved).
#include <algorithm>
#include <bit>
#include <cstdlib>
#include <map>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define FLYX_OOXML_SSE2 1
#else
#define FLYX_OOXML_SSE2 0
#endif

#include "core/document/formats.h"
#include "core/document/text.h"
#include "core/document/xml.h"
#include "core/document/zip.h"

namespace flyx::document {
namespace {

// Slides or sheets listed past this are not counted on (kMaxPages of them are read).
constexpr size_t kMaxListed = 65536;

bool member(const Zip& zip, const std::string& name, Budget* b, std::string* out, std::string* err) {
  return zip.read(name, out, b, err);
}

// The next XML event: a step of work, and the bytes it read; kError where the budget ran out, or where elements nest
// past kMaxXmlDepth (the document is refused, kDepth).
XmlReader::Event next(XmlReader& x, Budget* b) {
  if (!b->step()) return XmlReader::kError;
  const size_t from = x.offset();
  const XmlReader::Event ev = x.next();
  if (!b->scan(x.offset() - from)) return XmlReader::kError;
  if (ev == XmlReader::kStart && x.depth() > kMaxXmlDepth) return b->too_deep(), XmlReader::kError;
  return ev;
}

struct Rel {
  std::string id, type, target;
};

std::vector<Rel> relationships(std::string_view xml, Budget* b) {
  std::vector<Rel> out;
  XmlReader x(xml);
  for (auto ev = next(x, b); ev != XmlReader::kDone && ev != XmlReader::kError; ev = next(x, b))
    if (ev == XmlReader::kStart && x.name() == "Relationship" && x.attr("TargetMode") != "External")
      out.push_back({x.attr("Id"), x.attr("Type"), x.attr("Target")});
  return out;
}

// A part's relationships part: "ppt/presentation.xml" -> "ppt/_rels/presentation.xml.rels".
std::string rels_of(const std::string& part) {
  const size_t slash = part.rfind('/');
  return slash == std::string::npos ? "_rels/" + part + ".rels"
                                    : part.substr(0, slash + 1) + "_rels/" + part.substr(slash + 1) + ".rels";
}

// A relationship's target as a part name: relative to the source part's folder, or absolute ("/xl/...").
std::string resolve(const std::string& source, const std::string& target) {
  const size_t slash = source.rfind('/');
  std::string path = !target.empty() && target.front() == '/'
                         ? target.substr(1)
                         : source.substr(0, slash == std::string::npos ? 0 : slash + 1) + target;
  std::vector<std::string_view> parts;
  size_t start = 0;
  while (start <= path.size()) {
    const size_t slash = std::min(path.find('/', start), path.size());
    const std::string_view seg(path.data() + start, slash - start);
    if (seg == "..") {
      if (!parts.empty()) parts.pop_back();
    } else if (!seg.empty() && seg != ".") {
      parts.push_back(seg);
    }
    start = slash + 1;
  }
  std::string out;
  out.reserve(path.size());
  for (const auto p : parts) {
    if (!out.empty()) out.push_back('/');
    out.append(p);
  }
  return out;
}

bool ends_with(std::string_view s, std::string_view tail) { return s.size() >= tail.size() && s.ends_with(tail); }

// The package's main part (_rels/.rels' officeDocument), else the usual name.
std::string main_part(const Zip& zip, const char* usual, Budget* b) {
  std::string xml, ignored;
  if (zip.has("_rels/.rels") && member(zip, "_rels/.rels", b, &xml, &ignored))
    for (const auto& r : relationships(xml, b))
      if (ends_with(r.type, "/officeDocument")) {
        const std::string part = resolve("", r.target);
        if (zip.has(part)) return part;
      }
  return usual;
}

inline bool is_blank_char(char c) noexcept { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

#if FLYX_OOXML_SSE2
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void squeeze_into_wide(const char* p, size_t n, std::string* out) {
  size_t i = 0;
  while (i < n && is_blank_char(p[i])) ++i;
  if (i == n) return;
  size_t end = n;
  while (end > i && is_blank_char(p[end - 1])) --end;
  const __m128i v_sp = _mm_set1_epi8(' ');
  const __m128i v_tab = _mm_set1_epi8('\t');
  const __m128i v_nl = _mm_set1_epi8('\n');
  const __m128i v_cr = _mm_set1_epi8('\r');
  auto next_blank = [&](size_t pos) noexcept -> size_t {
    while (pos + 16 <= end) {
      const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + pos));
      const __m128i m = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v, v_sp), _mm_cmpeq_epi8(v, v_tab)),
                                     _mm_or_si128(_mm_cmpeq_epi8(v, v_nl), _mm_cmpeq_epi8(v, v_cr)));
      const int mask = _mm_movemask_epi8(m);
      if (mask != 0) return pos + size_t(std::countr_zero(unsigned(mask)));
      pos += 16;
    }
    while (pos < end && !is_blank_char(p[pos])) ++pos;
    return pos;
  };
  size_t pos = i;
  while (pos < end) {
    pos = next_blank(pos);
    if (pos >= end) {
      out->assign(p + i, end - i);
      return;
    }
    if (p[pos] == ' ' && !is_blank_char(p[pos + 1])) {
      ++pos;
      continue;
    }
    break;
  }
  out->reserve(end - i);
  out->append(p + i, pos - i);
  i = pos;
  while (i < end) {
    while (i < end && is_blank_char(p[i])) ++i;
    const size_t start = i;
    i = next_blank(i);
    out->push_back(' ');
    out->append(p + start, i - start);
  }
}
#endif

void squeeze_into(std::string_view s, std::string* out) {
  out->clear();
  const char* p = s.data();
  const size_t n = s.size();
#if FLYX_OOXML_SSE2
  if (n >= 32) {
    squeeze_into_wide(p, n, out);
    return;
  }
#endif
  size_t i = 0;
  while (i < n && is_blank_char(p[i])) ++i;
  if (i == n) return;
  out->reserve(n - i);
  while (i < n) {
    const size_t start = i;
    while (i < n && !is_blank_char(p[i])) ++i;
    if (!out->empty()) out->push_back(' ');
    out->append(p + start, i - start);
    while (i < n && is_blank_char(p[i])) ++i;
  }
}

// The text of WordprocessingML (word) or DrawingML body XML: a paragraph a line; a table a line a row, its cells'
// text separated by " | " (a nested table's rows inside its cell).  Deleted revisions, field codes, phonetic guides and
// the fallback copy of alternate content are left out.  The text is spent from b as it is written: reading stops the
// moment it would pass what is left.
std::string body_text(std::string_view xml, bool word, Budget* b) {
  XmlReader x(xml);
  std::string out;
  out.reserve(xml.size() / 4);
  std::string line;
  std::vector<std::string_view> open;
  struct Table {
    std::vector<std::string> cells;
    size_t cell_count = 0;
    std::string cell;
  };
  std::vector<Table> tables;
  int skip = 0;
  auto emit = [&](std::string_view s) {
    if (!b->take_text(s.size())) return;
    if (tables.empty()) {
      out += s;
      return;
    }
    auto& cell = tables.back().cell;
    const size_t old_sz = cell.size();
    cell.resize(old_sz + s.size());
    char* dst = cell.data() + old_sz;
    for (size_t i = 0; i < s.size(); ++i) {
      const char c = s[i];
      dst[i] = (c == '\n' || c == '\t') ? ' ' : c;
    }
  };
  auto parent = [&] { return open.size() > 1 ? open[open.size() - 2] : std::string_view(); };
  for (auto ev = next(x, b); ev != XmlReader::kDone && ev != XmlReader::kError && b->ok(); ev = next(x, b)) {
    if (ev == XmlReader::kStart) {
      const std::string_view n = x.name();
      if (skip || n == "Fallback" || n == "delText" || n == "instrText" || n == "rPh" || n == "pPr" || n == "rPr" ||
          n == "tabLst") {
        ++skip;
        continue;
      }
      open.push_back(n);
      if (n == "tbl") {
        if (tables.size() == size_t(kMaxTableDepth)) {
          b->too_deep();
          break;
        }
        tables.push_back({});
      } else if (n == "tr" && !tables.empty()) {
        tables.back().cell_count = 0;
      } else if (n == "tc" && !tables.empty()) {
        tables.back().cell.clear();
      } else if (word && n == "tab" && parent() == "r") {
        emit("\t");
      } else if ((n == "br" || n == "cr") && (!word || parent() == "r")) {
        emit("\n");
      } else if (word && n == "noBreakHyphen") {
        emit("-");
      }
      continue;
    }
    if (ev == XmlReader::kText) {
      if (!skip && !open.empty() && open.back() == "t") emit(x.text());
      continue;
    }
    if (skip) {
      --skip;
      continue;
    }
    if (open.empty()) continue;
    const std::string_view n = open.back();
    open.pop_back();
    if (n == "p") {
      emit("\n");
    } else if (n == "tc" && !tables.empty()) {
      // A cell is kept (an object of b's) until its row is written, and its " | " is spent as it closes: a row of
      // millions of empty cells is refused as it grows.
      auto& t = tables.back();
      if (!b->scan(t.cell.size()) || !b->take(&b->nodes, 1, Budget::kNodes) || !b->take_text(3)) break;
      if (t.cell_count == t.cells.size()) t.cells.emplace_back();
      squeeze_into(t.cell, &t.cells[t.cell_count++]);
      t.cell.clear();
    } else if (n == "tr" && !tables.empty()) {
      // The cells' text and separators were spent as they were written; the line's end is spent here, and the copy
      // into the enclosing cell (a nested table's row) is work.
      auto& t = tables.back();
      if (!b->take_text(1)) break;
      b->nodes += t.cell_count;  // the row's cells, kept until now
      line.clear();
      for (size_t i = 0; i < t.cell_count; ++i) {
        if (i) line += " | ";
        line += t.cells[i];
      }
      t.cell_count = 0;
      if (!b->scan(line.size())) break;
      if (tables.size() > 1) {
        auto& dst = tables[tables.size() - 2].cell;
        dst += line;
        dst.push_back(' ');
      } else {
        out += line;
        out.push_back('\n');
      }
    } else if (n == "tbl" && !tables.empty()) {
      tables.pop_back();
      if (tables.empty()) {
        if (!b->take_text(1)) break;
        out += "\n";
      }
    }
  }
  return out;
}

// "AB12" -> 28 (column A is 1); 0 where the reference has no letters.
int column_of(std::string_view ref) {
  int col = 0;
  for (const char c : ref) {
    if (c >= 'A' && c <= 'Z') col = col * 26 + (c - 'A' + 1);
    else if (c >= 'a' && c <= 'z') col = col * 26 + (c - 'a' + 1);
    else break;
    if (col > 16384) return 16384;
  }
  return col;
}

struct SharedString {
  std::string squeezed;
  size_t raw_size = 0;
};

// The workbook's shared strings, kept while every sheet is read: each entry a kept object (b's nodes), it and its text
// bytes kept (b's expand), so a member of millions of empty <si/> is refused rather than held.
std::vector<SharedString> shared_strings(std::string_view xml, Budget* b) {
  std::vector<SharedString> out;
  XmlReader x(xml);
  std::vector<std::string_view> open;
  int skip = 0;
  std::string raw;
  bool in_si = false;
  auto finish_si = [&] {
    if (!in_si) return;
    in_si = false;
    auto& entry = out.back();
    entry.raw_size = raw.size();
    squeeze_into(raw, &entry.squeezed);
    raw.clear();
  };
  for (auto ev = next(x, b); ev != XmlReader::kDone && ev != XmlReader::kError && b->ok(); ev = next(x, b)) {
    if (ev == XmlReader::kStart) {
      const std::string_view n = x.name();
      if (skip || n == "rPh") {
        ++skip;
        continue;
      }
      open.push_back(n);
      if (n == "si" && b->take(&b->nodes, 1, Budget::kNodes) &&
          b->take(&b->expand, sizeof(std::string), Budget::kExpand)) {
        finish_si();
        out.emplace_back();
        in_si = true;
      }
    } else if (ev == XmlReader::kText) {
      if (!skip && in_si && !open.empty() && open.back() == "t") {
        const std::string_view txt = x.text();
        if (b->take(&b->expand, txt.size(), Budget::kExpand)) raw += txt;
      }
    } else if (skip) {
      --skip;
    } else if (!open.empty()) {
      const std::string_view closed = open.back();
      open.pop_back();
      if (closed == "si") finish_si();
    }
  }
  finish_si();
  return out;
}

// A sheet's rows: a line each, its cells from column A separated by " | " (at most kMaxColumns of them).  A cell's
// text is spent from b before it is copied (a shared string can be repeated in millions of cells), and a row's
// separators, one for every column up to its last (empty ones too), before the row is written.
std::string sheet_text(std::string_view xml, const std::vector<SharedString>& strings, Budget* b) {
  constexpr int kMaxColumns = 1024;
  XmlReader x(xml);
  std::string out;
  out.reserve(xml.size() / 4);
  std::vector<std::string_view> open;
  std::vector<std::string> row;
  std::vector<int> used_cols;
  int max_col = 0;
  auto clear_row = [&] {
    for (const int c : used_cols) row[size_t(c)].clear();
    used_cols.clear();
    max_col = 0;
  };
  int skip = 0, last_col = 0;
  std::string_view type;
  std::string type_buf, ref_buf, value, inline_text, cell_buf;
  bool in_cell = false;
  int col = 0;
  auto decode_attr = [](std::string_view raw, std::string* buf) -> std::string_view {
    if (raw.find('&') == std::string_view::npos) return raw;
    xml_unescape_into(raw, buf);
    return *buf;
  };
  for (auto ev = next(x, b); ev != XmlReader::kDone && ev != XmlReader::kError && b->ok(); ev = next(x, b)) {
    if (ev == XmlReader::kStart) {
      const std::string_view n = x.name();
      if (skip || n == "rPh" || n == "f") {
        ++skip;
        continue;
      }
      open.push_back(n);
      if (n == "row") {
        clear_row();
        last_col = 0;
      } else if (n == "c") {
        in_cell = true;
        std::string_view raw_t, raw_r;
        x.raw_attr_pair("t", "r", &raw_t, &raw_r);
        type = decode_attr(raw_t, &type_buf);
        const std::string_view ref = decode_attr(raw_r, &ref_buf);
        col = ref.empty() ? last_col + 1 : column_of(ref);
        if (col <= 0) col = last_col + 1;
        value.clear();
        inline_text.clear();
      }
      continue;
    }
    if (ev == XmlReader::kText) {
      if (skip || !in_cell || open.empty()) continue;
      if (open.back() == "v") value += x.text();
      else if (open.back() == "t") inline_text += x.text();
      continue;
    }
    if (skip) {
      --skip;
      continue;
    }
    if (open.empty()) continue;
    const std::string_view n = open.back();
    open.pop_back();
    if (n == "c" && in_cell) {
      in_cell = false;
      const std::string* source = &value;
      size_t raw_size = value.size();
      bool already_squeezed = false;
      static const std::string kTrue = "TRUE", kFalse = "FALSE", kNone;
      if (type == "s") {
        size_t index = 0;
        bool fast_ok = !value.empty();
        const size_t limit = strings.size() / 10 + 1;
        for (const char c : value) {
          if (c < '0' || c > '9' || index > limit) {
            fast_ok = false;
            break;
          }
          index = index * 10 + size_t(c - '0');
        }
        size_t resolved = strings.size();
        if (fast_ok) {
          resolved = index;
        } else {
          char* end = nullptr;
          const unsigned long idx = std::strtoul(value.c_str(), &end, 10);
          if (end && *end == 0 && !value.empty()) resolved = idx;
        }
        if (resolved < strings.size()) {
          source = &strings[resolved].squeezed;
          raw_size = strings[resolved].raw_size;
          already_squeezed = true;
        } else {
          source = &kNone;
          raw_size = 0;
          already_squeezed = true;
        }
      } else if (type == "inlineStr") {
        source = &inline_text;
        raw_size = inline_text.size();
      } else if (type == "b") {
        source = value == "1" ? &kTrue : value == "0" ? &kFalse : &value;
        raw_size = source->size();
        already_squeezed = (source == &kTrue || source == &kFalse);
      }
      if (!b->take_text(raw_size)) break;
      last_col = col;
      const std::string* cell_text = source;
      if (!already_squeezed) {
        squeeze_into(*source, &cell_buf);
        cell_text = &cell_buf;
      }
      if (!cell_text->empty() && col >= 1 && col <= kMaxColumns) {
        if (size_t(col) >= row.size()) row.resize(size_t(col) + 1);
        auto& slot = row[size_t(col)];
        if (slot.empty()) used_cols.push_back(col);
        if (already_squeezed) slot.assign(cell_text->data(), cell_text->size());
        else slot.swap(cell_buf);
        if (col > max_col) max_col = col;
      }
    } else if (n == "row") {
      if (max_col == 0) continue;
      if (!b->take_text(3 * size_t(max_col - 1) + 1)) break;
      for (int c = 1; c <= max_col; ++c) {
        if (c > 1) out += " | ";
        out += row[size_t(c)];
      }
      out.push_back('\n');
      clear_row();
    }
  }
  return out;
}

}  // namespace

bool read_docx(const Zip& zip, Budget* b, Body* out, std::string* err) {
  const std::string part = main_part(zip, "word/document.xml", b);
  std::string xml;
  if (!member(zip, part, b, &xml, err)) return false;
  const std::string text = body_text(xml, true, b);
  if (!b->ok()) return false;
  out->text(tidy_text(text));
  return true;
}

bool read_pptx(const Zip& zip, std::string_view pages, Budget* b, Body* out, std::string* err) {
  const std::string part = main_part(zip, "ppt/presentation.xml", b);
  std::string xml, rels_xml;
  if (!member(zip, part, b, &xml, err)) return false;
  if (zip.has(rels_of(part)) && !member(zip, rels_of(part), b, &rels_xml, err)) return false;
  std::map<std::string, std::string> targets;
  for (const auto& r : relationships(rels_xml, b)) targets[r.id] = resolve(part, r.target);
  std::vector<std::string> slides;
  XmlReader x(xml);
  for (auto ev = next(x, b); ev != XmlReader::kDone && ev != XmlReader::kError; ev = next(x, b))
    if (ev == XmlReader::kStart && x.name() == "sldId")
      if (auto it = targets.find(x.attr("id", true)); it != targets.end() && zip.has(it->second)) {
        if (slides.size() == kMaxListed) return *err = "lists more than 65536 slides", false;
        slides.push_back(it->second);
      }
  if (!b->ok()) return false;
  std::vector<int> chosen;
  if (!select_pages(pages, int(slides.size()), "slide", &chosen, err)) return false;
  if (chosen.size() > size_t(kMaxPages))
    return *err = (pages.empty() ? "has " : "selects ") + std::to_string(chosen.size()) + " slides; at most " +
                  std::to_string(kMaxPages) + " are read at once" +
                  (pages.empty() ? ": name the ones to read in `pages`" : ""),
           false;
  out->attrs = " slides=\"" + std::to_string(slides.size()) + "\"";
  if (!pages.empty()) out->attrs += " selected=\"" + std::string(pages) + "\"";
  for (const int k : chosen) {
    std::string slide;
    if (!member(zip, slides[size_t(k - 1)], b, &slide, err)) return false;
    const std::string text = body_text(slide, false, b);
    if (!b->ok()) return *err = "slide " + std::to_string(k), false;
    const std::string tidy = tidy_text(text);
    // The text was spent as it was written; its marker and line ends are spent here.
    const std::string marker = "[slide " + std::to_string(k) + "]\n";
    if (!b->take_text(marker.size() + 2)) return *err = "slide " + std::to_string(k), false;
    out->text(marker + (tidy.empty() ? "" : tidy + "\n") + "\n");
  }
  return true;
}

bool read_xlsx(const Zip& zip, Budget* b, Body* out, std::string* err) {
  const std::string part = main_part(zip, "xl/workbook.xml", b);
  std::string xml, rels_xml, strings_xml;
  if (!member(zip, part, b, &xml, err)) return false;
  if (zip.has(rels_of(part)) && !member(zip, rels_of(part), b, &rels_xml, err)) return false;
  std::map<std::string, std::string> targets;
  std::string strings_part = resolve(part, "sharedStrings.xml");
  for (const auto& r : relationships(rels_xml, b)) {
    targets[r.id] = resolve(part, r.target);
    if (ends_with(r.type, "/sharedStrings")) strings_part = resolve(part, r.target);
  }
  std::vector<SharedString> strings;
  if (zip.has(strings_part)) {
    if (!member(zip, strings_part, b, &strings_xml, err)) return false;
    strings = shared_strings(strings_xml, b);
  }
  std::vector<std::pair<std::string, std::string>> sheets;  // name, part
  XmlReader x(xml);
  for (auto ev = next(x, b); ev != XmlReader::kDone && ev != XmlReader::kError; ev = next(x, b))
    if (ev == XmlReader::kStart && x.name() == "sheet")
      if (auto it = targets.find(x.attr("id", true)); it != targets.end() && zip.has(it->second)) {
        if (sheets.size() == kMaxListed) return *err = "lists more than 65536 sheets", false;
        sheets.push_back({x.attr("name"), it->second});
      }
  if (!b->ok()) return false;
  if (sheets.size() > size_t(kMaxPages))
    return *err = "has " + std::to_string(sheets.size()) + " sheets; at most " + std::to_string(kMaxPages) +
                  " are read",
           false;
  out->attrs = " sheets=\"" + std::to_string(sheets.size()) + "\"";
  for (const auto& [name, sheet_part] : sheets) {
    std::string sheet;
    if (!member(zip, sheet_part, b, &sheet, err)) return false;
    const std::string text = sheet_text(sheet, strings, b);
    if (!b->ok()) return *err = "sheet " + clip_utf8(name, 64), false;
    const std::string tidy = tidy_text(text);
    // The sheet's name is the writer's: its markup characters as entities, like the wrapper's attributes.  The marker
    // (as escaped) and the line ends are spent before the name is escaped.
    if (!b->take_text(escaped_size(name) + 11)) return *err = "sheet " + clip_utf8(name, 64), false;
    out->text("[sheet " + escape_markup(name, true) + "]\n" + (tidy.empty() ? "" : tidy + "\n") + "\n");
  }
  return true;
}

}  // namespace flyx::document
