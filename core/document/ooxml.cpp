// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Office Open XML (ECMA-376): the text of Word documents (paragraphs, tables), PowerPoint presentations (the slides in
// the presentation's order) and Excel workbooks (each sheet's rows, shared strings resolved).
#include <algorithm>
#include <cstdlib>
#include <map>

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

void squeeze_into(std::string_view s, std::string* out) {
  out->clear();
  out->reserve(s.size());
  for (const char c : s) {
    const bool blank = c == ' ' || c == '\t' || c == '\n' || c == '\r';
    if (blank) {
      if (!out->empty() && out->back() != ' ') out->push_back(' ');
    } else {
      out->push_back(c);
    }
  }
  while (!out->empty() && out->back() == ' ') out->pop_back();
}

std::string squeeze(std::string_view s) {
  std::string out;
  squeeze_into(s, &out);
  return out;
}

// The text of WordprocessingML (word) or DrawingML body XML: a paragraph a line; a table a line a row, its cells'
// text separated by " | " (a nested table's rows inside its cell).  Deleted revisions, field codes, phonetic guides and
// the fallback copy of alternate content are left out.  The text is spent from b as it is written: reading stops the
// moment it would pass what is left.
std::string body_text(std::string_view xml, bool word, Budget* b) {
  XmlReader x(xml);
  std::string out;
  std::vector<std::string_view> open;
  struct Table {
    std::vector<std::string> cells;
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
    for (const char c : s) tables.back().cell.push_back(c == '\n' || c == '\t' ? ' ' : c);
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
        tables.back().cells.clear();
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
      if (!b->scan(tables.back().cell.size()) || !b->take(&b->nodes, 1, Budget::kNodes) || !b->take_text(3)) break;
      tables.back().cells.push_back(squeeze(tables.back().cell));
      tables.back().cell.clear();
    } else if (n == "tr" && !tables.empty()) {
      // The cells' text and separators were spent as they were written; the line's end is spent here, and the copy
      // into the enclosing cell (a nested table's row) is work.
      auto& t = tables.back();
      if (!b->take_text(1)) break;
      b->nodes += t.cells.size();  // the row's cells, kept until now
      std::string line;
      for (size_t i = 0; i < t.cells.size(); ++i) {
        if (i) line += " | ";
        line += t.cells[i];
      }
      t.cells.clear();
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

// The workbook's shared strings, kept while every sheet is read: each entry a kept object (b's nodes), it and its text
// bytes kept (b's expand), so a member of millions of empty <si/> is refused rather than held.
std::vector<std::string> shared_strings(std::string_view xml, Budget* b) {
  std::vector<std::string> out;
  XmlReader x(xml);
  std::vector<std::string_view> open;
  int skip = 0;
  for (auto ev = next(x, b); ev != XmlReader::kDone && ev != XmlReader::kError && b->ok(); ev = next(x, b)) {
    if (ev == XmlReader::kStart) {
      if (skip || x.name() == "rPh") {
        ++skip;
        continue;
      }
      open.push_back(x.name());
      if (x.name() == "si" && b->take(&b->nodes, 1, Budget::kNodes) &&
          b->take(&b->expand, sizeof(std::string), Budget::kExpand))
        out.emplace_back();
    } else if (ev == XmlReader::kText) {
      if (!skip && !open.empty() && open.back() == "t" && !out.empty() &&
          b->take(&b->expand, x.text().size(), Budget::kExpand))
        out.back() += x.text();
    } else if (skip) {
      --skip;
    } else if (!open.empty()) {
      open.pop_back();
    }
  }
  return out;
}

// A sheet's rows: a line each, its cells from column A separated by " | " (at most kMaxColumns of them).  A cell's
// text is spent from b before it is copied (a shared string can be repeated in millions of cells), and a row's
// separators, one for every column up to its last (empty ones too), before the row is written.
std::string sheet_text(std::string_view xml, const std::vector<std::string>& strings, Budget* b) {
  constexpr int kMaxColumns = 1024;
  XmlReader x(xml);
  std::string out;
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
  auto attr_view = [](const XmlReader& xr, std::string_view name, std::string* buf) -> std::string_view {
    const std::string_view raw = xr.raw_attr(name);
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
        type = attr_view(x, "t", &type_buf);
        const std::string_view ref = attr_view(x, "r", &ref_buf);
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
      static const std::string kTrue = "TRUE", kFalse = "FALSE", kNone;
      if (type == "s") {
        char* end = nullptr;
        const unsigned long index = std::strtoul(value.c_str(), &end, 10);
        source = end && *end == 0 && !value.empty() && index < strings.size() ? &strings[index] : &kNone;
      } else if (type == "inlineStr") {
        source = &inline_text;
      } else if (type == "b") {
        source = value == "1" ? &kTrue : value == "0" ? &kFalse : &value;
      }
      if (!b->take_text(source->size())) break;
      last_col = col;
      squeeze_into(*source, &cell_buf);
      if (!cell_buf.empty() && col >= 1 && col <= kMaxColumns) {
        if (size_t(col) >= row.size()) row.resize(size_t(col) + 1);
        auto& slot = row[size_t(col)];
        if (slot.empty()) used_cols.push_back(col);
        slot.swap(cell_buf);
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
  std::vector<std::string> strings;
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
