// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A PDF as a file: where its objects are (its cross-reference, or a scan of the file where that is damaged), each one
// read once when asked for, its streams decoded, its pages and their fonts.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/document/pdf_fonts.h"
#include "core/document/pdf_object.h"

namespace flyx::document::pdf {

class Doc {
 public:
  Doc(const uint8_t* p, size_t n, Budget* b) : p_(p), n_(n), b_(b) {}

  // The cross-reference and the page tree.  A cross-reference that cannot be read, or whose trailer leads to no
  // pages, is rebuilt by scanning the file for its objects (scan()).  The trailer is replaced only here, while nothing
  // refers into it (the old one is kept aside, so a reference taken from it anyway stays good); later, a failed load
  // rescans the cross-reference alone.
  bool open(std::string* err);

  Budget* budget() const { return b_; }

  const Obj& get(const Obj& o);
  // A dictionary's value, resolved; a step of work, and more for a dictionary of many keys (the lookup scans them).
  const Obj& at(const Obj& dict, std::string_view key);

  // A stream's bytes through its filters.  An image codec (DCT, JPX, CCITT, JBIG2) as the last filter is not
  // decoded: *codec names it.  The raw bytes copied and every filter's output are spent from the budget's expand
  // bytes (one stream's at most kMaxStream).  False (and *why) where a filter is unknown or the budget ran out.
  bool decode(const Obj& s, std::string* out, std::string* codec, std::string* why);

  // A form XObject's content, decoded once for the document (a header drawn on every page is spent from the budget
  // once; each drawing of it is still steps of work).  Null where it cannot be decoded.
  const std::string* form(const Obj& x);

  const Font* font(const Obj& resources, const std::string& name);

  // A stream's CMap, parsed once for every font that names it.
  std::shared_ptr<const CMap> cmap(const Obj& stream);

  bool over_budget() const { return !b_->ok(); }
  struct Page {
    const Obj* dict;
    const Obj* resources;
  };
  std::vector<Page> pages;

 private:
  struct Entry {
    uint8_t type = 0;  // 0 free, 1 at an offset, 2 in an object stream
    uint64_t a = 0;    // the offset, or the object stream's number
    uint32_t b = 0;    // the index in the object stream
  };
  // An object stream's objects.  Each lies in data[offset, end): end is where the next object (by offset) starts, so
  // no two objects share bytes.  An entry that repeats an offset is dropped (offset npos), the first in the stream's
  // order kept: otherwise one object's bytes (a huge string, say) would be parsed and kept again for every number.
  struct ObjStm {
    struct Slot {
      int number;
      size_t offset, end;
    };
    std::string data;
    std::vector<Slot> index;                // in the stream's order
    std::unordered_map<int, size_t> where;  // object number -> its first slot that holds one
  };

  // An /Encrypt entry in the trailer; or, where the trailer came from scanning the file, an /Encrypt key anywhere in
  // it (the rebuilt trailer can lack it).  That also refuses a damaged file that merely quotes "/Encrypt" in a raw
  // stream: such a file is read on a best effort, and an encrypted one read as plain text would give garbage.
  bool encrypted() const;

  // The trailer scanning found, as this document's (the old one kept aside).
  bool adopt_scanned_trailer();

  bool open_pages(std::string* err);

  void collect(const Obj& node, const Obj* resources, int depth, std::unordered_set<const Obj*>* seen);

  const Obj& object(int number);

  bool load(int number, Obj* out);

  ObjStm* object_stream(int number);

  // Where the first "endstream" at or after `from` starts (n_ where none): the file is searched for them once.
  size_t endstream_after(size_t from);

  // "N G obj ... endobj" at `offset`, a stream's data located; its objects spent from *nodes.  The object's own
  // tokens are read up to `tokens_end` (a stream's data may run past it).
  bool indirect(size_t offset, int* number, Obj* out, uint64_t* nodes, bool soft = false,
                size_t tokens_end = SIZE_MAX);

  void set(int number, Entry e, bool replace_free = false);

  void merge_trailer(const Obj& t);

  // The cross-reference chain from startxref (newest first, its entries winning), false where it is unusable.
  bool read_xref();

  bool section(size_t offset, Obj* trailer);

  // An xref stream ("N G obj << /Type /XRef ... >> stream").
  bool stream_section(size_t offset, Obj* trailer, bool supplement);

  // The objects found by scanning the file ("N G obj"), the last of a number winning, and those in their object
  // streams, as the cross-reference; and the trailer they suggest (scanned_trailer_): the last "trailer" with a /Root
  // (the last kMaxTrailerTries tried, each read from kTrailerWindow bytes), else a cross-reference stream's, else a
  // catalog's.  Each number's object is parsed once, as an allowance of transient objects.
  void scan();

  const uint8_t* p_;
  size_t n_;
  Budget* b_;
  bool xref_read_ = false, scanned_ = false, adopted_ = false, endstreams_found_ = false;
  Obj trailer_, scanned_trailer_;
  std::vector<std::unique_ptr<Obj>> retired_;  // trailers replaced: what referred into them stays good
  std::vector<size_t> starts_;                  // scanning: every "N G obj" found, in file order
  uint64_t visits_ = 0;
  std::vector<size_t> endstreams_;
  std::unordered_map<int, Entry> xref_;
  std::unordered_map<int, std::unique_ptr<Obj>> cache_;
  std::unordered_set<int> failed_, loading_;
  std::unordered_map<int, std::unique_ptr<ObjStm>> streams_;
  std::unordered_map<const Obj*, std::unique_ptr<Font>> fonts_;
  std::unordered_map<const Obj*, std::shared_ptr<const CMap>> cmaps_;
  std::unordered_map<const Obj*, std::pair<std::string, bool>> forms_;  // decoded, and whether that worked
};

}  // namespace flyx::document::pdf
