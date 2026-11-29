// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Documents in chat requests (PDF; Word, PowerPoint and Excel files; plain and structured text) as what the model
// reads: core/render/chat_json.cpp turns the APIs' document blocks (Anthropic `document`, OpenAI `file` and
// `input_file`) into content parts with to_parts.
//
// A document becomes one span of the user's text, on lines of its own,
//
//   <document name="NAME" pages="12">       (slides="N" for a presentation, sheets="N" for a workbook;
//   <context>CONTEXT</context>               selected="1-2,4" where a page range was given)
//   [page 1]
//   ...
//   </document>
//
// and, for a scanned PDF page (almost no text, a raster image) when the model sees images, that image as an image
// part after its marker.  The text is the user's, never template text: special tokens in it are read as text, and a
// "</document" in it is written "&lt;/document", so it cannot close its wrapper early.  The same bytes, page range
// and vision setting give the same parts byte for byte, and a cache keeps the parts of the documents read last, so a
// conversation that sends a document again on every turn reads it once and keeps its prompt's prefix (and its cached
// K/V) the same.
//
// Every limit is the request's error (HTTP 400), named in it.  One document: kMaxBytes of input, kMaxStream bytes
// from any one stream or archive member (a member expanding past Zip::kMaxRatio times its size is a zip bomb) and
// kMaxExpanded from all of them and kept of them, raw copies, kept PDF strings and shared strings included;
// kMaxNodes parsed objects kept, kMaxContent bytes of page content interpreted (a form each time it is drawn),
// kMaxWork steps of reading (bytes scanned among them) and kMaxSeconds of time; XML nested kMaxXmlDepth deep and
// tables kMaxTableDepth; kMaxPages pages, slides or sheets; kMaxText bytes of text, markers and separators included.
// One request, all its documents together: kMaxBytes of input, kMaxText bytes of text as wrapped, kMaxImages page
// images of kMaxImageBytes (each counted every time it is sent).  At most kMaxConcurrent documents are
// read at once in the process (others wait their turn).  Encrypted or damaged files, text that is not UTF-8 (or
// UTF-16 with a byte order mark), and types other than these are refused too.  Nothing is fetched: a URL must be a
// data: URI.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/chat.h"

namespace flyx::document {

inline constexpr size_t kMaxBytes = size_t(64) << 20;
inline constexpr uint64_t kMaxStream = uint64_t(64) << 20;
inline constexpr uint64_t kMaxExpanded = uint64_t(256) << 20;
inline constexpr uint64_t kMaxNodes = uint64_t(1) << 20;
inline constexpr uint64_t kMaxContent = uint64_t(512) << 20;
inline constexpr uint64_t kMaxWork = uint64_t(1) << 27;
inline constexpr int kMaxXmlDepth = 256;
inline constexpr int kMaxTableDepth = 32;
inline constexpr size_t kMaxName = 1024;
inline constexpr int kMaxSeconds = 10;
inline constexpr size_t kMaxText = size_t(16) << 20;
inline constexpr int kMaxPages = 600;
inline constexpr size_t kMaxPagesSpec = 256;
inline constexpr int kMaxImages = 64;
inline constexpr size_t kMaxImageBytes = size_t(256) << 20;
inline constexpr int kMaxConcurrent = 2;

struct Input {
  std::vector<uint8_t> bytes;  // the file
  std::string media_type;      // as the client named it ("": not named; then by its name and its bytes)
  std::string name;            // a filename or title ("": none)
  std::string context;         // Anthropic's context ("": none)
  std::string pages;           // a PDF's pages or a presentation's slides: "1-5,8" ("": all)
  bool text = false;           // `bytes` is text the client gave as text (Anthropic's text source)
};

// What the documents of one request may still take together; each to_parts spends from it.
struct Quota {
  size_t bytes = kMaxBytes;
  size_t text = kMaxText;
  int images = kMaxImages;
  size_t image_bytes = kMaxImageBytes;
};

struct Options {
  bool vision = false;     // the model reads images: a scanned page goes as its image
  Quota* quota = nullptr;  // the request's (null: this document alone is counted)
};

// Appends the document's parts to *out.  False (and *err, the document named in it) where it cannot be read.
bool to_parts(const Input& in, const Options& opt, std::vector<interfaces::ContentPart>* out, std::string* err);

// A document whose content the client gives as blocks (Anthropic's content source): the <document> element around
// `body` (text and image parts, in order), appended to *out as to_parts appends a file's.  Its text is spent from
// the request's quota like a file's.
bool blocks_to_parts(std::string_view name, std::string_view context, std::vector<interfaces::ContentPart> body,
                     const Options& opt, std::vector<interfaces::ContentPart>* out, std::string* err);

// A data URI ("data:<type>[;params];base64,<data>", or not base64: percent-encoded) as its bytes and media type.
bool parse_data_uri(std::string_view uri, std::vector<uint8_t>* bytes, std::string* media_type, std::string* err);

// Base64 (standard or URL-safe; spaces ignored) into *out, at most kMaxBytes.
bool decode_base64(std::string_view in, std::vector<uint8_t>* out, std::string* err);

// What the parse cache did: documents read, and those found in it.
struct CacheStats {
  int64_t parsed = 0, hits = 0;
  size_t entries = 0, bytes = 0;
};
CacheStats cache_stats();

}  // namespace flyx::document
