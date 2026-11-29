// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Documents in chat requests (PDF; Word, PowerPoint and Excel files; plain and structured text) as what the model
// reads: core/render/chat_json.cpp turns the APIs' document blocks (Anthropic `document`, OpenAI `file` and
// `input_file`) into content parts with to_parts.
//
// A document becomes one span of the user's text,
//
//   <document name="NAME" pages="12">       (slides="N" for a presentation, sheets="N" for a workbook;
//   <context>CONTEXT</context>               selected="1-2,4" where a page range was given)
//   [page 1]
//   ...
//   </document>
//
// and, for a scanned PDF page (almost no text, a raster image) when the model sees images, that image as an image
// part after its marker.  The text is the user's, never template text: special tokens in it are read as text.  The
// same bytes, page range and vision setting give the same parts byte for byte, and a cache keeps the parts of the
// documents read last, so a conversation that sends a document again on every turn reads it once and keeps its
// prompt's prefix (and its cached K/V) the same.
//
// Every limit is the request's error (HTTP 400): kMaxBytes of input, kMaxExpanded bytes decompressed from it
// (streams, archive members; a member expanding past Zip::kMaxRatio times its size is a zip bomb), kMaxPages pages
// read at once, kMaxText bytes of text; and encrypted or damaged files, text that is not UTF-8 (or UTF-16 with a byte
// order mark), and types other than these.  Nothing is fetched: a URL must be a data: URI.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/chat.h"

namespace flyx::document {

inline constexpr size_t kMaxBytes = size_t(64) << 20;
inline constexpr uint64_t kMaxExpanded = uint64_t(256) << 20;
inline constexpr size_t kMaxText = size_t(16) << 20;
inline constexpr int kMaxPages = 600;
inline constexpr int kMaxImages = 64;

struct Input {
  std::vector<uint8_t> bytes;  // the file
  std::string media_type;      // as the client named it ("": not named; then by its name and its bytes)
  std::string name;            // a filename or title ("": none)
  std::string context;         // Anthropic's context ("": none)
  std::string pages;           // a PDF's pages or a presentation's slides: "1-5,8" ("": all)
  bool text = false;           // `bytes` is text the client gave as text (Anthropic's text source)
};

struct Options {
  bool vision = false;  // the model reads images: a scanned page goes as its image
};

// Appends the document's parts to *out.  False (and *err, the document named in it) where it cannot be read.
bool to_parts(const Input& in, const Options& opt, std::vector<interfaces::ContentPart>* out, std::string* err);

// The <document> element around `body` (text and image parts, in order), appended to *out as to_parts appends it:
// for a document whose content the client gives as blocks (Anthropic's content source).  attrs: after the name.
void wrap(std::string_view name, std::string_view attrs, std::string_view context,
          std::vector<interfaces::ContentPart> body, std::vector<interfaces::ContentPart>* out);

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
