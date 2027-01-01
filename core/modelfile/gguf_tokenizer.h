// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A GGUF file's tokenizer keys made the tables core/tokenizer reads, for the GGUF reader (gguf_format.cpp).
#pragma once

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/modelfile/modelfile.h"

namespace flyx::modelfile {

// What a reader of GGUF says of a file it does not take, or of a value outside its range.
[[noreturn]] inline void invalid(const std::string& message) { throw std::runtime_error(message); }
int64_t integer(const nlohmann::json& v, const std::string& name, int64_t minimum, int64_t maximum);

// The long arrays among the keys, as views of the mapped file: hundreds of thousands of texts, no JSON node each.
struct GgufVocabulary {
  bool seen_tokens = false, seen_types = false, seen_merges = false, seen_scores = false;
  bool has_tokens = false, has_types = false, has_merges = false;
  std::vector<std::string_view> tokens;
  std::vector<int32_t> types;
  std::vector<std::string_view> merges;
};

// Writes the tokenizer's header and blobs (the layout python/convert writes), the tokens generation ends at and the
// chat template; throws where the file has no tokenizer this build reads.
void write_gguf_tokenizer(const nlohmann::json& meta, const GgufVocabulary& vocabulary, ModelFile::Contents* out);

}  // namespace flyx::modelfile
