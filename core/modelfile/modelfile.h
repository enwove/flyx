// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A model file, whatever its format: its description (a JSON
// document: arch, tokenizer, generation, chat, and what the architecture's
// model reads, "config" in the schema python/convert writes or "gguf", a
// GGUF file's own metadata), its tensors by the file's names and its named
// blobs (tokenizer tables, the chat template), in one memory map.  Each file
// format has a reader that fills these from its own layout (readers.h):
// .flyx and GGUF.  models/<arch> turns a file into a model (models/model.h).
#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/os/os.h"
#include "flyx/backend_abi.h"
#include "nlohmann/json.hpp"

namespace flyx {

// Authorization predicate evaluated BEFORE opening or inspecting a derived path (true if allowed).
using PathAllowFn = std::function<bool(std::string_view)>;

class ModelFile {
 public:
  // Maps the file and reads it with the reader its first bytes name.  A file
  // that holds a drafter alone ("kind": "drafter", or a GGUF file whose
  // general.architecture is "dflash") is no model: it goes beside one (add).
  // `shards`: more files of a GGUF model given beside it (--shard): one of its split's numbered files from another
  // directory, or an extra shard such as llama.cpp's PLE-only file (modelfile/readers.h: read_gguf).
  bool open(const std::string& path, std::string* err, const PathAllowFn& allow_path = {},
            const std::vector<std::string>& shards = {});
  // Another file of the same model holding a part this one lacks (a
  // companion: unsloth ships the Qwen3.8-27B GGUF's MTP layer as a GGUF of its
  // own, a DFlash2 drafter file, 0038, its authors'
  // directory of config.json and safetensors, 0060, or its GGUF file as
  // llama.cpp reads it, general.architecture "dflash").  The i-th one added has
  // its header at header()["companions"][i] and its tensors named
  // companion_name(i, their name); its blobs are not read.  models/<arch>
  // decides what it takes from each, by name: nothing of one stands in for
  // this file's tensors or another companion's.
  enum class CompanionRole { Any, Drafter, Projector, Lora };
  bool add(const std::string& path, std::string* err, const PathAllowFn& allow_path = {});
  bool add(const std::string& path, std::string* err, const PathAllowFn& allow_path, CompanionRole role);
  // Undo a successful add after testing a candidate, once no model refers to that companion's views.
  void remove_last_companion();
  static constexpr const char* kCompanion = "companion/";
  static std::string companion_name(int i, const std::string& name) {
    return kCompanion + std::to_string(i) + "/" + name;
  }
  int companions() const { return int(companions_.size()); }

  const nlohmann::json& header() const { return c_.header; }
  const std::string& arch() const { return c_.arch; }
  const flyx_tensor_view* tensor(const std::string& name) const;
  // The names of this file's own tensors (not its companions'), in the file's order.
  const std::vector<std::string>& tensor_names() const { return c_.names; }
  // Empty view if the blob does not exist.
  std::string_view blob(const std::string& name) const;
  std::vector<int32_t> eos_ids() const;
  // The most tokens a reply takes where the request names no limit, as the model's maker set it (Hugging Face's
  // generation_config.json max_new_tokens, kept by the converter); 0 where the file names none.
  int max_new_tokens() const;
  // The bytes of this file and its companions.
  uint64_t bytes() const;
  // The files mapped for this file alone (a split GGUF's shards and the extra ones given with it), as opened.
  std::vector<std::string> own_paths() const;
  // The mappings of this file and its companions, as opened.
  std::vector<const os::MappedFile*> mapped_files() const;
  // Reads this file and then its companions from disk, front to back a piece at a time (os::MappedFile::read_ahead),
  // until done or `stop`: on a thread of its own while a backend reads the weights.
  void read_ahead(const std::atomic<bool>& stop) const;

  // What a reader fills (views and blobs point into the mapping, or into `owned`).
  struct Contents {
    nlohmann::json header;
    nlohmann::json directory_config;  // a drafter's config.json as published: its directory's, or a .flyx file's
    std::string arch;
    std::vector<std::string> names;  // the tensors' names (their views point here)
    std::vector<flyx_tensor_view> tensors;
    std::map<std::string, size_t> index;  // name -> tensors[i]
    std::map<std::string, std::string_view> blobs;
    std::map<std::string, std::vector<uint8_t>> owned;  // blobs a reader built (GGUF: the tokenizer tables)

    // Adds a tensor under its name; false where the file has one of that name already.
    bool add(const std::string& name, const flyx_tensor_view& v) {
      if (!index.emplace(name, tensors.size()).second) return false;
      names.push_back(name);
      tensors.push_back(v);
      return true;
    }
    // Points the views at their names: once every tensor is added (`names` moves its strings as it grows).
    void name_tensors() {
      for (size_t i = 0; i < tensors.size(); ++i) tensors[i].name = names[i].c_str();
    }
  };

  CompanionRole companion_role(int i) const { return companions_.at(size_t(i))->role; }
  const Contents& companion(int i) const { return companions_.at(size_t(i))->c; }
  // What the reader read of this file (flyx pack writes it out again).
  const Contents& contents() const { return c_; }
  // The companions the file itself holds (a .flyx file's "bundled" files: a packed GGUF's, a converted model's
  // drafter): the first ones.
  int bundled() const { return bundled_; }

 private:
  std::vector<std::unique_ptr<os::MappedFile>> maps_;  // one file, or a split GGUF's shards
  Contents c_;
  struct Companion {
    CompanionRole role = CompanionRole::Any;
    std::vector<std::unique_ptr<os::MappedFile>> maps;  // a file, or a drafter directory's shards
    Contents c;
  };
  std::vector<std::unique_ptr<Companion>> companions_;
  int bundled_ = 0;
};

// The drafter a GGUF's header says it holds, as --drafter names it: a drafter's file (architecture "dflash") is a
// DSpark's by its Markov flag, else DFlash2's; "mtp" for MTP layers, a model's own included; "" for none.
std::string gguf_drafter(std::string_view arch, bool markov, int64_t mtp_layers);
// The same of a header as ModelFile::header() gives it; a key of another type than expected is read as absent.
std::string gguf_drafter(const nlohmann::json& header);

// Lightweight header metadata peeked from a GGUF file without mapping the whole file.
struct GgufPeek {
  bool valid = false;
  std::string arch;    // general.architecture ("dflash": a drafter alone)
  int mtp_layers = 0;  // <arch>.nextn_predict_layers, 0 if absent
  std::string drafter;  // the drafter it says it holds, as gguf_drafter names it
  // The Hub repositories it says it comes from ("org/name"): the model it was converted from (general.source.repo_url)
  // and its base models (general.base_model.<i>.repo_url), as llama.cpp's converter writes them from the model card.
  std::vector<std::string> base_models;
  uint64_t tensors = 0;      // the tensors this file (this part of a split) holds
  std::string first_tensor;  // the first one's name, where the header's tensor infos were all read
  uint64_t data_offset = 0;  // ... and where its data starts (0: not read): a part's data is its size past it
};

// Parsed shard suffix of a split GGUF ("<prefix>-00001-of-00003.gguf").
struct SplitGguf {
  std::string prefix;  // path before "-00001-of-00003.gguf"
  std::string ext;     // ".gguf" (preserving case)
  int part = 0;        // 1-based shard index (1..count)
  int count = 0;       // total shard count (>= 2)
  int digits = 5;      // digit width
};
bool parse_split_gguf_name(std::string_view path, SplitGguf* out = nullptr);
std::string gguf_header_path(const std::string& path);  // shard 1 for a split GGUF
// The files a GGUF read in `parts` parts (its header's source.shards; 1 for a single file, whatever its name says)
// is read from, in order: as read_gguf opens them.
std::vector<std::string> gguf_part_paths(const std::string& path, int parts);
GgufPeek gguf_peek(const std::string& path, const PathAllowFn& allow_path = {});
// A bounded prefix supplied by a Hub range request. An incomplete metadata table leaves valid false.
GgufPeek gguf_peek_prefix(std::string prefix);
// How many of a GGUF's first bytes its key/value metadata takes (what gguf_peek_prefix needs to be valid), by the
// bytes `prefix` holds of them: that many where they hold it all; where it runs on past them, more than prefix.size():
// the least it takes, the end of the item they stop inside (a count, a string or an array of fixed-size values, by its
// length); 0 where they are no header gguf_peek_prefix reads (its magic, a count, a type or a string's length wrong).
uint64_t gguf_metadata_bytes(std::string_view prefix);
// Where a model file says it comes from, read from its header alone: the Hub repository it is (a .flyx file's
// "source": "repo", as flyx_convert --repo writes it; a GGUF never says which repository holds it) and the
// repositories it names as its bases (a GGUF's GgufPeek::base_models, general.source.repo_url included; a .flyx file's
// "source": "base_models").
struct ModelOrigin {
  std::string repo;
  std::vector<std::string> base_models;
};
ModelOrigin model_origin(const std::string& path, const PathAllowFn& allow_path = {});

// What a .flyx file packed from a GGUF holds (flyx pack), read from its header alone: its drafters ("mtp" for the
// model's own MTP layer, then each bundled drafter's kind: "mtp", "dflash2", "dspark", "dspine", ...; "" when its
// header does not say) and whether it bundles a projector.  `packed` false (and nothing else) for any other file,
// and for a header of the wrong shape.
struct PackedPeek {
  bool packed = false;
  std::vector<std::string> drafters;
  bool projector = false;
};
PackedPeek packed_peek(const std::string& path, const PathAllowFn& allow_path = {});

// The drafter a config.json's architectures name, by one table (core/modelfile/drafter_dir.cpp), as --drafter names
// it: "dflash2", "dflash", "dspark", "dspine", "eagle4", or "mtp" for an architecture's own (Gemma 4's assistant);
// "" for none.
std::string drafter_kind_of(const std::vector<std::string>& architectures);
// The drafter a drafter directory (its config.json, as drafter_kind_of names it) or a .flyx file (the config.json it
// keeps, or its header's "draft") holds, read without mapping it: "dflash2", "dflash", "dspark", "dspine", "eagle4",
// "mtp"; "" when it holds none (a GGUF drafter's kind is its header's: gguf_peek).
std::string drafter_source_kind(const std::string& path, const PathAllowFn& allow_path = {});
// Whether a path holds a drafter alone, no model: a drafter's directory, or a .flyx file whose header says "kind":
// "drafter" (python/convert --draft alone).  What ModelFile::open refuses to open as a model, read without mapping it:
// a model list shows such a file as the drafter it is, and a server asked to load it refuses before giving up the
// model it serves.  (A model file with its own drafter beside it is a model.)
bool holds_drafter_alone(const std::string& path, const PathAllowFn& allow_path = {});

}  // namespace flyx
