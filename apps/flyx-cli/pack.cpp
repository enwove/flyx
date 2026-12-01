// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// flyx pack MODEL -o FILE: the GGUF model (a path or a Hugging Face name), the drafters the engine would take beside
// it (the ones named; the repository's MTP file and DSpark drafter unless --no-auto-drafters) and a projector when
// named, read as the engine reads them and written into one .flyx file (core/modelfile/flyx_pack.cpp): the blocks
// byte for byte, the drafters bundled so that the file needs nothing beside it.  The packed model is opened as the
// engine opens it before a byte is written; the files packed and their SHA-256 go in the header ("packed"), with the
// settings measured best for the file when given (--recommended: "recommended").
#include "apps/flyx-cli/pack.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "apps/common/model_source.h"
#include "core/exec/engine.h"
#include "core/hub/sha256.h"
#include "core/interfaces/json_depth.h"
#include "core/interfaces/model.h"
#include "core/interfaces/options.h"
#include "core/modelfile/readers.h"
#include "core/os/path.h"
#include "nlohmann/json.hpp"

namespace flyx::pack {
namespace {

[[noreturn]] void usage(bool asked) {
  std::fprintf(asked ? stdout : stderr,
               "usage: flyx pack MODEL -o FILE.flyx [options]\n"
               "  MODEL                a .gguf file or a Hugging Face name (org/name:QUANT)\n"
               "  -o FILE              the .flyx file written\n"
               "  --drafter-file F     a drafter to bundle (repeatable; a path or a Hugging Face name)\n"
               "  --no-auto-drafters   only the drafters named: not the repository's MTP file or DSpark drafter\n"
               "  --mmproj F           a vision projector to bundle\n"
               "  --shard F[,F...]     more files of the GGUF model (repeatable; also --ple-file): a split's file\n"
               "                       from another directory, or an extra shard such as llama.cpp's PLE-only GGUF\n"
               "  --recommended FILE   a JSON object: the settings measured best for this file (its header's\n"
               "                       \"recommended\")\n");
  std::exit(asked ? 0 : 2);
}

[[noreturn]] void bad_usage(const std::string& why) {
  std::fprintf(stderr, "error: %s (flyx pack --help)\n", why.c_str());
  std::exit(2);
}

// A file's SHA-256, read a piece at a time; none when it cannot be read to its end.
std::optional<std::string> sha256_of(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return std::nullopt;
  hub::Sha256 h;
  std::vector<char> buf(size_t(16) << 20);
  while (f.read(buf.data(), std::streamsize(buf.size())) || f.gcount() > 0) {
    h.update(buf.data(), size_t(f.gcount()));
    if (!f) break;
  }
  if (f.bad() || !f.eof()) return std::nullopt;
  return h.hex();
}

// The files a model or companion read from `path` is made of, by the names they go by: a drafter directory's every
// file (relative to it, "/"-separated), a GGUF's parts (as many as its header says it was read in: `header`'s
// source.shards), else the one file. Never a path of this machine.
std::vector<std::pair<std::string, std::filesystem::path>> physical_files(const std::string& path,
                                                                          const nlohmann::json& header) {
  const std::filesystem::path p = os::to_path(path);
  std::vector<std::pair<std::string, std::filesystem::path>> out;
  std::error_code ec;
  if (std::filesystem::is_directory(p, ec)) {
    for (const auto& e : std::filesystem::recursive_directory_iterator(p, ec)) {
      if (!e.is_regular_file(ec)) continue;
      const auto name = e.path().lexically_relative(p).generic_u8string();  // "/" on every system
      out.push_back({std::string(name.begin(), name.end()), e.path()});
    }
    std::sort(out.begin(), out.end());
    return out;
  }
  int parts = 1;
  if (header.is_object() && header.contains("source") && header["source"].is_object()) {
    const auto it = header["source"].find("shards");
    if (it != header["source"].end() && it->is_number_integer()) parts = it->get<int>();
  }
  for (const std::string& part : gguf_part_paths(path, parts))
    out.push_back({os::from_path(os::to_path(part).filename()), os::to_path(part)});
  return out;
}

// What a packed file records of where a part came from: a Hugging Face name as given, a local path by its file
// name alone (the machine's own directories stay out of a file that is passed on).
std::string source_name(const std::string& source) {
  std::error_code ec;
  return std::filesystem::exists(os::to_path(source), ec) ? os::from_path(os::to_path(source).filename()) : source;
}

}  // namespace

int run(int argc, char** argv) {
  std::string model, out, mmproj, recommended_file;
  std::vector<std::string> drafters, shards;
  bool auto_drafters = true;
  for (int i = 2; i < argc; ++i) {
    const std::string s = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc || (argv[i + 1][0] == '-' && argv[i + 1][1] != '\0')) bad_usage(s + " needs a value");
      return argv[++i];
    };
    if (s == "-h" || s == "--help") usage(true);
    else if (s == "-o") out = next();
    else if (s == "--drafter-file") drafters.push_back(next());
    else if (s == "--no-auto-drafters") auto_drafters = false;
    else if (s == "--mmproj") mmproj = next();
    else if (s == "--shard" || s == "--ple-file") {
      const std::string v = next();
      for (size_t at = 0; at <= v.size();) {
        const size_t comma = std::min(v.find(',', at), v.size());
        if (comma > at) shards.push_back(v.substr(at, comma - at));
        at = comma + 1;
      }
    }
    else if (s == "--recommended") recommended_file = next();
    else if (!s.empty() && s[0] == '-') bad_usage("unknown option " + s);
    else if (model.empty()) model = s;
    else bad_usage("one model at a time: " + s);
  }
  if (model.empty() || out.empty()) usage(false);

  nlohmann::json extra = nlohmann::json::object();
  if (!recommended_file.empty()) {
    std::ifstream f(os::to_path(recommended_file), std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    // It goes one level down in the header, which its reader takes kMaxJsonDepth deep.
    if (!f.is_open()) bad_usage(recommended_file + ": not a JSON object");
    if (!interfaces::json_depth_within(text, interfaces::kMaxJsonDepth - 1))
      bad_usage(recommended_file + ": nested more than " + std::to_string(interfaces::kMaxJsonDepth - 1) + " deep");
    const nlohmann::json r = nlohmann::json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (!r.is_object()) bad_usage(recommended_file + ": not a JSON object");
    extra["recommended"] = r;
  }

  std::string err;
  apps::Fetched fetched;
  // The drafters `flyx run MODEL --drafter-file ...` would take: a DSpark drafter beside the model only when none is
  // named (apps::wants_dspark).
  if (!apps::fetch_model(model, drafters, /*want_mtp=*/auto_drafters, apps::make_progress_logger("pack", 2000, {}),
                         nullptr, &fetched, &err, mmproj, /*want_vision=*/!mmproj.empty(),
                         /*want_dspark=*/auto_drafters && drafters.empty(), /*lora=*/"", {}, shards)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  for (const auto& note : fetched.notes) std::fprintf(stderr, "pack: %s\n", note.c_str());

  ModelFile file;
  if (!file.open(fetched.model, &err, {}, fetched.shards)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  if (packed_peek(fetched.model).packed) {
    std::fprintf(stderr, "error: %s is packed already\n", fetched.model.c_str());
    return 1;
  }
  nlohmann::json files = nlohmann::json::array();
  bool read_all = true;
  // Every file read for the output: what it must not be (the recommendation's file was read and closed already).
  std::vector<std::filesystem::path> inputs;
  if (!recommended_file.empty()) inputs.push_back(os::to_path(recommended_file));
  auto packed_file = [&](const std::string& role, const std::string& path, const std::string& source,
                         const nlohmann::json& header, const std::vector<std::string>& read_from = {}) {
    std::fprintf(stderr, "pack: %s %s\n", role.c_str(), source.c_str());
    // The model's files as the reader opened them (a split's, the extra shards given with it), else by its header.
    std::vector<std::pair<std::string, std::filesystem::path>> parts;
    for (const std::string& f : read_from) parts.push_back({os::from_path(os::to_path(f).filename()), os::to_path(f)});
    if (parts.empty()) parts = physical_files(path, header);
    for (const auto& [name, physical] : parts) {
      inputs.push_back(physical);
      const auto sha = sha256_of(physical);
      if (!sha) {
        std::fprintf(stderr, "error: %s: cannot be read\n", os::from_path(physical).c_str());
        read_all = false;
        continue;
      }
      files.push_back({{"role", role}, {"name", name}, {"source", source_name(source)}, {"sha256", *sha}});
    }
  };
  packed_file("model", fetched.model, model, file.header(), file.own_paths());
  // drafter_sources lists the model file's own MTP layer first when it has one: the files' sources are its last ones.
  const size_t first_source = fetched.drafter_sources.size() - fetched.drafters.size();
  for (size_t i = 0; i < fetched.drafters.size(); ++i) {
    const std::string& path = fetched.drafters[i];
    if (!file.add(path, &err, {}, ModelFile::CompanionRole::Drafter)) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    packed_file("drafter", path, fetched.drafter_sources[first_source + i].from, file.header()["companions"].back());
  }
  if (!fetched.mmproj.empty()) {
    if (!file.add(fetched.mmproj, &err, {}, ModelFile::CompanionRole::Projector)) {
      std::fprintf(stderr, "error: %s\n", err.c_str());
      return 1;
    }
    packed_file("projector", fetched.mmproj, fetched.mmproj_source, file.header()["companions"].back());
  }
  // As the engine opens it: a file the engine would refuse is not written.
  // With each drafter it recommends, as the engine would load it (apply_recommended): one, or a list, fastest first,
  // of drafters the file has, each named once (a list is tried in order for a longer context: no "", all or none).
  std::vector<std::string> recommended_drafters{""};
  if (extra.contains("recommended") && extra["recommended"].contains("drafter")) {
    const auto& d = extra["recommended"]["drafter"];
    const std::string what = recommended_file + ": \"drafter\" is not a drafter (" +
                             interfaces::drafter_mode_words() + ") nor a list of named ones";
    if (!flyx::recommended_drafters(d, &recommended_drafters)) bad_usage(what);
  }
  if (!read_all) return 1;
  for (const auto& input : inputs) {
    std::error_code same_ec;
    if (std::filesystem::equivalent(input, os::to_path(out), same_ec)) {
      std::fprintf(stderr, "error: %s is a file it is packed from\n", out.c_str());
      return 1;
    }
  }
  std::unique_ptr<interfaces::Model> opened;
  for (const std::string& drafter : recommended_drafters) {
    interfaces::ModelOptions as_loaded;
    as_loaded.drafter = drafter;
    opened = interfaces::open_model(file, as_loaded, &err);
    if (!opened) {
      std::fprintf(stderr, "error: %s does not open as a model%s: %s\n", model.c_str(),
                   drafter.empty() ? "" : (" with drafter " + drafter).c_str(), err.c_str());
      return 1;
    }
  }
  if (!fetched.mmproj.empty() && !opened->vision()) {  // a file given as the projector that the model does not see with
    std::fprintf(stderr, "error: %s: not a vision projector of %s\n", mmproj.c_str(), model.c_str());
    return 1;
  }
  extra["packed"] = {{"files", files}};
  if (!modelfile::write_packed(file, extra, out, &err)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 1;
  }
  std::fprintf(stderr, "pack: wrote %s (%d bundled)\n", out.c_str(), file.companions());
  return 0;
}

}  // namespace flyx::pack
