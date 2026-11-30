// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A .flyx file packed from a GGUF (flyx pack): what the GGUF reader read of a model and of the files beside it, written
// out so that reading the packed file gives the same Contents (flyx_format.cpp takes "gguf" off "requires" and the
// bundled files off the header).  The blocks are copied byte for byte; nothing is converted.
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string_view>
#include <vector>

#include "core/interfaces/json_depth.h"
#include "core/modelfile/readers.h"
#include "core/os/os.h"
#include "core/os/path.h"

namespace flyx::modelfile {
namespace {

constexpr size_t kAlignData = 4096, kAlignEntry = 256;
constexpr uint32_t kRequiresFormat = 2;
// Header keys the reader reads of a packed file: never a caller's.
constexpr const char* kReaderKeys[] = {"tensors", "blobs", "bundled", "requires", "companions"};

uint64_t pad(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

// The data section as it is laid out: each piece at its offset (from the data's start).
struct Layout {
  struct Piece {
    uint64_t offset;
    std::string_view bytes;
  };
  std::vector<Piece> pieces;
  uint64_t end = 0;
  uint64_t place(std::string_view bytes) {
    const uint64_t at = end;
    pieces.push_back({at, bytes});
    end = pad(at + bytes.size(), kAlignEntry);
    return at;
  }
};

bool tensors_of(const ModelFile::Contents& c, Layout* data, nlohmann::json* out, std::string* err) {
  *out = nlohmann::json::object();
  for (size_t i = 0; i < c.tensors.size(); ++i) {
    const flyx_tensor_view& v = c.tensors[i];
    const char* dtype = flyx_dtype_name(v.dtype);
    if (!dtype) return *err = "tensor " + c.names[i] + ": a dtype a .flyx file does not hold", false;
    std::vector<int64_t> shape(v.shape, v.shape + v.ndim);
    const uint64_t at = data->place({static_cast<const char*>(v.data), size_t(v.nbytes)});
    (*out)[c.names[i]] = {{"dtype", dtype}, {"shape", shape}, {"offset", at}, {"nbytes", v.nbytes}};
  }
  return true;
}

// A file's header as its reader gave it, without what a .flyx file's reader puts there of the file's layout.
nlohmann::json own_header(const nlohmann::json& h) {
  nlohmann::json out = h;
  for (const char* k : kReaderKeys) out.erase(k);
  return out;
}

}  // namespace

bool write_packed(const ModelFile& file, const nlohmann::json& extra, const std::string& path, std::string* err) {
  const ModelFile::Contents& c = file.contents();
  const nlohmann::json& h = c.header;
  if (!h.is_object() || !h.contains("source") || !h["source"].is_object() ||
      h["source"].value("format", "") != "gguf" || !h.contains("gguf"))
    return *err = "flyx pack packs a GGUF model; this one is not", false;
  if (!extra.is_null() && !extra.is_object())
    return *err = "the keys added to a packed file's header are not an object", false;

  Layout data;
  nlohmann::json header = own_header(h);
  for (auto it = extra.begin(); extra.is_object() && it != extra.end(); ++it) {
    for (const char* k : kReaderKeys)
      if (it.key() == k) return *err = "\"" + it.key() + "\" is the reader's in a packed file's header", false;
    if (header.contains(it.key())) return *err = "\"" + it.key() + "\" is the GGUF reader's in this header", false;
    header[it.key()] = it.value();
  }
  header["requires"] = {"gguf"};
  if (!tensors_of(c, &data, &header["tensors"], err)) return false;
  header["blobs"] = nlohmann::json::object();
  for (const auto& [name, bytes] : c.blobs) {
    const uint64_t at = data.place(bytes);
    header["blobs"][name] = {{"offset", at}, {"nbytes", uint64_t(bytes.size())}};
  }
  header["bundled"] = nlohmann::json::array();
  for (int i = 0; i < file.companions(); ++i) {
    const auto role = file.companion_role(i);
    if (role != ModelFile::CompanionRole::Drafter && role != ModelFile::CompanionRole::Projector)
      return *err = "companion " + std::to_string(i) + ": only a drafter or a projector is packed beside the model",
             false;
    const ModelFile::Contents& b = file.companion(i);
    nlohmann::json one = {{"role", role == ModelFile::CompanionRole::Drafter ? "drafter" : "projector"},
                          {"header", own_header(b.header)}};
    if (!b.directory_config.is_null()) one["directory_config"] = b.directory_config;
    if (!tensors_of(b, &data, &one["tensors"], err)) return false;
    header["bundled"].push_back(std::move(one));
  }
  if (header["bundled"].empty()) header.erase("bundled");

  const std::string text = header.dump();
  const uint64_t hlen = text.size();
  if (hlen > kMaxFlyxHeaderBytes)
    return *err = path + ": a header of " + std::to_string(hlen) + " bytes, over 64 MiB", false;
  if (!interfaces::json_depth_within(text))  // what its reader would refuse (read_header)
    return *err = path + ": a header nested more than " + std::to_string(interfaces::kMaxJsonDepth) + " deep", false;
  const uint64_t data_start = pad(24 + hlen, kAlignData);

  std::filesystem::path target = os::to_path(path);
#ifdef _WIN32
  // Past MAX_PATH only in the extended-length form (\\?\: absolute, backslashes, no "." or ".."): a directory near
  // the limit still takes the staging name beside the file, and the rename into place.
  {
    std::error_code ec;
    std::wstring full = std::filesystem::absolute(target, ec).lexically_normal().make_preferred().native();
    if (!ec && full.rfind(L"\\\\?\\", 0) != 0)
      full = full.rfind(L"\\\\", 0) == 0 ? L"\\\\?\\UNC\\" + full.substr(2) : L"\\\\?\\" + full;
    if (!ec) target = full;
  }
#endif
  // Staged beside it under a short name of this writer's own, created only where nothing is (two packs to one path
  // never write one file, a file there is never truncated or removed, and the name adds no length to a long path),
  // removed unless renamed into place.
  struct Staging {
    std::filesystem::path path;
    std::FILE* f = nullptr;
    bool placed = false;
    ~Staging() {
      if (f) std::fclose(f);
      std::error_code ignored;
      if (!path.empty() && !placed) std::filesystem::remove(path, ignored);
    }
  };
  Staging staging;
  std::random_device rd;
  for (int attempt = 0; attempt < 16 && !staging.f; ++attempt) {
    char name[40];
    std::snprintf(name, sizeof(name), ".flyx-pack-%08x%08x.tmp", unsigned(rd()), unsigned(rd()));
    std::filesystem::path p = target.parent_path() / name;
    errno = 0;
#ifdef _WIN32
    std::FILE* f = _wfopen(p.c_str(), L"wbx");  // "x": fails where a file is
#else
    std::FILE* f = std::fopen(p.c_str(), "wbx");
#endif
    if (f) {
      staging.f = f;  // the guard holds it before anything else can throw
      staging.path = std::move(p);
    } else if (errno != EEXIST) {  // another name only helps where one was taken
      return *err = path + ": cannot create a file beside it to write into: " + std::strerror(errno), false;
    }
  }
  if (!staging.f) return *err = path + ": cannot create a file beside it to write into", false;
  const std::filesystem::path& staged = staging.path;
  {
    std::FILE* f = staging.f;
    bool ok = true;
    auto put = [&](const void* bytes, size_t n) { ok = ok && std::fwrite(bytes, 1, n, f) == n; };
    const uint32_t version = kRequiresFormat, reserved = 0;
    put("FLYX\0\0\0\0", 8);
    put(&version, 4);
    put(&reserved, 4);
    put(&hlen, 8);
    put(text.data(), text.size());
    uint64_t at = 24 + hlen;
    const std::vector<char> zeros(kAlignData, '\0');
    auto zero_to = [&](uint64_t to) {
      for (; at < to; at += std::min<uint64_t>(to - at, zeros.size()))
        put(zeros.data(), size_t(std::min<uint64_t>(to - at, zeros.size())));
    };
    for (const auto& piece : data.pieces) {
      zero_to(data_start + piece.offset);
      constexpr size_t kChunk = size_t(64) << 20;  // the mapping read a piece at a time
      for (size_t o = 0; o < piece.bytes.size(); o += kChunk)
        put(piece.bytes.data() + o, std::min(kChunk, piece.bytes.size() - o));
      at += piece.bytes.size();
    }
    zero_to(data_start + data.end);
    staging.f = nullptr;
    ok = std::fclose(f) == 0 && ok;
    if (!ok) return *err = path + ": writing " + os::from_path(staged) + " failed", false;  // a disk that filled
  }
  std::error_code ec;
  std::filesystem::rename(staged, target, ec);
  if (ec) return *err = path + ": " + ec.message(), false;
  staging.placed = true;
  return true;
}

}  // namespace flyx::modelfile
