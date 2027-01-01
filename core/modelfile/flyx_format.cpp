// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <tuple>

#include "core/interfaces/json_depth.h"
#include "core/modelfile/readers.h"
#include "core/os/path.h"

namespace flyx::modelfile {
namespace {

// A file's first 8 bytes; files written before the project took the name flyx start with its old name (format 1
// all the same), and read the same.
constexpr char kMagic[8] = {'F', 'L', 'Y', 'X', '\0', '\0', '\0', '\0'};
constexpr char kOldMagic[8] = {'F', 'A', 'S', 'T', 'E', 'S', 'T', '\0'};
// Format 2 is format 1's layout with a header that names, in "requires", parts of the file a reader must not ignore
// (a target's own adapters, "lora": a build that dropped them would decode another model); the model of the file's
// architecture says which of them it reads (models/model.cpp).  A file without such parts stays format 1, which every
// build reads; a build that reads format 1 only refuses the others.
constexpr uint32_t kPlainFormat = 1, kRequiresFormat = 2;
constexpr size_t kAlignData = 4096;
constexpr uint64_t kAlignEntry = 256;  // where each tensor and blob starts (fileformat.py's ALIGN_ENTRY, write_packed's)

// A dtype by its name in a header; GGML's blocks (a packed GGUF's) by GGML's names.
constexpr std::pair<const char*, int> kDtypes[] = {
    {"bf16", FLYX_DT_BF16},
    {"f16", FLYX_DT_F16},
    {"f32", FLYX_DT_F32},
    {"f64", FLYX_DT_F64},
    {"i32", FLYX_DT_I32},
    {"u32", FLYX_DT_U32},
    {"u8", FLYX_DT_U8},
    {"i64", FLYX_DT_I64},
    {"nvfp4", FLYX_DT_NVFP4},
    {"f8e4m3", FLYX_DT_F8E4M3},
    {"ggml_q4_0", FLYX_DT_GGML_Q4_0},
    {"ggml_q4_1", FLYX_DT_GGML_Q4_1},
    {"ggml_q5_0", FLYX_DT_GGML_Q5_0},
    {"ggml_q5_1", FLYX_DT_GGML_Q5_1},
    {"ggml_q8_0", FLYX_DT_GGML_Q8_0},
    {"ggml_q2_k", FLYX_DT_GGML_Q2_K},
    {"ggml_q3_k", FLYX_DT_GGML_Q3_K},
    {"ggml_q4_k", FLYX_DT_GGML_Q4_K},
    {"ggml_q5_k", FLYX_DT_GGML_Q5_K},
    {"ggml_q6_k", FLYX_DT_GGML_Q6_K},
    {"ggml_iq2_xxs", FLYX_DT_GGML_IQ2_XXS},
    {"ggml_iq2_xs", FLYX_DT_GGML_IQ2_XS},
    {"ggml_iq2_s", FLYX_DT_GGML_IQ2_S},
    {"ggml_iq3_xxs", FLYX_DT_GGML_IQ3_XXS},
    {"ggml_iq3_s", FLYX_DT_GGML_IQ3_S},
    {"ggml_iq1_s", FLYX_DT_GGML_IQ1_S},
    {"ggml_iq1_m", FLYX_DT_GGML_IQ1_M},
    {"ggml_iq4_nl", FLYX_DT_GGML_IQ4_NL},
    {"ggml_iq4_xs", FLYX_DT_GGML_IQ4_XS},
    {"ggml_nvfp4", FLYX_DT_GGML_NVFP4},
    {"ggml_mxfp4", FLYX_DT_GGML_MXFP4},
    {"ggml_q2_0", FLYX_DT_GGML_Q2_0},
    {"lora_q4_64", FLYX_DT_LORA_Q4_64},
    {"lora_q8_64", FLYX_DT_LORA_Q8_64},
};

int dtype_of(const std::string& s) {
  for (const auto& [name, dtype] : kDtypes)
    if (s == name) return dtype;
  return -1;
}

// The parts a reader must not ignore that this reader reads itself: the layout of a file packed from a GGUF, which is
// the GGUF's; a drafter's own config.json, its tensors under the names it was published with (python/convert).
constexpr const char* kGgufPart = "gguf";
constexpr const char* kDirectoryConfig = "directory_config";

ModelFile::CompanionRole role_of(const std::string& s) {
  if (s == "drafter") return ModelFile::CompanionRole::Drafter;
  if (s == "projector") return ModelFile::CompanionRole::Projector;
  throw std::runtime_error("a bundled file's role is \"drafter\" or \"projector\", not \"" + s + "\"");
}

}  // namespace

const char* flyx_dtype_name(int dtype) {
  for (const auto& [name, d] : kDtypes)
    if (d == dtype) return name;
  return nullptr;
}

bool is_flyx(const uint8_t* data, size_t size) {
  return size >= 8 && (std::memcmp(data, kMagic, 8) == 0 || std::memcmp(data, kOldMagic, 8) == 0);
}

namespace {

// A .flyx file's fixed part and header JSON from its first `size` bytes: its format version, the header's length.
bool read_header(const uint8_t* p, size_t size, const std::string& path, nlohmann::json* header, uint32_t* ver,
                 uint64_t* hlen, std::string* err) {
  if (size < 24 || !is_flyx(p, size)) return *err = path + ": not a .flyx file", false;
  std::memcpy(ver, p + 8, 4);
  std::memcpy(hlen, p + 16, 8);
  if (*ver != kPlainFormat && *ver != kRequiresFormat)
    return *err = path + ": file format " + std::to_string(*ver) + ", this build reads " +
                  std::to_string(kPlainFormat) + " and " + std::to_string(kRequiresFormat),
           false;
  if (*hlen > size - 24) return *err = path + ": truncated header", false;
  if (*hlen > kMaxFlyxHeaderBytes) return *err = path + ": a header over 64 MiB", false;
  const std::string_view header_sv(reinterpret_cast<const char*>(p + 24), size_t(*hlen));
  if (!interfaces::json_depth_within(header_sv)) return *err = path + ": header JSON nested too deeply", false;
  try {
    *header = nlohmann::json::parse(header_sv);
  } catch (const std::exception& e) {
    return *err = path + ": " + e.what(), false;
  }
  return true;
}

// What a file states that no reader takes, without the file's name.
struct BadFile : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// A header's numbers of bytes and places are JSON integers (a 2.5 or a "-1" is no place, never rounded to one).
uint64_t count(const nlohmann::json& j, const std::string& what) {
  if (!j.is_number_unsigned()) throw std::runtime_error(what + " is not a non-negative integer");
  return j.get<uint64_t>();
}

class FlyxReader {
 public:
  FlyxReader(const os::MappedFile& file, uint32_t format, uint64_t header_bytes, ModelFile::Contents* out)
      : file_(file), format_(format), header_(out->header), out_(out) {
    data_start_ = (24 + size_t(header_bytes) + kAlignData - 1) / kAlignData * kAlignData;
    data_bytes_ = data_start_ < file.size() ? file.size() - data_start_ : 0;
  }

  void read(std::vector<Bundled>* bundled) {
    out_->arch = header_.value("arch", "");
    take_requires();
    if (published_) take_config(header_, out_);
    read_tensors(header_.at("tensors"), out_);
    if (header_.contains("bundled")) read_bundled(bundled);
    if (published_ && !described_) throw BadFile("requires \"directory_config\" without a drafter's config.json");
    if (header_.contains("blobs")) {
      if (!header_["blobs"].is_object() && !header_["blobs"].empty()) throw BadFile("\"blobs\" does not name blobs");
      for (const auto& [name, place] : header_["blobs"].items()) {
        const auto [at, bytes] = place_of(place, "blob " + name);
        out_->blobs[name] = {reinterpret_cast<const char*>(file_.data() + at), size_t(bytes)};
      }
    }
    check_overlaps();
  }

 private:
  void take_requires();
  void check_gguf_header() const;
  void take_config(nlohmann::json& from, ModelFile::Contents* c);
  void read_tensors(const nlohmann::json& tensors, ModelFile::Contents* c);
  flyx_tensor_view read_tensor(const nlohmann::json& r, const std::string& what);
  void read_bundled(std::vector<Bundled>* bundled);
  std::pair<size_t, uint64_t> place_of(const nlohmann::json& r, const std::string& what);
  void check_overlaps();

  struct Span {
    uint64_t offset, bytes;
    std::string what;
  };

  const os::MappedFile& file_;
  const uint32_t format_;
  nlohmann::json& header_;
  ModelFile::Contents* const out_;
  size_t data_start_ = 0, data_bytes_ = 0;
  bool packed_ = false;     // from a GGUF (write_packed): its header is the GGUF reader's, its bundled files companions
  bool published_ = false;  // with drafters as published: one alone, or a model's, bundled the same way
  bool described_ = false;  // a config.json said which drafter one of them is
  std::vector<Span> spans_;  // a packed file's tensors and blobs
};

// Takes the parts this reader reads itself off "requires"; the others stay for the model to answer for.
void FlyxReader::take_requires() {
  const bool named = header_.is_object() && header_.contains("requires");
  if (named != (format_ == kRequiresFormat))
    throw BadFile("file format " + std::to_string(format_) +
                  (named ? " with \"requires\" (format 2's: the parts a reader must not ignore)"
                         : " without \"requires\" (the parts a reader must not ignore)"));
  if (!named) return;
  auto& parts = header_["requires"];
  if (!parts.is_array() || parts.empty() || !std::all_of(parts.begin(), parts.end(), [](const nlohmann::json& x) {
        return x.is_string() && !x.get_ref<const std::string&>().empty();
      }))
    throw BadFile("\"requires\" is not a list of the parts a reader must not ignore: " + parts.dump());
  auto take = [&](const char* part) {
    const auto kept = std::remove(parts.begin(), parts.end(), nlohmann::json(part));
    const bool had = kept != parts.end();
    parts.erase(kept, parts.end());
    return had;
  };
  packed_ = take(kGgufPart), published_ = take(kDirectoryConfig);
  if (parts.empty()) header_.erase("requires");
  if (packed_) check_gguf_header();
}

void FlyxReader::check_gguf_header() const {
  const nlohmann::json& h = header_;
  if (!h.contains("source") || !h["source"].is_object() || h["source"].value("format", "") != "gguf" ||
      !h.contains("gguf") || !h["gguf"].is_object())
    throw BadFile("requires \"gguf\" without a GGUF's header (source.format \"gguf\", \"gguf\")");
}

// The config.json `from` holds, if any, taken off it: the drafter it says `c` is.
void FlyxReader::take_config(nlohmann::json& from, ModelFile::Contents* c) {
  if (!from.contains(kDirectoryConfig)) return;
  nlohmann::json config = std::move(from[kDirectoryConfig]);
  from.erase(kDirectoryConfig);
  std::string why;
  if (!describe_drafter(std::move(config), c, &why)) throw BadFile(why);
  described_ = true;
}

// Where the bytes an entry names are in the file, and how many.
std::pair<size_t, uint64_t> FlyxReader::place_of(const nlohmann::json& r, const std::string& what) {
  const uint64_t off = count(r.at("offset"), what + ": offset"), bytes = count(r.at("nbytes"), what + ": nbytes");
  // write_packed's layout: each at an entry's alignment, no two over one byte (an empty one holds none).  A file
  // converted from safetensors is read as fileformat.py wrote it.
  if (packed_) {
    if (off % kAlignEntry) throw BadFile(what + ": offset " + std::to_string(off) + " not 256-byte aligned");
    if (bytes) spans_.push_back({off, bytes, what});
  }
  // The file's own numbers: compared by what is left of it, never added up first (a sum of two of them can wrap round
  // and pass for a place inside).
  if (data_start_ > file_.size() || off > data_bytes_ || bytes > data_bytes_ - off)
    throw BadFile(what + " lies outside the file (truncated download?)");
  return {data_start_ + size_t(off), bytes};
}

void FlyxReader::check_overlaps() {
  std::sort(spans_.begin(), spans_.end(), [](const Span& a, const Span& b) {
    return std::tie(a.offset, a.bytes, a.what) < std::tie(b.offset, b.bytes, b.what);
  });
  for (size_t i = 1; i < spans_.size(); ++i)
    if (spans_[i].offset < spans_[i - 1].offset + spans_[i - 1].bytes)  // both inside the file: no wrap
      throw BadFile(spans_[i].what + " overlaps " + spans_[i - 1].what);
}

// One of a header's "tensors" as a view into the data: inside the file, its size its shape's and dtype's.
flyx_tensor_view FlyxReader::read_tensor(const nlohmann::json& r, const std::string& what) {
  flyx_tensor_view v{};
  v.dtype = dtype_of(r.at("dtype").get<std::string>());
  const auto& dims = r.at("shape");
  if (!dims.is_array() || dims.size() > 4 || v.dtype < 0) throw BadFile(what + ": unsupported dtype or rank");
  std::vector<int64_t> shape;
  for (const auto& d : dims) {
    const uint64_t n = count(d, what + ": a dimension");
    if (n > uint64_t(std::numeric_limits<int64_t>::max())) throw BadFile(what + ": a dimension too large");
    shape.push_back(int64_t(n));
  }
  v.ndim = int32_t(shape.size());
  std::copy(shape.begin(), shape.end(), v.shape);
  const auto [at, bytes] = place_of(r, what);
  uint64_t want = 0;
  if (!tensor_nbytes(v.dtype, shape, &want) || bytes != want)
    throw BadFile(what + ": byte size does not match shape and dtype");
  v.nbytes = bytes;
  v.data = file_.data() + at;
  bind_file_reads(&v, &file_, at);
  return v;
}

void FlyxReader::read_tensors(const nlohmann::json& tensors, ModelFile::Contents* c) {
  if (!tensors.is_object() && !tensors.empty()) throw BadFile("\"tensors\" does not name tensors");
  c->names.reserve(tensors.size());
  c->tensors.reserve(tensors.size());
  for (const auto& [name, r] : tensors.items()) c->add(name, read_tensor(r, "tensor " + name));
  c->name_tensors();
}

void FlyxReader::read_bundled(std::vector<Bundled>* bundled) {
  if (!packed_ && !published_)
    throw BadFile("\"bundled\" files in a file not packed from a GGUF (\"requires\": [\"gguf\"]), nor converted with a "
                  "drafter ([\"directory_config\"])");
  if (!bundled) throw BadFile("it bundles files of its own: give it as the model, not beside one");
  auto& files = header_["bundled"];
  if (!files.is_array()) throw BadFile("\"bundled\" is not a list of files");
  for (auto& b : files) {
    Bundled one;
    one.role = role_of(b.at("role").get<std::string>());
    one.c.header = b.at("header");
    if (!one.c.header.is_object() || one.c.header.contains("bundled") || one.c.header.contains("companions"))
      throw BadFile("a bundled file's header is not one file's");
    one.c.arch = one.c.header.value("arch", "");
    take_config(b, &one.c);
    read_tensors(b.at("tensors"), &one.c);
    bundled->push_back(std::move(one));
  }
  header_.erase("bundled");
}

}  // namespace

bool read_flyx(const os::MappedFile& file, const std::string& path, ModelFile::Contents* out, std::string* err,
               std::vector<Bundled>* bundled) {
  uint32_t format;
  uint64_t header_bytes;
  if (!read_header(file.data(), file.size(), path, &out->header, &format, &header_bytes, err)) return false;
  try {
    FlyxReader(file, format, header_bytes, out).read(bundled);
    return true;
  } catch (const BadFile& e) {
    *err = path + ": " + e.what();
  } catch (const std::exception& e) {  // not JSON, or a description without what every file has
    *err = path + ": bad header: " + e.what();
  }
  return false;
}

bool peek_flyx_header(const std::string& path, nlohmann::json* h) {
  std::ifstream f(os::to_path(path), std::ios::binary);
  std::string bytes(24, '\0');
  if (!f.read(bytes.data(), 24) || !is_flyx(reinterpret_cast<const uint8_t*>(bytes.data()), 24)) return false;
  uint64_t hlen = 0;
  std::memcpy(&hlen, bytes.data() + 16, 8);
  if (hlen > kMaxFlyxHeaderBytes) return false;
  bytes.resize(24 + size_t(hlen));
  if (!f.read(bytes.data() + 24, std::streamsize(hlen))) return false;
  uint32_t ver;
  std::string err;
  return read_header(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), path, h, &ver, &hlen, &err) &&
         h->is_object();
}

std::string flyx_draft_kind(const std::string& path) {
  nlohmann::json h;
  if (!peek_flyx_header(path, &h)) return "";
  const nlohmann::json none, bundled = h.value("bundled", none);
  const nlohmann::json& holder = bundled.is_array() && !bundled.empty() && bundled[0].is_object() ? bundled[0] : h;
  if (holder.contains(kDirectoryConfig)) return config_drafter_kind(holder[kDirectoryConfig]);
  const nlohmann::json draft = h.value("draft", none);
  const nlohmann::json kind = draft.is_object() ? draft.value("kind", none) : none;
  return kind.is_string() ? kind.get<std::string>() : "";
}

}  // namespace flyx::modelfile
