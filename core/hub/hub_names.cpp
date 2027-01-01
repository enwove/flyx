// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Hub name parsing, quantization extraction, file selection, and shared string/path validation helpers.
#include "core/hub/hub_internal.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string_view>
#include <tuple>

#include "core/interfaces/hex_digit.h"
#include "core/modelfile/modelfile.h"
#include "utf8proc.h"

namespace flyx::hub {

namespace detail {

namespace {
std::string fold_fs_segment(std::string_view part) {
  while (!part.empty() && (part.back() == ' ' || part.back() == '.')) part.remove_suffix(1);
  if (std::all_of(part.begin(), part.end(), [](unsigned char c) { return c < 0x80; })) return lower(part);
  utf8proc_uint8_t* mapped = nullptr;
  // Full Unicode case folding (NTFS/APFS), canonical NFD decomposition + mark ordering (APFS/HFS+), and
  // default-ignorable stripping (APFS/HFS+); invalid UTF-8 falls back to ASCII case folding.
  const utf8proc_ssize_t len = utf8proc_map(
      reinterpret_cast<const utf8proc_uint8_t*>(part.data()), static_cast<utf8proc_ssize_t>(part.size()), &mapped,
      static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_DECOMPOSE | UTF8PROC_CASEFOLD | UTF8PROC_IGNORE));
  if (len < 0 || !mapped) return lower(part);
  std::string folded(reinterpret_cast<const char*>(mapped), static_cast<size_t>(len));
  std::free(mapped);
  while (!folded.empty() && (folded.back() == ' ' || folded.back() == '.')) folded.pop_back();
  return folded;
}
}  // namespace

std::string fs_key(const std::string& path) {
  std::string key;
  size_t start = 0;
  while (true) {
    const size_t end = std::min(path.find('/', start), path.size());
    key += fold_fs_segment(std::string_view(path).substr(start, end - start));
    if (end == path.size()) return key;
    key += '/';
    start = end + 1;
  }
}

std::vector<std::string> aliased_paths(const std::vector<RepoFile>& files) {
  std::map<std::string, std::set<std::string>> same;
  for (const RepoFile& f : files) same[fs_key(f.path)].insert(f.path);
  std::vector<std::string> out;
  for (const RepoFile& f : files)
    if (same[fs_key(f.path)].size() > 1) out.push_back(f.path);
  return out;
}

namespace {
bool name_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.'; }
}  // namespace

bool valid_repo(const std::string& r) {
  const size_t slash = r.find('/');
  if (slash == std::string::npos || slash == 0 || slash + 1 >= r.size() || r.find('/', slash + 1) != std::string::npos)
    return false;
  if (r.size() > 200 || r.find("..") != std::string::npos || r[0] == '.' || r[slash + 1] == '.') return false;
  return std::all_of(r.begin(), r.end(), [](char c) { return c == '/' || name_char(c); });
}

bool valid_word(const std::string& w) {
  return !w.empty() && w.size() <= 100 && w[0] != '.' && w.find("..") == std::string::npos &&
         std::all_of(w.begin(), w.end(), name_char);
}

bool safe_path(const std::string& p) {
  if (p.empty() || p[0] == '/' || p.find('\\') != std::string::npos || p.find(':') != std::string::npos) return false;
  size_t start = 0;
  while (start <= p.size()) {
    const size_t end = std::min(p.find('/', start), p.size());
    const std::string part = p.substr(start, end - start);
    if (part.empty() || part == "." || part == "..") return false;
    start = end + 1;
  }
  return true;
}

namespace {
std::string url_encode(const std::string& s, bool keep_slash) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || (keep_slash && c == '/')) out += char(c);
    else out += '%', out += kHex[c >> 4], out += kHex[c & 15];
  }
  return out;
}
}  // namespace

std::string url_path(const std::string& p) { return url_encode(p, true); }
std::string url_query(const std::string& s) { return url_encode(s, false); }

std::string url_decode(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '%' && i + 2 < s.size()) {
      const int hi = interfaces::hex_digit(s[i + 1]), lo = interfaces::hex_digit(s[i + 2]);
      if (hi >= 0 && lo >= 0) {
        out += char((hi << 4) | lo);
        i += 2;
        continue;
      }
    }
    out += s[i];
  }
  return out;
}

bool hex_id(const std::string& s) {
  return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return std::isxdigit(static_cast<unsigned char>(c)); });
}

bool is_commit(const std::string& s) { return s.size() == 40 && hex_id(s); }

std::string base_name(const std::string& path) { return path.substr(path.rfind('/') + 1); }

}  // namespace detail

namespace {

constexpr std::string_view kSep = "-._";

// Whether a quantization's name starts at s ("Q4_K_M", "IQ3_XXS", "UD-Q4_K_XL", "BF16", ...), any case.
bool quant_word(std::string_view s) {
  const std::string w = detail::lower(s);
  if (w.empty()) return false;
  auto digit = [&](size_t i) { return i < w.size() && std::isdigit(static_cast<unsigned char>(w[i])); };
  if (w.starts_with("ud-")) return quant_word(s.substr(3));
  if ((w[0] == 'q' && digit(1)) || (w.starts_with("iq") && digit(2)) || (w.starts_with("tq") && digit(2))) return true;
  for (const std::string_view f : {"bf16", "f16", "f32", "fp16", "fp8", "mxfp4", "nvfp4"})
    if (w == f || (w.starts_with(f) && kSep.find(w[f.size()]) != std::string_view::npos)) return true;
  return false;
}

std::string strip_model_stem(const std::string& path) {
  SplitGguf sp;
  if (parse_split_gguf_name(path, &sp)) return detail::base_name(sp.prefix);
  std::string stem = detail::base_name(path);
  if (ascii_iequals_suffix(stem, ".gguf") || ascii_iequals_suffix(stem, ".flyx")) stem.resize(stem.size() - 5);
  return stem;
}

std::string find_quant_in_stem(const std::string& stem) {
  for (size_t i = 0; i < stem.size(); ++i)
    if ((i == 0 || kSep.find(stem[i - 1]) != std::string_view::npos) && quant_word(std::string_view(stem).substr(i)))
      return stem.substr(i);
  return "";
}

// The quantization a GGUF's file name carries: from its first word that names one ("UD-IQ3_XXS" in
// "Qwen3.8-27B-UD-IQ3_XXS"), else what follows the name the repository's files share, else the whole name.
std::string quant_label(const std::string& stem, const std::string& shared) {
  if (std::string q = find_quant_in_stem(stem); !q.empty()) return q;
  if (!shared.empty() && stem.size() > shared.size()) return stem.substr(shared.size());
  return stem;
}

}  // namespace

bool parse_name(const std::string& s, Name* out) {
  std::string t = s;
  bool stripped = false;
  for (const std::string_view p : {"https://huggingface.co/", "http://huggingface.co/", "huggingface.co/",
                                   "https://hf.co/", "hf.co/", "hf://"}) {
    if (t.starts_with(p)) {
      t = t.substr(p.size());
      stripped = true;
      break;
    }
  }
  if (!stripped) {
    const std::string ep = endpoint();
    if (!ep.empty()) {
      const std::string ep_slash = ep + "/";
      if (t.starts_with(ep_slash)) {
        t = t.substr(ep_slash.size());
      } else {
        const size_t sep = ep.find("://");
        if (sep != std::string::npos) {
          const std::string host_slash = ep.substr(sep + 3) + "/";
          if (t.starts_with(host_slash)) t = t.substr(host_slash.size());
        }
      }
    }
  }
  Name n;
  const size_t at = t.find('@');
  if (at != std::string::npos) {
    n.revision = t.substr(at + 1);
    t.resize(at);
    if (!detail::valid_word(n.revision)) return false;
  }
  const size_t colon = t.find(':');
  if (colon != std::string::npos) {
    n.quant = t.substr(colon + 1);
    t.resize(colon);
    if (!detail::valid_word(n.quant)) return false;
  }
  if (!detail::valid_repo(t)) return false;
  n.repo = t;
  *out = n;
  return true;
}

bool mmproj_gguf_name(const std::string& path) {
  const std::string p = detail::lower(path), base = detail::base_name(p);
  if (!base.ends_with(".gguf") || base.find("imatrix") != std::string::npos || base.starts_with("mtp-") ||
      p.starts_with("mtp/") || p.find("/mtp/") != std::string::npos)
    return false;
  if (p.starts_with("mmproj/") || p.find("/mmproj/") != std::string::npos) return true;
  for (size_t pos = 0; (pos = base.find("mmproj", pos)) != std::string::npos; pos += 6) {
    const bool left_ok = (pos == 0 || kSep.find(base[pos - 1]) != std::string_view::npos);
    const size_t after = pos + 6;
    const bool right_ok = (after == base.size() || kSep.find(base[after]) != std::string_view::npos);
    if (!left_ok || !right_ok) continue;
    const std::string_view prefix(base.data(), pos);
    if (prefix.ends_with("no-") || prefix.ends_with("no_") || prefix.ends_with("without-") ||
        prefix.ends_with("without_"))
      continue;
    return true;
  }
  return false;
}

bool mtp_gguf_name(const std::string& path) {
  const std::string p = detail::lower(path), base = detail::base_name(p);
  if (!base.ends_with(".gguf") || base.find("imatrix") != std::string::npos) return false;
  return base.starts_with("mtp-") || p.starts_with("mtp/") || p.find("/mtp/") != std::string::npos;
}

bool dspark_gguf_name(const std::string& path) {
  const std::string p = detail::lower(path), base = detail::base_name(p);
  if (!base.ends_with(".gguf") || base.find("imatrix") != std::string::npos) return false;
  return base.starts_with("dspark-") || p.starts_with("dspark/") || p.find("/dspark/") != std::string::npos;
}

bool model_gguf_name(const std::string& path) {
  const std::string p = detail::lower(path), base = detail::base_name(p);
  if (!base.ends_with(".gguf") || mmproj_gguf_name(path) || mtp_gguf_name(path) || dspark_gguf_name(path) ||
      base.find("imatrix") != std::string::npos)
    return false;
  if (p.starts_with("old_support/") || p.find("/old_support/") != std::string::npos) return false;
  return true;
}

std::vector<std::string> ranked_dspark_paths(const std::vector<RepoFile>& files) {
  std::set<std::string> stems;
  for (const auto& f : files) stems.insert(detail::lower(strip_model_stem(f.path)));
  std::vector<std::tuple<bool, bool, uint64_t, std::string>> ranked;
  for (const auto& f : files) {
    const auto stem = detail::lower(strip_model_stem(f.path));
    const auto quant = find_quant_in_stem(stem);
    bool variant = false;
    for (size_t i = stem.size() - quant.size(); i < stem.size(); ++i)
      if (kSep.find(stem[i]) != std::string_view::npos && stems.contains(stem.substr(0, i))) {
        variant = true;
        break;
      }
    ranked.emplace_back(!dspark_gguf_name(f.path), variant, f.size, f.path);
  }
  std::sort(ranked.begin(), ranked.end());
  std::vector<std::string> paths;
  for (auto& row : ranked) paths.push_back(std::move(std::get<3>(row)));
  return paths;
}

std::string quant_in_name(const std::string& file_name) { return find_quant_in_stem(strip_model_stem(file_name)); }

std::vector<GgufChoice> gguf_choices(const Repo& r, bool include_companions) {
  std::vector<const RepoFile*> ggufs;
  for (const RepoFile& f : r.files)
    if (model_gguf_name(f.path)) ggufs.push_back(&f);
  // The name the files share, cut where a word ends ("Qwen3.8-27B-").
  std::string shared;
  if (ggufs.size() > 1) {
    shared = strip_model_stem(ggufs[0]->path);
    for (const RepoFile* f : ggufs) {
      const std::string s = strip_model_stem(f->path);
      size_t k = 0;
      while (k < shared.size() && k < s.size() && shared[k] == s[k]) ++k;
      shared.resize(k);
    }
    while (!shared.empty() && kSep.find(shared.back()) == std::string_view::npos) shared.pop_back();
  }
  // Keep the model quantization labels stable when listing sidecars as well.
  if (include_companions)
    for (const RepoFile& f : r.files)
      if (mmproj_gguf_name(f.path) || mtp_gguf_name(f.path) || dspark_gguf_name(f.path)) ggufs.push_back(&f);
  struct SplitGroup {
    int count = 0;
    std::string quant;
    std::map<int, RepoFile> by_part;
  };
  std::map<std::pair<std::string, int>, SplitGroup> splits;
  std::vector<GgufChoice> out;
  for (const RepoFile* f : ggufs) {
    SplitGguf sp;
    const std::string q = quant_label(strip_model_stem(f->path), shared);
    if (parse_split_gguf_name(f->path, &sp)) {
      auto& g = splits[{sp.prefix, sp.count}];
      g.count = sp.count;
      g.quant = q;
      g.by_part[sp.part] = *f;
      continue;
    }
    GgufChoice c;
    c.file = *f;
    c.parts = {*f};
    c.total_size = f->size;
    c.quant = q;
    c.split = false;
    c.complete = true;
    out.push_back(std::move(c));
  }
  for (auto& [_, g] : splits) {
    GgufChoice c;
    c.quant = g.quant;
    c.split = true;
    c.complete = int(g.by_part.size()) == g.count;
    int expect = 1;
    for (auto& [part_no, rf] : g.by_part) {
      if (part_no != expect++) c.complete = false;
      c.total_size += rf.size;
      c.parts.push_back(rf);
    }
    c.file = c.parts.front();
    out.push_back(std::move(c));
  }
  std::sort(out.begin(), out.end(), [](const GgufChoice& a, const GgufChoice& b) {
    return a.total_size != b.total_size ? a.total_size < b.total_size : a.file.path < b.file.path;
  });
  return out;
}

const RepoFile* mtp_file(const Repo& r) {
  for (const RepoFile& f : r.files)
    if (f.path.starts_with("MTP/") && ascii_iequals_suffix(f.path, ".gguf")) return &f;
  for (const RepoFile& f : r.files)
    if (mtp_gguf_name(f.path)) return &f;
  return nullptr;
}

const RepoFile* mmproj_file(const Repo& r) {
  auto rank = [](const std::string& path) -> int {
    if (!mmproj_gguf_name(path)) return -1;
    const std::string base = detail::lower(detail::base_name(path));
    if (base.find("bf16") != std::string::npos) return 5;
    if (base.find("f16") != std::string::npos || base.find("fp16") != std::string::npos) return 4;
    if (base.find("f32") != std::string::npos || base.find("fp32") != std::string::npos) return 3;
    if (base.find("q8_0") != std::string::npos || base.find("q8") != std::string::npos) return 2;
    return 1;
  };
  const RepoFile* best = nullptr;
  int best_rank = -1;
  for (const RepoFile& f : r.files) {
    const int k = rank(f.path);
    if (k < 0) continue;
    if (k > best_rank || (k == best_rank && best && f.path.size() < best->path.size())) {
      best = &f;
      best_rank = k;
    }
  }
  return best;
}

namespace {

// A repository's paths by the name a case-insensitive file system gives them (detail::fs_key): its files', and the
// ones the Hub listed beside another of the same name (Repo::aliased, read from the cache offline, where a snapshot
// holds one of them at most).  Built once a repository, every file looked up in it.
using Names = std::map<std::string, std::vector<std::string>>;
Names names_of(const Repo& r) {
  Names n;
  std::set<std::string> seen;  // each path once, however many share its key
  for (const RepoFile& f : r.files)
    if (seen.insert(f.path).second) n[detail::fs_key(f.path)].push_back(f.path);
  for (const std::string& p : r.aliased)
    if (seen.insert(p).second) n[detail::fs_key(p)].push_back(p);
  return n;
}

// Why a .flyx file is no tier (empty: it is one): in a directory, named as no name can be (flyx_tier_path), or beside
// a path a case-insensitive file system names as it, which the cache would keep one of for both, so neither is served.
std::string no_tier_why(const Names& names, const std::string& path) {
  if (path.find('/') != std::string::npos) return "in a directory";
  if (!flyx_tier_path(path)) return "a name no name can take";
  if (const auto same = names.find(detail::fs_key(path)); same != names.end())
    for (const std::string& other : same->second)
      if (other != path) return "beside " + other + ", the same name on a case-insensitive file system";
  return "";
}

// The tiers of r (flyx_tiers' order), given its names.
std::vector<FlyxTier> tiers_of(const Repo& r, const Names& names) {
  std::vector<FlyxTier> out;
  if (!gguf_choices(r).empty() || holds_checkpoint(r)) return out;  // select() reads those, not these
  std::map<std::string, int> carried;
  for (const RepoFile& f : r.files)
    if (ascii_iequals_suffix(f.path, ".flyx") && no_tier_why(names, f.path).empty())
      out.push_back({f, quant_in_name(f.path), ""}), ++carried[detail::lower(out.back().quant)];
  // By its quantization when no other tier carries it and a name can take it as one: not a GGUF's file name, nor the
  // name of a file at the top (select() reads a name as a file's before a quantization, and refuses one no name
  // loads); else by its file name.
  for (FlyxTier& t : out) {
    const std::string q = detail::lower(t.quant);
    const auto same = names.find(detail::fs_key(t.quant));
    t.selector = !q.empty() && carried[q] == 1 && detail::valid_word(t.quant) && !q.ends_with(".gguf") &&
                         same == names.end()
                     ? t.quant
                     : t.file.path;
  }
  return out;
}

// Every .flyx file of r, a line each: a tier by its selector, any other by its path and why no name loads it.
std::string listing_of(const Repo& r, const std::string& rev, const Names& names, const std::vector<FlyxTier>& tiers) {
  std::map<std::string, std::string> selector;
  for (const FlyxTier& t : tiers) selector[t.file.path] = t.selector;
  std::string s;
  for (const RepoFile& f : r.files) {
    if (!ascii_iequals_suffix(f.path, ".flyx")) continue;
    const auto t = selector.find(f.path);
    s += "\n  " + (t != selector.end() ? r.id + ":" + t->second + rev : f.path) + "  (" + format_gb(f.size) +
         (t != selector.end() ? ")" : "; no name loads it: " + no_tier_why(names, f.path) + ")");
  }
  return s;
}

// Whether quantization `q` ends with the tag `want` ("IQ3_XXS" in UD-IQ3_XXS).
bool ends_with_tag(const std::string& q, const std::string& want) {
  return q.size() > want.size() && q.ends_with(want) && kSep.find(q[q.size() - want.size() - 1]) != std::string::npos;
}

bool top_flyx(const std::string& path) {
  return path.find('/') == std::string::npos && ascii_iequals_suffix(path, ".flyx");
}

// The files a name loads of a repository: a GGUF (its parts), a drafter's config and safetensors, or a .flyx file.
class Selection {
 public:
  Selection(const Repo& r, const Name& name, std::vector<RepoFile>* files, std::string* err)
      : r_(r), name_(name), files_(files), err_(err), choices_(gguf_choices(r)) {
    if (!name.revision.empty() && name.revision != "main") rev_ = "@" + name.revision;
  }

  bool run() {
    files_->clear();
    // A repository of .flyx files alone (flyx pack's, a quantization each) has its quantizations chosen among those; a
    // GGUF named by its file name (a projector beside them) is still found.
    const bool flyx_only = choices_.empty() && std::any_of(r_.files.begin(), r_.files.end(), [](const RepoFile& f) {
      return ascii_iequals_suffix(f.path, ".flyx");
    });
    if (!name_.quant.empty() && (!flyx_only || ascii_iequals_suffix(name_.quant, ".gguf"))) return named_gguf();
    if (choices_.size() == 1) return take(choices_[0], choices_[0].quant);
    if (choices_.size() > 1)
      return refuse(r_.id + " holds several models: name one (" + r_.id + ":QUANT" + rev_ + "):" + ggufs_held());
    return holds_checkpoint(r_) ? drafter() : flyx_file();
  }

 private:
  bool refuse(std::string why) {
    *err_ = std::move(why);
    return false;
  }
  bool take(std::vector<RepoFile> files) {
    *files_ = std::move(files);
    return true;
  }
  bool take(const GgufChoice& c, const std::string& called) {
    if (c.complete) return take(c.parts);
    return refuse(r_.id + ":" + called + " is an incomplete split GGUF (" + std::to_string(c.parts.size()) +
                  " parts found)");
  }

  std::string ggufs_held() const {
    std::string s;
    for (const GgufChoice& c : choices_) {
      std::string note;
      if (c.split) note = c.complete ? ", " + std::to_string(c.parts.size()) + " parts" : ", split: incomplete";
      s += "\n  " + r_.id + ":" + c.quant + rev_ + "  (" + format_gb(c.total_size) + note + ")";
    }
    return s;
  }

  bool named_gguf() {
    const std::string want = detail::lower(name_.quant);
    if (const GgufChoice* const c = gguf_of(want)) return take(*c, c->quant);
    if (want.ends_with(".gguf"))
      if (const RepoFile* const file = file_called(want))  // all its parts, as by a quantization; a companion's too
        for (const GgufChoice& c : gguf_choices(r_, /*include_companions=*/true))
          for (const RepoFile& part : c.parts)
            if (part.path == file->path) return take(c, name_.quant);
    return refuse(r_.id + " has no GGUF file for \"" + name_.quant + "\"; it has:" + ggufs_held());
  }
  // By its quantization, else the shortest one that ends with the tag.
  const GgufChoice* gguf_of(const std::string& want) const {
    const GgufChoice* pick = nullptr;
    for (const GgufChoice& c : choices_)
      if (detail::lower(c.quant) == want) pick = &c;
    if (pick) return pick;
    for (const GgufChoice& c : choices_)
      if (ends_with_tag(detail::lower(c.quant), want) && (!pick || c.quant.size() < pick->quant.size())) pick = &c;
    return pick;
  }
  // By its path, else by its file name in any directory.
  const RepoFile* file_called(const std::string& want) const {
    for (const RepoFile& f : r_.files)
      if (detail::lower(f.path) == want) return &f;
    for (const RepoFile& f : r_.files)
      if (detail::lower(detail::base_name(f.path)) == want) return &f;
    return nullptr;
  }

  // The config and the safetensors at the top of a drafter's checkpoint.
  bool drafter() {
    if (!is_drafter(r_))
      return refuse(r_.id + " is a transformers checkpoint (" +
                    (r_.architectures.empty() ? std::string("its config names no architecture") : r_.architectures[0]) +
                    "): flyx reads GGUF files (a GGUF repository of it, org/name-GGUF:QUANT) and block drafters "
                    "(DFlash2, DSpark, DSpine, EAGLE-4)");
    std::vector<RepoFile> files;
    for (const RepoFile& f : r_.files)
      if (f.path == "config.json") files = {f};
    for (const RepoFile& f : r_.files)
      if (f.path.find('/') == std::string::npos &&
          (f.path.ends_with(".safetensors") || f.path.ends_with(".safetensors.index.json")))
        files.push_back(f);
    return take(std::move(files));
  }

  // .flyx files at the top of the repository, a quantization each (flyx pack's): chosen by the quantization their
  // names carry, as GGUFs are, one file at each step or the name is ambiguous. Files in directories, names no name
  // can take and names a case-insensitive file system gives another path too are no tiers (no_tier_why).  A
  // repository with no tier serves its one .flyx file to a name without a quantization, and nothing else.
  bool flyx_file() {
    const Names names = names_of(r_);
    const std::vector<FlyxTier> tiers = tiers_of(r_, names);
    const std::string held = listing_of(r_, rev_, names, tiers);  // every .flyx file, how it loads
    if (held.empty())
      return refuse(r_.id + ": no model flyx reads there (a GGUF file, a drafter's config.json and safetensors, a "
                            ".flyx file)");
    if (!name_.quant.empty()) return flyx_tier(names, tiers, held);
    if (tiers.size() == 1) return take({tiers[0].file});
    if (!tiers.empty())
      return refuse(r_.id + " holds several .flyx files: name one (" + r_.id + ":QUANT" + rev_ + "):" + held);
    if (const RepoFile* const lone = lone_flyx(names)) return take({*lone});
    return refuse(r_.id + " holds several .flyx files, and no name loads one:" + held);
  }
  // The repository's one .flyx file, where no other path (one the cache does not hold included: Repo::aliased) is a
  // .flyx file's.
  const RepoFile* lone_flyx(const Names& names) const {
    size_t paths = 0;
    for (const auto& [key, same] : names)
      if (key.ends_with(".flyx")) paths += same.size();
    const auto is_flyx = [](const RepoFile& f) { return ascii_iequals_suffix(f.path, ".flyx"); };
    const auto file = std::find_if(r_.files.begin(), r_.files.end(), is_flyx);
    return paths == 1 && file != r_.files.end() ? &*file : nullptr;
  }

  // By its file name, else its quantization, else a tag its quantization ends with.
  bool flyx_tier(const Names& names, const std::vector<FlyxTier>& tiers, const std::string& held) {
    const std::string asked = r_.id + ":" + name_.quant, want = detail::lower(name_.quant);
    if (const std::string path = unloadable_flyx(names); !path.empty())
      return refuse(asked + " is " + path + ", which no name loads: " + no_tier_why(names, path) + "; it has:" + held);
    const auto matching = [&](auto matches) {
      std::vector<const FlyxTier*> m;
      for (const FlyxTier& t : tiers)
        if (matches(t)) m.push_back(&t);
      return m;
    };
    auto pick = matching([&](const FlyxTier& t) { return detail::lower(t.file.path) == want; });
    if (pick.empty()) pick = matching([&](const FlyxTier& t) { return detail::lower(t.quant) == want; });
    if (pick.empty()) pick = matching([&](const FlyxTier& t) { return ends_with_tag(detail::lower(t.quant), want); });
    if (pick.empty())
      return refuse(r_.id + " has no .flyx file for \"" + name_.quant + "\"" + (tiers.empty() ? " a name loads" : "") +
                    "; it has:" + held);
    if (pick.size() == 1) return take({pick[0]->file});
    std::string which;
    for (const FlyxTier* t : pick) which += "\n  " + r_.id + ":" + t->file.path + rev_;
    return refuse(asked + " names several .flyx files: name one by its file name:" + which);
  }
  // The file at the top the name is, where no name loads it (one beside another of the same name on a case-insensitive
  // file system, say): refused as that, not read as another's quantization.  The path as asked, else any.
  std::string unloadable_flyx(const Names& names) const {
    const auto same = names.find(detail::fs_key(name_.quant));
    if (same == names.end()) return "";
    const std::vector<std::string>& paths = same->second;
    auto at = std::find(paths.begin(), paths.end(), name_.quant);
    if (at == paths.end() || !top_flyx(*at)) at = std::find_if(paths.begin(), paths.end(), top_flyx);
    return at == paths.end() || no_tier_why(names, *at).empty() ? "" : *at;
  }

  const Repo& r_;
  const Name& name_;
  std::vector<RepoFile>* files_;
  std::string* err_;
  const std::vector<GgufChoice> choices_;
  std::string rev_;  // the revision asked for, kept in the names a refusal lists (flyx serve's model list does too)
};

}  // namespace

bool select(const Repo& r, const Name& name, std::vector<RepoFile>* files, std::string* err) {
  return Selection(r, name, files, err).run();
}

bool is_aliased(const Repo& r, const std::string& path) {
  const std::string key = detail::fs_key(path);
  std::set<std::string> named;  // the paths of that name
  for (const RepoFile& f : r.files)
    if (detail::fs_key(f.path) == key) named.insert(f.path);
  for (const std::string& p : r.aliased)
    if (detail::fs_key(p) == key) named.insert(p);
  return named.size() > 1;
}

bool flyx_tier_path(const std::string& path) {
  return path.find('/') == std::string::npos && ascii_iequals_suffix(path, ".flyx") && detail::valid_word(path);
}

std::vector<FlyxTier> flyx_tiers(const Repo& r) { return tiers_of(r, names_of(r)); }

std::string flyx_listing(const Repo& r, const std::string& rev) {
  const Names names = names_of(r);
  return listing_of(r, rev, names, tiers_of(r, names));
}

bool is_drafter(const Repo& r) { return !drafter_kind(r).empty(); }

bool holds_checkpoint(const Repo& r) {
  const auto has = [&](auto is) { return std::any_of(r.files.begin(), r.files.end(), is); };
  return has([](const RepoFile& f) { return f.path == "config.json"; }) && has([](const RepoFile& f) {
           return f.path.find('/') == std::string::npos && f.path.ends_with(".safetensors");
         });
}

std::string format_gb(uint64_t n) {
  char s[32];
  std::snprintf(s, sizeof s, "%.1f GB", double(n) / 1e9);
  return s;
}

std::string drafter_kind(const Repo& r) { return drafter_kind_of(r.architectures); }

bool parse_adapter_name(const std::string& s, Name* out) {
  // The folder between ':' and '@' (a path, which parse_name would refuse), the rest a name without one.
  const size_t colon = s.find(':', s.find("://") == std::string::npos ? 0 : s.find("://") + 3);
  if (colon == std::string::npos) return parse_name(s, out);
  const size_t at = s.find('@', colon);
  const std::string folder = s.substr(colon + 1, at == std::string::npos ? std::string::npos : at - colon - 1);
  if (folder.empty() || folder.size() > 400 || !detail::safe_path(folder)) return false;
  for (size_t start = 0; start <= folder.size();) {
    const size_t end = std::min(folder.find('/', start), folder.size());
    if (!detail::valid_word(folder.substr(start, end - start))) return false;
    start = end + 1;
  }
  Name n;
  if (!parse_name(s.substr(0, colon) + (at == std::string::npos ? "" : s.substr(at)), &n) || !n.quant.empty())
    return false;
  n.quant = folder;
  *out = n;
  return true;
}

std::vector<AdapterFolder> adapter_folders(const std::string& repo, const std::vector<RepoFile>& files) {
  constexpr std::string_view kConfig = "adapter_config.json";
  std::map<std::string, const RepoFile*> by_path;
  for (const RepoFile& f : files) by_path[f.path] = &f;
  std::vector<AdapterFolder> out;
  for (const RepoFile& f : files) {
    const std::string_view p = f.path;
    if (p != kConfig && !(p.size() > kConfig.size() && p.ends_with(kConfig) && p[p.size() - kConfig.size() - 1] == '/'))
      continue;
    AdapterFolder a;
    a.folder = p == kConfig ? "" : std::string(p.substr(0, p.size() - kConfig.size() - 1));
    a.name = repo + (a.folder.empty() ? "" : ":" + a.folder);
    a.config = &f;
    const std::string in = a.folder.empty() ? "" : a.folder + "/";
    if (const auto w = by_path.find(in + "adapter_model.safetensors"); w != by_path.end()) a.weights = w->second;
    a.pickle = by_path.count(in + "adapter_model.bin") > 0;
    out.push_back(std::move(a));
  }
  return out;
}

}  // namespace flyx::hub
