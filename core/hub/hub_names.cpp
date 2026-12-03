// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Hub name parsing, quantization extraction, file selection, and shared string/path validation helpers.
#include "core/hub/hub_internal.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <set>
#include <string_view>
#include <tuple>

#include "core/modelfile/modelfile.h"

namespace flyx::hub {

namespace detail {

std::string lower(std::string s) {
  for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::string fs_key(const std::string& path) {
  std::string key;
  size_t start = 0;
  while (true) {
    const size_t end = std::min(path.find('/', start), path.size());
    size_t keep = end;
    while (keep > start && (path[keep - 1] == ' ' || path[keep - 1] == '.')) --keep;
    key += lower(path.substr(start, keep - start));
    if (end == path.size()) return key;
    key += '/';
    start = end + 1;
  }
}

std::vector<std::string> aliased_paths(const std::vector<RepoFile>& files) {
  std::map<std::string, int> count;
  for (const RepoFile& f : files) ++count[fs_key(f.path)];
  std::vector<std::string> out;
  for (const RepoFile& f : files)
    if (count[fs_key(f.path)] > 1) out.push_back(f.path);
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

std::string url_path(const std::string& p) {
  static const char* hex = "0123456789ABCDEF";
  std::string out;
  for (unsigned char c : p) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || c == '/') out += char(c);
    else out += '%', out += hex[c >> 4], out += hex[c & 15];
  }
  return out;
}

std::string url_query(const std::string& s) {
  static const char* hex = "0123456789ABCDEF";
  std::string out;
  for (unsigned char c : s) {
    if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') out += char(c);
    else out += '%', out += hex[c >> 4], out += hex[c & 15];
  }
  return out;
}

std::string url_decode(const std::string& s) {
  auto hex_val = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '%' && i + 2 < s.size()) {
      const int hi = hex_val(s[i + 1]), lo = hex_val(s[i + 2]);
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

std::string format_gb(uint64_t n) {
  char s[32];
  std::snprintf(s, sizeof s, "%.1f GB", double(n) / 1e9);
  return s;
}

}  // namespace detail

namespace {

constexpr std::string_view kSep = "-._";

// Whether a quantization's name starts at s ("Q4_K_M", "IQ3_XXS", "UD-Q4_K_XL", "BF16", ...), any case.
bool quant_word(std::string_view s) {
  const std::string w = detail::lower(std::string(s));
  if (w.empty()) return false;
  auto digit = [&](size_t i) { return i < w.size() && std::isdigit(static_cast<unsigned char>(w[i])); };
  if (w.starts_with("ud-")) return quant_word(s.substr(3));
  if ((w[0] == 'q' && digit(1)) || (w.starts_with("iq") && digit(2)) || (w.starts_with("tq") && digit(2))) return true;
  for (const std::string_view f : {"bf16", "f16", "f32", "fp16", "fp8", "mxfp4", "nvfp4"})
    if (w == f || (w.starts_with(f) && kSep.find(w[f.size()]) != std::string_view::npos)) return true;
  return false;
}

bool parse_split(const std::string& path, SplitGguf* out) {
  if (path.size() < 18) return false;
  const std::string ext = path.substr(path.size() - 5);
  if (detail::lower(ext) != ".gguf") return false;
  const std::string stem = path.substr(0, path.size() - 5);
  const size_t slash = stem.find_last_of("/\\");
  const size_t base_start = slash == std::string::npos ? 0 : slash + 1;
  const size_t of = stem.rfind("-of-");
  if (of == std::string::npos || of <= base_start) return false;
  const size_t count_start = of + 4;
  const size_t digits = stem.size() - count_start;
  if (digits < 5 || digits > 9 || of < base_start + digits + 1 || stem[of - digits - 1] != '-') return false;
  auto digits_val = [&](size_t from, int* v) {
    int n = 0;
    for (size_t i = 0; i < digits; ++i) {
      const char c = stem[from + i];
      if (c < '0' || c > '9') return false;
      n = n * 10 + (c - '0');
    }
    *v = n;
    return true;
  };
  int part = 0, count = 0;
  if (!digits_val(of - digits, &part) || !digits_val(count_start, &count)) return false;
  if (count < 2 || part < 1 || part > count) return false;
  if (out) {
    out->prefix = stem.substr(0, of - digits - 1);
    out->ext = ext;
    out->part = part;
    out->count = count;
    out->digits = int(digits);
  }
  return true;
}

std::string strip_model_stem(const std::string& path) {
  SplitGguf sp;
  if (parse_split(path, &sp)) return detail::base_name(sp.prefix);
  std::string stem = detail::base_name(path);
  const std::string low = detail::lower(stem);
  if (low.ends_with(".gguf") || low.ends_with(".flyx")) stem.resize(stem.size() - 5);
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

bool parse_split_gguf_name(const std::string& path, SplitGguf* out) { return parse_split(path, out); }

bool split_gguf_name(const std::string& file_name) { return parse_split(file_name, nullptr); }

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
    if (parse_split(f->path, &sp)) {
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
    if (f.path.starts_with("MTP/") && detail::lower(f.path).ends_with(".gguf")) return &f;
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

std::vector<CompanionFile> companion_files(const Repo& r) {
  const RepoFile* def_mtp = mtp_file(r);
  const RepoFile* def_mm = mmproj_file(r);
  std::vector<RepoFile> drafters;
  for (const auto& c : gguf_choices(r, /*include_companions=*/true))
    if (c.complete && dspark_gguf_name(c.file.path)) drafters.push_back({c.file.path, c.total_size, "", ""});
  const auto ranked = ranked_dspark_paths(drafters);
  std::vector<CompanionFile> out;
  for (const RepoFile& f : r.files) {
    if (mtp_gguf_name(f.path)) {
      out.push_back({f, "mtp", def_mtp && def_mtp->path == f.path});
    } else if (dspark_gguf_name(f.path)) {
      SplitGguf sp;
      if (parse_split(f.path, &sp) && sp.part != 1) continue;
      out.push_back({f, "dspark", !ranked.empty() && f.path == ranked.front()});
    } else if (mmproj_gguf_name(f.path)) {
      out.push_back({f, "mmproj", def_mm && def_mm->path == f.path});
    }
  }
  auto order = [](const std::string& k) { return k == "mmproj" ? 1 : 0; };
  std::sort(out.begin(), out.end(), [&](const CompanionFile& a, const CompanionFile& b) {
    if (order(a.kind) != order(b.kind)) return order(a.kind) < order(b.kind);
    if (a.is_default != b.is_default) return a.is_default > b.is_default;
    return a.file.path < b.file.path;
  });
  return out;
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
  if (!gguf_choices(r).empty()) return out;  // select() reads the GGUFs, not these
  bool config = false, safetensors = false;  // nor these beside a drafter's or a transformers checkpoint's files
  for (const RepoFile& f : r.files) {
    config = config || f.path == "config.json";
    safetensors = safetensors || (f.path.find('/') == std::string::npos && f.path.ends_with(".safetensors"));
  }
  if (config && safetensors) return out;
  std::map<std::string, int> carried;
  for (const RepoFile& f : r.files)
    if (detail::lower(f.path).ends_with(".flyx") && no_tier_why(names, f.path).empty())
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
    if (!detail::lower(f.path).ends_with(".flyx")) continue;
    const auto t = selector.find(f.path);
    s += "\n  " + (t != selector.end() ? r.id + ":" + t->second + rev : f.path) + "  (" + detail::format_gb(f.size) +
         (t != selector.end() ? ")" : "; no name loads it: " + no_tier_why(names, f.path) + ")");
  }
  return s;
}

}  // namespace

bool select(const Repo& r, const Name& name, std::vector<RepoFile>* files, std::string* err) {
  files->clear();
  const std::vector<GgufChoice> choices = gguf_choices(r);
  // The names a refusal lists keep the revision asked for (flyx serve's model list writes them so too).
  const std::string rev = name.revision.empty() || name.revision == "main" ? "" : "@" + name.revision;
  auto listing = [&] {
    std::string s;
    for (const GgufChoice& c : choices) {
      std::string note;
      if (c.split) note = c.complete ? ", " + std::to_string(c.parts.size()) + " parts" : ", split: incomplete";
      s += "\n  " + r.id + ":" + c.quant + rev + "  (" + detail::format_gb(c.total_size) + note + ")";
    }
    return s;
  };
  // A repository of .flyx files alone (flyx pack's, a quantization each) has its quantizations chosen below; a GGUF
  // named by its file name (a projector beside them) is still found here.
  const bool flyx_only = choices.empty() && std::any_of(r.files.begin(), r.files.end(), [](const RepoFile& f) {
    return detail::lower(f.path).ends_with(".flyx");
  });
  if (!name.quant.empty() && (!flyx_only || detail::lower(name.quant).ends_with(".gguf"))) {
    const std::string want = detail::lower(name.quant);
    const GgufChoice* pick = nullptr;
    for (const GgufChoice& c : choices)
      if (detail::lower(c.quant) == want) pick = &c;
    if (!pick)  // a tag the name ends with: "IQ3_XXS" for a lone UD-IQ3_XXS
      for (const GgufChoice& c : choices) {
        const std::string q = detail::lower(c.quant);
        if (q.ends_with(want) &&
            (q.size() == want.size() || kSep.find(q[q.size() - want.size() - 1]) != std::string_view::npos) &&
            (!pick || c.quant.size() < pick->quant.size()))
          pick = &c;
      }
    if (!pick) {
      if (want.ends_with(".gguf")) {
        // An explicit filename selects the same complete group as a quantization, including a split companion.
        const RepoFile* named = nullptr;
        for (const auto& file : r.files) {
          if (detail::lower(file.path) == want) {
            named = &file;
            break;
          }
          if (!named && detail::lower(detail::base_name(file.path)) == want) named = &file;
        }
        if (named)
          for (const auto& g : gguf_choices(r, /*include_companions=*/true))
            for (const auto& part : g.parts)
              if (part.path == named->path) {
                if (!g.complete) return *err = r.id + ":" + name.quant + " is an incomplete split GGUF", false;
                *files = g.parts;
                return true;
              }
      }
      return *err = r.id + " has no GGUF file for \"" + name.quant + "\"; it has:" + listing(), false;
    }
    if (pick->split && !pick->complete)
      return *err = r.id + ":" + pick->quant + " is an incomplete split GGUF (" + std::to_string(pick->parts.size()) +
                    " parts found)", false;
    *files = pick->parts;
    return true;
  }
  if (choices.size() == 1 && choices[0].complete) {
    *files = choices[0].parts;
    return true;
  }
  if (choices.size() == 1 && choices[0].split && !choices[0].complete)
    return *err = r.id + ":" + choices[0].quant + " is an incomplete split GGUF (" +
                  std::to_string(choices[0].parts.size()) + " parts found)", false;
  if (choices.size() > 1)
    return *err = r.id + " holds several models: name one (" + r.id + ":QUANT" + rev + "):" + listing(), false;
  // No GGUF: a drafter's config and safetensors, or a .flyx file.
  bool safetensors = false;
  const RepoFile* config = nullptr;
  std::vector<const RepoFile*> flyx;
  for (const RepoFile& f : r.files) {
    if (f.path == "config.json") config = &f;
    if (f.path.find('/') == std::string::npos &&
        (f.path.ends_with(".safetensors") || f.path.ends_with(".safetensors.index.json"))) {
      files->push_back(f);
      safetensors = safetensors || f.path.ends_with(".safetensors");
    }
    if (detail::lower(f.path).ends_with(".flyx")) flyx.push_back(&f);
  }
  if (safetensors && config && is_drafter(r)) {
    files->insert(files->begin(), *config);
    return true;
  }
  if (safetensors && config)
    return *err = r.id + " is a transformers checkpoint (" +
                  (r.architectures.empty() ? std::string("its config names no architecture") : r.architectures[0]) +
                  "): flyx reads GGUF files (a GGUF repository of it, org/name-GGUF:QUANT) and block drafters "
                  "(DFlash2, DSpark, DSpine, EAGLE-4)",
           false;
  files->clear();
  // .flyx files at the top of the repository, a quantization each (flyx pack's): chosen by the quantization their
  // names carry, as GGUFs are, one file at each step or the name is ambiguous. Files in directories, names no name
  // can take and names a case-insensitive file system gives another path too are no tiers (no_tier_why).  A
  // repository with no tier serves its one .flyx file to a name without a quantization, when no other path (one the
  // cache does not hold included: Repo::aliased) is that name on such a file system; and nothing else.
  const Names names = names_of(r);
  std::vector<const RepoFile*> tiers;
  for (const RepoFile* f : flyx)
    if (no_tier_why(names, f->path).empty()) tiers.push_back(f);
  size_t flyx_paths = 0;  // the repository's, the cache's alone and the ones it does not hold
  for (const auto& [key, same] : names)
    if (key.ends_with(".flyx")) flyx_paths += same.size();
  const bool lone = tiers.empty() && flyx.size() == 1 && flyx_paths == 1;
  const std::vector<const RepoFile*>& unnamed = lone ? flyx : tiers;  // what a name without one picks from
  const std::string flyx_files = listing_of(r, rev, names, tiers_of(r, names));  // every .flyx file, how it loads
  if (!name.quant.empty() && !flyx.empty()) {
    const std::string want = detail::lower(name.quant);
    // A file at the top named so that no name loads (beside one of the same name on a case-insensitive file system,
    // say): refused as that, not read as another's quantization.
    if (const auto same = names.find(detail::fs_key(name.quant)); same != names.end()) {
      const auto top_flyx = [](const std::string& p) {
        return p.find('/') == std::string::npos && detail::lower(p).ends_with(".flyx");
      };
      auto at = std::find(same->second.begin(), same->second.end(), name.quant);  // the name as asked, else any
      if (at == same->second.end() || !top_flyx(*at))
        at = std::find_if(same->second.begin(), same->second.end(), top_flyx);
      if (at != same->second.end())
        if (const std::string why = no_tier_why(names, *at); !why.empty())
          return *err = r.id + ":" + name.quant + " is " + *at + ", which no name loads: " + why + "; it has:" +
                        flyx_files,
                 false;
    }
    // The files a step matches: its file name, else its quantization, else a tag its quantization ends with
    // ("IQ3_XXS" for a lone UD-IQ3_XXS).
    auto matching = [&](auto matches) {
      std::vector<const RepoFile*> m;
      for (const RepoFile* f : tiers)
        if (matches(detail::lower(f->path), detail::lower(quant_in_name(f->path)))) m.push_back(f);
      return m;
    };
    auto pick = matching([&](const std::string& path, const std::string&) { return path == want; });
    if (pick.empty()) pick = matching([&](const std::string&, const std::string& q) { return q == want; });
    if (pick.empty())
      pick = matching([&](const std::string&, const std::string& q) {
        return q.size() > want.size() && q.ends_with(want) &&
               kSep.find(q[q.size() - want.size() - 1]) != std::string_view::npos;
      });
    if (pick.empty())
      return *err = r.id + " has no .flyx file for \"" + name.quant + "\"" +
                    (tiers.empty() ? std::string(" a name loads") : std::string()) + "; it has:" + flyx_files,
             false;
    if (pick.size() > 1) {
      std::string which;
      for (const RepoFile* f : pick) which += "\n  " + r.id + ":" + f->path + rev;
      return *err = r.id + ":" + name.quant + " names several .flyx files: name one by its file name:" + which, false;
    }
    files->push_back(*pick[0]);
    return true;
  }
  if (unnamed.size() == 1) {
    files->push_back(*unnamed[0]);
    return true;
  }
  if (!tiers.empty())
    return *err = r.id + " holds several .flyx files: name one (" + r.id + ":QUANT" + rev + "):" + flyx_files, false;
  if (!flyx.empty())  // no tier, and more than one path of a .flyx name (a lone one is served above)
    return *err = r.id + " holds several .flyx files, and no name loads one:" + flyx_files, false;
  return *err = r.id + ": no model flyx reads there (a GGUF file, a drafter's config.json and safetensors, a .flyx file)",
         false;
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
  return path.find('/') == std::string::npos && detail::lower(path).ends_with(".flyx") && detail::valid_word(path);
}

std::vector<FlyxTier> flyx_tiers(const Repo& r) { return tiers_of(r, names_of(r)); }

std::string flyx_listing(const Repo& r, const std::string& rev) {
  const Names names = names_of(r);
  return listing_of(r, rev, names, tiers_of(r, names));
}

bool is_drafter(const Repo& r) { return !drafter_kind(r).empty(); }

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
