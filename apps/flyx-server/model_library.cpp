// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "apps/flyx-server/model_library.h"

#include <algorithm>
#include <filesystem>
#include <future>
#include <set>
#include <utility>

#include "apps/flyx-server/drafter_speeds.h"
#include "apps/flyx-server/table_parts.h"
#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/modelfile/readers.h"
#include "core/os/env.h"
#include "core/os/path.h"

namespace flyx::server {

namespace {

namespace fs = std::filesystem;

using os::from_path;
using os::to_path;

std::string file_name(const std::string& path) { return path.substr(path.rfind('/') + 1); }

// Where a load with default options would put a complete GGUF's `total` bytes on this machine (plan::fit_file, its
// table where the load keeps it: host memory or a disk mapping, not the GPU; "unknown" where a part not read decides
// it); null without a GPU reading.
ojson fit_json(uint64_t total, const TableBytes& table, const plan::FitRoom* room) {
  if (!room || !room->gpu) return nullptr;
  const plan::FileFit f = plan::fit_file({total, table.bytes, table.unread}, *room);
  return {{"kind", plan::fit_name(f.kind)}, {"gpu_bytes", f.gpu_bytes},
          {"host_bytes", f.host_bytes}, {"disk_bytes", f.disk_bytes}, {"gpu_room", room->gpu},
          {"host_room", room->host}, {"pinned_room", room->pinned == UINT64_MAX ? ojson(nullptr) : ojson(room->pinned)},
          {"past_pinned", f.past_pinned}};
}

// A GGUF's table and fit, as every list gives them.
void put_fit(ojson* entry, uint64_t size, const TableBytes& table, const plan::FitRoom* room) {
  (*entry)["table_size"] = table.bytes ? ojson(table.bytes) : ojson(nullptr);
  (*entry)["fit"] = fit_json(size, table, room);
}

// --- a model directory ---

// A model file of a directory, as the panel lists it: its path is the name that loads it.  A GGUF model's table and
// fit as GET /v1/hub/files gives a Hub file's (`room`: this machine's, null for none).
Listed dir_entry(const apps::LocalModel& m, const apps::PathAllowFn& allow, const plan::FitRoom* room) {
  Listed l;
  const bool gguf = m.kind == "gguf";
  l.json = {{"name", m.path}, {"kind", m.kind}, {"source", "dir"}, {"repo", nullptr}, {"quant", str_or_null(m.quant)},
            {"file", m.file}, {"path", m.path}, {"root", str_or_null(m.root)}, {"size", m.size},
            {"modified", apps::modified_unix(m.modified)}, {"revision", nullptr}, {"current", true},
            {"mtp", gguf && m.mtp_layers > 0 ? ojson("in-file") : ojson(nullptr)}};
  const GgufPeek header = gguf ? apps::gguf_header(m.path, allow) : GgufPeek{};
  if (m.kind == "gguf" || m.kind == "flyx") {  // what its file says it is and comes from
    const flyx::ModelOrigin o = gguf ? flyx::ModelOrigin{"", header.base_models} : flyx::model_origin(m.path, allow);
    l.json["known_drafters"] = known_drafters_json(m.path, apps::known_drafters(o.repo, o.base_models, false, allow));
  }
  if (gguf) {
    const TableBytes table =
        m.parts > 1 ? local_table_bytes(gguf_part_paths(m.path, m.parts), header.arch, allow) : TableBytes{};
    put_fit(&l.json, m.size, table, room);
    l.json["vision"] = apps::reads_vision(header.arch);  // a vision projector beside it is one a load takes
  }
  if (m.kind == "drafter" && !m.drafter_kind.empty()) l.json["drafter_kind"] = m.drafter_kind;
  if (m.kind == "drafter") l.json["drafter_mode"] = m.drafter_mode;  // what a load is told: its header's alone
  if (m.parts > 1) l.json["parts"] = m.parts;
  l.on_disk = {m.path};
  return l;
}

// Where to start looking from: the model directories, the home directory, on Windows the disks.
ojson start_dirs(const Server& s, const apps::PathAllowFn& allow) {
  ojson dirs = ojson::array();
  std::set<fs::path> seen;
  auto start = [&](const std::string& dir) {
    if (dir.empty() || (allow && !allow(dir))) return;
    std::error_code e2;
    const fs::path p = fs::weakly_canonical(to_path(apps::expand_user_path(dir)), e2);
    if (!e2 && fs::is_directory(p, e2) && seen.insert(p).second)
      dirs.push_back({{"name", from_path(p)}, {"path", from_path(p)}});
  };
  for (const std::string& d : s.models_dirs) start(d);
  start(os::home_dir());
#if defined(_WIN32)
  // the disks, where models often are
  for (char letter = 'C'; letter <= 'Z'; ++letter) start(std::string(1, letter) + ":\\");
#endif
  return dirs;
}

// The entry of a model file: none where it is not one.
ojson models_of_file(const fs::path& file, const apps::PathAllowFn& allow, const plan::FitRoom* room) {
  ojson models = ojson::array();
  // The file alone: the scan of its folder knows whether it is a model's (and a split model's parts as one: any of
  // them answers with it, as a load of any part reads them all).  Pre-authorize every sibling before inspection so
  // remote callers cannot trigger SMB lookups via sibling links.
  for (const apps::LocalModel& m : apps::scan_model_dirs({from_path(file.parent_path())}, 1, allow)) {
    const std::vector<std::string> files =
        m.kind == "gguf" && m.parts > 1 ? gguf_part_paths(m.path, m.parts) : std::vector<std::string>{m.path};
    if (std::any_of(files.begin(), files.end(), [&](const std::string& f) {
          std::error_code e2;
          return fs::equivalent(to_path(f), file, e2);
        }))
      models.push_back(dir_entry(m, allow, room).json);
  }
  return models;
}

// The folders in one, by name.
ojson folders_in(const fs::path& folder, const apps::PathAllowFn& allow) {
  constexpr size_t kMostFolders = 2000;
  std::error_code ec;
  std::vector<fs::path> subs;
  for (fs::directory_iterator it(folder, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end;
       it.increment(ec)) {
    const std::string name = from_path(it->path().filename());
    if (name.empty() || name[0] == '.' || name[0] == '$') continue;
    const std::string child = from_path(it->path());
    if (allow && !allow(child)) continue;
    std::error_code e2;
    if (!it->is_directory(e2)) continue;
    subs.push_back(it->path());
    if (subs.size() >= kMostFolders) break;
  }
  std::sort(subs.begin(), subs.end());
  ojson dirs = ojson::array();
  for (const fs::path& sub : subs) dirs.push_back({{"name", from_path(sub.filename())}, {"path", from_path(sub)}});
  return dirs;
}

// --- the Hugging Face cache ---

// The cache's snapshots as entries, in the order given: a file under one path of a repository once, its first
// snapshot's.
class CacheListing {
 public:
  CacheListing(const apps::PathAllowFn& allow, const plan::FitRoom* room) : allow_(allow), room_(room) {}

  void add(const hub::Cached& c) {
    hub::Repo r;
    r.id = c.repo, r.revision = c.current ? "main" : c.commit, r.commit = c.commit, r.files = c.files;
    r.architectures = c.architectures, r.aliased = c.aliased, r.from_cache = true;
    add_adapters(c);
    add_ggufs(c, r);
    add_tiers(c, r);
    add_by_name(c, r);
  }

  // The entries, each GGUF model with the companions a load finds beside it: its own snapshot's (another's is not
  // looked at).
  std::vector<Listed> take() {
    for (Listed& l : out_) {
      if (l.json["kind"] != "gguf") continue;
      const Snapshot at{l.repo, l.commit};
      if (l.json["mtp"].is_null() && with_mtp_.count(at)) l.json["mtp"] = "in-repo";
      if (l.vision && with_mmproj_.count(at)) l.json["mmproj"] = "in-repo";
      if (with_dflash2_.count(at)) l.json["dflash2"] = "in-repo";
    }
    return std::move(out_);
  }

 private:
  using Snapshot = std::pair<std::string, std::string>;  // (repository, commit)

  // One entry: what the panel shows of it, and by which name a load of refs/main's snapshot takes it.
  struct Entry {
    std::string name, kind{}, quant{}, file{}, disk{};
    uint64_t size = 0;
    int mtp_layers = 0;  // a GGUF model's own
    std::string drafter_kind{}, drafter_mode{};  // the mode: what a load is told, by the header or config alone
    fs::file_time_type modified{};
  };

  static std::string disk_of(const hub::Cached& c, const std::string& path) {
    return from_path((to_path(c.dir) / to_path(path)).make_preferred());
  }
  static fs::file_time_type modified_at(const std::string& disk) {
    std::error_code ec;
    return fs::last_write_time(to_path(disk), ec);
  }
  bool first(const hub::Cached& c, const std::string& path) { return seen_.insert({c.repo, path}).second; }

  Listed listed(const hub::Cached& c, const Entry& e) const {
    const std::string name = e.name + (c.current ? "" : "@" + c.commit);
    Listed l;
    l.repo = c.repo, l.commit = c.commit;
    l.json = {{"name", name}, {"kind", e.kind}, {"source", "hub"}, {"repo", c.repo}, {"quant", str_or_null(e.quant)},
              {"file", e.file}, {"path", e.disk}, {"size", e.size}, {"modified", apps::modified_unix(e.modified)},
              {"revision", c.commit}, {"current", c.current},
              {"mtp", e.kind == "gguf" && e.mtp_layers > 0 ? ojson("in-file") : ojson(nullptr)},
              {"mmproj", nullptr}, {"dflash2", nullptr}};
    if (e.kind == "drafter" && !e.drafter_kind.empty()) l.json["drafter_kind"] = e.drafter_kind;
    if (e.kind == "drafter") l.json["drafter_mode"] = e.drafter_mode;
    if (e.kind == "gguf" || e.kind == "flyx") {  // what its file says it comes from
      const std::vector<std::string> bases = e.kind == "gguf" ? apps::gguf_header(e.disk, allow_).base_models
                                                              : flyx::model_origin(e.disk, allow_).base_models;
      l.json["known_drafters"] = known_drafters_json(name, apps::known_drafters(c.repo, bases, false, allow_));
    }
    return l;
  }

  static void add_file(Listed* l, const hub::Cached& c, const std::string& path) {
    l->files.push_back(path);
    l->on_disk.push_back(disk_of(c, path));
  }

  // LoRA adapters (PEFT) with their weights here, by the name that fetches them (org/name, org/name:FOLDER).
  void add_adapters(const hub::Cached& c) {
    for (const hub::AdapterFolder& a : hub::adapter_folders(c.repo, c.files)) {
      if (!a.weights || !first(c, a.config->path)) continue;
      const std::string folder = file_name(a.folder);
      Entry e{a.name, "lora"};
      e.file = folder.empty() ? c.repo.substr(c.repo.find('/') + 1) : folder;
      e.disk = disk_of(c, a.folder), e.size = a.weights->size;
      e.modified = modified_at(disk_of(c, a.weights->path));
      Listed l = listed(c, e);
      for (const hub::RepoFile* f : {a.config, a.weights}) add_file(&l, c, f->path);
      out_.push_back(std::move(l));
    }
  }

  void add_ggufs(const hub::Cached& c, const hub::Repo& r) {
    for (const auto& item : apps::hub_ggufs(r, allow_)) {
      if (!item.cached || item.cls.kind.empty()) continue;
      const auto& g = item.choice;
      const auto& cls = item.cls;
      // A companion no name serves (apps::aliased) is none a load takes beside the model.  The file itself stays
      // listed, so that it can be deleted; a load of it by name is refused with fetch's reason.
      if (!apps::aliased(r, item)) {
        if (cls.kind == "mmproj") with_mmproj_.insert({c.repo, c.commit});
        if (cls.drafter_kind == "dflash2") with_dflash2_.insert({c.repo, c.commit});
        if (cls.drafter_kind == "mtp") with_mtp_.insert({c.repo, c.commit});
      }
      if (!first(c, g.file.path)) continue;
      Entry e{c.repo + ":" + item.selector, cls.kind, g.quant, file_name(g.file.path), item.disk, g.total_size};
      e.mtp_layers = cls.mtp_layers;
      e.drafter_kind = cls.drafter_kind, e.drafter_mode = item.header_drafter_kind();
      e.modified = item.modified;
      Listed l = listed(c, e);
      l.vision = apps::reads_vision(cls.arch);
      if (g.split) l.json["parts"] = int(g.parts.size());
      if (cls.kind == "gguf")  // as GET /v1/hub/files counts the same file, from the cache's copy
        put_fit(&l.json, g.total_size, split_table(r, g, cls.arch, allow_), room_);
      for (const hub::RepoFile& p : g.parts) add_file(&l, c, p.path);
      out_.push_back(std::move(l));
    }
  }

  // .flyx tiers (flyx pack's): each by its file name, org/name:FILE.flyx, which loads it whatever else the Hub holds
  // (the snapshot may hold only some of the repository's tiers, so its quantization alone may name several there).
  // A drafter's .flyx is listed as the drafter it is, as in a model directory.
  void add_tiers(const hub::Cached& c, const hub::Repo& r) {
    for (const hub::FlyxTier& t : hub::flyx_tiers(r)) {
      if (!first(c, t.file.path)) continue;
      const std::string disk = disk_of(c, t.file.path);
      const std::string drafter =
          flyx::holds_drafter_alone(disk, allow_) ? flyx::drafter_source_kind(disk, allow_) : "";
      Entry e{c.repo + ":" + t.file.path, drafter.empty() ? "flyx" : "drafter", t.quant, t.file.path, disk,
              t.file.size};
      e.drafter_kind = e.drafter_mode = drafter;
      e.modified = modified_at(disk);
      Listed l = listed(c, e);
      add_file(&l, c, t.file.path);
      out_.push_back(std::move(l));
    }
  }

  // What the repository's name alone loads: a drafter's config and safetensors, or a lone .flyx file in a directory.
  void add_by_name(const hub::Cached& c, const hub::Repo& r) {
    std::vector<hub::RepoFile> files;
    std::string ignored;
    if (!hub::select(r, {c.repo}, &files, &ignored) || hub::model_gguf_name(files[0].path) || !first(c, files[0].path))
      return;
    Entry e{c.repo};
    if (files[0].path == "config.json") {
      // its config's kind as --drafter names it ("dflash2", "dflash", "dspark", "dspine", "eagle4"; Gemma 4's
      // assistant "mtp")
      e.kind = "drafter", e.file = c.repo.substr(c.repo.find('/') + 1);
      e.disk = from_path(to_path(c.dir).make_preferred());
      e.drafter_kind = e.drafter_mode = flyx::drafter_source_kind(c.dir, allow_);
    } else {
      e.kind = "flyx", e.file = file_name(files[0].path), e.quant = hub::quant_in_name(e.file);
      e.disk = disk_of(c, files[0].path);
    }
    for (const hub::RepoFile& f : files) e.size += f.size;
    e.modified = modified_at(e.disk);
    Listed l = listed(c, e);
    for (const hub::RepoFile& f : files) add_file(&l, c, f.path);
    out_.push_back(std::move(l));
  }

  const apps::PathAllowFn& allow_;
  const plan::FitRoom* const room_;
  std::vector<Listed> out_;
  std::set<std::pair<std::string, std::string>> seen_;  // (repository, path)
  // The snapshots holding an MTP layer's file, a projector, a DFlash2 drafter.
  std::set<Snapshot> with_mtp_, with_mmproj_, with_dflash2_;
};

// --- a Hub repository ---

using Choices = std::vector<apps::HubGguf>;

std::string revision_suffix(const hub::Repo& r) {
  return !r.revision.empty() && r.revision != "main" ? "@" + r.revision : "";
}

// A repository's GGUFs a load can name.  A file no name loads is not offered: one a case-insensitive file system names
// as another of its paths (a fetch serves neither), and a companion its file name (what its name says after the colon)
// selects no other.
Choices loadable_ggufs(const hub::Repo& r, const apps::PathAllowFn& allow) {
  Choices choices = apps::hub_ggufs(r, allow);
  std::erase_if(choices, [&r](const apps::HubGguf& item) {
    if (apps::aliased(r, item)) return true;
    if (item.cls.kind.empty() || item.cls.kind == "gguf") return false;
    const std::string& path = item.choice.file.path;
    hub::Name name;
    std::vector<hub::RepoFile> files;
    std::string err;
    return !hub::parse_name(r.id + ":" + file_name(path), &name) || !hub::select(r, name, &files, &err) ||
           files.empty() || files.front().path != path;
  });
  return choices;
}

// The GGUFs' architecture: what the Hub says, else the first cached model's header.
std::string architecture_of(const hub::Repo& r, const Choices& choices) {
  if (!r.info.gguf_architecture.empty()) return r.info.gguf_architecture;
  for (const auto& item : choices)
    if (item.cls.kind == "gguf" && !item.cls.arch.empty()) return item.cls.arch;
  return "";
}

ojson model_rows(const hub::Repo& r, const Choices& choices, const std::string& arch, const apps::PathAllowFn& allow,
                 const plan::FitRoom* room) {
  // The table each split model keeps in a file of its own, its parts' headers read side by side (a range request
  // each): where the load keeps it (host memory or a disk mapping, not the GPU) decides whether the model fits.
  std::vector<std::future<TableBytes>> tables(choices.size());
  for (size_t i = 0; i < choices.size(); ++i)
    if (choices[i].cls.kind == "gguf" && choices[i].choice.parts.size() > 1)
      tables[i] = std::async(std::launch::async, split_table, std::cref(r), std::cref(choices[i].choice),
                             std::cref(arch), std::cref(allow));
  ojson rows = ojson::array();
  for (size_t i = 0; i < choices.size(); ++i) {
    const auto& item = choices[i];
    const auto& c = item.choice;
    if (item.cls.kind != "gguf") continue;
    rows.push_back({{"name", r.id + ":" + item.selector + revision_suffix(r)}, {"quant", c.quant},
                    {"size", c.total_size}, {"split", c.split}, {"parts", int(c.parts.size())},
                    {"complete", c.complete}, {"cached", item.cached},
                    {"disk", item.cached ? ojson(item.disk) : ojson(nullptr)}});
    const TableBytes table = tables[i].valid() ? tables[i].get() : TableBytes{};
    put_fit(&rows.back(), c.total_size, table, c.complete ? room : nullptr);
  }
  return rows;
}

// The files a load takes beside a model.
struct Companions {
  ojson rows = ojson::array();
  ojson mtp = nullptr, mmproj = nullptr;  // the one a load takes unasked
  bool block_drafter = false;             // a drafter of its own architecture (DFlash2, DSpark) among them
};

// `vision`: whether this build reads a projector for the architecture; none is offered otherwise (Inkling-2).
Companions companions_of(const hub::Repo& r, const Choices& choices, bool vision) {
  const auto* const mtp = apps::preferred_companion(choices, "mtp");
  const auto* const mmproj = vision ? apps::preferred_companion(choices, "mmproj") : nullptr;
  const auto* const dspark = apps::preferred_companion(choices, "dspark");
  Companions out;
  bool dflash2 = false;
  for (const auto& item : choices) {
    const auto& c = item.choice;
    const std::string &kind = item.cls.kind, &drafter = item.cls.drafter_kind;
    if (kind.empty() || kind == "gguf" || (kind == "mmproj" && !vision) || !c.complete) continue;
    const bool first_dflash2 = drafter == "dflash2" && !dflash2;
    dflash2 = dflash2 || first_dflash2;
    if (kind == "drafter" && drafter != "mtp") out.block_drafter = true;
    const std::string& path = c.file.path;
    out.rows.push_back({{"name", r.id + ":" + file_name(path) + revision_suffix(r)}, {"path", path},
                        {"file", file_name(path)}, {"kind", drafter.empty() ? kind : drafter},
                        // The kind a load may be told: as the cached file's header says it, else none here
                        // (GET /v1/hub/drafter reads an uncached file's first bytes, the dashboard asking it
                        // before a load); "kind" above may come from the file's name, for the list alone.
                        {"drafter_kind", item.header_drafter_kind()}, {"size", c.total_size}, {"cached", item.cached},
                        {"default", &item == mtp || &item == mmproj || &item == dspark || first_dflash2}});
    if (&item == mtp || &item == mmproj)
      (&item == mtp ? out.mtp : out.mmproj) = {{"path", path}, {"size", c.total_size}, {"cached", item.cached}};
  }
  return out;
}

// A repository of .flyx tiers (flyx pack's), each by the name that loads it; cached when its whole file is there.
// A cached drafter's .flyx is no tier to load (listing() names it a drafter).
ojson tier_rows(const hub::Repo& r, const apps::PathAllowFn& allow) {
  ojson rows = ojson::array();
  const std::string snapshot = hub::snapshot_dir(r);
  for (const hub::FlyxTier& t : hub::flyx_tiers(r)) {
    const std::string disk = from_path((to_path(snapshot) / to_path(t.file.path)).make_preferred());
    const bool readable = !snapshot.empty() && (!allow || allow(disk));
    std::error_code ec;
    const uint64_t size = readable ? fs::file_size(to_path(disk), ec) : 0;
    const bool cached = readable && !ec && (!t.file.size || size == t.file.size);
    if (cached && flyx::holds_drafter_alone(disk, allow)) continue;
    rows.push_back({{"name", r.id + ":" + t.selector + revision_suffix(r)}, {"quant", str_or_null(t.quant)},
                    {"file", t.file.path}, {"size", t.file.size}, {"cached", cached},
                    {"disk", cached ? ojson(disk) : ojson(nullptr)}});
  }
  return rows;
}

// A block drafter's directory: config.json naming the architecture, and safetensors.  Null: it is none.
ojson drafter_dir(const hub::Repo& r) {
  uint64_t weights = 0;
  bool config = false;
  for (const hub::RepoFile& f : r.files) {
    config = config || f.path == "config.json";
    if (f.path.find('/') == std::string::npos && f.path.size() > 12 && f.path.ends_with(".safetensors"))
      weights += f.size;
  }
  if (!config || weights == 0 || !hub::is_drafter(r)) return nullptr;
  return {{"size", weights}, {"kind", hub::drafter_kind(r)}};
}

// What the Hub says of a repository.
ojson info_json(const hub::RepoInfo& i) {
  return {{"downloads", i.downloads}, {"likes", i.likes}, {"updated", str_or_null(i.updated)},
          {"license", str_or_null(i.license)}, {"pipeline", str_or_null(i.pipeline)}, {"gated", i.gated},
          {"architecture", str_or_null(i.gguf_architecture)},
          {"context", i.gguf_context ? ojson(i.gguf_context) : ojson(nullptr)},
          {"parameters", i.gguf_parameters ? ojson(i.gguf_parameters) : ojson(nullptr)}};
}

// Whether this build opens the GGUFs' architecture; null where the Hub names none.
ojson runs_json(const std::string& arch, const std::vector<std::string>& known) {
  if (arch.empty()) return nullptr;
  return std::find(known.begin(), known.end(), arch) != known.end();
}

}  // namespace

std::vector<Listed> listing(const Server& s, const httplib::Request* req, const plan::FitRoom* room) {
  const apps::PathAllowFn allow = req ? remote_path_policy(s, *req) : apps::PathAllowFn{};
  CacheListing cache(allow, room);
  for (const hub::Cached& c : hub::cached(allow)) cache.add(c);
  std::vector<Listed> out = cache.take();
  for (const apps::LocalModel& m : apps::scan_model_dirs(s.models_dirs, 6, allow))
    out.push_back(dir_entry(m, allow, room));
  return out;
}

bool dir_json(const Server& s, const httplib::Request& req, const std::string& asked, ojson* out, std::string* err) {
  constexpr int kLevels = 3;  // a model is listed from its folder, or from one or two folders above it
  const apps::PathAllowFn allow = remote_path_policy(s, req);
  if (asked.empty()) {
    *out = {{"path", ""}, {"parent", nullptr}, {"kind", "start"}, {"dirs", start_dirs(s, allow)},
            {"models", ojson::array()}};
    return true;
  }
  std::error_code ec;
  const fs::path given = fs::absolute(to_path(apps::expand_user_path(asked)), ec);
  const fs::path p = ec ? fs::path{} : fs::weakly_canonical(given, ec);
  if (ec || p.empty() || !fs::exists(p, ec)) return *err = asked + ": no such folder or file on this machine", false;
  const plan::FitRoom room = fit_room(s);  // where a load would put its GGUFs on this machine
  if (!fs::is_directory(p, ec)) {
    const ojson models = models_of_file(p, allow, &room);
    if (models.empty()) return *err = asked + ": not a model file (.gguf, .flyx)", false;
    *out = {{"path", from_path(p)}, {"parent", from_path(p.parent_path())}, {"kind", "file"},
            {"dirs", ojson::array()}, {"models", models}};
    return true;
  }
  ojson models = ojson::array();
  const ojson dirs = folders_in(p, allow);
  for (const apps::LocalModel& m : apps::scan_model_dirs({from_path(p)}, kLevels, allow))
    models.push_back(dir_entry(m, allow, &room).json);
  const fs::path up = p.parent_path();
  *out = {{"path", from_path(p)}, {"parent", up.empty() || up == p ? ojson(nullptr) : ojson(from_path(up))},
          {"kind", "dir"}, {"dirs", dirs}, {"models", models}};
  return true;
}

ojson repo_json(const hub::Repo& r, const apps::PathAllowFn& allow, const plan::FitRoom* room) {
  const Choices choices = loadable_ggufs(r, allow);
  const std::string arch = architecture_of(r, choices);
  const ojson ggufs = model_rows(r, choices, arch, allow, room);
  const ojson tiers = tier_rows(r, allow);
  const Companions beside = companions_of(r, choices, apps::reads_vision(arch));
  const bool drafter_repo = ggufs.empty() && tiers.empty() && beside.block_drafter;
  const std::vector<std::string> known = interfaces::model_architectures();
  return {{"repo", r.id},
          {"revision", r.revision},
          {"commit", r.commit},
          {"from_cache", r.from_cache},
          {"base_models", r.base_models},
          {"ggufs", ggufs},
          {"flyx", tiers},
          {"mtp", beside.mtp},
          {"mmproj", beside.mmproj},
          {"companions", beside.rows},
          {"drafter", ggufs.empty() ? drafter_dir(r) : ojson(nullptr)},
          {"drafter_repo", drafter_repo},
          {"architectures", r.architectures},
          {"known_drafters", known_drafters_json(r.id, apps::known_drafters(r.id, r.base_models, true, allow))},
          {"info", r.from_cache ? ojson(nullptr) : info_json(r.info)},
          {"runs", drafter_repo ? ojson(true) : runs_json(r.info.gguf_architecture, known)},
          {"build_architectures", known},
          {"endpoint", hub::endpoint()}};
}

}  // namespace flyx::server
