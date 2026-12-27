// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The dashboard's model panel: what the server serves, loading another, and the Hub's files.
//
//   GET /v1/load          the load's state (ModelHost::status; also telemetry's "load")
//   POST /v1/load         {"model": PATH or HUB NAME, "drafters": [...], "lora": DIR or HUB NAME, "ctx": N,
//                         "drafter": "mtp|dflash2|dflash|dspark|dspine|eagle4|all|none", "speculative": BOOL,
//                         "prefer": "context|quality", "kv": "fp8|16", "name": ID}
//                         -> 202 and the state; 409 while one loads
//   DELETE /v1/load       stops a fetch under way (what came stays for the next try)
//   GET /v1/hub/config    current Hugging Face Hub endpoint, default endpoint, source ("setting", "HF_ENDPOINT",
//                         "default"), and offline flag
//   POST /v1/hub/config   {"endpoint": URL or ""} sets or resets the Hub endpoint (persisted to serve.json)
//   GET /v1/settings/startup   {"load_last": BOOL}: whether a start with no model named loads the last one served
//   POST /v1/settings/startup  {"load_last": BOOL} saves it in serve.json (the next start takes it)
//   GET /v1/hub/search?q=TEXT&sort=trending|downloads|likes|updated|created&limit=N&cursor=C&arch=A   the Hub's
//                         repositories with GGUF files and, beside them, the safetensors drafters the Hub's metadata
//                         names (hub_search.h); without q, filtered to the architectures this build runs (optionally
//                         narrowed to arch=A); paginated via next_cursor
//   GET /v1/hub/files?repo=ORG/NAME   a repository's models: its GGUFs by quantization with their sizes (and which
//                         are in the cache already), its .flyx tiers (flyx pack's) the same way, its MTP file, the
//                         drafters verified for it, what the Hub says of it (downloads, license, its GGUFs'
//                         architecture) and whether this build runs that
//   GET /v1/hub/drafter?name=NAME   the drafter a path or a Hub name holds, as its own fields say: {"name", "kind"}
//                         (an uncached Hub GGUF's header read from its first bytes, the file not fetched); 400 for
//                         neither, 404 for a Hub name the Hub does not have
//   GET /v1/hub/dir?path=PATH   a folder of this machine: the folders in it, and the model files in it and two folders
//                         down, as names the panel can load; a model file's own path lists that file.  Without
//                         path: where to start from (the model directories, the home directory, on Windows the disks)
//   POST /v1/hub/dir      {"title": TEXT, "start": PATH} asks the person at the server's machine for a folder, with
//                         the desktop's own dialog, and answers as GET does for the one chosen ({"path": null} when
//                         they cancel).  For a browser on that machine only: 403 from another, 501 where no dialog
//                         can be shown, 409 while one is open
//   GET /v1/hub/cached    the models on this machine, as names the panel can load: every snapshot of the Hugging Face
//                         cache's repositories, and the model files in --models-dir / FLYX_MODELS_DIR; a model's
//                         verified drafters (known_drafters), a drafter's kind (drafter_kind); LoRA adapters
//                         (kind "lora") among them, named as "lora" takes them
//   DELETE /v1/hub/cached?name=NAME   deletes a model the cache holds (never a file of those directories), unless it
//                         is being served or a load is under way: 409
//   GET /v1/hub/loras?base=ORG/NAME | model=NAME&cursor=C   the LoRA adapters the Hub files as made for a base model
//                         (its model cards' base_model): for base, or for the model card's base of model (a Hub name
//                         or a file of the cache; the base the page loads with), the most downloaded first
//   GET /v1/hub/lora?repo=ORG/NAME[@REV]   a repository's adapters (each folder with an adapter_config.json), their
//                         rank, scale and linears, and whether --lora takes each (null "why": yes): its config (at
//                         most 64 KiB) and its safetensors header (two ranged requests) checked as a load checks them,
//                         read into memory (the cache is left as it was)
//   POST /v1/unload       the model served goes; the settings file still names it
//   POST /v1/shutdown     the server ends, as on Ctrl-C
//   POST /v1/agents/launch  {"agent": "claude|codex", "dir": PATH} opens a window of PowerShell on the server's
//                         machine, in folder dir (without it, one the person picks in the desktop's folder dialog),
//                         running that coding agent against the model served (agent_launch.h), with an optional
//                         permission_mode for Claude Code: {"launched": true,
//                         "dir"}, or {"launched": false} when the dialog is cancelled.  For a browser on that machine
//                         only: 403 from another, 409 with no model served or a dialog open, 501 where no window can
//                         be opened (not Windows, SSH, a service)
//
// GET /v1/load is gated by Access::kDashboardRead; all other routes change machine state or reach the Hub
// and require Access::kManage (or Access::kLocalOnly for desktop dialogs / shell launch / closing apps).
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <tuple>

#include "apps/flyx-server/agent_launch.h"
#include "apps/flyx-server/drafter_speeds.h"
#include "apps/flyx-server/hub_search.h"
#include "apps/flyx-server/gpu_apps.h"
#include "apps/flyx-server/server.h"
#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/modelfile/readers.h"
#include "core/os/env.h"
#include "core/os/os.h"
#include "core/os/path.h"

namespace flyx::server {

namespace {

// Single desktop folder dialog guard shared across POST /v1/hub/dir and POST /v1/agents/launch.
std::atomic<bool> g_dialog_open{false};

struct DialogGuard {
  bool held = false;
  bool acquire() { return (held = !g_dialog_open.exchange(true)); }
  ~DialogGuard() {
    if (held) g_dialog_open.store(false);
  }
};

namespace fs = std::filesystem;

using os::from_path;
using os::to_path;

bool on_disk(const std::string& path) {
  std::error_code ec;
  return fs::exists(to_path(path), ec);
}

void hub_error(httplib::Response& res, const hub::HubOutcome& out, const std::string& err) {
  switch (out.error) {
    case hub::HubError::kInvalidName: return send_error(res, 400, err, "invalid_request_error");
    case hub::HubError::kNotFound: return send_error(res, 404, err, "not_found");
    case hub::HubError::kUnauthorized: return send_error(res, 403, err, "permission_error");
    case hub::HubError::kRateLimited:
      if (!out.retry_after.empty()) res.set_header("Retry-After", out.retry_after);
      return send_error(res, 429, err, "rate_limit_error");
    case hub::HubError::kUnreachable:
    case hub::HubError::kBadAnswer:
    case hub::HubError::kNone: return send_error(res, 502, err, "hub_error");
  }
}

// One model of GET /v1/hub/cached, and what deleting it takes.
struct Listed {
  ojson json;
  std::string repo, commit;          // hub: the snapshot it is in
  std::vector<std::string> files;    // hub: its files, as paths in the repository
  std::vector<std::string> on_disk;  // its files on disk
  bool vision = true;                // a model of an architecture this build reads a projector beside
};

void refresh_probe_mem(Server* s, bool ram, const GpuAppSnapshot& snap) {
  // Only a reading of the device itself (not of one of several of its name) refreshes the probe's.
  if (!ram && snap.mem_total > 0 && snap.device_unique)
    s->probe_mem_used.store(int64_t(snap.mem_used), std::memory_order_relaxed);
}

// A table the load reads from a GGUF's file (interfaces::ple_table_name; llama.cpp's PLE-only split, as Qwen4's GGUFs
// keep their n-gram table in their last file) as its split's parts past the first say it: the bytes of the part that
// holds nothing but it, and the largest part whose header was not read (that table or weights: plan::FileBytes).
struct TableBytes {
  uint64_t bytes = 0, unread = 0;
};

// What a part of a split holds of `table`, by its header (`prefix`, its first bytes): its data where it holds that
// tensor alone, else 0; nullopt where the header cannot be read.
std::optional<uint64_t> table_in_part(std::string prefix, uint64_t size, const std::string& table) {
  const GgufPeek peek = gguf_peek_prefix(std::move(prefix));
  if (!peek.valid) return std::nullopt;
  return peek.tensors == 1 && peek.first_tensor == table && peek.data_offset && peek.data_offset <= size
             ? size - peek.data_offset
             : 0;
}

// The first 64 KiB of a file on disk of `size` bytes (a part's header): "" where it cannot be read.
std::string file_head(const fs::path& file, uint64_t size) {
  std::string head(size_t(std::min<uint64_t>(size, 64 << 10)), '\0');
  std::ifstream in(file, std::ios::binary);
  return in.read(head.data(), std::streamsize(head.size())) ? head : std::string();
}

// table_in_part of a part on disk, kept while the file keeps its size and time: a listing made again (each dashboard
// refresh, a --models-dir on a network share) reads none of the headers it read; one that could not be read is read
// again.
std::optional<uint64_t> local_table_in_part(const fs::path& file, uint64_t size, const std::string& table) {
  static std::mutex mu;
  static std::map<std::string, std::tuple<uint64_t, fs::file_time_type, uint64_t>> known;  // "path|table" -> its bytes
  std::error_code ec;
  const fs::file_time_type modified = fs::last_write_time(file, ec);
  if (ec) return table_in_part(file_head(file, size), size, table);
  const std::string key = from_path(file) + "|" + table;
  {
    std::lock_guard<std::mutex> lock(mu);
    if (const auto it = known.find(key);
        it != known.end() && std::get<0>(it->second) == size && std::get<1>(it->second) == modified)
      return std::get<2>(it->second);
  }
  const std::optional<uint64_t> here = table_in_part(file_head(file, size), size, table);
  if (here) {
    std::lock_guard<std::mutex> lock(mu);
    if (known.size() >= 2048 && known.find(key) == known.end()) known.clear();
    known[key] = {size, modified, *here};
  }
  return here;
}

// The table a GGUF on disk keeps in parts of its own (`parts`: every file of it, as gguf_part_paths names them), of
// architecture `arch` (its first part's; "" where not read: every later part may hold the table).
TableBytes local_table_bytes(const std::vector<std::string>& parts, const std::string& arch,
                             const apps::PathAllowFn& allow) {
  TableBytes out;
  const std::string table = arch.empty() ? std::string() : interfaces::ple_table_name(arch);
  if (!arch.empty() && table.empty()) return out;  // an architecture that reads no such table
  for (size_t i = 1; i < parts.size(); ++i) {
    std::error_code ec;
    const uint64_t size = fs::file_size(to_path(parts[i]), ec);
    if (ec) continue;
    std::optional<uint64_t> here;
    if (!table.empty() && (!allow || allow(parts[i])))
      here = local_table_in_part(to_path(parts[i]), size, table);
    if (here) out.bytes += *here;
    else out.unread = std::max(out.unread, size);
  }
  return out;
}

// A Hub GGUF's TableBytes of `table` (the tensor its architecture's model reads from the file): each part past the
// first, by its header, from the cached file or a 64 KiB range of it (none for a repository read from the cache).  A
// part's answer is kept for the server's life by its commit and path (what pins its bytes), so a listing opened again
// asks the Hub nothing; one whose header was not read is asked again.
TableBytes table_bytes(const hub::Repo& r, const hub::GgufChoice& c, const std::string& table,
                       const apps::PathAllowFn& allow) {
  static std::mutex mu;
  static std::map<std::string, uint64_t> known;  // "org/name@commit:path" -> the part's table bytes (0: no table)
  TableBytes out;
  const std::string snapshot = hub::snapshot_dir(r);
  for (size_t i = 1; i < c.parts.size(); ++i) {
    const hub::RepoFile& part = c.parts[i];
    const std::string key = r.commit.empty() ? std::string() : r.id + "@" + r.commit + ":" + part.path + "|" + table;
    if (!key.empty()) {
      std::lock_guard<std::mutex> lock(mu);
      if (const auto it = known.find(key); it != known.end()) {
        out.bytes += it->second;
        continue;
      }
    }
    std::string prefix;
    const fs::path local = snapshot.empty() ? fs::path() : to_path(snapshot) / to_path(part.path);
    std::error_code ec;
    if (!local.empty() && (!allow || allow(from_path(local))) && fs::file_size(local, ec) == part.size && !ec)
      prefix = file_head(local, part.size);
    else
      prefix = hub::gguf_prefix(r, part, allow);
    const std::optional<uint64_t> here = table_in_part(std::move(prefix), part.size, table);
    if (!here) {
      out.unread = std::max(out.unread, part.size);
      continue;
    }
    out.bytes += *here;
    if (!key.empty()) {
      std::lock_guard<std::mutex> lock(mu);
      known.emplace(key, *here);
    }
  }
  return out;
}

// The table a Hub GGUF `c` keeps in parts of its own, its GGUFs of architecture `arch` ("" where not known: every part
// past the first may hold the table).
TableBytes split_table(const hub::Repo& r, const hub::GgufChoice& c, const std::string& arch,
                       const apps::PathAllowFn& allow) {
  TableBytes out;
  if (c.parts.size() < 2) return out;
  if (arch.empty()) {
    for (size_t i = 1; i < c.parts.size(); ++i) out.unread = std::max(out.unread, c.parts[i].size);
    return out;
  }
  const std::string table = interfaces::ple_table_name(arch);
  return table.empty() ? out : table_bytes(r, c, table, allow);
}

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

// A model file of a directory, as the panel lists it: its path is the name that loads it.  A GGUF model's table and
// fit as GET /v1/hub/files gives a Hub file's (`room`: this machine's, null for none).
Listed dir_entry(const apps::LocalModel& m, const apps::PathAllowFn& allow = {}, const plan::FitRoom* room = nullptr) {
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
    l.json["table_size"] = table.bytes ? ojson(table.bytes) : ojson(nullptr);
    l.json["fit"] = fit_json(m.size, table, room);
    l.json["vision"] = apps::reads_vision(header.arch);  // a vision projector beside it is one a load takes
  }
  if (m.kind == "drafter" && !m.drafter_kind.empty()) l.json["drafter_kind"] = m.drafter_kind;
  if (m.kind == "drafter") l.json["drafter_mode"] = m.drafter_mode;  // what a load is told: its header's alone
  if (m.parts > 1) l.json["parts"] = m.parts;
  l.on_disk = {m.path};
  return l;
}

// What GET /v1/hub/cached lists: the cache's snapshots, refs/main's first, a file under one path once (refs/main's
// copy, else the newest snapshot's); then the model directories' files.
std::vector<Listed> listing(const Server& s, const httplib::Request* req = nullptr,
                            const plan::FitRoom* room = nullptr) {
  const apps::PathAllowFn allow = req ? remote_path_policy(s, *req) : apps::PathAllowFn{};
  const std::vector<hub::Cached> snapshots = hub::cached(allow);
  // (repo, commit) holding an MTP layer of its own: what a load of that snapshot's model finds beside it (another
  // snapshot's is not looked at)
  std::set<std::pair<std::string, std::string>> snaps_with_mtp;
  std::set<std::pair<std::string, std::string>> snaps_with_mmproj;  // (repo, commit) holding a vision projector
  std::set<std::pair<std::string, std::string>> snaps_with_dflash2;
  std::vector<Listed> out;
  std::set<std::pair<std::string, std::string>> seen;  // (repository, path)
  for (const hub::Cached& c : snapshots) {
    hub::Repo r;
    r.id = c.repo, r.revision = c.current ? "main" : c.commit, r.commit = c.commit, r.files = c.files;
    r.architectures = c.architectures, r.aliased = c.aliased, r.from_cache = true;
    const std::string suffix = c.current ? "" : "@" + c.commit;
    auto disk_of = [&](const std::string& path) { return from_path((to_path(c.dir) / to_path(path)).make_preferred()); };
    auto entry = [&](const std::string& name, const std::string& kind, const std::string& quant,
                     const std::string& file, const std::string& disk, uint64_t size, fs::file_time_type modified,
                     int mtp_count, const std::string& drafter_kind, const std::string& drafter_mode = "") {
      Listed l;
      l.repo = c.repo, l.commit = c.commit;
      l.json = {{"name", name + suffix}, {"kind", kind}, {"source", "hub"}, {"repo", c.repo}, {"quant", str_or_null(quant)},
                {"file", file}, {"path", disk}, {"size", size}, {"modified", apps::modified_unix(modified)},
                {"revision", c.commit}, {"current", c.current}, {"mtp", kind == "gguf" && mtp_count > 0 ? ojson("in-file") : ojson(nullptr)},
                {"mmproj", nullptr}, {"dflash2", nullptr}};
      if (kind == "drafter" && !drafter_kind.empty()) l.json["drafter_kind"] = drafter_kind;
      if (kind == "drafter") l.json["drafter_mode"] = drafter_mode;  // what a load is told: header or config alone
      if (kind == "gguf" || kind == "flyx")  // what its file says it comes from
        l.json["known_drafters"] = known_drafters_json(
            name + suffix,
            apps::known_drafters(c.repo, kind == "gguf" ? apps::gguf_header(disk, allow).base_models
                                                        : flyx::model_origin(disk, allow).base_models,
                                 false, allow));
      return l;
    };
    // LoRA adapters (PEFT) with their weights here, by the name that fetches them (org/name, org/name:FOLDER).
    for (const hub::AdapterFolder& a : hub::adapter_folders(c.repo, c.files)) {
      if (!a.weights || !seen.insert({c.repo, a.config->path}).second) continue;
      const std::string last = a.folder.substr(a.folder.rfind('/') == std::string::npos ? 0 : a.folder.rfind('/') + 1);
      std::error_code ec;
      const auto modified = fs::last_write_time(to_path(disk_of(a.weights->path)), ec);
      Listed l = entry(a.name, "lora", "", last.empty() ? c.repo.substr(c.repo.find('/') + 1) : last,
                       from_path((to_path(c.dir) / to_path(a.folder)).make_preferred()), a.weights->size, modified, -1,
                       "");
      for (const hub::RepoFile* g : {a.config, a.weights}) l.files.push_back(g->path), l.on_disk.push_back(disk_of(g->path));
      out.push_back(std::move(l));
    }
    const auto ggufs = apps::hub_ggufs(r, allow);
    for (const auto& item : ggufs) {
      if (!item.cached || item.cls.kind.empty()) continue;
      const auto& g = item.choice;
      const auto& cls = item.cls;
      // A companion no name serves (apps::aliased) is none a load takes beside the model.  The file itself stays
      // listed, so that it can be deleted; a load of it by name is refused with fetch's reason.
      const bool served = !apps::aliased(r, item);
      if (served && cls.kind == "mmproj") snaps_with_mmproj.insert({c.repo, c.commit});
      if (served && cls.drafter_kind == "dflash2") snaps_with_dflash2.insert({c.repo, c.commit});
      if (served && cls.drafter_kind == "mtp") snaps_with_mtp.insert({c.repo, c.commit});
      if (!seen.insert({c.repo, g.file.path}).second) continue;
      Listed l = entry(c.repo + ":" + item.selector, cls.kind, g.quant, g.file.path.substr(g.file.path.rfind('/') + 1),
                       item.disk, g.total_size, item.modified, cls.mtp_layers, cls.drafter_kind,
                       item.header_drafter_kind());
      l.vision = apps::reads_vision(cls.arch);
      if (g.split) l.json["parts"] = int(g.parts.size());
      if (cls.kind == "gguf") {  // as GET /v1/hub/files counts the same file, from the cache's copy
        const TableBytes table = split_table(r, g, cls.arch, allow);
        l.json["table_size"] = table.bytes ? ojson(table.bytes) : ojson(nullptr);
        l.json["fit"] = fit_json(g.total_size, table, room);
      }
      for (const hub::RepoFile& p : g.parts) l.files.push_back(p.path), l.on_disk.push_back(disk_of(p.path));
      out.push_back(std::move(l));
    }
    // .flyx tiers (flyx pack's): each by its file name, org/name:FILE.flyx, which loads it whatever else the Hub holds
    // (the snapshot may hold only some of the repository's tiers, so its quantization alone may name several there).
    // A drafter's .flyx is listed as the drafter it is, as in a model directory.
    for (const hub::FlyxTier& t : hub::flyx_tiers(r)) {
      if (!seen.insert({c.repo, t.file.path}).second) continue;
      const std::string disk = disk_of(t.file.path);
      std::error_code ec;
      const auto modified = fs::last_write_time(to_path(disk), ec);
      const std::string drafter = flyx::holds_drafter_alone(disk, allow) ? flyx::drafter_source_kind(disk, allow) : "";
      Listed l = entry(c.repo + ":" + t.file.path, drafter.empty() ? "flyx" : "drafter", t.quant, t.file.path, disk,
                       t.file.size, modified, -1, drafter, drafter);
      l.files.push_back(t.file.path), l.on_disk.push_back(disk);
      out.push_back(std::move(l));
    }
    // A drafter's config and safetensors, or a lone .flyx file in a directory: what the repository's name alone loads.
    std::vector<hub::RepoFile> files;
    std::string ignored;
    if (!hub::select(r, {c.repo}, &files, &ignored) || hub::model_gguf_name(files[0].path) ||
        !seen.insert({c.repo, files[0].path}).second)
      continue;
    const bool drafter = files[0].path == "config.json";
    Listed l;
    uint64_t size = 0;
    for (const hub::RepoFile& f : files) size += f.size;
    std::error_code ec;
    if (drafter) {
      const std::string disk = from_path(to_path(c.dir).make_preferred());
      const auto modified = fs::last_write_time(to_path(disk), ec);
      // its config's kind as --drafter names it ("dflash2", "dflash", "dspark", "dspine", "eagle4"; Gemma 4's
      // assistant "mtp")
      const std::string kind = flyx::drafter_source_kind(c.dir, allow);
      l = entry(c.repo, "drafter", "", c.repo.substr(c.repo.find('/') + 1), disk, size, modified, -1, kind, kind);
    } else {
      const std::string base = files[0].path.substr(files[0].path.rfind('/') + 1);
      const std::string disk = disk_of(files[0].path);
      const auto modified = fs::last_write_time(to_path(disk), ec);
      l = entry(c.repo, "flyx", hub::quant_in_name(base), base, disk, size, modified, -1, "");
    }
    for (const hub::RepoFile& f : files) l.files.push_back(f.path), l.on_disk.push_back(disk_of(f.path));
    out.push_back(std::move(l));
  }
  for (Listed& l : out) {
    if (l.json["kind"] != "gguf") continue;
    if (l.json["mtp"].is_null() && snaps_with_mtp.count({l.repo, l.commit})) l.json["mtp"] = "in-repo";
    if (l.vision && snaps_with_mmproj.count({l.repo, l.commit})) l.json["mmproj"] = "in-repo";
    if (snaps_with_dflash2.count({l.repo, l.commit})) l.json["dflash2"] = "in-repo";
  }
  for (const apps::LocalModel& m : apps::scan_model_dirs(s.models_dirs, 6, allow))
    out.push_back(dir_entry(m, allow, room));
  return out;
}

// What GET /v1/hub/dir answers for a folder (or a model file) of this machine; "" asks where to start from.
bool dir_json(const Server& s, const httplib::Request& req, const std::string& asked, ojson* out, std::string* err) {
  constexpr int kLevels = 3;          // a model is listed from its folder, or from one or two folders above it
  constexpr size_t kMostFolders = 2000;
  ojson dirs = ojson::array(), models = ojson::array();
  const apps::PathAllowFn allow = remote_path_policy(s, req);
  std::error_code ec;
  if (asked.empty()) {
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
    for (char letter = 'C'; letter <= 'Z'; ++letter) start(std::string(1, letter) + ":\\");  // the disks, where models often are
#endif
    *out = {{"path", ""}, {"parent", nullptr}, {"kind", "start"}, {"dirs", dirs}, {"models", models}};
    return true;
  }
  const fs::path given = fs::absolute(to_path(apps::expand_user_path(asked)), ec);
  const fs::path p = ec ? fs::path{} : fs::weakly_canonical(given, ec);
  if (ec || p.empty() || !fs::exists(p, ec)) return *err = asked + ": no such folder or file on this machine", false;
  const plan::FitRoom room = fit_room(s);  // where a load would put its GGUFs on this machine
  const bool is_dir = fs::is_directory(p, ec);
  const fs::path base = is_dir ? p : p.parent_path();
  if (!is_dir) {
    // The file alone: the scan of its folder knows whether it is a model's (and a split model's parts as one: any of
    // them answers with it, as a load of any part reads them all).  Pre-authorize every sibling before inspection so
    // remote callers cannot trigger SMB lookups via sibling links.
    for (const apps::LocalModel& m : apps::scan_model_dirs({from_path(base)}, 1, allow)) {
      const std::vector<std::string> files =
          m.kind == "gguf" && m.parts > 1 ? gguf_part_paths(m.path, m.parts) : std::vector<std::string>{m.path};
      if (std::any_of(files.begin(), files.end(), [&](const std::string& f) {
            std::error_code e2;
            return fs::equivalent(to_path(f), p, e2);
          }))
        models.push_back(dir_entry(m, allow, &room).json);
    }
    if (models.empty()) return *err = asked + ": not a model file (.gguf, .flyx)", false;
    *out = {{"path", from_path(p)}, {"parent", from_path(base)}, {"kind", "file"}, {"dirs", dirs}, {"models", models}};
    return true;
  }
  std::vector<fs::path> subs;
  for (fs::directory_iterator it(p, fs::directory_options::skip_permission_denied, ec), end; !ec && it != end;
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
  for (const fs::path& sub : subs) dirs.push_back({{"name", from_path(sub.filename())}, {"path", from_path(sub)}});
  for (const apps::LocalModel& m : apps::scan_model_dirs({from_path(p)}, kLevels, allow))
    models.push_back(dir_entry(m, allow, &room).json);
  const fs::path up = p.parent_path();
  *out = {{"path", from_path(p)}, {"parent", up.empty() || up == p ? ojson(nullptr) : ojson(from_path(up))},
          {"kind", "dir"}, {"dirs", dirs}, {"models", models}};
  return true;
}

// Whether `file` is, or is under, one of the paths the served model reads (a link followed to its blob, a hard link
// to the same file).
bool in_use(const std::string& file, const std::vector<std::string>& used) {
  std::error_code ec;
  const fs::path f = fs::weakly_canonical(to_path(file), ec);
  for (const std::string& u : used) {
    std::error_code e2;
    const fs::path p = fs::weakly_canonical(to_path(u), e2);
    if (e2 || p.empty()) continue;
    if (f == p || fs::equivalent(to_path(file), to_path(u), e2)) return true;
    const fs::path under = f.lexically_relative(p), lexical = to_path(file).lexically_relative(to_path(u));
    for (const fs::path& rel : {under, lexical})
      if (fs::is_directory(p, e2) && !rel.empty() && *rel.begin() != "..") return true;
  }
  return false;
}

// The repository a model name or a file of the Hub's cache is from ("" for another file).
std::string repo_of(const std::string& model) {
  hub::Name n;
  if (!on_disk(model) && hub::parse_name(model, &n)) return n.repo;
  for (const fs::path& part : os::to_path(model)) {  // <cache>/models--org--name/snapshots/<commit>/...
    const std::string p = os::from_path(part);
    if (!p.starts_with("models--")) continue;
    std::string repo = p.substr(8);
    const size_t dash = repo.find("--");
    if (dash == std::string::npos) return "";
    return repo.replace(dash, 2, "/");
  }
  return "";
}

// What adapters for `model` are made for: its repository's model card's first base_model (a GGUF repository's: the
// model it quantizes), or the repository itself when it names none.  *from: "model card" or "model".
std::string base_of(const std::string& model, std::string* from, const apps::PathAllowFn& allow = {}) {
  const std::string repo = repo_of(model);
  if (repo.empty()) return "";
  std::string rev = "main";
  hub::Name n;
  if (!on_disk(model) && hub::parse_name(model, &n) && !n.revision.empty()) rev = n.revision;
  hub::Repo r;
  std::string err;
  if (hub::describe(repo, rev, &r, &err, nullptr, allow) && !r.base_models.empty()) {
    hub::Name b;
    if (hub::parse_name(r.base_models.front(), &b)) return *from = "model card", b.repo;
  }
  return *from = "model", repo;
}

ojson repo_json(const hub::Repo& r, const apps::PathAllowFn& allow = {}, const plan::FitRoom* room = nullptr) {
  ojson ggufs = ojson::array();
  ojson companions = ojson::array();
  // A file no name loads is not offered: one a case-insensitive file system names as another of its paths (a fetch
  // serves neither), and a companion its file name (what its name below says after the colon) selects no other.
  auto choices = apps::hub_ggufs(r, allow);
  std::erase_if(choices, [&r](const apps::HubGguf& item) {
    if (apps::aliased(r, item)) return true;
    if (item.cls.kind.empty() || item.cls.kind == "gguf") return false;
    const std::string& path = item.choice.file.path;
    hub::Name name;
    std::vector<hub::RepoFile> files;
    std::string err;
    return !hub::parse_name(r.id + ":" + path.substr(path.rfind('/') + 1), &name) ||
           !hub::select(r, name, &files, &err) || files.empty() || files.front().path != path;
  });
  const std::string rev_suffix = (!r.revision.empty() && r.revision != "main") ? "@" + r.revision : "";
  // The GGUFs' architecture: what the Hub says, else the first cached model's header.  No projector is offered for
  // one this build reads none for (Inkling-2).
  std::string repo_arch = r.info.gguf_architecture;
  for (const auto& item : choices)
    if (repo_arch.empty() && item.cls.kind == "gguf" && !item.cls.arch.empty()) repo_arch = item.cls.arch;
  const bool repo_vision = apps::reads_vision(repo_arch);
  const auto* preferred_mtp = apps::preferred_companion(choices, "mtp");
  const auto* preferred_mm = repo_vision ? apps::preferred_companion(choices, "mmproj") : nullptr;
  const auto* preferred_dspark = apps::preferred_companion(choices, "dspark");
  ojson mtp = nullptr, mmproj = nullptr;
  // The table each split model keeps in a file of its own, its parts' headers read side by side (a range request
  // each): where the load keeps it (host memory or a disk mapping, not the GPU) decides whether the model fits.
  std::vector<std::future<TableBytes>> tables(choices.size());
  for (size_t i = 0; i < choices.size(); ++i)
    if (choices[i].cls.kind == "gguf" && choices[i].choice.parts.size() > 1)
      tables[i] = std::async(std::launch::async, split_table, std::cref(r), std::cref(choices[i].choice),
                             std::cref(repo_arch), std::cref(allow));
  bool has_dflash = false, has_dflash_arch = false;  // a DFlash2 drafter; any arch=dflash drafter (DFlash2, DSpark)
  for (size_t i = 0; i < choices.size(); ++i) {
    const auto& item = choices[i];
    const auto& c = item.choice;
    if (item.cls.kind.empty() || (item.cls.kind == "mmproj" && !repo_vision)) continue;
    if (item.cls.kind == "gguf") {
      const TableBytes table = tables[i].valid() ? tables[i].get() : TableBytes{};
      ggufs.push_back({{"name", r.id + ":" + item.selector + rev_suffix}, {"quant", c.quant}, {"size", c.total_size},
                       {"split", c.split}, {"parts", int(c.parts.size())}, {"complete", c.complete},
                       {"cached", item.cached}, {"disk", item.cached ? ojson(item.disk) : ojson(nullptr)},
                       {"table_size", table.bytes ? ojson(table.bytes) : ojson(nullptr)},
                       {"fit", c.complete ? fit_json(c.total_size, table, room) : ojson(nullptr)}});
      continue;
    }
    if (!c.complete) continue;
    const bool is_dflash = item.cls.drafter_kind == "dflash2";
    const bool is_default =
        &item == preferred_mtp || &item == preferred_mm || &item == preferred_dspark || (is_dflash && !has_dflash);
    if (is_dflash) has_dflash = true;
    if (item.cls.kind == "drafter" && item.cls.drafter_kind != "mtp") has_dflash_arch = true;
    const auto& path = c.file.path;
    const auto base = path.substr(path.rfind('/') + 1);
    companions.push_back({{"name", r.id + ":" + base + rev_suffix}, {"path", path}, {"file", base},
                          {"kind", item.cls.drafter_kind.empty() ? item.cls.kind : item.cls.drafter_kind},
                          // The kind a load may be told: as the cached file's header says it, else none here
                          // (GET /v1/hub/drafter reads an uncached file's first bytes, the dashboard asking it
                          // before a load); "kind" above may come from the file's name, for the list alone.
                          {"drafter_kind", item.header_drafter_kind()},
                          {"size", c.total_size}, {"cached", item.cached}, {"default", is_default}});
    if (&item == preferred_mtp || &item == preferred_mm)
      (&item == preferred_mtp ? mtp : mmproj) = {{"path", path}, {"size", c.total_size}, {"cached", item.cached}};
  }
  // A repository of .flyx tiers (flyx pack's), each by the name that loads it; cached when its whole file is there.
  // A cached drafter's .flyx is no tier to load (listing() names it a drafter).
  ojson flyx_files = ojson::array();
  const std::string snapshot = hub::snapshot_dir(r);
  for (const hub::FlyxTier& t : hub::flyx_tiers(r)) {
    const std::string disk = from_path((to_path(snapshot) / to_path(t.file.path)).make_preferred());
    const bool readable = !snapshot.empty() && (!allow || allow(disk));
    std::error_code ec;
    const uint64_t size = readable ? fs::file_size(to_path(disk), ec) : 0;
    const bool cached = readable && !ec && (!t.file.size || size == t.file.size);
    if (cached && flyx::holds_drafter_alone(disk, allow)) continue;
    flyx_files.push_back({{"name", r.id + ":" + t.selector + rev_suffix}, {"quant", str_or_null(t.quant)},
                          {"file", t.file.path}, {"size", t.file.size}, {"cached", cached},
                          {"disk", cached ? ojson(disk) : ojson(nullptr)}});
  }
  // A block drafter's directory: config.json naming the architecture, and safetensors; no GGUF.
  uint64_t weights = 0;
  bool config = false;
  for (const hub::RepoFile& f : r.files) {
    config = config || f.path == "config.json";
    if (f.path.find('/') == std::string::npos && f.path.size() > 12 && f.path.ends_with(".safetensors"))
      weights += f.size;
  }
  // What the Hub says of it; and, where it named the GGUFs' architecture, whether this build opens that one.
  const hub::RepoInfo& i = r.info;
  const std::vector<std::string> known = interfaces::model_architectures();
  const bool dflash_gguf_repo = ggufs.empty() && flyx_files.empty() && has_dflash_arch;
  const ojson runs = dflash_gguf_repo
                         ? ojson(true)
                         : i.gguf_architecture.empty()
                               ? ojson(nullptr)
                               : ojson(std::find(known.begin(), known.end(), i.gguf_architecture) != known.end());
  const ojson info = {{"downloads", i.downloads}, {"likes", i.likes}, {"updated", str_or_null(i.updated)},
                      {"license", str_or_null(i.license)}, {"pipeline", str_or_null(i.pipeline)}, {"gated", i.gated},
                      {"architecture", str_or_null(i.gguf_architecture)},
                      {"context", i.gguf_context ? ojson(i.gguf_context) : ojson(nullptr)},
                      {"parameters", i.gguf_parameters ? ojson(i.gguf_parameters) : ojson(nullptr)}};
  return {{"repo", r.id},
          {"revision", r.revision},
          {"commit", r.commit},
          {"from_cache", r.from_cache},
          {"base_models", r.base_models},
          {"ggufs", ggufs},
          {"flyx", flyx_files},
          {"mtp", mtp},
          {"mmproj", mmproj},
          {"companions", companions},
          {"drafter", ggufs.empty() && config && weights > 0 && hub::is_drafter(r)
                          ? ojson({{"size", weights}, {"kind", hub::drafter_kind(r)}})
                          : ojson(nullptr)},
          {"drafter_repo", dflash_gguf_repo},
          {"architectures", r.architectures},
          {"known_drafters", known_drafters_json(r.id, apps::known_drafters(r.id, r.base_models, true, allow))},
          {"info", r.from_cache ? ojson(nullptr) : info},
          {"runs", runs},
          {"build_architectures", known},
          {"endpoint", hub::endpoint()}};
}

}  // namespace

void add_manage_routes(httplib::Server& http, Server* s) {
  http.Get("/v1/load", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_auth(*s, q, r)) return;
    if (!require_access(*s, q, r, Access::kDashboardRead, "reading load status")) return;
    send_json(r, 200, s->host->status());
  });
  http.Post("/v1/load", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "loading models")) return;
    const ojson body = interfaces::parse_json(q.body);
    ModelHost::Want w;
    std::string err;
    if (body.is_discarded() || !want_from_json(body, s->base, &w, &err))
      return send_error(r, 400, err.empty() ? "request body is not a JSON object" : err, "invalid_request_error");
    if (!require_local_path(*s, q, r, w.model) || !require_local_path(*s, q, r, w.eo.mmproj_file) ||
        !require_local_path(*s, q, r, w.eo.lora_file))
      return;
    for (const std::string& d : w.drafters)
      if (!require_local_path(*s, q, r, d)) return;
    for (const std::string& f : w.eo.shards)
      if (!require_local_path(*s, q, r, f)) return;
    w.eo.allow_path = remote_path_policy(*s, q);
    if (!s->host->start(w, &err)) return send_error(r, 409, err, "conflict");
    send_json(r, 202, s->host->status());
  });
  http.Delete("/v1/load", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "loading models")) return;
    s->host->cancel();
    send_json(r, 200, s->host->status());
  });
  auto hub_config_json = []() -> ojson {
    const auto endpoint = hub::resolve_endpoint();
    return {{"endpoint", endpoint.value},
            {"default_endpoint", hub::kDefaultEndpoint},
            {"source", endpoint.source},
            {"offline", hub::offline()}};
  };
  http.Get("/v1/hub/config", [s, hub_config_json](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "configuring Hugging Face")) return;
    send_json(r, 200, hub_config_json());
  });
  http.Post("/v1/hub/config", [s, hub_config_json](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kLocalOrKeyed, "configuring Hugging Face")) return;
    const ojson body = interfaces::parse_json(q.body);
    if (!body.is_object()) return send_error(r, 400, "request body is not a JSON object", "invalid_request_error");
    std::string raw;
    if (body.contains("endpoint") && !body["endpoint"].is_null()) {
      if (!body["endpoint"].is_string())
        return send_error(r, 400, "\"endpoint\": a URL such as https://hf-mirror.com, or empty to reset",
                          "invalid_request_error");
      raw = body["endpoint"].get<std::string>();
    }
    std::string normalized, err;
    if (!hub::normalize_endpoint(raw, &normalized, &err)) return send_error(r, 400, err, "invalid_request_error");
    // Clear the saved override when emptied, or when explicitly set back to huggingface.co with no HF_ENDPOINT env.
    const std::string saved =
        normalized.empty() || (normalized == hub::kDefaultEndpoint && os::getenv_str(env::kHfEndpoint).empty())
            ? std::string()
            : normalized;
    if (!hub::set_endpoint(saved, &err)) return send_error(r, 400, err, "invalid_request_error");
    if (!ModelHost::save_hub_endpoint(saved, &err)) return send_error(r, 500, err, "server_error");
    std::fprintf(stderr, "flyx-server: Hugging Face endpoint set to %s\n", hub::endpoint().c_str());
    send_json(r, 200, hub_config_json());
  });
  http.Get("/v1/settings/startup", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "server settings")) return;
    send_json(r, 200, {{"load_last", ModelHost::load_last()}});
  });
  http.Post("/v1/settings/startup", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "server settings")) return;
    const ojson body = interfaces::parse_json(q.body);
    if (!body.is_object() || body.size() != 1 || !body.contains("load_last") || !body["load_last"].is_boolean())
      return send_error(r, 400, "expected {\"load_last\": true or false}", "invalid_request_error");
    const bool on = body["load_last"].get<bool>();
    std::string err;
    if (!ModelHost::save_load_last(on, &err)) return send_error(r, 500, err, "server_error");
    send_json(r, 200, {{"load_last", on}});
  });
  http.Get("/v1/hub/files", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "loading models")) return;
    hub::Name name;
    if (!q.has_param("repo") || !hub::parse_name(q.get_param_value("repo"), &name))
      return send_error(r, 400, "repo: a Hugging Face repository, org/name", "invalid_request_error");
    const auto allow = remote_path_policy(*s, q);
    hub::Repo repo;
    hub::HubOutcome out;
    std::string err;
    if (!hub::describe(name.repo, name.revision, &repo, &err, &out, allow)) return hub_error(r, out, err);
    const plan::FitRoom room = fit_room(*s);
    send_json(r, 200, repo_json(repo, allow, &room));
  });
  http.Get("/v1/hub/loras", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "loading models")) return;
    const auto allow = remote_path_policy(*s, q);
    std::string base = q.get_param_value("base"), from = "asked";
    if (base.empty() && q.has_param("model")) {
      const std::string model = q.get_param_value("model");
      if (!require_local_path(*s, q, r, model)) return;
      base = base_of(model, &from, allow);
    }
    if (base.empty()) return send_json(r, 200, {{"base", nullptr}, {"from", nullptr}, {"models", ojson::array()},
                                                {"next_cursor", nullptr}, {"endpoint", hub::endpoint()}});
    hub::Name b;
    if (!hub::parse_name(base, &b)) return send_error(r, 400, "base: a Hugging Face repository, org/name",
                                                      "invalid_request_error");
    std::vector<hub::Found> found;
    hub::HubOutcome out;
    std::string next, err;
    if (!hub::adapters_of(b.repo, query_int(q, "limit", 30, 1, 100), &found, &err, q.get_param_value("cursor"), &next,
                          &out))
      return hub_error(r, out, err);
    std::set<std::string> here;  // repositories with an adapter's weights in the cache
    for (const hub::Cached& c : hub::cached(allow))
      for (const hub::RepoFile& f : c.files)
        if (f.path.ends_with("adapter_model.safetensors")) here.insert(c.repo);
    ojson models = ojson::array();
    for (const hub::Found& f : found)
      models.push_back({{"id", f.id}, {"downloads", f.downloads}, {"likes", f.likes}, {"updated", str_or_null(f.updated)},
                        {"gated", f.gated}, {"cached", here.count(f.id) > 0}});
    send_json(r, 200, {{"base", b.repo}, {"from", from}, {"models", models}, {"next_cursor", str_or_null(next)},
                       {"endpoint", hub::endpoint()}});
  });
  http.Get("/v1/hub/lora", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "loading models")) return;
    hub::Name name;
    if (!q.has_param("repo") || !hub::parse_name(q.get_param_value("repo"), &name) || !name.quant.empty())
      return send_error(r, 400, "repo: a Hugging Face repository, org/name[@REV]", "invalid_request_error");
    const auto allow = remote_path_policy(*s, q);
    hub::Repo repo;
    hub::HubOutcome out;
    std::string err;
    if (!hub::describe(name.repo, name.revision, &repo, &err, &out, allow)) return hub_error(r, out, err);
    // Each adapter (at most 32), read where it is: its config (at most 1 MiB, enough for large per-layer rank/alpha
    // patterns) and its weights' header, into memory alone, kReadsAtOnce adapters at a time (a request's threads and
    // the Hub's connections bounded).  The Hub's files are anyone's: every string of them is checked before it is shown
    // (modelfile::peft_config_ok, peft_header_ok).
    constexpr size_t kReadsAtOnce = 4;
    std::vector<hub::AdapterFolder> found = hub::adapter_folders(repo.id, repo.files);
    if (found.size() > 32) found.resize(32);
    struct Read {
      modelfile::PeftConfig config;
      std::string why;
      std::vector<std::string> linears;
      int layers = 0;
    };
    auto read = [&repo, &allow](const hub::AdapterFolder& a) {
      Read out;
      std::string text, header;
      if (!hub::read_text(repo, *a.config, 1u << 20, &text, &out.why, allow) ||
          !modelfile::peft_config_ok(text, &out.config, &out.why))
        return out;
      if (!a.weights) {
        out.why = a.pickle ? "adapter_model.bin (a pickle) is not read; only safetensors"
                           : "no adapter_model.safetensors beside its adapter_config.json";
        return out;
      }
      // its tensors as --lora reads them (names, dtypes, per-module rank & scale), from the file's header alone
      if (hub::safetensors_header(repo, *a.weights, &header, &out.why, allow))
        modelfile::peft_header_ok(header, out.config, &out.why, &out.linears, &out.layers);
      return out;
    };
    std::vector<Read> got(found.size());
    for (size_t first = 0; first < found.size(); first += kReadsAtOnce) {
      std::vector<std::future<Read>> reads;
      for (size_t i = first; i < std::min(found.size(), first + kReadsAtOnce); ++i)
        reads.push_back(std::async(std::launch::async, read, std::cref(found[i])));
      for (size_t i = 0; i < reads.size(); ++i) got[first + i] = reads[i].get();
    }
    ojson adapters = ojson::array();
    for (size_t i = 0; i < found.size(); ++i) {
      const hub::AdapterFolder& a = found[i];
      const modelfile::PeftConfig& c = got[i].config;
      const bool ok = c.rank > 0 || c.max_rank > 0;
      const int display_rank = c.rank > 0 ? c.rank : c.max_rank;
      const bool has_scale = ok && std::isfinite(c.scale) && c.scale != 0.0;
      adapters.push_back({{"folder", a.folder}, {"name", a.name + (name.revision == "main" ? "" : "@" + name.revision)},
                          {"rank", ok ? ojson(display_rank) : ojson()}, {"scale", has_scale ? ojson(c.scale) : ojson()},
                          {"base", str_or_null(c.base)}, {"targets", c.targets}, {"linears", got[i].linears},
                          {"layers", got[i].layers}, {"size", a.weights ? ojson(a.weights->size) : ojson()},
                          {"why", str_or_null(got[i].why)}});
    }
    send_json(r, 200, {{"repo", repo.id}, {"revision", repo.revision}, {"adapters", adapters}});
  });
  http.Get("/v1/hub/drafter", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "loading models")) return;
    const std::string name = q.get_param_value("name");
    if (!require_local_path(*s, q, r, name)) return;
    const auto allow = remote_path_policy(*s, q);
    std::error_code ec;
    hub::Name hn;
    std::string kind;
    if (!name.empty() && fs::exists(to_path(name), ec)) {
      kind = apps::drafter_kind(name, allow);
    } else if (hub::parse_name(name, &hn)) {
      hub::Repo repo;
      hub::HubOutcome out;
      std::string err;
      if (!hub::describe(hn.repo, hn.revision, &repo, &err, &out, allow)) return hub_error(r, out, err);
      kind = apps::drafter_kind(repo, hn, allow);
    } else {
      return send_error(r, 400, "name: a drafter's path or Hugging Face name", "invalid_request_error");
    }
    send_json(r, 200, {{"name", name}, {"kind", str_or_null(kind)}});
  });
  http.Get("/v1/hub/search", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "loading models")) return;
    const std::string asked = q.get_param_value("q");
    const std::string sort = q.get_param_value("sort");
    const std::string cursor = q.get_param_value("cursor");
    const std::string arch_filter = q.get_param_value("arch");
    const int limit = query_int(q, "limit", 20, 1, 100);
    const std::vector<std::string> known = interfaces::model_architectures();
    std::vector<hub::Found> found;
    hub::HubOutcome out;
    std::string next_cursor, err;
    if (!asked.empty()) {
      // The GGUF repositories the query matches and the safetensors drafters beside them, as the Hub's metadata says
      // they are, paged together (hub_search.h).
      const HubSearchFn hub_search = [](const std::string& query, const std::string& by, int n,
                                        std::vector<hub::Found>* list, std::string* why, const std::string& from,
                                        std::string* next, bool gguf_only, hub::HubOutcome* outcome) {
        return hub::search(query, by, n, list, why, from, next, gguf_only, outcome);
      };
      if (!search_page(hub_search, asked, sort, limit, cursor, &found, &next_cursor, &err, &out))
        return hub_error(r, out, err);
      if (cursor.empty()) {
        // A query naming a repository (org/name): that one first, looked up directly, whether the Hub's search lists
        // it or not (newly published, or matched by its name alone); shown here, it is on no later page.
        hub::Name exact;
        const auto shown = [&] {
          return std::any_of(found.begin(), found.end(),
                             [&](const hub::Found& f) { return repo_key(f.id) == repo_key(exact.repo); });
        };
        const bool named = hub::parse_name(asked, &exact);
        if (named && !shown()) {
          hub::Repo repo;
          std::string e2;
          if (hub::describe(exact.repo, exact.revision, &repo, &e2, nullptr, remote_path_policy(*s, q))) {
            hub::Found f;
            f.id = repo.id;
            f.downloads = repo.info.downloads;
            f.likes = repo.info.likes;
            f.updated = repo.info.updated;
            f.pipeline = repo.info.pipeline;
            f.architecture = repo.info.gguf_architecture;
            f.gated = repo.info.gated;
            f.is_drafter = hub::is_drafter(repo) || repo.info.gguf_architecture == "dflash";
            found.insert(found.begin(), std::move(f));
          }
        }
        if (named && shown()) next_cursor = cursor_excluding(next_cursor, exact.repo);
      }
    } else {
      // Without a query, browse GGUF repositories of every architecture this build runs (or one chosen via `arch`),
      // resuming cleanly across HF batches with a "<skip>:<hf_cursor>" cursor so nothing is skipped or duplicated.
      std::set<std::string> allow;
      if (!arch_filter.empty() && std::find(known.begin(), known.end(), arch_filter) != known.end())
        allow.insert(arch_filter);
      else
        allow.insert(known.begin(), known.end());
      size_t skip = 0;
      std::string hf_cursor;
      if (!cursor.empty()) {
        const size_t colon = cursor.find(':');
        if (colon != std::string::npos) {
          try {
            skip = std::stoull(cursor.substr(0, colon));
          } catch (const std::exception&) {
            skip = 0;
          }
          hf_cursor = cursor.substr(colon + 1);
        } else {
          hf_cursor = cursor;
        }
      }
      constexpr int kMaxBatches = 4;
      for (int step = 0; step < kMaxBatches && int(found.size()) < limit; ++step) {
        const std::string batch_start = hf_cursor;
        std::vector<hub::Found> batch;
        std::string batch_next;
        if (!hub::search("", sort, 100, &batch, &err, batch_start, &batch_next, /*gguf_only=*/true, &out)) {
          if (found.empty()) return hub_error(r, out, err);
          break;
        }
        std::vector<hub::Found> matched;
        for (auto& f : batch)
          if (allow.count(f.architecture) > 0) matched.push_back(std::move(f));
        size_t i = skip;
        for (; i < matched.size() && int(found.size()) < limit; ++i) found.push_back(std::move(matched[i]));
        if (int(found.size()) >= limit) {
          if (i < matched.size()) next_cursor = std::to_string(i) + ":" + batch_start;
          else if (!batch_next.empty()) next_cursor = "0:" + batch_next;
          break;
        }
        skip = 0;
        hf_cursor = batch_next;
        if (hf_cursor.empty()) break;
        if (step + 1 == kMaxBatches) next_cursor = "0:" + hf_cursor;
      }
    }
    std::set<std::string> here;  // repositories with a snapshot in the cache
    for (const hub::Cached& c : hub::cached(remote_path_policy(*s, q))) here.insert(c.repo);
    const std::set<std::string> known_set(known.begin(), known.end());
    ojson models = ojson::array();
    for (const hub::Found& f : found) {
      const bool drafter = f.is_drafter || f.architecture == "dflash";
      const ojson runs = drafter ? ojson(true)
                                 : f.architecture.empty() ? ojson(nullptr) : ojson(known_set.count(f.architecture) > 0);
      models.push_back({{"id", f.id}, {"downloads", f.downloads}, {"likes", f.likes}, {"updated", str_or_null(f.updated)},
                        {"created", str_or_null(f.created)}, {"pipeline", str_or_null(f.pipeline)}, {"gated", f.gated},
                        {"cached", here.count(f.id) > 0}, {"architecture", str_or_null(f.architecture)}, {"runs", runs},
                        {"drafter", drafter}});
    }
    send_json(r, 200,
              {{"query", asked},
               {"family", asked.empty()},
               {"architectures", known},
               {"arch", str_or_null(arch_filter)},
               {"endpoint", hub::endpoint()},
               {"next_cursor", str_or_null(next_cursor)},
               {"models", models}});
  });
  http.Get("/v1/hub/dir", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "loading models")) return;
    const std::string path = q.get_param_value("path");
    if (!require_local_path(*s, q, r, path)) return;
    ojson out;
    std::string err;
    if (!dir_json(*s, q, path, &out, &err)) return send_error(r, 404, err, "not_found");
    send_json(r, 200, out);
  });
  http.Post("/v1/hub/dir", [s](const httplib::Request& q, httplib::Response& r) {
    // The dialog opens on this machine's desktop: of use, and polite, only to someone sitting at it.
    if (!require_access(*s, q, r, Access::kLocalOnly, "opening a folder dialog")) return;
    DialogGuard dialog;
    if (!dialog.acquire()) return send_error(r, 409, "a folder dialog is already open on the server's machine",
                                             "conflict");
    const ojson body = interfaces::parse_json(q.body);
    const std::string title = json_str(body, "title");
    std::string path, err;
    const os::Picked picked =
        os::pick_folder(title.empty() ? "Choose a folder of model files" : title, json_str(body, "start"), &path, &err);
    if (picked == os::Picked::kUnavailable) return send_error(r, 501, err, "not_supported");
    if (picked == os::Picked::kCancelled) return send_json(r, 200, {{"path", nullptr}});
    ojson out;
    if (!dir_json(*s, q, path, &out, &err)) return send_error(r, 404, err, "not_found");
    send_json(r, 200, out);
  });
  http.Get("/v1/hub/cached", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "loading models")) return;
    ojson models = ojson::array();
    const plan::FitRoom room = fit_room(*s);
    for (Listed& l : listing(*s, &q, &room)) models.push_back(std::move(l.json));
    ojson dirs = ojson::array();
    for (const std::string& d : s->models_dirs) dirs.push_back(d);
    const auto cache = hub::resolve_cache_dir();
    send_json(r, 200,
              {{"cache", cache.value},
               {"cache_from", cache.source},
               {"dirs", dirs},
               {"win_paths", kDefaultWindowsPaths},
               {"models", models}});
  });
  http.Delete("/v1/hub/cached", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "loading models")) return;
    const std::string name = q.get_param_value("name");
    if (name.empty()) return send_error(r, 400, "name: a model as GET /v1/hub/cached lists it",
                                        "invalid_request_error");
    std::vector<Listed> all = listing(*s, &q);
    const auto it = std::find_if(all.begin(), all.end(), [&](const Listed& l) { return l.json["name"] == name; });
    if (it == all.end()) return send_error(r, 400, name + " is not among the cache's models", "invalid_request_error");
    if (it->json["source"] == "dir")
      return send_error(
          r, 400, name + " is a file of a model directory of yours: flyx deletes only from the Hugging Face cache",
          "invalid_request_error");
    // When deleting the last model in a snapshot, also reclaim any unreferenced mmproj files in that snapshot
    // (unless currently mounted by the served model).
    int models_in_snap = 0;
    for (const Listed& l : all)
      if (l.json["source"] == "hub" && l.repo == it->repo && l.commit == it->commit) ++models_in_snap;
    std::vector<std::pair<std::string, std::string>> orphan_mmproj;  // (repo-relative path, disk path)
    const auto allow = remote_path_policy(*s, q);
    if (models_in_snap == 1) {
      for (const hub::Cached& c : hub::cached(allow)) {
        if (c.repo != it->repo || c.commit != it->commit) continue;
        for (const hub::RepoFile& f : c.files) {
          if (hub::mmproj_gguf_name(f.path)) {
            const std::string disk = from_path((to_path(c.dir) / to_path(f.path)).make_preferred());
            orphan_mmproj.emplace_back(f.path, disk);
          }
        }
      }
    }
    bool served = false, ok = false;
    uint64_t freed = 0;
    std::string err;
    const bool idle = s->host->with_files_in_use(
        [&](const std::vector<std::string>& used) {
          for (const std::string& f : it->on_disk) served = served || in_use(f, used);
          if (!served) {
            std::vector<std::string> to_remove = it->files;
            for (const auto& [rel, disk] : orphan_mmproj)
              if (!in_use(disk, used)) to_remove.push_back(rel);
            ok = hub::remove_cached(it->repo, it->commit, to_remove, &freed, &err, allow);
          }
        },
        &err);
    if (!idle) return send_error(r, 409, err, "conflict");
    if (served) return send_error(r, 409, name + " is being served: load another model, or unload it, first",
                                  "conflict");
    if (!ok) return send_error(r, 500, err, "server_error");
    std::fprintf(stderr, "flyx-server: deleted %s from the cache (%.1f GB)\n", name.c_str(), double(freed) / 1e9);
    send_json(r, 200, {{"deleted", name}, {"freed", freed}});
  });
  http.Post("/v1/unload", [s](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "loading models")) return;
    std::string err;
    if (!s->host->unload(&err)) return send_error(r, 409, err, "conflict");
    send_json(r, 200, s->host->status());
  });
  http.Post("/v1/shutdown", [s](const httplib::Request& q, httplib::Response& r) {
    // Ending the process is for someone sitting at this machine: nobody else could start it again.
    if (!require_access(*s, q, r, Access::kLocalOnly, "stopping the server")) return;
    std::fprintf(stderr, "flyx-server: stopping (POST /v1/shutdown)\n");
    send_json(r, 200, {{"status", "stopping"}});
    s->stop = true;
  });
  http.Post("/v1/agents/launch", [s](const httplib::Request& q, httplib::Response& r) {
    // The window opens on this machine's desktop, as the folder dialog does: for someone sitting at it.
    if (!require_access(*s, q, r, Access::kLocalOnly, "starting coding agents")) return;
    const ojson body = interfaces::parse_json(q.body);
    if (!body.is_object()) return send_error(r, 400, "request body is not a JSON object", "invalid_request_error");
    const std::string agent = json_str(body, "agent");
    const auto& agents = launch_agents();
    if (std::find(agents.begin(), agents.end(), agent) == agents.end())
      return send_error(r, 400, "agent must be one of: claude, codex", "invalid_request_error");
    const std::string mode = json_str(body, "permission_mode");
    if (body.contains("permission_mode") &&
        (agent != "claude" || (mode != "default" && mode != "acceptEdits" && mode != "auto" && mode != "bypassPermissions")))
      return send_error(
          r, 400, "permission_mode is for Claude Code and must be default, acceptEdits, auto or bypassPermissions",
          "invalid_request_error");
    if (!os::shell_window_supported())
      return send_error(r, 501, "opening a terminal window is supported on Windows only", "not_supported");
    const ModelHost::Served served = s->host->served();
    if (!served.sched) return send_error(r, 409, "no model is served: load one first", "conflict");
    // The server as this request reached it: a loopback address, the agent being on the same machine.
    std::string host = q.local_addr.empty() ? "127.0.0.1" : q.local_addr;
    if (host.find(':') != std::string::npos) host = "[" + host + "]";
    const AgentTarget target{"http://" + host + ":" + std::to_string(q.local_port), served.name,
                             served.sched->max_ctx(), !s->cfg.api_key.empty(), mode};
    const std::string command = agent_powershell(agent, target);
    if (command.empty())
      return send_error(r, 409, "the model id has one of \" & | < > ^ % in it, which cannot be passed to Codex from "
                           "PowerShell: run the command on the page", "conflict");
    std::string dir = json_str(body, "dir"), err;
    if (dir.empty()) {
      DialogGuard dialog;
      if (!dialog.acquire()) return send_error(r, 409, "a folder dialog is already open on the server's machine",
                                               "conflict");
      const os::Picked picked = os::pick_folder(
          agent == "claude" ? "Choose the project folder for Claude Code" : "Choose the project folder for Codex", "", &dir,
          &err);
      if (picked == os::Picked::kUnavailable) return send_error(r, 501, err, "not_supported");
      if (picked == os::Picked::kCancelled) return send_json(r, 200, {{"launched", false}});
    }
    std::error_code ec;
    if (!fs::is_directory(to_path(dir), ec)) return send_error(r, 404, "no such folder: " + dir, "not_found");
    std::vector<std::pair<std::string, std::string>> env;
    if (target.keyed) env.emplace_back("FLYX_KEY", s->cfg.api_key);
    if (!os::open_shell_window(dir, command, env, &err)) return send_error(r, 501, err, "not_supported");
    send_json(r, 200, {{"launched", true}, {"dir", dir}});
  });
  auto device_hint = [s]() -> std::string {
    const ModelHost::Served served = s->host->served();
    if (served.sched) {
      TelemetrySnapshot t;
      flyx_device_stats d{};
      bool ok = false;
      served.sched->telemetry(&t, &d, &ok);
      if (!t.model.device.empty()) return t.model.device;
    }
    if (s->device_probe.is_object() && s->device_probe.contains("name") && s->device_probe["name"].is_string())
      return s->device_probe["name"].get<std::string>();
    return "";
  };
  auto gpu_snapshot_json = [](const GpuAppSnapshot& snap, const char* kind, bool can_close) {
    ojson apps = ojson::array();
    for (const auto& a : snap.apps) {
      apps.push_back({{"id", a.id},
                      {"name", a.name},
                      {"process", a.process_name},
                      {"bytes", a.bytes},
                      {"local_bytes", a.local_bytes},
                      {"processes", a.processes},
                      {"closable", a.closable},
                      {"reason", str_or_null(a.reason)}});
    }
    return ojson{{"kind", kind},
                 {"supported", snap.supported},
                 {"can_close", can_close},
                 {"device", str_or_null(snap.device_name)},
                 {"mem_total", snap.mem_total},
                 {"mem_used", snap.mem_used},
                 {"mem_free", snap.mem_free},
                 {"own_bytes", snap.own_bytes},
                 {"others_bytes", snap.others_bytes},
                 {"system_bytes", snap.system_bytes},
                 {"idle_igpu", str_or_null(snap.idle_igpu)},
                 {"apps", std::move(apps)}};
  };
  http.Get("/v1/device/processes", [s, device_hint, gpu_snapshot_json](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kManage, "inspecting memory usage")) return;
    const std::string kind = q.has_param("kind") ? q.get_param_value("kind") : "vram";
    if (kind != "vram" && kind != "ram") return send_error(r, 400, "kind must be vram or ram", "invalid_request_error");
    r.set_header("Cache-Control", "no-store");
    const bool ram = kind == "ram";
    const GpuAppSnapshot snap = ram ? list_ram_apps() : list_gpu_apps(device_hint());
    refresh_probe_mem(s, ram, snap);
    send_json(r, 200, gpu_snapshot_json(snap, ram ? "ram" : "vram", from_this_machine(q)));
  });
  http.Post("/v1/device/close", [s, device_hint, gpu_snapshot_json](const httplib::Request& q, httplib::Response& r) {
    if (!require_access(*s, q, r, Access::kLocalOnly, "closing applications")) return;
    const ojson body = interfaces::parse_json(q.body);
    if (!body.is_object()) return send_error(r, 400, "request body is not a JSON object", "invalid_request_error");
    if (!body.contains("id") || !body["id"].is_string() || body["id"].get<std::string>().empty())
      return send_error(r, 400, "id: an application id from GET /v1/device/processes", "invalid_request_error");
    bool force = false;
    if (body.contains("force") && !body["force"].is_null()) {
      if (!body["force"].is_boolean()) return send_error(r, 400, "force: true or false", "invalid_request_error");
      force = body["force"].get<bool>();
    }
    std::string kind = "vram";
    if (body.contains("kind") && !body["kind"].is_null()) {
      if (!body["kind"].is_string()) return send_error(r, 400, "kind must be vram or ram", "invalid_request_error");
      kind = body["kind"].get<std::string>();
      if (kind != "vram" && kind != "ram") return send_error(r, 400, "kind must be vram or ram",
                                                             "invalid_request_error");
    }
    const bool ram = kind == "ram";
    const GpuCloseResult res =
        ram ? close_ram_app(body["id"].get<std::string>(), force) : close_gpu_app(device_hint(), body["id"].get<std::string>(), force);
    refresh_probe_mem(s, ram, res.snapshot);
    if (res.status == CloseStatus::kUnsupported)
      return send_error(r, 501, "closing applications is not supported on this system", "not_supported");
    if (res.status == CloseStatus::kNotFound)
      return send_error(r, 404, "that application is no longer listed", "not_found");
    if (res.status == CloseStatus::kForbidden)
      return send_error(r, 403, "that application is protected and cannot be closed from FLYX", "permission_error");
    if (res.status == CloseStatus::kAccessDenied)
      return send_error(r, 403, "permission denied: close that application manually", "permission_error");
    const char* status = res.status == CloseStatus::kClosed   ? "closed"
                       : res.status == CloseStatus::kNoWindow ? "no_window"
                                                              : "still_running";
    send_json(r, 200, {{"status", status},
                       {"windows_signaled", res.windows_signaled},
                       {"name", res.app_name},
                       {"snapshot", gpu_snapshot_json(res.snapshot, ram ? "ram" : "vram", true)}});
  });
}

}  // namespace flyx::server
