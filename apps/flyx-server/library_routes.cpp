// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The models a load can name: a repository's files, this machine's folders, and what is on it already.
//
//   GET /v1/hub/files?repo=ORG/NAME   a repository's models: its GGUFs by quantization with their sizes (and which
//                         are in the cache already), its .flyx tiers (flyx pack's) the same way, its MTP file, the
//                         drafters verified for it, what the Hub says of it (downloads, license, its GGUFs'
//                         architecture) and whether this build runs that
//   GET /v1/hub/dir?path=PATH   a folder of this machine: the folders in it, and the model files in it and two folders
//                         down, as names the panel can load; a model file's own path lists that file.  Without
//                         path: where to start from (the model directories, the home directory, on Windows the disks)
//   GET /v1/hub/cached    the models on this machine, as names the panel can load: every snapshot of the Hugging Face
//                         cache's repositories, and the model files in --models-dir / FLYX_MODELS_DIR; a model's
//                         verified drafters (known_drafters), a drafter's kind (drafter_kind); LoRA adapters
//                         (kind "lora") among them, named as "lora" takes them
//   DELETE /v1/hub/cached?name=NAME   deletes a model the cache holds (never a file of those directories), unless it
//                         is being served or a load is under way: 409
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "apps/flyx-server/manage_routes.h"
#include "apps/flyx-server/model_library.h"
#include "core/os/path.h"

namespace flyx::server {

namespace {

namespace fs = std::filesystem;

using os::from_path;
using os::to_path;

void repo_files(Server& s, const httplib::Request& q, httplib::Response& r) {
  hub::Name name;
  if (!q.has_param("repo") || !hub::parse_name(q.get_param_value("repo"), &name))
    return send_error(r, 400, "repo: a Hugging Face repository, org/name", "invalid_request_error");
  const auto allow = remote_path_policy(s, q);
  hub::Repo repo;
  hub::HubOutcome out;
  std::string err;
  if (!hub::describe(name.repo, name.revision, &repo, &err, &out, allow)) return hub_error(r, out, err);
  const plan::FitRoom room = fit_room(s);
  send_json(r, 200, repo_json(repo, allow, &room));
}

void list_dir(Server& s, const httplib::Request& q, httplib::Response& r) {
  const std::string path = q.get_param_value("path");
  if (!require_local_path(s, q, r, path)) return;
  ojson out;
  std::string err;
  if (!dir_json(s, q, path, &out, &err)) return send_error(r, 404, err, "not_found");
  send_json(r, 200, out);
}

void list_cached(Server& s, const httplib::Request& q, httplib::Response& r) {
  ojson models = ojson::array();
  const plan::FitRoom room = fit_room(s);
  for (Listed& l : listing(s, &q, &room)) models.push_back(std::move(l.json));
  ojson dirs = ojson::array();
  for (const std::string& d : s.models_dirs) dirs.push_back(d);
  const auto cache = hub::resolve_cache_dir();
  send_json(r, 200,
            {{"cache", cache.value},
             {"cache_from", cache.source},
             {"dirs", dirs},
             {"win_paths", kDefaultWindowsPaths},
             {"models", models}});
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

struct OnDisk {
  std::string path, disk;  // in the repository; on this machine
};

// The vision projectors deleting `gone` leaves without a model: its snapshot's, where it is the last model there.
std::vector<OnDisk> orphaned_projectors(const std::vector<Listed>& all, const Listed& gone,
                                        const apps::PathAllowFn& allow) {
  const auto models = std::count_if(all.begin(), all.end(), [&](const Listed& l) {
    return l.json["source"] == "hub" && l.repo == gone.repo && l.commit == gone.commit;
  });
  if (models != 1) return {};
  std::vector<OnDisk> out;
  for (const hub::Cached& c : hub::cached(allow)) {
    if (c.repo != gone.repo || c.commit != gone.commit) continue;
    for (const hub::RepoFile& f : c.files)
      if (hub::mmproj_gguf_name(f.path))
        out.push_back({f.path, from_path((to_path(c.dir) / to_path(f.path)).make_preferred())});
  }
  return out;
}

void delete_cached(Server& s, const httplib::Request& q, httplib::Response& r) {
  const std::string name = q.get_param_value("name");
  if (name.empty()) return send_error(r, 400, "name: a model as GET /v1/hub/cached lists it",
                                      "invalid_request_error");
  std::vector<Listed> all = listing(s, &q);
  const auto it = std::find_if(all.begin(), all.end(), [&](const Listed& l) { return l.json["name"] == name; });
  if (it == all.end()) return send_error(r, 400, name + " is not among the cache's models", "invalid_request_error");
  if (it->json["source"] == "dir")
    return send_error(
        r, 400, name + " is a file of a model directory of yours: flyx deletes only from the Hugging Face cache",
        "invalid_request_error");
  const auto allow = remote_path_policy(s, q);
  const std::vector<OnDisk> orphans = orphaned_projectors(all, *it, allow);
  bool served = false, ok = false;
  uint64_t freed = 0;
  std::string err;
  const bool idle = s.host->with_files_in_use(
      [&](const std::vector<std::string>& used) {
        for (const std::string& f : it->on_disk) served = served || in_use(f, used);
        if (!served) {
          std::vector<std::string> to_remove = it->files;
          for (const OnDisk& o : orphans)
            if (!in_use(o.disk, used)) to_remove.push_back(o.path);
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
}

}  // namespace

void add_library_routes(httplib::Server& http, Server* s) {
  http.Get("/v1/hub/files", gated(s, Access::kManage, "loading models", repo_files));
  http.Get("/v1/hub/dir", gated(s, Access::kManage, "loading models", list_dir));
  http.Get("/v1/hub/cached", gated(s, Access::kManage, "loading models", list_cached));
  http.Delete("/v1/hub/cached", gated(s, Access::kManage, "loading models", delete_cached));
}

}  // namespace flyx::server
