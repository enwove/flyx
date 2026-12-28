// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The models a load can name, as the dashboard's panel lists them: those of a Hub repository, of the Hugging Face
// cache, and of this machine's folders.
#pragma once

#include <string>
#include <vector>

#include "apps/flyx-server/server.h"

namespace flyx::server {

// One model of GET /v1/hub/cached, and what deleting it takes.
struct Listed {
  ojson json;
  std::string repo, commit;          // hub: the snapshot it is in
  std::vector<std::string> files;    // hub: its files, as paths in the repository
  std::vector<std::string> on_disk;  // its files on disk
  bool vision = true;                // a model of an architecture this build reads a projector beside
};

// What GET /v1/hub/cached lists: the cache's snapshots, refs/main's first, a file under one path once (refs/main's
// copy, else the newest snapshot's); then the model directories' files.  `req`: whose request it answers, null for the
// server's own use; `room`: this machine's, for each GGUF's fit, null for none.
std::vector<Listed> listing(const Server& s, const httplib::Request* req = nullptr,
                            const plan::FitRoom* room = nullptr);

// What GET /v1/hub/dir answers for a folder (or a model file) of this machine; "" asks where to start from.
bool dir_json(const Server& s, const httplib::Request& req, const std::string& asked, ojson* out, std::string* err);

// What GET /v1/hub/files answers for a repository.
ojson repo_json(const hub::Repo& r, const apps::PathAllowFn& allow = {}, const plan::FitRoom* room = nullptr);

}  // namespace flyx::server
