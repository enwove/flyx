// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the Hub offers: its repositories by name or by popularity, the LoRA adapters made for a model, the kind of a
// drafter, and which Hub the server asks.
//
//   GET /v1/hub/config    current Hugging Face Hub endpoint, default endpoint, source ("setting", "HF_ENDPOINT",
//                         "default"), and offline flag
//   POST /v1/hub/config   {"endpoint": URL or ""} sets or resets the Hub endpoint (persisted to serve.json)
//   GET /v1/hub/search?q=TEXT&sort=trending|downloads|likes|updated|created&limit=N&cursor=C&arch=A   the Hub's
//                         repositories with GGUF files and, beside them, the safetensors drafters the Hub's metadata
//                         names (hub_search.h); without q, filtered to the architectures this build runs (optionally
//                         narrowed to arch=A); paginated via next_cursor
//   GET /v1/hub/drafter?name=NAME   the drafter a path or a Hub name holds, as its own fields say: {"name", "kind"}
//                         (an uncached Hub GGUF's header read from its first bytes, the file not fetched); 400 for
//                         neither, 404 for a Hub name the Hub does not have
//   GET /v1/hub/loras?base=ORG/NAME | model=NAME&cursor=C   the LoRA adapters the Hub files as made for a base model
//                         (its model cards' base_model): for base, or for the model card's base of model (a Hub name
//                         or a file of the cache; the base the page loads with), the most downloaded first
//   GET /v1/hub/lora?repo=ORG/NAME[@REV]   a repository's adapters (each folder with an adapter_config.json), their
//                         rank, scale and linears, and whether --lora takes each (null "why": yes): its config (at
//                         most 1 MiB) and its safetensors header (two ranged requests) checked as a load checks them,
//                         read into memory (the cache is left as it was)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <future>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "apps/flyx-server/hub_search.h"
#include "apps/flyx-server/manage_routes.h"
#include "core/interfaces/chat.h"
#include "core/interfaces/model.h"
#include "core/modelfile/readers.h"
#include "core/os/env.h"
#include "core/os/path.h"

namespace flyx::server {

namespace {

namespace fs = std::filesystem;

using os::from_path;
using os::to_path;

bool on_disk(const std::string& path) {
  std::error_code ec;
  return fs::exists(to_path(path), ec);
}

// The Hub's failure as this server's answer.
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

// --- which Hub ---

ojson config_json() {
  const auto endpoint = hub::resolve_endpoint();
  return {{"endpoint", endpoint.value},
          {"default_endpoint", hub::kDefaultEndpoint},
          {"source", endpoint.source},
          {"offline", hub::offline()}};
}

void hub_config(Server& /*s*/, const httplib::Request& /*q*/, httplib::Response& r) {
  send_json(r, 200, config_json());
}

void set_hub_config(Server& /*s*/, const httplib::Request& q, httplib::Response& r) {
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
  send_json(r, 200, config_json());
}

// --- its repositories ---

// `asked` names a repository (org/name): that one first on a first page, looked up directly, whether the Hub's search
// lists it or not (newly published, or matched by its name alone); shown here, it is on no later page.
void show_named_first(const std::string& asked, const apps::PathAllowFn& allow, std::vector<hub::Found>* found,
                      std::string* next_cursor) {
  hub::Name exact;
  if (!hub::parse_name(asked, &exact)) return;
  const auto shown = [&] {
    return std::any_of(found->begin(), found->end(),
                       [&](const hub::Found& f) { return repo_key(f.id) == repo_key(exact.repo); });
  };
  hub::Repo repo;
  std::string why;
  if (!shown() && hub::describe(exact.repo, exact.revision, &repo, &why, nullptr, allow)) {
    hub::Found f;
    f.id = repo.id;
    f.downloads = repo.info.downloads;
    f.likes = repo.info.likes;
    f.updated = repo.info.updated;
    f.pipeline = repo.info.pipeline;
    f.architecture = repo.info.gguf_architecture;
    f.gated = repo.info.gated;
    f.is_drafter = hub::is_drafter(repo) || repo.info.gguf_architecture == "dflash";
    found->insert(found->begin(), std::move(f));
  }
  if (shown()) *next_cursor = cursor_excluding(*next_cursor, exact.repo);
}

// A repository as a page lists it.  `runs`: the architectures this build runs; `here`: repositories with a snapshot
// in the cache.
ojson found_json(const hub::Found& f, const std::set<std::string>& runs, const std::set<std::string>& here) {
  const bool drafter = f.is_drafter || f.architecture == "dflash";
  const ojson runs_it = drafter                  ? ojson(true)
                        : f.architecture.empty() ? ojson(nullptr)
                                                 : ojson(runs.count(f.architecture) > 0);
  return {{"id", f.id}, {"downloads", f.downloads}, {"likes", f.likes}, {"updated", str_or_null(f.updated)},
          {"created", str_or_null(f.created)}, {"pipeline", str_or_null(f.pipeline)}, {"gated", f.gated},
          {"cached", here.count(f.id) > 0}, {"architecture", str_or_null(f.architecture)}, {"runs", runs_it},
          {"drafter", drafter}};
}

void search_hub(Server& s, const httplib::Request& q, httplib::Response& r) {
  const std::string asked = q.get_param_value("q"), sort = q.get_param_value("sort");
  const std::string cursor = q.get_param_value("cursor"), arch = q.get_param_value("arch");
  const int limit = query_int(q, "limit", 20, 1, 100);
  const std::vector<std::string> known = interfaces::model_architectures();
  const std::set<std::string> runs(known.begin(), known.end());
  const HubSearchFn ask_hub = hub::search;
  std::vector<hub::Found> found;
  hub::HubOutcome out;
  std::string next_cursor, err;
  const bool answered =
      asked.empty() ? browse_page(ask_hub, runs.count(arch) ? std::set<std::string>{arch} : runs, sort, limit, cursor,
                                  &found, &next_cursor, &err, &out)
                    : search_page(ask_hub, asked, sort, limit, cursor, &found, &next_cursor, &err, &out);
  if (!answered) return hub_error(r, out, err);
  const auto allow = remote_path_policy(s, q);
  if (!asked.empty() && cursor.empty()) show_named_first(asked, allow, &found, &next_cursor);
  std::set<std::string> here;
  for (const hub::Cached& c : hub::cached(allow)) here.insert(c.repo);
  ojson models = ojson::array();
  for (const hub::Found& f : found) models.push_back(found_json(f, runs, here));
  send_json(r, 200,
            {{"query", asked},
             {"family", asked.empty()},
             {"architectures", known},
             {"arch", str_or_null(arch)},
             {"endpoint", hub::endpoint()},
             {"next_cursor", str_or_null(next_cursor)},
             {"models", models}});
}

void drafter_kind(Server& s, const httplib::Request& q, httplib::Response& r) {
  const std::string name = q.get_param_value("name");
  if (!require_local_path(s, q, r, name)) return;
  const auto allow = remote_path_policy(s, q);
  std::error_code ec;
  hub::Name hn;
  std::string kind;
  if (!name.empty() && fs::exists(to_path(name), ec)) {
    kind = apps::drafter_kind(name, allow);
  } else if (hub::parse_name(name, &hn)) {
    hub::Repo repo;
    if (!describe_repo(hn, allow, r, &repo)) return;
    kind = apps::drafter_kind(repo, hn, allow);
  } else {
    return send_error(r, 400, "name: a drafter's path or Hugging Face name", "invalid_request_error");
  }
  send_json(r, 200, {{"name", name}, {"kind", str_or_null(kind)}});
}

// --- LoRA adapters ---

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

void loras_for(Server& s, const httplib::Request& q, httplib::Response& r) {
  const auto allow = remote_path_policy(s, q);
  std::string base = q.get_param_value("base"), from = "asked";
  if (base.empty() && q.has_param("model")) {
    const std::string model = q.get_param_value("model");
    if (!require_local_path(s, q, r, model)) return;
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
}

// What a repository says of one of its adapters.
struct AdapterFacts {
  modelfile::PeftConfig config;
  std::string why;  // --lora does not take it: why not
  std::vector<std::string> linears;
  int layers = 0;
};

// An adapter read where it is: its config (at most 1 MiB, enough for large per-layer rank/alpha patterns) and its
// weights' header, into memory alone.  The Hub's files are anyone's: every string of them is checked before it is shown
// (modelfile::peft_config_ok, peft_header_ok).
AdapterFacts read_adapter(const hub::Repo& repo, const hub::AdapterFolder& a, const apps::PathAllowFn& allow) {
  AdapterFacts out;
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
}

// Four at a time: a request's threads and the Hub's connections bounded.
std::vector<AdapterFacts> read_adapters(const hub::Repo& repo, const std::vector<hub::AdapterFolder>& folders,
                                        const apps::PathAllowFn& allow) {
  constexpr size_t kReadsAtOnce = 4;
  std::vector<AdapterFacts> out;
  while (out.size() < folders.size()) {
    std::vector<std::future<AdapterFacts>> reads;
    for (size_t i = out.size(); i < std::min(folders.size(), out.size() + kReadsAtOnce); ++i)
      reads.push_back(std::async(std::launch::async, read_adapter, std::cref(repo), std::cref(folders[i]),
                                 std::cref(allow)));
    for (auto& read : reads) out.push_back(read.get());
  }
  return out;
}

ojson adapter_json(const hub::AdapterFolder& a, const AdapterFacts& facts, const std::string& revision) {
  const modelfile::PeftConfig& c = facts.config;
  const bool ok = c.rank > 0 || c.max_rank > 0;
  const int rank = c.rank > 0 ? c.rank : c.max_rank;
  const bool has_scale = ok && std::isfinite(c.scale) && c.scale != 0.0;
  return {{"folder", a.folder}, {"name", a.name + (revision == "main" ? "" : "@" + revision)},
          {"rank", ok ? ojson(rank) : ojson()}, {"scale", has_scale ? ojson(c.scale) : ojson()},
          {"base", str_or_null(c.base)}, {"targets", c.targets}, {"linears", facts.linears}, {"layers", facts.layers},
          {"size", a.weights ? ojson(a.weights->size) : ojson()}, {"why", str_or_null(facts.why)}};
}

void loras_in(Server& s, const httplib::Request& q, httplib::Response& r) {
  hub::Name name;
  if (!q.has_param("repo") || !hub::parse_name(q.get_param_value("repo"), &name) || !name.quant.empty())
    return send_error(r, 400, "repo: a Hugging Face repository, org/name[@REV]", "invalid_request_error");
  const auto allow = remote_path_policy(s, q);
  hub::Repo repo;
  if (!describe_repo(name, allow, r, &repo)) return;
  std::vector<hub::AdapterFolder> found = hub::adapter_folders(repo.id, repo.files);
  if (found.size() > 32) found.resize(32);
  const std::vector<AdapterFacts> facts = read_adapters(repo, found, allow);
  ojson adapters = ojson::array();
  for (size_t i = 0; i < found.size(); ++i) adapters.push_back(adapter_json(found[i], facts[i], name.revision));
  send_json(r, 200, {{"repo", repo.id}, {"revision", repo.revision}, {"adapters", adapters}});
}

}  // namespace

bool describe_repo(const hub::Name& name, const apps::PathAllowFn& allow, httplib::Response& res, hub::Repo* repo) {
  hub::HubOutcome out;
  std::string err;
  if (hub::describe(name.repo, name.revision, repo, &err, &out, allow)) return true;
  return hub_error(res, out, err), false;
}

void add_hub_routes(httplib::Server& http, Server* s) {
  http.Get("/v1/hub/config", gated(s, Access::kManage, "configuring Hugging Face", hub_config));
  http.Post("/v1/hub/config", gated(s, Access::kLocalOrKeyed, "configuring Hugging Face", set_hub_config));
  http.Get("/v1/hub/search", gated(s, Access::kManage, "loading models", search_hub));
  http.Get("/v1/hub/drafter", gated(s, Access::kManage, "loading models", drafter_kind));
  http.Get("/v1/hub/loras", gated(s, Access::kManage, "loading models", loras_for));
  http.Get("/v1/hub/lora", gated(s, Access::kManage, "loading models", loras_in));
}

}  // namespace flyx::server
