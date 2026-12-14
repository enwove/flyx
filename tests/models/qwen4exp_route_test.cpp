// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Qwen4's tree route as open_model gives it (models/qwen4exp/qwen4exp.cpp: model_tree, generate_tree_manifest,
// resource_manifest), on the tiny qwen4exp fixtures (tests/e2e/make_qwen4exp.py: separate and merged routed gate/up,
// hyper-connections with PLE, a plain residual, a dense FFN) and, opt-in, a real Qwen4 GGUF mapped read-only:
//   - on the route (no drafter, no vision encoder, no adapter, no taps): one tree, the same on every call, whose
//     manifests are the model-private generator's (models/qwen4exp/model_tree.h) on the request's own K/V geometry,
//     objects and steps alike; an MTP layer the file holds and no drafter was made of keeps the route;
//   - MTP and DFlash2 share the target tree. Off the route: a DSpark companion: no tree, and a manifest neither
//     stated nor refused;
//   - a vision encoder (mmproj) keeps the route: the description only gains the encoder's own weights and blocks, the
//     tree, objects and steps stay those of --no-vision, and every stated manifest (prefill, round, speculation, q8
//     draft workspace, the load's target weights) holds the encoder as one fixed weight object (role
//     vision_encoder) its load path pays; a refused one holds none;
//   - refusals on the route, each with its reason and nothing stated: no geometry (what a request of the cpu_ref or
//     legacy load path carries), a geometry of another cache count, a tiered or unknown home, too few positions,
//     speculation, indexed attention, layer by layer, Mode B, a wider round;
//   - Mode A pass by pass (embed, one step a layer, head: 42 a pass on 40 layers), plain one-row rounds, kv_draft
//     allowed with no draft object;
//   - prefill and decode of one session, at any position, name the same weight and K/V objects (keys and bytes);
//   - K/V homes: paged (two kv_exact objects a visit of the session's kv_cap slots), the session's own (paged K/V
//     OFF: none), hosted QSA (none on a QSA visit);
//   - expert groups of 1 (the engine's default on the route) and 8 over the same bytes;
//   - nothing fixed counted twice: no graph, recurrent state, draft K/V or drafter object, the weights the trunk's
//     (the PLE table apart: reconcile_qwen4_manifest's ledger).
//
//   qwen4exp_route_test <qwen4exp assets dir> [a real Qwen4 GGUF's first shard: the session of --ctx 8192 --kv 16
//   --no-spec --ple disk --ple-hot-mb 0 --no-vision]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/interfaces/resource_manifest.h"
#include "core/modelfile/modelfile.h"
#include "models/common/decoder_tree.h"
#include "models/drafters/drafter_tree.h"
#include "models/model.h"
#include "models/qwen4exp/model_tree.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::GeneratedManifest;
using interfaces::KvHome;
using interfaces::ManifestGenOptions;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::SessionKvGeometry;
using interfaces::StepGranularity;
using interfaces::StepKind;
using models::qwen4exp::Qwen4Manifest;
using models::qwen4exp::Qwen4Trunk;
using models::qwen4exp::TrunkLayer;

namespace {

using Geometry = std::shared_ptr<const SessionKvGeometry>;

// The description's target caches in the ABI 90 order (its non-draft K/V states in state order) and the attention
// block reading each, from the description alone.
struct TargetCache {
  int state = -1;
  int block = -1;
  bool qsa = false;
  int n_kv = 0, head_dim = 0;
};

std::vector<TargetCache> target_caches(const flyx_model_desc& d) {
  std::vector<TargetCache> out;
  std::vector<int> ord(size_t(std::max(d.n_states, 0)), -1);
  for (int s = 0; s < d.n_states; ++s)
    if (d.states[s].kind == FLYX_STATE_KV && !d.states[s].draft) {
      ord[size_t(s)] = int(out.size());
      out.push_back({s});
    }
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& k = d.blocks[b];
    if (k.kind != FLYX_BLOCK_ATTN || k.attn.kv < 0 || k.attn.kv >= d.n_states || ord[size_t(k.attn.kv)] < 0) continue;
    TargetCache& c = out[size_t(ord[size_t(k.attn.kv)])];
    c.block = b;
    c.qsa = k.attn.has_indexer != 0;
    c.n_kv = k.attn.n_kv;
    c.head_dim = k.attn.head_dim;
  }
  return out;
}

// Every cache paged; every one in the session's own memory (FLYX_PAGED_KV_OFF); the QSA ones hosted, the rest paged.
enum class Homes { paged, off, hosted };

const char* homes_name(Homes h) { return h == Homes::paged ? "paged" : h == Homes::off ? "OFF" : "hosted QSA"; }

std::vector<KvHome> homes(const std::vector<TargetCache>& caches, Homes h) {
  std::vector<KvHome> out;
  for (const TargetCache& c : caches)
    out.push_back(h == Homes::off ? KvHome::arena : h == Homes::hosted && c.qsa ? KvHome::hosted_qsa : KvHome::paged);
  return out;
}

// The geometry as the test gives it (never one read from a backend): a CUDA session of --ctx `ctx` without wide rounds
// holds max_ctx + 2 FLYX_MAX_ROWS positions (flyx_seq::cap).
Geometry geometry(int64_t kv_cap, int rows_cap, int wide_rows, std::vector<KvHome> cache_home) {
  auto g = std::make_shared<SessionKvGeometry>();
  g->kv_cap = kv_cap;
  g->rows_cap = rows_cap;
  g->wide_rows = wide_rows;
  g->cache_home = std::move(cache_home);
  return g;
}

struct Session {
  int64_t ctx = 0;  // --ctx: the requests' capacity
  bool kv_fp8 = true;
  int group = 1;    // experts an expert_group object holds (the engine asks 1 on the tree route)
  Geometry g;
};

Session session(int64_t ctx, bool kv_fp8, int group, const std::vector<TargetCache>& caches, Homes h,
                int rows_cap = 512) {
  return {ctx, kv_fp8, group, geometry(ctx + 2 * FLYX_MAX_ROWS, rows_cap, FLYX_MAX_ROWS, homes(caches, h))};
}

ManifestRequest prefill(const Session& s, int rows, int pass_rows, int64_t pos) {
  ManifestRequest r;
  r.phase = ManifestPhase::prefill;
  r.order = ManifestOrder::pass_by_pass;
  r.rows = rows;
  r.pass_rows = pass_rows;
  r.pos_begin = pos;
  r.context = s.ctx;
  r.round_rows = 1;  // BoundModelTree::make_request's on a prefill
  r.kv_fp8 = s.kv_fp8;
  r.kv_draft = true;  // the engine's unless --kv-method exact: a permission, nothing declared for it
  r.expert_group = s.group;
  r.kv_geometry = s.g;
  return r;
}

// A plain round (core's: rows = pass_rows = round_rows = 1) at `pos` (0: the capacity case, at the context's end).
ManifestRequest round_at(const Session& s, int64_t pos) {
  ManifestRequest r = prefill(s, 1, 1, pos);
  r.phase = ManifestPhase::decode;
  r.round_rows = 1;
  return r;
}

int passes_of(const ManifestRequest& r) {
  if (r.phase == ManifestPhase::decode) return 1;
  const int p = r.pass_rows > 0 ? std::min(r.pass_rows, r.rows) : r.rows;
  return (r.rows + p - 1) / p;
}

int count_kind(const ResourceManifest& m, ObjectKind k) {
  return int(std::count_if(m.objects.begin(), m.objects.end(), [&](const auto& o) { return o.kind == k; }));
}

uint64_t sum_kind(const ResourceManifest& m, ObjectKind k) {
  uint64_t s = 0;
  for (const auto& o : m.objects)
    if (o.kind == k) s += o.bytes;
  return s;
}

// Fixed objects of this role (a weight the load pays, such as the vision encoder's), matched by role alone.
int count_role(const ResourceManifest& m, interfaces::FixedWeightRole role) {
  return int(std::count_if(m.fixed_objects.begin(), m.fixed_objects.end(),
                           [&](const auto& o) { return o.fixed_role == role; }));
}

bool is_weight(ObjectKind k) {
  return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
         k == ObjectKind::head_weights;
}

// The first difference between two manifests ("" when they are the same, objects, steps and refusal).
std::string differ(const ResourceManifest& a, const ResourceManifest& b) {
  if (a.refusal != b.refusal) return "refusal '" + a.refusal + "' vs '" + b.refusal + "'";
  if (a.visits != b.visits) return "visits";
  if (a.objects.size() != b.objects.size())
    return "objects " + std::to_string(a.objects.size()) + " vs " + std::to_string(b.objects.size());
  for (size_t i = 0; i < a.objects.size(); ++i) {
    const auto &x = a.objects[i], &y = b.objects[i];
    if (std::tie(x.id, x.name, x.kind, x.owner.kind, x.owner.index, x.scope, x.session_id, x.bytes, x.part, x.slices,
                 x.persistent, x.key, x.expert_first, x.expert_count, x.prior_heat, x.prior_host_valid_bytes) !=
        std::tie(y.id, y.name, y.kind, y.owner.kind, y.owner.index, y.scope, y.session_id, y.bytes, y.part, y.slices,
                 y.persistent, y.key, y.expert_first, y.expert_count, y.prior_heat, y.prior_host_valid_bytes))
      return "object " + std::to_string(i) + " (" + x.name + " vs " + y.name + ")";
  }
  if (a.steps.size() != b.steps.size())
    return "steps " + std::to_string(a.steps.size()) + " vs " + std::to_string(b.steps.size());
  for (size_t i = 0; i < a.steps.size(); ++i) {
    const auto &x = a.steps[i], &y = b.steps[i];
    const std::string at = "step " + std::to_string(i) + " (" + x.name + ")";
    if (std::tie(x.kind, x.name, x.visit, x.physical_layer, x.chunk, x.slice, x.rows, x.pos_begin, x.phase,
                 x.workspace_carry_bytes) != std::tie(y.kind, y.name, y.visit, y.physical_layer, y.chunk, y.slice,
                                                      y.rows, y.pos_begin, y.phase, y.workspace_carry_bytes) ||
        x.workspace_bytes() != y.workspace_bytes() || x.workspace_ops.size() != y.workspace_ops.size())
      return at;
    if (x.uses.size() != y.uses.size()) return at + " uses";
    for (size_t u = 0; u < x.uses.size(); ++u) {
      const auto &p = x.uses[u], &q = y.uses[u];
      if (std::tie(p.object, p.slice, p.bytes, p.access, p.write_bytes, p.read_in_place_bytes, p.offset,
                   p.write_offset) != std::tie(q.object, q.slice, q.bytes, q.access, q.write_bytes,
                                               q.read_in_place_bytes, q.offset, q.write_offset))
        return at + " use " + std::to_string(u);
    }
  }
  return "";
}

std::string differ_tree(const ModuleNode& a, const ModuleNode& b, const std::string& at = "root") {
  if (a.id != b.id || a.name != b.name || a.kind != b.kind || a.physical_layer != b.physical_layer ||
      a.expert_index != b.expert_index || a.iterations != b.iterations || a.weights.size() != b.weights.size() ||
      a.states.size() != b.states.size() || a.children.size() != b.children.size())
    return at + " (" + a.name + " vs " + b.name + ")";
  for (size_t i = 0; i < a.weights.size(); ++i)
    if (a.weights[i].bytes != b.weights[i].bytes || a.weights[i].kind != b.weights[i].kind)
      return at + " weight " + std::to_string(i);
  for (size_t i = 0; i < a.children.size(); ++i)
    if (std::string w = differ_tree(a.children[i], b.children[i], at + "/" + a.children[i].name); !w.empty()) return w;
  return "";
}

size_t tree_nodes(const ModuleNode& n) {
  size_t c = 1;
  for (const auto& ch : n.children) c += tree_nodes(ch);
  return c;
}

// The objects every manifest of one session shares whatever the request: weights and K/V, by key.
std::map<uint64_t, std::tuple<int, uint64_t, std::string>> persistent(const ResourceManifest& m) {
  std::map<uint64_t, std::tuple<int, uint64_t, std::string>> out;
  for (const auto& o : m.objects)
    if (is_weight(o.kind) || o.kind == ObjectKind::kv_exact) out[o.key] = {int(o.kind), o.bytes, o.name};
  return out;
}

// Every object of a manifest the route compacted keeps its name and its provenance, whatever was left out before or
// after it: a name, one provenance entry an object naming it, its node on a chain from the tree's root, and for a
// weight or K/V object the node, layer, or visit it is owned by.  Checked on each manifest alone, so requests that
// all lost the same names or ancestors still fail here (persistent() would compare them equal).
void check_names_and_provenance(const std::string& at, const GeneratedManifest& g, int root_id) {
  const ResourceManifest& m = g.manifest;
  bool named = true, provenance = g.provenance.size() == m.objects.size(), owners = provenance;
  std::string first;
  auto note = [&](size_t i, const char* what) {
    if (first.empty())
      first = " (object " + std::to_string(i) + " '" + m.objects[i].name + "': " + what + ")";
  };
  for (size_t i = 0; i < m.objects.size(); ++i) {
    const auto& o = m.objects[i];
    if (o.name.empty()) {
      named = false;
      note(i, "no name");
    }
    if (i >= g.provenance.size()) continue;
    const interfaces::ObjectProvenance& p = g.provenance[i];
    const std::vector<int>& anc = p.ancestor_node_ids;
    if (p.object_id != int(i) || p.node_id < 0 || anc.empty() || anc.front() != root_id ||
        std::find(anc.begin(), anc.end(), p.node_id) == anc.end()) {
      provenance = false;
      note(i, "provenance id, node, or ancestor chain");
    }
    if (!is_weight(o.kind) && o.kind != ObjectKind::kv_exact) continue;
    const bool owned = o.kind == ObjectKind::embed_weights   ? p.node_kind == ModuleKind::embed
                       : o.kind == ObjectKind::head_weights  ? p.node_kind == ModuleKind::head
                       : o.owner.kind == OwnerKind::layer    ? p.physical_layer == o.owner.index
                       : o.owner.kind == OwnerKind::visit    ? p.visit == o.owner.index
                                                             : true;
    if (!owned) {
      owners = false;
      note(i, "provenance owner");
    }
  }
  check(named, at + ": every object keeps its name" + first);
  check(provenance, at + ": one provenance entry an object (" + std::to_string(g.provenance.size()) + " for " +
                        std::to_string(m.objects.size()) + "), each on a chain from the root to its node" + first);
  check(owners, at + ": each weight and K/V object's provenance names its owner (embed, head, layer, visit)" + first);
}

// What open_model gave, and the model-private reading of the same description and programs, to compare with.
struct Opened {
  std::unique_ptr<interfaces::Model> model;
  Qwen4Trunk trunk;
  ModuleNode ref_tree;
  std::vector<TargetCache> caches;
};

// The Decoder's manifest is the model-private generator's on the same request, through either override.
GeneratedManifest route(const std::string& at, const Opened& o, const ManifestRequest& r,
                        const ManifestGenOptions& opts = {}) {
  GeneratedManifest got = o.model->generate_tree_manifest(r, opts);
  const Qwen4Manifest want = models::qwen4exp::generate_qwen4_manifest(o.ref_tree, o.trunk, r, opts);
  const std::string d = differ(got.manifest, want.gen.manifest);
  check(d.empty(), at + ": generate_tree_manifest is the model-private generator's on the request's geometry: " + d);
  if (opts.granularity == StepGranularity::layer_visit && opts.expert_group_size == 0) {
    const std::string e = differ(o.model->resource_manifest(r), got.manifest);
    check(e.empty(), at + ": resource_manifest is generate_tree_manifest's: " + e);
  }
  return got;
}

// A refusal: its reason (containing `because`, when given), nothing stated.
void check_refused(const std::string& at, const ResourceManifest& m, const std::string& because = "") {
  check(!m.refusal.empty() && m.objects.empty() && m.steps.empty(),
        at + ": refused with its reason and nothing stated (" + std::to_string(m.objects.size()) + " objects)");
  if (!because.empty())
    check(m.refusal.find(because) != std::string::npos, at + ": refused for '" + because + "' (" + m.refusal + ")");
  std::printf("  %s: refused: %s\n", at.c_str(), m.refusal.c_str());
}

// Whether a session holds a QSA cache in host memory (KvHome::hosted_qsa): its prefill passes are at most its ring.
bool hosts_qsa(const Session& s) {
  return std::find(s.g->cache_home.begin(), s.g->cache_home.end(), KvHome::hosted_qsa) != s.g->cache_home.end();
}

// A stated manifest of the request on its session: Mode A steps, positions, kinds, weights, experts and K/V.
void check_stated(const std::string& at, const ResourceManifest& m, const Opened& o, const ManifestRequest& r,
                  const Session& s) {
  check(m.refusal.empty() && !m.objects.empty(), at + ": stated (" + m.refusal + ")");
  if (!m.refusal.empty()) return;
  const Qwen4Trunk& t = o.trunk;
  const size_t L = t.layers.size();
  const bool decode = r.phase == ManifestPhase::decode;
  check(m.visits == int(L), at + ": one visit a layer");

  // Mode A: embed, one step a layer (visit = layer), head, each pass (or the round), its rows and positions.
  const int np = passes_of(r);
  const int pass = decode ? 1 : r.pass_rows > 0 ? std::min(r.pass_rows, r.rows) : r.rows;
  bool order = m.steps.size() == size_t(np) * (L + 2), rows = order, positions = order;
  for (int p = 0; order && p < np; ++p) {
    const size_t base = size_t(p) * (L + 2);
    const int want_rows = decode ? 1 : std::min(pass, r.rows - p * pass);
    const int64_t want_pos = decode ? (r.pos_begin > 0 ? r.pos_begin : r.context - 1) : r.pos_begin + int64_t(p) * pass;
    order = m.steps[base].kind == StepKind::embed && m.steps[base + L + 1].kind == StepKind::head;
    for (size_t i = 0; order && i < L; ++i) {
      const auto& st = m.steps[base + 1 + i];
      order = st.kind == StepKind::layer && st.visit == int(i) && st.physical_layer == t.layers[i].layer;
      rows = rows && st.rows == want_rows;
      positions = positions && st.pos_begin == want_pos && st.phase == r.phase;
    }
  }
  check(order, at + ": Mode A: embed, one step a layer, head, " + std::to_string(np) + " pass(es) of " +
                   std::to_string(L + 2) + " steps (" + std::to_string(m.steps.size()) + ")");
  check(rows, at + ": each layer step's rows are its pass's (a round's: 1)");
  check(positions, at + ": each layer step at its absolute position (the capacity round at the context's end)");

  // Nothing a drafter, a Strata copy or the session's arena holds, nor a graph whose room unpaged_device prices.
  for (ObjectKind k : {ObjectKind::graph, ObjectKind::recurrent_state, ObjectKind::kv_draft, ObjectKind::drafter_weights,
                       ObjectKind::feature_tap})
    check(count_kind(m, k) == 0, at + ": no object of kind " + std::to_string(int(k)) + " (counted elsewhere or none)");

  // The weights: every trunk byte the manifest pages (each PLE layer's weights in its layer's dense object,
  // output_hc's in the head's), the PLE table apart (counted once, by the PLE store).
  uint64_t want = t.embed_bytes + t.head_object_bytes(), declared = 0;
  for (const TrunkLayer& l : t.layers) want += l.dense_bytes() + l.expert_bytes;
  for (const auto& obj : m.objects)
    if (is_weight(obj.kind)) declared += obj.bytes;
  check(declared == want, at + ": weight objects " + std::to_string(declared) + " = the trunk's " +
                              std::to_string(want) + " (PLE table " + std::to_string(t.ple_table_bytes) + " apart)");

  // Routed experts: a layer's in groups of the request's size, over its bytes, each expert once.
  for (const TrunkLayer& l : t.layers) {
    if (!l.moe) continue;
    int objects = 0, experts = 0;
    uint64_t bytes = 0;
    bool sized = true;
    uint32_t next = 0;
    for (const auto& obj : m.objects) {
      if (obj.kind != ObjectKind::expert_group || obj.owner.kind != OwnerKind::layer || obj.owner.index != l.layer)
        continue;
      ++objects;
      experts += int(obj.expert_count);
      bytes += obj.bytes;
      sized = sized && obj.expert_first == next && obj.expert_count == uint32_t(std::min(s.group, l.n_experts - int(next)));
      next = obj.expert_first + obj.expert_count;
    }
    check(objects == (l.n_experts + s.group - 1) / s.group && experts == l.n_experts && bytes == l.expert_bytes && sized,
          at + ": layer " + std::to_string(l.layer) + "'s " + std::to_string(l.n_experts) + " experts in " +
              std::to_string(objects) + " groups of " + std::to_string(s.group) + " over their bytes");
  }

  // K/V: two kv_exact objects of the session's kv_cap slots on a paged visit, none on any other.
  for (const TrunkLayer& l : t.layers) {
    int cache = -1;
    for (size_t c = 0; c < o.caches.size(); ++c)
      if (o.caches[c].block == l.mixer) cache = int(c);
    const KvHome home = cache >= 0 ? s.g->cache_home[size_t(cache)] : KvHome::unknown;
    int objects = 0;
    uint64_t bytes = 0;
    for (const auto& obj : m.objects)
      if (obj.kind == ObjectKind::kv_exact && obj.owner.kind == OwnerKind::visit && obj.owner.index == int(&l - &t.layers[0])) {
        ++objects;
        bytes += obj.bytes;
      }
    const bool paged = l.attention && home == KvHome::paged;
    const uint64_t want_bytes =
        paged ? uint64_t(s.g->kv_cap) * interfaces::op_sizing::kv_exact_row_bytes(l.n_kv, l.head_dim, r.kv_fp8) : 0;
    check(objects == (paged ? 2 : 0) && bytes == want_bytes,
          at + ": layer " + std::to_string(l.layer) + (l.attention ? (l.qsa ? " (QSA)" : " (attention)") : " (GDN)") +
              " K/V: " + std::to_string(objects) + " objects of " + std::to_string(bytes) + " bytes, " +
              (paged ? "2 of " + std::to_string(want_bytes) + " expected (kv_cap slots)" : "none expected"));
  }
}

// Requests on one session: prefill (fresh, a continuation, short last pass) and rounds (first, middle, last, the
// capacity) name the same weight and K/V objects; each is the generator's and Mode A.  A session with a hosted QSA
// cache asks passes of at most its ring (rows_cap); check_hosted_ring asks wider ones.
void check_session(const std::string& at, const Opened& o, const Session& s, int long_rows, int pass_rows) {
  const int64_t ctx = s.ctx;
  const int ring = hosts_qsa(s) ? s.g->rows_cap : INT32_MAX;
  const int seg = std::min(pass_rows, ring);
  const int one = int(std::min<int64_t>({ctx, int64_t(pass_rows), int64_t(ring)}));
  const std::vector<std::pair<std::string, ManifestRequest>> reqs = {
      {"prefill fresh " + std::to_string(long_rows) + "/" + std::to_string(seg), prefill(s, long_rows, seg, 0)},
      {"prefill one pass of " + std::to_string(one), prefill(s, one, 0, 0)},
      {"prefill continuation", prefill(s, 37, 16, 11)},
      {"round first", round_at(s, 1)},
      {"round middle", round_at(s, ctx / 2)},
      {"round last", round_at(s, ctx - 1)},
      {"round capacity", round_at(s, 0)},
  };
  std::map<uint64_t, std::tuple<int, uint64_t, std::string>> shared;
  for (const auto& [what, r] : reqs) {
    const std::string tag = at + " " + what;
    const GeneratedManifest g = route(tag, o, r);
    check_stated(tag, g.manifest, o, r, s);
    check_names_and_provenance(tag, g, o.ref_tree.id);
    const auto p = persistent(g.manifest);
    if (shared.empty()) {
      shared = p;
    } else {
      check(p == shared, tag + ": the same weight and K/V objects (keys and bytes) as the session's first request");
    }
  }
}

// A hosted QSA cache's ring (rows_cap) on prefill passes, each case apart: a pass one row past it, as one pass or as
// segments, is refused for the ring, and so is the session's own pass where it is wider; one pass as wide as the ring,
// and segments as wide as it (a short last one), are stated, Mode A, on the session's objects.
void check_hosted_ring(const std::string& at, const Opened& o, const Session& s, int long_rows, int pass_rows) {
  const int ring = s.g->rows_cap;
  const size_t L = o.trunk.layers.size();
  check(hosts_qsa(s) && ring > 0 && int64_t(ring) + 1 <= s.ctx && long_rows > ring + 1,
        at + ": a hosted ring narrower than the context and the long prompt (rows_cap " + std::to_string(ring) + ")");
  const std::string past = "past its hosted ring";
  check_refused(at + " one pass of " + std::to_string(ring + 1) + " (rows_cap + 1)",
                route(at + " ring + 1", o, prefill(s, ring + 1, 0, 0)).manifest, past);
  check_refused(at + " segments of " + std::to_string(ring + 1) + " (rows_cap + 1)",
                route(at + " segments ring + 1", o, prefill(s, long_rows, ring + 1, 0)).manifest, past);
  if (pass_rows > ring)
    check_refused(at + " the session's pass " + std::to_string(long_rows) + "/" + std::to_string(pass_rows),
                  route(at + " session's pass", o, prefill(s, long_rows, pass_rows, 0)).manifest, past);

  const ManifestRequest equal = prefill(s, ring, 0, 0);
  const ResourceManifest e = route(at + " one pass of rows_cap", o, equal).manifest;
  check_stated(at + " one pass of " + std::to_string(ring) + " (rows_cap)", e, o, equal, s);
  check(e.steps.size() == L + 2, at + ": one pass as wide as the ring is one pass (" + std::to_string(e.steps.size()) +
                                     " steps)");

  const ManifestRequest segs = prefill(s, long_rows, ring, 0);
  const ResourceManifest g = route(at + " segments of rows_cap", o, segs).manifest;
  const size_t passes = size_t((long_rows + ring - 1) / ring);
  check_stated(at + " segments of " + std::to_string(ring) + " (rows_cap)", g, o, segs, s);
  check(g.steps.size() == passes * (L + 2), at + ": " + std::to_string(long_rows) + " rows in " +
                                                std::to_string(passes) + " passes of the ring (" +
                                                std::to_string(g.steps.size()) + " steps)");
  check(persistent(e) == persistent(g) && persistent(g) == persistent(route(at, o, round_at(s, 9)).manifest),
        at + ": the ring's passes and a round name the same weight and K/V objects");
  std::printf("  %s: rows_cap %d: one pass of %d stated (%zu steps), %d rows in segments of %d stated (%zu steps); "
              "%d refused\n",
              at.c_str(), ring, ring, e.steps.size(), long_rows, ring, g.steps.size(), ring + 1);
}

Opened open_route(const std::string& name, const ModelFile& file, const interfaces::ModelOptions& mo,
                  bool* opened) {
  Opened o;
  std::string error;
  o.model = interfaces::open_model(file, mo, &error);
  *opened = bool(o.model);
  check(*opened, name + ": open_model: " + error);
  return o;
}

// Opening precedes the session. Check both cache formats against the independent block reader,
// then regroup the experts in the published manifest without changing their physical byte total.
void check_open_view(const std::string& name, const Opened& o, int64_t ctx, bool fp8) {
  ManifestRequest req;
  req.kv_fp8 = fp8;
  ManifestGenOptions opts;
  opts.target_weights_only = true;
  const auto weights = o.model->generate_tree_manifest(req, opts);
  const auto& visits = weights.target_visits;
  const size_t n = o.trunk.layers.size();
  check(weights.manifest.refusal.empty() && visits.size() == n && weights.manifest.visits == int(n),
        name + ": load visits match trunk: " + weights.manifest.refusal);
  if (!weights.manifest.refusal.empty() || visits.size() != n) return;
  const auto s = session(ctx, fp8, 8, o.caches, Homes::paged);
  const auto m = route(name, o, round_at(s, 1)).manifest;
  for (const auto* view : {&weights.manifest, &m}) {
    uint64_t embed = 0, head = 0;
    for (const auto& obj : view->objects) {
      if (obj.kind == ObjectKind::embed_weights) embed += obj.bytes;
      if (obj.kind == ObjectKind::head_weights) head += obj.bytes;
    }
    check(embed == o.trunk.embed_bytes && head == o.trunk.head_bytes + o.trunk.output_hc_bytes,
          name + ": both load and decode own all embedding and head projections");
  }
  // Per physical layer: the load's unbound weights and the decode round's regrouped objects.
  std::vector<uint64_t> dense(n), experts(n), load_dense(n), load_experts(n);
  for (const auto& obj : m.objects) {
    if (obj.owner.kind != OwnerKind::layer || size_t(obj.owner.index) >= n) continue;
    if (obj.kind == ObjectKind::dense_weights) dense[obj.owner.index] += obj.bytes;
    if (obj.kind == ObjectKind::expert_group) experts[obj.owner.index] += obj.bytes;
  }
  for (const auto& obj : weights.manifest.objects) {
    if (obj.kind != ObjectKind::dense_weights && obj.kind != ObjectKind::expert_group) continue;
    check(obj.owner.kind == OwnerKind::layer && obj.owner.index >= 0 && size_t(obj.owner.index) < n,
          name + ": every load weight has its physical layer");
    if (obj.owner.kind != OwnerKind::layer || obj.owner.index < 0 || size_t(obj.owner.index) >= n) continue;
    if (obj.kind == ObjectKind::dense_weights) load_dense[obj.owner.index] += obj.bytes;
    if (obj.kind == ObjectKind::expert_group) load_experts[obj.owner.index] += obj.bytes;
  }
  for (size_t i = 0; i < n; ++i) {
    const auto& visit = visits[i];
    const auto& l = o.trunk.layers[i];
    const std::string at = name + ": open layer " + std::to_string(i);
    check(visit.physical_layer == int(i), at + " visits its own physical layer");
    check(load_dense[i] == l.dense_bytes() && dense[i] == l.dense_bytes(),
          at + " HC, PLE, mixer, index and feed-forward weights");
    check(visit.experts == l.n_experts && visit.top_k == l.top_k && load_experts[i] == experts[i] &&
              load_experts[i] == l.expert_bytes, at + " expert bytes match regrouped objects");
    const bool narrow = fp8 && !l.window;
    const uint64_t bytes = l.attention ? 2ull * l.n_kv * (l.head_dim * (narrow ? 1 : 2) + (narrow ? 4 : 0)) : 0;
    check((visit.kv_row_bytes != 0) == l.attention && visit.kv_row_bytes == bytes && visit.window == l.window &&
              visit.index_budget == l.index_budget, at + " actual K/V row and index budget");
  }
}

// The route's checks on one open (no drafter, no vision encoder).  hosted_ring: the rows_cap of the sessions that
// host their QSA caches (a ring narrower than pass_rows asks each of check_hosted_ring's cases).
void check_route(const std::string& name, Opened& o, int64_t ctx, bool kv_fp8, int long_rows, int pass_rows,
                 int hosted_ring, bool real) {
  const interfaces::Model& model = *o.model;
  const flyx_model_desc& d = model.desc();
  std::string error;
  check(model.drafters() == 0 && model.vision() == nullptr, name + ": opened without a drafter or vision encoder");
  const ModuleNode* tree = model.model_tree();
  check(tree != nullptr, name + ": on the tree route: model_tree()");
  if (!tree) return;
  check(model.model_tree() == tree, name + ": one tree, the same on every call");

  // The model-private reading of the same open, to compare with.
  const std::vector<flyx_node> program = model.prefill_program(), round = model.round_program(0, 0, false);
  check(models::qwen4exp::read_qwen4_trunk(d, program, &o.trunk, &error), name + ": the trunk reads: " + error);
  check(models::qwen4exp::read_qwen4_round(d, round, &o.trunk, &error) && o.trunk.round_read,
        name + ": the no-spec round reads: " + error);
  o.ref_tree = models::qwen4exp::build_qwen4_model_tree(o.trunk);
  o.caches = target_caches(d);
  const std::string td = differ_tree(*tree, o.ref_tree);
  check(td.empty(), name + ": model_tree() is build_qwen4_model_tree of the open's trunk: " + td);
  check(o.trunk.program_taps == 0 && o.trunk.program_contexts == 0 && o.trunk.unclaimed_weights.empty(),
        name + ": no taps, contexts or weights outside the trunk");
  check(o.trunk.kv_cache_layer.size() == o.caches.size(), name + ": the trunk's caches are the description's");
  check_open_view(name, o, ctx, kv_fp8);
  if (!real) check_open_view(name, o, ctx, !kv_fp8);
  size_t attn = 0, qsa = 0, moe = 0;
  for (const TrunkLayer& l : o.trunk.layers) {
    attn += l.attention;
    qsa += l.qsa;
    moe += l.moe;
  }
  check(attn == o.caches.size(), name + ": one target cache an attention layer");
  std::printf("%s: on the route: %zu layers (%zu attention, %zu QSA, %zu MoE), %zu caches, tree of %zu nodes, %s "
              "gate/up, hc %d, PLE table %llu\n",
              name.c_str(), o.trunk.layers.size(), attn, qsa, moe, o.caches.size(), tree_nodes(*tree),
              moe && o.trunk.layers[0].separate_gate_up ? "separate" : moe ? "merged" : "no routed",
              o.trunk.hc ? o.trunk.streams : 1, (unsigned long long)o.trunk.ple_table_bytes);

  // Sessions: every cache paged, paged K/V OFF, QSA hosted (its ring hosted_ring rows); groups of 1 and 8; FP8 and
  // binary16 K/V.
  for (Homes h : {Homes::paged, Homes::off, Homes::hosted})
    for (int group : {1, 8}) {
      const bool hosted = h == Homes::hosted && qsa > 0;
      const Session s = hosted ? session(ctx, kv_fp8, group, o.caches, h, hosted_ring)
                               : session(ctx, kv_fp8, group, o.caches, h);
      const std::string at = name + " [" + homes_name(h) + ", group " + std::to_string(group) + "]";
      check_session(at, o, s, long_rows, pass_rows);
      if (hosted) check_hosted_ring(at, o, s, long_rows, pass_rows);
    }
  {
    const Session s = session(ctx, !kv_fp8, 1, o.caches, Homes::paged);
    check_session(name + std::string(" [paged, ") + (kv_fp8 ? "binary16" : "FP8") + " K/V]", o, s, long_rows,
                  pass_rows);
  }

  // Groups of 1 and of 8: the same bytes and the same non-expert objects.
  {
    const Session s1 = session(ctx, kv_fp8, 1, o.caches, Homes::paged), s8 = session(ctx, kv_fp8, 8, o.caches, Homes::paged);
    const auto a = route(name + " group 1", o, round_at(s1, ctx / 2)).manifest;
    const auto b = route(name + " group 8", o, round_at(s8, ctx / 2)).manifest;
    check(sum_kind(a, ObjectKind::expert_group) == sum_kind(b, ObjectKind::expert_group) &&
              count_kind(a, ObjectKind::expert_group) > count_kind(b, ObjectKind::expert_group) == (moe > 0) &&
              sum_kind(a, ObjectKind::dense_weights) == sum_kind(b, ObjectKind::dense_weights) &&
              sum_kind(a, ObjectKind::kv_exact) == sum_kind(b, ObjectKind::kv_exact),
          name + ": groups of 1 and 8 page the same bytes");
    std::printf("  %s: a round at %lld: %d objects (%d expert groups of 1, %d of 8), %zu steps; weights %llu, K/V "
                "%llu (%d objects)\n",
                name.c_str(), (long long)(ctx / 2), int(a.objects.size()), count_kind(a, ObjectKind::expert_group),
                count_kind(b, ObjectKind::expert_group), a.steps.size(),
                (unsigned long long)(sum_kind(a, ObjectKind::dense_weights) + sum_kind(a, ObjectKind::expert_group) +
                                     sum_kind(a, ObjectKind::embed_weights) + sum_kind(a, ObjectKind::head_weights)),
                (unsigned long long)sum_kind(a, ObjectKind::kv_exact), count_kind(a, ObjectKind::kv_exact));
  }

  // The ledger: what the manifest leaves out (PLE table read from disk, states, the HC carry, the round
  // graph), each with its payer, nothing counted twice (--ple disk --ple-hot-mb 0).
  {
    const Session s = session(ctx, kv_fp8, 1, o.caches, Homes::paged);
    const ManifestRequest r = round_at(s, ctx / 2);
    const Qwen4Manifest q = models::qwen4exp::generate_qwen4_manifest(o.ref_tree, o.trunk, r, ManifestGenOptions{});
    models::qwen4exp::Qwen4LedgerFacts facts;
    facts.ple_placement = FLYX_PLE_DISK;
    facts.ple_hot_bytes = 0;
    const auto led = models::qwen4exp::reconcile_qwen4_manifest(q, o.trunk, r, facts);
    check(led.ok, name + ": the ledger accounts every byte the route's manifest leaves out once: " + led.reason);
    if (real)
      for (const auto& e : led.entries)
        std::printf("    %s: %s%llu -> %s\n", e.what.c_str(), e.known ? "" : "(backend's) ",
                    (unsigned long long)e.bytes, e.payer.c_str());
  }

  // Refusals on the route: each with its reason, nothing stated.
  const Session good = session(ctx, kv_fp8, 1, o.caches, Homes::paged);
  {
    ManifestRequest r = prefill(good, 64, 32, 0);
    r.kv_geometry = nullptr;  // the cpu_ref and legacy load paths' requests: no session geometry
    check_refused(name + " no geometry (prefill)", route(name + " no geometry", o, r).manifest);
    ManifestRequest d = round_at(good, ctx / 2);
    d.kv_geometry = nullptr;
    check_refused(name + " no geometry (round)", route(name + " no geometry", o, d).manifest);
  }
  {
    std::vector<KvHome> h = homes(o.caches, Homes::paged);
    h.push_back(KvHome::paged);
    Session s = good;
    s.g = geometry(good.g->kv_cap, good.g->rows_cap, good.g->wide_rows, h);
    check_refused(name + " a cache more", route(name + " a cache more", o, round_at(s, 5)).manifest);
  }
  if (!o.caches.empty()) {
    for (KvHome bad : {KvHome::tiered, KvHome::unknown}) {
      std::vector<KvHome> h = homes(o.caches, Homes::paged);
      h.back() = bad;
      Session s = good;
      s.g = geometry(good.g->kv_cap, good.g->rows_cap, good.g->wide_rows, h);
      const std::string what = bad == KvHome::tiered ? " a tiered cache" : " a cache of unknown home";
      check_refused(name + what, route(name + what, o, round_at(s, 5)).manifest);
    }
  }
  {
    // The positions a cpu_ref session reports (seq_size: kv_cap = max_ctx, no round padding; every cache its own):
    // stated, or refused with a reason, never an empty success.
    Session s = good;
    s.g = geometry(ctx, INT32_MAX, FLYX_MAX_ROWS, homes(o.caches, Homes::off));
    const ResourceManifest m = route(name + " cpu_ref positions", o, prefill(s, 64, 64, 0)).manifest;
    check(!m.refusal.empty() || !m.objects.empty(), name + ": a cpu_ref-shaped geometry is stated or refused, never empty");
    std::printf("  %s: a cpu_ref-shaped geometry (kv_cap = --ctx %lld, homes arena) at the full context: %s\n",
                name.c_str(), (long long)ctx, m.refusal.empty() ? "stated" : ("refused: " + m.refusal).c_str());
  }
  {
    Session s = good;
    s.g = geometry(ctx, good.g->rows_cap, good.g->wide_rows, good.g->cache_home);  // no room for a round's padding
    check_refused(name + " too few positions", route(name + " too few positions", o, round_at(s, 5)).manifest);
  }
  {
    ManifestRequest r = prefill(good, 64, 32, 0);
    r.speculation = true;
    check_refused(name + " speculation", route(name + " speculation", o, r).manifest);
  }
  {
    ManifestRequest r = round_at(good, 9);
    r.kv_indexed = true;
    check_refused(name + " indexed attention", route(name + " indexed attention", o, r).manifest);
  }
  {
    ManifestRequest r = prefill(good, 64, 64, 0);
    r.order = ManifestOrder::layer_by_layer;
    r.sub_rows = 16;
    const ResourceManifest m = route(name + " layer by layer", o, r).manifest;
    const size_t L = o.trunk.layers.size();
    const size_t want_steps = 4 + L * 4 + (o.trunk.has_post_norm_tap ? 4 : 1);
    check(m.refusal.empty() && !m.objects.empty() && m.steps.size() == want_steps,
          name + " layer by layer: stated with " + std::to_string(want_steps) + " steps (got " +
              std::to_string(m.steps.size()) + ", refusal='" + m.refusal + "')");
  }
  {
    ManifestGenOptions leaf;
    leaf.granularity = StepGranularity::leaf;
    check_refused(name + " Mode B", route(name + " Mode B", o, prefill(good, 64, 32, 0), leaf).manifest);
  }
  {
    ManifestRequest r = round_at(good, 9);
    r.round_rows = 2;
    check_refused(name + " a round of 2 rows", route(name + " a round of 2 rows", o, r).manifest);
    r.round_rows = FLYX_MAX_WIDE_ROWS;  // the load's capacity round, asked first
    check_refused(name + " the capacity round", route(name + " the capacity round", o, r).manifest);
  }
}

// A tiny file on the route (no spec, no vision), then its features off it.
void run_tiny(const std::string& dir, const std::string& stem) {
  const std::string path = dir + "/" + stem + ".gguf";
  ModelFile file;
  std::string error;
  if (!file.open(path, &error)) {
    check(false, stem + ": opens: " + error);
    return;
  }
  bool mtp = false;  // the file holds an MTP layer (nextn) no drafter is made of without speculation
  for (const std::string& n : file.tensor_names()) mtp = mtp || n.find(".nextn.") != std::string::npos;
  interfaces::ModelOptions mo;
  mo.speculative = false;
  mo.vision = false;
  bool opened = false;
  Opened o = open_route(stem, file, mo, &opened);
  if (!opened) return;
  check_route(stem, o, 256, true, 200, 64, /*hosted_ring=*/48, false);
  if (mtp) std::printf("  %s: the file's MTP layer, no drafter made of it: on the route\n", stem.c_str());

  // MTP uses the target tree with widened verification and session-owned draft state.
  if (mtp) {
    interfaces::ModelOptions spec;
    spec.vision = false;
    bool ok = false;
    Opened s = open_route(stem + " +mtp", file, spec, &ok);
    if (ok) {
      check(s.model->drafters() > 0, stem + ": the file's MTP layer drafts with speculation");
      const Session ss = session(256, true, 1, target_caches(s.model->desc()), Homes::paged);
      ManifestRequest p = prefill(ss, 64, 32, 0), r = round_at(ss, 9);
      p.speculation = r.speculation = true;
      r.rows = r.pass_rows = r.round_rows = 5;
      const auto m = s.model->resource_manifest(r);
      const auto g = s.model->generate_tree_manifest(p);
      check(s.model->model_tree() && !m.objects.empty() && m.refusal.empty() &&
                !g.manifest.objects.empty() && g.manifest.refusal.empty(),
            stem + " +mtp: one tree for prefill and wide verification: " + m.refusal + g.manifest.refusal);
      // Every valid MTP layer (HC or non-HC, dense MLP or MoE) is two drafter_weights parts (context, layer),
      // its shared target embedding and head counted once.
      const flyx_model_desc& sd = s.model->desc();
      std::string mtp_refusal = "no MTP block";
      bool hc_mtp = false;
      for (int b = 0; b < sd.n_blocks; ++b)
        if (sd.blocks[b].kind == FLYX_BLOCK_MTP) {
          mtp_refusal = models::drafters::mtp_weight_parts_refusal(sd, b);
          hc_mtp = sd.blocks[b].mtp.has_hc != 0;
        }
      check(mtp_refusal.empty(), stem + " +mtp: MTP layer is offered as paged drafter_weights parts: " + mtp_refusal);
      const auto parts = models::drafters::drafter_weight_parts(
          sd, [&](int w) { return models::common::packed_weight_bytes(sd, w); });
      const size_t want = 2;
      check(parts.size() == want && count_kind(m, ObjectKind::drafter_weights) == int(want) &&
                count_kind(g.manifest, ObjectKind::drafter_weights) == int(want),
            stem + " +mtp: two MTP parts, one object each");
      check(count_kind(m, ObjectKind::head_weights) == 1 && count_kind(g.manifest, ObjectKind::head_weights) == 1,
            stem + " +mtp: the shared head is one object");
      if (want) {
        uint64_t part_bytes = 0;
        for (const auto& pt : parts) part_bytes += pt.bytes;
        check(sum_kind(m, ObjectKind::drafter_weights) == part_bytes,
              stem + " +mtp: the parts' objects hold the parts' bytes");
        // The layer part of an MoE MTP: its HC blocks (when present) plus its MoE FFN weights (paged and evicted during prefill).
        for (int b = 0; parts.size() == want && b < sd.n_blocks; ++b) {
          if (sd.blocks[b].kind != FLYX_BLOCK_MTP || sd.blocks[sd.blocks[b].mtp.mlp].kind != FLYX_BLOCK_MOE) continue;
          const auto pb = [&](int w) { return models::common::packed_weight_bytes(sd, w); };
          const auto hc = [&](int j) {
            const flyx_hc_block& h = sd.blocks[j].hc;
            return pb(h.down) + pb(h.up) + pb(h.inject) + pb(h.norm.w);
          };
          const flyx_moe_block& f = sd.blocks[sd.blocks[b].mtp.mlp].moe;
          uint64_t moe_b = pb(f.norm.w) + pb(f.router) + pb(f.router_bias) + pb(f.router_logit_b) + pb(f.gate_up) +
                           pb(f.gate) + pb(f.up) + pb(f.down) + pb(f.gate_b) + pb(f.up_b) + pb(f.down_b) +
                           pb(f.post_conv) + pb(f.res_query);
          if (f.loop_rank > 0) moe_b += pb(f.loop_ctrl_down) + pb(f.loop_ctrl_gain) + pb(f.loop_ctrl_forget);
          if (f.has_shared) moe_b += pb(f.shared_gate) + pb(f.shared_up) + pb(f.shared_down) + pb(f.shared_router);
          if (f.has_router_norm) moe_b += pb(f.router_norm.w) + pb(f.router_in);
          if (f.has_expert_scale) moe_b += pb(f.expert_scale);
          if (f.has_post_norm) moe_b += pb(f.post_norm.w);
          if (f.has_out_norm) moe_b += pb(f.out_norm.w) + pb(f.out_scale);
          const uint64_t hc_b = hc_mtp ? hc(sd.blocks[b].mtp.hc_ffn) + hc(sd.blocks[b].mtp.hc_head) : 0;
          check(parts[1].bytes == hc_b + moe_b,
                stem + " +mtp: an MoE MTP's layer part holds its HC blocks (when present) and paged MoE FFN");
        }
        int round_reads = 0, context_reads = 0, context_steps = 0;
        for (const auto& st : m.steps)
          for (const auto& u : st.uses)
            round_reads += st.kind == StepKind::drafter_round &&
                           m.objects[size_t(u.object)].kind == ObjectKind::drafter_weights;
        bool context_part0 = true;
        for (const auto& st : g.manifest.steps) {
          if (st.kind != StepKind::drafter_context) continue;
          ++context_steps;
          int reads = 0;
          for (const auto& u : st.uses) {
            const auto& ob = g.manifest.objects[size_t(u.object)];
            if (ob.kind != ObjectKind::drafter_weights) continue;
            ++reads;
            context_part0 = context_part0 && ob.bytes == parts[0].bytes;
          }
          context_reads += reads;
        }
        check(round_reads == 2, stem + " +mtp: the round reads both MTP parts");
        check(context_steps > 0 && context_reads == context_steps && context_part0,
              stem + " +mtp: each prompt context step reads the context part alone");
        // The target's one embedding table: the MTP round names it once (its tokens' gather, or its pick through a
        // tied head), each prompt context step once (its rows' gather), the head step when tied, no other step but
        // the embedding's; never a second embed object.
        bool tied = false;
        for (int b = 0; b < sd.n_blocks; ++b)
          if (sd.blocks[b].kind == FLYX_BLOCK_MTP)
            tied = sd.blocks[sd.blocks[b].mtp.head].head.w == sd.blocks[sd.blocks[b].mtp.embed].embed.table;
        check(parts.size() == 2 && parts[0].context_embed_read == interfaces::EmbedRead::token_rows &&
                  parts[0].draft_embed_read ==
                      (tied ? interfaces::EmbedRead::whole_table : interfaces::EmbedRead::token_rows) &&
                  parts[1].draft_embed_read == interfaces::EmbedRead::none &&
                  parts[1].context_embed_read == interfaces::EmbedRead::none,
              stem + " +mtp: its context part states both gathers (the draft's pick whole when tied)");
        const auto embed_named = [](const ResourceManifest& man, int* round, int* context, int* head, int* other) {
          int e = -1, embeds = 0;
          for (const auto& o : man.objects)
            if (o.kind == ObjectKind::embed_weights) e = o.id, ++embeds;
          for (const auto& st : man.steps)
            for (const auto& u : st.uses) {
              if (u.object != e || st.kind == StepKind::embed) continue;
              ++*(st.kind == StepKind::drafter_round     ? round
                  : st.kind == StepKind::drafter_context ? context
                  : st.kind == StepKind::head            ? head
                                                         : other);
            }
          return embeds;
        };
        int rn = 0, rc = 0, rh = 0, ro = 0, pn = 0, pc = 0, ph = 0, po = 0;
        const int re = embed_named(m, &rn, &rc, &rh, &ro), pe = embed_named(g.manifest, &pn, &pc, &ph, &po);
        check(re == 1 && pe == 1 && rn == 1 && rc == 0 && ro == 0 && pn == 0 && pc == context_steps && po == 0 &&
                  rh == (tied ? 1 : 0),
              stem + " +mtp: the one embed object named by the round once, by each context step once (round " +
                  std::to_string(rn) + ", contexts " + std::to_string(pc) + "/" + std::to_string(context_steps) +
                  ", others " + std::to_string(ro + po) + ")");
      }
    }
  }
}

void run_block_drafter(const std::string& dir) {
  ModelFile file;
  std::string error;
  if (!file.open(dir + "/qwen4exp_parent.gguf", &error) || !file.add(dir + "/qwen4exp_dflash2.gguf", &error)) {
    check(false, "DFlash2 fixture: " + error);
    return;
  }
  interfaces::ModelOptions mo;
  mo.drafter = "dflash2";
  mo.vision = false;
  bool ok = false;
  Opened o = open_route("parent +dflash2", file, mo, &ok);
  if (!ok) return;
  const auto& model = *o.model;
  check(model.drafters() == 1 && model.model_tree(), "DFlash2 shares the target tree");
  const auto ss = session(256, false, 1, target_caches(model.desc()), Homes::paged);
  for (bool decode : {false, true}) {
    auto req = decode ? round_at(ss, 32) : prefill(ss, 32, 32, 0);
    req.speculation = true;
    if (decode) req.rows = req.pass_rows = req.round_rows = 5;
    const auto m = model.resource_manifest(req);
    // One drafter_weights object per part: DFlash2's shared weights and each of its layers'.
    const size_t parts =
        models::drafters::drafter_weight_parts(model.desc(), [&](int w) { return models::common::packed_weight_bytes(model.desc(), w); })
            .size();
    check(m.refusal.empty() && parts >= 2 && count_kind(m, ObjectKind::drafter_weights) == int(parts) &&
              sum_kind(m, ObjectKind::drafter_weights) > 0 && count_kind(m, ObjectKind::head_weights) == 1,
          "target and block drafter weights in one manifest, a drafter_weights object per part: " + m.refusal);
    int round_parts = 0, context_parts = 0;
    for (const auto& st : m.steps)
      for (const auto& u : st.uses)
        if (m.objects[size_t(u.object)].kind == ObjectKind::drafter_weights) {
          round_parts += st.kind == StepKind::drafter_round;
          context_parts += st.kind == StepKind::drafter_context;
        }
    check(decode ? round_parts == int(parts) : context_parts == 1,
          decode ? "the round reads every DFlash2 part" : "the prompt's context reads DFlash2's shared part alone");
    // The target's one embedding table: DFlash2's round names it once (its block's gather, or its pick through a tied
    // head), its context never (it projects the taps alone); no second embed object.
    {
      int e = -1, embeds = 0, round_named = 0, context_named = 0;
      for (const auto& o : m.objects)
        if (o.kind == ObjectKind::embed_weights) e = o.id, ++embeds;
      for (const auto& st : m.steps)
        for (const auto& u : st.uses)
          if (u.object == e) {
            round_named += st.kind == StepKind::drafter_round;
            context_named += st.kind == StepKind::drafter_context;
          }
      check(embeds == 1 && round_named == (decode ? 1 : 0) && context_named == 0,
            decode ? "DFlash2's round names the one embed object once"
                   : "DFlash2's prompt context names no embedding table");
    }
    check(std::any_of(m.objects.begin(), m.objects.end(), [](const auto& o) {
            return o.kind == ObjectKind::kv_exact && o.owner.kind == interfaces::OwnerKind::model && o.bytes > 0;
          }), "DFlash2 has its own KV in the joint plan");
    check(m.steps.size() >= 2 && (decode ? m.steps.front().kind == StepKind::drafter_round
                                        : m.steps[m.steps.size() - 2].kind == StepKind::head &&
                                              m.steps.back().kind == StepKind::drafter_context),
          "draft before verification, prompt context after the head (the program's order)");
    if (!decode) {
      const auto prog = model.prefill_program();
      const auto head_at = std::find_if(prog.begin(), prog.end(), [&](const flyx_node& n) {
        return n.kind == FLYX_NODE_RUN && model.desc().blocks[n.block].kind == FLYX_BLOCK_HEAD;
      });
      const auto ctx_at = std::find_if(prog.begin(), prog.end(), [](const flyx_node& n) {
        return n.kind == FLYX_NODE_CONTEXT;
      });
      check(head_at != prog.end() && ctx_at != prog.end() && head_at < ctx_at,
            "the prefill program runs the head before the drafter's context, as the manifest lists them");
    }
  }
}

void run_off_route(const std::string& dir) {
  std::string error;
  // A DSpark companion: its taps and contexts feed the drafter.
  {
    ModelFile file;
    const bool files =
        file.open(dir + "/qwen4exp_coder.gguf", &error) && file.add(dir + "/qwen4exp_dspark.gguf", &error);
    check(files, "coder + dspark: opens: " + error);
    if (files) {
      interfaces::ModelOptions mo;
      mo.drafter = "dspark";
      mo.vision = false;
      bool ok = false;
      Opened o = open_route("coder +dspark", file, mo, &ok);
      if (ok) {
        int taps = 0;
        for (const flyx_node& n : o.model->prefill_program()) taps += n.kind == FLYX_NODE_TAP;
        const Session s = session(256, true, 1, target_caches(o.model->desc()), Homes::paged);
        ManifestRequest req = prefill(s, 64, 32, 0);
        req.speculation = true;
        const ResourceManifest m = o.model->resource_manifest(req);
        check(o.model->drafters() > 0 && taps > 0 && o.model->model_tree() != nullptr && !m.objects.empty() &&
                  m.refusal.empty() && count_kind(m, ObjectKind::drafter_weights) >= 2,
              "coder +dspark: objectified on the tree route with paged drafter_weights: " + m.refusal);
      }
    }
  }
  // The same files with --no-vision (mmproj given, not read): on the route, no vision object.  With the encoder:
  // run_vision.
  {
    ModelFile file;
    error.clear();
    const bool files = file.open(dir + "/qwen4exp_parent.gguf", &error) &&
                       file.add(dir + "/qwen4exp_mmproj.gguf", &error, {}, ModelFile::CompanionRole::Projector);
    check(files, "parent + mmproj: opens: " + error);
    if (files) {
      interfaces::ModelOptions mo;
      mo.speculative = false;
      mo.vision = false;
      bool ok = false;
      Opened o = open_route("parent --no-vision", file, mo, &ok);
      if (ok) {
        const Session s = session(256, true, 1, target_caches(o.model->desc()), Homes::paged);
        const ResourceManifest m = o.model->resource_manifest(round_at(s, 9));
        check(o.model->vision() == nullptr && o.model->model_tree() != nullptr && m.refusal.empty() &&
                  !m.objects.empty() && count_role(m, interfaces::FixedWeightRole::vision_encoder) == 0,
              "parent --no-vision (mmproj given, not read): on the route, stated, no vision encoder object");
      }
    }
  }
}

// The vision encoder's weights read from the description alone: every weight the blocks of its program name (ABI
// 44's four vision kinds), ascending and once each.  *ok false for a node or block of another kind.
std::vector<int> vision_weights_of(const interfaces::Model& model, bool* ok) {
  const flyx_model_desc& d = model.desc();
  std::vector<int> out;
  *ok = true;
  auto add = [&](std::initializer_list<int> ws) {
    for (int w : ws)
      if (w >= 0) out.push_back(w);
  };
  for (const flyx_node& n : model.vision_program()) {
    if (n.kind != FLYX_NODE_RUN || n.block < 0 || n.block >= d.n_blocks) {
      *ok = false;
      continue;
    }
    const flyx_block& b = d.blocks[n.block];
    if (b.kind == FLYX_BLOCK_VISION_STEM) {
      const auto& s = b.vision_stem;
      add({s.patch_w, s.patch_w2, s.patch_b, s.pos_w, s.cls_token, s.cls_position, s.pre_norm.w, s.pre_norm.b});
    } else if (b.kind == FLYX_BLOCK_VIT_ATTN) {
      const auto& a = b.vit_attn;
      add({a.qkv, a.qkv_b, a.q, a.k, a.v, a.q_b, a.k_b, a.v_b, a.o, a.o_b, a.layer_scale, a.norm.w, a.norm.b,
           a.q_norm.w, a.q_norm.b, a.k_norm.w, a.k_norm.b});
    } else if (b.kind == FLYX_BLOCK_VIT_MLP) {
      const auto& f = b.vit_mlp;
      add({f.fc1, f.fc1_b, f.gate, f.gate_b, f.fc2, f.fc2_b, f.layer_scale, f.norm.w, f.norm.b});
    } else if (b.kind == FLYX_BLOCK_VISION_MERGE) {
      const auto& m = b.vision_merge;
      add({m.fc1, m.fc1_b, m.fc2, m.fc2_b, m.norm.w, m.norm.b});
    } else {
      *ok = false;
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

// A weight's logical bytes: its data and any scales, as the file holds them.
uint64_t logical_bytes(const flyx_model_desc& d, int w) {
  uint64_t b = 0;
  for (const flyx_tensor_view* v : {d.weights[w].t, d.weights[w].scale, d.weights[w].scale2})
    if (v) b += v->nbytes;
  return b;
}

// The same open with and without the vision encoder (qwen4exp_parent + its mmproj), with no drafter and with each
// drafter that keeps the route (DFlash2's paged parts, a shared MTP companion): the encoder only appends its own
// weights and blocks to the description, the trunk, tree, objects and steps of every manifest stay the same, and each
// stated manifest holds the encoder as exactly one more fixed object (role vision_encoder, shared, the model's dense
// weights of the encoder's logical bytes), which nothing plans: the vision load path (disk by default) pays it, once.
// Refused and empty manifests hold none.  A drafter off the route (DSpark's taps) stays off it with the encoder too.
void run_vision(const std::string& dir) {
  std::string error;
  struct DrafterCase {
    std::string tag, drafter, companion;  // companion "": none
    bool route = true;
  };
  for (const DrafterCase& dc : {DrafterCase{"", "", ""},
                                DrafterCase{" +dflash2", "dflash2", "/qwen4exp_dflash2.gguf"},
                                DrafterCase{" +mtp", "mtp", "/qwen4exp_mtp_shared.gguf"},
                                DrafterCase{" +dspark", "dspark", "/qwen4exp_dspark.gguf", true}}) {
    const bool spec = !dc.drafter.empty();
    Opened with, without;
    ModelFile file_with, file_without;  // each open's file outlives its model (the description maps its tensors)
    bool opened = true;
    for (bool vision : {true, false}) {
      ModelFile& file = vision ? file_with : file_without;
      error.clear();
      const bool files = file.open(dir + "/qwen4exp_parent.gguf", &error) &&
                         (dc.companion.empty() || file.add(dir + dc.companion, &error)) &&
                         file.add(dir + "/qwen4exp_mmproj.gguf", &error, {}, ModelFile::CompanionRole::Projector);
      check(files, "parent" + dc.tag + " + mmproj: opens: " + error);
      if (!files) {
        opened = false;
        break;
      }
      interfaces::ModelOptions mo;
      mo.speculative = spec;
      if (spec) mo.drafter = dc.drafter;
      mo.vision = vision;
      bool ok = false;
      const std::string name = std::string("parent ") + (vision ? "+vision" : "--no-vision") + dc.tag;
      Opened o = open_route(name, file, mo, &ok);
      opened = opened && ok;
      (vision ? with : without) = std::move(o);
    }
    if (!opened) continue;
    const std::string at = "parent +vision" + dc.tag;
    const interfaces::Model &v = *with.model, &p = *without.model;
    check(v.vision() != nullptr && p.vision() == nullptr && v.drafters() == p.drafters() &&
              (v.drafters() > 0) == spec,
          at + ": the encoder opened, the drafters the same");
    if (!dc.route) {
      const Session s = session(256, true, 1, target_caches(v.desc()), Homes::paged);
      const ResourceManifest m = v.resource_manifest(prefill(s, 64, 32, 0));
      check(v.model_tree() == nullptr && p.model_tree() == nullptr && m.objects.empty() && m.refusal.empty() &&
                m.fixed_objects.empty(),
            at + ": a drafter off the route keeps it off with the encoder: no tree, no manifest, no refusal");
      continue;
    }
    const flyx_model_desc &dv = v.desc(), &dp = p.desc();

    // The description: the --no-vision one's weights, blocks and states first, then the encoder's alone.
    bool prefix = dv.n_weights > dp.n_weights && dv.n_blocks > dp.n_blocks && dv.n_states == dp.n_states;
    for (int w = 0; prefix && w < dp.n_weights; ++w)
      prefix = dv.weights[w].t && dp.weights[w].t && dv.weights[w].t->name && dp.weights[w].t->name &&
               std::strcmp(dv.weights[w].t->name, dp.weights[w].t->name) == 0 &&
               logical_bytes(dv, w) == logical_bytes(dp, w);
    for (int b = 0; prefix && b < dp.n_blocks; ++b) prefix = dv.blocks[b].kind == dp.blocks[b].kind;
    check(prefix, at + ": the description is the --no-vision one's, the encoder's weights and blocks after it");
    bool kinds = false;
    const std::vector<int> own = vision_weights_of(v, &kinds);
    bool fresh = kinds && !own.empty() && own.size() == size_t(dv.n_weights - dp.n_weights);
    uint64_t own_bytes = 0;
    for (int w : own) {
      fresh = fresh && w >= dp.n_weights;  // none the target's or a drafter's
      own_bytes += logical_bytes(dv, w);
    }
    check(fresh && own_bytes > 0, at + ": the encoder names exactly the weights it added, none of the target's or a "
                                       "drafter's");

    // The trunk and tree: the same; the encoder's weights only among those the trunk leaves unclaimed.
    for (Opened* o : {&with, &without}) {
      const std::vector<flyx_node> program = o->model->prefill_program(), round = o->model->round_program(0, 0, false);
      std::vector<flyx_node> target_round = round;
      std::erase_if(target_round, [](const flyx_node& n) { return n.kind == FLYX_NODE_TAP || n.kind == FLYX_NODE_CONTEXT; });
      check(models::qwen4exp::read_qwen4_trunk(o->model->desc(), program, &o->trunk, &error), at + ": trunk: " + error);
      check(o->trunk.mtp_parts == (dc.drafter == "mtp"),
            at + ": the shared MTP supplies a generic context workspace with or without the encoder");
      if (o->model->drafters() > 0) {
        o->trunk.has_drafter = true;
        models::drafters::widen_workspace(o->model->desc(), &o->trunk.draft_workspace);
      }
      check(models::qwen4exp::read_qwen4_round(o->model->desc(), target_round, &o->trunk, &error),
            at + ": round: " + error);
      o->ref_tree = models::qwen4exp::build_qwen4_model_tree(o->trunk, &o->model->desc());
      o->caches = target_caches(o->model->desc());
    }
    std::vector<int> unclaimed = without.trunk.unclaimed_weights;
    unclaimed.insert(unclaimed.end(), own.begin(), own.end());
    std::sort(unclaimed.begin(), unclaimed.end());
    check(with.trunk.unclaimed_weights == unclaimed,
          at + ": the trunk leaves unclaimed the --no-vision trunk's weights and the encoder's, nothing else");
    const ModuleNode *tv = v.model_tree(), *tp = p.model_tree();
    check(tv && tp, at + ": on the tree route with and without the encoder");
    if (!tv || !tp) continue;
    const std::string td = differ_tree(*tv, *tp);
    check(td.empty(), at + ": the encoder leaves the tree's shape alone: " + td);
    const auto bytes_of = [](const flyx_model_desc& d) {
      return [&d](int w) { return models::common::packed_weight_bytes(d, w); };
    };
    const auto pv = models::drafters::drafter_weight_parts(dv, bytes_of(dv)),
               pp = models::drafters::drafter_weight_parts(dp, bytes_of(dp));
    bool parts = pv.size() == pp.size();
    for (size_t k = 0; parts && k < pv.size(); ++k) parts = pv[k].bytes == pp[k].bytes && pv[k].name == pp[k].name;
    check(parts, at + ": the drafters' weight parts are the same (no encoder weight among them)");

    // Every manifest: the same objects and steps, the encoder one more fixed object.
    const Session s = session(256, true, 1, with.caches, Homes::paged);
    struct Case {
      std::string what;
      ManifestRequest r;
      ManifestGenOptions opts;
      bool stated;
    };
    std::vector<Case> cases;
    cases.push_back({"prefill", prefill(s, 64, 32, 0), {}, true});
    cases.push_back({"prefill at 64", prefill(s, 64, 64, 64), {}, true});
    {
      ManifestRequest r = round_at(s, 9);
      if (spec) r.rows = r.pass_rows = r.round_rows = 5;
      r.speculation = spec;
      cases.push_back({"round", r, {}, true});
      ManifestGenOptions q8;
      q8.force_q8_workspace = true;
      cases.push_back({"round, q8 draft workspace", r, q8, true});
    }
    if (spec) {
      ManifestRequest r = prefill(s, 64, 32, 0);
      r.speculation = true;
      cases.push_back({"prefill with speculation", r, {}, true});
    }
    {
      ManifestRequest r;
      r.kv_fp8 = true;
      ManifestGenOptions load;
      load.target_weights_only = true;
      cases.push_back({"the load's target weights", r, load, true});
    }
    {
      ManifestRequest r = prefill(s, 64, 32, 0);
      r.kv_geometry = nullptr;
      cases.push_back({"no geometry (refused)", r, {}, false});
      ManifestRequest d = round_at(s, 9);
      d.kv_indexed = true;
      cases.push_back({"indexed attention (refused)", d, {}, false});
      ManifestGenOptions leaf;
      leaf.granularity = StepGranularity::leaf;
      cases.push_back({"Mode B (refused)", prefill(s, 64, 32, 0), leaf, false});
    }
    for (const Case& c : cases) {
      const std::string where = at + " " + c.what;
      // The model-private generator's (no encoder) where the open's own tree is the plain one.
      const bool plain_tree = !c.opts.force_q8_workspace && !c.opts.target_weights_only;
      const GeneratedManifest gv = plain_tree ? route(where, with, c.r, c.opts) : v.generate_tree_manifest(c.r, c.opts);
      const GeneratedManifest gp = plain_tree ? route(where, without, c.r, c.opts) : p.generate_tree_manifest(c.r, c.opts);
      const ResourceManifest &mv = gv.manifest, &mp = gp.manifest;
      check(c.stated ? mv.refusal.empty() && !mv.objects.empty() : !mv.refusal.empty() && mv.objects.empty(),
            where + (c.stated ? ": stated (" + mv.refusal + ")" : ": refused"));
      const std::string dm = differ(mv, mp);
      check(dm.empty(), where + ": the same objects, steps and refusal with and without the encoder: " + dm);
      check(count_role(mp, interfaces::FixedWeightRole::vision_encoder) == 0,
            where + ": no vision encoder object without the encoder");
      if (!c.stated) {
        check(mv.fixed_objects.empty() && count_role(mv, interfaces::FixedWeightRole::vision_encoder) == 0,
              where + ": a refused manifest holds no fixed object, the encoder's included");
        continue;
      }
      // The --no-vision manifest's fixed objects, in order, then the encoder's (PLE or other fixed weight objects the
      // generator states beside it are matched by role, never by position or count).
      bool rest = mv.fixed_objects.size() == mp.fixed_objects.size() + 1;
      for (size_t i = 0; rest && i < mp.fixed_objects.size(); ++i) {
        const auto &x = mv.fixed_objects[i], &y = mp.fixed_objects[i];
        rest = x.key == y.key && x.name == y.name && x.bytes == y.bytes && x.kind == y.kind && x.state == y.state &&
               x.fixed_role == y.fixed_role && x.session_id == y.session_id;
      }
      check(rest, where + ": the fixed objects without the encoder, then one more (" +
                      std::to_string(mv.fixed_objects.size()) + " vs " + std::to_string(mp.fixed_objects.size()) + ")");
      check(count_role(mv, interfaces::FixedWeightRole::vision_encoder) == 1, where + ": one vision encoder object");
      for (const auto& o : mv.fixed_objects) {
        if (o.fixed_role != interfaces::FixedWeightRole::vision_encoder) continue;
        check(o.fixed && o.bytes == own_bytes && o.kind == ObjectKind::dense_weights &&
                  o.owner.kind == OwnerKind::model && o.scope == interfaces::ObjectScope::shared && o.session_id == 0,
              where + ": the encoder's object: fixed, shared, the model's dense weights of " +
                  std::to_string(own_bytes) + " B (" + std::to_string(o.bytes) + ")");
        check(std::none_of(mv.objects.begin(), mv.objects.end(), [&](const auto& x) { return x.key == o.key; }),
              where + ": the encoder's key is no planned object's");
      }
      if (c.what == "round")
        std::printf("  %s: %zu objects, %zu steps, the same as --no-vision; the encoder a fixed object of %llu B "
                    "(%zu weights)\n",
                    where.c_str(), mv.objects.size(), mv.steps.size(), (unsigned long long)own_bytes, own.size());
    }
  }
}

// Every tiny Qwen4 file that opens without speculation or vision is on the route: none is refused by it (a file the
// model refuses for its own reasons, a bad_* fixture, a drafter or PLE-only file, is passed by).
void run_sweep(const std::string& dir) {
  int on = 0, refused = 0, other = 0;
  std::vector<std::filesystem::path> files;
  for (const auto& e : std::filesystem::directory_iterator(dir))
    if (e.is_regular_file() && e.path().extension() == ".gguf") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  for (const auto& p : files) {
    ModelFile file;
    std::string error;
    if (!file.open(p.string(), &error)) {
      ++other;
      continue;
    }
    const std::string arch = models::canonical_architecture(file.arch());
    if (arch != "qwen4exp") continue;
    interfaces::ModelOptions mo;
    mo.speculative = false;
    mo.vision = false;
    const auto model = interfaces::open_model(file, mo, &error);
    const std::string name = p.filename().string();
    if (!model) {
      const bool route = error.find("tree route") != std::string::npos;
      refused += route;
      other += !route;
      check(!route, name + ": not refused by the tree route: " + error);
      if (!route) std::printf("  sweep: %s does not open (its own reason): %s\n", name.c_str(), error.c_str());
      continue;
    }
    ++on;
    check(model->model_tree() != nullptr, name + ": opened without a drafter or vision encoder: on the route");
  }
  std::printf("sweep: %d Qwen4 files on the route, %d refused by it, %d others\n", on, refused, other);
}

// A copy of a GGUF file with one more tensor, its data after the others': the test's own fixture.
bool gguf_with_tensor(const std::string& in, const std::string& out, const std::string& name, uint32_t type,
                      const std::vector<uint64_t>& dims, const std::vector<uint8_t>& data, std::string* err) {
  std::ifstream f(in, std::ios::binary);
  const std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  size_t p = 0;
  bool ok = true;
  auto take = [&](void* dst, size_t n) {
    if (p + n > b.size()) ok = false;
    else if (dst) std::memcpy(dst, b.data() + p, n);
    p = ok ? p + n : b.size();
  };
  auto u32 = [&] { uint32_t v = 0; take(&v, 4); return v; };
  auto u64 = [&] { uint64_t v = 0; take(&v, 8); return v; };
  auto text = [&] { const uint64_t n = u64(); std::string s(ok && n <= b.size() - p ? n : 0, '\0'); take(s.data(), s.size()); return s; };
  constexpr size_t kSize[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};  // GGUF value types 0..12 (8 string, 9 array)
  auto skip = [&](auto&& self, uint32_t t) -> void {
    if (t == 8) {
      text();
    } else if (t == 9) {
      const uint32_t et = u32();
      const uint64_t n = u64();
      if (et < 13 && kSize[et]) take(nullptr, size_t(n * kSize[et]));
      else for (uint64_t i = 0; ok && i < n; ++i) self(self, et);
    } else if (t < 13) {
      take(nullptr, kSize[t]);
    } else {
      ok = false;
    }
  };
  const uint32_t magic = u32(), version = u32();
  const uint64_t n_tensors = u64(), n_kv = u64();
  uint64_t align = 32;
  for (uint64_t i = 0; ok && i < n_kv; ++i) {
    const std::string key = text();
    const uint32_t t = u32();
    if (key == "general.alignment" && t == 4) align = u32();
    else skip(skip, t);
  }
  const size_t infos = p;
  for (uint64_t i = 0; ok && i < n_tensors; ++i) {
    text();
    const uint32_t nd = u32();
    take(nullptr, size_t(nd) * 8);
    take(nullptr, 12);
  }
  const size_t infos_end = p, data_begin = (infos_end + align - 1) / align * align;
  if (!ok || magic != 0x46554747u || version < 2 || data_begin > b.size()) return *err = in + ": not a GGUF this test reads", false;
  const uint64_t data_size = b.size() - data_begin, offset = (data_size + align - 1) / align * align;
  std::vector<uint8_t> o(b.begin(), b.begin() + ptrdiff_t(infos_end));
  const uint64_t more = n_tensors + 1;
  std::memcpy(o.data() + 8, &more, 8);
  auto put = [&](const void* v, size_t n) { o.insert(o.end(), static_cast<const uint8_t*>(v), static_cast<const uint8_t*>(v) + n); };
  const uint64_t len = name.size();
  const uint32_t nd = uint32_t(dims.size());
  put(&len, 8);
  put(name.data(), name.size());
  put(&nd, 4);
  put(dims.data(), dims.size() * 8);
  put(&type, 4);
  put(&offset, 8);
  o.resize((o.size() + align - 1) / align * align, 0);
  o.insert(o.end(), b.begin() + ptrdiff_t(data_begin), b.end());
  o.resize(o.size() + size_t(offset - data_size), 0);
  put(data.data(), data.size());
  (void)infos;
  std::ofstream w(out, std::ios::binary);
  w.write(reinterpret_cast<const char*>(o.data()), std::streamsize(o.size()));
  return w.good() ? true : (*err = out + ": not written", false);
}

// A trunk the tree route takes but its reader does not: the open is refused with the reader's reason (never an open
// without a tree, which the engine would load another way).  The tiny NVFP4 file's first routed gate stack given a
// per-tensor scale ([1], as llama.cpp's NAME.scale may be: the description holds it), whose 4 bytes do not split over
// the layer's experts.
void run_bad_trunk(const std::string& dir) {
  const std::string in = dir + "/qwen4exp_nvfp4.gguf";
  const std::string out = (std::filesystem::temp_directory_path() / "qwen4exp_route_test_bad_trunk.gguf").string();
  const float one = 1.0f;
  std::vector<uint8_t> scale(sizeof one);
  std::memcpy(scale.data(), &one, sizeof one);
  std::string error;
  const bool made = gguf_with_tensor(in, out, "blk.0.ffn_gate_exps.scale", /*GGUF F32=*/0, {1}, scale, &error);
  check(made, "bad trunk: the fixture is written: " + error);
  if (!made) return;
  {
    ModelFile file;
    const bool opens = file.open(out, &error);
    check(opens, "bad trunk: the file maps: " + error);
    if (opens) {
      const flyx_tensor_view* s = file.tensor("blk.0.ffn_gate_exps.scale");
      check(s && s->dtype == FLYX_DT_F32 && s->ndim == 1 && s->shape[0] == 1, "bad trunk: the per-tensor scale is there");
      interfaces::ModelOptions mo;
      mo.speculative = false;
      mo.vision = false;
      const auto model = interfaces::open_model(file, mo, &error);
      check(!model && error.find("tree route") != std::string::npos && error.find("split evenly") != std::string::npos,
            "bad trunk: open_model refuses it with the reader's reason: " + error);
      std::printf("bad trunk: open_model: %s\n", model ? "opened" : error.c_str());
    }
  }
  std::error_code ec;
  std::filesystem::remove(out, ec);
}

void run_real(const std::string& path) {
  ModelFile file;
  std::string error;
  const auto t0 = std::chrono::steady_clock::now();
  if (!file.open(path, &error)) {
    check(false, "real: opens: " + error);
    return;
  }
  // The local session: --ctx 8192 --kv 16 --no-spec --ple disk --ple-hot-mb 0 --no-vision (no file is written: a
  // mapped file read where open_model reads it, the routers for the prior's fingerprint).
  interfaces::ModelOptions mo;
  mo.speculative = false;
  mo.vision = false;
  bool opened = false;
  Opened o = open_route("real", file, mo, &opened);
  if (!opened) return;
  const auto t1 = std::chrono::steady_clock::now();
  const ModuleNode* tree = o.model->model_tree();
  const auto t2 = std::chrono::steady_clock::now();
  check_route("real", o, 8192, false, 8192, 8192, /*hosted_ring=*/512, true);
  if (!tree) return;
  check(o.trunk.layers.size() == 40, "real: 40 trunk layers (the file's MTP layer left out)");
  const Session s = session(8192, false, 1, o.caches, Homes::paged);
  const auto t3 = std::chrono::steady_clock::now();
  const GeneratedManifest pre_gen = route("real one pass", o, prefill(s, 8192, 8192, 0));
  const ResourceManifest& pre = pre_gen.manifest;
  const auto t4 = std::chrono::steady_clock::now();
  const GeneratedManifest dec_gen = route("real round", o, round_at(s, 4096));
  const ResourceManifest& dec = dec_gen.manifest;
  check_names_and_provenance("real one pass", pre_gen, o.ref_tree.id);
  check_names_and_provenance("real round", dec_gen, o.ref_tree.id);
  check(pre.steps.size() == 42 && dec.steps.size() == 42, "real: 42 steps a pass and a round (embed, 40 layers, head)");
  check(count_kind(dec, ObjectKind::expert_group) == 40 * 256, "real: expert_group 1: 10240 expert objects");
  check(persistent(pre) == persistent(dec), "real: prefill and decode name the same weight and K/V objects");
  auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
  std::printf("real: open_model %.0f ms, model_tree %.0f ms, a manifest (8192 rows, one pass) %.0f ms; %zu objects, "
              "%zu steps; K/V %llu bytes in %d objects (paged, --kv 16)\n",
              ms(t0, t1), ms(t1, t2), ms(t3, t4), pre.objects.size(), pre.steps.size(),
              (unsigned long long)sum_kind(pre, ObjectKind::kv_exact), count_kind(pre, ObjectKind::kv_exact));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: qwen4exp_route_test <qwen4exp assets dir> [a real Qwen4 GGUF's first shard]\n");
    return 2;
  }
  const std::string dir = argv[1];
  // Separate routed gate/up with hyper-connections, PLE and an MTP layer; merged gate_up (256 experts); a second PLE
  // model; a plain residual with routed experts; a dense FFN.
  for (const char* stem : {"qwen4_moe", "qwen4_35b_gate_up_exps", "qwen4_35b", "qwen4exp_parent", "qwen4_plain_moe",
                           "qwen4_27b"})
    run_tiny(dir, stem);
  run_block_drafter(dir);
  run_off_route(dir);
  run_vision(dir);
  run_sweep(dir);
  run_bad_trunk(dir);
  if (argc > 2) run_real(argv[2]);
  return flyx::test::finish("qwen4exp_route_test");
}
