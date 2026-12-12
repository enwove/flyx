// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The shared decoder tree (models/common/decoder_tree.h) on a model description made here, no file:
//  * layers in the order the caller gives (not the blocks'), each mixer by its kind, then its MLP; the embedding first,
//    the paged drafter before the head; ids in visiting order, the drafter's taken whether or not one is there;
//  * weights as a backend packs them (each tensor 256-aligned, a norm as float32, two pads), an adapter's added;
//  * K/V: a global attention layer's exact and 2-bit draft, a window layer's exact alone, a drafter layer's exact
//    without FP8 at its window;
//  * one workspace every layer shares, widened by an adapter, a drafter and force_q8; the head's on a prompt's last
//    row, a round's every row;
//  * through the manifest generator: a prompt's tail chunk after 64K positions and a drafted round keep the tree's
//    bytes and order (drafter context before the head).
#include <deque>
#include <initializer_list>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "models/common/decoder_tree.h"
#include "models/common/model_tree_builder.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::interfaces;
using flyx::test::check;

namespace {

constexpr int H = 256, V = 512, I = 512, kHeads = 4, kKv = 2, kHd = 64;
constexpr flyx_norm kNoNorm{-1, 0, 0.0, 0.0};

// Tensors are bf16 [shape] whose data no one reads.
struct Desc {
  std::deque<flyx_tensor_view> tensors;  // weights point into it
  std::vector<flyx_weight> weights;
  std::vector<flyx_block> blocks;
  int w(std::initializer_list<int64_t> shape) {
    flyx_tensor_view t{};
    t.dtype = FLYX_DT_BF16;
    uint64_t n = 1;
    for (int64_t s : shape) n *= uint64_t(t.shape[t.ndim++] = s);
    t.nbytes = 2 * n;
    tensors.push_back(t);
    weights.push_back({&tensors.back(), nullptr, nullptr, FLYX_ACT_FORMAT, 0});
    return int(weights.size()) - 1;
  }
  flyx_norm norm(int n) { return {w({n}), 0, 0.0, 1e-6}; }
  int add(const flyx_block& b) {
    blocks.push_back(b);
    return int(blocks.size()) - 1;
  }
  flyx_model_desc view() const {
    flyx_model_desc d{};
    d.hidden = H;
    d.vocab = V;
    d.n_weights = int(weights.size());
    d.n_blocks = int(blocks.size());
    d.weights = weights.data();
    d.blocks = blocks.data();
    return d;
  }
};

struct Model {
  Desc d;
  std::vector<int> mixers, ffns;
  ModelPassLayers pass;
  int global_attn = -1;
};

int attention(Desc& d, int window) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_ATTN;
  flyx_attn_block& a = b.attn;
  a.hidden = H, a.n_heads = kHeads, a.n_kv = kKv, a.head_dim = kHd, a.rot_dim = kHd, a.gate = FLYX_GATE_AFTER_Q;
  a.norm = d.norm(H), a.q_norm = kNoNorm, a.k_norm = kNoNorm;
  a.q = d.w({2 * kHeads * kHd, H}), a.k = d.w({kKv * kHd, H}), a.v = d.w({kKv * kHd, H}), a.o = d.w({H, kHeads * kHd});
  a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = -1;
  a.window = window;
  return d.add(b);
}

int gdn(Desc& d) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_GDN;
  flyx_gdn_block& g = b.gdn;
  g.hidden = H, g.nk = 2, g.nv = 4, g.dk = 32, g.dv = 32, g.conv = 4;
  const int C = 2 * g.nk * g.dk + g.nv * g.dv;
  g.norm = d.norm(H), g.out_norm = d.norm(g.dv);
  g.qkv = d.w({C, H}), g.z = d.w({g.nv * g.dv, H}), g.b = d.w({g.nv, H}), g.a = d.w({g.nv, H});
  g.out = d.w({H, g.nv * g.dv}), g.conv_w = d.w({C, g.conv}), g.A_log = d.w({g.nv}), g.dt_bias = d.w({g.nv});
  g.state = -1;
  return d.add(b);
}

int mlp(Desc& d) {
  flyx_block b{};
  b.kind = FLYX_BLOCK_MLP;
  b.mlp.hidden = H, b.mlp.inter = I, b.mlp.norm = d.norm(H);
  b.mlp.gate = d.w({I, H}), b.mlp.up = d.w({I, H}), b.mlp.down = d.w({H, I});
  return d.add(b);
}

// Four layers (GDN, attention, GDN, attention over a 128 window) whose blocks are made in another order, a tied head,
// and where asked an adapter of `lora_rank` on the global attention's q and a two-layer DFlash2 drafter tapping four
// layers (its taps wider than any layer's input).
void make(Model* m, int lora_rank, bool drafter) {
  Desc& d = m->d;
  const int f0 = mlp(d), f1 = mlp(d), f2 = mlp(d), f3 = mlp(d);
  const int window = attention(d, 128), g1 = gdn(d);
  m->global_attn = attention(d, 0);
  m->mixers = {gdn(d), m->global_attn, g1, window};
  m->ffns = {f3, f2, f1, f0};
  flyx_block e{};
  e.kind = FLYX_BLOCK_EMBED;
  e.embed.hidden = H, e.embed.vocab = V, e.embed.table = d.w({V, H}), e.embed.norm = kNoNorm;
  const int embed = d.add(e);
  flyx_block h{};
  h.kind = FLYX_BLOCK_HEAD;
  h.head.hidden = H, h.head.vocab = V, h.head.vocab_out = V, h.head.norm = d.norm(H), h.head.w = e.embed.table;
  const int head = d.add(h);
  m->pass = {embed, head, 2ull * V * H, 2ull * V * H, true};
  if (lora_rank > 0) {
    const int a = d.w({lora_rank, H}), b = d.w({2 * kHeads * kHd, lora_rank});
    d.blocks[size_t(m->global_attn)].attn.lora[FLYX_LIN_Q] = {a, b, lora_rank, 1.0f};
  }
  if (!drafter) return;
  flyx_block df{};
  df.kind = FLYX_BLOCK_DFLASH2;
  flyx_dflash2_block& x = df.dflash2;
  x.hidden = H, x.n_heads = kHeads, x.n_kv = kKv, x.head_dim = kHd, x.inter = I, x.block = 8, x.n_taps = 4;
  x.sel_rank = 4, x.draft_from = 1, x.embed = embed, x.head = head, x.window = 64;
  x.hidden_norm = d.norm(H), x.norm = d.norm(H), x.fc = d.w({H, 4 * H});
  x.sel_pred = x.sel_succ = x.sel_hid = -1;
  x.first_layer = int(d.blocks.size()) + 1, x.layers = 2;
  d.add(df);
  for (int i = 0; i < x.layers; ++i) {
    flyx_block l{};
    l.kind = FLYX_BLOCK_DFLASH2_LAYER;
    flyx_dflash2_layer_block& y = l.dflash2_layer;
    y.norm = d.norm(H), y.post_norm = d.norm(H), y.q_norm = kNoNorm, y.k_norm = kNoNorm;
    y.q = d.w({kHeads * kHd, H}), y.k = d.w({kKv * kHd, H}), y.v = d.w({kKv * kHd, H}), y.o = d.w({H, kHeads * kHd});
    y.gate = d.w({I, H}), y.up = d.w({I, H}), y.down = d.w({H, I});
    y.attn_conv_proj = y.attn_conv_base = y.mlp_conv_proj = y.mlp_conv_base = -1;
    d.add(l);
  }
}

ModuleNode tree(const Model& m, bool force_q8 = false) {
  return models::common::build_decoder_tree(
      m.d.view(), {.name = "decoder", .mixers = m.mixers, .ffns = m.ffns, .pass = m.pass, .force_q8 = force_q8});
}

uint64_t ws(const ModuleNode& n, int rows, bool prefill) { return n.scratch_fn(rows, prefill).at(0).bytes; }

void preorder(const ModuleNode& n, std::vector<const ModuleNode*>* out) {
  out->push_back(&n);
  for (const auto& c : n.children) preorder(c, out);
}

}  // namespace

int main() {
  Model plain, lora, drafted;
  make(&plain, 0, false);
  make(&lora, 8, false);
  make(&drafted, 0, true);
  const ModuleNode t = tree(plain), tl = tree(lora), td = tree(drafted), tq = tree(plain, /*force_q8=*/true);
  const flyx_model_desc d = plain.d.view();

  // Layout and ids.
  check(t.name == "decoder" && t.children.size() == 3 && t.children[0].kind == ModuleKind::embed &&
            t.children[1].kind == ModuleKind::sequence && t.children[2].kind == ModuleKind::head,
        "embedding, layers, head; no drafter node without a paged drafter");
  const auto& layers = t.children[1].children;
  const ModuleKind kinds[] = {ModuleKind::gdn, ModuleKind::attention, ModuleKind::gdn, ModuleKind::attention};
  check(layers.size() == 4, "a layer for each mixer given");
  for (size_t i = 0; i < layers.size(); ++i)
    check(layers[i].physical_layer == int(i) && layers[i].children.size() == 2 &&
              layers[i].children[0].kind == kinds[i] && layers[i].children[1].kind == ModuleKind::mlp &&
              layers[i].children[1].physical_layer == int(i),
          "layer i: the i-th mixer given, by its kind, then the i-th MLP");
  std::vector<const ModuleNode*> nodes;
  preorder(td, &nodes);
  bool ascending = true;
  for (size_t i = 1; i < nodes.size(); ++i) ascending = ascending && nodes[i]->id == nodes[i - 1]->id + 1;
  check(ascending, "ids follow the visiting order");
  check(td.children.size() == 4 && td.children[2].kind == ModuleKind::drafter,
        "a paged drafter's node before the head");
  check(td.children[3].id == t.children[2].id, "the head's id the same with and without a drafter");

  // Bytes.
  const auto& attn = d.blocks[size_t(plain.global_attn)].attn;
  check(models::common::packed_weight_bytes(d, attn.q) == 2ull * 2 * kHeads * kHd * H + 512,
        "a matrix: its bytes 256-aligned, and two pads");
  check(models::common::packed_weight_bytes(d, attn.norm.w) == 4ull * H + 512, "a bf16 norm counted as float32");
  check(models::common::packed_weight_bytes(d, -1) == 0, "no weight, no bytes");
  uint64_t attn_bytes = 0;
  for (int wi : {attn.norm.w, attn.q, attn.k, attn.v, attn.o}) attn_bytes += models::common::packed_weight_bytes(d, wi);
  check(layers[1].children[0].weights.at(0).bytes == attn_bytes, "the attention node: its weights' packed bytes");
  const uint64_t adapter_bytes = (2ull * 8 * H + 512) + (2ull * 2 * kHeads * kHd * 8 + 512);
  check(tl.children[1].children[1].children[0].weights.at(0).bytes == attn_bytes + adapter_bytes,
        "an adapter adds its two weights' packed bytes");
  check(t.children[0].weights.at(0).bytes == 2ull * V * H && t.children[2].weights.at(0).bytes == 2ull * V * H + 4 * H,
        "embedding and head bytes from the pass layers, the head's with its norm");

  // K/V.
  const auto& global = layers[1].children[0].states;
  const auto& windowed = layers[3].children[0].states;
  check(global.size() == 2 && global[0].object_kind == ObjectKind::kv_exact &&
            global[1].object_kind == ObjectKind::kv_draft,
        "a global attention layer: exact K/V and its 2-bit draft");
  check(windowed.size() == 1 && windowed[0].object_kind == ObjectKind::kv_exact &&
            std::get<KvCache>(windowed[0].data).window == 128,
        "a window layer: exact K/V at its window alone");
  const auto& dstates = td.children[2].states;
  check(dstates.size() == 2 && dstates[1].name == "drafter K/V 1" && !std::get<KvCache>(dstates[1].data).allow_fp8 &&
            std::get<KvCache>(dstates[1].data).window == 64,
        "a K/V for each drafter layer, binary16 at the drafter's window");

  // Workspaces.
  const ModuleNode& leaf = layers[0].children[0];
  bool shared = true;
  for (int rows : {1, 64, 4096})
    for (bool prefill : {false, true})
      for (const auto& layer : layers)
        for (const auto& c : layer.children) shared = shared && ws(c, rows, prefill) == ws(leaf, rows, prefill);
  check(shared, "every layer's leaves share one workspace");
  check(ws(tl.children[1].children[0].children[0], 64, true) > ws(leaf, 64, true), "an adapter widens it");
  check(ws(td.children[1].children[0].children[0], 4096, true) > ws(leaf, 4096, true), "so does a drafter's block");
  check(!t.dims.hc && tq.dims.hc && tq.children[2].dims.hc &&
            ws(tq.children[1].children[0].children[0], 4096, true) > ws(leaf, 4096, true),
        "force_q8: 8-bit inputs' workspace in the layers and the head");
  const ModuleNode& head = t.children[2];
  check(ws(head, 4096, true) == ws(head, 1, true) && ws(head, 8, false) > ws(head, 1, false),
        "the head runs a prompt's last row, a round's every row");

  // Through the manifest generator.
  ManifestGenOptions opts;
  opts.drafter_context_before_head = true;
  ManifestRequest prompt;
  prompt.rows = 5000, prompt.pass_rows = 4096, prompt.pos_begin = 65536, prompt.context = 70536;
  prompt.speculation = true;
  const ResourceManifest pm = models::common::generate_tree_manifest(td, prompt, opts).manifest;
  uint64_t dense = 0, tree_dense = 0;
  for (const auto& o : pm.objects) dense += o.kind == ObjectKind::dense_weights ? o.bytes : 0;
  for (const auto& layer : td.children[1].children)
    for (const auto& c : layer.children) tree_dense += c.weights.at(0).bytes;
  check(dense == tree_dense, "the manifest's dense weights: the tree's bytes");
  int last_visit = -1, tail_rows = 0;
  bool ordered = true, context_then_head = false;
  for (size_t i = 0; i < pm.steps.size(); ++i) {
    const ResourceStep& st = pm.steps[i];
    if (st.chunk != 1) continue;
    if (st.kind == StepKind::layer) {
      ordered = ordered && st.visit > last_visit;
      last_visit = st.visit;
      tail_rows = st.rows;
    }
    if (st.kind == StepKind::drafter_context)
      context_then_head = i + 1 < pm.steps.size() && pm.steps[i + 1].kind == StepKind::head;
  }
  check(ordered && last_visit == 3 && tail_rows == 904, "the tail chunk: its 904 rows through the layers in order");
  check(context_then_head, "the drafter's context before the head");
  ManifestRequest round;
  round.phase = ManifestPhase::decode, round.round_rows = 8, round.context = 70536, round.speculation = true;
  bool drafter_round = false;
  for (const auto& st : models::common::generate_tree_manifest(td, round, opts).manifest.steps)
    drafter_round = drafter_round || (st.kind == StepKind::drafter_round && st.rows == 8);
  check(drafter_round, "a drafted round: the drafter's block of 8 rows");

  // An explicit FLYX_PAGED_KV_OFF session through the real builder (the drafted tree above is the one Qwen35's
  // generate_tree_manifest builds and walks): the visit K/V, its draft and recurrent objects are stated under no
  // geometry at all, and under an OFF geometry not at all -- the quote priced them in the session's own memory.
  {
    const auto geo = [](std::vector<KvHome> homes, PagedKvMode mode) {
      auto g = std::make_shared<SessionKvGeometry>();
      g->kv_cap = 8192;
      g->rows_cap = INT32_MAX;
      g->wide_rows = 16;
      g->cache_home = std::move(homes);
      g->paged_kv_mode = mode;
      return g;
    };
    // Two target caches (the global and window attention visits); the drafter's K/V is model-owned, not a target.
    const auto owner_geo = geo({KvHome::paged, KvHome::paged}, PagedKvMode::unknown);
    const auto off_geo = geo({KvHome::arena, KvHome::arena}, PagedKvMode::off);
    const auto unknown_arena_geo = geo({KvHome::arena, KvHome::arena}, PagedKvMode::unknown);
    ManifestRequest round_req;
    round_req.phase = ManifestPhase::decode, round_req.round_rows = 8, round_req.context = 64;
    round_req.speculation = true, round_req.kv_draft = true;
    const auto gen = [&](ManifestRequest r, const std::shared_ptr<const SessionKvGeometry>& g) {
      r.kv_geometry = g;
      return models::common::generate_tree_manifest(td, r, opts).manifest;
    };
    const auto is_visit_state = [](const ResourceObject& o) {
      return o.owner.kind == OwnerKind::visit &&
             (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft ||
              o.kind == ObjectKind::recurrent_state);
    };
    const auto state_count = [&](const ResourceManifest& m) {
      int n = 0;
      for (const auto& o : m.objects) n += is_visit_state(o) ? 1 : 0;
      return n;
    };
    const auto state_bytes = [&](const ResourceManifest& m) {
      uint64_t b = 0;
      for (const auto& o : m.objects)
        if (is_visit_state(o)) b += o.bytes;
      return b;
    };
    const auto keys_of = [](const ResourceManifest& m) {
      std::set<uint64_t> keys;
      for (const auto& o : m.objects) keys.insert(o.key);
      return keys;
    };
    const auto uses_legal = [](const ResourceManifest& m) {
      for (const auto& st : m.steps)
        for (const auto& u : st.uses)
          if (u.object < 0 || size_t(u.object) >= m.objects.size()) return false;
      return true;
    };
    const auto state_uses = [&](const ResourceManifest& m) {
      int n = 0;
      for (const auto& st : m.steps)
        for (const auto& u : st.uses)
          if (is_visit_state(m.objects[size_t(u.object)])) ++n;
      return n;
    };
    const auto weight_bytes = [](const ResourceManifest& m) {
      uint64_t b = 0;
      for (const auto& o : m.objects)
        if (o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::embed_weights ||
            o.kind == ObjectKind::head_weights || o.kind == ObjectKind::drafter_weights)
          b += o.bytes;
      return b;
    };
    const auto count_kind_owner = [](const ResourceManifest& m, ObjectKind kind, OwnerKind owner) {
      int n = 0;
      for (const auto& o : m.objects) n += o.kind == kind && o.owner.kind == owner;
      return n;
    };

    const ResourceManifest owner_m = gen(round_req, owner_geo);
    const ResourceManifest off_m = gen(round_req, off_geo);
    const ResourceManifest owner_again = gen(round_req, owner_geo);
    check(owner_m.refusal.empty() && state_count(owner_m) > 0 && state_uses(owner_m) > 0 && uses_legal(owner_m),
          "OFF builder, owner: visit K/V and draft objects published and used");
    check(count_kind_owner(owner_m, ObjectKind::kv_draft, OwnerKind::visit) == 1,
          "OFF builder, owner: the global visit's 2-bit draft object");
    check(off_m.refusal.empty() && state_count(off_m) == 0 && state_uses(off_m) == 0 && uses_legal(off_m),
          "OFF builder: no visit K/V, draft or recurrent objects, and no uses of them");
    check(weight_bytes(off_m) == weight_bytes(owner_m) &&
              count_kind_owner(off_m, ObjectKind::kv_exact, OwnerKind::model) ==
                  count_kind_owner(owner_m, ObjectKind::kv_exact, OwnerKind::model) &&
              count_kind_owner(owner_m, ObjectKind::kv_exact, OwnerKind::model) == 2 &&
              count_kind_owner(off_m, ObjectKind::graph, OwnerKind::region) == 1 &&
              off_m.steps.size() == owner_m.steps.size(),
          "OFF builder: weights, the drafter's own K/V, the round graph and the steps stand");
    bool same_workspace = off_m.steps.size() == owner_m.steps.size();
    for (size_t i = 0; same_workspace && i < off_m.steps.size(); ++i)
      same_workspace = off_m.steps[i].workspace_bytes() == owner_m.steps[i].workspace_bytes();
    check(same_workspace, "OFF builder: every step's workspace is the owner's");
    std::set<uint64_t> want_keys = keys_of(owner_m);
    for (const auto& o : owner_m.objects)
      if (is_visit_state(o)) want_keys.erase(o.key);
    check(keys_of(off_m) == want_keys && keys_of(owner_again) == keys_of(owner_m) &&
              state_count(owner_again) == state_count(owner_m) && off_geo->paged_kv_off(),
          "OFF builder: retained keys are the owner's minus the visit state's; owner again is unchanged");
    uint64_t total_owner = 0, total_off = 0;
    for (const auto& o : owner_m.objects) total_owner += o.bytes;
    for (const auto& o : off_m.objects) total_off += o.bytes;
    check(total_owner - total_off == state_bytes(owner_m),
          "OFF builder: the manifest charges exactly the visit state less (no double charge)");

    const ResourceManifest unknown_m = gen(round_req, unknown_arena_geo);
    check(unknown_m.refusal.empty() && state_count(unknown_m) == state_count(owner_m),
          "OFF builder: all-arena homes under an unknown mode publish as before (never inferred)");
    const ResourceManifest tiered_unknown = gen(round_req, geo({KvHome::tiered, KvHome::tiered}, PagedKvMode::unknown));
    check(tiered_unknown.refusal.empty() && state_count(tiered_unknown) == state_count(owner_m),
          "OFF builder: tiered homes alone change nothing (no silent downgrade to OFF)");
    const ResourceManifest hosted_off = gen(round_req, geo({KvHome::hosted_qsa, KvHome::arena}, PagedKvMode::off));
    check(hosted_off.refusal.empty() && state_count(hosted_off) == 0,
          "OFF builder: a hosted QSA home under OFF is legal and excluded like the arena's");

    const ResourceManifest mixed_off = gen(round_req, geo({KvHome::paged, KvHome::arena}, PagedKvMode::off));
    check(mixed_off.refusal.find("FLYX_PAGED_KV_OFF") != std::string::npos && mixed_off.objects.empty(),
          "OFF builder: an OFF geometry with a paged home is refused (" + mixed_off.refusal + ")");
    ManifestRequest indexed_req = round_req;
    indexed_req.kv_indexed = true;
    const ResourceManifest indexed_off = gen(indexed_req, off_geo);
    check(indexed_off.refusal.find("indexed") != std::string::npos &&
              indexed_off.refusal.find("FLYX_PAGED_KV_OFF") != std::string::npos && indexed_off.objects.empty(),
          "OFF builder: indexed under OFF refuses instead of pretending a draft plane ran (" +
              indexed_off.refusal + ")");
    const ResourceManifest indexed_owner = gen(indexed_req, owner_geo);
    int draft_uses = 0;
    for (const auto& st : indexed_owner.steps)
      for (const auto& u : st.uses)
        if (indexed_owner.objects[size_t(u.object)].kind == ObjectKind::kv_draft) ++draft_uses;
    check(indexed_owner.refusal.empty() && draft_uses > 0 && count_kind_owner(indexed_owner, ObjectKind::kv_draft, OwnerKind::visit) == 1,
          "OFF builder, owner indexed: the draft plane is published and read as before");
  }

  // What the builder refuses.
  bool threw = false;
  try {
    tree(Model{plain.d, plain.mixers, {plain.ffns[0]}, plain.pass});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "mixers and FFNs of different counts are refused");
  threw = false;
  try {
    tree(Model{plain.d, plain.ffns, plain.ffns, plain.pass});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "a mixer that is neither attention nor GDN is refused");
  return flyx::test::finish("decoder_tree_test");
}
