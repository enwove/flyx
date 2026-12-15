// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/qwen4exp/model_tree.h"

#include <algorithm>
#include <tuple>
#include <utility>

#include "core/interfaces/op_sizing.h"
#include "core/interfaces/options.h"
#include "models/common/model_tree_builder.h"
#include "models/drafters/drafter_tree.h"

namespace flyx::models::qwen4exp {
namespace {

using interfaces::KvCache;
using interfaces::ManifestGenOptions;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::StepGranularity;
using interfaces::WeightBlock;
using interfaces::WorkspaceItem;
using interfaces::WorkspaceOp;
namespace op_sizing = interfaces::op_sizing;

uint64_t u(int64_t v) { return v > 0 ? uint64_t(v) : 0; }
uint64_t a256(uint64_t b) { return op_sizing::align_up(b, op_sizing::kBufferAlignBytes); }

// Claims description weights for the trunk, each once.
class Reader {
 public:
  Reader(const flyx_model_desc& d, Qwen4Trunk* t) : d_(d), t_(t), claimed_(size_t(std::max(d.n_weights, 0)), 0) {}

  bool fail(const std::string& why) {
    if (err_.empty()) err_ = why;
    return false;
  }
  const std::string& error() const { return err_; }
  bool ok() const { return err_.empty(); }

  uint64_t bytes(int w) const {
    const flyx_weight& x = d_.weights[w];
    uint64_t b = 0;
    for (const flyx_tensor_view* v : {x.t, x.scale, x.scale2})
      if (v) b += v->nbytes;
    return b;
  }
  std::string name(int w) const {
    return w >= 0 && w < d_.n_weights && d_.weights[w].t && d_.weights[w].t->name ? d_.weights[w].t->name
                                                                                   : "#" + std::to_string(w);
  }
  bool valid(int w) const { return w >= 0 && w < d_.n_weights && d_.weights[w].t; }

  bool claim(int w, std::vector<int>* into, uint64_t* sum, const std::string& what) {
    if (w < 0) return true;
    if (!valid(w)) return fail(what + ": weight index " + std::to_string(w) + " outside the description");
    if (claimed_[size_t(w)]) return fail(what + ": weight " + name(w) + " claimed twice");
    claimed_[size_t(w)] = 1;
    into->push_back(w);
    *sum += bytes(w);
    const int act = d_.weights[w].activations;
    if (act == FLYX_ACT_Q8 || act == FLYX_ACT_MXFP8_Q8) t_->q8_inputs = true;
    return true;
  }
  bool claim_norm(const flyx_norm& n, std::vector<int>* into, uint64_t* sum, const std::string& what) {
    return claim(n.w, into, sum, what);
  }
  bool claim_lora(const flyx_lora& l, std::vector<int>* into, uint64_t* sum, const std::string& what) {
    if (l.rank <= 0) return true;
    return claim(l.a, into, sum, what) && claim(l.b, into, sum, what);
  }
  int rows(int w) const { return valid(w) && d_.weights[w].t->ndim >= 1 ? int(d_.weights[w].t->shape[0]) : 0; }
  flyx_dtype dtype(int w) const { return valid(w) ? flyx_dtype(d_.weights[w].t->dtype) : FLYX_DT_F32; }

  std::vector<int> unclaimed() const {
    std::vector<int> out;
    for (size_t i = 0; i < claimed_.size(); ++i)
      if (!claimed_[i]) out.push_back(int(i));
    return out;
  }

 private:
  const flyx_model_desc& d_;
  Qwen4Trunk* t_;
  std::vector<uint8_t> claimed_;
  std::string err_;
};

// The model-global needs of WorkspaceOpKind::generic, as row_needs (backends/cuda/runtime/state.cpp) derives them
// for the block kinds a Qwen4 trunk holds.  Captured by value in the tree's sizing functions.
struct Needs {
  op_sizing::GenericWorkspaceDims draft{};
  int hidden = 0, streams = 1, k = 0, proj = 0, act = 0, q = 0, gdn_o = 0;
  int n_heads = 0, head_dim = 0, qsa_n_heads = 0, qsa_head_dim = 0, gdn_nk = 0, gdn_nv = 0, gdn_dk = 0, gdn_dv = 0;
  int ple_embed = 0, ple_input = 0, index_proj = 0;
  int moe_experts = 0, moe_topk = 0, moe_inter = 0;
  flyx_dtype moe_dtype = FLYX_DT_GGML_Q8_0;
  bool q8 = false, glu = false, global_attn = false, hc = false;
};

Needs needs_of(const Qwen4Trunk& t) {
  Needs n;
  n.hidden = t.hidden;
  n.streams = t.hc ? t.streams : 1;
  n.hc = t.hc;
  n.draft = t.draft_workspace;
  n.q8 = t.q8_inputs || n.draft.q8_parts;
  auto ks = [&](std::initializer_list<int> l) { n.k = std::max(n.k, std::max(l)); };
  const int W = n.streams * t.hidden;
  if (t.hc) {
    n.proj = std::max({n.proj, W, t.hc_rank + t.streams});
    n.act = std::max(n.act, t.hc_rank + t.streams);
    ks({W, t.hc_rank});
  }
  for (const TrunkLayer& L : t.layers) {
    if (L.ple >= 0) {
      const int Z = L.ple_heads * L.ple_row_width;
      n.ple_embed = std::max(n.ple_embed, Z);
      n.ple_input = std::max(n.ple_input, W + 1);
      n.proj = std::max(n.proj, W);
      n.act = std::max(n.act, W);
      ks({Z});
    }
    if (L.attention) {
      if (L.qsa) {
        n.index_proj = std::max(n.index_proj, (1 + L.index_heads) * L.index_dim);
        n.qsa_n_heads = std::max(n.qsa_n_heads, L.n_heads);
        n.qsa_head_dim = std::max(n.qsa_head_dim, L.head_dim);
      }
      n.proj = std::max(n.proj, L.mixer_in);
      n.act = std::max(n.act, L.n_heads * L.head_dim);
      n.q = std::max(n.q, L.n_heads * L.head_dim);
      n.n_heads = std::max(n.n_heads, L.n_heads);
      n.head_dim = std::max(n.head_dim, L.head_dim);
      n.global_attn = n.global_attn || L.window == 0;
      ks({t.hidden, L.n_heads * L.head_dim});
    } else {
      const int vw = L.gdn_nv * L.gdn_dv;
      n.proj = std::max(n.proj, L.mixer_in);
      n.act = std::max(n.act, vw);
      n.gdn_o = std::max(n.gdn_o, vw);
      n.gdn_nk = std::max(n.gdn_nk, L.gdn_nk);
      n.gdn_nv = std::max(n.gdn_nv, L.gdn_nv);
      n.gdn_dk = std::max(n.gdn_dk, L.gdn_dk);
      n.gdn_dv = std::max(n.gdn_dv, L.gdn_dv);
      ks({t.hidden, vw});
    }
    if (L.moe) {
      n.proj = std::max({n.proj, L.n_experts, 2 * L.shared_inter});
      n.act = std::max(n.act, L.shared_inter);
      if (L.shared_inter) ks({L.shared_inter});
      n.moe_experts = std::max(n.moe_experts, L.n_experts);
      n.moe_topk = std::max(n.moe_topk, L.top_k);
      n.moe_inter = std::max(n.moe_inter, L.expert_inter);
      n.moe_dtype = L.expert_dtype;
      ks({t.hidden, L.expert_inter, 2 * t.hidden});
    } else {
      n.proj = std::max(n.proj, 2 * L.inter);
      n.act = std::max(n.act, L.inter);
      n.glu = true;  // unpacked gate/up: the backend's packing is its own (estimate)
      ks({t.hidden, L.inter});
    }
  }
  ks({t.hidden});  // the head
  return n;
}

op_sizing::GenericWorkspaceDims workspace_dims(const Needs& n) {
  auto g = n.draft;
  g.hidden = n.hidden;
  g.k_max = op_sizing::round_up_64(std::max(n.k, g.k_max));
  g.proj = n.proj;
  g.act = n.act;
  g.q = n.q;
  g.gdn_o = n.gdn_o;
  g.n_heads = n.n_heads;
  g.head_dim = n.head_dim;
  g.qsa_n_heads = n.qsa_n_heads;
  g.qsa_head_dim = n.qsa_head_dim;
  g.index_proj = n.index_proj;
  g.gdn_nk = n.gdn_nk;
  g.gdn_nv = n.gdn_nv;
  g.gdn_dk = n.gdn_dk;
  g.gdn_dv = n.gdn_dv;
  g.q8_parts = n.q8;
  g.need_glu = n.glu;
  g.has_global_attn = n.global_attn;
  g.hc_streams = n.hc ? n.streams : 0;
  g.ple_embed = n.ple_embed;
  g.ple_input = n.ple_input;
  return g;
}

WorkspaceOp generic_workspace(const Needs& n, int rows, bool prefill, const std::string& name) {
  WorkspaceOp op;
  op.name = name;
  if (rows <= 0 || n.hidden <= 0) return op;
  const uint64_t r = u(rows);
  auto g = workspace_dims(n);
  g.moe_experts = n.moe_experts;
  g.moe_topk = n.moe_topk;
  g.moe_inter = n.moe_inter;
  auto add = [&](const char* what, uint64_t b) {
    if (b == 0) return;
    op.items.push_back({what, b});
    op.bytes += b;
  };
  // The generic carve's pieces (op_sizing::generic_workspace_parts), the experts' execution buffers by this model's
  // estimates (moe_task_room as moe_pairs_and_tasks_bytes, moe_stage_size as moe_stage_bytes): in a prefill pass they
  // overlay slots p, a and b, h apart (the backend's generic carve).  Beside the overlay PLE rows share slot a,
  // index_proj sits in slot a right after R * act, and hc_norm sits after non-GDN slot a (overlaying GDN/attention);
  // without the overlay index_proj stays in the prefix (and a round holds PLE rows in the prefix and hc_norm in its
  // HC carry).
  op_sizing::GenericWorkspaceParts parts = op_sizing::generic_workspace_parts(rows, g, prefill);
  if (n.moe_experts > 0) {
    const uint64_t tk = u(n.moe_topk);
    parts.moe_exec =
        a256(r * tk * std::max<uint64_t>(2 * u(n.moe_inter), u(n.hidden)) * sizeof(float)) +  // gate|up or down
        a256(r * tk * u(n.moe_inter) * sizeof(float)) +                                       // activations
        op_sizing::moe_pairs_and_tasks_bytes(rows, n.moe_topk) +
        a256(op_sizing::moe_stage_bytes(rows, n.hidden, n.moe_topk, n.moe_inter, prefill, n.moe_dtype));
  }
  add(prefill ? (parts.overlay ? "GEMM scratch and adapters (op_sizing::generic_workspace_parts)"
                               : "GEMM scratch, adapters and index projection (op_sizing::generic_workspace_parts)")
              : "GEMM scratch, adapters, index projection and PLE rows (op_sizing::generic_workspace_parts)",
      parts.prefix);
  add("post_raw, MoE indices and weights", parts.moe_kept);
  add("h (apart from slot b beside the MoE overlay)", parts.h);
  if (parts.overlay) {
    add("MoE gate|up, activations, pairs, tasks and input stage over slots p/a/b (PLE and index_proj in a, HC norm "
        "overlaid)",
        std::max(parts.moe_exec, parts.slots));
  } else {
    add("MoE gate|up, activations, pairs, tasks and input stage (estimates)", parts.moe_exec);
    add(prefill ? "slots p/a/b (PLE rows in a, HC norm in b)" : "slots p/a/b", parts.slots);
  }
  return op;
}

bool is_hc(const flyx_model_desc& d, int b, int phase) {
  return b >= 0 && b < d.n_blocks && d.blocks[b].kind == FLYX_BLOCK_HC && d.blocks[b].hc.phase == phase;
}

// Each block's place among the description's mixers in block order: an ATTN or REL_ATTN block on a K/V state only
// drafting does not read, and every GDN block, count; -1 for the rest.  The visits a session's paged K/V planes are
// bound to are numbered this way (CUDA alloc_state's kv_visit).
std::vector<int> mixer_ordinals(const flyx_model_desc& d) {
  std::vector<int> out(size_t(std::max(d.n_blocks, 0)), -1);
  auto own_kv = [&](int s) { return s >= 0 && s < d.n_states && !d.states[s].draft; };
  int next = 0;
  for (int b = 0; b < d.n_blocks; ++b) {
    const flyx_block& blk = d.blocks[b];
    if ((blk.kind == FLYX_BLOCK_ATTN && own_kv(blk.attn.kv)) ||
        (blk.kind == FLYX_BLOCK_REL_ATTN && own_kv(blk.rel_attn.kv)) || blk.kind == FLYX_BLOCK_GDN)
      out[size_t(b)] = next++;
  }
  return out;
}

// Each K/V state's ABI 90 target cache ordinal: its place among the description's non-draft K/V states (CUDA
// alloc_state's target_ord_of, the index of flyx_seq_layout's per-cache arrays); -1 for every other state.
std::vector<int> target_cache_ordinals(const flyx_model_desc& d) {
  std::vector<int> out(size_t(std::max(d.n_states, 0)), -1);
  int next = 0;
  for (int s = 0; s < d.n_states; ++s)
    if (d.states[s].kind == FLYX_STATE_KV && !d.states[s].draft) out[size_t(s)] = next++;
  return out;
}

// Leaves the flagged objects out of a generated manifest and renumbers the rest in order (ids, step uses,
// provenance, compute splits, placement), so the K/V a session holds itself never needs a copy of the tree.
void drop_objects(interfaces::GeneratedManifest& gen, const std::vector<uint8_t>& drop) {
  interfaces::ResourceManifest& m = gen.manifest;
  const size_t n = m.objects.size();
  std::vector<int> to(n, -1);
  int kept = 0;
  for (size_t i = 0; i < n; ++i)
    if (!drop[i]) to[i] = kept++;
  if (size_t(kept) == n) return;
  // A kept entry before the first dropped one stays in place: moving it onto itself would leave it valid but
  // unspecified (libstdc++ empties a self-moved string or vector: object names, provenance ancestors).
  auto compact = [&](auto& v) {
    if (v.size() != n) return;
    size_t w = 0;
    for (size_t i = 0; i < n; ++i) {
      if (drop[i]) continue;
      if (w != i) v[w] = std::move(v[i]);
      ++w;
    }
    v.resize(w);
  };
  compact(m.objects);
  for (size_t i = 0; i < m.objects.size(); ++i) m.objects[i].id = int(i);
  compact(gen.provenance);
  for (size_t i = 0; i < gen.provenance.size(); ++i) gen.provenance[i].object_id = int(i);
  compact(gen.placement.locations);
  compact(gen.placement.hold_between_uses);
  auto gone = [&](int id) { return id < 0 || size_t(id) >= n || drop[size_t(id)]; };
  for (interfaces::ResourceStep& st : m.steps) {
    std::erase_if(st.uses, [&](const interfaces::StepUse& u) { return gone(u.object); });
    for (interfaces::StepUse& u : st.uses) u.object = to[size_t(u.object)];
  }
  for (interfaces::StepComputeSplit& sp : gen.step_splits) {
    for (std::vector<int>* ids : {&sp.gpu_objects, &sp.cpu_objects}) {
      std::erase_if(*ids, gone);
      for (int& id : *ids) id = to[size_t(id)];
    }
  }
}

// Each QSA layer's own selection on its visit's steps (ResourceStep::kv_indexer into kv_indexers, each distinct
// selection once): KvIndexerSpec::grouped_indexer_of_budget of its group and token budget, whatever its cache's home
// (a hosted or arena cache has no object; its step carries the selection alone, and the hosted fetch is the session's
// quote, SessionKvGeometry::hosted_*_row_bytes).  On a paged full-context cache, each exact K/V use also states the
// positions the step's rows read in place (read_in_place_bytes: their union, KvIndexerSpec::rows_read_tokens, at least
// the bytes the step writes), only where fewer than the use's span: the read a host-memory plane costs on the link,
// and the HBM credit the step's dedupe takes.  A layer whose budget is not whole groups (the backend refuses it)
// claims nothing.
void stamp_native_indexers(const Qwen4Trunk& trunk, const std::vector<Qwen4KvHome>& kv_home, bool kv_fp8,
                           interfaces::ResourceManifest* m) {
  std::vector<int> spec_of(trunk.layers.size(), -1);
  std::vector<const TrunkLayer*> layer_at(trunk.layers.size(), nullptr);
  for (const TrunkLayer& L : trunk.layers) {
    if (!L.attention || !L.qsa || L.layer < 0 || size_t(L.layer) >= spec_of.size()) continue;
    layer_at[size_t(L.layer)] = &L;
    const interfaces::KvIndexerSpec s =
        interfaces::KvIndexerSpec::grouped_indexer_of_budget(L.index_group, L.index_budget);
    if (!s.valid()) continue;
    int id = -1;
    for (size_t k = 0; k < m->kv_indexers.size() && id < 0; ++k)
      if (m->kv_indexers[k].same_selection(s)) id = int(k);
    if (id < 0) {
      id = int(m->kv_indexers.size());
      m->kv_indexers.push_back(s);
    }
    spec_of[size_t(L.layer)] = id;
  }
  if (m->kv_indexers.empty()) return;
  for (interfaces::ResourceStep& st : m->steps) {
    if (st.kind != interfaces::StepKind::layer || st.visit < 0 || size_t(st.visit) >= spec_of.size()) continue;
    const int id = spec_of[size_t(st.visit)];
    if (id < 0) continue;
    st.kv_indexer = id;
    const TrunkLayer& L = *layer_at[size_t(st.visit)];
    st.indexed_cache = L.kv_cache;
    if (L.window != 0 || size_t(st.visit) >= kv_home.size() || kv_home[size_t(st.visit)] != Qwen4KvHome::paged_object)
      continue;
    const interfaces::KvIndexerSpec& s = m->kv_indexers[size_t(id)];
    // A plane's row as KvCache sizes it (reconcile_qwen4_manifest's kv_row): data, then the FP8 scales.
    const bool fp8 = kv_fp8;  // a full-context cache: FP8 whenever the request asks
    const uint64_t prow = u(L.n_kv) * u(L.head_dim) * (fp8 ? 1 : 2);
    const uint64_t srow = fp8 ? u(L.n_kv) * sizeof(float) : 0;
    if (prow == 0) continue;
    for (interfaces::StepUse& use : st.uses) {
      if (use.object < 0 || size_t(use.object) >= m->objects.size()) continue;
      const interfaces::ResourceObject& o = m->objects[size_t(use.object)];
      if (o.kind != ObjectKind::kv_exact || o.owner.kind != interfaces::OwnerKind::visit || o.owner.index != st.visit)
        continue;
      if (o.bytes % (prow + srow) != 0) continue;  // not this row's planes (reconcile_qwen4_manifest refuses it)
      const uint64_t slots = o.bytes / (prow + srow);
      const uint64_t row = srow > 0 && use.offset >= slots * prow ? srow : prow;
      const int64_t seen = int64_t(use.bytes / row);
      const int64_t read = s.rows_read_tokens(seen, std::max(st.rows, 1));
      if (read >= seen) continue;
      const uint64_t in_place = std::max<uint64_t>(use.write_bytes, uint64_t(read) * row);
      if (in_place < use.bytes) use.read_in_place_bytes = in_place;
    }
  }
}

}  // namespace

bool read_qwen4_trunk(const flyx_model_desc& d, std::span<const flyx_node> program, Qwen4Trunk* out,
                      std::string* err) {
  Qwen4Trunk t;
  t.hidden = d.hidden;
  t.vocab = d.vocab;
  Reader rd(d, &t);
  if (d.n_states > 0 && d.states) t.states.assign(d.states, d.states + d.n_states);
  auto done = [&](bool ok) {
    // Every unpaged state the trunk names is the description's, of the kind its block reads: its fixed object's floor
    // and identity are that state's.
    for (const TrunkLayer& L : t.layers)
      for (const auto& [state, kind, what] : {std::tuple{L.gdn_state, int(FLYX_STATE_GDN), "GDN"},
                                              std::tuple{L.index_state, int(FLYX_STATE_INDEXER), "INDEXER"},
                                              std::tuple{L.ple_state, int(FLYX_STATE_PLE), "PLE"}})
        if (state >= 0 && (size_t(state) >= t.states.size() || t.states[size_t(state)].kind != kind))
          rd.fail("layer " + std::to_string(L.layer) + ": state " + std::to_string(state) + " is no FLYX_STATE_" +
                  what + " of the description");
    if (!ok || !rd.ok()) {
      if (err) *err = "qwen4 trunk: " + rd.error();
      return false;
    }
    // A context step's workspace follows the generic carve for MTP, KV-shared MTP, and EAGLE-4 drafters.
    for (int b = 0; b < d.n_blocks; ++b) {
      const int k = d.blocks[b].kind;
      if ((k == FLYX_BLOCK_MTP && drafters::mtp_weight_parts_refusal(d, b).empty()) ||
          k == FLYX_BLOCK_KV_SHARED_MTP || k == FLYX_BLOCK_EAGLE4) {
        t.mtp_parts = true;
      }
    }
    t.unclaimed_weights = rd.unclaimed();
    *out = std::move(t);
    return true;
  };

  std::vector<flyx_node> runs;
  std::vector<std::pair<size_t, int>> raw_taps;  // (runs.size() before TAP, arg1)
  for (const flyx_node& n : program) {
    if (n.kind == FLYX_NODE_RUN) {
      if (n.block < 0 || n.block >= d.n_blocks) return done(rd.fail("RUN of a block outside the description"));
      runs.push_back(n);
    } else if (n.kind == FLYX_NODE_TAP) {
      ++t.program_taps;
      raw_taps.push_back({runs.size(), n.arg1});
      if ((n.arg1 & FLYX_TAP_NORMED) != 0) t.has_post_norm_tap = true;
    } else if (n.kind == FLYX_NODE_CONTEXT) {
      ++t.program_contexts;
    } else {
      return done(rd.fail("prefill program node kind " + std::to_string(n.kind) + " (RUN, TAP, CONTEXT only)"));
    }
  }
  auto kind = [&](size_t i) { return i < runs.size() ? d.blocks[runs[i].block].kind : -1; };
  auto block = [&](size_t i) { return i < runs.size() ? runs[i].block : -1; };
  const std::vector<int> ordinal = mixer_ordinals(d);
  const std::vector<int> cache_of = target_cache_ordinals(d);
  t.kv_cache_layer.assign(size_t(std::count_if(cache_of.begin(), cache_of.end(), [](int c) { return c >= 0; })), -1);

  size_t i = 0;
  if (kind(i) != FLYX_BLOCK_EMBED) return done(rd.fail("the program does not open with the embedding"));
  t.embed = block(i++);
  {
    const flyx_embed_block& e = d.blocks[t.embed].embed;
    rd.claim(e.table, &t.embed_weights, &t.embed_bytes, "embed table");
    if (e.has_norm) rd.claim_norm(e.norm, &t.embed_weights, &t.embed_bytes, "embed norm");
    t.embed_dtype = rd.dtype(e.table);
  }
  if (is_hc(d, block(i), FLYX_HC_EXPAND)) {
    t.hc_expand = block(i++);
    const flyx_hc_block& h = d.blocks[t.hc_expand].hc;
    if (h.down >= 0 || h.up >= 0 || h.inject >= 0 || h.norm.w >= 0)
      return done(rd.fail("HC expand with weights (this reader claims none there)"));
    t.hc = true;
    t.streams = h.streams;
    t.hc_rank = h.rank;
  }

  auto claim_hc_mix = [&](int b, std::vector<int>* into, uint64_t* sum, const std::string& what) {
    const flyx_hc_block& h = d.blocks[b].hc;
    rd.claim(h.down, into, sum, what);
    rd.claim(h.up, into, sum, what);
    rd.claim(h.inject, into, sum, what);
    rd.claim_norm(h.norm, into, sum, what);
  };
  auto weightless_hc = [&](int b) {
    const flyx_hc_block& h = d.blocks[b].hc;
    return h.down < 0 && h.up < 0 && h.inject < 0 && h.norm.w < 0;
  };

  std::vector<size_t> layer_open_run;
  while (i < runs.size() && kind(i) != FLYX_BLOCK_HEAD && !is_hc(d, block(i), FLYX_HC_COLLAPSE)) {
    layer_open_run.push_back(i);
    TrunkLayer L;
    L.layer = int(t.layers.size());
    const std::string at = "layer " + std::to_string(L.layer);
    if (kind(i) == FLYX_BLOCK_PLE) L.ple = block(i++);
    if (is_hc(d, block(i), FLYX_HC_MIX)) L.hc_attn_mix = block(i++);
    if (kind(i) != FLYX_BLOCK_ATTN && kind(i) != FLYX_BLOCK_GDN)
      return done(rd.fail(at + ": block kind " + std::to_string(kind(i)) + " where its mixer (ATTN or GDN) runs"));
    L.mixer = block(i++);
    L.mixer_ordinal = ordinal[size_t(L.mixer)];
    if (is_hc(d, block(i), FLYX_HC_SCATTER)) L.hc_attn_scatter = block(i++);
    if (is_hc(d, block(i), FLYX_HC_MIX)) L.hc_ffn_mix = block(i++);
    if (kind(i) != FLYX_BLOCK_MOE && kind(i) != FLYX_BLOCK_MLP)
      return done(rd.fail(at + ": block kind " + std::to_string(kind(i)) + " where its FFN (MOE or MLP) runs"));
    L.ffn = block(i++);
    if (is_hc(d, block(i), FLYX_HC_SCATTER)) L.hc_ffn_scatter = block(i++);
    const bool all_hc = L.hc_attn_mix >= 0 && L.hc_attn_scatter >= 0 && L.hc_ffn_mix >= 0 && L.hc_ffn_scatter >= 0;
    const bool no_hc = L.hc_attn_mix < 0 && L.hc_attn_scatter < 0 && L.hc_ffn_mix < 0 && L.hc_ffn_scatter < 0;
    if (t.hc ? !all_hc : !no_hc) return done(rd.fail(at + ": hyper-connection blocks do not match the model's"));
    if (L.ple >= 0 && !t.hc) return done(rd.fail(at + ": PLE without hyper-connections"));
    if (t.hc && (!weightless_hc(L.hc_attn_scatter) || !weightless_hc(L.hc_ffn_scatter)))
      return done(rd.fail(at + ": HC scatter with weights (this reader claims none there)"));

    // PLE: its weights are the layer's dense object's (they move with it: CUDA weight_layers); its table is the
    // model's, apart.
    if (L.ple >= 0) {
      const flyx_ple_block& p = d.blocks[L.ple].ple;
      for (int w : {p.key, p.value, p.conv_w}) rd.claim(w, &L.ple_weights, &L.ple_bytes, at + " PLE");
      for (const flyx_norm* nm : {&p.norm_key, &p.norm_query, &p.norm_conv})
        rd.claim_norm(*nm, &L.ple_weights, &L.ple_bytes, at + " PLE norm");
      if (t.ple_table < 0) {
        std::vector<int> table;
        rd.claim(p.table, &table, &t.ple_table_bytes, "PLE table");
        t.ple_table = p.table;
      } else if (p.table != t.ple_table) {
        return done(rd.fail(at + ": a second PLE table"));
      }
      L.ple_state = p.state;
      L.ple_heads = (p.ngram - 1) * p.heads_per_order;
      L.ple_row_width = p.row_width;
      if (p.state >= 0) t.unpaged_states.push_back(p.state);
    }

    if (L.hc_attn_mix >= 0) claim_hc_mix(L.hc_attn_mix, &L.mixer_weights, &L.mixer_bytes, at + " HC attention mix");
    const flyx_block& mx = d.blocks[L.mixer];
    if (mx.kind == FLYX_BLOCK_ATTN) {
      const flyx_attn_block& a = mx.attn;
      if (a.kv_shared) return done(rd.fail(at + ": attention on another layer's K/V"));
      L.attention = true;
      L.n_heads = a.n_heads;
      L.n_kv = a.n_kv;
      L.head_dim = a.head_dim;
      L.window = a.window;
      L.kv_state = a.kv;
      for (const flyx_norm* nm : {&a.norm, &a.q_norm, &a.k_norm})
        rd.claim_norm(*nm, &L.mixer_weights, &L.mixer_bytes, at + " attention norm");
      if (a.has_post_norm) rd.claim_norm(a.post_norm, &L.mixer_weights, &L.mixer_bytes, at + " attention post norm");
      for (int w : {a.q, a.k, a.v, a.o, a.q_b, a.k_b, a.v_b, a.o_b, a.sinks})
        rd.claim(w, &L.mixer_weights, &L.mixer_bytes, at + " attention");
      for (const flyx_lora& l : a.lora) rd.claim_lora(l, &L.mixer_weights, &L.mixer_bytes, at + " attention adapter");
      L.mixer_in = rd.rows(a.q) + rd.rows(a.k) + rd.rows(a.v);
      if (a.has_indexer) {
        L.qsa = true;
        L.index_heads = a.index_heads;
        L.index_dim = a.index_dim;
        L.index_group = a.group_size;
        L.index_budget = a.token_budget;
        L.index_state = a.index_state;
        rd.claim(a.index_q, &L.mixer_weights, &L.mixer_bytes, at + " indexer");
        rd.claim(a.index_k, &L.mixer_weights, &L.mixer_bytes, at + " indexer");
        rd.claim_norm(a.index_q_norm, &L.mixer_weights, &L.mixer_bytes, at + " indexer norm");
        rd.claim_norm(a.index_k_norm, &L.mixer_weights, &L.mixer_bytes, at + " indexer norm");
        if (a.index_state >= 0) t.unpaged_states.push_back(a.index_state);
      }
      if (a.kv < 0 || a.kv >= d.n_states || d.states[a.kv].kind != FLYX_STATE_KV || d.states[a.kv].layers != 1)
        return done(rd.fail(at + ": attention without its own one-layer K/V state"));
      L.kv_cache = cache_of[size_t(a.kv)];
      if (L.kv_cache < 0) return done(rd.fail(at + ": attention on a draft K/V state"));
      if (t.kv_cache_layer[size_t(L.kv_cache)] >= 0)
        return done(rd.fail(at + ": K/V state " + std::to_string(a.kv) + " already read by layer " +
                            std::to_string(t.kv_cache_layer[size_t(L.kv_cache)])));
      t.kv_cache_layer[size_t(L.kv_cache)] = L.layer;
    } else {
      const flyx_gdn_block& g = mx.gdn;
      L.gdn_nk = g.nk;
      L.gdn_nv = g.nv;
      L.gdn_dk = g.dk;
      L.gdn_dv = g.dv;
      L.gdn_conv = g.conv;
      L.gdn_state = g.state;
      for (const flyx_norm* nm : {&g.norm, &g.out_norm})
        rd.claim_norm(*nm, &L.mixer_weights, &L.mixer_bytes, at + " GDN norm");
      for (int w : {g.qkv, g.z, g.b, g.a, g.out, g.conv_w, g.A_log, g.dt_bias})
        rd.claim(w, &L.mixer_weights, &L.mixer_bytes, at + " GDN");
      for (const flyx_lora& l : g.lora) rd.claim_lora(l, &L.mixer_weights, &L.mixer_bytes, at + " GDN adapter");
      L.mixer_in = rd.rows(g.qkv) + rd.rows(g.z) + rd.rows(g.b) + rd.rows(g.a);
      if (g.state >= 0) t.unpaged_states.push_back(g.state);
    }

    if (L.hc_ffn_mix >= 0) claim_hc_mix(L.hc_ffn_mix, &L.ffn_weights, &L.ffn_bytes, at + " HC FFN mix");
    const flyx_block& fb = d.blocks[L.ffn];
    if (fb.kind == FLYX_BLOCK_MOE) {
      const flyx_moe_block& f = fb.moe;
      if (f.loop_rank > 0 || f.sconv >= 0 || f.post_conv >= 0 || f.res_query >= 0 || f.has_mlp)
        return done(rd.fail(at + ": MoE with a loop, ShortConv, post-convolution, depth residual or MLP beside it"));
      L.moe = true;
      L.n_experts = f.n_experts;
      L.top_k = f.top_k;
      L.expert_inter = f.inter;
      L.shared_inter = f.has_shared ? f.shared_inter : 0;
      L.separate_gate_up = f.separate_gate_up != 0;
      rd.claim_norm(f.norm, &L.ffn_weights, &L.ffn_bytes, at + " MoE norm");
      for (int w : {f.router, f.router_bias, f.router_logit_b})
        rd.claim(w, &L.ffn_weights, &L.ffn_bytes, at + " router");
      if (f.has_router_norm) {
        rd.claim_norm(f.router_norm, &L.ffn_weights, &L.ffn_bytes, at + " router norm");
        rd.claim(f.router_in, &L.ffn_weights, &L.ffn_bytes, at + " router input");
      }
      if (f.has_expert_scale) rd.claim(f.expert_scale, &L.ffn_weights, &L.ffn_bytes, at + " expert scale");
      if (f.has_shared)
        for (int w : {f.shared_gate, f.shared_up, f.shared_down, f.shared_router})
          rd.claim(w, &L.ffn_weights, &L.ffn_bytes, at + " shared expert");
      if (f.has_post_norm) rd.claim_norm(f.post_norm, &L.ffn_weights, &L.ffn_bytes, at + " MoE post norm");
      if (f.has_out_norm) {
        rd.claim_norm(f.out_norm, &L.ffn_weights, &L.ffn_bytes, at + " MoE out norm");
        rd.claim(f.out_scale, &L.ffn_weights, &L.ffn_bytes, at + " MoE out scale");
      }
      for (const flyx_lora& l : f.lora) rd.claim_lora(l, &L.ffn_weights, &L.ffn_bytes, at + " MoE adapter");
      std::vector<int> routed;
      if (L.separate_gate_up) {
        routed = {f.gate, f.up, f.down};
      } else {
        routed = {f.gate_up, f.down};
      }
      for (int w : {f.gate_b, f.up_b, f.down_b})
        if (w >= 0) routed.push_back(w);
      L.expert_dtype = rd.dtype(routed.front());
      for (int w : routed) {
        if (w < 0) return done(rd.fail(at + ": a routed projection is missing"));
        if (L.n_experts <= 0) return done(rd.fail(at + ": MoE without experts"));
        if (rd.valid(w) && rd.bytes(w) % u(L.n_experts) != 0)
          return done(rd.fail(at + ": " + rd.name(w) + " bytes do not split evenly over its experts"));
        rd.claim(w, &L.expert_weights, &L.expert_bytes, at + " routed experts");
        L.expert_dtypes.push_back(rd.dtype(w));
      }
      if (f.expert_prior) L.expert_prior.assign(f.expert_prior, f.expert_prior + std::max(f.n_experts, 0));
    } else {
      const flyx_mlp_block& f = fb.mlp;
      if (f.has_per_layer) return done(rd.fail(at + ": MLP with a per-layer input"));
      L.inter = f.inter;
      rd.claim_norm(f.norm, &L.ffn_weights, &L.ffn_bytes, at + " MLP norm");
      for (int w : {f.gate, f.up, f.down}) rd.claim(w, &L.ffn_weights, &L.ffn_bytes, at + " MLP");
      for (const flyx_lora& l : f.lora) rd.claim_lora(l, &L.ffn_weights, &L.ffn_bytes, at + " MLP adapter");
      if (f.has_post_norm) rd.claim_norm(f.post_norm, &L.ffn_weights, &L.ffn_bytes, at + " MLP post norm");
      if (f.has_out_scale) rd.claim(f.out_scale, &L.ffn_weights, &L.ffn_bytes, at + " MLP out scale");
    }
    if (!rd.ok()) return done(false);
    t.layers.push_back(std::move(L));
  }
  if (t.layers.empty()) return done(rd.fail("no layers"));

  if (t.hc) {
    if (!is_hc(d, block(i), FLYX_HC_COLLAPSE)) return done(rd.fail("hyper-connections without output_hc's collapse"));
    t.output_hc = block(i++);
    // The head object's: the COLLAPSE runs in the head's step and moves with the head (CUDA weight_layers).
    claim_hc_mix(t.output_hc, &t.output_hc_weights, &t.output_hc_bytes, "output_hc");
  }
  if (kind(i) != FLYX_BLOCK_HEAD || runs[i].arg0 != 1)
    return done(rd.fail("the program does not close with the head on the pass's last row"));
  t.head = block(i++);
  if (i != runs.size()) return done(rd.fail("blocks run after the head"));
  {
    const flyx_head_block& h = d.blocks[t.head].head;
    rd.claim_norm(h.norm, &t.head_weights, &t.head_bytes, "head norm");
    rd.claim_lora(h.lora, &t.head_weights, &t.head_bytes, "head adapter");
    t.head_tied = h.w == d.blocks[t.embed].embed.table;
    if (!t.head_tied) rd.claim(h.w, &t.head_weights, &t.head_bytes, "head");
    t.head_dtype = rd.dtype(h.w);
  }
  for (const auto& [run_pos, arg1] : raw_taps) {
    const bool normed = (arg1 & FLYX_TAP_NORMED) != 0;
    const int after_visits =
        normed ? int(t.layers.size())
               : int(std::lower_bound(layer_open_run.begin(), layer_open_run.end(), run_pos) - layer_open_run.begin());
    const bool seen = std::any_of(t.taps.begin(), t.taps.end(), [&](const Qwen4Trunk::ProgramTap& x) {
      return x.after_visits == after_visits && x.normed == normed;
    });
    if (!seen) t.taps.push_back({after_visits, normed});
  }
  return done(true);
}

ModuleNode build_qwen4_model_tree(const Qwen4Trunk& t, const flyx_model_desc* desc) {
  common::ModelTreeBuilder b;
  const Needs needs = needs_of(t);
  ModuleNode root = b.make_node("qwen4exp", ModuleKind::model);
  root.dims.hidden = t.hidden;
  root.dims.hc = t.hc;
  root.dims.hc_streams = t.hc ? t.streams : 0;
  root.dims.hc_rank = t.hc_rank;
  root.dims.hc_wide = t.hc ? t.streams * t.hidden : 0;

  // The embedding (no norm: no workspace of its own) and, with hyper-connections, the expand that runs in its step.
  root.children.push_back(b.make_embed(
      t.hidden, t.vocab, t.embed_bytes, t.embed_dtype, [needs](int rows, bool prefill) -> std::vector<WorkspaceOp> {
        if (!needs.hc) return {{"embed", 0, {}}};
        return {generic_workspace(needs, rows, prefill, "HC expand: generic workspace (estimate)")};
      }));

  ModuleNode seq = b.make_node("trunk", ModuleKind::sequence);
  for (const TrunkLayer& L : t.layers) {
    const std::string at = "L" + std::to_string(L.layer);
    ModuleNode layer = b.make_node(at, ModuleKind::layer, L.layer);
    layer.dims.hidden = t.hidden;

    ModuleNode mixer = b.make_node(at + (L.attention ? ".attention" : ".gdn"),
                                   L.attention ? ModuleKind::attention : ModuleKind::gdn, L.layer);
    mixer.dims.hidden = t.hidden;
    mixer.dims.recurrent = !L.attention;
    mixer.dims.n_heads = L.n_heads;
    mixer.dims.n_kv = L.n_kv;
    mixer.dims.head_dim = L.head_dim;
    mixer.dims.sliding_window = L.window;
    mixer.dims.qsa_index_heads = L.index_heads;
    mixer.dims.qsa_index_dim = L.index_dim;
    mixer.dims.qsa_group = L.index_group;
    mixer.dims.qsa_keep = interfaces::KvIndexerSpec::grouped_indexer_of_budget(L.index_group, L.index_budget).keep_blocks;
    mixer.dims.gdn_nk = L.gdn_nk;
    mixer.dims.gdn_nv = L.gdn_nv;
    mixer.dims.gdn_dk = L.gdn_dk;
    mixer.dims.gdn_dv = L.gdn_dv;
    mixer.dims.gdn_conv = L.gdn_conv;
    {
      WeightBlock w;
      w.name = at + " mixer dense";
      w.kind = ObjectKind::dense_weights;
      w.bytes = L.mixer_bytes;
      mixer.weights.push_back(std::move(w));
    }
    // The layer's PLE weights run in the mixer's half, before its HC mix (the table is the model's, no object).
    if (L.ple >= 0) {
      WeightBlock w;
      w.name = at + " PLE dense";
      w.kind = ObjectKind::dense_weights;
      w.bytes = L.ple_bytes;
      mixer.weights.push_back(std::move(w));
    }
    if (L.attention) {
      KvCache kv;
      kv.n_kv = L.n_kv;
      kv.head_dim = L.head_dim;
      kv.window = L.window;
      kv.allow_fp8 = L.window == 0;  // a windowed attention block's cache stays binary16 (bind.cpp)
      common::ModelTreeBuilder::add_kv_states(mixer, kv, /*attach_rebuildable_draft_2bit=*/false);
    }

    ModuleNode ffn = b.make_node(at + (L.moe ? ".moe" : ".mlp"), L.moe ? ModuleKind::moe : ModuleKind::mlp, L.layer);
    ffn.dims.hidden = t.hidden;
    ffn.dims.inter = L.inter;
    ffn.dims.n_experts = L.n_experts;
    ffn.dims.top_k = L.top_k;
    ffn.dims.expert_inter = L.expert_inter;
    ffn.dims.shared_inter = L.shared_inter;
    {
      WeightBlock w;
      w.name = at + " FFN dense";
      w.kind = ObjectKind::dense_weights;
      w.bytes = L.ffn_bytes;
      ffn.weights.push_back(std::move(w));
    }
    if (L.moe)
      b.add_packed_experts(ffn, L.layer, at, L.n_experts, L.top_k, L.expert_bytes, L.expert_dtype,
                           std::span<const uint16_t>(L.expert_prior));

    layer.children.push_back(std::move(mixer));
    layer.children.push_back(std::move(ffn));
    seq.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(seq));

  // The head: with hyper-connections output_hc's collapse first (generic workspace), then the head's GEMM on the
  // pass's last row (prefill's arg0 = 1).  head_bytes already leaves a tied table out (the embedding holds it) and
  // keeps the head's own norm, so the node is built untied; its one weight block is the head object, so it holds
  // output_hc's COLLAPSE weights too (head_object_bytes).
  const bool q8 = needs.q8;
  const int H = t.hidden;
  root.children.push_back(b.make_head(
      t.hidden, t.vocab, t.head_object_bytes(), /*tied=*/false, 0, q8, t.head_dtype,
      [needs, q8, H](int rows, bool prefill) -> std::vector<WorkspaceOp> {
        const int head_rows = prefill ? 1 : rows;
        const uint64_t gemm = op_sizing::gemm_scratch_bytes(head_rows, H, q8);
        const uint64_t mixed = a256(u(rows) * u(H) * sizeof(float));
        WorkspaceOp collapse = needs.hc ? generic_workspace(needs, rows, prefill, "output_hc collapse: generic workspace (estimate)")
                                        : WorkspaceOp{"final norm", 0, {}};
        return {std::move(collapse),
                {"head (estimate)", gemm + mixed, {{"GEMM staging", gemm}, {"mixed rows", mixed}}}};
      }));
  // A tied head's GEMM reads the embedding's table, every row: its step names the one embed object (whose bytes hold
  // the table) rather than a copy in the head object.
  if (t.head_tied) root.children.back().weights[0].embed_read = interfaces::EmbedRead::whole_table;
  if (desc && t.has_drafter) {
    ModuleNode dr;
    if (drafters::paged_drafter_node(*desc, workspace_dims(needs), t.vocab, t.embed_dtype, b, &dr)) {
      for (size_t ti = 0; ti < t.taps.size(); ++ti) {
        const auto& tap = t.taps[ti];
        const std::string name = tap.normed ? "post_norm_tap" : ("tap_" + std::to_string(ti));
        dr.inputs.push_back({name, interfaces::HiddenVector{t.hidden, FLYX_DT_F32}, ObjectKind::feature_tap, false,
                             tap.after_visits * 2 + (tap.normed ? 1 : 0)});
      }
      root.children.push_back(std::move(dr));
    }
  }
  return root;
}

WorkspaceOp qwen4_generic_workspace(const Qwen4Trunk& trunk, int rows, bool prefill) {
  return generic_workspace(needs_of(trunk), rows, prefill, "generic workspace (estimate)");
}

bool read_qwen4_round(const flyx_model_desc& d, std::span<const flyx_node> program, Qwen4Trunk* t, std::string* err) {
  t->round_read = false;
  auto fail = [&](const std::string& why) {
    if (err) *err = "qwen4 round: " + why;
    return false;
  };
  if (t->embed < 0 || t->head < 0 || t->head >= d.n_blocks) return fail("a trunk not read from this description");
  // The trunk's blocks in the prefill program's order (read_qwen4_trunk took them in that order), the head last.
  std::vector<int> want;
  auto add = [&](int b) {
    if (b >= 0) want.push_back(b);
  };
  add(t->embed);
  add(t->hc_expand);
  for (const TrunkLayer& L : t->layers)
    for (int b : {L.ple, L.hc_attn_mix, L.mixer, L.hc_attn_scatter, L.hc_ffn_mix, L.ffn, L.hc_ffn_scatter}) add(b);
  add(t->output_hc);
  size_t i = 0;
  for (int b : want) {
    if (i >= program.size()) return fail("ends before block " + std::to_string(b) + " runs");
    const flyx_node& n = program[i++];
    if (n.kind != FLYX_NODE_RUN || n.block != b || n.arg0 != 0 || n.arg1 != 0)
      return fail("node " + std::to_string(i - 1) + " (kind " + std::to_string(n.kind) + ", block " +
                  std::to_string(n.block) + ") where the prefill program runs block " + std::to_string(b) +
                  " (a drafter's draft, tap or context, or another trunk)");
  }
  const flyx_node tail[] = {{FLYX_NODE_RUN, t->head, 0, 0}, {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
  const char* what[] = {"the head on every row (arg0 = 0)", "ACCEPT of width 0", "COMMIT"};
  for (size_t k = 0; k < 3; ++k) {
    if (i >= program.size()) return fail(std::string("ends before ") + what[k]);
    const flyx_node& n = program[i++];
    if (n.kind != tail[k].kind || n.block != tail[k].block || n.arg0 != tail[k].arg0 || n.arg1 != tail[k].arg1)
      return fail("node " + std::to_string(i - 1) + " (kind " + std::to_string(n.kind) + ", block " +
                  std::to_string(n.block) + ", arg0 " + std::to_string(n.arg0) + ") where it runs " + what[k]);
  }
  if (i != program.size()) return fail("nodes after COMMIT (a drafter's context)");
  t->round_read = true;
  return true;
}

uint64_t fixed_state_floor_bytes(const flyx_state& st) {
  switch (st.kind) {
    case FLYX_STATE_GDN: {
      const uint64_t values = u(st.nv) * u(st.dv);
      return (values * u(st.dk) + u(st.conv - 1) * (2 * u(st.nk) * u(st.dk) + values)) * sizeof(float);
    }
    case FLYX_STATE_PLE:
      return (u(st.conv - 1) * u(st.channels) + u(st.width)) * sizeof(float);
    default:
      return 0;  // an indexer's keys, a K/V cache: the backend's store
  }
}

Qwen4Manifest generate_qwen4_manifest(const ModuleNode& tree, const Qwen4Trunk& trunk, const ManifestRequest& req,
                                      const ManifestGenOptions& opts, const interfaces::TreePlacementSpec* placement) {
  Qwen4Manifest out;
  auto add_stores = [&] {
    if (trunk.ple_table >= 0 && out.gen.manifest.refusal.empty())
      out.gen.manifest.add_fixed_weight(interfaces::FixedWeightRole::ple_table, trunk.ple_table_bytes, "PLE table");
  };
  if (opts.target_weights_only) {
    out.gen = common::generate_tree_manifest(tree, req, opts);
    add_stores();
    return out;
  }
  out.geometry = req.kv_geometry;
  out.kv_home.assign(trunk.layers.size(), Qwen4KvHome::none);
  out.unpaged_states = trunk.unpaged_states;
  std::string reason;
  auto refuse = [&](const std::string& why) {
    if (reason.empty()) reason = why;
  };
  const bool decode = req.phase == ManifestPhase::decode;
  const bool lbl = !decode && req.order == ManifestOrder::layer_by_layer;
  const std::string ctx = std::to_string(req.context);
  const int pass = decode ? req.round_rows : req.pass_rows > 0 ? std::min(req.pass_rows, req.rows) : req.rows;
  const int slice = (lbl && req.sub_rows > 0 && req.sub_rows < pass) ? req.sub_rows : pass;

  if (opts.granularity != StepGranularity::layer_visit)
    refuse("Mode B (leaf steps): the backend's step hook does not split Qwen4's mixer and FFN steps");
  if (req.speculation && !trunk.has_drafter) refuse("speculation: no drafter is declared (no-spec only)");
  // kv_draft only allows a 2-bit draft: the tree declares none, so the generator makes no kv_draft object.
  if (req.kv_indexed) refuse("indexed attention: it reads a 2-bit draft K/V, and Qwen4 declares exact K/V only");
  if (common::unfold_model_tree(tree).visits.size() != trunk.layers.size())
    refuse("the tree's visits do not match the trunk's layers");
  if (req.pos_begin < 0) refuse("a negative position");
  if (decode) {
    if (!trunk.round_read) refuse("decode: the round program was not read (read_qwen4_round)");
    if (!trunk.has_drafter && req.round_rows != 1)
      refuse("decode: a no-spec round is one row (round_program(0): ACCEPT of width 0), not " +
             std::to_string(req.round_rows));
    if (trunk.has_drafter && (req.round_rows < 1 || req.round_rows > FLYX_MAX_WIDE_ROWS))
      refuse("decode: invalid verification width");
    if (req.context < 1) refuse("decode: a round without a context");
    else if (req.pos_begin > 0 && req.pos_begin + req.round_rows > req.context)
      refuse("decode: the round at position " + std::to_string(req.pos_begin) + " writes past the context " + ctx +
             " (the capacity is the session's, the position the round's)");
  } else {
    if (req.rows <= 0) refuse("a prefill request without rows");
    else if (req.pos_begin + req.rows > req.context)
      refuse("prefill: rows [" + std::to_string(req.pos_begin) + ", " + std::to_string(req.pos_begin + req.rows) +
             ") past the context " + ctx + " (the capacity is the session's)");
  }

  // The session's geometry: each attention visit's home from its target cache's (the ABI 90 ordinal).
  const interfaces::SessionKvGeometry* g = req.kv_geometry.get();
  const size_t caches = trunk.kv_cache_layer.size();
  if (!g) {
    refuse("no session K/V geometry (ManifestRequest::kv_geometry): where each cache lives is the bound session's");
  } else if (std::string why = interfaces::kv_geometry_refusal(req, caches); !why.empty()) {
    refuse(why);
  } else if (g->cache_home.size() != caches) {
    refuse("bound K/V geometry: cache_home names " + std::to_string(g->cache_home.size()) +
           " caches; the description holds " + std::to_string(caches) + " target caches (one entry each)");
  } else {
    for (size_t c = 0; c < caches; ++c)
      if (trunk.kv_cache_layer[c] < 0)
        refuse("bound K/V geometry: target cache " + std::to_string(c) + " is no trunk layer's");
    for (const TrunkLayer& L : trunk.layers) {
      if (!L.attention) continue;
      const std::string at = "layer " + std::to_string(L.layer) + " (cache " + std::to_string(L.kv_cache) + ")";
      Qwen4KvHome& home = out.kv_home[size_t(L.layer)];
      switch (g->cache_home[size_t(L.kv_cache)]) {
        case interfaces::KvHome::paged:
          home = Qwen4KvHome::paged_object;
          if (L.mixer_ordinal != L.layer)
            refuse(at + ": its K/V planes bind to visit " + std::to_string(L.mixer_ordinal) +
                   " (the description's mixer order), not its manifest visit");
          break;
        case interfaces::KvHome::arena:
          home = Qwen4KvHome::session_arena;
          break;
        case interfaces::KvHome::hosted_qsa:
          home = Qwen4KvHome::hosted_qsa;
          if (!L.qsa) refuse(at + ": a hosted QSA cache on attention without an indexer");
          // The backend runs a wider pass in pieces of the cache's ring (max_pass_rows / sub_rows): one step would not be one.
          if (!decode && slice > g->rows_cap)
            refuse(at + ": prefill passes of " + std::to_string(slice) + " rows past its hosted ring (rows_cap " +
                   std::to_string(g->rows_cap) + ")");
          break;
        case interfaces::KvHome::tiered:
          refuse(at + ": tiered K/V (positions off the card, Strata's copy) has no manifest object");
          break;
        case interfaces::KvHome::unknown:
          refuse(at + ": no home");
          break;
      }
    }
  }

  if (trunk.hc) {
    // A round's hc_norm sits in its session arena beside hc_wide (alloc_rows); a pass's in each step's generic
    // workspace (slot b), written and read within one HC block, PLE gate or MTP context, so no carry of the pass.
    const uint64_t r_wide = u(pass), wide = u(trunk.streams) * u(trunk.hidden);
    out.hc_pass_carry_bytes = a256(r_wide * wide * sizeof(float)) +
                              (decode ? a256(u(slice) * wide * sizeof(float)) : 0) +
                              a256(r_wide * u(trunk.streams) * sizeof(float));
  }
  out.estimates = {
      "workspace: the generic carve priced from the description (row_needs mirrored; q8 from weight activations, glu "
      "assumed for MLPs, decode-once staging and adapter rows left out)",
      "workspace: moe_task_room as op_sizing::moe_pairs_and_tasks_bytes, moe_stage_size as op_sizing::moe_stage_bytes",
      "workspace: attention partials as op_sizing, QSA blocks at kQsaDecodeSplits splits",
      "workspace: HC expand in the embedding step, output_hc collapse in the head step, PLE in its layer's step (the "
      "CUDA backend runs each in that step, regions/step_spans.h). The backend also quotes its actual carve for "
      "forced split attention, Q8 staging introduced at load and decode-once staging via prefill_workspace_minimum",
      "hc_pass_carry_bytes: hc_wide + hc_inject sized for the pass's (decode: the round's) rows, and a round's hc_norm "
      "(a pass's lives in its steps' generic workspace)"};

  if (!reason.empty()) {
    out.kv_home.assign(trunk.layers.size(), Qwen4KvHome::none);
    out.gen.manifest.refusal = reason;
    return out;
  }

  const Needs needs = needs_of(trunk);
  common::ManifestHooks hooks;
  hooks.attn_workspace_ops = [needs](const common::UnfoldedVisit&, int rows, bool prefill, bool,
                                     const ManifestGenOptions&) -> std::vector<WorkspaceOp> {
    return {generic_workspace(needs, rows, prefill, "layer: generic workspace (estimate)")};
  };
  hooks.ffn_workspace_ops = [](const common::UnfoldedVisit&, int, bool, bool,
                               const ManifestGenOptions&) -> std::vector<WorkspaceOp> {
    return {};  // the FFN maps the same generic workspace as the mixer
  };
  hooks.mode_a_carry_bytes = [](const common::UnfoldedVisit&, int, bool) -> uint64_t { return 0; };
  // An MTP layer's context runs as a node of the generic carve (CUDA classify_node_workspace: not a block drafter's
  // context carve), so its drafter context step maps at least the layers' generic workspace; a block drafter's own
  // context carve beside it, the larger of the two.  Without MTP parts the block drafters' scratch stands as before.
  if (trunk.mtp_parts)
    hooks.drafter_context_workspace_ops = [needs](const ModuleNode&, const ModuleNode& drafter,
                                                  int rows) -> std::vector<WorkspaceOp> {
      WorkspaceOp op = generic_workspace(needs, rows, true, "drafter context: generic workspace (estimate)");
      if (drafter.scratch_fn)
        for (const WorkspaceOp& own : drafter.scratch_fn(rows, true))
          if (own.bytes > op.bytes) op = own;
      return {std::move(op)};
    };
  hooks.recurrent_state_label = "unused";
  // KvCache's bound sizing: every cache of kv_cap slots, whatever the request's context.
  // prefill_program runs the head before a drafter's context (the post-norm tap opens the head's step).
  auto options = opts;
  options.drafter_context_before_head = false;
  out.gen = common::generate_tree_manifest(tree, req, options, placement, &hooks);
  if (out.refused()) {
    out.kv_home.assign(trunk.layers.size(), Qwen4KvHome::none);
    return out;
  }

  // Only visits with paged K/V need the builder's K/V objects (visit = layer).
  const interfaces::ResourceManifest& man = out.gen.manifest;
  std::vector<uint8_t> drop(man.objects.size(), 0);
  for (size_t i = 0; i < man.objects.size(); ++i) {
    const interfaces::ResourceObject& o = man.objects[i];
    if (o.kind == ObjectKind::kv_exact && o.owner.kind == interfaces::OwnerKind::visit &&
        (o.owner.index < 0 || size_t(o.owner.index) >= out.kv_home.size() ||
         out.kv_home[size_t(o.owner.index)] != Qwen4KvHome::paged_object))
      drop[i] = 1;
  }
  drop_objects(out.gen, drop);
  stamp_native_indexers(trunk, out.kv_home, req.kv_fp8, &out.gen.manifest);

  // The session's own state as fixed objects: identity and floor, never planned (ResourceManifest::fixed_objects).
  add_stores();
  interfaces::ResourceManifest& fm = out.gen.manifest;
  auto fixed = [&](const TrunkLayer& L, ObjectKind kind, int part, int state, const std::string& what) {
    interfaces::ResourceObject o;
    o.name = "L" + std::to_string(L.layer) + " " + what + " (state " + std::to_string(state) + ", fixed)";
    o.kind = kind;
    o.owner = {interfaces::OwnerKind::visit, L.layer};
    o.part = part;
    o.session_id = req.session_id;
    o.state = state;
    o.bytes = state >= 0 && size_t(state) < trunk.states.size() ? fixed_state_floor_bytes(trunk.states[size_t(state)])
                                                                 : 0;
    fm.add_fixed_object(std::move(o));
  };
  for (const TrunkLayer& L : trunk.layers) {
    if (L.gdn_state >= 0) fixed(L, ObjectKind::recurrent_state, 0, L.gdn_state, "GDN state");
    if (L.ple_state >= 0) fixed(L, ObjectKind::recurrent_state, 1, L.ple_state, "PLE history");
    if (out.kv_home[size_t(L.layer)] == Qwen4KvHome::hosted_qsa) {
      fixed(L, ObjectKind::kv_exact, 0, L.kv_state, "hosted QSA K");
      fixed(L, ObjectKind::kv_exact, 1, L.kv_state, "hosted QSA V");
    }
    if (L.index_state >= 0) fixed(L, ObjectKind::kv_exact, 2, L.index_state, "indexer keys");
  }
  std::string why = interfaces::fixed_objects_refusal(fm);
  if (why.empty()) why = interfaces::fixed_objects_quote_refusal(fm, g);
  if (!why.empty()) {
    out.gen = interfaces::GeneratedManifest{};
    out.gen.manifest.refusal = why;
    out.kv_home.assign(trunk.layers.size(), Qwen4KvHome::none);
  }
  return out;
}

Qwen4Ledger reconcile_qwen4_manifest(const Qwen4Manifest& q, const Qwen4Trunk& t, const ManifestRequest& req,
                                     const Qwen4LedgerFacts& f) {
  Qwen4Ledger out;
  auto refuse = [&](const std::string& why) {
    if (out.reason.empty()) out.reason = why;
  };
  auto need = [&](const std::string& fact) { out.missing_facts.push_back(fact); };
  if (q.refused()) {
    out.reason = "the manifest was refused: " + q.reason();
    return out;
  }
  const interfaces::ResourceManifest& man = q.gen.manifest;
  // First: a fixed object among the planned ones would be paid twice (the plan's budget and the session's quote).
  if (std::string why = interfaces::fixed_objects_refusal(man); !why.empty()) refuse(why);
  const bool decode = req.phase == ManifestPhase::decode;
  auto add = [&](std::string what, uint64_t bytes, bool known, std::string payer) {
    out.entries.push_back({std::move(what), bytes, known, std::move(payer)});
  };
  auto home = [&](const TrunkLayer& L) {
    return size_t(L.layer) < q.kv_home.size() ? q.kv_home[size_t(L.layer)] : Qwen4KvHome::none;
  };
  if (!q.geometry) {
    out.reason = "the manifest has no session K/V geometry";
    return out;
  }
  const int64_t kv_cap = q.geometry->kv_cap;
  // A K/V slot as the request sizes it (KvCache: FP8 on global layers when req.kv_fp8): data plane, then scales.
  auto kv_row = [&](const TrunkLayer& L, uint64_t* data, uint64_t* scale) {
    const bool fp8 = req.kv_fp8 && L.window == 0;
    *data = u(L.n_kv) * u(L.head_dim) * (fp8 ? 1 : 2);
    *scale = fp8 ? u(L.n_kv) * sizeof(float) : 0;
  };

  // The weights: every trunk byte is a manifest object of its owner (the PLE table apart).  A layer's dense object
  // holds its PLE weights beside the mixer's and FFN's, the head object output_hc's beside the head's own: nothing of
  // the trunk is a fixed device set the plan adds apart.
  uint64_t declared = 0, want = t.embed_bytes + t.head_object_bytes();
  uint64_t embed = 0, head = 0;
  int embeds = 0, heads = 0;
  std::vector<uint64_t> dense(t.layers.size(), 0), experts(t.layers.size(), 0);
  std::vector<int> dense_objects(t.layers.size(), 0);
  for (const auto& o : man.objects) {
    const bool layer_owned = o.owner.kind == interfaces::OwnerKind::layer && o.owner.index >= 0 &&
                             size_t(o.owner.index) < t.layers.size();
    switch (o.kind) {
      case ObjectKind::embed_weights: embed += o.bytes, ++embeds; break;
      case ObjectKind::head_weights: head += o.bytes, ++heads; break;
      case ObjectKind::dense_weights:
        if (!layer_owned) refuse(o.name + ": a dense_weights object no trunk layer owns");
        else dense[size_t(o.owner.index)] += o.bytes, ++dense_objects[size_t(o.owner.index)];
        break;
      case ObjectKind::expert_group:
        if (!layer_owned) refuse(o.name + ": an expert_group object no trunk layer owns");
        else experts[size_t(o.owner.index)] += o.bytes;
        break;
      default: continue;
    }
    declared += o.bytes;
  }
  for (const TrunkLayer& L : t.layers) {
    want += L.dense_bytes() + L.expert_bytes;
    const std::string at = "layer " + std::to_string(L.layer);
    const size_t l = size_t(L.layer);  // read_qwen4_trunk numbers the layers 0..n-1
    if (dense_objects[l] != 1 || dense[l] != L.dense_bytes())
      refuse(at + ": " + std::to_string(dense_objects[l]) + " dense_weights object(s) of " + std::to_string(dense[l]) +
             " bytes, not one of its PLE " + std::to_string(L.ple_bytes) + " + mixer " + std::to_string(L.mixer_bytes) +
             " + FFN dense " + std::to_string(L.ffn_bytes));
    if (experts[l] != L.expert_bytes)
      refuse(at + ": expert_group objects of " + std::to_string(experts[l]) + " bytes, not its experts' " +
             std::to_string(L.expert_bytes));
    if (L.ple >= 0)
      add(at + " PLE weights (key, value, conv, norms)", L.ple_bytes, true,
          "the manifest's dense_weights object of layer " + std::to_string(L.layer) + " (moves with the layer)");
  }
  if (embeds != 1 || embed != t.embed_bytes)
    refuse("the embedding: " + std::to_string(embeds) + " embed_weights object(s) of " + std::to_string(embed) +
           " bytes, not one of " + std::to_string(t.embed_bytes));
  if (heads != 1 || head != t.head_object_bytes())
    refuse("the head: " + std::to_string(heads) + " head_weights object(s) of " + std::to_string(head) +
           " bytes, not one of the head's " + std::to_string(t.head_bytes) + " + output_hc's " +
           std::to_string(t.output_hc_bytes));
  if (t.output_hc >= 0)
    add("output_hc (COLLAPSE)", t.output_hc_bytes, true, "the manifest's head_weights object (moves with the head)");
  if (declared != want)
    refuse("the manifest's weights (" + std::to_string(declared) + ") are not the trunk's (" + std::to_string(want) +
           ")");

  // Paged K/V: two objects a visit, each kv_cap whole slots (a global cache) of the request's row; none elsewhere.
  for (const TrunkLayer& L : t.layers) {
    if (!L.attention) continue;
    const std::string at = "layer " + std::to_string(L.layer) + " K/V";
    uint64_t data = 0, scale = 0;
    kv_row(L, &data, &scale);
    int objects = 0;
    uint64_t bytes = 0;
    for (const auto& o : man.objects) {
      if (o.kind != ObjectKind::kv_exact || o.owner.kind != interfaces::OwnerKind::visit || o.owner.index != L.layer)
        continue;
      ++objects;
      bytes += o.bytes;
      if (data + scale == 0 || o.bytes % (data + scale) != 0) {
        refuse(at + ": " + o.name + " is not a whole number of " + std::to_string(data + scale) + "-byte slots");
      } else if (L.window == 0 && int64_t(o.bytes / (data + scale)) != kv_cap) {
        refuse(at + ": " + o.name + " holds " + std::to_string(o.bytes / (data + scale)) +
               " slots, the session's cache " + std::to_string(kv_cap));
      }
    }
    const int want_objects = home(L) == Qwen4KvHome::paged_object ? 2 : 0;
    if (objects != want_objects)
      refuse(at + ": " + std::to_string(objects) + " kv_exact objects, " + std::to_string(want_objects) + " expected");
    int fixed_kv = 0;
    for (const auto& o : man.fixed_objects)
      fixed_kv += o.kind == ObjectKind::kv_exact && o.owner.kind == interfaces::OwnerKind::visit &&
                  o.owner.index == L.layer && o.state == L.kv_state && (o.part == 0 || o.part == 1) && o.bytes == 0;
    const int want_fixed = home(L) == Qwen4KvHome::hosted_qsa ? 2 : 0;
    if (fixed_kv != want_fixed)
      refuse(at + ": " + std::to_string(fixed_kv) + " fixed K/V objects of its cache, " + std::to_string(want_fixed) +
             " expected (a hosted cache's K and V are the session's own; a paged or arena cache's never fixed)");
    switch (home(L)) {
      case Qwen4KvHome::paged_object:
        add(at, bytes, true,
            "the manifest's kv_exact objects (flyx_seq_size.device prices the planes again, whole: count "
            "unpaged_device beside the manifest, never device)");
        break;
      case Qwen4KvHome::session_arena:
        add(at + " (the session's arena)", 2 * u(kv_cap) * (data + scale), true,
            "flyx_seq_size.unpaged_device (no manifest object)");
        break;
      case Qwen4KvHome::hosted_qsa:
        add(at + " (hosted QSA)", 0, false,
            "device cells: flyx_seq_size.unpaged_device; every position: flyx_seq_size.host (pinned host store); "
            "fetches: qsa_round_bytes a round row, qsa_prompt_bytes a prompt row (its K and V fixed objects only: "
            "never planned or priced again)");
        break;
      case Qwen4KvHome::none:
        refuse(at + ": no home in a generated manifest");
        break;
    }
  }

  // The PLE table: the only trunk weight no manifest object holds.
  out.fixed_device_bytes = 0;
  size_t tables = 0, vision = 0;
  uint64_t table_bytes = 0;
  for (const auto& o : man.fixed_objects) {
    if (o.fixed_role == interfaces::FixedWeightRole::ple_table) {
      ++tables;
      table_bytes = o.bytes;
    }
    if (o.fixed_role == interfaces::FixedWeightRole::vision_encoder) ++vision;
  }
  if (tables != size_t(t.ple_table >= 0) || table_bytes != t.ple_table_bytes)
    refuse("fixed objects: PLE table count or bytes differ from the description");
  if (t.ple_table >= 0) {
    if (!f.ple_placement || *f.ple_placement == FLYX_PLE_AUTO) {
      need("ple_placement: the PLE table's resolved placement (gpu, host or disk)");
    } else {
      const int p = *f.ple_placement;
      if (p == FLYX_PLE_GPU) out.fixed_device_bytes += table_bytes;
      out.ple_table_host_bytes = interfaces::ple_host_bytes(p, table_bytes, f.ple_hot_bytes);
      add("PLE table", p == FLYX_PLE_GPU ? table_bytes : out.ple_table_host_bytes, true,
          p == FLYX_PLE_GPU    ? "the device, in the load's fixed store: the plan adds it as fixed bytes"
          : p == FLYX_PLE_HOST ? "host memory (the whole table)"
          : out.ple_table_host_bytes > 0
              ? "host memory (the hot row cache); the rest read from the file (disk)"
              : "none: read from the file (disk, no row cache)");
      if (p != FLYX_PLE_GPU)
        add("PLE staging buffers", 0, false, "flyx_seq_size.unpaged_device and .host (the store's stages)");
    }
  }

  // Unpaged states, the HC carry and the round graph: the session arena, none of them a planned object.  Each state is
  // exactly one fixed object (its state, its layer's visit, its floor), paid by the session's quote alone.
  size_t fixed_states = 0;
  for (const TrunkLayer& L : t.layers)
    for (const auto& [state, what] : {std::pair{L.gdn_state, "GDN state"}, std::pair{L.index_state, "indexer state"},
                                      std::pair{L.ple_state, "PLE state"}}) {
      if (state < 0) continue;
      const std::string at = "layer " + std::to_string(L.layer) + " " + what + " (state " + std::to_string(state) + ")";
      const interfaces::ResourceObject* fo = nullptr;
      int n = 0;
      for (const auto& o : man.fixed_objects) {
        if (o.state != state) continue;
        fo = &o;
        ++n;
      }
      const uint64_t floor =
          size_t(state) < t.states.size() ? fixed_state_floor_bytes(t.states[size_t(state)]) : uint64_t(0);
      if (n != 1 || !fo || fo->owner.kind != interfaces::OwnerKind::visit || fo->owner.index != L.layer ||
          fo->bytes != floor || fo->session_id != req.session_id)
        refuse(at + ": " + std::to_string(n) + " fixed objects, one of its layer's visit, floor " +
               std::to_string(floor) + " B and the request's session expected");
      else
        ++fixed_states;
      add(at, 0, false,
          "flyx_seq_size.unpaged_device (the session arena): the fixed object '" + (fo ? fo->name : std::string("?")) +
              "' (never planned or priced again)");
    }
  // Shared stores and session state have distinct payers.
  size_t hosted = 0;
  for (const TrunkLayer& L : t.layers) hosted += L.attention && home(L) == Qwen4KvHome::hosted_qsa;
  const size_t expected = fixed_states + 2 * hosted + tables + vision;
  if (man.fixed_objects.size() != expected)
    refuse(std::to_string(man.fixed_objects.size()) + " fixed objects, " + std::to_string(expected) +
           " expected (unpaged states, hosted K/V planes and model stores)");
  if (t.hc)
    add(decode ? "HC carry (hc_wide, hc_norm, hc_inject)" : "HC carry (hc_wide, hc_inject)", q.hc_pass_carry_bytes,
        true,
        "flyx_seq_size.unpaged_device (the session arena; estimate)");
  for (const auto& o : man.objects)
    if (o.kind == ObjectKind::graph) refuse(o.name + ": a graph object beside unpaged_device's graph room (twice)");
  if (decode)
    add("round graph", 0, false, "flyx_seq_size.unpaged_device's graph room (no manifest object: counted once)");

  if (!out.missing_facts.empty()) refuse("missing ledger facts");
  out.ok = out.reason.empty();
  return out;
}

Qwen4ManifestSource::Qwen4ManifestSource(const flyx_model_desc& desc, std::span<const flyx_node> prefill_program,
                                         std::span<const flyx_node> round_program) {
  if (!read_qwen4_trunk(desc, prefill_program, &trunk_, &refusal_)) {
    if (refusal_.empty()) refusal_ = "qwen4 trunk: not read";
    return;
  }
  if (!read_qwen4_round(desc, round_program, &trunk_, &round_error_) && round_error_.empty())
    round_error_ = "qwen4 round: not read";
  tree_ = build_qwen4_model_tree(trunk_);
}

interfaces::GeneratedManifest Qwen4ManifestSource::generate(const ManifestRequest& req, const ManifestGenOptions& opts,
                                                            const interfaces::TreePlacementSpec* placement) const {
  if (!refusal_.empty() || (req.phase == ManifestPhase::decode && !trunk_.round_read)) {
    interfaces::GeneratedManifest refused;
    refused.manifest.refusal = !refusal_.empty() ? refusal_ : "decode: " + round_error_;
    return refused;
  }
  return generate_qwen4_manifest(tree_, trunk_, req, opts, placement).gen;
}

}  // namespace flyx::models::qwen4exp
