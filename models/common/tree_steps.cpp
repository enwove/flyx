// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>

#include "models/common/tree_manifest.h"

namespace flyx::models::common {
namespace {

using interfaces::Access;
using interfaces::EmbedRead;
using interfaces::HiddenVector;
using interfaces::KvCache;
using interfaces::KvIndexerSpec;
using interfaces::ModuleNode;
using interfaces::ResourceManifest;
using interfaces::ResourceStep;
using interfaces::StepContext;
using interfaces::StepKind;
using interfaces::ValidSpan;
using interfaces::WeightBlock;
using interfaces::WorkspaceOp;

using sizing::u;

// A drafter block's forward over its B rows, and their logits.
std::vector<WorkspaceOp> drafter_round_workspace_ops(const ModuleNode& drafter) {
  const auto& d = drafter.dims;
  const uint64_t rows = u(d.top_k), heads = u(d.n_heads) * u(d.head_dim), inter = u(d.inter);
  const uint64_t projected = std::max(u(d.n_heads + 2 * d.n_kv) * u(d.head_dim), 2 * inter);
  const uint64_t row = 2 * u(d.hidden) + projected + std::max(heads, inter) + heads + u(d.hidden);
  const uint64_t bytes = rows * row * sizeof(float) + rows * u(d.shared_inter) * sizeof(float);
  return {{"drafter block", bytes, {{"drafter block", bytes}}}};
}

// The steps of one chunk.
class StepWriter {
 public:
  StepWriter(const ManifestInput& in, const ManifestDataflowEdges& edges, const TreeObjects& objects, int chunk,
             ResourceManifest& m)
      : in_(in),
        req_(in.req),
        tree_(in.unfolded),
        edges_(edges),
        objects_(objects),
        chunk_(objects.chunks[size_t(chunk)]),
        chunk_index_(chunk),
        slices_(int(chunk_.slices.size())),
        m_(m) {}

  void run() {
    if (!in_.prefill && in_.drafter) add_drafter_round();
    if (tree_.embed_node && objects_.embed >= 0) {
      for (int s = 0; s < slices_; ++s) add_embedding(s);
    }
    for (const UnfoldedVisit& uv : tree_.visits) {
      for (int s = 0; s < slices_; ++s) add_visit(uv, s);
    }
    if (in_.opts.drafter_context_before_head) add_drafter_contexts();
    if (tree_.head_node) add_heads();
    if (!in_.opts.drafter_context_before_head) add_drafter_contexts();
  }

 private:
  // ---- steps

  // A decode round's drafter: every part of it, the round's rows, and the block it writes past them.
  void add_drafter_round() {
    const DrafterObjects& d = objects_.drafter;
    const ModuleNode& node = *in_.drafter;
    const int block = node.dims.top_k;
    const StepContext ctx = context(0, -1, 0);
    ResourceStep st = make_step(StepKind::drafter_round, "drafter round", ctx);
    st.rows = block;
    // Sparse lookup parts (e.g. DFlash2 selector codebooks) state their per-round in-place bytes so the planner prices
    // host_read accurately.
    StepContext draft = ctx;
    draft.rows = std::max({block, req_.round_rows, 1});
    for (size_t k = 0; k < d.weights.size(); ++k) {
      use_whole(st, d.weights[k], Access::read, node.weights[k].read_in_place_bytes(draft));
    }
    // Its routed experts, read in place as a layer step of the round's rows reads its own: an MTP's one-row draft steps
    // touch, between them, about what that many rows routed at once do.
    for (const int p : d.expert_layers) use_experts(st, p, draft);
    for (const DrafterKv& c : d.caches) use_drafter_kv(st, c, ctx.pos_begin, ctx.pos_end + d.lead_rows);
    // Its draft steps attend over K/V the backend keeps in the sequence (an MTP layer's own), each step all of it.
    for (const KvCache& kv : node.draft_step_kv) {
      for (const ValidSpan& sp : kv.valid_spans(req_, ctx)) st.draft_step_kv_bytes += sp.bytes;
    }
    // The round gathers its tokens' rows (a block of B, or an MTP chain as wide as the round) from the target's table,
    // or reads it whole through a tied target head.
    use_embed_table(st, d.round_embed_read, std::max(block, req_.round_rows));
    // ... and picks its drafts through the target's untied head: the rows the pick of each of its first step's rows
    // scores, read in place, or the whole head.
    if (d.round_reads_head && objects_.head >= 0) {
      use_whole(st, objects_.head, Access::read,
                in_.pick_read_bytes(bytes_of(objects_.head), in_.head_rows(), block));
    }
    for (const int t : chunk_.taps) use_rows(st, t, ctx, Access::read);
    st.workspace_ops = drafter_round_workspace_ops(node);
    m_.steps.push_back(std::move(st));
  }

  void add_embedding(int s) {
    const StepContext ctx = context(s, -1, 0);
    ResourceStep st = make_step(StepKind::embed, "embedding", ctx);
    use_whole(st, objects_.embed, Access::read, tree_.embed_node->weights[0].read_in_place_bytes(ctx));
    use_rows(st, chunk_.hidden[0], ctx, Access::write);
    write_taps(st, 0, false, ctx);
    if (tree_.embed_node->scratch_fn) st.workspace_ops = tree_.embed_node->scratch_fn(ctx.rows, in_.prefill);
    m_.steps.push_back(std::move(st));
  }

  void add_visit(const UnfoldedVisit& uv, int s) {
    const size_t v = size_t(uv.visit);
    const StepContext ctx = context(s, uv.visit, uv.pass);
    ResourceStep st = make_step(StepKind::layer,
                                "visit " + std::to_string(uv.visit) + " L" + std::to_string(uv.physical_layer) +
                                    (uv.pass ? " pass " + std::to_string(uv.pass) : ""),
                                ctx);
    st.visit = uv.visit;
    st.physical_layer = uv.physical_layer;
    use_whole(st, objects_.dense.at(uv.physical_layer));
    use_experts(st, uv.physical_layer, ctx);
    const KvIndexerSpec selection = native_selection(uv);
    if (selection.valid()) {
      st.kv_indexer = indexer_id(selection);
      st.indexed_cache = uv.kv_cache;
    }
    use_state(st, uv, selection, ctx);

    use_rows(st, chunk_.hidden[size_t(edges_.input_of[v])], ctx, Access::read);
    if (v > 0 && !uv.is_loop_prelude && !uv.is_loop_next) use_pending(st, v - 1, ctx, Access::read);
    for (const int h : edges_.attn_extra_reads[v]) use_rows(st, chunk_.hidden[size_t(h)], ctx, Access::read);
    use_rows(st, chunk_.hidden[v + 1], ctx, Access::write);
    use_pending(st, v, ctx, Access::write);
    write_taps(st, uv.visit + 1, false, ctx);
    if (objects_.gather >= 0) use_whole(st, objects_.gather, Access::read_write);
    if (objects_.ring >= 0) use_whole(st, objects_.ring, Access::read_write);

    const ManifestHooks& hooks = in_.hooks;
    st.workspace_ops = module_workspace(hooks.attn_workspace_ops, uv, uv.attn_node, ctx.rows);
    for (WorkspaceOp& op : module_workspace(hooks.ffn_workspace_ops, uv, uv.ffn_node, ctx.rows)) {
      st.workspace_ops.push_back(std::move(op));
    }
    if (hooks.mode_a_carry_bytes) {
      st.workspace_carry_bytes = hooks.mode_a_carry_bytes(uv, ctx.rows, in_.prefill);
    } else if (uv.layer_node && uv.layer_node->carry_fn) {
      st.workspace_carry_bytes = uv.layer_node->carry_fn(ctx.rows, in_.prefill);
    }
    m_.steps.push_back(std::move(st));
  }

  // A prompt needs the logits of its last row alone, so only its last slice has a head step, unless an earlier one's
  // rows are read there for something else.
  void add_heads() {
    const int visits = int(tree_.visits.size());
    const bool normed_tap = std::any_of(in_.taps.begin(), in_.taps.end(), [&](const FeatureTap& t) {
      return t.after_visits == visits && t.normed;
    });
    const bool every_slice =
        !in_.prefill || normed_tap || !edges_.head_extra_reads.empty() || edges_.has_pending_post_conv;
    for (int s = every_slice ? 0 : slices_ - 1; s < slices_; ++s) {
      const StepContext ctx = context(s, -1, 0);
      ResourceStep st = make_step(StepKind::head, "head", ctx);
      for (const int h : edges_.head_extra_reads) use_rows(st, chunk_.hidden[size_t(h)], ctx, Access::read);
      use_rows(st, chunk_.hidden[size_t(visits)], ctx, Access::read);
      if (visits > 0) use_pending(st, size_t(visits) - 1, ctx, Access::read);
      write_taps(st, visits, true, ctx);
      if ((ctx.is_last_slice || normed_tap) && objects_.head >= 0) use_whole(st, objects_.head);
      if (ctx.is_last_slice && objects_.head >= 0) {
        use_embed_table(st, tree_.head_node->weights[0].embed_read, ctx.rows);  // a tied head's table
      }
      if (tree_.head_node->scratch_fn) st.workspace_ops = tree_.head_node->scratch_fn(ctx.rows, in_.prefill);
      if (!ctx.is_last_slice && st.workspace_ops.size() > 1) {
        st.workspace_ops[1].bytes = 0;
        st.workspace_ops[1].items.clear();
      }
      if (in_.hooks.adjust_head_workspace_ops) {
        in_.hooks.adjust_head_workspace_ops(ctx.rows, in_.prefill, ctx.is_last_slice, st.workspace_ops);
      }
      m_.steps.push_back(std::move(st));
    }
  }

  // The drafter's pass over a prompt's rows, where it has one.
  void add_drafter_contexts() {
    if (!in_.prefill || !in_.drafter) return;
    const DrafterObjects& d = objects_.drafter;
    if (!d.context_reads_parts && !d.context_reads_head && d.caches.empty() && chunk_.taps.empty()) return;
    for (int s = 0; s < slices_; ++s) {
      // A slice before the rows the taps hold runs no context (the ring keeps none of its rows); one across their start
      // runs it on the held rows alone, from the first of them.
      const StepContext slice = context(s, -1, 0);
      const TapRows held = tap_rows_of(slice);
      if (held.rows <= 0) continue;
      StepContext ctx = slice;
      ctx.pos_begin += held.begin - slice.slice_row_begin;
      ctx.rows = held.rows;
      ResourceStep st = make_step(StepKind::drafter_context, "drafter context", ctx);
      for (const int w : d.weights) {
        if (m_.objects[size_t(w)].read_by_context) use_whole(st, w);
      }
      if (d.context_reads_head && objects_.head >= 0) use_whole(st, objects_.head);
      use_embed_table(st, d.context_embed_read, ctx.rows);  // an MTP context gathers its rows' tokens
      for (const DrafterKv& c : d.caches) use_drafter_kv(st, c, ctx.pos_begin, ctx.pos_end);
      for (const int t : chunk_.taps) use_tap(st, t, slice, Access::read);
      if (in_.drafter->scratch_fn) st.workspace_ops = in_.drafter->scratch_fn(ctx.rows, in_.prefill);
      m_.steps.push_back(std::move(st));
    }
  }

  // ---- what every step states

  StepContext context(int s, int visit, int pass) const {
    const ChunkObjects::Slice& slice = chunk_.slices[size_t(s)];
    StepContext ctx;
    ctx.phase = req_.phase;
    ctx.chunk = chunk_index_;
    ctx.slice = s;
    ctx.rows = slice.rows;
    ctx.slice_row_begin = slice.begin;
    if (in_.prefill) {
      ctx.pos_end = req_.pos_begin + chunk_.begin + slice.begin + slice.rows;
    } else {
      ctx.pos_end = req_.pos_begin > 0 ? std::min<int64_t>(req_.context, req_.pos_begin + slice.rows) : req_.context;
    }
    ctx.pos_begin = std::max<int64_t>(ctx.pos_end - ctx.rows, 0);
    ctx.visit = visit;
    ctx.pass = pass;
    ctx.is_last_slice = s + 1 == slices_;
    return ctx;
  }

  // With the position and phase of the context its spans are cut from (pricing reads them back).
  ResourceStep make_step(StepKind kind, std::string name, const StepContext& ctx) const {
    ResourceStep st;
    st.kind = kind;
    st.name = std::move(name);
    if (slices_ > 1) st.name += " sub-batch " + std::to_string(ctx.slice);
    if (objects_.chunks.size() > 1) st.name += " chunk " + std::to_string(chunk_index_);
    st.chunk = chunk_index_;
    st.slice = ctx.slice;
    st.rows = ctx.rows;
    st.pos_begin = ctx.pos_begin;
    st.phase = ctx.phase;
    return st;
  }

  template <class Hook>
  std::vector<WorkspaceOp> module_workspace(const Hook& hook, const UnfoldedVisit& uv, const ModuleNode* node,
                                            int rows) const {
    if (hook) return hook(uv, rows, in_.prefill, in_.opts);
    return node && node->scratch_fn ? node->scratch_fn(rows, in_.prefill) : std::vector<WorkspaceOp>{};
  }

  // The selection a visit's attention reads its exact K/V by, the model's own (a QSA or DSA indexer's, from its node's
  // dims); without one, or with a budget that keeps nothing (the backends refuse it), an invalid spec, which claims no
  // saving.
  static KvIndexerSpec native_selection(const UnfoldedVisit& uv) {
    if (!uv.attn_node) return KvIndexerSpec::grouped_indexer(0, 0);
    return KvIndexerSpec::grouped_indexer(uv.attn_node->dims.qsa_group, uv.attn_node->dims.qsa_keep);
  }
  // Its place in the manifest's list, which states each distinct selection once.
  int indexer_id(const KvIndexerSpec& s) {
    std::vector<KvIndexerSpec>& stated = m_.kv_indexers;
    const auto at = std::find_if(stated.begin(), stated.end(), [&](const auto& o) { return o.same_selection(s); });
    if (at != stated.end()) return int(at - stated.begin());
    stated.push_back(s);
    return int(stated.size()) - 1;
  }

  // ---- uses

  uint64_t bytes_of(int id) const { return m_.objects[size_t(id)].bytes; }

  // A use of the whole object (a weight read every step, the mover's staging).
  void use_whole(ResourceStep& st, int id, Access access = Access::read, uint64_t in_place = 0) const {
    st.uses.push_back({id, 0, bytes_of(id), access, 0, in_place, 0, 0});
  }

  void use_experts(ResourceStep& st, int layer, const StepContext& ctx) const {
    const auto it = objects_.experts.find(layer);
    if (it == objects_.experts.end() || it->second.empty()) return;
    st.uses.reserve(st.uses.size() + it->second.size() + 8);
    // Groups alike read alike: what one reads is worked out again only where a group differs from the one before.
    WeightBlock last;
    uint64_t read = 0;
    for (const auto& [id, block] : it->second) {
      const uint64_t bytes = bytes_of(id);
      if (last.bytes != bytes || last.kind != block->kind || last.top_k != block->top_k ||
          last.n_experts != block->n_experts || last.vocab_rows != block->vocab_rows) {
        last = *block;
        last.bytes = bytes;
        read = last.read_in_place_bytes(ctx);
      }
      use_whole(st, id, Access::read, read);
    }
  }

  // A step that reads the embedding table beside its own weights (a tied head, a drafter's gather or pick) names the
  // same embed object as the embedding step: the table is the model's one copy, so no object and no bytes are added.
  // token_rows reads in place the rows of `rows` tokens, as the embedding step; whole_table states every byte read in
  // place (not 0), so a host-read choice for the table counts the whole-table reader.
  void use_embed_table(ResourceStep& st, EmbedRead how, int rows) const {
    if (objects_.embed < 0 || how == EmbedRead::none) return;
    const WeightBlock& table = tree_.embed_node->weights[0];
    uint64_t in_place = table.bytes;
    if (how == EmbedRead::token_rows) {
      StepContext gather;
      gather.rows = std::max(rows, 1);
      const uint64_t read = table.read_in_place_bytes(gather);
      if (read > 0) in_place = std::min(read, table.bytes);
    }
    use_whole(st, objects_.embed, Access::read, in_place);
  }

  static void use_span(ResourceStep& st, int id, const ValidSpan& sp, Access access) {
    st.uses.push_back({id, sp.slice, sp.bytes, access, sp.write_bytes, 0, sp.offset, sp.write_offset});
  }

  void use_rows(ResourceStep& st, int id, const StepContext& ctx, Access access) const {
    for (const ValidSpan& sp : hidden_.valid_spans(req_, ctx, access != Access::read)) use_span(st, id, sp, access);
  }
  // A visit's pending rows, where the architecture has any.
  void use_pending(ResourceStep& st, size_t v, const StepContext& ctx, Access access) const {
    if (chunk_.pending[v] >= 0) use_rows(st, chunk_.pending[v], ctx, access);
  }

  // The slice's rows the chunk's taps hold, by row of the chunk (none where the slice ends before ChunkObjects::
  // tap_start); they sit in a tap from (begin - tap_start) on.
  struct TapRows {
    int begin = 0, rows = 0;
  };
  TapRows tap_rows_of(const StepContext& ctx) const {
    const int begin = std::max(ctx.slice_row_begin, chunk_.tap_start);
    return {begin, ctx.slice_row_begin + ctx.rows - begin};
  }
  void use_tap(ResourceStep& st, int id, const StepContext& ctx, Access access) const {
    const TapRows held = tap_rows_of(ctx);
    if (held.rows <= 0) return;
    const uint64_t offset = uint64_t(held.begin - chunk_.tap_start) * hidden_.row_bytes();
    const uint64_t bytes = uint64_t(held.rows) * hidden_.row_bytes();
    const bool write = access != Access::read;
    st.uses.push_back({id, ctx.slice, bytes, access, write ? bytes : 0, 0, offset, write ? offset : 0});
  }
  void write_taps(ResourceStep& st, int after_visits, bool normed, const StepContext& ctx) const {
    for (size_t t = 0; t < chunk_.taps.size(); ++t) {
      if (in_.taps[t].after_visits == after_visits && in_.taps[t].normed == normed) {
        use_tap(st, chunk_.taps[t], ctx, Access::write);
      }
    }
  }

  // A drafter cache in a step that reads its positions [0, end) and writes [begin, end): one use a layer of each plane
  // (plus one scale use a layer when scaled), so the walk and the paged slots hold each layer's rows in use alone.  A
  // ring's slots wrap: it reads at most its slots, and its written rows are the last it reads.
  static void use_drafter_kv(ResourceStep& st, const DrafterKv& c, int64_t begin, int64_t end) {
    const uint64_t seen = std::min<uint64_t>(c.slots, uint64_t(std::max<int64_t>(end, 0)));
    const uint64_t rows = uint64_t(std::max<int64_t>(end - std::max<int64_t>(begin, 0), 0));
    const uint64_t written = std::min(seen, rows), kept = seen - written;
    const Access access = written > 0 ? Access::read_write : Access::read;
    const auto use = [&](int id, uint64_t base, uint64_t row) {
      st.uses.push_back({id, 0, seen * row, access, written * row, 0, base, base + kept * row});
    };
    for (const int id : {c.k, c.v}) {
      for (int l = 0; l < c.layers; ++l) use(id, c.layer_base(l), c.row);
      for (int l = 0; c.scale_row > 0 && l < c.layers; ++l) use(id, c.scale_base(l), c.scale_row);
    }
  }

  void use_state(ResourceStep& st, const UnfoldedVisit& uv, const KvIndexerSpec& selection,
                 const StepContext& ctx) const {
    const VisitObjects& own = objects_.visits[size_t(uv.visit)];
    // A round of indexed attention reads its low-bit copy, and of the exact K/V only a share.
    const bool indexed = !in_.prefill && req_.kv_indexed && uv.has_kv && uv.kv_spec.is_global() && own.kv_draft >= 0;
    std::optional<double> share;
    if (indexed) share = uv.kv_draft_spec.sparse_read_ratio(std::max<int64_t>(ctx.pos_end, 1));
    use_kv_planes(st, uv.visit, /*writes=*/true, share, selection, ctx);
    if (uv.kv_source_visit >= 0) use_kv_planes(st, uv.kv_source_visit, /*writes=*/false, share, selection, ctx);
    if (own.kv_draft >= 0 && (indexed || !uv.kv_draft_spec.rebuildable_from_kv)) {
      for (const ValidSpan& sp : uv.kv_draft_spec.valid_spans(req_, ctx)) {
        use_span(st, own.kv_draft, sp, sp.has_write ? Access::read_write : Access::read);
      }
    }
    if (own.recurrent >= 0) {
      for (const ValidSpan& sp : uv.recurrent_spec.valid_spans(req_, ctx)) {
        use_span(st, own.recurrent, sp, Access::read_write);
      }
    }
  }

  // The planes of visit `owner`'s cache over the positions this step's rows attend: read and written by the visit that
  // holds them, read alone (what its owner wrote this pass among them) by one whose attention reads another layer's
  // (UnfoldedVisit::kv_source_visit).  Read in place, only a `share` of them is where the low-bit copy selects, and of
  // a full-context cache the positions the rows' native selections take (their union), at least what the step writes.
  void use_kv_planes(ResourceStep& st, int owner, bool writes, std::optional<double> share,
                     const KvIndexerSpec& selection, const StepContext& ctx) const {
    const VisitObjects& planes = objects_.visits[size_t(owner)];
    const KvCache& kv = tree_.visits[size_t(owner)].kv_spec;
    if (planes.kv_k < 0) return;
    const uint64_t slot_bytes = kv.row_bytes(req_);
    if (slot_bytes == 0) return;
    const auto [row, scale_row] = kv_plane_rows(kv.n_kv, kv.head_dim, kv.format(req_));
    const uint64_t scale_base = uint64_t(std::max<int64_t>(kv.total_slots(req_), 0)) * row;
    for (const ValidSpan& sp : kv.valid_spans(req_, ctx)) {
      const bool write = writes && sp.has_write;
      const uint64_t begin = sp.offset / slot_bytes, slots = sp.bytes / slot_bytes;
      const uint64_t write_begin = write ? sp.write_offset / slot_bytes : begin;
      const uint64_t write_slots = write ? sp.write_bytes / slot_bytes : 0;
      const bool selects = selection.valid() && kv.is_global();
      const uint64_t read_slots =
          selects ? std::max(write_slots, u(selection.rows_read_tokens(int64_t(slots), ctx.rows))) : slots;
      const auto use = [&](int id, uint64_t base, uint64_t r) {
        const uint64_t bytes = slots * r, write_bytes = write_slots * r;
        uint64_t in_place = read_slots < slots ? read_slots * r : 0;  // 0: all of them
        if (share) in_place = std::max({r, write_bytes, uint64_t(std::ceil(double(bytes) * *share))});
        st.uses.push_back({id, 0, bytes, write ? Access::read_write : Access::read, write_bytes, in_place,
                           base + begin * r, base + write_begin * r});
      };
      for (const int id : {planes.kv_k, planes.kv_v}) {
        use(id, 0, row);
        if (scale_row > 0) use(id, scale_base, scale_row);
      }
    }
  }

  const ManifestInput& in_;
  const interfaces::ManifestRequest& req_;
  const UnfoldedTree& tree_;
  const ManifestDataflowEdges& edges_;
  const TreeObjects& objects_;
  const ChunkObjects& chunk_;
  const int chunk_index_, slices_;
  ResourceManifest& m_;
  const HiddenVector hidden_{in_.tree.dims.hidden, FLYX_DT_F32};
};

}  // namespace

void add_steps(const ManifestInput& in, const ManifestDataflowEdges& edges, const TreeObjects& objects,
               ResourceManifest& m) {
  for (size_t c = 0; c < objects.chunks.size(); ++c) StepWriter(in, edges, objects, int(c), m).run();
}

}  // namespace flyx::models::common
