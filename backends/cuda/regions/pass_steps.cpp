// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/regions/pass_steps.h"
#include "backends/cuda/runtime/paged/bind_weights.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace flyx::cuda {

namespace {

// Whether a drafter's ring keeps the row before a checkpoint the pass keeps inside it (put_context_ring): that row's
// context is the residual of every block.
bool keeps_context_row(const flyx_seq* s) { return s->ring_snap && s->pass_snap > s->position; }

// An MoE block the compact carve (WorkspaceOpKind::moe) holds: not latent experts, whose rows the generic carve alone
// holds (latent_in, latent_out)
bool is_compact_moe(const MoeBlock& f) {
  return f.mlp < 0 && f.shared_inter == 0 && !f.router_in && f.latent == 0;
}

bool is_paged_drafter_context(const flyx_node& nd, const Block* blk) {
  return nd.kind == FLYX_NODE_CONTEXT && blk && drafter_paradigm(*blk) == DrafterParadigm::kBlock;
}

// Whether HC READ `block` is the head's input: the READ the load placed with the head's weights (weight_layers()).
bool head_read(const flyx_bmodel* m, int block) {
  for (const WeightLayer& l : m->weight_layers)
    if (l.kind == WeightLayerKind::head && std::find(l.blocks.begin(), l.blocks.end(), block) != l.blocks.end())
      return true;
  return false;
}

// Whether an HC block of a static wide residual runs on the row buffers alone (x, the side rows and the streams), no
// workspace of its step's: the EXPAND, a WRITE, and the head's READ.  A body's READ stages that body's input in the
// GEMM scratch (hc_read_stages), so it binds the workspace the body does.
bool hc_carried_rows_alone(const flyx_bmodel* m, const HcBlock& hc, int block) {
  if (!m->hc_static) return false;
  if (hc.phase == FLYX_HC_EXPAND || hc.phase == FLYX_HC_WRITE) return true;
  return hc.phase == FLYX_HC_READ && head_read(m, block);
}

// op_bytes, each distinct op laid out once: a pass's nodes run a few, and a layout looks over the model's blocks.
class OpBytes {
 public:
  explicit OpBytes(const flyx_bmodel* m) : m_(m) {}

  size_t operator()(const NodeOp& op, int enclosing) {
    if (op.leave) return 0;
    for (const Sized& s : sized_)
      if (s.op == op && s.enclosing == enclosing) return s.bytes;
    return sized_.emplace_back(op, enclosing, op_bytes(m_, op, enclosing)).bytes;
  }

 private:
  struct Sized {
    NodeOp op;
    int enclosing = 0;
    size_t bytes = 0;
  };
  const flyx_bmodel* m_;
  std::vector<Sized> sized_;
};

// The weight layers of the blocks `p` runs: weight_layers() (loader/weight_layout.h) over the target's blocks.  They
// must be the layers the load built, else a step would bind one layer's weights for another's nodes: checked here, once
// a pass.
WeightLayers program_weight_layers(const flyx_bmodel* m, const flyx_plan* p) {
  const size_t nb = m->blocks.size();
  std::vector<char> runs(nb, 0);
  for (const flyx_node& nd : p->nodes)
    if (nd.kind == FLYX_NODE_RUN && nd.block >= 0 && size_t(nd.block) < nb) runs[size_t(nd.block)] = 1;
  std::vector<LayerBlock> lb(nb);
  for (size_t i = 0; i < nb; ++i) {
    const Block& b = m->blocks[i];
    LayerBlock& o = lb[i];
    o.target = runs[i] && !m->of_drafter(i);
    if (is_a<AttnBlock, GdnBlock, RelAttnBlock>(&b)) {
      o.part = LayerPart::mixer;
    } else if (std::holds_alternative<MlpBlock>(b)) {
      o.part = LayerPart::ffn;
    } else if (const auto* f = std::get_if<MoeBlock>(&b)) {
      o.part = LayerPart::ffn;
      o.beside = f->mlp;
    } else if (const auto* h = std::get_if<HcBlock>(&b)) {
      // a body's input from the streams (a MIX, a READ: the head's below) and its output into them (a WRITE)
      if (h->phase == FLYX_HC_MIX || h->phase == FLYX_HC_READ) o.part = LayerPart::hc_mix;
      else if (h->phase == FLYX_HC_WRITE) o.part = LayerPart::hc_tail;
    } else if (std::holds_alternative<PleBlock>(b)) {
      o.part = LayerPart::lead;  // its layer's: weight_layers() moves the PLE's weights with the mixer after it
    }
  }
  // The head's READ (its next target block the head) is the head's input, no body's: a head lead (program_nodes).
  for (size_t i = 0; i < nb; ++i) {
    const auto* h = std::get_if<HcBlock>(&m->blocks[i]);
    if (!h || h->phase != FLYX_HC_READ || !lb[i].target) continue;
    size_t next = i + 1;
    while (next < nb && !lb[next].target) ++next;
    if (next < nb && std::holds_alternative<HeadBlock>(m->blocks[next])) lb[i].part = LayerPart::none;
  }
  WeightLayers wl = block_weight_layers(lb);
  wl.mtp_context_block = paged::paged_mtp_part_block(m);
  // An MTP without hyper-connections takes its context's rows through its head block's norm: the program's own head's
  // where it borrows the target's (its context step then binds the head object: weight_rebind.cpp).
  if (wl.mtp_context_block >= 0) {
    const auto& t = std::get<MtpBlock>(m->blocks[size_t(wl.mtp_context_block)]);
    wl.context_reads_head = !t.has_hc && t.head >= 0 && size_t(t.head) < nb && runs[size_t(t.head)];
  }
  return wl;
}

// A prefill pass's nodes [begin, end) as the steps read them.
std::vector<ProgramNode> program_nodes(const flyx_plan* p, size_t begin, size_t end, const WeightLayers& wl) {
  std::vector<ProgramNode> out(end - begin);
  for (size_t i = begin; i < end; ++i) {
    const flyx_node& nd = p->nodes[i];
    const Block* blk = p->block[i];
    ProgramNode& o = out[i - begin];
    o.block = nd.block;
    switch (nd.kind) {
      case FLYX_NODE_RUN:
        if (!blk) break;
        if (is_a<EmbedBlock>(blk)) {
          o.kind = NodeKind::embed;
        } else if (is_a<HeadBlock>(blk)) {
          o.kind = NodeKind::head;
        } else if (nd.block >= 0 && size_t(nd.block) < wl.owner.size() && wl.owner[size_t(nd.block)].layer >= 0) {
          o.kind = NodeKind::run;
        } else if (const auto* h = std::get_if<HcBlock>(blk); h && h->phase == FLYX_HC_SCATTER) {
          o.kind = NodeKind::scatter;
        } else if (h && h->phase == FLYX_HC_EXPAND) {
          o.kind = NodeKind::hc_expand;
        } else if (h && h->phase == FLYX_HC_COLLAPSE) {
          o.kind = NodeKind::head_lead;  // output_hc's (a drafter's COLLAPSE runs in its draft, never as a node here)
        } else if (h && h->phase == FLYX_HC_READ) {
          o.kind = NodeKind::head_lead;  // the head's (a body's READ is its layer's, a run node above)
        } else if (is_a<PleBlock, PerLayerInputBlock>(blk)) {
          // (every layer's inputs, which no weight layer holds: carved as a layer's own blocks carve, so in the first
          // visit's workspace they add nothing to its step; outside every step their workspace is mapped for them
          // alone and unmapped at that step, 11 ms of a 36 ms pass of E2B's on 1058 rows, RTX 5080)
          o.kind = NodeKind::layer_lead;
        }
        break;
      case FLYX_NODE_TAP: o.kind = nd.arg1 == FLYX_TAP_NORMED ? NodeKind::normed_tap : NodeKind::tap; break;
      case FLYX_NODE_RES_MIX: o.kind = NodeKind::res_mix; break;
      case FLYX_NODE_RES_RESET:
      case FLYX_NODE_LOOP_PRELUDE: o.kind = NodeKind::pass_through; break;
      case FLYX_NODE_LOOP_NEXT:
      case FLYX_NODE_ACCEPT:
      case FLYX_NODE_COMMIT:
      case FLYX_NODE_GIVEN: o.kind = NodeKind::loop_next; break;
      case FLYX_NODE_CONTEXT:
        // Every drafter with a prefill context step opens StepKind::drafter_context so its paged parts (and target
        // head_weights where its context reads head.norm) are bound; MTP/EAGLE-4/KV-shared MTP keep generic workspace
        // carve in classify_node_workspace while DFlash2/DSpine/DSpark use WorkspaceOpKind::drafter_context.
        if (is_paged_drafter_context(nd, blk) || is_a<Eagle4Block, KvSharedMtpBlock>(blk) ||
            (wl.mtp_context_block >= 0 && nd.block == wl.mtp_context_block))
          o.kind = NodeKind::drafter_context;
        break;
      default: break;
    }
  }
  return out;
}

// Whether node i runs the head's READ (head_read).
bool head_weights_read(const flyx_bmodel* m, const flyx_plan* p, size_t i) {
  const auto* h = std::get_if<HcBlock>(p->run_block(i));
  return h && h->phase == FLYX_HC_READ && head_read(m, p->nodes[i].block);
}

PrefillSteps plan_prefill_steps(const flyx_bmodel* m, const flyx_plan* p, size_t begin, size_t end) {
  PrefillSteps out;
  const WeightLayers wl = program_weight_layers(m, p);
  const std::vector<ProgramNode> nodes = program_nodes(p, begin, end, wl);
  out.plan = plan_steps(nodes, wl);
  if (!out.plan.error.empty()) throw std::logic_error("cuda: prefill steps: " + out.plan.error);
  // The head's READ reads the head object's weights (weight_layers() places it with the head), which the head's step
  // binds, and that of contexts that read the head.
  for (size_t i : leads_outside_steps(nodes, out.plan, NodeKind::head_lead))
    if (head_weights_read(m, p, begin + i))
      throw std::logic_error("cuda: prefill steps: the head's HC READ (node " + std::to_string(begin + i) +
                             ") runs in no step that binds the head's weights");
  const size_t n = out.plan.spans.size();
  out.first_need.assign(n, 0);
  out.need_count.assign(n, 0);
  out.need_loop.assign(n, 0);
  out.idle.assign(n, 0);
  for (size_t k = 0; k < n; ++k) {
    const StepSpan& sp = out.plan.spans[k];
    if (sp.kind != FLYX_RES_STEP_LAYER) continue;
    // A relative attention keeps its loop carry at the front of its carve for the compact MoE after it
    // (carve_prefill_workspace): a layer of one with another FFN would carve over it.
    bool rel = false, other_ffn = false;
    for (size_t i = sp.begin; i < sp.end; ++i) {
      const Block* blk = p->run_block(begin + i);
      if (is_a<RelAttnBlock>(blk)) rel = true;
      if (is_a<MlpBlock>(blk)) other_ffn = true;
      if (const auto* f = std::get_if<MoeBlock>(blk); f && !(m->need.rel_q > 0 && is_compact_moe(*f))) other_ffn = true;
    }
    if (rel && other_ffn)
      throw std::logic_error("cuda: prefill steps: visit " + std::to_string(sp.visit) +
                             " pairs a relative attention with an FFN its carve was not written for");
  }
  return out;
}

}  // namespace

bool skipped_node(const Pass& ps, size_t i) {
  if (ps.capture || ps.score) return false;
  const flyx_node& nd = ps.p->nodes[i];
  return nd.kind == FLYX_NODE_RUN && (nd.arg1 & FLYX_RUN_SAMPLED) && !ps.round && !ps.sample_last &&
         !keeps_context_row(ps.s);
}

std::vector<char> last_rows_nodes(const Pass& ps, size_t begin, size_t end) {
  const flyx_seq* s = ps.s;
  const flyx_bmodel* m = s->m;
  if (ps.round || !ps.sample_last || ps.capture || ps.score || ps.rows <= kSampledRows || ps.sub >= 0 || ps.batch ||
      keeps_context_row(s) || !m->opt.sampled_last || m->need.max_bank > 0 || m->need.hc_streams > 0 ||
      residual16_pass(ps))
    return {};
  std::vector<char> last(end - begin, 0);
  bool any = false;
  for (size_t i = begin; i < end; ++i) {
    const flyx_node& nd = ps.p->nodes[i];
    const Block* blk = ps.p->run_block(i);
    // past such a block, a drafter's features of every row or a head of every row
    if (any && (nd.kind == FLYX_NODE_TAP || (is_a<HeadBlock>(blk) && !nd.arg0))) return {};
    if (!blk || !(nd.arg1 & FLYX_RUN_SAMPLED)) continue;
    if (const auto* a = std::get_if<AttnBlock>(blk)) {
      const KvBuf& kb = s->kv[size_t(a->kv)];
      if (a->index_state >= 0 || kb.vk || kb.pageable || kb.qsa_host()) return {};
    } else if (!is_a<MlpBlock>(blk)) {
      return {};
    }
    last[i - begin] = 1;
    any = true;
  }
  return any ? last : std::vector<char>{};
}

NodeOp node_op(const flyx_bmodel* m, const flyx_node& nd, const Block* blk, int rows) {
  NodeOp op;
  op.has_loop = m->need.max_loop_rank > 0;
  op.moe_experts = m->need.moe_experts;
  op.op_rows = rows;
  const auto takes = [&op](WorkspaceOpKind kind) {
    op.kind = kind;
    return op;
  };
  const auto leaves = [&op] {
    op.leave = true;
    return op;
  };
  if (nd.kind == FLYX_NODE_RES_RESET || nd.kind == FLYX_NODE_LOOP_PRELUDE || nd.kind == FLYX_NODE_LOOP_NEXT)
    return leaves();
  if (nd.kind == FLYX_NODE_RES_MIX) return takes(WorkspaceOpKind::res_mix);
  if (nd.kind == FLYX_NODE_TAP) return nd.arg1 == FLYX_TAP_NORMED ? takes(WorkspaceOpKind::tap) : leaves();
  if (is_paged_drafter_context(nd, blk)) return takes(WorkspaceOpKind::drafter_context);
  if (nd.kind != FLYX_NODE_RUN || !blk) return op;
  if (const auto* hc = std::get_if<HcBlock>(blk); hc && hc_carried_rows_alone(m, *hc, nd.block)) return leaves();
  if (const auto* e = std::get_if<EmbedBlock>(blk))
    return takes(e->has_norm ? WorkspaceOpKind::res_mix : WorkspaceOpKind::embed);
  if (const auto* r = std::get_if<RelAttnBlock>(blk)) {
    op.is_global = r->window == 0;
    op.has_loop = r->loop_rank > 0;
    op.moe_experts = 0;
    return takes(WorkspaceOpKind::rel_attn);
  }
  if (const auto* f = std::get_if<MoeBlock>(blk); f && m->need.rel_q > 0 && is_compact_moe(*f)) {
    op.is_global = false;
    op.has_loop = f->loop_rank > 0;
    op.moe_experts = f->n_experts;
    return takes(WorkspaceOpKind::moe);
  }
  if (std::holds_alternative<HeadBlock>(*blk)) {
    op.op_rows = nd.arg0 ? 1 : rows;
    return takes(WorkspaceOpKind::head);
  }
  return op;
}

size_t op_bytes(const flyx_bmodel* m, const NodeOp& op, int enclosing) {
  if (op.leave) return 0;
  return carve_prefill_workspace(m, op.op_rows, enclosing, op.kind, op.is_global, op.has_loop, op.moe_experts, nullptr,
                                 nullptr);
}

int node_rows(const PagedTapWindow& taps, const flyx_node& nd, const Block* blk, int first, int rows) {
  if (nd.kind != FLYX_NODE_CONTEXT || !blk || !std::holds_alternative<DFlashBlock>(*blk)) return rows;
  return tap_slice_rows(taps, first, rows, 0).rows;
}

bool hc_side_read(const Block* b) {
  const auto* hc = b ? std::get_if<HcBlock>(b) : nullptr;
  return hc && hc->phase == FLYX_HC_READ && hc->has_side;
}

PrefillSteps pass_prefill_steps(const Pass& ps, size_t begin, size_t end, const std::vector<char>& skipped,
                                const std::vector<char>& last_rows, const PagedTapWindow& taps) {
  const flyx_bmodel* m = ps.s->m;
  PrefillSteps out = plan_prefill_steps(m, ps.p, begin, end);
  OpBytes carved(m);
  for (size_t k = 0; k < out.plan.spans.size(); ++k) {
    const StepSpan& sp = out.plan.spans[k];
    size_t need = 0;
    bool idle = true;
    for (size_t i = sp.begin; i < sp.end; ++i) {
      if (skipped[i]) continue;
      idle = false;
      const flyx_node& nd = ps.p->nodes[begin + i];
      const Block* blk = ps.p->block[begin + i];
      const bool lasts = !last_rows.empty() && last_rows[i];
      const NodeOp op = node_op(m, nd, blk, lasts ? kSampledRows : node_rows(taps, nd, blk, 0, ps.rows));
      need = std::max(need, carved(op, lasts ? ps.rows : ps.enclosing_rows));
    }
    out.idle[k] = idle;
    out.need_loop[k] = sp.kind == FLYX_RES_STEP_LAYER &&
                       node_op(m, ps.p->nodes[begin + sp.anchor], ps.p->block[begin + sp.anchor], ps.rows).has_loop;
    out.first_need[k] = out.needs.size();
    out.need_count[k] = 1;
    out.needs.push_back({sp.kind, sp.visit, 0, need});
  }
  return out;
}

std::vector<flyx_step_workspace> step_workspaces(const flyx_bmodel* m, std::span<const flyx_node> nodes, int rows,
                                                 int pass_rows) {
  flyx_plan p{};
  p.nodes.assign(nodes.begin(), nodes.end());
  for (const flyx_node& nd : p.nodes) {
    std::string err;
    p.block.push_back(block_of(m, nd, &err));
    if (!err.empty()) throw std::invalid_argument(err);
  }
  const PrefillSteps steps = plan_prefill_steps(m, &p, 0, p.nodes.size());
  OpBytes carved(m);
  std::vector<flyx_step_workspace> out;
  out.reserve(steps.plan.spans.size());
  for (const StepSpan& sp : steps.plan.spans) {
    size_t need = 0;
    for (size_t i = sp.begin; i < sp.end; ++i)
      need = std::max(need, carved(node_op(m, p.nodes[i], p.block[i], rows), pass_rows));
    out.push_back({sp.kind, sp.visit, need});
  }
  return out;
}

bool last_row_head(const flyx_node& nd, const Block* blk) {
  return nd.kind == FLYX_NODE_RUN && nd.arg0 && is_a<HeadBlock>(blk);
}

bool head_hc_collapse(const flyx_node& nd, const Block* blk) {
  const auto* hc = std::get_if<HcBlock>(blk);
  return nd.kind == FLYX_NODE_RUN && hc && (hc->phase == FLYX_HC_COLLAPSE || hc->phase == FLYX_HC_READ);
}

bool span_skips_collapse_before_last(const flyx_plan* p, const StepSpan& sp) {
  if (sp.kind != FLYX_RES_STEP_HEAD) return false;
  bool has_last_head = false;
  for (size_t i = sp.begin; i < sp.end; ++i) {
    if (last_row_head(p->nodes[i], p->block[i])) {
      has_last_head = true;
      continue;
    }
    if (head_hc_collapse(p->nodes[i], p->block[i])) continue;
    return false;
  }
  return has_last_head;
}

PrefillSteps layer_major_prefill_steps(const Pass& ps, const std::vector<Pass>& sub, const std::vector<int>& first,
                                       const PagedTapWindow& taps) {
  const flyx_bmodel* m = ps.s->m;
  const size_t nodes = ps.p->nodes.size();
  PrefillSteps out = plan_prefill_steps(m, ps.p, 0, nodes);
  // The descriptor pairs the blocks, but a program can revisit a layer without its READ. Each sub-pass
  // overwrites the previous one's side rows, so the actual writer must precede the MoE in the same span.
  int side_span = -1;
  for (size_t i = 0; i < nodes; ++i) {
    const Block* blk = ps.p->run_block(i);
    if (!blk) continue;
    if (is_a<PerLayerInputBlock>(blk))
      throw std::logic_error("cuda: a layer-major pass over per-layer inputs");
    if (hc_side_read(blk)) side_span = out.plan.span_of[i];
    if (const auto* f = std::get_if<MoeBlock>(blk);
        f && f->from_side && (side_span < 0 || side_span != out.plan.span_of[i]))
      throw std::logic_error("cuda: layer-major MoE at node " + std::to_string(i) +
                             " requires an HC side READ in the same step");
  }
  const int subs = int(sub.size());
  OpBytes carved(m);
  for (size_t k = 0; k < out.plan.spans.size(); ++k) {
    const StepSpan& sp = out.plan.spans[k];
    const bool skip_collapse = span_skips_collapse_before_last(ps.p, sp);
    out.need_loop[k] = sp.kind == FLYX_RES_STEP_LAYER &&
                       node_op(m, ps.p->nodes[sp.anchor], ps.p->block[sp.anchor], ps.rows).has_loop;
    out.first_need[k] = out.needs.size();
    for (int j = 0; j < subs; ++j) {
      size_t need = 0;
      bool runs = false;
      for (size_t i = sp.begin; i < sp.end; ++i) {
        if ((last_row_head(ps.p->nodes[i], ps.p->block[i]) ||
             (skip_collapse && head_hc_collapse(ps.p->nodes[i], ps.p->block[i]))) &&
            j + 1 != subs && !sub[size_t(j)].score)
          continue;
        const int rows = node_rows(taps, ps.p->nodes[i], ps.p->block[i], first[size_t(j)], sub[size_t(j)].rows);
        if (rows <= 0) continue;  // a context before its tap window's rows
        runs = true;
        need = std::max(need, carved(node_op(m, ps.p->nodes[i], ps.p->block[i], rows), ps.rows));
      }
      if (runs) out.needs.push_back({sp.kind, sp.visit, j, need});
    }
    out.need_count[k] = out.needs.size() - out.first_need[k];
  }
  return out;
}

const paged::StepNeed& take_need(const PrefillSteps& steps, size_t* cursor, const StepSpan& sp, int slice) {
  if (*cursor >= steps.needs.size())
    throw std::logic_error("cuda: prefill steps: a step past the pass's list");
  const paged::StepNeed& need = steps.needs[(*cursor)++];
  if (need.kind != sp.kind || need.visit != sp.visit || need.slice != slice)
    throw std::logic_error("cuda: prefill steps: the traversal opens a step its list has elsewhere");
  return need;
}

int prefill_step_workspaces(flyx_bmodel* m, const flyx_node* nodes, int32_t n_nodes, int32_t rows,
                            int32_t pass_rows, flyx_step_workspace* out, int32_t* n_out) try {
  if (!m || !nodes || n_nodes <= 0 || !out || !n_out) return fail("prefill_step_workspaces: missing argument");
  if (rows <= 0 || pass_rows < rows) return fail("prefill_step_workspaces: no such pass");
  const std::vector<flyx_step_workspace> steps = step_workspaces(m, {nodes, size_t(n_nodes)}, rows, pass_rows);
  std::copy(steps.begin(), steps.end(), out);
  *n_out = int32_t(steps.size());
  return 0;
} catch (const std::exception& e) {
  return fail_exception(e, "prefill_step_workspaces: ");
}

}  // namespace flyx::cuda
