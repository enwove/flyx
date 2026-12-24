// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// An adaptive round's conditional graph (adaptive_graph.h): its drafting by the plan's stop mode, the device's stop
// decision, and the verify branch it names, a session's PLE rows off the device read in the root.
#include "backends/cuda/runtime/adaptive_graph.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <limits>
#include <variant>
#include <vector>

#include "backends/cuda/regions/layers.h"

namespace flyx::cuda::adaptive_graph {

bool can_stop(const flyx_seq* s, const flyx_plan* p) {
#if CUDART_VERSION >= 12040
  return p->adaptive() && s->m->rounds_capture(FLYX_ROUND_GRAPHS_OWN) && s->graphs && !s->stop_graph_failed &&
         s->page_layers.empty() && !s->m->paged_any_pageable_decode && !s->m->paged_streamed_dense_decode &&
         !s->m->paged_any_cpu_dense_decode;
#else
  (void)s;
  (void)p;
  return false;
#endif
}

#if CUDART_VERSION >= 12040
namespace {

using Nodes = std::vector<cudaGraphNode_t>;
constexpr size_t kNoSplit = std::numeric_limits<size_t>::max();

// A conditional graph being captured: its root, the session whose stream captures its parts, and its conditional
// bodies' sizes as captured (graph_size reads a body where the driver gives it; where it does not, these count).
struct Graph {
  flyx_seq* s;
  cudaGraph_t root;
  std::vector<cudaGraph_t> bodies;

  bool handle(cudaGraphConditionalHandle* h) {
    if (cudaGraphConditionalHandleCreate(h, root, 0, cudaGraphCondAssignDefault) == cudaSuccess) return true;
    cudaGetLastError();
    return false;
  }

  // What fn queues on the session's stream, captured into `target` after `deps`; its last nodes into *leaves.
  template <class Fn>
  bool capture_into(cudaGraph_t target, const Nodes& deps, Fn&& fn, Nodes* leaves) {
    if (cudaStreamBeginCaptureToGraph(s->st, target, deps.empty() ? nullptr : deps.data(), nullptr, deps.size(),
                                      cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    bool ok = true;
    try {
      fn();
    } catch (const std::exception&) {
      ok = false;
    }
    if (ok && leaves) {
      cudaStreamCaptureStatus cs{};
      const cudaGraphNode_t* last = nullptr;
      size_t n_last = 0;
      if (cudaStreamGetCaptureInfo(s->st, &cs, nullptr, nullptr, &last, nullptr, &n_last) == cudaSuccess) {
        leaves->assign(last, last + n_last);
      } else {
        cudaGetLastError();
        ok = false;
      }
    }
    cudaGraph_t ended = nullptr;
    if (cudaStreamEndCapture(s->st, &ended) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return ok;
  }

  // A conditional IF node on h after deps, its body what fn queues (counted in bodies); the node into *node.
  template <class Fn>
  bool add_if(cudaGraphConditionalHandle h, const Nodes& deps, Fn&& fn, cudaGraphNode_t* node) {
    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = h;
    np.conditional.type = cudaGraphCondTypeIf;
    np.conditional.size = 1;
    cudaGraphNode_t added = nullptr;
    if (cudaGraphAddNode(&added, root, deps.empty() ? nullptr : deps.data(), nullptr, deps.size(), &np) !=
        cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    cudaGraph_t body = np.conditional.phGraph_out[0];
    if (!capture_into(body, {}, fn, nullptr)) return false;
    bodies.push_back(body);
    if (node) *node = added;
    return true;
  }
};

// FLYX_STOP_BLOCK: the whole block drafted, then the decision names the checkpoint to verify.
bool capture_block_draft(Graph& g, const RoundPass& r, const StopCondHandles& ver, Nodes* prev) {
  flyx_seq* s = g.s;
  return g.capture_into(g.root, {}, [&] {
    draft_step_range(r.ps, 0, r.ps.p->width);
    stop_decide_block(s->draft_prob, s->draft_margin, s->stop_dev, s->stop_state, ver, s->st);
  }, prev);
}

// FLYX_STOP_STEP / FLYX_STOP_STEP_EARLIER: the first checkpoint's steps, then a decision after each checkpoint's: draft
// on to the next (its conditional branch, chained) or stop and name the checkpoint to verify.
bool capture_step_draft(Graph& g, const RoundPass& r, const StopCondHandles& ver, Nodes* prev) {
  flyx_seq* s = g.s;
  const flyx_plan* p = r.ps.p;
  const std::vector<int>& cps = p->checkpoints;
  const int M = int(cps.size());
  const bool earlier = p->stop_mode == FLYX_STOP_STEP_EARLIER;
  std::vector<cudaGraphConditionalHandle> h_draft(size_t(M), 0);
  for (int j = 1; j < M; ++j)
    if (!g.handle(&h_draft[size_t(j)])) return false;
  auto next_draft = [&](int j) {
    return j + 1 < M ? static_cast<unsigned long long>(h_draft[size_t(j + 1)]) : 0ull;
  };
  if (!g.capture_into(g.root, {}, [&] {
        draft_step_range(r.ps, 0, cps[0]);
        stop_decide_step(s->draft_prob, s->draft_margin, s->stop_dev, s->stop_state, 0, cps[0], next_draft(0), ver,
                         earlier, s->st);
      }, prev))
    return false;
  for (int j = 1; j < M; ++j) {
    const int w0 = cps[size_t(j - 1)], w1 = cps[size_t(j)];
    cudaGraphNode_t node = nullptr;
    if (!g.add_if(h_draft[size_t(j)], *prev, [&] {
          draft_step_range(r.ps, w0, w1);
          stop_decide_step(s->draft_prob, s->draft_margin, s->stop_dev, s->stop_state, j, w1, next_draft(j), ver,
                           earlier, s->st);
        }, &node))
      return false;
    *prev = {node};
  }
  return true;
}

// The first node of the round's target whose block is a PLE block with its rows off the device (the ones a
// PlePrefetcher lane reads), or kNoSplit.
size_t first_offloaded_ple(const flyx_plan* p) {
  for (size_t i = target_start(p); i < p->nodes.size(); ++i) {
    if (p->nodes[i].kind != FLYX_NODE_RUN || !p->block[i]) continue;
    if (const auto* b = std::get_if<PleBlock>(p->block[i]); b && !b->table && b->store) return i;
  }
  return kNoSplit;
}

// The verify branches, after the drafting's last nodes (prev): branch j verifies checkpoint j, the one decided.
//   No PLE rows off the device: IF(h_ver[j]) { the target's pass; the ring }.
//   With them (split: the first such PLE block's node): in the root, the round's tokens and its widest branch's ids;
//   then, side by side, the fetch (the decided branch's rows to the host and the device: fetch_decided) and
//   IF(h_ver[j]) { the pass's nodes before the split }; once both are done, IF(h_tail[j]) { the rest; the ring }.
//   A split at the target's first node has no head: IF(h_ver[j]) { the pass; the ring } after the fetch.
bool capture_verify_branches(Graph& g, const RoundPass& r, const std::vector<cudaGraphConditionalHandle>& h_ver,
                             const std::vector<cudaGraphConditionalHandle>& h_tail, size_t split, const Nodes& prev,
                             bool anchor_prefetched) {
  flyx_seq* s = g.s;
  flyx_plan* p = r.ps.p;
  const std::vector<int>& cps = p->checkpoints;
  const int M = int(cps.size());
  const bool ple = !s->ple_prefetch.empty();
  auto branch_pass = [&](int j) {
    Pass ps_j = r.ps;
    ps_j.rows = cps[size_t(j)] + 1;
    ps_j.accept_width = cps[size_t(j)];
    ps_j.ple_preloaded = ple;  // read in the root (or none to read): the branch begins no reads of its own
    return ps_j;
  };
  if (!ple || split == kNoSplit) {
    for (int j = 0; j < M; ++j) {
      const Pass ps_j = branch_pass(j);
      if (!g.add_if(h_ver[size_t(j)], prev, [&] {
            forward_target(ps_j, r.prefix);
            copy_ring(s, s->st);
          }, nullptr))
        return false;
    }
    return true;
  }
  const int widest = p->width + 1;
  Nodes fork;
  if (!g.capture_into(g.root, prev, [&] {
        build_rows(s->P, s->drafts, -1, r.ps.v.b.tokens, widest, s->st);
        s->ple_prefetch.hash_widest(r.ps, widest);
      }, &fork))
    return false;
  Nodes join;
  if (!g.capture_into(g.root, fork, [&] {
        s->ple_prefetch.fetch_decided(p, &s->stop_state->verify_bucket, widest, s->st, anchor_prefetched);
      }, &join))
    return false;
  const bool has_head = split > target_start(p);
  std::vector<ResState> carry(static_cast<size_t>(M));
  if (has_head) {
    for (int j = 0; j < M; ++j) {
      const Pass ps_j = branch_pass(j);
      cudaGraphNode_t node = nullptr;
      if (!g.add_if(h_ver[size_t(j)], fork, [&] { forward_target_head(ps_j, split, r.prefix, &carry[size_t(j)]); },
                    &node))
        return false;
      join.push_back(node);
    }
  }
  for (int j = 0; j < M; ++j) {
    const Pass ps_j = branch_pass(j);
    if (!g.add_if(has_head ? h_tail[size_t(j)] : h_ver[size_t(j)], join, [&] {
          if (has_head) forward_target_tail(ps_j, split, r.prefix, carry[size_t(j)]);
          else forward_target(ps_j, r.prefix);
          copy_ring(s, s->st);
        }, nullptr))
      return false;
  }
  return true;
}

}  // namespace

bool capture(flyx_plan* p, flyx_seq* s, const RoundPass& r, cudaGraph_t* out, GraphSize* size_out) {
  if (p->stop_mode != FLYX_STOP_BLOCK && p->stop_mode != FLYX_STOP_STEP && p->stop_mode != FLYX_STOP_STEP_EARLIER)
    return false;
  Graph g{s, nullptr, {}};
  if (cudaGraphCreate(&g.root, 0) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  struct Owned {  // the root, freed unless handed out (an exception or a refusal past here leaks none)
    cudaGraph_t* g;
    ~Owned() {
      if (*g) cudaGraphDestroy(*g);
    }
  } owned{&g.root};
  const int M = int(p->checkpoints.size());
  // The split only where a PLE block's rows are read in the root and some node runs before it.
  const size_t split = s->ple_prefetch.empty() ? kNoSplit : first_offloaded_ple(p);
  const bool has_head = split != kNoSplit && split > target_start(p);
  std::vector<cudaGraphConditionalHandle> h_ver(size_t(M), 0), h_tail(size_t(M), 0);
  StopCondHandles ver{};
  for (int j = 0; j < M; ++j) {
    if (!g.handle(&h_ver[size_t(j)])) return false;
    if (has_head && !g.handle(&h_tail[size_t(j)])) return false;
    ver.h[j] = static_cast<unsigned long long>(h_ver[size_t(j)]);
    ver.tail[j] = static_cast<unsigned long long>(h_tail[size_t(j)]);
  }
  Nodes prev;
  const bool drafted = p->stop_mode == FLYX_STOP_BLOCK ? capture_block_draft(g, r, ver, &prev)
                                                         : capture_step_draft(g, r, ver, &prev);
  // The fold the round before it left (Pass::fold_ahead), beside the drafting, done before any verify branch.
  if (drafted && r.ps.fold_ahead) {
    Nodes fold_nodes;
    if (!g.capture_into(g.root, {}, [&] { fold_left(s, s->st); }, &fold_nodes)) return false;
    prev.insert(prev.end(), fold_nodes.begin(), fold_nodes.end());
  }
  // Row 0's token (P->anchor) and n-gram history window are already known before drafting runs: prefetch row 0's
  // off-device PLE pages in parallel with drafting so only rows 1..decided-1 remain when drafting finishes.
  bool anchor_prefetched = false;
  if (drafted && split != kNoSplit) {
    Nodes anchor_nodes;
    if (!g.capture_into(g.root, {}, [&] { s->ple_prefetch.prefetch_anchor(r.ps, s->st); }, &anchor_nodes))
      return false;
    prev.insert(prev.end(), anchor_nodes.begin(), anchor_nodes.end());
    anchor_prefetched = true;
  }
  if (!drafted || !capture_verify_branches(g, r, h_ver, h_tail, split, prev, anchor_prefetched)) return false;
  // graph_size reads each conditional node's body, a graph of its own; a driver that gives none of them
  // (bodies_unknown) gets them priced as captured, so each body is counted once.
  GraphSize total = graph_size(g.root, s->m->graph_prices);
  if (total.bodies_unknown == g.bodies.size()) {
    for (cudaGraph_t body : g.bodies) {
      const GraphSize b = graph_size(body, s->m->graph_prices);
      total.kernels += b.kernels;
      total.copies += b.copies;
      total.sets += b.sets;
      total.others += b.others;
      total.params_unknown += b.params_unknown;
      total.params_most = std::max(total.params_most, b.params_most);
      total.bytes += b.bytes;
      ++total.bodies;
    }
    total.bodies_unknown = 0;
  }
  *out = g.root;
  g.root = nullptr;
  if (size_out) *size_out = total;
  return true;
}
#endif

}  // namespace flyx::cuda::adaptive_graph
