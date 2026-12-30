// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// An adaptive round's conditional graph (adaptive_graph.h): its drafting by the plan's stop mode, the device's stop
// decision, and the verify branch it names.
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

// A conditional graph being captured: its root, the session whose stream captures its parts, and its conditional
// bodies' sizes as captured (graph_size reads a body where the driver gives it; where it does not, these count).
struct Graph {
  flyx_seq* s;
  cudaGraph_t root;
  std::vector<cudaGraph_t> bodies;

  // No default value: the round's first decision writes every handle (StopCondHandles).
  bool handle(unsigned long long* h) {
    cudaGraphConditionalHandle made = 0;
    if (cudaGraphConditionalHandleCreate(&made, root, 0, 0) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    *h = static_cast<unsigned long long>(made);
    return true;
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
  bool add_if(unsigned long long h, const Nodes& deps, Fn&& fn, cudaGraphNode_t* node) {
    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = static_cast<cudaGraphConditionalHandle>(h);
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
bool capture_block_draft(Graph& g, const RoundPass& r, const StopCondHandles& h, Nodes* prev) {
  flyx_seq* s = g.s;
  return g.capture_into(g.root, {}, [&] {
    draft_step_range(r.ps, 0, r.ps.p->width);
    stop_decide_block(s->draft_prob, s->draft_margin, s->stop_dev, s->stop_state, h, s->st);
  }, prev);
}

// FLYX_STOP_STEP / FLYX_STOP_STEP_EARLIER: the first checkpoint's steps, then a decision after each checkpoint's: draft
// on to the next (its conditional branch, chained) or stop and name the checkpoint to verify.
bool capture_step_draft(Graph& g, const RoundPass& r, const StopCondHandles& h, Nodes* prev) {
  flyx_seq* s = g.s;
  const flyx_plan* p = r.ps.p;
  const std::vector<int>& cps = p->checkpoints;
  const int M = int(cps.size());
  const bool earlier = p->stop_mode == FLYX_STOP_STEP_EARLIER;
  if (!g.capture_into(g.root, {}, [&] {
        draft_step_range(r.ps, 0, cps[0]);
        stop_decide_step(s->draft_prob, s->draft_margin, s->stop_dev, s->stop_state, 0, cps[0], h, earlier, s->st);
      }, prev))
    return false;
  for (int j = 1; j < M; ++j) {
    const int w0 = cps[size_t(j - 1)], w1 = cps[size_t(j)];
    cudaGraphNode_t node = nullptr;
    if (!g.add_if(h.draft[j], *prev, [&] {
          draft_step_range(r.ps, w0, w1);
          stop_decide_step(s->draft_prob, s->draft_margin, s->stop_dev, s->stop_state, j, w1, h, earlier, s->st);
        }, &node))
      return false;
    *prev = {node};
  }
  return true;
}

// The verify branches, after the drafting's last nodes (prev): branch j verifies checkpoint j, the one decided.
bool capture_verify_branches(Graph& g, const RoundPass& r, const StopCondHandles& h, const Nodes& prev) {
  const std::vector<int>& cps = r.ps.p->checkpoints;
  for (size_t j = 0; j < cps.size(); ++j) {
    Pass ps_j = r.ps;
    ps_j.rows = cps[j] + 1;
    ps_j.accept_width = cps[j];
    if (!g.add_if(h.verify[j], prev, [&] {
          forward_target(ps_j, r.prefix);
          copy_ring(g.s, g.s->st);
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
  StopCondHandles h{};
  for (int j = 0; j < M; ++j)
    if (!g.handle(&h.verify[j]) || (j && p->stop_mode != FLYX_STOP_BLOCK && !g.handle(&h.draft[j]))) return false;
  Nodes prev;
  const bool drafted =
      p->stop_mode == FLYX_STOP_BLOCK ? capture_block_draft(g, r, h, &prev) : capture_step_draft(g, r, h, &prev);
  // The fold the round before it left (Pass::fold_ahead), beside the drafting, done before any verify branch.
  if (drafted && r.ps.fold_ahead) {
    Nodes fold_nodes;
    if (!g.capture_into(g.root, {}, [&] { fold_left(s, s->st); }, &fold_nodes)) return false;
    prev.insert(prev.end(), fold_nodes.begin(), fold_nodes.end());
  }
  // Row 0's table rows asked for beside the drafting too, before the branch asks for the decided rows.
  if (drafted && !s->ple_prefetch.empty()) {
    Nodes anchor;
    if (!g.capture_into(g.root, {}, [&] { s->ple_prefetch.ask_anchor(r.ps); }, &anchor)) return false;
    prev.insert(prev.end(), anchor.begin(), anchor.end());
  }
  if (!drafted || !capture_verify_branches(g, r, h, prev)) return false;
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
