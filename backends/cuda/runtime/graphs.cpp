// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The device memory of the round graphs: what an instantiated graph takes at most, by its nodes; the
// room seq_bytes counts for a session's graphs; the session's own graphs and its shares of the batch graphs it is in
// kept inside that room.
#include <cuda.h>

#include <algorithm>
#include <array>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "backends/cuda/backend.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/expert_cache.h"

namespace flyx::cuda {

namespace {

// The bytes a kernel's parameters take (the driver's cuFuncGetParamInfo, from CUDA 12.4; through the runtime, as
// runtime/tiers.cpp takes the driver's functions); -1 where the driver has no answer.  Cached per function pointer:
// a kernel's parameter layout is fixed at compile time, avoiding thousands of driver queries per graph capture.
long long kernel_param_bytes(void* func) {
  thread_local std::unordered_map<void*, long long> tls_cache;
  if (const auto it = tls_cache.find(func); it != tls_cache.end()) return it->second;
  static std::mutex mu;
  static std::unordered_map<void*, long long> cache;
  {
    std::lock_guard<std::mutex> lock(mu);
    if (const auto it = cache.find(func); it != cache.end()) {
      tls_cache.emplace(func, it->second);
      return it->second;
    }
  }
  using ParamInfo = CUresult (*)(CUfunction, size_t, size_t*, size_t*);
  static const ParamInfo info = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPointByVersion("cuFuncGetParamInfo", &p, 12040, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess) {
      cudaGetLastError();
      return ParamInfo(nullptr);
    }
    return reinterpret_cast<ParamInfo>(p);
  }();
  long long bytes = -1;
  cudaFunction_t f = nullptr;
  if (info && cudaGetFuncBySymbol(&f, func) == cudaSuccess) {
    size_t end = 0;
    for (size_t i = 0;; ++i) {
      size_t offset = 0, size = 0;
      if (info(reinterpret_cast<CUfunction>(f), i, &offset, &size) != CUDA_SUCCESS) break;
      end = std::max(end, offset + size);
    }
    bytes = static_cast<long long>(end);
  } else {
    cudaGetLastError();
  }
  {
    std::lock_guard<std::mutex> lock(mu);
    cache.emplace(func, bytes);
  }
  tls_cache.emplace(func, bytes);
  return bytes;
}

// A conditional node's body graphs (the driver's cuGraphNodeGetParams, from CUDA 13.2, through the runtime so
// builds against older CUDA 12/13.0/13.1 headers compile and still query conditional bodies on 13.2+ drivers);
// false where the driver has no answer.
bool conditional_bodies(cudaGraphNode_t node, unsigned* count, cudaGraph_t** graphs) {
  static_assert(std::is_same_v<CUgraph, cudaGraph_t> && std::is_same_v<CUgraphNode, cudaGraphNode_t>);
  using GetParams = CUresult(CUDAAPI*)(CUgraphNode, CUgraphNodeParams*);
  static const GetParams get_params = [] {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
    if (cudaGetDriverEntryPointByVersion("cuGraphNodeGetParams", &p, 13020, cudaEnableDefault, &q) != cudaSuccess ||
        q != cudaDriverEntryPointSuccess) {
      cudaGetLastError();
      return GetParams(nullptr);
    }
    return reinterpret_cast<GetParams>(p);
  }();
  if (!get_params) return false;
  CUgraphNodeParams c{};
  if (get_params(node, &c) != CUDA_SUCCESS || c.type != CU_GRAPH_NODE_TYPE_CONDITIONAL || !c.conditional.phGraph_out)
    return false;
  *count = c.conditional.size;
  *graphs = c.conditional.phGraph_out;
  return true;
}

// A copy node to or from host memory, page-locked or mapped for the device: priced at nothing past the graph's own
// (`cuda_bench graphs`: 100 such copies, to the device, from it, or from mapped memory, take no more than a graph of
// one node), where a copy between device buffers takes GraphPrices::copy.  By the copy's kind, else (cudaMemcpyDefault)
// by where its pointers are; a node the driver says nothing of is priced as a device copy.
bool host_copy(cudaGraphNode_t node) {
  cudaMemcpy3DParms p{};
  if (cudaGraphMemcpyNodeGetParams(node, &p) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (p.kind == cudaMemcpyHostToDevice || p.kind == cudaMemcpyDeviceToHost || p.kind == cudaMemcpyHostToHost)
    return true;
  if (p.kind != cudaMemcpyDefault) return false;
  auto on_host = [](const void* ptr) {
    cudaPointerAttributes a{};
    if (!ptr || cudaPointerGetAttributes(&a, ptr) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return a.type == cudaMemoryTypeHost;
  };
  return on_host(p.srcPtr.ptr) || on_host(p.dstPtr.ptr);
}

}  // namespace

namespace {

// g's nodes into out, each priced by its kind; the graphs a node holds (a conditional node's bodies; a child graph)
// each a graph of its own, kGraphBytes and its
// nodes the same way (cuda_bench graphs: a body of 400 kernels takes 128 KiB more than a chain of 400).
void add_nodes(cudaGraph_t g, const GraphPrices& price, GraphSize& out) {
  size_t n = 0;
  CK(cudaGraphGetNodes(g, nullptr, &n));
  std::vector<cudaGraphNode_t> nodes(n);
  CK(cudaGraphGetNodes(g, nodes.data(), &n));
  out.bytes += kGraphBytes;
  // forks: each node's edges out past its first (programmatic ones among them: their data asked for too, which the
  // driver otherwise refuses to leave out)
  size_t n_edges = 0;
#if CUDART_VERSION >= 13000
  CK(cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &n_edges));
#else
  CK(cudaGraphGetEdges_v2(g, nullptr, nullptr, nullptr, &n_edges));
#endif
  if (n_edges > 0) {
    std::vector<cudaGraphNode_t> from(n_edges), to(n_edges);
    std::vector<cudaGraphEdgeData> data(n_edges);
#if CUDART_VERSION >= 13000
    CK(cudaGraphGetEdges(g, from.data(), to.data(), data.data(), &n_edges));
#else
    CK(cudaGraphGetEdges_v2(g, from.data(), to.data(), data.data(), &n_edges));
#endif
    from.resize(n_edges);
    std::sort(from.begin(), from.end());
    size_t forks = 0;
    for (size_t i = 1; i < from.size(); ++i) forks += from[i] == from[i - 1];
    if (forks) out.bytes += kGraphForkBytes + (forks - 1) * kGraphForkMoreBytes;
    out.forks += forks;
  }
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type{};
    CK(cudaGraphNodeGetType(node, &type));
    if (type == cudaGraphNodeTypeKernel) {
      cudaKernelNodeParams p{};
      CK(cudaGraphKernelNodeGetParams(node, &p));
      const long long known = kernel_param_bytes(p.func);
      const size_t params = known < 0 ? kGraphParamBytes : size_t(known);  // unknown: priced as at the bound
      ++out.kernels;
      out.params_unknown += known < 0 ? 1 : 0;
      out.params_most = std::max(out.params_most, known < 0 ? 0 : params);
      out.bytes += price.kernel + kGraphParamCost * (params > kGraphParamBytes ? params - kGraphParamBytes : 0);
    } else if (type == cudaGraphNodeTypeMemcpy) {
      ++out.copies;
      if (host_copy(node)) ++out.host_copies;
      else out.bytes += price.copy;
    } else if (type == cudaGraphNodeTypeMemset) {
      ++out.sets;
      out.bytes += kGraphSetBytes;
    } else {
      ++out.others;
      out.bytes += kGraphOtherBytes;
      if (type == cudaGraphNodeTypeConditional) {
        unsigned body_count = 0;
        cudaGraph_t* bodies = nullptr;
        if (!conditional_bodies(node, &body_count, &bodies)) {
          ++out.bodies_unknown;  // priced as its node alone
          continue;
        }
        for (unsigned b = 0; b < body_count; ++b) {
          ++out.bodies;
          add_nodes(bodies[b], price, out);
        }
      } else if (type == cudaGraphNodeTypeGraph) {
        cudaGraph_t child = nullptr;
        CK(cudaGraphChildGraphNodeGetGraph(node, &child));
        ++out.bodies;
        add_nodes(child, price, out);
      }
    }
  }
}

}  // namespace

GraphSize graph_size(cudaGraph_t g, const GraphPrices& price) {
  GraphSize out;
  add_nodes(g, price, out);
  return out;
}

void load_graph_kernels(cudaGraph_t g) {
  static std::mutex mu;
  static std::unordered_set<void*> loaded;  // a module loads once a process: each kernel asked once
  size_t n = 0;
  if (cudaGraphGetNodes(g, nullptr, &n) != cudaSuccess || !n) {
    cudaGetLastError();
    return;
  }
  std::vector<cudaGraphNode_t> nodes(n);
  if (cudaGraphGetNodes(g, nodes.data(), &n) != cudaSuccess) {
    cudaGetLastError();
    return;
  }
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type{};
    if (cudaGraphNodeGetType(node, &type) != cudaSuccess) continue;
    if (type == cudaGraphNodeTypeKernel) {
      cudaKernelNodeParams p{};
      if (cudaGraphKernelNodeGetParams(node, &p) != cudaSuccess || !p.func) continue;
      {
        std::lock_guard<std::mutex> lock(mu);
        if (!loaded.insert(p.func).second) continue;
      }
      // Its attributes come from its module: asking loads it (CUDA's lazy loading), and runs nothing.
      cudaFuncAttributes attributes{};
      if (cudaFuncGetAttributes(&attributes, p.func) != cudaSuccess) cudaGetLastError();
    } else if (type == cudaGraphNodeTypeConditional) {
      unsigned count = 0;
      cudaGraph_t* bodies = nullptr;
      if (conditional_bodies(node, &count, &bodies))
        for (unsigned b = 0; b < count; ++b) load_graph_kernels(bodies[b]);
    } else if (type == cudaGraphNodeTypeGraph) {
      cudaGraph_t child = nullptr;
      if (cudaGraphChildGraphNodeGetGraph(node, &child) == cudaSuccess) load_graph_kernels(child);
    }
  }
  cudaGetLastError();
}

void plan_lowered(flyx_bmodel* m, const flyx_plan* p) {
  PlanGraph g;
  for (size_t i = 0; i < p->nodes.size(); ++i)
    if (p->nodes[i].kind == FLYX_NODE_DRAFT && is_a<MtpBlock>(p->block[i]))
      g.mtp_steps += std::max(0, p->nodes[i].arg0);
  std::lock_guard<std::mutex> lock(m->graph_mu);
  m->round_graphs[p] = g;
  // Graph captures are invalidated via opened_epoch on layout changes.
}

namespace {

size_t count_gatherable_moe(const flyx_bmodel* m) {
  size_t n = 0;
  for (const Block& blk : m->blocks) {
    const auto* moe = std::get_if<MoeBlock>(&blk);
    if (!moe || moe->paged_groups.empty() || moe->paged_all_resident || moe->act.bias || moe->down_b || moe->lora)
      continue;
    ++n;
  }
  return n;
}

size_t count_gathered_moe(const flyx_bmodel* m, const flyx_plan* p) {
  const bool multi = p && p->width > 0;
  size_t n = 0;
  for (const Block& blk : m->blocks) {
    const auto* moe = std::get_if<MoeBlock>(&blk);
    if (!moe || moe->paged_groups.empty() || moe->paged_all_resident || moe->act.bias || moe->down_b || moe->lora)
      continue;
    if (multi ? moe->paged_gather_multi : moe->paged_gather_r1) ++n;
  }
  return n;
}

void record_plan_count(const flyx_bmodel* m, const flyx_plan* p, PlanGraph& g, size_t bytes, uint64_t flips,
                       bool one_way, size_t extra_segs, size_t extra_fork_segs, size_t forks) {
  g.bytes = bytes;
  g.gathered_at_count = count_gathered_moe(m, p);
  const paged::ExpertCacheBlocks cached = paged::expert_cache_blocks(m, /*live_only=*/true, g.mtp_steps);
  g.cached_at_count = cached.blocks;
  g.split_at_count = cached.split;
  g.side_at_count = cached.side;
  g.extra_segs_at_count = extra_segs;
  g.extra_fork_segs_at_count = extra_fork_segs;
  g.forks_at_count = std::max(forks, extra_fork_segs > 0 ? extra_fork_segs + 1 : size_t(0));
  g.counted = true;
  g.one_way = one_way;
  g.gather_flips = flips;
}

}  // namespace

void plan_counted(flyx_bmodel* m, const flyx_plan* p, size_t bytes, uint64_t flips, bool one_way,
                  size_t extra_segs, size_t extra_fork_segs, size_t forks) {
  std::lock_guard<std::mutex> lock(m->graph_mu);
  const auto it = m->round_graphs.find(p);
  if (it == m->round_graphs.end()) return;
  PlanGraph& g = it->second;
  if (g.counted && g.gather_flips >= flips && (one_way || !g.one_way)) return;
  record_plan_count(m, p, g, bytes, flips, one_way, extra_segs, extra_fork_segs, forks);
}

void plan_ran(flyx_bmodel* m, const flyx_plan* p) {
  std::lock_guard<std::mutex> lock(m->graph_mu);
  if (const auto it = m->round_graphs.find(p); it != m->round_graphs.end()) ++it->second.rounds;
}

void forget_graphs(flyx_bmodel* m, const flyx_plan* p) {
  std::lock_guard<std::mutex> lock(m->graph_mu);
  m->round_graphs.erase(p);
}

namespace {

// The round plans no session captured yet, sized: a round of each (round_graph_size's) captured on a session of its
// own (every position on the GPU and read exactly), not instantiated, nothing run.  graph_mu held.  Only seq_size asks
// for it (the load's rounds count every plan the engine runs; a plan lowered past them, or a load that ran none, comes
// here); the session runs no batch, so it goes without seq_free's look at the batch graphs.  Its device arena is one
// piece of physical memory under all its addresses (seq_new_capture): a capture reads no memory, and its nodes are
// those of a session laid out the same, so the count needs no room the planner has not given yet.  A plan whose
// count was captured before a gather flag last changed (flyx_bmodel::gather_flips) is sized again with them.
void count_round_graphs(flyx_bmodel* m) {
  // Read ahead of the counting sequence's build and of the captures, which both read the gather flags (the build
  // sizes its gather rows by them): a publish that changes a flag beside either leaves these counts behind it.
  const uint64_t flips = m->gather_flips.load(std::memory_order_acquire);
  const auto current = [&](const PlanGraph& g) { return g.counted && !g.one_way && g.gather_flips == flips; };
  bool all = true;
  for (const auto& [plan, g] : m->round_graphs) all = all && current(g);
  if (all) return;
  flyx_seq* s = nullptr;
  if (const int rc = seq_new_capture(m, kGraphCountCtx, &s); rc != 0) {
    const auto why = "sizing the round graphs: " + g_error;
    if (rc == FLYX_ERR_OOM) throw OutOfDeviceMemory(why);
    throw std::runtime_error(why);
  }
  const std::unique_ptr<flyx_seq> scratch(s);
  for (auto& [plan, g] : m->round_graphs)
    if (!current(g)) {
      const GraphSize sz = round_graph_size(const_cast<flyx_plan*>(plan), s);
      record_plan_count(m, plan, g, sz.bytes, flips, false, sz.extra_graph_segs, sz.extra_fork_segs, sz.forks);
    }
}

// Before the first pack there are no expert planes to capture. Estimate uncounted graphs from program
// size for the initial placement only. This is a heuristic (on Qwen4 NVFP4 + DFlash2, 1351-1810 kernels,
// 241 forks and 42 copies for >=244 nodes). Never cache it as a count. The first post-pack seq_size
// captures the real graphs, and load checks the committed session budget again with those counts.
constexpr size_t kPendingNodeKernels = 16, kPendingNodeForks = 2, kPendingNodeCopies = 1, kPendingGraphOthers = 4;

bool experts_pending(const flyx_bmodel* m) { return m->skeleton != nullptr; }

size_t pending_round_graph_bytes(const flyx_bmodel* m, const flyx_plan* p, const PlanGraph& g) {
  const GraphPrices price = m->graph_prices.kernel ? m->graph_prices : graph_prices(0);
  size_t nodes = p->nodes.size() + size_t(std::max(0, g.mtp_steps)), drafting = 0;
  bool drafter_layers = false;
  std::vector<char> run(m->blocks.size(), 0);
  for (size_t i = 0; i < p->nodes.size(); ++i) {
    const flyx_node& n = p->nodes[i];
    if (n.block >= 0 && size_t(n.block) < run.size()) run[size_t(n.block)] = 1;
    if (n.kind != FLYX_NODE_DRAFT) continue;
    ++drafting;
    drafter_layers = drafter_layers || !is_a<MtpBlock>(p->block[i]);
  }
  if (drafter_layers) nodes += size_t(std::count(run.begin(), run.end(), char(0)));
  nodes = std::max<size_t>(nodes, 1);
  const size_t graph = kGraphBytes + kGraphForkBytes + nodes * (kPendingNodeKernels * price.kernel +
                                                                kPendingNodeForks * kGraphForkMoreBytes +
                                                                kPendingNodeCopies * price.copy) +
                       (kPendingGraphOthers + drafting) * kGraphOtherBytes + drafting * kGraphBytes;
  return graph * (p->adaptive() ? std::max<size_t>(1, p->checkpoints.size()) : 1);
}

bool model_supports_batch_graphs(const flyx_bmodel* m) {
  // Static model blockers matching launch_batch() (batch_rounds.cpp): a model with what only a stack of a shared
  // round runs (needs_stack) shares rounds on its stack alone (BatchRounds::stack, decided at open). Dynamic
  // residency flags (paged_any_cpu_decode / paged_any_pageable_decode / paged_streamed_dense_decode /
  // paged_any_cpu_dense_decode) can flip on relayout and are not checked here so seq_size never under-reserves if a
  // later plan enables batch graphs.
  return m->batch && (m->batch->stack || !needs_stack(m));
}

bool plan_batch_eligible(const flyx_bmodel* m, const flyx_plan* p) {
  // launch_batch() runs tree and adaptive rounds alone, and batches n >= 2 sequences (each >= 1 row) within
  // FLYX_MAX_ROWS total rows, so any plan of FLYX_MAX_ROWS or more rows can never join a batch graph. A stack's
  // shared round takes the plans whose target it runs (SharedStack::target, as shares_round asks); without a stack,
  // batch_takes(..., check_residency=false) checks structural target-node eligibility without dynamic residency flags.
  if (!p || p->adaptive() || p->tree || p->width + 1 >= FLYX_MAX_ROWS) return false;
  if (const SharedStack* stack = m->batch->stack) return stack->target(p);
  return batch_takes(p, /*check_residency=*/false);
}

// Whether the session's rounds may stop on the device: an adaptive plan's graph is then its conditional graph
// (adaptive_graph::can_stop, a PLE store off the device included; auto spill: while no layer is pageable); elsewhere
// the core runs fixed widths in its place (seq_stops_on_device) and the plan holds no graph.
bool may_stop_on_device(const flyx_seq& s) {
  const flyx_bmodel* m = s.m;
  return s.graphs && !s.stop_graph_failed && (s.page_layers.empty() || s.page_spill_auto) &&
         !m->paged_any_pageable_decode && !m->paged_streamed_dense_decode && !m->paged_any_cpu_dense_decode;
}

}  // namespace

int subsuming_drafter(const flyx_seq& s, const flyx_plan* plan) {
  if (!may_stop_on_device(s) || !plan || plan->adaptive() || !plan->has_draft || plan->tree || plan->nodes.empty() ||
      plan->nodes[0].kind != FLYX_NODE_DRAFT)
    return -1;
  const int dblk = plan->nodes[0].block;
  for (const auto& [other, og] : s.m->round_graphs)
    if (og.bytes && other && other->adaptive() && other->has_draft && !other->tree && !other->nodes.empty() &&
        other->nodes[0].kind == FLYX_NODE_DRAFT && other->nodes[0].block == dblk && plan->width <= other->width)
      return dblk;
  return -1;
}

GraphRoom graph_keep_parts(const flyx_seq& s, bool count) {
  auto* m = const_cast<flyx_bmodel*>(s.m);
  if (!m->opt.graphs) return {};
  // What a round takes past its plan's count: other heads, the K/V in tiers, rounds that read low-bit copies.
  size_t kernels = kGraphHeadNodes, others = 0, forks = 0;
  bool window = false;
  for (const KvBuf& b : s.kv) {
    kernels += b.vk ? kTierNodes : 0;
    window = window || b.window > 0;
  }
  if (s.kv_method == FLYX_KV_STRATA) {
    kernels += kStrataNodes * size_t(std::max(0, s.copies));
    // A copy in host memory through the copy ring, a chunk of the scan's splits at a time: past the first chunk
    // another scan and another copy of the positions written since its DMA; each chunk's stage kernel where no DMA
    // copies it (stage_dma=0); and, staged ahead, each chunk's two branches between the stage stream and the
    // attention's (its DMA's to its scan, its scan's to the next DMA into its positions).  Its DMA's copy nodes, from
    // host memory, take nothing (graph_size: host_copy).
    const size_t hosted = size_t(std::clamp(s.copy_host, 0, std::max(0, s.copies)));
    const size_t chunks = size_t(std::max(1, s.copy_chunks_cap));
    kernels += 2 * hosted * (chunks - 1) + (m->opt.stage_dma ? 0 : hosted * chunks);
    if (m->opt.kernels.stage_ahead) forks += 2 * hosted * chunks;
  }
  const size_t gatherable_moe = s.own.gather_rows > 0 ? count_gatherable_moe(m) : 0;
  // QSA blocks: count_round_graphs captures at kGraphCountCtx (device-resident K/V, 1-stage group select).
  // Long-context sessions with split-select add 1 kernel per QSA attention block (for rows <= FLYX_MAX_ROWS);
  // hosted-QSA sessions tile attention at kQsaCacheTile rows and add qsa_flush (+1), qsa_prepare (+4 per tile),
  // and extra tiled attention+combine (+2 per tile past the first) per hosted QSA attention block.
  size_t qsa_blocks = 0, qsa_hosted_blocks = 0;
  for (const Block& blk : m->blocks) {
    const auto* a = std::get_if<AttnBlock>(&blk);
    if (!a || a->index_state < 0) continue;
    ++qsa_blocks;
    if (a->kv >= 0 && size_t(a->kv) < s.kv.size() && s.kv[size_t(a->kv)].qsa_host()) ++qsa_hosted_blocks;
  }
  const size_t page_n = s.page_spill_auto ? 0 : s.page_layers.size();
  if (page_n > 0) {
    kernels += 1 + page_n;  // kv_drain_pageable + extra claim/list/install kernel per pageable layer
    others += page_n;       // cudaLaunchHostFunc node per pageable layer
  }
  std::lock_guard<std::mutex> lock(m->graph_mu);
  // Before the experts open deferred are packed, a plan no session counted is given a provisional estimate, not captured
  // (pending_round_graph_bytes).  Only seq_size counts (count): no sequence of the model exists until the pack.
  const bool pending = count && experts_pending(m);
  if (count && !pending) count_round_graphs(m);
  auto counted_bytes = [&](const flyx_plan* plan, const PlanGraph& g) -> size_t {
    return g.counted ? g.bytes : pending ? pending_round_graph_bytes(m, plan, g) : 0;
  };
  // An adaptive plan's graph is held only where the session's rounds may stop on the device.  Where a drafter's adaptive
  // graph runs a flat plan's rounds (subsuming_drafter), without page_spill_auto or paged dense_weights only the
  // adaptive graph is kept (make_room evicts it if stopping ever stops); with page_spill_auto or paged dense_weights,
  // a later spill can disable on-device stopping and run the subsumed flat plans instead, so reserve the max of the
  // adaptive graph and its subsumed flat plans (never both simultaneously).
  const bool stops_on_device = may_stop_on_device(s);
  const bool envelope_subsumed = s.page_spill_auto || paged::paged_has_dense_weights(m);
  const bool batch_ok = model_supports_batch_graphs(m);
  constexpr size_t kSegForkSurcharge = kGraphForkBytes - kGraphForkMoreBytes;
  size_t room = 0, batch_most = 0, max_seg_solo = 0;
  std::unordered_map<int, size_t> auto_adaptive_room, auto_subsumed_flat_room;
  for (const auto& [plan, g] : m->round_graphs) {
    // Not counted yet (nor pending its pack), a capture that failed, or an adaptive plan that cannot stop on device.
    // A plan priced at its provisional estimate subsumes none: subsuming_drafter reads real counts (og.bytes) alone.
    const size_t bytes = counted_bytes(plan, g);
    if (!bytes || (plan->adaptive() && !stops_on_device)) continue;
    const int dblk_subsumed = subsuming_drafter(s, plan);
    const bool batch_plan = batch_ok && plan_batch_eligible(m, plan);
    if (dblk_subsumed >= 0 && !envelope_subsumed && !batch_plan) continue;
    const size_t steps = window ? size_t(g.mtp_steps) : 0;
    // Reserve headroom for any paged MoE blocks that were not gathering when this plan's graph was counted so
    // mid-session heat shifts flipping more layers onto gather never under-reserve (even before g.bytes recounts).
    const bool plan_can_gather = gatherable_moe > 0 && g.counted && (plan->width == 0 || s.own.gather_rows > 1);
    const size_t ungathered =
        plan_can_gather && gatherable_moe > g.gathered_at_count ? gatherable_moe - g.gathered_at_count : 0;
    const int plan_rows = std::max(1, plan->width + 1);
    const size_t qsa_split_k =
        (s.index_select_scratch_bytes > 0 && plan_rows <= FLYX_MAX_ROWS) ? qsa_blocks : 0;
    const size_t qsa_tiles = size_t((plan_rows + kQsaCacheTile - 1) / kQsaCacheTile);
    const size_t qsa_host_k = qsa_hosted_blocks * (1 + 4 * qsa_tiles + 2 * (qsa_tiles - 1));
    // And for the MoE blocks whose rounds ran no expert cache when it was counted: a later decode plan may give their
    // layers one, or start splitting their cache misses with the CPU.
    const paged::ExpertCacheBlocks cacheable = paged::expert_cache_blocks(m, /*live_only=*/false, g.mtp_steps);
    const auto missing = [&](size_t possible, size_t counted) {
      return g.counted && possible > counted ? possible - counted : size_t(0);
    };
    const size_t uncached = missing(cacheable.blocks, g.cached_at_count);
    const size_t unsplit = missing(cacheable.split, g.split_at_count);
    const size_t inline_splits = missing(cacheable.side, g.side_at_count);
    // Each added visit already pays for its own settlement. Inserting it between two counted visits can
    // also split their batch. At most one extra settlement per insertion and one per gap in the old visits.
    const size_t cache_gaps = g.cached_at_count ? g.cached_at_count - 1 : 0;
    const size_t extra_settles = std::min(uncached, cache_gaps);
    const size_t plan_kernels = kernels + ungathered * 10 + qsa_split_k + qsa_host_k +
                                uncached * paged::kExpertCacheKernels + 2 * extra_settles +
                                unsplit * paged::kExpertCacheSplitKernels;
    const size_t plan_forks =
        forks + ungathered * 3 + uncached * kExpertCacheForks + inline_splits * paged::kExpertCacheSplitForks;
    // a graph's first branch kGraphForkBytes (the plan's count may hold none), each other kGraphForkMoreBytes
    const size_t plan_fork_bytes = plan_forks ? kGraphForkBytes + (plan_forks - 1) * kGraphForkMoreBytes : 0;
    size_t round = 0;
    if (s.page_spill_auto) {
      // Auto mode may instantiate either all-pinned graphs (an adaptive plan's conditional one among them) or fixed
      // plans' pageable graphs (up to s.copies layers); an adaptive plan runs no round while a layer is pageable.
      const size_t ad_branches = plan->adaptive() ? std::max<size_t>(1, plan->checkpoints.size()) : 1;
      const size_t round_pinned = bytes + (ad_branches * plan_kernels + kMtpWindowNodes * steps) * m->graph_prices.kernel +
                                  ad_branches * (others * kGraphOtherBytes + plan_fork_bytes);
      const size_t page_k = s.copies > 0 ? 1 + size_t(s.copies) : 0;
      const size_t page_o = s.copies > 0 ? size_t(s.copies) : 0;
      const size_t round_paged = bytes + (plan_kernels + page_k + kMtpWindowNodes * steps) * m->graph_prices.kernel +
                                 (others + page_o) * kGraphOtherBytes + plan_fork_bytes;
      round = plan->adaptive() ? round_pinned : std::max(round_pinned, round_paged);
    } else {
      // An adaptive plan here stops on the device (may_stop_on_device): its conditional graph's verify branches.
      const size_t branches = plan->adaptive() ? std::max<size_t>(1, plan->checkpoints.size()) : 1;
      round = bytes + (branches * plan_kernels + kMtpWindowNodes * steps) * m->graph_prices.kernel +
              branches * (others * kGraphOtherBytes + plan_fork_bytes);
    }
    const size_t counted_seg =
        g.counted ? (g.extra_segs_at_count * kGraphBytes + g.extra_fork_segs_at_count * kSegForkSurcharge) : 0;
    const size_t base_round = round > counted_seg ? round - counted_seg : 0;
    if (batch_plan) batch_most = std::max(batch_most, base_round);
    if (dblk_subsumed >= 0 && !envelope_subsumed) continue;
    // Invariant single-active-plan segmented envelope for flat plans on models with paged dense_weights: accumulate
    // unsegmented base_round across plans, and take max(room, max_seg_solo) so segmented overhead is reserved once for
    // the largest active segmented plan instead of summed across every lowered flat plan, and stays strictly invariant
    // across K = 0..L even after plan_counted() recounts a segmented plan.
    const size_t max_extra = paged::paged_dense_max_extra_segments(m, plan);
    const size_t total_forks = (g.counted ? g.forks_at_count : (max_extra ? max_extra + 1 : 0)) + plan_forks;
    const size_t max_fork_extra = std::min(max_extra, total_forks > 1 ? total_forks - 1 : 0);
    // A segment boundary ends every cache's pending batch, even when no layer changed placement.
    // At worst every counted visit settles separately. Some gaps are already covered by insertions.
    const size_t segment_settles = max_extra ? cache_gaps - extra_settles : 0;
    const size_t max_seg = max_extra * kGraphBytes + max_fork_extra * kSegForkSurcharge +
                           2 * segment_settles * m->graph_prices.kernel;
    // The pool fixes each layer's capabilities at attach. Changes in CPU placement invalidate the old graph.
    max_seg_solo = std::max(max_seg_solo, base_round + max_seg);
    if (envelope_subsumed && dblk_subsumed >= 0) {
      auto_subsumed_flat_room[dblk_subsumed] += base_round;
    } else if (envelope_subsumed && g.bytes && plan->adaptive() && plan->has_draft && !plan->tree &&
               !plan->nodes.empty() && plan->nodes[0].kind == FLYX_NODE_DRAFT) {
      auto_adaptive_room[plan->nodes[0].block] += base_round;
    } else {
      room += base_round;
    }
  }
  for (const auto& [dblk, adaptive_bytes] : auto_adaptive_room) {
    const auto it = auto_subsumed_flat_room.find(dblk);
    room += std::max(adaptive_bytes, it != auto_subsumed_flat_room.end() ? it->second : size_t(0));
  }
  room = std::max(room, max_seg_solo);
  // And a share of a batch graph beside them (only where the model and at least one lowered plan can run in a batch
  // graph), so that a session going from rounds alone to rounds with another and back keeps both graphs: a batch graph
  // of n sessions' rounds holds fewer nodes than their n rounds alone (each weight's GEMM is one launch for all their
  // rows), so its share is at most the largest batch-eligible flat round's.
  return {room, batch_most};
}

size_t graph_keep(const flyx_seq& s, bool count) { return graph_keep_parts(s, count).total(); }

size_t active_graph_keep(const flyx_seq& s) {
  const GraphRoom parts = graph_keep_parts(s);
  return (s.m->rounds_capture(FLYX_ROUND_GRAPHS_OWN) ? parts.own : 0) +
         (s.m->rounds_capture(FLYX_ROUND_GRAPHS_BATCH) ? parts.batch : 0);
}

GraphRoom graph_room(const flyx_seq& s, bool count) {
  // What the session's graphs may hold, and a kGraphPoolPart-th more that they may not: the driver's pool keeps what
  // the graphs a session gave up held and gives it to later graphs only where they fit.
  const GraphRoom keep = graph_keep_parts(s, count);
  return {keep.own + keep.own / kGraphPoolPart, keep.batch + keep.batch / kGraphPoolPart};
}

namespace {

// Room for `bytes` more in the session's graphs.  A graph no round launches again goes first, its own before a batch
// graph it is in, however lately it ran, once its last launch is read: one captured at an earlier opened_epoch of a
// paged model (gather_gen: paged weights or K/V relayout), before the session's last restart and a publish
// (graph_restarted) or on expert group addresses that moved (expert_base_epoch), which the runner drops at its next
// lookup.  Then the graph it ran least lately, its own or a batch graph it is in alike (both by its own rounds' seq_no:
// a batch graph a session left behind for rounds alone gives way to them however few batches run since), once that
// launch was read (finished: what the graph holds is the driver's pool's again at once, for the next graph) and it ran
// the graph in none of its last kGraphRecent rounds (0: made ahead, launched by none yet: at once).  B: the model's,
// its lock held.  False: no room.
bool make_room(flyx_seq* s, size_t bytes, size_t room, BatchRounds* B) {
  const uint64_t ggen = s->m->paged ? s->m->opened_epoch.load(std::memory_order_relaxed) : 0;
  const uint64_t bepoch = s->m->expert_base_epoch.load(std::memory_order_relaxed);
  auto stale_own = [&](const flyx_seq::RoundGraph& g) {
    return g.gather_gen != ggen || graph_restarted(s, g.restart_gen, g.layout_gen) ||
           (g.expert_base_epoch && g.expert_base_epoch != bepoch);
  };
  auto idle = [&](unsigned long long ran) {
    return ran == 0 || (ran <= s->read_no && ran + kGraphRecent <= s->seq_no);
  };
  bool synced = false;
  while (s->graph_held + bytes > room) {
    // Reclaim finished graphs from superseded epochs immediately without waiting kGraphRecent rounds: they can
    // never be launched again (runner.cpp discards them on lookup).
    auto stale = s->graph.end();
    for (auto g = s->graph.begin(); g != s->graph.end(); ++g)
      if (g->second.used <= s->read_no && stale_own(g->second)) {
        stale = g;
        break;
      }
    if (stale != s->graph.end()) {
      flyx_seq::RoundGraph g = std::move(stale->second);
      s->graph_held -= g.bytes;
      s->graph.erase(stale);
      CK(g.destroy_checked());
      continue;
    }
    if (B) {
      auto stale_batch = B->graphs.end();
      for (auto g = B->graphs.begin(); g != B->graphs.end() && stale_batch == B->graphs.end(); ++g)
        for (int j = 0; j < g->first.n; ++j)
          if (g->first.seqs[j].seq == uintptr_t(s) && g->second.ran[j] <= s->read_no &&
              (g->second.gather_gen != ggen || graph_restarted(s, g->second.restart_gen[j], g->second.layout_gen) ||
               (g->second.expert_base_epoch && g->second.expert_base_epoch != bepoch))) {
            stale_batch = g;
            break;
          }
      if (stale_batch != B->graphs.end()) {
        drop_batch_graph(*B, stale_batch, &synced);
        continue;
      }
    }
    unsigned long long oldest = ~0ull;
    auto own = s->graph.end();
    for (auto g = s->graph.begin(); g != s->graph.end(); ++g)
      if (idle(g->second.used) && g->second.used < oldest) own = g, oldest = g->second.used;
    bool shared = false;
    BatchGraphs::iterator batch;
    if (B)
      for (auto g = B->graphs.begin(); g != B->graphs.end(); ++g)
        for (int j = 0; j < g->first.n; ++j)
          if (g->first.seqs[j].seq == uintptr_t(s) && idle(g->second.ran[j]) && g->second.ran[j] < oldest)
            shared = true, batch = g, oldest = g->second.ran[j];
    if (shared) {
      drop_batch_graph(*B, batch, &synced);
    } else if (own != s->graph.end()) {
      flyx_seq::RoundGraph g = std::move(own->second);
      s->graph_held -= g.bytes;
      s->graph.erase(own);
      CK(g.destroy_checked());
    } else {
      return false;
    }
  }
  return true;
}

// A failed capture can try again when enough of the protected graphs could have aged out.
// This only schedules an attempt. make_room rechecks the last use and completion of every launch.
unsigned long long retry_round(const flyx_seq& s, size_t bytes, size_t room, const BatchRounds* batches) {
  if (bytes > room) return s.seq_no + kGraphRecent;
  std::array<size_t, kGraphRecent> released{};
  const auto count = [&](unsigned long long used, size_t held) {
    const auto expires = used + kGraphRecent;
    const auto wait = expires > s.seq_no ? expires - s.seq_no : 1;
    if (wait < kGraphRecent) released[wait] += held;
  };
  for (const auto& [key, graph] : s.graph) count(graph.used, graph.bytes);
  if (batches)
    for (const auto& [key, graph] : batches->graphs)
      for (int j = 0; j < key.n; ++j)
        if (key.seqs[j].seq == uintptr_t(&s)) count(graph.ran[j], graph.share);
  const size_t held = s.graph_held;
  size_t available = room - bytes;
  for (unsigned long long wait = 1; wait < kGraphRecent; ++wait) {
    available += released[wait];
    if (available >= held) return s.seq_no + wait;
  }
  return s.seq_no + kGraphRecent;
}

}  // namespace

bool make_graph_room(flyx_seq* s, size_t bytes) {
  if (s->graph_held + bytes <= active_graph_keep(*s)) return true;
  BatchRounds* B = s->m->batch.get();
  std::unique_lock<std::mutex> lock;
  if (B) lock = std::unique_lock<std::mutex>(B->mu);
  const size_t room = active_graph_keep(*s);
  if (make_room(s, bytes, room, B)) return true;
  s->graph_retry = retry_round(*s, bytes, room, B);
  return false;
}

void drop_round_graphs(flyx_bmodel* m, uint32_t kinds) {
  if ((kinds & FLYX_ROUND_GRAPHS_BATCH) && m->batch) {
    BatchRounds& B = *m->batch;
    std::lock_guard<std::mutex> lock(B.mu);
    bool synced = false;
    for (auto it = B.graphs.begin(); it != B.graphs.end();) it = drop_batch_graph(B, it, &synced);
  }
  if (kinds & FLYX_ROUND_GRAPHS_OWN) {
    std::lock_guard<std::mutex> lock(m->active_seqs_mu);
    for (flyx_seq* s : m->active_seqs) {
      if (s->graph.empty()) continue;
      CK(cudaStreamSynchronize(s->st));
      // Each graph leaves the map before its destroy, as drop_batch_graph's: one that throws destroys none twice.
      while (!s->graph.empty()) {
        const auto it = s->graph.begin();
        flyx_seq::RoundGraph g = std::move(it->second);
        s->graph_held -= g.bytes;
        s->graph.erase(it);
        CK(g.destroy_checked());
      }
    }
  }
}

BatchGraphs::iterator drop_batch_graph(BatchRounds& B, BatchGraphs::iterator it, bool* synced, bool quiet) {
  // An error throws; where the caller cannot throw (seq_free, quiet) it is let go, as the driver leaves it.
  auto check = [&](cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    cudaGetLastError();
    if (!quiet) ck(e, what);
  };
  if (!*synced) check(cudaStreamSynchronize(B.st), "cudaStreamSynchronize(B.st)");  // no launch of it in flight
  *synced = true;
  const cudaGraphExec_t exec = it->second.exec;
  for (int i = 0; i < it->first.n; ++i)
    reinterpret_cast<flyx_seq*>(it->first.seqs[i].seq)->graph_held -= it->second.share;
  it = B.graphs.erase(it);
  check(cudaGraphExecDestroy(exec), "cudaGraphExecDestroy(exec)");
  return it;
}

bool make_batch_room(BatchRounds& B, flyx_seq* const* seqs, int n, size_t share) {
  for (int i = 0; i < n; ++i)
    if (!make_room(seqs[i], share, active_graph_keep(*seqs[i]), &B)) return false;
  return true;
}

int graph_stats(flyx_seq* s, flyx_graph_stats* out) {
  if (!s) return no_sequence("graph_stats");
  try {
    *out = s->graph_stats;
    out->held = s->graph_held;
    out->room = graph_room(*s).total();
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

}  // namespace flyx::cuda
