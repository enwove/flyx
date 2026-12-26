// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The round graphs' room seq_size leases while a skeleton load's experts wait to be packed
// (flyx_bmodel::skeleton), on the host alone (no device, no model):
//   pending:  graph_room(count) prices a plan no session counted at its ceiling (graphs.cpp pending_round_graph_bytes),
//             never at nothing, and asks no capture (a capture-only sequence is refused then, which the count would
//             report as "sizing the round graphs"); the plan stays uncounted: the first count after the pack is real.
//   reused:   a plan counted already is priced at its count, not the ceiling.
//   prices:   before the device's prices are known (zero), the ceiling takes sm_8x's, the larger.
//   shapes:   the ceiling grows with MTP steps, a drafter's own layers (the model's blocks no node runs), each drafting
//             node's body and other node, and an adaptive plan's checkpoints.
//   packed:   with the experts packed, the counted path alone (the first launch's count, plan_counted), as before.
//   flipped:  a count made before a decode publish changed a gather flag (flyx_bmodel::gather_flips) keeps its bytes
//             in the room until the plan's next count takes its place; a count made since stays.  A capture begun
//             before the flip and counted after it (a prewarm's, beside the publish) is a count made before it.
//   cached:   a count made while a layer's decode rounds ran no expert cache keeps room for the cache's kernels (its plan
//             and fill ahead of each MoE block's GEMMs, and a latent block's fork, its copies beside its projections) a
//             later decode plan may give the layer, as long as that count stays: on a model whose gather flags do not
//             change, the count made at load, before any decode plan.  No room for a layer no plan can give one: the
//             options leave it fewer than top-k slots, or the last decode plan left its cold experts to other reads
//             than the GPU's of pinned memory.
//   subsumed: a drafter's chain no wider than its counted adaptive plan runs in that plan's graph (subsuming_drafter,
//             which the prewarm skips too) and holds no room of its own; a wider chain and another drafter's do, and
//             every chain does where the session's rounds may not stop on the device (no adaptive graph then).
//   refusals: every sequence (capture-only too) is refused while the experts wait.
#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>

#include "backends/cuda/backend.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/paged_weights_state.h"

using namespace flyx::cuda;

namespace {

void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(g_error.empty() ? std::string(what) : std::string(what) + ": " + g_error);
}

constexpr size_t kNodeKernels = 16, kNodeForks = 2, kNodeCopies = 1, kGraphOthers = 4;  // graphs.cpp's

// The ceiling of a plan of `nodes` weighted nodes, `drafting` of them drafting, `flats` graphs, at `price`.
size_t ceiling(const GraphPrices& price, size_t nodes, size_t drafting = 0, size_t flats = 1) {
  return flats * (kGraphBytes + kGraphForkBytes +
                  nodes * (kNodeKernels * price.kernel + kNodeForks * kGraphForkMoreBytes + kNodeCopies * price.copy) +
                  (kGraphOthers + drafting) * kGraphOtherBytes + drafting * kGraphBytes);
}

void make_round(flyx_plan& p, flyx_bmodel* m, int run_nodes) {
  p.m = m;
  p.phase = FLYX_PHASE_ROUND;
  for (int i = 0; i < run_nodes; ++i) {
    p.nodes.push_back(flyx_node{FLYX_NODE_RUN, i, 0, 0});
    p.block.push_back(nullptr);
    p.impl.push_back(nullptr);
  }
}

void make_dry(flyx_seq& s, flyx_bmodel* m) {
  s.dry = true;
  s.m = m;
}

void make_skeleton(flyx_bmodel& m) { m.skeleton.reset(new SkeletonData()); }  // bind_skeleton's, before the pack

bool counted(flyx_bmodel& m, const flyx_plan* p) {
  std::lock_guard<std::mutex> lock(m.graph_mu);
  const auto it = m.round_graphs.find(p);
  return it != m.round_graphs.end() && it->second.counted;
}

size_t count_of(flyx_bmodel& m, const flyx_plan* p) {
  std::lock_guard<std::mutex> lock(m.graph_mu);
  const auto it = m.round_graphs.find(p);
  return it != m.round_graphs.end() && it->second.counted ? it->second.bytes : 0;
}

void pending_and_packed() {
  BackendOptions options;
  options.graphs = true;
  flyx_bmodel m(options);
  m.graph_prices = graph_prices(120);
  make_skeleton(m);  // the experts wait for the plan
  flyx_plan round{};
  make_round(round, &m, 10);
  plan_lowered(&m, &round);
  flyx_seq s;
  make_dry(s, &m);
  const size_t heads = kGraphHeadNodes * m.graph_prices.kernel;
  g_error.clear();
  const size_t keep = graph_keep(s, true);  // a capture would throw "sizing the round graphs: seq_new: publish ..."
  require(keep == ceiling(m.graph_prices, 10) + heads, "pending: the plan at its ceiling and the other heads");
  const GraphRoom room = graph_room(s, true), parts = graph_keep_parts(s, true);
  require(parts.total() == keep && room.own == parts.own + parts.own / kGraphPoolPart &&
              room.batch == parts.batch + parts.batch / kGraphPoolPart,
          "pending: the pool's part beside each part");
  require(!counted(m, &round), "pending: the plan is not counted by its ceiling");
  require(graph_keep(s, false) == 0, "pending: a live session's room holds counts alone");

  // A plan counted already keeps its count.
  flyx_plan other{};
  make_round(other, &m, 3);
  plan_lowered(&m, &other);
  plan_counted(&m, &other, size_t(1) << 20, m.gather_flips.load());
  require(graph_keep(s, true) == keep + (size_t(1) << 20) + heads, "pending: a counted plan at its count");

  // The experts packed (materialize_from_disk frees the skeleton), the plan counted by its first launch: the count alone.
  m.skeleton.reset();
  plan_counted(&m, &round, size_t(3) << 20, m.gather_flips.load());
  require(counted(m, &round), "packed: the first launch counts the plan");
  require(graph_keep(s, true) == (size_t(3) << 20) + (size_t(1) << 20) + 2 * heads,
          "packed: both plans at their counts, no ceiling");
  forget_graphs(&m, &round);
  forget_graphs(&m, &other);
}

void flipped() {
  BackendOptions options;
  options.graphs = true;
  flyx_bmodel m(options);
  m.graph_prices = graph_prices(120);
  flyx_plan round{}, late{};
  make_round(round, &m, 10);
  make_round(late, &m, 3);
  plan_lowered(&m, &round);
  flyx_seq s;
  make_dry(s, &m);
  const size_t heads = kGraphHeadNodes * m.graph_prices.kernel;
  const size_t first = size_t(1) << 20, next = size_t(2) << 20;
  const uint64_t before = m.gather_flips.load();  // what a capture begun now reads
  plan_counted(&m, &round, first, before);
  plan_counted(&m, &round, next, before);
  require(count_of(m, &round) == first, "flipped: a count of the gather flags as they are stays");
  m.gather_flips.fetch_add(1);  // a decode publish changed a gather flag (update_paged_gather_flags)
  const uint64_t since = m.gather_flips.load();
  require(count_of(m, &round) == first && graph_keep(s, false) == first + heads,
          "flipped: a count behind keeps its bytes in the room");
  plan_counted(&m, &round, next, since);
  require(count_of(m, &round) == next && graph_keep(s, false) == next + heads,
          "flipped: the plan's next count takes its place");
  plan_counted(&m, &round, size_t(3) << 20, since);
  require(count_of(m, &round) == next, "flipped: a count made since the flip stays");
  // A capture the publish changed a flag beside: begun before the flip, counted after it.
  plan_counted(&m, &round, first, before);
  require(count_of(m, &round) == next, "flipped: a capture begun before the flip takes no later count's place");
  plan_lowered(&m, &late);
  plan_counted(&m, &late, first, before);
  require(count_of(m, &late) == first, "flipped: a plan with no count takes a capture begun before the flip");
  plan_counted(&m, &late, next, since);
  require(count_of(m, &late) == next, "flipped: where it is the plan's only count, the next capture's replaces it");
  forget_graphs(&m, &round);
  forget_graphs(&m, &late);
}

void ceiling_shapes() {
  BackendOptions options;
  options.graphs = true;
  // Before the device's prices are known: sm_8x's.
  {
    flyx_bmodel m(options);
    make_skeleton(m);
    flyx_plan round{};
    make_round(round, &m, 4);
    plan_lowered(&m, &round);
    flyx_seq s;
    make_dry(s, &m);
    require(graph_keep(s, true) == ceiling(graph_prices(0), 4), "unknown prices: the ceiling at sm_8x's");
    require(ceiling(graph_prices(0), 4) > ceiling(graph_prices(120), 4), "sm_8x's ceiling is the larger");
    forget_graphs(&m, &round);
  }
  flyx_bmodel m(options);
  m.graph_prices = graph_prices(120);
  make_skeleton(m);
  m.blocks.resize(8);  // blocks 0..3 run by the plans, 4 the drafter, 5..7 its layers (or another's)
  flyx_seq s;
  make_dry(s, &m);
  const size_t heads = kGraphHeadNodes * m.graph_prices.kernel;
  // MTP: each step once more (plan_lowered's mtp_steps); the MTP block is no drafter of its own layers.
  {
    m.blocks[4].emplace<MtpBlock>();
    flyx_plan round{};
    make_round(round, &m, 4);
    round.nodes.push_back(flyx_node{FLYX_NODE_DRAFT, 4, 3, 0});
    round.block.push_back(&m.blocks[4]);
    round.impl.push_back(nullptr);
    plan_lowered(&m, &round);
    require(graph_keep(s, true) == ceiling(m.graph_prices, 5 + 3, 1) + heads, "MTP: five nodes and three steps");
    forget_graphs(&m, &round);
  }
  // A drafter of its own layers: the model's blocks no node runs (5, 6, 7) besides the plan's nodes.
  {
    m.blocks[4].emplace<DFlashBlock>();
    flyx_plan round{};
    make_round(round, &m, 4);
    round.nodes.push_back(flyx_node{FLYX_NODE_DRAFT, 4, 7, 0});
    round.block.push_back(&m.blocks[4]);
    round.impl.push_back(nullptr);
    plan_lowered(&m, &round);
    require(graph_keep(s, true) == ceiling(m.graph_prices, 5 + 3, 1) + heads, "drafter: its layers' blocks");
    // Adaptive: a flat graph at each checkpoint (the room's own adaptive branches add their heads).
    round.checkpoints = {1, 3, 7};
    const size_t adaptive = graph_keep(s, true);
    require(adaptive == ceiling(m.graph_prices, 5 + 3, 1, 3) + 3 * heads, "adaptive: a graph a checkpoint");
    forget_graphs(&m, &round);
  }
}

// Three expert layers of 8 experts, 2 a token, 1 MiB each, a MoE block each (1, 2, 3): the first two take the cache
// (the second's block a latent one), the third's experts sit two to an object (no one-for-one exchange); a fourth layer
// whose experts have no cache tables (block 4).
void cache_model(flyx_bmodel& m) {
  static uint8_t page;  // an address the host never reads
  static const uint8_t* const bases[1] = {&page};
  m.blocks.resize(5);
  for (int b = 1; b <= 4; ++b) {
    auto& moe = m.blocks[size_t(b)].emplace<MoeBlock>();
    moe.paged_group_bases_dev = bases;
    moe.paged_group_experts = b == 3 ? 2 : 1;
    moe.latent = b == 2 ? 32 : 0;
    for (ExpertMat* w : {&moe.gate_up, &moe.down}) {
      w->blk.data = &page;
      w->blk.q8 = true;
    }
  }
  m.paged_weights.reset(new paged::PagedWeightsState);
  paged::PagedWeightsState& st = *m.paged_weights;
  paged::ExpertCacheState& cache = st.expert_cache;
  static ExpertCacheHead head;
  st.expert_layers.resize(4);
  cache.layers.resize(4);
  for (size_t li = 0; li < 4; ++li) {
    st.expert_layers[li].moe_blocks = {int(li) + 1};
    st.expert_layers[li].n_experts = 8;
    st.expert_layers[li].top_k = 2;
    if (li < 3) cache.layers[li].tables.head = &head;
    cache.layers[li].tables.bytes = size_t(1) << 20;
  }
}

void cached() {
  BackendOptions options;
  options.graphs = true;
  flyx_bmodel m(options);
  m.graph_prices = graph_prices(120);
  cache_model(m);
  paged::ExpertCacheState& cache = m.paged_weights->expert_cache;
  const paged::ExpertCacheBlocks cacheable = paged::expert_cache_blocks(&m, false, 0);
  const paged::ExpertCacheBlocks live = paged::expert_cache_blocks(&m, true, 0);
  require(cacheable.blocks == 2 && cacheable.beside == 1 && live.blocks == 0 && live.beside == 0,
          "cached: the blocks of the layers that take the cache");
  // The second layer an MTP's: its latent block launches once a draft step.
  const int physical = m.paged_weights->expert_layers[1].physical_layer;
  m.paged_weights->expert_layers[1].physical_layer = 1;
  m.paged_weights->drafter_expert_layer = 1;
  const paged::ExpertCacheBlocks drafting = paged::expert_cache_blocks(&m, false, 3);
  require(drafting.blocks == 1 + 3 && drafting.beside == 3, "cached: an MTP's block once a draft step");
  m.paged_weights->drafter_expert_layer = -1;
  m.paged_weights->expert_layers[1].physical_layer = physical;
  flyx_plan round{};
  make_round(round, &m, 10);
  plan_lowered(&m, &round);
  flyx_seq s;
  make_dry(s, &m);
  const size_t heads = kGraphHeadNodes * m.graph_prices.kernel;
  const size_t per_block = paged::kExpertCacheKernels * m.graph_prices.kernel;
  const size_t first = size_t(1) << 20, next = size_t(2) << 20;
  plan_counted(&m, &round, first, m.gather_flips.load());  // the load's count, before a decode plan gives a cache
  // the latent block's branches (the plan's count holds no other) and its copies' second launch
  const size_t fork = kGraphForkBytes + (kExpertCacheBesideForks - 1) * kGraphForkMoreBytes +
                      kExpertCacheBesideKernels * m.graph_prices.kernel;
  require(graph_keep(s, false) == first + heads + 2 * per_block + fork,
          "cached: a count without the cache, room for it");
  // A decode plan gives the first layer its cache; no gather flag changes: the load's count stays, and so does the room.
  cache.layers[0].live = true;
  cache.live_layers = 1;
  plan_counted(&m, &round, next, m.gather_flips.load());
  require(count_of(m, &round) == first && graph_keep(s, false) == first + heads + 2 * per_block + fork,
          "cached: the count made without the cache stays, and the room beside it");
  // A count made with that layer's cache holds its kernels: room for the other layer's alone.
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &round, next, m.gather_flips.load());
  require(count_of(m, &round) == next && graph_keep(s, false) == next + heads + per_block + fork,
          "cached: a count with one layer's cache, room for the other's and its fork");
  // Every layer that takes it with the cache: nothing past the count.
  cache.layers[1].live = true;
  cache.live_layers = 2;
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &round, first, m.gather_flips.load());
  require(count_of(m, &round) == first && graph_keep(s, false) == first + heads, "cached: every cache counted");

  // The size seq_size reports under a decode plan that leaves the second layer's cold experts to other reads (pageable
  // copies, the CPU), its count holding the first layer's cache alone, holds the graphs of a later plan that gives the
  // second layer its cache too.
  cache.layers[1].live = false;
  cache.live_layers = 1;
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &round, first + per_block, m.gather_flips.load());
  const size_t reported = graph_keep(s, true);
  cache.layers[1].live = true;
  cache.live_layers = 2;
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &round, first + 2 * per_block + fork, m.gather_flips.load());
  require(count_of(m, &round) == first + 2 * per_block + fork && graph_keep(s, false) <= reported,
          "cached: a plan that gives another layer its cache stays within the size seq_size reported");
  forget_graphs(&m, &round);
  for (auto& l : cache.layers) l.live = false;
  cache.live_layers = 0;
  // Options that leave a layer fewer than top-k slots at its most residents (7 of 8): none of its room either.
  // (static 85: 7 - 7 * 85 / 100 = 2 slots, 86: 1; 6 MiB shared by the three layers with tables: 2 slots, 5 MiB: 1)
  for (const auto& [mb, fixed, layers] : {std::tuple{0, 85, 2}, std::tuple{0, 86, 0}, std::tuple{6, 0, 2},
                                          std::tuple{5, 0, 0}}) {
    BackendOptions o = options;
    o.expert_cache_mb = mb ? mb : -1;
    o.expert_cache_static = fixed;
    flyx_bmodel capped(o);
    cache_model(capped);
    const paged::ExpertCacheBlocks n = paged::expert_cache_blocks(&capped, false, 0);
    const std::string what =
        "cached: the options' slots against top-k (mb " + std::to_string(mb) + ", static " + std::to_string(fixed) + ")";
    require(int(n.blocks) == layers, what.c_str());
  }
}

void subsumed() {
  BackendOptions options;
  options.graphs = true;
  flyx_bmodel m(options);
  m.graph_prices = graph_prices(120);
  m.blocks.resize(6);  // blocks 0..3 run by the plans, 4 and 5 two drafters
  m.blocks[4].emplace<DFlashBlock>();
  m.blocks[5].emplace<DFlashBlock>();
  flyx_seq s;
  make_dry(s, &m);
  const size_t heads = kGraphHeadNodes * m.graph_prices.kernel, count = size_t(1) << 20;
  auto chain = [&](flyx_plan& p, int drafter, int width) {
    p.nodes.push_back(flyx_node{FLYX_NODE_DRAFT, drafter, width, 0});
    p.block.push_back(&m.blocks[size_t(drafter)]);
    p.impl.push_back(nullptr);
    make_round(p, &m, 4);
    p.width = width;
    p.has_draft = true;
  };
  flyx_plan adaptive{}, narrow{}, wide{}, other{};
  chain(adaptive, 4, 7);
  adaptive.checkpoints = {1, 3, 7};
  chain(narrow, 4, 3);
  chain(wide, 4, 15);
  chain(other, 5, 3);
  for (flyx_plan* p : {&adaptive, &narrow, &wide, &other}) {
    plan_lowered(&m, p);
    plan_counted(&m, p, count, m.gather_flips.load());
  }
  auto subsumer = [&](const flyx_plan* p) {
    std::lock_guard<std::mutex> lock(m.graph_mu);
    return subsuming_drafter(s, p);
  };
  require(subsumer(&narrow) == 4, "subsumed: a chain no wider than its drafter's adaptive plan runs in its graph");
  require(subsumer(&wide) < 0 && subsumer(&other) < 0 && subsumer(&adaptive) < 0,
          "subsumed: a wider chain, another drafter's and the adaptive plan run in their own");
  require(graph_keep(s, false) == (count + 3 * heads) + 2 * (count + heads),
          "subsumed: room for the adaptive graph (a branch a checkpoint), the wider chain and the other drafter's");
  // Rounds that may not stop on the device run fixed widths: the narrower chain's graph, no adaptive one.
  s.stop_graph_failed = true;
  require(subsumer(&narrow) < 0, "subsumed: none where the rounds do not stop on the device");
  require(graph_keep(s, false) == 3 * (count + heads), "subsumed: the three chains' room, the adaptive plan's none");
  for (flyx_plan* p : {&adaptive, &narrow, &wide, &other}) forget_graphs(&m, p);
}

void dense_ring_headroom() {
  BackendOptions options;
  options.graphs = true;
  flyx_bmodel m(options);
  m.graph_prices = graph_prices(120);
  m.batch = std::make_unique<BatchRounds>();
  m.blocks.resize(6);
  m.blocks[4].emplace<DFlashBlock>();
  flyx_seq s;
  make_dry(s, &m);
  const size_t heads = kGraphHeadNodes * m.graph_prices.kernel;
  const size_t count = size_t(1) << 20;
  constexpr size_t kSegForkSurcharge = kGraphForkBytes - kGraphForkMoreBytes;
  constexpr size_t kPerSeg = kGraphBytes + kSegForkSurcharge;

  flyx_plan flat_plain{}, flat_wide{}, flat_over_max{}, adaptive{};
  make_round(flat_plain, &m, 4);
  flat_plain.width = 0;
  make_round(flat_wide, &m, 4);
  flat_wide.width = 3;
  make_round(flat_over_max, &m, 4);
  flat_over_max.width = FLYX_MAX_ROWS;  // rows = FLYX_MAX_ROWS + 1 > FLYX_MAX_ROWS: no CPU-MLP cuts, not batch-eligible
  adaptive.nodes.push_back(flyx_node{FLYX_NODE_DRAFT, 4, 7, 0});
  adaptive.block.push_back(&m.blocks[4]);
  adaptive.impl.push_back(nullptr);
  make_round(adaptive, &m, 4);
  adaptive.width = 7;
  adaptive.has_draft = true;
  adaptive.checkpoints = {1, 3, 7};

  for (flyx_plan* p : {&flat_plain, &flat_wide, &flat_over_max, &adaptive}) {
    plan_lowered(&m, p);
    plan_counted(&m, p, count, m.gather_flips.load());
  }

  // Without paged_weights: zero segmented headroom.
  const GraphRoom base = graph_keep_parts(s, false);
  const size_t expected_base_own = 3 * (count + heads) + (count + 3 * heads);
  require(base.own == expected_base_own && base.batch == count + heads,
          "dense_ring_headroom: baseline without paged_weights adds zero extra bytes");

  // 1) Pure streamed dense model (embed + head + 5 dense_weights, none CPU-MLP capable):
  //    each flat round plan adds 5 * (kGraphBytes + (kGraphForkBytes - kGraphForkMoreBytes)) to `own`
  //    (never to `batch` or adaptive plans).
  m.paged_weights.reset(new paged::PagedWeightsState);
  auto add_obj = [&](paged::ObjectClass kind, int layer, size_t cpu_hi = 0) {
    paged::DenseObject o;
    o.kind = kind;
    o.layer_index = layer;
    o.cpu_lo = 0;
    o.cpu_hi = cpu_hi;
    m.paged_weights->dense_objs.push_back(std::move(o));
  };
  add_obj(paged::ObjectClass::embed_weights, -1);
  add_obj(paged::ObjectClass::head_weights, -1);
  for (int l = 0; l < 5; ++l) add_obj(paged::ObjectClass::dense_weights, l);

  const GraphRoom streamed_parts = graph_keep_parts(s, false);
  require(streamed_parts.own == expected_base_own + 3 * (size_t(5) * kPerSeg),
          "dense_ring_headroom: pure streamed flat plans reserve D * (kGraphBytes + fork surcharge) each");
  require(streamed_parts.batch == base.batch,
          "dense_ring_headroom: batch graph share is unaffected by segmented headroom");
  const GraphRoom streamed_room = graph_room(s, false);
  require(streamed_room.own == streamed_parts.own + streamed_parts.own / kGraphPoolPart &&
              streamed_room.batch == streamed_parts.batch + streamed_parts.batch / kGraphPoolPart,
          "dense_ring_headroom: graph_room applies pool slack over segmented headroom");

  // 2) cpu_split capable layers: mark 3 of the 5 dense_weights as CPU-MLP capable (cpu_hi > cpu_lo).
  //    Narrow flat plans (rows <= FLYX_MAX_ROWS) can split post-MLP nodes/tail -> (5 + 3) = 8 extra segments each;
  //    wide flat plans (rows > FLYX_MAX_ROWS) never run eager CPU MLP -> still 5 extra segments.
  for (size_t i = 2; i < 5; ++i) m.paged_weights->dense_objs[i].cpu_hi = 4096;
  const GraphRoom cpu_parts = graph_keep_parts(s, false);
  const size_t expected_cpu_extra = 2 * (size_t(8) * kPerSeg) + size_t(5) * kPerSeg;
  require(cpu_parts.own == expected_base_own + expected_cpu_extra && cpu_parts.batch == base.batch,
          "dense_ring_headroom: cpu_split adds extra segments for rows <= FLYX_MAX_ROWS and not wide plans");

  // 3) Avoid double-counting when a plan was already counted while segmented: recount flat_plain with
  //    3 extra graphed segments and 2 extra forked segments already priced inside `count`.
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &flat_plain, count, m.gather_flips.load(), false, /*extra_segs=*/3, /*extra_fork_segs=*/2);
  const GraphRoom partial_parts = graph_keep_parts(s, false);
  const size_t flat_plain_rem = (8 - 3) * kGraphBytes + (8 - 2) * kSegForkSurcharge;
  require(partial_parts.own == expected_base_own + flat_plain_rem + size_t(8) * kPerSeg + size_t(5) * kPerSeg,
          "dense_ring_headroom: subtracts already-counted extra segments and forked segments without double-counting");

  // Counted at full worst-case segmentation (8 extra segments, 8 extra forked segments): 0 remaining headroom.
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &flat_plain, count, m.gather_flips.load(), false, /*extra_segs=*/8, /*extra_fork_segs=*/8);
  const GraphRoom full_parts = graph_keep_parts(s, false);
  require(full_parts.own == expected_base_own + size_t(8) * kPerSeg + size_t(5) * kPerSeg,
          "dense_ring_headroom: fully segmented count adds zero redundant headroom");

  // 4) Adaptive drafter + subsumed flat plans on paged dense_weights (page_spill_auto == false):
  //    load-time seq_size() (paged_streamed_dense_decode == false) reserves max(adaptive, sum(subsumed flat + headroom))
  //    so a later phase-1 dense spill flipping may_stop_on_device to false never grows live graph_keep() past seq_size().
  flyx_plan sub1{}, sub3{};
  auto init_sub = [&](flyx_plan& p, int width) {
    p.nodes.push_back(flyx_node{FLYX_NODE_DRAFT, 4, width, 0});
    p.block.push_back(&m.blocks[4]);
    p.impl.push_back(nullptr);
    make_round(p, &m, 4);
    p.width = width;
    p.has_draft = true;
    plan_lowered(&m, &p);
    plan_counted(&m, &p, count, m.gather_flips.load());
  };
  init_sub(sub1, 1);
  init_sub(sub3, 3);
  const size_t sub_sum = 2 * (count + heads + size_t(8) * kPerSeg);
  const size_t ad_room = count + 3 * heads;
  const GraphRoom env_load = graph_keep_parts(s, false);
  require(env_load.own == (full_parts.own - ad_room) + std::max(ad_room, sub_sum),
          "dense_ring_headroom: adaptive drafter on paged dense_weights reserves max(adaptive, subsumed flats)");
  m.paged_streamed_dense_decode = true;
  const GraphRoom env_spilled = graph_keep_parts(s, false);
  require(env_spilled.own == (full_parts.own - ad_room) + sub_sum && env_spilled.own <= env_load.own,
          "dense_ring_headroom: spilling dense layers unsubsumes flat plans within load-time envelope");
  m.paged_streamed_dense_decode = false;

  for (flyx_plan* p : {&flat_plain, &flat_wide, &flat_over_max, &adaptive, &sub1, &sub3}) forget_graphs(&m, p);
}

void refusals() {
  flyx_bmodel m;
  m.hidden = m.vocab = m.need.k_max = 64;
  make_skeleton(m);
  const flyx_seq_layout layout{64, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  auto refused = [](int rc, const char* what) {
    require(rc != 0 && g_error.find("publish the load resource plan") != std::string::npos, what);
    g_error.clear();
  };
  flyx_seq* seq = nullptr;
  refused(seq_new_in(&m, &layout, &seq), "a session is refused before the pack");
  require(!seq, "no session made");
  refused(seq_new_capture(&m, kGraphCountCtx, &seq), "a capture-only sequence is refused before the pack");
  require(!seq, "no capture sequence made");
}

}  // namespace

int main() {
  try {
    pending_and_packed();
    flipped();
    ceiling_shapes();
    cached();
    subsumed();
    dense_ring_headroom();
    refusals();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
