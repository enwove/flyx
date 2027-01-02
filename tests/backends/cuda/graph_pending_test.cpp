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
//             and fill ahead of each MoE block's GEMMs, and a latent block's fork, its copies beside its projections,
//             plus +1 moe_group_tasks kernel on R >= 2 / adaptive verify plans where routes_ahead() disables
//             routes_grouped()) a later decode plan may give the layer, as long as that count stays: on a model whose
//             gather flags do not change, the count made at load, before any decode plan.  No room for a layer
//             whose cold experts the last decode plan left to other reads than the GPU's of pinned memory.
//   subsumed: a drafter's chain no wider than its counted adaptive plan runs in that plan's graph (subsuming_drafter,
//             which the prewarm skips too) and holds no room of its own; a wider chain and another drafter's do, and
//             every chain does where the session's rounds may not stop on the device (no adaptive graph then).
//   head:     the conditional graph's smallest checkpoint can screen even when the full round cannot.
//   refusals: every sequence (capture-only too) is refused while the experts wait.
#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "backends/cuda/backend.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/runtime/adaptive_graph.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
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

// Three expert layers of 8 experts, 2 a token, 1 MiB each, a MoE block each (1, 2, 3): the first two take the cache,
// the third's experts sit two to an object (no one-for-one exchange); a fourth layer whose experts have no cache
// tables (block 4).
void cache_model(flyx_bmodel& m) {
  static uint8_t page;  // an address the host never reads
  static const uint8_t* const bases[1] = {&page};
  m.blocks.resize(5);
  for (int b = 1; b <= 4; ++b) {
    auto& moe = m.blocks[size_t(b)].emplace<MoeBlock>();
    moe.paged_group_bases_dev = bases;
    moe.paged_group_experts = b == 3 ? 2 : 1;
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

constexpr size_t kSegForkSurcharge = kGraphForkBytes - kGraphForkMoreBytes;

void drafter_cache_split() {
  flyx_bmodel m;
  cache_model(m);
  m.cpu_execution = std::make_unique<CpuExecution>();
  auto& st = *m.paged_weights;
  auto& el = st.expert_layers[1];
  st.drafter_expert_layer = el.physical_layer = 1;
  el.group_experts = 1;
  auto& moe = std::get<MoeBlock>(m.blocks[2]);
  moe.act.kind = FLYX_MOE_RELU2;
  moe.latent = 128;
  moe.inter = 256;
  for (auto* format : {&el.layout.gate_up.format, &el.layout.down.format}) {
    format->planes.blk_data = true;
    format->mat.blk.dtype = FLYX_DT_GGML_MXFP4;
    format->mat.blk.q8 = true;
  }
  el.layout.gate_up.format.mat.N = moe.inter;
  el.layout.down.format.mat.N = moe.latent;
  uint8_t mask[8]{};
  st.expert_cache.layers[1].handed = mask;
  for (bool side : {false, true}) {
    moe.from_side = side;
    require(paged::layer_splits_misses(&m, st, 1), "draft cache: the same exact MXFP4 split as a target layer");
    const auto launches = paged::expert_cache_blocks(&m, false, 3);
    require(launches.blocks == 4 && launches.split == 3 && launches.side == (side ? 3u : 0u) &&
                !paged::expert_cache_blocks(&m, false, 0).split,
            "draft cache: budget each handoff, a side branch only with side rows, and neither for lookup");
  }
  el.layout.down.format.mat.blk.q8 = false;
  require(!paged::layer_splits_misses(&m, st, 1), "draft cache: both projections must have the exact path");
}

void cached() {
  BackendOptions options;
  options.graphs = true;
  flyx_bmodel m(options);
  m.graph_prices = graph_prices(120);
  cache_model(m);
  paged::ExpertCacheState& cache = m.paged_weights->expert_cache;
  require(paged::expert_cache_blocks(&m, false, 0).blocks == 2 && paged::expert_cache_blocks(&m, true, 0).blocks == 0,
          "cached: the blocks of the layers that take the cache");
  flyx_plan round{};
  make_round(round, &m, 10);
  plan_lowered(&m, &round);
  flyx_seq s;
  make_dry(s, &m);
  const size_t heads = kGraphHeadNodes * m.graph_prices.kernel;
  // n blocks' kernels and the branches of their copies (the plan's count holds no other)
  const auto cache_room = [&](size_t n) {
    return n * paged::kExpertCacheKernels * m.graph_prices.kernel + kGraphForkBytes +
           (n * kExpertCacheForks - 1) * kGraphForkMoreBytes;
  };
  const size_t first = size_t(1) << 20, next = size_t(2) << 20;
  plan_counted(&m, &round, first, m.gather_flips.load());  // the load's count, before a decode plan gives a cache
  require(graph_keep(s, false) == first + heads + cache_room(2), "cached: a count without the cache, room for it");
  // A decode plan gives the first layer its cache; no gather flag changes: the load's count stays, and so does the room.
  cache.layers[0].live = true;
  cache.live_layers = 1;
  plan_counted(&m, &round, next, m.gather_flips.load());
  require(count_of(m, &round) == first && graph_keep(s, false) == first + heads + cache_room(2),
          "cached: the count made without the cache stays, and the room beside it");
  // A count made with that layer's cache holds its launches: room for the other layer's alone.
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &round, next, m.gather_flips.load());
  require(count_of(m, &round) == next && graph_keep(s, false) == next + heads + cache_room(1),
          "cached: a count with one layer's cache, room for the other's");
  // Every layer that takes it with the cache: nothing past the count.
  cache.layers[1].live = true;
  cache.live_layers = 2;
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &round, first, m.gather_flips.load());
  require(count_of(m, &round) == first && graph_keep(s, false) == first + heads, "cached: every cache counted");
  // A third eligible layer can split the two counted visits into separate batches.
  cache.layers[3].tables.head = cache.layers[0].tables.head;
  require(graph_keep(s, false) == first + heads + cache_room(1) + 2 * m.graph_prices.kernel,
          "cached: an insertion may need one more settlement for the old visits");
  cache.layers[3].tables.head = nullptr;

  // The size seq_size reports under a decode plan that leaves the second layer's cold experts to other reads (pageable
  // copies, the CPU), its count holding the first layer's cache alone, holds the graphs of a later plan that gives the
  // second layer its cache too.
  cache.layers[1].live = false;
  cache.live_layers = 1;
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &round, first + cache_room(1), m.gather_flips.load());
  const size_t reported = graph_keep(s, true);
  cache.layers[1].live = true;
  cache.live_layers = 2;
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &round, first + cache_room(2), m.gather_flips.load());
  require(count_of(m, &round) == first + cache_room(2) && graph_keep(s, false) <= reported,
          "cached: a plan that gives another layer its cache stays within the size seq_size reported");
  forget_graphs(&m, &round);
  for (auto& l : cache.layers) l.live = false;
  cache.live_layers = 0;

  // The latent block's layer splits its misses with the CPU: its kernels for that besides, once a count holds none.
  {
    static uint8_t handed[8];
    auto& moe = std::get<MoeBlock>(m.blocks[2]);
    moe.from_side = true;
    cache.layers[1].handed = handed;
    const size_t split = paged::kExpertCacheSplitKernels * m.graph_prices.kernel +
                         paged::kExpertCacheSplitForks * kGraphForkMoreBytes;
    plan_lowered(&m, &round);
    plan_counted(&m, &round, first, m.gather_flips.load());
    require(graph_keep(s, false) == first + heads + cache_room(2) + split,
            "cached: room for a layer's split with the CPU");
    for (int li : {0, 1}) cache.layers[size_t(li)].live = true;
    cache.live_layers = 2;
    m.gather_flips.fetch_add(1);
    plan_counted(&m, &round, next, m.gather_flips.load());
    require(graph_keep(s, false) == next + heads + split + kGraphForkBytes - kGraphForkMoreBytes,
            "cached: a mask without a split still needs room for it, including the first fork");
    moe.paged_cache_handed = handed;
    // With streamed dense weights the split runs inline. The next layout can run it from the side read.
    auto& st = *m.paged_weights;
    st.migrated = true;
    st.block_to_dense[2] = st.dense_objs.size();
    st.dense_objs.emplace_back().currently_resident = false;
    m.gather_flips.fetch_add(1);
    plan_counted(&m, &round, next, m.gather_flips.load());
    const size_t streamed = graph_keep(s, false);
    const size_t side = kGraphForkBytes + (paged::kExpertCacheSplitForks - 1) * kGraphForkMoreBytes;
    // Block 2 can start a second segment. Its first fork costs more and the first segment settles its own moves.
    require(paged::paged_dense_max_extra_segments(&m, &round) == 1 &&
                streamed == next + heads + side + kGraphBytes + kSegForkSurcharge + 2 * m.graph_prices.kernel,
            "cached: the inline split leaves room for early products after a dense rebind");
    st.dense_objs.back().currently_resident = true;
    m.gather_flips.fetch_add(1);
    plan_counted(&m, &round, next + side, m.gather_flips.load(), false, 0, 0, paged::kExpertCacheSplitForks);
    require(count_of(m, &round) == next + side && graph_keep(s, false) == streamed,
            "cached: a split counted with early products needs no additional room");
    st.block_to_dense.clear();
    st.dense_objs.clear();
    st.migrated = false;
    moe.from_side = false;
    moe.paged_cache_handed = nullptr;
    forget_graphs(&m, &round);
    for (auto& l : cache.layers) l.live = false;
    cache.live_layers = 0;
    cache.layers[1].handed = nullptr;
  }

  // Adaptive: each checkpoint's verify branch holds the room.
  flyx_plan adaptive{};
  make_round(adaptive, &m, 10);
  adaptive.width = 7;
  adaptive.checkpoints = {1, 3, 7};
  plan_lowered(&m, &adaptive);
  plan_counted(&m, &adaptive, first, m.gather_flips.load());
  require(graph_keep(s, false) == first + 3 * (heads + cache_room(2)), "cached: room in each verify branch");
  forget_graphs(&m, &adaptive);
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

void round_head() {
  BackendOptions options;
  options.head_screen = true;
  flyx_bmodel m(options);
  flyx_seq s;
  make_dry(s, &m);
  flyx_plan p{};
  p.has_draft = true;
  p.width = FLYX_MAX_ROWS - 1;
  p.checkpoints = {kHeadScreenRows - 1, p.width};
  RoundPass r{Pass{&p, &s, p.width + 1, true, false}, {}, 0};
  flyx_gen_params g{};
  auto check = [&](bool screen, ChooseBy choose, const char* what) {
    r.set_head(&g);
    require(r.ps.screen == screen && r.ps.choose == choose, what);
  };
  check(false, ChooseBy::greedy, "head: a whole round where the device cannot stop");
  r.device_stops = true;
  check(true, ChooseBy::either, "head: the prewarm includes the short branch's screen");
  g.temperature = 1.f;
  g.top_k = 32;
  check(true, ChooseBy::either, "head: sampling uses the same conditional graph");
  const uint32_t mask = 1;
  g.mask = &mask;
  check(true, ChooseBy::either, "head: the device takes the full logits path for a mask in the same graph");
  g.mask = nullptr;
  g.want_logprobs = 1;
  check(false, ChooseBy::sampled, "head: logprobs need all logits");
  g.want_logprobs = 0;
  g.accept_min_p = 0.1f;
  check(false, ChooseBy::sampled, "head: relaxed acceptance needs all logits");
  g.accept_min_p = 0.f;
  g.frequency_penalty = 1.f;
  check(false, ChooseBy::sampled, "head: penalties need all logits");
  g.frequency_penalty = 0.f;
  p.checkpoints.front() = kHeadScreenRows;
  check(false, ChooseBy::sampled, "head: even the first checkpoint exceeds the screen with its anchor");
  p.checkpoints.clear();
  r.device_stops = false;
  p.width = kHeadScreenRows - 1;
  r.ps.rows = p.width + 1;
  check(true, ChooseBy::either, "head: a fixed narrow round still screens");
  p.has_draft = false;
  check(false, ChooseBy::sampled, "head: a round without a drafter keeps its logits");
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

  // 1) Fallback (block_to_dense empty) with small D = 5 dense objects:
  //    max_extra is D (5) pure streamed and D + 1 (6) with any CPU-MLP-capable object for rows <= FLYX_MAX_ROWS
  //    (still 5 for wide plans). Because the single-active-plan envelope takes max(sum_base, max_seg_solo) rather
  //    than adding seg headroom to every plan, 4 plans of 1 MiB each already cover max_seg_solo with zero inflation.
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

  require(paged::paged_dense_max_extra_segments(&m, &flat_plain) == 5 &&
              paged::paged_dense_max_extra_segments(&m, &flat_wide) == 5 &&
              paged::paged_dense_max_extra_segments(&m, &flat_over_max) == 5 &&
              paged::paged_dense_max_extra_segments(&m, &adaptive) == 0,
          "dense_ring_headroom: pure streamed fallback yields D extra segments on flat plans, 0 on adaptive");
  const GraphRoom small_parts = graph_keep_parts(s, false);
  require(small_parts.own == expected_base_own && small_parts.batch == base.batch,
          "dense_ring_headroom: single-plan envelope adds zero phantom bytes when sum(base) >= max_seg_solo");

  for (size_t i = 2; i < 5; ++i) m.paged_weights->dense_objs[i].cpu_hi = 4096;
  require(paged::paged_dense_max_extra_segments(&m, &flat_plain) == 6 &&
              paged::paged_dense_max_extra_segments(&m, &flat_wide) == 6 &&
              paged::paged_dense_max_extra_segments(&m, &flat_over_max) == 5,
          "dense_ring_headroom: cpu_split fallback yields D + 1 for rows <= FLYX_MAX_ROWS and D for wide plans");

  // 2) Large-L (52 dense layers) where max_seg_solo dominates sum(base): verify forks_at_count bounds max_fork_extra,
  //    graph_room applies pool slack, and recounting a segmented plan leaves both own and batch strictly invariant.
  for (int l = 5; l < 52; ++l) add_obj(paged::ObjectClass::dense_weights, l, /*cpu_hi=*/4096);
  require(paged::paged_dense_max_extra_segments(&m, &flat_plain) == 53 &&
              paged::paged_dense_max_extra_segments(&m, &flat_over_max) == 52,
          "dense_ring_headroom: 52-layer dense model yields L + 1 = 53 narrow and L = 52 wide");

  // With forks_at_count == 0 (no side-stream forks): max_fork_extra == 0 -> max_seg = 53 * kGraphBytes.
  const GraphRoom no_fork_parts = graph_keep_parts(s, false);
  const size_t expected_no_fork = count + heads + size_t(53) * kGraphBytes;
  require(no_fork_parts.own == expected_no_fork && no_fork_parts.batch == base.batch,
          "dense_ring_headroom: forks_at_count == 0 reserves zero fork surcharge");
  const GraphRoom no_fork_room = graph_room(s, false);
  require(no_fork_room.own == no_fork_parts.own + no_fork_parts.own / kGraphPoolPart &&
              no_fork_room.batch == no_fork_parts.batch + no_fork_parts.batch / kGraphPoolPart,
          "dense_ring_headroom: graph_room applies pool slack over single-plan segmented envelope");

  // forks_at_count == 1 still has at most 1 forked segment -> max_fork_extra == 0.
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &flat_plain, count, m.gather_flips.load(), false, 0, 0, /*forks=*/1);
  require(graph_keep_parts(s, false).own == expected_no_fork,
          "dense_ring_headroom: forks_at_count == 1 bounds max_fork_extra to 0");

  // forks_at_count == 10 bounds max_fork_extra to min(53, 9) = 9.
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &flat_plain, count, m.gather_flips.load(), false, 0, 0, /*forks=*/10);
  const size_t expected_10_forks = count + heads + size_t(53) * kGraphBytes + size_t(9) * kSegForkSurcharge;
  const GraphRoom load_10_forks = graph_keep_parts(s, false);
  require(load_10_forks.own == expected_10_forks && load_10_forks.batch == base.batch,
          "dense_ring_headroom: forks_at_count == 10 bounds max_fork_extra to 9");

  // Recounting flat_plain while segmented (K = 1, 20, 53 extra segments, up to 9 extra forked segments):
  // live graph_keep_parts().own and .batch stay strictly invariant (never exceed load-time seq_size).
  for (const auto& [k_seg, k_fork] : {std::pair<size_t, size_t>{1, 0}, std::pair<size_t, size_t>{20, 5},
                                      std::pair<size_t, size_t>{53, 9}}) {
    const size_t seg_bytes = count + k_seg * kGraphBytes + k_fork * kSegForkSurcharge;
    m.gather_flips.fetch_add(1);
    plan_counted(&m, &flat_plain, seg_bytes, m.gather_flips.load(), false, k_seg, k_fork, /*forks=*/10);
    const GraphRoom recounted = graph_keep_parts(s, false);
    require(recounted.own == load_10_forks.own && recounted.batch == load_10_forks.batch,
            "dense_ring_headroom: recounting segmented plan keeps own and batch strictly invariant");
  }

  // forks_at_count == 200 saturates max_fork_extra at max_extra (53).
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &flat_plain, count, m.gather_flips.load(), false, 0, 0, /*forks=*/200);
  const size_t expected_200_forks = count + heads + size_t(53) * kPerSeg;
  require(graph_keep_parts(s, false).own == expected_200_forks,
          "dense_ring_headroom: large forks_at_count caps max_fork_extra at max_extra");
  // Reset flat_plain back to unsegmented 0 forks for adaptive/subsumed check below.
  m.gather_flips.fetch_add(1);
  plan_counted(&m, &flat_plain, count, m.gather_flips.load(), false, 0, 0, /*forks=*/0);

  // 3) Adaptive drafter + subsumed flat plans on paged dense_weights:
  //    load-time seq_size() (paged_streamed_dense_decode == false) reserves
  //    max(other_base + max(adaptive, sum(subsumed_base)), max_seg_solo) so a later phase-1 dense spill
  //    flipping may_stop_on_device to false never grows live graph_keep() past seq_size().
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
  const size_t sub_base_sum = 2 * (count + heads);
  const size_t ad_room = count + 3 * heads;
  const size_t load_base = 3 * (count + heads) + std::max(ad_room, sub_base_sum);
  const GraphRoom env_load = graph_keep_parts(s, false);
  require(env_load.own == std::max(load_base, expected_no_fork),
          "dense_ring_headroom: adaptive drafter envelope combines max(adaptive, subsumed_base) with max_seg_solo");
  m.paged_streamed_dense_decode = true;
  const GraphRoom env_spilled = graph_keep_parts(s, false);
  const size_t spill_base = 3 * (count + heads) + sub_base_sum;
  require(env_spilled.own == std::max(spill_base, expected_no_fork) && env_spilled.own <= env_load.own,
          "dense_ring_headroom: spilling dense layers unsubsumes flat plans within load-time envelope");
  m.paged_streamed_dense_decode = false;

  // 4) active_graph_keep() honors lent batch room: when FLYX_ROUND_GRAPHS_BATCH is cleared (segmented dense plan),
  //    active_graph_keep() returns parts.own alone and make_graph_room() refuses to spill into lent batch memory.
  const GraphRoom full_keep = graph_keep_parts(s, false);
  require(full_keep.batch > 0, "dense_ring_headroom: batch share is nonzero");
  m.capturing_graphs = FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH;
  require(active_graph_keep(s) == full_keep.own + full_keep.batch && active_graph_keep(s) == graph_keep(s),
          "dense_ring_headroom: active_graph_keep includes batch when BATCH bit is set");
  m.capturing_graphs = FLYX_ROUND_GRAPHS_OWN;
  require(active_graph_keep(s) == full_keep.own,
          "dense_ring_headroom: active_graph_keep excludes lent batch room when BATCH bit is cleared");
  s.graph_held = full_keep.own;
  require(!make_graph_room(&s, 1),
          "dense_ring_headroom: make_graph_room refuses to spill past parts.own into lent batch memory");
  // Two recent graphs fill the room. One can give way after two rounds, both after five.
  s.seq_no = s.read_no = 20;
  auto& older = s.graph[{&flat_plain, 0}];
  auto& newer = s.graph[{&flat_wide, 0}];
  older.bytes = full_keep.own / 2;
  newer.bytes = full_keep.own - older.bytes;
  older.used = s.seq_no + 2 - kGraphRecent;
  newer.used = s.seq_no + 5 - kGraphRecent;
  older.gather_gen = newer.gather_gen = m.paged ? m.opened_epoch.load() : 0;
  require(!make_graph_room(&s, older.bytes) && s.graph_retry == 22 && s.graph.size() == 2,
          "a capture can retry when the first protected graph ages out");
  require(!make_graph_room(&s, older.bytes + 1) && s.graph_retry == 25 && s.graph.size() == 2,
          "a capture needing both graphs waits for both");
  s.seq_no = s.read_no = 22;
  require(make_graph_room(&s, older.bytes) && s.graph.size() == 1 && s.graph_held == newer.bytes,
          "only the expired graph gives up its room at retry");
  m.capturing_graphs = FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH;
  BatchKey key;
  key.n = 2;
  key.seqs[1].seq = uintptr_t(&s);
  auto& batch = m.batch->graphs[key];
  batch.gather_gen = newer.gather_gen;
  batch.ran[1] = s.seq_no + 1 - kGraphRecent;
  batch.share = full_keep.total() - newer.bytes;
  s.graph_held += batch.share;
  require(!make_graph_room(&s, batch.share) && s.graph_retry == 23,
          "a shared graph ages by this session's launches and frees only its share");
  require(!make_graph_room(&s, batch.share + 1) && s.graph_retry == 25,
          "a shared graph's share alone cannot cover a larger capture");
  m.batch->graphs.clear();
  s.graph.clear();
  s.seq_no = s.read_no = s.graph_retry = 0;
  s.graph_held = full_keep.own;
  m.capturing_graphs = FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH;
  require(make_graph_room(&s, 1),
          "dense_ring_headroom: make_graph_room allows using batch share when BATCH bit is set");
  s.graph_held = 0;
  m.capturing_graphs = 0;
  require(active_graph_keep(s) == 0 && !make_graph_room(&s, 1),
          "dense_ring_headroom: active_graph_keep is 0 and make_graph_room refuses when capturing_graphs == 0");
  m.capturing_graphs = FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH;

  for (flyx_plan* p : {&flat_plain, &flat_wide, &flat_over_max, &adaptive, &sub1, &sub3}) forget_graphs(&m, p);

  // 5) Exact node-sequence verification of paged_dense_max_extra_segments() with block_to_dense populated:
  //    L = 1 and L = 4 layers of one part (L + 1 narrow, L wide) and of two (2 L), and every one of the 3^L {resident,
  //    streamed, cpu_split} assignments against decode_dense_plan_segments() for soundness and exact tightness.
  for (const auto& [L, cut] : {std::pair(1, false), {4, false}, {1, true}, {4, true}}) {
    flyx_bmodel dm(options);
    dm.graph_prices = graph_prices(120);
    // Blocks: 0 = Embed, [1 + 2*l] = L_l.Attn, [2 + 2*l] = L_l.Mlp, [1 + 2*L] = Head.
    const int n_blocks = 2 + 2 * L;
    dm.blocks.resize(static_cast<size_t>(n_blocks));
    dm.blocks[0].emplace<EmbedBlock>();
    for (int l = 0; l < L; ++l) {
      dm.blocks[static_cast<size_t>(1 + 2 * l)].emplace<AttnBlock>();
      dm.blocks[static_cast<size_t>(2 + 2 * l)].emplace<MlpBlock>();
    }
    dm.blocks[static_cast<size_t>(1 + 2 * L)].emplace<HeadBlock>();

    dm.paged_weights.reset(new paged::PagedWeightsState);
    dm.paged_weights->migrated = true;
    auto push_dense_obj = [&](paged::ObjectClass kind, int layer, std::vector<int> blks, size_t cpu_hi) {
      const size_t idx = dm.paged_weights->dense_objs.size();
      paged::DenseObject o;
      o.kind = kind;
      o.layer_index = layer;
      o.blocks = blks;
      o.packed_bytes = 8192;
      if (cut && cpu_hi > 0) o.lead_blocks = 1, o.lead_bytes = 4096;
      o.cpu_lo = o.lead_bytes;
      o.cpu_hi = cpu_hi;
      dm.paged_weights->dense_objs.push_back(std::move(o));
      for (int bi : blks) dm.paged_weights->block_to_dense[bi] = idx;
    };
    push_dense_obj(paged::ObjectClass::embed_weights, -1, {0}, 0);
    for (int l = 0; l < L; ++l)
      push_dense_obj(paged::ObjectClass::dense_weights, l, {1 + 2 * l, 2 + 2 * l}, /*cpu_hi=*/8192);
    push_dense_obj(paged::ObjectClass::head_weights, -1, {1 + 2 * L}, 0);

    auto init_dense_plan = [&](flyx_plan& p, int width) {
      p.m = &dm;
      p.phase = FLYX_PHASE_ROUND;
      p.width = width;
      for (int bi = 0; bi < n_blocks; ++bi) {
        p.nodes.push_back(flyx_node{FLYX_NODE_RUN, bi, 0, 0});
        p.block.push_back(&dm.blocks[static_cast<size_t>(bi)]);
        p.impl.push_back(nullptr);
      }
      p.nodes.push_back(flyx_node{FLYX_NODE_ACCEPT, -1, 0, 0});
      p.block.push_back(nullptr);
      p.impl.push_back(nullptr);
      p.nodes.push_back(flyx_node{FLYX_NODE_COMMIT, -1, 0, 0});
      p.block.push_back(nullptr);
      p.impl.push_back(nullptr);
    };
    flyx_plan p_narrow{}, p_wide{};
    init_dense_plan(p_narrow, 0);
    init_dense_plan(p_wide, FLYX_MAX_ROWS);
    const size_t bound_narrow = paged::paged_dense_max_extra_segments(&dm, &p_narrow);
    const size_t bound_wide = paged::paged_dense_max_extra_segments(&dm, &p_wide);
    require(bound_narrow == static_cast<size_t>(cut ? 2 * L : L + 1) &&
                bound_wide == static_cast<size_t>(cut ? 2 * L : L),
            "dense_ring_headroom: node-walking bound yields 2 L for layers cut in two, else L + 1 narrow and L wide");

    int combos = 1;
    for (int l = 0; l < L; ++l) combos *= 3;
    size_t max_seen_narrow = 0, max_seen_wide = 0;
    for (int mask = 0; mask < combos; ++mask) {
      dm.paged_weights->dense_ring.member.clear();
      bool any_ring = false, any_cpu = false;
      int tmp = mask, last_slot = 1;
      for (int l = 0; l < L; ++l) {
        const int mode = tmp % 3;  // 0 = resident, 1 = streamed, 2 = cpu_split
        tmp /= 3;
        auto& mlp = std::get<MlpBlock>(dm.blocks[static_cast<size_t>(2 + 2 * l)]);
        mlp.paged_cpu_mlp = (mode == 2);
        if (mode == 1 || mode == 2) {
          dm.paged_weights->dense_ring.member.insert(static_cast<size_t>(1 + l));
          paged::DenseObject& obj = dm.paged_weights->dense_objs[static_cast<size_t>(1 + l)];
          obj.cpu_split = cut && mode == 2;
          last_slot = obj.take_slots(last_slot);
          any_ring = true;
        }
        if (mode == 2) any_cpu = true;
      }
      dm.paged_streamed_dense_decode = any_ring;
      dm.paged_any_cpu_dense_decode = any_cpu;
      auto count_extra_graphed = [&](const flyx_plan& p, int rows) -> size_t {
        const auto segs = paged::decode_dense_plan_segments(&dm, &p, rows);
        size_t graphed = 0;
        for (const auto& seg : segs)
          if (!seg.eager_cpu_mlp) ++graphed;
        return graphed > 1 ? graphed - 1 : 0;
      };
      const size_t en = count_extra_graphed(p_narrow, 1);
      const size_t ew = count_extra_graphed(p_wide, FLYX_MAX_ROWS + 1);
      require(en <= bound_narrow && ew <= bound_wide,
              "dense_ring_headroom: bound holds over every 3^L {resident, streamed, cpu_split} assignment");
      max_seen_narrow = std::max(max_seen_narrow, en);
      max_seen_wide = std::max(max_seen_wide, ew);
    }
    require(max_seen_narrow == bound_narrow && max_seen_wide == bound_wide,
            "dense_ring_headroom: bound is tight (achieved over 3^L assignments)");
  }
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
    drafter_cache_split();
    cached();
    subsumed();
    round_head();
    dense_ring_headroom();
    refusals();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
