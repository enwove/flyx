// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The parts generate_tree_manifest (models/common/model_tree_builder.h) is made of: the objects of a model tree under a
// request, then the steps that use them.  Every part takes the same ManifestInput; the objects' ids are the order they
// are added in, so a manifest's parts are called in the order they stand here.
#pragma once

#include <cstdint>
#include <map>
#include <vector>

#include "models/common/model_tree_builder.h"

namespace flyx::models::common {

struct ManifestInput {
  ManifestInput(const interfaces::ModuleNode& tree, const interfaces::ManifestRequest& req,
                const interfaces::ManifestGenOptions& opts, const ManifestHooks& hooks);

  const interfaces::ModuleNode& tree;
  const interfaces::ManifestRequest& req;
  const interfaces::ManifestGenOptions& opts;
  const ManifestHooks& hooks;

  const UnfoldedTree unfolded;
  const bool prefill;
  // An explicit FLYX_PAGED_KV_OFF geometry (PagedKvMode::off, frozen by its successful dry quote in
  // core/exec/seq_geometry.h) states no visit K/V, draft or recurrent objects: the quote already priced them in the
  // session's own memory, so publishing them under the slots' keys would charge them twice.
  const bool paged_off;
  // The drafter whose parts this manifest states (nullptr: none), and the taps the tree's drafter reads, stated or not.
  const interfaces::ModuleNode* const drafter;
  const std::vector<FeatureTap> taps;

  // What a pick of `rows` drafted rows reads of a head of `bytes` and `vocab` rows: where the backend scans a 1-bit
  // copy of it (held in a drafter part's bound bytes), the rows it scores exactly for each; else the whole head.
  uint64_t pick_read_bytes(uint64_t bytes, int vocab, int rows) const;
  // The target head's rows: its vocabulary (make_head), or where it names none (a head block's vocab_out 0: all of
  // them) the embedding table's.
  int head_rows() const;
};

// A drafter cache's K and V plane objects, each its layers stacked: layer l's data slots from l x slots x row, and
// when scaled (scale_row > 0) layer l's scales from layers x slots x row + l x slots x scale_row.
struct DrafterKv {
  int k = -1, v = -1;
  int layers = 1;
  uint64_t slots = 0, row = 0, scale_row = 0;  // a layer's slots, and a slot's data and scale bytes in one plane
  uint64_t layer_base(int l) const { return uint64_t(l) * slots * row; }
  uint64_t scale_base(int l) const { return uint64_t(layers) * slots * row + uint64_t(l) * slots * scale_row; }
};

// One drafter_weights object per weight block of the drafter node (part = its index there): a drafter's shared weights
// and each of its layers are placed, streamed and budgeted on their own, like a target layer's.
struct DrafterObjects {
  std::vector<int> weights;
  std::vector<DrafterKv> caches;
  std::vector<int> expert_layers;  // its routed experts' layers (TreeObjects::experts), past the target's
  int lead_rows = 0;               // rows past a round's own its block writes (drafter_kv_lead_rows)
  int64_t tap_ring_rows = 0;       // the rows its taps need hold (0: every row of the chunk)
  // Whether its context step reads any part, and which of its steps read the target's untied head.
  bool context_reads_parts = false, context_reads_head = false, round_reads_head = false;
  // The target's embedding table it reads (its token gather, a tied target head's pick): the widest of its parts', one
  // use a step of the one embed object.  The context step's only from parts it reads.
  interfaces::EmbedRead round_embed_read = interfaces::EmbedRead::none;
  interfaces::EmbedRead context_embed_read = interfaces::EmbedRead::none;
};

// A group of a layer's experts.  Its effective bytes are the object's; the routing parameters are the layer's, borrowed
// from its first expert's block.
struct ExpertUse {
  int id;
  const interfaces::WeightBlock* block;
};

// The state a visit's steps use (-1: it has none, or the session keeps it in its own memory).  K and V are separate
// objects (part 0 and 1), each [data plane slots][scale plane slots]: the backend's KvRef holds one pointer per plane,
// so the walk's ranges and the kernels' slot indexing name the same bytes.
struct VisitObjects {
  int kv_k = -1, kv_v = -1;
  int kv_draft = -1;
  int recurrent = -1;
};

// The rows one chunk hands from step to step.
struct ChunkObjects {
  struct Slice {
    int begin = 0, rows = 0;  // rows of the chunk
  };
  int64_t begin = 0;  // rows of the request before it
  int rows = 0;
  std::vector<Slice> slices;
  std::vector<int> hidden;   // [visits + 1]
  std::vector<int> pending;  // [visits], -1 unless ManifestDataflowEdges::has_pending_post_conv
  std::vector<int> taps;
  // The chunk's rows the taps hold: [tap_start, rows), tap_rows of them (every row without a ring to trim to).
  int tap_rows = 0;
  int tap_start = 0;
};

// Which object is what.
struct TreeObjects {
  int embed = -1, head = -1;
  int gather = -1, ring = -1;  // the mover's staging
  std::map<int, int> dense;    // by physical layer, shared across loop iterations
  std::map<int, std::vector<ExpertUse>> experts;
  DrafterObjects drafter;
  std::vector<VisitObjects> visits;
  std::vector<ChunkObjects> chunks;
};

// The model's, the drafter's and the mover's objects, and each layer's weights.
TreeObjects add_weight_objects(const ManifestInput& in, interfaces::ResourceManifest& m);
// Each visit's persistent state, but what the session keeps in its own memory.
void add_visit_objects(const ManifestInput& in, interfaces::ResourceManifest& m, TreeObjects& objects);
// Each chunk's row results and feature taps.
void add_chunk_objects(const ManifestInput& in, const ManifestDataflowEdges& edges, interfaces::ResourceManifest& m,
                       TreeObjects& objects);
// The steps in execution order, each with the objects it uses.
void add_steps(const ManifestInput& in, const ManifestDataflowEdges& edges, const TreeObjects& objects,
               interfaces::ResourceManifest& m);

}  // namespace flyx::models::common
