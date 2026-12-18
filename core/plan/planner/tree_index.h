// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// TreeIndex: a model tree (core/interfaces/model_tree.h) indexed once for planning.  Every model, a dense or MoE LLM,
// Inkling-2's loop or a vision encoder, becomes the four node kinds of formula::IndexedTree (Leaf, MoEGroup, Loop,
// Sequence) with each weight its own object (one per expert): the search never walks a flat list of objects, it reads a
// group's prefix tables, so "the k hottest experts of this layer resident" prices in O(1) while every expert keeps its
// identity, heat and copy set.
//
// A group's experts are ordered hottest per byte first (their routing share, plus any retention bonus, over their
// bytes), ties going to the ones already on the planned device, then to the lower object id; reorder() redoes it when
// heat moves, and rebuilds a group's tables only when its order or its shares changed.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/formula/tree_formula.h"

namespace flyx::plan {

struct TreeObjectInfo {
  std::string name;
  interfaces::ObjectKind kind = interfaces::ObjectKind::dense_weights;
  int leaf = -1, group = -1;  // its owner in the tree
  int expert = -1;            // the model's expert index (a group's)
  int physical_id = -1;
  uint64_t bytes = 0;
  double heat = 0.0;          // routing prior (experts)
};

struct LeafSpec {
  std::string name;
  uint64_t weight_bytes = 0;
  formula::OpKind op = formula::OpKind::kDense;
  formula::DtypeBucket dtype = formula::DtypeBucket::kWide;
  int physical_id = -1;
  formula::LinearCost flops, scratch;
  double port_bytes_per_row = 0, act_bytes_per_row = 0, kv_bytes_per_tok = 0;
  bool clean_backed = true;  // its host copy is the mapped model file
  interfaces::ObjectKind kind = interfaces::ObjectKind::dense_weights;
  double read_multiplier = 1.0;  // formula::TreeLeaf's
  double read_fraction = 1.0;
};

struct MoeSpec {
  std::string name;
  std::vector<uint64_t> expert_bytes;
  std::vector<double> heat;  // per expert (empty or all 0: uniform)
  std::vector<int> expert_count;  // per entry: the model's experts it holds (empty: 1 each)
  int top_k = 1;
  double flops_per_pair = 0;
  formula::DtypeBucket dtype = formula::DtypeBucket::kWide;
  int physical_id = -1;
  double act_bytes_per_row = 0, port_bytes_per_row = 0;
  formula::LinearCost scratch;
  bool clean_backed = true;
};

// A synthetic decoder for tests and benchmarks: embed, `layers` x (attention, router + shared expert, `experts` routed
// experts with Zipf heat), head; optionally the layers wrapped in a loop of `loop_repeat`.
struct SyntheticModelSpec {
  int layers = 40;
  int experts = 256;
  int top_k = 8;
  uint64_t expert_bytes = 2ull << 20;
  uint64_t attn_bytes = 24ull << 20;
  uint64_t dense_bytes = 6ull << 20;  // router and shared expert
  uint64_t embed_bytes = 600ull << 20;
  uint64_t head_bytes = 600ull << 20;
  int hidden = 2048;
  int n_heads = 16, head_dim = 128;
  double kv_bytes_per_tok = 2.0 * 2 * 128 * 2;  // K and V, 2 KV heads of 128, bf16
  double zipf = 0.8;
  int loop_repeat = 1;
  formula::DtypeBucket dtype = formula::DtypeBucket::k4Bit;
  double bytes_per_param = 0.5625;  // 4.5 bits
};

class TreeIndex {
 public:
  class Builder {
   public:
    int leaf(const LeafSpec& spec);  // each returns a node id
    int moe(const MoeSpec& spec);
    int sequence(const std::vector<int>& children);
    int loop(int body, int repeat);
    TreeIndex finish(int root);

   private:
    int node(formula::TreeNode n);
    formula::IndexedTree tree_;
    std::vector<TreeObjectInfo> objects_;
  };

  // Indexes a model tree (drafters left out: they are trees of their own).
  static TreeIndex from_model_tree(const interfaces::ModuleNode& root);
  static TreeIndex synthetic(const SyntheticModelSpec& spec);

  const formula::IndexedTree& tree() const { return tree_; }
  const std::vector<TreeObjectInfo>& objects() const { return objects_; }
  int object_count() const { return int(objects_.size()); }
  int logical_visits() const { return int(tree_.units.size()); }
  uint64_t physical_weight_bytes() const;  // every object once
  uint64_t logical_weight_bytes() const;   // every object once per visit (what one pass reads)

  // Re-sorts every group: (share + bonus) per byte descending (heat_by_obj: new heat per object, normalized to shares
  // within a group, nullptr keeps them; bonus_by_obj: a share-unit retention bonus per object, ordering only, nullptr:
  // none), ties to the experts `copy_sets` places on `device` (nullptr: none), then the lower object id.  A group
  // whose order and shares both stay is left as it is (its tables are still exact); the others' tables are rebuilt.
  void reorder(const std::vector<double>* heat_by_obj, const std::vector<formula::CopySet>* copy_sets,
               formula::NodeId device, const std::vector<double>* bonus_by_obj = nullptr);
  // A weight leaf's reads per visit for the next plans (formula::TreeLeaf::read_multiplier / read_fraction): how
  // often and how much of it a visit reads, as the request has it (a speculative round's head reads, an embedding
  // table's gathered rows).  False for an object that is no weight leaf.
  bool set_leaf_reads(int obj, double read_multiplier, double read_fraction);
  // A weightless leaf's work for the next plans (its op, FLOPs, scratch, ports, activations and K/V from `work`; its
  // weights stay): the same structure priced at another position or width.  False for a leaf that holds weights.
  bool set_leaf_work(int leaf, const LeafSpec& work);
  // Groups whose tables the last reorder() rebuilt.
  int last_reorder_rebuilt() const { return last_rebuilt_; }
  // The weights' side of the tree (its objects, each group's expert order and shares, each weight leaf's reads; not a
  // weightless leaf's work): a value no other such content of any index has had (a copy shares it until either
  // changes), so a planner's tables built from these stay exact while it holds.
  uint64_t weights_version() const { return weights_version_; }

 private:
  static uint64_t fresh_version();
  formula::IndexedTree tree_;
  std::vector<TreeObjectInfo> objects_;
  uint64_t weights_version_ = fresh_version();
  // Per object: the device bit reorder() last ordered its group by (2: never ordered).
  std::vector<uint8_t> order_on_;
  int last_rebuilt_ = 0;
  // reorder()'s buffers, kept between calls.
  struct OrderKey {
    double key;  // (share + bonus) per byte
    int obj, pos;
    bool on_device;
  };
  std::vector<OrderKey> keys_;
  std::vector<formula::ExpertEntry> entries_;
};

// A weight dtype's throughput class.
formula::DtypeBucket dtype_bucket(flyx_dtype dtype);

}  // namespace flyx::plan
