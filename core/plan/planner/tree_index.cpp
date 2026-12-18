// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/tree_index.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "core/interfaces/op_sizing.h"

namespace flyx::plan {

using formula::CopySet;
using formula::DtypeBucket;
using formula::ExpertEntry;
using formula::LinearCost;
using formula::MoeGroup;
using formula::NodeId;
using formula::OpKind;
using formula::TreeLeaf;
using formula::TreeNode;
using formula::TreeNodeKind;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;

DtypeBucket dtype_bucket(flyx_dtype dtype) {
  const double b = double(interfaces::op_sizing::dense_tensor_bytes(4096, dtype)) / 4096.0;
  if (b >= 2.0) return DtypeBucket::kWide;
  if (b >= 1.0) return DtypeBucket::k8Bit;
  return DtypeBucket::k4Bit;
}

int TreeIndex::Builder::node(TreeNode n) {
  tree_.nodes.push_back(n);
  return int(tree_.nodes.size()) - 1;
}

int TreeIndex::Builder::leaf(const LeafSpec& s) {
  TreeLeaf l;
  l.weight_bytes = s.weight_bytes;
  l.op = s.op;
  l.dtype = s.dtype;
  l.physical_id = s.physical_id;
  l.flops = s.flops;
  l.scratch = s.scratch;
  l.port_bytes_per_row = s.port_bytes_per_row;
  l.act_bytes_per_row = s.act_bytes_per_row;
  l.kv_bytes_per_tok = s.kv_bytes_per_tok;
  const int leaf_id = int(tree_.leaves.size());
  if (s.weight_bytes > 0) {
    l.obj = int(objects_.size());
    TreeObjectInfo o;
    o.name = s.name;
    o.kind = s.kind;
    o.leaf = leaf_id;
    o.physical_id = s.physical_id;
    o.bytes = s.weight_bytes;
    objects_.push_back(o);
    tree_.object_bytes.push_back(s.weight_bytes);
    tree_.object_clean_backed.push_back(s.clean_backed ? 1 : 0);
  }
  tree_.leaves.push_back(l);
  TreeNode n;
  n.kind = TreeNodeKind::kLeaf;
  n.ref = leaf_id;
  return node(n);
}

int TreeIndex::Builder::moe(const MoeSpec& s) {
  MoeGroup g;
  g.physical_id = s.physical_id;
  g.dtype = s.dtype;
  g.top_k = std::max(s.top_k, 1);
  g.flops_per_pair = s.flops_per_pair;
  g.act_bytes_per_row = s.act_bytes_per_row;
  g.port_bytes_per_row = s.port_bytes_per_row;
  g.scratch = s.scratch;
  g.first = int(tree_.experts.size());
  g.count = int(s.expert_bytes.size());
  const int group_id = int(tree_.groups.size());
  double heat_sum = 0.0;
  for (size_t e = 0; e < s.expert_bytes.size(); ++e) heat_sum += e < s.heat.size() ? std::max(s.heat[e], 0.0) : 0.0;
  for (size_t e = 0; e < s.expert_bytes.size(); ++e) {
    ExpertEntry x;
    x.obj = int(objects_.size());
    x.bytes = s.expert_bytes[e];
    const double h = heat_sum > 0.0 ? (e < s.heat.size() ? std::max(s.heat[e], 0.0) : 0.0) : 1.0;
    const double total = heat_sum > 0.0 ? heat_sum : double(s.expert_bytes.size());
    x.p_row = std::min(1.0, double(g.top_k) * h / total);
    tree_.experts.push_back(x);
    TreeObjectInfo o;
    o.name = s.name + ".expert." + std::to_string(e);
    o.kind = ObjectKind::expert_group;
    o.group = group_id;
    o.expert = int(e);
    o.physical_id = s.physical_id;
    o.bytes = x.bytes;
    o.heat = h;
    objects_.push_back(o);
    tree_.object_bytes.push_back(x.bytes);
    tree_.object_clean_backed.push_back(s.clean_backed ? 1 : 0);
  }
  tree_.groups.push_back(std::move(g));
  TreeNode n;
  n.kind = TreeNodeKind::kMoeGroup;
  n.ref = group_id;
  return node(n);
}

int TreeIndex::Builder::sequence(const std::vector<int>& children) {
  TreeNode n;
  n.kind = TreeNodeKind::kSequence;
  n.first_child = int(tree_.child_ids.size());
  for (int c : children)
    if (c >= 0) tree_.child_ids.push_back(c);
  n.child_count = int(tree_.child_ids.size()) - n.first_child;
  return node(n);
}

int TreeIndex::Builder::loop(int body, int repeat) {
  TreeNode n;
  n.kind = TreeNodeKind::kLoop;
  n.repeat = std::max(repeat, 1);
  n.first_child = int(tree_.child_ids.size());
  if (body >= 0) tree_.child_ids.push_back(body);
  n.child_count = int(tree_.child_ids.size()) - n.first_child;
  return node(n);
}

TreeIndex TreeIndex::Builder::finish(int root) {
  TreeIndex idx;
  idx.tree_ = std::move(tree_);
  idx.objects_ = std::move(objects_);
  idx.tree_.root = root;
  idx.tree_.unfold();
  idx.reorder(nullptr, nullptr, 0);
  tree_ = {};
  objects_.clear();
  return idx;
}

uint64_t TreeIndex::physical_weight_bytes() const {
  uint64_t b = 0;
  for (uint64_t x : tree_.object_bytes) b += x;
  return b;
}

uint64_t TreeIndex::logical_weight_bytes() const {
  uint64_t b = 0;
  for (const formula::TreeUnit& u : tree_.units)
    b += u.kind == TreeNodeKind::kLeaf ? tree_.leaves[size_t(u.ref)].weight_bytes : tree_.groups[size_t(u.ref)].bytes();
  return b;
}

void TreeIndex::reorder(const std::vector<double>* heat_by_obj, const std::vector<CopySet>* copy_sets, NodeId device) {
  const CopySet dev = device < 32 ? CopySet(1u) << device : 0u;
  for (size_t gi = 0; gi < tree_.groups.size(); ++gi) {
    MoeGroup& g = tree_.groups[gi];
    auto first = tree_.experts.begin() + g.first, last = first + g.count;
    if (heat_by_obj) {
      double sum = 0.0;
      for (auto it = first; it != last; ++it) {
        const double h = size_t(it->obj) < heat_by_obj->size() ? std::max((*heat_by_obj)[size_t(it->obj)], 0.0) : 0.0;
        objects_[size_t(it->obj)].heat = h;
        sum += h;
      }
      for (auto it = first; it != last; ++it) {
        const double h = sum > 0.0 ? objects_[size_t(it->obj)].heat : 1.0;
        it->p_row = std::min(1.0, double(g.top_k) * h / (sum > 0.0 ? sum : double(g.count)));
      }
    }
    auto on_dev = [&](int obj) {
      return copy_sets && size_t(obj) < copy_sets->size() && ((*copy_sets)[size_t(obj)] & dev) != 0;
    };
    std::sort(first, last, [&](const ExpertEntry& a, const ExpertEntry& b) {
      const double da = a.p_row / double(std::max<uint64_t>(a.bytes, 1));
      const double db = b.p_row / double(std::max<uint64_t>(b.bytes, 1));
      if (da != db) return da > db;
      const bool oa = on_dev(a.obj), ob = on_dev(b.obj);
      if (oa != ob) return oa;
      return a.obj < b.obj;
    });
    tree_.finalize_group(int(gi));
  }
}

// ---- from a model tree ----

namespace {

double bytes_per_param(flyx_dtype dtype) {
  const double b = double(interfaces::op_sizing::dense_tensor_bytes(4096, dtype)) / 4096.0;
  return b > 0.0 ? b : 2.0;
}

uint64_t weight_sum(const ModuleNode& n, bool experts) {
  uint64_t b = 0;
  for (const interfaces::WeightBlock& w : n.weights)
    if ((w.kind == ObjectKind::expert_group && w.expert_index >= 0) == experts) b += w.bytes;
  return b;
}

LinearCost scratch_of(const ModuleNode& n) {
  LinearCost c;
  if (!n.scratch_fn) return c;
  auto at = [&](int rows) {
    double b = 0.0;
    for (const interfaces::WorkspaceOp& op : n.scratch_fn(rows, true)) b += double(op.bytes);
    return b;
  };
  const double s1 = at(1), s2 = at(1024);
  c.per_row = std::max(0.0, (s2 - s1) / 1023.0);
  c.fixed = std::max(0.0, s1 - c.per_row);
  return c;
}

double port_row_bytes(const ModuleNode& n) {
  double b = 0.0;
  for (const interfaces::PortDecl& p : n.outputs)
    if (const auto* h = std::get_if<interfaces::HiddenVector>(&p.data)) b += double(h->row_bytes());
  if (b == 0.0 && n.dims.hidden > 0) b = 4.0 * n.dims.hidden;
  return b;
}

double kv_row_bytes(const ModuleNode& n) {
  double b = 0.0;
  const interfaces::ManifestRequest req;
  for (const interfaces::PortDecl& p : n.states)
    if (const auto* kv = std::get_if<interfaces::KvCache>(&p.data))
      if (!kv->is_draft_2bit) b += double(kv->row_bytes(req));
  return b;
}

OpKind op_of(ModuleKind k) {
  switch (k) {
    case ModuleKind::attention: return OpKind::kAttn;
    case ModuleKind::gdn:
    case ModuleKind::shortconv: return OpKind::kRecurrent;
    case ModuleKind::embed:
    case ModuleKind::head:
    case ModuleKind::per_layer_input: return OpKind::kEmbedHead;
    default: return OpKind::kDense;
  }
}

ObjectKind object_kind_of(ModuleKind k) {
  switch (k) {
    case ModuleKind::embed:
    case ModuleKind::per_layer_input: return ObjectKind::embed_weights;
    case ModuleKind::head: return ObjectKind::head_weights;
    default: return ObjectKind::dense_weights;
  }
}

struct FromTree {
  TreeIndex::Builder& b;

  LeafSpec leaf_spec(const ModuleNode& n, uint64_t bytes) {
    LeafSpec s;
    s.name = n.name;
    s.weight_bytes = bytes;
    s.op = op_of(n.kind);
    const flyx_dtype dt = n.weights.empty() ? FLYX_DT_BF16 : n.weights.front().dtype;
    s.dtype = dtype_bucket(dt);
    s.physical_id = n.physical_layer;
    s.flops.per_row = 2.0 * double(bytes) / bytes_per_param(dt);
    if (n.kind == ModuleKind::attention && n.dims.n_heads > 0 && n.dims.head_dim > 0) {
      s.flops.per_row_ctx = 4.0 * double(n.dims.n_heads) * double(n.dims.head_dim);
      s.flops.ctx_window = double(std::max(n.dims.sliding_window, 0));
    }
    s.scratch = scratch_of(n);
    s.port_bytes_per_row = port_row_bytes(n);
    s.act_bytes_per_row = 2.0 * s.port_bytes_per_row;
    s.kv_bytes_per_tok = kv_row_bytes(n);
    s.kind = object_kind_of(n.kind);
    return s;
  }

  int moe(const ModuleNode& n) {
    std::vector<int> seq;
    const uint64_t own = weight_sum(n, false);
    if (own > 0) seq.push_back(b.leaf(leaf_spec(n, own)));
    MoeSpec m;
    m.name = n.name;
    m.physical_id = n.physical_layer;
    m.top_k = n.dims.top_k;
    flyx_dtype dt = FLYX_DT_BF16;
    double expert_params = 0.0;
    auto add_expert = [&](uint64_t bytes, double heat, flyx_dtype d, int top_k) {
      m.expert_bytes.push_back(bytes);
      m.heat.push_back(heat);
      dt = d;
      expert_params = std::max(expert_params, double(bytes) / bytes_per_param(d));
      if (m.top_k <= 0) m.top_k = top_k;
    };
    for (const interfaces::WeightBlock& w : n.weights)
      if (w.kind == ObjectKind::expert_group && w.expert_index >= 0) add_expert(w.bytes, w.prior_heat, w.dtype, w.top_k);
    for (const ModuleNode& c : n.children) {
      if (c.kind != ModuleKind::expert) continue;
      const uint64_t bytes = weight_sum(c, false) + weight_sum(c, true);
      if (bytes == 0) continue;
      const interfaces::WeightBlock& w0 = c.weights.front();
      add_expert(bytes, w0.prior_heat, w0.dtype, w0.top_k);
    }
    if (!m.expert_bytes.empty()) {
      m.dtype = dtype_bucket(dt);
      m.flops_per_pair = 2.0 * expert_params;
      m.port_bytes_per_row = port_row_bytes(n);
      m.act_bytes_per_row = 2.0 * m.port_bytes_per_row;
      m.scratch = scratch_of(n);
      if (m.top_k <= 0) m.top_k = 1;
      seq.push_back(b.moe(m));
    }
    for (const ModuleNode& c : n.children)
      if (c.kind != ModuleKind::expert) seq.push_back(add(c));
    return b.sequence(seq);
  }

  int add(const ModuleNode& n) {
    switch (n.kind) {
      case ModuleKind::drafter: return -1;
      case ModuleKind::moe: return moe(n);
      case ModuleKind::loop: {
        std::vector<int> body;
        const uint64_t own = weight_sum(n, false);
        if (own > 0) body.push_back(b.leaf(leaf_spec(n, own)));
        for (const ModuleNode& c : n.children) body.push_back(add(c));
        return b.loop(b.sequence(body), n.iterations);
      }
      case ModuleKind::model:
      case ModuleKind::sequence:
      case ModuleKind::layer:
      case ModuleKind::region: {
        std::vector<int> seq;
        const uint64_t own = weight_sum(n, false);
        if (own > 0) seq.push_back(b.leaf(leaf_spec(n, own)));
        for (const ModuleNode& c : n.children) seq.push_back(add(c));
        return b.sequence(seq);
      }
      default: {
        const uint64_t own = weight_sum(n, false) + weight_sum(n, true);
        const LeafSpec s = leaf_spec(n, own);
        if (own == 0 && s.kv_bytes_per_tok == 0.0 && n.children.empty() && s.flops.per_row_ctx == 0.0) return -1;
        const int leaf = b.leaf(s);
        if (n.children.empty()) return leaf;
        std::vector<int> seq{leaf};
        for (const ModuleNode& c : n.children) seq.push_back(add(c));
        return b.sequence(seq);
      }
    }
  }
};

}  // namespace

TreeIndex TreeIndex::from_model_tree(const ModuleNode& root) {
  Builder b;
  const int r = FromTree{b}.add(root);
  return b.finish(r);
}

TreeIndex TreeIndex::synthetic(const SyntheticModelSpec& s) {
  Builder b;
  const double row = 4.0 * s.hidden;
  auto dense = [&](const std::string& name, uint64_t bytes, OpKind op, int layer, ObjectKind kind) {
    LeafSpec l;
    l.name = name;
    l.weight_bytes = bytes;
    l.op = op;
    l.dtype = s.dtype;
    l.physical_id = layer;
    l.flops.per_row = 2.0 * double(bytes) / s.bytes_per_param;
    l.port_bytes_per_row = row;
    l.act_bytes_per_row = 2.0 * row;
    l.scratch.per_row = 8.0 * row;
    l.kind = kind;
    return l;
  };
  std::vector<int> top;
  top.push_back(b.leaf(dense("embed", s.embed_bytes, OpKind::kEmbedHead, -1, ObjectKind::embed_weights)));
  std::vector<int> layers;
  for (int L = 0; L < s.layers; ++L) {
    const std::string lp = "layer." + std::to_string(L);
    LeafSpec attn = dense(lp + ".attn", s.attn_bytes, OpKind::kAttn, L, ObjectKind::dense_weights);
    attn.flops.per_row_ctx = 4.0 * s.n_heads * s.head_dim;
    attn.kv_bytes_per_tok = s.kv_bytes_per_tok;
    std::vector<int> seq{b.leaf(attn)};
    seq.push_back(b.leaf(dense(lp + ".moe.dense", s.dense_bytes, OpKind::kDense, L, ObjectKind::dense_weights)));
    if (s.experts > 0) {
      MoeSpec m;
      m.name = lp + ".moe";
      m.expert_bytes.assign(size_t(s.experts), s.expert_bytes);
      m.heat.resize(size_t(s.experts));
      // Zipf heat, each layer's ranking rotated so no two layers share their hot set.
      for (int e = 0; e < s.experts; ++e)
        m.heat[size_t((e + 37 * L) % s.experts)] = 1.0 / std::pow(double(e + 1), s.zipf);
      m.top_k = s.top_k;
      m.flops_per_pair = 2.0 * double(s.expert_bytes) / s.bytes_per_param;
      m.dtype = s.dtype;
      m.physical_id = L;
      m.act_bytes_per_row = 2.0 * row;
      m.port_bytes_per_row = row;
      m.scratch.per_row = double(s.top_k) * row;
      seq.push_back(b.moe(m));
    }
    layers.push_back(b.sequence(seq));
  }
  const int body = b.sequence(layers);
  top.push_back(s.loop_repeat > 1 ? b.loop(body, s.loop_repeat) : body);
  top.push_back(b.leaf(dense("head", s.head_bytes, OpKind::kEmbedHead, -1, ObjectKind::head_weights)));
  return b.finish(b.sequence(top));
}

}  // namespace flyx::plan
