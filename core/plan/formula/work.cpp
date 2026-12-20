// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/rates.h"

#include "core/interfaces/op_sizing.h"
#include <limits>
#include <numeric>
namespace flyx::plan {
using namespace interfaces;
int64_t step_pricing_position(const ResourceStep& s, int64_t fallback) {
  return s.stated_prefill() ? s.pos_begin : fallback;
}
bool step_prices_as_prefill(const ResourceStep& s, int rows) {
  return s.pos_begin < 0 ? rows > FLYX_MAX_ROWS : s.stated_prefill();
}
StepWorkEstimate estimate_manifest_step_work(const ResourceManifest& m, int i, int64_t pos) {
  StepWorkEstimate w;
  if (size_t(i) >= m.steps.size()) return w;
  auto& s = m.steps[i];
  int rows = std::max(1, s.rows);
  bool many = step_prices_as_prefill(s, rows);
  auto ctx = step_pricing_position(s, pos);
  w.use_read_bytes.reserve(s.uses.size());
  for (auto& u : s.uses) {
    double b = double(u.read_in_place_bytes ? u.read_in_place_bytes : u.bytes);
    if (u.access == Access::write) b = 0;
    w.use_read_bytes.push_back(b);
    if (size_t(u.object) >= m.objects.size()) continue;
    auto& o = m.objects[u.object];
    if (is_weight_object_kind(o.kind)) {
      w.weight_read_bytes += b;
      if (s.kind != StepKind::embed) w.compute_flops += 2.5 * b * (many && s.kind == StepKind::head ? 1 : rows);
    } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) {
      w.kv_read_bytes += b;
      if (o.kind == ObjectKind::kv_exact) {
        double tokens = ctx + (many ? .5 * rows : 0.);
        if (auto idx = m.kv_indexer_of(s)) tokens = idx->mean_read_tokens(ctx + 1, rows);
        w.attn_flops += rows * tokens * 512.;
      }
    } else {
      w.act_bytes += b;
      w.use_read_bytes.back() = 0;
    }
  }
  if (s.kind == StepKind::layer && !w.attn_flops) w.attn_flops = rows * (ctx + (many ? .5 * rows : 0)) * 512.;
  return w;
}
bool build_step_speeds_from_hardware(const ResourceManifest& m, const HardwareProbe& hw,
                                     const StepWorkEstimateFn& estimate, StepCosts* out, std::string* err,
                                     const ExpertHeatTable* heat, int launch_rows) {
  if (!out || !hw.valid()) {
    if (err) *err = "missing hardware rates";
    return false;
  }
  StepCosts c;
  c.pcie_h2d_bytes_per_ms = hw.pcie_h2d_bytes_per_ms;
  c.pcie_d2h_bytes_per_ms = hw.pcie_d2h_bytes_per_ms;
  c.pcie_mapped_bytes_per_ms = hw.mapped_read_bytes_per_ms();
  c.host_ddr_bytes_per_ms = std::max(hw.effective_host_ddr_bytes_per_ms(), c.pcie_mapped_bytes_per_ms);
  c.stage_bytes_per_ms = hw.stage_bytes_per_ms;
  c.decode_pageable_copy_bytes_per_ms = hw.decode_copy_bytes_per_ms;
  c.host_pin_alloc_bytes_per_ms = hw.host_pin_alloc_bytes_per_ms;
  c.vmm = hw.vmm;
  c.cpu_bytes_per_ms = hw.cpu_cold_bytes_per_ms;
  // The walk coalesces repeated reads per slice. Explicit in-place bytes override
  // only that slice's extent, and its HBM credit cannot exceed the mapped read.
  struct Slice {
    uint64_t lo = 0, hi = 0, in_place = 0;
    double read = 0;
    uint64_t mapped() const { return in_place ? in_place : hi - lo; }
    double credit() const { return std::min(read, double(mapped())); }
  };
  struct PerObject {
    size_t index = 0;
    int slice = 0;
    Slice first;
  };
  std::vector<PerObject> credits;
  int64_t begin = 0;
  int chunk = 0, max_rows = 0;
  for (int i = 0; i < int(m.steps.size()); ++i) {
    auto& s = m.steps[i];
    int rows = launch_rows > 0 ? launch_rows : std::max(1, s.rows);
    if (s.chunk != chunk) {
      begin += max_rows;
      max_rows = 0;
      chunk = s.chunk;
    }
    max_rows = std::max(max_rows, rows * (s.slice + 1));
    auto pos = step_pricing_position(s, begin);
    auto work = estimate ? estimate(i, rows, pos) : estimate_manifest_step_work(m, i, pos);
    auto& access = c.accesses.emplace_back();
    access.kv_bytes = work.kv_read_bytes;
    if (c.cpu_bytes_per_ms > 0) access.cpu_start_ms = hw.price_host_compute_ms(0, uint64_t(work.row_handoff_bytes));
    if (work.moe_n_experts > 0 && work.moe_top_k > 0) {
      // The work estimate assumes uniform routing. Replace just that portion
      // with distinct experts touched by these rows, once per step.
      double prior = 0;
      for (auto& u : s.uses)
        if (size_t(u.object) < m.objects.size() && m.objects[u.object].kind == ObjectKind::expert_group)
          prior += std::max(0., m.objects[u.object].prior_heat);
      const auto uniform = double(work.moe_top_k) / work.moe_n_experts;
      auto touch = [rows](double p) { return 1 - std::pow(std::clamp(1 - p, 0., 1.), rows); };
      double expert_bytes = 0, touched_bytes = 0;
      for (size_t j = 0; j < s.uses.size(); ++j) {
        auto& u = s.uses[j];
        if (size_t(u.object) >= m.objects.size()) continue;
        auto& o = m.objects[u.object];
        if (o.kind != ObjectKind::expert_group) continue;
        const auto count = std::max(1u, o.expert_count);
        double probability = uniform;
        if (heat && heat->has_signal(o.owner.index))
          probability = heat->heat_share(o.owner.index, o.expert_first, count) * work.moe_top_k / count;
        else if (prior > 0)
          probability = std::max(0., o.prior_heat) * work.moe_top_k / (prior * count);
        const double bytes = double(u.bytes) * touch(probability);
        access.experts.push_back({o.id, bytes});
        expert_bytes += double(u.bytes);
        touched_bytes += bytes;
        if (j < work.use_read_bytes.size()) work.use_read_bytes[j] = bytes;
      }
      // Subtract the uniform estimate once, in the same order it was formed.
      work.weight_read_bytes = (work.weight_read_bytes - expert_bytes * touch(uniform)) + touched_bytes;
    }
    auto p = hw.step_compute_parts(work, rows);
    c.step_compute_ms.push_back(p.priced_ms);
    c.step_parts.push_back(p);
    c.hbm_credit_begin.push_back(uint32_t(c.hbm_credits.size()));
    auto refuse = [&](std::string why) {
      if (err) *err = "step " + std::to_string(i) + ": " + why;
      return false;
    };
    const bool attributed = !work.use_read_bytes.empty();
    if (attributed && work.use_read_bytes.size() != s.uses.size())
      return refuse("attribution entries for " + std::to_string(s.uses.size()) + " uses");
    if (!attributed) {
      if (!s.uses.empty()) ++c.hbm_unattributed_steps;
      continue;
    }
    double totals[2]{};
    const auto begin = c.hbm_credits.size();
    std::map<std::pair<int, int>, Slice> extra;
    if (credits.empty()) credits.resize(m.objects.size());
    for (size_t j = 0; j < s.uses.size(); ++j) {
      auto& u = s.uses[j];
      if (size_t(u.object) >= m.objects.size()) return refuse("invalid object");
      auto k = m.objects[u.object].kind;
      const bool kv = k == ObjectKind::kv_exact || k == ObjectKind::kv_draft;
      double read = work.use_read_bytes[j];
      if (!std::isfinite(read) || read < 0.) return refuse("attributed bytes negative or not finite");
      if (!kv && !is_weight_object_kind(k) && read > 0) return refuse("object is neither weights nor K/V");
      totals[kv] += read;
      auto& slot = credits[u.object];
      // One-based indices let the next step reuse the table without clearing it.
      if (slot.index <= begin) {
        c.hbm_credits.push_back({u.object, kv, 0, 0});
        slot = {c.hbm_credits.size(), u.slice};
      }
      auto& credit = c.hbm_credits[slot.index - 1];
      auto& slice = slot.slice == u.slice ? slot.first : extra[{u.object, u.slice}];
      credit.mapped_bytes -= slice.mapped();
      credit.credit_bytes -= slice.credit();
      slice.read += read;
      slice.in_place += u.read_in_place_bytes;
      if (u.bytes) {
        slice.lo = slice.hi ? std::min(slice.lo, u.offset) : u.offset;
        slice.hi = std::max(slice.hi, u.offset + u.bytes);
      }
      credit.mapped_bytes += slice.mapped();
      credit.credit_bytes += slice.credit();
    }
    // Reading each fractional share and multiplying the full bank by the share
    // differ by up to a rounding error per addition, scaled by the bank size.
    const double roundoff = (s.uses.size() + 1) * std::numeric_limits<double>::epsilon();
    auto exceeds = [roundoff](double sum, double bytes) {
      return !std::isfinite(sum) || sum > bytes + bytes * roundoff;
    };
    if (exceeds(totals[0], p.weight_bytes)) return refuse("attributed more than weight_read_bytes");
    if (exceeds(totals[1], p.kv_bytes)) return refuse("attributed more than kv_read_bytes");
  }
  c.hbm_credit_begin.push_back(uint32_t(c.hbm_credits.size()));
  *out = std::move(c);
  return true;
}
std::shared_ptr<ExactStepWorkModel> ExactStepWorkModel::from_model(const Model& m, bool fp8) {
  return from_desc(m.desc(), m.prefill_program(), fp8);
}
std::shared_ptr<ExactStepWorkModel> ExactStepWorkModel::from_desc(const flyx_model_desc& d,
                                                                  std::span<const flyx_node> program, bool fp8) {
  auto result = std::make_shared<ExactStepWorkModel>();
  auto& model = *result;
  model.hidden_ = d.hidden;
  auto bytes = [&](int id) {
    if (id < 0 || id >= d.n_weights) return uint64_t{};
    auto& w = d.weights[id];
    uint64_t n = 0;
    for (auto t : {w.t, w.scale, w.scale2})
      if (t) n += t->nbytes;
    return n;
  };
  for (int i = 0; i < d.n_weights; ++i) model.total_unique_weight_bytes_ += bytes(i);
  std::vector<int> order;
  for (auto& node : program)
    if (node.kind == FLYX_NODE_RUN && node.block >= 0 && node.block < d.n_blocks) order.push_back(node.block);
  if (order.empty()) {
    order.resize(d.n_blocks);
    std::iota(order.begin(), order.end(), 0);
  }
  std::map<int, int> ids;
  for (int id : order) {
    const auto& b = d.blocks[id];
    if (b.kind == FLYX_BLOCK_EMBED) {
      model.embed_bytes_ = double(bytes(b.embed.table));
      continue;
    }
    if (b.kind == FLYX_BLOCK_HEAD) {
      model.head_hidden_ = b.head.hidden;
      model.head_vocab_out_ = b.head.vocab_out > 0 ? b.head.vocab_out : b.head.vocab;
      model.head_bytes_ = double(bytes(b.head.w));
      continue;
    }
    if (b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_REL_ATTN || b.kind == FLYX_BLOCK_GDN) {
      auto [it, added] = ids.emplace(id, int(ids.size()));
      if (added) model.phys_to_visit_.push_back(int(model.visits_.size()));
      model.visits_.emplace_back().physical_layer = it->second;
    }
    if (model.visits_.empty() && (b.kind == FLYX_BLOCK_MLP || b.kind == FLYX_BLOCK_MOE)) {
      model.phys_to_visit_.push_back(0);
      model.visits_.emplace_back().physical_layer = 0;
    }
    if (model.visits_.empty()) continue;
    auto& l = model.visits_.back();
    // Fused projections and parameter-free operations make tensor count a
    // poor estimate of launch count. Charge the operations in each block.
    auto dense = [&](std::initializer_list<int> weights, double flops, int launches) {
      for (int j : weights) l.dense_weight_bytes += double(bytes(j));
      l.dense_flops_per_row += flops;
      l.dense_launches += launches;
    };
    auto attention = [&](auto& a) {
      l.has_attn = true;
      l.n_heads = a.n_heads;
      l.n_kv = a.n_kv;
      l.head_dim = a.head_dim;
      l.sliding_window = a.window;
      l.kv_bytes_per_token = 2. * a.n_kv * a.head_dim * (fp8 ? 1 : 2);
      if constexpr (requires { a.has_indexer; })
        if (a.has_indexer) l.native_indexer = KvIndexerSpec::grouped_indexer_of_budget(a.group_size, a.token_budget);
      dense({a.q, a.k, a.v, a.o}, 4. * a.hidden * a.head_dim * (a.n_heads + a.n_kv), 4);
    };
    switch (b.kind) {
      case FLYX_BLOCK_ATTN: {
        const auto& a = b.attn;
        attention(a);
        const bool gate = a.gate == FLYX_GATE_SEPARATE;
        dense({a.norm.w, a.q_norm.w, a.k_norm.w, a.has_post_norm ? a.post_norm.w : -1, gate ? a.gate_w : -1},
              gate ? 2. * a.hidden * a.n_heads * a.head_dim : 0., 0);
        break;
      }
      case FLYX_BLOCK_REL_ATTN: {
        const auto& a = b.rel_attn;
        attention(a);
        dense({a.gate, a.rel, a.q_norm_in.w, a.k_norm_in.w, a.v_norm_in.w, a.k_conv, a.v_conv, a.post_conv,
               a.k_conv_proj, a.v_conv_proj},
              2. * a.hidden * a.n_heads * (a.d_rel + (a.gate >= 0 ? a.head_dim : 0)), 1);
        break;
      }
      case FLYX_BLOCK_GDN: {
        auto& g = b.gdn;
        dense({g.qkv, g.z, g.b, g.a, g.out, g.conv_w, g.norm.w, g.out_norm.w},
              2. * g.hidden * (2. * g.nk * g.dk + 3. * g.nv * g.dv + 2 * g.nv), 4);
        break;
      }
      case FLYX_BLOCK_MLP: {
        auto& a = b.mlp;
        dense({a.gate, a.up, a.down, a.norm.w, a.has_post_norm ? a.post_norm.w : -1}, 6. * a.hidden * a.inter, 3);
        break;
      }
      case FLYX_BLOCK_MOE: {
        auto& a = b.moe;
        l.has_moe = true;
        l.moe_hidden = a.hidden;
        l.moe_inter = a.inter;
        l.moe_n_experts = a.n_experts;
        l.moe_top_k = a.top_k;
        const auto gu = a.gate_up >= 0 ? bytes(a.gate_up) : bytes(a.gate) + bytes(a.up);
        l.moe_total_weight_bytes = double(gu + bytes(a.down));
        l.moe_one_expert_bytes = l.moe_total_weight_bytes / std::max(1, a.n_experts);
        l.moe_flops_per_route = 6. * a.hidden * a.inter;
        l.moe_router_and_shared_bytes = double(bytes(a.router) + bytes(a.norm.w));
        l.moe_router_and_shared_flops_per_row = 2. * a.hidden * a.n_experts;
        if (a.has_shared && a.shared_inter > 0) {
          l.moe_router_and_shared_bytes += double(bytes(a.shared_gate) + bytes(a.shared_up) + bytes(a.shared_down));
          l.moe_router_and_shared_flops_per_row += 6. * a.hidden * a.shared_inter;
        }
        l.dense_launches += 4;
        break;
      }
      default:
        ++l.dense_launches;
        break;
    }
  }
  return result;
}
namespace {
double touched(const LayerStepGeometry& l, int rows) {
  return l.moe_total_weight_bytes * op_sizing::expected_expert_touch_share(rows, l.moe_top_k, l.moe_n_experts);
}
double dense_bytes(const LayerStepGeometry& l) { return l.dense_weight_bytes + l.moe_router_and_shared_bytes; }
double flops(const LayerStepGeometry& l) {
  return l.dense_flops_per_row + l.moe_router_and_shared_flops_per_row + l.moe_top_k * l.moe_flops_per_route;
}
}  // namespace
StepWorkEstimate ExactStepWorkModel::estimate_step(const ResourceManifest& m, int i, int rows, int64_t pos) const {
  if (size_t(i) >= m.steps.size()) return {};
  const auto& s = m.steps[i];
  bool span = step_prices_as_prefill(s, rows);
  pos = step_pricing_position(s, pos);
  StepWorkEstimate w;
  int visit = s.visit;
  if (size_t(visit) >= visits_.size() && size_t(s.physical_layer) < phys_to_visit_.size())
    visit = phys_to_visit_[s.physical_layer];
  double dense = 0, experts = 0, exact = 0, draft = 0;
  int plane_count = 0, embed_count = 0;
  for (auto& u : s.uses)
    if (size_t(u.object) < m.objects.size()) {
      auto kind = m.objects[u.object].kind;
      double read = double(u.read_in_place_bytes ? u.read_in_place_bytes : u.bytes);
      if (kind == ObjectKind::kv_exact) {
        exact += read;
        ++plane_count;
      } else if (kind == ObjectKind::kv_draft)
        draft += read;
      else if (kind == ObjectKind::expert_group)
        experts += double(u.bytes);
      else if (is_weight_object_kind(kind)) {
        dense += double(u.bytes);
        embed_count += kind == ObjectKind::embed_weights;
      }
    }
  if (s.kind == StepKind::embed && embed_count > 1) return w;
  double share = 1.;
  if (s.kind == StepKind::head) {
    w.weight_read_bytes = dense ? dense : head_bytes_;
    w.launch_count = 2;
    w.compute_flops = 2. * head_hidden_ * head_vocab_out_ * (span ? 1 : rows);
  } else if (s.kind == StepKind::embed)
    w.weight_read_bytes = double(hidden_) * rows * 2;
  else if (s.kind == StepKind::layer && size_t(visit) < visits_.size()) {
    auto& l = visits_[visit];
    share = op_sizing::expected_expert_touch_share(rows, l.moe_top_k, l.moe_n_experts);
    w.weight_read_bytes = (dense ? dense : dense_bytes(l)) + (experts ? share * experts : touched(l, rows));
    w.compute_flops = flops(l) * rows;
    w.launch_count = std::max(l.dense_launches, 1);
    w.act_bytes = double(hidden_) * rows * 4;
    double ctx = pos + (span ? .5 * rows : 0);
    if (l.sliding_window > 0) ctx = std::min(ctx, double(l.sliding_window));
    auto idx = m.kv_indexer_of(s);
    if (m.kv_indexers.empty() && (l.native_indexer.native && l.native_indexer.valid())) idx = &l.native_indexer;
    if (idx && !draft) ctx = span ? idx->mean_read_tokens(pos + 1, rows) : double(idx->exact_read_tokens(pos));
    w.attn_flops = 4. * l.n_heads * l.head_dim * rows * ctx;
    w.kv_read_bytes = l.kv_bytes_per_token * ctx;
    if (draft && exact) w.kv_read_bytes = std::min(exact, w.kv_read_bytes) + draft;
    w.moe_expert_bytes_one = l.moe_one_expert_bytes;
    w.moe_n_experts = l.moe_n_experts;
    w.moe_top_k = l.moe_top_k;
    w.moe_flops_per_route = l.moe_flops_per_route;
    w.moe_hidden = l.moe_hidden;
  } else
    return estimate_manifest_step_work(m, i, pos);
  if (span)
    for (auto& u : s.uses) {
      double read = 0;
      if (size_t(u.object) < m.objects.size() && u.access != Access::write) {
        auto kind = m.objects[u.object].kind;
        auto bytes = double(u.read_in_place_bytes ? u.read_in_place_bytes : u.bytes);
        if (kind == ObjectKind::kv_exact) {
          if (plane_count == 1)
            read = w.kv_read_bytes - draft;
          else if (exact == w.kv_read_bytes - draft)
            read = bytes;
        } else if (kind == ObjectKind::kv_draft && exact)
          read = bytes;
        else if (kind == ObjectKind::expert_group)
          read = double(u.bytes) * share;
        else if (kind == ObjectKind::embed_weights && s.kind == StepKind::embed)
          read = embed_count == 1 ? w.weight_read_bytes : 0;
        else if (is_weight_object_kind(kind))
          read = double(u.bytes);
      }
      w.use_read_bytes.push_back(read);
    }
  w.compute_flops += w.attn_flops;
  return w;
}
EstimateWorkForStepFn ExactStepWorkModel::make_planner_callback() const {
  return [self = shared_from_this()](auto& m, int i, int r, int64_t pos) { return self->estimate_step(m, i, r, pos); };
}
double ExactStepWorkModel::active_decode_weight_bytes(int rows) const {
  double b = head_bytes_;
  for (auto& l : visits_) b += dense_bytes(l) + touched(l, rows);
  return b;
}
double ExactStepWorkModel::decode_kv_read_bytes(int64_t pos) const {
  double b = 0;
  for (auto& l : visits_) {
    auto tokens = l.sliding_window ? std::min<int64_t>(pos, l.sliding_window) : pos;
    b += l.kv_bytes_per_token *
         ((l.native_indexer.native && l.native_indexer.valid()) ? l.native_indexer.exact_read_tokens(tokens) : tokens);
  }
  return b;
}
void ExactStepWorkModel::model_summary(double* active, double* f, uint64_t* total) const {
  if (active) *active = active_decode_weight_bytes(1);
  if (total) *total = total_unique_weight_bytes_;
  if (f) {
    *f = 2. * head_hidden_ * head_vocab_out_;
    for (auto& l : visits_) *f += flops(l);
  }
}
RowPassWork ExactStepWorkModel::prefill_pass_work(int rows, int64_t pos, int slice) const {
  RowPassWork p;
  double per = 0;
  p.head_flops = 2. * head_hidden_ * head_vocab_out_;
  for (auto& l : visits_) {
    per += flops(l);
    double seen = double(pos) + .5 * rows;
    if ((l.native_indexer.native && l.native_indexer.valid())) seen = l.native_indexer.mean_read_tokens(pos + 1, rows);
    if (l.sliding_window) seen = std::min(seen, double(l.sliding_window));
    p.attn_flops += 4. * rows * l.n_heads * l.head_dim * seen;
  }
  p.gemm_flops = per * rows;
  if (slice > 0) {
    p.tail_rows = rows % slice;
    p.tail_gemm_flops = p.tail_rows * per;
  }
  p.held_bytes = head_bytes_ + double(hidden_) * rows * 2;
  return p;
}
double ExactStepWorkModel::prefill_pass_flops(int rows, int64_t pos) const {
  auto p = prefill_pass_work(rows, pos, rows);
  return p.gemm_flops + p.attn_flops + p.head_flops;
}
DecodeRoundReads ExactStepWorkModel::decode_round_reads(int rows, int64_t ctx, std::span<const LayerResidency2D> layers,
                                                        const ExpertHeatTable* heat, int64_t cap) const {
  DecodeRoundReads b;
  b.hbm_bytes = active_decode_weight_bytes(rows) + decode_kv_read_bytes(ctx);
  if (cap >= 0 && cap < ctx) b.host_read_bytes = decode_kv_read_bytes(ctx) - decode_kv_read_bytes(cap);
  if (!layers.empty() && !layers.back().dense_on_device) b.host_read_bytes += head_bytes_;
  for (auto& l : visits_)
    for (auto& x : layers)
      if (x.physical_layer == l.physical_layer) {
        if (!x.dense_on_device) b.host_read_bytes += dense_bytes(l);
        double hot = double(x.resident_experts) / std::max(1, x.total_experts);
        if (heat && heat->has_signal(x.physical_layer) && !x.resident_expert_ids.empty()) {
          hot = 0;
          for (int id : x.resident_expert_ids) hot += heat->expert_share(x.physical_layer, id, x.total_experts);
        }
        (x.cold_on_cpu ? b.cpu_cold_bytes : b.host_read_bytes) += touched(l, rows) * std::clamp(1. - hot, 0., 1.);
        break;
      }
  b.hbm_bytes -= b.host_read_bytes + b.cpu_cold_bytes;
  return b;
}
}  // namespace flyx::plan
