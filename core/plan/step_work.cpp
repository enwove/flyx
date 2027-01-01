// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/step_work.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "core/interfaces/op_sizing.h"
#include "core/plan/expert_heat.h"

namespace flyx::plan {
namespace {

// What a native indexer changes on one full-context attention visit of `rows` rows whose last row sees
// `last_visible` positions (row i sees last_visible - rows + 1 + i): nothing (sparse false) while that row reads
// every position it sees; past the dense prefix, the rows' mean read (their SDPA pairs a row) and the union of their
// reads (the K/V positions read, an upper bound: KvIndexerSpec::rows_read_tokens).
struct NativeRead {
  bool sparse = false;
  double mean_tokens = 0.0;
  double union_tokens = 0.0;
};

NativeRead native_read(const interfaces::KvIndexerSpec* spec, const LayerStepGeometry& g, int64_t last_visible,
                       int rows) {
  NativeRead out;
  if (!spec || !spec->native || !spec->valid() || !g.has_attn || g.sliding_window > 0 || rows <= 0) return out;
  const int64_t last = std::max<int64_t>(last_visible, 1);
  if (spec->exact_read_tokens(last) >= last) return out;
  out.sparse = true;
  out.mean_tokens = spec->mean_read_tokens(last - rows + 1, rows);
  out.union_tokens = double(spec->rows_read_tokens(last, rows));
  return out;
}

// The positions a row whose context is `context` reads of visit `g`: its window's most, and one at least.
double seen_positions(const LayerStepGeometry& g, double context) {
  return g.sliding_window > 0 ? std::min(context, double(g.sliding_window)) : std::max(1.0, context);
}

// One attention visit's SDPA and exact K/V read, `rows` rows of a mean context of `context` whose last sees
// `last_visible` positions: every position each sees, or past the dense prefix of `native` (the visit's own selection;
// null: none) the rows' mean read and the union of their reads.
struct AttentionWork {
  double flops = 0.0;
  double kv_bytes = 0.0;
};

AttentionWork attention_work(const LayerStepGeometry& g, const interfaces::KvIndexerSpec* native, double context,
                             int64_t last_visible, int rows) {
  const double seen = seen_positions(g, context);
  const NativeRead own = native_read(native, g, last_visible, rows);
  const double paired = own.sparse ? std::min(seen, own.mean_tokens) : seen;
  const double read = own.sparse ? std::min(seen, own.union_tokens) : seen;
  return {4.0 * double(rows) * double(g.n_heads) * double(g.head_dim) * paired, g.kv_bytes_per_token * read};
}

bool is_dense(interfaces::ObjectKind k) {
  return k == interfaces::ObjectKind::dense_weights || k == interfaces::ObjectKind::embed_weights ||
         k == interfaces::ObjectKind::head_weights || k == interfaces::ObjectKind::drafter_weights;
}

uint64_t in_place_bytes(const interfaces::StepUse& u) {
  return u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes;
}

bool reads(const interfaces::StepUse& u) {
  return (uint8_t(u.access) & uint8_t(interfaces::Access::read)) != 0;
}

// visit(kind, use, its index) for each of a step's uses of an object the manifest has.
template <class Visit>
void each_use(const interfaces::ResourceManifest& m, const interfaces::ResourceStep& step, Visit visit) {
  for (size_t i = 0; i < step.uses.size(); ++i) {
    const interfaces::StepUse& u = step.uses[i];
    if (u.object >= 0 && size_t(u.object) < m.objects.size()) visit(m.objects[size_t(u.object)].kind, u, i);
  }
}

// What a step's uses state of the bytes priced here.
struct StepBytes {
  uint64_t dense = 0, experts = 0, kv_exact = 0, kv_draft = 0, rows = 0;
  int exact_uses = 0, draft_uses = 0;
  int tables_read = 0;  // embedding tables

  StepBytes(const interfaces::ResourceManifest& m, const interfaces::ResourceStep& step) {
    each_use(m, step, [this](interfaces::ObjectKind k, const interfaces::StepUse& u, size_t) {
      if (is_dense(k)) {
        dense += u.bytes;
        tables_read += k == interfaces::ObjectKind::embed_weights && reads(u);
      } else if (k == interfaces::ObjectKind::expert_group) {
        experts += u.bytes;
      } else if (k == interfaces::ObjectKind::kv_exact) {
        kv_exact += in_place_bytes(u);
        ++exact_uses;
      } else if (k == interfaces::ObjectKind::kv_draft) {
        kv_draft += u.bytes;
        ++draft_uses;
      } else if (k == interfaces::ObjectKind::row_result || k == interfaces::ObjectKind::feature_tap) {
        rows += u.bytes;
      }
    });
  }
};

// The split of a step's counted reads by use (StepWorkEstimate::use_read_bytes): read(kind, use) for each use that
// reads, and an entry only where a use itself states what the estimate counted for it: never for a geometry-only
// total (no use counted it), a pure-write use, or an activation.
template <class Read>
std::vector<double> split_by_use(const interfaces::ResourceManifest& m, const interfaces::ResourceStep& step,
                                 Read read) {
  std::vector<double> out(step.uses.size(), 0.0);
  each_use(m, step, [&](interfaces::ObjectKind k, const interfaces::StepUse& u, size_t i) {
    if (reads(u)) out[i] = read(k, u);
  });
  return out;
}

// The router's touch of a layer's experts in a round of `rows` rows, read where each expert is: from the device, or by
// where the layer's cold experts run.
struct ExpertReads {
  double device = 0.0;
  double cold = 0.0;
};

ExpertReads expert_reads(const LayerStepGeometry& g, const LayerResidency2D* l, const ExpertHeatTable* heat, int rows) {
  const double uniform = interfaces::op_sizing::expected_expert_touch_share(rows, g.moe_top_k, g.moe_n_experts);
  if (!l || l->total_experts <= 0 || l->resident_experts >= l->total_experts)
    return {g.moe_total_weight_bytes * uniform, 0.0};
  const double one = g.moe_total_weight_bytes / double(g.moe_n_experts);
  if (l->resident_expert_ids.empty() && l->host_expert_ids.empty())  // counts alone: each taken as an average share
    return {one * uniform * double(l->resident_experts),
            one * uniform * double(l->total_experts - l->resident_experts)};
  // Each expert is touched by a round with 1 - (1 - top_k * share)^rows, its share the router's (heat), else uniform.
  const bool skewed = heat && heat->has_signal(g.physical_layer);
  const auto touched = [&](int e) {
    const double share =
        skewed ? heat->expert_share(g.physical_layer, e, g.moe_n_experts) : 1.0 / double(g.moe_n_experts);
    return 1.0 - std::pow(1.0 - std::clamp(double(g.moe_top_k) * share, 0.0, 1.0), double(rows));
  };
  ExpertReads out;
  for (const int e : l->resident_expert_ids) out.device += one * touched(e);
  for (const int e : l->host_expert_ids) out.cold += one * touched(e);
  return out;
}

}  // namespace

std::shared_ptr<ExactStepWorkModel> ExactStepWorkModel::from_desc(const flyx_model_desc& d,
                                                                  std::span<const flyx_node> prefill_program,
                                                                  kv_storage::KvFormat kv_format) {
  auto m = std::make_shared<ExactStepWorkModel>();
  m->geo_ = step_geometry(d, prefill_program, kv_format);
  return m;
}

std::shared_ptr<ExactStepWorkModel> ExactStepWorkModel::from_model(const interfaces::Model& model,
                                                                   kv_storage::KvFormat kv_format) {
  return from_desc(model.desc(), model.prefill_program(), kv_format);
}

const LayerStepGeometry* ExactStepWorkModel::visit_of(const interfaces::ResourceStep& step) const {
  if (step.visit >= 0 && size_t(step.visit) < geo_.visits.size()) return &geo_.visits[size_t(step.visit)];
  if (step.physical_layer < 0 || size_t(step.physical_layer) >= geo_.first_visit.size()) return nullptr;
  const int visit = geo_.first_visit[size_t(step.physical_layer)];
  return visit >= 0 ? &geo_.visits[size_t(visit)] : nullptr;
}

StepWorkEstimate ExactStepWorkModel::estimate_step(const interfaces::ResourceManifest& manifest, int step_index,
                                                   int rows, int64_t ctx_pos) const {
  if (step_index < 0 || size_t(step_index) >= manifest.steps.size()) return {};
  const interfaces::ResourceStep& st = manifest.steps[size_t(step_index)];
  const int r = std::max(rows > 0 ? rows : st.rows, 1);
  const double hidden = double(std::max(geo_.hidden, 1));
  const StepBytes uses(manifest, st);
  // step_prices_as_prefill is the totals' own test (a stated prefill tail of a few rows included, not rows alone).
  // The reads are split by use on such a step only: a decode-priced step's callers price the totals, so the split
  // would allocate on that path for nothing.
  const bool prefill = step_prices_as_prefill(st, r);
  StepWorkEstimate out;
  out.act_bytes = uses.rows > 0 ? double(uses.rows) : (4.0 * double(r) * hidden * 2.0);

  if (st.kind == interfaces::StepKind::embed) {
    out.weight_read_bytes = double(r) * hidden * 2.0;  // row gather only
    out.compute_flops = double(r) * hidden;
    out.launch_count = 1;
    if (prefill && uses.tables_read == 1)  // the prompt's rows of one table; where several are read: no split
      out.use_read_bytes = split_by_use(manifest, st, [&](interfaces::ObjectKind k, const interfaces::StepUse&) {
        return k == interfaces::ObjectKind::embed_weights ? out.weight_read_bytes : 0.0;
      });
    return out;
  }
  if (st.kind == interfaces::StepKind::head) {
    const double head_rows = prefill ? 1.0 : double(r);  // prefill: the last row's logits
    out.weight_read_bytes = uses.dense > 0 ? double(uses.dense) : geo_.head_bytes;
    out.compute_flops =
        2.0 * head_rows * double(std::max(geo_.head_hidden, 1)) * double(std::max(geo_.head_vocab_out, 1));
    out.launch_count = 2;
    if (prefill && uses.dense > 0)
      out.use_read_bytes = split_by_use(manifest, st, [](interfaces::ObjectKind k, const interfaces::StepUse& u) {
        return is_dense(k) ? double(u.bytes) : 0.0;
      });
    return out;
  }
  const LayerStepGeometry* const g = visit_of(st);
  if (!g) return estimate_manifest_step_work(manifest, step_index, ctx_pos);

  // The K/V read: an indexed (Strata) visit's 2-bit draft and the slice it refines, capped by the full exact K/V; else
  // what the visit's attention reads by itself, its native indexer (the model's own selection) the manifest's per-visit
  // stamp where the manifest states any (ResourceManifest::kv_indexers), else the description's.
  const bool indexed = g->has_attn && uses.draft_uses > 0 && uses.kv_exact > 0;
  double kv_exact_read = double(uses.kv_exact);  // no attention: the state the step reads
  if (g->has_attn) {
    // `ctx_pos` is the caller's: a stated prefill step's absolute start from the speed paths, the live context on
    // decode.
    const int64_t start = std::max<int64_t>(ctx_pos, prefill ? 0 : 1);
    const interfaces::KvIndexerSpec* const native = indexed                        ? nullptr
                                                    : manifest.kv_indexers.empty() ? &g->native_indexer
                                                                                   : manifest.kv_indexer_of(st);
    const AttentionWork attn = attention_work(*g, native, prefill ? double(start) + 0.5 * double(r) : double(start),
                                              prefill ? start + int64_t(r) : start, r);
    out.attn_flops = attn.flops;
    kv_exact_read = indexed ? std::min(attn.kv_bytes, kv_exact_read) : attn.kv_bytes;
  }
  out.kv_read_bytes = kv_exact_read + (indexed ? double(uses.kv_draft) : 0.0);

  const double dense_bytes =
      uses.dense > 0 ? double(uses.dense) : (g->dense_weight_bytes + g->moe_router_and_shared_bytes);
  double gemm_flops = double(r) * (g->dense_flops_per_row + g->moe_router_and_shared_flops_per_row);
  double expert_bytes = 0.0, touch_share = 0.0;
  if (g->has_moe) {
    const double all_experts = uses.experts > 0 ? double(uses.experts) : g->moe_total_weight_bytes;
    touch_share = interfaces::op_sizing::expected_expert_touch_share(r, g->moe_top_k, g->moe_n_experts);
    expert_bytes = all_experts * touch_share;
    gemm_flops += double(r) * double(g->moe_top_k) * g->moe_flops_per_route;
    out.moe_flops_per_route = g->moe_flops_per_route;
    out.moe_hidden = g->moe_hidden;
    out.moe_top_k = g->moe_top_k;
    out.moe_n_experts = g->moe_n_experts;
    out.moe_expert_bytes_one = all_experts / double(std::max(g->moe_n_experts, 1));
  }
  out.weight_read_bytes = dense_bytes + expert_bytes;
  out.compute_flops = gemm_flops + out.attn_flops;
  out.launch_count = std::max(g->dense_launches, 1);
  if (!prefill) return out;
  // Dense uses their bytes and routed groups their touched share.  Exact K/V: a single use takes the counted read;
  // several take their own stated amounts only where those sum to the counted total, otherwise the split would be a
  // guess and the bytes stay in device memory.  The draft takes its bytes only where the read above counted them.
  const bool stated = kv_exact_read == double(uses.kv_exact);
  out.use_read_bytes = split_by_use(manifest, st, [&](interfaces::ObjectKind k, const interfaces::StepUse& u) {
    if (is_dense(k)) return double(u.bytes);
    if (k == interfaces::ObjectKind::expert_group) return double(u.bytes) * touch_share;
    if (k == interfaces::ObjectKind::kv_exact)
      return uses.exact_uses == 1 ? kv_exact_read : stated ? double(in_place_bytes(u)) : 0.0;
    return k == interfaces::ObjectKind::kv_draft && indexed ? double(u.bytes) : 0.0;
  });
  return out;
}

void ExactStepWorkModel::model_summary(double* out_active_decode_bytes, double* out_flops_per_row,
                                       uint64_t* out_total_weight_bytes) const {
  double dec_bytes = geo_.head_bytes;
  double flops_per_row = 2.0 * double(geo_.head_hidden) * double(geo_.head_vocab_out);
  for (const auto& g : geo_.visits) {
    dec_bytes += g.dense_weight_bytes + g.moe_router_and_shared_bytes;
    flops_per_row += g.dense_flops_per_row + g.moe_router_and_shared_flops_per_row;
    if (g.has_moe) {
      const double share = double(g.moe_top_k) / double(std::max(g.moe_n_experts, 1));
      dec_bytes += g.moe_total_weight_bytes * share;
      flops_per_row += double(g.moe_top_k) * g.moe_flops_per_route;
    }
  }
  if (out_active_decode_bytes) *out_active_decode_bytes = dec_bytes;
  if (out_flops_per_row) *out_flops_per_row = flops_per_row;
  if (out_total_weight_bytes) *out_total_weight_bytes = geo_.weight_bytes;
}

PrefillPassWork ExactStepWorkModel::prefill_pass_work(int rows, int64_t pos_begin, int slice_rows) const {
  PrefillPassWork out;
  if (rows <= 0) return out;
  const int slice = (slice_rows > 0 && slice_rows < rows) ? slice_rows : rows;
  // Each slice at its own absolute start, with estimate_step's prefill formulas (a step's context: its start + half its
  // rows, window-capped), so the sum is what pricing summed over the pass's layer steps.
  for (int done = 0; done < rows; done += slice) {
    const int r = std::min(slice, rows - done);
    const double rr = double(r);
    const int64_t start = std::max<int64_t>(pos_begin, 0) + done;
    double gemm = 0.0;
    for (const auto& g : geo_.visits) {
      gemm += rr * (g.dense_flops_per_row + g.moe_router_and_shared_flops_per_row);
      if (g.has_moe) gemm += rr * double(g.moe_top_k) * g.moe_flops_per_route;
      if (g.has_attn)
        out.attn_flops += attention_work(g, &g.native_indexer, double(start) + 0.5 * rr, start + r, r).flops;
    }
    out.gemm_flops += gemm;
    if (r != slice) {
      out.tail_rows = r;
      out.tail_gemm_flops = gemm;
    }
  }
  out.head_flops = 2.0 * double(geo_.head_hidden) * double(geo_.head_vocab_out);
  out.held_bytes = geo_.head_bytes + double(rows) * double(std::max(geo_.hidden, 1)) * 2.0;  // + the embed gather
  return out;
}

double ExactStepWorkModel::prefill_pass_flops(int rows, int64_t pos_begin) const {
  const PrefillPassWork w = prefill_pass_work(rows, pos_begin, rows);
  return w.gemm_flops + w.attn_flops + w.head_flops;
}

DecodeRoundReads ExactStepWorkModel::decode_round_reads(int rows, int64_t ctx_pos,
                                                       std::span<const LayerResidency2D> layers,
                                                       const ExpertHeatTable* heat, int64_t kv_device_positions) const {
  DecodeRoundReads out;
  // The embedding and head entries frame the layers' (UnifiedPlan::layers); with fewer than two there is no frame.
  const bool framed = layers.size() >= 2;
  std::unordered_map<int, const LayerResidency2D*> by_layer;
  for (const LayerResidency2D& l : framed ? layers.subspan(1, layers.size() - 2) : layers)
    if (l.physical_layer >= 0) by_layer.emplace(l.physical_layer, &l);
  const auto dense = [&out](double bytes, bool on_device) {
    (on_device ? out.hbm_bytes : out.host_read_bytes) += bytes;
  };
  dense(geo_.head_bytes, !framed || layers.back().dense_on_device);

  const double context = double(std::max<int64_t>(ctx_pos, 1));
  for (const LayerStepGeometry& g : geo_.visits) {
    const auto it = by_layer.find(g.physical_layer);
    const LayerResidency2D* const l = it != by_layer.end() ? it->second : nullptr;
    dense(g.dense_weight_bytes + g.moe_router_and_shared_bytes, !l || l->dense_on_device);
    if (g.has_moe && g.moe_n_experts > 0) {
      const ExpertReads experts = expert_reads(g, l, heat, std::max(rows, 1));
      out.hbm_bytes += experts.device;
      (l && l->cold_on_cpu ? out.cpu_cold_bytes : out.host_read_bytes) += experts.cold;
    }
    if (g.has_attn) {
      const double bytes = attention_work(g, &g.native_indexer, context, ctx_pos, 1).kv_bytes;
      // The positions this visit reads are the last ones it sees; those past the device's part are in host memory.
      const double seen = seen_positions(g, context);
      double host_share = 0.0;
      if (kv_device_positions >= 0)
        host_share = std::clamp((context - std::max(context - seen, double(kv_device_positions))) / seen, 0.0, 1.0);
      out.hbm_bytes += bytes * (1.0 - host_share);
      out.host_read_bytes += bytes * host_share;
    }
  }
  return out;
}

EstimateWorkForStepFn ExactStepWorkModel::make_planner_callback() const {
  auto self = shared_from_this();
  return [self](const interfaces::ResourceManifest& manifest, int step_idx, int rows, int64_t ctx_pos) {
    return self->estimate_step(manifest, step_idx, rows, ctx_pos);
  };
}

}  // namespace flyx::plan
