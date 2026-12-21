// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/step_work.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>

#include "core/interfaces/op_sizing.h"
#include "core/plan/expert_heat.h"

namespace flyx::plan {
namespace {

double weight_entry_bytes(const flyx_model_desc& d, int w) {
  if (w < 0 || w >= d.n_weights || !d.weights[w].t) return 0.0;
  double b = double(d.weights[w].t->nbytes);
  if (d.weights[w].scale) b += double(d.weights[w].scale->nbytes);
  if (d.weights[w].scale2) b += double(d.weights[w].scale2->nbytes);
  return b;
}

bool is_layer_opener(int32_t k) {
  return k == FLYX_BLOCK_ATTN || k == FLYX_BLOCK_REL_ATTN || k == FLYX_BLOCK_GDN;
}

bool is_ffn_block(int32_t k) {
  return k == FLYX_BLOCK_MLP || k == FLYX_BLOCK_MOE;
}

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

}  // namespace

std::shared_ptr<ExactStepWorkModel> ExactStepWorkModel::from_desc(const flyx_model_desc& d,
                                                                  std::span<const flyx_node> prefill_program,
                                                                  kv_storage::KvFormat kv_format) {
  auto m = std::make_shared<ExactStepWorkModel>();
  m->hidden_ = std::max(d.hidden, 0);
  for (int32_t w = 0; w < d.n_weights; ++w) {
    m->total_unique_weight_bytes_ += uint64_t(weight_entry_bytes(d, w));
  }

  // Build ordered run list from prefill_program() (preserving looped architectures like Inkling-2-Mini cleanly),
  // falling back to sequential block order when prefill_program is empty (synthetic tests).
  std::vector<int32_t> run_blocks;
  if (!prefill_program.empty()) {
    run_blocks.reserve(prefill_program.size());
    for (const flyx_node& n : prefill_program) {
      if (n.kind == FLYX_NODE_RUN && n.block >= 0 && n.block < d.n_blocks) {
        run_blocks.push_back(n.block);
      }
    }
  } else {
    run_blocks.reserve(size_t(std::max(d.n_blocks, 0)));
    for (int32_t i = 0; i < d.n_blocks; ++i) run_blocks.push_back(i);
  }

  auto kv_tok_bytes = [&](int n_kv, int hd) -> double {
    const uint64_t data = 2ull * kv_storage::row_bytes(n_kv, hd, kv_format);
    const uint64_t extra = kv_format == kv_storage::KvFormat::nvfp4 ? 2ull * kv_storage::scale_row_bytes(n_kv, kv_format) : 0ull;
    return double(data + extra);
  };

  // Map distinct opener/FFN blocks to canonical physical layer indices (first-seen order of distinct layer blocks).
  std::unordered_map<int32_t, int> opener_to_phys;
  int next_phys = 0;
  LayerStepGeometry* cur = nullptr;
  // A wide residual's READ runs right before its body: the visit the body opens takes its weights and launch.
  double read_ahead_bytes = 0.0;
  int read_ahead_launches = 0;
  auto start_visit = [&](int32_t block_idx) -> LayerStepGeometry& {
    auto [it, inserted] = opener_to_phys.emplace(block_idx, next_phys);
    if (inserted) ++next_phys;
    LayerStepGeometry g;
    g.physical_layer = it->second;
    g.dense_weight_bytes = std::exchange(read_ahead_bytes, 0.0);
    g.dense_launches = std::exchange(read_ahead_launches, 0);
    m->visits_.push_back(g);
    if (g.physical_layer >= int(m->phys_to_visit_.size())) {
      m->phys_to_visit_.resize(size_t(g.physical_layer + 1), -1);
    }
    if (m->phys_to_visit_[size_t(g.physical_layer)] < 0) {
      m->phys_to_visit_[size_t(g.physical_layer)] = int(m->visits_.size()) - 1;
    }
    return m->visits_.back();
  };

  for (size_t at = 0; at < run_blocks.size(); ++at) {
    const int32_t bi = run_blocks[at];
    const flyx_block& blk = d.blocks[bi];
    switch (blk.kind) {
      case FLYX_BLOCK_EMBED:
        m->embed_bytes_ += weight_entry_bytes(d, blk.embed.table);
        if (blk.embed.has_norm) m->embed_bytes_ += weight_entry_bytes(d, blk.embed.norm.w);
        if (blk.embed.hidden > 0) m->hidden_ = blk.embed.hidden;
        break;
      case FLYX_BLOCK_HEAD:
        m->head_hidden_ = blk.head.hidden > 0 ? blk.head.hidden : m->hidden_;
        m->head_vocab_out_ = blk.head.vocab_out > 0 ? blk.head.vocab_out : blk.head.vocab;
        m->head_bytes_ += weight_entry_bytes(d, blk.head.w) + weight_entry_bytes(d, blk.head.norm.w);
        break;
      case FLYX_BLOCK_HC: {
        const auto& h = blk.hc;
        if (h.phase != FLYX_HC_READ && h.phase != FLYX_HC_WRITE) {
          if (cur) cur->dense_launches += 1;  // EXPAND, MIX, SCATTER, COLLAPSE: an auxiliary block's launch
          break;
        }
        // A static wide residual's READ (its norm, and its side read where it has one) and WRITE: weights of the
        // weight layer of the body the READ comes right before or the WRITE right after; the head's READ the head's.
        const double w = h.phase == FLYX_HC_READ
                             ? weight_entry_bytes(d, h.weights) + weight_entry_bytes(d, h.norm.w) +
                                   (h.has_side ? weight_entry_bytes(d, h.side_weights) +
                                                     weight_entry_bytes(d, h.side_norm.w)
                                               : 0.0)
                             : weight_entry_bytes(d, h.weights) + weight_entry_bytes(d, h.retain);
        const int32_t next = at + 1 < run_blocks.size() ? d.blocks[run_blocks[at + 1]].kind : -1;
        if (h.phase == FLYX_HC_READ && next == FLYX_BLOCK_HEAD) {
          m->head_bytes_ += w;
        } else if (h.phase == FLYX_HC_READ && (is_layer_opener(next) || (is_ffn_block(next) && !cur))) {
          read_ahead_bytes += w;
          read_ahead_launches += 1;
        } else if (cur) {
          cur->dense_weight_bytes += w;
          cur->dense_launches += 1;
        }
        break;
      }
      case FLYX_BLOCK_ATTN: {
        cur = &start_visit(bi);
        const auto& a = blk.attn;
        const bool own_gate = a.gate == FLYX_GATE_SEPARATE;  // the gate's a weight of its own (q's holds none)
        const double w = weight_entry_bytes(d, a.q) + weight_entry_bytes(d, a.k) + weight_entry_bytes(d, a.v) +
                         weight_entry_bytes(d, a.o) + weight_entry_bytes(d, a.norm.w) +
                         weight_entry_bytes(d, a.q_norm.w) + weight_entry_bytes(d, a.k_norm.w) +
                         (a.has_post_norm ? weight_entry_bytes(d, a.post_norm.w) : 0.0) +
                         (own_gate ? weight_entry_bytes(d, a.gate_w) : 0.0);
        const double qd = double(a.n_heads) * double(a.head_dim);
        const double kvd = double(a.n_kv) * double(a.head_dim);
        cur->dense_weight_bytes += w;
        cur->dense_flops_per_row += 2.0 * double(a.hidden) * ((own_gate ? 3.0 : 2.0) * qd + 2.0 * kvd);
        cur->dense_launches += 4;
        cur->has_attn = true;
        cur->n_heads = a.n_heads;
        cur->n_kv = a.n_kv;
        cur->head_dim = a.head_dim;
        cur->sliding_window = a.window;
        cur->kv_bytes_per_token = kv_tok_bytes(a.n_kv, a.head_dim);
        if (a.has_indexer) {
          cur->native_indexer = interfaces::KvIndexerSpec::grouped_indexer_of_budget(a.group_size, a.token_budget);
        }
        if (a.has_indexer && a.index_mode == FLYX_INDEX_DSA) {  // ABI 142: the lightning indexer's weights and work
          cur->dense_weight_bytes += weight_entry_bytes(d, a.index_q) + weight_entry_bytes(d, a.index_k) +
                                     weight_entry_bytes(d, a.index_w) + weight_entry_bytes(d, a.index_q_in.w) +
                                     weight_entry_bytes(d, a.index_q_in.b) + weight_entry_bytes(d, a.index_k_out.w) +
                                     weight_entry_bytes(d, a.index_k_out.b);
          cur->dense_flops_per_row +=
              2.0 * double(a.hidden) * (double(a.index_heads + 1) * double(a.index_dim) + double(a.index_heads));
          cur->dense_launches += 4;  // the query input's LayerNorm, index_q, index_w and the key write
        }
        break;
      }
      case FLYX_BLOCK_REL_ATTN: {
        cur = &start_visit(bi);
        const auto& a = blk.rel_attn;
        const double w = weight_entry_bytes(d, a.q) + weight_entry_bytes(d, a.k) + weight_entry_bytes(d, a.v) +
                         weight_entry_bytes(d, a.o) + weight_entry_bytes(d, a.gate) + weight_entry_bytes(d, a.rel) +
                         weight_entry_bytes(d, a.q_norm_in.w) + weight_entry_bytes(d, a.k_norm_in.w) +
                         weight_entry_bytes(d, a.v_norm_in.w) + weight_entry_bytes(d, a.k_conv) +
                         weight_entry_bytes(d, a.v_conv) + weight_entry_bytes(d, a.post_conv) +
                         weight_entry_bytes(d, a.k_conv_proj) + weight_entry_bytes(d, a.v_conv_proj);
        const double qd = double(a.n_heads) * double(a.head_dim);
        const double kvd = double(a.n_kv) * double(a.head_dim);
        cur->dense_weight_bytes += w;
        cur->dense_flops_per_row +=
            2.0 * double(a.hidden) * (2.0 * qd + 2.0 * kvd + double(a.n_heads) * double(a.d_rel)) +
            (a.gate >= 0 ? 2.0 * double(a.hidden) * qd : 0.0);
        cur->dense_launches += 5;
        cur->has_attn = true;
        cur->n_heads = a.n_heads;
        cur->n_kv = a.n_kv;
        cur->head_dim = a.head_dim;
        cur->sliding_window = a.window;
        cur->kv_bytes_per_token = kv_tok_bytes(a.n_kv, a.head_dim);
        break;
      }
      case FLYX_BLOCK_GDN: {
        cur = &start_visit(bi);
        const auto& g = blk.gdn;
        // q, k and v projected apart (qkv -1, ABI 142) or together
        const double qkv = g.qkv >= 0 ? weight_entry_bytes(d, g.qkv)
                                      : weight_entry_bytes(d, g.q) + weight_entry_bytes(d, g.k) +
                                            weight_entry_bytes(d, g.v);
        const double w = qkv + weight_entry_bytes(d, g.z) + weight_entry_bytes(d, g.out) + weight_entry_bytes(d, g.a) +
                         weight_entry_bytes(d, g.b) + weight_entry_bytes(d, g.conv_w) +
                         weight_entry_bytes(d, g.norm.w) + weight_entry_bytes(d, g.out_norm.w);
        // the conv's channels, nk dk + u (nk dk + nv dv) at u delta steps a token (the gated delta product's)
        const double c = double(flyx_gdn_channels(&g));
        cur->gdn_updates = std::max(g.updates, 1);
        cur->dense_weight_bytes += w;
        cur->dense_flops_per_row += 2.0 * double(g.hidden) * (c + 2.0 * double(g.nv * g.dv));
        // The fused round takes one update a token, the norm before the gate and one norm weight for every head. Any
        // other block is counted with its convolution, gates, recurrence and gated norm launched apart, as a gated
        // delta product's rounds of more than a few rows are; its smaller rounds launch fewer.
        const bool split_round = cur->gdn_updates > 1 || g.gate_first || g.out_norm_heads;
        cur->dense_launches += split_round ? 7 : 4;
        break;
      }
      case FLYX_BLOCK_MLP: {
        if (!cur) cur = &start_visit(bi);
        const auto& f = blk.mlp;
        const double w = weight_entry_bytes(d, f.gate) + weight_entry_bytes(d, f.up) + weight_entry_bytes(d, f.down) +
                         weight_entry_bytes(d, f.norm.w) +
                         (f.has_post_norm ? weight_entry_bytes(d, f.post_norm.w) : 0.0);
        cur->dense_weight_bytes += w;
        // a product a matrix: gate, up and down, or RELU2's up and down alone (gate -1, ABI 142)
        cur->dense_flops_per_row += 2.0 * (f.gate >= 0 ? 3.0 : 2.0) * double(f.hidden) * double(f.inter);
        cur->dense_launches += 3;
        break;
      }
      case FLYX_BLOCK_MOE: {
        if (!cur) cur = &start_visit(bi);
        const auto& f = blk.moe;
        const double all_exp =
            (f.gate_up >= 0 ? weight_entry_bytes(d, f.gate_up)
                            : (weight_entry_bytes(d, f.gate) + weight_entry_bytes(d, f.up))) +
            weight_entry_bytes(d, f.down);
        const double shared_w = (f.has_shared && f.shared_inter > 0)
                                    ? (weight_entry_bytes(d, f.shared_gate) + weight_entry_bytes(d, f.shared_up) +
                                       weight_entry_bytes(d, f.shared_down))
                                    : 0.0;
        const double router_w = weight_entry_bytes(d, f.router) + weight_entry_bytes(d, f.norm.w);
        const int ne = std::max(f.n_experts, 1);
        const int tk = std::max(f.top_k, 1);
        // ABI 142's latent experts read and write their latent width, and are RELU2's: up and down, two products a route
        const double expert_width = f.latent > 0 ? double(f.latent) : double(f.hidden);
        const double expert_mats = f.latent > 0 ? 2.0 : 3.0;
        cur->has_moe = true;
        cur->moe_hidden = f.hidden;
        cur->moe_inter = f.inter;
        cur->moe_n_experts = ne;
        cur->moe_top_k = tk;
        cur->moe_latent = std::max(f.latent, 0);
        cur->moe_total_weight_bytes = all_exp;
        cur->moe_one_expert_bytes = all_exp / double(ne);
        cur->moe_flops_per_route = 2.0 * expert_mats * expert_width * double(f.inter);
        cur->moe_router_and_shared_bytes += router_w + shared_w;
        cur->moe_router_and_shared_flops_per_row +=
            2.0 * double(f.hidden) * double(ne) +
            ((f.has_shared && f.shared_inter > 0) ? 6.0 * double(f.hidden) * double(f.shared_inter) : 0.0);
        cur->dense_launches += 4;
        if (f.latent > 0) {
          // every row's latent_down and latent_up (latent_norm between them), beside the router; and the MLP beside
          // the latent experts, which the MoE block runs (no node of its own)
          cur->moe_router_and_shared_bytes += weight_entry_bytes(d, f.latent_down) +
                                              weight_entry_bytes(d, f.latent_up) +
                                              weight_entry_bytes(d, f.latent_norm.w);
          cur->moe_router_and_shared_flops_per_row += 4.0 * double(f.hidden) * double(f.latent);
          cur->dense_launches += 3;
          if (f.has_mlp && f.mlp >= 0 && f.mlp < d.n_blocks && d.blocks[f.mlp].kind == FLYX_BLOCK_MLP) {
            const auto& g = d.blocks[f.mlp].mlp;
            cur->moe_router_and_shared_bytes +=
                weight_entry_bytes(d, g.gate) + weight_entry_bytes(d, g.up) + weight_entry_bytes(d, g.down) +
                weight_entry_bytes(d, g.norm.w) + (g.has_post_norm ? weight_entry_bytes(d, g.post_norm.w) : 0.0);
            cur->moe_router_and_shared_flops_per_row +=
                2.0 * (g.gate >= 0 ? 3.0 : 2.0) * double(g.hidden) * double(g.inter);
            cur->dense_launches += 3;
          }
        }
        break;
      }
      default:
        // Auxiliary blocks (HC, PLE, drafter, etc.) fold into active visit launch count if present.
        if (cur && !is_layer_opener(blk.kind) && !is_ffn_block(blk.kind)) {
          cur->dense_launches += 1;
        }
        break;
    }
  }
  return m;
}

std::shared_ptr<ExactStepWorkModel> ExactStepWorkModel::from_model(const interfaces::Model& model,
                                                                   kv_storage::KvFormat kv_format) {
  return from_desc(model.desc(), model.prefill_program(), kv_format);
}

StepWorkEstimate ExactStepWorkModel::estimate_step(const interfaces::ResourceManifest& manifest, int step_index,
                                                   int rows, int64_t ctx_pos) const {
  if (step_index < 0 || size_t(step_index) >= manifest.steps.size()) return {};
  const auto& st = manifest.steps[size_t(step_index)];
  const int r = std::max(rows > 0 ? rows : st.rows, 1);
  StepWorkEstimate out;

  // Inspect manifest step uses for exact activation bytes, KV mode (exact vs Strata indexed), and packed weight sizes.
  uint64_t row_bytes = 0;
  uint64_t kv_exact_in_place = 0;
  uint64_t kv_draft_bytes = 0;
  bool has_kv_draft = false;
  uint64_t step_dense_obj_bytes = 0;
  uint64_t step_expert_obj_bytes = 0;
  for (const auto& u : st.uses) {
    if (u.object < 0 || size_t(u.object) >= manifest.objects.size()) continue;
    const auto& obj = manifest.objects[size_t(u.object)];
    switch (obj.kind) {
      case interfaces::ObjectKind::dense_weights:
      case interfaces::ObjectKind::embed_weights:
      case interfaces::ObjectKind::head_weights:
      case interfaces::ObjectKind::drafter_weights:
        step_dense_obj_bytes += u.bytes;
        break;
      case interfaces::ObjectKind::expert_group:
        step_expert_obj_bytes += u.bytes;
        break;
      case interfaces::ObjectKind::kv_exact:
        kv_exact_in_place += (u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
        break;
      case interfaces::ObjectKind::kv_draft:
        kv_draft_bytes += u.bytes;
        has_kv_draft = true;
        break;
      case interfaces::ObjectKind::row_result:
      case interfaces::ObjectKind::feature_tap:
        row_bytes += u.bytes;
        break;
      default:
        break;
    }
  }
  out.act_bytes = row_bytes > 0 ? double(row_bytes) : (4.0 * double(r) * double(std::max(hidden_, 1)) * 2.0);

  // Per-use split of the counted reads (use_read_bytes): an entry only where a use itself states what this estimate
  // counted for it - never for a geometry-only total (no use counted it), a pure-write use, or an activation.
  // Filled only on a step priced as prefill, which is also the totals' own test (step_prices_as_prefill: a stated
  // prefill tail of a few rows included, not rows alone): a decode-priced step's callers price the totals, so the
  // split would allocate on that path for nothing.
  const bool prices_as_prefill = step_prices_as_prefill(st, r);
  auto kind_at = [&](size_t i, interfaces::ObjectKind* k) {
    const auto& u = st.uses[i];
    if (u.object < 0 || size_t(u.object) >= manifest.objects.size()) return false;
    *k = manifest.objects[size_t(u.object)].kind;
    return true;
  };
  auto reads = [](const interfaces::StepUse& u) {
    return (uint8_t(u.access) & uint8_t(interfaces::Access::read)) != 0;
  };
  auto is_dense_kind = [](interfaces::ObjectKind k) {
    return k == interfaces::ObjectKind::dense_weights || k == interfaces::ObjectKind::embed_weights ||
           k == interfaces::ObjectKind::head_weights || k == interfaces::ObjectKind::drafter_weights;
  };

  if (st.kind == interfaces::StepKind::embed) {
    out.weight_read_bytes = double(r) * double(std::max(hidden_, 1)) * 2.0;  // row gather only
    out.compute_flops = double(r) * double(std::max(hidden_, 1));
    out.launch_count = 1;
    if (prices_as_prefill) {
      // The gather reads the prompt's rows of the step's one table; no table, or several: no split.
      int tables = 0;
      size_t table = 0;
      for (size_t i = 0; i < st.uses.size(); ++i) {
        interfaces::ObjectKind k;
        if (kind_at(i, &k) && k == interfaces::ObjectKind::embed_weights) {
          ++tables;
          table = i;
        }
      }
      if (tables == 1 && reads(st.uses[table])) {
        out.use_read_bytes.assign(st.uses.size(), 0.0);
        out.use_read_bytes[table] = out.weight_read_bytes;
      }
    }
    return out;
  }
  if (st.kind == interfaces::StepKind::head) {
    const double head_rows = prices_as_prefill ? 1.0 : double(r);  // prefill: the last row's logits
    const double wb = step_dense_obj_bytes > 0 ? double(step_dense_obj_bytes) : head_bytes_;
    out.weight_read_bytes = wb;
    out.compute_flops = 2.0 * head_rows * double(std::max(head_hidden_, 1)) * double(std::max(head_vocab_out_, 1));
    out.launch_count = 2;
    if (prices_as_prefill && step_dense_obj_bytes > 0) {
      out.use_read_bytes.assign(st.uses.size(), 0.0);
      for (size_t i = 0; i < st.uses.size(); ++i) {
        interfaces::ObjectKind k;
        if (kind_at(i, &k) && is_dense_kind(k) && reads(st.uses[i])) out.use_read_bytes[i] = double(st.uses[i].bytes);
      }
    }
    return out;
  }

  // Locate exact visit geometry by visit index first, then physical_layer fallback.
  const LayerStepGeometry* g = nullptr;
  if (st.visit >= 0 && size_t(st.visit) < visits_.size()) {
    g = &visits_[size_t(st.visit)];
  } else if (st.physical_layer >= 0 && size_t(st.physical_layer) < phys_to_visit_.size() &&
             phys_to_visit_[size_t(st.physical_layer)] >= 0) {
    g = &visits_[size_t(phys_to_visit_[size_t(st.physical_layer)])];
  }
  if (!g) {
    return estimate_manifest_step_work(manifest, step_index, ctx_pos);
  }

  // `ctx_pos` is the caller's: a stated prefill step's absolute start from the speed paths, the live context on decode.
  const bool is_decode = !prices_as_prefill;
  const double raw_ctx =
      is_decode ? double(std::max<int64_t>(ctx_pos, 1)) : (double(std::max<int64_t>(ctx_pos, 0)) + 0.5 * double(r));
  const double ctx_eff =
      (g->sliding_window > 0) ? std::min(raw_ctx, double(g->sliding_window)) : std::max(1.0, raw_ctx);

  const double dense_wb =
      step_dense_obj_bytes > 0 ? double(step_dense_obj_bytes) : (g->dense_weight_bytes + g->moe_router_and_shared_bytes);
  double gemm_flops = double(r) * (g->dense_flops_per_row + g->moe_router_and_shared_flops_per_row);
  double attn_flops = 0.0;
  double kv_read = 0.0;
  double kv_exact_read = 0.0;  // of kv_read, the exact K/V's (the rest: the 2-bit draft's, where it was counted)
  bool draft_counted = false;
  if (g->has_attn) {
    attn_flops = 4.0 * double(r) * double(g->n_heads) * double(g->head_dim) * ctx_eff;
    const double full_kv = g->kv_bytes_per_token * ctx_eff;
    if (has_kv_draft && kv_exact_in_place > 0) {
      // Strata indexed attention reads 2-bit draft + sparse refine slice (capped by full exact KV).
      kv_exact_read = std::min(full_kv, double(kv_exact_in_place));
      kv_read = kv_exact_read + double(kv_draft_bytes);
      draft_counted = true;
    } else {
      kv_read = full_kv;
      kv_exact_read = full_kv;
      // The visit's native indexer (the model's own selection): the manifest's per-visit stamp where the manifest
      // states any (ResourceManifest::kv_indexers), else the description's.  Past its dense prefix, SDPA runs over the
      // rows' mean read and the exact K/V read is their union; no low-bit copy is read.  Before it, the dense price
      // bit for bit.
      const interfaces::KvIndexerSpec* native =
          manifest.kv_indexers.empty() ? &g->native_indexer : manifest.kv_indexer_of(st);
      const int64_t last_visible =
          is_decode ? std::max<int64_t>(ctx_pos, 1) : std::max<int64_t>(ctx_pos, 0) + int64_t(r);
      const NativeRead nr = native_read(native, *g, last_visible, r);
      if (nr.sparse) {
        attn_flops =
            4.0 * double(r) * double(g->n_heads) * double(g->head_dim) * std::min(ctx_eff, nr.mean_tokens);
        kv_exact_read = std::min(full_kv, g->kv_bytes_per_token * nr.union_tokens);
        kv_read = kv_exact_read;
      }
    }
  } else if (kv_exact_in_place > 0) {
    kv_read = double(kv_exact_in_place);
    kv_exact_read = kv_read;
  }

  double moe_wb = 0.0;
  double touch_share = 0.0;
  if (g->has_moe) {
    const double total_moe_wb = step_expert_obj_bytes > 0 ? double(step_expert_obj_bytes) : g->moe_total_weight_bytes;
    touch_share = interfaces::op_sizing::expected_expert_touch_share(r, g->moe_top_k, g->moe_n_experts);
    moe_wb = total_moe_wb * touch_share;
    gemm_flops += double(r) * double(g->moe_top_k) * g->moe_flops_per_route;
    out.moe_flops_per_route = g->moe_flops_per_route;
    out.moe_hidden = g->moe_hidden;
    out.moe_top_k = g->moe_top_k;
    out.moe_n_experts = g->moe_n_experts;
    out.moe_expert_bytes_one = total_moe_wb / double(std::max(g->moe_n_experts, 1));
  }

  out.weight_read_bytes = dense_wb + moe_wb;
  out.kv_read_bytes = kv_read;
  out.attn_flops = attn_flops;
  out.compute_flops = gemm_flops + attn_flops;
  out.launch_count = std::max(g->dense_launches, 1);
  if (prices_as_prefill) {
    // Dense uses their bytes and routed groups their touched share, where the uses gave the count. Exact K/V: a
    // single use takes the counted exact read; several take their own stated read amounts only where those sum to
    // the counted total - otherwise the split would be a guess and the bytes stay in device memory. The draft
    // takes its bytes only where the strata read above counted them.
    size_t kv_exact_uses = 0;
    for (size_t i = 0; i < st.uses.size(); ++i) {
      interfaces::ObjectKind k;
      if (kind_at(i, &k) && k == interfaces::ObjectKind::kv_exact) ++kv_exact_uses;
    }
    const bool kv_sum_matches = kv_exact_in_place > 0 && kv_exact_read == double(kv_exact_in_place);
    out.use_read_bytes.assign(st.uses.size(), 0.0);
    for (size_t i = 0; i < st.uses.size(); ++i) {
      interfaces::ObjectKind k;
      if (!kind_at(i, &k) || !reads(st.uses[i])) continue;
      const auto& u = st.uses[i];
      if (is_dense_kind(k) && step_dense_obj_bytes > 0) {
        out.use_read_bytes[i] = double(u.bytes);
      } else if (k == interfaces::ObjectKind::expert_group && g->has_moe && step_expert_obj_bytes > 0) {
        out.use_read_bytes[i] = double(u.bytes) * touch_share;
      } else if (k == interfaces::ObjectKind::kv_exact) {
        if (kv_exact_uses == 1) {
          out.use_read_bytes[i] = kv_exact_read;
        } else if (kv_sum_matches) {
          out.use_read_bytes[i] = double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
        }
      } else if (k == interfaces::ObjectKind::kv_draft && draft_counted) {
        out.use_read_bytes[i] = double(u.bytes);
      }
    }
  }
  return out;
}

void ExactStepWorkModel::model_summary(double* out_active_decode_bytes, double* out_flops_per_row,
                                       uint64_t* out_total_weight_bytes) const {
  double dec_bytes = head_bytes_;
  double flops_per_row = 2.0 * double(head_hidden_) * double(head_vocab_out_);
  for (const auto& g : visits_) {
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
  if (out_total_weight_bytes) *out_total_weight_bytes = total_unique_weight_bytes_;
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
    const double raw_ctx = double(std::max<int64_t>(pos_begin, 0) + done) + 0.5 * rr;
    double gemm = 0.0;
    for (const auto& g : visits_) {
      gemm += rr * (g.dense_flops_per_row + g.moe_router_and_shared_flops_per_row);
      if (g.has_moe) gemm += rr * double(g.moe_top_k) * g.moe_flops_per_route;
      if (g.has_attn) {
        const double ctx_eff =
            g.sliding_window > 0 ? std::min(raw_ctx, double(g.sliding_window)) : std::max(1.0, raw_ctx);
        // estimate_step's native read for the slice (its rows see start + 1 ... start + r), the description's indexer.
        const NativeRead nr =
            native_read(&g.native_indexer, g, std::max<int64_t>(pos_begin, 0) + int64_t(done) + int64_t(r), r);
        out.attn_flops +=
            4.0 * rr * double(g.n_heads) * double(g.head_dim) * (nr.sparse ? std::min(ctx_eff, nr.mean_tokens) : ctx_eff);
      }
    }
    out.gemm_flops += gemm;
    if (r != slice) {
      out.tail_rows = r;
      out.tail_gemm_flops = gemm;
    }
  }
  out.head_flops = 2.0 * double(head_hidden_) * double(head_vocab_out_);
  out.held_bytes = head_bytes_ + double(rows) * double(std::max(hidden_, 1)) * 2.0;  // + estimate_step's embed gather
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
  const int r = std::max(rows, 1);
  // The embedding and head entries frame the layers' (UnifiedPlan::layers); with fewer than two there is no frame.
  const bool framed = layers.size() >= 2;
  std::unordered_map<int, const LayerResidency2D*> by_phys;
  for (size_t i = framed ? 1 : 0; i < (framed ? layers.size() - 1 : layers.size()); ++i) {
    if (layers[i].physical_layer >= 0) by_phys.emplace(layers[i].physical_layer, &layers[i]);
  }
  auto place = [&out](double bytes, bool on_device, bool on_cpu) {
    (on_device ? out.hbm_bytes : (on_cpu ? out.cpu_cold_bytes : out.host_read_bytes)) += bytes;
  };
  place(head_bytes_, !framed || layers.back().dense_on_device, false);

  const double raw_ctx = double(std::max<int64_t>(ctx_pos, 1));
  for (const auto& g : visits_) {
    const auto it = by_phys.find(g.physical_layer);
    const LayerResidency2D* l = it != by_phys.end() ? it->second : nullptr;
    place(g.dense_weight_bytes + g.moe_router_and_shared_bytes, !l || l->dense_on_device, false);

    if (g.has_moe && g.moe_n_experts > 0) {
      const double total = g.moe_total_weight_bytes;
      if (!l || l->total_experts <= 0 || l->resident_experts >= l->total_experts) {
        place(total * interfaces::op_sizing::expected_expert_touch_share(r, g.moe_top_k, g.moe_n_experts), true, false);
      } else {
        // Each expert is touched by a round with 1 - (1 - top_k * share)^rows, its share the router's (heat), else
        // uniform; the resident ones are read from the device, the others where the layer's cold experts run.
        const double one = total / double(g.moe_n_experts);
        const bool skewed = heat && heat->has_signal(g.physical_layer);
        auto touched = [&](int e) {
          const double share = skewed ? heat->expert_share(g.physical_layer, e, g.moe_n_experts)
                                      : 1.0 / double(g.moe_n_experts);
          const double q = std::clamp(double(g.moe_top_k) * share, 0.0, 1.0);
          return 1.0 - std::pow(1.0 - q, double(r));
        };
        const double uniform = interfaces::op_sizing::expected_expert_touch_share(r, g.moe_top_k, g.moe_n_experts);
        double dev = 0.0, host = 0.0;
        if (!l->resident_expert_ids.empty() || !l->host_expert_ids.empty()) {
          for (int e : l->resident_expert_ids) dev += one * touched(e);
          for (int e : l->host_expert_ids) host += one * touched(e);
        } else {  // counts alone: the resident ones taken as an average share
          dev = one * uniform * double(l->resident_experts);
          host = one * uniform * double(l->total_experts - l->resident_experts);
        }
        place(dev, true, false);
        place(host, false, l->cold_on_cpu);
      }
    }

    if (g.has_attn) {
      const double full = g.sliding_window > 0 ? std::min(raw_ctx, double(g.sliding_window)) : raw_ctx;
      const NativeRead nr = native_read(&g.native_indexer, g, ctx_pos, 1);
      const double bytes = g.kv_bytes_per_token * (nr.sparse ? std::min(full, nr.union_tokens) : full);
      // The positions this visit reads are the last `full` ones; those past the device's part are in host memory.
      double host_share = 0.0;
      if (kv_device_positions >= 0 && full > 0.0) {
        const double lo = std::max(raw_ctx - full, double(kv_device_positions));
        host_share = std::clamp((raw_ctx - lo) / full, 0.0, 1.0);
      }
      place(bytes * (1.0 - host_share), true, false);
      place(bytes * host_share, false, false);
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
