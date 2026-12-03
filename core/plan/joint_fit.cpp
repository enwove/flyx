// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/joint_fit.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <map>

#include "core/interfaces/options.h"
#include "core/plan/budget.h"
#include "core/plan/request_plan.h"
#include "flyx/kv_storage.h"

namespace flyx::plan {

namespace {

// The host arena and checkpoint slabs align each allocation (CUDA's checkpoint_align).
uint64_t host_aligned(uint64_t bytes) { return (bytes + 255) & ~uint64_t(255); }

JointShape::QsaArena qsa_arena(const flyx_state& kv, const flyx_attn_block& attn, bool fp8, std::string_view store) {
  const uint64_t heads = kv.n_kv, dim = kv.head_dim;
  const uint64_t exact_row = kv_storage::row_bytes(kv.n_kv, kv.head_dim, fp8);
  const uint64_t scales = fp8 ? heads * sizeof(float) : 0;
  const int keep = attn.token_budget / attn.group_size;
  JointShape::QsaArena arena{kv_storage::qsa_sink(attn.group_size, keep), exact_row, exact_row, scales};
  const bool auto_q4 = (store.empty() || store == "auto") && !fp8 &&
                       dim >= 32 && dim <= 256 && (dim & (dim - 1)) == 0;
  if (auto_q4 || store == "q4_0" || store == "k8v4") {
    const uint64_t q4 = heads * (dim / flyx_block_values(FLYX_DT_GGML_Q4_0)) * flyx_block_bytes(FLYX_DT_GGML_Q4_0);
    const uint64_t k8_block = std::min<uint64_t>(dim, 64);
    arena.value_row = q4;
    arena.key_row = store != "k8v4" ? q4 :
                    fp8 ? exact_row : heads * (dim / k8_block) * (sizeof(uint16_t) + k8_block);
    const uint64_t window = uint64_t(keep) * attn.group_size;
    // Packed arenas checkpoint their trailing window in exact precision.
    arena.checkpoints = 2 * FLYX_CHECKPOINTS *
                        (host_aligned(window * exact_row) + host_aligned(window * scales));
  }
  return arena;
}

}  // namespace

JointShape joint_cache_shape(const flyx_model_desc& d, const flyx_load_estimate& est, int method, int bits,
                             bool kv_fp8, std::string_view options) {
  JointShape s;
  if (interfaces::backend_opt_get(options, "wide") == "1")
    s.capacity_padding = std::max(s.capacity_padding, FLYX_MAX_WIDE_ROWS);
  std::vector<bool> sparse(size_t(d.n_states), false);
  const auto store = interfaces::backend_opt_get(options, "qsa_host_store");
  s.kv_bytes = est.target_kv_bytes_per_position;
  uint64_t qsa_index_fallback = 0, qsa_kv_sum = 0;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_ATTN || !d.blocks[i].attn.has_indexer) continue;
    const flyx_attn_block& a = d.blocks[i].attn;
    if (a.index_state >= 0 && a.index_state < d.n_states)
      qsa_index_fallback += uint64_t(d.states[a.index_state].head_dim + 3) * sizeof(float);
    if (a.kv < 0 || a.kv >= d.n_states) continue;
    const flyx_state& st = d.states[a.kv];
    sparse[size_t(a.kv)] = true;
    const uint64_t head = kv_fp8 ? st.head_dim + sizeof(float) : st.head_dim * sizeof(uint16_t);
    s.qsa_bytes += 2ull * uint64_t(std::max(1, st.layers)) * uint64_t(st.n_kv) * head;
    if (a.group_size > 0 && a.token_budget >= a.group_size && a.n_kv > 0 && a.head_dim > 0) {
      ++s.qsa_states;
      ++s.qsa_layers;
      s.qsa_group = a.group_size;
      s.qsa_keep = std::max(s.qsa_keep, a.token_budget / a.group_size);
      qsa_kv_sum += 2ull * st.n_kv * head;
      s.qsa_group_bytes = 2.0 * a.group_size * st.n_kv * head;
      s.qsa_arenas.push_back(qsa_arena(st, a, kv_fp8, store));
    }
  }
  // A tiered cache shares stagings with another ordinary cache of the same row size, even under exact attention.
  std::vector<const flyx_state*> ordinary;
  std::map<uint64_t, int> row_counts;
  auto row = [kv_fp8](const flyx_state& st) { return kv_storage::row_bytes(st.n_kv, st.head_dim, kv_fp8); };
  for (int i = 0; i < d.n_states; ++i) {
    const auto& st = d.states[i];
    if (st.kind != FLYX_STATE_KV ||
        !kv_storage::tier_candidate(st.layers, st.draft, st.window, sparse[size_t(i)])) continue;
    ordinary.push_back(&st);
    ++row_counts[row(st)];
  }
  s.pageable_kv = interfaces::backend_opt_get(options, "pageable_kv") == "on";
  const int copy_bits = bits ? bits : 2;
  if (s.pageable_kv) {
    auto option = [&](const char* key, int fallback) {
      const auto text = interfaces::backend_opt_get(options, key);
      if (text.empty()) return fallback;
      int value = 0;
      const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
      return parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && value >= 0 ? value : fallback;
    };
    s.strata_denom = option("strata_denom", kv_storage::strata_default_denom(copy_bits));
    s.strata_least = option("strata_least", kv_storage::kStrataLeast);
    s.strata_recent = option("strata_recent", 0);
    s.strata_most = option("strata_most", kv_storage::kStrataMost);
    s.pageable_element_bytes = kv_fp8 ? 1 : sizeof(uint16_t);
  }
  const bool compact = interfaces::backend_opt_get(options, "strata_compact") == "1" &&
                       interfaces::backend_opt_get(options, "strata_scan") != "cores";
  for (const auto* kv : ordinary) {
    if (row_counts[row(*kv)] < 2) continue;
    s.tiered_rows.push_back(size_t(row(*kv)));
    s.pageable_heads = std::max(s.pageable_heads, kv->n_kv);
    s.pageable_head_dim = std::max(s.pageable_head_dim, kv->head_dim);
    if (kv_fp8) s.tiered_scale_rows.push_back(uint64_t(kv->n_kv) * sizeof(float));
    if (method != FLYX_KV_READ_ALL) {
      const uint64_t word = uint64_t(kv->n_kv) * sizeof(uint32_t);
      const int words = copy_words(kv->head_dim, copy_bits);
      const int hosted_words = kv_storage::hosted_copy_words(words, kv->head_dim, copy_bits, compact);
      s.copy_rows.push_back({word * hosted_words, word});
      s.copy_bytes += 2 * word * (words + 1);
    }
  }
  s.states = int(s.copy_rows.size());
  if (s.states) s.copy_bytes /= uint64_t(s.states);
  s.qsa_bytes += est.qsa_index_bytes_per_position ? est.qsa_index_bytes_per_position : qsa_index_fallback;
  s.qsa_tile_rows = est.qsa_tile_rows;
  const auto host = interfaces::backend_opt_get(options, "qsa_host");
  s.qsa_host = host == "1" ? JointShape::QsaHost::on
                           : host == "0" ? JointShape::QsaHost::off : JointShape::QsaHost::automatic;
  s.qsa_stage = interfaces::backend_opt_get(options, "qsa_stage") == "1";
  if (s.qsa_states) {
    s.qsa_kv_bytes = (est.qsa_host_bytes_per_position ? est.qsa_host_bytes_per_position : qsa_kv_sum) /
                     uint64_t(s.qsa_states);
    if (est.qsa_host_bytes_per_position)
      s.qsa_group_bytes = double(s.qsa_group) * double(est.qsa_host_bytes_per_position) / double(s.qsa_layers);
  }
  return s;
}

JointHostBill joint_host_bill(const JointShape& shape, const flyx_load_estimate& est, int ctx,
                             const JointCandidate& candidate) {
  JointHostBill bill;
  const uint64_t host_positions = uint64_t(ctx - candidate.device_positions);
  bill.ordinary = host_positions *
      (est.target_kv_bytes_per_position - std::min(est.target_kv_bytes_per_position, shape.qsa_bytes));
  // The dry layout includes explicitly requested wide rounds. The backend resolves automatic width at open.
  const uint64_t capacity = uint64_t(ctx) + shape.capacity_padding;
  if (host_positions) {
    const int recent = std::min(int(capacity), shape.strata_recent);
    const int groups = std::max(1, kv_storage::strata_groups(int(capacity), shape.strata_denom, shape.strata_least,
                                                            (recent + 1) / 2, shape.strata_most));
    const bool pageable = shape.pageable_kv && candidate.copies_gpu + candidate.copies_host > 0 &&
        kv_storage::pageable_gather_bytes(FLYX_MAX_ROWS, shape.pageable_heads, shape.pageable_head_dim,
                                         shape.pageable_element_bytes, groups) <= kv_storage::kPageableBounceLimit;
    const size_t gran = est.kv_mapping_granularity;
    const int device_positions = gran
        ? kv_storage::tiered_device_positions(candidate.device_positions, shape.tiered_rows.data(),
                                              shape.tiered_rows.size(), gran, pageable)
        : candidate.device_positions;
    const uint64_t host_rows = capacity - device_positions;
    const uint64_t scale_positions = pageable ? host_rows : capacity;
    uint64_t nominal = 0, planes = 0, scales = 0;
    for (const size_t row : shape.tiered_rows) {
      nominal += 2 * host_positions * row;
      const uint64_t bytes = host_rows * row;
      planes += 2 * (!pageable && gran ? (bytes + gran - 1) / gran * gran : bytes);
    }
    for (const uint64_t row : shape.tiered_scale_rows) {
      // The estimate includes suffix scales. Mapped K/V keeps both full-capacity arrays in the host arena.
      nominal += 2 * host_positions * row;
      scales += 2 * host_aligned(scale_positions * row);
    }
    bill.ordinary = bill.ordinary - std::min(bill.ordinary, nominal) + planes;
    bill.ordinary_mapped = pageable ? 0 : bill.ordinary;
    bill.ordinary += scales;
  }
  if (est.qsa_host_bytes_per_position && shape.qsa_host != JointShape::QsaHost::off &&
      (shape.qsa_host == JointShape::QsaHost::on || candidate.device_positions < ctx)) {
    for (const auto& arena : shape.qsa_arenas) {
      if (ctx <= arena.sink) continue;
      bill.qsa += host_aligned(capacity * arena.key_row) + host_aligned(capacity * arena.value_row) +
                  2 * host_aligned(capacity * arena.scale_row) + arena.checkpoints;
    }
  }
  const int copies = int(shape.copy_rows.size());
  const int hosted = std::min(candidate.copies_host, copies);
  const uint64_t code_positions = (capacity + 31) / 32 * 32;  // whole Strata code tiles
  for (int i = 0; i < copies; ++i) {
    if (!kv_storage::hosted_copy_at(i, copies, hosted)) continue;
    const auto& row = shape.copy_rows[size_t(i)];
    bill.copies += 2 * (host_aligned(code_positions * row.codes) + host_aligned(capacity * row.scales));
  }
  return bill;
}

void joint_lengths(int ctx, int lengths[3]) {
  const int c = std::max(1, ctx);
  lengths[0] = std::min(c, kJointMinContext);
  lengths[1] = std::max(lengths[0], c / 2);
  lengths[2] = c;
}

JointCandidate joint_candidate(const JointShape& shape, const JointRequest& req, int experts, const JointWeights& w) {
  JointCandidate c;
  c.experts = experts;
  const uint64_t held = w.weights + w.runtime;
  if (held > req.room) return c;
  c.room_left = req.room - held;
  const int ctx = std::max(1, req.ctx);
  const int cap = req.max_positions < 0 ? ctx : std::min(ctx, req.max_positions);
  const int floor = std::clamp(req.min_positions, 0, cap);
  const uint64_t copy_state = shape.copy_bytes * uint64_t(ctx);  // one state's copy at the context
  const int states = shape.copy_bytes ? shape.states : 0;
  const uint64_t kv = std::max<uint64_t>(1, shape.kv_bytes);
  const uint64_t least = uint64_t(floor) * kv;
  // account(): every copy on the GPU and the most exact positions beside them; where not even the least positions fit
  // beside every copy, the fewest copies in host memory that leave them room.
  int hosted = req.max_device_copies < 0 ? 0 : std::max(0, states - req.max_device_copies);
  if (req.max_device_copies < 0)
    while (hosted < states && uint64_t(states - hosted) * copy_state + least > c.room_left) ++hosted;
  if (uint64_t(states - hosted) * copy_state + least > c.room_left) return c;
  const uint64_t beside = c.room_left - uint64_t(states - hosted) * copy_state;
  const uint64_t positions = beside / kv;
  c.device_positions = positions >= uint64_t(cap) ? cap : std::max(floor, int(positions / 1024 * 1024));
  c.copies_gpu = states - hosted;
  c.copies_host = hosted;
  c.fits = true;
  // AUTO's switch: the device's part, at least the floor (#104's host bound; the open's switch can only be earlier).
  const int strata_from = states ? std::min(ctx, std::max(c.device_positions, req.exact_floor)) : ctx;
  c.mean_bytes = joint_bytes(shape, req, experts, c.device_positions, hosted, strata_from, c.bytes);
  return c;
}

double qsa_prior_row_bytes(const JointShape& shape, int device_positions, int ctx) {
  if (shape.qsa_layers <= 0 || !shape.hosts_qsa(device_positions, ctx)) return 0;
  const int groups = std::max(1, ctx / shape.qsa_group);
  // Even the minimum cache, including forced hosting with full ordinary K/V, keeps one row's selection.
  const int budgeted = device_positions >= ctx ? 0 : device_positions / shape.qsa_group - (shape.qsa_keep + 1);
  const int cached = std::max(shape.qsa_keep, budgeted);
  return shape.qsa_layers * shape.qsa_keep * std::max(0.0, 1.0 - double(cached) / groups) * shape.qsa_group_bytes;
}

double joint_bytes(const JointShape& shape, const JointRequest& req, int experts, int device_positions, int hosted,
                   int strata_from, double bytes[3]) {
  int lengths[3];
  joint_lengths(std::max(1, req.ctx), lengths);
  const double qsa = qsa_prior_row_bytes(shape, device_positions, std::max(1, req.ctx));
  const PlanPoint p{experts, device_positions, hosted, strata_from, 0, qsa, qsa};
  double sum = 0;
  for (int i = 0; i < 3; ++i) sum += bytes[i] = round_link_bytes(shape, req.rows, p, lengths[i]);
  return sum / 3;
}

std::optional<JointCandidate> joint_fit(int low, int high,
                                       const std::function<std::optional<JointCandidate>(int)>& candidate_at,
                                       std::vector<JointCandidate>* all) {
  std::vector<JointCandidate> fit;  // the candidates that fit, the most experts first
  for (int n = high; n >= std::max(0, low); --n) {
    const auto c = candidate_at(n);
    if (!c) continue;
    if (all) all->push_back(*c);
    if (c->fits) fit.push_back(*c);
  }
  if (fit.empty()) return std::nullopt;
  double least = fit.front().mean_bytes;
  for (const JointCandidate& c : fit) least = std::min(least, c.mean_bytes);
  if (least > fit.front().mean_bytes * (1.0 - kJointGain)) return fit.front();
  for (const JointCandidate& c : fit)  // the most experts within the tie of the least
    if (c.mean_bytes <= least * (1.0 + kJointTie)) return c;
  return fit.front();
}

std::optional<double> prior_cold_reclaim_fraction(const flyx_model_desc& desc,
                                                  const std::vector<flyx_node>& round_program, int resident_experts,
                                                  int cand_experts) {
  if (!desc.blocks || desc.n_blocks <= 0) return std::nullopt;
  if (cand_experts <= resident_experts || resident_experts < 0) return 0.0;
  std::vector<int> visits(size_t(desc.n_blocks), 0);
  for (const flyx_node& n : round_program) {
    if (n.kind == FLYX_NODE_RUN && n.block >= 0 && n.block < desc.n_blocks &&
        desc.blocks[n.block].kind == FLYX_BLOCK_MOE)
      ++visits[size_t(n.block)];
  }
  struct Bank {
    int primary_w = -1;
    int down_w = -1;
    int n_experts = 0;
    double stride = 1.0;
    std::vector<double> routes;
  };
  std::vector<Bank> banks;
  auto find_or_add_bank = [&](int primary_w, int down_w, int fallback_key) -> Bank& {
    const int k0 = (primary_w >= 0 || down_w >= 0) ? primary_w : fallback_key;
    const int k1 = (primary_w >= 0 || down_w >= 0) ? down_w : -1;
    for (Bank& bank : banks)
      if (bank.primary_w == k0 && bank.down_w == k1) return bank;
    banks.push_back(Bank{k0, k1, 0, 1.0, {}});
    return banks.back();
  };
  auto weight_bytes = [&](int w) -> double {
    if (w < 0 || w >= desc.n_weights || !desc.weights) return 0.0;
    double b = 0.0;
    if (desc.weights[w].t) b += double(desc.weights[w].t->nbytes);
    if (desc.weights[w].scale) b += double(desc.weights[w].scale->nbytes);
    return b;
  };
  bool has_any_prior = false;
  for (int b = 0; b < desc.n_blocks; ++b) {
    if (visits[size_t(b)] <= 0) continue;
    const flyx_moe_block& f = desc.blocks[b].moe;
    if (f.n_experts <= 0) continue;
    const int primary_w = f.separate_gate_up ? f.gate : f.gate_up;
    const int up_w = f.separate_gate_up ? f.up : -1;
    Bank& bank = find_or_add_bank(primary_w, f.down, -1 - b);
    if (bank.n_experts == 0) {
      bank.n_experts = f.n_experts;
      bank.routes.assign(size_t(f.n_experts), 0.0);
      const double total_bytes = weight_bytes(primary_w) + weight_bytes(up_w) + weight_bytes(f.down);
      bank.stride = total_bytes > 0.0 ? total_bytes / double(f.n_experts) : 1.0;
    } else if (f.n_experts > bank.n_experts) {
      bank.n_experts = f.n_experts;
      bank.routes.resize(size_t(f.n_experts), 0.0);
    }
    double prior_sum = 0.0;
    if (f.expert_prior) {
      for (int e = 0; e < f.n_experts; ++e) prior_sum += double(f.expert_prior[e]);
    }
    const bool block_has_prior = prior_sum > 0.0;
    has_any_prior = has_any_prior || block_has_prior;
    const double routes = double(visits[size_t(b)]) * double(std::max(1, f.top_k));
    for (int e = 0; e < f.n_experts; ++e) {
      const double p = block_has_prior ? double(f.expert_prior[e]) / prior_sum : 1.0 / double(f.n_experts);
      bank.routes[size_t(e)] += routes * p;
    }
  }
  if (!has_any_prior || banks.empty()) return std::nullopt;
  struct Slot {
    double density;  // routed demand per expert byte (global placement priority, matching rank_experts)
    double bytes;    // physical per-expert byte stride
    double traffic;  // expected routed bytes per decode token
  };
  std::vector<Slot> slots;
  double res_budget = 0.0, cand_budget = 0.0;
  for (const Bank& bank : banks) {
    res_budget += double(std::min(resident_experts, bank.n_experts)) * bank.stride;
    cand_budget += double(std::min(cand_experts, bank.n_experts)) * bank.stride;
    for (int e = 0; e < bank.n_experts; ++e) {
      const double r = bank.routes[size_t(e)];
      slots.push_back({r / bank.stride, bank.stride, r * bank.stride});
    }
  }
  if (cand_budget <= res_budget) return 0.0;
  std::stable_sort(slots.begin(), slots.end(), [](const Slot& a, const Slot& b) { return a.density > b.density; });
  double rem_res = res_budget, rem_cand = cand_budget;
  double cold_before = 0.0, cold_after = 0.0;
  for (const Slot& s : slots) {
    const double tol = 1e-9 * s.bytes;
    bool in_res = false, in_cand = false;
    if (s.bytes <= rem_res + tol) {
      rem_res = std::max(0.0, rem_res - s.bytes);
      in_res = true;
    }
    if (s.bytes <= rem_cand + tol) {
      rem_cand = std::max(0.0, rem_cand - s.bytes);
      in_cand = true;
    }
    if (!in_res) cold_before += s.traffic;
    if (!in_cand) cold_after += s.traffic;
  }
  if (cold_before <= 0.0) return std::nullopt;
  return std::clamp((cold_before - cold_after) / cold_before, 0.0, 1.0);
}

std::optional<JointCandidate> joint_fit(const JointShape& shape, const JointRequest& req, int low, int high,
                                        const std::function<std::optional<JointWeights>(int)>& weights_at,
                                        std::vector<JointCandidate>* all) {
  return joint_fit(low, high, [&](int n) -> std::optional<JointCandidate> {
    const auto w = weights_at(n);
    if (!w) return std::nullopt;
    return joint_candidate(shape, req, n, *w);
  }, all);
}

}  // namespace flyx::plan
