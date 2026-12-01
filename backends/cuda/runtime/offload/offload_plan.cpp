// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/offload_plan.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <set>
#include <string>

namespace flyx::cuda {

void OffloadPlan::fit_pinned(uint64_t budget) {
  if (pinned_bytes <= budget) return;
  if (stream.host_bytes && !bounce_layers) {
    pinned_bytes = size_add(pinned_bytes - stream.host_bytes, stream.ring_bytes);
    pageable_bytes = size_add(pageable_bytes, stream.host_bytes);
    bounce_layers = true;
  }
  if (pinned_bytes > budget) throw std::runtime_error("offload staging exceeds pinned host budget");
}

// Mapped experts run the GPU's own kernels wherever they live, so a layer's cold experts cost only the reads of the
// ones a token picks; a layer's least-picked experts are picked least, so the misses are fewest spread over as many
// layers as can still stage their host experts for a prompt pass (expects_cold_route: one expected host route a
// visit; below it every row block of a pass reads them in place).  Consolidating further makes the few cold layers
// give up experts they pick often (Inkling-2 Q2_K_XL at 120 of 128: 93.9% hits against 98.8% spread, 99.9 against
// 145 tok/s).  From one expected cold route a visit every layer keeps the same number.
std::vector<int> mapped_cold_split(int experts, int routed, size_t layers, int gpu_experts) {
  const int cold = std::clamp(experts - gpu_experts, 0, experts);
  std::vector<int> split(layers, cold);
  if (!cold || !layers || expects_cold_route(experts, cold, routed)) return split;
  // As many layers as hold rows_per_expert_route each (none past every expert), the misses spread evenly among them.
  const size_t total = size_mul(layers, size_t(cold));
  const size_t spread = std::clamp(total / size_t(rows_per_expert_route(experts, routed)),
                                   (total + size_t(experts) - 1) / size_t(experts), layers);
  for (size_t i = 0; i < layers; ++i)
    split[i] = i < spread ? int(total / spread + (i < total % spread ? 1 : 0)) : 0;
  return split;
}

static OffloadPlan make_plan(const flyx_model_desc& d, const BackendOptions& o) {
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights))
    throw std::runtime_error("invalid offload model tables");
  OffloadPlan plan;
  plan.experts.resize(size_t(d.n_weights));
  std::vector<char> draft(size_t(d.n_blocks), 0);
  std::map<int, int> partner;
  auto link = [&](int a, int b) {
    auto [it, inserted] = partner.emplace(a, b);
    if (!inserted && it->second != b) it->second = -1;
  };
  auto weight = [&](int i) -> const flyx_weight& {
    if (i < 0 || i >= d.n_weights || !d.weights[i].t) throw std::runtime_error("missing MoE weight");
    return d.weights[i];
  };
  auto dimensions = [&](int w, std::initializer_list<int> shape) {
    const auto& t = *weight(w).t;
    if (!t.data || t.ndim != int(shape.size()) || !std::equal(shape.begin(), shape.end(), t.shape))
      throw std::runtime_error("MoE projection dimensions do not match block");
  };
  // A layer's expert projections: stacked gate|up and down, or gate, up and down stored apart (the GPU's kernels take
  // either, the CPU path's only the stacked form).  The first names the layer (OffloadPlan::groups, the histograms).
  auto projections = [](const flyx_moe_block& f) {
    return f.separate_gate_up ? std::vector<int>{f.gate, f.up, f.down} : std::vector<int>{f.gate_up, f.down};
  };
  auto first = [](const flyx_moe_block& f) { return f.separate_gate_up ? f.gate : f.gate_up; };
  // No other layer shares any of the layer's weights (a looped program revisits all of them together).
  auto own = [&](const flyx_moe_block& f) {
    const auto ws = projections(f);
    return std::all_of(ws.begin(), ws.end() - 1, [&](int w) { return w != f.down && partner[w] == f.down; }) &&
           partner[f.down] == first(f);
  };
  // Identify MTP MoE blocks up front: when their experts will be stream-quantized to compact resident NVFP4 in Pass 2
  // (and are not shared with any target MoE block), keep them out of expert offloading so they never split or pin.
  std::vector<char> mtp_moe(size_t(d.n_blocks), 0), target_exp_w(size_t(d.n_weights), 0);
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP && b.mtp.mlp >= 0 && b.mtp.mlp < d.n_blocks &&
        d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MOE)
      mtp_moe[size_t(b.mtp.mlp)] = 1;
  }
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE || mtp_moe[size_t(i)]) continue;
    for (int w : projections(d.blocks[i].moe))
      if (w >= 0 && w < d.n_weights) target_exp_w[size_t(w)] = 1;
  }
  const bool compact_mtp_mode = o.draft_weights == interfaces::DraftWeightsMode::kAuto ||
                                o.draft_weights == interfaces::DraftWeightsMode::kNvfp4;
  const bool compact_packed = o.draft_weights == interfaces::DraftWeightsMode::kNvfp4;
  std::vector<char> compact_mtp_moe(size_t(d.n_blocks), 0);
  for (int i = 0; i < d.n_blocks; ++i) {
    if (!mtp_moe[size_t(i)] || !compact_mtp_mode) continue;
    const auto& f = d.blocks[i].moe;
    const auto ws = projections(f);
    const bool shared_target = std::any_of(ws.begin(), ws.end(), [&](int w) {
      return w >= 0 && w < d.n_weights && target_exp_w[size_t(w)] != 0;
    });
    if (!shared_target && mtp_moe_compact_nvfp4(d, o, f, compact_packed)) compact_mtp_moe[size_t(i)] = 1;
  }
  // The driver's host pages are probed only where a layer has cold experts: a model that keeps every expert on the
  // device (a dense one too) never maps one, and a refused probe must not fail its load.
  bool any_cold = false;
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_MOE && !compact_mtp_moe[size_t(i)] && o.gpu_experts < d.blocks[i].moe.n_experts)
      any_cold = true;
  const bool mapped = any_cold && o.expert_direct && expert_pages_supported();
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    if (o.gpu_layers != INT_MAX && b.kind == FLYX_BLOCK_MTP) {
      draft.at(size_t(b.mtp.attn)) = draft.at(size_t(b.mtp.mlp)) = 1;
    }
    if (b.kind != FLYX_BLOCK_MOE) continue;
    const auto& f = b.moe;
    if (f.hidden < 1 || f.inter < 1 || f.inter > INT_MAX / 2 || f.n_experts < 1 || f.n_experts > kMoeRouteMaxExperts ||
        f.top_k < 1 || f.top_k > std::min(f.n_experts, kMoeRouteMaxTopK))
      throw std::runtime_error("invalid MoE dimensions");
    dimensions(f.router, {f.n_experts, f.hidden});
    check_linear_payload(weight(f.router));
    if (f.separate_gate_up) {
      dimensions(f.gate, {f.n_experts, f.inter, f.hidden});
      dimensions(f.up, {f.n_experts, f.inter, f.hidden});
    } else {
      dimensions(f.gate_up, {f.n_experts, 2 * f.inter, f.hidden});
    }
    dimensions(f.down, {f.n_experts, f.hidden, f.inter});
    if (f.router_bias >= 0) {
      dimensions(f.router_bias, {f.n_experts});
      check_linear_payload(weight(f.router_bias));
    }
    if ((d.hidden && f.hidden != d.hidden) || int64_t(2) * f.inter * f.top_k > INT_MAX ||
        int64_t(f.hidden) * f.top_k > INT_MAX)
      throw std::runtime_error("MoE routed row exceeds CUDA row dimensions");

    if (compact_mtp_moe[size_t(i)]) continue;
    for (int w : projections(f))
      if (w != f.down) link(w, f.down);
    link(f.down, first(f));
  }
  plan.hot.assign(size_t(d.n_weights), o.gpu_experts);
  std::set<int> seen;
  std::map<std::pair<int, int>, std::vector<const flyx_moe_block*>> groups;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE || compact_mtp_moe[size_t(i)]) continue;
    const auto& f = d.blocks[i].moe;
    if (f.separate_gate_up && !mapped) {
      // Off the mapped path every expert stays on the device: the CPU path computes only stacked gate|up.
      if (o.gpu_experts < f.n_experts && seen.insert(f.gate).second) ++plan.separate_resident;
      for (int w : projections(f)) plan.hot[w] = f.n_experts;
      continue;
    }
    if (own(f) && seen.insert(first(f)).second && o.gpu_experts < f.n_experts)
      groups[{f.n_experts, f.top_k}].push_back(&f);
  }
  // Mapped experts: mapped_cold_split.  The CPU path pays a hand-off for every visit with a cold expert: below one
  // expected cold selection a visit it consolidates them into as few layers as that allows, and keeps every layer's
  // full opportunity for local promotion as the expected number reaches one.
  for (auto& [shape, group] : groups) {
    const auto [experts, routed] = shape;
    const int cold = experts - o.gpu_experts;
    // Evict the larger projections first so the redistribution never adds resident weight bytes.
    auto bytes = [&](const flyx_moe_block* f) {
      size_t sum = 0;
      for (int w : projections(*f)) sum = size_add(sum, expert_layout(weight(w), o.packed_blocks).bytes());
      return sum;
    };
    std::stable_sort(group.begin(), group.end(), [&](auto* a, auto* b) { return bytes(a) > bytes(b); });
    if (mapped) {
      auto& kept = plan.groups.emplace_back();
      kept.experts = experts;
      kept.routed = routed;
      for (const auto* f : group) kept.layers.emplace_back(first(*f), f->down);
      const auto split = mapped_cold_split(experts, routed, group.size(), o.gpu_experts);
      for (size_t i = 0; i < group.size(); ++i)
        for (int w : projections(*group[i])) plan.hot[w] = experts - split[i];
      continue;
    }
    if (expects_cold_route(experts, cold, routed)) continue;
    const int per_layer = experts - (routed - 1) * cold;
    size_t remaining = size_mul(group.size(), size_t(cold));
    for (const auto* f : group) {
      const int n = int(std::min(remaining, size_t(per_layer)));
      plan.hot[f->gate_up] = plan.hot[f->down] = experts - n;
      remaining -= n;
    }
  }
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE || compact_mtp_moe[size_t(i)]) continue;
    const auto& f = d.blocks[i].moe;
    if (plan.hot[first(f)] < f.n_experts) {
      if (mapped)
        plan.direct = true;
      else
        plan.cold.include(f.hidden, f.inter, f.top_k);
    }
    const auto ws = projections(f);
    for (size_t k = 0; k < ws.size(); ++k) {
      const int w = ws[k];
      if (plan.direct && o.keep_expert_archive && plan.hot[w] < f.n_experts &&
          expects_cold_route(f.n_experts, f.n_experts - plan.hot[w], f.top_k)) {
        const auto projection = expert_layout(weight(w), o.packed_blocks);
        auto& slot = plan.prefill_slots[size_t(prompt_slot(f.separate_gate_up, w == f.down ? 2 : int(k)))];
        // Each plane starts on a VMM granule so its resident pages can appear in the prompt view.
        const size_t gran = vmm_granularity();
        auto rounded = [gran](size_t n) { return size_add(n, gran - 1) / gran * gran; };
        slot = std::max(slot, size_add(rounded(projection.payload_bytes()), rounded(projection.scale_bytes())));
      }
      if (plan.experts[w]) continue;
      plan.experts[w] = 1;
      const auto& src = weight(w);
      const auto layout = expert_layout(src, o.packed_blocks);
      const size_t e = size_t(f.n_experts), hot = std::min(e, size_t(plan.hot[w]));
      if (plan.direct && hot < e) {
        const size_t granule = vmm_granularity();
        plan.largest_plane = std::max(plan.largest_plane, layout.payload_bytes());
        for (size_t bytes : {layout.payload_bytes(), layout.scale_bytes(), layout.expert_scales * sizeof(float)}) {
          if (bytes < granule && hot) {
            plan.resident_expert_bytes = size_add(plan.resident_expert_bytes, bytes);
            continue;
          }
          const size_t device = size_mul(hot, bytes / e) / granule * granule;
          const size_t total = size_add(bytes, granule - 1) / granule * granule;
          plan.resident_expert_bytes = size_add(plan.resident_expert_bytes, device);
          plan.mapped_expert_bytes = size_add(plan.mapped_expert_bytes, device);
          plan.pinned_bytes = size_add(plan.pinned_bytes, total - device);
          plan.pageable_bytes =
              size_add(plan.pageable_bytes, size_mul(total / granule, sizeof(uint8_t) + sizeof(unsigned long long)));
        }
        continue;
      }
      plan.resident_expert_bytes = size_add(plan.resident_expert_bytes, size_mul(hot, layout.bytes() / e));
      if (hot == e) continue;
      if (o.keep_expert_archive) {
        const auto bank = ExpertBankLayout::from(layout, e, e - hot);
        plan.cold.bank_bytes = std::max(plan.cold.bank_bytes, bank.bytes(bank.count));
        plan.pageable_bytes = size_add(plan.pageable_bytes, bank.archive_bytes(e - hot));
      }
      const size_t raw = layout.format == ExpertLayout::bf16_rows ? layout.payload_bytes() : src.t->nbytes;
      plan.pageable_bytes =
          size_add(plan.pageable_bytes, size_mul(e - hot, raw / e + (src.scale2 ? sizeof(float) : 0)));
    }
  }
  if (plan.direct) {
    for (const size_t bytes : plan.prefill_slots) {
      plan.workspace_bytes = size_add(plan.workspace_bytes, bytes);
      plan.post_bind_workspace_bytes = size_add(plan.post_bind_workspace_bytes, bytes);
    }
    std::set<std::pair<int, int>> pairs;
    if (o.expert_adapt) plan.workspace_bytes = size_add(plan.workspace_bytes, vmm_granularity());
    for (int i = 0; i < d.n_blocks; ++i) {
      if (d.blocks[i].kind != FLYX_BLOCK_MOE || compact_mtp_moe[size_t(i)]) continue;
      const auto& f = d.blocks[i].moe;
      if (plan.hot[first(f)] < f.n_experts && pairs.emplace(first(f), f.down).second) {
        const size_t n = f.n_experts;
        plan.workspace_bytes = size_add(plan.workspace_bytes, n * (2 * sizeof(uint32_t) + sizeof(int) + sizeof(uint8_t)));
        plan.pageable_bytes =
            size_add(plan.pageable_bytes, n * (3 * sizeof(uint32_t) + 2 * sizeof(int) + 3 * sizeof(uint64_t)));
      }
    }
  }
  std::set<int> placed;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE || compact_mtp_moe[size_t(i)] || d.blocks[i].moe.separate_gate_up) continue;
    const auto& f = d.blocks[i].moe;
    if (plan.direct || !o.keep_expert_archive || !o.expert_adapt || !plan.hot[f.gate_up] ||
        plan.hot[f.gate_up] >= f.n_experts || f.gate_up == f.down || partner[f.gate_up] != f.down ||
        partner[f.down] != f.gate_up || !placed.insert(f.gate_up).second)
      continue;
    plan.placement_blocks.push_back(i);
    const size_t n = f.n_experts;
    const size_t place_bytes = n * (sizeof(int) + sizeof(uint32_t));
    plan.workspace_bytes = size_add(plan.workspace_bytes, place_bytes);
    plan.post_bind_workspace_bytes = size_add(plan.post_bind_workspace_bytes, place_bytes);
    plan.pageable_bytes = size_add(plan.pageable_bytes, n * (2 * sizeof(int) + sizeof(uint64_t) + sizeof(uint32_t)));
  }
  plan.stream = estimate_stream(d, draft, o);
  plan.workspace_bytes = size_add(plan.workspace_bytes, size_add(plan.stream.ring_bytes, plan.cold.device_bytes()));
  plan.post_bind_workspace_bytes = size_add(plan.post_bind_workspace_bytes, plan.cold.device_bytes());
  plan.pageable_bytes = size_add(plan.pageable_bytes, plan.cold.pageable_bytes());
  plan.pinned_bytes = size_add(plan.pinned_bytes, size_add(plan.cold.pinned_bytes(), plan.stream.host_bytes));
  return plan;
}
OffloadPlan plan_offload(const flyx_model_desc& desc, const BackendOptions& options, uint64_t held_pinned) {
  auto plan = make_plan(desc, options);
  // Cold experts on the CPU, or layers of separately stored gate and up kept whole: expert_direct=0 asks for it, else
  // what keeps them off mapped pages (said at load).
  auto said = [&](OffloadPlan& p, std::string why) {
    if (p.cold.pairs || p.separate_resident) p.cpu_why = std::move(why);
  };
  // The refusal is asked only where it is said: asking it probes the driver, which a plan with no cold expert and no
  // layer kept whole must not (make_plan's rule).
  if (!options.expert_direct) said(plan, "expert_direct=0 asks for it");
  else if (!plan.direct && (plan.cold.pairs || plan.separate_resident)) said(plan, expert_pages_refusal());
  if (!plan.direct && !plan.pinned_bytes) return plan;
  const uint64_t live = query_pinned_budget(options);
  const uint64_t budget = live == UINT64_MAX ? live : live + std::min(held_pinned, UINT64_MAX - live);
  // No expert resident (gpu_experts=0) stays mapped: every page in host memory, read by the GPU's kernels, the same
  // tokens as any split.  The CPU path's arithmetic makes the tokens depend on the split, so only a mapping that cannot
  // be made takes it: host pages past the pinned budget, or planes under the driver's mapping granularity.
  if (plan.direct && (!plan.pinned_bytes || plan.pinned_bytes > budget || plan.largest_plane < vmm_granularity())) {
    char why[192];
    if (plan.pinned_bytes > budget)
      std::snprintf(why, sizeof why, "the experts' host pages (%.2f GiB) exceed the pinned host memory budget (%.2f GiB)",
                    double(plan.pinned_bytes) / (1 << 30), double(budget) / (1 << 30));
    else
      std::snprintf(why, sizeof why,
                    "the experts' planes (the largest %.2f MiB) are smaller than the driver's %.0f MiB mapping granularity",
                    double(plan.largest_plane) / (1 << 20), double(vmm_granularity()) / (1 << 20));
    auto cpu = options;
    cpu.expert_direct = false;
    plan = make_plan(desc, cpu);
    said(plan, why);
  }
  plan.fit_pinned(budget);
  return plan;
}
}  // namespace flyx::cuda
