// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/engine.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/exec/apply_candidate.h"
#include "core/exec/backend_abilities_adapter.h"
#include "core/plan/offload_planner.h"
#include "core/exec/budget.h"
#include "core/exec/generation.h"
#include "core/exec/load_expert_placement.h"
#include "core/exec/load_layer_groups.h"
#include "core/exec/load_manifests.h"
#include "core/exec/plans.h"
#include "core/exec/post_open_quotes.h"
#include "core/interfaces/atomic_file.h"
#include "core/interfaces/options.h"
#include "core/modelfile/load_reads.h"
#include "core/os/env.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/baked_state.h"
#include "core/plan/budget.h"
#include "core/plan/joint_fit.h"
#include "core/plan/layout_generator.h"
#include "core/plan/load_fit.h"
#include "core/plan/memory_table.h"
#include "core/plan/move_cost.h"
#include "core/plan/offload_plan.h"
#include "core/plan/offload_planner.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/pass_width.h"
#include "core/plan/plan_prices.h"
#include "core/plan/plan_trace.h"
#include "core/plan/residency.h"
#include "core/plan/residency_fitter.h"
#include "core/plan/resource_walk.h"
#include "core/plan/split_passes.h"
#include "core/plan/stream_arena.h"
#include "core/plan/time_source.h"
#include "core/plan/walk_projection.h"
#include "core/resources/core_ledger.h"
#include "core/speculation/calibrate.h"

namespace flyx {

namespace {

struct QuotedPlanSet {
  std::vector<plan::OffloadPlan> plans;
  std::vector<plan::PlanTrafficOverlay> overlays;
  std::vector<plan::MemoryNeeded::CandidateQuote> bills;
};

std::vector<std::pair<std::string, std::string>> startup_stage_kernels() {
  return {
      {"ple", "cuda_ple"},
      {"hc_attn_mix", "cuda_hc_mix"},
      {"hc_ffn_mix", "cuda_hc_mix"},
      {"hc_attn_scatter", "cuda_hc_scatter"},
      {"hc_ffn_scatter", "cuda_hc_scatter"},
      {"attn_qkv", "cuda_attn_qkv"},
      {"qsa_index", "cuda_qsa_index"},
      {"attn_gpu", "cuda_attn_gpu"},
      {"attn_gpu_decode", "cuda_attn_gpu_decode"},
      {"attn_gpu_prefill", "cuda_attn_gpu_prefill"},
      {"qsa_attn_gpu_decode", "cuda_qsa_attn_gpu_decode"},
      {"qsa_attn_gpu_prefill", "cuda_qsa_attn_gpu_prefill"},
      {"attn_cpu", "cpu_attn"},
      {"attn_merge", "cuda_attn_merge"},
      {"attn_o", "cuda_attn_o"},
      {"gdn_qkv", "cuda_gdn_qkv"},
      {"gdn_round", "cuda_gdn_round"},
      {"gdn_conv", "cuda_gdn_conv"},
      {"gdn_recur", "cuda_gdn_recur"},
      {"gdn_o", "cuda_gdn_o"},
      {"ffn", "cuda_ffn"},
      {"moe_router", "cuda_moe_router"},
      {"moe_router_decode", "cuda_moe_router_decode"},
      {"moe_router_prefill", "cuda_moe_router_prefill"},
      {"moe_cpu", "cpu_moe"},
      {"moe_gpu", "cuda_moe_gpu"},
      {"moe_gpu_decode", "cuda_moe_gpu_decode"},
      {"moe_gpu_prefill", "cuda_moe_gpu_prefill"},
      {"moe_gpu_act", "cuda_moe_gpu_act"},
      {"moe_shared", "cuda_moe_shared"},
      {"moe_merge", "cuda_moe_merge"},
    };
}

int startup_representative_block(const flyx_model_desc& mdesc, const plan::KernelScope& ks) {
    const std::string& k = ks.kernel;
    const auto& d = ks.dims;
    if (d.weight_storage_block >= 0 && d.weight_storage_block < mdesc.n_blocks)
      return d.weight_storage_block;
    for (int32_t bi = 0; bi < mdesc.n_blocks; ++bi) {
      const auto& b = mdesc.blocks[bi];
      if (k.rfind("cuda_gdn_", 0) == 0 && b.kind == FLYX_BLOCK_GDN) {
        if ((d.gdn_nk <= 0 || b.gdn.nk == d.gdn_nk) && (d.gdn_dv <= 0 || b.gdn.dv == d.gdn_dv)) return int(bi);
      } else if ((k.rfind("cuda_attn_", 0) == 0 || k.rfind("cuda_qsa_", 0) == 0) &&
                 (b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_REL_ATTN)) {
        const bool want_qsa = (d.qsa_keep > 0 && d.qsa_group > 0);
        if (b.kind == FLYX_BLOCK_ATTN) {
          const bool has_qsa = (b.attn.has_indexer != 0);
          if (want_qsa == has_qsa && (d.n_heads <= 0 || b.attn.n_heads == d.n_heads) &&
              b.attn.window == d.sliding_window) {
            return int(bi);
          }
        } else if (!want_qsa && (d.n_heads <= 0 || b.rel_attn.n_heads == d.n_heads) &&
                   b.rel_attn.window == d.sliding_window && b.rel_attn.loop_rank == d.loop_rank) {
          return int(bi);
        }
      } else if (k.rfind("cuda_moe_", 0) == 0 && b.kind == FLYX_BLOCK_MOE) {
        if (b.moe.n_experts != d.n_experts || b.moe.inter != d.expert_inter || b.moe.loop_rank != d.loop_rank)
          continue;
        if (d.moe_expert_one_bytes >= 0) {
          auto bytes = [&](int weight) {
            return weight >= 0 && weight < mdesc.n_weights && mdesc.weights[weight].t
                ? double(mdesc.weights[weight].t->nbytes) : 0.0;
          };
          const double gate_up = b.moe.gate_up >= 0 ? bytes(b.moe.gate_up) : bytes(b.moe.gate) + bytes(b.moe.up);
          if ((gate_up + bytes(b.moe.down)) / b.moe.n_experts != d.moe_expert_one_bytes) continue;
        }
        return int(bi);
      } else if (k == "cuda_ffn" && b.kind == FLYX_BLOCK_MLP) {
        if (b.mlp.inter == d.inter) return int(bi);
      } else if (k.rfind("cuda_hc_", 0) == 0 && b.kind == FLYX_BLOCK_HC) {
        return int(bi);
      } else if (k == "cuda_ple" && b.kind == FLYX_BLOCK_PLE) {
        return int(bi);
      }
    }
    return -1;
}

// The logical layers that hold one set of expert weights (a looped model visits its physical layers again): each
// layer's group is the first layer reading the same expert matrices, -1 where it has no experts.  A per-layer expert
// split must give every layer of a group one count (the backend refuses otherwise).  The walk is the backend's own
// layer order (a mixer opens a layer, an FFN block belongs to the open one); empty where it does not reach
// n_layers.
std::vector<int> new_planner_expert_layer_groups(const flyx_model_desc& desc, int n_layers) {
  std::vector<bool> draft(size_t(std::max(0, desc.n_blocks)), false);
  for (int i = 0; i < desc.n_blocks; ++i) {
    if (desc.blocks[i].kind != FLYX_BLOCK_MTP) continue;
    for (const int part : {desc.blocks[i].mtp.attn, desc.blocks[i].mtp.mlp})
      if (part >= 0 && part < desc.n_blocks) draft[size_t(part)] = true;
  }
  std::vector<int> groups;
  std::map<int, int> first_layer_of_matrix;
  bool awaiting_ffn = false;
  for (int i = 0; i < desc.n_blocks; ++i) {
    if (draft[size_t(i)]) continue;
    const auto& block = desc.blocks[i];
    const bool mixer = block.kind == FLYX_BLOCK_ATTN || block.kind == FLYX_BLOCK_GDN ||
                       block.kind == FLYX_BLOCK_REL_ATTN;
    const bool moe = block.kind == FLYX_BLOCK_MOE;
    if (!mixer && !moe && block.kind != FLYX_BLOCK_MLP) continue;
    if (mixer || !awaiting_ffn) groups.push_back(-1);
    awaiting_ffn = mixer;
    if (!moe) continue;
    const int matrix = block.moe.gate_up >= 0 ? block.moe.gate_up : block.moe.gate;
    groups.back() = first_layer_of_matrix.emplace(matrix, int(groups.size()) - 1).first->second;
  }
  if (int(groups.size()) != n_layers) groups.clear();
  return groups;
}

int new_planner_legal_max_prefill_rows(int backend_max, int ctx, int align) {
  const int safe_ctx = std::max(1, ctx);
  const int safe_align = std::max(1, align);
  int cap = (backend_max > 0) ? std::min(backend_max, safe_ctx) : safe_ctx;
  cap = (cap / safe_align) * safe_align;
  return std::max(0, cap);
}

void collect_quote_independent_transfers(const plan::MemoryNeeded::CandidateQuote& b,
                                         bool dense_covered_by_layers,
                                         std::vector<plan::IndependentTransferTerm>& out) {
  out.clear();
  using PcieTraffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic;
  auto push_pcie = [&](const char* name, const PcieTraffic& term, bool from_drafter) {
    if (!term.applies) return;
    out.push_back(plan::IndependentTransferTerm{name, plan::IndependentTransferTerm::Kind::pcie_h2d,
                                                term.host_memory_class, term.bytes, term.phase, term.unit,
                                                term.counted_by, term.scope, from_drafter, true});
  };
  auto push_optional_pcie = [&](const char* name, const std::optional<PcieTraffic>& term) {
    if (term) push_pcie(name, *term, false);
  };
  auto push_disk = [&](const char* name, const std::optional<plan::MemoryNeeded::CandidateQuote::DiskRead>& term) {
    if (!term.has_value() || !term->applies) return;
    out.push_back(plan::IndependentTransferTerm{name, plan::IndependentTransferTerm::Kind::disk_read, std::nullopt,
                                                term->bytes, term->phase, term->unit, term->counted_by, term->scope,
                                                false, true});
  };
  push_optional_pcie("qsa_prefill_pcie_traffic", b.qsa_prefill_pcie_traffic);
  push_optional_pcie("qsa_decode_pcie_traffic", b.qsa_decode_pcie_traffic);
  push_optional_pcie("mtp_prefill_context_pcie_traffic", b.mtp_prefill_context_pcie_traffic);
  push_optional_pcie("mtp_decode_context_pcie_traffic", b.mtp_decode_context_pcie_traffic);
  push_optional_pcie("mtp_decode_predict_pcie_traffic", b.mtp_decode_predict_pcie_traffic);
  if (!dense_covered_by_layers) {
    push_optional_pcie("main_model_non_expert_prefill_pcie_traffic", b.main_model_non_expert_prefill_pcie_traffic);
    push_optional_pcie("main_model_non_expert_decode_pcie_traffic", b.main_model_non_expert_decode_pcie_traffic);
  }
  push_optional_pcie("ple_prefill_pcie_traffic", b.ple_prefill_pcie_traffic);
  push_optional_pcie("ple_prefill_pcie_pinned_traffic", b.ple_prefill_pcie_pinned_traffic);
  push_optional_pcie("ple_prefill_pcie_pageable_traffic", b.ple_prefill_pcie_pageable_traffic);
  push_optional_pcie("ple_decode_pcie_traffic", b.ple_decode_pcie_traffic);
  push_optional_pcie("ple_decode_pcie_pinned_traffic", b.ple_decode_pcie_pinned_traffic);
  push_optional_pcie("ple_decode_pcie_pageable_traffic", b.ple_decode_pcie_pageable_traffic);
  push_disk("ple_prefill_disk_reads", b.ple_prefill_disk_reads);
  push_disk("ple_decode_disk_reads", b.ple_decode_disk_reads);
  push_optional_pcie("vision_prefill_pcie_traffic", b.vision_prefill_pcie_traffic);
  for (const auto& d : b.drafter_pcie_traffic) {
    push_pcie("drafter_prefill_pcie_traffic", d.prefill_pcie_traffic, true);
    push_pcie("drafter_decode_pcie_traffic", d.decode_pcie_traffic, true);
  }
}

QuotedPlanSet build_plans_from_quote_list(const plan::BakedState& baked,
                                          std::span<const plan::MemoryNeeded::CandidateQuote> quotes,
                                          const std::string& start_candidate_id,
                                          std::span<const plan::MemoryEntry> entries = {}) {
  QuotedPlanSet out;
  const int n_layers = baked.layer_count();
  std::vector<int> shared_owner(size_t(n_layers), -1);
  for (int l = 0; l < n_layers; ++l) {
    const int sh = (size_t(l) < baked.layer_static.size()) ? baked.layer_static[size_t(l)].shared_residency_layer : -1;
    shared_owner[size_t(l)] = (sh >= 0 && sh < n_layers) ? sh : l;
  }

  for (const auto& q : quotes) {
    if (!start_candidate_id.empty() && q.prior_candidate_id.has_value() &&
        *q.prior_candidate_id != start_candidate_id) {
      continue;
    }
    // A move the device has no room for is no candidate: it would be refused at admission (or run out of memory).
    if (baked.device_room_for_moves.has_value() && !q.fits_room_for_move(*baked.device_room_for_moves)) continue;
    const bool own_rb = q.borrow_target.has_value() ||
                        (baked.shared_row_buffers > 0 && q.rows_per_pass > baked.shared_row_buffers);
    plan::OffloadPlan p;
    p.rows_per_pass = std::max(1, q.rows_per_pass);
    p.order = q.order;
    p.own_row_buffers = own_rb;
    p.layers.resize(size_t(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      const int max_e = (size_t(l) < baked.layer_static.size()) ? baked.layer_static[size_t(l)].experts : 0;
      const bool dense = (size_t(l) < q.layer_residency.size())
                             ? q.layer_residency[size_t(l)].dense_on_device
                             : (l < q.gpu_layers);
      const int raw_e = (size_t(l) < q.layer_residency.size())
                            ? q.layer_residency[size_t(l)].resident_experts
                            : q.gpu_experts_per_layer;
      const int res_e = (max_e > 0) ? std::clamp(raw_e, 0, max_e) : 0;
      p.layers[size_t(l)] = plan::LayerPlan{dense, res_e, q.cold_path};
    }

    // Derive moves_before (S -> L) and moves_after (L -> N) from residency deltas.
    const auto& end_r = baked.end_residency.empty() ? baked.residency : baked.end_residency;
    for (int l = 0; l < n_layers; ++l) {
      if (shared_owner[size_t(l)] != l) continue;
      const int s_exp = (size_t(l) < baked.residency.size()) ? baked.residency[size_t(l)].resident_experts : p.layers[size_t(l)].resident_experts;
      if (s_exp > p.layers[size_t(l)].resident_experts) {
        p.moves_before.steps.push_back(plan::MoveStep{plan::MoveStep::Action::drop_experts, l,
                                                      p.layers[size_t(l)].resident_experts, s_exp,
                                                      q.download_bytes.value_or(0), true, false});
      }
    }
    if (own_rb && q.workspace_bytes > 0) {
      p.moves_before.steps.push_back(
          plan::MoveStep{plan::MoveStep::Action::alloc_row_buffers, -1, 0, 0, q.workspace_bytes, false, false});
      p.moves_after.steps.push_back(
          plan::MoveStep{plan::MoveStep::Action::free_row_buffers, -1, 0, 0, q.workspace_bytes, false, false});
    }
    for (int l = 0; l < n_layers; ++l) {
      if (shared_owner[size_t(l)] != l) continue;
      const int s_exp = (size_t(l) < baked.residency.size()) ? baked.residency[size_t(l)].resident_experts : p.layers[size_t(l)].resident_experts;
      if (p.layers[size_t(l)].resident_experts > s_exp) {
        p.moves_before.steps.push_back(plan::MoveStep{plan::MoveStep::Action::bring_in_experts, l, s_exp,
                                                      p.layers[size_t(l)].resident_experts, q.upload_bytes.value_or(0),
                                                      true, false});
      }
      const int n_exp = (size_t(l) < end_r.size()) ? end_r[size_t(l)].resident_experts : s_exp;
      if (p.layers[size_t(l)].resident_experts > n_exp) {
        p.moves_after.steps.push_back(plan::MoveStep{plan::MoveStep::Action::drop_experts, l, n_exp,
                                                     p.layers[size_t(l)].resident_experts, 0, true, false});
      } else if (n_exp > p.layers[size_t(l)].resident_experts) {
        p.moves_after.steps.push_back(plan::MoveStep{plan::MoveStep::Action::bring_in_experts, l,
                                                     p.layers[size_t(l)].resident_experts, n_exp,
                                                     q.return_bytes.value_or(q.download_bytes.value_or(0)), true, false});
      }
    }

    plan::PlanTrafficOverlay ov;
    ov.is_load_candidate = q.pre_open;
    ov.workspace_bytes = q.workspace_bytes;
    ov.evict_bytes = (!start_candidate_id.empty() && q.candidate_id == start_candidate_id) ? 0 : q.download_bytes.value_or(0);
    ov.reload_bytes = (!start_candidate_id.empty() && q.candidate_id == start_candidate_id) ? 0 : q.upload_bytes.value_or(0);
    ov.invalidates_graph = q.borrow_target.has_value();
    ov.outward_quote = plan::QuoteRef{q.candidate_id, q.quote_id, q.quote_version};
    ov.return_fence_bytes = q.return_bytes.value_or(0);
    // Attach matching return quote if present in the same quote batch.
    for (const auto& rq : quotes) {
      if (rq.prior_candidate_id.has_value() && *rq.prior_candidate_id == q.candidate_id && !rq.borrow_target.has_value()) {
        ov.return_quote = plan::QuoteRef{rq.candidate_id, rq.quote_id, rq.quote_version};
        ov.return_evict_bytes = rq.download_bytes.value_or(0);
        ov.return_reload_bytes = rq.upload_bytes.value_or(0);
        ov.return_invalidates_graph = rq.borrow_target.has_value();
        break;
      }
    }
    const bool bill_has_hosted_kv_copy = q.hosted_copies > 0;
    double total_whole_off = 0.0;
    for (int l = 0; l < n_layers; ++l) {
      double whole_pinned = 0.0, whole_pageable = 0.0, whole_disk = 0.0;
      int n_exp = (size_t(l) < baked.layer_static.size()) ? std::max(0, baked.layer_static[size_t(l)].experts) : 0;
      bool cold_pageable = false, cold_disk = false;
      const int res_e = p.layers[size_t(l)].resident_experts;
      if (q.dense_host_cells.has_value()) {
        for (const auto& cell : *q.dense_host_cells) {
          if (cell.layer == l && cell.kind == plan::MemoryEntry::Kind::whole_layer) {
            if (cell.location == plan::MemoryLocation::pinned_ram) whole_pinned += double(cell.bytes);
            else if (cell.location == plan::MemoryLocation::pageable_ram) whole_pageable += double(cell.bytes);
            else if (cell.location == plan::MemoryLocation::disk) whole_disk += double(cell.bytes);
          }
        }
      }
      for (const auto& e : entries) {
        if (e.drafter_id >= 0 || e.layer != l) continue;
        if (e.kind == plan::MemoryEntry::Kind::whole_layer && !q.dense_host_cells.has_value() &&
            !p.layers[size_t(l)].dense_on_device) {
          if (e.location == plan::MemoryLocation::pinned_ram) whole_pinned += double(e.bytes);
          else if (e.location == plan::MemoryLocation::pageable_ram) whole_pageable += double(e.bytes);
          else if (e.location == plan::MemoryLocation::disk) whole_disk += double(e.bytes);
        } else if (e.kind == plan::MemoryEntry::Kind::moe_expert) {
          n_exp = std::max(n_exp, e.expert + 1);
          if (e.expert >= res_e) {
            if (e.location == plan::MemoryLocation::pageable_ram) cold_pageable = true;
            else if (e.location == plan::MemoryLocation::disk) cold_disk = true;
          }
        }
      }
      const bool baked_write_kv_to_host =
          (size_t(l) < baked.layer_static.size()) && baked.layer_static[size_t(l)].write_kv_to_host;
      const bool baked_has_copy =
          (size_t(l) < baked.layer_static.size()) && baked.layer_static[size_t(l)].has_host_kv_copy;
      double copy_bpp = (size_t(l) < q.layer_host_kv_copy_bytes_per_pos.size())
                            ? std::max(0.0, q.layer_host_kv_copy_bytes_per_pos[size_t(l)])
                            : 0.0;
      if (!(copy_bpp > 0.0) && size_t(l) < baked.layer_static.size()) {
        copy_bpp = std::max(0.0, baked.layer_static[size_t(l)].host_kv_copy_bytes_per_pos);
      }
      const bool layer_has_hosted_copy =
          bill_has_hosted_kv_copy ? (copy_bpp > 0.0 || baked_has_copy) : baked_has_copy;
      const bool layer_kv_to_host = baked_write_kv_to_host;
      const double whole_off = whole_pinned + whole_pageable + whole_disk;
      total_whole_off += whole_off;
      const bool layer_off_device = !p.layers[size_t(l)].dense_on_device &&
          (size_t(l) >= baked.layer_static.size() || !baked.layer_static[size_t(l)].direct_weight_access);
      if (whole_off > 0.0 || layer_off_device || (n_exp > 0 && res_e < n_exp) ||
          layer_kv_to_host || layer_has_hosted_copy) {
        plan::LayerTrafficOverlay u;
        u.layer = l;
        u.write_kv_to_host = layer_kv_to_host;
        u.has_host_kv_copy = layer_has_hosted_copy;
        u.host_kv_copy_bytes_per_pos = layer_has_hosted_copy ? copy_bpp : 0.0;
        u.weight_on_disk = whole_disk > 0.0 || cold_disk;
        u.weight_pageable_host = (whole_pageable > 0.0 && whole_pinned == 0.0) || cold_pageable;
        u.weight_upload_bytes = whole_off;
        if (whole_pinned > 0.0 && whole_pageable > 0.0 && whole_off > 0.0) {
          u.weight_upload_pageable_bytes = whole_pageable;
        }
        if (u.weight_on_disk) {
          u.disk_read_bytes = whole_disk;
          u.host_staging_bytes = whole_disk;
        }
        if (size_t(l) < q.layer_residency.size()) {
          u.resident_experts = q.layer_residency[size_t(l)].resident_experts;
        }
        ov.layer_overlays.push_back(std::move(u));
      }
    }
    collect_quote_independent_transfers(q, total_whole_off > 0.0, ov.independent_transfers);
    out.plans.push_back(std::move(p));
    out.overlays.push_back(std::move(ov));
    out.bills.push_back(q);
  }
  return out;
}

QuotedPlanSet build_plans_from_table(const plan::BakedState& baked, const plan::MemoryTable& table) {
  std::vector<plan::MemoryNeeded::CandidateQuote> quotes;
  const auto& iq = table.issued_quotes();
  quotes.reserve(iq.size());
  for (const auto& [_, q] : iq) {
    quotes.push_back(q);
  }
  const std::string start_id = baked.start_candidate_id.value_or(std::string());
  return build_plans_from_quote_list(baked, quotes, start_id, table.entries());
}

// The inputs each kind of quantized weight takes, PREFILL/DECODE as --activations names them (one name: the same in
// both), e.g. "GGML blocks q8, MXFP4 experts mxfp8/q8"; empty for a model of floating-point weights alone.
std::string activations_summary(const flyx_model_desc& d) {
  std::vector<std::pair<std::string, std::string>> kinds;  // kind, mode, in the order first met
  auto add = [&](const std::string& kind, const std::string& mode) {
    for (const auto& k : kinds)
      if (k.first == kind && k.second == mode) return;
    kinds.emplace_back(kind, mode);
  };
  for (int i = 0; i < d.n_weights; ++i) {
    const flyx_weight& w = d.weights[i];
    if (!w.t) continue;
    const int32_t dt = w.t->dtype;
    const bool nvfp4 = dt == FLYX_DT_NVFP4 || dt == FLYX_DT_GGML_NVFP4;
    if (nvfp4) {
      add(w.t->ndim == 3 ? "NVFP4 experts" : "NVFP4", w.activations == FLYX_ACT_NVFP4_BF16 ? "nvfp4/bf16" : "bf16");
    } else if (flyx_block_values(dt)) {
      const char* mode = w.activations == FLYX_ACT_Q8         ? "q8"
                         : w.activations == FLYX_ACT_BF16     ? "bf16"
                         : w.activations == FLYX_ACT_MXFP8    ? "mxfp8"
                         : w.activations == FLYX_ACT_MXFP8_Q8 ? "mxfp8/q8"
                                                              : "exact";
      add(dt == FLYX_DT_GGML_MXFP4 ? "MXFP4" : "GGML blocks", mode);
    }
  }
  // MXFP4 weights taking what the other GGML blocks take are told among them
  auto blocks_take = [&](const std::string& mode) {
    for (const auto& k : kinds)
      if (k.first == "GGML blocks" && k.second == mode) return true;
    return false;
  };
  std::string out;
  for (const auto& [kind, mode] : kinds) {
    if (kind == "MXFP4" && blocks_take(mode)) continue;
    out += (out.empty() ? "" : ", ") + (kind == "MXFP4" ? std::string("MXFP4 experts") : kind) + " " + mode;
  }
  return out;
}

int32_t to_abi_vision_device(interfaces::VisionDeviceMode m) {
  switch (m) {
    case interfaces::VisionDeviceMode::kDisk: return FLYX_VISION_DEV_DISK;
    case interfaces::VisionDeviceMode::kHost: return FLYX_VISION_DEV_HOST;
    case interfaces::VisionDeviceMode::kGpu: return FLYX_VISION_DEV_GPU;
    case interfaces::VisionDeviceMode::kAuto: return FLYX_VISION_DEV_AUTO;
  }
  return FLYX_VISION_DEV_DISK;
}

int32_t to_abi_vision_quant(interfaces::VisionQuantMode m) {
  switch (m) {
    case interfaces::VisionQuantMode::kQ8: return FLYX_VISION_QUANT_Q8;
    case interfaces::VisionQuantMode::kExact: return FLYX_VISION_QUANT_EXACT;
    case interfaces::VisionQuantMode::kNvfp4: return FLYX_VISION_QUANT_NVFP4;
  }
  return FLYX_VISION_QUANT_Q8;
}

int32_t to_abi_draft_weights(interfaces::DraftWeightsMode m) {
  switch (m) {
    case interfaces::DraftWeightsMode::kAuto: return FLYX_DRAFT_WEIGHTS_AUTO;
    case interfaces::DraftWeightsMode::kNvfp4: return FLYX_DRAFT_WEIGHTS_NVFP4;
    case interfaces::DraftWeightsMode::kQ8: return FLYX_DRAFT_WEIGHTS_Q8;
    case interfaces::DraftWeightsMode::kExact: return FLYX_DRAFT_WEIGHTS_EXACT;
  }
  return FLYX_DRAFT_WEIGHTS_AUTO;
}

// Require meaningful VRAM savings (>= 128 MiB and >= 10% of drafter weights) before elastic loading steps
// draft_weights down to NVFP4 â€” avoids spurious downgrades on already-4-bit GGUF drafters like Q4_K_M.
bool meaningful_draft_savings(const flyx_load_estimate& est) {
  constexpr uint64_t kMinSavingsBytes = 128ull << 20;
  return est.draft_compact_savings >= kMinSavingsBytes &&
         est.draft_compact_savings * 10 >= est.draft_weights_bytes;
}

bool set_kv_method(const EngineOptions& opt, plan::KvTiers* tiers, std::string* err) {
  interfaces::KvMethodSpec spec;
  if (!interfaces::parse_kv_method(opt.kv_method, &spec, err)) return false;
  if (spec.kind == interfaces::KvMethodKind::kExact) return true;
  const bool strata = spec.kind == interfaces::KvMethodKind::kStrata;
  if (opt.draft_trees && strata)
    return *err = "--draft-trees: strata attention reads chains of drafts only", false;
  // Trees of drafts read every position even in auto mode.
  if (!opt.draft_trees) tiers->method = strata ? FLYX_KV_STRATA : FLYX_KV_AUTO;
  tiers->method_arg = spec.bits;
  return true;
}

// A model file read from disk on a thread of its own while the load runs (ModelFile::read_ahead): the backend's
// upload then finds its bytes in memory instead of reading each page as it first touches it (the 27B's 2-bit file
// from an uncached NVMe disk: 2.6 GB/s by page faults, 6 GB/s read ahead). Only for files that fit
// in the memory available, so that reading ahead does not push out what the upload has yet to read.
class ReadAhead {
 public:
  void start(const ModelFile& file) {
    // When the OS supports unbuffered direct reads (LoadReads), only prefetch into the OS page cache if the file
    // fits in half of available RAM so page-cache population never collides with host weight slabs.
    const uint64_t limit = os::load_reads_unbuffered() ? (available_ / 2u) : available_;
    if (!thread_.joinable() && available_ && file.bytes() < limit) {
      stop_ = false;
      thread_ = std::thread([this, &file] { file.read_ahead(stop_); });
    }
  }
  ~ReadAhead() { stop(); }
  void stop() {
    if (thread_.joinable()) {
      stop_ = true;
      thread_.join();
    }
  }
  // Whether this load read the file ahead (it fits in the memory available: the file cache keeps it).
  bool started() const { return thread_.joinable() || stop_; }
  // For the load's report.
  std::string what() const {
    return started() ? "read ahead" : "not read ahead: " + gb(available_) + " of memory available";
  }

 private:
  const uint64_t available_ = os::system_memory().available;
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

// The bytes of the model's files an open copies: the views its description binds that lie in the files' mappings, each
// once, less a table it reads rows of on demand after the load (on_demand: a PLE / n-gram table on the disk or in
// hybrid placement), which the open never reads whole.
uint64_t open_file_bytes(const flyx_model_desc& d, const std::vector<const os::MappedFile*>& files,
                         const flyx_tensor_view* on_demand) {
  auto mapped = [&](const void* p) {
    const auto at = reinterpret_cast<uintptr_t>(p);
    for (const os::MappedFile* f : files) {
      const auto base = reinterpret_cast<uintptr_t>(f->data());
      if (base && at >= base && at - base < f->size()) return true;
    }
    return false;
  };
  std::unordered_set<const void*> seen;
  uint64_t n = 0;
  for (int i = 0; i < d.n_weights; ++i) {
    const flyx_tensor_view* v = d.weights[i].t;
    if (!v || !v->data || (on_demand && v->data == on_demand->data) || !mapped(v->data)) continue;
    if (seen.insert(v->data).second)
      n = v->nbytes > UINT64_MAX - n ? UINT64_MAX : n + v->nbytes;  // saturates: a huge count stays huge
  }
  return n;
}

// The context a round's cost is measured at a second time (its cost per token of context from the two): 1024
// tokens, a multiple of the prefill alignment (a checkpoint there brings the scratch sequence back), where the
// context takes it; 0: none (a context too short to tell).
int long_calibration(int max_ctx, int align) {
  const int at = std::min(1024, max_ctx - 640) / align * align;
  return at >= 256 ? at : 0;
}

std::string model_drafters_str(const interfaces::Model& m) {
  std::string out;
  for (int d = 0; d < m.drafters(); ++d) out += (out.empty() ? "" : "+") + std::string(m.drafter_name(d));
  return out;
}

std::string nvfp4_adjustment(const interfaces::Model& m) {
  const char* title = nullptr;
  int companions = 0;
  for (int d = 0; d < m.drafters(); ++d) {
    if (std::string_view(m.drafter_name(d)) == "mtp") continue;
    ++companions;
    title = m.drafter_title(d);
  }
  const std::string subject = companions == 1 ? std::string(title) + " drafter" : "Drafter";
  return subject + " weights quantized to NVFP4 (4-bit) to save VRAM";
}

}  // namespace

bool recommended_drafters(const nlohmann::json& d, std::vector<std::string>* out) {
  out->clear();
  interfaces::DrafterMode mode;
  if (d.is_string()) {
    if (!interfaces::parse_drafter_mode(d.get_ref<const std::string&>(), &mode)) return false;
    out->push_back(d.get<std::string>());
    return true;
  }
  if (!d.is_array() || d.empty()) return false;
  for (const auto& w : d) {
    const bool named = w.is_string() && interfaces::parse_drafter_mode(w.get_ref<const std::string&>(), &mode) &&
                       mode != interfaces::DrafterMode::kAuto && mode != interfaces::DrafterMode::kAll &&
                       mode != interfaces::DrafterMode::kNone;
    if (!named || std::find(out->begin(), out->end(), w.get<std::string>()) != out->end()) {
      out->clear();
      return false;
    }
    out->push_back(w.get<std::string>());
  }
  return true;
}

// The settings measured best for a model file (its header's "recommended": flyx pack --recommended), under every other
// word: its drafter when neither the caller nor the environment named one (nor a drafter file to draft with).  Only
// the drafter: backend options stay the caller's and the environment's, so a downloaded file changes no rounding.
// "drafter" is a drafter word or a list of them, fastest first: the load drafts with the first, and the others are
// tried in turn when it gets a shorter context than asked or streams target layers from RAM (*later; Engine::load
// keeps the longest context, then the most target layers on the GPU).
bool apply_recommended(const nlohmann::json& h, EngineOptions* o, std::vector<std::string>* later) {
  const auto rec = h.is_object() ? h.find("recommended") : h.end();
  if (!h.is_object() || rec == h.end() || !rec->is_object()) return false;
  const auto drafter = rec->find("drafter");
  std::vector<std::string> words;
  if (!o->speculative || !o->drafter.empty() || !o->drafter_files.empty() || drafter == rec->end() ||
      !recommended_drafters(*drafter, &words))
    return false;
  o->drafter = words[0];
  std::string applied = " drafter " + words[0];
  for (size_t i = 1; i < words.size(); ++i) {
    applied += (i == 1 ? " (then " : ", ") + words[i];
    if (later) later->push_back(words[i]);
  }
  log::info("flyx: the model file's recommended settings:%s%s", applied.c_str(),
            words.size() > 1 ? " for a longer context or more target layers on the GPU)" : "");
  return true;
}

Engine::~Engine() {
  if (api_) {
    clear_unified_runtime();
    if (forced_.cached_plan) {
      api_->plan_free(forced_.cached_plan);
      forced_.cached_plan = nullptr;
      forced_.cached_plan_bm = nullptr;
    }
    if (forced_.plan) {
      api_->plan_free(forced_.plan);
      forced_.plan = nullptr;
    }
    if (borrow_.wide_plan) {
      api_->plan_free(borrow_.wide_plan);
      borrow_.wide_plan = nullptr;
    }
    borrow_.workspace_lease.release();
    step4_clear_plan_cache();
    if (step4_prices_mgr_) step4_prices_mgr_->stop();
    plan::free_plans(api_, &plans_);
    if (bm_) {
      invalidate_new_planner_wall_quotes(); api_->close(bm_);
    }
  }
}

void apply_environment(EngineOptions* o) {
  if (o->backend.empty()) o->backend = os::getenv_str(env::kBackend);
  if (o->backend_dir.empty()) o->backend_dir = os::getenv_str(env::kBackendDir);
  if (o->drafter.empty()) o->drafter = os::getenv_str(env::kDrafter);
  if (o->activations.empty()) o->activations = os::getenv_str(env::kActivations);
  const std::string env_opts = os::getenv_str(env::kBackendOptions);
  if (!env_opts.empty()) o->backend_options = o->backend_options.empty() ? env_opts : env_opts + "," + o->backend_options;
  if (!o->chat_native_given)
    if (const auto v = os::env_bool(env::kChatNative)) o->chat_native = *v;
  if (!o->lookup_given)
    if (const auto v = os::env_bool(env::kLookup)) o->lookup = *v;
  if (!o->draft_trees_given)
    if (const auto v = os::env_bool(env::kDraftTrees)) {
      o->draft_trees = *v;
      o->draft_trees_given = true;
    }
  if (!o->adaptive_given)
    if (const auto v = os::env_bool(env::kAdaptive)) o->adaptive = *v;
  if (!o->learn_costs_given)
    if (const auto v = os::env_bool(env::kLearnCosts)) o->learn_costs = *v;
  if (const auto v = os::env_bool(env::kPlanShadow)) o->plan_shadow = *v;
  if (const std::string plan = os::getenv_str(env::kPlan); plan == "live")
    o->plan_live = o->plan_shadow = true;
  else if (plan == "off")
    o->plan_shadow = o->plan_live = false;
  if (const std::string v = os::getenv_str(env::kWidePrefill); v == "all") o->wide_prefill_cpu = true;
  else if (v == "mapped") o->wide_prefill_cpu = false;
  if (const std::string v = os::getenv_str(env::kLoadReads); v == "off") o->load_reads = -1;
  else if (v == "on") o->load_reads = 1;
  else if (v == "auto") o->load_reads = 0;
  if (o->plan_calibration.empty()) o->plan_calibration = os::getenv_str(env::kPlanCalibration);
  if (!o->warm_prefill_given)
    if (const auto v = os::env_bool(env::kWarmPrefill)) o->warm_prefill = *v;
}

namespace {

// A session's room past the load estimate's (the round graphs' room, which only the plans lowered size), as a load that
// reopened for it measured it, kept between loads of a configuration in the strata profile cache's directory: a file a
// configuration, named by its key's hash, holding the key and the bytes.  A key that is not the file's, or a file that
// does not read, is none.
std::string session_room_path(const std::string& dir, const std::string& key) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (const char c : key) h = (h ^ uint8_t(c)) * 1099511628211ull;
  char name[48];
  std::snprintf(name, sizeof(name), "/session-room-%016llx.txt", static_cast<unsigned long long>(h));
  return dir + name;
}

constexpr size_t kMaxCacheFileBytes = 64u << 10;  // key + one number is < 1 KiB; larger files are not cache records

std::optional<uint64_t> read_session_room(const std::string& dir, const std::string& key) {
  if (dir.empty() || key.empty()) return std::nullopt;
  const auto text = interfaces::read_small_file(os::to_path(session_room_path(dir, key)), kMaxCacheFileBytes);
  if (!text) return std::nullopt;
  std::istringstream in(*text);
  std::string stored;
  uint64_t bytes = 0;
  if (!std::getline(in, stored)) return std::nullopt;
  if (!stored.empty() && stored.back() == '\r') stored.pop_back();
  if (stored != key || !(in >> bytes)) return std::nullopt;
  return bytes;
}

void write_session_room(const std::string& dir, const std::string& key, uint64_t bytes) {
  if (dir.empty() || key.empty()) return;
  interfaces::write_file_atomic(os::to_path(session_room_path(dir, key)),
                                key + "\n" + std::to_string(bytes) + "\n");
}

// Plain decoding's cost fit decision (cost_fit and cost_switch), kept between loads of this user beside the switch's
// measurements (os::strata_profile_dir): one file a key, the key's text on its first line, the decision on its second.
// A load of the same target, device, options, context and estimate takes it: a drafter's or prompt lookup's its switch
// without fitting the target alone first, plain decoding's its split, passes and switch without the ladder's attempts
// and the fit.  A stale record (free memory moved the estimate: the key) is a miss.
struct CostRecord {
  bool pick = false;  // a split the fit took (else the load's own, kept)
  int experts = -1, rows = 0, strata_from = -1;
};
std::string cost_record_path(const std::string& dir, const std::string& key) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (const char c : key) h = (h ^ uint8_t(c)) * 1099511628211ull;
  char name[48];
  std::snprintf(name, sizeof(name), "/costfit-%016llx.txt", static_cast<unsigned long long>(h));
  return dir + name;
}
bool load_cost_record(const std::string& dir, const std::string& key, CostRecord* out) {
  if (dir.empty() || key.empty()) return false;
  const auto text = interfaces::read_small_file(os::to_path(cost_record_path(dir, key)), kMaxCacheFileBytes);
  if (!text) return false;
  std::istringstream f(*text);
  std::string k, v;
  if (!std::getline(f, k)) return false;
  if (!k.empty() && k.back() == '\r') k.pop_back();
  if (k != key || !std::getline(f, v)) return false;
  if (!v.empty() && v.back() == '\r') v.pop_back();
  int pick = 0;
  CostRecord r;
  if (std::sscanf(v.c_str(), "%d %d %d %d", &pick, &r.experts, &r.rows, &r.strata_from) != 4 || r.strata_from < 0)
    return false;
  r.pick = pick != 0;
  if (r.pick && (r.experts < 0 || r.rows <= 0)) return false;
  *out = r;
  return true;
}
void store_cost_record(const std::string& dir, const std::string& key, const CostRecord& r) {
  if (dir.empty() || key.empty() || r.strata_from < 0) return;
  if (r.pick && (r.experts < 0 || r.rows <= 0)) return;
  std::ostringstream out;
  out << key << '\n' << (r.pick ? 1 : 0) << ' ' << r.experts << ' ' << r.rows << ' ' << r.strata_from << '\n';
  interfaces::write_file_atomic(os::to_path(cost_record_path(dir, key)), out.str());
}

constexpr int kPassComputeSamples = 2;
constexpr double kPassComputeMaxSpread = 0.25;
constexpr double kPassComputeBudgetMs = 4000.0;
constexpr size_t kMaxPassComputePoints = 32;
constexpr int kMaxPassComputeRows = 1 << 20;
constexpr double kMaxPassComputeMs = 600000.0;
constexpr uint64_t kRefitVramCreditCapBytes = 128ull << 20;
constexpr int kPassComputeStaleStreak = 3;
constexpr double kPassComputeStaleMinMs = 25.0;
constexpr double kPassComputeStaleRelDiff = 0.40;

std::string sanitize_key_field(std::string s) {
  for (char& c : s) {
    if (c == '\r' || c == '\n' || c == '|') c = ' ';
  }
  return s;
}

int first_qsa_sink(const flyx_model_desc& d) {
  int sink = INT32_MAX;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_ATTN) continue;
    const auto& a = d.blocks[i].attn;
    if (!a.has_indexer || a.group_size <= 0 || a.token_budget < a.group_size || a.kv < 0 || a.kv >= d.n_states ||
        d.states[a.kv].draft)
      continue;
    sink = std::min(sink, (a.token_budget / a.group_size + 1) * a.group_size);
  }
  return sink == INT32_MAX ? 0 : sink;
}

// 0 when fully resident; otherwise 1..8 (octile of offloaded fraction) so distinct offload regimes never share a
// pass-compute cache entry whose DMA-compute overlap differs.
int offload_bucket(int active, int total) {
  if (total <= 0 || active < 0 || active >= total) return 0;
  const int offloaded = total - active;
  return 1 + int((7ll * offloaded) / total);
}

std::string pass_compute_path(const std::string& dir, const std::string& key) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (const char c : key) h = (h ^ uint8_t(c)) * 1099511628211ull;
  char name[48];
  std::snprintf(name, sizeof(name), "/pass-compute-%016llx.txt", static_cast<unsigned long long>(h));
  return dir + name;
}

std::optional<plan::PassCompute> read_pass_compute(const std::string& dir, const std::string& key) {
  if (dir.empty() || key.empty()) return std::nullopt;
  const auto text = interfaces::read_small_file(os::to_path(pass_compute_path(dir, key)), kMaxCacheFileBytes);
  if (!text) return std::nullopt;
  std::istringstream in(*text);
  std::string stored;
  if (!std::getline(in, stored)) return std::nullopt;
  if (!stored.empty() && stored.back() == '\r') stored.pop_back();
  if (stored != key) return std::nullopt;
  plan::PassCompute out;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    std::istringstream ls(line);
    int rows = 0;
    double ms = 0;
    std::string extra;
    if (!(ls >> rows >> ms) || (ls >> extra)) return std::nullopt;
    if (rows <= 0 || rows > kMaxPassComputeRows || !std::isfinite(ms) || ms < 0 || ms > kMaxPassComputeMs)
      return std::nullopt;
    if (out.has(rows) || out.points.size() >= kMaxPassComputePoints) return std::nullopt;
    out.set(rows, ms);
  }
  if (out.empty()) return std::nullopt;
  return out;
}

void write_pass_compute(const std::string& dir, const std::string& key, const plan::PassCompute& c) {
  if (dir.empty() || key.empty() || c.empty() || c.points.size() > kMaxPassComputePoints) return;
  std::string body = key + "\n";
  for (const auto& pt : c.points) {
    if (pt.rows <= 0 || pt.rows > kMaxPassComputeRows || !std::isfinite(pt.ms) || pt.ms < 0 ||
        pt.ms > kMaxPassComputeMs)
      return;
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%d %.17g\n", pt.rows, pt.ms);
    body += buf;
  }
  interfaces::write_file_atomic(os::to_path(pass_compute_path(dir, key)), body);
}

// The drafter-free load's answer (Engine::PlainLoad), kept between loads beside the pass-compute records: what a
// drafted or lookup load of a QSA MoE model needs of plain decoding's own load (its QSA K/V store, its experts'
// arithmetic), and the free GPU and host memory a later load takes it at.  A drafted load copies the store (rounded:
// qsa_host=1, else qsa_host_store=exact) and, where the experts' arithmetic is not the CPU's, only that: the expert
// count then names the split in messages (ExpertArithmetic::matches), and a record of CPU arithmetic is never taken.
// The bounds rest on the placement premise: where plain decoding's placement (its weights and workspace) still fits
// beside its session, it is the placement plain decoding makes, so the store follows the session's layout alone.  How
// far that reaches is the backend's own pricing of the session (seq_size) against what the placement left
// (plain_probe_bounds).  Where the process's page-locked memory is capped (Windows' WDDM budget), the session's place
// follows the cap too: a session that pins past it is not placed (--ctx max steps down, a load of a given context falls
// back to the GPU's), so a shorter context may sit on the GPU whole and read every position exactly.  pin_need is what
// that load pins, its own pins and its session's, beside what the process held before it opened; 0 where no cap moves
// the answer (nothing capped it, or a store that does not round).  runtime: what that load held of the GPU past its
// weights and workspace (Engine::MemoryBounds), for a drafted load's open to give the free memory plain decoding's would
// place at (UINT64_MAX: not known).
struct PlainProbeRecord {
  bool rounded_qsa = false;
  int experts = -1;  // -1: the load reported no expert arithmetic
  bool cpu_arithmetic = false;
  uint64_t vram_lo = 0, vram_hi = 0, ram_lo = 0, ram_hi = 0, pin_need = 0, runtime = UINT64_MAX;
  bool holds(uint64_t vram_now, uint64_t ram_now) const {
    return vram_lo <= vram_now && vram_now <= vram_hi && ram_lo <= ram_now && ram_now <= ram_hi;
  }
};

// Whether the cap on the process's page-locked memory (cap_now, 0: none) leaves a drafter-free load room for pin_need
// beside what the process held before it opened (usage_before).
bool pins_hold(uint64_t pin_need, uint64_t usage_before, uint64_t cap_now) {
  return pin_need == 0 || cap_now == 0 || (cap_now >= usage_before && cap_now - usage_before >= pin_need);
}

std::string plain_probe_path(const std::string& dir, const std::string& key) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (const char c : key) h = (h ^ uint8_t(c)) * 1099511628211ull;
  char name[48];
  std::snprintf(name, sizeof(name), "/plain-probe-%016llx.txt", static_cast<unsigned long long>(h));
  return dir + name;
}

std::optional<PlainProbeRecord> read_plain_probe(const std::string& dir, const std::string& key) {
  if (dir.empty() || key.empty()) return std::nullopt;
  const auto text = interfaces::read_small_file(os::to_path(plain_probe_path(dir, key)), kMaxCacheFileBytes);
  if (!text) return std::nullopt;
  std::istringstream in(*text);
  std::string stored, line;
  if (!std::getline(in, stored)) return std::nullopt;
  if (!stored.empty() && stored.back() == '\r') stored.pop_back();
  if (stored != key || !std::getline(in, line)) return std::nullopt;
  std::istringstream ls(line);
  PlainProbeRecord r;
  int rounded = 0, cpu = 0;
  std::string extra;
  if (!(ls >> rounded >> r.experts >> cpu >> r.vram_lo >> r.vram_hi >> r.ram_lo >> r.ram_hi >> r.pin_need >>
        r.runtime) ||
      (ls >> extra) ||
      (rounded != 0 && rounded != 1) || (cpu != 0 && cpu != 1) || r.experts < -1 || r.vram_lo > r.vram_hi ||
      r.ram_lo > r.ram_hi)
    return std::nullopt;
  r.rounded_qsa = rounded == 1;
  r.cpu_arithmetic = cpu == 1;
  return r;
}

std::string plain_probe_text(const std::string& key, const PlainProbeRecord& r) {
  char line[224];
  std::snprintf(line, sizeof(line), "%d %d %d %llu %llu %llu %llu %llu %llu\n", r.rounded_qsa ? 1 : 0, r.experts,
                r.cpu_arithmetic ? 1 : 0, static_cast<unsigned long long>(r.vram_lo),
                static_cast<unsigned long long>(r.vram_hi), static_cast<unsigned long long>(r.ram_lo),
                static_cast<unsigned long long>(r.ram_hi), static_cast<unsigned long long>(r.pin_need),
                static_cast<unsigned long long>(r.runtime));
  return key + "\n" + line;
}

void write_plain_probe(const std::string& dir, const std::string& key, const std::string& text) {
  if (dir.empty() || key.empty() || text.empty()) return;
  interfaces::write_file_atomic(os::to_path(plain_probe_path(dir, key)), text);
}

void forget_plain_probe(const std::string& dir, const std::string& key) {
  if (dir.empty() || key.empty()) return;
  std::error_code ec;
  std::filesystem::remove(os::to_path(plain_probe_path(dir, key)), ec);
}

// Every load option a drafter-free load reads (the environment's applied), for the key of its kept answer: a change of
// any of them is another load.  The drafter's own fields are the caller's (a drafter-free load clears them).
std::string load_options_key(EngineOptions o) {
  apply_environment(&o);
  std::ostringstream k;
  auto list = [&](const std::vector<std::string>& v) {
    for (const std::string& s : v) k << sanitize_key_field(s) << ";";
  };
  k << "ctx " << o.max_ctx << " " << o.ctx_given << " " << o.ctx_max << "|backend " << sanitize_key_field(o.backend)
    << " " << sanitize_key_field(o.backend_dir) << "|drafter " << o.speculative << " " << sanitize_key_field(o.drafter)
    << " ";
  list(o.drafter_files);
  k << "|new " << o.max_new_tokens << "|shards ";
  list(o.shards);
  k << "|lora " << sanitize_key_field(o.lora_file) << "|mmproj " << sanitize_key_field(o.mmproj_file) << "|quality "
    << o.prefer_quality << "|vision " << o.vision << " " << sanitize_key_field(o.vision_device) << " "
    << sanitize_key_field(o.vision_quant) << " " << o.vision_max_tokens << "|ple " << o.ple_placement << " "
    << o.ple_hot_bytes << "|prefill " << o.prefill_chunk << "|kv " << o.kv << " " << o.kv_gpu << " " << o.kv_ram << " "
    << sanitize_key_field(o.kv_method) << " " << o.kv_copy_gpu << "|reserve " << o.host_reserved << " "
    << o.vram_reserve << " " << o.ram_reserve << "|split " << o.gpu_experts << " " << o.gpu_layers << "|joint "
    << sanitize_key_field(o.joint_fit) << "|plans " << sanitize_key_field(o.plan_switch) << " " << o.plan_shadow << " "
    << o.plan_live << " " << sanitize_key_field(o.plan_calibration) << " " << sanitize_key_field(o.plan_trace_path)
    << "|width " << o.width << " cycle";
  for (const size_t c : o.cycle) k << " " << c;
  k << "|options " << sanitize_key_field(o.backend_options) << "|act " << sanitize_key_field(o.activations)
    << "|chat " << sanitize_key_field(o.chat_template) << " " << o.chat_native << "|rounds " << o.lookup << " "
    << o.draft_trees << " " << o.adaptive << " " << o.learn_costs << "|elastic " << o.elastic_load << " "
    << o.wide_prefill_cpu;
  return k.str();
}

// What the joint fit reads of a model (core/plan/joint_fit.h): its decode round's MoE visits (looped layers count each
// visit), their routed experts and an expert's mean bytes over them, the low-bit copy's bytes a position and state
// (none for exact K/V), its full-attention states and the estimate's exact K/V bytes a position, of them the QSA
// layers' (their K/V `kv_fp8` or binary16, and their index keys).  `kv_fp8` has no default: a call that left it out
// priced FP8 K/V's QSA layers as binary16 (#140's cost_fit, before 00744d73).
plan::MemorySizeCalculator joint_shape(const interfaces::Model& model, const flyx_load_estimate& est, int method, int bits,
                             bool kv_fp8, std::string_view options) {
  const flyx_model_desc& d = model.desc();
  plan::MemorySizeCalculator s = plan::joint_cache_shape(d, est, method, bits, kv_fp8, options);
  double experts = 0;
  for (const flyx_node& n : model.round_program(0, -1, false)) {
    if (n.block < 0 || n.block >= d.n_blocks) continue;
    if (d.blocks[n.block].kind == FLYX_BLOCK_MOE) {
      const flyx_moe_block& f = d.blocks[n.block].moe;
      if (f.n_experts <= 0) continue;
      double bytes = 0;
      for (int w : {f.gate_up, f.down, f.gate_up < 0 ? f.gate : -1, f.gate_up < 0 ? f.up : -1})
        if (w >= 0 && w < d.n_weights && d.weights[w].t) bytes += double(d.weights[w].t->nbytes);
      ++s.moe_visits;
      s.topk = f.top_k;
      s.experts = std::max(s.experts, f.n_experts);
      experts += bytes / f.n_experts;
    }
  }
  if (s.moe_visits) s.expert_bytes = experts / s.moe_visits;
  return s;
}

// The fewest bytes one expert takes in any expert plane the target's rounds read (a routed expert tensor's bytes over
// its experts); 0 where there is none.
uint64_t expert_plane_stride(const interfaces::Model& model) {
  const flyx_model_desc& d = model.desc();
  uint64_t least = 0;
  for (const flyx_node& n : model.round_program(0, -1, false)) {
    if (n.block < 0 || n.block >= d.n_blocks || d.blocks[n.block].kind != FLYX_BLOCK_MOE) continue;
    const flyx_moe_block& f = d.blocks[n.block].moe;
    if (f.n_experts <= 0) continue;
    for (int w : {f.gate_up, f.down, f.gate_up < 0 ? f.gate : -1, f.gate_up < 0 ? f.up : -1})
      if (w >= 0 && w < d.n_weights && d.weights[w].t)
        if (const uint64_t s = d.weights[w].t->nbytes / uint64_t(f.n_experts); s && (!least || s < least)) least = s;
  }
  return least;
}

std::mutex& builtin_backends_mu() {
  static std::mutex mu;
  return mu;
}

std::vector<std::pair<std::string, flyx_backend_entry_fn>>& builtin_backends() {
  static std::vector<std::pair<std::string, flyx_backend_entry_fn>> list;
  return list;
}

flyx_backend_entry_fn find_builtin_backend(const std::string& name) {
  std::lock_guard<std::mutex> lock(builtin_backends_mu());
  for (const auto& [n, fn] : builtin_backends())
    if (n == name) return fn;
  return nullptr;
}

}  // namespace

bool open_backend(const EngineOptions& opt, std::unique_ptr<os::DynLib>* out_lib, const flyx_backend_api** out_api,
                  flyx_device_info* out_info, std::string* err, std::string* out_path) {
  if (out_path) out_path->clear();
  std::string dir = opt.backend_dir.empty() ? os::executable_dir() : opt.backend_dir;
  // The backend asked for; else the build's own: cuda where it ships one, cpu_ref (the float64 reference) where it
  // has none.  A cuda backend that is there but cannot run on this machine (no GPU, a GPU before sm_80, a driver too
  // old) is an error, not the reference in its place: a real model on cpu_ref takes minutes a token.
  std::vector<std::string> names;
  std::string want = opt.backend;
  if (!want.empty()) names = {want};
  else names = {"cuda", "cpu_ref"};
  std::string tried;
  auto unusable = [&](const std::string& n) {
    *err = "the " + n + " backend is not usable here:" + tried +
           "\n(--backend cpu_ref runs the float64 reference instead: for checking, far too slow for a real model)";
    return false;
  };
  for (const auto& n : names) {
    if (opt.backend_dir.empty()) {
      if (auto entry = find_builtin_backend(n)) {
        const flyx_backend_api* api = entry();
        if (!flyx_backend_abi_compatible(api)) {
          tried += "\n  built-in " + n + ": incompatible backend ABI";
          if (want.empty() && n == names.front()) return unusable(n);
          continue;
        }
        flyx_device_info info{};
        if (api->probe(&info) != 0) {
          tried += "\n  built-in " + n + ": " + api->last_error();
          if (want.empty() && n == names.front()) return unusable(n);
          continue;
        }
        *out_lib = nullptr;
        *out_api = api;
        *out_info = info;
        return true;
      }
    }
    // build tree (bin/), release package (bin/ -> ../lib/flyx, lib/ -> flyx/), wheel (_lib/flyx)
    const std::string file = "libflyx-" + n + os::kDynLibSuffix;
    std::vector<std::string> paths = {dir + "/" + file, dir + "/../lib/flyx/" + file, dir + "/flyx/" + file,
                                      dir + "/backends/" + file};
    std::string failures;
    for (const auto& path : paths) {
      std::string e;
      auto lib = std::make_unique<os::DynLib>();
      if (!lib->open(path, &e)) {
        // A missing dependency can produce the same loader error as a missing backend library.
        std::error_code ec;
        if (std::filesystem::status(os::to_path(path), ec).type() != std::filesystem::file_type::not_found)
          failures += "\n  " + path + ": " + e;
        continue;
      }
      auto entry = reinterpret_cast<flyx_backend_entry_fn>(lib->symbol(FLYX_BACKEND_ENTRY));
      const flyx_backend_api* api = entry ? entry() : nullptr;
      if (!flyx_backend_abi_compatible(api)) {
        failures += "\n  " + path + ": incompatible backend ABI";
        continue;
      }
      flyx_device_info info{};
      if (api->probe(&info) != 0) {
        failures += "\n  " + path + ": " + api->last_error();
        continue;
      }
      *out_lib = std::move(lib);
      *out_api = api;
      *out_info = info;
      if (out_path) *out_path = path;
      return true;
    }
    tried += failures.empty() ? "\n  " + file + " not found in backend paths relative to " + dir : failures;
    // The build's cuda backend is there and does not run here (on Windows, Smart App Control once refused an
    // unsigned libflyx-cuda.dll, and a real model then ran on the reference, a minute a 6000-token prefill).
    if (want.empty() && n == names.front() && !failures.empty()) return unusable(n);
  }
  *err = "no usable backend" + tried;
  return false;
}

bool probe_device(const EngineOptions& o, std::string* backend, flyx_device_info* info, std::string* err) {
  static std::mutex mu;
  static std::unique_ptr<os::DynLib> kept;  // never unloaded: a CUDA runtime is not to be loaded twice
  std::lock_guard<std::mutex> lock(mu);
  EngineOptions opt = o;
  apply_environment(&opt);
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  if (!open_backend(opt, &lib, &api, info, err)) return false;
  *backend = api->name;
  if (!kept) kept = std::move(lib);
  return true;
}

void register_builtin_backend(const char* name, flyx_backend_entry_fn entry) {
  if (!name || !*name || !entry) return;
  std::lock_guard<std::mutex> lock(builtin_backends_mu());
  auto& list = builtin_backends();
  for (auto& [n, fn] : list) {
    if (n == name) {
      fn = entry;
      return;
    }
  }
  list.emplace_back(name, entry);
}

bool Engine::load_backend(std::string* err) {
  flyx_device_info info{};
  std::string path;
  if (!open_backend(opt_, &lib_, &api_, &info, err, &path)) return false;  // lib_ stays loaded for the engine's lifetime
  // The build a measured figure was taken with (the measuring caches' keys): the library's file by path, size and
  // modification time, as files_id_ names the model's files.  A backend linked into the core (the standalone
  // executable) is the core's own file: one build of it is not the next.
  auto file_build = [](const std::string& file) {
    if (file.empty()) return std::string("?");
    std::error_code ec;
    const auto at = os::to_path(file);
    const auto size = std::filesystem::file_size(at, ec);
    const auto time = ec ? std::filesystem::file_time_type{} : std::filesystem::last_write_time(at, ec);
    return file + " " + (ec ? std::string("?") : std::to_string(size) + " " +
                                                 std::to_string(time.time_since_epoch().count()));
  };
  core_build_ = file_build(os::own_module_path());
  backend_build_ = path.empty() ? "built in " + core_build_ : file_build(path);
  if (opt_.verbose) log::info("flyx: backend %s on %s", api_->name, info.name);
  backend_name_ = api_->name;
  device_ = info;
  return true;
}

Grammar& Engine::grammar() {
  std::lock_guard<std::mutex> lock(grammar_mu_);
  if (!grammar_.ready()) {
    std::vector<int32_t> markers;  // the special tokens the chat format writes replies with
    for (const std::string& text : chat_.reply_tokens())
      if (const int32_t id = tok_.added_id(text); tok_.special(id)) markers.push_back(id);
    grammar_.init(tok_, model_->desc().vocab, eos_, markers);
  }
  return grammar_;
}

// The load's own prompt or plain decoding's round failed on the device (the calibration's first round, or its
// warm-up's): the attempt fails, out of memory (the elastic load makes room) or with the backend's error, rather than
// load a model whose every request would fail the same way (Inkling-2-Mini NVFP4 in 256-row prefill passes: "unknown
// error" at load, then a 500 for every request).
std::vector<int32_t> Engine::calibration_prompt() const {
  std::vector<int32_t> prompt = tok_.encode("The quick brown fox jumps over the lazy dog. In the beginning was the word, and "
                                            "the word was with the engine, and the engine was fast. When the evening "
                                            "came, the travellers");
  if (prompt.size() > 64) prompt.erase(prompt.begin(), prompt.end() - 64);
  return prompt;
}

size_t Engine::plain_round() const {
  for (size_t i = 0; i < plans_.widths.size(); ++i)
    if (plans_.widths[i] == 0 && plans_.drafters[i] < 0) return i;
  return SIZE_MAX;
}

bool Engine::round_refused(int rc, std::string* err) {
  plans_.oom = rc == FLYX_ERR_OOM;
  if (rc == FLYX_ERR_DEVICE) {  // whichever round found it: the backend's message names the first error
    const char* why = api_->last_error ? api_->last_error() : nullptr;
    *err = std::string("timing the rounds at load: ") + (why && *why ? why : "the GPU's context failed: restart flyx");
    return false;
  }
  *err = std::string("running the prompt's prefill in ") + std::to_string(prefill_chunk_) +
         "-row passes and plain decoding's round at load: " +
         (scratch_short_ ? "its sequence leaves the device " + std::to_string((scratch_short_ + (1 << 20) - 1) >> 20) +
                               " MiB short of the " + std::to_string(scratch_keep_ >> 20) + " MiB it keeps free"
                         : std::string(api_->last_error()));
  return false;
}

// Layer-major prompt passes (a backend option, prefill_rows_like): the passes the load settled on (the automatic size,
// a retry's cap, the widening into the room left, or --prefill-chunk) become as many rows as take the buffers those
// plain passes take, at most an anchor interval (a disk or prompt-prefix checkpoint comes at a pass's start).  Once,
// after the elastic fit, whose retries and widening reason in plain passes; the buffers take no more memory than the
// fit verified.  The same bits (numerics.md: K).
bool Engine::layer_major_passes(std::string* err) {
  if (!api_->prefill_rows_like || prefill_base() <= FLYX_MAX_ROWS) return true;
  int rows = std::min(int(api_->prefill_rows_like(bm_, prefill_chunk_, opt_.prefill_chunk > 0)), kAnchorTokens);
  rows = rows / prefill_align_ * prefill_align_;
  if (rows <= prefill_chunk_) return true;
  flyx_plan* wide = nullptr;
  if (plan::lower_prefill(api_, bm_, *model_, rows, &wide) != 0) {
    log::warn("flyx: layer-major prompt passes of %d rows did not lower (%s): passes of %d rows", rows,
              api_->last_error(), prefill_chunk_);
    if (plan::lower_prefill(api_, bm_, *model_, prefill_chunk_, &wide) != 0)  // the buffers the plan had
      return *err = std::string("prefill plan: ") + api_->last_error(), false;
    rows = prefill_chunk_;
  }
  api_->plan_free(plans_.prefill);
  plans_.prefill = wide;
  const bool widened = rows > prefill_chunk_;
  if (opt_.verbose && widened)
    log::info("flyx: layer-major prompt passes of up to %d rows in the memory of %d-row passes", rows, prefill_chunk_);
  if (widened) {
    // Keep the pre-widening round-tail grid (prefill_base): prefill_rows_like() sizes layer-major passes against
    // workspace that includes drafter tap buffers, so clearing unmerged_chunk_ shifts <= FLYX_MAX_ROWS tails
    // between plain and drafted loads (Gate 4 / Class K).
    unmerged_chunk_ = prefill_base();
    prefill_chunk_ = rows;
    layer_major_widened_ = true;
    workspace_at_.clear();
    if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0 && mi.workspace)
      workspace_at_[prefill_chunk_] = mi.workspace;
  } else {
    prefill_chunk_ = rows;
  }
  return true;
}

bool Engine::build_and_calibrate_plans(double* t_plans, double* t_rounds, std::string* err) {
  // Prefill passes run whole multiples of the backend's alignment (numerics.md: K).
  prefill_align_ = std::max(1, int(api_->prefill_align(bm_)));
  unmerged_chunk_ = 0;  // passes widen again (widen_prefill) from this attempt's own size, its workspace measured anew
  layer_major_widened_ = false;
  workspace_at_.clear();
  int chunk = opt_.prefill_chunk > 0 ? opt_.prefill_chunk : cost_rows_ > 0 ? cost_rows_ : auto_prefill_chunk();
  if (prefill_cap_ > 0) chunk = std::min(chunk, prefill_cap_);
  // Where the backend names wider passes, what they were held against (its tuning table's memory)
  if (opt_.verbose && opt_.prefill_chunk <= 0 && cost_rows_ <= 0 && wide_prefill_.rows > 0) {
    flyx_memory_info info{};
    if (api_->memory && api_->memory(bm_, &info) == 0 && info.total)
      log::info("flyx: automatic prefill passes of %d rows, %.2f GB left after the weights (the backend's %d rows "
                "from %.2f GB)",
                chunk, double(info.free) / 1e9, wide_prefill_.rows, double(wide_prefill_.free) / 1e9);
  }
  prefill_chunk_ = std::max(prefill_align_, chunk / prefill_align_ * prefill_align_);
  if (opt_.prefill_chunk > 0) {
    std::string why;
    if (plan::user_prefill_width_refused(api_, bm_, opt_.backend_options, opt_.prefill_chunk,
                                         interfaces::PrefillOrder::pass_by_pass, /*explicit_order=*/false, &why))
      return *err = why, false;
  }

  // Lookup rounds are speculation too: none when the caller asks for plain decoding.
  if (!plan::build(api_, bm_, *model_, prefill_chunk_, opt_.width, opt_.lookup && opt_.speculative, opt_.draft_trees,
                   &plans_, err, opt_.adaptive))
    return false;
  if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0 && mi.workspace) {
    auto [at, fresh] = workspace_at_.emplace(prefill_chunk_, mi.workspace);
    if (!fresh) at->second = std::min(at->second, mi.workspace);
  }
  // A drafter whose rounds the backend runs at no width is not in use: named by the caller, the load fails (as a
  // drafter's refused round does, plans.h); chosen by default, the rounds are the ones without it.
  const int refused = plans_.refused_drafter;
  if (refused >= 0 && opt_.drafter == model_->drafter_name(refused))
    return *err = "--drafter " + opt_.drafter + ": the backend does not run its rounds (" + plans_.refused + ")",
           false;
  // A measurement's rounds (--cycle) are indices into these plans: one past them is refused here, by the rounds there
  // are, not left to index past them on every reply.
  for (const size_t i : opt_.cycle)
    if (i >= plans_.widths.size()) {
      *err = "--cycle " + std::to_string(i) + ": the rounds are";
      for (size_t k = 0; k < plans_.widths.size(); ++k)
        *err += (k ? ", " : " ") + std::to_string(k) + " (" + round_name(k) + ")";
      return false;
    }
  drafter_.clear();
  for (int d = 0; d < model_->drafters(); ++d)
    if (d != refused) drafter_ += (drafter_.empty() ? "" : "+") + std::string(model_->drafter_name(d));
  if (drafter_.empty()) drafter_ = "none";
  *t_plans = os::now_ms();
  if (!reserve_load_resource_vas(err)) return false;
  if (!time_load_rounds(err)) return false;
  *t_rounds = os::now_ms();
  return true;
}

// The rounds' costs the speculation chooser starts from, timed on this load's lowered plans (both load paths):
// never a placeholder, so a chooser never compares widths it has no cost for.
// The timing sequence owns its caches (paged_kv OFF). Bind that layout for every pass, including
// the timed replay. Only the measured backend call belongs in the prefill time. The normal load
// solve follows this scratch run and selects the initial layout for user requests.
bool Engine::time_bound_load_rounds(std::string* err) {
  std::lock_guard<std::recursive_mutex> lock(resource_plan_mu_);
  if (!unified_loop_available()) {
    if (err) *err = "timing packed experts requires the unified execution loop";
    return false;
  }

  std::string why;
  interfaces::SessionBinding scratch;
  int64_t end = 0;
  auto prepare = [&](int64_t at, int rows, bool decode, exec::PreparedStep& step) {
    if (!why.empty()) return false;
    auto work = make_unified_work_batch(rows, at, decode);
    work.max_ctx = scratch.context_cap;
    scratch.pos_begin = at;
    scratch.kv_fp8 = work.kv_fp8;
    scratch.kv_draft = work.kv_draft;
    scratch.speculation = work.speculation;
    scratch.expert_group_size = work.expert_group_size;
    exec::UnifiedExecutionLoop loop;
    loop.bind(make_unified_loop_context(), scratch);
    step = loop.prepare_step(work);
    if (!step.ok || step.allocated.phase != (decode ? 1 : 0)) {
      why = step.error.empty() ? "could not bind a matching calibration plan" : step.error;
      return false;
    }
    note_resource_phase(step.allocated.phase);
    return true;
  };

  spec::CalibrationBindings bindings;
  bindings.prefill = [&](const flyx_seq_layout& layout, int at, int rows) -> flyx_plan* {
    if (!why.empty()) return nullptr;
    if (at == 0) {
      flyx_seq_size size{};
      if (!query_seq_geometry(api_, bm_, layout, &size, &scratch.kv_geometry, &why)) return nullptr;
      if (!scratch.kv_geometry || !scratch.kv_geometry->paged_kv_off()) {
        why = "the timing sequence did not report its private K/V layout";
        return nullptr;
      }
      scratch.context_cap = layout.max_ctx;
    }
    exec::PreparedStep step;
    if (!prepare(at, rows, false, step)) return nullptr;
    const auto& shape = step.bound_shape;
    if (shape.rows != rows || (shape.pass_rows > 0 && shape.pass_rows < rows)) {
      why = "the timing prompt was split after its pass size was fixed";
      return nullptr;
    }
    end = int64_t(at) + rows;
    return acquire_unified_prefill_plan(shape, &why);
  };
  bindings.decode = [&] {
    exec::PreparedStep step;
    return prepare(end, 1, true, step);
  };
  std::string timing_error;
  if (!time_load_rounds(&timing_error, &bindings) || !why.empty()) {
    if (err) *err = why.empty() ? timing_error : "binding calibration after expert packing: " + why;
    return false;
  }
  if (opt_.verbose) log::info("flyx: timed rounds after publishing packed expert objects");
  return true;
}

void Engine::refresh_cold_layer_caps() {
  if (!api_ || !api_->cold_layer_caps || !bm_) return;
  uint32_t n = 0;
  if (api_->cold_layer_caps(bm_, nullptr, 0, &n) == 0 && n > 0) {
    std::vector<uint32_t> caps(n, 0u);
    uint32_t again = 0;
    if (api_->cold_layer_caps(bm_, caps.data(), n, &again) == 0 && again == n) {
      hardware_speeds_.cold_layer_caps = std::move(caps);
    }
  }
}

bool Engine::seed_unified_round_costs(const plan::UnifiedPlan& r_home, const interfaces::ResourceManifest& manifest,
                                      std::string* err) {
  (void)err;
  const size_t n_plans = plans_.widths.size();
  round_ms_.assign(n_plans, 1.0);
  round_timed_.assign(n_plans, false);
  round_ms_per_token_.assign(n_plans, 0.0);
  round_tokens_.resize(n_plans);
  round_ms_at_ = 64;
  round_ms_again_at_ = 0;
  round_trunks_.assign(n_plans, 0);
  for (size_t i = 0; i < n_plans; ++i) {
    if (plans_.drafter_trees[i]) {
      const int chain = model_->block_drafts(plans_.drafters[i]);
      round_trunks_[i] = model_->drafts_trees(plans_.drafters[i])
                             ? -1
                             : std::min(plans_.widths[i], chain > 0 ? chain : plans_.widths[i]);
    }
  }
  scratch_keep_ = scratch_short_ = 0;
  calib_pass_ms_ = 0;
  calib_pass_rows_ = 0;
  if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0 && mi.total) {
    scratch_keep_ = plan::effective_device_reserve(mi.total, os::gpu_memory_paged(), opt_.vram_reserve,
                                                    mi.reserve_floor, measure_vram_paid_);
  }

  // Gather per-drafter weight footprint from the manifest (fallback to model desc if drafter objects were split).
  double total_drafter_bytes = 0.0;
  for (const auto& o : manifest.objects) {
    if (o.kind == interfaces::ObjectKind::drafter_weights) total_drafter_bytes += double(o.bytes);
  }
  if (total_drafter_bytes <= 0.0 && model_) {
    const flyx_model_desc& d = model_->desc();
    for (int i = 0; i < d.n_blocks; ++i) {
      const auto& b = d.blocks[i];
      if (b.kind == FLYX_BLOCK_MTP && b.mtp.mlp >= 0 && b.mtp.mlp < d.n_blocks) {
        const auto& mb = d.blocks[b.mtp.mlp];
        if (mb.kind == FLYX_BLOCK_MOE) {
          for (int w : {mb.moe.gate_up, mb.moe.gate, mb.moe.up, mb.moe.down}) {
            if (w >= 0 && w < d.n_weights && d.weights[w].t) total_drafter_bytes += double(d.weights[w].t->nbytes);
          }
        }
      }
    }
  }

  // Per-physical-layer residency summary from solved R_home (index 0 = embed, 1..L = layers, L+1 = head).
  const auto layer_info = [&](int phys_layer, bool* dense_gpu, int* res_experts, bool* cold_cpu) {
    *dense_gpu = true;
    *res_experts = 0;
    *cold_cpu = false;
    const size_t idx = size_t(phys_layer + 1);
    if (r_home.ok && phys_layer >= 0 && idx < r_home.layers.size()) {
      *dense_gpu = r_home.layers[idx].dense_on_device;
      *res_experts = r_home.layers[idx].resident_experts;
      *cold_cpu = r_home.layers[idx].cold_on_cpu;
    } else if (phys_layer >= 0 && idx < default_resource_layers_.size()) {
      *dense_gpu = default_resource_layers_[idx].dense_on_device;
      *res_experts = default_resource_layers_[idx].resident_experts;
    }
  };

  const double hbm_bpms = std::max(hardware_speeds_.gpu_hbm_bytes_per_ms, 50.0e6);
  const double mapped_bpms = std::max(hardware_speeds_.mapped_read_bytes_per_ms(), 1.0e6);
  const double cpu_bpms = std::max(hardware_speeds_.cpu_cold_bytes_per_ms, mapped_bpms);
  const double launch_ms = std::max(hardware_speeds_.gpu_launch_overhead_ms, 0.002);

  double active_dec_1 = 0.0, flops_per_row = 0.0;
  if (step_work_model_) step_work_model_->model_summary(&active_dec_1, &flops_per_row, nullptr);
  const double kv_64 = step_work_model_ ? step_work_model_->decode_kv_read_bytes(64) : 0.0;
  const double kv_1064 = step_work_model_ ? step_work_model_->decode_kv_read_bytes(1064) : 0.0;
  const double kv_per_tok_bytes = std::max(0.0, (kv_1064 - kv_64) / 1000.0);

  auto predict_target_ms = [&](int verify_rows) -> double {
    const int r = std::max(1, verify_rows);
    double hbm_bytes = kv_64;
    double cold_ms = 0.0;
    double flops = 0.0;
    int launches = 2;  // embed + head
    if (step_work_model_ && !step_work_model_->visits().empty()) {
      for (const auto& g : step_work_model_->visits()) {
        bool dense_gpu = true;
        int res_exp = g.moe_n_experts;
        bool cold_cpu = false;
        layer_info(g.physical_layer, &dense_gpu, &res_exp, &cold_cpu);
        launches += std::max(1, g.dense_launches);
        flops += double(r) * (g.dense_flops_per_row + g.moe_router_and_shared_flops_per_row);
        if (dense_gpu) {
          hbm_bytes += g.dense_weight_bytes + g.moe_router_and_shared_bytes;
        } else {
          cold_ms += (g.dense_weight_bytes + g.moe_router_and_shared_bytes) / mapped_bpms;
        }
        if (g.has_moe && g.moe_n_experts > 0) {
          const int clamped_res = std::clamp(res_exp, 0, g.moe_n_experts);
          const double touch_share =
              interfaces::op_sizing::expected_expert_touch_share(r, g.moe_top_k, g.moe_n_experts);
          const double touched_bytes = g.moe_total_weight_bytes * touch_share;
          const double res_frac = double(clamped_res) / double(g.moe_n_experts);
          hbm_bytes += touched_bytes * res_frac;
          const double cold_bytes = touched_bytes * (1.0 - res_frac);
          if (cold_bytes > 0.0) {
            const double cold_rate = cold_cpu ? std::max(mapped_bpms, cpu_bpms) : mapped_bpms;
            cold_ms += cold_bytes / cold_rate;
          }
          flops += double(r) * double(g.moe_top_k) * g.moe_flops_per_route;
          launches += 4;
        }
      }
      // Head weights read once per round (active_dec_1 already includes head; approximate head from manifest).
      for (const auto& o : manifest.objects) {
        if (o.kind == interfaces::ObjectKind::head_weights) hbm_bytes += double(o.bytes);
      }
    } else {
      hbm_bytes += active_dec_1;
      flops += double(r) * flops_per_row;
    }
    const double eff_flops = std::max(hardware_speeds_.effective_flops_per_ms(r), 1.0e9);
    const double gpu_ms = std::max(hbm_bytes / hbm_bpms, flops / eff_flops);
    return std::max(0.05, gpu_ms + cold_ms + double(launches) * launch_ms);
  };

  auto predict_draft_ms = [&](int drafter_idx, int width) -> double {
    if (drafter_idx < 0 || width <= 0) return 0.0;
    const bool seq = model_->drafts_sequentially(drafter_idx);
    // Active drafter weights per step: for sequential MoE MTP (~top_k/E active experts + attn), or full dense drafter.
    const double step_bytes = std::max(total_drafter_bytes * (seq ? 0.12 : 1.0), double(8ull << 20));
    const double step_ms = step_bytes / hbm_bpms + 12.0 * launch_ms;
    return seq ? double(width) * step_ms : (step_ms * (1.0 + 0.04 * double(width)));
  };

  bool restarting = false;
  for (size_t i = 0; i < n_plans; ++i)
    restarting = restarting || (plans_.drafters[i] >= 0 && plans_.widths[i] == 0);
  for (size_t i = 0; i < n_plans; ++i) {
    const int w = plans_.widths[i];
    const int d = plans_.drafters[i];
    const int verify_rows = std::max(1, w + 1);
    const double ms = predict_target_ms(verify_rows) + predict_draft_ms(d, w);
    round_ms_[i] = std::max(0.05, ms);
    round_timed_[i] = true;
    round_ms_per_token_[i] =
        restarting ? (kv_per_tok_bytes / hbm_bpms) * (1.0 + 0.15 * double(std::max(0, verify_rows - 1))) : 0.0;
  }

  lookup_ms_.assign(plans_.given_widths.size(), 0.0);
  for (size_t k = 0; k < plans_.given_widths.size(); ++k) {
    const int verify_rows = std::max(1, plans_.given_widths[k] + 1);
    lookup_ms_[k] = std::max(0.05, predict_target_ms(verify_rows));
    if (k > 0 && lookup_ms_[k] <= lookup_ms_[k - 1]) lookup_ms_[k] = lookup_ms_[k - 1] + 0.05;
  }

  costs_chosen_ = plans_.widths.size() > 1 || !plans_.given.empty();
  std::vector<int> narrower(n_plans, -1), lookup_narrower(lookup_ms_.size(), -1);
  for (size_t i = 0; i < n_plans; ++i) {
    const int d = plans_.drafters[i];
    if (d < 0 || plans_.drafter_trees[i]) continue;
    for (size_t j = 0; j < n_plans; ++j)
      if (plans_.drafters[j] == d && !plans_.drafter_trees[j] && plans_.widths[j] < plans_.widths[i] &&
          (narrower[i] < 0 || plans_.widths[j] > plans_.widths[size_t(narrower[i])]))
        narrower[i] = int(j);
  }
  // Ensure strict monotonic prior along each drafter chain before handing to RoundCosts (online observe() refines).
  for (size_t i = 0; i < n_plans; ++i) {
    if (narrower[i] >= 0 && round_ms_[i] <= round_ms_[size_t(narrower[i])]) {
      round_ms_[i] = round_ms_[size_t(narrower[i])] + 0.05;
    }
  }
  for (size_t k = 1; k < lookup_narrower.size(); ++k) lookup_narrower[k] = int(k - 1);
  round_costs_.reset(round_ms_, &round_ms_per_token_, round_ms_at_, &narrower);
  lookup_costs_.reset(lookup_ms_, nullptr, round_ms_at_, &lookup_narrower);
  if (opt_.verbose) {
    const size_t plain = plain_round();
    const double plain_ms = plain < round_ms_.size() ? round_ms_[plain] : (round_ms_.empty() ? 0.0 : round_ms_[0]);
    log::info("flyx: seeded %zu round cost prior(s) from equations (plain %.2f ms, online learning %s)", n_plans,
              plain_ms, opt_.learn_costs ? "on" : "off");
  }
  return true;
}

bool Engine::time_load_rounds(std::string* err, const spec::CalibrationBindings* bindings) {
  // Reserve ObjectTable fixed VAs (phase 3: no weight migration, no KV pins) BEFORE calibration prefill/round
  // passes if reserve_load_resource_vas has not already done so for this bmodel.
  if (bm_ != resource_plan_bm_ || active_resource_phase_ < 0) {
    if (!reserve_load_resource_vas(err)) return false;
  }
  round_ms_.assign(plans_.widths.size(), 1.0);
  round_timed_.assign(plans_.widths.size(), false);
  round_ms_per_token_.assign(plans_.widths.size(), 0.0);
  round_tokens_.resize(plans_.widths.size());
  round_ms_at_ = round_ms_again_at_ = 0;
  round_trunks_.assign(plans_.widths.size(), 0);
  // A tree's trunk: the chain one pass of its drafter's block makes (ops/draft/ref.h); a drafter that drafts nothing
  // but trees has none.
  for (size_t i = 0; i < plans_.widths.size(); ++i)
    if (plans_.drafter_trees[i]) {
      const int chain = model_->block_drafts(plans_.drafters[i]);
      round_trunks_[i] = model_->drafts_trees(plans_.drafters[i])
                             ? -1
                             : std::min(plans_.widths[i], chain > 0 ? chain : plans_.widths[i]);
    }
  // The rounds are timed where this prompt ends, on the drafts that follow it.  Prose, not a count: after "1, 2, 3, 4,
  // 5, 6," the drafts are digits and commas, and a sparse-MoE target routes a round of those few tokens to few experts,
  // so its wide rounds timed cheap (Inkling-2-Mini: 2 -> 3 drafts +0.7 ms timed, +1.5 ms on chat prompts).  A tokenizer
  // that makes more than 64 tokens of it keeps its end, and the longer context below ends with it too.
  std::vector<int32_t> prompt = calibration_prompt();
  std::vector<std::string> labels, given_labels;
  for (size_t i = 0; i < plans_.widths.size(); ++i) labels.push_back(round_name(i));
  for (int k : plans_.given_widths) given_labels.push_back(std::to_string(k));
  // Every round runs at load, timed where the costs choose among them: a kernel's first launch loads its module, and
  // the first request of a process waited for that (the 27B's 2-bit file, plain decoding: 200 to 350 ms of its first
  // rounds).  Their scratch sequence leaves the device the reserve the memory plan keeps (checked after this): those
  // modules and the driver's other allocations need room.
  scratch_keep_ = scratch_short_ = 0;
  calib_pass_ms_ = 0;
  calib_pass_rows_ = static_cast<int>(prompt.size());
  if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0 && mi.total) {
    scratch_keep_ = plan::effective_device_reserve(mi.total, os::gpu_memory_paged(), opt_.vram_reserve,
                                                    mi.reserve_floor, measure_vram_paid_);
  }
  lookup_ms_.clear();
  if (plans_.widths.size() > 1 || !plans_.given.empty()) {
    // Where a drafter's state follows its own rounds only (DV's canvas: its warm-up among the rounds), the controller
    // enters and leaves it by the rounds' costs at the context they run at: every round timed
    // twice, the faster kept, and again after a longer context.  Other models' rounds are timed once at the prompt's
    // context, the costs their choice was measured with: timed so too, Qwen3.5-4B NVFP4's (plain decoding and MTP 1 to
    // 7) took 3.8 s of a 5.6 s load instead of 1.2 of 3.1, the costs at 1024 tokens within 0.4 ms of those at 64.
    bool restarting = false;
    for (size_t i = 0; i < plans_.widths.size(); ++i)
      restarting = restarting || (plans_.drafters[i] >= 0 && plans_.widths[i] == 0);
    std::vector<spec::TimedGroup> groups = {
        {&plans_.rounds, &labels, "round", &round_ms_, restarting ? 2 : 1, &round_timed_}};
    if (!plans_.given.empty()) groups.push_back({&plans_.given, &given_labels, "lookup round", &lookup_ms_});
    if (const int rc = spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, prompt, groups, opt_.verbose,
                                         plain_round(), scratch_keep_, &scratch_short_, &calib_pass_ms_, nullptr,
                                         &calib_times_, bindings))
      return round_refused(rc, err);
    round_ms_at_ = static_cast<int>(prompt.size());
    // And after a longer context: a round's attention reads every key, the more the more rows it has (DV's 32 verify
    // rows and 32 canvas rows a round of 31).  Its cost per token of context past the first.
    const int longer = restarting ? long_calibration(opt_.max_ctx, prefill_align_) : 0;
    if (longer > round_ms_at_ && !prompt.empty()) {
      std::vector<int32_t> context;  // the prompt repeated, its last copy whole: both timings draft after its end
      context.reserve(static_cast<size_t>(longer) + prompt.size());
      while (static_cast<int>(context.size()) < longer) context.insert(context.end(), prompt.begin(), prompt.end());
      context.erase(context.begin(), context.end() - longer);
      const std::string what = "round at " + std::to_string(longer) + " tokens";
      std::vector<bool> timed_again;  // the last time_at's rounds that were timed
      auto time_at = [&](const std::vector<int32_t>& tokens, const std::string& label) {
        std::vector<double> ms;
        spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, tokens,
                          {{&plans_.rounds, &labels, label.c_str(), &ms, 2, &timed_again}}, opt_.verbose, SIZE_MAX,
                          scratch_keep_, nullptr, nullptr, nullptr, nullptr, bindings);
        return ms;
      };
      std::vector<double> at = time_at(context, what);
      // Timings another program's work disturbed would steer the choice for the engine's life (a busy CPU delays a
      // round's launch or its wait now and then, by a round's time or more: plain decoding once timed 14.6 ms at 1024
      // tokens against 4.4 at 64): timed again, twice at most, the faster of each timing kept, until they are what a
      // device takes (spec::costs_plausible); else said, the output the same either way.
      size_t plain = plans_.widths.size();
      for (size_t i = 0; i < plans_.widths.size(); ++i)
        if (plans_.widths[i] == 0 && plans_.drafters[i] < 0) plain = i;
      bool plausible = plain == plans_.widths.size() || spec::costs_plausible(round_ms_, at, plain);
      for (int again = 0; again < 2 && !plausible; ++again) {
        // A timing that failed again is no measurement (time_rounds' 1.0): the round keeps the one it has.
        const std::vector<double> near = time_at(prompt, "round (again)");
        const std::vector<bool> near_timed = timed_again;
        const std::vector<double> far = time_at(context, what + " (again)");
        for (size_t i = 0; i < at.size(); ++i) {
          if (near_timed[i]) round_ms_[i] = round_timed_[i] ? std::min(round_ms_[i], near[i]) : near[i];
          round_timed_[i] = round_timed_[i] || near_timed[i];
          if (timed_again[i]) at[i] = std::min(at[i], far[i]);
        }
        plausible = spec::costs_plausible(round_ms_, at, plain);
      }
      if (!plausible)
        log::warn("flyx: the rounds' costs timed at load disagree with each other (another program busy on this "
                  "machine?): rounds may be chosen where they do not pay; the output is the same");
      for (size_t i = 0; i < at.size(); ++i)
        round_ms_per_token_[i] = std::max(0.0, (at[i] - round_ms_[i]) / (longer - round_ms_at_));
      round_ms_again_at_ = longer;
    }
  } else if (const int rc = spec::warm_rounds(api_, bm_, plans_.prefill, prefill_chunk_, plans_.rounds, prompt,
                                              plain_round(), scratch_keep_, &scratch_short_, &calib_pass_ms_,
                                              &calib_times_, nullptr, bindings)) {
    return round_refused(rc, err);
  }
  // A round can find the device's context failed with no status saying so here: the timings at a longer context
  // (time_at, and their retimings) keep none, and a round whose failure keeps its stand-in passes on its own status.
  // Nothing more runs on such a device.
  if (std::string lost; device_failed(&lost)) return round_refused(FLYX_ERR_DEVICE, err);
  // The costs the controller chooses by from here: these timings, then what the rounds read teach (RoundCosts),
  // where they choose (one plan and no lookup: nothing timed, nothing to learn).  A drafter's wider chain costs no
  // less than its next narrower one; so does a lookup round of more drafts (given_widths ascend).
  costs_chosen_ = plans_.widths.size() > 1 || !plans_.given.empty();
  std::vector<int> narrower(plans_.widths.size(), -1), lookup_narrower(lookup_ms_.size(), -1);
  for (size_t i = 0; i < plans_.widths.size(); ++i) {
    const int d = plans_.drafters[i];
    if (d < 0 || plans_.drafter_trees[i]) continue;
    for (size_t j = 0; j < plans_.widths.size(); ++j)
      if (plans_.drafters[j] == d && !plans_.drafter_trees[j] && plans_.widths[j] < plans_.widths[i] &&
          (narrower[i] < 0 || plans_.widths[j] > plans_.widths[size_t(narrower[i])]))
        narrower[i] = int(j);
  }
  for (size_t k = 1; k < lookup_narrower.size(); ++k) lookup_narrower[k] = int(k - 1);
  round_costs_.reset(round_ms_, &round_ms_per_token_, round_ms_at_, &narrower);
  lookup_costs_.reset(lookup_ms_, nullptr, round_ms_at_, &lookup_narrower);
  return true;
}

bool Engine::lower_and_time(std::string* err) {
  for (;;) {
    const double t0 = os::now_ms();
    double t_plans = 0, t_rounds = 0;
    if (build_and_calibrate_plans(&t_plans, &t_rounds, err)) {
      lower_ms_ += t_plans - t0;
      timed_ms_ += t_rounds - t_plans;
      return true;
    }
    lower_ms_ += os::now_ms() - t0;
    if (!plans_.oom) return false;
    if (!give_back()) {  // out of GPU memory with nothing left to give back: what would make room (as the budget's)
      flyx_memory_info mi{};
      const bool has_others =
          api_->memory && api_->memory(bm_, &mi) == 0 && mi.total > 0 && plan::closable(plan::held_of(mi));
      *err += ". " + plan::oom_fix_advice(has_others, model_->drafters() > 0);
      return false;
    }
  }
}

// Passes of 4096 rows where the weights leave the device 16 GB or more, 2048 from 8 GB, else 1024: the K/V and the
// passes' buffers (about 1.5 GB for the 27B at 4096 rows) still fit beside them, and a prompt's rows take fewer
// passes, each reading every weight once and each a prefix checkpoint for the server.  An RTX PRO 6000 (96 GB),
// QUASAR's NVFP4 27B through the server: a 3.6K-token prompt 350-390 -> 295 ms.  Wider ones only where the backend
// names them for the model and device, with the room the weights must leave for them (WidePrefill: what its kernels
// were measured to gain from).  The same bits at any pass length (numerics.md: K).
int auto_max_prefill_rows(const WidePrefill& wide) { return std::max(kAutoMaxPrefillRows, wide.rows); }

int prefill_chunk_for(uint64_t free_bytes, const WidePrefill& wide, int max_rows) {
  const int most = auto_max_prefill_rows(wide);
  const int cap = max_rows > 0 ? std::min(most, max_rows) : most;
  const double free_gb = double(free_bytes) / 1e9;
  int rows = free_gb >= 16 ? kAutoMaxPrefillRows : free_gb >= 8 ? 2048 : 1024;
  if (wide.rows > rows && free_bytes >= wide.free) rows = wide.rows;
  return std::min(rows, cap);
}

int Engine::max_auto_prefill_rows() const {
  const int most = auto_max_prefill_rows(wide_prefill_);
  return device_.max_prefill_rows > 0 ? std::min(most, int(device_.max_prefill_rows)) : most;
}

int Engine::auto_prefill_chunk() const {
  const int cap = max_auto_prefill_rows();
  flyx_memory_info info{};
  if (!api_->memory || api_->memory(bm_, &info) != 0 || info.total == 0) return std::min(1024, cap);
  return prefill_chunk_for(info.free, wide_prefill_, cap);
}

// Spend only the room left after placing the experts, K/V and `keep_sessions` full-context sessions, on passes of at
// most `most_rows`.  `restore`: passes the ladder shortened before the split went down (their rows before the cut,
// restore->rows) may also take room the sessions' placement holds, priced (below).
bool Engine::widen_prefill(const plan::KvTiers& tiers, int keep_sessions, int& retry_rows, int most_rows,
                           const PassPrice* restore) {
  flyx_seq_size before{};
  if (!budget_.workspace.bytes() || api_->seq_size(bm_, &budget_.layout, &before) != 0 || !before.device) return true;
  auto host = tiers;
  if (host.ram == 0) {
    host.ram = -1;  // Even an all-device K/V can have compulsory host checkpoints (cudaHostAlloc, not cuMemCreate).
    host.pageable_host = true;
  }
  const os::HostMemory hmem = host.ram < 0 ? os::host_memory() : os::HostMemory{};
  const uint64_t host_room = plan::host_budget(host, hmem);
  const uint64_t host_pg_room = plan::host_pageable_budget(host, hmem);
  uint64_t sessions = std::min<uint64_t>(std::max(1, keep_sessions), budget_.sessions_room / before.device);
  if (before.host) sessions = std::min(sessions, host_room / before.host);
  const uint64_t before_unmapped = before.host > before.host_mapped ? before.host - before.host_mapped : 0;
  if (before_unmapped) sessions = std::min(sessions, host_pg_room / before_unmapped);
  if (!sessions) return true;
  const uint64_t spare = budget_.sessions_room - sessions * before.device;
  // Use the same upper bound as the automatic pass size (max_auto_prefill_rows()), in whole passes of the load's own
  // size: prefill_end joins them, so a prompt's passes still end where the load's do (the same bits, numerics.md: K),
  // and the width follows the spare room a pass at a time rather than by halving.  The workspace is taken to grow with
  // the rows (its fixed part too, which errs toward narrower), then the actual workspace and sequence bills are verified
  // with the unchanged layout; a refusal (a reload) retries narrower by 1 / kWidenBackoffDivisor (a whole base pass at
  // least) so intermediate pass multiples are checked before halving.
  const int cap = std::min(most_rows, max_auto_prefill_rows());
  const int base = prefill_chunk_;
  const int most = std::min(opt_.max_ctx, retry_rows ? std::min(retry_rows, cap) : cap) / base;
  const double fits = 1.0 + double(spare) / double(budget_.workspace.bytes());
  int rows = base * std::max(1, int(std::min<double>(most, fits)));
  // Passes the ladder shortened (restore): the split it then took down freed room the session's placement took (the
  // placer gives one session all the room it holds: more of its K/V positions or low-bit copies on the GPU), so
  // spare room alone never widens them (Qwen3.8-27B Q4_K_M at --ctx 4096, 58 of 64 layers: 256-row passes beside
  // 2,048 positions on the GPU).  Up to their rows before the cut, a wider pass also takes the sessions' room, each
  // session placed again in what the passes leave (account()'s placement, at the load's frozen switch: the same
  // tokens), where the reference requests (plan::reference_spans: a 3,584-token fresh prompt and a 512-token reply,
  // at a conversation's start, middle and end) cost less link time with it: their prompts in fewer passes (each
  // streams the layers left in host memory and reads the cold experts and the K/V before it in host memory once,
  // plan::request_cost's prefill) against their rounds reading what then stays in host memory (the K/V below the
  // switch, the hosted copies past it); the link's rate prices both alike.  Positions past the switch cost no round (a
  // round reads the copy there), so they go first.  The 27B's do not pay: its positions come in steps of 2,048 there, so 512-row passes would
  // leave none, and its rounds would read the 1,377 below the switch (39.5 MB) over the link.
  flyx_seq_layout layout = budget_.layout;  // the sessions' placement beside the passes chosen
  const int ctx = layout.max_ctx;
  auto cost = [&](int r, const flyx_seq_layout& l, const flyx_seq_size& s) {
    // Named fields: positional ones put the QSA layers' bytes in `rows` once PlanPoint took it (r prices the passes).
    const plan::PlanPoint p{.experts = restore->experts,
                            .device_positions = std::min(l.device_positions, ctx),
                            .hosted = std::min(l.copy_host, s.copies),
                            .strata_from = std::min(s.strata_from, ctx),
                            .qsa_round = double(s.qsa_round_bytes),
                            .qsa_prompt = double(s.qsa_prompt_bytes),
                            .max_ctx = ctx};
    return plan::reference_cost(restore->shape, p, ctx, r, restore->streamed_bytes, restore->link,
                                restore->compute.empty() ? nullptr : &restore->compute);
  };
  const double base_cost = restore ? cost(base, layout, before) : 0;
  if (restore && restore->rows > rows) {
    // A wider pass's room: its workspace as an attempt of this load saw it (else on the line through the widest one
    // seen, else this one's scaled, its fixed part too), and as much more a session as the whole session at the
    // context was seen to take beside it (its buffers sized by the passes': rings of sliding windows, staging),
    // falling back to the backend estimate's per-row session growth when whole_session_at_ has no entry for r.  The
    // backend's bills, checked once the wider plan is lowered (refit_workspace), decide; a refusal reloads a quarter
    // narrower, as for the spare room's passes.
    const uint64_t ws = budget_.workspace.bytes();
    const auto widest = workspace_at_.empty() ? workspace_at_.end() : std::prev(workspace_at_.end());
    auto workspace_at = [&](int r) -> uint64_t {
      if (const auto at = workspace_at_.find(r); at != workspace_at_.end()) return std::max(at->second, ws);
      if (widest != workspace_at_.end() && widest->first > base && widest->second > ws)
        return ws + (widest->second - ws) / uint64_t(widest->first - base) * uint64_t(r - base);
      if (restore->prefill_row_bytes > 0) return ws + uint64_t(r - base) * restore->prefill_row_bytes;
      return ws / uint64_t(base) * uint64_t(r);
    };
    auto session_more = [&](int r) -> uint64_t {
      const auto a = whole_session_at_.find(base), b = whole_session_at_.find(r);
      if (a != whole_session_at_.end() && b != whole_session_at_.end())
        return b->second - std::min(b->second, a->second);
      return r > base && restore->session_row_bytes > 0 ? uint64_t(r - base) * restore->session_row_bytes : 0;
    };
    double least = cost(rows, layout, before);
    auto where = [&](const flyx_seq_layout& l, const flyx_seq_size& s) {
      return std::to_string(std::min(l.device_positions, ctx)) + " positions on the GPU, " +
             std::to_string(std::min(l.copy_host, s.copies)) + " of " + std::to_string(s.copies) +
             " layers' copies in host memory";
    };
    std::string priced = std::to_string(rows) + " rows " + std::to_string(int(least)) + " ms (" +
                         where(layout, before) + ")";
    for (int r = std::min(most, restore->rows / base) * base; r > rows; r -= base) {
      const uint64_t grow = workspace_at(r) - ws;
      if (grow >= budget_.sessions_room) continue;
      const uint64_t each = (budget_.sessions_room - grow) / sessions;
      if (session_more(r) >= each) continue;
      flyx_seq_layout l{};
      flyx_seq_size s{};
      if (!plan::place_in_room(api_, bm_, tiers, budget_, each - session_more(r), host_room / sessions, &l, &s, ctx,
                               layout.strata_from, host_pg_room / sessions))
        continue;
      const double c = cost(r, l, s);
      priced += ", " + std::to_string(r) + " rows " + std::to_string(int(c)) + " ms (" + where(l, s) + ")";
      if (c < least) least = c, rows = r, layout = l;
    }
    if (opt_.verbose)
      log::info("flyx: prefill passes priced against the session's room (the reference requests' %s): %s",
                restore->compute.empty() ? "link time" : "link + compute time", priced.c_str());
  }
  if (rows <= base) return true;
  retry_rows = std::max(base, rows - std::max(base, rows / kWidenBackoffDivisor / base * base));
  workspace_at_[base] = budget_.workspace.bytes();
  flyx_plan* wide = nullptr;
  if (plan::lower_prefill(api_, bm_, *model_, rows, &wide) != 0) return false;
  const flyx_seq_layout kept = budget_.layout;
  budget_.layout = layout;
  bool refitted = plan::refit_workspace(api_, bm_, tiers, sessions, host_room, &ledger_, &budget_, host_pg_room);
  if (!refitted && restore && budget_.sessions_room > 0) {
    // If post-lowering session or workspace bills slightly exceeded the pre-lowering estimate, re-place K/V into the
    // live post-lowering sessions_room (where seq_size reflects the lowered wide pass) and accept only if it still
    // beats staying at the pre-widen baseline.
    flyx_seq_layout l2{};
    flyx_seq_size s2{};
    const uint64_t each_live = budget_.sessions_room / sessions;
    if (plan::place_in_room(api_, bm_, tiers, budget_, each_live, host_room / sessions, &l2, &s2, kept.max_ctx,
                            kept.strata_from, host_pg_room / sessions) &&
        s2.device <= each_live && s2.host <= host_room / sessions && s2.host_mapped <= s2.host &&
        s2.host - s2.host_mapped <= host_pg_room / sessions && cost(rows, l2, s2) < base_cost) {
      budget_.layout = l2;
      refitted = plan::refit_workspace(api_, bm_, tiers, sessions, host_room, &ledger_, &budget_, host_pg_room);
    }
  }
  if (!refitted) {
    budget_.layout = kept;
    api_->plan_free(wide);
    return false;
  }
  // Re-expand K/V placement into the actual post-lowering sessions_room (keeping frozen strata_from) so a
  // conservative pre-lowering workspace estimate never strands GPU K/V capacity.
  if (restore && (budget_.layout.device_positions < budget_.layout.max_ctx || budget_.layout.copy_host > 0)) {
    flyx_seq_layout expanded{};
    flyx_seq_size exp_size{};
    const uint64_t each_after = budget_.sessions_room / sessions;
    if (plan::place_in_room(api_, bm_, tiers, budget_, each_after, host_room / sessions, &expanded, &exp_size,
                            budget_.layout.max_ctx, budget_.layout.strata_from, host_pg_room / sessions) &&
        exp_size.device <= each_after && exp_size.host <= host_room / sessions &&
        exp_size.host_mapped <= exp_size.host && exp_size.host - exp_size.host_mapped <= host_pg_room / sessions &&
        (expanded.copy_host < budget_.layout.copy_host ||
         (expanded.copy_host == budget_.layout.copy_host &&
          expanded.device_positions > budget_.layout.device_positions))) {
      budget_.layout = expanded;
      budget_.session_bytes = exp_size.device;
      budget_.session_host_bytes = exp_size.host;
      budget_.session_host_mapped = exp_size.host_mapped;
    }
  }
  api_->plan_free(plans_.prefill);
  plans_.prefill = wide;
  unmerged_chunk_ = prefill_chunk_;
  prefill_chunk_ = rows;
  workspace_at_[rows] = budget_.workspace.bytes();
  return true;
}

int Engine::prefill_end(int pos, int tokens, int next_cut, int most) const {
  if (plan::use_new_planner()) {
    plan::PassRules rules;
    rules.align = prefill_align_;
    rules.base_chunk = unmerged_chunk_;
    if (most > 0) rules.max_rows = most;
    return plan::base_prefill_end(pos, tokens, prefill_chunk_, next_cut, rules);
  }
  const int start = pos / prefill_align_ * prefill_align_;
  const int limit = start + std::min(most > 0 ? std::min(most, prefill_chunk_) : prefill_chunk_, tokens - start);
  if (!unmerged_chunk_) return limit;
  int end = start + std::min(unmerged_chunk_, tokens - start);
  // Class K covers passes longer than a round. Preserve each original short tail, including
  // one created by a checkpoint or a reused prefix. Only the last joined pass can contain a cut.
  while (end - pos > FLYX_MAX_ROWS && end < limit && end < next_cut) {
    const int next = end + std::min(unmerged_chunk_, tokens - end);
    if (next > limit || std::min(next, next_cut) - end <= FLYX_MAX_ROWS) break;
    end = next;
  }
  return end;
}

bool Engine::give_back() {
  const uint64_t freed = api_->trim ? api_->trim(bm_, 1) : 0;
  given_back_ += freed;
  if (freed) {
    step4_clear_plan_cache();
    plan::free_plans(api_, &plans_);
  }
  return freed > 0;
}

bool Engine::plan_memory(plan::KvTiers* tiers, int session_limit, int* asked_ctx, std::string* err) {
  // Whether most of the matrices' values are BF16 (what the budget suggests when a session does not fit).
  double bf16 = 0, all = 0;
  for (int i = 0; i < model_->desc().n_weights; ++i) {
    const flyx_tensor_view* t = model_->desc().weights[i].t;
    if (!t || t->ndim != 2) continue;
    const double n = double(t->shape[0]) * double(t->shape[1]);
    all += n;
    if (t->dtype == FLYX_DT_BF16) bf16 += n;
  }
  if (plans_.refused_drafter >= 0)
    log::warn("flyx: drafter %s: the backend does not run its rounds (%s); decoding as without it (plain "
              "decoding%s)",
              model_->drafter_name(plans_.refused_drafter), plans_.refused.c_str(),
              plans_.given.empty() ? "" : " and lookup rounds");
  else if (!plans_.refused.empty())
    log::warn("flyx: drafter %s: rounds of %d drafts at most (the backend does not run the others: %s)",
              drafter_.c_str(), plans_.widest(), plans_.refused.c_str());
  if (opt_.ctx_max) opt_.max_ctx = model_->trained_ctx() > 0 ? model_->trained_ctx() : kCtxMaxUnnamed;
  *asked_ctx = opt_.max_ctx;
  // A file that drafts trees already locked AUTO to exact attention before preflight.
  const bool trees =
      std::find(plans_.drafter_trees.begin(), plans_.drafter_trees.end(), true) != plans_.drafter_trees.end();
  if (trees && tiers->method != FLYX_KV_READ_ALL)
    return *err = drafter_ + ": strata attention reads chains of drafts only", false;
  // The model file's pages the load read are cached, not used: on Windows they count as available only once the
  // process lets go of them, and the host memory K/V may take is measured next.  The CUDA backend lets go of each
  // range once it has copied it, during the open; this takes what is left (all of it for a backend that reads its
  // weights in place).
  os::release_working_set();
  tiers->gpu = opt_.kv_gpu;
  tiers->ram = opt_.kv_ram;
  tiers->copy_gpu = opt_.kv_copy_gpu;
  tiers->reserved = opt_.host_reserved;
  // Discovery's reserve applies to the weight fit. Session accounting uses the latest backend reserve so a
  // transient OS budget gap can recede while the allocator's floor continues to apply.
  tiers->vram_reserve = opt_.vram_reserve;
  tiers->vram_reserve_paid = measure_vram_paid_;
  tiers->ram_reserve = opt_.ram_reserve;
  tiers->gpu_paged = os::gpu_memory_paged();
  if (const auto ws = workspace_at_.find(prefill_chunk_); ws != workspace_at_.end())
    tiers->min_workspace = ws->second;
  else
    tiers->min_workspace = 0;
  // --ctx max: the longest the GPU and host memory hold, or with no host memory for K/V the longest the GPU holds.
  const int min_ctx = opt_.ctx_max ? plan::kLeastCtx : opt_.ctx_given ? 0 : kMinFittedCtx;
  // Not even one session fits (in any layout account() takes, its K/V in host memory or its context shrunk
  // included): one step of what the backend keeps for speed, and the budget again.  Only when nothing is left to give
  // is it an error.  The K/V of the context asked for comes before the copies only the target's rounds read to run
  // faster (flyx_memory_info::speed) too: where a session of it fits on the GPU without them, they go, a step at a
  // time, rather than its positions past what fits beside them to host memory, read over the bus every step.  With
  // the copies first, a tenth of a GB other programs held or let go of at load decided where the K/V went: Qwen3.5-4B
  // NVFP4 at 40960 tokens on an RTX 5060 Ti, with 0.1 GB more free, kept its certified head (0.64 GB) and 6144
  // positions on the GPU and decoded a 35K-token prompt at 41 tok/s, against 82 with the head given back and every
  // position there (the head alone: 127 against 106 tok/s on short prompts).  An explicit --kv-gpu keeps the copies.
  // So do the low-bit copies of a long context: one in host memory crosses the bus whole every round past the switch
  // (Inkling-2-Mini at 1M positions: 604 MB a layer, 22 ms on PCIe 4 x16), where those copies save a part of a
  // millisecond; where their room keeps one more of them on the GPU, they go (plan::speed_frees_copies).
  const int asked = opt_.max_ctx;
  auto speed_in_the_way = [&] {
    flyx_memory_info mi{};
    if (tiers->gpu >= 0 || ledger_.budget() == 0 || !api_->memory || api_->memory(bm_, &mi) != 0 || mi.speed == 0)
      return false;
    if (budget_.whole_bytes > budget_.sessions_room && budget_.whole_bytes - budget_.sessions_room <= mi.speed)
      return true;
    const int bits = budget_.layout.method_arg ? budget_.layout.method_arg : 2;
    const uint64_t copy_round = plan::copy_position_bytes(model_->desc(), bits) * uint64_t(budget_.layout.max_ctx);
    return plan::speed_frees_copies(api_, bm_, *tiers, budget_, mi.speed, copy_round);
  };
  if (!plans_.prefill) {
    if (!lower_and_time(err)) {
      budget_.oom = plans_.oom;
      return false;
    }
  }
  bool retried_lower_reserve = false;
  for (;;) {
    for (;;) {
      tiers->strata_from = FLYX_STRATA_INHERIT;  // placed with the open's switch; frozen once it is placed
      const bool placed = plan::account(api_, bm_, model_->drafters() > 0, 2 * bf16 > all, &opt_.max_ctx, min_ctx,
                                        *tiers, &ledger_, &budget_, err, opt_.ctx_max);
      if (placed && !speed_in_the_way()) break;
      const std::string why = *err;
      if (!give_back()) {
        if (placed) break;
        *err = why;
        if (given_back_) *err += " (" + gb(given_back_) + " the backend kept for speed already given back)";
        return false;
      }
      opt_.max_ctx = asked;  // account() may have fitted a shorter one
      if (!lower_and_time(err)) {
        budget_.oom = plans_.oom;
        return false;
      }
    }
    // One switch for the load before any second session (which places at it), short session or public session.
    std::string strata_dir;
    const flyx_strata_request measure = strata_request(&strata_dir);
    const double freeze_t0 = os::now_ms();
    plan::freeze_auto_switch(api_, bm_, tiers, &budget_, &measure, &ledger_, session_limit);
    // The load's probe time, every pass and reopen of it; the kernels' first launches (warm_ms) apart, a cost the
    // backend pays once and not measurement.
    const double warm = budget_.switch_measured ? std::max(0.0, budget_.switch_report.warm_ms) : 0.0;
    strata_spent_ms_ += std::max(0.0, os::now_ms() - freeze_t0 - warm);
    if (session_limit != 1) plan::fit_second_session(api_, bm_, *tiers, ledger_, &budget_, session_limit == 0);
    tiers->strata_from = budget_.layout.strata_from;  // the pair's, where fit_second_session placed one
    flyx_memory_info mi{};
    if (!api_->memory || api_->memory(bm_, &mi) != 0 || !mi.total) break;
    const uint64_t live = plan::effective_device_reserve(mi.total, tiers->gpu_paged, tiers->vram_reserve,
                                                         mi.reserve_floor, tiers->vram_reserve_paid);
    if (live == budget_.device_reserve) break;
    // Replan for a newly required reserve. Retry a lower reserve once, so a fluctuating OS budget cannot keep
    // restarting placement just to recover room.
    if (live < budget_.device_reserve && std::exchange(retried_lower_reserve, true)) break;
    opt_.max_ctx = asked;
  }
  if (given_back_)
    log::info("flyx: %s of GPU memory the backend kept only for speed given back so that a session fits (the same "
              "output, a little slower; -v says what)", gb(given_back_).c_str());
  return true;
}

flyx_strata_request Engine::strata_request(std::string* dir) const {
  flyx_strata_request r{};
  r.round_at = round_ms_at_;
  r.plan_id = files_id_;
  r.spent_ms = strata_spent_ms_;
  // Plain decoding's round and a drafter's widest chain (the most rows its verify rounds take), as timed at load; none
  // timed (one plan, no lookup: nothing chooses among them) leaves the backend nothing to price the switch against.
  size_t plain = plans_.widths.size(), wide = plans_.widths.size();
  for (size_t i = 0; i < plans_.widths.size(); ++i) {
    if (plans_.widths[i] == 0 && plans_.drafters[i] < 0) plain = i;
    else if (plans_.drafters[i] >= 0 && !plans_.drafter_trees[i] && plans_.widths[i] > 0 &&
             plans_.widths[i] + 1 <= FLYX_MAX_ROWS && (wide == plans_.widths.size() || plans_.widths[i] > plans_.widths[wide]))
      wide = i;
  }
  const auto timed = [&](size_t i) {
    return costs_chosen_ && i < round_ms_.size() && i < round_timed_.size() && round_timed_[i] ? round_ms_[i] : 0.0;
  };
  if (plain < plans_.widths.size()) {
    r.rows[r.n_widths] = 1;
    r.round_ms[r.n_widths++] = timed(plain);
    if (wide < plans_.widths.size()) {
      r.rows[r.n_widths] = plans_.widths[wide] + 1;
      r.round_ms[r.n_widths++] = timed(wide);
    }
  }
  *dir = os::strata_profile_dir();
  r.cache_dir = dir->c_str();
  return r;
}

void Engine::log_memory_plan(int asked_ctx) const {
  if (flyx_seq_size size{};
      budget_.layout.method != FLYX_KV_READ_ALL && api_->seq_size(bm_, &budget_.layout, &size) == 0) {
    // The load's switch, frozen (plan::freeze_auto_switch), and where it came from.
    const std::string why = budget_.switch_note.empty() ? "" : " (the switch: " + budget_.switch_note + ")";
    if (budget_.layout.method == FLYX_KV_AUTO && size.strata_from < opt_.max_ctx) {
      const int bits = budget_.layout.method_arg ? budget_.layout.method_arg : 2;
      if (size.strata_from > 0)
        log::info("flyx: K/V read exactly up to %d tokens, then through a %d-bit copy, the positions each "
                  "token attends to most read exactly%s", size.strata_from, bits, why.c_str());
      else
        log::info("flyx: K/V read through a %d-bit copy, the positions each token attends to most read exactly%s",
                  bits, why.c_str());
    } else if (budget_.layout.method == FLYX_KV_AUTO && !why.empty()) {
      log::info("flyx: K/V read exactly at every position%s", why.c_str());
    }
    // The backend's preparation of its advice: what it measured or found, and the time the load spent on it.
    if (const flyx_strata_report& r = budget_.switch_report; budget_.switch_measured) {
      const char* source = r.source == FLYX_STRATA_MEASURED ? "measured"
                           : r.source == FLYX_STRATA_CACHED ? "profile cache"
                           : r.source == FLYX_STRATA_PINNED ? "explicit"
                                                            : "placement rule";
      const std::string at = size.strata_from < opt_.max_ctx ? std::to_string(size.strata_from) : "none";
      // The kernels' first launches apart: a one-time module load is not the probe's time.
      const double warm = std::clamp(r.warm_ms, 0.0, r.wall_ms);
      const std::string loaded =
          warm >= 0.5 ? ", its kernels loaded first in " + std::to_string(int(warm + 0.5)) + " ms" : "";
      log::info("flyx: AUTO switch %s (%s: %d depths in %.0f ms%s; %s)", at.c_str(), source, r.points,
                r.wall_ms - warm, loaded.c_str(), r.note);
    }
    if (budget_.layout.copy_host > 0 && size.copies > 0) {
      const int hosted = std::min(budget_.layout.copy_host, size.copies);
      log::info("flyx: the copy of %d of the %d layers in host memory", hosted, size.copies);
      // Each crosses the bus whole every round past the switch: its bytes grow with the conversation.
      const int bits = budget_.layout.method_arg ? budget_.layout.method_arg : 2;
      if (const uint64_t per = plan::copy_position_bytes(model_->desc(), bits); per > 0) {
        const uint64_t at_ctx = uint64_t(hosted) * per * uint64_t(opt_.max_ctx);
        log::info("flyx: a round past the switch copies them to the GPU: %s at %d tokens, %.2f MB for every 1,000 "
                  "tokens of the conversation", gb(at_ctx).c_str(), opt_.max_ctx,
                  double(uint64_t(hosted) * per) * 1000.0 / 1e6);
      }
    }
  }
  if (const int dev = budget_.layout.device_positions; dev == 0) {
    log::info("flyx: context %d tokens: K/V in host memory, read over the bus every step (%s of host memory "
              "a session with its checkpoints)",
              opt_.max_ctx, gb(budget_.session_host_bytes).c_str());
  } else if (dev < opt_.max_ctx) {
    log::info("flyx: context %d tokens: K/V of the first %d on the GPU, the rest in host memory, read over "
              "the bus once a conversation passes %d tokens (%s of host memory a session with its "
              "checkpoints)",
              opt_.max_ctx, dev, dev, gb(budget_.session_host_bytes).c_str());
  }
  // Positions read exactly past the GPU's part cross the bus every round, up to the switch (all of them without one).
  if (const int dev = budget_.layout.device_positions; dev < opt_.max_ctx) {
    if (flyx_seq_size sz{}; api_->seq_size(bm_, &budget_.layout, &sz) == 0 && sz.host_mapped > 0) {
      const bool exact = budget_.layout.method == FLYX_KV_READ_ALL;
      const int end = exact ? opt_.max_ctx : std::min(sz.strata_from, opt_.max_ctx);
      if (end > dev) {
        const uint64_t round = sz.host_mapped / uint64_t(opt_.max_ctx - dev) * uint64_t(end - dev);
        log::info("flyx: a round reads the K/V of positions %d to %d over the bus while it reads them exactly: about "
                  "%s a round at %d tokens", dev, end, gb(round).c_str(), end);
        // The bus is some 16 times slower than the GPU's memory (an RTX 5060 Ti's PCIe 5.0 x8: about 26 GB/s against
        // 448): a sixteenth of the weights over it makes a round twice as long as the weights alone make it.
        constexpr uint64_t kBusSlower = 16;
        if (const uint64_t weights = budget_.weights.bytes(); weights > 0 && round >= weights / kBusSlower) {
          if (exact)
            log::warn("flyx: that is %.0f%% of the %s of weights a round reads from the GPU: decoding past %d tokens "
                      "runs much slower (--kv-method auto reads the K/V past the GPU's part through a low-bit copy)",
                      100.0 * double(round) / double(weights), gb(weights).c_str(), dev);
          else
            log::warn("flyx: that is %.0f%% of the %s of weights a round reads from the GPU: decoding from %d to %d "
                      "tokens runs much slower than past %d (--backend-opt strata_from=N switches at N)",
                      100.0 * double(round) / double(weights), gb(weights).c_str(), dev, end, end);
        }
      }
    }
  }
  if (opt_.ctx_max && model_->trained_ctx() <= 0)
    log::info("flyx: --ctx max: the model's file names no context of its own; %d tokens at most",
              kCtxMaxUnnamed);
  if (opt_.ctx_max && opt_.max_ctx == asked_ctx)
    log::info("flyx: --ctx max: context %d tokens, the model's own", opt_.max_ctx);
  else if (opt_.ctx_max)
    log::info("flyx: --ctx max: context %d tokens, the longest %s (the model's own: %d)", opt_.max_ctx,
              budget_.layout.device_positions < opt_.max_ctx ? "the GPU and host memory hold" : "the GPU holds",
              asked_ctx);
  else if (opt_.max_ctx != asked_ctx)
    log::info("flyx: context %d tokens, the longest whose session fits in GPU memory (%d does not; --ctx "
              "sets it)", opt_.max_ctx, asked_ctx);
  if (budget_.auto_exact && budget_.layout.device_positions < opt_.max_ctx)  // auto kept exact
    log::info("flyx: --kv-method auto reads every position exactly here: with its copy %s; decoding past "
              "%d tokens reads the K/V past them over the bus every step (a shorter --ctx keeps the copy)",
              budget_.copy_note.c_str(), budget_.layout.device_positions);
  if (!budget_.tier_note.empty() && opt_.kv_ram != 0)
    log::info("flyx: K/V not in host memory: %s", budget_.tier_note.c_str());
  if (const std::string why = plan::ctx_limit_note(budget_); !why.empty()) {
    if (ctx_short()) log::warn("flyx: the context is short (%d tokens): %s", opt_.max_ctx, why.c_str());
    else log::info("flyx: %s", why.c_str());
  }
  if (opt_.verbose) log::info("flyx: memory: %s", memory_report().c_str());
}

bool Engine::load(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit) {
  return load_with_expert_fit(path, opt, err, session_limit, nullptr);
}

bool Engine::load_with_expert_fit(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit,
                                  std::optional<ExpertArithmetic>* expert_fit) {
  PlainLoad plain_load;
  auto opened = [&] {
    write_plain_probe(plain_load.cache_dir, plain_load.cache_key, plain_load.record);
    return true;
  };
  if (load_impl(path, opt, err, session_limit, /*warn_deprecated=*/true, plain_load, expert_fit)) return opened();
  if (borrow_isolated()) return false;
  if (plain_load.cached) {
    // A load that took plain decoding's answer from an earlier load's record and failed: the record goes, and the
    // load runs again as without it, the target alone first.
    log::warn("flyx: the load from this machine's record of plain decoding's load failed (%s); loading the target "
              "alone first", err ? err->c_str() : "");
    forget_plain_probe(plain_load.cache_dir, plain_load.cache_key);
    plain_load = PlainLoad{};
    plain_load.no_cache = true;
    if (load_impl(path, opt, err, session_limit, /*warn_deprecated=*/false, plain_load, expert_fit)) return opened();
  }
  if (borrow_isolated() || !joint_lowered_) return false;
  // The joint fit's split did not load (a host or device short of what the session needs beside the experts it moved
  // off the GPU): the load as without the joint fit, once.
  const std::string first = err ? *err : std::string();
  EngineOptions again = opt;
  again.joint_fit = "off";
  again.backend_options = interfaces::backend_opt_strip(again.backend_options, "joint_fit");
  log::warn("flyx: the joint fit's split did not load (%s); loading as without it", first.c_str());
  // No record here: it is keyed with the joint fit on, whose split did not load, and a later load taking it would
  // fail the same way before falling back.
  return load_impl(path, again, err, session_limit, /*warn_deprecated=*/false, plain_load, expert_fit);
}

// Where this drafter-free load's answer holds (PlainProbeRecord).  The answer is the QSA store's rounding (qsa_rounds)
// and the experts' arithmetic; a drafted load copies the count only with the CPU's arithmetic, whose record is never
// taken.  A rounded store reads every position past the sink rounded wherever it lies (layers.cpp: qsa_prepare), so
// the store follows whether the session keeps any position in host memory, not how many; a store that never rounds
// here (qsa_auto_rounded_sink_ 0: an exact store, FP8 K/V, or the options) follows no placement at all.  The bounds
// take the placement premise (the record's) with the backend's own prices of one session at the context placed:
// further sessions take what it leaves and change neither its layout's rounding nor the weights.
//   GPU, down: to where the session still fits beside the placement with every position in host memory (seq_size,
//     its copies there too), where no split takes the CPU's arithmetic and that session fits the page-locked room as
//     well (a placement made at less memory may hold fewer experts: any split's tokens are then the store's); else to
//     where it fits as placed.
//   GPU, up: a rounded store to just short of the room for every position on the GPU, the copies plan_memory gives back
//     for it counted (flyx_memory_info::speed: one byte more, it could keep them all there and read them exactly); a
//     store that never rounds, without end.
//   Host: the host room beside what the load holds and that session's host part, down; up without end where no split
//     takes the CPU's arithmetic (more host memory only lengthens a context the GPU cannot hold), else as far as down.
//   Page-locked (a rounded store, where the process's are capped): the load's own pins (at the most a split of no
//     resident expert takes, where the GPU's bound reaches placements of fewer experts) and that session's beside what
//     the process held before the load opened (pinned_before): with them pinned, the session is placed as here.
// Elsewhere (auto's cold-expert path chosen from this machine's measured rates, which no free memory bounds; a store
// that reads every position exactly because the GPU holds them all, where less room would round; a session the backend
// does not price) every session the load plans, as many as the caller allows (where it sets none, the most a load
// plans), and a rounded store not past the free memory it was measured at.
Engine::MemoryBounds Engine::plain_probe_bounds(uint64_t ram_now, int session_limit, uint64_t pinned_before) const {
  auto times = [](uint64_t n, uint64_t bytes) { return bytes && n > UINT64_MAX / bytes ? UINT64_MAX : n * bytes; };
  auto past = [](uint64_t a, uint64_t b) { return a - std::min(a, b); };
  auto plus = [](uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; };
  const plan::Budget& b = budget_;
  // The free GPU memory the placement was made at: the open's own report (its budget and the reserve beside it,
  // init_device_budget), not the device's probe before it, which another program's memory freed in between leaves
  // stale (Qwen4-35B UD-IQ4_XS: a probe at 1.6 GB, 163 experts placed at 15 GB, bounds from 1.34 GB).
  const uint64_t vram_then = ledger_.budget() ? ledger_.budget() + b.device_reserve : device_.mem_free;
  const bool rounded = qsa_rounds(kv_layout());
  const bool never_rounds = qsa_auto_rounded_sink_ == 0;
  // The estimate at a split (-1: the load's own) with the options the load fitted at.
  auto estimate_at = [&](int experts, flyx_load_estimate* out) {
    *out = {};
    if (!api_->estimate_load || !model_) return false;
    flyx_open_options o = loaded_open_;
    o.options = loaded_open_text_.c_str();
    if (experts >= 0) o.gpu_experts_plus_one = flyx_encode_cap(experts);
    return api_->estimate_load(&model_->desc(), &o, device_.mem_free, device_.mem_total, out) == 0;
  };
  flyx_load_estimate own{};
  const bool estimated = estimate_at(-1, &own);
  const int experts = estimated ? own.experts_per_layer : 0;
  // Auto's path chosen from the machine's rates wherever a split leaves experts cold: the estimate reports the rates it
  // chose by (flyx_load_estimate::link_rate, cold_dot_rate), at one expert fewer than every one.
  bool by_rates = !estimated;
  if (estimated && experts > 0) {
    flyx_load_estimate cold{};
    by_rates = !estimate_at(experts - 1, &cold) || cold.link_rate > 0 || cold.cold_dot_rate > 0;
  }
  // Whether any split takes the CPU's arithmetic: a mapping past the pinned budget or under the driver's granularity
  // falls back to it (load_layout.cpp), and fewer resident experts only add host pages, so none does where neither one
  // resident expert nor none does.  Asked while this load holds its own pins, which a load at another free memory need
  // not: a narrower answer, never a wider one.
  bool cpu_reachable = by_rates;
  for (const int at : {0, 1})
    if (!cpu_reachable && at < experts) {
      flyx_load_estimate e{};
      cpu_reachable = !estimate_at(at, &e) || e.cpu_experts != 0;
    }
  const flyx_seq_layout& l = kv_layout();
  const flyx_seq_layout least_l{l.max_ctx, 0, l.method, l.method_arg, INT32_MAX, l.strata_from};
  const flyx_seq_layout whole_l{l.max_ctx, l.max_ctx, l.method, l.method_arg, INT32_MAX, l.strata_from};
  flyx_seq_size least{}, whole{};
  const bool sized = api_->seq_size && bm_ && api_->seq_size(bm_, &least_l, &least) == 0 &&
                     api_->seq_size(bm_, &whole_l, &whole) == 0;
  const uint64_t room = b.sessions_room;
  // What this load holds of the GPU past its weights and workspace: the device's free memory and the process's, less
  // the free figure the bounds are on.  A drafted load's open holds more there (its rounds' graphs among it), so its own
  // budget sits below plain decoding's at the same free memory; with this, its figures give plain decoding's.
  flyx_memory_info mi{};
  const bool reported = api_->memory && bm_ && api_->memory(bm_, &mi) == 0;
  MemoryBounds out;
  if (reported && mi.process && ledger_.budget() && plus(mi.free, mi.process) >= vram_then)
    out.runtime = plus(mi.free, mi.process) - vram_then;
  // The page-locked memory the process holds now and its cap (0: none).  Not known: no record holds under a cap.
  uint64_t pinned_now = 0, pin_cap = 0;
  const bool pins_known = host_pinned(&pinned_now, &pin_cap);
  const bool capped = !pins_known || pin_cap != 0;
  // What a rounded store's load pins beside what the process held before it opened: its own pins (fewer_experts more
  // where the bounds reach placements of fewer resident experts) and the session's at the layout the bounds keep.
  auto pin_need = [&](const flyx_seq_size& session, uint64_t fewer_experts) -> uint64_t {
    if (!rounded || !capped) return 0;
    if (!pins_known) return UINT64_MAX;
    return std::max<uint64_t>(1, plus(plus(past(pinned_now, pinned_before), fewer_experts), session.pinned));
  };
  if (!by_rates && sized && (rounded || never_rounds)) {
    // Every position in host memory pins the most a session of the context does; where that does not fit the room the
    // process may still pin, a placement at less memory than this one's would not be placed as here.
    const bool down_to_least =
        !cpu_reachable && plus(host_in_use(), least.host) <= host_room() && (!capped || least.pinned_short == 0);
    const flyx_seq_size& kept = down_to_least ? least : full_session_.size;
    // A placement of fewer resident experts, as far down as the bounds reach, pins their host pages too (none fewer than
    // this one where the bound is the session as placed: the fitter keeps the split it chose there).
    uint64_t fewer_experts = 0;
    if (down_to_least && capped && experts > 0) {
      flyx_load_estimate none{};
      fewer_experts = estimate_at(0, &none) ? past(none.offload_pinned_bytes, own.offload_pinned_bytes) : UINT64_MAX;
    }
    out.vram_lo = past(vram_then, past(room, kept.device));
    // plan_memory gives back the copies only the target's rounds read before it puts any position of the context in
    // host memory (speed_in_the_way), so a load whose room falls short of every position by that much or less gives
    // them back and reads every position exactly.  Where it would keep them (an explicit --kv-gpu), a narrower bound:
    // a probe more, never other tokens.
    const uint64_t speed = reported ? mi.speed : 0;
    const uint64_t short_of_all = past(whole.device, plus(room, speed));
    out.vram_hi = never_rounds   ? UINT64_MAX
                  : short_of_all ? plus(vram_then, short_of_all - 1)
                                 : vram_then;  // held in host memory with room for all: the options' choice
    const uint64_t ram_slack = past(host_room(), plus(host_in_use(), kept.host));
    out.ram_lo = past(ram_now, ram_slack);
    out.ram_hi = cpu_reachable ? plus(ram_now, ram_slack) : UINT64_MAX;
    out.pin_need = pin_need(kept, fewer_experts);
    return out;
  }
  const uint64_t planned =
      session_limit > 0 ? uint64_t(session_limit) : uint64_t(std::max(kDefaultSessions, kOffloadDefaultSessions));
  const uint64_t ram_slack = past(host_room(), plus(host_in_use(), times(planned, full_session_.size.host)));
  out.vram_lo = past(vram_then, past(room, times(planned, b.session_bytes)));
  out.vram_hi = rounded ? vram_then : UINT64_MAX;
  out.ram_lo = past(ram_now, ram_slack);
  out.ram_hi = plus(ram_now, ram_slack);
  out.pin_need = pin_need(full_session_.size, 0);
  return out;
}

// None where the options fix the hosting (qsa_host) or an exact store, the context stays within the sink, there is no
// device, or --kv-ram 0 keeps every position on the GPU.  Else the store the backend sizes for the hosted positions:
// none (no QSA cache it would host) never rounds, and an automatic store rounds where the backend sizes it otherwise
// than an exact one (it resolves auto to exact over FP8 K/V or head sizes its packed stores do not take).  An estimate
// the backend does not give cannot rule a rounded store out.
int Engine::qsa_auto_rounding_sink(const flyx_model_desc& target, flyx_open_options opened,
                                   const std::string& backend_options, int ctx) const {
  const auto qsa_host = interfaces::backend_opt_get(backend_options, "qsa_host");
  const auto qsa_store = interfaces::backend_opt_get(backend_options, "qsa_host_store");
  const int sink = first_qsa_sink(target);
  if (!(sink > 0 && ctx > sink && device_.mem_total > 0 && opt_.kv_ram != 0 &&
        (qsa_host.empty() || qsa_host == "auto") && qsa_store != "exact" && qsa_store != "0"))
    return 0;
  bool rounds = true;
  opened.max_ctx = ctx;
  flyx_load_estimate est{};
  if (api_->estimate_load &&
      api_->estimate_load(&target, &opened, device_.mem_free, device_.mem_total, &est) == 0) {
    rounds = est.qsa_host_bytes_per_position > 0;
    if (rounds && (qsa_store.empty() || qsa_store == "auto")) {
      // The backend resolves auto to either an exact or a packed store. Ask it to size both.
      const std::string base = interfaces::backend_opt_strip(backend_options, "qsa_host_store");
      const std::string exact = base.empty() ? "qsa_host_store=exact" : base + ",qsa_host_store=exact";
      opened.options = exact.c_str();
      flyx_load_estimate exact_est{};
      if (api_->estimate_load(&target, &opened, device_.mem_free, device_.mem_total, &exact_est) == 0)
        rounds = est.qsa_host_bytes_per_position != exact_est.qsa_host_bytes_per_position;
    }
  }
  return rounds ? sink : 0;
}

bool Engine::host_pinned(uint64_t* usage, uint64_t* cap) const {
  *usage = *cap = 0;
  return !api_ || !api_->host_pinned || api_->host_pinned(usage, cap) == 0;
}

bool Engine::plain_record_holds_open(const PlainLoad& plain_load, std::string* why) const {
  const MemoryBounds& r = plain_load.bounds;
  auto past = [](uint64_t a, uint64_t b) { return a - std::min(a, b); };
  auto plus = [](uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; };
  // The free GPU memory plain decoding's load would place at now: the device's free memory and this process's, less
  // what that load held past its weights and workspace.  Memory another program took or let go of between the device's
  // probe and this open moves it.  Where either load's process memory is not told, the probe's check stands alone.
  flyx_memory_info mi{};
  std::string vram_note = "not measured";
  if (r.runtime != UINT64_MAX && api_->memory && bm_ && api_->memory(bm_, &mi) == 0 && mi.process) {
    const uint64_t vram = past(plus(mi.free, mi.process), r.runtime);
    vram_note = gb(vram) + " GPU memory free for plain decoding's load, the record's " + gb(r.vram_lo) + " to " +
                (r.vram_hi == UINT64_MAX ? std::string("any") : gb(r.vram_hi));
    if (vram < r.vram_lo || vram > r.vram_hi) return *why = vram_note, false;
  }
  // The cap now beside what the process held before this load opened: this load's own pins are not plain decoding's.
  uint64_t usage = 0, cap = 0;
  const bool known = host_pinned(&usage, &cap);
  const std::string cap_note = known ? cap ? gb(cap) : std::string("no cap") : std::string("a cap not known");
  const std::string pin_note = !r.pin_need ? std::string("page-locked memory: any")
                                           : "page-locked memory: " + cap_note + " the process may hold, " +
                                                 gb(plain_load.pinned_before) + " held before this load, the record's " +
                                                 gb(r.pin_need) + " beside it";
  if (known ? !pins_hold(r.pin_need, plain_load.pinned_before, cap) : r.pin_need != 0)
    return *why = pin_note, false;
  *why = vram_note + "; " + pin_note;
  return true;
}

void Engine::measure_link_rate() {
  if (link_rate_probed_ || !api_ || !api_->link_rate) return;
  link_rate_probed_ = true;
  const double t0 = os::now_ms();
  double measured = 0;
  if (api_->link_rate(&measured) == 0 && std::isfinite(measured) && measured > 0) {
    link_bytes_per_ms_ = measured;
    log::info("flyx: host-to-device link rate %.1f GB/s (measured in %.1f ms)", link_bytes_per_ms_ / 1e6,
              os::now_ms() - t0);
  } else {
    log::info("flyx: host-to-device link rate unavailable (%s, %.1f ms); falling back to %.1f GB/s",
              api_->last_error() ? api_->last_error() : "failed", os::now_ms() - t0,
              plan::kDefaultLinkBytesPerMs / 1e6);
  }
}

bool Engine::load_impl(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit,
                       bool warn_deprecated, PlainLoad& plain_load, std::optional<ExpertArithmetic>* expert_fit) {
  // Invalidate opt-in wall samples on every load attempt, retry, and reopen
  // so no sample from a previous backend open can survive.
  invalidate_new_planner_wall_quotes();
  // A model a failed load left open (its exits after the open: the session's bill, host memory, its size), which
  // load()'s retry without the joint fit comes back with: closed before this load opens another, else both would hold
  // the device and pinned memory, and this load's fit would count what the first holds.
  auto close_attempt = [&] {
    step4_clear_plan_cache();
    plan::free_plans(api_, &plans_);
    if (bm_) {
      invalidate_new_planner_wall_quotes();
      api_->close(bm_);
      bm_ = nullptr;
    }
    budget_ = plan::Budget{};
    ledger_.set_budget(0);
    host_ledger_.set_budget(0);
    host_pageable_budget_ = 0;
  };
  if (api_) close_attempt();
  borrow_.tainted = false;
  borrow_.isolated_reason.clear();
  borrow_.isolated.store(false, std::memory_order_release);
  opt_ = opt;
  // The sessions this load commits to (N = max(1, the limit)): every budget from here prices them (prefill_budgets, the
  // end of the unified load); a closed model's bills go with it.
  committed_sessions_.store(std::max(1, session_limit), std::memory_order_release);
  invalidate_session_bills();
  joint_lowered_ = false;
  link_bytes_per_ms_ = 0;
  link_rate_probed_ = false;
  strata_spent_ms_ = 0;  // one probe budget for the whole load, its retries and reopens included
  load_adjustments_.clear();
  unmerged_chunk_ = prefill_cap_ = 0;
  wide_prefill_ = {};
  qsa_auto_rounded_sink_ = 0;
  layer_major_widened_ = false;
  workspace_at_.clear();
  whole_session_at_.clear();
  active_draft_weights_.clear();
  apply_environment(&opt_);
  interfaces::VisionDeviceMode vdev = interfaces::VisionDeviceMode::kDisk;
  interfaces::VisionQuantMode vquant = interfaces::VisionQuantMode::kQ8;
  if (!interfaces::parse_vision_device(opt_.vision_device, &vdev, &opt_.vision_device, err)) return false;
  if (!interfaces::parse_vision_quant(opt_.vision_quant, &vquant, &opt_.vision_quant, err)) return false;
  if (opt_.vision_max_tokens < 0)
    return *err = "invalid --vision-max-tokens (must be >= 0)", false;
  if (!opt_.vision) opt_.mmproj_file.clear();
  plan::KvTiers tiers;
  if (!set_kv_method(opt_, &tiers, err)) return false;
  host_keep_profile_ = plan::HostKeepProfile{};
  host_keep_measured_.store(false);
  host_keep_session_pending_ = false;
  host_keep_profile_.exec_working_set = plan::sample_exec_working_set(os::host_memory());
  // The load's steps, for its report (verbose): file, tokenizer and chat, backend, model, open, plans, rounds, memory.
  double t[7] = {os::now_ms()};
  if (!file_.open(path, err, opt_.allow_path, opt_.shards)) return false;
  std::vector<std::string> later_drafters;  // the file's other recommended drafters (tried: the drafter loop below)
  const bool recommended = apply_recommended(file_.header(), &opt_, &later_drafters);
  const std::string first_drafter = opt_.drafter;  // the file's first recommended drafter, when it recommends one
  std::string listed = first_drafter;  // the list as the file gives it ("dflash2+mtp"), for the load's report
  for (const std::string& d : later_drafters) listed += "+" + d;
  const bool a_list = !later_drafters.empty();
  for (const std::string& f : opt_.drafter_files)
    if (!file_.add(f, err, opt_.allow_path, ModelFile::CompanionRole::Drafter)) return false;
  if (!opt_.lora_file.empty() && !file_.add(opt_.lora_file, err, opt_.allow_path, ModelFile::CompanionRole::Lora))
    return false;
  if (opt_.vision && !opt_.mmproj_file.empty())
    if (!file_.add(opt_.mmproj_file, err, opt_.allow_path, ModelFile::CompanionRole::Projector)) return false;
  {  // The files' identity for the backend's records of measurements: names, sizes and times, no weight read.  Every
     // file mapped (a split GGUF's shards, a drafter directory's) and the paths given (a directory's config.json).
    std::vector<std::string> files = file_.mapped_paths();
    files.push_back(path);
    files.insert(files.end(), opt_.drafter_files.begin(), opt_.drafter_files.end());
    if (!opt_.lora_file.empty()) files.push_back(opt_.lora_file);
    for (size_t i = 0, n = files.size(); i < n; ++i)
      if (std::error_code ec; std::filesystem::is_directory(os::to_path(files[i]), ec))
        files.push_back(files[i] + "/config.json");
    std::string id;
    for (const std::string& f : files) {
      std::error_code ec;
      const auto size = std::filesystem::file_size(os::to_path(f), ec);
      const auto time = std::filesystem::last_write_time(os::to_path(f), ec);
      id += f + "|" + std::to_string(ec ? 0 : uint64_t(size)) + "|" +
            std::to_string(ec ? 0 : int64_t(time.time_since_epoch().count())) + ";";
    }
    files_id_ = 1469598103934665603ull;  // FNV-1a
    for (const char c : id) files_id_ = (files_id_ ^ uint8_t(c)) * 1099511628211ull;
  }
  const auto* ple = interfaces::ple_table(file_);
  ReadAhead ahead;
  if (!ple) ahead.start(file_);
  t[1] = os::now_ms();
  if (!tok_.load(file_, err)) return false;
  // Chat: a file without a usable template still runs raw prompts; a template
  // the caller gave must work.
  std::string chat_err;
  if (!chat_.load(file_, opt_.chat_template, &chat_err, opt_.chat_native)) {
    if (!opt_.chat_template.empty()) return *err = chat_err, false;
    if (opt_.verbose) log::warn("flyx: no chat: %s", chat_err.c_str());
  }
  // What a spent thinking budget refuses, as the tokenizer has it: the vocabulary read once, here, so that preparing a
  // request (on the scheduler's thread) reads none of it.
  for (bool calls : {false, true}) {
    const interfaces::SpentBudget* rule = chat_.spent_budget(calls);
    thinking_refusals_[calls ? 1 : 0] =
        rule ? std::make_shared<const ThinkingBudget::Refusals>(
                   *rule, tok_.n_tokens(), [&tok = tok_](int32_t id) -> std::string_view { return tok.token_bytes(id); })
             : nullptr;
  }
  t[2] = os::now_ms();
  // The device first: the inputs NVFP4 weights take depend on it.
  if (!load_backend(err)) return false;
  t[3] = os::now_ms();

  const int initial_max_ctx = opt_.max_ctx;
  const std::string initial_backend_opts = opt_.backend_options;
  const std::string req_dw_raw = interfaces::backend_opt_get(initial_backend_opts, "draft_weights");
  interfaces::DraftWeightsMode req_dw = interfaces::DraftWeightsMode::kAuto;
  const bool req_dw_valid =
      req_dw_raw.empty() || interfaces::parse_draft_weights(req_dw_raw, &req_dw, nullptr, nullptr);
  // Strip valid draft_weights= from the opaque options string and pass it via typed flyx_open_options::draft_weights
  // (ABI 48); leave invalid values intact so the backend reports its normal option error.
  std::string clean_backend_opts =
      req_dw_valid ? interfaces::backend_opt_strip(initial_backend_opts, "draft_weights") : initial_backend_opts;
  interfaces::DraftWeightsMode cur_dw = req_dw;

  // Legacy backend keys take precedence over the typed request once. An elastic retry can then pass disk
  // without a stale vision=gpu overriding it at open.
  for (const char* key : {"vision", "vision_quant"}) {
    const std::string value = interfaces::backend_opt_get(clean_backend_opts, key);
    if (value.empty()) continue;
    if (std::string_view(key) == "vision") {
      if (!interfaces::parse_vision_device(value, &vdev, &opt_.vision_device, err)) return false;
    } else if (!interfaces::parse_vision_quant(value, &vquant, &opt_.vision_quant, err)) {
      return false;
    }
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, key);
  }

  for (const char* key : {"ple", "ple_hot_mb"}) {
    const auto value = interfaces::backend_opt_get(clean_backend_opts, key);
    if (value.empty()) continue;
    if (std::string_view(key) == "ple") {
      if (!interfaces::parse_ple_placement(value, &opt_.ple_placement, err)) return false;
    } else {
      int mib = 0;
      const char* end = value.data() + value.size();
      const auto parsed = std::from_chars(value.data(), end, mib);
      if (parsed.ec != std::errc{} || parsed.ptr != end || mib < 0) {
        *err = "ple_hot_mb requires a nonnegative integer MiB count";
        return false;
      }
      opt_.ple_hot_bytes = uint64_t(mib) << 20;
    }
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, key);
  }

  interfaces::ModelOptions mo;
  mo.drafter = opt_.drafter;
  mo.speculative = opt_.speculative;
  mo.vision = opt_.vision;
  mo.activations = opt_.activations;
  mo.fp4_inputs = device_.fp4_inputs != 0;
  model_ = interfaces::open_model(file_, mo, err);
  // A recommended drafter the file does not open with (a file packed elsewhere): the next, else none.
  for (size_t i = 0; !model_ && recommended && i <= later_drafters.size(); ++i) {
    log::warn("flyx: the model file's recommended drafter %s does not open: %s", mo.drafter.c_str(), err->c_str());
    mo.drafter = opt_.drafter = i < later_drafters.size() ? later_drafters[i] : "none";
    model_ = interfaces::open_model(file_, mo, err);
    if (model_ && i < later_drafters.size())
      later_drafters.erase(later_drafters.begin(), later_drafters.begin() + i + 1);
    else if (model_) later_drafters.clear();
  }
  if (!model_) return false;
  if (const char* note = model_->load_note()) log::info("flyx: %s", note);
  const bool requested_trees = opt_.draft_trees;
  if (opt_.vision && !opt_.mmproj_file.empty() && !model_->vision())
    return *err = "--mmproj " + opt_.mmproj_file + ": file is not a supported vision projector (mmproj)", false;
  if (const std::string modes = activations_summary(model_->desc()); !modes.empty())
    log::info("flyx: activations (prefill/decode): %s%s", modes.c_str(),
              device_.fp4_inputs == 0 && modes.find("NVFP4 bf16") != std::string::npos
                  ? " (no FP4 tensor cores on this GPU)"
                  : "");
  eos_ = file_.eos_ids();
  // The chat format's own reply ends beside the file's (harmony's <|return|> and <|call|>), the special tokens the
  // vocabulary holds for them: where the template loaded is that format's alone.
  for (const std::string& text : chat_.stop_tokens()) {
    const int32_t id = tok_.added_id(text);
    if (tok_.special(id) && std::find(eos_.begin(), eos_.end(), id) == eos_.end()) eos_.push_back(id);
  }
  model_max_new_ = file_.max_new_tokens();

  // Straight-line unified load: taken automatically for every model declaring a ModelTree / resource manifest
  // when the backend supports set_resource_plan + exact movable open (no FLYX_USE_NEW_PLANNER env var needed,
  // no legacy reopen ladder, no Track-A 25-curve startup probe). Explicit legacy scalar expert-cap / legacy
  // expert_profile / legacy CPU-pool flags stay on the legacy loader until PR B deletes the old path.
  const std::string opt_expert_profile = interfaces::backend_opt_get(clean_backend_opts, "expert_profile");
  const bool legacy_expert_override =
      opt_.gpu_experts >= 0 ||
      !interfaces::backend_opt_get(clean_backend_opts, "gpu_experts").empty() ||
      interfaces::backend_opt_get(clean_backend_opts, "expert_direct") == "0" ||
      interfaces::backend_opt_get(clean_backend_opts, "expert_path") == "cpu" ||
      (!opt_expert_profile.empty() && opt_expert_profile != "0");
  const bool bind_manifest_geometry = !plan::use_new_planner() && flyx_backend_has_resource_plan(api_) &&
                                      flyx_backend_has_exact_load(api_) && model_ && model_->model_tree() != nullptr;
  unified_manifest_load_ = bind_manifest_geometry && !legacy_expert_override;
  packed_experts_at_publish_ = false;
  if (!unified_manifest_load_ && interfaces::backend_opt_get(clean_backend_opts, "expert_pack") == "publish") {
    if (err) *err = "expert_pack=publish requires automatic resource planning and a model tree";
    return false;
  }
  load_kv_geometry_.clear();
  // First-principles unified load (ModelTree + CUDA metadata skeleton + single-pass Disk -> final slabs):
  // completely bypasses load_with_new_planner, MemoryTable, LayerRing, MappedExperts, and legacy reopen ladders.
  const bool use_unified_skeleton =
      unified_manifest_load_ && backend_name_ == "cuda" && !new_planner_speed_injected_ &&
      opt_.gpu_layers < 0 && interfaces::backend_opt_get(clean_backend_opts, "gpu_layers").empty() &&
      interfaces::backend_opt_get(clean_backend_opts, "expert_pack") != "legacy" &&
      interfaces::backend_opt_get(clean_backend_opts, "paged_skeleton") != "0";
  if (use_unified_skeleton) {
    return load_unified(tiers, mo, later_drafters, clean_backend_opts,
                        to_abi_vision_device(vdev), to_abi_vision_quant(vquant),
                        to_abi_draft_weights(cur_dw), session_limit, requested_trees, ahead.started(), err);
  }
  if (plan::use_new_planner() || unified_manifest_load_) {
    return load_with_new_planner(tiers, mo, later_drafters, clean_backend_opts,
                                 to_abi_vision_device(vdev), to_abi_vision_quant(vquant),
                                 to_abi_draft_weights(cur_dw), session_limit, requested_trees, ahead.started(),
                                 err);
  }

  const bool orig_has_vision = model_->vision() != nullptr;
  const std::string orig_drafters_str = model_drafters_str(*model_);
  const bool gpu_paged = os::gpu_memory_paged();
  const uint64_t vram_floor = device_.reserve_floor;
  if (opt_.vram_reserve >= 0 && uint64_t(opt_.vram_reserve) < vram_floor) {
    log::info("flyx: --vram-reserve %s clamped to backend floor %s",
              gb(uint64_t(opt_.vram_reserve)).c_str(), gb(vram_floor).c_str());
  }
  refit_vram_paid_ = 0;
  measure_vram_paid_ = 0;
  auto base_device_reserve = [&](uint64_t total_vram) {
    return plan::effective_device_reserve(total_vram, gpu_paged, opt_.vram_reserve, vram_floor);
  };
  auto device_reserve = [&](uint64_t total_vram) {
    const uint64_t base = base_device_reserve(total_vram);
    return base > refit_vram_paid_ ? base - refit_vram_paid_ : 0;
  };

  auto upsert_adj = [&](const std::string& kind, const std::string& from, const std::string& to,
                        const std::string& detail) {
    for (LoadAdjustment& a : load_adjustments_) {
      if (a.kind == kind) {
        a.to = to;
        a.detail = detail;
        return;
      }
    }
    load_adjustments_.push_back({kind, from, to, detail});
  };
  auto erase_adj = [&](const std::string& kind) {
    load_adjustments_.erase(
        std::remove_if(load_adjustments_.begin(), load_adjustments_.end(),
                       [&](const LoadAdjustment& a) { return a.kind == kind; }),
        load_adjustments_.end());
  };

  auto query_vram = [&](uint64_t* free_out, uint64_t* total_out) {
    *free_out = device_.mem_free;
    *total_out = device_.mem_total;
    flyx_device_stats ds{};
    if (device_stats(&ds) && ds.mem_total > 0) {
      *total_out = ds.mem_total;
      *free_out = ds.mem_total > ds.mem_used ? ds.mem_total - ds.mem_used : 0;
    }
  };

  int ple_placement = opt_.ple_placement;
  int auto_from = opt_.kv_gpu >= 0 && opt_.kv_ram != 0 ? opt_.kv_gpu : INT32_MAX;
  int resident_experts = opt_.gpu_experts, resident_layers = opt_.gpu_layers;
  int fit_dense_layers = 0;  // the target's layers the fit could stream (its estimate's dense_layers), once it ran
  for (auto [key, flag, cap] : {std::tuple{"gpu_experts", "--gpu-experts", &resident_experts},
                                std::tuple{"gpu_layers", "--gpu-layers", &resident_layers}}) {
    const auto value = interfaces::backend_opt_get(clean_backend_opts, key);
    if (value.empty()) continue;
    int parsed = 0;
    const auto result = std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || parsed < 0)
      return *err = std::string("invalid GPU residency cap: ") + key, false;
    if (warn_deprecated)
      log::warn("flyx: --backend-opt %s=%s is deprecated; use %s %s", key, value.c_str(), flag, value.c_str());
    if (*cap < 0) *cap = parsed;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, key);
  }
  // Engine policy options (--joint-fit, --plan-switch).  Deprecated --backend-opt spellings are accepted with a
  // warning when the engine option is unset and stripped before forwarding to the backend.
  auto resolve_policy = [&](const char* key, const char* flag, const std::string& field,
                            interfaces::EnginePolicyMode* mode_out) -> bool {
    interfaces::EnginePolicyMode mode = interfaces::EnginePolicyMode::kAuto;
    if (!field.empty() && !interfaces::parse_engine_policy(flag, field, &mode, nullptr, err)) return false;
    if (const auto legacy = interfaces::backend_opt_get(clean_backend_opts, key); !legacy.empty()) {
      interfaces::EnginePolicyMode legacy_mode = interfaces::EnginePolicyMode::kAuto;
      if (!interfaces::parse_engine_policy(key, legacy, &legacy_mode, nullptr, err)) return false;
      if (warn_deprecated)
        log::warn("flyx: --backend-opt %s=%s is deprecated; use %s %s", key, legacy.c_str(), flag, legacy.c_str());
      if (field.empty()) mode = legacy_mode;
      clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, key);
    }
    *mode_out = mode;
    return true;
  };
  interfaces::EnginePolicyMode joint_mode = interfaces::EnginePolicyMode::kAuto;
  interfaces::EnginePolicyMode switch_mode = interfaces::EnginePolicyMode::kAuto;
  if (!resolve_policy("joint_fit", "--joint-fit", opt_.joint_fit, &joint_mode)) return false;
  if (!resolve_policy("plan_switch", "--plan-switch", opt_.plan_switch, &switch_mode)) return false;
  const bool joint_on = joint_mode == interfaces::EnginePolicyMode::kOn;
  const bool plan_switch = switch_mode != interfaces::EnginePolicyMode::kOff;
  // cost_fit=on|off (a backend option, as joint_fit): where the opened load's cold experts run on the CPU path, whose
  // resident count no request boundary moves, the load takes the split and prompt pass rows a request of its context
  // runs fastest on, a short request's speed kept (core/plan/load_fit.h); one reopen at that split.  off (the default):
  // the elastic fit's.
  bool cost_fit_on = false;
  if (const auto mode = interfaces::backend_opt_get(clean_backend_opts, "cost_fit"); !mode.empty()) {
    if (mode == "on") cost_fit_on = true;
    else if (mode != "off") return *err = "invalid cost_fit: " + mode + " (on or off)", false;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "cost_fit");
  }
  // cost_fit_long=W (0 to 1): the cost fit's prior, the long request's weight against a chat's (plan::LoadFitGuard).
  double cost_long = plan::LoadFitGuard{}.long_weight;
  if (const auto w = interfaces::backend_opt_get(clean_backend_opts, "cost_fit_long"); !w.empty()) {
    char* end = nullptr;
    cost_long = std::strtod(w.c_str(), &end);
    if (!end || *end || !(cost_long >= 0 && cost_long <= 1))
      return *err = "invalid cost_fit_long: " + w + " (0 to 1)", false;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "cost_fit_long");
  }
  cost_rows_ = 0;
  // cost_switch=on|off (with cost_fit=on): the AUTO switch follows the split the cost fit chooses: each candidate's
  // where its session's exact K/V stops fitting the GPU (or earlier, where the load's measured attention reads the copy
  // faster), priced with it (exact attention below it, the copy past it: measure_attention), pinned (strata_from) for
  // the reopened load.  A drafter's load takes the switch plain decoding's would (the target alone, fitted first: one
  // switch, the same tokens).  off (the default): the switch the experts-first estimate freezes, as without the cost
  // fit (today's tokens).
  bool cost_switch_on = false;
  if (const auto mode = interfaces::backend_opt_get(clean_backend_opts, "cost_switch"); !mode.empty()) {
    if (mode == "on") cost_switch_on = true;
    else if (mode != "off") return *err = "invalid cost_switch: " + mode + " (on or off)", false;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "cost_switch");
  }
  const std::string req_qsa_stage = interfaces::backend_opt_get(clean_backend_opts, "qsa_stage");
  const bool qsa_stage_auto = req_qsa_stage.empty() || req_qsa_stage == "auto";
  const bool fit_experts = resident_experts < 0, fit_layers = resident_layers < 0;
  // The cold-expert path the backend picks for itself (expert_path auto, neither of the older expert_direct and
  // expert_hybrid given): beside a named drafter its pick must load (take_mapped_path, below).
  const bool cold_path_auto = [&] {
    const std::string path = interfaces::backend_opt_get(clean_backend_opts, "expert_path");
    return (path.empty() || path == "auto") && interfaces::backend_opt_get(clean_backend_opts, "expert_direct").empty() &&
           interfaces::backend_opt_get(clean_backend_opts, "expert_hybrid").empty();
  }();
  bool cold_path_mapped = false;  // the load gave auto's CPU path up for the GPU's bits, beside the named drafter
  // Plain decoding's cold-expert path ("mapped", "hybrid" or "cpu"), pinned beside a drafter at a split the caller
  // fixed where auto at the drafter's verify rows resolves another (the attempt loop's Gate 4 check); empty: none.
  std::string plain_cold_path_pin;
  tiers.pageable_host = backend_name_ == "cpu_ref" || device_.mem_total == 0;
  const os::HostMemory init_host = os::host_memory();
  pre_load_ram_available_ = init_host.available;
  host_keep_dir_ = os::strata_profile_dir();
  host_keep_cache_on_ = plan::host_keep_cache_enabled(host_keep_dir_, clean_backend_opts);
  host_keep_max_extra_ = init_host.host_total / 2;
  host_keep_session_pending_ = false;
  host_keep_cold_ = true;
  host_keep_alloc_extra_ = host_keep_alloc_ppm_ = 0;
  host_keep_measured_.store(false, std::memory_order_relaxed);
  host_keep_key_ = plan::host_keep_key(os::os_release(), os::gpu_driver_version(), opt_.backend, backend_build_,
                                       device_.name, init_host);
  if (host_keep_cache_on_) {
    if (const auto cached = plan::read_host_keep(host_keep_dir_, host_keep_key_, host_keep_max_extra_)) {
      const uint64_t exec_ws = host_keep_profile_.exec_working_set;
      host_keep_profile_ = *cached;
      host_keep_profile_.exec_working_set = exec_ws;
      host_keep_cold_ = false;
      if (opt_.verbose)
        log::info("flyx: host_keep profile loaded (%s extra, pin overhead %.2f%%, cgroup_kernel=%d)",
                  gb(host_keep_profile_.measured_extra).c_str(),
                  double(host_keep_profile_.pin_overhead_ppm) / 10000.0,
                  host_keep_profile_.cgroup_kernel_accounted ? 1 : 0);
    }
  }
  auto expected_round_rows = [&](const interfaces::Model& m) {
    return plan::expected_round_rows(m, opt_.speculative, opt_.width, opt_.adaptive);
  };
  auto make_open_options = [&](const interfaces::Model& for_model) {
    flyx_open_options oo{};
    oo.gpu_experts_plus_one = flyx_encode_cap(resident_experts);
    oo.gpu_layers_plus_one = flyx_encode_cap(resident_layers);
    oo.max_ctx = ple && opt_.ctx_max
                     ? (model_->trained_ctx() > 0 ? model_->trained_ctx() : kCtxMaxUnnamed)
                     : opt_.max_ctx;
    oo.verbose = opt_.verbose;
    oo.ple_placement = ple_placement;
    oo.ple_hot_bytes = opt_.ple_hot_bytes;
    const auto mem = os::host_memory();
    oo.ple_host_room =
        plan::ResidencyFitter::ple_host_room(mem, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
    oo.lock_auto_from = tiers.method == FLYX_KV_AUTO;
    oo.auto_from = auto_from;
    oo.kv_fp8 = opt_.kv == FLYX_KV_FP8 ? 1 : 0;
    oo.options = clean_backend_opts.c_str();
    oo.vision_device = to_abi_vision_device(vdev);
    oo.vision_quant = to_abi_vision_quant(vquant);
    oo.draft_weights = to_abi_draft_weights(cur_dw);
    const resources::CoreLedger& cores = resources::CoreLedger::process();
    oo.cpu_cap = cores.cap();
    oo.cpu_brand = cores.brand().c_str();
    oo.cpu_quota_milli = cores.quota_milli();
    oo.round_rows = expected_round_rows(for_model);
    return oo;
  };
  using Fitter = plan::ResidencyFitter;
  auto mapped_only_pinned = [&](const interfaces::Model& model, flyx_open_options opts, int all_layers,
                                uint64_t free, uint64_t total) {
    opts.gpu_layers_plus_one = flyx_encode_cap(all_layers);
    flyx_load_estimate est{};
    return api_->estimate_load(&model.desc(), &opts, free, total, &est) == 0 && Fitter::maps_experts(est)
               ? est.offload_pinned_bytes
               : UINT64_MAX;
  };
  auto offload_host = [&](const interfaces::Model& model, const flyx_load_estimate& est,
                          const flyx_open_options& opts, uint64_t free, uint64_t total, bool split_pools) {
    const int layers = opts.gpu_layers_plus_one ? int(opts.gpu_layers_plus_one - 1) : est.dense_layers;
    // A reopen needs the allocator split even when the current host ceilings happen to be equal.
    uint64_t mapped = UINT64_MAX;
    if (split_pools && Fitter::maps_experts(est) && layers < est.dense_layers)
      mapped = mapped_only_pinned(model, opts, est.dense_layers, free, total);
    return Fitter::classify_offload(est, {0, layers}, {0, est.dense_layers}, mapped);
  };
  struct WeightEstimate {
    uint64_t device;
    Fitter::OffloadHostBytes host;
  };

  // The joint fit's split for the target (core/plan/joint_fit.h), and the target's estimate there: plain decoding's
  // split, AUTO's switch and a drafter's start beside CPU experts.
  std::optional<int> joint_split;
  std::optional<flyx_load_estimate> joint_estimate;
  const int joint_ctx = opt_.ctx_max ? (model_->trained_ctx() > 0 ? model_->trained_ctx() : kCtxMaxUnnamed) : opt_.max_ctx;
  auto physical_host_rooms = [&] {
    const auto ram = os::host_memory();
    return plan::ResidencyFitter::host_rooms(ram, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
  };
  auto joint_routes = [&](const interfaces::Model& model, const flyx_open_options& opened, int rows,
                          plan::MemorySizeCalculator* shape) {
    if (!api_->estimate_cold_routes || shape->experts <= 0) return;
    std::vector<double> touched(size_t(shape->experts) + 1);
    const int n = api_->estimate_cold_routes(&model.desc(), &opened, rows, touched.data(), int(touched.size()));
    if (n != int(touched.size()) ||
        !std::all_of(touched.begin(), touched.end(), [](double v) { return std::isfinite(v) && v >= 0; }))
      return;
    shape->cold_rows.push_back(rows);
    shape->cold_touched.push_back(std::move(touched));
    if (opt_.verbose) log::info("flyx: joint fit: pricing %d-row decode from the persisted expert routes", rows);
  };
  // Of the splits `model`'s weights fit at (resident experts a layer, the other axis as asked), the one whose rounds of
  // `rows` rows move the fewest bytes over the link at the session's context, its K/V and low-bit copies placed beside
  // it as account() places them; nullopt where the model has no expert axis or no split fits.
  // Note: `rows` is the correlated routing count for the joint cost model; backend path selection prices `model`'s own
  // verify round width via make_open_options(model) so estimates match the open options.
  auto joint_fit_of = [&](const interfaces::Model& model, int rows, int method, int bits,
                          std::vector<plan::JointCandidate>* all, bool require_same_arithmetic = false)
      -> std::optional<std::pair<int, flyx_load_estimate>> {
    const uint64_t room = device_.mem_free - std::min(device_.mem_free, base_device_reserve(device_.mem_total));
    const auto oo = make_open_options(model);
    flyx_load_estimate whole{};
    if (api_->estimate_load(&model.desc(), &oo, device_.mem_free, device_.mem_total, &whole) != 0 ||
        whole.experts_per_layer <= 0 || !whole.target_kv_bytes_per_position)
      return std::nullopt;
    plan::MemorySizeCalculator shape = joint_shape(model, whole, method, bits, opt_.kv == FLYX_KV_FP8, clean_backend_opts);
    if (shape.moe_visits == 0 || shape.experts <= 0) return std::nullopt;  // no routed experts a round reads
    joint_routes(model, oo, rows, &shape);
    const auto host = physical_host_rooms();
    using FitEstimate = std::pair<flyx_load_estimate, plan::ResidencyFitter::HostRoom>;
    auto estimate_at = [&](int experts) -> std::optional<FitEstimate> {
      auto opts = make_open_options(model);
      opts.gpu_experts_plus_one = flyx_encode_cap(experts);  // every split asked by its count, whatever the load's now
      flyx_load_estimate est{};
      if (api_->estimate_load(&model.desc(), &opts, device_.mem_free, device_.mem_total, &est) != 0 ||
          (require_same_arithmetic && est.cpu_experts))
        return std::nullopt;
      const auto hb = offload_host(model, est, opts, device_.mem_free, device_.mem_total, host.pinned > host.pageable);
      if (!host.fits(hb.pool_pinned, hb.non_pool)) return std::nullopt;
      return FitEstimate{est, host.minus(hb.non_pool).minus_mapped(hb.pool_pinned)};
    };
    plan::JointRequest req;
    req.ctx = joint_ctx;
    req.rows = rows;
    req.room = room;
    if (opt_.kv_ram == 0) req.min_positions = joint_ctx;
    else req.max_positions = opt_.kv_gpu;
    req.max_device_copies = opt_.kv_copy_gpu;
    const auto best = plan::joint_fit(
        0, whole.experts_per_layer,
        [&](int n) -> std::optional<plan::JointCandidate> {
          const auto estimate = estimate_at(n);
          if (!estimate) return std::nullopt;
          const auto& [e, host_left] = *estimate;
          auto candidate = plan::joint_candidate(shape, req, n, {e.weights_bytes, e.min_runtime_bytes});
          if (!candidate.fits) return candidate;
          const auto bill = plan::joint_host_bill(shape, e, std::max(1, req.ctx), candidate);
          // Only mapped K/V data can reuse driver-pool pages. The scales, QSA and hosted copies use ordinary RAM.
          const uint64_t mapped = tiers.pageable_host ? 0 : bill.ordinary_mapped;
          candidate.fits = host_left.capped(opt_.kv_ram).fits(mapped, bill.ordinary - mapped + bill.qsa + bill.copies);
          return candidate;
        },
        all);
    if (!best) return std::nullopt;
    const auto est = estimate_at(best->experts);
    if (!est) return std::nullopt;
    return std::pair{best->experts, est->first};
  };
  // "N resident experts a layer (M fit): c copies on the GPU, h in host memory, D positions; a round's link bytes
  // at the three lengths, against the split with the most experts".
  auto joint_text = [&](const std::vector<plan::JointCandidate>& all, int chosen) {
    const plan::JointCandidate* most = nullptr;
    const plan::JointCandidate* at = nullptr;
    for (const auto& c : all) {
      if (c.fits && !most) most = &c;
      if (c.experts == chosen) at = &c;
    }
    if (!most || !at) return std::string();
    int lengths[3];
    plan::joint_lengths(joint_ctx, lengths);
    char s[512];
    std::snprintf(s, sizeof(s),
                  "%d resident experts a layer (%d fit): %d copies on the GPU, %d in host memory, %d positions; a "
                  "round's link bytes at %d / %d / %d tokens %.0f / %.0f / %.0f MB (at %d: %.0f / %.0f / %.0f MB)",
                  at->experts, most->experts, at->copies_gpu, at->copies_host, at->device_positions, lengths[0],
                  lengths[1], lengths[2], at->bytes[0] / 1e6, at->bytes[1] / 1e6, at->bytes[2] / 1e6, most->experts,
                  most->bytes[0] / 1e6, most->bytes[1] / 1e6, most->bytes[2] / 1e6);
    return std::string(s);
  };

  // Whether the target alone is fully resident under automatic fitting yet cannot fit full-GPU K/V beside its
  // automatic wide pass (and host K/V tiering is allowed): computed from the target alone so plain decoding and any
  // named drafter make identical pass-boundary choices (Gate 4), and unconstrained resident loads skip the probe.
  bool target_resident_auto = false;
  const auto& plain_probe_experts = plain_load.experts;
  // Resolve target arithmetic from the same text-only, drafter-free description as plain decoding.
  {
    std::unique_ptr<interfaces::Model> plain;
    if (model_->drafters() || model_->vision()) {
      interfaces::ModelOptions base = mo;
      base.drafter = "none";
      base.speculative = false;
      base.vision = false;
      plain = interfaces::open_model(file_, base, err);
      if (!plain) return false;
    }
    const auto& target = plain ? *plain : *model_;
    uint64_t weights = 0;
    for (int i = 0; i < target.desc().n_weights; ++i)
      if (const auto* w = target.desc().weights[i].t) weights += w->nbytes;
    constexpr uint64_t kRoomyBytes = 32000000000ull;  // free beside the text weights: roomy()
    roomy_ = device_.mem_free >= weights && device_.mem_free - weights >= kRoomyBytes;
    // The K/V's precision follows the free memory (binary16 only where roomy, else FP8): the plain-probe record's bounds.
    const bool kv_by_room = opt_.kv == FLYX_KV_DEFAULT && target.kv_fp8_by_default();
    if (opt_.kv == FLYX_KV_DEFAULT)
      opt_.kv = roomy() || !target.kv_fp8_by_default() ? FLYX_KV_16 : FLYX_KV_FP8;
    // The backend's wider automatic prefill passes for the target on this device (its estimate's wide_prefill_rows and
    // wide_prefill_free), from here on the load's: the target alone's, so plain decoding and every drafter's load
    // take one rule.
    if (api_->estimate_load) {
      const flyx_open_options oo = make_open_options(target);
      flyx_load_estimate est{};
      if (api_->estimate_load(&target.desc(), &oo, device_.mem_free, device_.mem_total, &est) == 0 &&
          est.wide_prefill_rows > 0)
        wide_prefill_ = {int(est.wide_prefill_rows), est.wide_prefill_free};
    }
    const int sink = first_qsa_sink(target.desc());
    const bool rounds =
        qsa_auto_rounding_sink(target.desc(), make_open_options(target), clean_backend_opts, joint_ctx) > 0;
    if (rounds) qsa_auto_rounded_sink_ = sink;
    const auto& desc = target.desc();
    const bool qsa_experts = sink > 0 && device_.mem_total > 0 &&
        std::any_of(desc.blocks, desc.blocks + desc.n_blocks, [](const auto& b) { return b.kind == FLYX_BLOCK_MOE; });
    if ((rounds || qsa_experts) && (model_->drafters() > 0 || (opt_.speculative && opt_.lookup))) {
      // Draft weights and lookup gather buffers can move the K/V boundary and the expert split independently.
      // A retry without joint fitting still uses plain decoding with the caller's joint-fit setting.
      if (!plain_load.probed) {
        EngineOptions target_options = opt;
        target_options.drafter = "none";
        target_options.drafter_files.clear();
        target_options.speculative = target_options.lookup = false;
        // The answer an earlier load of the same files, device, builds and options measured here, where this load's
        // free GPU and host memory are within the record's bounds (PlainProbeRecord).  Where the CPU does the cold
        // experts' arithmetic, plain decoding's split is the tokens' and the target loads alone as before.
        const std::string probe_dir = os::strata_profile_dir();
        if (interfaces::strata_cache_enabled(probe_dir, clean_backend_opts)) {
          plain_load.cache_dir = probe_dir;
          plain_load.cache_key =
              "flyx plain probe 3|files " + std::to_string(files_id_) + "|backend " +
              sanitize_key_field(backend_name_) + "|device " + sanitize_key_field(device_.name) + " " +
              std::to_string(device_.mem_total) + " sm " + std::to_string(device_.sm_major) + "." +
              std::to_string(device_.sm_minor) + " sms " + std::to_string(device_.sm_count) + "|driver " +
              sanitize_key_field(os::gpu_driver_version()) + "|abi " +
              std::to_string(api_ ? api_->abi_version : FLYX_BACKEND_ABI_VERSION) +
              "|build " + sanitize_key_field(backend_build_) + "|core " + sanitize_key_field(core_build_) +
              "|ram " + std::to_string(os::host_memory().total) + "|sessions " + std::to_string(session_limit) +
              "|load " + load_options_key(target_options) + "|opened " + sanitize_key_field(clean_backend_opts);
        }
        const uint64_t ram_now = os::host_memory().available;
        // The page-locked memory the process holds before this load opens and its cap (0: none): a record of a
        // rounded store holds where the cap leaves room for what plain decoding's load pins (PlainProbeRecord).
        uint64_t pinned_before = 0, pin_cap = 0;
        const bool pins_known = host_pinned(&pinned_before, &pin_cap);
        auto range = [](uint64_t lo, uint64_t hi) {
          return "from " + gb(lo) + (hi == UINT64_MAX ? std::string(" up") : " to " + gb(hi));
        };
        auto pins = [&](uint64_t need) {
          if (!need) return std::string("any");
          return gb(need) + " beside " + gb(pinned_before) + " held, of " +
                 (pins_known ? pin_cap ? gb(pin_cap) : std::string("no cap") : std::string("a cap not known"));
        };
        std::optional<PlainProbeRecord> kept;
        if (!plain_load.no_cache) kept = read_plain_probe(plain_load.cache_dir, plain_load.cache_key);
        const bool pins_fit =
            kept && (pins_known ? pins_hold(kept->pin_need, pinned_before, pin_cap) : kept->pin_need == 0);
        if (kept && !kept->cpu_arithmetic && kept->holds(device_.mem_free, ram_now) && pins_fit) {
          plain_load.rounded_qsa = kept->rounded_qsa;
          if (kept->experts >= 0) plain_load.experts = ExpertArithmetic{kept->experts, kept->cpu_arithmetic};
          plain_load.probed = plain_load.cached = true;
          plain_load.bounds = {kept->vram_lo, kept->vram_hi, kept->ram_lo, kept->ram_hi, kept->pin_need, kept->runtime};
          plain_load.pinned_before = pinned_before;
          if (opt_.verbose)
            log::info("flyx: plain decoding's load from this machine's record (%s, QSA K/V %s; %s GPU memory free, "
                      "the record's %s; %s host memory free, the record's %s; page-locked: %s): the target is not "
                      "loaded alone first",
                      kept->experts >= 0 ? (std::to_string(kept->experts) + " resident experts a layer").c_str()
                                         : "its experts",
                      kept->rounded_qsa ? "rounded in host memory" : "exact", gb(device_.mem_free).c_str(),
                      range(kept->vram_lo, kept->vram_hi).c_str(), gb(ram_now).c_str(),
                      range(kept->ram_lo, kept->ram_hi).c_str(), pins(kept->pin_need).c_str());
        } else {
          if (kept && opt_.verbose)
            log::info("flyx: this machine's record of plain decoding's load does not hold here (%s; %s GPU memory free, "
                      "the record's %s; %s host memory free, the record's %s; page-locked: %s): the target loads alone "
                      "first",
                      kept->cpu_arithmetic ? "the CPU's arithmetic"
                      : pins_fit           ? "free memory past its bounds"
                                           : "page-locked memory short of what it pins",
                      gb(device_.mem_free).c_str(), range(kept->vram_lo, kept->vram_hi).c_str(), gb(ram_now).c_str(),
                      range(kept->ram_lo, kept->ram_hi).c_str(), pins(kept->pin_need).c_str());
          Engine target_engine;
          if (!target_engine.load_with_expert_fit(path, target_options, err, session_limit, &plain_load.experts))
            return false;
          plain_load.rounded_qsa = target_engine.qsa_rounds(target_engine.kv_layout());
          plain_load.probed = true;
          PlainProbeRecord r;
          r.rounded_qsa = plain_load.rounded_qsa;
          r.experts = plain_load.experts ? plain_load.experts->experts : -1;
          r.cpu_arithmetic = plain_load.experts && plain_load.experts->cpu_arithmetic;
          const MemoryBounds bounds = target_engine.plain_probe_bounds(ram_now, session_limit, pinned_before);
          r.vram_lo = bounds.vram_lo;
          r.vram_hi = bounds.vram_hi;
          r.ram_lo = bounds.ram_lo;
          r.ram_hi = bounds.ram_hi;
          r.pin_need = bounds.pin_need;
          r.runtime = bounds.runtime;
          // Where the caller leaves the K/V's precision to the free memory (roomy: binary16, else FP8, whose store never
          // rounds), the key holds the caller's choice, not the precision: the record holds on the side of the
          // threshold it was measured on.
          if (kv_by_room) {
            const uint64_t roomy_from = weights > UINT64_MAX - kRoomyBytes ? UINT64_MAX : weights + kRoomyBytes;
            if (target_engine.roomy())
              r.vram_lo = std::max(r.vram_lo, roomy_from);
            else
              r.vram_hi = std::min(r.vram_hi, roomy_from - 1);
          }
          plain_load.record = plain_probe_text(plain_load.cache_key, r);
          if (opt_.verbose)
            log::info("flyx: plain decoding's load recorded (%s, QSA K/V %s, the %s arithmetic): it holds at GPU memory "
                      "free %s, host memory free %s and page-locked memory %s",
                      r.experts >= 0 ? (std::to_string(r.experts) + " resident experts a layer").c_str() : "its experts",
                      r.rounded_qsa ? "rounded in host memory" : "exact", r.cpu_arithmetic ? "CPU's" : "GPU's",
                      range(r.vram_lo, r.vram_hi).c_str(), range(r.ram_lo, r.ram_hi).c_str(),
                      (r.pin_need ? gb(r.pin_need) + " beside what the process held before it" : std::string("of any cap"))
                          .c_str());
        }
      }
      if (rounds) {
        const bool rounded = plain_load.rounded_qsa;
        const char* const key = rounded ? "qsa_host" : "qsa_host_store";
        clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, key);
        if (!clean_backend_opts.empty()) clean_backend_opts += ',';
        clean_backend_opts += rounded ? "qsa_host=1" : "qsa_host_store=exact";
        qsa_auto_rounded_sink_ = 0;
      }
    }
    if (target.file_drafts_trees() && tiers.method == FLYX_KV_AUTO) tiers.method = FLYX_KV_READ_ALL;
    // The target's joint split: plain decoding's rows, the target's weights (an explicit --gpu-experts keeps its own).
    if (joint_on && opt_.elastic_load && fit_experts && api_->estimate_load && device_.mem_total) {
      std::vector<plan::JointCandidate> all;
      if (const auto j = joint_fit_of(target, 1, tiers.method, tiers.method_arg, &all)) {
        joint_split = j->first;
        joint_estimate = j->second;
        if (opt_.verbose) log::info("flyx: joint fit for the target: %s", joint_text(all, j->first).c_str());
      }
    }
    if (tiers.method == FLYX_KV_AUTO) {
      tiers.allow_auto_exact = false;
      // The open's switch, every layout's until the load freezes one (plan::freeze_auto_switch): the exact target
      // K/V that fits beside the plain weights and runtime, as the estimate before ABI 60 counted it (its sliding
      // windows' K/V a position too).  account() places the session with it; the backend's advice for the placement
      // it then has is no later.  An explicit GPU cap or strata_from selects its own switch.  Of the target alone,
      // never a drafter's.
      if (opt_.kv_gpu < 0 && opt_.kv_ram != 0 && api_->estimate_load && device_.mem_total) {
        const auto oo = make_open_options(target);
        flyx_load_estimate base{};
        if (api_->estimate_load(&target.desc(), &oo, device_.mem_free, device_.mem_total, &base) == 0 &&
            base.target_kv_bytes_per_position) {
          // An elastic load fits its weights first: where every weight resident leaves no room, the room is the one
          // the target's own fit leaves (its split, as plain decoding's load fits it), not none: priced at every weight
          // resident, an offloaded model's switch would be 0 and every context read through the copy.
          const uint64_t device_room =
              device_.mem_free - std::min(device_.mem_free, base_device_reserve(device_.mem_total));
          if (joint_estimate) {
            base = *joint_estimate;  // the room the target's joint split leaves
          } else if (opt_.elastic_load && (fit_experts || fit_layers) &&
                     (base.min_runtime_bytes > device_room || base.weights_bytes > device_room - base.min_runtime_bytes)) {
            using Caps = plan::ResidencyFitter::Caps;
            const Caps limits{fit_experts ? base.experts_per_layer : 0, fit_layers ? base.dense_layers : 0};
            const Caps before{resident_experts < 0 ? base.experts_per_layer : resident_experts,
                              resident_layers < 0 ? base.dense_layers : resident_layers};
            auto at = [&](Caps trial) -> std::optional<flyx_load_estimate> {
              auto opts = make_open_options(target);
              if (trial[0] != before[0]) opts.gpu_experts_plus_one = flyx_encode_cap(trial[0]);
              if (trial[1] != before[1]) opts.gpu_layers_plus_one = flyx_encode_cap(trial[1]);
              flyx_load_estimate est{};
              if (api_->estimate_load(&target.desc(), &opts, device_.mem_free, device_.mem_total, &est) != 0 ||
                  est.min_runtime_bytes > device_room || est.weights_bytes > device_room - est.min_runtime_bytes)
                return std::nullopt;
              return est;
            };
            auto host_room = [&] {
              const auto ram = os::host_memory();
              return plan::ResidencyFitter::host_rooms(ram, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
            };
            auto mapped_pinned = [&](int experts) -> uint64_t {
              auto opts = make_open_options(target);
              opts.gpu_experts_plus_one = flyx_encode_cap(experts);
              return mapped_only_pinned(target, opts, base.dense_layers, device_.mem_free, device_.mem_total);
            };
            plan::ResidencyFitter target_fit;
            if (const auto cap = target_fit.fit_weights(before, limits, false, at, host_room, [] {}, mapped_pinned))
              if (const auto fitted = at(*cap)) base = *fitted;
          }
          auto_from = plan::auto_kv_switch(base, device_room);
        }
      }
    }
    if (opt_.elastic_load && !opt_.prefill_chunk && opt_.kv_ram != 0 && api_->estimate_load &&
        device_.mem_total > 0 && device_.mem_free > 0) {
      auto oo = make_open_options(target);
      oo.max_ctx = joint_ctx;
      flyx_load_estimate t{};
      if (api_->estimate_load(&target.desc(), &oo, device_.mem_free, device_.mem_total, &t) == 0 &&
          t.session_bytes > 0 && !t.cpu_experts && !t.offload_pinned_bytes && !t.offload_pageable_bytes &&
          (fit_experts || t.experts_per_layer == 0) && (fit_layers || t.dense_layers == 0) &&
          t.target_kv_bytes_per_position > 0) {
        const int max_rows = max_auto_prefill_rows();
        const int min_pf = std::min(kElasticMinPrefill, max_rows);
        const int t_wide =
            prefill_chunk_for(device_.mem_free - std::min(device_.mem_free, t.weights_bytes), wide_prefill_, max_rows);
        if (min_pf < std::min(t_wide, joint_ctx)) {
          auto target_rt = [&](int rows) -> uint64_t {
            const int64_t sess =
                std::max<int64_t>(0, int64_t(t.session_bytes) + int64_t(rows - 256) * int64_t(t.session_row_bytes));
            return uint64_t(sess) + t.prefill_fixed_bytes + uint64_t(std::max(rows, 0)) * t.prefill_row_bytes;
          };
          const uint64_t t_room = device_.mem_free - std::min(device_.mem_free, base_device_reserve(device_.mem_total));
          const uint64_t t_rt_min = target_rt(min_pf);
          const uint64_t t_rt_wide = target_rt(t_wide);
          if (t_rt_min <= t_room && t.weights_bytes <= t_room - t_rt_min) {
            const int want_kv_pos = opt_.kv_gpu >= 0 ? std::min(joint_ctx, opt_.kv_gpu) : std::max(0, joint_ctx);
            const uint64_t avail_at_wide =
                (t_rt_wide <= t_room && t.weights_bytes <= t_room - t_rt_wide) ? (t_room - t_rt_wide - t.weights_bytes)
                                                                               : 0;
            const uint64_t want_sessions = session_limit > 0 ? uint64_t(session_limit) : 1ull;
            const uint64_t per_sess_avail = avail_at_wide / want_sessions;
            target_resident_auto =
                want_kv_pos > 0 && uint64_t(want_kv_pos) > per_sess_avail / t.target_kv_bytes_per_position;
          }
        }
      }
    }
  }
  const std::string base_backend_opts = clean_backend_opts;

  // The load's estimates, at the context the load fits its weights beside (joint_ctx; shortened under --ctx max where
  // even minimum GPU weights do not hold joint_ctx and whole weights do not fit on the GPU).
  int fit_ctx = joint_ctx;
  auto estimate_options = [&](const interfaces::Model& for_model) {
    flyx_open_options oo = make_open_options(for_model);
    oo.max_ctx = fit_ctx;
    return oo;
  };
  auto query_estimate = [&](uint64_t free_vram, uint64_t total_vram, flyx_load_estimate* out) -> bool {
    *out = {};
    if (!api_->estimate_load) return false;
    const flyx_open_options oo = estimate_options(*model_);
    return api_->estimate_load(&model_->desc(), &oo, free_vram, total_vram, out) == 0;
  };

  if (orig_has_vision && vdev == interfaces::VisionDeviceMode::kAuto) {
    uint64_t free_vram = 0, total_vram = 0;
    query_vram(&free_vram, &total_vram);
    flyx_load_estimate est{};
    if (query_estimate(free_vram, total_vram, &est)) {
      if (est.vision_device == FLYX_VISION_DEV_GPU) {
        vdev = interfaces::VisionDeviceMode::kGpu;
        opt_.vision_device = "gpu";
      } else if (est.vision_device == FLYX_VISION_DEV_DISK) {
        vdev = interfaces::VisionDeviceMode::kDisk;
        opt_.vision_device = "disk";
      }
    }
  }

  // A drafter the caller named explicitly is never skipped: a load that cannot keep it
  // fails, as one without elastic loading does.  auto and all leave the drafters to the load.
  interfaces::DrafterMode asked_drafter = interfaces::DrafterMode::kAuto;
  // Not once the file's recommended drafters all failed to load and the load went on without one.
  bool drafter_named = interfaces::parse_drafter_mode(opt_.drafter, &asked_drafter) &&
                             asked_drafter != interfaces::DrafterMode::kAuto &&
                             asked_drafter != interfaces::DrafterMode::kAll &&
                             asked_drafter != interfaces::DrafterMode::kNone;
  // The model's own MTP drafter, the load's choice, beside routed experts the fit may move off the GPU: fitted as one
  // the caller names (the split sheds experts for it, its prompt passes kept, the cold-expert path its tokens need)
  // instead of dropped before an expert moves (step_down's step 4).  Only where no split holds it does it go, as the
  // last drafter of a file's list does (next_or_longest: none, reported as skipped).  Whether it then pays is the
  // speculation chooser's call each round (width 0 drafts nothing).  Forced MTP measured that way on Qwen4-35B-A3B
  // UD-IQ4_XS on a 16 GB card: 169 tok/s against 164 for plain decoding with every freed expert (PR #175).
  const bool mtp_kept = !drafter_named && !recommended && opt_.elastic_load && opt_.speculative && fit_experts &&
                        asked_drafter != interfaces::DrafterMode::kNone && model_->drafters() == 1 &&
                        std::string_view(model_->drafter_name(0)) == "mtp" && expert_plane_stride(*model_) > 0;
  if (mtp_kept) {
    drafter_named = true;
    listed = model_->drafter_name(0);
  }

  // What a split's load takes beside its weights, by the load estimate: the session at the context (its buffers follow
  // the passes' rows) and the shared prefill buffers the backend sizes on the model's shapes
  // (flyx_load_estimate::session_bytes, ABI 63), at the rows
  // the fit prices: the caller's passes, the automatic ones a named drafter keeps, else the least (kElasticMinPrefill:
  // the split is priced at the least passes, which wider ones then widen from by the room left, widen_prefill); where
  // the backend sizes none, its min_runtime_bytes.
  auto fit_rows = [&](const flyx_load_estimate& e, uint64_t free) {
    if (opt_.prefill_chunk > 0) return opt_.prefill_chunk;
    const int max_rows = max_auto_prefill_rows();
    return drafter_named && !target_resident_auto
               ? prefill_chunk_for(free - std::min(free, e.weights_bytes), wide_prefill_, max_rows)
               : std::min(kElasticMinPrefill, max_rows);
  };
  // What a session takes past the estimate's, measured on an open of this load (the round graphs' room, which only
  // the plans lowered size: 17-29 MB on an RTX 5070 Ti, Inkling-2-Mini NVFP4 to Qwen3.8-27B), once measured.
  uint64_t session_extra = 0;
  bool extra_measured = false;  // an open of this load measured it (the fit again at most once for it)
  bool refitted = false;        // the fit ran again for it (what the cache keeps for the next load)
  uint64_t room_kept = 0;        // measured on an open whose context was traded: kept for the next load alone
  std::optional<uint64_t> room_cached;  // what the cache gave this load
  std::optional<uint64_t> room_final;   // measured on the open the load kept (before widen_prefill)
  uint64_t room_final_deadband = 0;     // backend-reported allocator granularity jitter bound (2 * mi.granularity)
  std::string room_key;          // the cache's key for this load's session room (dense loads only), "" without one
  std::vector<std::pair<std::string, uint64_t>> pending_room_writes;  // records measured under earlier drafters
  const std::string strata_dir = os::strata_profile_dir();
  const std::string room_dir =
      interfaces::strata_cache_enabled(strata_dir, clean_backend_opts) ? strata_dir : std::string();
  plan::PassCompute pass_compute;
  std::string pass_compute_key;
  bool pass_compute_measured = false;
  bool pass_compute_loaded_from_disk = false;
  int compute_least = 0, compute_wide = 0;
  bool price_widths_ran = false;
  struct WidthPricingInput {
    flyx_load_estimate estimate;
    uint64_t free, total;
    int experts, cut_from;
    std::string options;
  };
  std::optional<WidthPricingInput> width_pricing_input;
  // The estimate's session beside passes of `rows` rows (0 where the backend sizes none): with the expert gather
  // buffers for the widest round this load lowers (ABI 64: prompt lookup's widest and a drafter's verify FLYX_MAX_ROWS
  // rows; plain decoding's rounds one), and what an open measured past it.
  auto session_at = [&](const flyx_load_estimate& e, int rows) -> int64_t {
    if (!e.session_bytes) return 0;
    const bool wide_rounds = opt_.speculative && (opt_.lookup || model_->drafters() > 0);
    const int64_t gather = int64_t(wide_rounds ? FLYX_MAX_ROWS : 1) * int64_t(e.gather_row_bytes);
    return std::max<int64_t>(0, int64_t(e.session_bytes) + int64_t(rows - 256) * int64_t(e.session_row_bytes)) +
           gather;
  };
  auto runtime_at = [&](const flyx_load_estimate& e, int rows) -> uint64_t {
    if (!e.session_bytes) return e.min_runtime_bytes;
    return uint64_t(session_at(e, rows)) + session_extra + e.prefill_fixed_bytes +
           uint64_t(std::max(rows, 0)) * e.prefill_row_bytes;
  };
  // The cache record value to persist for the current room_key, if any.  A refit or context trade keeps the largest
  // measure; a cached record without refit raises immediately, and lowers whenever the drop exceeds the backend's
  // allocator granularity deadband (2 * mi.granularity: absorbs arena/piece rounding jitter across adjacent splits
  // without trapping stale excess values).
  auto compute_room_write = [&]() -> std::optional<uint64_t> {
    if (room_key.empty()) return std::nullopt;
    const bool fitted_again = refitted || room_kept > session_extra;
    if (fitted_again) return std::max({session_extra, room_kept, room_final.value_or(0)});
    if (room_cached && room_final && *room_final != *room_cached) {
      const bool raise = *room_final > *room_cached;
      const bool lower = *room_cached > *room_final && (*room_cached - *room_final) > room_final_deadband;
      if (raise || lower) return *room_final;
    }
    return std::nullopt;
  };
  auto save_pending_room = [&] {
    if (const auto keep = compute_room_write()) {
      for (auto& [k, v] : pending_room_writes) {
        if (k == room_key) {
          v = *keep;
          return;
        }
      }
      pending_room_writes.emplace_back(room_key, *keep);
    }
  };
  // Caller residency caps kept across drafter transitions (restart_fit) and canonical room_key queries.
  const int caps_experts = resident_experts, caps_layers = resident_layers;
  // A dense load (no expert to move in place) takes the session's room past the estimate from the cache, where an
  // earlier load of this configuration reopened for it; a key that does not match, or a file that does not read, leaves
  // it to be measured as before.  Re-run whenever the active drafter changes so each drafter keeps its own record,
  // querying estimate_load at caller caps so the key is canonical across drafter transitions.
  auto init_room_cache = [&] {
    session_extra = 0;
    extra_measured = false;
    refitted = false;
    room_kept = 0;
    room_cached.reset();
    room_final.reset();
    room_final_deadband = 0;
    room_key.clear();
    if (!opt_.elastic_load || !fit_layers || !api_->estimate_load || room_dir.empty()) return;
    flyx_open_options oo = estimate_options(*model_);
    oo.gpu_experts_plus_one = flyx_encode_cap(caps_experts);
    oo.gpu_layers_plus_one = flyx_encode_cap(caps_layers);
    flyx_load_estimate e{};
    if (api_->estimate_load(&model_->desc(), &oo, device_.mem_free, device_.mem_total, &e) != 0 || !e.session_bytes ||
        e.experts_per_layer != 0)
      return;
    room_key = "flyx session room 1|files " + std::to_string(files_id_) + "|device " + device_.name + " " +
               std::to_string(device_.mem_total) + " sm " + std::to_string(device_.sm_major) + "." +
               std::to_string(device_.sm_minor) + "|abi " +
               std::to_string(api_ ? api_->abi_version : FLYX_BACKEND_ABI_VERSION) + "|build " +
               backend_build_ + "|ctx " +
               std::to_string(joint_ctx) + "|kv " + std::to_string(opt_.kv) + " " + std::to_string(tiers.method) +
               ":" + std::to_string(tiers.method_arg) + "|rounds " +
               (opt_.speculative && opt_.lookup ? "lookup " : "") + opt_.drafter + "|options " + clean_backend_opts +
               "|estimate " + std::to_string(e.session_bytes) + " " + std::to_string(e.session_row_bytes) + " " +
               std::to_string(e.gather_row_bytes);
    for (const auto& [k, v] : pending_room_writes) {
      if (k == room_key) {
        session_extra = v;
        room_cached = v;
        extra_measured = true;
        return;
      }
    }
    if (const auto cached = read_session_room(room_dir, room_key)) {
      session_extra = *cached;
      room_cached = *cached;
      log::info("flyx: a session takes %s more GPU memory than the load's estimate, from the cache of an earlier "
                "load of this configuration (%s)", gb(session_extra).c_str(), room_dir.c_str());
    }
  };
  std::function<void()> refresh_cost_for_drafter;
  auto on_drafter_changed = [&] {
    save_pending_room();
    init_room_cache();
    pass_compute.points.clear();
    pass_compute_key.clear();
    pass_compute_measured = false;
    pass_compute_loaded_from_disk = false;
    if (refresh_cost_for_drafter) refresh_cost_for_drafter();
  };

  // Ordered VRAM degradation ladder (each step preserves identical target output tokens):
  //   1) vision_device: gpu -> disk (frees 100% vision VRAM while keeping multimodal)
  //   2) draft_weights -> nvfp4 (when backend estimates meaningful VRAM savings >= 128 MiB and >= 10%)
  //   3) try the least expensive single-drafter alternative offered by the model
  //   4) drop remaining neural drafters, keeping zero-VRAM prompt lookup (or plain decoding if lookup is off)
  // Steps 3 and 4 only for drafters the load chose (drafter_named: none; a kept MTP counts as named, mtp_kept).
  std::set<std::string> drafters_left;  // the drafters step_down left, as model_->drafter() names them
  auto step_down = [&](bool comfort_only, const flyx_load_estimate* est, uint64_t free_vram, uint64_t total_vram) -> bool {
    if (!comfort_only && orig_has_vision && vdev == interfaces::VisionDeviceMode::kGpu) {
      vdev = interfaces::VisionDeviceMode::kDisk;
      opt_.vision_device = "disk";
      upsert_adj("vision_device", "gpu", "disk", "Vision encoder moved from GPU to disk (0 VRAM; multimodal kept)");
      return true;
    }
    if (req_dw_valid && cur_dw != interfaces::DraftWeightsMode::kNvfp4 && est && meaningful_draft_savings(*est) &&
        (!comfort_only || req_dw == interfaces::DraftWeightsMode::kAuto)) {
      cur_dw = interfaces::DraftWeightsMode::kNvfp4;
      upsert_adj("draft_weights", interfaces::draft_weights_name(req_dw), "nvfp4", nvfp4_adjustment(*model_));
      return true;
    }
    if (comfort_only || drafter_named) return false;
    // Price the model's single-drafter alternatives before giving up speculation: none the load already left (a
    // fallback's own fallbacks may name the drafters it replaced).
    drafters_left.insert(model_->drafter());
    std::unique_ptr<interfaces::Model> best;
    uint64_t best_bytes = UINT64_MAX;
    for (const auto& mode : model_->drafter_fallbacks()) {
      interfaces::ModelOptions subset = mo;
      subset.drafter = mode;
      std::string why;
      auto candidate = interfaces::open_model(file_, subset, &why);
      if (!candidate || drafters_left.count(candidate->drafter())) continue;
      flyx_load_estimate estimate{};
      auto oo = make_open_options(*candidate);
      if (req_dw == interfaces::DraftWeightsMode::kAuto) oo.draft_weights = FLYX_DRAFT_WEIGHTS_AUTO;
      uint64_t bytes = UINT64_MAX;
      if (api_->estimate_load &&
          api_->estimate_load(&candidate->desc(), &oo, free_vram, total_vram, &estimate) == 0)
        bytes = estimate.weights_bytes;
      if (!best || bytes < best_bytes) {
        best = std::move(candidate);
        best_bytes = bytes;
      }
    }
    if (best) {
      std::string skipped;
      for (int d = 0; d < model_->drafters(); ++d)
        if (std::string_view(model_->drafter_name(d)) != best->drafter_name(0))
          skipped += (skipped.empty() ? "" : "+") + std::string(model_->drafter_title(d));
      model_ = std::move(best);
      opt_.drafter = model_->drafter_name(0);
      if (req_dw == interfaces::DraftWeightsMode::kAuto) {
        erase_adj("draft_weights");
        cur_dw = req_dw;
      } else if (cur_dw == interfaces::DraftWeightsMode::kNvfp4) {
        upsert_adj("draft_weights", interfaces::draft_weights_name(req_dw), "nvfp4", nvfp4_adjustment(*model_));
      }
      upsert_adj("drafter", orig_drafters_str, opt_.drafter,
                 skipped + " drafter skipped due to tight VRAM; running with " + model_->drafter_title(0));
      on_drafter_changed();
      return true;
    }
    if (model_->drafters() > 0) {
      interfaces::ModelOptions mo_none = mo;
      mo_none.drafter = "none";
      std::string none_err;
      if (auto plain_model = interfaces::open_model(file_, mo_none, &none_err)) {
        opt_.drafter = "none";
        model_ = std::move(plain_model);
        erase_adj("draft_weights");
        cur_dw = req_dw;
        const bool lookup_active = opt_.lookup && opt_.speculative;
        const std::string detail = "Speculative drafter (" + orig_drafters_str +
                                   ") skipped due to tight VRAM; " +
                                   (lookup_active ? "running with prompt lookup" : "running plain decoding");
        upsert_adj("drafter", orig_drafters_str, "none", detail);
        on_drafter_changed();
        return true;
      }
    }
    return false;
  };

  // Past every other step, prefill passes of fewer rows (an automatic size only), down to kElasticMinPrefill: a
  // session's buffers are sized by them as the passes' own are, and a round's graphs are sized on such a session.
  // A prompt goes slower; its rows give a longer pass's bits but in a last pass of 16 rows or fewer, which computes
  // as a round (numerics.md: K).  So not beside a drafter the caller named: plain decoding, fitting with longer
  // passes, would give such a prompt other tokens, and a drafter never changes them (AGENTS.md rule 4); that load
  // fails with the reason, as one that cannot keep the drafter does.
  // Once plain decoding's split has failed beside a named drafter, the load still fails, but first finds the splits to
  // name: the one plain decoding loads at (the target alone, through the usual retries: Probe::plain) and then, from
  // there, the drafter's own (Probe::drafter), which both fit (--gpu-experts N).
  enum class Probe { none, plain, drafter };
  Probe probe = Probe::none;
  bool probe_split = false;  // probe == Probe::drafter: fit_weights may leave plain decoding's split
  int plain_loaded = -1;     // the split plain decoding loaded at (-1: every expert)
  bool plain_loaded_cpu = false;  // and whether that load left its cold experts to the CPU's arithmetic
  std::unique_ptr<interfaces::Model> drafter_model;  // the model with its drafter, while the target loads alone
  struct ProbeState {
    int resident_layers, prefill_cap, ple_placement;
    interfaces::VisionDeviceMode vdev;
    std::string vision_device;
    std::vector<LoadAdjustment> adjustments;
  };
  std::optional<ProbeState> before_probe;
  // cost_switch beside a drafter (below): the model with its drafter while the target fits alone, and the fit's state
  // the drafter's load starts from.
  struct CostProbeState {
    int resident_experts, resident_layers, prefill_cap, ple_placement;
    interfaces::VisionDeviceMode vdev;
    std::string vision_device;
    std::vector<LoadAdjustment> adjustments;
  };
  std::unique_ptr<interfaces::Model> cost_drafted;
  std::optional<CostProbeState> cost_before;
  std::string cost_key;           // plain decoding's cost fit record (cost_switch): its key, "" where none is kept
  std::string cost_key_own;       // ... a drafter's or prompt lookup's own load's (its split and passes at that switch)
  bool cost_from_record = false;  // the load took its decision from the record: no fit, no check
  bool cost_own_hit = false;      // ... its own (a drafter's or prompt lookup's) decision
  int target_switch = -1;  // the switch pinned for every attempt (strata_from): plain decoding's, recorded or fitted
  bool kept_for_drafter = false;
  // The passes' rows before the ladder first shortened them (a cut priced for resident weights: at most
  // kAutoMaxPrefillRows, the widest it restores; 0: not shortened).
  int passes_before_cut = 0;
  bool priced_cut = false;    // prefill_cap_ came from resident_auto pricing (spare room may still widen to 4,096)
  // least: to kElasticMinPrefill rows at once (the split's shortfall at them measured: no width between fits).
  // Passes the cost fit priced stay: its split already gave the experts it judged them worth (shed more instead).
  auto smaller_prefill = [&](bool least = false) {
    if (opt_.prefill_chunk > 0 || cost_rows_ > 0) return false;
    // The size a pass then takes (a whole multiple of the alignment, as build_and_calibrate_plans makes it): a
    // retry only for fewer rows.
    const int min_pf = std::min(kElasticMinPrefill, max_auto_prefill_rows());
    const int cap = least ? min_pf : std::max(min_pf, prefill_chunk_ / 2);
    const int next = std::max(prefill_align_, cap / prefill_align_ * prefill_align_);
    if (next >= prefill_chunk_) return false;
    if (drafter_named && probe != Probe::plain && !cost_drafted)  // as plain decoding's load
      return kept_for_drafter = true, false;
    std::string from = std::to_string(prefill_chunk_);
    for (const LoadAdjustment& a : load_adjustments_)
      if (a.kind == "prefill_chunk") from = a.from;
    if (!passes_before_cut) passes_before_cut = prefill_chunk_;
    prefill_cap_ = next;
    const std::string to = std::to_string(next);
    upsert_adj("prefill_chunk", from, to,
               "Prefill passes of " + to + " rows instead of " + from + " (a slower prompt)");
    return true;
  };

  // Query the backend for physical sizes. A host-memory limit is checked after choosing the largest
  // feasible GPU partition, which also minimizes the amount we need to keep in RAM.
  plan::ResidencyFitter fitter;
  // The host memory a session keeps whatever the split (its checkpoints, at the shortest context this load accepts,
  // its K/V on the GPU), from the first attempt whose weights opened: the fit leaves it room beside the weights it
  // moves off the GPU, so it does not pick a split whose session then finds no host memory at the end of the load.
  uint64_t session_host_least = 0;
  // Where the last fit found no split because host memory held none of those the GPU holds (fitter.host_limited()):
  // the split it stopped and its bytes, against the room the available memory left them.
  auto host_short_note = [&] {
    const auto& h = fitter.host_short();
    std::string split;
    if (h.axes[0]) split = std::to_string(h.split[0]) + " resident experts a layer";
    if (h.axes[1]) split += (split.empty() ? "" : " and ") + std::to_string(h.split[1]) + " resident layers";
    if (h.cpu_path) split += ", the CPU computing the other experts";
    return "the split with the most on the GPU that fits it (" + split + ") needs " + std::to_string(h.bytes >> 20) +
           " MiB of host memory for the weights off the GPU, more than the " +
           std::to_string(fitter.last_host_room() >> 20) + " MiB the available RAM leaves them (less --ram-reserve" +
           (session_host_least ? ", the host reservation and the " + std::to_string(session_host_least >> 20) +
                                     " MiB a session keeps there)"
                               : " and the host reservation)");
  };
  // Where a split leaves cold experts to the CPU's own arithmetic (flyx_load_estimate::cpu_experts) the tokens depend
  // on the split, so beside a neural drafter the target keeps the split plain decoding fits from its own weights
  // (AGENTS.md rule 4, numerics.md), as it keeps plain decoding's K/V precision: the drafter fits beside it or goes
  // down its own ladder, and a load that names it fails, as one that cannot keep a named drafter does.
  std::optional<ExpertArithmetic> plain_experts = plain_probe_experts;
  auto guards_spec_experts = [&] {
    return model_->drafters() > 0 || (plain_probe_experts && opt_.speculative && opt_.lookup);
  };
  auto matches_plain_experts = [&](const flyx_load_estimate& est, int experts) {
    const bool cpu = est.cpu_experts != 0;
    return plain_experts ? plain_experts->matches({experts, cpu}) : !cpu;
  };
  auto can_keep_plain_experts = [&](const flyx_load_estimate& est, int experts) {
    // A credit for other models' pins can change the estimate's arithmetic at the same split.
    return plain_probe_experts ? !plain_probe_experts->cpu_arithmetic || experts == plain_probe_experts->experts
                               : matches_plain_experts(est, experts);
  };
  bool kept_split_for_drafter = false;
  // fits: the split the drafter loaded at, its own (-1: none found).
  auto split_for_drafter = [&](int fits) {
    const auto split = [](int n) {
      return n < 0 ? std::string("every expert resident") : std::to_string(n) + " resident experts per layer";
    };
    std::string s = opt_.drafter == "none" && opt_.lookup && opt_.speculative
                        ? " With prompt lookup, the target keeps the split plain decoding loads at"
                        : " Beside --drafter " + opt_.drafter + ", the target keeps the split plain decoding loads at";
    if (probe == Probe::drafter)  // found by loading the target alone here: plain decoding's own load can differ
      s += ", " + split(plain_loaded) + " here (by this load's own attempts, which a load of plain decoding alone can "
           "settle elsewhere from, as free memory differs)";
    else if (probe == Probe::plain)  // plain decoding's own load failed: it names no split
      s += " (plain decoding does not load here either)";
    else if (plain_probe_experts)
      s += " (" + split(plain_probe_experts->experts) + " in the target-only QSA load)";
    else
      s += " (" + split(plain_experts ? plain_experts->experts : -1) + " by the load's estimate)";
    s += ": changing which experts use the CPU's arithmetic would change the tokens.";
    if (fits >= 0 && (!fit_layers || fit_dense_layers == 0))
      s += " --gpu-experts " + std::to_string(fits) + " fits both and gives both the same tokens.";
    else
      s += " The expert count and the cold-expert path must agree between the two loads.";
    return s;
  };
  // Where the backend picked the CPU path itself (cold_path_auto) and a named drafter's load would fail on plain
  // decoding's split (above), the load takes a path whose tokens no split moves (expert_path=exact: the GPU's bits;
  // the backend picks which, from the kernels the options name).  Plain decoding gives the same tokens with the same
  // options (Gate 4 per path; the plan is drafter-aware, RFC 3.8).  It starts over from the state the first attempt had.
  struct StartState {
    int resident_experts, resident_layers, prefill_cap, ple_placement;
    interfaces::VisionDeviceMode vdev;
    std::string vision_device;
    std::vector<LoadAdjustment> adjustments;
    interfaces::DraftWeightsMode dw;
  };
  std::optional<StartState> start;
  // Plain decoding's own cold-expert arithmetic, as this load knows it: its own load's (the probe's), else the
  // target-only QSA load's, else the estimate's.
  auto plain_cpu_known = [&] {
    return probe_split           ? plain_loaded_cpu
           : plain_probe_experts ? plain_probe_experts->cpu_arithmetic
                                 : plain_experts && plain_experts->cpu_arithmetic;
  };
  // Where plain decoding's arithmetic is the CPU's, the GPU's bits beside the drafter give other tokens than plain
  // decoding with the same options (Gate 4): the load fails naming a split instead, or takes the file's next drafter.
  auto mapped_path_refused = [&] {
    return cold_path_auto && !cold_path_mapped && drafter_named && start && plain_cpu_known();
  };
  // The loop's fast failure: where this drafter can go no further, the load takes the file's next drafter or fails
  // with it.
  std::string fast_fail_err;
  // The mapped path taken on the estimate's word alone (no load of plain decoding yet, neither the probe's nor the
  // target-only QSA load's) holds only as far as that estimate is the device's: an estimated split can disagree with
  // the allocator, and plain decoding's own load, short of the room the estimate gave it, would then settle at a split
  // on auto's CPU path, whose tokens the GPU's bits beside the drafter do not give (Gate 4).  The drafter's own
  // attempts test it: one refused for memory at the split that estimate fit says it is not the device's here, and
  // plain decoding's own load decides instead (doubt_mapped_path).  Where they stand, the estimate keeps its word and
  // no upload of the target alone takes the CPU path for it.
  bool mapped_by_estimate = false;  // cold_path_mapped stands on the estimate's word alone
  bool estimate_doubted = false;    // a refused attempt contradicted that word: the mapped path never stands on it again
  auto take_mapped_path = [&](const std::string& why) {
    const bool by_estimate = probe == Probe::none && !probe_split && !plain_probe_experts;
    if (!cold_path_auto || cold_path_mapped || !drafter_named || !start || plain_cpu_known() ||
        (by_estimate && estimate_doubted))
      return false;
    cold_path_mapped = true;
    mapped_by_estimate = by_estimate;
    if (probe == Probe::plain && drafter_model) model_ = std::move(drafter_model);
    resident_experts = start->resident_experts;
    resident_layers = start->resident_layers;
    prefill_cap_ = start->prefill_cap;
    ple_placement = start->ple_placement;
    vdev = start->vdev;
    opt_.vision_device = start->vision_device;
    load_adjustments_ = start->adjustments;
    cur_dw = start->dw;
    probe = Probe::none;
    probe_split = kept_for_drafter = kept_split_for_drafter = false;
    plain_loaded = -1;
    plain_loaded_cpu = false;
    before_probe.reset();
    plain_experts = plain_probe_experts;
    fitter = plan::ResidencyFitter{};
    session_host_least = 0;
    const std::string extra = "expert_path=exact";
    clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + extra;
    upsert_adj("expert_path", "auto", "exact",
               "Cold experts on a path whose tokens no split moves (" + extra + ", the GPU's bits) beside --drafter " +
                   opt_.drafter + ": the CPU path would keep plain decoding's split, " + why +
                   " (plain decoding gives these tokens with " + extra + ")");
    log::info("flyx: %s beside --drafter %s, not auto's CPU path: plain decoding's split %s", extra.c_str(),
              opt_.drafter.c_str(), why.c_str());
    return true;
  };
  auto split_name = [](int n) {
    return n < 0 ? std::string("every expert resident") : std::to_string(n) + " resident experts per layer";
  };
  // held: the host bytes the open placement keeps (a fit while the model is open), which its reopen gives back first:
  // the live room is already short of them, so they count as room for the split that replaces them.
  auto fit_weights = [&](const flyx_load_estimate& current, uint64_t free, uint64_t total, bool retry,
                         uint64_t shortfall, const plan::ResidencyFitter::OffloadHostBytes& held = {}) {
    auto host_room = [&] {
      const auto ram = os::host_memory();
      return plan::ResidencyFitter::with_released(
                 plan::ResidencyFitter::host_rooms(ram, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_), held)
          .minus(session_host_least);
    };
    auto reclaim = [&] {
      ahead.stop();
      file_.release_pages();
    };
    const uint64_t room = free - std::min(free, device_reserve(total));
    using Caps = plan::ResidencyFitter::Caps;
    const Caps limits{fit_experts ? current.experts_per_layer : 0, fit_layers ? current.dense_layers : 0};
    fit_dense_layers = current.dense_layers;
    const Caps before{resident_experts < 0 ? current.experts_per_layer : resident_experts,
                      resident_layers < 0 ? current.dense_layers : resident_layers};
    auto estimate_at = [&](const interfaces::Model& model, Caps trial, const flyx_load_estimate& from,
                           uint64_t less) -> std::optional<flyx_load_estimate> {
      auto opts = estimate_options(model);
      if (trial[0] != before[0]) opts.gpu_experts_plus_one = flyx_encode_cap(trial[0]);
      if (trial[1] != before[1]) opts.gpu_layers_plus_one = flyx_encode_cap(trial[1]);
      flyx_load_estimate est{};
      if (api_->estimate_load(&model.desc(), &opts, free, total, &est) != 0 ||
          est.weights_bytes >= from.weights_bytes || from.weights_bytes - est.weights_bytes < less)
        return std::nullopt;
      if (const uint64_t runtime = runtime_at(est, fit_rows(est, free));
          runtime > room || est.weights_bytes > room - runtime)
        return std::nullopt;
      return est;
    };
    auto mapped_pinned_for = [&](const interfaces::Model& model, int dense_layers) {
      return [&, dense_layers](int experts) -> uint64_t {
        auto opts = estimate_options(model);
        opts.gpu_experts_plus_one = flyx_encode_cap(experts);
        return mapped_only_pinned(model, opts, dense_layers, free, total);
      };
    };
    const bool beside_drafter = (fit_experts || plain_probe_experts) && guards_spec_experts() && !probe_split;
    if (beside_drafter && !plain_experts) {
      // Plain decoding's fit: the same model and options without a drafter, from the same free memory.
      plain_experts = ExpertArithmetic{before[0], false};
      interfaces::ModelOptions base = mo;
      base.drafter = "none";
      base.speculative = false;
      std::string why;
      if (auto plain = interfaces::open_model(file_, base, &why)) {
        const auto opts = estimate_options(*plain);
        flyx_load_estimate whole{};
        const bool known = api_->estimate_load(&plain->desc(), &opts, free, total, &whole) == 0;
        if (known) plain_experts->cpu_arithmetic = whole.cpu_experts != 0;
        const uint64_t runtime = runtime_at(whole, fit_rows(whole, free));
        if (known && (runtime > room || whole.weights_bytes > room - runtime)) {
          plan::ResidencyFitter target_only;
          const auto cap = target_only.fit_weights(
              before, limits, false, [&](Caps trial) { return estimate_at(*plain, trial, whole, 0); }, host_room,
              reclaim, mapped_pinned_for(*plain, whole.dense_layers));
          if (cap) {
            const auto at_cap = estimate_at(*plain, *cap, whole, 0);
            plain_experts = ExpertArithmetic{(*cap)[0], at_cap && at_cap->cpu_experts != 0};
          }
        }
      }
    }
    auto probe = [&](Caps trial) -> std::optional<flyx_load_estimate> {
      auto est = estimate_at(*model_, trial, current, shortfall);
      if (est && beside_drafter && !can_keep_plain_experts(*est, trial[0])) {
        kept_split_for_drafter = true;
        return std::nullopt;
      }
      return est;
    };
    auto cap = fitter.fit_weights(before, limits, retry && !shortfall, probe, host_room, reclaim,
                                  mapped_pinned_for(*model_, current.dense_layers));
    if (!cap) return false;
    if ((*cap)[0] != before[0]) {
      resident_experts = (*cap)[0];
      const auto n = std::to_string(resident_experts);
      upsert_adj("gpu_experts", "all", n,
                 n + " resident experts per layer on average, remaining weights in host memory");
    }
    if ((*cap)[1] != before[1]) {
      resident_layers = (*cap)[1];
      const auto n = std::to_string(resident_layers);
      upsert_adj("gpu_layers", "all", n,
                 n + " target layers resident on GPU, remaining linear weights streamed from RAM");
    }
    return true;
  };

  // Plain decoding's own load, the target alone, in the drafter's place (Probe::plain): the split it settles at here
  // and, from there, the drafter's own, which the failed load names.
  auto open_plain_model = [&](std::string* why) {
    interfaces::ModelOptions base = mo;
    base.drafter = "none";
    base.speculative = false;
    return interfaces::open_model(file_, base, why);
  };
  auto start_plain_probe = [&](std::unique_ptr<interfaces::Model> plain) {
    before_probe = ProbeState{resident_layers, prefill_cap_, ple_placement, vdev, opt_.vision_device, load_adjustments_};
    drafter_model = std::move(model_);
    model_ = std::move(plain);
    probe = Probe::plain;
    fitter = plan::ResidencyFitter{};  // retries as plain decoding's own load takes them
    session_host_least = 0;
  };
  auto begin_plain_probe = [&] {
    std::string why;
    auto plain = open_plain_model(&why);
    if (!plain) return false;
    start_plain_probe(std::move(plain));
    return true;
  };
  // The mapped path the estimate alone gave (mapped_by_estimate), after an attempt of the drafter's load on it was
  // refused for memory (its weights, its plans or a session the GPU limits; not host memory's context): given back
  // (auto's path, the fit's state at its start), and plain decoding's own load next, as where the drafter's split
  // leaves plain decoding's (begin_plain_probe).  It decides: on the CPU path the load fails naming the split both fit;
  // in the GPU's bits the mapped path comes back on its word (the drafter's probe).
  auto doubt_mapped_path = [&](const std::string& why) {
    // Not while the cost fit loads the target alone first (cost_drafted holds the drafter's model): that attempt is not
    // the drafter's.
    if (!mapped_by_estimate || !cold_path_mapped || probe != Probe::none || cost_drafted) return false;
    // Plain decoding's model before any state moves.  Without its load nothing says which arithmetic plain decoding's
    // split takes, and the estimate that said so was just contradicted: the load fails rather than go on with the
    // drafter on either path (the loop's fast failure: a file's next drafter, else this error).
    std::string open_why;
    auto plain = open_plain_model(&open_why);
    if (!plain) {
      fast_fail_err = "the device refused the drafter's load on the mapped path the load's estimate gave (" + why +
                      "), and plain decoding's own load, which says which arithmetic its split takes, could not open "
                      "the model (" + open_why + ")";
      return true;
    }
    cold_path_mapped = mapped_by_estimate = false;
    estimate_doubted = true;
    resident_experts = start->resident_experts;
    resident_layers = start->resident_layers;
    prefill_cap_ = start->prefill_cap;
    ple_placement = start->ple_placement;
    vdev = start->vdev;
    opt_.vision_device = start->vision_device;
    load_adjustments_ = start->adjustments;
    cur_dw = start->dw;
    kept_split_for_drafter = true;  // the drafter's fit left plain decoding's split, as when the path was taken
    plain_experts = plain_probe_experts;
    fitter = plan::ResidencyFitter{};
    session_host_least = 0;
    clean_backend_opts = interfaces::backend_opt_strip(clean_backend_opts, "expert_path");  // auto's (cold_path_auto)
    log::warn("flyx: tight VRAM during load (%s); retrying with: the target alone, for plain decoding's split (auto's "
              "cold-expert path again beside --drafter %s: the estimate that kept that split off the CPU path does not "
              "hold here)",
              why.c_str(), opt_.drafter.c_str());
    start_plain_probe(std::move(plain));
    return true;
  };
  // What an attempt whose weights opened lacks for its plans and a session, measured on that open model.  Passes longer
  // than the least (kept for a named drafter, or the caller's size) are lowered again at the least prefill rows
  // (kElasticMinPrefill; no reload) and the session placed beside them, the passes' buffers at the rows that did not
  // fit taken as the least rows' workspace scaled to them (a pass's buffers grow with its rows; scaling the workspace's
  // fixed part too errs toward a few experts fewer, never too few bytes); passes at the least are measured as they are.
  // Where no session is placed (not even the reserve, or its fixed state), the deficit is the reserve's and the least a
  // session keeps on the GPU.  0: not known (the least rows do not lower).
  // *at_least (where given): what passes of the least rows alone lack beside the session; 0 where they and a session
  // fit at this split.  Lowering fewer rows keeps the shared buffers a wider plan of this open made, so the room the
  // session was placed in is short by the wider buffers less the least rows' (taken as the wider ones scaled to the
  // rows, their fixed part too: the split may come out a step large, and the next attempt measures again).  Plans
  // lowered at the least rows whose calibration ran short count as lowered here: the session is what is measured.
  auto measure_shortfall = [&](plan::KvTiers at, int sessions, uint64_t* at_least = nullptr) -> uint64_t {
    const int rows = prefill_chunk_, cap = prefill_cap_;
    const int min_pf = std::min(kElasticMinPrefill, max_auto_prefill_rows());
    const bool relower = rows > min_pf;
    std::string why;
    bool lowered_least = !relower && plans_.prefill != nullptr;  // at the least rows already: the plans as they are
    if (at_least) *at_least = 0;
    uint64_t wide = 0;  // the shared buffers the wider plan made
    if (flyx_memory_info mi{}; relower && api_->memory && api_->memory(bm_, &mi) == 0) wide = mi.workspace;
    if (relower) {
      plan::free_plans(api_, &plans_);
      prefill_cap_ = min_pf;
      lowered_least = lower_and_time(&why) || (at_least && plans_.prefill != nullptr);
    }
    uint64_t need = 0;
    if (lowered_least) {
      flyx_memory_info mi{};
      const bool known = api_->memory && api_->memory(bm_, &mi) == 0 && mi.total;
      const uint64_t least = known ? mi.workspace : 0;
      int asked = 0;
      const bool placed = plan_memory(&at, sessions, &asked, &why);
      uint64_t session = placed ? 0 : budget_.ctx_need_more;
      if (!placed && !session && known && opt_.ctx_given && !opt_.ctx_max && api_->memory(bm_, &mi) == 0) {
        // Not even the reserve, or a session's fixed state, beside the weights and these passes (no context to cut):
        // the room the reserve and the least a session of the context asked for keeps on the GPU (its K/V and copies
        // in host memory) lack.  A context the load chooses (--ctx max, the default) is left to the load estimate's
        // own session, as before: sized for a 1,024-token session, Q2_K_XL at 8 GB free went to 90 experts and then
        // to a 1,024-token context (the plan's GPU-only fallback says no shortfall to trade for), where the
        // estimate's 82 experts hold all 1M of it.
        const flyx_seq_layout in_host{initial_max_ctx, 0, at.method, at.method_arg, INT32_MAX, FLYX_STRATA_INHERIT};
        flyx_seq_size s{};
        const uint64_t keep = plan::effective_device_reserve(mi.total, gpu_paged, opt_.vram_reserve,
                                                              mi.reserve_floor, measure_vram_paid_);
        if (api_->seq_size(bm_, &in_host, &s) == 0 && keep + s.device > mi.free) session = keep + s.device - mi.free;
      }
      if (least && (placed || session))
        need = session + (relower ? least / uint64_t(prefill_chunk_) * uint64_t(rows - prefill_chunk_) : 0);
      if (at_least && least && session) {
        const uint64_t kept = wide && least >= wide ? wide - wide / uint64_t(rows) * uint64_t(prefill_chunk_) : 0;
        *at_least = session - std::min(session, kept);
      }
    }
    if (relower) {
      plan::free_plans(api_, &plans_);
      prefill_cap_ = cap;
      prefill_chunk_ = rows;
    }
    return need;
  };
  // Whether this load's splits leave cold experts to the CPU's own arithmetic (flyx_load_estimate::cpu_experts), where
  // the split changes the tokens: one expert fewer than every one, as the estimate prices it.
  auto cpu_path = [&] {
    flyx_load_estimate whole{}, fewer{};
    auto oo = make_open_options(*model_);
    if (api_->estimate_load(&model_->desc(), &oo, device_.mem_free, device_.mem_total, &whole) != 0 ||
        whole.experts_per_layer <= 0)
      return false;
    oo.gpu_experts_plus_one = flyx_encode_cap(whole.experts_per_layer - 1);
    return api_->estimate_load(&model_->desc(), &oo, device_.mem_free, device_.mem_total, &fewer) == 0 &&
           fewer.cpu_experts != 0;
  };
  int context_trades = 0;  // reopens at a smaller split for the context asked for (below)

  // A split of mapped experts fitted at the least passes (`least` rows) where the automatic ones (`wide`) do not fit
  // beside it: each wider width up to `wide`, doubling, at the most experts that fit beside it (the estimate's session
  // and pass buffers), priced against it on the reference requests (plan::cheapest_width, plan::reference_spans: a
  // 3,584-token fresh prompt and a 512-token reply; their passes' cold expert reads against their rounds'), and the
  // cheapest taken; the restore then widens the
  // passes into what the session's placement leaves (widen_prefill).  Qwen3.8 Flash-Next UD-IQ1_S at --ctx 4096 on an
  // RTX 5070 Ti: 168 experts and 256-row passes, its 3K prompt 17.9 s, or 163 at 512 rows, 11.0 s, decode 24.3 and
  // 23.0 tokens/s.  Not on the CPU path (its passes' cost is not link bytes, and the split changes its tokens).
  auto with_qsa_stage = [](const std::string& base) {
    const std::string stripped = interfaces::backend_opt_strip(base, "qsa_stage");
    return stripped.empty() ? std::string("qsa_stage=1") : stripped + ",qsa_stage=1";
  };
  auto has_all_widths = [](const plan::PassCompute& c, int least, int wide) {
    if (least <= 0 || wide <= least) return true;
    for (int r = least; r <= wide; r *= 2)
      if (!c.has(r)) return false;
    return true;
  };
  auto price_widths = [&](const flyx_load_estimate& est, uint64_t free_vram, uint64_t total_vram, int least,
                          int wide, bool vary_rows) {
    const plan::MemorySizeCalculator shape =
        joint_shape(*model_, est, tiers.method, tiers.method_arg, opt_.kv == FLYX_KV_FP8, clean_backend_opts);
    const uint64_t room = free_vram - std::min(free_vram, device_reserve(total_vram));
    const bool offloaded = fit_experts && resident_experts >= 0 && resident_experts < est.experts_per_layer &&
                           Fitter::maps_experts(est) && shape.moe_visits > 0;
    auto device_positions = [&](const flyx_load_estimate& e, int rows) {
      int positions = fit_ctx;
      if (opt_.kv_ram != 0) {
        if (opt_.kv_gpu >= 0) positions = std::min(positions, opt_.kv_gpu);
        if (e.target_kv_bytes_per_position) {
          const uint64_t left = room - std::min(room, e.weights_bytes + runtime_at(e, rows));
          positions = int(std::min(uint64_t(positions), left / e.target_kv_bytes_per_position));
        }
      }
      return positions;
    };
    auto hosts_qsa = [&](const flyx_load_estimate& e, int rows) {
      return e.qsa_host_bytes_per_position && shape.hosts_qsa(device_positions(e, rows), fit_ctx);
    };
    const bool qsa_hosted = hosts_qsa(est, least);
    const bool try_staging = qsa_stage_auto && !shape.qsa_stage &&
                             (qsa_hosted || (offloaded && hosts_qsa(est, wide)));
    if (!offloaded && !try_staging) return;

    const std::string staged_opts = try_staging ? with_qsa_stage(clean_backend_opts) : std::string();
    auto at_opt = [&](int n, bool staged) -> std::optional<flyx_load_estimate> {
      auto opts = estimate_options(*model_);
      if (n >= 0) opts.gpu_experts_plus_one = flyx_encode_cap(n);
      if (staged) opts.options = staged_opts.c_str();
      flyx_load_estimate e{};
      if (api_->estimate_load(&model_->desc(), &opts, free_vram, total_vram, &e) != 0) return std::nullopt;
      return e;
    };
    auto fits = [&](const flyx_load_estimate& e, int rows) {
      const uint64_t runtime = runtime_at(e, rows);
      return runtime <= room && e.weights_bytes <= room - runtime;
    };
    std::vector<plan::PassWidth> widths;
    const ExpertArithmetic before_widths{resident_experts < 0 ? est.experts_per_layer : resident_experts,
                                          est.cpu_experts != 0};
    auto add_width = [&](int n, int rows, bool staged, const flyx_load_estimate& e) {
      // The staging workspace can move experts past the pin budget and onto a different dot product.
      if (guards_spec_experts()) {
        if (plain_probe_experts && plain_probe_experts->cpu_arithmetic && n != plain_probe_experts->experts)
          return false;
        const auto guarded = plain_probe_experts ? before_widths : plain_experts.value_or(before_widths);
        if (!guarded.matches({n, e.cpu_experts != 0})) return false;
      }
      const int positions = device_positions(e, rows);
      const bool hosted = e.qsa_host_bytes_per_position && shape.hosts_qsa(positions, fit_ctx);
      widths.push_back({n, rows, staged, hosted, positions});
      return hosted;
    };
    if (offloaded) {
      // When one expert's plane is smaller than a VMM page (e.g. 819 KiB vs 2 MiB), dropping a single expert can
      // leave every layer's page count unchanged (weights_bytes == est.weights_bytes). Walk downward until pages
      // are actually freed, and price wider widths using actual freed bytes instead of returning early.
      int drop_n = resident_experts - 1;
      std::optional<flyx_load_estimate> fewer;
      while (drop_n >= 0) {
        fewer = at_opt(drop_n, false);
        if (!fewer || fewer->weights_bytes < est.weights_bytes) break;
        --drop_n;
      }
      double per_expert = 0.0;
      if (fewer && drop_n >= 0 && fewer->weights_bytes < est.weights_bytes) {
        uint64_t freed = est.weights_bytes - fewer->weights_bytes;
        uint64_t step = uint64_t(resident_experts - drop_n);
        // Use the average freed bytes across [0, resident_experts] for the initial guess when available so a
        // partial-layer page boundary at drop_n does not skew the starting split for wider passes.
        if (drop_n > 0) {
          if (const auto zero = at_opt(0, false); zero && zero->weights_bytes < est.weights_bytes) {
            freed = est.weights_bytes - zero->weights_bytes;
            step = uint64_t(resident_experts);
          }
        }
        per_expert = double(freed) / double(step);
      } else if (!try_staging && !qsa_hosted) {
        return;
      }
      const int max_rows = vary_rows ? wide : least;
      auto fit_experts_for = [&](int start_n, int max_n, int rows, bool staged)
          -> std::optional<std::pair<int, flyx_load_estimate>> {
        int n = std::clamp(start_n, 0, max_n);
        auto e = at_opt(n, staged);
        while (e && !fits(*e, rows) && n > 0) e = at_opt(--n, staged);
        if (!e || !fits(*e, rows)) return std::nullopt;
        while (n < max_n) {
          const auto up = at_opt(n + 1, staged);
          if (!up || !fits(*up, rows)) break;
          ++n;
          e = up;
        }
        return std::pair{n, *e};
      };
      const auto est_stg = try_staging ? at_opt(resident_experts, true) : std::nullopt;
      const uint64_t stg_more =
          est_stg && runtime_at(*est_stg, least) > runtime_at(est, least)
              ? runtime_at(*est_stg, least) - runtime_at(est, least)
              : 0;
      for (int rows = least; rows <= max_rows; rows *= 2) {
        int n = resident_experts;
        auto at_width = est;
        if (rows > least && !fits(est, rows)) {
          if (per_expert <= 0.0 || drop_n < 0) break;
          const uint64_t r_wide = runtime_at(est, rows), r_least = runtime_at(est, least);
          const uint64_t more = r_wide > r_least ? r_wide - r_least : 0;
          const uint64_t drop = uint64_t(std::ceil(double(more) / per_expert));
          const int guess = std::min(drop_n, drop < uint64_t(resident_experts) ? resident_experts - int(drop) : 0);
          const auto fitted = fit_experts_for(guess, drop_n, rows, false);
          if (!fitted) break;
          n = fitted->first;
          at_width = fitted->second;
        }
        const bool hosted = add_width(n, rows, shape.qsa_stage, at_width);
        if (hosted && est_stg) {
          if (n == resident_experts && fits(*est_stg, rows)) {
            add_width(n, rows, true, *est_stg);
          } else if (const auto at_n = n < resident_experts ? at_opt(n, true) : std::nullopt;
                     at_n && fits(*at_n, rows)) {
            add_width(n, rows, true, *at_n);
          } else if (per_expert > 0.0 && stg_more > 0 && drop_n >= 0) {
            const int max_stg = std::min(n, drop_n);
            const uint64_t drop = uint64_t(std::ceil(double(stg_more) / per_expert));
            const int guess = std::min(max_stg, drop < uint64_t(n) ? n - int(drop) : 0);
            if (const auto n_stg = fit_experts_for(guess, max_stg, rows, true))
              add_width(n_stg->first, rows, true, n_stg->second);
          }
        }
      }
    } else {
      const int rows = opt_.prefill_chunk > 0 ? opt_.prefill_chunk : wide;
      if (!hosts_qsa(est, rows)) return;
      const auto est_stg = at_opt(-1, true);
      if (!est_stg || !fits(*est_stg, rows)) return;
      add_width(before_widths.experts, rows, false, est);
      add_width(before_widths.experts, rows, true, *est_stg);
    }
    if (widths.size() < 2) return;
    price_widths_ran = true;
    measure_link_rate();
    std::vector<double> costs;
    plan::LinkModel link;
    link.bytes_per_ms = link_bytes_per_ms_;
    if (api_->qsa_fetch_rate && std::any_of(widths.begin(), widths.end(), [](const plan::PassWidth& w) {
          return w.qsa_hosted && !w.qsa_stage;
        })) {
      const auto opts = estimate_options(*model_);
      double fetch = 0;
      if (api_->qsa_fetch_rate(&model_->desc(), &opts, &fetch) == 0 && std::isfinite(fetch) && fetch > 0)
        link.qsa_fetch_bytes_per_ms = fetch;
    }
    const int pick = plan::cheapest_width(shape, widths, fit_ctx, &costs, link,
                                          pass_compute.empty() ? nullptr : &pass_compute);
    if (opt_.verbose) {
      std::string all;
      for (size_t i = 0; i < widths.size(); ++i)
        all += (i ? ", " : "") + std::to_string(widths[i].experts) + " experts at " +
               std::to_string(widths[i].rows) + " rows" + (widths[i].qsa_stage ? " +qsa_stage" : "") + " " +
               std::to_string(int(costs[i])) + " ms";
      plan::RequestSpan spans[3];
      plan::reference_spans(fit_ctx, least, spans);
      const double rate_gb_s = (link.bytes_per_ms > 0 ? link.bytes_per_ms : plan::kDefaultLinkBytesPerMs) / 1e6;
      log::info("flyx: prefill passes priced against resident experts (a %d-token fresh prompt and a %d-token reply, "
                "uniform routing at %.1f GB/s%s%s, unstaged QSA fetch %.2f GB/s%s): %s",
                spans[0].begin - spans[0].reused, spans[0].end - spans[0].begin, rate_gb_s,
                link.bytes_per_ms > 0 ? "" : " fallback", pass_compute.empty() ? "" : " + measured compute",
                (link.qsa_fetch_bytes_per_ms > 0 ? link.qsa_fetch_bytes_per_ms : rate_gb_s * 1e6) / 1e6,
                link.qsa_fetch_bytes_per_ms > 0 ? " measured" : " at the link's", all.c_str());
    }
    if (pick <= 0) return;
    const plan::PassWidth w = widths[size_t(pick)];
    if (w.qsa_stage && try_staging) {
      clean_backend_opts = staged_opts;
      upsert_adj("qsa_stage", "auto", "1", "QSA prefill host K/V staged on GPU (released for decode)");
    }
    // When keeping all resident_experts wins (a wider pass already fits in slack without dropping experts), leave
    // prefill_cap_ at least and passes_before_cut at wide so widen_prefill widens at resident_experts while pricing
    // against the actual session's K/V placement and keep_sessions.
    if (!offloaded || w.experts == resident_experts) return;
    resident_experts = w.experts;
    const auto n = std::to_string(w.experts);
    upsert_adj("gpu_experts", "all", n,
               n + " resident experts per layer on average, remaining weights in host memory (for prefill passes of " +
                   std::to_string(w.rows) + " rows" + (w.qsa_stage ? ", QSA staging" : "") + ")");
    if (vary_rows) {
      if (w.rows >= wide) {
        prefill_cap_ = 0;
        passes_before_cut = 0;
        erase_adj("prefill_chunk");
      } else {
        prefill_cap_ = w.rows;
        upsert_adj("prefill_chunk", std::to_string(wide), std::to_string(w.rows),
                   "Prefill passes of " + std::to_string(w.rows) + " rows instead of " + std::to_string(wide) +
                       " (a slower prompt)");
      }
    }
  };

  // The cost fit's pick on the opened model (core/plan/load_fit.h): the split, pass rows and (cost_switch) AUTO switch
  // of the candidate it chooses, experts -1 where the load's own stay.  `now` the estimate of the opened split, `at` the
  // tiers its session was placed with, `cut_from` the automatic pass rows the ladder shortened (0: none).  *check (when
  // given): what the plan the reopen places is priced against, the load's own (cost_check below).
  struct CostPick {
    int experts = -1, rows = 0, strata_from = -1;  // strata_from -1: the load's switch stays
  };
  struct CostCheck {
    plan::MemorySizeCalculator shape;
    plan::LinkModel link;
    plan::LoadFitGuard guard;
    plan::LoadFitCandidate incumbent;
    int ctx = 0;
  };
  // A round's attention by depth, measured once a load (cost_switch, measure_attention), and plain decoding's round
  // timed where the load timed none (one plan): what the guard's measures are a share of.
  plan::AttentionCost cost_attention;
  bool cost_attention_tried = false;
  double cost_round_ms = 0;
  int cost_round_at = 0;
  auto cost_fit = [&](const flyx_load_estimate& now, uint64_t free, uint64_t total, const flyx_plan_facts& facts,
                      const plan::KvTiers& at, int resident, int cut_from, bool switch_follows,
                      CostCheck* check) -> CostPick {
    const CostPick keep;
    const int ctx = budget_.layout.max_ctx;
    const int have = resident < 0 ? now.experts_per_layer : resident;
    const uint64_t ws_now = budget_.workspace.bytes();
    plan::MemorySizeCalculator shape =
        joint_shape(*model_, now, budget_.layout.method, budget_.layout.method_arg, opt_.kv == FLYX_KV_FP8,
                    clean_backend_opts);
    if (shape.moe_visits == 0 || shape.experts <= 0 || !ws_now || prefill_chunk_ <= 0 || ctx <= 0) return keep;
    // The placement's routing profile at a decoded token's rows to a wide pass's (uniform routing where none).
    if (api_->expert_cold_routes) {
      for (int r = 1; r <= 4096; r *= 2) {
        std::vector<double> t(size_t(shape.experts) + 1);
        const int n = api_->expert_cold_routes(bm_, r, t.data(), int(t.size()));
        if (n <= 0) {
          shape.cold_rows.clear();
          shape.cold_touched.clear();
          break;
        }
        t.resize(size_t(n));
        shape.cold_rows.push_back(r);
        shape.cold_touched.push_back(std::move(t));
      }
    }
    // The profile's routes against this load's own calibration rounds, logged: the decode profile the placement ranks
    // by can come from other text than a user's (Inkling-2-Mini NVFP4 at 262,144 on an RTX 5070 Ti: 10 cold pairs a
    // round measured at 110 experts against 6.8 the profile gave, 21.8 at 91 against 14.7; a wikitext chat three times
    // the town prompt's).  Not applied: the calibration's rounds are the load's (a drafter's or prompt lookup's add
    // their own), and the choice must be plain decoding's whatever else the load runs; the guard prices the routes at
    // uniform routing's too, the more of the two (load_fit.h).
    double route_scale = 1;
    if (facts.decode_pairs >= 1024 && !shape.cold_touched.empty() && shape.moe_visits > 0 && shape.topk > 0) {
      const auto& one = shape.cold_touched.front();  // a decoded token's (one row)
      const double predicted = one[size_t(std::clamp(have, 0, int(one.size()) - 1))] / (double(shape.moe_visits) * shape.topk);
      const double measured = double(facts.decode_cold) / double(facts.decode_pairs);
      if (predicted > 0) route_scale = std::clamp(measured / predicted, plan::kColdLeast, plan::kColdMost);
    }
    // The link at its measured copy rate; a decoded token's cold experts at the CPU's dot rate, priced as link bytes
    // (cold_cost: the link's rate over the dots'); a pass's own time from the calibration's warm pass, less its rows'
    // cold banks (the per-request plans' seed, plan_seed_link).
    plan::LinkModel link;
    if (double rate = 0; api_->host_copy_rate && api_->host_copy_rate(bm_, &rate) == 0 && rate > 0)
      link.bytes_per_ms = rate;
    else if (facts.link > 0)
      link.bytes_per_ms = facts.link / 1e3;
    if (link.bytes_per_ms <= 0) return keep;
    const double dot = facts.cpu_dot[facts.cpu_gpu_order ? 1 : 0];
    if (dot > 0) link.cold_cost = link.bytes_per_ms * 1e3 / dot;
    if (calib_pass_ms_ > 0 && calib_pass_rows_ > 0)
      link.pass_ms = std::max(0.0, calib_pass_ms_ - plan::round_cold_bytes(shape, calib_pass_rows_, have) /
                                                        link.bytes_per_ms);
    // Plain decoding's round, timed here (the same way whatever else the load times): the guard's measures are its
    // share.
    if (cost_round_ms <= 0) {
      const size_t i = plain_round();
      if (i < plans_.rounds.size()) {
        const std::vector<flyx_plan*> one{plans_.rounds[i]};
        const std::vector<std::string> label{"plain decoding (the cost fit's)"};
        std::vector<double> ms;
        std::vector<bool> timed;
        const std::vector<int32_t> prompt = calibration_prompt();
        if (spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, prompt,
                              {{&one, &label, "round", &ms, 2, &timed}}, opt_.verbose, 0, scratch_keep_) == 0 &&
            !timed.empty() && timed[0] && !ms.empty() && ms[0] > 0) {
          cost_round_ms = ms[0];
          cost_round_at = int(prompt.size());
        }
      }
    }
    // A round's attention by depth, exact and through the copy (the switch's price): from the timed round's depth, a
    // depth four times the last's, to the context's.
    if (switch_follows && !cost_attention_tried && api_->measure_attention) {
      cost_attention_tried = true;
      std::vector<int32_t> depths;
      for (int d = std::max(64, cost_round_at); d + FLYX_MAX_ROWS < ctx; d = d < 1024 ? 1024 : d * 4) depths.push_back(d);
      std::vector<flyx_attention_point> points(depths.size());
      const int got =
          depths.empty() ? 0 : api_->measure_attention(bm_, depths.data(), int(depths.size()), 0, points.data());
      for (int k = 0; k < got; ++k) {
        cost_attention.depths.push_back(points[size_t(k)].depth);
        cost_attention.exact_ms.push_back(points[size_t(k)].exact_ms);
        cost_attention.strata_ms.push_back(points[size_t(k)].strata_ms);
      }
      // The probe times one layer of each attention shape eagerly; a whole round through the copy takes more beside
      // it, as much as the host makes it (an RTX 5070 Ti's 4K request read exactly ran 1.9 ms a round faster on a
      // Ryzen 9 5900XT, 0.7 on a 9800X3D, 0.3 on a Ryzen 9 7900X, where the probe gives 0.1).  So plain decoding's
      // whole round is timed at a chat's depth (4,096 positions, the calibration prompt repeated; its own 41 where
      // that does not run) both ways, every key on the device, and the copy's prices move by the difference the probe
      // does not see there.
      const size_t i = plain_round();
      if (got >= 2 && cost_round_at > 0 && i < plans_.rounds.size() && api_->seq_new_in) {
        const std::vector<flyx_plan*> one{plans_.rounds[i]};
        const std::vector<int32_t> base = calibration_prompt();
        std::vector<int32_t> prompt;
        const int deep = std::min(4096, ctx / 2);
        while (!base.empty() && int(prompt.size()) < deep) prompt.insert(prompt.end(), base.begin(), base.end());
        if (int(prompt.size()) > deep) prompt.erase(prompt.begin(), prompt.end() - deep);
        double both[2] = {0, 0};
        for (int copy = 0; copy < 2; ++copy) {
          const flyx_seq_layout l{0, INT32_MAX, FLYX_KV_AUTO, budget_.layout.method_arg, 0,
                                  copy ? FLYX_STRATA_AT_ZERO : INT32_MAX};
          const std::vector<std::string> label{copy ? "plain decoding through the copy (the cost fit's)"
                                                    : "plain decoding read exactly (the cost fit's)"};
          std::vector<double> ms;
          std::vector<bool> timed;
          if (spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, prompt,
                                {{&one, &label, "round", &ms, 2, &timed}}, opt_.verbose, 0, scratch_keep_, nullptr,
                                nullptr, &l) == 0 &&
              !timed.empty() && timed[0] && !ms.empty())
            both[copy] = ms[0];
        }
        if ((both[0] <= 0 || both[1] <= 0) && prompt.size() > base.size()) {  // no room for the deeper one
          prompt = base;
          for (int copy = 0; copy < 2; ++copy) {
            const flyx_seq_layout l{0, INT32_MAX, FLYX_KV_AUTO, budget_.layout.method_arg, 0,
                                    copy ? FLYX_STRATA_AT_ZERO : INT32_MAX};
            const std::vector<std::string> label{"plain decoding (the cost fit's, short)"};
            std::vector<double> ms;
            std::vector<bool> timed;
            both[copy] = spec::time_rounds(api_, bm_, plans_.prefill, prefill_chunk_, prompt,
                                           {{&one, &label, "round", &ms, 2, &timed}}, opt_.verbose, 0, scratch_keep_,
                                           nullptr, nullptr, &l) == 0 && !timed.empty() && timed[0] && !ms.empty()
                             ? ms[0]
                             : 0;
          }
        }
        if (both[0] > 0 && both[1] > 0) {
          const int timed_at = int(prompt.size());
          const double unseen =
              (both[1] - both[0]) - (cost_attention.at(timed_at, true) - cost_attention.at(timed_at, false));
          for (double& v : cost_attention.strata_ms) v = std::max(0.0, v + unseen);
          log::info("flyx: cost fit: plain decoding's round at %d positions %.2f ms read exactly, %.2f ms through the "
                    "copy (%+.2f ms beside the probe's)", timed_at, both[0], both[1], unseen);
        }
      }
      std::string text;
      for (size_t k = 0; k < cost_attention.depths.size(); ++k) {
        char s[96];
        std::snprintf(s, sizeof(s), "%s%d: %.2f / %.2f", k ? ", " : "", cost_attention.depths[k],
                      cost_attention.exact_ms[k], cost_attention.strata_ms[k]);
        text += s;
      }
      log::info("flyx: cost fit: a round's attention exact / through the copy (ms, by depth): %s",
                got > 0 ? text.c_str() : "not measured");
    }
    const int copy_from = cost_attention.copy_pays_from();
    // A candidate's switch where it follows the split: where its session's exact K/V stops fitting the GPU, no later
    // than where the copy reads faster (as measured).
    auto switch_of = [&](const plan::PlanPoint& p) { return std::min({p.device_positions, copy_from, ctx}); };
    // A split's device and host bytes (the backend's estimate), and the session each candidate leaves room for: the
    // sessions' room the load has, moved by the weights the split gives back or takes and by the passes' buffers
    // (taken to grow with their rows, the fixed part too: it errs toward narrower), placed as account() places it at
    // the switch this load froze.
    const auto host = physical_host_rooms();
    std::map<int, WeightEstimate> held;
    auto weights_at = [&](int n) -> const WeightEstimate* {
      if (auto it = held.find(n); it != held.end()) return &it->second;
      auto opts = make_open_options(*model_);
      opts.gpu_experts_plus_one = flyx_encode_cap(n);
      flyx_load_estimate e{};
      if (api_->estimate_load(&model_->desc(), &opts, free, total, &e) != 0 || e.cpu_experts) return nullptr;
      return &(held[n] = {e.weights_bytes, offload_host(*model_, e, opts, free, total, /*split_pools=*/true)});
    };
    const auto* now_w = weights_at(have);
    if (!now_w) return keep;
    const auto base_w = *now_w;
    auto place = [&](int n, int rows) {
      plan::LoadFitCandidate c;
      const auto* w = weights_at(n);
      if (!w) return c;
      const int64_t ws = int64_t(double(ws_now) * double(rows) / double(prefill_chunk_));
      const int64_t grows = int64_t(w->device) - int64_t(base_w.device) + ws - int64_t(ws_now);
      const int64_t room = int64_t(budget_.sessions_room) - grows;
      const auto host_left = Fitter::host_after_reopen(host, base_w.host, w->host, at.ram);
      if (room <= 0 || !host_left) return c;
      flyx_seq_layout l{};
      flyx_seq_size s{};
      if (!plan::place_in_room(api_, bm_, at, budget_, uint64_t(room), host_left->pinned, &l, &s, ctx,
                               budget_.layout.strata_from, host_left->pageable))
        return c;
      c.point.experts = n;
      c.point.device_positions = std::min(l.device_positions, l.max_ctx);
      c.point.hosted = l.method == FLYX_KV_READ_ALL ? 0 : std::min(l.copy_host, s.copies);
      c.point.strata_from = switch_follows ? switch_of(c.point) : s.strata_from;
      c.point.rows = rows;
      c.point.qsa_round = double(s.qsa_round_bytes);
      c.point.qsa_prompt = double(s.qsa_prompt_bytes);
      c.point.max_ctx = l.max_ctx;
      c.fits = true;
      return c;
    };
    // The load's own first (the incumbent, at the switch it froze: today's plan), then each width from the passes the
    // ladder cut (or the load's) to 4,096 rows with the splits from the load's down: past a split whose session hosts
    // no copy and reads every position below the switch on the GPU, fewer experts only add cold reads.  Where the
    // switch follows the split, the load's own split at its own switch too.
    std::vector<plan::LoadFitCandidate> cands{place(have, prefill_chunk_)};
    if (!cands[0].fits) return keep;
    {
      flyx_seq_size sz{};
      if (api_->seq_size(bm_, &budget_.layout, &sz) == 0) cands[0].point.strata_from = sz.strata_from;
    }
    // Where the switch follows the split, fewer experts move it on (rows below it read exactly) until the device's part
    // holds the chat the prior prices: past that, they too only add cold reads.
    const int chat_held = switch_follows ? std::min(ctx, plan::LoadFitGuard{}.chat_end) : 0;
    std::vector<int> widths;
    for (int r : {std::max(cut_from, prefill_chunk_), 1024, 2048, 4096}) {
      const int align = std::max(1, prefill_align_);
      const int a = std::max(align, r / align * align);
      if (a >= prefill_chunk_ && a <= ctx && std::find(widths.begin(), widths.end(), a) == widths.end())
        widths.push_back(a);
    }
    for (int rows : widths)
      for (int n = have; n >= 0; --n) {
        if (n == have && rows == prefill_chunk_ && !switch_follows) continue;
        const plan::LoadFitCandidate c = place(n, rows);
        if (!c.fits) continue;
        cands.push_back(c);
        if (c.point.hosted == 0 && c.point.device_positions >= std::min(ctx, std::max(c.point.strata_from, chat_held)))
          break;
      }
    plan::LoadFitGuard guard;
    guard.long_weight = cost_long;
    guard.round_ms = cost_round_ms;
    guard.round_at = cost_round_at;
    // A drafter's and prompt lookup's verify rounds: their rows (load_fit.h).
    for (size_t i = 0; i < plans_.widths.size() && i < plans_.drafters.size(); ++i)
      if (plans_.drafters[i] >= 0 && plans_.widths[i] > 0)
        guard.round_rows = std::max(guard.round_rows, std::min(FLYX_MAX_ROWS, plans_.widths[i] + 1));
    for (int k : plans_.given_widths) guard.round_rows = std::max(guard.round_rows, std::min(FLYX_MAX_ROWS, k + 1));
    std::vector<plan::LoadFitPriced> priced;
    const int pick = plan::choose_load_fit(shape, link, cands, 0, ctx, guard, &priced, cost_attention);
    if (pick < 0) return keep;
    if (check && pick != 0) *check = CostCheck{shape, link, guard, cands[0], ctx};
    const auto text = [&](int i) {
      const plan::PlanPoint& p = cands[size_t(i)].point;
      const plan::LoadFitPriced& c = priced[size_t(i)];
      char s[640];
      std::snprintf(s, sizeof(s),
                    "%d experts, %d-row passes, %d of the copies hosted, %d positions on the GPU, the switch at %d: a "
                    "fresh %d-token request %.1f s (prompt %.1f s); a chat to %d tokens %.2f s (fresh prompt %.0f ms, "
                    "turns' %.0f ms, %.2f ms a token, the first turn's %.2f, the last's %.2f; at uniform routing "
                    "%.2f, %.2f, %.2f)",
                    p.experts, p.rows, p.hosted, p.device_positions, p.strata_from, ctx, c.full.total() / 1e3,
                    c.full.prefill_ms / 1e3, guard.chat_end, c.chat_ms / 1e3, c.fresh_prefill_ms, c.turns_prefill_ms,
                    c.chat_ms_per_token, c.first_ms_per_token, c.last_ms_per_token, c.chat_uniform, c.first_uniform,
                    c.last_uniform);
      return std::string(s);
    };
    log::info("flyx: cost fit (%zu candidates; the link %.1f GB/s, the CPU's dots %.1f GB/s; the calibration's rounds "
              "route %.2fx the profile's, not applied; a plain round %.2f ms at %d positions; the long request "
              "weighed %.2f): %s %s", cands.size(), link.bytes_per_ms / 1e6, dot / 1e9, route_scale, cost_round_ms,
              cost_round_at, guard.long_weight, pick == 0 ? "keeps" : "takes", text(pick).c_str());
    if (pick != 0) log::info("flyx: cost fit: the load's own: %s", text(0).c_str());
    if (opt_.verbose) {  // how the pick moves with the prior
      std::string by;
      for (double w : {0.0, 0.01, 0.1, 0.5, 1.0}) {
        plan::LoadFitGuard g = guard;
        g.long_weight = w;
        const int k = plan::choose_load_fit(shape, link, cands, 0, ctx, g, nullptr, cost_attention);
        if (k >= 0)
          by += " " + std::to_string(w).substr(0, 4) + ": " + std::to_string(cands[size_t(k)].point.experts) + "/" +
                std::to_string(cands[size_t(k)].point.rows) + "/" + std::to_string(cands[size_t(k)].point.strata_from);
      }
      log::info("flyx: cost fit by the long request's weight (experts/rows/switch):%s", by.c_str());
    }
    if (pick == 0) return keep;
    const plan::PlanPoint& p = cands[size_t(pick)].point;
    return CostPick{p.experts, p.rows, switch_follows ? p.strata_from : -1};
  };

  // The fit before the first open, its drafter's (below); a later drafter of the file's list (#114) fits again from
  // the caller's caps (restart_fit).
  start = StartState{resident_experts, resident_layers, prefill_cap_, ple_placement, vdev, opt_.vision_device,
                     load_adjustments_, cur_dw};
  // The drafter is the load's: no other is tried.  A kept MTP (mtp_kept) is a list of one, none after it.
  bool settled = !(recommended || mtp_kept) || !opt_.elastic_load;
  // Where the estimate already puts plain decoding's split on the CPU's arithmetic (or the target-only QSA load did)
  // and leaves it no room beside a drafter the load chose (a kept MTP, a file's list), no split keeps the drafter's
  // tokens plain decoding's and the mapped path is refused (mapped_path_refused): the load takes the file's next
  // drafter at once (the loop's fast failure; none after a kept MTP), without uploading the weights for plain
  // decoding's own load and the drafter's probe, which would end there too.  A drafter the caller named keeps the
  // probes: they find the split its refusal names (--gpu-experts N), one both loads take, which an estimate cannot.
  auto drop_by_estimate = [&] {
    if (settled || probe != Probe::none || !mapped_path_refused()) return false;
    fast_fail_err = "no room beside the drafter for plain decoding's split, " +
                    split_name(plain_experts ? plain_experts->experts : -1) +
                    " by the load's estimate, whose cold experts take the CPU's arithmetic";
    return true;
  };
  auto fit_before_open = [&] {
    fit_ctx = joint_ctx;
    fast_fail_err.clear();
    has_full_width_sample_ = true;
    compute_least = compute_wide = 0;
    price_widths_ran = false;
    width_pricing_input.reset();
    priced_cut = false;
    // Beside a drafter, where a split would leave experts to the CPU, the split plain decoding keeps is the target's joint
    // split: plain decoding's own load takes it (below), and fit_weights holds the drafter to it.
    if (!plain_probe_experts && joint_split && joint_estimate && model_->drafters() > 0 && !cold_path_mapped)
      plain_experts = ExpertArithmetic{*joint_split, joint_estimate->cpu_experts != 0};

    // Pre-flight backend-reported VRAM check (avoids wasting seconds uploading weights that cannot fit).
    if (opt_.elastic_load && api_->estimate_load) {
      uint64_t free_vram = 0, total_vram = 0;
      query_vram(&free_vram, &total_vram);
      if (total_vram > 0 && free_vram > 0) {
        const uint64_t reserve = device_reserve(total_vram);
        for (;;) {
          flyx_load_estimate est{};
          if (!query_estimate(free_vram, total_vram, &est)) break;
          uint64_t room = free_vram - std::min(reserve, free_vram);
          const uint64_t runtime = runtime_at(est, fit_rows(est, free_vram));
          if (runtime > room || est.weights_bytes > room - runtime) {
            if (step_down(/*comfort_only=*/false, &est, free_vram, total_vram) ||
                fit_weights(est, free_vram, total_vram, false, 0))
              continue;
            // The estimate already finds no room for plain decoding's split beside the drafter: no upload tries it.
            if (kept_split_for_drafter && plain_experts &&
                take_mapped_path(split_name(plain_experts->experts) + " by the load's estimate, which leaves it no room"))
              continue;
            if (kept_split_for_drafter && plain_experts && drop_by_estimate()) return;
            // Neither stepping down optional components nor offloading weights fits fit_ctx.  Where the backend's
            // session estimate scales with context (e.g., GPU-resident K/V on QSA models), find the longest context
            // that fits at the minimum host-feasible GPU weights: fail fast on an explicit --ctx N naming that max,
            // shorten fit_ctx under --ctx max so it never trails an explicit --ctx N, and under default context
            // shorten fit_ctx when whole weights do not fit on the GPU either.
            const bool ple_may_move = ple && ple_placement == FLYX_PLE_AUTO && est.ple_placement == FLYX_PLE_GPU;
            if (est.session_bytes && fit_ctx > plan::kLeastCtx && !ple_may_move &&
                !(kept_split_for_drafter && probe == Probe::none)) {
              auto est_for = [&](int ctx, int exp_cap, int lay_cap) -> std::optional<flyx_load_estimate> {
                flyx_open_options oo = make_open_options(*model_);
                oo.max_ctx = ctx;
                if (exp_cap >= 0) oo.gpu_experts_plus_one = flyx_encode_cap(exp_cap);
                if (lay_cap >= 0) oo.gpu_layers_plus_one = flyx_encode_cap(lay_cap);
                flyx_load_estimate e{};
                if (api_->estimate_load(&model_->desc(), &oo, free_vram, total_vram, &e) != 0) return std::nullopt;
                return e;
              };
              auto host_avail_now = [&] {
                const auto ram = os::host_memory();
                return plan::ResidencyFitter::host_rooms(ram, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_)
                    .minus(session_host_least);
              };
              plan::ResidencyFitter::HostRoom hrooms = host_avail_now();
              auto classify_for = [&](const flyx_load_estimate& e, int exp_cap, int lay_cap) {
                const int exp = exp_cap < 0 ? e.experts_per_layer : exp_cap;
                const int lay = lay_cap < 0 ? e.dense_layers : lay_cap;
                uint64_t mapped_only = UINT64_MAX;
                if (hrooms.pinned > hrooms.pageable && Fitter::maps_experts(e) && lay < e.dense_layers) {
                  if (const auto em = est_for(plan::kLeastCtx, exp, e.dense_layers); em && Fitter::maps_experts(*em))
                    mapped_only = em->offload_pinned_bytes;
                }
                return plan::ResidencyFitter::classify_offload(e, {exp, lay}, {e.experts_per_layer, e.dense_layers},
                                                               mapped_only);
              };
              bool reclaimed = false;
              auto host_ok = [&](const flyx_load_estimate& e, int exp_cap, int lay_cap) {
                const auto hb = classify_for(e, exp_cap, lay_cap);
                if (hrooms.fits(hb.pool_pinned, hb.non_pool)) return true;
                if (!reclaimed) {
                  reclaimed = true;
                  ahead.stop();
                  file_.release_pages();
                  hrooms = host_avail_now();
                  const auto hb2 = classify_for(e, exp_cap, lay_cap);
                  return hrooms.fits(hb2.pool_pinned, hb2.non_pool);
                }
                return false;
              };
              const bool beside_drafter = fit_experts && guards_spec_experts() && !probe_split;
              int min_exp = resident_experts, min_lay = resident_layers;
              bool host_capped = false;
              // A split the backend cannot make leaves its experts on the GPU, and its estimate is the one with every
              // expert resident beside the same dense layers (CUDA, where the cold experts' host pages, with any
              // offloaded dense layer's, exceed what the driver may pin and no CPU path takes them: load_layout.cpp;
              // a split it makes can come out a little above it near full residency, with the mapping's own buffers).
              // Host memory takes no such split: taking one as host-feasible put the least split at no resident
              // expert, or at no resident dense layer beside the experts' split, and blamed the GPU (Flash-Next
              // UD-IQ1_S on a 16 GB GPU with 20 GiB of RAM free: experts 291 a layer, then dense layers 0, past the
              // pinned budget together).
              std::optional<flyx_load_estimate> e_whole;
              int e_whole_lay = INT_MIN;
              auto offloads = [&](const flyx_load_estimate& e, int exp_cap, int lay_cap) {
                if (exp_cap < 0 || exp_cap >= e.experts_per_layer) return true;
                if (!e_whole || e_whole_lay != lay_cap) {
                  e_whole = est_for(plan::kLeastCtx, e.experts_per_layer, lay_cap);
                  e_whole_lay = lay_cap;
                }
                return !e_whole || e.weights_bytes != e_whole->weights_bytes;
              };
              if (fit_experts && est.experts_per_layer > 0) {
                const int cur = resident_experts < 0 ? est.experts_per_layer : resident_experts;
                const auto e0 = est_for(plan::kLeastCtx, 0, min_lay);
                if (e0 && beside_drafter && !can_keep_plain_experts(*e0, 0)) {
                  min_exp = plain_experts ? plain_experts->experts : cur;
                } else if (e0 && offloads(*e0, 0, min_lay) && host_ok(*e0, 0, min_lay)) {
                  min_exp = 0;
                } else {
                  int lo = 0, hi = cur, best = cur;
                  while (lo <= hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if (auto em = est_for(plan::kLeastCtx, mid, min_lay);
                        em && offloads(*em, mid, min_lay) && host_ok(*em, mid, min_lay) &&
                        (!beside_drafter || can_keep_plain_experts(*em, mid))) {
                      best = mid;
                      hi = mid - 1;
                    } else {
                      lo = mid + 1;
                    }
                  }
                  min_exp = best;
                  if (min_exp > 0) host_capped = true;
                }
              }
              if (fit_layers && est.dense_layers > 0) {
                const int cur = resident_layers < 0 ? est.dense_layers : resident_layers;
                const auto e0 = est_for(plan::kLeastCtx, min_exp, 0);
                if (e0 && offloads(*e0, min_exp, 0) && host_ok(*e0, min_exp, 0)) {
                  min_lay = 0;
                } else {
                  int lo = 0, hi = cur, best = cur;
                  while (lo <= hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if (auto em = est_for(plan::kLeastCtx, min_exp, mid);
                        em && offloads(*em, min_exp, mid) && host_ok(*em, min_exp, mid)) {
                      best = mid;
                      hi = mid - 1;
                    } else {
                      lo = mid + 1;
                    }
                  }
                  min_lay = best;
                  if (min_lay > 0) host_capped = true;
                }
              }
              // Whether what the driver may pin, not the host room, stopped the split: the next split down fits the
              // host room, but the backend does not make it.
              bool pin_capped = false;
              if (host_capped) {
                auto refused = [&](int exp_cap, int lay_cap) {
                  const auto e = est_for(plan::kLeastCtx, exp_cap, lay_cap);
                  return e && !offloads(*e, exp_cap, lay_cap) && host_ok(*e, exp_cap, lay_cap);
                };
                pin_capped = (fit_experts && min_exp > 0 && min_exp <= est.experts_per_layer &&
                              refused(min_exp - 1, min_lay)) ||
                             (fit_layers && min_lay > 0 && min_lay <= est.dense_layers && refused(min_exp, min_lay - 1));
              }
              auto fits_est = [&](const flyx_load_estimate& e) {
                const uint64_t rt = runtime_at(e, fit_rows(e, free_vram));
                return rt <= room && e.weights_bytes <= room - rt && host_ok(e, min_exp, min_lay);
              };
              const auto e_min_least = est_for(plan::kLeastCtx, min_exp, min_lay);
              const auto e_min_full = est_for(fit_ctx, min_exp, min_lay);
              // Distinguish true GPU-resident K/V growth (e.g. QSA) from both tiny per-token non-KV metadata (such as
              // CUDA's 4 B/token oracle array or FP8 scale vectors on host-tierable models) and bounded sliding-window
              // K/V rings (window_kv_bytes_per_position).  Sliding-window layers (target and draft alike, e.g. DSpark)
              // stay GPU-resident and grow up to `window + span` before capping as a fixed ring, so probing below the
              // window (e.g. --ctx 4096 on Inkling-2-Mini with 40 SWA layers and window 4096) would falsely treat
              // bounded SWA growth as unbounded GPU-only global K/V and fast-fail shorter contexts where longer
              // contexts load.
              int max_swa_window = 0;
              const flyx_model_desc& desc = model_->desc();
              for (int i = 0; i < desc.n_states; ++i)
                if (desc.states[i].kind == FLYX_STATE_KV && desc.states[i].window > max_swa_window)
                  max_swa_window = desc.states[i].window;
              int probe_lo = plan::kLeastCtx, probe_hi = fit_ctx;
              const int swa_span = std::max<int>(4096, std::max(opt_.prefill_chunk, max_auto_prefill_rows()) + 1024);
              if (max_swa_window > 0 && max_swa_window <= (INT_MAX / 2) - swa_span) {
                probe_lo = std::max<int>(plan::kLeastCtx, max_swa_window + swa_span);
                probe_hi = probe_lo + std::max<int>(plan::kLeastCtx, 4096);
              } else if (e_min_full && e_min_full->window_kv_bytes_per_position > 0) {
                probe_lo = std::max<int>(plan::kLeastCtx, 4096 + swa_span);
                probe_hi = probe_lo + std::max<int>(plan::kLeastCtx, 4096);
              }
              const auto e_probe_lo = probe_lo == plan::kLeastCtx ? e_min_least : est_for(probe_lo, min_exp, min_lay);
              const auto e_probe_hi = probe_hi == fit_ctx ? e_min_full : est_for(probe_hi, min_exp, min_lay);
              const uint64_t sess_growth = e_probe_lo && e_probe_hi &&
                                                   e_probe_hi->session_bytes > e_probe_lo->session_bytes
                                               ? e_probe_hi->session_bytes - e_probe_lo->session_bytes
                                               : 0;
              const uint64_t per_tok = sess_growth / uint64_t(probe_hi - probe_lo);
              const uint64_t kv_thresh =
                  std::max<uint64_t>(128, e_min_full ? e_min_full->target_kv_bytes_per_position / 2 : 0);
              const bool gpu_only_kv =
                  e_min_least && e_min_full && e_probe_lo && e_probe_hi && per_tok >= kv_thresh;
              // Also where host memory held none of the splits the GPU holds (the fit above: host_limited) with K/V
              // the GPU keeps only part of (QSA's host store, tiered K/V): the split the open takes, below.
              const bool host_split_only = !gpu_only_kv && fitter.host_limited() && e_min_least && e_min_full;
              if (gpu_only_kv || host_split_only) {
                int max_fit_ctx = 0;
                if (gpu_only_kv && fits_est(*e_min_least)) {
                  int lo = 1, hi = (fit_ctx - 1) / plan::kLeastCtx;
                  while (lo <= hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if (auto em = est_for(mid * plan::kLeastCtx, min_exp, min_lay); em && fits_est(*em)) {
                      max_fit_ctx = mid * plan::kLeastCtx;
                      lo = mid + 1;
                    } else {
                      hi = mid - 1;
                    }
                  }
                }
                const bool offloaded =
                    (fit_experts && min_exp >= 0 && min_exp < e_min_full->experts_per_layer) ||
                    (fit_layers && min_lay >= 0 && min_lay < e_min_full->dense_layers);
                const int min_rows = (opt_.prefill_chunk > 0 || (drafter_named && probe != Probe::plain))
                                         ? fit_rows(*e_min_full, free_vram)
                                         : std::min(kElasticMinPrefill, max_auto_prefill_rows());
                const uint64_t cached_slack = extra_measured ? 0 : session_extra;
                // Host memory stops fit_ctx where the GPU would hold it with the split host memory cannot take: the
                // device weights with no resident expert (dense layer) past those host memory keeps there, along the
                // backend's one-step slope at the split (it prices a split past what it may pin as the whole weights:
                // offloads).  Where even that leaves the context too little, the GPU stops it, and host memory only
                // the longest context.
                auto host_stops_ctx = [&]() {
                  auto step = [&](bool experts) -> uint64_t {
                    const int n = experts ? e_min_full->experts_per_layer : e_min_full->dense_layers;
                    const int at = experts ? min_exp : min_lay;
                    const int lo = at < n ? at : at - 1;
                    if (lo < 0) return 0;
                    const auto a = experts ? est_for(fit_ctx, lo, min_lay) : est_for(fit_ctx, min_exp, lo);
                    const auto b = experts ? est_for(fit_ctx, lo + 1, min_lay) : est_for(fit_ctx, min_exp, lo + 1);
                    return a && b && b->weights_bytes > a->weights_bytes ? b->weights_bytes - a->weights_bytes : 0;
                  };
                  uint64_t freed = 0;
                  if (fit_experts && min_exp > 0) freed += uint64_t(min_exp) * step(true);
                  if (fit_layers && min_lay > 0) freed += uint64_t(min_lay) * step(false);
                  const uint64_t w0 = e_min_full->weights_bytes > freed ? e_min_full->weights_bytes - freed : 0;
                  const uint64_t rt = runtime_at(*e_min_full, fit_rows(*e_min_full, free_vram));
                  return rt <= room && w0 <= room - rt;
                };
                auto format_fast_fail = [&](bool host_reason) {
                  const uint64_t sess_need = uint64_t(session_at(*e_min_full, min_rows)) + session_extra;
                  const uint64_t prefill_min =
                      e_min_full->prefill_fixed_bytes + uint64_t(min_rows) * e_min_full->prefill_row_bytes;
                  const uint64_t after_weights =
                      room > e_min_full->weights_bytes + prefill_min ? room - e_min_full->weights_bytes - prefill_min : 0;
                  std::string msg;
                  if (host_reason) {
                    const auto hb = classify_for(*e_min_full, min_exp, min_lay);
                    const uint64_t off_need = hb.pool_pinned + hb.non_pool;
                    const uint64_t hroom = hrooms.limiting(hb.pool_pinned, hb.non_pool);
                    msg = "Not enough host memory for " + std::to_string(fit_ctx) +
                          "-token context (offloaded weights need " + gb(off_need) + ", " + gb(hroom) +
                          " available).";
                  } else if (host_capped && host_stops_ctx()) {
                    // Host memory, not the GPU, stops the split: it takes no more of the weights than this, and what
                    // stays on the GPU leaves the session too little.
                    const auto hb = classify_for(*e_min_full, min_exp, min_lay);
                    msg = "Not enough host memory for " + std::to_string(fit_ctx) + "-token context: " +
                          (pin_capped ? "what the GPU driver may pin of it takes " : "it takes ") +
                          gb(hb.pool_pinned + hb.non_pool) + " of the weights at most (" +
                          gb(hrooms.limiting(hb.pool_pinned, hb.non_pool)) + " available), which leaves " +
                          gb(e_min_full->weights_bytes) + " of them on the GPU and " + gb(after_weights) +
                          " of its memory for the context, which needs " + gb(sess_need) + ".";
                  } else {
                    msg = "Not enough VRAM for " + std::to_string(fit_ctx) + "-token context (needs " + gb(sess_need) +
                          ", " + gb(after_weights) + " free after weights).";
                  }
                  if (max_fit_ctx > 0) {
                    msg += " Max supported context: " + std::to_string(max_fit_ctx) + " tokens";
                    if (offloaded)
                      msg += host_capped ? " (with weight offloading, limited by host RAM)" : " (with weight offloading)";
                    msg += ".";
                  } else {
                    msg += host_capped
                               ? " Even a " + std::to_string(plan::kLeastCtx) +
                                     "-token context does not fit (host RAM limits further weight offloading)."
                               : " Even a " + std::to_string(plan::kLeastCtx) +
                                     "-token context does not fit on this GPU.";
                  }
                  return msg;
                };
                if (host_split_only) {
                  // K/V the GPU keeps only part of: after the open the placement trades its GPU positions for host
                  // memory, so the context's estimate refuses nothing here, nor does host memory read before the
                  // model's pages are (it can grow during the read: #132).  Where the least split host memory takes
                  // fits the GPU beside the least context, the open takes it, and the session's placement decides the
                  // context; the whole weights failed on the GPU first (Flash-Next UD-IQ1_S at --ctx 1048576 on a 16 GB
                  // GPU: "Not enough VRAM while loading weights (16.61 GB GPU)").
                  const uint64_t need_least = e_min_least->weights_bytes + runtime_at(*e_min_least, min_rows);
                  const uint64_t least_deficit = need_least > room ? need_least - room : 0;
                  const uint64_t est_slack =
                      std::min<uint64_t>(64ull << 20, e_min_least->weights_bytes / 16) + cached_slack;
                  if (least_deficit <= est_slack) {
                    if (fit_experts && min_exp >= 0 && min_exp < e_min_least->experts_per_layer &&
                        min_exp != resident_experts) {
                      resident_experts = min_exp;
                      const auto n = std::to_string(resident_experts);
                      upsert_adj("gpu_experts", "all", n,
                                 n + " resident experts per layer on average, remaining weights in host memory");
                    }
                    if (fit_layers && min_lay >= 0 && min_lay < e_min_least->dense_layers &&
                        min_lay != resident_layers) {
                      resident_layers = min_lay;
                      const auto n = std::to_string(resident_layers);
                      upsert_adj("gpu_layers", "all", n,
                                 n + " target layers resident on GPU, remaining linear weights streamed from RAM");
                    }
                  }
                  break;
                }
                if (opt_.ctx_given && !opt_.ctx_max) {
                  if (fits_est(*e_min_full)) continue;  // reclaimed host pages made fit_ctx feasible
                  const uint64_t need_min = e_min_full->weights_bytes + runtime_at(*e_min_full, min_rows);
                  const uint64_t vram_deficit = need_min > room ? need_min - room : 0;
                  // Allow borderline deficits within estimate_load's arena rounding (<=64 MiB) + cached session_extra
                  // to proceed to open() + give_back() + plan_memory() rather than falsely rejecting a fitting load.
                  const uint64_t est_slack =
                      std::min<uint64_t>(64ull << 20, e_min_full->weights_bytes / 16) + cached_slack;
                  const bool host_fail = !host_ok(*e_min_full, min_exp, min_lay);
                  if (host_fail || vram_deficit > est_slack)
                    fast_fail_err = format_fast_fail(host_fail && vram_deficit <= est_slack);
                  break;
                }
                if (opt_.ctx_max) {
                  if (max_fit_ctx > 0) {
                    fit_ctx = max_fit_ctx;
                    continue;
                  }
                  const uint64_t need_least = e_min_least->weights_bytes + runtime_at(*e_min_least, min_rows);
                  const uint64_t least_deficit = need_least > room ? need_least - room : 0;
                  const uint64_t est_slack =
                      std::min<uint64_t>(64ull << 20, e_min_least->weights_bytes / 16) + cached_slack;
                  const bool host_fail = !host_ok(*e_min_least, min_exp, min_lay);
                  if (host_fail || least_deficit > est_slack)
                    fast_fail_err = format_fast_fail(host_fail && least_deficit <= est_slack);
                  break;
                }
                // Default context (no --ctx given): keep whole weights on GPU if they fit at plan::kLeastCtx tokens
                // (plan_memory picks the longest GPU context beside them); only when whole weights exceed VRAM do we
                // offload at max_fit_ctx.
                const auto e_cur_least = est_for(plan::kLeastCtx, resident_experts, resident_layers);
                if (!e_cur_least || !fits_est(*e_cur_least)) {
                  if (max_fit_ctx > 0) {
                    fit_ctx = max_fit_ctx;
                    continue;
                  }
                  const uint64_t need_least = e_min_least->weights_bytes + runtime_at(*e_min_least, min_rows);
                  const uint64_t least_deficit = need_least > room ? need_least - room : 0;
                  const uint64_t est_slack =
                      std::min<uint64_t>(64ull << 20, e_min_least->weights_bytes / 16) + cached_slack;
                  const bool host_fail = !host_ok(*e_min_least, min_exp, min_lay);
                  if (host_fail || least_deficit > est_slack)
                    fast_fail_err = format_fast_fail(host_fail && least_deficit <= est_slack);
                }
              }
            }
            break;
          }
          room -= runtime + est.weights_bytes;
          if (req_dw == interfaces::DraftWeightsMode::kAuto && cur_dw == interfaces::DraftWeightsMode::kAuto &&
              meaningful_draft_savings(est) && est.comfort_margin_bytes > room) {
            if (step_down(/*comfort_only=*/true, &est, free_vram, total_vram)) continue;
          }
          // The split stands at the least passes; where the automatic passes do not fit beside it and a session, the
          // first open lowers the least (the ladder's cut, made here rather than by a reload a width), and the room
          // the session's placement leaves widens them back as priced (widen_prefill).  Where the fit took weights
          // off the GPU (dense layers streamed, experts mapped), or kept every weight resident under automatic fitting,
          // too: wider passes take what the session's placement would hold (its K/V positions and low-bit copies on the
          // GPU), which price_widths and the restore price with link + measured compute time; taking them unpriced
          // wherever they happen to fit made one configuration load two ways (Qwen3.8-27B Q4_K_M at --ctx 32768, 59 of
          // 64 layers: 1,024-row passes and 14 of 16 layers' copies in host memory, or 256-row passes with all copies
          // and 2,048 positions on the GPU, by a few MB of free memory).  Not where cold experts run on the CPU (no
          // price: their passes' cost is not link bytes), nor on a split the caller gave.  A cut priced for resident
          // weights (resident_auto) aims at kAutoMaxPrefillRows at most, the most its restore takes where the open
          // widens (wide_prefill: widened passes stop there for every model), whatever the automatic passes' rows (the
          // backend's wider ones: WidePrefill): its target, its compute probe and its message stop there.
          // Track A P3 probe upper-bound fix (FLYX_USE_NEW_PLANNER only): the old
          // prefill_chunk_for free-GB ladder below confused capacity with
          // capability (a tight-VRAM model whose backend allows 4096-row passes
          // was capped at 1024 even where the bills fit). The new bound uses
          // physical/resource ceilings only -- backend_max_prefill_rows(),
          // fit_ctx, and the lcm(base, align) legal grid -- with real memory
          // room verified separately by the backend's own bills at apply time.
          // Default path (flag off) keeps the old ladder byte for byte.
          const int least = fit_rows(est, free_vram);
          const int wide_default = prefill_chunk_for(free_vram - std::min(free_vram, est.weights_bytes),
                                                     wide_prefill_, max_auto_prefill_rows());
          const int wide =
              plan::use_new_planner()
                  ? new_planner_legal_max_prefill_rows(backend_max_prefill_rows(), fit_ctx,
                                                       std::max(1, opt_.prefill_chunk > 0 ? opt_.prefill_chunk : least))
                  : wide_default;
          // An empty lcm(base, align) calibration grid under FLYX_USE_NEW_PLANNER
          // does not abort a feasible load or trigger the drafter ladder; record
          // empty full-width sample status for planner diagnostics without
          // mutating the live request chooser's candidate widths.
          has_full_width_sample_ = !(plan::use_new_planner() && wide == 0);
          const int wide_legal = wide;
          const bool link_prices_experts = est.cold_path != plan::kCpuPath && !est.cpu_experts;
          const bool fit_off_gpu =
              link_prices_experts &&
              ((fit_layers && resident_layers >= 0 && resident_layers < est.dense_layers) ||
               (fit_experts && resident_experts >= 0 && resident_experts < est.experts_per_layer));
          const bool resident_auto = target_resident_auto && link_prices_experts;
          const int cut_wide = resident_auto ? std::min(wide_legal, kAutoMaxPrefillRows) : wide_legal;
          const int effective_wide = std::min(cut_wide, fit_ctx);
          if (est.session_bytes && !opt_.prefill_chunk && (!drafter_named || resident_auto) && least < effective_wide &&
              !prefill_cap_ && (runtime_at(est, wide_legal) - runtime > room || fit_off_gpu || resident_auto)) {
            prefill_cap_ = least;
            passes_before_cut = cut_wide;
            priced_cut = resident_auto;
            upsert_adj("prefill_chunk", std::to_string(cut_wide), std::to_string(least),
                       "Prefill passes of " + std::to_string(least) + " rows instead of " + std::to_string(cut_wide) +
                           " (a slower prompt)");
            if (link_prices_experts && api_->link_rate) {
              compute_least = least;
              compute_wide = effective_wide;
              const int exp_bucket = offload_bucket(resident_experts, est.experts_per_layer);
              const int lay_bucket = offload_bucket(resident_layers, est.dense_layers);
              const std::string next_key =
                  "flyx pass compute 2|files " + std::to_string(files_id_) + "|backend " +
                  sanitize_key_field(backend_name_) + "|device " + sanitize_key_field(device_.name) + " " +
                  std::to_string(device_.mem_total) + " sm " + std::to_string(device_.sm_major) + "." +
                  std::to_string(device_.sm_minor) + " sms " + std::to_string(device_.sm_count) + "|driver " +
                  sanitize_key_field(os::gpu_driver_version()) + "|abi " +
                  std::to_string(api_ ? api_->abi_version : FLYX_BACKEND_ABI_VERSION) + "|build " +
                  sanitize_key_field(backend_build_) +
                  "|kv " + std::to_string(opt_.kv) + "|act " + sanitize_key_field(opt_.activations) + "|drafter " +
                  sanitize_key_field(opt_.drafter) + ":" + interfaces::draft_weights_name(cur_dw) + "|offload " +
                  std::to_string(exp_bucket) + ":" + std::to_string(lay_bucket) + "|opts " +
                  sanitize_key_field(clean_backend_opts);
              if (next_key != pass_compute_key) {
                pass_compute_key = next_key;
                pass_compute.points.clear();
                pass_compute_measured = false;
                pass_compute_loaded_from_disk = false;
                if (const auto cached = read_pass_compute(room_dir, pass_compute_key)) {
                  pass_compute = *cached;
                  pass_compute_loaded_from_disk = true;
                  if (opt_.verbose) {
                    std::string pts;
                    for (const auto& pt : pass_compute.points)
                      pts += (pts.empty() ? "" : ", ") + std::to_string(pt.rows) + "r=" +
                             std::to_string(int(std::lround(pt.ms))) + "ms";
                    log::info("flyx: prefill pass compute (%s) from cache %s", pts.c_str(), room_dir.c_str());
                  }
                }
              }
            }
            if (link_prices_experts) {
              width_pricing_input = WidthPricingInput{est, free_vram, total_vram, resident_experts, wide_legal,
                                                      clean_backend_opts};
              price_widths(est, free_vram, total_vram, least, effective_wide, /*vary_rows=*/true);
            } else if (qsa_stage_auto) {
              price_widths(est, free_vram, total_vram, least, effective_wide, /*vary_rows=*/false);
            }
          } else if (est.session_bytes && qsa_stage_auto && effective_wide > 0) {
            price_widths(est, free_vram, total_vram, least, effective_wide, /*vary_rows=*/false);
          }
          break;
        }
      }
    }
    // The joint fit (core/plan/joint_fit.h): fewer experts than the weights' fit where the session's K/V and low-bit
    // copies beside them save the rounds more link bytes.  Plain decoding takes the target's split.  A drafter's load
    // takes its own where the split changes no token (mapped experts: its weights and the rows its rounds verify);
    // beside CPU experts it keeps plain decoding's (fit_weights, above).
    if (opt_.elastic_load && fit_experts && joint_split && api_->estimate_load) {
      int split = *joint_split;
      std::vector<plan::JointCandidate> all;
      if (guards_spec_experts() && plain_experts && plain_experts->cpu_arithmetic) {
        split = plain_experts->experts;
      } else if (model_->drafters() > 0 && joint_estimate && !joint_estimate->cpu_experts) {
        // One row's cold experts, as plain decoding's: uniform routing counts a drafter's rows as if each chose its own,
        // where consecutive tokens route much alike (a marginal NVFP4 expert saves a DSpark w3 round on PCIe 5.0 x16
        // 3.0-4.4 ms a GB, RFC 1.5: about 0.19 link bytes a byte of residency, against 0.45 at four independent rows
        // and 0.13 at one), so it would keep experts whose room the copies make better use of.
        const auto j = joint_fit_of(*model_, 1, tiers.method, tiers.method_arg, &all,
                                    /*require_same_arithmetic=*/true);
        if (!j) return;  // keep the weight fit when no joint candidate preserves the target's arithmetic
        split = j->first;
      }
      if (resident_experts < 0 || split < resident_experts) {
        flyx_load_estimate whole{};
        const auto oo = make_open_options(*model_);
        const bool whole_known =
            api_->estimate_load(&model_->desc(), &oo, device_.mem_free, device_.mem_total, &whole) == 0;
        if (whole_known && split < whole.experts_per_layer) {
          resident_experts = split;
          joint_lowered_ = true;
          const auto n = std::to_string(split);
          upsert_adj("gpu_experts", "all", n,
                     n + " resident experts per layer on average, the rest of the GPU for the context's K/V and its "
                         "low-bit copies");
          if (opt_.verbose && !all.empty()) log::info("flyx: joint fit beside the drafter: %s", joint_text(all, split).c_str());
        }
      }
    }
  };
  init_room_cache();
  // cost_switch beside a drafter or prompt lookup: the target alone first, with plain decoding's plans alone (no
  // lookup rounds, whose buffers take room), fitted as plain decoding's own load fits it (its cost fit, the reopen at
  // the split it picks and the check of the plan placed there), whose switch the load then takes, pinned: one switch
  // for plain decoding, prompt lookup and a drafter, so the same tokens (AGENTS.md rule 4).  The load's own split and
  // passes are its own fit's, at that switch.
  bool cost_lookup = false;  // the caller's prompt lookup, off while the target fits alone
  // The record's key: the request prior, target file, device, context asked, K/V and backend options, and the
  // target's own estimate's switch (the free memory the load starts from, as the estimate reads it).
  const bool cost_switch_eligible = cost_fit_on && cost_switch_on && opt_.elastic_load && fit_experts &&
                                    opt_.prefill_chunk <= 0 &&
                                    interfaces::backend_opt_get_switch(clean_backend_opts).empty();
  if (cost_switch_eligible && !room_dir.empty()) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(os::to_path(path), ec);
    const auto time = ec ? 0 : int64_t(std::filesystem::last_write_time(os::to_path(path), ec).time_since_epoch().count());
    std::ostringstream key;
    key << "flyx cost fit 5|cost_fit_long=" << std::hexfloat << cost_long << std::defaultfloat << '|' << path << '|'
        << (ec ? 0 : size) << '|' << time << '|' << device_.name << '|' << device_.mem_total << "|ctx "
        << initial_max_ctx << (opt_.ctx_max ? " max" : "") << "|kv " << tiers.method << '/' << tiers.method_arg
        << " dtype " << opt_.kv << " gpu " << opt_.kv_gpu << " ram " << opt_.kv_ram << " copy " << opt_.kv_copy_gpu
        << "|vram " << opt_.vram_reserve << " ram " << opt_.ram_reserve << "|auto_from " << auto_from << '|'
        << clean_backend_opts;
    cost_key = key.str();
  }
  // A drafter's or prompt lookup's own record's key ("" for plain decoding's load, or where none is kept).
  const auto own_cost_key = [&]() -> std::string {
    const bool plain_now = model_->drafters() == 0 && !(opt_.lookup && opt_.speculative);
    if (cost_key.empty() || plain_now) return {};
    return cost_key + "|drafter " + opt_.drafter + " " + std::to_string(model_->drafters()) + "|lookup " +
           std::to_string(int(opt_.lookup && opt_.speculative)) + "|rows " +
           std::to_string(plan::expected_round_rows(*model_, opt_.speculative, opt_.width, opt_.adaptive)) +
           "|width " + std::to_string(opt_.width) + "|adapt " + std::to_string(int(opt_.adaptive));
  };
  // the cost fit has priced this load once (below), or the record decided it
  bool cost_placed = false;
  std::optional<CostCheck> cost_check;  // what the plan the cost fit's reopen places is priced against
  bool cost_switch_pinned = false;      // the cost fit pinned the switch (strata_from) for its reopen
  auto apply_cost_records = [&]() -> bool {
    const bool plain_now = model_->drafters() == 0 && !(opt_.lookup && opt_.speculative);
    if (CostRecord own; !cost_key_own.empty() && load_cost_record(room_dir, cost_key_own, &own)) {
      // A drafter's or prompt lookup's load as recorded: plain decoding's switch, its own split and passes.
      const auto recorded = std::to_string(own.strata_from);
      clean_backend_opts = interfaces::backend_opt_strip_switch(clean_backend_opts);
      clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + "strata_from=" + recorded;
      target_switch = own.strata_from;
      cost_from_record = true;
      cost_own_hit = true;
      cost_placed = true;
      if (own.pick) {
        resident_experts = own.experts;
        cost_rows_ = own.rows;
        const auto ns = std::to_string(own.experts);
        upsert_adj("gpu_experts", "all", ns, ns + " resident experts per layer on average (the cost fit, as recorded)");
        // (No model is open yet: the automatic pass size is not known here, so the adjustment says "auto".)
        upsert_adj("prefill_chunk", "auto", std::to_string(own.rows),
                   "Prefill passes of " + std::to_string(own.rows) + " rows (the cost fit, as recorded)");
      }
      upsert_adj("strata_from", "auto", recorded,
                 "K/V read exactly up to " + recorded + " tokens, plain decoding's switch (the cost fit, as recorded)");
      log::info("flyx: cost fit: this load's decision as recorded: %s, the switch at %s",
                own.pick ? ("a split of " + std::to_string(own.experts) + " experts, " + std::to_string(own.rows) +
                            "-row passes").c_str()
                         : "its own split",
                recorded.c_str());
      return true;
    }
    if (CostRecord r; !cost_key.empty() && load_cost_record(room_dir, cost_key, &r)) {
      // A drafter's or prompt lookup's load takes plain decoding's switch from it; plain decoding's load its split,
      // passes and switch, without the ladder's attempts or the fit.
      const auto recorded = std::to_string(r.strata_from);
      clean_backend_opts = interfaces::backend_opt_strip_switch(clean_backend_opts);
      clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + "strata_from=" + recorded;
      target_switch = r.strata_from;
      cost_from_record = true;
      cost_placed = plain_now;
      if (plain_now && r.pick) {
        resident_experts = r.experts;
        cost_rows_ = r.rows;
        const auto ns = std::to_string(r.experts);
        upsert_adj("gpu_experts", "all", ns,
                   ns + " resident experts per layer on average, the rest of the GPU for the context's low-bit copies "
                        "and K/V (the cost fit, as recorded)");
        upsert_adj("prefill_chunk", "auto", std::to_string(r.rows),
                   "Prefill passes of " + std::to_string(r.rows) + " rows (the cost fit, as recorded)");
        upsert_adj("strata_from", "auto", recorded,
                   "K/V read exactly up to " + recorded + " tokens, where the cost fit's split keeps it on the GPU (as "
                   "recorded)");
      } else if (!plain_now) {
        upsert_adj("strata_from", "auto", recorded,
                   "K/V read exactly up to " + recorded + " tokens, plain decoding's switch (the cost fit, as recorded)");
      }
      log::info("flyx: cost fit: plain decoding's decision as recorded for this target, device, options and context: %s",
                r.pick ? ("a split of " + std::to_string(r.experts) + " experts, " + std::to_string(r.rows) +
                          "-row passes, the switch at " + recorded).c_str()
                       : ("its own split, the switch at " + recorded).c_str());
      return true;
    }
    return false;
  };
  cost_key_own = own_cost_key();
  const bool plain_only = model_->drafters() == 0 && !(opt_.lookup && opt_.speculative);
  if (!apply_cost_records() && cost_switch_eligible && !plain_only &&
      auto_from < initial_max_ctx) {  // a switch that matters: a copy
    interfaces::ModelOptions base = mo;
    base.drafter = "none";
    base.speculative = false;
    std::string why;
    if (auto plain = interfaces::open_model(file_, base, &why)) {
      cost_before = CostProbeState{resident_experts, resident_layers, prefill_cap_, ple_placement, vdev,
                                   opt_.vision_device, load_adjustments_};
      cost_drafted = std::move(model_);
      model_ = std::move(plain);
      cost_lookup = opt_.lookup;
      opt_.lookup = false;  // plain decoding's own plans alone (their workspace is the room the fit prices)
      log::info("flyx: cost switch: the target alone first, for the switch plain decoding's load takes");
    }
  }
  refresh_cost_for_drafter = [&] {
    const bool had_own_hit = cost_own_hit;
    if (cost_drafted) {
      cost_drafted.reset();
      cost_before.reset();
      opt_.lookup = cost_lookup;
    }
    cost_key_own = own_cost_key();
    cost_from_record = false;
    cost_own_hit = false;
    cost_placed = false;
    cost_check.reset();
    cost_switch_pinned = false;
    cost_rows_ = 0;
    cost_round_ms = 0;
    cost_round_at = 0;
    erase_adj("prefill_chunk");
    if (had_own_hit) {
      resident_experts = caps_experts;
      erase_adj("gpu_experts");
    }
    if (target_switch < 0 && interfaces::backend_opt_get_switch(base_backend_opts).empty()) {
      clean_backend_opts = interfaces::backend_opt_strip_switch(clean_backend_opts);
      erase_adj("strata_from");
    }
    apply_cost_records();
  };
  fit_before_open();
  t[4] = os::now_ms();
  int retry_wide_rows = 0;
  bool joint_placed = false;  // the joint fit has priced this load's real placement once (below)
  // Plain decoding's decision (the probe's included, which loads the target alone without lookup), for the record.
  auto record_cost = [&](const CostRecord& r) {
    const bool plain = model_->drafters() == 0 && !(opt_.lookup && opt_.speculative);
    store_cost_record(room_dir, plain ? cost_key : cost_key_own, r);  // an empty key keeps nothing
  };
  plan::KvTiers loaded_tiers = tiers;  // the attempt that loaded

  // The file's recommended drafters (the caller naming none), the longest context first: past the first, each in turn
  // while memory cut the context the load got short of the one asked (the GPU's; or host memory's, unless --kv-gpu
  // and --kv-ram fixed both parts of the K/V, which cut any drafter's alike), or while the fit streamed some of the
  // target's layers from RAM to reach it; the load keeps the drafter of the longest, of equal ones the one with the
  // most target layers on the GPU (every layer a token streams over the bus costs it more than the drafters' speeds
  // differ: Qwen3.8-27B UD-IQ4_XS on a headless 16 GB card, DSpine at 115 tok/s with 57 of 64 layers on the GPU, MTP
  // at 164 with all of them), then the earlier (the faster: the list's order).  A drafter that does not open or load at
  // all is passed over, as is one the backend refuses once another loaded; when none loads, none drafts (prompt
  // lookup), as for a file recommending none.  A load without the elastic fit takes the first as named.
  struct Drafted {
    std::string drafter;
    int ctx = 0;
    int layers = INT_MAX;  // the target layers on the GPU where the fit streamed the rest (INT_MAX: all of them)
    interfaces::DraftWeightsMode dw = interfaces::DraftWeightsMode::kAuto;
    std::vector<LoadAdjustment> adjustments;
    interfaces::VisionDeviceMode vdev = interfaces::VisionDeviceMode::kDisk;
    std::string vision_device;
    int ple_placement = 0;
    bool restored = false;  // loaded again as the best: at most once
  };
  std::vector<Drafted> drafted;  // the loads made so far, one per drafter of the list
  size_t next_drafter = 0;
  std::unique_ptr<interfaces::Model> next_model;  // later_drafters[next_drafter]'s, opened ahead (next_opens)
  // settled (above): the drafter is the load's, no other tried.
  bool restoring = false;  // the list tried: the best loaded is loading again
  auto tear_down = [&] {
    step4_clear_plan_cache();
    plan::free_plans(api_, &plans_);
    if (bm_) {
      invalidate_new_planner_wall_quotes(); api_->close(bm_);
      bm_ = nullptr;
    }
    budget_ = plan::Budget{};
    ledger_.set_budget(0);
  };
  auto open_drafter = [&](const std::string& drafter) {
    interfaces::ModelOptions with = mo;
    with.drafter = drafter;
    std::string why;
    return interfaces::open_model(file_, with, &why);
  };
  auto take_drafter = [&](std::unique_ptr<interfaces::Model> next, const std::string& drafter,
                          interfaces::DraftWeightsMode dw, const std::vector<LoadAdjustment>& adjustments) {
    model_ = std::move(next);
    opt_.drafter = drafter;
    cur_dw = dw;
    load_adjustments_ = adjustments;
  };
  auto draft_with = [&](const std::string& drafter, interfaces::DraftWeightsMode dw,
                        const std::vector<LoadAdjustment>& adjustments) {
    auto next = open_drafter(drafter);
    if (!next) return false;
    take_drafter(std::move(next), drafter, dw, adjustments);
    return true;
  };
  // Whether a drafter of the list not yet tried opens: the next that does, opened, the ones before it passed over.
  auto next_opens = [&] {
    while (!next_model && next_drafter < later_drafters.size())
      if (!(next_model = open_drafter(later_drafters[next_drafter]))) ++next_drafter;
    return next_model != nullptr;
  };
  // What a drafter's own cost fit decided beside it (its passes, its switch where it pinned one): not another's.
  auto cost_fit_own = [&](const LoadAdjustment& a) {
    return (cost_rows_ > 0 && a.kind == "prefill_chunk") || (cost_switch_pinned && a.kind == "strata_from");
  };
  // The next drafter of the list that opens, else back to the best loaded (each once), else none (true: a load to
  // make).  Each drafter's load has the AUTO probe's whole budget: a load set aside spends none of the one kept.
  auto next_or_longest = [&]() -> bool {
    strata_spent_ms_ = 0;
    std::vector<LoadAdjustment> kept = load_adjustments_;
    std::erase_if(kept, [&](const LoadAdjustment& a) { return a.kind == "draft_weights" || cost_fit_own(a); });
    if (next_opens()) {
      take_drafter(std::move(next_model), later_drafters[next_drafter++], req_dw, kept);
      return true;
    }
    for (;;) {
      Drafted* longest = nullptr;
      for (Drafted& d : drafted)
        if (!d.restored && (!longest || d.ctx > longest->ctx || (d.ctx == longest->ctx && d.layers > longest->layers)))
          longest = &d;
      if (!longest) break;
      longest->restored = true;
      const Drafted back = *longest;
      if (!draft_with(back.drafter, back.dw, back.adjustments)) continue;
      restoring = true;  // its load can fail where it loaded before (free memory moved): the next best then
      vdev = back.vdev;
      opt_.vision_device = back.vision_device;
      ple_placement = back.ple_placement;
      return true;
    }
    settled = true;  // the load to make is the last
    if (!draft_with("none", req_dw, kept)) return false;
    drafter_named = false;  // none, chosen by the load: it may shorten prefill passes as for any file
    upsert_adj("drafter", listed, "none",
               "Speculative drafter (" + listed + ") skipped due to tight VRAM; " +
                   (opt_.lookup && opt_.speculative ? "running with prompt lookup" : "running plain decoding"));
    return true;
  };
  // The options every attempt opens with: the caller's, the switch pinned for the load (plain decoding's, whatever
  // the drafter), and the mapped path where this drafter's load took it (take_mapped_path).
  auto fit_options = [&] {
    std::string o = base_backend_opts;
    if (target_switch >= 0) o += std::string(o.empty() ? "" : ",") + "strata_from=" + std::to_string(target_switch);
    if (cold_path_mapped) o += std::string(o.empty() ? "" : ",") + "expert_path=exact";
    else if (!plain_cold_path_pin.empty())
      o += std::string(o.empty() ? "" : ",") + "expert_path=" + plain_cold_path_pin;
    return o;
  };
  // Another drafter of the file's list: the fit's state back at its start (the caller's caps, no probe, no retry, the
  // placed joint step not taken), the drafter's own fit before its open.  The splits, cold-expert path and cost fit the
  // drafter before found are its own: the next drafter's weights fit apart.
  auto restart_fit = [&](bool drafter_changed = false) {
    resident_experts = caps_experts;
    resident_layers = caps_layers;
    fitter = plan::ResidencyFitter{};
    probe = Probe::none;
    probe_split = false;
    plain_loaded = -1;
    plain_loaded_cpu = false;
    drafter_model.reset();
    before_probe.reset();
    kept_for_drafter = false;
    kept_split_for_drafter = false;
    plain_experts = plain_probe_experts;
    session_host_least = 0;
    retry_wide_rows = 0;
    joint_placed = false;
    joint_lowered_ = false;
    context_trades = 0;
    if (drafter_changed) {
      cold_path_mapped = mapped_by_estimate = false;
      plain_cold_path_pin.clear();  // another drafter's verify rows resolve auto anew
      cost_key_own = own_cost_key();
      cost_placed = false;
      cost_check.reset();
      cost_switch_pinned = false;
      cost_rows_ = 0;
      cost_round_ms = 0;
      cost_round_at = 0;
    }
    clean_backend_opts = fit_options();
    std::erase_if(load_adjustments_, [&](const LoadAdjustment& x) {
      return x.kind == "gpu_experts" || x.kind == "gpu_layers" || x.kind == "qsa_stage" ||
             (drafter_changed && x.kind == "expert_path");
    });
    if (drafter_changed) {
      start = StartState{resident_experts, resident_layers, prefill_cap_, ple_placement, vdev, opt_.vision_device,
                         load_adjustments_, cur_dw};
      on_drafter_changed();
    }
    fit_before_open();
  };
  auto advance = [&]() -> bool {
    if (!next_or_longest()) return false;
    restart_fit(/*drafter_changed=*/true);
    return true;
  };
  // The mapped path in place of auto's CPU path beside a named drafter (take_mapped_path): the fit's state back at its
  // start as for another drafter, and the fit before the open again, the drafter's own joint split where no split
  // moves a token.
  auto restart_mapped = [&](const std::string& why) {
    if (!take_mapped_path(why)) return false;
    retry_wide_rows = 0;
    joint_placed = false;
    context_trades = 0;
    fit_before_open();
    return true;
  };

  int asked_ctx = 0;
  flyx_open_options opened_options{};
  std::string opened_backend_opts;
  std::optional<ExpertArithmetic> opened_expert_fit;
  for (;;) {
    if (!fast_fail_err.empty()) {
      const std::string why = fast_fail_err;  // advance fits the next drafter anew, which clears it
      if (!settled && advance()) {
        log::warn("flyx: tight VRAM during load (%s); retrying with the model file's drafter %s", why.c_str(),
                  opt_.drafter.c_str());
        continue;
      }
      *err = why;
      return false;
    }
    opt_.draft_trees = requested_trees || (!opt_.draft_trees_given && opt_.speculative &&
                                           model_->draft_trees_by_default() && tiers.method != FLYX_KV_STRATA);
    const bool trees_by_switch = opt_.draft_trees && !opt_.draft_trees_given && tiers.method == FLYX_KV_AUTO;
    opt_.max_ctx = initial_max_ctx;
    plan::KvTiers attempt_tiers = tiers;
    auto oo = make_open_options(*model_);
    bool ple_host_by_auto = false;  // AUTO's estimate put the table in host memory
    if (ple) {
      if (oo.ple_placement == FLYX_PLE_AUTO) {
        flyx_load_estimate est{};
        uint64_t free = 0, total = 0;
        query_vram(&free, &total);
        if (api_->estimate_load && api_->estimate_load(&model_->desc(), &oo, free, total, &est) != 0)
          return *err = std::string("PLE placement: ") + api_->last_error(), false;
        oo.ple_placement = est.ple_placement ? est.ple_placement :
            interfaces::host_ple_placement(ple->nbytes, ple->read_at != nullptr, oo.ple_host_room, oo.ple_hot_bytes);
        ple_host_by_auto = oo.ple_placement == FLYX_PLE_HOST;
      }
      if (oo.ple_placement == FLYX_PLE_GPU || oo.ple_placement == FLYX_PLE_HOST) ahead.start(file_);
    }

    std::string attempt_err;
    bool ok = true;
    bool oom = false;
    // Passes widen into the room the load leaves (widen_prefill, below) where the split leaves mapped experts on the
    // host (a pass reads the cold ones over the link once) and where every weight is on the device (so a split of all
    // experts does not prefill narrower than one expert fewer).  A fully resident model with --sessions unset keeps
    // room for the default session cap (kDefaultSessions) first and widens only into what remains beyond it, so
    // non-offloading servers keep their original default full_context_sessions.
    bool wide_prefill = false;
    bool fully_resident = false;
    uint64_t open_pinned = 0, open_pageable = 0;
    bool open_cpu_experts = false;  // the estimate leaves cold experts to the CPU path
    opened_expert_fit.reset();
    {
      // Probe before open: the load estimate tests its host backing against available pinned RAM.
      flyx_load_estimate est{};
      uint64_t free = 0, total = 0;
      query_vram(&free, &total);
      if (query_estimate(free, total, &est)) {
        // Gate 4 beside a drafter at a split the caller fixed (--gpu-experts: no fit compares this load's arithmetic
        // with plain decoding's).  expert_path=auto prices the cold-expert path at the round shape the load runs (ABI
        // 76 round_rows: 1 for plain decoding, the drafter's verify rows here) and from rates measured at that shape,
        // so at the same split the drafted load can resolve another path than plain decoding's (mapped at 1-row
        // rounds, the CPU path or the hybrid at wider ones), whose arithmetic gives other tokens.  The drafted load
        // takes plain decoding's path, as plain decoding's own estimate resolves it at this split; another drafter
        // resolves anew.
        if (const std::string asked_path = interfaces::backend_opt_get(clean_backend_opts, "expert_path");
            cold_path_auto && !cold_path_mapped && (asked_path.empty() || asked_path == "auto") && !fit_experts &&
            !plain_probe_experts && probe == Probe::none && model_->drafters() > 0 && est.cold_path > 0) {
          static constexpr const char* kPathNames[] = {"", "mapped", "hybrid", "cpu"};
          std::string open_why;
          int plain_path = 0;
          if (auto plain = open_plain_model(&open_why)) {
            const flyx_open_options plain_oo = estimate_options(*plain);
            flyx_load_estimate plain_est{};
            if (api_->estimate_load(&plain->desc(), &plain_oo, free, total, &plain_est) == 0)
              plain_path = plain_est.cold_path;
          }
          if (plain_path >= 1 && plain_path <= 3 && plain_path != est.cold_path) {
            const char* drafted_name = est.cold_path >= 1 && est.cold_path <= 3 ? kPathNames[est.cold_path] : "?";
            plain_cold_path_pin = kPathNames[plain_path];
            clean_backend_opts +=
                std::string(clean_backend_opts.empty() ? "" : ",") + "expert_path=" + plain_cold_path_pin;
            upsert_adj("expert_path", "auto", plain_cold_path_pin,
                       "Cold experts on plain decoding's path at this split (expert_path=" + plain_cold_path_pin +
                           ") beside --drafter " + opt_.drafter + ": auto at the drafter's " +
                           std::to_string(oo.round_rows) + "-row rounds resolved " + drafted_name +
                           ", whose tokens differ from plain decoding's");
            log::info("flyx: expert_path=%s beside --drafter %s, plain decoding's path at %d resident experts per "
                      "layer (auto at the drafter's %d-row rounds resolved %s)",
                      plain_cold_path_pin.c_str(), opt_.drafter.c_str(), resident_experts, oo.round_rows, drafted_name);
            fit_before_open();
            continue;
          }
        }
        // Check the final options after width pricing, joint fitting and any cached cost-fit decision.
        const int experts = resident_experts < 0 ? est.experts_per_layer : resident_experts;
        if (est.experts_per_layer > 0) opened_expert_fit = ExpertArithmetic{experts, est.cpu_experts != 0};
        if (fit_experts && !plain_probe_experts && probe == Probe::none && guards_spec_experts() && plain_experts &&
            !matches_plain_experts(est, experts)) {
          // An estimated split can disagree with the allocator. Keep the diagnostic probe that finds a split
          // the caller can explicitly give both loads, without accepting an automatic mismatch, except where plain
          // decoding's split is the CPU's by the estimate, the mapped path is refused and the drafter is the load's
          // choice: it goes at once (drop_by_estimate).
          if (experts != plain_experts->experts) {
            kept_split_for_drafter = true;
            if (drop_by_estimate() || begin_plain_probe()) continue;
          }
          if (restart_mapped(split_name(plain_experts->experts) + ", whose arithmetic the retained placement changes"))
            continue;
          fast_fail_err =
              "The placement beside the drafter changes the cold experts' CPU arithmetic." + split_for_drafter(-1);
          continue;
        }
        open_pinned = est.offload_pinned_bytes;
        open_pageable = est.offload_pageable_bytes;
        open_cpu_experts = est.cpu_experts != 0;
        if (!opt_.prefill_chunk && (!prefill_cap_ || priced_cut || retry_wide_rows > prefill_cap_) &&
            probe != Probe::plain) {
          // Mapped experts read a pass's cold banks over the link once a pass; the CPU path stages every cold bank for
          // every pass (hybrid_moe.cpp: streamed_prefill). Widen the CPU path only with FLYX_WIDE_PREFILL=all.
          const bool widen_offload = Fitter::maps_experts(est) || (est.cold_path == plan::kCpuPath && opt_.wide_prefill_cpu);
          fully_resident = !est.offload_pinned_bytes && !est.offload_pageable_bytes;
          wide_prefill = widen_offload || fully_resident;
        }
      }
    }
    if (!link_rate_probed_ && api_->link_rate) {
      bool uses_link = opt_.kv_gpu >= 0 && opt_.kv_gpu < fit_ctx && opt_.kv_ram != 0;
      if (!uses_link && api_->estimate_load) {
        uint64_t free = 0, total = 0;
        query_vram(&free, &total);
        flyx_load_estimate est{};
        if (query_estimate(free, total, &est)) {
          uses_link = est.offload_pinned_bytes > 0 ||
                      (resident_experts >= 0 && est.experts_per_layer > 0 && resident_experts < est.experts_per_layer) ||
                      (resident_layers >= 0 && est.dense_layers > 0 && resident_layers < est.dense_layers);
        }
      }
      if (uses_link) measure_link_rate();
    }
    uint64_t attempt_free = 0, attempt_total = 0;  // the device before this attempt's open (a fit after it opened)
    query_vram(&attempt_free, &attempt_total);
    const os::HostMemory before_open = os::host_memory();
    opened_backend_opts = clean_backend_opts;
    bool opened = false;  // the weights fit: what ran short came after them
    // A table AUTO places in host memory is pinned where page-locked memory has room for it at bind and otherwise read
    // from its file; one the options keep in host memory is copied whole into pageable memory (CUDA's bind.cpp).  So
    // the open gets AUTO back, the same estimate's choice with that fallback; the engine counts the table as HOST.
    flyx_open_options open_oo = oo;
    if (ple_host_by_auto) open_oo.ple_placement = FLYX_PLE_AUTO;
    // A model file core does not read ahead, whose bytes the open copies do not fit beside what the load keeps in host
    // memory either, is read from the disk past the file cache where the system says that pays
    // (os::load_reads_unbuffered): the file cache would not keep it for the next load, and a range it does hold is
    // declined (LoadReads' probe).  The bytes counted are the views the open binds, not a table it reads rows of on
    // demand later or a companion this load does not bind.  Not where cold experts take the CPU path: CUDA packs their
    // archive from the mapping, whose page reads wait behind unbuffered reads of the same file in flight
    // (load_reads.h), a load these reads were not measured on.  FLYX_LOAD_READS=off never, =on on every load with
    // every range from the disk (a file just written is in the file cache, so the probe would decline all of a test
    // model's ranges).
    std::unique_ptr<LoadReads> file_reads;
    if (opt_.load_reads > 0) {
      file_reads = std::make_unique<LoadReads>(file_.mapped_files(), LoadReads::Probe::none);
    } else if (opt_.load_reads == 0 && os::load_reads_unbuffered() && !ahead.started() && !open_cpu_experts) {
      const bool table_on_demand = ple && (open_oo.ple_placement == FLYX_PLE_DISK ||
                                           open_oo.ple_placement == FLYX_PLE_HYBRID);
      const uint64_t copied = open_file_bytes(model_->desc(), file_.mapped_files(), table_on_demand ? ple : nullptr);
      if (copied + open_pinned + open_pageable > before_open.available)
        file_reads = std::make_unique<LoadReads>(file_.mapped_files());
    }
    open_oo.file_reads = file_reads ? file_reads->abi() : nullptr;
    invalidate_new_planner_wall_quotes();
    // EngineOptions::movable_residency: the open binds every layer's dense weights, embed, head and routed experts as
    // independently movable allocations (flyx_open_layout_options::layer_residency), so that layer_residency can move
    // them at a request's boundary.  The same placement the scalar caps name.
    std::vector<flyx_layer_residency> movable_layers;
    std::vector<int32_t> movable_experts;
    const bool open_movable = opt_.movable_residency && flyx_backend_has_exact_load(api_) &&
                              movable_open_layout(open_oo, &movable_layers, &movable_experts);
    // The per-layer expert counts are in layer_residency; a count array beside it is invalid.
    const flyx_open_layout_options movable_exact{open_oo, nullptr, 0, movable_layers.data(),
                                                 uint32_t(movable_layers.size())};
    const int open_rc = open_movable ? api_->open_layout(&model_->desc(), &movable_exact, &bm_)
                                     : api_->open(&model_->desc(), &open_oo, &bm_);
    if (const int rc = open_rc; rc != 0) {
      attempt_err = std::string("backend open: ") + api_->last_error();
      ok = false;
      oom = rc == FLYX_ERR_OOM;
    }
    load_reads_ = LoadReads::Record{};
    if (file_reads) {
      load_reads_ = file_reads->record();
      const LoadReads::Report& r = load_reads_.report;
      if (opt_.verbose && (r.reads || r.resident || r.failed)) log::info("flyx: load reads: %s", file_reads->what().c_str());
      file_reads.reset();
    }
    t[5] = os::now_ms();
    opened = ok;
    // The arithmetic bind applied, where it can differ from the estimate's: plain decoding's own load's (Probe::plain)
    // is the one the drafter's tokens must keep.
    if (ok && (expert_fit || plain_probe_experts || probe == Probe::plain) && api_->plan_apply) {
      flyx_cold_state actual{};
      if (api_->plan_apply(bm_, nullptr, &actual) == 0 && actual.expert_arithmetic != FLYX_EXPERT_ARITHMETIC_UNKNOWN) {
        const bool cpu = actual.expert_arithmetic == FLYX_EXPERT_ARITHMETIC_SPLIT_DEPENDENT;
        if (opened_expert_fit) opened_expert_fit->cpu_arithmetic = cpu;
        else if (resident_experts >= 0) opened_expert_fit = ExpertArithmetic{resident_experts, cpu};
      }
    }
    if (ok && plain_probe_experts && probe == Probe::none && guards_spec_experts() &&
        (!opened_expert_fit || !plain_probe_experts->matches(*opened_expert_fit))) {
      invalidate_new_planner_wall_quotes(); api_->close(bm_);
      bm_ = nullptr;
      if (restart_mapped(split_name(plain_probe_experts->experts) + ", whose arithmetic the retained placement changes"))
        continue;
      fast_fail_err =
          "The placement beside speculation could not preserve the cold experts' CPU arithmetic." + split_for_drafter(-1);
      continue;
    }
    if (ok) host_weight_bytes_ = open_pinned + open_pageable;
    if (ok && plan::observe_open(&host_keep_profile_, before_open, os::host_memory(), open_pinned, open_pageable) &&
        host_keep_cache_on_ && host_keep_profile_.has_measurement)
      plan::write_host_keep(host_keep_dir_, host_keep_key_, host_keep_profile_, host_keep_max_extra_);
    if (ok && trees_by_switch) {
      const int ctx = opt_.ctx_max ? (model_->trained_ctx() > 0 ? model_->trained_ctx() : kCtxMaxUnnamed)
                                   : opt_.max_ctx;
      // The layout's device positions do not move the switch: the open locked it (lock_auto_from) to auto_from, the
      // target-only K/V on the GPU (or --kv-gpu), unless a backend option's strata_from replaces it; either way it is
      // the one a session of any placement this attempt gets reads, as with --drafter none.
      const flyx_seq_layout all_on_gpu{ctx, ctx, FLYX_KV_AUTO, attempt_tiers.method_arg, 0, FLYX_STRATA_INHERIT};
      flyx_seq_size size{};
      opt_.draft_trees = api_->seq_size(bm_, &all_on_gpu, &size) == 0 && size.strata_from >= ctx;
      if (opt_.draft_trees) attempt_tiers.method = FLYX_KV_READ_ALL;
      else
        log::info("flyx: %s drafts chains alone (K/V read through a low-bit copy from %d tokens on, which trees of "
                  "drafts never read)", model_->drafter(), size.strata_from);
    }
    if (ok) {
      lower_ms_ = timed_ms_ = 0;
      given_back_ = 0;
      const os::HostMemory before_lower = os::host_memory();
      ok = lower_and_time(&attempt_err);
      if (ok) plan::observe_lower(&host_keep_profile_, before_lower, os::host_memory());
      oom = !ok && plans_.oom;
    }
    bool lowered = ok;
    bool host_ctx_oom = false;
    bool refit = false;
    bool compute_refit = false;
    uint64_t probe_prefill_delta = 0;
    // Measure each candidate pass width's compute time C(rows) once per model/device/options when not yet cached,
    // subtracting the link model's transfer time at the measured pinned rate. A partial expert split must be able to
    // borrow residency on the actual open: a placement-invariant CPU path can still refuse to move any expert.
    if (ok && api_->link_rate && !pass_compute_measured && probe == Probe::none && opt_.elastic_load &&
        compute_least > 0 && compute_wide > compute_least && !has_all_widths(pass_compute, compute_least, compute_wide)) {
      pass_compute_measured = true;
      flyx_load_estimate now{};
      flyx_residency_cost capability{};
      if (api_->estimate_load && query_estimate(attempt_free, attempt_total, &now) &&
          now.cold_path != plan::kCpuPath && !now.cpu_experts &&
          (!api_->set_expert_residency || resident_experts < 0 || resident_experts >= now.experts_per_layer ||
           api_->set_expert_residency(bm_, -1, &capability) == 0)) {
        const plan::MemorySizeCalculator shape =
            joint_shape(*model_, now, attempt_tiers.method, attempt_tiers.method_arg, opt_.kv == FLYX_KV_FP8,
                        clean_backend_opts);
        double streamed_bytes = 0;
        if (resident_layers >= 0 && now.dense_layers > resident_layers) {
          auto every = make_open_options(*model_);
          every.gpu_layers_plus_one = flyx_encode_cap(now.dense_layers);
          flyx_load_estimate all{};
          if (api_->estimate_load(&model_->desc(), &every, attempt_free, attempt_total, &all) == 0) {
            const uint64_t off = now.offload_pinned_bytes + now.offload_pageable_bytes;
            streamed_bytes = double(off - std::min(off, all.offload_pinned_bytes + all.offload_pageable_bytes));
          }
        }
        const int active_experts = resident_experts >= 0 ? resident_experts : now.experts_per_layer;
        int temp_experts = active_experts;
        bool moved_experts = false;
        bool residency_failed = false;
        auto borrow_expert = [&] {
          if (!fit_experts || temp_experts <= 0 || !api_->set_expert_residency) return false;
          flyx_residency_cost cost{};
          const int rc = api_->set_expert_residency(bm_, temp_experts - 1, &cost);
          // An error other than a room refusal can leave the address space unusable before publishing any pages.
          residency_failed = rc < 0 && rc != FLYX_ERR_OOM;
          moved_experts |= rc == 0 || cost.pages > 0;
          if (rc != 0) return false;
          --temp_experts;
          return true;
        };
        flyx_memory_info before_compute{};
        const bool have_probe_memory = api_->memory && api_->memory(bm_, &before_compute) == 0;
        const std::vector<int32_t> tok_buf = probe_pass_tokens(compute_wide);
        plan::PassCompute probed;
        bool grew_workspace = false;
        bool probe_failed = false;
        bool probe_noisy = false;
        const double t_comp = os::now_ms();
        for (int r = compute_least; r <= compute_wide; r *= 2) {
          if (r > compute_least && (os::now_ms() - t_comp) >= kPassComputeBudgetMs) {
            probe_failed = true;
            break;
          }
          flyx_plan* temp_plan = nullptr;
          flyx_plan* use_plan = nullptr;
          const int executed_plan_rows = (r <= prefill_chunk_) ? prefill_chunk_ : r;
          if (r <= prefill_chunk_) {
            use_plan = plans_.prefill;
          } else {
            grew_workspace = true;
            int rc = plan::lower_prefill(api_, bm_, *model_, r, &temp_plan);
            while (rc != 0 && borrow_expert())
              rc = plan::lower_prefill(api_, bm_, *model_, r, &temp_plan);
            if (rc != 0 || !temp_plan) {
              probe_failed = true;
              break;
            }
            use_plan = temp_plan;
          }
          flyx_seq* seq = nullptr;
          flyx_memory_info mi_before_seq{};
          bool have_before_seq = false;
          for (;;) {
            have_before_seq = api_->memory && api_->memory(bm_, &mi_before_seq) == 0 && mi_before_seq.total;
            const int rc = api_->seq_new(bm_, r + FLYX_MAX_ROWS, &seq);
            bool tight = false;
            if (rc == 0 && seq && scratch_keep_ && api_->memory) {
              flyx_memory_info mi{};
              if (api_->memory(bm_, &mi) == 0 && mi.total && mi.free < scratch_keep_) tight = true;
            }
            if (rc == 0 && seq && !tight) break;
            if (seq) {
              api_->seq_free(seq);
              seq = nullptr;
            }
            if (!borrow_expert()) break;
          }
          if (!seq) {
            if (temp_plan) api_->plan_free(temp_plan);
            probe_failed = true;
            break;
          }
          flyx_gen_params g{};
          flyx_round_result rr{};
          bool pass_ok = (api_->rewind(seq, 0, 0) >= 0 && api_->prefill(use_plan, seq, tok_buf.data(), r, &g) == 0 &&
                          api_->read(seq, &rr) == 0);
          double samples[kPassComputeSamples + 1];
          int n_samples = 0;
          auto time_one = [&](double* out_ms) -> bool {
            if (api_->rewind(seq, 0, 0) < 0) return false;
            const double t0 = os::now_ms();
            if (api_->prefill(use_plan, seq, tok_buf.data(), r, &g) != 0 || api_->read(seq, &rr) != 0) return false;
            *out_ms = os::now_ms() - t0;
            return true;
          };
          for (int rep = 0; pass_ok && rep < kPassComputeSamples; ++rep) {
            double dt = 0.0;
            if (!time_one(&dt)) {
              pass_ok = false;
              break;
            }
            samples[n_samples++] = dt;
          }
          auto spread_ok = [](double a, double b) {
            const double lo = std::min(a, b), hi = std::max(a, b);
            return (hi - lo) <= 1.0 || hi <= lo * (1.0 + kPassComputeMaxSpread);
          };
          // If the two timed samples disagree beyond kPassComputeMaxSpread (e.g., a single OS scheduling hiccup),
          // take one tie-breaker sample and check whether the two fastest samples agree.
          if (pass_ok && n_samples >= 2 && !spread_ok(samples[0], samples[1])) {
            double dt = 0.0;
            if (!time_one(&dt)) {
              pass_ok = false;
            } else {
              samples[n_samples++] = dt;
            }
          }
          // Timed scope captured BEFORE seq_free: timed layout per ABI 1723-1724,
          // never budget_.layout after free. Cold path also at timing time.
          flyx_seq_size timed_seq{};
          bool have_timed_seq = false;
          if (plan::use_new_planner() && api_->seq_size) {
            const flyx_seq_layout timed_layout{r + FLYX_MAX_ROWS, r + FLYX_MAX_ROWS, FLYX_KV_READ_ALL, 0, 0, 0};
            if (api_->seq_size(bm_, &timed_layout, &timed_seq) == 0) have_timed_seq = true;
          }
          interfaces::ColdExpertPath timed_path = interfaces::ColdExpertPath::gpu_reads_ram;
          bool timed_cold_known = false;
          if (plan::use_new_planner()) {
            if (api_->plan_facts) {
              flyx_plan_facts pf{};
              if (api_->plan_facts(bm_, &pf) == 0) {
                if (pf.path == plan::kMapped) {
                  timed_path = interfaces::ColdExpertPath::gpu_reads_ram;
                  timed_cold_known = true;
                } else if (pf.path == plan::kHybrid) {
                  timed_path = interfaces::ColdExpertPath::gpu_and_cpu;
                  timed_cold_known = true;
                } else if (pf.path == plan::kCpuPath) {
                  timed_path = interfaces::ColdExpertPath::cpu;
                  timed_cold_known = true;
                }
              }
            }
            if (!timed_cold_known &&
                (now.cold_path == plan::kMapped || now.cold_path == plan::kHybrid ||
                 now.cold_path == plan::kCpuPath)) {
              if (now.cold_path == plan::kMapped)
                timed_path = interfaces::ColdExpertPath::gpu_reads_ram;
              else if (now.cold_path == plan::kHybrid)
                timed_path = interfaces::ColdExpertPath::gpu_and_cpu;
              else
                timed_path = interfaces::ColdExpertPath::cpu;
              timed_cold_known = true;
            }
          }
          api_->seq_free(seq);
          // Measure persistent prefill-module VRAM delta only after seq_free() and minus tracked weights/workspace
          // growth so non-persistent sequence buffers cannot inflate measure_vram_paid_.
          flyx_memory_info mi_after_seq{};
          if (have_before_seq && api_->memory && api_->memory(bm_, &mi_after_seq) == 0 && mi_after_seq.total &&
              mi_before_seq.free > mi_after_seq.free) {
            const uint64_t w_grow =
                mi_after_seq.weights > mi_before_seq.weights ? mi_after_seq.weights - mi_before_seq.weights : 0;
            const uint64_t ws_grow =
                mi_after_seq.workspace > mi_before_seq.workspace ? mi_after_seq.workspace - mi_before_seq.workspace : 0;
            const uint64_t tracked = w_grow + ws_grow;
            const uint64_t drop = mi_before_seq.free - mi_after_seq.free;
            if (drop > tracked) probe_prefill_delta += drop - tracked;
          }
          if (temp_plan) api_->plan_free(temp_plan);
          if (!pass_ok || n_samples < 2) {
            probe_failed = true;
            break;
          }
          std::sort(samples, samples + n_samples);
          const double best_ms = samples[0];
          if (!std::isfinite(best_ms) || best_ms < 0) {
            probe_failed = true;
            break;
          }
          if (!spread_ok(samples[0], samples[1])) probe_noisy = true;
          if (plan::use_new_planner()) {
            // New planner: never subtract link from wall to fabricate a
            // compute-only quote, and never discard the scoped wall sample.
            // Where wall = max(compute, link), wall minus estimated link can
            // report 0 with compute still running (defect 13.1). Record
            // best_ms as a real scoped wall quote with its timed identity
            // captured before seq_free (temp_experts while borrowed, timed device
            // positions, hosted copies, and switch); unquoted passes are
            // refused instead of fabricated. Default path below is unchanged.
            // (timed_seq, timed_path, timed_cold_known captured before free.)
            const int resolved_layers = resident_layers >= 0 ? resident_layers : now.dense_layers;
            if (have_timed_seq && timed_cold_known && executed_plan_rows > 0) {
              const std::string timed_id = plan::format_candidate_id(
                  resolved_layers, temp_experts, timed_seq.device_positions, timed_seq.copies,
                  timed_seq.strata_from, interfaces::PrefillOrder::pass_by_pass, timed_path, std::nullopt,
                  executed_plan_rows);
              new_planner_wall_quotes_.push_back({new_planner_load_attempt_, r, best_ms, timed_id});
            }
            continue;
          }
          const double link_bytes = plan::round_cold_bytes(shape, r, temp_experts) + streamed_bytes;
          if (link_bytes > 0) measure_link_rate();
          const double rate = link_bytes_per_ms_ > 0 ? link_bytes_per_ms_ : plan::kDefaultLinkBytesPerMs;
          const double link_ms = link_bytes / rate;
          probed.set(r, std::max(0.0, best_ms - link_ms));
        }
        const bool complete = !probe_failed && has_all_widths(probed, compute_least, compute_wide);
        if (complete) {
          pass_compute = std::move(probed);
          pass_compute_loaded_from_disk = false;
          if (!probe_noisy) write_pass_compute(room_dir, pass_compute_key, pass_compute);
          if (opt_.verbose) {
            std::string pts;
            for (const auto& pt : pass_compute.points)
              pts += (pts.empty() ? "" : ", ") + std::to_string(pt.rows) + "r=" +
                     std::to_string(int(std::lround(pt.ms))) + "ms";
            log::info("flyx: prefill pass compute (%s) measured in %.0f ms%s", pts.c_str(), os::now_ms() - t_comp,
                      probe_noisy       ? " (noisy; not cached)"
                      : room_dir.empty() ? ""
                                         : (", cached to " + room_dir).c_str());
          }
        }
        bool changed = false;
        if (complete && price_widths_ran && width_pricing_input) {
          // Reprice the original candidates against the original VRAM, before the probe took any of it.
          const auto& input = *width_pricing_input;
          const int had_experts = resident_experts, had_cap = prefill_cap_, had_cut = passes_before_cut;
          std::string had_options = std::exchange(clean_backend_opts, input.options);
          const auto had_adjustments = load_adjustments_;
          resident_experts = input.experts;
          prefill_cap_ = compute_least;
          passes_before_cut = input.cut_from;
          price_widths(input.estimate, input.free, input.total, compute_least, compute_wide, /*vary_rows=*/true);
          if (joint_lowered_ && (resident_experts < 0 || resident_experts > had_experts))
            resident_experts = had_experts;
          changed = resident_experts != had_experts || prefill_cap_ != had_cap ||
                    interfaces::backend_opt_get(clean_backend_opts, "qsa_stage") !=
                        interfaces::backend_opt_get(had_options, "qsa_stage");
          resident_experts = had_experts;
          prefill_cap_ = had_cap;
          passes_before_cut = had_cut;
          clean_backend_opts = std::move(had_options);
          load_adjustments_ = had_adjustments;
        }
        bool restored = !residency_failed;
        if (!changed && restored && grew_workspace) {
          // All wider plans and scratch sequences are gone. Lower the open's own width again so its workspace
          // follows it down before reclaiming the expert pages.
          flyx_plan* base = nullptr;
          restored = plan::lower_prefill(api_, bm_, *model_, prefill_chunk_, &base) == 0 && base;
          if (base) api_->plan_free(base);
        }
        if (!changed && restored && moved_experts) {
          flyx_residency_cost cost{};
          restored = api_->set_expert_residency(bm_, active_experts, &cost) == 0;
        }
        if (!changed && restored && have_probe_memory && (grew_workspace || moved_experts)) {
          flyx_memory_info after{};
          restored = api_->memory(bm_, &after) == 0 && after.workspace == before_compute.workspace &&
                     after.weights == before_compute.weights;
        }
        if (changed || !restored) {
          workspace_at_.clear();
          whole_session_at_.clear();
          refit = true;
          compute_refit = true;
          ok = false;
          attempt_err = changed ? "repricing pass widths with measured compute"
                                : "restoring clean backend state after pass-compute probe";
        } else if (probe_prefill_delta && !measure_vram_paid_ && attempt_total) {
          const uint64_t base = plan::effective_device_reserve(attempt_total, gpu_paged, opt_.vram_reserve, vram_floor);
          measure_vram_paid_ = std::min({probe_prefill_delta, base / 2, kRefitVramCreditCapBytes});
        }
      }
    }
    if (ok) {
      attempt_tiers.host_keep_profile = host_keep_profile_;
      ok = plan_memory(&attempt_tiers, session_limit, &asked_ctx, &attempt_err);
      if (opt_.kv_ram < 0 && budget_.ctx_limit == plan::CtxLimit::kHost) {
        const uint64_t before_host = budget_.host_budget;
        const uint64_t before_pg = budget_.host_pageable_budget;
        ahead.stop();
        file_.release_pages();
        os::release_working_set();
        plan::KvTiers probe_tiers = attempt_tiers;
        probe_tiers.ram = opt_.kv_ram;
        probe_tiers.reserved = opt_.host_reserved;
        probe_tiers.ram_reserve = opt_.ram_reserve;
        const auto after_rel = os::host_memory();
        if (plan::host_budget(probe_tiers, after_rel) > before_host ||
            plan::host_pageable_budget(probe_tiers, after_rel) > before_pg) {
          opt_.max_ctx = initial_max_ctx;
          attempt_err.clear();
          ok = plan_memory(&attempt_tiers, session_limit, &asked_ctx, &attempt_err);
        }
      }
      oom = !ok && budget_.oom;
      host_ctx_oom = !ok && budget_.oom && budget_.ctx_limit == plan::CtxLimit::kHost;
      if (budget_.whole_bytes) {
        auto [at, fresh] = whole_session_at_.emplace(prefill_chunk_, budget_.whole_bytes);
        if (!fresh) at->second = std::min(at->second, budget_.whole_bytes);
      }
    }
    // What this attempt lacks where its weights opened but its plans (a prefill pass's buffers, a round's graphs) or
    // its session did not fit beside them, the session's shortfall is not known, and the ladder's next step is the
    // split (the passes at their least, their size the caller's, or kept for a named drafter): measured on the open
    // model (measure_shortfall), so the split goes down once by it instead of a reload for one expert, then two, four.
    // A fit the estimate's session priced (ABI 63) whose plans lowered but whose session found no room: the session at
    // this open's passes against the estimate's (it lacks the round graphs' room, which only the plans lowered size),
    // and where the open's is larger, the fit and the passes' pricing again from the caller's caps with the
    // difference counted, once, in the same load: the width priced kept for an expert fewer, where the ladder halved
    // the passes (Inkling-2-Mini NVFP4 at --ctx 32768 on an RTX 5070 Ti: 105 experts at 512 rows 20 MB short, then 105
    // at 256 rows, its prompt 5.2 s instead of 2.9).
    const flyx_seq_layout least{fit_ctx, 0, attempt_tiers.method, attempt_tiers.method_arg, INT32_MAX,
                                FLYX_STRATA_INHERIT};
    // The session's bytes on this open past the estimate's (the least session at the load's context beside these
    // passes), plus any fixed model/workspace bytes the open actually holds past what estimate_load predicted.
    // Using backend-reported mi.weights - trimmable + mi.workspace (rather than attempt_free - mi.free) makes the
    // measurement immune to external processes allocating or freeing VRAM during open() and excludes all optional
    // trimmable copies (mi.trimmable: target head copies in mi.speed plus draft-head copies h.draft/h.coarse/markov).
    // nullopt: not measured.
    auto measure_extra = [&](flyx_load_estimate* now, flyx_seq_size* open) -> std::optional<int64_t> {
      if (!query_estimate(attempt_free, attempt_total, now) || !now->session_bytes || !budget_.sessions_room ||
          api_->seq_size(bm_, &least, open) != 0)
        return std::nullopt;
      flyx_memory_info mi{};
      if (!api_->memory || api_->memory(bm_, &mi) != 0) return std::nullopt;
      const uint64_t trimmable = std::min(mi.weights, std::max(mi.speed, mi.trimmable));
      const int64_t estimated = session_at(*now, prefill_chunk_);
      const int64_t est_fixed = int64_t(now->weights_bytes) + int64_t(now->prefill_fixed_bytes) +
                                int64_t(prefill_chunk_) * int64_t(now->prefill_row_bytes);
      const int64_t actual_fixed = int64_t(mi.weights - trimmable) + int64_t(mi.workspace);
      return int64_t(open->device) - estimated + std::max<int64_t>(0, actual_fixed - est_fixed);
    };
    // The host bytes the open model's split of `experts` resident experts a layer keeps there (nullopt: no estimate).
    auto offload_at = [&](int experts) -> std::optional<plan::ResidencyFitter::OffloadHostBytes> {
      auto oo_at = estimate_options(*model_);
      oo_at.gpu_experts_plus_one = flyx_encode_cap(experts);
      flyx_load_estimate e{};
      if (api_->estimate_load(&model_->desc(), &oo_at, attempt_free, attempt_total, &e) != 0) return std::nullopt;
      return offload_host(*model_, e, oo_at, attempt_free, attempt_total, true);
    };
    // Whether host memory takes a residency step of the open model from `from` to `next` resident experts a layer,
    // beside the session's host bytes: the step's own bytes in the room now (the open model's host pages already out
    // of it), and every step since `start` in the room measured there (`start_room`; a room that does not follow the
    // pages).  Bytes no estimate gives refuse nothing.
    auto host_takes_step = [&](const plan::ResidencyFitter::HostRoom& start_room, int start, int from, int next) {
      const auto off_start = offload_at(start), off_from = offload_at(from), off_next = offload_at(next);
      if (!off_start || !off_from || !off_next) return true;
      const uint64_t sess_host = std::max(session_host_least, budget_.session_host_bytes);
      const uint64_t budget_unmapped =
          budget_.session_host_bytes - std::min(budget_.session_host_bytes, budget_.session_host_mapped);
      const uint64_t sess_pg = std::max(session_host_least, budget_unmapped);
      auto fits = [&](const plan::ResidencyFitter::HostRoom& r, const plan::ResidencyFitter::OffloadHostBytes& was,
                      const plan::ResidencyFitter::OffloadHostBytes& now) {
        if ((r.pinned != UINT64_MAX && sess_host > r.pinned) || (r.pageable != UINT64_MAX && sess_pg > r.pageable))
          return false;
        const plan::ResidencyFitter::HostRoom left{
            r.pinned == UINT64_MAX ? UINT64_MAX : r.pinned - sess_host,
            r.pageable == UINT64_MAX ? UINT64_MAX : r.pageable - sess_pg,
        };
        auto more = [](uint64_t a, uint64_t b) { return b > a ? b - a : 0; };
        return left.fits(more(was.pool_pinned, now.pool_pinned), more(was.non_pool, now.non_pool));
      };
      return fits(start_room, *off_start, *off_next) && fits(physical_host_rooms(), *off_from, *off_next);
    };
    if (!ok && oom && !host_ctx_oom && opened && lowered && !extra_measured && opt_.elastic_load &&
        (fit_experts || fit_layers) && probe == Probe::none) {
      flyx_load_estimate now{};
      flyx_seq_size open{};
      if (const auto measured = measure_extra(&now, &open)) {
        const int64_t extra = *measured;
        extra_measured = true;
        if (extra > int64_t(session_extra)) {  // past what the fit counted (a cached value too small: once more)
          session_extra = uint64_t(extra);
          // Where the split maps experts, the room taken back in place: an expert a layer at a time to host memory
          // (set_expert_residency, as a request plan moves them: each plane by the split's change, the warm start's
          // placement kept; the split changes no token), until what the moves freed, as the backend reports it, covers
          // what the session lacks and it is placed (Inkling-2-Mini NVFP4 at --ctx 4096 with prompt lookup: 7.5 s of a
          // 14 s load went to the reopen for 0.11 GB).
          uint64_t lack = open.device > budget_.sessions_room ? open.device - budget_.sessions_room : 0;
          flyx_memory_info held{};
          if (fit_experts && resident_experts > 0 && api_->set_expert_residency && !now.cpu_experts && lack &&
              api_->memory && api_->memory(bm_, &held) == 0) {
            const int have = resident_experts;
            const uint64_t before = held.weights;
            uint64_t moved = 0;
            const double t0 = os::now_ms();
            const auto room_start = physical_host_rooms();
            int to = have;
            while (!ok && to > 0) {
              // An expert a layer more in host memory only where it holds them (--ram-reserve and the session's host
              // bytes kept), as the context trade's steps (below).
              if (!host_takes_step(room_start, have, to, to - 1)) break;
              flyx_residency_cost cost{};
              if (api_->set_expert_residency(bm_, to - 1, &cost) != 0 || api_->memory(bm_, &held) != 0) break;
              --to;
              moved += cost.bytes;
              const uint64_t freed = before - std::min(before, held.weights);
              if (freed < lack) continue;  // not yet what the session lacks
              std::string why;
              if ((ok = plan_memory(&attempt_tiers, session_limit, &asked_ctx, &why))) break;
              // Still no room: what the session lacks at the room this placement left; none (it is not the GPU's
              // room that is short): the fit again.
              flyx_seq_size again{};
              if (api_->seq_size(bm_, &least, &again) != 0 || again.device <= budget_.sessions_room) break;
              lack = freed + (again.device - budget_.sessions_room);
            }
            if (to < have) {
              resident_experts = to;
              const auto n = std::to_string(to);
              upsert_adj("gpu_experts", "all", n,
                         n + " resident experts per layer on average, remaining weights in host memory (" +
                             std::to_string(have - to) + " fewer at load, in place, for a session's room)");
              log::info("flyx: a session beside %d-row passes takes %s more GPU memory than the load's estimate left "
                        "it (the round graphs' room, sized once the plans are lowered): %d resident experts a layer "
                        "instead of %d, moved in place in %.0f ms (%.0f MB, %s freed)%s",
                        prefill_chunk_, gb(session_extra).c_str(), to, have, os::now_ms() - t0, double(moved) / 1e6,
                        gb(before - std::min(before, held.weights)).c_str(),
                        ok ? "" : "; the session still finds no room: the fit again");
            }
            if (ok) {
              oom = false;
              attempt_err.clear();
              if (budget_.whole_bytes) {
                auto [at, fresh] = whole_session_at_.emplace(prefill_chunk_, budget_.whole_bytes);
                if (!fresh) at->second = std::min(at->second, budget_.whole_bytes);
              }
            }
          }
          if (!ok) {
            refit = refitted = true;
            log::info("flyx: a session beside %d-row passes takes %s more GPU memory than the load's estimate left it, "
                      "measured on this open (the round graphs' room, sized once the plans are lowered): the fit again "
                      "with it%s",
                      prefill_chunk_, gb(session_extra).c_str(),
                      room_key.empty() ? "" : ", kept for the next load of this configuration");
          }
        }
      }
    }
    uint64_t measured_shortfall = 0;
    const bool passes_kept = opt_.prefill_chunk > 0 || cost_rows_ > 0 ||
                             prefill_chunk_ <= std::min(kElasticMinPrefill, max_auto_prefill_rows()) ||
                             (drafter_named && probe != Probe::plain && !cost_drafted);
    // Passes the ladder would shorten next: where even the least of them and a session lack room at this split, no
    // width between fits either, so the passes go to the least at once and the split down by what they lack there: one
    // reload where halving took one per width before the split moved (Qwen3.8-27B Q4_K_M at --ctx 4096, an RTX 5070 Ti:
    // 61 layers at 1,024, 512 and 256 rows, then 58; qwen4exp UD-IQ1_S: 168 experts at 1,024 and 512, then 163).
    bool to_least = false;
    if (!refit && !ok && oom && !host_ctx_oom && opened && opt_.elastic_load && (fit_experts || fit_layers) &&
        (!lowered || !budget_.ctx_need_more)) {
      const int rows = prefill_chunk_;
      uint64_t at_least = 0;
      measured_shortfall = passes_kept ? measure_shortfall(attempt_tiers, session_limit)
                                       : (measure_shortfall(attempt_tiers, session_limit, &at_least), at_least);
      // Where neither the plans nor a session could be measured (the calibration's scratch sequence ran short at the
      // least passes too), what that sequence lacked (its bytes and the reserve past the free memory, which its
      // refusal or its room measured): the split goes down by it at once, where the fitter's backoff took one expert,
      // then two, four, eight (Inkling-2-Mini NVFP4 beside DSpark at --ctx 32768 on an RTX 5070 Ti: 101, 100, 98, 94,
      // then 86, where 94 was 73 MiB short and an expert is about 110 MiB).
      if (!measured_shortfall && scratch_short_) measured_shortfall = scratch_short_;
      to_least = !passes_kept && measured_shortfall;
      if (to_least)
        log::info("flyx: %s at %d-row prefill passes beside this split's weights, and at %d rows the load lacks %s of "
                  "GPU memory for them and a session: the passes go to %d rows and the split down at once",
                  lowered ? "no session fits" : "the plans do not fit", rows, kElasticMinPrefill,
                  gb(measured_shortfall).c_str(), kElasticMinPrefill);
      else if (measured_shortfall)
        log::info("flyx: %s at %d-row prefill passes beside this split's weights: measured on the open model, the "
                  "load lacks %s of GPU memory for them and a session",
                  lowered ? "no session fits" : "the plans do not fit", prefill_chunk_, gb(measured_shortfall).c_str());
    }
    // A context the GPU cut short (--ctx max, or the default context) where fewer resident experts or layers would hold
    // the whole of it: the split goes down by the shortfall and the load opens there (twice at most).  Mapped experts
    // only, where the split changes no token: on the CPU path plain decoding's split would then depend on the context.
    // --ctx max on Inkling-2-Mini NVFP4 (an RTX 5070 Ti) kept 105 experts and cut the context to 1,024 tokens, 0.10 GB
    // short of the model's 1M.
    bool reopen = false;
    if (ok && opt_.elastic_load && (fit_experts || fit_layers) && (opt_.ctx_max || !opt_.ctx_given) &&
        context_trades < 2 && probe == Probe::none && opt_.max_ctx < asked_ctx &&
        budget_.ctx_limit == plan::CtxLimit::kGpu && budget_.ctx_need_more > 0 && api_->estimate_load &&
        !cpu_path()) {
      flyx_load_estimate est{};
      const int had = opt_.max_ctx;
      const int had_experts = resident_experts;
      const int had_layers = resident_layers;
      // Where the cache keeps this configuration's session room (a dense load), what the session took past the
      // estimate on this open is what the next load's fit counts from the start, so it opens once at the split this
      // trade reaches (the synthetic Qwen4 27B Q4_K at the default 8,192 tokens: 47 layers, the context cut to 7,168
      // for 0.02 GB, the trade to 46 on every load).  This load trades as before.
      std::optional<int64_t> trade_extra;
      if (!room_key.empty() && !extra_measured) {
        flyx_load_estimate now{};
        flyx_seq_size open{};
        trade_extra = measure_extra(&now, &open);
      }
      // The model is open: the host bytes its split keeps go back before a reopen places another (fit_weights' held).
      if (query_estimate(attempt_free, attempt_total, &est) &&
          fit_weights(est, attempt_free, attempt_total, true, budget_.ctx_need_more,
                      offload_host(*model_, est, estimate_options(*model_), attempt_free, attempt_total, true))) {
        if (trade_extra && *trade_extra > int64_t(room_kept)) room_kept = uint64_t(*trade_extra);
        ++context_trades;
        const int target_ctx = budget_.ctx_host_cap > 0 ? budget_.ctx_host_cap : asked_ctx;
        const uint64_t need_more = budget_.ctx_need_more;
        // Host memory short of the whole context: the shortfall is the GPU's for the longest it holds.
        const std::string reach =
            budget_.ctx_host_cap > 0
                ? "at least " + std::to_string(budget_.ctx_host_cap) + " tokens, the longest host memory holds"
                : std::string("all of it");
        const std::string kept =
            room_kept > session_extra
                ? " (a session takes " + gb(room_kept) + " more GPU memory than the load's estimate, measured on this "
                  "open: kept for the next load of this configuration)"
                : std::string();
        // Where mapped experts are already active (had_experts > 0) and fit_weights did not also lower dense layers,
        // reclaim the needed VRAM in place via set_expert_residency and re-run plan_memory instead of tearing down and
        // reopening the model.
        bool in_place = false;
        flyx_memory_info held{};
        if (fit_experts && had_experts > 0 && resident_experts < had_experts && resident_layers == had_layers &&
            api_->set_expert_residency && !est.cpu_experts && api_->memory && api_->memory(bm_, &held) == 0) {
          const uint64_t before = held.weights;
          const auto ram_start = os::host_memory();
          const auto hroom_start =
              plan::ResidencyFitter::host_rooms(ram_start, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
          // Past the fit's split, each step's host bytes (fit_weights checked the steps to it): what the steps since
          // the trade began add, never the whole offload again (the room measured now is already short of what the
          // open split keeps there).
          auto host_allows_step = [&](int from_exp, int next_exp) {
            if (next_exp >= resident_experts) return true;
            return host_takes_step(hroom_start, had_experts, from_exp, next_exp);
          };
          uint64_t moved = 0;
          const double t0 = os::now_ms();
          int to = had_experts;
          int next = resident_experts;
          bool last_plan_ok = false;
          while (to > 0) {
            if (!host_allows_step(to, next)) break;
            flyx_residency_cost cost{};
            if (api_->set_expert_residency(bm_, next, &cost) != 0) {
              // A step the backend stopped part way leaves the pages it moved where they went: back to the split the
              // last plan placed the session beside, else no plan of this placement stands (the load reopens).
              flyx_residency_cost back{};
              if (api_->set_expert_residency(bm_, to, &back) != 0) last_plan_ok = false;
              api_->memory(bm_, &held);
              break;
            }
            if (api_->memory(bm_, &held) != 0) break;
            to = next;
            moved += cost.bytes;
            std::string why;
            opt_.max_ctx = initial_max_ctx;
            last_plan_ok = plan_memory(&attempt_tiers, session_limit, &asked_ctx, &why);
            if (last_plan_ok && (opt_.max_ctx >= target_ctx || budget_.ctx_limit != plan::CtxLimit::kGpu ||
                                 budget_.ctx_need_more == 0)) {
              in_place = true;
              break;
            }
            next = to - 1;
          }
          // Keep valid in-place progress when further stepping stopped (e.g., hit to == 0, host RAM limit, or
          // set_expert_residency refusal) rather than tearing down to reopen at the disproven resident_experts split.
          if (!in_place && last_plan_ok && opt_.max_ctx >= had && plans_.prefill) in_place = true;
          if (in_place) {
            resident_experts = to;
            const auto n = std::to_string(to);
            upsert_adj("gpu_experts", "all", n,
                       n + " resident experts per layer on average, remaining weights in host memory (" +
                           std::to_string(had_experts - to) + " fewer at load, in place, for context)");
            if (budget_.whole_bytes) {
              auto [at, fresh] = whole_session_at_.emplace(prefill_chunk_, budget_.whole_bytes);
              if (!fresh) at->second = std::min(at->second, budget_.whole_bytes);
            }
            log::info("flyx: context %d tokens of %d asked: %s more GPU memory holds %s; %d resident experts a layer "
                      "instead of %d, moved in place in %.0f ms (%.0f MB, %s freed)%s",
                      had, asked_ctx, gb(need_more).c_str(), reach.c_str(), to, had_experts, os::now_ms() - t0,
                      double(moved) / 1e6, gb(before - std::min(before, held.weights)).c_str(), kept.c_str());
          }
        }
        if (!in_place) {
          log::info("flyx: context %d tokens of %d asked: %s more GPU memory holds %s; %s%s", had, asked_ctx,
                    gb(need_more).c_str(), reach.c_str(),
                    load_adjustments_.empty() ? "a smaller split" : load_adjustments_.back().detail.c_str(),
                    kept.c_str());
          attempt_err = "the context asked for";
          ok = false;
          reopen = true;
        }
      }
    }
    // The joint fit again, on the session this load placed: the backend's own placement (plan::place_in_room) of the
    // room each split with fewer experts would leave, priced as before (core/plan/joint_fit.h), where the session it
    // placed hosts copies or reads exact positions over the bus.  The estimate's session leaves out what a real one
    // holds besides its K/V (window rings, a drafter's caches, the rounds' workspace), so a split it chose can still
    // host copies after the retries.  Once a load, and only where the split changes no token (mapped experts): the CPU
    // path keeps plain decoding's split.  It reopens at the split it picks.
    if (ok && joint_on && !joint_placed && probe == Probe::none && opt_.elastic_load && fit_experts &&
        api_->estimate_load && budget_.layout.max_ctx > 0) {
      joint_placed = true;
      flyx_load_estimate now{};
      uint64_t free = 0, total = 0;
      query_vram(&free, &total);
      if (query_estimate(free, total, &now) && now.experts_per_layer > 0 && !now.cpu_experts) {
        flyx_seq_size placed{};
        const int have = resident_experts < 0 ? now.experts_per_layer : resident_experts;
        plan::MemorySizeCalculator shape =
            joint_shape(*model_, now, budget_.layout.method, budget_.layout.method_arg, opt_.kv == FLYX_KV_FP8,
                        clean_backend_opts);
        plan::JointRequest req;
        req.ctx = budget_.layout.max_ctx;
        req.rows = 1;
        if (shape.moe_visits > 0 && api_->seq_size(bm_, &budget_.layout, &placed) == 0) {
          joint_routes(*model_, oo, req.rows, &shape);
          double bytes[3];
          const double current = plan::joint_bytes(shape, req, have, std::min(budget_.layout.device_positions,
                                                                              budget_.layout.max_ctx),
                                                   std::min(budget_.layout.copy_host, placed.copies),
                                                   placed.strata_from, bytes);
          // A split's device bytes (weights and runtime) and the host bytes its offloaded weights take.
          const auto host = physical_host_rooms();
          auto weights_at = [&](int experts) -> std::optional<WeightEstimate> {
            auto opts = make_open_options(*model_);
            opts.gpu_experts_plus_one = flyx_encode_cap(experts);
            flyx_load_estimate e{};
            if (api_->estimate_load(&model_->desc(), &opts, free, total, &e) != 0 || e.cpu_experts) return std::nullopt;
            return WeightEstimate{e.weights_bytes + e.min_runtime_bytes,
                                  offload_host(*model_, e, opts, free, total, /*split_pools=*/true)};
          };
          const auto held = weights_at(have);
          double least = current;
          std::vector<std::pair<int, double>> priced;  // fewer experts, the most first
          for (int n = have - 1; held && n >= 0; --n) {
            const auto w = weights_at(n);
            if (!w || w->device >= held->device) continue;
            const auto host_left = Fitter::host_after_reopen(host, held->host, w->host, attempt_tiers.ram);
            flyx_seq_layout l{};
            flyx_seq_size s{};
            if (!host_left ||
                !plan::place_in_room(api_, bm_, attempt_tiers, budget_, budget_.sessions_room + (held->device - w->device),
                                     host_left->pinned, &l, &s, 0, FLYX_STRATA_ADVISE, host_left->pageable))
              break;
            const int hosted = std::min(l.copy_host, s.copies);
            const int d = std::min(l.device_positions, l.max_ctx);
            const double b = plan::joint_bytes(shape, req, n, d, hosted, s.strata_from, bytes);
            priced.emplace_back(n, b);
            least = std::min(least, b);
            if (hosted == 0 && d >= std::min(l.max_ctx, s.strata_from)) break;  // fewer experts only add cold reads
          }
          if (least < current * (1.0 - plan::kJointGain)) {
            for (const auto& [n, b] : priced) {
              if (b > least * (1.0 + plan::kJointTie)) continue;
              if (opt_.verbose)
                log::info("flyx: joint fit on the placed session: %d resident experts a layer instead of %d (a round's "
                          "link bytes %.0f MB against %.0f MB, the context's mean)", n, have, b / 1e6, current / 1e6);
              resident_experts = n;
              joint_lowered_ = true;
              const auto ns = std::to_string(n);
              upsert_adj("gpu_experts", "all", ns,
                         ns + " resident experts per layer on average, the rest of the GPU for the context's K/V and "
                              "its low-bit copies");
              ok = false;
              attempt_err = "the joint fit's split";
              break;
            }
            if (!ok) {
              plan::free_plans(api_, &plans_);
              if (bm_) {
                invalidate_new_planner_wall_quotes(); api_->close(bm_);
                bm_ = nullptr;
              }
              budget_ = plan::Budget{};
              ledger_.set_budget(0);
              continue;
            }
          }
        }
      }
    }
    // The cost fit (cost_fit=on, core/plan/load_fit.h), once a load, on the session it placed: where the cold experts
    // run on the placement-invariant CPU path (q8x), whose resident count no request
    // boundary moves, the split and pass rows a fresh request of the context runs fastest on, a short request's speed
    // kept, priced as the per-request plans price a request: cold experts by the placement's routing profile
    // (expert_cold_routes), the prompt's cold banks and exact host K/V at the measured copy rate, decode's cold experts
    // at the CPU's dot rate, hosted copies' scans at the link's.  The switch stays the one this load froze (the target's
    // own estimate: auto_from), or with cost_switch=on follows the split it picks, pinned for the reopen (a drafter's
    // load takes the target's, fitted alone first: cost_drafted).  It reopens at the split it picks, with those passes
    // (cost_rows_: the ladder sheds experts, not passes, from there).
    if (ok && cost_fit_on && !joint_on && !cost_placed && probe == Probe::none && opt_.elastic_load && fit_experts &&
        opt_.prefill_chunk <= 0 && api_->plan_facts && api_->estimate_load && budget_.layout.max_ctx > 0) {
      cost_placed = true;
      flyx_plan_facts facts{};
      flyx_load_estimate now{};
      uint64_t free = 0, total = 0;
      query_vram(&free, &total);
      if (api_->plan_facts(bm_, &facts) == 0 && facts.path == plan::kCpuPath && query_estimate(free, total, &now) &&
          now.experts_per_layer > 0 && !now.cpu_experts) {
        // The switch follows the split where the session keeps a copy at all (its switch before the context).
        flyx_seq_size held{};
        const bool switch_follows = cost_switch_on &&
                                    interfaces::backend_opt_get_switch(clean_backend_opts).empty() &&
                                    api_->seq_size(bm_, &budget_.layout, &held) == 0 &&
                                    held.strata_from < budget_.layout.max_ctx;
        CostCheck check;
        const auto pick = cost_fit(now, free, total, facts, attempt_tiers, resident_experts, passes_before_cut,
                                   switch_follows, &check);
        if (pick.experts < 0) {  // the load's own plan kept: its switch, for the record
          flyx_seq_size sz{};
          if (api_->seq_size(bm_, &budget_.layout, &sz) == 0)
            record_cost(CostRecord{false, resident_experts < 0 ? now.experts_per_layer : resident_experts,
                                   prefill_chunk_, std::min(sz.strata_from, budget_.layout.max_ctx)});
        }
        if (pick.experts >= 0) {
          const bool fewer = pick.experts != (resident_experts < 0 ? now.experts_per_layer : resident_experts);
          cost_check = check;
          resident_experts = pick.experts;
          cost_rows_ = pick.rows;
          prefill_cap_ = 0;
          passes_before_cut = 0;
          erase_adj("prefill_chunk");
          if (fewer) {
            const auto ns = std::to_string(pick.experts);
            upsert_adj("gpu_experts", "all", ns,
                       ns + " resident experts per layer on average, the rest of the GPU for the context's low-bit "
                            "copies and K/V (the cost fit)");
          }
          if (pick.rows != auto_prefill_chunk())
            upsert_adj("prefill_chunk", std::to_string(auto_prefill_chunk()), std::to_string(pick.rows),
                       "Prefill passes of " + std::to_string(pick.rows) + " rows (the cost fit)");
          if (pick.strata_from >= 0) {
            const auto pinned = std::to_string(pick.strata_from);
            clean_backend_opts = interfaces::backend_opt_strip_switch(clean_backend_opts);
            clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + "strata_from=" + pinned;
            cost_switch_pinned = true;
            upsert_adj("strata_from", "auto", pinned,
                       "K/V read exactly up to " + pinned + " tokens, where the cost fit's split keeps it on the GPU");
          }
          plan::free_plans(api_, &plans_);
          if (bm_) {
            invalidate_new_planner_wall_quotes(); api_->close(bm_);
            bm_ = nullptr;
          }
          budget_ = plan::Budget{};
          ledger_.set_budget(0);
          continue;
        }
      }
    }
    // The plan the cost fit's reopen placed, priced against the load's own as the fit priced it (the same prior, guard
    // and measured rates): the reopen's room is not the fit's estimate of it (the passes' buffers at their rows, a
    // copy the wider prefill workspace pools), so its placement can differ.  Where it no longer holds the guard or the
    // gain, the load's own plan again (its split, passes and switch).
    if (ok && cost_check && probe == Probe::none) {
      const CostCheck c = *cost_check;
      cost_check.reset();
      flyx_seq_size sz{};
      if (api_->seq_size(bm_, &budget_.layout, &sz) == 0) {
        plan::LoadFitCandidate placed;
        const int ctx = budget_.layout.max_ctx;
        placed.point = plan::PlanPoint{resident_experts < 0 ? c.incumbent.point.experts : resident_experts,
                                       std::min(budget_.layout.device_positions, ctx),
                                       budget_.layout.method == FLYX_KV_READ_ALL
                                           ? 0
                                           : std::min(budget_.layout.copy_host, sz.copies),
                                       std::min(sz.strata_from, ctx), prefill_chunk_, double(sz.qsa_round_bytes),
                                       double(sz.qsa_prompt_bytes), ctx};
        placed.fits = true;
        std::vector<plan::LoadFitPriced> priced;
        const int verdict = plan::choose_load_fit(c.shape, c.link, {c.incumbent, placed}, 0, c.ctx, c.guard,
                                                  &priced, cost_attention);
        const plan::PlanPoint& p = placed.point;
        log::info("flyx: cost fit: the reopened plan: %d experts, %d-row passes, %d of the copies hosted, %d positions "
                  "on the GPU, the switch at %d: %s", p.experts, p.rows, p.hosted, p.device_positions, p.strata_from,
                  verdict == 1 ? "kept" : "the guard or the gain does not hold on it: back to the load's own");
        record_cost(verdict == 1 ? CostRecord{true, p.experts, p.rows, p.strata_from}
                                 : CostRecord{false, c.incumbent.point.experts, c.incumbent.point.rows,
                                              c.incumbent.point.strata_from});
        if (verdict != 1) {
          const plan::PlanPoint& own = c.incumbent.point;
          resident_experts = own.experts;
          cost_rows_ = own.rows;
          prefill_cap_ = 0;
          passes_before_cut = 0;
          if (cost_switch_pinned) {
            clean_backend_opts = interfaces::backend_opt_strip_switch(clean_backend_opts);
            cost_switch_pinned = false;
            erase_adj("strata_from");
          }
          const auto ns = std::to_string(own.experts);
          upsert_adj("gpu_experts", "all", ns, ns + " resident experts per layer on average, remaining weights in host "
                                                    "memory");
          erase_adj("prefill_chunk");
          if (own.rows != auto_prefill_chunk())
            upsert_adj("prefill_chunk", std::to_string(auto_prefill_chunk()), std::to_string(own.rows),
                       "Prefill passes of " + std::to_string(own.rows) + " rows instead of " +
                           std::to_string(auto_prefill_chunk()) + " (a slower prompt)");
          plan::free_plans(api_, &plans_);
          if (bm_) {
            invalidate_new_planner_wall_quotes(); api_->close(bm_);
            bm_ = nullptr;
          }
          budget_ = plan::Budget{};
          ledger_.set_budget(0);
          continue;
        }
      }
    }
    // The target alone fitted (cost_switch beside a drafter): its switch, plain decoding's, pinned for the drafter's
    // load, which fits from the caller's caps again.
    if (ok && cost_drafted && probe == Probe::none) {
      flyx_seq_size sz{};
      const int plain_switch =
          api_->seq_size(bm_, &budget_.layout, &sz) == 0 ? std::min(sz.strata_from, budget_.layout.max_ctx) : -1;
      plan::free_plans(api_, &plans_);
      if (bm_) {
        invalidate_new_planner_wall_quotes(); api_->close(bm_);
        bm_ = nullptr;
      }
      budget_ = plan::Budget{};
      ledger_.set_budget(0);
      model_ = std::move(cost_drafted);
      opt_.lookup = cost_lookup;
      const CostProbeState b = *cost_before;
      cost_before.reset();
      resident_experts = b.resident_experts;
      resident_layers = b.resident_layers;
      prefill_cap_ = b.prefill_cap;
      ple_placement = b.ple_placement;
      vdev = b.vdev;
      opt_.vision_device = b.vision_device;
      load_adjustments_ = b.adjustments;
      clean_backend_opts = interfaces::backend_opt_strip_switch(clean_backend_opts);
      if (plain_switch >= 0) {
        const auto handed = std::to_string(plain_switch);
        clean_backend_opts += std::string(clean_backend_opts.empty() ? "" : ",") + "strata_from=" + handed;
        target_switch = plain_switch;
        upsert_adj("strata_from", "auto", handed,
                   "K/V read exactly up to " + handed + " tokens, plain decoding's switch (the cost fit)");
      }
      log::info("flyx: cost switch: plain decoding's switch at %d; the drafter's load takes it", plain_switch);
      cost_placed = false;
      cost_switch_pinned = false;
      cost_round_ms = 0;
      cost_round_at = 0;
      cost_rows_ = 0;
      passes_before_cut = 0;
      retry_wide_rows = 0;
      joint_placed = false;
      context_trades = 0;
      fitter = plan::ResidencyFitter{};
      session_host_least = 0;
      fit_before_open();
      continue;
    }
    if (ok && probe == Probe::plain) {
      // Plain decoding's split: given back, and the drafter's own fit next, from there.
      plain_loaded = resident_experts;
      plain_loaded_cpu = plain_loaded >= 0 && opened_expert_fit && opened_expert_fit->cpu_arithmetic;
      plan::free_plans(api_, &plans_);
      if (bm_) {
        invalidate_new_planner_wall_quotes(); api_->close(bm_);
        bm_ = nullptr;
      }
      budget_ = plan::Budget{};
      ledger_.set_budget(0);
      model_ = std::move(drafter_model);
      resident_layers = before_probe->resident_layers;
      prefill_cap_ = before_probe->prefill_cap;
      retry_wide_rows = 0;
      ple_placement = before_probe->ple_placement;
      vdev = before_probe->vdev;
      opt_.vision_device = before_probe->vision_device;
      load_adjustments_ = before_probe->adjustments;
      if (plain_loaded >= 0) {  // the split the drafter now starts from, plain decoding's
        const auto n = std::to_string(plain_loaded);
        upsert_adj("gpu_experts", "all", n,
                   n + " resident experts per layer on average, remaining weights in host memory");
      }
      probe = Probe::drafter;
      probe_split = true;
      fitter = plan::ResidencyFitter{};
      session_host_least = 0;  // the drafter's session, from its own first attempt
      continue;
    }
    // Measure the kept open's session extra BEFORE widen_prefill() changes prefill_chunk_ and budget_.sessions_room:
    // widening runs at a wider pass width whose scratch/workspace can diverge from the linear estimate at fit_rows.
    // Skip the measurement altogether on a cold cache without refit/trade, which never writes a record.
    std::optional<uint64_t> measured_final;
    uint64_t measured_deadband = 0;
    if (ok && probe == Probe::none && !room_key.empty() &&
        (room_cached || refitted || room_kept > session_extra)) {
      flyx_load_estimate now{};
      flyx_seq_size open{};
      if (const auto measured = measure_extra(&now, &open)) {
        measured_final = uint64_t(std::max<int64_t>(0, *measured));
        flyx_memory_info mi{};
        if (api_->memory && api_->memory(bm_, &mi) == 0 && mi.granularity > 0)
          measured_deadband = 2 * mi.granularity;
      }
    }
    // Passes the ladder shortened before the split went down (the shortening came first, its room then freed by the
    // split) widen back toward their automatic size into the room the load leaves, as mapped experts' do past it:
    // Qwen3.8-27B with streamed layers kept 256-row passes and prefilled 18% slower than at the same split given.
    // The sessions' placement took that room, so widen_prefill prices taking it back (PassPrice); not where cold
    // experts run on the CPU, whose passes' cost is not link bytes.
    const bool restore = passes_before_cut > prefill_chunk_;
    std::optional<PassPrice> price;
    if (ok && restore && api_->estimate_load) {
      uint64_t free = 0, total = 0;
      query_vram(&free, &total);
      flyx_load_estimate now{};
      if (query_estimate(free, total, &now) && !now.cpu_experts) {
        PassPrice p;
        p.shape = joint_shape(*model_, now, budget_.layout.method, budget_.layout.method_arg, opt_.kv == FLYX_KV_FP8,
                              clean_backend_opts);
        p.experts = resident_experts >= 0 ? resident_experts : now.experts_per_layer;
        p.rows = passes_before_cut;
        p.prefill_row_bytes = now.prefill_row_bytes;
        p.session_row_bytes = now.session_row_bytes;
        p.compute = pass_compute;
        // The layers left in host memory, streamed whole every pass: the split's offloaded bytes past every layer's.
        if (resident_layers >= 0 && now.dense_layers > resident_layers) {
          auto every = make_open_options(*model_);
          every.gpu_layers_plus_one = flyx_encode_cap(now.dense_layers);
          flyx_load_estimate all{};
          if (api_->estimate_load(&model_->desc(), &every, free, total, &all) == 0) {
            const uint64_t off = now.offload_pinned_bytes + now.offload_pageable_bytes;
            p.streamed_bytes = double(off - std::min(off, all.offload_pinned_bytes + all.offload_pageable_bytes));
          }
        }
        const bool price_uses_link = (now.experts_per_layer > 0 && p.experts < now.experts_per_layer) ||
                                     p.streamed_bytes > 0 || budget_.layout.device_positions < opt_.max_ctx ||
                                     budget_.layout.copy_host > 0;
        if (price_uses_link) measure_link_rate();
        p.link.bytes_per_ms = link_bytes_per_ms_;
        price = p;
      }
    }
    bool retry_prefill = false;
    const int keep_sessions =
        session_limit > 0 ? session_limit : fully_resident ? kDefaultSessions : kOffloadDefaultSessions;
    const int max_auto = max_auto_prefill_rows();
    // Widened passes stop at kAutoMaxPrefillRows for every model, and so do the ones a cut priced for resident weights
    // restores (priced_cut: its target is no wider, fit_before_open): the backend's wider passes come from the
    // automatic size alone, where the room the weights leave is what the backend names for them (prefill_chunk_for).
    if (ok && (wide_prefill || restore) && (asked_ctx == opt_.max_ctx || priced_cut) &&
        prefill_chunk_ < std::min(opt_.max_ctx, max_auto)) {
      if (!widen_prefill(attempt_tiers, keep_sessions, retry_wide_rows,
                         wide_prefill ? std::min(max_auto, kAutoMaxPrefillRows) : std::min(passes_before_cut, max_auto),
                         price ? &*price : nullptr)) {
        // A wider plan can replace the backend's shared scratch even when lowering fails.
        // Reopen at the proven size and placement. If an intermediate pass remains, check its exact bill too.
        prefill_cap_ = prefill_chunk_;
        priced_cut = false;
        retry_prefill = true;
        ok = false;
      } else if (restore) {
        if (prefill_chunk_ >= passes_before_cut) {
          erase_adj("prefill_chunk");
        } else {
          upsert_adj("prefill_chunk", std::to_string(passes_before_cut), std::to_string(prefill_chunk_),
                     "Prefill passes of " + std::to_string(prefill_chunk_) + " rows instead of " +
                         std::to_string(passes_before_cut) + " (a slower prompt)");
        }
      }
    }
    if (ok && probe_split) {
      // The drafter loaded at a split this load's retries found, which fails the load below, unless the mapped path
      // can take it.
      const std::string why =
          resident_experts != plain_loaded
              ? split_name(plain_loaded) + ", where the drafter fits only " + split_name(resident_experts)
              : split_name(plain_loaded) + " by this load's own attempts, where plain decoding's own load can settle "
                                           "elsewhere";
      if (cold_path_auto && !cold_path_mapped && drafter_named) {
        tear_down();
        if (restart_mapped(why)) continue;
      }
    }
    if (ok && measured_final) {
      room_final = measured_final;
      room_final_deadband = measured_deadband;
    }
    // A drafter of the file's list that stands only on a split this load found by loading the target alone (the
    // refusal below the loop) is passed over for the next; one the caller named, or the last, is refused there.
    if (ok && probe_split && !settled) {
      tear_down();
      log::warn("flyx: the model file's drafter %s loads only beside a split found by probing; trying the next",
                opt_.drafter.empty() ? listed.c_str() : opt_.drafter.c_str());
      if (advance()) continue;
    }
    // A kept MTP that loaded stays: its context and layers are not weighed against none's (no list to choose from),
    // as a drafter the caller names is not.
    if (ok && mtp_kept && !settled) settled = true;
    if (ok && !settled) {
      // Streamed: the fit, not the caller (--gpu-layers), left some of the target's layers in RAM.
      const int layers =
          caps_layers < 0 && resident_layers >= 0 && resident_layers < fit_dense_layers ? resident_layers : INT_MAX;
      if (restoring) {  // the best loaded again: reported as it loaded now
        for (Drafted& d : drafted)
          if (d.drafter == opt_.drafter) d.ctx = opt_.max_ctx, d.layers = layers;
      } else {
        bool best = true;  // past every drafter loaded before: a longer context, or as long with more layers on the GPU
        for (const Drafted& d : drafted)
          best = best && (opt_.max_ctx > d.ctx || (opt_.max_ctx == d.ctx && layers > d.layers));
        std::vector<LoadAdjustment> adjustments = load_adjustments_;
        std::erase_if(adjustments, cost_fit_own);  // a load again fits its cost anew
        drafted.push_back(
            {opt_.drafter, opt_.max_ctx, layers, cur_dw, adjustments, vdev, opt_.vision_device, ple_placement});
        // Memory cut the context: the GPU (--kv-gpu caps its part only where the K/V past it went to host memory, else
        // all of it is there), or host memory unless --kv-gpu and --kv-ram both fixed their parts of the K/V (else a
        // smaller drafter leaves the GPU room for more of it, or host memory more beside the weights the fit moved).
        const bool cut =
            opt_.max_ctx < asked_ctx &&
            ((budget_.ctx_limit == plan::CtxLimit::kGpu &&
              (opt_.kv_gpu < 0 || budget_.layout.device_positions >= opt_.max_ctx)) ||
             (budget_.ctx_limit == plan::CtxLimit::kHost &&
              !(opt_.kv_gpu >= 0 && opt_.kv_ram > 0 && budget_.layout.device_positions >= opt_.kv_gpu)));
        const bool last = !(cut || layers != INT_MAX) || !next_opens();
        if (!(last && best)) {
          tear_down();
          advance();  // a later drafter, or back to the longest: this one at least
          continue;
        }
      }
      settled = true;
    }
    if (ok && a_list && opt_.drafter != first_drafter && opt_.drafter != "none") {
      // "dflash2 91136", or "dspine 262144 (57 layers on the GPU)" where the fit streamed the rest.
      const auto on_gpu = [](int layers) {
        if (layers == INT_MAX) return std::string();
        return " (" + std::to_string(layers) + (layers == 1 ? " layer" : " layers") + " on the GPU)";
      };
      std::string others;
      int layers = INT_MAX;
      bool by_layers = false;  // another got as long a context: the layers on the GPU chose
      for (const Drafted& d : drafted)
        if (d.drafter != opt_.drafter) {  // one loaded again before this one (restored) did not load then
          others += (others.empty() ? "" : ", ") + d.drafter + " " + std::to_string(d.ctx) + on_gpu(d.layers) +
                    (d.restored ? ", not loading again" : "");
          by_layers = by_layers || (d.ctx == opt_.max_ctx && !d.restored);
        } else {
          layers = d.layers;
        }
      upsert_adj("drafter", first_drafter, opt_.drafter,
                 "Drafter " + opt_.drafter + " for the longest context" +
                     (by_layers ? " with the most target layers on the GPU" : "") + " (" +
                     std::to_string(opt_.max_ctx) + " tokens" + on_gpu(layers) + "; " +
                     (others.empty() ? first_drafter + " does not load" : others) +
                     "): the model file's recommended drafters, in order");
    }
    if (ok) {
      loaded_tiers = attempt_tiers;
      opened_options = oo;
      opened_options.options = opened_backend_opts.c_str();
      break;
    }

    if (!retry_prefill && !reopen && !refit && (!opt_.elastic_load || !oom)) {
      if (probe == Probe::plain && drafter_model) model_ = std::move(drafter_model);
      // A drafter of the file's list the backend refuses where another loaded with the same options: its own refusal
      // (a drafter it does not run), passed over.  Before any loaded, the options may be what it refuses: the error.
      // Not where the device's context failed: no other drafter loads on it either.
      std::string lost;
      if (!settled && !drafted.empty() && !device_failed(&lost)) {
        const std::string passed = opt_.drafter;
        tear_down();
        if (advance()) {
          log::warn("flyx: the model file's drafter %s does not load (%s); retrying with %s", passed.c_str(),
                    attempt_err.c_str(), opt_.drafter.c_str());
          continue;
        }
      }
      *err = attempt_err;
      return false;
    }
    const uint64_t shortfall = measured_shortfall ? measured_shortfall : budget_.ctx_need_more;
    if (bm_ && opened && !session_host_least) {
      const int least_ctx = opt_.ctx_max     ? plan::kLeastCtx
                            : opt_.ctx_given ? initial_max_ctx
                                             : std::min(initial_max_ctx, kMinFittedCtx);
      // Placed whole (INT32_MAX, as account() and #113's tiered() place a session that fits): a device part ending at
      // the context is a layout in tiers to the CUDA backend, its copies staged through host memory, which would bill
      // host bytes such a session never keeps.
      const flyx_seq_layout on_gpu{least_ctx, INT32_MAX, attempt_tiers.method, attempt_tiers.method_arg, 0,
                                   FLYX_STRATA_INHERIT};
      flyx_seq_size size{};
      if (api_->seq_size(bm_, &on_gpu, &size) == 0) session_host_least = size.host;
    }
    // Tear down partial GPU allocations before stepping down a tier and retrying.
    plan::free_plans(api_, &plans_);
    if (bm_) {
      invalidate_new_planner_wall_quotes(); api_->close(bm_);
      bm_ = nullptr;
    }
    budget_ = plan::Budget{};
    ledger_.set_budget(0);

    if (retry_prefill || reopen) continue;
    if (refit) {
      // A cold pass-compute probe runs open()/lower_and_time() (loading decode/runtime modules X that a warm load also
      // pays before plan_memory()) plus prefill() (lazily loading prefill modules Y that a warm load pays out of
      // device_reserve() on its first prompt).  Across tear_down(), both X and Y persist in the CUDA context:
      //   - fit_before_open() sees free = F0 - X - Y, vs F0 on a warm load -> credit X + Y (refit_vram_paid_).
      //   - plan_memory() / scratch_keep_ see free = F0 - X - Y - W, vs F0 - X - W on a warm load -> credit only Y
      //     (measure_vram_paid_, measured across the probe's prefill calls and clamped to X + Y and cap).
      // Both stages then budget identical room and leave identical post-prefill headroom as a warm load.
      if (compute_refit && !refit_vram_paid_ && !measure_vram_paid_) {
        uint64_t after_free = 0, after_total = 0;
        query_vram(&after_free, &after_total);
        if (attempt_free > after_free && after_total > 0) {
          const uint64_t total_drop = attempt_free - after_free;
          const uint64_t base = plan::effective_device_reserve(after_total, gpu_paged, opt_.vram_reserve, vram_floor);
          const uint64_t cap = std::min<uint64_t>(base / 2, kRefitVramCreditCapBytes);
          refit_vram_paid_ = std::min(total_drop, cap);
          measure_vram_paid_ = std::min({probe_prefill_delta, total_drop, cap});
          if (opt_.verbose) {
            log::info("flyx: pass-compute refit VRAM credit: %.1f MiB pre-open, %.1f MiB post-open (observed %.1f / %.1f MiB)",
                      double(refit_vram_paid_) / double(1ull << 20), double(measure_vram_paid_) / double(1ull << 20),
                      double(total_drop) / double(1ull << 20), double(probe_prefill_delta) / double(1ull << 20));
          }
        }
      }
      prefill_cap_ = 0;
      passes_before_cut = 0;
      erase_adj("prefill_chunk");
      restart_fit();
      continue;
    }
    retry_wide_rows = 0;
    // The device refused the drafter's load on the mapped path the estimate alone gave (its weights, plans or a session
    // the GPU limits; not host memory's context): plain decoding's own load decides (doubt_mapped_path), before any
    // other step down.
    if (!host_ctx_oom && doubt_mapped_path(attempt_err)) continue;
    if (!host_ctx_oom && ple && ple_placement == FLYX_PLE_AUTO && oo.ple_placement == FLYX_PLE_GPU) {
      ahead.stop();
      // Off the device: the backend's placement for no free VRAM where it gives one (its host room leaves the
      // offloaded weights theirs), else the table's room alone.
      flyx_load_estimate off_device{};
      ple_placement = query_estimate(0, 0, &off_device) && off_device.ple_placement &&
                              off_device.ple_placement != FLYX_PLE_GPU
                          ? off_device.ple_placement
                          : interfaces::host_ple_placement(ple->nbytes, ple->read_at != nullptr, oo.ple_host_room,
                                                           oo.ple_hot_bytes);
      upsert_adj("ple", "gpu", "off-device", "moved PLE table off device after a VRAM allocation failure");
      continue;
    }
    uint64_t free_vram = 0, total_vram = 0;
    query_vram(&free_vram, &total_vram);
    flyx_load_estimate est{};
    const bool have_est = query_estimate(free_vram, total_vram, &est);
    // Moving weights from GPU to host RAM cannot reduce net host RAM usage when host memory capped the context.
    const auto fits = [&] {
      return !host_ctx_oom && have_est && total_vram && fit_weights(est, free_vram, total_vram, true, shortfall);
    };
    bool fitted = step_down(/*comfort_only=*/false, have_est ? &est : nullptr, free_vram, total_vram);
    // The least passes measured short (to_least), or the session shortfall exceeds everything shrinking prefill down to
    // kElasticMinPrefill could free: jump straight to the least passes with a smaller split instead of halving prefill
    // across multiple opens.
    const uint64_t max_prefill_savings =
        have_est && prefill_chunk_ > kElasticMinPrefill && (est.session_bytes || host_ctx_oom)
            ? uint64_t(prefill_chunk_ - kElasticMinPrefill) *
                  (host_ctx_oom ? est.prefill_row_bytes : est.prefill_row_bytes + est.session_row_bytes)
            : (host_ctx_oom ? 0 : UINT64_MAX);
    const bool prefill_insufficient = opened && lowered && shortfall > max_prefill_savings;
    if (!fitted && opened && (to_least || prefill_insufficient)) {
      const auto adjustments = load_adjustments_;
      const int cap = prefill_cap_, before_cut = passes_before_cut;
      fitted = smaller_prefill(/*least=*/true) && fits();
      if (!fitted) load_adjustments_ = adjustments, prefill_cap_ = cap, passes_before_cut = before_cut;
    }
    if (!fitted && host_ctx_oom && opened && !prefill_insufficient) fitted = smaller_prefill(/*least=*/true);
    if (!fitted) fitted = (!prefill_insufficient && !host_ctx_oom && opened && smaller_prefill()) || fits();
    // Plain decoding's own load first: the target alone, from the split it was held to.
    if (!fitted && kept_split_for_drafter && probe == Probe::none && !plain_probe_experts)
      fitted = begin_plain_probe();
    if (!fitted && kept_split_for_drafter && plain_experts &&
        restart_mapped(probe == Probe::plain ? std::string("where plain decoding does not load either")
                                             : split_name(plain_experts->experts) + ", which leaves it no room"))
      continue;
    if (!fitted) {
      if (probe == Probe::plain && drafter_model) model_ = std::move(drafter_model);
      // The file's next drafter before the error (#114), from the fit's start (advance).
      if (!settled && advance()) {
        log::warn("flyx: tight VRAM during load (%s); retrying with the model file's drafter %s", attempt_err.c_str(),
                  opt_.drafter.c_str());
        continue;
      }
      // Where host memory, not the GPU, stopped the fit (fitter.host_limited(): splits the GPU holds, none that host
      // memory takes), the error leads with it, naming the split it stopped with its own bytes; the last attempt's
      // own shortfall follows (an open of weights the fit could not lower: Flash-Next UD-IQ1_S at --ctx 1048576 on a
      // 16 GB GPU with 11.6 GiB of host room said only "Not enough VRAM while loading weights (16.61 GB GPU)" first).
      *err = fitter.host_limited() ? "Not enough host memory for " + std::to_string(initial_max_ctx) +
                                         "-token context: " + host_short_note() + ". The last attempt: " + attempt_err
                                   : attempt_err;
      if (kept_for_drafter)
        *err += " Beside --drafter " + opt_.drafter + ", prefill passes stay " + std::to_string(prefill_chunk_) +
                " rows: shorter ones could make its tokens differ from plain decoding's.";
      if ((kept_split_for_drafter && plain_experts) || probe == Probe::plain)  // plain decoding's own load failed too
        *err += split_for_drafter(-1);
      return false;
    }
    log::warn("flyx: tight VRAM during load (%s); retrying with: %s", attempt_err.c_str(),
              probe == Probe::plain && !load_adjustments_.size()     ? "the target alone, for plain decoding's split"
              : load_adjustments_.empty()                            ? "the same split"
                                                                     : load_adjustments_.back().detail.c_str());
  }

  if (probe_split) {
    // A split found by loading the target in this process does not stand: plain decoding's own load, in a process
    // with a few tens of MB more or less free memory, can settle at another (Inkling-2-Mini NVFP4 at 512K beside
    // DSpark on an RTX 5070 Ti: 109 here, 118 alone), and a drafter at the split found here would then decode with
    // other experts on the CPU.  The load fails naming the split the drafter fits, which --gpu-experts gives both.
    *err = "Not enough VRAM for the target's experts at plain decoding's split beside the drafter." +
           split_for_drafter(resident_experts);
    plan::free_plans(api_, &plans_);
    if (bm_) {
      invalidate_new_planner_wall_quotes(); api_->close(bm_);
      bm_ = nullptr;
    }
    budget_ = plan::Budget{};
    ledger_.set_budget(0);
    return false;
  }

  // The room a refit measured, for the next load of this configuration (dense loads; mapped experts take theirs back in
  // place on the same open).
  // The cache's record: where this load fit again (a refit, a context traded), the most it measured; where it took a
  // record, raise immediately or lower only when no external VRAM free occurred and the drop is at least one resident
  // layer, so stale excess heals without oscillating across adjacent splits.  Records measured under earlier drafters
  // of this load are persisted under their own keys as well.
  const auto keep_final = compute_room_write();
  for (const auto& [k, v] : pending_room_writes) {
    if (k == room_key && keep_final) continue;
    write_session_room(room_dir, k, v);
  }
  if (keep_final) {
    const bool fitted_again = refitted || room_kept > session_extra;
    write_session_room(room_dir, room_key, *keep_final);
    if (room_cached && !fitted_again)
      log::info("flyx: the session room kept for this configuration %s to %s, as measured on this open",
                *keep_final < *room_cached ? "lowered" : "raised", gb(*keep_final).c_str());
  }

  // The prefill passes the backend names for this load (warm_prefill_rows, ABI 88: where its kernels change with a
  // pass's rows and load on their first launch, and no pass moves a weight over the link), once the load has
  // succeeded, untimed: a prompt's first pass of a length then waits for no kernel's module.  It is given the longest
  // pass a prompt in the context runs (the passes' rows, or the context's longest prompt where that is shorter:
  // prompt_limit), the passes' alignment and the rows the load's rounds already prefilled (the calibration prompt's).
  // Explicit expert placement calibrates before a session layout exists. Its reservation uses static sizes,
  // but the published plan and later requests must agree with the OWNER's actual cache and ring dimensions.
  unified_manifest_load_ = bind_manifest_geometry;
  const double warm_t0 = os::now_ms();
  if ((bm_ != resource_plan_bm_ || active_resource_phase_ < 0 || active_resource_phase_ == 3) &&
      !publish_load_resource_manifest(err, /*publish_initial_decode=*/!hand_plan_.has_value() && !forced_.active))
    return false;
  // When a hand plan or forced prefill shape is active, the first pass that runs is that prefill
  // plan, not decode: defer ensure_decode_resource_plan until decode starts so load does not map
  // and immediately unmap the decode-resident expert set before prefill.
  if (active_resource_phase_ == 2 && !default_resource_layers_.empty() &&
      !hand_plan_.has_value() && !forced_.active && !ensure_decode_resource_plan(err))
    return false;
  if (opt_.warm_prefill && api_->warm_prefill_rows) {
    constexpr int kMostWarmPasses = 32;
    int32_t rows[kMostWarmPasses] = {};
    const int named = api_->warm_prefill_rows(bm_, std::min(prefill_chunk_, prompt_limit(opt_.max_ctx)), prefill_align_,
                                              calib_pass_rows_, rows, kMostWarmPasses);
    const std::vector<int> lengths(rows, rows + std::clamp(named, 0, kMostWarmPasses));
    if (!lengths.empty()) {
      if (opt_.verbose) {
        std::string list;
        for (int n : lengths) list += (list.empty() ? "" : ", ") + std::to_string(n);
        log::info("flyx: prefill warm-up: passes of %s rows", list.c_str());
      }
      if (const std::string why = spec::warm_prefill(api_, bm_, plans_.prefill, lengths, calibration_prompt());
          !why.empty() && opt_.verbose)
        log::info("flyx: prefill warm-up stopped at %s", why.c_str());
    }
  }
  const double warm_ms = os::now_ms() - warm_t0;

  // Record effective active drafter weight precision directly from the backend (ABI 48).
  if (drafter_ != "none" && api_->draft_weights) {
    if (const char* dw = api_->draft_weights(bm_); dw && *dw) active_draft_weights_ = dw;
  }

  if (opt_.verbose && has_vision()) log::info("flyx: vision encoder loaded");
  if (!layer_major_passes(err)) return false;
  full_session_.layout = budget_.layout;
  full_session_.sizing_epoch = ++session_bill_epoch_;
  if (api_->seq_size(bm_, &full_session_.layout, &full_session_.size) != 0) {
    *err = api_->last_error();
    return false;
  }
  budget_.session_bytes = full_session_.size.device;
  budget_.session_host_bytes = full_session_.size.host;
  budget_.session_host_mapped = full_session_.size.host_mapped;
  // --kv-ram 0 disables KV offload. All-device layouts can still have mandatory host checkpoint slabs.
  plan::KvTiers host = tiers;
  host.ram = opt_.kv_ram == 0 ? -1 : opt_.kv_ram;
  host.reserved = opt_.host_reserved;
  host.ram_reserve = opt_.ram_reserve;
  host.host_keep_profile = host_keep_profile_;
  if (opt_.kv_ram == 0) host.pageable_host = true;
  const os::HostMemory host_now = os::host_memory();
  host_ledger_.set_budget(opt_.kv_ram == 0 ? plan::host_budget(host, host_now) : budget_.host_budget);
  // Unmapped host allocations (checkpoints, pageable KV, host copies, SnapshotStore) cannot reuse a warm
  // cuMemCreate(HOST) driver pool; bound them separately by pageable host room.
  host_pageable_budget_ =
      opt_.kv_ram == 0 ? host_ledger_.budget() : std::min(host_ledger_.budget(), budget_.host_pageable_budget);
  if (full_session_.size.host_mapped > full_session_.size.host ||
      (ledger_.budget() && full_session_.size.device > budget_.sessions_room)) {
    *err = "backend session bill exceeds the planned device or mapped-host budget";
    return false;
  }
  const uint64_t full_unmapped = full_session_.size.host - full_session_.size.host_mapped;
  if (full_session_.size.host > host_room() || full_unmapped > host_pageable_room()) {
    const uint64_t left = full_session_.size.host > host_room() ? host_room() : host_pageable_room();
    *err = "not enough host memory for the session's K/V and checkpoints (" + gb(full_session_.size.host) + ", " +
           gb(left) + " left" +
           (resident_experts >= 0 || resident_layers >= 0 ? " beside the weights the GPU leaves there)" : ")");
    return false;
  }
  // A record of plain decoding's load was taken before this open, by the device's probe and the page-locked memory then:
  // checked again at what the open measured (memory another program took or let go of in between), before any session
  // or request plan.  Where it no longer holds, the load fails as one that took the record (load(): the record goes and
  // the target loads alone first).
  if (plain_load.cached) {
    std::string why;
    if (!plain_record_holds_open(plain_load, &why)) {
      *err = "the record no longer holds at this open (" + why + ")";
      return false;
    }
    if (opt_.verbose) log::info("flyx: the record of plain decoding's load holds at this open (%s)", why.c_str());
  }
  wanted_ctx_ = asked_ctx;
  if (budget_.layout.device_positions < opt_.max_ctx ||
      (budget_.layout.copy_host > 0 && full_session_.size.copies > 0)) {
    measure_link_rate();
  }
  loaded_open_ = make_open_options(*model_);
  loaded_open_text_ = clean_backend_opts;
  loaded_open_.options = nullptr;
  setup_request_plans(loaded_tiers, resident_experts, fit_experts, plan_switch, make_open_options(*model_),
                      opened_options, session_limit);
  if (std::string why; borrow_isolated(&why)) {
    if (err) {
      *err = "startup residency isolation: " + why;
      if (std::string lost; device_failed(&lost)) *err = "the GPU failed during the load: " + lost + " (" + *err + ")";
    }
    close_attempt();
    return false;
  }
  {
    double load_streamed_bytes = 0;
    flyx_load_estimate now{};
    bool have_now = false;
    if (api_->estimate_load && ((!pass_compute.empty()) || resident_layers >= 0)) {
      uint64_t free = 0, total = 0;
      query_vram(&free, &total);
      have_now = query_estimate(free, total, &now) && !now.cpu_experts;
      if (have_now && resident_layers >= 0 && now.dense_layers > resident_layers) {
        auto every = make_open_options(*model_);
        every.gpu_layers_plus_one = flyx_encode_cap(now.dense_layers);
        flyx_load_estimate all{};
        if (api_->estimate_load(&model_->desc(), &every, free, total, &all) == 0) {
          const uint64_t off = now.offload_pinned_bytes + now.offload_pageable_bytes;
          load_streamed_bytes = double(off - std::min(off, all.offload_pinned_bytes + all.offload_pageable_bytes));
        }
      }
    }
    {
      std::lock_guard<std::mutex> plan_lock(plan_mu_);
      dyn_.streamed_bytes = load_streamed_bytes;
    }
    std::lock_guard<std::mutex> lock(pass_compute_mu_);
    pass_compute_from_cache_ = false;
    pass_compute_cache_dir_.clear();
    pass_compute_cache_key_.clear();
    pass_compute_cached_.points.clear();
    pass_compute_shape_ = {};
    pass_compute_experts_ = 0;
    pass_compute_streamed_bytes_ = 0;
    pass_compute_rate_ = plan::kDefaultLinkBytesPerMs;
    pass_compute_stale_streak_ = 0;
    pass_compute_stale_dir_ = 0;
    if (pass_compute_loaded_from_disk && !room_dir.empty() && !pass_compute_key.empty() && !pass_compute.empty() &&
        have_now) {
      pass_compute_shape_ = joint_shape(*model_, now, budget_.layout.method, budget_.layout.method_arg,
                                       opt_.kv == FLYX_KV_FP8, opened_options.options);
      pass_compute_experts_ = resident_experts >= 0 ? resident_experts : now.experts_per_layer;
      pass_compute_streamed_bytes_ = load_streamed_bytes;
      pass_compute_rate_ = link_bytes_per_ms_ > 0 ? link_bytes_per_ms_ : plan::kDefaultLinkBytesPerMs;
      pass_compute_cache_dir_ = room_dir;
      pass_compute_cache_key_ = pass_compute_key;
      pass_compute_cached_ = pass_compute;
      pass_compute_from_cache_ = true;
    }
  }
  if (opt_.verbose)
    log::info("flyx: prefill passes of %d rows, %.1f MiB shared workspace", prefill_chunk_,
              double(budget_.workspace.bytes()) / (1 << 20));
  log_memory_plan(asked_ctx);
  if (!load_adjustments_.empty()) {
    log::warn("flyx: adjusted load for available VRAM:");
    for (const LoadAdjustment& a : load_adjustments_) log::warn("flyx:   - %s", a.detail.c_str());
    const std::string dw_tag = active_draft_weights_.empty() ? "" : (" (" + active_draft_weights_ + ")");
    log::warn("flyx: active config: drafter=%s%s, vision=%s, context=%d", drafter_.c_str(), dw_tag.c_str(),
              has_vision() ? opt_.vision_device.c_str() : "off", opt_.max_ctx);
  }
  if (opt_.plan_shadow && !unified_manifest_load_ && api_->plan_facts && api_->estimate_load) {
    // The chooser's candidates and their layouts (shadow mode: it logs, the load's plan runs).
    std::unique_ptr<interfaces::Model> plain_target;
    PlanShadow::LoadState ps;
    ps.api = api_;
    ps.bm = bm_;
    ps.model = model_.get();
    ps.tiers = tiers;
    ps.budget = &budget_;
    ps.prefill_chunk = prefill_chunk_;
    ps.prefill_align = prefill_align_;
    ps.max_ctx = opt_.max_ctx;
    ps.resident_experts = resident_experts;
    ps.has_drafter = model_->drafters() > 0 && opt_.speculative;
    ps.kv_fp8 = opt_.kv == FLYX_KV_FP8;
    ps.cuda_storage = backend_name_ == "cuda";
    ps.compact_hosted_copies = interfaces::backend_opt_get(clean_backend_opts, "strata_compact") == "1" &&
                               interfaces::backend_opt_get(clean_backend_opts, "strata_scan") != "cores";
    const std::string user_switch = interfaces::backend_opt_get_switch(initial_backend_opts);
    if (budget_.layout.method == FLYX_KV_AUTO && opt_.kv_gpu < 0 && opt_.kv_ram != 0 && device_.mem_total &&
        (user_switch.empty() || user_switch == "-1")) {
      ps.auto_switch_room = device_.mem_free - std::min(device_.mem_free, base_device_reserve(device_.mem_total));
      const auto pinned = interfaces::backend_opt_get_switch(clean_backend_opts);
      ps.loaded_switch_pinned = !pinned.empty() && pinned != "-1";
    }
    ps.cpu_split_refused = cold_path_mapped;
    ps.live = opt_.plan_live;
    ps.calibration_file = opt_.plan_calibration;
    ps.verbose = opt_.verbose;
    ps.estimate = [&](const std::string& extra, bool plain, flyx_load_estimate* out) {
      const interfaces::Model* m = model_.get();
      if (plain && (model_->drafters() > 0 || model_->vision())) {
        if (!plain_target) {
          interfaces::ModelOptions base = mo;
          base.drafter = "none";
          base.speculative = false;
          base.vision = false;
          std::string why;
          plain_target = interfaces::open_model(file_, base, &why);
        }
        if (!plain_target) return false;
        m = plain_target.get();
      }
      flyx_open_options oo = make_open_options(*m);
      const std::string opts = clean_backend_opts.empty() ? extra : clean_backend_opts + "," + extra;
      oo.options = opts.c_str();
      *out = {};
      return api_->estimate_load(&m->desc(), &oo, device_.mem_free, device_.mem_total, out) == 0;
    };
    plan_shadow_ = std::make_unique<PlanShadow>();
    if (!plan_shadow_->init(ps)) plan_shadow_.reset();
    // Track A P1-P3 shadow wiring (FLYX_USE_NEW_PLANNER only; default path
    // runs nothing here). Builds a quote via the shared concrete MemoryTable
    // L2 boundary, calls rank_candidates in shadow, and prepares the
    // apply_candidate handoff skeleton without altering the load's chosen
    // placement. Real memory room is verified by the backend's own bills;
    // nothing is guessed.
    if (plan::use_new_planner() && api_ && bm_) {
      if (!step4_sink_) step4_sink_ = std::make_unique<exec::LiveMeasurementSink>();
      if (!step4_prices_mgr_) step4_prices_mgr_ = std::make_unique<exec::PlanPricesManager>();
      if (!opt_.plan_trace_path.empty()) {
        if (!step4_plan_trace_) step4_plan_trace_ = std::make_unique<exec::PlanTraceWriter>();
        std::string trace_err;
        if (!step4_plan_trace_->open(opt_.plan_trace_path, &trace_err)) {
          log::warn("flyx: %s", trace_err.c_str());
        }
      }
      // ONE coherent live snapshot outside locks: memory, host, pinned,
      // facts, seq, and estimate are each queried once and the frozen values
      // are returned from the shadow backend below. Never mixes load-time
      // dyn_.estimate_free/total with live calls.
      flyx_memory_info live_mem{};
      bool have_live_mem = api_->memory && api_->memory(bm_, &live_mem) == 0;
      const os::HostMemory live_ram = os::host_memory();
      uint64_t pinned_usage = 0, pinned_cap = 0;
      bool have_pinned = api_->host_pinned && api_->host_pinned(&pinned_usage, &pinned_cap) == 0;
      // The backend's pinned room; unknown (nullopt) where it reports none or fails.
      std::optional<uint64_t> live_pinned_room;
      if (uint64_t room = 0; flyx_backend_has_free_pinned_mem(api_) && api_->free_pinned_ram_bytes(&room) == 0)
        live_pinned_room = room;
      flyx_plan_facts live_facts{};
      bool have_facts = api_->plan_facts && api_->plan_facts(bm_, &live_facts) == 0;
      flyx_seq_size live_seq{};
      bool have_seq = api_->seq_size && api_->seq_size(bm_, &budget_.layout, &live_seq) == 0;
      flyx_load_estimate live_est{};
      bool have_est = false;
      if (api_->estimate_load && have_live_mem) {
        const flyx_open_options oo = make_open_options(*model_);
        if (api_->estimate_load(&model_->desc(), &oo, live_mem.free, live_mem.total, &live_est) == 0) {
          have_est = true;
        }
      }
      // Post-open shadow quote only: telemetry-only, never a pre-open load
      // Resolve resident counts from the single coherent live estimate where
      // all-resident. No second query_vram/estimate_load: reuse have_est/live_est.
      int resolved_layers = resident_layers;
      int resolved_experts = resident_experts;
      {
        if (have_est) {
          if (resolved_layers < 0) resolved_layers = live_est.dense_layers;
          if (resolved_experts < 0) resolved_experts = live_est.experts_per_layer;
        }
      }
      if (resolved_layers < 0 || resolved_experts < 0) {
        if (opt_.verbose) log::info("flyx: new planner shadow: unavailable (unresolved resident counts)");
      } else {
        // Real pass order from the load's widening, never a fabricated default.
        const interfaces::PrefillOrder live_order =
            layer_major_widened_ ? interfaces::PrefillOrder::layer_by_layer : interfaces::PrefillOrder::pass_by_pass;
        // Real cold path from the single coherent live facts/estimate; unknown
        // stays unavailable. No second plan_facts/estimate_load calls.
        interfaces::ColdExpertPath live_cold = interfaces::ColdExpertPath::gpu_reads_ram;
        bool cold_known = false;
        if (have_facts) {
          if (live_facts.path == plan::kMapped) {
            live_cold = interfaces::ColdExpertPath::gpu_reads_ram;
            cold_known = true;
          } else if (live_facts.path == plan::kHybrid) {
            live_cold = interfaces::ColdExpertPath::gpu_and_cpu;
            cold_known = true;
          } else if (live_facts.path == plan::kCpuPath) {
            live_cold = interfaces::ColdExpertPath::cpu;
            cold_known = true;
          }
        }
        if (!cold_known && have_est) {
          if (live_est.cold_path == plan::kMapped) {
            live_cold = interfaces::ColdExpertPath::gpu_reads_ram;
            cold_known = true;
          } else if (live_est.cold_path == plan::kHybrid) {
            live_cold = interfaces::ColdExpertPath::gpu_and_cpu;
            cold_known = true;
          } else if (live_est.cold_path == plan::kCpuPath) {
            live_cold = interfaces::ColdExpertPath::cpu;
            cold_known = true;
          }
        }
        if (!cold_known) {
          if (opt_.verbose) log::info("flyx: new planner shadow: unavailable (unknown cold path)");
        } else {
          // Build ONE owned, generation-checked snapshot for request-boundary
          // shadow. Generation is current shadow_version_; validity requires
          // all live captures plus resolved placement and known cold path.
          ShadowSnapshot snap;
          snap.generation = shadow_version_.load();
          snap.valid = have_live_mem && have_seq && have_est && have_facts;
          snap.gpu_layers = resolved_layers;
          snap.gpu_experts_per_layer = resolved_experts;
          snap.rows_per_pass = prefill_chunk_;
          snap.has_full_width_sample = has_full_width_sample_;
          snap.order = live_order;
          snap.cold_path = live_cold;
          {
            flyx_open_options oo = make_open_options(*model_);
            oo.options = nullptr;
            snap.open_options = oo;
          }
          snap.open_options_text = clean_backend_opts;
          // Keep open_options.options == nullptr in storage (copy would dangle);
          // use resolved_open_options() for a local copy when calling estimate.
          snap.host_reserved = opt_.host_reserved;
          snap.ram_reserve = opt_.ram_reserve;
          snap.host_keep_profile = host_keep_profile_;
          snap.model = model_.get();
          if (have_live_mem) snap.memory = live_mem;
          snap.host_ram = live_ram;
          if (have_pinned) snap.host_pinned = std::pair<uint64_t, uint64_t>{pinned_usage, pinned_cap};
          if (live_pinned_room.has_value()) snap.free_pinned_ram_bytes = *live_pinned_room;
          if (have_seq) {
            snap.seq_size = live_seq;
            snap.qsa_host_memory_class = plan::observed_qsa_host_memory_class(ps.cuda_storage, snap.seq_size);
            snap.seq_layout = budget_.layout;
          }
          snap.compact_hosted_copies = interfaces::backend_opt_get(clean_backend_opts, "strata_compact") == "1" &&
                                       interfaces::backend_opt_get(clean_backend_opts, "strata_scan") != "cores";
          if (have_est) {
            snap.load_estimate = live_est;
            snap.placement_source = ShadowSnapshot::PlacementSource::estimated;
          }
          if (have_facts) snap.plan_facts = live_facts;
          {
            double lr = 0;
            if (api_->link_rate && api_->link_rate(&lr) == 0 && lr > 0) {
              snap.pcie_bytes_per_ms = lr;
            } else if (link_bytes_per_ms_ > 0) {
              snap.pcie_bytes_per_ms = link_bytes_per_ms_;
            }
          }
          if (budget_.workspace.bytes() > 0 && prefill_chunk_ > 0) {
            snap.workspace_bytes = budget_.workspace.bytes();
          }
          for (const auto& s : new_planner_wall_quotes_) {
            if (s.load_attempt_id != new_planner_load_attempt_) continue;
            ShadowPassTiming pt;
            pt.candidate_id = s.candidate_id;
            pt.pass_pos = 0;
            pt.rows = s.rows;
            pt.ms = s.ms;
            pt.generation = snap.generation;
            snap.wall_timings.push_back(std::move(pt));
          }
          snap.valid = snap.valid && resolved_layers >= 0 && resolved_experts >= 0;
          shadow_snapshot_ = snap;
          if (plan_shadow_) {
            plan_shadow_->set_shadow_snapshot(snap);
          }
          // Route through the EXACT SAME concrete MemoryTable L2 boundary as
          // the P6 callers (no ad-hoc load-time adapter): the table plus the
          // snapshot's own matrix, shape, and single live request.
          const plan::QuoteRequest new_req = make_shadow_quote_request(snap, budget_.layout.strata_from);
          plan::MemoryTable new_table(make_shadow_observed_sizing(snap),
                                      shadow_memory_entries(snap),
                                      shadow_memory_size_calculator(snap), {},
                                      /*shadow_only=*/true);
          std::string new_reason;
          if (const auto new_quote =
                  new_table.memory_needed(new_req, make_shadow_available_memory(snap), &new_reason)) {
            // L3 unit pricing (PlanTable::build + pick_offload_plan) lands in Step
            // 4; until then the load-time shadow stops at the L2 byte truth plus
            // the unit-candidate enumeration (telemetry-only).
            const plan::BakedState baked_lite =
                make_load_shadow_baked_state(snap, new_req, *new_quote, prefill_chunk_);
            const auto unit_qset =
                build_plans_from_quote_list(baked_lite, new_quote->candidates, "", new_table.entries());
            if (opt_.verbose)
              log::info("flyx: new planner shadow (telemetry-only): %llu L2 candidates quoted, %llu unit plans (%s)",
                        static_cast<unsigned long long>(new_quote->candidates.size()),
                        static_cast<unsigned long long>(unit_qset.plans.size()),
                        new_reason.empty() ? "quoted" : new_reason.c_str());
          } else if (opt_.verbose) {
            log::info("flyx: new planner shadow: no quote (%s)", new_reason.c_str());
          }
        }
      }
    }
  }
  // A device whose context failed on the way (a step that went on without it: the request plans' residency probe, which
  // turns the plans off) fails the load saying so.  Before, the load reported the model ready, and every request was
  // then refused for memory: memory() answers the failure, so no room was ever counted.
  if (std::string lost; device_failed(&lost)) {
    *err = "the GPU failed during the load: " + lost;
    return false;
  }
  t[6] = os::now_ms();
  if (opt_.verbose)
    log::info("flyx: load %.2f s: file %.2f s (%s), tokenizer and chat template %.2f s, backend library "
              "%.2f s, model %.2f s, backend open %.2f s, plans %.2f s, rounds timed %.2f s, prefill warm-up %.2f s, "
              "memory %.2f s",
              (t[6] - t[0]) / 1000, (t[1] - t[0]) / 1000, ahead.what().c_str(), (t[2] - t[1]) / 1000,
              (t[3] - t[2]) / 1000, (t[4] - t[3]) / 1000, (t[5] - t[4]) / 1000, lower_ms_ / 1000, timed_ms_ / 1000,
              warm_ms / 1000, std::max(0.0, t[6] - t[5] - lower_ms_ - timed_ms_ - warm_ms) / 1000);
  if (expert_fit) {
    // The mapped residency moves keep the open's arithmetic and may change the resident count.
    if (opened_expert_fit && resident_experts >= 0) opened_expert_fit->experts = resident_experts;
    *expert_fit = opened_expert_fit;
  }
  return true;
}

std::string Engine::round_name(size_t i) const {
  const int d = plans_.drafters[i];
  const std::string width = std::to_string(plans_.widths[i]);
  if (d >= 0 && plans_.widths[i] == 0) return std::string(model_->drafter_name(d)) + " warm-up";
  return d < 0 ? width : std::string(model_->drafter_name(d)) + (plans_.drafter_trees[i] ? " tree " : " ") + width;
}

plan::SessionPlan Engine::plan_for_capacity(int capacity) const {
  std::lock_guard lock(session_mu_);
  // ABI 56 permits draft windows and their rollback policy to depend on the sequence capacity.
  if (model_->drafters() > 0) return full_session_;
  const auto shorter = plan::plan_for_capacity(api_, bm_, full_session_, capacity,
                                              ledger_.budget() ? budget_.sessions_room : UINT64_MAX, host_room(),
                                              host_pageable_budget_);
  if (qsa_rounds(full_session_.layout) != qsa_rounds(shorter.layout)) return full_session_;
  return shorter;
}

void Engine::setup_request_plans(const plan::KvTiers& tiers, int resident_experts, bool fit_experts, bool requested,
                                 const flyx_open_options& estimate, const flyx_open_options& opened, int session_limit) {
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    dyn_ = DynamicPlans{};
    plan_weights_.clear();
  }
  auto off = [&](const char* why) {
    dyn_.off_why = why;
    if (opt_.verbose) log::info("flyx: per-request plans off: %s", why);
  };
  if (!requested) return off("--plan-switch off");
  if (!api_->set_expert_residency || !api_->estimate_load) return off("the backend moves no expert residency");
  if (!fit_experts) return off("--gpu-experts gives the split");
  if (opt_.kv_gpu >= 0 || opt_.kv_copy_gpu >= 0) return off("--kv-gpu or --kv-copy-gpu gives the K/V's placement");
  if (!opt_.elastic_load) return off("the elastic load is off");
  dyn_.open = estimate;
  dyn_.open_text = estimate.options;
  dyn_.open.options = dyn_.open_text.c_str();
  dyn_.estimate_free = device_.mem_free;
  dyn_.estimate_total = device_.mem_total;
  flyx_open_options o = dyn_.open;
  flyx_load_estimate est{}, whole{};
  if (api_->estimate_load(&model_->desc(), &o, dyn_.estimate_free, dyn_.estimate_total, &est) != 0 ||
      est.experts_per_layer <= 0)
    return off("the model has no expert axis");
  if (est.cpu_experts) return off("cold experts on the CPU: the split changes the tokens");
  // The CPU path keeps its cold experts in its own slots and host copies; the backend moves mapped experts' residency
  // alone (set_expert_residency), so a plan there would park the session only to be refused.  Under q8x the CPU path
  // gives the GPU's bits at every split, so the estimate's cpu_experts does not say it is loaded: the backend's facts
  // do.
  if (flyx_plan_facts facts{}; api_->plan_facts && api_->plan_facts(bm_, &facts) == 0 && facts.path == 3)
    return off("cold experts on the CPU path: the backend moves mapped experts' residency alone");
  o.gpu_experts_plus_one = flyx_encode_cap(-1);
  if (api_->estimate_load(&model_->desc(), &o, dyn_.estimate_free, dyn_.estimate_total, &whole) != 0) whole = est;
  dyn_.shape = joint_shape(*model_, est, budget_.layout.method, budget_.layout.method_arg, opt_.kv == FLYX_KV_FP8,
                           opened.options);
  if (dyn_.shape.moe_visits == 0 || dyn_.shape.experts <= 0) return off("no routed experts a round reads");
  dyn_.prefill_fixed_bytes = est.prefill_fixed_bytes;
  dyn_.prefill_row_bytes = est.prefill_row_bytes;
  dyn_.session_row_bytes = est.session_row_bytes;
  dyn_.tiers = tiers;
  dyn_.experts = dyn_.load_experts = resident_experts >= 0 ? resident_experts : est.experts_per_layer;
  dyn_.high = std::min(dyn_.shape.experts, std::max(whole.experts_per_layer, dyn_.experts));
  dyn_.base_rows = prefill_base();
  // As many full-context sessions as the load plans (--sessions N, else kOffloadDefaultSessions, at most what the
  // sessions' room holds), each at the load's placement: admission sizes a new or grown session by it.
  dyn_.planned = session_limit > 0 ? session_limit : kOffloadDefaultSessions;
  auto cap_sessions = [&](uint64_t bytes, uint64_t room) {
    if (bytes) dyn_.planned = int(std::min<uint64_t>(uint64_t(dyn_.planned), room / bytes));
  };
  const auto& one = full_session_.size;
  if (ledger_.budget()) cap_sessions(one.device, budget_.sessions_room);
  cap_sessions(one.host, host_room());
  cap_sessions(one.host - one.host_mapped, host_pageable_budget_);
  // Whether this load's residency moves at all, asked only (-1: nothing moves): a load that maps no expert (every
  // expert resident, the default where the model fits; residency changes off) refuses every move, each one after its
  // session's whole state went to host memory and back (plan_move).
  flyx_residency_cost probe{};
  if (const int rc = api_->set_expert_residency(bm_, -1, &probe); rc != 0)
    return off(rc == 2 ? "the load maps no expert whose residency moves (every expert resident, or residency changes "
                         "off)"
                       : "the backend refused a residency change at load");
  // The load's figures the residency changes are set from (plan_follow_weights), taken before the seed moves anything.
  flyx_memory_info held{};
  api_->memory(bm_, &held);
  dyn_.weights_at_load = held.weights;
  note_weight_bytes(dyn_.experts, held.weights);
  dyn_.lease_at_load = budget_.weights.bytes();
  dyn_.workspace_at_load = budget_.workspace.bytes();
  dyn_.room_at_load = budget_.sessions_room;
  dyn_.host_at_load = host_ledger_.budget();  // --kv-ram 0: the host's spare memory, not budget_.host_budget (0)
  dyn_.host_pageable_at_load = host_pageable_budget_;
  dyn_.widths = opt_.prefill_chunk <= 0 && !layer_major_widened_ && budget_.workspace.bytes() > 0;
  if (!workspace_at_.count(prefill_chunk_)) workspace_at_[prefill_chunk_] = held.workspace;
  plan_refresh_routes();
  // The residency seed's step: past one device piece (flyx_memory_info::granularity) in every expert plane.  A plane's
  // pages move by whole pieces, so a step of fewer experts than a piece holds of the plane an expert takes least of
  // moves none of that plane's pages (Flash-Next's 512 experts a layer: a 2 MiB piece holds several of a plane), and
  // the seed timed a call's fixed cost against no bytes.  1 where the backend reports no granularity or the model no
  // expert planes.
  int seed_step = 1;
  if (const uint64_t stride = expert_plane_stride(*model_); held.granularity > 0 && stride > 0)
    seed_step = int(std::min<uint64_t>(uint64_t(std::max(1, dyn_.shape.experts)), (held.granularity + stride - 1) / stride));
  std::string seed_err;
  if (!plan_seed_link(seed_step, held.granularity, opened, &seed_err)) return off(seed_err.c_str());
  dyn_.on = true;
  if (opt_.verbose) {
    const double rate_gb_s =
        (dyn_.link.bytes_per_ms > 0 ? dyn_.link.bytes_per_ms : plan::kDefaultLinkBytesPerMs) / 1e6;
    log::info("flyx: per-request plans on: %d of %d experts a layer resident, at most %d, link %.1f GB/s%s "
              "(policy: %.0f%% of a request and %.0fx the switch over %d requests); a plan leaves %d full-context "
              "sessions %.2f GB, each %.1f KB more a pass row",
              dyn_.experts, dyn_.shape.experts, dyn_.high, rate_gb_s,
              dyn_.link.bytes_per_ms > 0 ? "" : " fallback", dyn_.policy.min_gain * 100, dyn_.policy.cost_factor,
              dyn_.policy.horizon, dyn_.planned, double(dyn_.planned) * double(one.device) / 1e9,
              dyn_.session_row_bytes / 1e3);
  }
}

bool Engine::session_plan(const flyx_seq_layout& layout, plan::SessionPlan* out, std::string* err) const {
  std::lock_guard lock(session_mu_);
  const flyx_seq_layout& loaded = full_session_.layout;
  if (layout.method != loaded.method || layout.method_arg != loaded.method_arg ||
      layout.strata_from != loaded.strata_from)
    return *err = "another K/V method, copy or AUTO switch than the loaded sessions'", false;
  *out = {};
  out->layout = layout;
  out->sizing_epoch = session_bill_epoch_;
  if (api_->seq_size(bm_, &layout, &out->size) != 0) {
    const char* detail = api_->last_error();
    return *err = std::string("seq_size: ") + (detail && *detail ? detail : "refused"), false;
  }
  return true;
}

bool Engine::reserve_session(const plan::SessionPlan& plan, Lease* gpu, Lease* host, Lease* pageable, std::string* err) {
  static std::atomic<uint64_t> next_id{1};
  const auto owner = std::to_string(next_id++);
  std::lock_guard lock(session_mu_);
  if (plan.size.host_mapped > plan.size.host) {
    *err = "backend session bill has host_mapped exceeding host";
    return false;
  }
  const uint64_t unmapped = plan.size.host - plan.size.host_mapped;
  const uint64_t pg_used = host_unmapped_in_use();
  const uint64_t pg_avail = host_pageable_budget_ > pg_used ? host_pageable_budget_ - pg_used : 0;
  // A zero host budget means no host bytes (the device ledger also supports an unknown budget).
  if (plan.size.host > host_ledger_.available() || unmapped > pg_avail) {
    *err = "not enough host memory for another session's K/V and checkpoints (--kv-ram)";
    return false;
  }
  // Track D rule 4 (admission never spends return space): while a borrow
  // or deferred replacement return is due, the L2-quoted return fence stays
  // out of session admission. Spending it would strand the return with no
  // provable peak.
  const uint64_t borrow_fence = borrow_return_due() ? borrow_.return_fence_bytes.load(std::memory_order_acquire) : 0;
  const uint64_t p7_fence =
      new_planner_.initialized ? deferred_return_fence_bytes_.load(std::memory_order_acquire) : 0;
  const uint64_t fence = std::max(borrow_fence, p7_fence);
  const uint64_t session_dev_bill = plan::session_device_bill(plan.size, unified_manifest_ready_);
  if (fence > 0) {
    const uint64_t avail = ledger_.available();
    if (session_dev_bill > avail - std::min(fence, avail)) {
      if (err) *err = "not enough GPU memory for another session: return space fenced for a due borrow return";
      return false;
    }
  }
  Lease device = ledger_.reserve("session", owner, session_dev_bill, err);
  if (!device) {
    *err = "not enough GPU memory for another session: " + *err;
    return false;
  }
  Lease total_host = host_ledger_.reserve("session", owner, plan.size.host, err);
  if (!total_host) return false;
  *pageable = pageable_ledger_.reserve("session", owner, unmapped, err);
  if (!*pageable) return false;
  *host = std::move(total_host);
  *gpu = std::move(device);
  host_mapped_.fetch_add(plan.size.host_mapped);
  return true;
}

namespace exec {

CommittedSessionBills committed_session_bills(const flyx_seq_size& owner, const flyx_seq_size& off) {
  const auto unmapped = [](const flyx_seq_size& s) { return s.host > s.host_mapped ? s.host - s.host_mapped : 0; };
  CommittedSessionBills b;
  b.known = true;
  // Outside the pool: the pool's K/V objects are the manifest's, and a sequence without them reports its whole bill.
  b.first_device = plan::session_device_bill(owner, /*manifest_ready=*/true);
  b.additional_device = plan::session_device_bill(off, /*manifest_ready=*/true);
  b.first_pinned = owner.pinned;
  b.additional_pinned = off.pinned;
  b.first_host = owner.host;
  b.additional_host = off.host;
  b.first_unmapped = unmapped(owner);
  b.additional_unmapped = unmapped(off);
  return b;
}

int sessions_in_live_free(const SessionCounts& c) {
  if (!c.admission_locked) return 0;
  return std::max(0, c.leased - std::max(0, c.in_flight));
}

PendingSessions pending_sessions(const CommittedSessionBills& bills, int committed, int counted, bool owner_taken) {
  PendingSessions p;
  const int n = std::max(1, committed);
  p.sessions = std::max(0, n - std::max(0, counted));
  p.owner_taken = owner_taken;
  if (!bills.known) return p;
  const auto tier = [&](uint64_t first, uint64_t additional) {
    return plan::pending_session_bytes(n, counted, owner_taken, first, additional);
  };
  p.device = tier(bills.first_device, bills.additional_device);
  p.pinned = tier(bills.first_pinned, bills.additional_pinned);
  p.host = tier(bills.first_host, bills.additional_host);
  p.unmapped = tier(bills.first_unmapped, bills.additional_unmapped);
  return p;
}

uint64_t session_device_reserve(uint64_t total, bool gpu_paged, int64_t user_reserve, uint64_t live_floor,
                                uint64_t device_floor, uint64_t granularity) {
  return plan::paged_prefill_device_reserve(total, gpu_paged, user_reserve, std::max(live_floor, device_floor),
                                            granularity);
}

CommittedRoom committed_session_room(plan::SessionRoomInputs in, const CommittedSessionBills& bills,
                                     const SessionCounts& counts) {
  CommittedRoom out;
  out.pending =
      pending_sessions(bills, counts.committed, sessions_in_live_free(counts), counts.paged_owners > 0);
  // session_room prices its first session at session_bill and each later at additional_session_bill: the pending
  // ones start at B1 while the slots are free, at Bn once an owner holds them.
  in.sessions = std::max(1, out.pending.sessions);
  in.session_bill = out.pending.owner_taken ? bills.additional_device : bills.first_device;
  in.additional_session_bill = bills.additional_device;
  out.in = in;
  out.room = plan::session_room(in);
  out.need = out.pending.sessions > 0 ? out.room.need : 0;
  out.shortfall = out.room.known && out.need > out.room.room ? out.need - out.room.room : 0;
  return out;
}

}  // namespace exec

void Engine::note_paged_owner(bool live) {
  if (live) {
    paged_owners_.fetch_add(1, std::memory_order_acq_rel);
    return;
  }
  int n = paged_owners_.load(std::memory_order_acquire);
  while (n > 0 && !paged_owners_.compare_exchange_weak(n, n - 1, std::memory_order_acq_rel)) {
  }
}

exec::SessionCounts Engine::session_counts() const {
  exec::SessionCounts c;
  // Tried for a moment, never waited on: prefill_budgets runs under resource_plan_mu_, which session_mu_'s holders take
  // (the forced shape's publish under borrow_mu_ then session_mu_).  A holder that keeps it past the moment (a plan
  // move on another thread) leaves the counts unlocked: nothing then counts as made.
  std::unique_lock<std::recursive_mutex> admission(session_mu_, std::try_to_lock);
  const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
  while (!admission.owns_lock() && std::chrono::steady_clock::now() < until) {
    std::this_thread::yield();
    (void)admission.try_lock();
  }
  c.admission_locked = admission.owns_lock();
  c.committed = std::max(1, committed_sessions_.load(std::memory_order_acquire));
  c.leased = ledger_.reservations("session");
  c.in_flight = session_allocations_.load(std::memory_order_acquire);
  c.paged_owners = paged_owners_.load(std::memory_order_acquire);
  return c;
}

bool Engine::probe_session_bills(const flyx_seq_layout& layout, exec::CommittedSessionBills* out,
                                 std::string* err) const {
  *out = {};
  if (!api_ || !bm_ || !api_->seq_size) return *err = "no backend model to size sessions", false;
  flyx_seq_layout owner = layout, off = layout;
  owner.paged_kv = FLYX_PAGED_KV_OWNER;
  off.paged_kv = FLYX_PAGED_KV_OFF;
  flyx_seq_size owner_size{}, off_size{};
  if (api_->seq_size(bm_, &owner, &owner_size) == 0 && api_->seq_size(bm_, &off, &off_size) == 0) {
    *out = exec::committed_session_bills(owner_size, off_size);
    return true;
  }
  // A backend that sizes neither mode: every session as the layout as given prices it (one bill, as before ABI 113).
  flyx_seq_size live{};
  if (api_->seq_size(bm_, &layout, &live) != 0) {
    const char* detail = api_->last_error ? api_->last_error() : nullptr;
    return *err = std::string("seq_size: ") + (detail && *detail ? detail : "refused"), false;
  }
  *out = exec::committed_session_bills(live, live);
  out->from_live = true;
  return true;
}

void Engine::store_session_bills(const exec::CommittedSessionBills& bills, uint64_t epoch) const {
  std::lock_guard<std::mutex> lock(session_bills_mu_);
  session_bills_.valid = bills.known;
  session_bills_.epoch = epoch;
  session_bills_.bills = bills;
}

void Engine::invalidate_session_bills() const {
  std::lock_guard<std::mutex> lock(session_bills_mu_);
  session_bills_.valid = false;
}

exec::CommittedSessionBills Engine::committed_session_bills() const {
  std::unique_lock<std::recursive_mutex> admission(session_mu_, std::try_to_lock);
  if (!admission.owns_lock()) {
    // Busy: the last sizing's bills (a width change that bumped the epoch is priced at the next call that gets in).
    std::lock_guard<std::mutex> lock(session_bills_mu_);
    return session_bills_.valid ? session_bills_.bills : exec::CommittedSessionBills{};
  }
  if (full_session_.layout.max_ctx <= 0) return {};  // no loaded layout: nothing committed to size
  const uint64_t epoch = session_bill_epoch_;
  {
    std::lock_guard<std::mutex> lock(session_bills_mu_);
    if (session_bills_.valid && session_bills_.epoch == epoch) return session_bills_.bills;
  }
  exec::CommittedSessionBills bills;
  std::string why;
  if (!probe_session_bills(full_session_.layout, &bills, &why)) {
    if (opt_.verbose) log::warn("flyx: the committed sessions' bills: %s", why.c_str());
    return {};
  }
  store_session_bills(bills, epoch);
  return bills;
}

namespace {

// Real CUDA sessions always include host checkpoint bytes (FLYX_CHECKPOINTS * ckp_slot_bytes) in flyx_seq_size::host
// even when all K/V positions and copies reside on the GPU. Only sessions with actual host K/V (device-mapped host
// K/V, host-resident positions past device_positions, or host-resident StrataFlux copies) should drive host_keep
// observation and sealing.
bool session_has_host_kv(const plan::SessionPlan& plan) {
  if (plan.size.host == 0) return false;
  const int dev_pos = std::min(plan.layout.device_positions, plan.size.device_positions);
  return plan.size.host_mapped > 0 || (plan.layout.max_ctx > 0 && dev_pos < plan.layout.max_ctx) ||
         (plan.layout.copy_host > 0 && plan.size.copies > 0);
}

}  // namespace

std::optional<os::HostMemory> Engine::begin_host_keep_measure(const plan::SessionPlan& plan) {
  if (!session_has_host_kv(plan) || host_keep_measured_.load(std::memory_order_acquire)) return std::nullopt;
  std::lock_guard<std::mutex> lock(host_keep_mu_);
  // Measure only when this session actually places K/V or copies in host memory and is the sole live host allocation;
  // GPU-only sessions (even with positive host checkpoint bytes) must neither seal host_keep_measured_ nor overwrite
  // the per-machine cached profile.
  if (host_keep_measured_.load(std::memory_order_relaxed) || host_in_use() != plan.size.host) return std::nullopt;
  return os::host_memory();
}

void Engine::observe_session_alloc(const plan::SessionPlan& plan, const os::HostMemory& before) {
  if (!session_has_host_kv(plan)) return;
  const os::HostMemory after = os::host_memory();
  std::lock_guard<std::mutex> lock(host_keep_mu_);
  if (host_keep_measured_.load(std::memory_order_relaxed) || host_in_use() != plan.size.host) return;
  plan::SessionObservation obs;
  const bool changed = plan::observe_first_session(&host_keep_profile_, before, after, plan.size.host,
                                                   plan.size.host_mapped, /*allow_decrease=*/false, 0, 0, &obs);
  if (changed && host_keep_cache_on_)
    plan::write_host_keep(host_keep_dir_, host_keep_key_, host_keep_profile_, host_keep_max_extra_);
  if (changed && opt_.verbose)
    log::info("flyx: host_keep session alloc (%s extra, pin overhead %.2f%%, cgroup_kernel=%d)",
              gb(host_keep_profile_.measured_extra).c_str(),
              double(host_keep_profile_.pin_overhead_ppm) / 10000.0,
              host_keep_profile_.cgroup_kernel_accounted ? 1 : 0);
  host_keep_before_alloc_ = before;
  host_keep_alloc_extra_ = obs.extra;
  host_keep_alloc_ppm_ = obs.pin_overhead_ppm;
  host_keep_planned_host_ = plan.size.host;
  host_keep_planned_mapped_ = plan.size.host_mapped;
  host_keep_session_pending_ = true;
}

void Engine::observe_first_request(uint64_t snapshot_reserved) {
  if (host_keep_measured_.load(std::memory_order_acquire)) return;
  const os::HostMemory after = os::host_memory();
  std::lock_guard<std::mutex> lock(host_keep_mu_);
  if (!host_keep_session_pending_ || host_keep_planned_host_ == 0) return;
  // Bound observation strictly to the first completed request so a long-lived single-session server never
  // ratchets measured_extra upward over subsequent requests; also skip updating if another session or a parked
  // SnapshotStore conversation modified host allocations during the first request.
  host_keep_session_pending_ = false;
  host_keep_measured_.store(true, std::memory_order_release);
  if (host_in_use() != host_keep_planned_host_ || snapshot_reserved > 0) return;
  const uint64_t prev_extra = host_keep_profile_.measured_extra;
  const uint64_t prev_ppm = host_keep_profile_.pin_overhead_ppm;
  const bool prev_cg = host_keep_profile_.cgroup_kernel_accounted;
  const bool changed = plan::observe_first_session(&host_keep_profile_, host_keep_before_alloc_, after,
                                                   host_keep_planned_host_, host_keep_planned_mapped_,
                                                   /*allow_decrease=*/true, host_keep_alloc_extra_,
                                                   host_keep_alloc_ppm_);
  const bool cold_updated = host_keep_cold_ && host_keep_profile_.has_measurement &&
                            (host_keep_profile_.measured_extra != prev_extra ||
                             host_keep_profile_.pin_overhead_ppm != prev_ppm ||
                             host_keep_profile_.cgroup_kernel_accounted != prev_cg);
  host_keep_cold_ = false;
  if (changed || cold_updated) {
    if (host_keep_cache_on_)
      plan::write_host_keep(host_keep_dir_, host_keep_key_, host_keep_profile_, host_keep_max_extra_);
    if (opt_.verbose)
      log::info("flyx: host_keep measured (%s extra, pin overhead %.2f%%, cgroup_kernel=%d)",
                gb(host_keep_profile_.measured_extra).c_str(),
                double(host_keep_profile_.pin_overhead_ppm) / 10000.0,
                host_keep_profile_.cgroup_kernel_accounted ? 1 : 0);
  }
}

int Engine::sessions_that_fit() const {
  std::lock_guard lock(session_mu_);
  uint64_t n = ledger_.budget() && budget_.session_bytes ? ledger_.available() / budget_.session_bytes : 1 << 20;
  if (budget_.session_host_bytes)
    n = std::min(n, host_ledger_.available() / budget_.session_host_bytes);
  const uint64_t unmapped = budget_.session_host_bytes > budget_.session_host_mapped
                                ? budget_.session_host_bytes - budget_.session_host_mapped
                                : 0;
  if (unmapped) {
    const uint64_t pg_used = host_unmapped_in_use();
    const uint64_t pg_avail = host_pageable_budget_ > pg_used ? host_pageable_budget_ - pg_used : 0;
    n = std::min(n, pg_avail / unmapped);
  }
  return static_cast<int>(std::min<uint64_t>(n, std::numeric_limits<int>::max()));
}

std::string Engine::memory_report() const {
  std::lock_guard lock(session_mu_);
  std::string r = ledger_.report() + " | one session (" + std::to_string(opt_.max_ctx) + " tokens) " +
                  gb(budget_.session_bytes);
  if (budget_.layout.device_positions < opt_.max_ctx)
    r += " on the GPU (K/V of " + std::to_string(budget_.layout.device_positions) + " tokens) and " +
         gb(budget_.session_host_bytes) + " in host memory";
  return r;
}

int Engine::image_token_budget_for(int max_ctx, int vision_max_tokens, const std::string& detail) {
  const int avail = std::max(256, prompt_limit(max_ctx) - 256);
  std::string norm;
  if (!interfaces::normalize_image_detail(detail, &norm, nullptr)) norm = "auto";
  int budget = 0;
  if (norm == "low") {
    budget = std::min(256, avail);
  } else if (norm == "high") {
    budget = std::min(4096, avail);
  } else {
    // Keep per-image auto budget independent of conversation image count so adding an image on a later
    // turn never changes earlier turns' VisionCache keys or invalidates their KV/GDN prefix cache.
    budget = std::min(2048, std::max(256, avail / 2));
  }
  if (vision_max_tokens > 0) budget = std::min(budget, vision_max_tokens);
  return std::max(16, budget);
}

int Engine::image_token_budget(const std::string& detail, size_t /*n_images*/) const {
  return image_token_budget_for(opt_.max_ctx, opt_.vision_max_tokens, detail);
}

bool Engine::encode_image(const interfaces::ImageInput& img, int max_tokens,
                          std::shared_ptr<const vision::CachedVision>* out, std::string* err,
                          bool* client_error) const {
  auto fail_client = [&](const std::string& msg) {
    if (client_error) *client_error = true;
    *err = msg;
    return false;
  };
  auto fail_internal = [&](const std::string& msg) {
    if (client_error) *client_error = false;
    *err = msg;
    return false;
  };
  if (!has_vision()) return fail_client("this model has no vision encoder loaded (pass --mmproj <mmproj.gguf>)");
  std::string norm_detail;
  if (!interfaces::normalize_image_detail(img.detail, &norm_detail, err)) {
    if (client_error) *client_error = true;
    return false;
  }
  const vision::VisionCacheKey key{img.sha256, norm_detail, max_tokens};
  if (vision_cache_.get(key, out)) return true;

  const double t_enc0 = os::now_ms();
  interfaces::RgbImage rgb;
  if (!vision::decode_image_bytes(img.bytes.data(), img.bytes.size(), &rgb, err, model_->vision()->alpha_background())) {
    if (client_error) *client_error = true;
    return false;
  }
  rgb.sha256 = img.sha256;

  interfaces::PreparedMedia pm;
  int budget = max_tokens;  // the budget pm was preprocessed at
  auto prepare = [&](int b) {
    if (!model_->vision()->preprocess(rgb, b, &pm, err)) return false;
    if (pm.n_patches <= 0 || pm.patch_dim <= 0 || pm.tokens.empty() || pm.n_embeds <= 0) {
      *err = "vision preprocess produced empty output";
      return false;
    }
    budget = b;
    return true;
  };
  // An image the GPU's memory capped before is encoded again (its embeddings evicted) at no more than the budget it
  // got then, so a conversation that holds it keeps its tokens while the memory holds that many patches.
  vision::VisionGrant grant;
  const bool granted = vision_cache_.granted(key, &grant) && grant.budget < max_tokens;
  if (!prepare(granted ? grant.budget : max_tokens)) {
    if (client_error) *client_error = true;
    return false;
  }
  const int full_embeds = granted ? grant.full_embeds : pm.n_embeds;
  // The image takes no more patches than the encoder's buffers hold now (vision_room: the prefill workspace it borrows
  // and the device's free memory), so a long context's load encodes it at fewer tokens instead of failing the request.
  // The patches follow the tokens (the adapters keep both to the budget), so the budget that leaves `room` patches is
  // the tokens in that proportion, one fewer at least: each pass takes fewer, and it stops where the adapter gives no
  // fewer (a floor of its own).
  auto room_now = [&]() -> int64_t {
    int32_t room = 0;
    return api_->vision_room && api_->vision_room(plans_.vision, &room) == 0 ? room : INT64_MAX;
  };
  auto fit_to = [&](int64_t room) {
    while (pm.n_patches > room && pm.n_embeds > 1) {
      const int before = pm.n_embeds;
      const int64_t b = std::min<int64_t>(before - 1, int64_t(before) * room / pm.n_patches);
      if (!prepare(int(std::max<int64_t>(1, b)))) return false;
      if (pm.n_embeds >= before) break;
    }
    return true;
  };
  int64_t room = room_now();  // the encoder's room as last measured
  int64_t cap = INT64_MAX;    // after an encode refused for memory: 7/8 of its patches
  int refused = 0;
  if (!fit_to(room)) return fail_internal(*err);
  const double t_pre = os::now_ms();

  const int out_h = model_->vision()->out_hidden() > 0 ? model_->vision()->out_hidden() : model_->desc().hidden;
  auto cv = std::make_shared<vision::CachedVision>();
  int32_t got_rows = 0;
  for (;;) {
    flyx_vision_input vi{};
    vi.patches = pm.patches.data();
    vi.n_patches = pm.n_patches;
    vi.patch_dim = pm.patch_dim;
    vi.grid_thw = pm.grid_thw.empty() ? nullptr : pm.grid_thw.data();
    vi.n_grids = static_cast<int32_t>(pm.grid_thw.size() / 3);
    vi.cu_seqlens = pm.cu_seqlens.size() >= 2 ? pm.cu_seqlens.data() : nullptr;
    vi.n_segs = pm.cu_seqlens.size() >= 2 ? static_cast<int32_t>(pm.cu_seqlens.size() - 1) : 0;
    cv->embeds.assign(size_t(pm.n_embeds) * size_t(out_h), 0.0f);
    const int rc = api_->encode_vision(plans_.vision, &vi, cv->embeds.data(), pm.n_embeds, &got_rows);
    if (rc == 0) break;
    // Refused for memory all the same: taken since it was measured, or an allocation the measure does not count.  The
    // refusal comes before any of the encoder's work, so another try costs a preprocess: measured again, and at most
    // 7/8 of the patches refused (the measure may not have moved).
    const std::string why = api_->last_error();
    const int before = pm.n_embeds;
    if (rc != FLYX_ERR_OOM || before <= 1) return fail_internal("encode_vision: " + why);
    ++refused;
    room = room_now();
    cap = pm.n_patches - std::max<int64_t>(1, pm.n_patches / 8);
    if (!fit_to(std::min(room, cap))) return fail_internal(*err);
    if (pm.n_embeds >= before) return fail_internal("encode_vision: " + why);
  }
  if (got_rows != pm.n_embeds)
    return fail_internal("encode_vision: produced " + std::to_string(got_rows) + " rows, expected " +
                         std::to_string(pm.n_embeds));
  if (pm.n_embeds < full_embeds) {
    // Its budget is kept: an encode after the cache evicts it asks no more (granted above).
    vision_cache_.grant(key, {budget, full_embeds});
    std::string held;
    if (room != INT64_MAX)
      held = "the vision encoder's buffers hold " + std::to_string(room) +
             " patches now (the prefill workspace and free GPU memory)";
    if (refused)
      held += std::string(held.empty() ? "" : "; ") + std::to_string(refused) + " encode" +
              (refused > 1 ? "s" : "") + " refused for memory all the same, the last tried again at " +
              std::to_string(cap) + " patches at most";
    if (held.empty() || (granted && budget == grant.budget && !refused && pm.n_patches <= room))
      held = "as it was when the GPU's memory first capped it (kept for this image while the model stays loaded)";
    log::warn("flyx: image %dx%d encoded at %d of %d tokens (%d patches)%s: %s", rgb.width, rgb.height, pm.n_embeds,
              full_embeds, pm.n_patches, pm.n_embeds <= 1 ? ", so the model all but does not see it" : "",
              held.c_str());
  }
  if (opt_.verbose) {
    const double t_end = os::now_ms();
    log::info("flyx: vision encode %dx%d -> %d patches -> %d tokens: %.1f ms (preprocess %.1f ms, ViT %.1f ms)",
              rgb.width, rgb.height, pm.n_patches, got_rows, t_end - t_enc0, t_pre - t_enc0, t_end - t_pre);
  }
  cv->tokens = std::move(pm.tokens);
  cv->embed_offsets = std::move(pm.embed_offsets);
  cv->n_embeds = pm.n_embeds;
  cv->full_embeds = full_embeds;
  cv->grid_thw = std::move(pm.grid_thw);
  cv->out_hidden = out_h;
  vision_cache_.put(key, cv);
  *out = std::move(cv);
  return true;
}

std::vector<int32_t> Engine::probe_pass_tokens(int n) const {
  std::vector<int32_t> seed = tok_.encode(
      "In numerical linear algebra, dense matrix multiplication achieves peak throughput when tile "
      "dimensions align with tensor-core warp shapes and shared memory bank layouts. Consider a "
      "sparse mixture-of-experts transformer layer routing each token to k=8 of 128 specialists "
      "across 48 blocks: at batch width 256, 512, or 1024 rows, grouped GEMM launch overhead and "
      "quantization scale unpacking amortize differently across FP4 and BF16 kernels. "
      "Meanwhile, PCIe Gen5 x16 pinned host-to-device DMA sustains roughly 50.6 GB/s, whereas a "
      "Gen4 x8 link delivers closer to 24 GB/s. For a long-context session holding 32,768 tokens "
      "in paged key-value cache slabs, placing hot positions in VRAM while streaming cold weights "
      "requires balancing transfer latency against per-pass compute. "
      "def schedule_passes(tokens: int, width: int, cold_bytes: float, rate_gbps: float) -> float:\n"
      "    passes = (tokens + width - 1) // width\n"
      "    return passes * (cold_bytes / (rate_gbps * 1e6))\n"
      "Historians studying medieval trade routes noted how Venetian merchants reconciled silver "
      "florins, Florentine ledgers, and Baltic amber shipments across seasonal convoys. In "
      "contrast, modern oceanic telemetry buoys log salinity, barometric pressure (1013.25 hPa), "
      "thermocline depth, and dissolved oxygen every ninety seconds via low-orbit satellites. "
      "Botanists classifying alpine lichens along granite ridges above 3,400 meters catalog "
      "crustose colonies thriving under intense ultraviolet radiation and freeze-thaw cycles. "
      "Architects restoring timber-framed guildhalls combine mortise-and-tenon joinery with "
      "ultrasonic tomography to detect hidden heartwood decay without disturbing painted plaster. "
      "SELECT region, COUNT(*) AS active_nodes, AVG(latency_ms) FROM telemetry_2026 "
      "WHERE status = 'healthy' AND packet_loss < 0.002 GROUP BY region ORDER BY 3 ASC; "
      "Finally, acoustic engineers tuning concert halls measure reverberation decay RT60 across "
      "octave bands from 63 Hz to 8 kHz, adjusting suspended oak canopies and pleated velvet "
      "draperies so orchestral strings remain warm while percussion stays crisp and articulate.");
  if (seed.empty()) seed.push_back(0);
  std::vector<int32_t> tokens;
  tokens.reserve(size_t(std::max(0, n)) + seed.size());
  while (int(tokens.size()) < n) tokens.insert(tokens.end(), seed.begin(), seed.end());
  tokens.resize(size_t(std::max(0, n)));
  return tokens;
}

void Engine::observe_prefill_compute(int prompt_tokens, double prefill_ms) {
  if (prompt_tokens <= 0 || !std::isfinite(prefill_ms) || prefill_ms <= 0 || prefill_chunk_ <= 0) return;
  int active_experts = -1;
  {
    std::lock_guard<std::mutex> plan_lock(plan_mu_);
    active_experts = dyn_.experts;
  }
  std::lock_guard<std::mutex> lock(pass_compute_mu_);
  if (!pass_compute_from_cache_ || pass_compute_cache_dir_.empty() || pass_compute_cache_key_.empty() ||
      pass_compute_cached_.empty())
    return;
  // Per-request residency moves change cold-expert link traffic away from pass_compute_experts_.
  if (active_experts >= 0 && active_experts != pass_compute_experts_) return;
  // Only compare prompts within the depth range the load-time probe itself measured at pos = 0:
  // shorter prompts are dominated by fixed overhead, while longer prompts accumulate quadratic
  // attention past the probe's single-pass depth and would falsely invalidate a valid curve.
  const int min_probed = pass_compute_cached_.points.front().rows;
  const int max_probed = pass_compute_cached_.points.back().rows;
  if (prompt_tokens < min_probed || prompt_tokens > max_probed) return;
  const int width = prefill_chunk_;
  const int full_passes = prompt_tokens / width;
  const int rem = prompt_tokens % width;
  double expected_ms = 0;
  bool any_clamped_zero = false;
  auto pass_ms = [&](int rows) {
    const double compute_ms = pass_compute_cached_.at(rows);
    if (compute_ms <= 0) any_clamped_zero = true;
    const double link_bytes =
        plan::round_cold_bytes(pass_compute_shape_, rows, pass_compute_experts_) + pass_compute_streamed_bytes_;
    return compute_ms + link_bytes / pass_compute_rate_;
  };
  if (full_passes > 0) expected_ms += double(full_passes) * pass_ms(width);
  if (rem > 0) expected_ms += pass_ms(rem);
  if (!std::isfinite(expected_ms) || expected_ms <= 0) return;
  const double diff = prefill_ms - expected_ms;
  const double thresh = std::max(kPassComputeStaleMinMs, kPassComputeStaleRelDiff * std::max(prefill_ms, expected_ms));
  if (std::abs(diff) <= thresh) {
    pass_compute_stale_streak_ = 0;
    pass_compute_stale_dir_ = 0;
    return;
  }
  // When cached compute was clamped to 0 ms (hidden behind overlapped DMA), a faster actual prefill
  // reflects DMA overlap rather than a stale compute curve; still allow upward invalidation.
  if (diff < 0 && any_clamped_zero) {
    pass_compute_stale_streak_ = 0;
    pass_compute_stale_dir_ = 0;
    return;
  }
  const int dir = diff > 0 ? 1 : -1;
  if (dir == pass_compute_stale_dir_) {
    ++pass_compute_stale_streak_;
  } else {
    pass_compute_stale_dir_ = dir;
    pass_compute_stale_streak_ = 1;
  }
  if (pass_compute_stale_streak_ >= kPassComputeStaleStreak) {
    std::error_code ec;
    std::filesystem::remove(os::to_path(pass_compute_path(pass_compute_cache_dir_, pass_compute_cache_key_)), ec);
    log::info("flyx: invalidated stale pass-compute cache after %d prompts (expected %.0f ms, actual %.0f ms)",
              pass_compute_stale_streak_, expected_ms, prefill_ms);
    pass_compute_from_cache_ = false;
    pass_compute_stale_streak_ = 0;
    pass_compute_stale_dir_ = 0;
  }
}

exec::PlanPricesManager::PickUnitResult Engine::pick_step4_unit_plan(const plan::WorkKey& key,
                                                                     plan::PickScratch& scratch, uint64_t unit_id,
                                                                     int draft_tokens,
                                                                     const plan::SplitInput* split_input,
                                                                     exec::UnitTraceRecord* deferred_trace_out,
                                                                     bool trace_success,
                                                                     bool plain_decode_graph, plan::SessionKvState session_kv,
                                                                     flyx_seq* prefill_seq) const {
  if (!step4_prices_mgr_) {
    exec::PlanPricesManager::PickUnitResult res;
    res.picked = plan::PickedPlan{nullptr, plan::NoPlanReason::no_table};
    log::error("flyx: Step 4 lookup refused (no_table)");
    if (step4_plan_trace_ && step4_plan_trace_->enabled()) {
      step4_plan_trace_->write_refusal("unit_lookup", "no_table", "");
    }
    return res;
  }
  const bool pass_layers = model_ && model_->pass_layers().enabled();
  const bool decode_round = !split_input && pass_layers;
  plan::SplitInput prefill_split;
  if (split_input) {
    prefill_split = *split_input;
    prefill_split.isolate_last_pass = pass_layers;
  }
  // Bench per-request forced width (FLYX_USE_NEW_PLANNER=1): the pick runs over the candidates at that width only
  // (SplitInput::only_rows_per_pass), the others excluded before any price or bound so none at it is pruned by a
  // cheaper one at another width.  Prefill only: decode rounds keep their own widths.  A forced width with no
  // feasible candidate is refused by the pick itself (rows_out_of_range / no_table), never a fallback to another
  // width, and the one trace record below is the only one written.
  if (split_input) prefill_split.only_rows_per_pass = per_request_forced_rows_.load(std::memory_order_acquire);
  // The temporary buffers coexist with the session and the shared workspace. Read the allocator's room now.
  scratch.own_row_room_bytes.reset();
  if (split_input && new_planner_.has_device_budget) {
    if (flyx_memory_info live{}; api_ && api_->memory && api_->memory(bm_, &live) == 0 && live.total > 0) {
      const uint64_t reserve = plan::effective_device_reserve(live.total, os::gpu_memory_paged(), opt_.vram_reserve,
                                                             live.reserve_floor);
      // Signed: a reserve above free memory (an overcommitted WDDM local budget) is a deficit the request's releases
      // must cover before the temporary workspace fits, as ShapeExecutor::lower_prefill measures after they land.
      scratch.own_row_room_bytes = plan::signed_device_room(live.free, reserve);
    }
  }
  const auto* loans = step4_loan_facts_ ? &*step4_loan_facts_ : nullptr;
  std::optional<plan::PlanFacts> exact_width_facts;
  plan::OffloadPlan observed_placement;
  const plan::OffloadPlan* opened = &new_planner_.active.placement;
  if (split_input && loans) {
    if (std::none_of(loans->memory.workspaces.begin(), loans->memory.workspaces.end(),
                     [&](const auto& ws) { return ws.rows_per_pass == key.rows && ws.sub_rows; })) {
      exact_width_facts = *loans;
      append_prefill_workspaces(*exact_width_facts, key.rows);
      loans = &*exact_width_facts;
    }
    {
      std::lock_guard<std::mutex> lock(step4_cache_mu_);
      if (!step4_decode_timings_.empty()) {
        if (!exact_width_facts) exact_width_facts = *loans;
        exact_width_facts->decode_round_measurements = step4_decode_timings_;
        exact_width_facts->decode_round_mix.clear();
        for (const auto& round : step4_round_dist_.entries)
          exact_width_facts->decode_round_mix.push_back({round.round_width, round.rounds, round.accepted_tokens});
        loans = &*exact_width_facts;
      }
    }
    ResidencyFacts observed;
    if (shape_executor().residency_facts(&observed, nullptr) && observed.available &&
        observed.current.size() == loans->memory.layers.size()) {
      observed_placement = *opened;
      observed_placement.layers.clear();
      for (const auto& slot : observed.current) {
        observed_placement.layers.push_back({slot.dense_on_device, slot.resident_experts, plan::plan_cold_path(*opened)});
      }
      opened = &observed_placement;
    }
  }
  if (split_input && loans) {
    if (const auto host = new_planner_live_available(new_planner_.has_device_budget))
      prefill_split.pinned_move_room = host->pinned_host_budget;
    flyx_expert_move_room pool{};
    if (api_->expert_move_room && api_->expert_move_room(bm_, &pool) == 0) {
      prefill_split.pinned_expert_move_room = pool.bytes;
      if (!exact_width_facts) exact_width_facts = *loans;
      exact_width_facts->expert_donor_ms_per_byte = pool.donor_ms_per_byte;
      auto& layers = exact_width_facts->memory.layers;
      if (api_->expert_device_page_bytes) {
        for (size_t l = 1; l + 1 < layers.size(); ++l) {
          auto& layer = layers[l];
          if (layer.shared_residency_layer >= 0) continue;
          for (const auto& [count, bytes] : layer.expert_device_pages_by_count) {
            uint64_t device = 0, unbacked = 0;
            if (api_->expert_device_page_bytes(bm_, int32_t(l - 1), count, &device, &unbacked) == 0 && device == bytes)
              layer.unbacked_expert_bytes_by_count.emplace_back(count, unbacked);
          }
          if (layer.unbacked_expert_bytes_by_count.size() != layer.expert_device_pages_by_count.size())
            layer.unbacked_expert_bytes_by_count.clear();
        }
      }
      loans = &*exact_width_facts;
    }
  }
  // Temporary placement changes shared weights. Only the backend can certify that no other open request reads them.
  const bool can_change_residency = loans && prefill_seq && api_->request_boundary &&
                                    api_->request_boundary(prefill_seq, 2) == 0;
  const auto res = split_input ? step4_prices_mgr_->lookup_unit(key, prefill_split, scratch, session_kv, loans,
                                                                opened, can_change_residency)
                               : step4_prices_mgr_->lookup_unit(key, scratch, decode_round, plain_decode_graph, session_kv);
  const bool trace_on = step4_plan_trace_ && step4_plan_trace_->enabled();
  if (res.picked.no_plan != plan::NoPlanReason::none) {
    const char* why = plan::no_plan_reason_name(res.picked.no_plan);
    std::string detail = why;
    for (const auto& ev : scratch.evaluated) {
      if (!ev.ok && !ev.missing.empty()) {
        detail += ": " + ev.missing;
        break;
      }
    }
    log::error("flyx: Step 4 unit %llu lookup refused: %s (rows=%d ctx=%lld)",
               static_cast<unsigned long long>(unit_id), detail.c_str(), key.rows,
               static_cast<long long>(session_kv.get(key.session).filled));
    if (trace_on) {
      exec::UnitTraceRecord rec;
      rec.unit_id = unit_id;
      rec.set_work(key, session_kv);
      rec.draft_tokens = draft_tokens;
      if (split_input) rec.cuts.assign(split_input->cuts.begin(), split_input->cuts.end());
      rec.hit = false;
      rec.no_plan_reason = why;
      rec.optimality = "none";
      rec.implementation = (res.prices && res.prices->domain.plain_mode) ? "plain" : "compiled";
      rec.lookup_ns = res.lookup_ns;
      rec.steps_taken = scratch.steps_taken;
      rec.op_count = scratch.op_count;
      rec.pruned_count = scratch.pruned_count;
      for (const auto& ev : scratch.evaluated) {
        exec::CandidateTraceEntry ce;
        ce.candidate_index = ev.candidate_index;
        if (ev.plan) ce.plan = *ev.plan;
        ce.ok = ev.ok;
        ce.pruned = ev.pruned;
        ce.feasible_unpriced = ev.feasible_unpriced;
        ce.lower_bound_ms = ev.lower_bound_ms;
        ce.total_ms = ev.total_ms;
        ce.move_out_ms = ev.move_out_ms;
        ce.pass_ms = ev.pass_ms;
        ce.move_back_ms = ev.move_back_ms;
        ce.missing = ev.missing;
        rec.candidates.push_back(std::move(ce));
      }
      rec.refusal_reason = detail;
      step4_plan_trace_->write_unit(rec, res.prices);
      step4_plan_trace_->write_refusal("unit_lookup", detail, "");
    }
    return res;
  }
  if (trace_success && trace_on && res.prices) {
    exec::UnitTraceRecord rec;
    rec.unit_id = unit_id;
    rec.draft_tokens = draft_tokens;
    plan::SplitInput trace_split;
    if (split_input) {
      trace_split = prefill_split;
    } else {
      trace_split.rules = res.prices->baked.split_rules;
      trace_split.decode_round = decode_round;
      trace_split.plain_decode_graph = plain_decode_graph;
    }
    step4_trace_unit_pick(res, key, trace_split, scratch, rec, session_kv);
    if (deferred_trace_out) {
      *deferred_trace_out = std::move(rec);
    } else {
      step4_plan_trace_->write_unit(rec, res.prices);
    }
  }
  return res;
}

void Engine::step4_trace_unit_pick(const exec::PlanPricesManager::PickUnitResult& res, const plan::WorkKey& key,
                                   const plan::SplitInput& trace_split, const plan::PickScratch& scratch,
                                   exec::UnitTraceRecord& rec, plan::SessionKvState session_kv) const {
  if (!step4_plan_trace_ || !step4_plan_trace_->enabled() || !res.prices || !res.picked.plan) return;
  const bool pass_layers = model_ && model_->pass_layers().enabled();
  plan::SplitInput effective_split = trace_split;
  if (!effective_split.decode_round && pass_layers) effective_split.isolate_last_pass = true;
  if (step4_layout_facts_) {
    const auto& baked = res.prices->baked;
    plan::PlanState state;
    state.residency = baked.residency;
    state.next_unit_residency = baked.end_residency;
    state.session_kv_layouts = baked.session_kv_layouts;
    state.session_kv = session_kv;
    state.session_kv_mirror_to_host = baked.session_kv_mirror_to_host;
    state.session_kv_host_copy_bytes_per_pos = baked.session_kv_host_copy_bytes_per_pos;
    state.cached_graph_plans = baked.cached_graph_plans;
    plan::PickScratch analysis;
    std::string missing;
    const auto comparison = plan::OffloadPlanner::solve_from_scratch(
        *step4_layout_facts_, state, key, effective_split, analysis, &missing, {true, false, true});
    plan::PickScratch trace = scratch;
    trace.generated_layouts = std::move(analysis.generated_layouts);
    trace.w_star = analysis.w_star;
    trace.optimal_picked = analysis.optimal_picked;
    trace.optimal_from_executable = analysis.optimal_from_executable;
    trace.picked_width_balance = analysis.picked_width_balance;
    trace.balance_compute_saved_ms = analysis.balance_compute_saved_ms;
    trace.balance_extra_return_ms = analysis.balance_extra_return_ms;
    auto picked = res.picked;
    picked.optimal_plan = comparison.optimal_plan;
    picked.optimal_total_ms = comparison.optimal_total_ms;
    if (comparison.gap) {
      trace.gap = *comparison.gap;
      trace.gap.executable_total_ms = picked.total_ms;
      trace.gap.gap_ms = std::max(0.0, picked.total_ms - picked.optimal_total_ms);
      picked.gap = &trace.gap;
    }
    rec.gap_known = comparison.gap ? comparison.gap->known : comparison.optimal_plan != nullptr;
    if (picked.optimal_plan) rec.optimal_plan = *picked.optimal_plan;
    rec.optimal_total_ms = picked.optimal_total_ms;
    rec.optimal_picked = analysis.optimal_picked;
    rec.optimal_from_executable = analysis.optimal_from_executable;
    if (picked.gap) {
      rec.has_gap = picked.gap->has_gap;
      rec.gap_ms = picked.gap->gap_ms;
      rec.missing_actions = picked.gap->missing_actions;
    }
    rec.generated_layouts = trace.generated_layouts;
    rec.w_star = trace.w_star;
    rec.picked_width_balance = trace.picked_width_balance;
    rec.balance_compute_saved_ms = trace.balance_compute_saved_ms;
    rec.balance_extra_return_ms = trace.balance_extra_return_ms;
    if (!missing.empty()) {
      step4_plan_trace_->write_refusal(comparison.plan ? "optimal_layout" : "layout_comparison", missing, "");
    }
    step4_plan_trace_->write_lookup(*res.prices, key, effective_split, picked, trace, res.lookup_ns / 1000.0, session_kv);
  } else {
    rec.generated_layouts = scratch.generated_layouts;
    step4_plan_trace_->write_lookup(*res.prices, key, effective_split, res.picked, scratch, res.lookup_ns / 1000.0, session_kv);
  }
  rec.set_work(key, session_kv);
  rec.cuts.assign(effective_split.cuts.begin(), effective_split.cuts.end());
  rec.split_runs = scratch.winner_split.runs;
  rec.hit = true;
  rec.no_plan_reason = "none";
  rec.optimality = plan::optimality_status_name(res.picked.optimality);
  rec.implementation =
      scratch.picked_compiled ? "compiled" : (res.prices->domain.plain_mode ? "plain" : "compiled");
  rec.run_price_mode = scratch.picked_sampled ? "sampled" : "exact";
  rec.lookup_ns = res.lookup_ns;
  rec.steps_taken = scratch.steps_taken;
  rec.op_count = scratch.op_count;
  rec.pruned_count = scratch.pruned_count;
  for (size_t i = 0; i < scratch.evaluated.size(); ++i) {
    const auto& ev = scratch.evaluated[i];
    exec::CandidateTraceEntry ce;
    ce.candidate_index = ev.candidate_index;
    if (ev.plan) ce.plan = *ev.plan;
    ce.ok = ev.ok;
    ce.pruned = ev.pruned;
    ce.feasible_unpriced = ev.feasible_unpriced;
    ce.measured_decode_graph = ev.measured_decode_graph;
    ce.lower_bound_ms = ev.lower_bound_ms;
    ce.total_ms = ev.total_ms;
    ce.move_out_ms = ev.move_out_ms;
    ce.pass_ms = ev.pass_ms;
    ce.move_back_ms = ev.move_back_ms;
    ce.missing = ev.missing;
    rec.candidates.push_back(std::move(ce));
  }
  const exec::DistinctRunnerUp ru = exec::select_distinct_runner_up(
      *res.prices, key, effective_split, *res.picked.plan, scratch.picked_total_ms, scratch.winner_split,
      scratch.evaluated, session_kv);
  rec.runner_up_reason = ru.reason;
  if (ru.found) {
    rec.runner_up_plan = ru.plan;
    rec.runner_up_ms = ru.total_ms;
  }
  rec.chosen_plan = *res.picked.plan;
  rec.priced_move_out_ms = scratch.picked_move_out_ms;
  rec.priced_pass_ms = scratch.picked_pass_ms;
  rec.priced_move_back_ms = scratch.picked_move_back_ms;
  rec.priced_total_ms = scratch.picked_total_ms;
  rec.priced_noise_ms = scratch.picked_noise_ms;
  rec.exposed_transfers = scratch.winner_exposed_transfers;
  rec.hidden_transfers = scratch.winner_hidden_transfers;
  rec.joins = scratch.winner_joins;
  exec::populate_assumed_values(*res.prices, rec);
  const plan::PlanTrafficOverlay* qc =
      (res.prices->has_overlays && scratch.picked_candidate_index >= 0 &&
       size_t(scratch.picked_candidate_index) < res.prices->overlays.size())
          ? &res.prices->overlays[size_t(scratch.picked_candidate_index)]
          : nullptr;
  auto populate_decode_boundary_stages = [&](const plan::PassShape& ps, double pass_ms) {
    if (!pass_layers || !res.prices->lookup_pricer.has_value() || ps.phase != plan::WorkPhase::decode || ps.rows != 1) {
      return;
    }
    const auto& pricer = *res.prices->lookup_pricer;
    std::vector<interfaces::LayerWork> layers;
    if (pricer.build_single_pass_work(rec.chosen_plan, ps, qc, layers) && layers.size() > 2 &&
        pricer.baked().layer_static.front().kind == interfaces::LayerKind::embed) {
      rec.priced_layer_body_ms = pass_ms;
      for (const auto* layer : {&layers.front(), &layers.back()}) {
        for (const auto& stage : layer->stages) {
          const auto price = pricer.time_source().stage_ms(stage, plan::stage_work(stage), pricer.baked().cpu_threads,
                                                           ps.rows, ps.context_pos, ps.context_pos + ps.rows);
          if (!price.ok) continue;
          rec.priced_boundary_stages.emplace_back(stage.kernel, price.ms);
          rec.priced_layer_body_ms -= price.ms;
        }
      }
    }
  };
  // Replay the executed sub-passes and their scheduler for diagnostics.
  auto populate_breakdown = [&](const plan::OffloadPlan& placement, const plan::PassShape& ps,
                                const plan::PlanTrafficOverlay* quote, double pass_ms) {
    if (!res.prices->lookup_pricer) return;
    std::vector<plan::StageTimeBound> bounds;
    const auto price = res.prices->lookup_pricer->pass_time(placement, ps, &bounds, quote);
    if (!price.ok) return;
    exec::UnitTraceRecord::PricedPassBreakdown bd;
    bd.context_pos = ps.context_pos;
    bd.rows = ps.rows;
    bd.decode = ps.phase == plan::WorkPhase::decode;
    bd.pass_ms = pass_ms;
    bd.timeline_ms = price.ms;
    for (const auto& bound : bounds) {
      const int device = int(bound.device);
      auto it = std::find_if(bd.stages.begin(), bd.stages.end(), [&](const auto& sum) {
        return sum.stage_id == bound.stage_id && sum.kernel == bound.kernel && sum.device == device;
      });
      if (it == bd.stages.end()) it = bd.stages.insert(bd.stages.end(), {bound.stage_id, bound.kernel, device});
      ++it->calls;
      it->ms += bound.bound_ms;
      it->bytes += bound.bytes;
      it->flops += bound.flops;
    }
    rec.priced_pass_breakdowns.push_back(std::move(bd));
  };
  if (effective_split.expected_decode_tokens > 0 && key.kind == plan::BatchKind::single) {
    plan::OffloadPlan decode;
    decode.rows_per_pass = 1;
    decode.layers = rec.chosen_plan.decode_layers;
    if (decode.layers.empty()) {
      for (const auto& layer : res.prices->baked.residency)
        decode.layers.push_back({layer.dense_on_device, layer.resident_experts, plan::plan_cold_path(rec.chosen_plan)});
    }
    if (decode.layers.size() == rec.chosen_plan.layers.size()) {
      plan::PlanTrafficOverlay bill = qc ? *qc : plan::PlanTrafficOverlay{};
      for (auto& layer : bill.layer_overlays)
        layer.resident_experts = decode.layers[size_t(layer.layer)].resident_experts;
      const int context_end = int(session_kv.get(key.session).filled) + key.rows;
      const plan::PassShape ps{context_end, 1, plan::WorkPhase::decode};
      populate_breakdown(decode, ps, &bill, rec.chosen_plan.expected_decode_ms);
    }
  }
  const auto graph = std::find_if(scratch.evaluated.begin(), scratch.evaluated.end(), [&](const auto& ev) {
    return ev.candidate_index == scratch.picked_candidate_index && ev.measured_decode_graph;
  });
  if (graph != scratch.evaluated.end()) {
    rec.priced_pass_ms_list.push_back(graph->pass_ms);
    rec.priced_decode_graph_ms = graph->pass_ms;
    rec.priced_whole_graph = true;
  } else if (rec.split_runs.size() == 1 && rec.split_runs.front().count == 1) {
    // The chosen unit's pass price already describes this entire pass.
    rec.priced_pass_ms_list.push_back(rec.priced_pass_ms);
    const auto& run = rec.split_runs.front();
    plan::PassShape ps;
    ps.context_pos = int(run.start_context);
    ps.rows = run.width;
    ps.phase = run.phase;
    ps.group_id = run.group_id;
    ps.emit_head = true;
    populate_decode_boundary_stages(ps, rec.priced_pass_ms);
    if (ps.phase == plan::WorkPhase::decode || ps.rows > 16)
      populate_breakdown(rec.chosen_plan, ps, qc, rec.priced_pass_ms);
  } else if (res.prices->lookup_pricer.has_value() && !rec.split_runs.empty()) {
    constexpr size_t kMaxTracedPasses = 512;
    for (const auto& run : rec.split_runs) {
      for (int k = 0; k < run.count && rec.priced_pass_ms_list.size() < kMaxTracedPasses; ++k) {
        plan::PassShape ps;
        ps.context_pos = int(run.start_context + int64_t(k) * int64_t(run.width));
        ps.rows = run.width;
        ps.phase = run.phase;
        ps.group_id = run.group_id;
        ps.emit_head = &run == &rec.split_runs.back() && k + 1 == run.count;
        const auto pt = res.prices->lookup_pricer->pass_time(rec.chosen_plan, ps, nullptr, qc);
        rec.priced_pass_ms_list.push_back(pt.ok ? pt.ms : 0.0);
        if (pt.ok) populate_decode_boundary_stages(ps, pt.ms);
        if (pt.ok && ps.phase != plan::WorkPhase::decode && ps.rows > 16 &&
            (rec.priced_pass_ms_list.size() == 1 || (&run == &rec.split_runs.back() && k + 1 == run.count)))
          populate_breakdown(rec.chosen_plan, ps, qc, pt.ms);
      }
    }
  }
}

void Engine::step4_write_unit_trace(const exec::UnitTraceRecord& rec) const {
  if (step4_plan_trace_ && step4_plan_trace_->enabled()) {
    step4_plan_trace_->write_unit(rec, nullptr);
  }
}

bool Engine::rebuild_step4_plan_prices(const plan::BakedState& baked,
                                       std::shared_ptr<const plan::MemoryTable> memory_table,
                                       const plan::PassPricer& pricer, const plan::MoveCost& moves,
                                       const plan::PlanDomain& single_domain, const plan::PlanDomain& fused_domain,
                                       std::span<const plan::LayerResidency> r0_residency, const std::string& reason,
                                       std::string* err, const plan::PassPricer* fused_pricer,
                                       const plan::MoveCost* fused_moves, const plan::SpeedTable* speed) {
  if (!memory_table) {
    if (err) *err = "rebuild_step4_plan_prices: null MemoryTable";
    return false;
  }
  if (!step4_prices_mgr_) step4_prices_mgr_ = std::make_unique<exec::PlanPricesManager>();
  struct BuildInputs {
    std::shared_ptr<const plan::MemoryTable> memory_table;
    plan::PassPricer pricer;
    plan::MoveCost moves;
    std::optional<plan::PassPricer> fused_pricer;
    std::optional<plan::MoveCost> fused_moves;
    plan::PlanDomain single_domain;
    plan::PlanDomain fused_domain;
    std::vector<plan::LayerResidency> r0;
  };
  auto inputs = std::make_shared<BuildInputs>(BuildInputs{
      std::move(memory_table),
      pricer,
      moves,
      fused_pricer ? std::optional<plan::PassPricer>(*fused_pricer) : std::nullopt,
      fused_moves ? std::optional<plan::MoveCost>(*fused_moves) : std::nullopt,
      single_domain,
      fused_domain,
      std::vector<plan::LayerResidency>(r0_residency.begin(), r0_residency.end())});
  step4_prices_mgr_->start(
      [inputs](const plan::BakedState& b, const plan::SpeedTable&, const std::string& r) {
        const auto qset = build_plans_from_table(b, *inputs->memory_table);
        return exec::PlanPricesManager::build_prices_from_plans(
            b, qset.plans, inputs->pricer, inputs->moves, inputs->single_domain, inputs->fused_domain, inputs->r0, r,
            inputs->fused_pricer ? &*inputs->fused_pricer : nullptr,
            inputs->fused_moves ? &*inputs->fused_moves : nullptr, &qset.overlays);
      },
      /*debounce_ms=*/25);
  plan::SpeedTable empty_st;
  const bool ok = step4_prices_mgr_->rebuild_now(baked, speed ? *speed : empty_st, reason);
  if (!ok) {
    const auto m = step4_prices_mgr_->metrics();
    if (err) *err = m.last_refusal;
    if (step4_plan_trace_ && step4_plan_trace_->enabled()) {
      step4_plan_trace_->write_refusal("prices_build", m.last_refusal, "");
    }
    return false;
  }
  const auto snap = step4_prices_mgr_->snapshot();
  const auto m = step4_prices_mgr_->metrics();
  log::info("flyx: Step 4 PlanPrices built (%s): merged=%llu programs=%llu mem=%llu B build=%.2f ms",
            reason.c_str(), static_cast<unsigned long long>(m.merged_candidates),
            static_cast<unsigned long long>(m.program_count), static_cast<unsigned long long>(m.memory_bytes),
            m.last_build_ms);
  if (step4_plan_trace_ && step4_plan_trace_->enabled() && snap) {
    exec::PricesTelemetryTraceRecord tt;
    tt.build_generation = snap->build_generation;
    tt.reason = reason;
    tt.merged_candidates = m.merged_candidates;
    tt.program_count = m.program_count;
    tt.memory_bytes = m.memory_bytes;
    tt.build_ms = m.last_build_ms;
    tt.lookup_p50_ns = m.lookup_p50_ns;
    tt.lookup_p99_ns = m.lookup_p99_ns;
    tt.lookup_worst_ns = m.lookup_worst_ns;
    step4_plan_trace_->write_prices_telemetry(tt);
    if (snap->single) step4_plan_trace_->write_prices_built(*snap->single, m.last_build_ms);
    if (snap->fused) step4_plan_trace_->write_prices_built(*snap->fused, m.last_build_ms);
  }
  return true;
}

uint64_t Engine::step4_prices_generation() const {
  if (!step4_prices_mgr_) return 0;
  if (auto snap = step4_prices_mgr_->snapshot()) return snap->build_generation;
  return 0;
}

void Engine::step4_clear_plan_cache() {
  if (new_planner_.deferred_return && new_planner_.deferred_return->temp_plan) {
    if (api_ && api_->plan_free) api_->plan_free(new_planner_.deferred_return->temp_plan);
    new_planner_.deferred_return->temp_plan = nullptr;
  }
  std::lock_guard<std::mutex> lock(step4_cache_mu_);
  if (api_ && api_->plan_free) {
    for (auto& [k, h] : step4_prefill_plan_cache_) {
      if (h) api_->plan_free(h);
    }
    for (auto& [k, h] : step4_round_plan_cache_) {
      if (h) api_->plan_free(h);
    }
  }
  step4_prefill_plan_cache_.clear();
  step4_round_plan_cache_.clear();
  step4_captured_graphs_.clear();
}

flyx_plan* Engine::step4_get_or_lower_prefill_plan(const plan::OffloadPlan& plan, int rows, std::string* err) {
  if (!api_ || !bm_ || !model_) {
    if (err) *err = "step4_get_or_lower_prefill_plan: engine not loaded";
    return nullptr;
  }
  const int eff_rows = std::max(1, rows > 0 ? rows : plan.rows_per_pass);
  // Temporary plans (own_row_buffers == true) own per-unit row buffers (pp.temporary = 1)
  // that must be freed by the caller when the unit finishes; never retain them in the
  // engine-lifetime prefill cache.
  if (plan.own_row_buffers) {
    flyx_plan* lowered = nullptr;
    const int rc = plan::lower_prefill_with_plan(api_, bm_, *model_, plan, eff_rows, &lowered);
    if (rc != 0 || !lowered) {
      if (err) *err = std::string("lower_prefill_with_plan: ") + (api_->last_error ? api_->last_error() : "failed");
      return nullptr;
    }
    return lowered;
  }
  const Step4PrefillPlanKey key{eff_rows, plan::plan_cold_path(plan), plan.order, plan.own_row_buffers};
  {
    std::lock_guard<std::mutex> lock(step4_cache_mu_);
    for (const auto& [k, h] : step4_prefill_plan_cache_) {
      if (k == key && h) return h;
    }
  }
  flyx_plan* lowered = nullptr;
  const int rc = plan::lower_prefill_with_plan(api_, bm_, *model_, plan, eff_rows, &lowered);
  if (rc != 0 || !lowered) {
    if (err) *err = std::string("lower_prefill_with_plan: ") + (api_->last_error ? api_->last_error() : "failed");
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(step4_cache_mu_);
  step4_prefill_plan_cache_.emplace_back(key, lowered);
  return lowered;
}

flyx_plan* Engine::step4_get_or_lower_round_plan(int width, int drafter, bool given, bool tree, bool adaptive,
                                                 interfaces::ColdExpertPath cold_path, flyx_plan* fallback_default,
                                                 std::string* err) {
  if (!api_ || !bm_ || !model_) {
    if (err) *err = "step4_get_or_lower_round_plan: engine not loaded";
    return nullptr;
  }
  // On dense models (no MoE experts), cold_path is a no-op: reuse the already-lowered default round plan.
  if (new_planner_.max_experts <= 0 && fallback_default != nullptr) {
    return fallback_default;
  }
  const Step4RoundPlanKey key{width, drafter, given, tree, adaptive, cold_path};
  {
    std::lock_guard<std::mutex> lock(step4_cache_mu_);
    for (const auto& [k, h] : step4_round_plan_cache_) {
      if (k == key && h) return h;
    }
  }
  flyx_plan* lowered = nullptr;
  const int rc =
      plan::lower_round_with_cold_path(api_, bm_, *model_, width, drafter, given, tree, cold_path, &lowered, adaptive);
  if (rc != 0 || !lowered) {
    if (err) *err = std::string("lower_round_with_cold_path: ") + (api_->last_error ? api_->last_error() : "failed");
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(step4_cache_mu_);
  step4_round_plan_cache_.emplace_back(key, lowered);
  return lowered;
}

void Engine::step4_record_captured_graph(const plan::OffloadPlan& plan) {
  if (!step4_prices_mgr_ || !step4_runtime_baked_) return;
  bool added = false;
  plan::BakedState updated_baked;
  plan::SpeedTable updated_speed;
  {
    std::lock_guard<std::mutex> lock(step4_cache_mu_);
    bool found = false;
    for (const auto& p : step4_captured_graphs_) {
      if (plan::same_plan_graph_shape(p, plan)) {
        found = true;
        break;
      }
    }
    if (!found) {
      step4_captured_graphs_.push_back(plan);
      step4_runtime_baked_->cached_graph_plans = step4_captured_graphs_;
      updated_baked = *step4_runtime_baked_;
      updated_speed = new_planner_speed_;
      added = true;
    }
  }
  if (added) {
    step4_prices_mgr_->notify_state_changed(updated_baked, updated_speed, "graph_captured");
  }
}

void Engine::step4_record_round_observation(int rows, const plan::OffloadPlan& plan) {
  step4_record_captured_graph(plan);
  if (!step4_sink_ || !step4_prices_mgr_ || !step4_runtime_baked_) return;
  bool pushed_any = false;
  if (api_ && bm_ && flyx_backend_has_router_hits(api_) && new_planner_.max_experts > 0 && new_planner_.n_layers > 0) {
    std::vector<uint64_t> counts(size_t(new_planner_.max_experts), 0);
    for (int l = 0; l < new_planner_.n_layers; ++l) {
      if (l >= int(new_planner_.layer_meta.size()) || new_planner_.layer_meta[size_t(l)].n_experts <= 0) continue;
      const int E = new_planner_.layer_meta[size_t(l)].n_experts;
      uint64_t out_distinct = 0, out_rows = 0;
      if (api_->router_hits(bm_, l, &out_distinct, &out_rows, counts.data(), E) == 0) {
        const int res_e = (l < int(new_planner_.layer_residency.size()))
                              ? new_planner_.layer_residency[size_t(l)].resident_experts
                              : plan::plan_min_resident_experts(plan);
        int cold_distinct = 0;
        double cold_touched = 0.0;
        for (int e = std::max(0, res_e); e < E; ++e) {
          if (counts[size_t(e)] > 0) {
            ++cold_distinct;
            cold_touched += double(counts[size_t(e)]);
          }
        }
        if (cold_touched > 0.0) {
          exec::LiveSample sample;
          sample.kind = exec::LiveSample::Kind::router_counts;
          sample.batch = plan::BatchKind::single;
          sample.phase = plan::WorkPhase::decode;
          sample.router_row_counts.layer = l;
          sample.router_row_counts.resident_experts = res_e;
          sample.router_row_counts.rows = std::max(1, rows);
          sample.router_row_counts.distinct_non_resident_experts = cold_distinct;
          sample.router_row_counts.non_resident_rows = cold_touched;
          step4_sink_->record_live_sample(std::move(sample));
          pushed_any = true;
        }
      }
    }
  }
  if (pushed_any) {
    plan::BakedState updated_baked;
    plan::SpeedTable updated_speed;
    bool rebuilt_needed = false;
    {
      std::lock_guard<std::mutex> lock(step4_cache_mu_);
      const size_t merged = step4_sink_->flush_into(new_planner_speed_, nullptr, nullptr, nullptr);
      if (merged > 0) {
        step4_runtime_baked_->speed_table_version = new_planner_speed_.version;
        step4_runtime_baked_->cached_graph_plans = step4_captured_graphs_;
        updated_baked = *step4_runtime_baked_;
        updated_speed = new_planner_speed_;
        rebuilt_needed = true;
      }
    }
    if (rebuilt_needed) {
      step4_prices_mgr_->notify_state_changed(updated_baked, updated_speed, "live_measurement");
    }
  }
}

void Engine::step4_record_prefill_observation(int rows, double elapsed_ms, const plan::OffloadPlan& plan) {
  (void)rows;
  (void)elapsed_ms;
  step4_record_captured_graph(plan);
}

void Engine::step4_record_decode_timing(int rows, int context, int accepted, double ms,
                                        const std::vector<plan::LayerPlan>& layers) {
  std::lock_guard<std::mutex> lock(step4_cache_mu_);
  step4_round_dist_.record(rows, accepted);
  if (layers.empty() || !(ms > 0) || !std::isfinite(ms)) return;
  for (auto& point : step4_decode_timings_) {
    if (point.round_width != rows || point.layers != layers) continue;
    point.highest_context = std::max(point.highest_context, context);
    point.max_ms = std::max(point.max_ms, ms);
    ++point.samples;
    return;
  }
  step4_decode_timings_.push_back({layers, rows, context, ms, 1});
}

void Engine::step4_flush_round_distribution() {
  std::lock_guard<std::mutex> lock(step4_cache_mu_);
  if (step4_cache_dir_.empty() || step4_round_dist_.empty()) return;
  const std::string key = exec::round_distribution_cache_key(step4_cache_id_);
  if (!key.empty()) {
    (void)exec::save_round_distribution(step4_cache_dir_, key, step4_round_dist_);
  }
}

// Step A straight-line new-planner load (FLYX_USE_NEW_PLANNER=1 only).
// Default path never calls these. Old reopen loop, old disk caches,
// old fit orchestration, and plan_shadow stay untouched as the baseline.

std::string fit_refusal_reason(const std::string& resource, const std::string& detail) {
  const std::string res = resource.empty() ? "unknown_room" : resource;
  if (detail.empty()) return res + ": no further detail";
  return res + ": " + detail;
}

namespace {
std::string classify_refusal_resource(const std::string& l2_reason) {
  const std::string& r = l2_reason;
  for (const char* prefix : {"vram:", "pinned_host:", "pageable_host:", "combined_host:",
                             "disk_staging:", "unmeasured_scope:", "unknown_room:"}) {
    if (r.rfind(prefix, 0) == 0) {
      const std::string_view p(prefix);
      return std::string(p.substr(0, p.size() - 1));
    }
  }
  auto contains = [&](const char* s) { return r.find(s) != std::string::npos; };
  if (contains("unmeasured") || contains("no measured") || contains("scope") || contains("measurement") ||
      contains("staged sample") || contains("transfer rate") || contains("fixed cost") ||
      contains("unproven") || contains("single-sample") || contains("estimate") ||
      contains("authorized_for_execution") || contains("not authorized") || contains("missing") ||
      contains("priceable"))
    return "unmeasured_scope";
  if (contains("pinned")) return "pinned_host";
  if (contains("pageable")) return "pageable_host";
  if (contains("combined") || contains("host")) return "combined_host";
  if (contains("disk") || contains("staging") || contains("PLE")) return "disk_staging";
  if (contains("main_model_memory") || contains("seq_size") || contains("workspace") ||
      contains("quote entry") || contains("empty memory table") || contains("not ready") ||
      contains("snapshot") || contains("unknown") || contains("epoch") || contains("supported") ||
      contains("matrix") || contains("placement list") || contains("borrow_target") ||
      contains("no MTP quote") || contains("no drafter quote") || contains("no PLE quote") ||
      contains("no vision quote"))
    return "unknown_room";
  if (contains("vram") || contains("VRAM") || contains("device") || contains("OOM") ||
      contains("return exceed") || contains("headroom"))
    return "vram";
  return "unknown_room";
}

std::string preserve_refusal_reason(const std::string& reason, const char* fallback_resource) {
  for (const char* prefix : {"vram:", "pinned_host:", "pageable_host:", "combined_host:",
                             "disk_staging:", "unmeasured_scope:", "unknown_room:"}) {
    if (reason.rfind(prefix, 0) == 0) return reason;
  }
  const std::string res = reason.empty() ? std::string(fallback_resource) : classify_refusal_resource(reason);
  return fit_refusal_reason(res, reason);
}

void trace_append_line(const std::string& path, const std::string& line) {
  if (path.empty() || line.empty()) return;
  std::ofstream f(path, std::ios::app);
  if (!f) return;
  f << line;
  if (line.back() != '\n') f << "\n";
}
}  // namespace

void Engine::trace_plan_event(const std::string& json_line) const {
  trace_append_line(opt_.plan_trace_path, json_line);
}

std::string Engine::trace_json_escape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if (c >= 32 && c < 127) o += c;
  }
  return o;
}

std::optional<plan::MemoryTable::AvailableMemory> Engine::new_planner_live_available(bool has_device_budget) const {
  const os::HostMemory hm = os::host_memory();
  const plan::ResidencyFitter::HostRoom rooms =
      plan::ResidencyFitter::host_rooms(hm, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
  plan::MemoryTable::AvailableMemory snap;
  if (rooms.pageable != UINT64_MAX) snap.pageable_host_budget = rooms.pageable;
  if (rooms.pinned != UINT64_MAX) snap.total_host_budget = rooms.pinned;
  if (has_device_budget) {
    uint64_t free_vram = 0, total_vram = 0;
    uint64_t rsv_floor = device_.reserve_floor;
    uint64_t dev_gran = 0;
    bool have_room = false;
    flyx_device_stats ds{};
    if (device_stats(&ds) && ds.mem_total > 0) {
      total_vram = ds.mem_total;
      free_vram = ds.mem_total > ds.mem_used ? ds.mem_total - ds.mem_used : 0;
      have_room = true;
    }
    if (bm_ && api_ && api_->memory) {
      flyx_memory_info mi{};
      if (api_->memory(bm_, &mi) == 0 && mi.total > 0) {
        rsv_floor = std::max(rsv_floor, mi.reserve_floor);
        dev_gran = mi.granularity;
        if (!have_room) {
          total_vram = mi.total;
          free_vram = mi.free;
          have_room = true;
        }
      }
    }
    if (have_room) {
      const uint64_t reserve = plan::paged_prefill_device_reserve(
          total_vram, os::gpu_memory_paged(), opt_.vram_reserve, rsv_floor, dev_gran);
      snap.free_vram = free_vram > reserve ? free_vram - reserve : 0;
      snap.device_free_before_reserve = free_vram;
      snap.device_total = total_vram;
      snap.free_vram_known = true;
    } else {
      snap.free_vram = 0;
      snap.free_vram_known = false;
    }
    if (flyx_backend_has_free_pinned_mem(api_)) {
      uint64_t room = 0;
      if (api_->free_pinned_ram_bytes(&room) == 0) {
        snap.free_pinned_ram_bytes = room;
        snap.pinned_host_budget =
            room == UINT64_MAX ? rooms.pinned : std::min(room, rooms.pinned);
      }
    }
  } else {
    snap.free_vram = 0;
    snap.free_vram_known = true;
    snap.pinned_host_budget = std::nullopt;
    if (!snap.pageable_host_budget.has_value()) {
      snap.pageable_host_budget =
          hm.available > 0 ? hm.available : (hm.host_total > 0 ? hm.host_total : UINT64_MAX);
    }
    if (!snap.total_host_budget.has_value()) {
      snap.total_host_budget = snap.pageable_host_budget;
    }
  }
  snap.resource_version = 1;
  return snap;
}

std::string unified_open_backend_options(const std::string& options, bool cuda_backend, bool unified_manifest_load,
                                         bool allow_publish) {
  if (!cuda_backend || !unified_manifest_load) return options;
  std::string result = options;
  const auto add_default = [&](const char* key, const char* value) {
    if (!interfaces::backend_opt_get(options, key).empty()) return;
    if (!result.empty() && result.back() != ',') result += ',';
    result += key;
    result += '=';
    result += value;
  };
  add_default("expert_load_caches", "0");
  if (allow_publish) add_default("expert_pack", "publish");
  return result;
}

flyx_open_options Engine::new_planner_build_open_opts(int gpu_layers, int gpu_experts, int ctx,
                                                      interfaces::ColdExpertPath cold_path,
                                                      interfaces::PrefillOrder order, const plan::KvTiers& tiers,
                                                      int vdev_abi, int vquant_abi, int dw_abi,
                                                      const std::string& clean_backend_opts,
                                                      std::string* opts_storage,
                                                      std::optional<uint64_t> sized_host_room) const {
  const bool is_cuda_backend = api_ && api_->name && std::strcmp(api_->name, "cuda") == 0;
  flyx_open_options oo{};
  oo.gpu_layers_plus_one = flyx_encode_cap(gpu_layers);
  oo.gpu_experts_plus_one = flyx_encode_cap(gpu_experts);
  oo.max_ctx = ctx;
  oo.verbose = opt_.verbose;
  oo.ple_placement = opt_.ple_placement;
  oo.ple_hot_bytes = opt_.ple_hot_bytes;
  oo.ple_host_room = sized_host_room
                         ? *sized_host_room
                         : plan::ResidencyFitter::ple_host_room(os::host_memory(), opt_.host_reserved,
                                                                opt_.ram_reserve, host_keep_profile_);
  oo.lock_auto_from = tiers.method == FLYX_KV_AUTO;
  oo.auto_from = opt_.kv_gpu >= 0 && opt_.kv_ram != 0 ? opt_.kv_gpu : INT32_MAX;
  oo.kv_fp8 = opt_.kv == FLYX_KV_FP8 ? 1 : 0;
  if (is_cuda_backend && opts_storage) {
    std::string combined = clean_backend_opts;
    auto append_opt = [&](const char* kv_opt) {
      if (!combined.empty()) combined += ',';
      combined += kv_opt;
    };
    const std::string req_ep = interfaces::backend_opt_get(clean_backend_opts, "expert_path");
    const std::string req_eh = interfaces::backend_opt_get(clean_backend_opts, "expert_hybrid");
    if (req_ep == "exact") {
      // Preserve expert_path=exact so the backend resolves hybrid vs mapped from round kernels.
    } else if (cold_path == interfaces::ColdExpertPath::cpu) {
      append_opt("expert_path=cpu");
    } else if (cold_path == interfaces::ColdExpertPath::gpu_and_cpu) {
      append_opt("expert_path=hybrid");
      if (req_eh.empty() || req_eh == "0") append_opt("expert_hybrid=1");
    } else {
      append_opt("expert_path=mapped");
      append_opt("expert_hybrid=0");
    }
    append_opt(order == interfaces::PrefillOrder::layer_by_layer ? "prefill_layer_major=auto"
                                                                : "prefill_layer_major=0");
    *opts_storage = std::move(combined);
    oo.options = opts_storage->c_str();
  } else {
    oo.options = clean_backend_opts.c_str();
  }
  oo.vision_device = vdev_abi;
  oo.vision_quant = vquant_abi;
  oo.draft_weights = dw_abi;
  oo.round_rows = plan::expected_round_rows(*model_, opt_.speculative, opt_.width, opt_.adaptive);
  return oo;
}

std::vector<int32_t> Engine::new_planner_layer_experts(int cap, const std::vector<plan::LayerResidency>& layers,
                                                         int max_experts,
                                                         const std::vector<NewPlannerLayerMeta>& meta) const {
  std::vector<int32_t> counts;
  if (max_experts == 0) return counts;
  counts.reserve(meta.size());
  for (size_t i = 0; i < meta.size(); ++i)
    counts.push_back(layers.empty() ? std::min(meta[i].n_experts, cap) : layers[i].resident_experts);
  return counts;
}

namespace {
// Whether `counts` (a count a layer, zero for a layer without routed experts) differ between the layers that have them.
bool expert_counts_differ(const std::vector<int32_t>& counts, const std::vector<Engine::NewPlannerLayerMeta>& meta) {
  int first = -1;
  for (size_t l = 0; l < counts.size() && l < meta.size(); ++l) {
    if (meta[l].n_experts <= 0) continue;
    const int c = std::min<int>(counts[l], meta[l].n_experts);
    if (first < 0) first = c;
    else if (c != first) return true;
  }
  return false;
}
}  // namespace

int Engine::new_planner_set_residency(int uniform_experts, const std::vector<plan::LayerResidency>& layers,
                                      flyx_residency_cost* out) const {
  if (flyx_backend_has_residency_layers(api_) && new_planner_.exact_load && !layers.empty()) {
    const auto counts = new_planner_layer_experts(uniform_experts, layers, new_planner_.max_experts,
                                                  new_planner_.layer_meta);
    // An exact load names each layer's count (its layers were sized one by one); a count for all of them at once is
    // the scalar call's, whose pages follow another formula, so the exact load's changes name every layer.
    if (!counts.empty()) return api_->set_expert_residency_layers(bm_, counts.data(), uint32_t(counts.size()), out);
  }
  return api_->set_expert_residency(bm_, uniform_experts, out);
}

std::vector<plan::LayerResidency> Engine::new_planner_residency_of_plan(const plan::OffloadPlan& p) const {
  const auto& base = new_planner_.layer_residency;
  const auto& meta = new_planner_.layer_meta;
  if (!new_planner_.exact_load || p.layers.size() != base.size() || meta.size() != base.size()) return {};
  std::vector<int32_t> counts(base.size(), 0);
  for (size_t l = 0; l < base.size(); ++l)
    counts[l] = meta[l].n_experts > 0 ? std::clamp(p.layers[l].resident_experts, 0, meta[l].n_experts) : 0;
  if (!expert_counts_differ(counts, meta)) return {};
  auto out = base;
  for (size_t l = 0; l < base.size(); ++l)
    if (meta[l].n_experts > 0) out[l].resident_experts = counts[l];
  return out;
}

bool Engine::new_planner_layer_experts_fixed(size_t l) const {
  if (l >= new_planner_.layer_meta.size() || l >= new_planner_.layer_residency.size())
    return false;
  const auto& meta = new_planner_.layer_meta[l];
  if (meta.expert_pages_movable) return !*meta.expert_pages_movable;
  return new_planner_.whole_layers_fixed && meta.n_experts > 0 &&
         new_planner_.layer_residency[l].resident_experts >= meta.n_experts;
}

bool Engine::new_planner_plan_changes_residency(const plan::OffloadPlan& p) const {
  const auto& cur = new_planner_.layer_residency;
  const auto& meta = new_planner_.layer_meta;
  if (!new_planner_.exact_load || !new_planner_.whole_layers_fixed || p.layers.size() != cur.size() ||
      meta.size() != cur.size())
    return true;
  for (size_t l = 0; l < cur.size(); ++l) {
    if (p.layers[l].dense_on_device != cur[l].dense_on_device) return true;
    if (meta[l].n_experts <= 0) continue;
    if (std::clamp(p.layers[l].resident_experts, 0, meta[l].n_experts) != cur[l].resident_experts) return true;
  }
  return false;
}

bool Engine::new_planner_verify_expert_split(int expected_cap, const std::vector<plan::LayerResidency>& layers,
                                             std::string* why) const {
  if (!new_planner_.exact_load) return true;
  const auto expected = new_planner_layer_experts(expected_cap, layers, new_planner_.max_experts,
                                                    new_planner_.layer_meta);
  if (expected.empty()) return true;
  if (!api_ || !api_->opened_expert_split || !bm_) return true;
  std::vector<int32_t> actual(expected.size());
  if (api_->opened_expert_split(bm_, actual.data(), uint32_t(actual.size())) != 0) {
    if (why) *why = "opened_expert_split() failed during residency verification";
    return false;
  }
  if (actual != expected) {
    if (why) {
      size_t at = 0, differ = 0;
      for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] == expected[i]) continue;
        if (!differ) at = i;
        ++differ;
      }
      *why = "per-layer expert residency differs from quoted split (layer " + std::to_string(at) + " landed at " +
             std::to_string(actual[at]) + ", quoted " + std::to_string(expected[at]) + "; " +
             std::to_string(differ) + " layers differ)";
    }
    return false;
  }
  return true;
}

bool open_from_quote(const plan::MemoryNeeded::CandidateQuote& winner,
                     const std::function<int()>& open_once, std::string* refuse_reason) {
  auto refuse = [&](const std::string& reason) {
    if (refuse_reason) *refuse_reason = reason;
    return false;
  };
  if (!open_once) return refuse(fit_refusal_reason("unknown_room", "no backend open entry for winning quote"));
  if (winner.candidate_id.empty())
    return refuse(fit_refusal_reason("unknown_room", "winning quote has no candidate_id"));
  if (winner.quote_id.empty())
    return refuse(fit_refusal_reason("unknown_room", "winning quote has no quote_id"));
  // Single open, zero loop: exactly one backend open attempt for this winner.
  const int rc = open_once();
  if (rc != 0) {
    if (rc == FLYX_ERR_OOM)
      return refuse(fit_refusal_reason("vram", "backend open refused the winning quote (OOM, no retry)"));
    if (rc == FLYX_ERR_HOST_OOM)
      return refuse(fit_refusal_reason("pinned_host", "backend open refused the winning quote (host OOM, no retry)"));
    if (rc == FLYX_ERR_DEVICE)
      return refuse(fit_refusal_reason("unknown_room",
                                       "backend open failed with terminal device error (FLYX_ERR_DEVICE, no retry)"));
    return refuse(fit_refusal_reason("unknown_room",
                                     "backend open failed for winning quote rc=" + std::to_string(rc) + " (no retry)"));
  }
  return true;
}

namespace {
uint64_t new_planner_sat_add(uint64_t a, uint64_t b) {
  return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

uint64_t new_planner_sat_mul(uint64_t a, uint64_t b) {
  if (a == 0 || b == 0) return 0;
  return a > UINT64_MAX / b ? UINT64_MAX : a * b;
}

std::vector<int> canonical_sorted_ids(std::vector<int> ids) {
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

std::string normalize_drafter_choice(const std::string& choice) {
  return choice.empty() ? std::string("none") : choice;
}

std::string make_drafter_fingerprint(const std::string& choice, const std::vector<int>& active_drafters,
                                     const std::vector<int>& demoted_drafters) {
  std::string out = "D=" + normalize_drafter_choice(choice) + "|A=";
  const auto act = canonical_sorted_ids(active_drafters);
  for (size_t i = 0; i < act.size(); ++i) {
    if (i > 0) out += ',';
    out += std::to_string(act[i]);
  }
  out += "|X=";
  const auto dem = canonical_sorted_ids(demoted_drafters);
  for (size_t i = 0; i < dem.size(); ++i) {
    if (i > 0) out += ',';
    out += std::to_string(dem[i]);
  }
  return out;
}

bool verify_opened_bill_fits(const plan::MemoryNeeded::CandidateQuote& winner,
                             const plan::MemoryNeeded::CandidateQuote::MemoryToReserve& need,
                             const NewPlannerOpenedState& obs, std::string* refuse_reason) {
  auto refuse = [&](const std::string& res, const std::string& detail) {
    if (refuse_reason) *refuse_reason = fit_refusal_reason(res, detail);
    return false;
  };
  if (obs.session.pinned_short > 0) {
    return refuse("pinned_host", "real opened session exceeds pinned host cap (pinned_short=" +
                                     std::to_string(obs.session.pinned_short) + ", session device " +
                                     std::to_string(obs.session.device) + " host " +
                                     std::to_string(obs.session.host) + " pinned " +
                                     std::to_string(obs.session.pinned) + " bytes)");
  }
  if (obs.session.pinned > obs.session.host) {
    return refuse("unknown_room", "inconsistent real opened seq_size: pinned exceeds host");
  }
  const uint64_t sessions = uint64_t(std::max(1, winner.committed_sessions));
  const uint64_t sess_dev_total = new_planner_sat_mul(sessions, obs.session.device);
  const uint64_t sess_pinned_total = new_planner_sat_mul(sessions, obs.session.pinned);
  const uint64_t sess_pageable_total = new_planner_sat_mul(sessions, obs.session.host - obs.session.pinned);
  const uint64_t sess_host_total = new_planner_sat_add(sess_pinned_total, sess_pageable_total);

  const uint64_t remaining_ws =
      winner.workspace_bytes > obs.model_device_workspace ? (winner.workspace_bytes - obs.model_device_workspace) : 0;
  const uint64_t remaining_dev_need =
      new_planner_sat_add(remaining_ws, new_planner_sat_add(sess_dev_total, need.return_fence));
  const uint64_t effective_ws = std::max(obs.model_device_workspace, winner.workspace_bytes);
  const uint64_t total_dev_bill = new_planner_sat_add(
      obs.model_device_weights,
      new_planner_sat_add(effective_ws, new_planner_sat_add(sess_dev_total, need.return_fence)));

  if (winner.pre_open || obs.device_total_room.has_value() || total_dev_bill > 0) {
    if (!obs.device_free.has_value()) {
      return refuse("unknown_room", "post-open live device headroom missing for real bill verification");
    }
    if (remaining_dev_need > *obs.device_free) {
      return refuse("vram", "real opened bill (workspace + " + std::to_string(sessions) +
                                " committed session(s) + return fence = " + std::to_string(remaining_dev_need) +
                                " bytes) exceeds live post-open device headroom (" + std::to_string(*obs.device_free) +
                                " bytes; opened weights " + std::to_string(obs.model_device_weights) +
                                ", winner workspace " + std::to_string(winner.workspace_bytes) + ", opened workspace " +
                                std::to_string(obs.model_device_workspace) + ", session device " +
                                std::to_string(obs.session.device) + ")");
    }
    if (obs.device_total_room.has_value() && total_dev_bill > *obs.device_total_room) {
      return refuse("vram", "real opened model + " + std::to_string(sessions) +
                                " committed session(s) + return fence (" + std::to_string(total_dev_bill) +
                                " bytes) exceeds device total room (" + std::to_string(*obs.device_total_room) +
                                " bytes)");
    }
  }
  if (sess_pinned_total > 0) {
    if (!obs.host_pinned_free.has_value()) {
      return refuse("pinned_host", "post-open pinned host headroom unknown for real opened sessions");
    }
    if (*obs.host_pinned_free != UINT64_MAX && sess_pinned_total > *obs.host_pinned_free) {
      return refuse("pinned_host", "real opened " + std::to_string(sessions) + " committed session(s) (" +
                                       std::to_string(sess_pinned_total) +
                                       " bytes) exceed live pinned host room (" +
                                       std::to_string(*obs.host_pinned_free) + " bytes)");
    }
  }
  if (sess_pageable_total > 0) {
    if (!obs.host_pageable_free.has_value()) {
      return refuse("pageable_host", "post-open pageable host headroom unknown for real opened sessions");
    }
    if (*obs.host_pageable_free != UINT64_MAX && sess_pageable_total > *obs.host_pageable_free) {
      return refuse("pageable_host", "real opened " + std::to_string(sessions) + " committed session(s) (" +
                                         std::to_string(sess_pageable_total) +
                                         " bytes) exceed live pageable host room (" +
                                         std::to_string(*obs.host_pageable_free) + " bytes)");
    }
  }
  if (sess_host_total > 0 && obs.host_total_free.has_value() && *obs.host_total_free != UINT64_MAX &&
      sess_host_total > *obs.host_total_free) {
    return refuse("combined_host", "real opened " + std::to_string(sessions) + " committed session(s) (" +
                                       std::to_string(sess_host_total) + " bytes) exceed live combined host room (" +
                                       std::to_string(*obs.host_total_free) + " bytes)");
  }
  return true;
}

plan::BakedState build_load_baked_state(const NewPlannerLoadRequest& cur, int gpu_layers,
                                        const std::vector<plan::MemoryNeeded::CandidateQuote>& group_bills) {
  plan::BakedState baked;
  const auto& rep = group_bills.front();
  int n_layers = int(std::max(cur.layer_static.size(), rep.layer_residency.size()));
  for (const auto& e : cur.table->entries()) {
    if (e.drafter_id < 0) n_layers = std::max(n_layers, e.layer + 1);
  }
  n_layers = std::max(0, n_layers);

  if (cur.layer_static.size() == size_t(n_layers)) {
    baked.layer_static = cur.layer_static;
  } else {
    baked.layer_static.assign(size_t(n_layers), plan::LayerStatic{});
    for (const auto& e : cur.table->entries()) {
      if (e.drafter_id >= 0 || e.layer < 0 || e.layer >= n_layers) continue;
      auto& st = baked.layer_static[size_t(e.layer)];
      if (e.kind == plan::MemoryEntry::Kind::moe_expert) {
        st.experts = std::max(st.experts, e.expert + 1);
        if (st.top_k <= 0) st.top_k = 1;
      } else if (e.kind == plan::MemoryEntry::Kind::kv_part && e.bytes > 0 && rep.max_ctx > 0) {
        st.kv_bytes_per_pos = double(e.bytes) / double(rep.max_ctx);
      }
    }
  }

  baked.residency.resize(size_t(n_layers));
  std::vector<int> sess_kv(size_t(n_layers), 0);
  std::vector<bool> sess_mirror(size_t(n_layers), false);
  std::vector<double> sess_copy_bpp(size_t(n_layers), 0.0);
  const bool global_mirror = rep.active_hosted_copies() > 0;
  size_t kv_cache_idx = 0;
  for (int l = 0; l < n_layers; ++l) {
    const bool layer_has_kv = (size_t(l) < cur.layer_has_kv.size())
                                  ? cur.layer_has_kv[size_t(l)]
                                  : (baked.layer_static[size_t(l)].kv_bytes_per_pos > 0.0);
    auto& r = baked.residency[size_t(l)];
    if (size_t(l) < rep.layer_residency.size()) {
      r = rep.layer_residency[size_t(l)];
      r.dense_on_device = (l < gpu_layers);
    } else {
      r.dense_on_device = (l < gpu_layers);
      r.resident_experts = std::min(baked.layer_static[size_t(l)].experts, rep.gpu_experts_per_layer);
      r.kv_device_positions = layer_has_kv ? rep.device_positions : 0;
    }
    int kv_dev = 0;
    bool copy_host_layer = global_mirror;
    if (layer_has_kv) {
      kv_dev = rep.device_positions;
      if (kv_cache_idx < rep.device_positions_per_cache.size()) {
        kv_dev = rep.device_positions_per_cache[kv_cache_idx];
      } else if (size_t(l) < rep.layer_residency.size()) {
        kv_dev = r.kv_device_positions;
      }
      kv_dev = std::max(0, kv_dev);
      r.kv_device_positions = kv_dev;
      if (kv_cache_idx < rep.copy_host_per_cache.size()) {
        copy_host_layer = global_mirror && (rep.copy_host_per_cache[kv_cache_idx] != 0);
      }
      ++kv_cache_idx;
    } else {
      r.kv_device_positions = 0;
      copy_host_layer = false;
    }
    sess_kv[size_t(l)] = kv_dev;
    const double copy_bpp =
        (size_t(l) < rep.layer_host_kv_copy_bytes_per_pos.size() && rep.layer_host_kv_copy_bytes_per_pos[size_t(l)] > 0)
            ? rep.layer_host_kv_copy_bytes_per_pos[size_t(l)]
            : baked.layer_static[size_t(l)].host_kv_copy_bytes_per_pos;
    if (layer_has_kv && copy_host_layer && copy_bpp > 0.0) {
      sess_mirror[size_t(l)] = true;
      sess_copy_bpp[size_t(l)] = copy_bpp;
      baked.layer_static[size_t(l)].has_host_kv_copy = true;
      baked.layer_static[size_t(l)].host_kv_copy_bytes_per_pos = copy_bpp;
    }
  }
  baked.session_kv_layouts.push_back(std::move(sess_kv));
  baked.session_kv_mirror_to_host.push_back(std::move(sess_mirror));
  baked.session_kv_host_copy_bytes_per_pos.push_back(std::move(sess_copy_bpp));

  int max_rpp = 1;
  for (const auto& b : group_bills) max_rpp = std::max(max_rpp, b.rows_per_pass);
  baked.shared_row_buffers = max_rpp;
  baked.split_rules = cur.split_rules;
  baked.split_rules.align = std::max(1, baked.split_rules.align);
  baked.memory_table_version = cur.table->current_quote_version();
  baked.speed_table_version = cur.speed.version;
  return baked;
}
}  // namespace

NewPlannerLoadResult run_new_planner_load(const NewPlannerLoadRequest& req) {
  NewPlannerLoadResult out;
  auto fail = [&](const std::string& reason) {
    out.ok = false;
    out.refuse_reason = reason;
    if (!req.plan_trace_path.empty()) {
      trace_append_line(req.plan_trace_path, plan::format_load_refusal_trace(reason));
    }
    return out;
  };
  NewPlannerLoadRequest cur = req;
  if (!cur.table) return fail(fit_refusal_reason("unknown_room", "no MemoryTable for straight-line load"));
  if (!cur.layer_work && !cur.layer_work_into)
    return fail(fit_refusal_reason("unmeasured_scope", "no layer work source for plan time"));
  if (!cur.open_once)
    return fail(fit_refusal_reason("unknown_room", "no backend open entry for straight-line load"));
  if (!cur.teardown_open)
    return fail(fit_refusal_reason("unknown_room", "no teardown_open entry for straight-line load (refusing before open)"));
  if (!cur.observe_opened)
    return fail(fit_refusal_reason("unknown_room", "no observe_opened entry for straight-line load (refusing before open)"));
  {
    const std::optional<std::string>& bt =
        cur.borrow_target.has_value() ? cur.borrow_target : cur.candidates.borrow_target;
    std::string borrow_err;
    if (!plan::check_borrow_target_for_step_b(bt, &borrow_err)) {
      return fail(fit_refusal_reason("unknown_room", borrow_err));
    }
  }

  std::set<std::string> tried_drafter_fingerprints;
  std::set<std::string> tried_quote_ids;
  constexpr int kMaxPreOpenRequotes = 1;
  int pre_open_requotes = 0;
  auto is_pre_open_snapshot_drift = [](const std::string& reason) {
    return reason.find("resource snapshot changed") != std::string::npos ||
           reason.find("stale quote epoch") != std::string::npos ||
           reason.find("live resource state changed") != std::string::npos ||
           reason.find("live headroom changed before move") != std::string::npos;
  };

  for (;;) {
    if (!cur.table || (!cur.layer_work && !cur.layer_work_into) || !cur.open_once || !cur.teardown_open ||
        !cur.observe_opened || !cur.live_snapshot) {
      return fail(fit_refusal_reason("unknown_room",
                                     "straight-line load lost table, layer_work, snapshot, open, teardown, or observe_opened entry"));
    }
    // 1. Single up-front feasible-set quote (whole legal width grid, once).
    const auto load_snap = cur.live_snapshot();
    std::string quote_reason;
    const auto quoted = cur.table->quote_for_load(cur.candidates, cur.base_layout, load_snap, &quote_reason);
    if (!quoted) {
      if (out.open_calls == 0 && pre_open_requotes < kMaxPreOpenRequotes &&
          is_pre_open_snapshot_drift(quote_reason)) {
        ++pre_open_requotes;
        continue;
      }
      return fail(preserve_refusal_reason(
          quote_reason.empty() ? "feasible set has no quotable candidate" : quote_reason, "unknown_room"));
    }
    if (quoted->candidates.empty()) {
      return fail(fit_refusal_reason("unknown_room", "feasible set quoted zero candidates"));
    }
    const std::string cur_drafter_fp =
        make_drafter_fingerprint(cur.drafter_choice, quoted->active_drafters, cur.candidates.demoted_drafters);
    if (tried_drafter_fingerprints.count(cur_drafter_fp) > 0) {
      return fail(fit_refusal_reason("unknown_room",
                                     "drafter advancement repeated an already-tried drafter choice (" +
                                         cur_drafter_fp + ", no reopen)"));
    }

    // Drafter ladder advancement: ONLY advance to a demonstrably different, untried drafter choice.
    auto try_advance_drafter = [&](const std::string& label, const std::string& reason) -> bool {
      tried_drafter_fingerprints.insert(cur_drafter_fp);
      if (!quoted->active_drafters.empty()) {
        const int demote_id = quoted->active_drafters.back();
        if (std::find(cur.candidates.demoted_drafters.begin(), cur.candidates.demoted_drafters.end(), demote_id) ==
            cur.candidates.demoted_drafters.end()) {
          cur.candidates.demoted_drafters.push_back(demote_id);
          out.refused_drafters.emplace_back(label + " [drafter_id=" + std::to_string(demote_id) + "]", reason);
          return true;
        }
      }
      if (cur.advance_drafter) {
        const std::string prev_choice = normalize_drafter_choice(cur.drafter_choice);
        const std::vector<int> prev_demoted = canonical_sorted_ids(cur.candidates.demoted_drafters);
        std::string adv_label;
        if (!cur.advance_drafter(&cur, &adv_label)) return false;
        const std::string next_choice = normalize_drafter_choice(cur.drafter_choice);
        const std::vector<int> next_demoted = canonical_sorted_ids(cur.candidates.demoted_drafters);
        const bool drafter_changed = (next_choice != prev_choice) || (next_demoted != prev_demoted);
        if (!drafter_changed) return false;
        out.refused_drafters.emplace_back(adv_label.empty() ? label : adv_label, reason);
        return true;
      }
      return false;
    };

    // 2. Enumerate via CandidateSource::enumerate_for_load, authorize and price
    //    every candidate at the EXACT requested (rows, context_length) key, and
    //    select the proven minimum across placements without upper-corner skew or
    //    requiring unrelated contexts to be measured first.
    const int req_rows = cur.workload_rows > 0 ? cur.workload_rows : std::max(1, cur.candidates.base_rows);
    const int req_ctx = cur.workload_context_length;
    if (req_rows <= 0 || req_ctx < 0) {
      return fail(fit_refusal_reason("unknown_room", "invalid workload rows or context length"));
    }

    auto make_pricer = [&](const plan::BakedState& b, const std::optional<int>& buf_slots) -> plan::PassPricer {
      plan::PassPricer p = cur.layer_work_into
          ? plan::PassPricer(b, cur.speed, plan::BatchKind::single, cur.layer_work_into, buf_slots, cur.dtypes)
          : plan::PassPricer(b, cur.speed, plan::BatchKind::single, cur.layer_work, buf_slots, cur.dtypes);
      if (cur.branch_points) p.set_branch_points_fn(*cur.branch_points);
      if (!cur.stage_kernels.empty()) p.set_stage_kernels(cur.stage_kernels);
      return p;
    };

    auto check_bill_auth = [](const plan::MemoryNeeded::CandidateQuote& q, bool* drafter_only,
                              std::string* reason) -> bool {
      using CountedBy = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
      auto term_ok = [](const auto& opt_t) {
        return !opt_t.has_value() || !opt_t->applies || opt_t->counted_by != CountedBy::estimate;
      };
      const bool non_drafter_ok = term_ok(q.qsa_decode_pcie_traffic) &&
                                  term_ok(q.qsa_prefill_pcie_traffic) &&
                                  term_ok(q.mtp_prefill_context_pcie_traffic) &&
                                  term_ok(q.mtp_decode_context_pcie_traffic) &&
                                  term_ok(q.mtp_decode_predict_pcie_traffic) &&
                                  term_ok(q.main_model_non_expert_prefill_pcie_traffic) &&
                                  term_ok(q.main_model_non_expert_decode_pcie_traffic) &&
                                  term_ok(q.ple_prefill_pcie_traffic) &&
                                  term_ok(q.ple_prefill_pcie_pinned_traffic) &&
                                  term_ok(q.ple_prefill_pcie_pageable_traffic) &&
                                  term_ok(q.ple_decode_pcie_traffic) &&
                                  term_ok(q.ple_decode_pcie_pinned_traffic) &&
                                  term_ok(q.ple_decode_pcie_pageable_traffic) &&
                                  term_ok(q.ple_prefill_disk_reads) &&
                                  term_ok(q.ple_decode_disk_reads) &&
                                  term_ok(q.vision_prefill_pcie_traffic);
      bool drafter_bad = false;
      for (const auto& d : q.drafter_pcie_traffic) {
        if ((d.prefill_pcie_traffic.applies && d.prefill_pcie_traffic.counted_by == CountedBy::estimate) ||
            (d.decode_pcie_traffic.applies && d.decode_pcie_traffic.counted_by == CountedBy::estimate)) {
          drafter_bad = true;
          break;
        }
      }
      if (non_drafter_ok && !drafter_bad) return true;
      if (drafter_only) *drafter_only = (non_drafter_ok && drafter_bad);
      if (reason) {
        *reason = "winning candidate is not authorized_for_execution (estimate-labeled traffic bill)";
      }
      return false;
    };

    std::vector<int> layer_groups;
    for (const auto& b : quoted->candidates) {
      if (std::find(layer_groups.begin(), layer_groups.end(), b.gpu_layers) == layer_groups.end()) {
        layer_groups.push_back(b.gpu_layers);
      }
    }

    const plan::MemoryNeeded::CandidateQuote* bills = nullptr;
    std::optional<plan::OffloadPlan> winning_plan;
    std::optional<plan::PlanPrices> winning_prices;
    std::optional<plan::BakedState> winning_baked;
    std::optional<plan::PassPricer> winning_pricer;
    QuotedPlanSet winning_qset;
    std::vector<plan::MemoryNeeded::CandidateQuote> winning_group_bills;
    int winning_ctx_max = 1;
    int winning_max_rpp = 1;
    double best_total_ms = std::numeric_limits<double>::infinity();
    bool any_span_fits = false;
    bool any_enumerated = false;
    bool saw_missing_measurement = false;
    bool saw_non_drafter_unauth = false;
    bool saw_drafter_unauth = false;
    std::string last_enum_err;
    std::string last_price_err;
    std::string last_span_err;
    std::string last_unauth_label;

    const std::optional<int> buf_slots =
        cur.buffer_count.has_value() ? cur.buffer_count : cur.table->weight_buffer_slots();
    const plan::WorkKey req_key = plan::make_single_key(req_rows);
    const plan::SessionKv req_kv[] = {{req_key.session, req_ctx}};

    for (const int g : layer_groups) {
      std::vector<plan::MemoryNeeded::CandidateQuote> group_bills;
      int max_rpp = 1;
      int ctx_max = 1;
      for (const auto& b : quoted->candidates) {
        if (b.gpu_layers != g) continue;
        if (b.max_ctx <= 0 || int64_t(req_ctx) + int64_t(req_rows) > int64_t(b.max_ctx)) {
          last_span_err = "requested span (" + std::to_string(int64_t(req_ctx) + int64_t(req_rows)) +
                          ") exceeds candidate max_ctx (" + std::to_string(b.max_ctx) + ")";
          continue;
        }
        any_span_fits = true;
        if (load_snap && load_snap->free_vram_known) {
          std::string vram_err;
          if (!b.fits_vram(load_snap->free_vram, std::nullopt, std::nullopt, &vram_err)) {
            if (last_enum_err.empty()) last_enum_err = vram_err;
            continue;
          }
        }
        max_rpp = std::max(max_rpp, b.rows_per_pass);
        ctx_max = std::max(ctx_max, b.max_ctx);
        group_bills.push_back(b);
      }
      if (group_bills.empty()) continue;

      plan::BakedState baked = build_load_baked_state(cur, g, group_bills);
      QuotedPlanSet qset = build_plans_from_quote_list(
          baked, group_bills, "", cur.table ? std::span<const plan::MemoryEntry>(cur.table->entries())
                                            : std::span<const plan::MemoryEntry>{});
      if (qset.plans.empty()) {
        last_enum_err = "no quoted candidate converted to load plan";
        continue;
      }
      any_enumerated = true;

      plan::PassPricer pricer = make_pricer(baked, buf_slots);
      plan::MoveCost moves(pricer.time_source());

      for (size_t qi = 0; qi < qset.plans.size(); ++qi) {
        const auto& cand_plan = qset.plans[qi];
        const auto& cand_ov = qset.overlays[qi];
        const plan::MemoryNeeded::CandidateQuote* matched_bill = nullptr;
        const std::string& cid = cand_ov.outward_quote.candidate_id;
        const std::string& qid = cand_ov.outward_quote.quote_id;
        for (const auto& b : group_bills) {
          if (b.candidate_id == cid && b.quote_id == qid) {
            matched_bill = &b;
            break;
          }
        }
        if (!matched_bill) {
          for (const auto& b : group_bills) {
            if (b.gpu_experts_per_layer == plan::plan_min_resident_experts(cand_plan) &&
                b.rows_per_pass == cand_plan.rows_per_pass &&
                b.cold_path == plan::plan_cold_path(cand_plan) &&
                b.order == cand_plan.order) {
              matched_bill = &b;
              break;
            }
          }
        }
        if (!matched_bill) continue;

        bool drafter_only = false;
        std::string auth_err;
        if (!check_bill_auth(*matched_bill, &drafter_only, &auth_err)) {
          if (drafter_only) {
            saw_drafter_unauth = true;
            if (last_unauth_label.empty()) last_unauth_label = matched_bill->candidate_id;
          } else {
            saw_non_drafter_unauth = true;
          }
          last_price_err = auth_err;
          continue;
        }

        if (cur.defer_pricing_until_post_open) {
          const int target_base = std::max(1, cur.candidates.base_rows);
          auto rank_r0 = [target_base](const plan::MemoryNeeded::CandidateQuote& q) {
            const int order_rank = (q.order == interfaces::PrefillOrder::pass_by_pass) ? 0 : 1;
            const int path_rank = (q.cold_path == interfaces::ColdExpertPath::gpu_reads_ram) ? 0
                                  : (q.cold_path == interfaces::ColdExpertPath::gpu_and_cpu) ? 1
                                                                                             : 2;
            const int above_base = (q.rows_per_pass > target_base) ? 1 : 0;
            const int width_dist = std::abs(q.rows_per_pass - target_base);
            return std::tuple<int, int, int, int, int, int>{
                -q.gpu_layers, -q.gpu_experts_per_layer, order_rank, path_rank, above_base, width_dist};
          };
          if (!winning_plan || !bills || rank_r0(*matched_bill) < rank_r0(*bills)) {
            best_total_ms = 0.0;
            winning_plan = cand_plan;
            winning_baked = baked;
            winning_qset = qset;
            winning_group_bills = group_bills;
            winning_ctx_max = ctx_max;
            winning_max_rpp = max_rpp;
            for (const auto& q : quoted->candidates) {
              if (q.candidate_id == matched_bill->candidate_id && q.quote_id == matched_bill->quote_id) {
                bills = &q;
                break;
              }
            }
          }
          continue;
        }
        const plan::UnitPriceBreakdown priced =
            plan::price_detailed(baked, cand_plan, req_key, {req_kv}, pricer, moves, baked.split_rules, false, &cand_ov);
        if (!priced.total.ok || !priced.total.proven) {
          saw_missing_measurement = true;
          if (!priced.total.missing.empty()) last_price_err = priced.total.missing;
          else if (priced.total.ok && !priced.total.proven) last_price_err = "candidate price is not proven";
          continue;
        }
        double decode_xfer_ms = 0.0;
        std::string dec_missing;
        if (!plan::price_independent_transfers(&cand_ov, {}, plan::BatchKind::fused_decode, pricer.time_source(),
                                               /*include_decode=*/true, &decode_xfer_ms, &dec_missing)) {
          saw_missing_measurement = true;
          if (!dec_missing.empty()) last_price_err = dec_missing;
          continue;
        }

        const double total_ms = priced.total.ms + decode_xfer_ms;
        if (!winning_plan || total_ms < best_total_ms) {
          best_total_ms = total_ms;
          winning_plan = cand_plan;
          winning_baked = baked;
          winning_pricer.emplace(pricer);
          winning_qset = qset;
          winning_group_bills = group_bills;
          winning_ctx_max = ctx_max;
          winning_max_rpp = max_rpp;
          for (const auto& q : quoted->candidates) {
            if (q.candidate_id == matched_bill->candidate_id && q.quote_id == matched_bill->quote_id) {
              bills = &q;
              break;
            }
          }
        }
      }
    }

    if (!any_span_fits) {
      return fail(fit_refusal_reason("unknown_room", last_span_err.empty()
                                                         ? "requested workload span exceeds candidate max_ctx"
                                                         : last_span_err));
    }
    if (!any_enumerated) {
      return fail(preserve_refusal_reason(
          last_enum_err.empty() ? "no quoted load candidate fits VRAM admission" : last_enum_err, "vram"));
    }
    if (!winning_plan || !bills) {
      const std::string detail = last_price_err.empty() ? "no candidate could be priced" : last_price_err;
      const std::string full_err = preserve_refusal_reason(detail, "unmeasured_scope");
      if (!saw_missing_measurement && !saw_non_drafter_unauth && saw_drafter_unauth) {
        const std::string label =
            last_unauth_label.empty() ? quoted->candidates.front().candidate_id : last_unauth_label;
        if (try_advance_drafter(label, full_err)) continue;
      }
      return fail(full_err);
    }

    // Build persisted runtime PlanPrices ONLY for the winning placement group (never failing load
    // when unrelated non-requested contexts lack measurement samples yet).
    if (!cur.defer_pricing_until_post_open && winning_baked.has_value() && !winning_qset.plans.empty()) {
      plan::PassPricer win_pricer =
          winning_pricer.has_value() ? std::move(*winning_pricer) : make_pricer(*winning_baked, buf_slots);
      win_pricer.rebind_baked(*winning_baked);
      plan::MoveCost win_moves(win_pricer.time_source());

      plan::PlanDomain dom;
      dom.kind = plan::BatchKind::single;
      dom.rows_max = std::max(1, std::max({winning_max_rpp, req_rows, winning_ctx_max}));
      dom.ctx_max = std::max(1, winning_ctx_max);
      dom.collect_trace = !cur.plan_trace_path.empty();
      dom.plain_mode = true;
      dom.compile_hot_decode = true;

      std::string build_missing;
      const auto t_build_start = std::chrono::steady_clock::now();
      auto prices_opt = plan::PlanPrices::build(dom, winning_qset.plans, winning_qset.overlays, win_pricer, win_moves,
                                                plan::choose, &build_missing, "load");
      const double build_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_build_start).count();
      if (prices_opt && prices_opt->valid) {
        if (!cur.plan_trace_path.empty()) {
          trace_append_line(cur.plan_trace_path, plan::format_prices_built_trace(*prices_opt, build_ms));
          plan::PickScratch scratch;
          prices_opt->init_scratch(scratch);
          plan::SplitInput split_in;
          split_in.rules = prices_opt->baked.split_rules;
          const auto t_pick_start = std::chrono::steady_clock::now();
          const plan::PickedPlan picked = plan::pick_offload_plan(*prices_opt, req_key, split_in, scratch, {req_kv});
          const double lookup_us =
              std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_pick_start).count();
          trace_append_line(cur.plan_trace_path,
                            plan::format_lookup_trace(*prices_opt, req_key, split_in, picked, scratch, lookup_us, {req_kv}));
        }
        winning_prices = std::move(*prices_opt);
      } else if (req_ctx + req_rows < winning_ctx_max) {
        plan::PlanDomain local_dom = dom;
        local_dom.ctx_max = std::max(1, req_ctx + req_rows);
        std::string ignored_missing;
        auto local_prices = plan::PlanPrices::build(local_dom, winning_qset.plans, winning_qset.overlays, win_pricer,
                                                    win_moves, plan::choose, &ignored_missing, "load");
        if (local_prices && local_prices->valid) {
          winning_prices = std::move(*local_prices);
        }
      }
    }

    if (tried_quote_ids.count(bills->quote_id) > 0) {
      return fail(fit_refusal_reason("unknown_room",
                                     "drafter advancement produced an already-tried quote (" + bills->quote_id +
                                         ", no reopen)"));
    }
    {
      std::string borrow_err;
      if (!plan::check_borrow_target_for_step_b(bills->borrow_target, &borrow_err)) {
        return fail(fit_refusal_reason("unknown_room", borrow_err));
      }
    }
    std::string admit_reason;
    const auto need = bills->memory_to_reserve(&admit_reason);
    if (!need) {
      return fail(preserve_refusal_reason(
          admit_reason.empty() ? "admission refused winning quote" : admit_reason, "unknown_room"));
    }
    const bool uses_pinned_bound_staging =
        bills->pinned_ram_bytes > 0 ||
        (bills->dense_pinned_staging_bytes.has_value() && *bills->dense_pinned_staging_bytes > 0) ||
        (cur.has_device_budget && bills->pageable_ram_bytes > 0);
    if (!cur.pinned_open_capable && uses_pinned_bound_staging) {
      return fail(fit_refusal_reason(
          "unknown_room",
          "staging/offload load requires flyx_backend_has_pinned_load(api_) "
          "(open_layout_with_pinned_room) before open"));
    }

    plan::ApplyRequest ar;
    ar.current = plan::ChosenCandidate{};
    ar.desired.present = true;
    ar.desired.candidate_id = bills->candidate_id;
    ar.desired.placement = *winning_plan;
    ar.desired.device_bytes = bills->device_bytes;
    ar.reservation.candidate_id = bills->candidate_id;
    ar.reservation.quote_id = bills->quote_id;
    ar.reservation.quote_version = bills->quote_version;
    ar.reservation.device_bytes = need->device_admission;
    ar.reservation.pinned_ram_bytes = need->pinned;
    ar.reservation.pageable_ram_bytes = need->pageable;
    ar.reservation.return_bytes = need->return_fence;
    ar.reservation.committed_sessions = bills->committed_sessions;
    ar.reservation.full_context_tokens = bills->max_ctx;
    ar.reservation.full_context_bytes = need->quoted_context_bytes;
    ar.reservation.pre_open = bills->pre_open;
    ar.reservation.valid = true;
    ar.quote = *bills;
    ar.current_epoch = bills->quote_version;
    ar.move_requested = true;
    ar.quiescent = true;
    ar.another_request_open = false;

    bool open_succeeded = false;
    bool open_failed = false;
    int open_rc = 0;
    bool ready_failed = false;
    bool verify_failed = false;
    bool torn_down = false;
    std::string open_reason;
    std::string ready_reason;
    std::string verify_reason;
    std::optional<NewPlannerOpenedState> observed_after_open;

    auto teardown_once = [&]() {
      if (!torn_down) {
        torn_down = true;
        cur.teardown_open();
      }
    };

    plan::ApplyBackend ab;
    ab.memory_table = cur.table;
    ab.observe_sizing = cur.observe_sizing;
    ab.barrier_held = [] { return true; };
    ab.verify_old = [] { return true; };
    ab.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
      plan::ApplyBackend::Snapshot s;
      s.committed_sessions = bills->committed_sessions;
      if (observed_after_open.has_value()) {
        s.quote_version = observed_after_open->applied_epoch;
        s.quote_id = observed_after_open->applied_quote_id;
        s.candidate = observed_after_open->active_candidate.value_or(plan::ChosenCandidate{});
        s.device_free = observed_after_open->device_free;
        if (observed_after_open->host_pinned_free.has_value()) {
          s.host_pinned_free = *observed_after_open->host_pinned_free;
        } else if (need->pinned == 0 && observed_after_open->session.pinned == 0) {
          s.host_pinned_free = UINT64_MAX;
        }
        if (observed_after_open->host_pageable_free.has_value()) {
          s.host_pageable_free = *observed_after_open->host_pageable_free;
        } else if (need->pageable == 0 &&
                   observed_after_open->session.host == observed_after_open->session.pinned) {
          s.host_pageable_free = UINT64_MAX;
        }
        s.host_total_free = observed_after_open->host_total_free;
        return s;
      }
      const auto live = cur.live_snapshot();
      if (!live) return std::nullopt;
      s.quote_version = cur.table->current_quote_version();
      s.resource_version = live->resource_version;
      s.device_free_before_reserve = live->device_free_before_reserve;
      s.device_total = live->device_total;
      s.disk_staging_budget = live->disk_staging_budget;
      s.free_pinned_ram_bytes = live->free_pinned_ram_bytes;
      s.quote_id.clear();
      s.candidate = plan::ChosenCandidate{};
      if (live->free_vram_known) {
        s.device_free = live->free_vram;
      } else if (need->device_total == 0 && !bills->pre_open) {
        s.device_free = 0;
      } else {
        s.device_free = std::nullopt;
      }
      if (live->pinned_host_budget.has_value()) {
        s.host_pinned_free = *live->pinned_host_budget;
      } else if (need->pinned == 0) {
        s.host_pinned_free = UINT64_MAX;
      }
      if (live->pageable_host_budget.has_value()) {
        s.host_pageable_free = *live->pageable_host_budget;
      } else if (need->pageable == 0) {
        s.host_pageable_free = UINT64_MAX;
      }
      s.host_total_free = live->total_host_budget;
      return s;
    };
    ab.move_with_sizing = [&](const plan::MemoryTable::SizingInputs& inputs) -> int {
      ++out.open_calls;
      const plan::MemoryNeeded::CandidateQuote bill_copy = *bills;
      open_rc = 0;
      if (!open_from_quote(
              *bills,
              [&] {
                open_rc = cur.open_once(bill_copy, inputs.free_pinned_ram_bytes);
                return open_rc;
              },
              &open_reason)) {
        open_failed = true;
        return 1;
      }
      open_succeeded = true;
      return 0;
    };
    ab.verify_new = [&]() -> bool {
      if (!open_succeeded) return false;
      if (!cur.live_snapshot || !cur.check_layer) {
        ready_reason = "not ready: missing live_snapshot or per-layer readiness observation callback";
        ready_failed = true;
        teardown_once();
        return false;
      }
      {
        const auto ready_snap = cur.live_snapshot();
        std::vector<bool> ready_facts;
        std::string first_layer_why;
        if (cur.table) {
          const int n_layers = cur.table->target_layer_count();
          ready_facts.reserve(size_t(std::max(0, n_layers)));
          for (int l = 0; l < n_layers; ++l) {
            std::string layer_why;
            const bool ok_l = cur.check_layer(l, &layer_why);
            ready_facts.push_back(ok_l);
            if (!ok_l && first_layer_why.empty() && !layer_why.empty()) {
              first_layer_why = layer_why;
            }
          }
        }
        const std::optional<int> ready_slots =
            cur.buffer_count.has_value() ? cur.buffer_count : (cur.table ? cur.table->weight_buffer_slots() : std::nullopt);
        if (!cur.table->check_layer_ready(*bills, ready_snap, ready_facts, ready_slots, &ready_reason)) {
          if (!first_layer_why.empty() && ready_reason.find(first_layer_why) == std::string::npos) {
            ready_reason += ": " + first_layer_why;
          }
          ready_failed = true;
          teardown_once();
          return false;
        }
      }
      std::string obs_err;
      auto obs = cur.observe_opened(*bills, &obs_err);
      if (!obs) {
        verify_failed = true;
        verify_reason = obs_err.empty()
                            ? fit_refusal_reason("unknown_room", "opened backend failed post-open state observation")
                            : preserve_refusal_reason(obs_err, "unknown_room");
        teardown_once();
        return false;
      }
      const int actual_align = std::max(1, obs->prefill_align);
      if (bills->rows_per_pass < actual_align || (bills->rows_per_pass % actual_align) != 0) {
        verify_failed = true;
        verify_reason = fit_refusal_reason(
            "unmeasured_scope",
            "opened backend requires prefill_align=" + std::to_string(actual_align) +
                ", which makes quoted rows_per_pass=" + std::to_string(bills->rows_per_pass) +
                " illegal (refusing to execute unquoted width)");
        teardown_once();
        return false;
      }
      if (!verify_opened_bill_fits(*bills, *need, *obs, &verify_reason)) {
        verify_failed = true;
        teardown_once();
        return false;
      }
      const bool quoted_gpu_residency =
          (bills->gpu_layers > 0 || bills->gpu_experts_per_layer > 0 || bills->device_bytes > 0);
      if (quoted_gpu_residency && obs->model_device_weights == 0) {
        verify_failed = true;
        verify_reason = fit_refusal_reason(
            "unknown_room",
            "opened backend reported 0 device weight bytes for quote requiring GPU residency (gpu_layers=" +
                std::to_string(bills->gpu_layers) + ", gpu_experts=" +
                std::to_string(bills->gpu_experts_per_layer) + ", quoted_device_bytes=" +
                std::to_string(bills->device_bytes) + ")");
        teardown_once();
        return false;
      }
      if (!quoted_gpu_residency && obs->model_device_weights > 0) {
        verify_failed = true;
        verify_reason = fit_refusal_reason(
            "unknown_room",
            "opened backend reported " + std::to_string(obs->model_device_weights) +
                " device weight bytes for host-only quote (gpu_layers=0, gpu_experts=0, quoted_device_bytes=0)");
        teardown_once();
        return false;
      }
      if (obs->observed_gpu_layers >= 0 && obs->observed_gpu_layers != bills->gpu_layers) {
        verify_failed = true;
        verify_reason = fit_refusal_reason(
            "unknown_room",
            "opened backend gpu_layers=" + std::to_string(obs->observed_gpu_layers) +
                " != quoted gpu_layers=" + std::to_string(bills->gpu_layers));
        teardown_once();
        return false;
      }
      if (!obs->active_candidate.has_value() || !obs->active_candidate->present ||
          obs->active_candidate->candidate_id != ar.desired.candidate_id ||
          !(obs->active_candidate->placement == ar.desired.placement)) {
        verify_failed = true;
        verify_reason = fit_refusal_reason(
            "unknown_room",
            "opened backend placement '" +
                (obs->active_candidate && obs->active_candidate->present ? obs->active_candidate->candidate_id
                                                                         : std::string("<none>")) +
                "' != quoted candidate '" + ar.desired.candidate_id + "'");
        teardown_once();
        return false;
      }
      if (obs->applied_quote_id != bills->quote_id) {
        verify_failed = true;
        verify_reason = fit_refusal_reason("unknown_room", "opened backend quote_id mismatch");
        teardown_once();
        return false;
      }
      if (!(obs->applied_epoch > bills->quote_version)) {
        verify_failed = true;
        verify_reason = fit_refusal_reason("unknown_room", "opened backend epoch did not advance after open");
        teardown_once();
        return false;
      }
      observed_after_open = std::move(*obs);
      return true;
    };

    const plan::ApplyResult apply_res = plan::apply_candidate(ar, ab);
    if (open_failed) {
      tried_quote_ids.insert(bills->quote_id);
      const bool is_oom = (open_rc == FLYX_ERR_OOM || open_rc == FLYX_ERR_HOST_OOM);
      if (is_oom && try_advance_drafter(bills->candidate_id, open_reason)) continue;
      return fail(preserve_refusal_reason(open_reason, is_oom ? "vram" : "unknown_room"));
    }
    if (ready_failed) {
      return fail(preserve_refusal_reason(
          ready_reason.empty() ? "readiness refused winning quote" : ready_reason, "unknown_room"));
    }
    if (verify_failed) {
      return fail(preserve_refusal_reason(
          verify_reason.empty() ? "post-open verification refused winning quote" : verify_reason, "unknown_room"));
    }
    if (apply_res.status != plan::ApplyStatus::applied) {
      if (open_succeeded) teardown_once();
      if (!open_succeeded && out.open_calls == 0 && pre_open_requotes < kMaxPreOpenRequotes &&
          is_pre_open_snapshot_drift(apply_res.reason)) {
        ++pre_open_requotes;
        continue;
      }
      return fail(preserve_refusal_reason(
          apply_res.reason.empty() ? "L4 admission refused winning quote" : apply_res.reason, "unknown_room"));
    }

    out.ok = true;
    out.quote_id = bills->quote_id;
    out.candidate_id = bills->candidate_id;
    out.winner = *bills;
    out.picked_plan = winning_plan;
    out.built_prices = std::move(winning_prices);
    out.observed_after_open = std::move(observed_after_open);
    out.refuse_reason.clear();
    return out;
  }
}

namespace {
int32_t to_program_cold_path(interfaces::ColdExpertPath p) {
  switch (p) {
    case interfaces::ColdExpertPath::gpu_reads_ram: return FLYX_PROGRAM_COLD_GPU_READS_RAM;
    case interfaces::ColdExpertPath::gpu_and_cpu: return FLYX_PROGRAM_COLD_GPU_AND_CPU;
    case interfaces::ColdExpertPath::cpu: return FLYX_PROGRAM_COLD_CPU;
  }
  return FLYX_PROGRAM_COLD_GPU_READS_RAM;
}

int32_t to_program_order(interfaces::PrefillOrder o) {
  return o == interfaces::PrefillOrder::layer_by_layer ? FLYX_PROGRAM_ORDER_LAYER_BY_LAYER
                                                       : FLYX_PROGRAM_ORDER_PASS_BY_PASS;
}

bool lower_plans_explicit(const flyx_backend_api* api, flyx_bmodel* bm, const interfaces::Model& model,
                          int prefill_chunk, int fixed_width, bool given, bool draft_trees,
                          interfaces::ColdExpertPath cold_path, interfaces::PrefillOrder order,
                          plan::Plans* out, std::string* err, bool adaptive) {
  const int32_t explicit_cold = to_program_cold_path(cold_path);
  const int32_t explicit_prefill_order = to_program_order(order);
  out->oom = false;
  {
    std::string why;
    if (plan::user_prefill_width_refused(api, bm, "", prefill_chunk, order, /*explicit_order=*/true, &why))
      return *err = why, false;
  }
  {
    auto pre = model.prefill_program();
    flyx_program pp{FLYX_PHASE_PREFILL, 0, prefill_chunk, static_cast<int32_t>(pre.size()), pre.data()};
    pp.cold_path = explicit_cold;
    pp.order = explicit_prefill_order;
    if (const int rc = api->lower(bm, &pp, &out->prefill); rc != 0) {
      out->oom = rc == FLYX_ERR_OOM;
      *err = std::string("lower prefill: ") + (api->last_error() ? api->last_error() : "");
      return false;
    }
  }
  if (auto vp = model.vision_program(); !vp.empty()) {
    constexpr int32_t kMaxVisionPatches = 16384;
    flyx_program vprog{FLYX_PHASE_VISION, 0, kMaxVisionPatches, static_cast<int32_t>(vp.size()), vp.data()};
    vprog.cold_path = explicit_cold;
    vprog.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    if (const int rc = api->lower(bm, &vprog, &out->vision); rc != 0) {
      out->oom = rc == FLYX_ERR_OOM;
      *err = std::string("lower vision: ") + (api->last_error() ? api->last_error() : "");
      return false;
    }
  }
  auto add = [&](int width, int drafter) {
    out->widths.push_back(width);
    out->drafters.push_back(drafter);
    out->drafter_trees.push_back(false);
  };
  auto lower_round = [&](int k, int drafter, bool given_drafts, std::vector<flyx_plan*>* to, bool tree = false,
                         bool* is_oom = nullptr) {
    if (is_oom) *is_oom = false;
    auto rnd = model.round_program(k, drafter, given_drafts);
    for (auto& n : rnd) {
      if (tree && n.kind == FLYX_NODE_GIVEN) n.arg1 = FLYX_GIVEN_TREE;
      if (tree && n.kind == FLYX_NODE_DRAFT) n.arg1 = FLYX_DRAFT_TREE;
    }
    flyx_program rp{FLYX_PHASE_ROUND, k, k + 1, static_cast<int32_t>(rnd.size()), rnd.data()};
    rp.cold_path = explicit_cold;
    rp.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    flyx_plan* plan = nullptr;
    if (const int rc = api->lower(bm, &rp, &plan); rc != 0) {
      if (is_oom) *is_oom = rc == FLYX_ERR_OOM;
      else out->oom = rc == FLYX_ERR_OOM;
      *err = std::string("lower round: ") + (api->last_error() ? api->last_error() : "");
      return false;
    }
    to->push_back(plan);
    return true;
  };
  struct ProbeErr {
    std::string msg;
    bool oom = false;
  };
  auto probe_round = [&](int k, int drafter, bool given_drafts, std::vector<flyx_plan*>* to,
                         bool tree) -> std::optional<ProbeErr> {
    std::string e;
    bool oom = false;
    std::swap(e, *err);
    const bool ok = lower_round(k, drafter, given_drafts, to, tree, &oom);
    std::swap(e, *err);
    if (ok) return std::nullopt;
    return ProbeErr{std::move(e), oom};
  };
  auto lower_given_trees = [&]() {
    for (int k : plan::tree_widths()) {
      if (auto why = probe_round(k, -1, true, &out->trees, true)) {
        if (why->oom) return out->oom = true, *err = why->msg, false;
        break;
      }
      out->tree_widths.push_back(k);
    }
    return true;
  };
  int pinned = -1;
  auto lower_trees = [&](int d) {
    const std::vector<int> drafts = model.draft_widths(d);
    std::vector<int> tries = drafts;
    if (fixed_width > 0) {
      tries.clear();
      for (auto w = drafts.rbegin(); w != drafts.rend(); ++w)
        if (std::find(tries.begin(), tries.end(), std::min(fixed_width, *w)) == tries.end())
          tries.push_back(std::min(fixed_width, *w));
    }
    std::vector<flyx_plan*> lowered;
    std::vector<int> widths;
    auto free_lowered = [&] {
      for (auto* p : lowered) api->plan_free(p);
      lowered.clear();
    };
    auto refuse = [&](int k, const std::string& e) {
      out->refused += (out->refused.empty() ? "" : "; ") + std::string(model.drafter_name(d)) + " " +
                      (k > 0 ? std::to_string(k) : std::string("warm-up")) + ": " + e;
    };
    for (int k : tries) {
      if (auto why = probe_round(k, d, false, &lowered, true)) {
        if (why->oom) return free_lowered(), out->oom = true, *err = why->msg, false;
        refuse(k, why->msg);
        continue;
      }
      widths.push_back(k);
      if (fixed_width > 0) break;
    }
    if (!widths.empty() && fixed_width < 0 && model.restarts(d)) {
      if (auto why = probe_round(0, d, false, &lowered, false)) {
        if (why->oom) return free_lowered(), out->oom = true, *err = why->msg, false;
        refuse(0, why->msg);
        widths.clear();
      } else {
        widths.push_back(0);
      }
    }
    if (widths.empty()) {
      free_lowered();
      out->refused_drafter = d;
      return true;
    }
    for (size_t j = 0; j < widths.size(); ++j) {
      add(widths[j], d);
      out->drafter_trees.back() = widths[j] > 0;
      out->rounds.push_back(lowered[j]);
    }
    if (fixed_width > 0) pinned = d;
    return true;
  };
  auto add_round = [&](int k, int d) {
    add(k, d);
    return lower_round(k, d, false, &out->rounds);
  };
  if (fixed_width < 0 && !add_round(0, -1)) return false;
  if (fixed_width != 0)
    for (int d = 0; d < model.drafters() && pinned < 0; ++d) {
      const std::vector<int> drafts = model.draft_widths(d);
      if (drafts.empty()) continue;
      if (model.drafts_trees(d)) {
        if (!lower_trees(d)) return false;
        if (pinned >= 0) {
          const int width = out->widths.back();
          out->widths.assign(1, width);
          out->drafters.assign(1, d);
          out->drafter_trees.assign(1, true);
          flyx_plan* keep = out->rounds.back();
          out->rounds.pop_back();
          for (auto* p : out->rounds) api->plan_free(p);
          out->rounds.assign(1, keep);
        }
        continue;
      }
      if (fixed_width > 0) {
        if (!add_round(std::min(fixed_width, drafts.back()), d)) return false;
      } else {
        for (int k : drafts)
          if (!add_round(k, d)) return false;
      }
    }
  if (out->widths.empty() && !add_round(0, -1)) return false;
  if (draft_trees && fixed_width < 0)
    for (int d = 0; d < model.drafters(); ++d)
      for (int k : plan::draft_tree_widths()) {
        if (model.drafts_trees(d)) break;
        if (model.widest_trees(d) && k != FLYX_MAX_ROWS - 1) continue;
        if (auto why = probe_round(k, d, false, &out->rounds, true)) {
          if (why->oom) return out->oom = true, *err = why->msg, false;
          break;
        }
        add(k, d);
        out->drafter_trees.back() = true;
      }
  if (pinned >= 0) return lower_given_trees();
  if (given) {
    for (int k : plan::given_widths()) {
      if (!lower_round(k, -1, true, &out->given)) return false;
      out->given_widths.push_back(k);
    }
    for (int k : plan::wide_given_widths()) {
      if (auto why = probe_round(k, -1, true, &out->given, false)) {
        if (why->oom) return out->oom = true, *err = why->msg, false;
        break;
      }
      out->given_widths.push_back(k);
    }
  }
  if (!lower_given_trees()) return false;
  if (adaptive && fixed_width < 0 && model.drafters() > 0) {
    out->adaptive.assign(size_t(model.drafters()), nullptr);
    out->adaptive_checkpoints.resize(size_t(model.drafters()));
    for (int d = 0; d < model.drafters(); ++d) {
      const std::vector<int> cps = model.adaptive_checkpoints(d);
      if (cps.size() < 2 || cps.size() > FLYX_MAX_STOP_BUCKETS) continue;
      auto rnd = model.round_program(cps.back(), d, false);
      flyx_program rp{FLYX_PHASE_ROUND, cps.back(), cps.back() + 1, static_cast<int32_t>(rnd.size()), rnd.data(),
                      static_cast<int32_t>(cps.size()), cps.data(), model.draft_steps_cheap(d) ? 1 : 0};
      rp.cold_path = explicit_cold;
      rp.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
      flyx_plan* plan = nullptr;
      const int rc = api->lower(bm, &rp, &plan);
      if (rc == FLYX_ERR_OOM) {
        out->oom = true;
        *err = std::string("lower adaptive: ") + (api->last_error() ? api->last_error() : "");
        return false;
      }
      if (rc == 0 && plan) {
        out->adaptive[size_t(d)] = plan;
        out->adaptive_checkpoints[size_t(d)] = cps;
      }
    }
  }
  return true;
}

using LoadLayerMeta = Engine::NewPlannerLayerMeta;

std::vector<plan::MemoryEntry> build_descriptor_entries_for_load(const interfaces::Model& model,
                                                             plan::MemoryLocation default_loc,
                                                             bool kv_fp8,
                                                             int* out_layers, int* out_max_experts,
                                                             std::vector<LoadLayerMeta>* out_meta = nullptr) {
  const flyx_model_desc& d = model.desc();
  auto add_w = [&](int wi, std::unordered_set<int>& seen, uint64_t& sum) {
    if (wi < 0 || wi >= d.n_weights || !seen.insert(wi).second) return;
    const flyx_tensor_view* t = d.weights[wi].t;
    if (t) sum = new_planner_sat_add(sum, t->nbytes);
    if (d.weights[wi].scale) sum = new_planner_sat_add(sum, d.weights[wi].scale->nbytes);
    if (d.weights[wi].scale2) sum = new_planner_sat_add(sum, d.weights[wi].scale2->nbytes);
  };
  auto layer_dense_bytes = [&](const std::vector<int>& bis) {
    std::unordered_set<int> seen;
    uint64_t sum = 0;
    for (int bi : bis) {
      const flyx_block& b = d.blocks[bi];
      // A block's adapters as the backend carves them (padded rank, zeros for its unadapted linears): the carve pins
      // the block, so they stay with this layer, which adapter_resident_floor keeps on the device.
      sum = new_planner_sat_add(sum, interfaces::adapter_sizing::block_bytes(d, bi));
      if (b.kind == FLYX_BLOCK_ATTN) {
        add_w(b.attn.norm.w, seen, sum);
        add_w(b.attn.q_norm.w, seen, sum);
        add_w(b.attn.k_norm.w, seen, sum);
        add_w(b.attn.q, seen, sum);
        add_w(b.attn.k, seen, sum);
        add_w(b.attn.v, seen, sum);
        add_w(b.attn.o, seen, sum);
        add_w(b.attn.q_b, seen, sum);
        add_w(b.attn.k_b, seen, sum);
        add_w(b.attn.v_b, seen, sum);
        add_w(b.attn.o_b, seen, sum);
        add_w(b.attn.sinks, seen, sum);
      } else if (b.kind == FLYX_BLOCK_GDN) {
        add_w(b.gdn.norm.w, seen, sum);
        add_w(b.gdn.out_norm.w, seen, sum);
        add_w(b.gdn.qkv, seen, sum);
        add_w(b.gdn.z, seen, sum);
        add_w(b.gdn.b, seen, sum);
        add_w(b.gdn.a, seen, sum);
        add_w(b.gdn.out, seen, sum);
        add_w(b.gdn.conv_w, seen, sum);
        add_w(b.gdn.A_log, seen, sum);
        add_w(b.gdn.dt_bias, seen, sum);
      } else if (b.kind == FLYX_BLOCK_REL_ATTN) {
        add_w(b.rel_attn.q_norm_in.w, seen, sum);
        add_w(b.rel_attn.k_norm_in.w, seen, sum);
        add_w(b.rel_attn.v_norm_in.w, seen, sum);
        add_w(b.rel_attn.q, seen, sum);
        add_w(b.rel_attn.k, seen, sum);
        add_w(b.rel_attn.v, seen, sum);
        add_w(b.rel_attn.o, seen, sum);
        add_w(b.rel_attn.gate, seen, sum);
        add_w(b.rel_attn.rel, seen, sum);
        add_w(b.rel_attn.rel_bias, seen, sum);
        add_w(b.rel_attn.sink_proj, seen, sum);
      } else if (b.kind == FLYX_BLOCK_MLP) {
        add_w(b.mlp.norm.w, seen, sum);
        add_w(b.mlp.gate, seen, sum);
        add_w(b.mlp.up, seen, sum);
        add_w(b.mlp.down, seen, sum);
      } else if (b.kind == FLYX_BLOCK_MOE) {
        add_w(b.moe.norm.w, seen, sum);
        add_w(b.moe.router, seen, sum);
        add_w(b.moe.router_bias, seen, sum);
        add_w(b.moe.router_logit_b, seen, sum);
        // The shared-expert indices are meaningful only when has_shared is set; a block without one may leave
        // them at 0, which would otherwise count weight 0 (the embedding table) into every layer.
        if (b.moe.has_shared) {
          add_w(b.moe.shared_gate, seen, sum);
          add_w(b.moe.shared_up, seen, sum);
          add_w(b.moe.shared_down, seen, sum);
          add_w(b.moe.shared_router, seen, sum);
        }
      }
    }
    return sum;
  };
  auto layer_expert_bytes = [&](const std::vector<int>& bis) {
    std::unordered_set<int> seen;
    uint64_t sum = 0;
    for (int bi : bis) {
      const flyx_block& b = d.blocks[bi];
      if (b.kind != FLYX_BLOCK_MOE) continue;
      add_w(b.moe.gate_up, seen, sum);
      add_w(b.moe.gate, seen, sum);
      add_w(b.moe.up, seen, sum);
      add_w(b.moe.down, seen, sum);
      add_w(b.moe.gate_b, seen, sum);
      add_w(b.moe.up_b, seen, sum);
      add_w(b.moe.down_b, seen, sum);
    }
    return sum;
  };

  const std::vector<exec::LoadLayerGroup> groups = exec::load_layer_groups(d);
  const uint64_t kv_elem_bytes = kv_fp8 ? 1 : 2;
  std::vector<plan::MemoryEntry> entries;
  if (out_meta) out_meta->clear();
  int max_exp = 0;
  for (int l = 0; l < int(groups.size()); ++l) {
    const int ne = groups[size_t(l)].experts;
    const uint64_t dense_b = layer_dense_bytes(groups[size_t(l)].blocks);
    const uint64_t exp_total = layer_expert_bytes(groups[size_t(l)].blocks);
    LoadLayerMeta meta;
    meta.n_experts = ne;
    meta.top_k = groups[size_t(l)].top_k;
    meta.dense_bytes = std::max<uint64_t>(1, dense_b);
    for (int bi : groups[size_t(l)].blocks) {
      const flyx_block& b = d.blocks[bi];
      // A block that keeps a K/V state: its dimensions are the layer's K/V bytes per position (a model whose
      // attention is the relative-bias kind left every layer without a K/V line, so the plan never counted the K/V
      // its sessions hold on the device).
      if (b.kind == FLYX_BLOCK_REL_ATTN && b.rel_attn.kv >= 0 && b.rel_attn.n_kv > 0 && b.rel_attn.head_dim > 0) {
        meta.has_kv = true;
        meta.kv_window = std::max(0, b.rel_attn.window);
        meta.kv_token_budget = 0;
        meta.kv_bytes_per_pos = 2ull * uint64_t(b.rel_attn.n_kv) * uint64_t(b.rel_attn.head_dim) * kv_elem_bytes;
      } else if (b.kind == FLYX_BLOCK_ATTN && !b.attn.kv_shared && b.attn.kv >= 0 && b.attn.n_kv > 0 && b.attn.head_dim > 0) {
        meta.has_kv = true;
        meta.kv_window = std::max(0, b.attn.window);
        meta.kv_token_budget = b.attn.has_indexer ? std::max(0, b.attn.token_budget) : 0;
        meta.kv_bytes_per_pos = 2ull * uint64_t(b.attn.n_kv) * uint64_t(b.attn.head_dim) * kv_elem_bytes;
      }
    }
    if (ne > 0) {
      max_exp = std::max(max_exp, ne);
      const uint64_t per_exp = std::max<uint64_t>(1, exp_total / uint64_t(ne));
      meta.per_expert_bytes = per_exp;
      for (int e = 0; e < ne; ++e) {
        plan::MemoryEntry en;
        en.layer = l;
        en.expert = e;
        en.kind = plan::MemoryEntry::Kind::moe_expert;
        en.location = default_loc;
        en.bytes = per_exp;
        entries.push_back(en);
      }
    }
    plan::MemoryEntry dense;
    dense.layer = l;
    dense.kind = plan::MemoryEntry::Kind::whole_layer;
    dense.location = default_loc;
    dense.bytes = meta.dense_bytes;
    entries.push_back(dense);
    if (out_meta) out_meta->push_back(meta);
  }
  if (out_layers) *out_layers = int(groups.size());
  if (out_max_experts) *out_max_experts = max_exp;
  return entries;
}

uint64_t total_model_weight_bytes(const flyx_model_desc& d) {
  std::unordered_set<const void*> seen;
  uint64_t total = 0;
  for (int i = 0; i < d.n_weights; ++i) {
    const flyx_tensor_view* t = d.weights[i].t;
    if (!t || !t->data) continue;
    if (seen.insert(t->data).second) total += t->nbytes;
  }
  return total;
}

struct ColdPathOptionResolution {
  std::optional<interfaces::ColdExpertPath> forced_path;
  bool is_exact = false;
  bool from_option = false;  // true -> "option", false -> "pick"
};

ColdPathOptionResolution resolve_new_planner_cold_path_option(const std::string& backend_opts) {
  ColdPathOptionResolution res;
  const std::string path = interfaces::backend_opt_get(backend_opts, "expert_path");
  const std::string hybrid = interfaces::backend_opt_get(backend_opts, "expert_hybrid");
  const std::string direct = interfaces::backend_opt_get(backend_opts, "expert_direct");
  auto parse_int_flag = [](const std::string& s, int* out) -> bool {
    if (s.empty()) return false;
    int v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size()) return false;
    *out = v;
    return true;
  };
  if (!path.empty() && path != "auto") {
    res.from_option = true;
    if (path == "cpu") {
      res.forced_path = interfaces::ColdExpertPath::cpu;
      return res;
    }
    if (path == "hybrid") {
      res.forced_path = interfaces::ColdExpertPath::gpu_and_cpu;
      return res;
    }
    if (path == "mapped") {
      res.forced_path = interfaces::ColdExpertPath::gpu_reads_ram;
      return res;
    }
    if (path == "exact") {
      res.is_exact = true;
      return res;
    }
  }
  if (!direct.empty()) {
    int dv = 1;
    if (parse_int_flag(direct, &dv) && dv == 0) {
      res.from_option = true;
      res.forced_path = interfaces::ColdExpertPath::cpu;
      return res;
    }
  }
  if (!hybrid.empty()) {
    int hv = 0;
    if (parse_int_flag(hybrid, &hv)) {
      res.from_option = true;
      res.forced_path = (hv > 0) ? interfaces::ColdExpertPath::gpu_and_cpu
                                 : interfaces::ColdExpertPath::gpu_reads_ram;
      return res;
    }
  }
  if (!direct.empty()) {
    int dv = 1;
    if (parse_int_flag(direct, &dv)) {
      res.from_option = true;
      res.forced_path = interfaces::ColdExpertPath::gpu_reads_ram;
      return res;
    }
  }
  return res;
}
}  // namespace

bool unified_load_reads_offered(int load_reads, bool unbuffered, bool ahead_started, bool cpu_cold,
                                uint64_t copied_bytes, uint64_t pinned_bytes, uint64_t pageable_bytes,
                                uint64_t available_bytes) {
  if (load_reads > 0) return true;
  if (load_reads < 0 || !unbuffered || ahead_started || cpu_cold) return false;
  const uint64_t need =
      new_planner_sat_add(new_planner_sat_add(copied_bytes, pinned_bytes), pageable_bytes);
  return need > available_bytes;
}

bool Engine::load_with_new_planner(const plan::KvTiers& tiers, const interfaces::ModelOptions& base_mo,
                                   const std::vector<std::string>& later_drafters,
                                   const std::string& clean_backend_opts, int vdev_abi, int vquant_abi,
                                   int dw_abi, int session_limit, bool requested_trees, bool ahead_started,
                                   std::string* err) {
  new_planner_ = {};
  deferred_return_fence_bytes_.store(0, std::memory_order_release);
  const bool unified_manifest_load =
      !plan::use_new_planner() && flyx_backend_has_resource_plan(api_) && flyx_backend_has_exact_load(api_) &&
      model_ && model_->model_tree() != nullptr;
  const bool allow_publish = unified_manifest_load && unified_manifest_load_ && opt_.resource_plan_file.empty() &&
                             !forced_.active && flyx_backend_has_startup_probe(api_) && !new_planner_speed_injected_;
  const bool explicit_publish = interfaces::backend_opt_get(clean_backend_opts, "expert_pack") == "publish";
  bool publish_requested = false;
  bool calibrate_after_pack = false;
  // The core's reads of the file the real open was given (LoadReads, offered as the legacy open's are), kept past an
  // open that deferred its experts (expert_pack=publish) for the phase-2 publish that packs them (ABI 114
  // flyx_resource_plan::file_reads), and released after it: by the attempt's teardown, the next attempt's open, an
  // open that deferred nothing, or this function's return, refused, failed or thrown.
  std::unique_ptr<LoadReads> pack_reads;
  if (explicit_publish && !allow_publish) {
    if (err) *err = "expert_pack=publish requires automatic resource planning and a model tree";
    return false;
  }
  bool unified_kv_offloads_global = false;
  ColdPathOptionResolution cold_opt_res = resolve_new_planner_cold_path_option(clean_backend_opts);
  if (unified_manifest_load && cold_opt_res.forced_path == interfaces::ColdExpertPath::gpu_and_cpu) {
    // On the unified paged manifest path, PagedRuntime lazily owns HybridPool per object according to
    // UnifiedPlanner's ComputeTarget::cpu, so initial load stays on mapped host slabs (avoiding legacy hybrid
    // double-billing and duplicate pool startup when --backend-opt expert_hybrid=1 is passed).
    cold_opt_res.forced_path = interfaces::ColdExpertPath::gpu_reads_ram;
  }
  auto emit_trace_refusal = [&](const std::string& reason) {
    if (!opt_.plan_trace_path.empty()) {
      trace_append_line(opt_.plan_trace_path, plan::format_load_refusal_trace(reason));
    }
  };
  if (!model_ || !api_) {
    const std::string r = fit_refusal_reason("unknown_room", "straight-line load has no model or backend");
    emit_trace_refusal(r);
    if (err) *err = r;
    return false;
  }
  if (!flyx_backend_has_startup_probe(api_) && new_planner_speed_.measured_block_ms.empty() &&
      new_planner_speed_.measurement_series.empty()) {
    const std::string r = fit_refusal_reason(
        "unmeasured_scope",
        "straight-line load has no measured SpeedTable yet (PR 3 boot measurement pending, no fallback)");
    emit_trace_refusal(r);
    if (err) *err = r;
    return false;
  }

  const bool has_device_budget = (device_.mem_total > 0) || (api_->estimate_load != nullptr);
  pre_load_ram_available_ = os::host_memory().available;
  const int target_ctx =
      opt_.ctx_max ? (model_->trained_ctx() > 0 ? model_->trained_ctx() : kCtxMaxUnnamed) : opt_.max_ctx;
  if (target_ctx <= 0) {
    const std::string r = fit_refusal_reason("unknown_room", "straight-line load has non-positive max_ctx");
    emit_trace_refusal(r);
    if (err) *err = r;
    return false;
  }
  const auto* ple = interfaces::ple_table(file_);
  // Resolve model default KV cache precision identically to Engine::load:
  // binary16 only where GPU free memory beside the text weights reaches kRoomyBytes (32 GB),
  // else FP8 when the model defaults to FP8 KV (matching old planner bit-for-bit).
  {
    uint64_t weights = 0;
    for (int i = 0; i < model_->desc().n_weights; ++i)
      if (const auto* w = model_->desc().weights[i].t) weights += w->nbytes;
    constexpr uint64_t kRoomyBytes = 32000000000ull;
    roomy_ = device_.mem_free >= weights && device_.mem_free - weights >= kRoomyBytes;
    if (opt_.kv == FLYX_KV_DEFAULT)
      opt_.kv = roomy() || !model_->kv_fp8_by_default() ? FLYX_KV_16 : FLYX_KV_FP8;
  }

  auto build_open_opts = [&](int gpu_layers, int gpu_experts, int ctx,
                             interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram,
                             interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass,
                             std::string* opts_storage = nullptr,
                             std::optional<uint64_t> sized_host_room = std::nullopt) {
    auto oo = new_planner_build_open_opts(gpu_layers, gpu_experts, ctx, cold_path, order, tiers,
                                          vdev_abi, vquant_abi, dw_abi, clean_backend_opts, opts_storage,
                                          sized_host_room);
    // The row store has one home across estimate, open and subsequent session quotes. A file-backed
    // table can stay on disk for the whole load. Preserve explicit placements and in-memory models.
    if (ple && oo.ple_placement == FLYX_PLE_AUTO)
      oo.ple_placement = unified_manifest_load && ple->read_at && api_->name && std::strcmp(api_->name, "cuda") == 0
                             ? FLYX_PLE_DISK
                             : FLYX_PLE_HOST;
    return oo;
  };

  auto query_live_device_room = [&](uint64_t* free_out, uint64_t* total_out) -> bool {
    flyx_device_stats ds{};
    if (device_stats(&ds) && ds.mem_total > 0) {
      *total_out = ds.mem_total;
      *free_out = ds.mem_total > ds.mem_used ? ds.mem_total - ds.mem_used : 0;
      return true;
    }
    if (bm_ && api_->memory) {
      flyx_memory_info mi{};
      if (api_->memory(bm_, &mi) == 0 && mi.total > 0) {
        *total_out = mi.total;
        *free_out = mi.free;
        return true;
      }
    }
    *free_out = 0;
    *total_out = 0;
    return false;
  };

  auto query_live_available = [this, has_device_budget]() {
    return new_planner_live_available(has_device_budget);
  };

  std::unique_ptr<plan::MemoryTable> table;
  int n_layers = 0;
  int max_experts = 0;
  uint64_t last_observed_backend_epoch = 0;
  uint64_t bound_weight_overhead = 0;
  uint64_t bound_session_overhead = 0;
  int bound_prefill_align = 1;
  uint64_t prebind_weight_quote = 0;
  std::optional<uint64_t> prebind_device_room;
  uint64_t observed_weight_overhead = 0;
  uint64_t observed_session_overhead = 0;
  int observed_prefill_align = 1;
  bool lowered_for_admission = false;
  plan::PlanFacts last_decode_facts;
  plan::DecodeLayoutReport last_decode_report;
  std::vector<plan::LayerResidency> last_decode_residency;
  std::vector<LoadLayerMeta> last_layer_meta;
  plan::MemorySizeCalculator last_shape_calc;
  const bool exact_load = flyx_backend_has_exact_load(api_);
  const bool pinned_load = flyx_backend_has_pinned_load(api_);
  const auto layer_experts = [&](int cap, const std::vector<plan::LayerResidency>& layers) {
    return new_planner_layer_experts(cap, layers, max_experts, last_layer_meta);
  };

  const auto movable_placement = [&](const flyx_open_options& oo, std::span<const int32_t> counts,
                                     std::span<const plan::LayerResidency> placement) {
    std::vector<flyx_layer_residency> movable;
    std::vector<int32_t> scalar_counts;
    if (!api_->layer_residency || !api_->prefill_workspace ||
        !movable_open_layout(oo, &movable, &scalar_counts, last_layer_meta))
      return movable;
    for (size_t l = 1; l + 1 < movable.size(); ++l) {
      if (l <= counts.size()) movable[l].resident_experts = counts[l - 1];
      if (l <= placement.size()) movable[l].dense_on_device = placement[l - 1].dense_on_device;
    }
    return movable;
  };

  struct LoadSizing {
    flyx_load_estimate bill{};
    std::optional<flyx_dense_stream_estimate> dense;
  };
  using LoadEstimates = std::map<std::tuple<int, int, int, int, std::vector<int32_t>>, std::optional<LoadSizing>>;
  auto estimate_at = [&](const plan::QuoteRequest& q, const plan::MemoryTable::SizingInputs& inputs,
                         LoadEstimates& estimates)
      -> const std::optional<LoadSizing>& {
    const auto counts = layer_experts(q.gpu_experts_per_layer, q.layer_residency);
    auto [it, inserted] =
        estimates.try_emplace({q.gpu_layers, q.gpu_experts_per_layer, int(q.cold_path), int(q.order), counts});
    if (inserted) {
      std::string opts_buf;
      auto oo = build_open_opts(q.gpu_layers, q.gpu_experts_per_layer, q.layout.max_ctx, q.cold_path, q.order,
                                &opts_buf, uint64_t{0});
      oo.file_reads = nullptr;  // an estimate copies no bytes: it is never offered the serving open's reads
      LoadSizing sizing;
      const uint64_t free_vram = inputs.device_free.value_or(0);
      const uint64_t total_vram = inputs.device_total.value_or(0);
      if (exact_load) {
        const auto movable = movable_placement(oo, counts, q.layer_residency);
        const flyx_open_layout_options exact = movable.empty()
            ? flyx_open_layout_options{oo, counts.data(), uint32_t(counts.size())}
            : flyx_open_layout_options{oo, nullptr, 0, movable.data(), uint32_t(movable.size())};
        sizing.dense.emplace();
        const int rc = pinned_load && inputs.free_pinned_ram_bytes
                           ? api_->estimate_load_layout_with_pinned_room(
                                 &model_->desc(), &exact, free_vram, total_vram, *inputs.free_pinned_ram_bytes,
                                 &sizing.bill, &*sizing.dense)
                           : api_->estimate_load_layout(&model_->desc(), &exact, free_vram, total_vram, &sizing.bill,
                                                        &*sizing.dense);
        if (rc == 0) {
          if (!movable.empty()) sizing.bill.weights_bytes =
              new_planner_sat_add(sizing.bill.weights_bytes, bound_weight_overhead);
          it->second = sizing;
        }
      } else if (q.gpu_experts_per_layer == max_experts &&
                 api_->estimate_load(&model_->desc(), &oo, free_vram, total_vram, &sizing.bill) == 0) {
        it->second = sizing;
      }
    }
    return it->second;
  };

  auto dense_host_cells = [&](plan::QuoteRequest q, int n_layers_in, const plan::MemoryTable::SizingInputs& inputs,
                              LoadEstimates& estimates)
      -> std::optional<std::vector<plan::MemoryEntry>> {
    std::vector<plan::MemoryEntry> cells;
    const auto* current = &estimate_at(q, inputs, estimates);
    if (!*current) return std::nullopt;
    const auto storage = (**current).dense;
    auto dense_bytes = [](const flyx_dense_stream_estimate& d) {
      return new_planner_sat_add(d.pinned_weight_bytes, d.pageable_weight_bytes);
    };
    for (int layer = q.gpu_layers; layer < n_layers_in; ++layer) {
      ++q.gpu_layers;
      const auto& next = estimate_at(q, inputs, estimates);
      if (!next) return std::nullopt;
      const auto& now = **current;
      uint64_t pinned = 0, pageable = 0;
      if (storage) {
        const auto& now_dense = *now.dense;
        const auto& next_dense = *next->dense;
        if (dense_bytes(now_dense) < dense_bytes(next_dense)) return std::nullopt;
        const uint64_t payload = dense_bytes(now_dense) - dense_bytes(next_dense);
        if (storage->pinned_weight_bytes == 0) {
          pageable = payload;
        } else if (storage->pageable_weight_bytes == 0) {
          pinned = payload;
        } else {
          if (now_dense.pageable_weight_bytes < next_dense.pageable_weight_bytes ||
              now_dense.pinned_weight_bytes < next_dense.pinned_weight_bytes) return std::nullopt;
          pageable = now_dense.pageable_weight_bytes - next_dense.pageable_weight_bytes;
          pinned = payload - pageable;
        }
      } else {
        const auto& from = now.bill;
        const auto& to = next->bill;
        if (from.offload_pageable_bytes < to.offload_pageable_bytes) return std::nullopt;
        pageable = from.offload_pageable_bytes - to.offload_pageable_bytes;
        const uint64_t extra_pins = from.offload_pinned_bytes -
                                    std::min(from.offload_pinned_bytes, to.offload_pinned_bytes);
        const uint64_t payload_limit = to.weights_bytes > from.weights_bytes
                                           ? to.weights_bytes - from.weights_bytes
                                           : last_layer_meta[size_t(layer)].dense_bytes;
        if (pageable > payload_limit) return std::nullopt;
        pinned = std::min(extra_pins, payload_limit - pageable);
      }
      auto add_cell = [&](plan::MemoryLocation location, uint64_t bytes) {
        if (bytes == 0) return;
        plan::MemoryEntry cell;
        cell.layer = layer;
        cell.kind = plan::MemoryEntry::Kind::whole_layer;
        cell.location = location;
        cell.bytes = bytes;
        cells.push_back(cell);
      };
      add_cell(plan::MemoryLocation::pinned_ram, pinned);
      add_cell(plan::MemoryLocation::pageable_ram, pageable);
      current = &next;
    }
    return cells;
  };

  auto observe_sizing = [&](const plan::QuoteRequest& q, const std::vector<plan::MemoryEntry>& entries,
                            int n_layers_in, const plan::MemoryTable::SizingInputs& inputs,
                            LoadEstimates& estimates) {
    plan::MemoryTable::ObservedCandidateSizing obs_c;
    obs_c.request = q;
    flyx_load_estimate est{};
    bool have_est = false;
    if (api_->estimate_load && inputs.device_total) {
      const auto& quote = estimate_at(q, inputs, estimates);
      if (!quote) {
        obs_c.main_model_memory_missing = "backend estimate refused " + std::to_string(q.gpu_layers) + " layers, " +
                                          std::to_string(q.gpu_experts_per_layer) + " experts per layer" +
                                          (api_->last_error && api_->last_error() && *api_->last_error()
                                               ? std::string(": ") + api_->last_error()
                                               : std::string());
      } else {
        est = quote->bill;
        obs_c.dense_host_cells = dense_host_cells(q, n_layers_in, inputs, estimates);
        if (!obs_c.dense_host_cells) {
          obs_c.main_model_memory_missing = "dense host cells of " + std::to_string(q.gpu_layers) + " layers, " +
                                            std::to_string(q.gpu_experts_per_layer) +
                                            " experts per layer could not be priced";
          return obs_c;
        }
        if (quote->dense) obs_c.dense_pinned_staging_bytes = quote->dense->pinned_staging_bytes;
        have_est = true;
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = est.weights_bytes;
        m.pinned_ram_bytes = est.offload_pinned_bytes;
        m.pageable_ram_bytes = est.offload_pageable_bytes;
        uint64_t cold_exp_bytes = 0;
        if (m.pinned_ram_bytes + m.pageable_ram_bytes > 0) {
          for (const auto& en : entries) {
            if (en.kind == plan::MemoryEntry::Kind::moe_expert &&
                en.expert >= q.layer_residency[size_t(en.layer)].resident_experts) {
              cold_exp_bytes = new_planner_sat_add(cold_exp_bytes, en.bytes);
            }
          }
        }
        m.cold_expert_ram_bytes = std::min(m.pinned_ram_bytes + m.pageable_ram_bytes, cold_exp_bytes);
        const uint64_t host_general = m.pinned_ram_bytes + m.pageable_ram_bytes - m.cold_expert_ram_bytes;
        uint64_t streamed_dense = 0;
        for (const auto& cell : *obs_c.dense_host_cells)
          streamed_dense = new_planner_sat_add(streamed_dense, cell.bytes);
        if (host_general > 0 || streamed_dense > 0) {
          using Traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic;
          using Phase = plan::MemoryNeeded::CandidateQuote::Phase;
          using BytesPer = plan::MemoryNeeded::CandidateQuote::BytesPer;
          using CountedBy = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
          Traffic pre{};
          pre.bytes = streamed_dense;
          pre.phase = Phase::prefill;
          pre.unit = BytesPer::pass;
          pre.counted_by = CountedBy::backend_formula;
          pre.applies = streamed_dense > 0;
          if (quote->dense && quote->dense->pinned_staging_bytes > 0) {
            pre.host_memory_class = plan::HostMemoryClass::pinned;
          }
          Traffic dec = pre;
          dec.phase = Phase::decode;
          dec.unit = BytesPer::round;
          m.main_model_non_expert_prefill_pcie_traffic = pre;
          m.main_model_non_expert_decode_pcie_traffic = dec;
        }
        obs_c.main_model_memory = std::move(m);
        obs_c.workspace_quote =
            !est.session_bytes
                ? est.min_runtime_bytes
                : est.prefill_fixed_bytes + uint64_t(std::max(0, q.rows_per_pass)) * est.prefill_row_bytes;
      }
    } else if (!api_->estimate_load) {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = 0;
      m.pinned_ram_bytes = 0;
      m.pageable_ram_bytes = total_model_weight_bytes(model_->desc());
      m.cold_expert_ram_bytes = 0;
      m.main_model_non_expert_prefill_pcie_traffic =
          plan::MemoryNeeded::CandidateQuote::PcieTraffic::not_applicable(
              plan::MemoryNeeded::CandidateQuote::Phase::prefill);
      m.main_model_non_expert_decode_pcie_traffic =
          plan::MemoryNeeded::CandidateQuote::PcieTraffic::not_applicable(
              plan::MemoryNeeded::CandidateQuote::Phase::decode);
      obs_c.main_model_memory = std::move(m);
      obs_c.workspace_quote = uint64_t{0};
    }
    flyx_seq_layout q_layout = q.layout;
    if (!q.device_positions_per_cache.empty()) {
      q_layout.n_device_positions = int32_t(q.device_positions_per_cache.size());
      q_layout.device_positions_per_cache = q.device_positions_per_cache.data();
    }
    if (!q.copy_host_per_cache.empty()) {
      q_layout.n_copy_host = int32_t(q.copy_host_per_cache.size());
      q_layout.copy_host_per_cache = q.copy_host_per_cache.data();
    }
    if (bm_ && api_->seq_size) {
      flyx_seq_size sz{};
      if (api_->seq_size(bm_, &q_layout, &sz) == 0) obs_c.seq_size = sz;
    } else if (have_est) {
      flyx_seq_size sz{};
      const bool wide_rounds = opt_.speculative && (opt_.lookup || model_->drafters() > 0);
      const int64_t gather = int64_t(wide_rounds ? FLYX_MAX_ROWS : 1) * int64_t(est.gather_row_bytes);
      const int64_t sess =
          est.session_bytes
              ? std::max<int64_t>(
                    0, int64_t(est.session_bytes) + int64_t(q.rows_per_pass - 256) * int64_t(est.session_row_bytes)) +
                    gather
              : 0;
      uint64_t kv_dev = 0;
      if (est.session_bytes && est.target_kv_bytes_per_position > 0) {
        int c_ord = 0;
        for (const auto& lm : last_layer_meta) {
          if (!lm.has_kv || lm.kv_bytes_per_pos == 0) continue;
          const int ord = c_ord++;
          if (lm.kv_window > 0) continue;  // sliding-window rings stay on device in est.session_bytes
          int32_t dp = (!q.device_positions_per_cache.empty() && ord < int(q.device_positions_per_cache.size()))
                           ? q.device_positions_per_cache[size_t(ord)]
                           : q_layout.device_positions;
          if (dp == INT32_MAX || dp > q_layout.max_ctx) dp = q_layout.max_ctx;
          if (dp > 0) kv_dev = new_planner_sat_add(kv_dev, new_planner_sat_mul(uint64_t(dp), lm.kv_bytes_per_pos));
        }
      }
      sz.device = new_planner_sat_add(uint64_t(std::max<int64_t>(0, sess)), std::max(kv_dev, bound_session_overhead));
      const flyx_model_desc& md = model_->desc();
      std::vector<bool> kv_indexed(size_t(std::max(0, md.n_states)), false);
      for (int bi = 0; bi < md.n_blocks; ++bi) {
        if (md.blocks[bi].kind == FLYX_BLOCK_ATTN && md.blocks[bi].attn.has_indexer &&
            md.blocks[bi].attn.kv >= 0 && md.blocks[bi].attn.kv < md.n_states) {
          kv_indexed[size_t(md.blocks[bi].attn.kv)] = true;
        }
      }
      const bool kv_fp8 = (opt_.kv == FLYX_KV_FP8);
      std::vector<size_t> cand_rows;
      for (int si = 0; si < md.n_states; ++si) {
        const auto& st = md.states[si];
        if (st.kind == FLYX_STATE_KV &&
            kv_storage::tier_candidate(st.layers, st.draft != 0, st.window, kv_indexed[size_t(si)], st.head_dim)) {
          cand_rows.push_back(size_t(kv_storage::row_bytes(st.n_kv, st.head_dim, kv_fp8)));
        }
      }
      std::vector<size_t> tier_rows;
      for (size_t rb : cand_rows) {
        int cnt = 0;
        for (size_t o : cand_rows) cnt += (o == rb);
        if (cnt >= 2) tier_rows.push_back(rb);
      }
      sz.device_positions = q_layout.device_positions;
      if (est.kv_mapping_granularity > 0 && !tier_rows.empty()) {
        const bool even_pairs = (q_layout.method == FLYX_KV_STRATA);
        if (q.device_positions_per_cache.empty()) {
          if (sz.device_positions >= 0 && sz.device_positions < q_layout.max_ctx) {
            sz.device_positions = kv_storage::tiered_device_positions(
                sz.device_positions, tier_rows.data(), tier_rows.size(), size_t(est.kv_mapping_granularity),
                even_pairs);
          }
        } else {
          int ord = 0;
          bool any_tiered = false;
          int min_dp = INT32_MAX;
          for (int si = 0; si < md.n_states; ++si) {
            const auto& st = md.states[si];
            if (st.kind != FLYX_STATE_KV || st.draft) continue;
            const int c_ord = ord++;
            if (kv_storage::tier_candidate(st.layers, false, st.window, kv_indexed[size_t(si)], st.head_dim)) {
              const size_t rb = size_t(kv_storage::row_bytes(st.n_kv, st.head_dim, kv_fp8));
              int cnt = 0;
              for (size_t o : cand_rows) cnt += (o == rb);
              if (cnt >= 2 && c_ord < int(q.device_positions_per_cache.size())) {
                any_tiered = true;
                int dp = q.device_positions_per_cache[size_t(c_ord)];
                if (dp >= 0 && dp < q_layout.max_ctx) {
                  dp = kv_storage::tiered_device_positions(dp, &rb, 1, size_t(est.kv_mapping_granularity), even_pairs);
                }
                min_dp = std::min(min_dp, dp);
              }
            }
          }
          if (any_tiered) sz.device_positions = min_dp;
        }
      }
      if (q_layout.method == FLYX_KV_STRATA) {
        const int32_t global_kv = int32_t(tier_rows.size());
        sz.strata_from = std::clamp(q.kv_full_precision_rows, 0, q_layout.max_ctx);
        sz.copies = (sz.strata_from < q_layout.max_ctx) ? global_kv : 0;
      } else if (q_layout.method == FLYX_KV_AUTO) {
        std::optional<int> user_sf;
        for (const char* key : {"strata_from", "kv_full_precision_rows"}) {
          const std::string val = interfaces::backend_opt_get(clean_backend_opts, key);
          if (!val.empty()) {
            char* endp = nullptr;
            const long parsed = std::strtol(val.c_str(), &endp, 10);
            if (endp && *endp == '\0' && parsed >= 0 && parsed <= INT_MAX) user_sf = int(parsed);
          }
        }
        bool strata_unsupported = false;
        for (int bi = 0; bi < md.n_blocks; ++bi) {
          if (md.blocks[bi].kind == FLYX_BLOCK_ATTN && md.blocks[bi].attn.sinks >= 0) {
            strata_unsupported = true;
            break;
          }
        }
        int from = q_layout.max_ctx;
        if (strata_unsupported) {
          from = q_layout.max_ctx;
        } else if (user_sf) {
          from = *user_sf;
        } else if (q.kv_full_precision_rows > 0) {
          from = q.kv_full_precision_rows;
        } else if (q_layout.strata_from == FLYX_STRATA_AT_ZERO) {
          from = 0;
        } else if (opt_.kv_gpu >= 0 && opt_.kv_ram != 0) {
          from = opt_.kv_gpu;
        } else {
          from = sz.device_positions;
        }
        sz.strata_from = std::clamp(from, 0, q_layout.max_ctx);
        sz.copies = (sz.strata_from < q_layout.max_ctx) ? int32_t(tier_rows.size()) : 0;
      } else {
        sz.strata_from = q.kv_full_precision_rows > 0 ? std::min(q.kv_full_precision_rows, q_layout.max_ctx)
                                                       : q_layout.max_ctx;
      }
      obs_c.seq_size = sz;
    } else if (api_->seq_size) {
      flyx_seq_size sz{};
      if (api_->seq_size(nullptr, &q_layout, &sz) == 0) obs_c.seq_size = sz;
    }
    obs_c.qsa_host_memory_class = plan::observed_qsa_host_memory_class(backend_name_ == "cuda", obs_c.seq_size);
    obs_c.has_qsa_pcie_traffic_counted_by = true;
    plan::MemoryTable::QsaPcieTrafficCountedBy prov;
    prov.decode_counted_by = plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula;
    prov.prefill_counted_by = plan::MemoryNeeded::CandidateQuote::BytesCountedBy::backend_formula;
    obs_c.qsa_pcie_traffic_counted_by = prov;
    obs_c.move_bytes = std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
    return obs_c;
  };

  auto rebuild_for_current_model = [&](NewPlannerLoadRequest* target_req, std::string* why) -> bool {
    const plan::MemoryLocation init_loc =
        has_device_budget ? plan::MemoryLocation::pinned_ram : plan::MemoryLocation::pageable_ram;
    std::vector<plan::MemoryEntry> entries;
    const auto* load_tree = unified_manifest_load ? model_->model_tree() : nullptr;
    if (load_tree) {
      interfaces::ManifestRequest request;
      request.kv_fp8 = opt_.kv == FLYX_KV_FP8;
      interfaces::ManifestGenOptions options;
      options.target_weights_only = true;
      const auto weights = model_->generate_tree_manifest(request, options);
      if (!exec::project_load_weights(weights, init_loc, last_layer_meta, max_experts, entries, why)) return false;
      n_layers = int(last_layer_meta.size());
    } else {
      entries = build_descriptor_entries_for_load(*model_, init_loc, opt_.kv == FLYX_KV_FP8, &n_layers, &max_experts,
                                                  &last_layer_meta);
    }
    if (entries.empty()) {
      if (why) *why = fit_refusal_reason("unknown_room", "straight-line load found no target layer to place");
      return false;
    }

    const auto init_live = query_live_available();
    const auto init_inputs = init_live ? init_live->sizing_inputs() : plan::MemoryTable::SizingInputs{};
    const uint64_t eff_sessions = uint64_t(session_limit > 0 ? session_limit : 1);

    const bool unified_skip_track_a =
        !opt_.resource_plan_file.empty() ||
        (!plan::use_new_planner() && model_ && model_->model_tree() != nullptr);
    LoadEstimates estimates;
    plan::QuoteRequest full{};
    full.gpu_layers = n_layers;
    full.gpu_experts_per_layer = max_experts;
    full.layout.max_ctx = target_ctx;
    flyx_load_estimate r0_est{};
    bool have_r0_est = false;
    std::string r0_est_err;
    std::optional<std::vector<plan::MemoryEntry>> source_cells;
    if (api_->estimate_load && init_inputs.device_total) {
      if (const auto& est = estimate_at(full, init_inputs, estimates)) {
        r0_est = est->bill;
        have_r0_est = true;
        if (!unified_skip_track_a) {
          auto host = full;
          host.gpu_layers = 0;
          if (opt_.gpu_experts >= 0) host.gpu_experts_per_layer = std::min(opt_.gpu_experts, max_experts);
          source_cells = dense_host_cells(host, n_layers, init_inputs, estimates);
        }
      } else if (api_->last_error) {
        if (const char* e = api_->last_error(); e && *e) r0_est_err = e;
      }
    }

    // Use the backend's packed total as an opening estimate only. This correction must never change
    // the per-object byte ranges used later for binding or transfer.
    if (have_r0_est && r0_est.weights_bytes > 0) {
      uint64_t raw_entry_sum = 0;
      for (const auto& en : entries) raw_entry_sum = new_planner_sat_add(raw_entry_sum, en.bytes);
      if (r0_est.weights_bytes > raw_entry_sum && raw_entry_sum > 0) {
        const long double scale = (long double)r0_est.weights_bytes / (long double)raw_entry_sum;
        for (auto& en : entries) {
          en.bytes = std::max<uint64_t>(1, uint64_t((long double)en.bytes * scale));
        }
        for (auto& lm : last_layer_meta) {
          if (lm.n_experts > 0) {
            lm.per_expert_bytes = std::max<uint64_t>(1, uint64_t((long double)lm.per_expert_bytes * scale));
          }
          if (load_tree || lm.n_experts == 0) {
            lm.dense_bytes = std::max<uint64_t>(1, uint64_t((long double)lm.dense_bytes * scale));
          }
        }
      }
    }

    std::vector<uint64_t> dense_host_bytes(size_t(n_layers), 0);
    if (source_cells) {
      for (const auto& cell : *source_cells) {
        auto& bytes = dense_host_bytes[size_t(cell.layer)];
        bytes = new_planner_sat_add(bytes, cell.bytes);
      }
    }

    const bool live_startup_probe = !new_planner_speed_injected_ && flyx_backend_has_startup_probe(api_);
    // When a hand/solved resource plan or the unified execution loop is active, decode_layout must be deterministic
    // without Track-A startup disk caches or multi-second startup curve sweeps.
    const bool deterministic_hand_plan_decode = !new_planner_speed_injected_ && unified_skip_track_a;
    if (live_startup_probe && !deterministic_hand_plan_decode) {
      std::error_code ec;
      step4_cache_dir_ = os::strata_profile_dir() + "/plan_cache";
      std::filesystem::create_directories(os::to_path(step4_cache_dir_), ec);
      step4_cache_id_ = exec::StartupCacheIdentity{};
      step4_cache_id_.gpu_name = device_.name;
      step4_cache_id_.mem_total = device_.mem_total;
      step4_cache_id_.sm_major = device_.sm_major;
      step4_cache_id_.sm_minor = device_.sm_minor;
      step4_cache_id_.sm_count = device_.sm_count;
      step4_cache_id_.driver_version = os::gpu_driver_version();
      step4_cache_id_.backend_name = backend_name_;
      step4_cache_id_.backend_build = backend_build_;
      step4_cache_id_.backend_options = clean_backend_opts;
      if (!cold_opt_res.is_exact)
        step4_cache_id_.decode_path = int(cold_opt_res.forced_path.value_or(interfaces::ColdExpertPath::gpu_reads_ram));
      step4_cache_id_.model_id = std::to_string(files_id_) + "|" + clean_backend_opts +
                                 "|ctx=" + std::to_string(target_ctx) +
                                 "|prefill=" + std::to_string(opt_.prefill_chunk);
      std::string did;
      for (int d = 0; d < model_->drafters(); ++d) {
        if (!did.empty()) did += "+";
        did += model_->drafter_name(d);
      }
      step4_cache_id_.drafter_id = did.empty() ? std::string("none") : did;

      const std::string gpu_key = exec::startup_cache_key(step4_cache_id_);
      const std::string model_key = exec::model_startup_cache_key(step4_cache_id_);
      const std::string dist_key = exec::round_distribution_cache_key(step4_cache_id_);
      double cached_ev = 0.0;
      (void)exec::load_startup_measurements(step4_cache_dir_, gpu_key, &new_planner_speed_, &cached_ev);
      (void)exec::load_model_startup_measurements(step4_cache_dir_, model_key, &new_planner_speed_);
      (void)exec::load_round_distribution(step4_cache_dir_, dist_key, &step4_round_dist_);

      // Ensure PCIe H2D/D2H rates are measured before choose_residency (requires no open bm_).
      plan::TimeSource pre_ts(new_planner_speed_, plan::BatchKind::single);
      plan::TimeSource fused_ts(new_planner_speed_, plan::BatchKind::fused_decode);
      if (api_->startup_measure_pcie) {
        double max_exp_b = 4.0 * 1024.0 * 1024.0;
        double max_layer_b = 32.0 * 1024.0 * 1024.0;
        double largest_expert_table = 0;
        for (const auto& lm : last_layer_meta) {
          if (lm.per_expert_bytes > 0) max_exp_b = std::max(max_exp_b, double(lm.per_expert_bytes));
          if (lm.dense_bytes > 0) max_layer_b = std::max(max_layer_b, double(lm.dense_bytes));
          largest_expert_table = std::max(largest_expert_table, double(lm.per_expert_bytes) * lm.n_experts);
        }
        const double high = std::max({max_layer_b * 2.0, 64.0 * 1024.0 * 1024.0, largest_expert_table});
        const double pre_sizes[] = {512.0, 2048.0, 4096.0, 16384.0, max_exp_b, max_layer_b, high};
        for (int dir = 0; dir <= 1; ++dir) {
          for (int pin = 0; pin <= 1; ++pin) {
            plan::MeasurementSeries ms;
            ms.varies = plan::MeasurementSeries::Varies::bytes;
            ms.batch = plan::BatchKind::single;
            ms.device = (dir == 0) ? interfaces::WorkStage::Device::pcie_h2d
                                   : interfaces::WorkStage::Device::pcie_d2h;
            ms.host_memory_class = (pin == 1) ? plan::HostMemoryClass::pinned : plan::HostMemoryClass::pageable;
            for (double sz : pre_sizes) {
              if (pin == 0 && (sz == 512.0 || sz == 2048.0 || sz == 16384.0)) continue;
              if (pre_ts.pcie_transfer_ms(ms.device, ms.host_memory_class, sz).ok &&
                  fused_ts.pcie_transfer_ms(ms.device, ms.host_memory_class, sz).ok) continue;
              flyx_startup_point_result pr{};
              if (api_->startup_measure_pcie(dir, pin, static_cast<uint64_t>(sz), 3, &pr) == 0 && pr.ok &&
                  pr.sample_count >= 3 && pr.min_ms > 0.0 && pr.max_ms >= pr.min_ms) {
                ms.points.push_back(
                    plan::MeasurementSeries::Point{0, 0, 0, sz, pr.min_ms, pr.max_ms, pr.sample_count, sz});
              }
            }
            if (!ms.points.empty()) {
              // The isolated DMA uses the same CUDA copy for either request shape.
              for (const auto batch : {plan::BatchKind::single, plan::BatchKind::fused_decode}) {
                ms.batch = batch;
                if (plan::insert_measurement_series(new_planner_speed_, ms, nullptr))
                  ++new_planner_speed_.version;
              }
            }
          }
        }
      }
    }

    const int backend_max_pre = backend_max_prefill_rows();
    const int cap_rows_pre = backend_max_pre > 0 ? std::min(target_ctx, backend_max_pre) : target_ctx;
    const int pre_align = opt_.prefill_chunk > 0 ? 1 : (has_device_budget ? 16 : 1);
    const int pre_base_rows =
        opt_.prefill_chunk > 0
            ? opt_.prefill_chunk
            : (has_device_budget && std::min(256, std::max(1, cap_rows_pre)) >= pre_align
                   ? (std::min(256, std::max(1, cap_rows_pre)) / pre_align * pre_align)
                   : std::min(256, std::max(1, cap_rows_pre)));
    constexpr uint64_t kPreOpenReturnFence = uint64_t{1} << 20;

    // On the unified manifest path (M3 3-tier single-copy pools), global KV caches are managed by PagedRuntime across
    // VRAM / Pinned / Pageable (and Strata 2-bit indexing) right after phase=2 takes over. When raw global KV at
    // target_ctx exceeds 1/3 of free VRAM (256K-1M), keep legacy pre-open's temporary weight placement from reserving
    // 8-16 GiB of unused legacy device KV so open_layout packs weights onto GPU (avoiding 14+ GiB legacy pinned RAM)
    // and succeeds on try 1.
    uint64_t raw_global_kv_bytes = 0;
    for (const auto& lm : last_layer_meta) {
      if (lm.has_kv && lm.kv_window == 0 && lm.kv_bytes_per_pos > 0) {
        raw_global_kv_bytes = new_planner_sat_add(
            raw_global_kv_bytes,
            new_planner_sat_mul(uint64_t(target_ctx), new_planner_sat_mul(lm.kv_bytes_per_pos, eff_sessions)));
      }
    }
    unified_kv_offloads_global =
        unified_manifest_load && opt_.kv_gpu < 0 && has_device_budget && init_live && init_live->free_vram_known &&
        raw_global_kv_bytes > (init_live->free_vram / 3u);

    // The device bytes a load of this estimate takes before its first request: weights, sessions, the pass width's
    // workspace and the return fence.
    auto estimate_vram_need = [&](const flyx_load_estimate& est) -> uint64_t {
      const uint64_t ws_b =
          !est.session_bytes
              ? est.min_runtime_bytes
              : new_planner_sat_add(est.prefill_fixed_bytes,
                                    new_planner_sat_mul(uint64_t(std::max(1, pre_base_rows)), est.prefill_row_bytes));
      const bool wide_rounds = opt_.speculative && (opt_.lookup || model_->drafters() > 0);
      const int64_t gather = int64_t(wide_rounds ? FLYX_MAX_ROWS : 1) * int64_t(est.gather_row_bytes);
      const int64_t sess_one =
          est.session_bytes
              ? std::max<int64_t>(
                    0, int64_t(est.session_bytes) + int64_t(pre_base_rows - 256) * int64_t(est.session_row_bytes)) +
                    gather
              : 0;
      // The estimate's session keeps its K/V in host memory; the layout this load makes keeps it on the device, each
      // layer its positions (a sliding window's ring: the window and a pass of rows).
      uint64_t kv_dev = 0;
      if (est.session_bytes) {
        for (const auto& lm : last_layer_meta) {
          if (!lm.has_kv || lm.kv_bytes_per_pos == 0) continue;
          if (unified_kv_offloads_global && lm.kv_window == 0) continue;
          const uint64_t positions =
              lm.kv_window > 0 ? std::min<uint64_t>(uint64_t(target_ctx), uint64_t(lm.kv_window) + uint64_t(pre_base_rows))
                               : uint64_t(target_ctx);
          kv_dev = new_planner_sat_add(kv_dev, new_planner_sat_mul(positions, lm.kv_bytes_per_pos));
        }
      }
      const uint64_t extra_sess_dev = std::max(kv_dev, bound_session_overhead);
      const uint64_t sess_b = new_planner_sat_mul(
          new_planner_sat_add(uint64_t(std::max<int64_t>(0, sess_one)), extra_sess_dev), eff_sessions);
      return new_planner_sat_add(new_planner_sat_add(est.weights_bytes, sess_b),
                                 new_planner_sat_add(ws_b, kPreOpenReturnFence));
    };
    auto estimate_fits_vram = [&](const flyx_load_estimate& est, uint64_t free_vram) -> bool {
      if (estimate_vram_need(est) > free_vram) return false;
      if (init_live && init_live->pinned_host_budget && est.offload_pinned_bytes > *init_live->pinned_host_budget) {
        return false;
      }
      if (init_live && init_live->pageable_host_budget &&
          est.offload_pageable_bytes > *init_live->pageable_host_budget) {
        return false;
      }
      return true;
    };

    // A backend that cannot place dense layers (the CUDA backend's layer ring skips REL_ATTN models such as
    // Inkling-2) sizes gpu_layers = 0 exactly as gpu_layers = n_layers: quoting fewer layers would open all of
    // them and fail the post-open check (opened gpu_layers=48 != quoted 26).  Offer whole-layer placement
    // only where the backend's own load estimate says it changes the weights it holds on the device.
    bool dense_layers_placeable = true;
    if (have_r0_est && has_device_budget && n_layers > 1) {
      auto no_layers = full;
      no_layers.gpu_layers = 0;
      if (const auto& e0 = estimate_at(no_layers, init_inputs, estimates))
        dense_layers_placeable = e0->bill.weights_bytes != r0_est.weights_bytes;
    }
    // The leading layers this load keeps on the device for their adapters: the backend carves adapters into one
    // allocation and pins the blocks holding them, refusing a load that puts such a layer off the device.  0: none
    // (no adapter, or no dense layer placement, where every layer stays anyway).
    const int adapter_floor = dense_layers_placeable ? exec::adapter_resident_floor(model_->desc(), n_layers) : 0;
    const auto with_adapter_floor = [adapter_floor, n_layers](int layers) {
      return std::min(n_layers, std::max(layers, adapter_floor));
    };
    if (opt_.gpu_layers >= 0 && opt_.gpu_layers < adapter_floor) {
      const auto reason = fit_refusal_reason("placement", "--gpu-layers " + std::to_string(opt_.gpu_layers) +
          " would stream adapter weights that need at least " + std::to_string(adapter_floor) +
          " leading layers on the device");
      emit_trace_refusal(reason);
      if (err) *err = reason;
      return false;
    }

    // On the unified manifest path, set_resource_plan(phase=2) immediately replaces open_layout's legacy weight
    // placement with PagedWeights sized to live prefill_budgets(). For models spilling VRAM, keep a pre-open margin
    // covering post-bind head copies (~144 MiB), drafter/round graphs (~187 MiB), and Windows WDDM reserve delta
    // (~292 MiB) so open_layout succeeds on try 1 with zero double-reload (requoting admission) and zero runtime VRAM waste.
    uint64_t open_fit_vram = (has_device_budget && init_live && init_live->free_vram_known) ? init_live->free_vram : 0;
    if (unified_manifest_load && have_r0_est && open_fit_vram > 0 && r0_est.weights_bytes > open_fit_vram &&
        bound_weight_overhead == 0 && bound_session_overhead == 0) {
      constexpr uint64_t kRawOpenMargin = 768ull << 20;
      const uint64_t margin = std::min(kRawOpenMargin, open_fit_vram / 8u);
      open_fit_vram -= margin;
    }

    {
      plan::PlanFacts res_facts;
      res_facts.speed_table = new_planner_speed_;
      res_facts.price_unmeasured_transfers_by_bytes = deterministic_hand_plan_decode;
      // ABI 90 describes an opened model. Admission instead uses the backend's load quotes.
      res_facts.abilities.place_whole_layer_at_load = have_r0_est && has_device_budget;
      res_facts.abilities.per_layer_expert_counts_at_load = exact_load;
      res_facts.abilities.dense_prefix_only_at_load = has_device_budget;
      res_facts.memory.max_ctx = target_ctx;
      res_facts.memory.kv_chunk_positions = std::max(1, std::min(target_ctx, std::max(64, target_ctx / 8)));
      res_facts.memory.committed_sessions = int(eff_sessions);
      res_facts.memory.decode_draft_cap_rows =
          plan::expected_round_rows(*model_, opt_.speculative, opt_.width, opt_.adaptive);
      if (opt_.gpu_layers >= 0) {
        res_facts.forced_resident_layers = with_adapter_floor(std::min(opt_.gpu_layers, n_layers));
      } else if (!dense_layers_placeable) {
        res_facts.forced_resident_layers = n_layers;  // the backend opens every dense layer on the device
      }
      res_facts.min_resident_layers = adapter_floor;
      if (has_device_budget && opt_.gpu_layers < 0 && max_experts > 0 && init_live && init_live->free_vram_known) {
        plan::QuoteRequest dense_only = full;
        dense_only.gpu_layers = n_layers;
        dense_only.gpu_experts_per_layer = 0;
        if (const auto& dest = estimate_at(dense_only, init_inputs, estimates)) {
          if (estimate_fits_vram(dest->bill, init_live->free_vram)) {
            res_facts.forced_resident_layers = n_layers;
          }
        }
      }
      for (const auto& de : step4_round_dist_.entries) {
        if (de.round_width > 0 && de.rounds > 0) {
          const uint64_t avg_acc =
              std::max<uint64_t>(1, uint64_t(std::llround(double(de.accepted_tokens) / double(de.rounds))));
          res_facts.decode_round_mix.push_back(
              plan::DecodeRoundMixEntry{de.round_width, de.rounds, avg_acc * de.rounds});
        }
      }
      res_facts.memory.vram_budget_bytes = open_fit_vram;
      uint64_t total_kv_bytes = 0;
      for (const auto& lm : last_layer_meta) {
        if (lm.has_kv && lm.kv_bytes_per_pos > 0) {
          total_kv_bytes = new_planner_sat_add(
              total_kv_bytes,
              new_planner_sat_mul(uint64_t(target_ctx), new_planner_sat_mul(lm.kv_bytes_per_pos, eff_sessions)));
        }
      }
      if (have_r0_est) {
        // Drafter weights are outside the target layer list. Drafter session and
        // scratch are in the backend's session and workspace quotes.
        res_facts.memory.fixed_scratch_bytes = r0_est.draft_weights_bytes;
        const uint64_t ws_pre = new_planner_sat_add(
            r0_est.prefill_fixed_bytes,
            new_planner_sat_mul(uint64_t(std::max(1, res_facts.memory.decode_draft_cap_rows)),
                                r0_est.prefill_row_bytes));
        const uint64_t ws_val = std::max(r0_est.min_runtime_bytes, ws_pre);
        res_facts.memory.workspaces.push_back(
            plan::WorkspaceSize{res_facts.memory.decode_draft_cap_rows, interfaces::PrefillOrder::pass_by_pass, ws_val});
        if (!api_->layer_residency && opt_.prefill_chunk > 0 && opt_.prefill_chunk != res_facts.memory.decode_draft_cap_rows) {
          const uint64_t ws_wide = std::max(r0_est.min_runtime_bytes,
              new_planner_sat_add(r0_est.prefill_fixed_bytes,
                                  new_planner_sat_mul(uint64_t(opt_.prefill_chunk), r0_est.prefill_row_bytes)));
          res_facts.memory.workspaces.push_back(
              plan::WorkspaceSize{opt_.prefill_chunk, interfaces::PrefillOrder::pass_by_pass, ws_wide});
        }
        const uint64_t total_sess = new_planner_sat_mul(
            new_planner_sat_add(r0_est.session_bytes, bound_session_overhead), eff_sessions);
        res_facts.memory.committed_state_bytes = total_sess > total_kv_bytes ? total_sess - total_kv_bytes : 0;
      }
      // Movable layouts acquire request workspace after releasing weights. The
      // steady decode layout only reserves its own workspace and session state.
      res_facts.memory.reserve_pass_rows = !api_->layer_residency ? std::max(0, opt_.prefill_chunk) : 0;
      res_facts.memory.layers.resize(size_t(n_layers));
      // What an exact split may hold per layer.  A mapped split is accepted only at expert counts that end on a page
      // (the backend refuses the others), so each layer's items move in the smallest accepted count; the backend's
      // own estimate says which.  Layers reading one expert table (a looped model's visits) share its residency.
      std::vector<int> expert_groups;
      if (exact_load && has_device_budget && max_experts > 0) {
        if (load_tree) {
          for (const auto& lm : last_layer_meta) expert_groups.push_back(lm.expert_owner);
        } else {
          expert_groups = new_planner_expert_layer_groups(model_->desc(), n_layers);
        }
      }
      std::map<std::pair<int, uint64_t>, int> quantum_by_shape;
      auto expert_quantum = [&](int l) -> int {
        const auto& src = last_layer_meta[size_t(l)];
        if (expert_groups.empty() || src.n_experts <= 1 || !have_r0_est) {
          log::info("flyx: expert move quantum 1 for layer %d (groups %zu, experts %d, r0 estimate %d)", l,
                    expert_groups.size(), src.n_experts, int(have_r0_est));
          return 1;
        }
        const auto [it, fresh] = quantum_by_shape.try_emplace({src.n_experts, src.per_expert_bytes}, src.n_experts);
        if (!fresh) return it->second;
        for (int c = 1; c < src.n_experts; ++c) {
          plan::QuoteRequest trial_q = full;
          trial_q.gpu_experts_per_layer = max_experts;
          trial_q.layer_residency.resize(size_t(n_layers));
          for (int ll = 0; ll < n_layers; ++ll) {
            trial_q.layer_residency[size_t(ll)].dense_on_device = ll < full.gpu_layers;
            trial_q.layer_residency[size_t(ll)].kv_device_positions = target_ctx;
            trial_q.layer_residency[size_t(ll)].resident_experts =
                expert_groups[size_t(ll)] >= 0 && expert_groups[size_t(ll)] == expert_groups[size_t(l)]
                    ? std::min(last_layer_meta[size_t(ll)].n_experts, c)
                    : last_layer_meta[size_t(ll)].n_experts;
          }
          if (estimate_at(trial_q, init_inputs, estimates)) {
            it->second = c;
            break;
          }
        }
        log::info("flyx: expert move quantum for %d experts of %llu bytes: %d (r0 estimate %d, groups %zu)",
                  src.n_experts, (unsigned long long)src.per_expert_bytes, it->second, int(have_r0_est),
                  expert_groups.size());
        return it->second;
      };
      for (int l = 0; l < n_layers; ++l) {
        auto& lm_dst = res_facts.memory.layers[size_t(l)];
        lm_dst.kind = interfaces::LayerKind::transformer;
        lm_dst.layer_index = l;
        if (l < int(last_layer_meta.size())) {
          const auto& src = last_layer_meta[size_t(l)];
          lm_dst.experts = src.n_experts;
          lm_dst.top_k = std::max(1, src.top_k);
          lm_dst.one_expert_bytes = src.per_expert_bytes;
          lm_dst.has_kv = src.has_kv;
          lm_dst.kv_bytes_per_pos = src.kv_bytes_per_pos;
          lm_dst.sliding_window = src.kv_window;
          lm_dst.qsa_sparse_positions = src.kv_token_budget;
          if (src.n_experts > 0) {
            lm_dst.expert_move_granularity = expert_quantum(l);
            last_layer_meta[size_t(l)].expert_quantum = lm_dst.expert_move_granularity;
            if (!expert_groups.empty() && expert_groups[size_t(l)] >= 0 && expert_groups[size_t(l)] != l)
              lm_dst.shared_residency_layer = expert_groups[size_t(l)];
          }
        }
        uint64_t db = dense_host_bytes[size_t(l)];
        if (!db && load_tree) db = last_layer_meta[size_t(l)].dense_bytes;
        if (db == 0) {
          for (const auto& en : entries) {
            if (en.drafter_id < 0 && en.layer == l && en.kind == plan::MemoryEntry::Kind::whole_layer) {
              db = new_planner_sat_add(db, en.bytes);
            }
          }
        }
        if (db > 0) {
          const int expert_cap = (opt_.gpu_experts >= 0) ? std::min(opt_.gpu_experts, max_experts) : max_experts;
          const auto counts = layer_experts(expert_cap, {});
          const auto k0 = std::make_tuple(l, expert_cap, int(full.cold_path), int(full.order), counts);
          const auto k1 = std::make_tuple(l + 1, expert_cap, int(full.cold_path), int(full.order), counts);
          if (const auto it0 = estimates.find(k0), it1 = estimates.find(k1);
              it0 != estimates.end() && it1 != estimates.end() && it0->second && it1->second) {
            const auto& without = it0->second->bill;
            const auto& with = it1->second->bill;
            if (with.weights_bytes > without.weights_bytes) db = with.weights_bytes - without.weights_bytes;
          }
        }
        if (opt_.verbose && (l == 0 || l == 1 || l == 24)) {
          log::info("flyx: layer %d dense bytes: cells %llu, final %llu, meta %llu, experts %d x %llu", l,
                    (unsigned long long)dense_host_bytes[size_t(l)], (unsigned long long)db,
                    (unsigned long long)last_layer_meta[size_t(l)].dense_bytes, last_layer_meta[size_t(l)].n_experts,
                    (unsigned long long)last_layer_meta[size_t(l)].per_expert_bytes);
        }
        lm_dst.dense_bytes = db;
      }
      if (opt_.gpu_experts >= 0) {
        const int cap = std::min(opt_.gpu_experts, max_experts);
        for (auto& lm_dst : res_facts.memory.layers) {
          lm_dst.experts = std::min(lm_dst.experts, cap);
        }
      }
      if (opt_.verbose) {
        uint64_t dense_sum = 0, dense_owner_sum = 0, expert_bytes = 0; int owners = 0;
        for (size_t l = 0; l < res_facts.memory.layers.size(); ++l) {
          const auto& lm = res_facts.memory.layers[l];
          dense_sum += lm.dense_bytes;
          if (lm.shared_residency_layer < 0) { dense_owner_sum += lm.dense_bytes; ++owners; expert_bytes += uint64_t(lm.experts) * lm.one_expert_bytes; }
        }
        log::info("flyx: chooser facts: dense bytes %llu MB over %zu layers (%llu MB over %d owners), experts %llu MB over owners, forced layers %d, budget %llu MB, reserve rows %d",
                  (unsigned long long)(dense_sum >> 20), res_facts.memory.layers.size(), (unsigned long long)(dense_owner_sum >> 20), owners,
                  (unsigned long long)(expert_bytes >> 20), res_facts.forced_resident_layers,
                  (unsigned long long)(res_facts.memory.vram_budget_bytes >> 20), res_facts.memory.reserve_pass_rows);
      }
      last_decode_residency = plan::decode_layout(res_facts, &last_decode_report);
      if (opt_.verbose && last_decode_report.ok) {
        int lo = 1 << 30, hi = 0, sum = 0;
        for (const auto& r : last_decode_residency) { lo = std::min(lo, r.resident_experts); hi = std::max(hi, r.resident_experts); sum += r.resident_experts; }
        log::info("flyx: decode layout: experts %d..%d (sum %d), weights %llu MB, KV %llu MB, reserved workspace %llu MB + state %llu MB of %llu MB",
                  lo, hi, sum, (unsigned long long)(last_decode_report.resident_weight_bytes >> 20),
                  (unsigned long long)(last_decode_report.resident_kv_bytes >> 20),
                  (unsigned long long)(last_decode_report.reserved_workspace_bytes >> 20),
                  (unsigned long long)(last_decode_report.reserved_fixed_state_bytes >> 20),
                  (unsigned long long)(last_decode_report.vram_budget_bytes >> 20));
      }
      if (opt_.verbose && !last_decode_report.ok) {
        log::info("flyx: decode layout refused: %s%s%s", last_decode_report.refusal_reason.c_str(),
                  last_decode_report.missing_scope.empty() ? "" : " (unmeasured ",
                  last_decode_report.missing_scope.empty() ? "" : (last_decode_report.missing_scope + ")").c_str());
      }
      last_decode_facts = std::move(res_facts);
    }

    plan::MemoryTable::CandidatesToQuote opts;
    int r0_gpu_layers =
        has_device_budget ? (opt_.gpu_layers >= 0 ? with_adapter_floor(std::min(opt_.gpu_layers, n_layers)) : n_layers)
                          : 0;
    int r0_gpu_experts =
        has_device_budget ? (opt_.gpu_experts >= 0 ? std::min(opt_.gpu_experts, max_experts) : max_experts) : 0;
    std::vector<plan::LayerResidency> r0_layers;
    std::vector<int32_t> r0_kv_dev_pos;
    std::vector<int32_t> r0_kv_copy_host;
    if (has_device_budget) {
      const int full_layers = opt_.gpu_layers >= 0 ? with_adapter_floor(std::min(opt_.gpu_layers, n_layers)) : n_layers;
      opts.gpu_layers = {full_layers};
      if (opt_.gpu_layers < 0 && last_decode_report.ok && !last_decode_residency.empty()) {
        r0_gpu_layers = with_adapter_floor(int(std::count_if(last_decode_residency.begin(), last_decode_residency.end(),
                                                             [](const auto& layer) { return layer.dense_on_device; })));
        opts.gpu_layers = {r0_gpu_layers};
      } else if (opt_.gpu_layers < 0 && !last_decode_report.ok && have_r0_est && init_live &&
                 init_live->free_vram_known && r0_est.weights_bytes > init_live->free_vram && full_layers > 1 &&
                 dense_layers_placeable) {
        const int est_fit = int(std::min<uint64_t>(
            uint64_t(full_layers - 1),
            (init_live->free_vram * uint64_t(full_layers)) / std::max<uint64_t>(1, r0_est.weights_bytes)));
        opts.gpu_layers.push_back(with_adapter_floor(std::max(0, est_fit)));
      }
      const int full_experts = opt_.gpu_experts >= 0 ? std::min(opt_.gpu_experts, max_experts) : max_experts;
      opts.gpu_experts = {full_experts};
      bool use_chooser_per_layer_experts = false;
      if (opt_.gpu_experts < 0 && max_experts > 0 && last_decode_report.ok && !last_decode_residency.empty()) {
        r0_gpu_experts = 0;
        for (const auto& layer : last_decode_residency)
          r0_gpu_experts = std::max(r0_gpu_experts, layer.resident_experts);
        opts.gpu_experts = {r0_gpu_experts};
        use_chooser_per_layer_experts = true;
      }
      if (has_device_budget && opt_.gpu_experts < 0 && max_experts > 0 && init_live && init_live->free_vram_known &&
          api_->estimate_load && init_inputs.device_total) {
        auto verify_split_fits = [&](int gl, int cap, const std::vector<plan::LayerResidency>& lr) -> bool {
          plan::QuoteRequest check_q = full;
          check_q.gpu_layers = gl;
          check_q.gpu_experts_per_layer = cap;
          check_q.layer_residency = lr;
          const auto& est_opt = estimate_at(check_q, init_inputs, estimates);
          return est_opt.has_value() && estimate_fits_vram(est_opt->bill, open_fit_vram);
        };
        std::vector<plan::LayerResidency> cand_lr;
        cand_lr.resize(size_t(n_layers));
        for (int l = 0; l < n_layers; ++l) {
          cand_lr[size_t(l)].dense_on_device = l < r0_gpu_layers;
          cand_lr[size_t(l)].resident_experts =
              use_chooser_per_layer_experts && l < int(last_decode_residency.size())
                  ? last_decode_residency[size_t(l)].resident_experts
                  : std::min(last_layer_meta[size_t(l)].n_experts, r0_gpu_experts);
          cand_lr[size_t(l)].kv_device_positions =
              (unified_kv_offloads_global && last_layer_meta[size_t(l)].kv_window == 0) ? 0 : target_ctx;
        }
        bool split_fits = verify_split_fits(r0_gpu_layers, r0_gpu_experts, cand_lr);
        if (!split_fits && use_chooser_per_layer_experts && last_decode_report.ok) {
          // The chooser sizes the layers' own bytes; the backend's bill also holds what no layer owns (the embedding
          // and head, the mapped pages' rounding).  Ask again with the budget lowered by the bill's shortfall until
          // the backend's own estimate fits, so the layout is the chooser's per-layer one, never a uniform fallback.
          plan::PlanFacts retry_facts = last_decode_facts;
          for (int round = 0; round < 6 && !split_fits; ++round) {
            plan::QuoteRequest rq = full;
            rq.gpu_layers = r0_gpu_layers;
            rq.gpu_experts_per_layer = r0_gpu_experts;
            rq.layer_residency = cand_lr;
            const auto& re = estimate_at(rq, init_inputs, estimates);
            if (!re) break;
            const uint64_t need = estimate_vram_need(re->bill);
            if (need <= open_fit_vram) break;  // short of host room, not of device room: nothing to lower
            const uint64_t cut = need - open_fit_vram + (uint64_t{16} << 20);
            if (retry_facts.memory.vram_budget_bytes <= cut) break;
            retry_facts.memory.vram_budget_bytes -= cut;
            plan::DecodeLayoutReport retry_report;
            const auto retry = plan::decode_layout(retry_facts, &retry_report);
            if (!retry_report.ok || retry.size() != cand_lr.size()) break;
            last_decode_residency = retry;
            last_decode_report = retry_report;
            r0_gpu_experts = 0;
            for (size_t l = 0; l < cand_lr.size(); ++l) {
              cand_lr[size_t(l)].resident_experts = retry[l].resident_experts;
              r0_gpu_experts = std::max(r0_gpu_experts, retry[l].resident_experts);
            }
            opts.gpu_experts = {r0_gpu_experts};
            split_fits = verify_split_fits(r0_gpu_layers, r0_gpu_experts, cand_lr);
            if (opt_.verbose) {
              log::info("flyx: chooser re-asked with budget %llu MB (cut %llu MB): %s",
                        (unsigned long long)(retry_facts.memory.vram_budget_bytes >> 20),
                        (unsigned long long)(cut >> 20), split_fits ? "fits" : "does not fit");
              plan::QuoteRequest dq = full;
              dq.gpu_layers = r0_gpu_layers;
              dq.gpu_experts_per_layer = r0_gpu_experts;
              dq.layer_residency = cand_lr;
              if (const auto& de = estimate_at(dq, init_inputs, estimates))
                log::info("flyx:   estimate: weights %llu MB, min runtime %llu MB, session %llu MB (+%llu B/row), prefill fixed %llu MB + %llu B/row, gather %llu B/row, pre rows %d, free %llu MB",
                          (unsigned long long)(de->bill.weights_bytes >> 20), (unsigned long long)(de->bill.min_runtime_bytes >> 20),
                          (unsigned long long)(de->bill.session_bytes >> 20), (unsigned long long)de->bill.session_row_bytes,
                          (unsigned long long)(de->bill.prefill_fixed_bytes >> 20), (unsigned long long)de->bill.prefill_row_bytes,
                          (unsigned long long)de->bill.gather_row_bytes, pre_base_rows,
                          (unsigned long long)(init_live->free_vram >> 20));
            }
          }
        }
        if (!split_fits) {
          if (opt_.verbose) {
            plan::QuoteRequest dq = full;
            dq.gpu_layers = r0_gpu_layers;
            dq.gpu_experts_per_layer = r0_gpu_experts;
            dq.layer_residency = cand_lr;
            const auto& de = estimate_at(dq, init_inputs, estimates);
            int lo = 1 << 30, hi = 0;
            for (const auto& r : cand_lr) { lo = std::min(lo, r.resident_experts); hi = std::max(hi, r.resident_experts); }
            log::info("flyx: chooser split (decode layout %s, experts %d..%d per layer) %s; free %llu MB",
                      last_decode_report.ok ? "ok" : last_decode_report.refusal_reason.c_str(), lo, hi,
                      !de ? "refused by the backend estimate (see below)"
                          : estimate_fits_vram(de->bill, init_live->free_vram) ? "fits" : "does not fit",
                      (unsigned long long)(init_live->free_vram >> 20));
            if (!de && api_->last_error) log::info("flyx:   backend: %s", api_->last_error());
            if (de) log::info("flyx:   weights %llu MB, pinned %llu MB, workspace row bytes %llu, fixed %llu MB, session %llu MB",
                      (unsigned long long)(de->bill.weights_bytes >> 20), (unsigned long long)(de->bill.offload_pinned_bytes >> 20),
                      (unsigned long long)de->bill.prefill_row_bytes, (unsigned long long)(de->bill.prefill_fixed_bytes >> 20),
                      (unsigned long long)(de->bill.session_bytes >> 20));
            if (de && init_live)
              log::info("flyx:   host room: pinned budget %lld MB, pageable budget %lld MB, total %lld MB; the layout needs pinned %llu MB, pageable %llu MB",
                        init_live->pinned_host_budget ? (long long)(*init_live->pinned_host_budget >> 20) : -1LL,
                        init_live->pageable_host_budget ? (long long)(*init_live->pageable_host_budget >> 20) : -1LL,
                        init_live->total_host_budget ? (long long)(*init_live->total_host_budget >> 20) : -1LL,
                        (unsigned long long)(de->bill.offload_pinned_bytes >> 20),
                        (unsigned long long)(de->bill.offload_pageable_bytes >> 20));
          }
          use_chooser_per_layer_experts = false;
          int upper = max_experts;
          uint64_t dense_w_dbg = 0;
          std::string lightest_layout_text;  // what the layout with no resident expert needs, for a refusal
          plan::QuoteRequest dense_q = full;
          dense_q.gpu_layers = r0_gpu_layers;
          dense_q.gpu_experts_per_layer = 0;
          if (have_r0_est) {
            if (const auto& dest = estimate_at(dense_q, init_inputs, estimates)) {
              const uint64_t dense_w = dest->bill.weights_bytes;
              dense_w_dbg = dense_w;
              const uint64_t full_w = r0_est.weights_bytes;
              const uint64_t ws_b =
                  !dest->bill.session_bytes
                      ? dest->bill.min_runtime_bytes
                      : new_planner_sat_add(
                            dest->bill.prefill_fixed_bytes,
                            new_planner_sat_mul(uint64_t(std::max(1, pre_base_rows)), dest->bill.prefill_row_bytes));
              const uint64_t base_need = estimate_vram_need(dest->bill);
              lightest_layout_text =
                  "; the layout with no resident expert needs " + std::to_string(estimate_vram_need(dest->bill) >> 20) +
                  " MB (weights " + std::to_string(dense_w >> 20) + " + sessions with their device K/V " +
                  std::to_string((estimate_vram_need(dest->bill) - dense_w - ws_b - kPreOpenReturnFence) >> 20) +
                  " + workspace " + std::to_string(ws_b >> 20) + " + return fence " +
                  std::to_string(kPreOpenReturnFence >> 20) + ")";
              if (init_live->free_vram <= base_need) {
                upper = 0;
              } else if (full_w > dense_w && max_experts > 0) {
                const uint64_t avail_for_exp = init_live->free_vram - base_need;
                const uint64_t total_exp_w = full_w - dense_w;
                const uint64_t est_e = (avail_for_exp * uint64_t(max_experts)) / std::max<uint64_t>(1, total_exp_w);
                upper = std::clamp(int(est_e) + 8, 0, max_experts);
              }
            }
          }
          int fitted = 0;
          bool uniform_fits = false;
          for (int e = upper; e >= 0; --e) {
            if (verify_split_fits(r0_gpu_layers, e, {})) {
              fitted = e;
              uniform_fits = true;
              break;
            }
          }
          if (!uniform_fits && opt_.prefill_chunk > 0) {
            // A pass width the user asked for has to be loadable: say why no split is, never leave a quote missing.
            if (why) {
              const std::string backend_suffix = r0_est_err.empty() ? std::string() : (": " + r0_est_err);
              *why = fit_refusal_reason(
                  "unknown_room", "no expert split the backend accepts leaves room for " +
                                      std::to_string(opt_.prefill_chunk) + "-row passes (workspace " +
                                      std::to_string((r0_est.prefill_fixed_bytes +
                                                      uint64_t(opt_.prefill_chunk) * r0_est.prefill_row_bytes) >> 20) +
                                      " MB of " + std::to_string(init_live->free_vram >> 20) + " MB free" +
                                      lightest_layout_text + ")" + backend_suffix);
            }
            return false;
          }
          r0_gpu_experts = fitted;
          if (opt_.verbose) {
            log::info("flyx: pre-open split for %d-row passes: %d of %d experts fit (upper %d, free %llu MB, weights %llu MB with all, dense %llu MB, fixed %llu MB + %llu B/row)",
                      pre_base_rows, fitted, max_experts, upper, (unsigned long long)(init_live->free_vram >> 20),
                      (unsigned long long)(r0_est.weights_bytes >> 20), (unsigned long long)(dense_w_dbg >> 20),
                      (unsigned long long)(r0_est.prefill_fixed_bytes >> 20), (unsigned long long)r0_est.prefill_row_bytes);
          }
          opts.gpu_experts = {fitted};
        }
      }
      r0_layers.resize(size_t(n_layers));
      for (int l = 0; l < n_layers; ++l) {
        const bool have_r0_l = last_decode_report.ok && l < int(last_decode_residency.size());
        r0_layers[size_t(l)].dense_on_device = l < r0_gpu_layers;
        r0_layers[size_t(l)].resident_experts = use_chooser_per_layer_experts && have_r0_l
                                                 ? last_decode_residency[size_t(l)].resident_experts
                                                 : std::min(last_layer_meta[size_t(l)].n_experts, r0_gpu_experts);
        const int kv_pos =
            !last_layer_meta[size_t(l)].has_kv
                ? 0
                : (last_layer_meta[size_t(l)].kv_window > 0
                       ? target_ctx
                       : (unified_kv_offloads_global
                              ? 0
                              : (opt_.kv_gpu >= 0 ? std::min(target_ctx, opt_.kv_gpu)
                                                  : (have_r0_l
                                                         ? std::clamp(last_decode_residency[size_t(l)].kv_device_positions, 0,
                                                                      target_ctx)
                                                         : target_ctx))));
        r0_layers[size_t(l)].kv_device_positions = kv_pos;
        if (last_layer_meta[size_t(l)].has_kv && have_r0_l && opt_.kv_gpu < 0) {
          r0_kv_dev_pos.push_back(kv_pos);
          const int copy_host_l = (tiers.method == FLYX_KV_READ_ALL || kv_pos >= target_ctx)
                                      ? 0
                                      : (opt_.kv_copy_gpu >= 0
                                             ? (int(r0_kv_copy_host.size()) < opt_.kv_copy_gpu ? 0 : 1)
                                             : 0);
          r0_kv_copy_host.push_back(copy_host_l);
        }
      }
    } else {
      opts.gpu_layers = {0};
      opts.gpu_experts = {0};
      r0_layers.assign(size_t(n_layers), plan::LayerResidency{false, 0, target_ctx});
    }

    const int backend_max = backend_max_prefill_rows();
    const int cap_rows = backend_max > 0 ? std::min(target_ctx, backend_max) : target_ctx;
    if (opt_.prefill_chunk > 0) {
      // No width refusal here: this fit runs before any model is opened, so the abilities that name
      // the real limit are not available yet. A user width past the launch limit is refused at load
      // against the opened model's abilities (lower_plans_explicit / build_and_calibrate_plans);
      // the planner's legal-width rule bounds it meanwhile. backend_max (the grid ceiling) only
      // sizes automatic widths above.
      const int eff_align = std::max(1, bound_prefill_align);
      const int aligned_chunk = std::max(eff_align, opt_.prefill_chunk / eff_align * eff_align);
      opts.base_rows = aligned_chunk;
      opts.align_rows = eff_align;
      opts.max_rows = aligned_chunk;
    } else {
      opts.align_rows = std::max(has_device_budget ? 16 : 1, bound_prefill_align);
      const int raw_base = std::min(256, std::max(1, cap_rows));
      opts.base_rows = has_device_budget && raw_base >= opts.align_rows
                           ? (raw_base / opts.align_rows * opts.align_rows)
                           : raw_base;
      opts.max_rows = std::max(opts.base_rows, cap_rows);
    }
    opts.orders = {interfaces::PrefillOrder::pass_by_pass};
    interfaces::ColdExpertPath quoted_cold_path =
        cold_opt_res.forced_path.value_or(interfaces::ColdExpertPath::gpu_reads_ram);
    if (has_device_budget && max_experts > 0 && quoted_cold_path != interfaces::ColdExpertPath::gpu_reads_ram) {
      // When every MoE layer opens all-resident with no active cold path (e.g. expert_path=cpu on a small or
      // LoRA-adapted model where all experts fit / stay resident), opened_placement() reports the default
      // FLYX_OBSERVED_COLD_GPU_READS_RAM rather than a cold path; align the pre-open quote to match.
      bool all_experts_resident = !r0_layers.empty();
      for (int l = 0; l < n_layers && all_experts_resident; ++l) {
        if (last_layer_meta[size_t(l)].n_experts > 0 &&
            r0_layers[size_t(l)].resident_experts < last_layer_meta[size_t(l)].n_experts) {
          all_experts_resident = false;
        }
      }
      if (all_experts_resident && (!have_r0_est || r0_est.cold_path == 0)) {
        quoted_cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
      }
    }
    opts.paths = {quoted_cold_path};
    target_req->defer_pricing_until_post_open = live_startup_probe;
    int initial_kv_rows = tiers.method == FLYX_KV_READ_ALL ? target_ctx : 0;
    if (tiers.method == FLYX_KV_AUTO) {
      for (const char* key : {"strata_from", "kv_full_precision_rows"}) {
        const std::string val = interfaces::backend_opt_get(clean_backend_opts, key);
        if (!val.empty()) {
          char* endp = nullptr;
          const long parsed = std::strtol(val.c_str(), &endp, 10);
          if (endp && *endp == '\0' && parsed >= 0 && parsed <= INT_MAX)
            initial_kv_rows = std::clamp(int(parsed), 0, target_ctx);
        }
      }
    }
    opts.kv_rows = {initial_kv_rows};
    opts.committed_sessions = session_limit > 0 ? session_limit : 1;
    opts.pre_open = has_device_budget;
    if (has_device_budget) opts.return_bytes = uint64_t{1} << 20;
    opts.device_positions_per_cache = r0_kv_dev_pos;
    opts.copy_host_per_cache = r0_kv_copy_host;

    flyx_seq_layout layout{};
    layout.max_ctx = target_ctx;
    if (!r0_kv_dev_pos.empty()) {
      layout.device_positions = *std::min_element(r0_kv_dev_pos.begin(), r0_kv_dev_pos.end());
    } else {
      layout.device_positions = opt_.kv_gpu >= 0 ? std::min(target_ctx, opt_.kv_gpu) : target_ctx;
    }
    layout.method = tiers.method;
    layout.method_arg = tiers.method_arg;
    {
      int tiered_kv_caches = 0;
      const flyx_model_desc& md = model_->desc();
      std::vector<bool> kv_indexed(size_t(std::max(0, md.n_states)), false);
      for (int bi = 0; bi < md.n_blocks; ++bi) {
        if (md.blocks[bi].kind == FLYX_BLOCK_ATTN && md.blocks[bi].attn.has_indexer &&
            md.blocks[bi].attn.kv >= 0 && md.blocks[bi].attn.kv < md.n_states) {
          kv_indexed[size_t(md.blocks[bi].attn.kv)] = true;
        }
      }
      const bool kv_fp8 = (opt_.kv == FLYX_KV_FP8);
      std::vector<size_t> cand_rows;
      for (int si = 0; si < md.n_states; ++si) {
        const auto& st = md.states[si];
        if (st.kind == FLYX_STATE_KV &&
            kv_storage::tier_candidate(st.layers, st.draft != 0, st.window, kv_indexed[size_t(si)], st.head_dim)) {
          cand_rows.push_back(size_t(kv_storage::row_bytes(st.n_kv, st.head_dim, kv_fp8)));
        }
      }
      for (size_t rb : cand_rows) {
        int cnt = 0;
        for (size_t o : cand_rows) cnt += (o == rb);
        if (cnt >= 2) ++tiered_kv_caches;
      }
      layout.copy_host = opt_.kv_copy_gpu >= 0 ? std::max(0, tiered_kv_caches - opt_.kv_copy_gpu) : 0;
    }
    layout.strata_from = initial_kv_rows;

    plan::MemoryTable::ObservedSizing observed;
    observed.weight_buffer_slots = std::optional<int>(has_device_budget ? 2 : 1);
    auto candidate_request = [has_device_budget, n_layers, r0_layers, r0_gpu_experts, layout,
                              layer_meta = last_layer_meta](plan::QuoteRequest q) {
      q.layer_residency.resize(size_t(n_layers));
      for (int l = 0; l < n_layers; ++l) {
        const bool is_moe = layer_meta[size_t(l)].n_experts > 0;
        q.layer_residency[size_t(l)].dense_on_device = has_device_budget && (l < q.gpu_layers);
        q.layer_residency[size_t(l)].resident_experts =
            (has_device_budget && is_moe)
                ? (q.gpu_experts_per_layer == r0_gpu_experts ? r0_layers[size_t(l)].resident_experts
                                                             : std::min(layer_meta[size_t(l)].n_experts,
                                                                        q.gpu_experts_per_layer))
                : 0;
        q.layer_residency[size_t(l)].kv_device_positions =
            (l < int(r0_layers.size())) ? r0_layers[size_t(l)].kv_device_positions : layout.device_positions;
      }
      return q;
    };
    const std::vector<plan::QuoteRequest> reqs = plan::MemoryTable::make_quote_requests(opts, layout);
    observed.candidates.reserve(reqs.size());
    for (const auto& q : reqs) {
      observed.candidates.push_back(
          observe_sizing(candidate_request(q), entries, n_layers, init_inputs, estimates));
    }

    plan::MemorySizeCalculator shape_calc;
    shape_calc.experts = max_experts;
    for (const auto& lm : last_layer_meta) {
      if (lm.top_k > 0) shape_calc.topk = std::max(shape_calc.topk, lm.top_k);
    }
    opts.layer_residency = r0_layers;
    last_shape_calc = shape_calc;
    table = std::make_unique<plan::MemoryTable>(std::move(observed), std::move(entries), shape_calc);

    target_req->table = table.get();
    target_req->candidates = opts;
    target_req->base_layout = layout;
    target_req->speed = new_planner_speed_;
    target_req->drafter_choice = model_drafters_str(*model_);
    target_req->stage_kernels = new_planner_stage_kernels_;
    target_req->layer_work_into = [m = model_.get()](
                                      int, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                                      std::vector<interfaces::WorkStage>* stage_pool) -> bool {
      if (!m) return false;
      if (m->layer_work_into(in, out, stage_pool)) return true;
      out = m->layer_work(in);
      return out.valid;
    };
    target_req->layer_work = [m = model_.get(), stage_kernels = new_planner_stage_kernels_](
                                 int layer, const interfaces::LayerWorkInput& in)
        -> std::optional<interfaces::LayerWork> {
      if (!m) return std::nullopt;
      interfaces::LayerWorkInput full = in;
      full.layer_index = layer;
      if (full.stage_kernels.empty() && !full.stage_kernels_ref && !stage_kernels.empty()) {
        full.stage_kernels_ref = &stage_kernels;
      }
      interfaces::LayerWork lw = m->layer_work(full);
      if (!lw.valid) return std::nullopt;
      return lw;
    };
    target_req->branch_points = [m = model_.get()](int layer, const interfaces::LayerPlacementInput& placement,
                                                   int rows_max, int64_t ctx_max) {
      if (!m) return interfaces::LayerWorkBranchPoints{};
      return m->layer_work_branch_points(layer, placement, rows_max, ctx_max);
    };
    target_req->buffer_count = table->weight_buffer_slots();
    target_req->dtypes.kv = opt_.kv == FLYX_KV_FP8 ? FLYX_DT_F8E4M3 : FLYX_DT_BF16;
    target_req->layer_static.resize(size_t(n_layers));
    target_req->layer_has_kv.resize(size_t(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      auto& st = target_req->layer_static[size_t(l)];
      st.experts = last_layer_meta[size_t(l)].n_experts;
      st.top_k = last_layer_meta[size_t(l)].top_k;
      st.kv_bytes_per_pos = double(last_layer_meta[size_t(l)].kv_bytes_per_pos);
      st.sliding_window = last_layer_meta[size_t(l)].kv_window;
      target_req->layer_has_kv[size_t(l)] = last_layer_meta[size_t(l)].has_kv;
    }
    target_req->workload_rows = std::min(target_ctx, std::max(1, opts.base_rows));
    target_req->workload_context_length = 0;
    target_req->plan_trace_path = opt_.plan_trace_path;
    target_req->live_snapshot = query_live_available;
    target_req->observe_sizing = [&, candidate_request](const plan::QuoteRequest& q,
                                                        const plan::MemoryTable::SizingInputs& inputs) {
      LoadEstimates fresh;
      return observe_sizing(candidate_request(q), table->entries(), n_layers, inputs, fresh);
    };
    target_req->check_layer = [this, layer_count = n_layers](int layer, std::string* reason) -> bool {
      if (!bm_) {
        if (reason) *reason = "backend model is not open";
        return false;
      }
      if (layer < 0 || layer >= layer_count) {
        if (reason) *reason = "layer out of range";
        return false;
      }
      if (!flyx_backend_has_layer_ready(api_)) {
        if (reason) *reason = "backend lacks layer_ready hook";
        return false;
      }
      return api_->layer_ready(bm_, layer) == 1;
    };
    return true;
  };

  NewPlannerLoadRequest req;
  req.pinned_open_capable = pinned_load;
  req.has_device_budget = has_device_budget;
  {
    std::string rebuild_err;
    if (!rebuild_for_current_model(&req, &rebuild_err)) {
      const std::string r =
          rebuild_err.empty() ? fit_refusal_reason("unknown_room", "straight-line load rebuild failed") : rebuild_err;
      emit_trace_refusal(r);
      if (err) *err = r;
      return false;
    }
  }

  std::string last_open_error;
  std::string active_open_opts;
  exec::StartupMeasurementReport preopen_prefill;
  std::vector<exec::StartupRowBufferTrace> preopen_row_buffers;
  std::vector<int> preopen_widths;
  std::string preopen_refusal;
  std::string preopen_model_key;
  auto measure_before_serving_open = [&](const plan::MemoryNeeded::CandidateQuote& winner,
                                         const flyx_open_options& serving) {
    if (!opt_.resource_plan_file.empty() || (!plan::use_new_planner() && model_ && model_->model_tree() != nullptr))
      return;
    const auto pass_layers = model_->pass_layers();
    if (new_planner_speed_injected_ || !flyx_backend_has_startup_probe(api_) ||
        !flyx_backend_has_prefill_workspace_budget(api_) || max_experts != 0 || !pass_layers.enabled() ||
        winner.gpu_layers <= 0 || winner.max_ctx <= winner.rows_per_pass) return;
    const auto model_key = exec::model_startup_cache_key(step4_cache_id_);
    if (model_key == preopen_model_key) return;
    preopen_model_key = model_key;
    preopen_widths = new_planner_speed_.layout_independent_prefill_widths;
    const bool measured_narrow_embed = std::any_of(new_planner_speed_.measurement_series.begin(),
        new_planner_speed_.measurement_series.end(), [](const auto& series) {
          return series.kernel == "prefill_embed_device" &&
                 std::any_of(series.points.begin(), series.points.end(), [](const auto& p) { return p.rows == 1; });
        });
    if (!preopen_widths.empty() && measured_narrow_embed) return;
    preopen_widths.clear();

    const auto available = query_live_available();
    flyx_open_options probe_options = serving;
    probe_options.file_reads = nullptr;  // a measurement open: it neither takes nor is credited the serving reads
    probe_options.gpu_layers_plus_one = flyx_encode_cap(0);
    std::string probe_opts = serving.options ? serving.options : "";
    // This private open measures the device embedding alternative even if the
    // serving load elects to keep its embedding table on the host.
    if (std::strcmp(api_->name, "cuda") == 0) {
      probe_opts += probe_opts.empty() ? "embed=gpu" : ",embed=gpu";
      probe_options.options = probe_opts.c_str();
    }
    const flyx_open_layout_options exact_probe{probe_options, nullptr, 0};
    flyx_bmodel* raw_probe = nullptr;
    const int rc = pinned_load && available && available->free_pinned_ram_bytes
                       ? api_->open_layout_with_pinned_room(
                             &model_->desc(), &exact_probe, *available->free_pinned_ram_bytes, &raw_probe)
                       : api_->open(&model_->desc(), &probe_options, &raw_probe);
    std::unique_ptr<flyx_bmodel, decltype(api_->close)> probe(raw_probe, api_->close);
    if (rc != 0 || !probe) {
      preopen_refusal = api_->last_error ? api_->last_error() : "independent prefill probe open failed";
      return;
    }
    const auto abilities = exec::query_backend_abilities(api_, probe.get());
    if (!abilities || abilities->max_live_prefill_rows <= FLYX_MAX_ROWS) {
      preopen_refusal = "independent prefill probe has no wide workspace";
      return;
    }
    const int align = opt_.prefill_chunk > 0 || !api_->prefill_align
                          ? 1 : std::max(1, int(api_->prefill_align(probe.get())));
    const int requested = opt_.prefill_chunk > 0 ? opt_.prefill_chunk : opt_.max_ctx;
    const int w_max = new_planner_legal_max_prefill_rows(abilities->max_prefill_rows, requested, align);
    if (w_max <= FLYX_MAX_ROWS) return;
    for (int width : abilities->kernel_widths) {
      if (width > FLYX_MAX_ROWS && width <= w_max) preopen_widths.push_back(width);
    }
    preopen_widths.push_back(w_max);
    std::sort(preopen_widths.begin(), preopen_widths.end());
    preopen_widths.erase(std::unique(preopen_widths.begin(), preopen_widths.end()), preopen_widths.end());

    flyx_startup_stage_req placement_query{};
    placement_query.block_index = pass_layers.embed_block;
    placement_query.force_round = FLYX_STARTUP_PASS_PLACEMENT;
    flyx_startup_stages_result placement{};
    if (api_->startup_measure_stages(probe.get(), &placement_query, &placement) != 0 || !placement.ok) {
      preopen_refusal = "independent prefill probe could not identify embedding placement";
      return;
    }
    flyx_startup_switch_info sw{};
    if (api_->startup_query_switches) (void)api_->startup_query_switches(probe.get(), &sw);
    plan::BakedState baked;
    baked.layer_static = req.layer_static;
    baked.cpu_threads = std::max(1, int(std::thread::hardware_concurrency() / 2));
    baked.residency.assign(size_t(n_layers), {true, 0, winner.max_ctx});
    plan::LayerStatic embed, head;
    embed.kind = interfaces::LayerKind::embed;
    head.kind = interfaces::LayerKind::head;
    embed.direct_weight_access = head.direct_weight_access = true;
    if (pass_layers.tied) head.shared_residency_layer = 0;
    baked.layer_static.insert(baked.layer_static.begin(), embed);
    baked.layer_static.push_back(head);
    baked.residency.insert(baked.residency.begin(), {placement.block_min_ms != 0, 0, 0});
    baked.residency.push_back({placement.block_max_ms != 0, 0, 0});

    plan::OffloadPlan shape = plan::make_uniform_plan(n_layers + 2, true, 0, w_max);
    shape.layers.front().dense_on_device = baked.residency.front().dense_on_device;
    shape.layers.back().dense_on_device = baked.residency.back().dense_on_device;
    const auto stage_kernels = startup_stage_kernels();
    const auto work = [&](int l, const interfaces::LayerWorkInput& in) {
      auto input = in;
      input.layer_index = l - 1;
      input.shape.moe_prefill_min_rows = sw.moe_prefill_min_rows;
      input.shape.gdn_round_max_rows = sw.gdn_round_max_rows > 0 ? sw.gdn_round_max_rows : -1;
      input.stage_kernels_ref = &stage_kernels;
      auto lw = model_->layer_work(input);
      lw.layer_index = l;
      return std::optional<interfaces::LayerWork>(std::move(lw));
    };
    exec::HardwareCacheInfo hw{sw.gpu_l2_cache_bytes, sw.cpu_l3_cache_bytes, abilities->kernel_widths, true};
    auto scopes = exec::collect_scopes_to_measure(baked, {shape}, work, w_max, opt_.max_ctx, req.dtypes,
                                                  {}, {}, false, sw.moe_prefill_min_rows,
                                                  sw.gdn_round_max_rows > 0 ? sw.gdn_round_max_rows : -1, hw);
    std::erase_if(scopes.pass_layers, [](const auto& pass) {
      return pass.mode != FLYX_STARTUP_PASS_EMBED || pass.round;
    });
    std::erase_if(scopes.kernels, [](auto& kernel) {
      std::erase_if(kernel.rows, [](int w) { return w <= FLYX_MAX_ROWS; });
      return kernel.rows.empty() || kernel.scope.device != interfaces::WorkStage::Device::gpu;
    });
    scopes.transfers.clear();
    scopes.transfer_bytes.clear();
    scopes.measure_concurrent_ram = false;
    const auto& desc = model_->desc();
    auto ops = exec::make_backend_startup_probe_ops(
        api_, probe.get(), -1, nullptr, nullptr,
        [&](const plan::KernelScope& scope) { return startup_representative_block(desc, scope); },
        std::max(opt_.max_ctx, w_max) + FLYX_MAX_ROWS);
    exec::StartupMeasurementOptions options;
    options.repeats = 3;
    options.budget_ms = 300000.0;
    options.allow_vram_skip_wide = true;
    options.legal_widths = preopen_widths;
    options.scopes_optional = !opt_.resource_plan_file.empty();  // hand plan consumes no planner scopes
    const bool kernels_covered = exec::run_startup_measurement(scopes, ops, options, &new_planner_speed_,
                                                               &preopen_prefill);
    if (!kernels_covered) preopen_refusal = preopen_prefill.refusal_reason;

    for (int width : preopen_widths) {
      if (width % align != 0) continue;
      const auto ws = exec::query_prefill_workspace(api_, probe.get(), width, interfaces::PrefillOrder::pass_by_pass);
      if (!ws) continue;
      flyx_startup_stage_req request{};
      request.force_round = FLYX_STARTUP_ROW_BUFFERS;
      request.rows = width;
      request.repeats = 3;
      flyx_startup_stages_result result{};
      if (api_->startup_measure_stages(probe.get(), &request, &result) != 0 || !result.ok || result.n_stages != 2) {
        preopen_prefill.scopes_skipped_for_vram.push_back("pre-open row buffers at " + std::to_string(width) +
                                                        " rows (" + std::to_string(ws->workspace_bytes) + " bytes)");
        continue;
      }
      const auto& alloc = result.stages[0];
      const auto& release = result.stages[1];
      const double bytes = double(ws->workspace_bytes);
      if (plan::record_row_buffer_point(new_planner_speed_, false, bytes, alloc.min_ms, alloc.max_ms,
                                        alloc.sample_count, nullptr) &&
          plan::record_row_buffer_point(new_planner_speed_, true, bytes, release.min_ms, release.max_ms,
                                        release.sample_count, nullptr)) {
        preopen_row_buffers.push_back({width, ws->workspace_bytes, std::bit_cast<uint64_t>(result.sum_min_ms),
                                      std::bit_cast<uint64_t>(result.sum_max_ms), alloc.max_ms, release.max_ms});
        preopen_prefill.scopes_measured += 2;
        ++new_planner_speed_.version;
      }
    }
    if (kernels_covered && !preopen_row_buffers.empty() && preopen_row_buffers.back().width == w_max) {
      new_planner_speed_.layout_independent_prefill_widths = preopen_widths;
    }
    if (preopen_prefill.scopes_measured > 0 && preopen_prefill.missing_scopes.empty() && !step4_cache_dir_.empty()) {
      exec::save_model_startup_measurements(step4_cache_dir_, model_key, new_planner_speed_, nullptr);
      exec::save_startup_measurements(step4_cache_dir_, exec::startup_cache_key(step4_cache_id_),
                                      new_planner_speed_, preopen_prefill.event_overhead_ms);
    }
  };
  req.open_once = [&](const plan::MemoryNeeded::CandidateQuote& winner, std::optional<uint64_t> pinned_room) -> int {
    // This attempt's real open below is the last backend open load_reads() reports; until it runs (the staging
    // guard may refuse before it), this attempt offered no reads. The measurement probe and the estimates in
    // between are never credited either: their options carry no reads.
    load_reads_ = LoadReads::Record{};
    pack_reads.reset();  // an earlier attempt's, never this one's publish
    flyx_open_options open_oo =
        build_open_opts(winner.gpu_layers, winner.gpu_experts_per_layer, winner.max_ctx, winner.cold_path, winner.order,
                        &active_open_opts);
    // Every open of this attempt (the measurement probe's, the estimate's, the real one) with the same options.
    active_open_opts = unified_open_backend_options(
        open_oo.options ? open_oo.options : "", api_->name && std::strcmp(api_->name, "cuda") == 0,
        unified_manifest_load, allow_publish && winner.order == interfaces::PrefillOrder::pass_by_pass);
    publish_requested = interfaces::backend_opt_get(active_open_opts, "expert_pack") == "publish";
    open_oo.options = active_open_opts.c_str();
    measure_before_serving_open(winner, open_oo);
    invalidate_new_planner_wall_quotes();
    const auto counts = layer_experts(winner.gpu_experts_per_layer, winner.layer_residency);
    const auto movable = movable_placement(open_oo, counts, winner.layer_residency);
    flyx_open_layout_options exact = movable.empty()
        ? flyx_open_layout_options{open_oo, counts.data(), uint32_t(counts.size())}
        : flyx_open_layout_options{open_oo, nullptr, 0, movable.data(), uint32_t(movable.size())};
    const bool uses_pinned_bound_staging =
        winner.pinned_ram_bytes > 0 ||
        (winner.dense_pinned_staging_bytes.has_value() && *winner.dense_pinned_staging_bytes > 0) ||
        (has_device_budget && winner.pageable_ram_bytes > 0);
    if (!pinned_load && uses_pinned_bound_staging) {
      bm_ = nullptr;
      last_open_error = "staging/offload load requires flyx_backend_has_pinned_load(api_)";
      return -1;
    }
    prebind_weight_quote = 0;
    prebind_device_room.reset();
    observed_weight_overhead = 0;
    observed_session_overhead = 0;
    lowered_for_admission = false;
    if (!movable.empty()) {
      uint64_t free = 0, total = 0;
      flyx_load_estimate raw{};
      flyx_dense_stream_estimate dense{};
      if (query_live_device_room(&free, &total)) {
        const int quoted = pinned_load && pinned_room
            ? api_->estimate_load_layout_with_pinned_room(&model_->desc(), &exact, free, total, *pinned_room, &raw, &dense)
            : api_->estimate_load_layout(&model_->desc(), &exact, free, total, &raw, &dense);
        if (quoted == 0) {
          prebind_weight_quote = raw.weights_bytes;
          if (const auto live = query_live_available(); live && live->free_vram_known)
            prebind_device_room = live->free_vram;
        }
      }
    }
    // The legacy open's reads, for this real open only (the estimate above took exact with none): a file the
    // read-ahead did not start on, whose copied bytes plus the pinned/pageable host bytes this quote keeps do
    // not fit in the memory available now, is read past the file cache where the system says that pays; never
    // where cold experts take a CPU path, whose archive is packed from the mapping behind unbuffered reads.
    // The bytes counted are the views the description binds in the mappings, less a PLE table read on demand
    // (disk/hybrid) and less any companion this open does not bind. FLYX_LOAD_READS=off never, =on on every
    // load with every range from the disk, none tested for the file cache. A fresh object per attempt, alive
    // until the open returns (ABI 84) and no longer.
    std::unique_ptr<LoadReads> file_reads;
    {
      const bool cpu_cold = winner.cold_path == interfaces::ColdExpertPath::cpu ||
                            winner.cold_path == interfaces::ColdExpertPath::gpu_and_cpu;
      const bool unbuffered = os::load_reads_unbuffered();
      uint64_t copied = 0;
      if (opt_.load_reads == 0 && unbuffered && !ahead_started && !cpu_cold) {
        const bool table_on_demand = ple && (open_oo.ple_placement == FLYX_PLE_DISK ||
                                             open_oo.ple_placement == FLYX_PLE_HYBRID);
        copied = open_file_bytes(model_->desc(), file_.mapped_files(), table_on_demand ? ple : nullptr);
      }
      if (unified_load_reads_offered(opt_.load_reads, unbuffered, ahead_started, cpu_cold, copied,
                                     winner.pinned_ram_bytes, winner.pageable_ram_bytes,
                                     os::host_memory().available))
        file_reads = std::make_unique<LoadReads>(
            file_.mapped_files(), opt_.load_reads > 0 ? LoadReads::Probe::none : LoadReads::Probe::timed);
    }
    open_oo.file_reads = file_reads ? file_reads->abi() : nullptr;
    exact.open.file_reads = open_oo.file_reads;  // exact value-copies open_oo: refresh its pointer for the open
    const int rc = pinned_load && pinned_room
                       ? api_->open_layout_with_pinned_room(&model_->desc(), &exact, *pinned_room, &bm_)
                       : exact_load ? api_->open_layout(&model_->desc(), &exact, &bm_)
                                    : api_->open(&model_->desc(), &open_oo, &bm_);
    if (rc != 0) {
      bm_ = nullptr;
      last_open_error = api_->last_error() ? api_->last_error() : "backend open failed";
    }
    load_reads_ = LoadReads::Record{};
    if (file_reads) {
      load_reads_ = file_reads->record();
      const LoadReads::Report& r = load_reads_.report;
      if (opt_.verbose && (r.reads || r.resident || r.failed))
        log::info("flyx: load reads: %s", file_reads->what().c_str());
      // An open that may have deferred its experts keeps these reads for the publish that packs them (the open's
      // tickets all ended: ABI 84), their buffers given back meanwhile; any other open's die with it, before any
      // retry or teardown can see them.
      if (rc == 0 && publish_requested) {
        file_reads->release_idle_buffers();
        pack_reads = std::move(file_reads);
      }
      file_reads.reset();
    }
    // The reservation and the calibration prompt already need the opened model's actual precision.
    active_draft_weights_.clear();
    if (rc == 0 && bm_ && drafter_ != "none" && api_->draft_weights) {
      if (const char* dw = api_->draft_weights(bm_); dw && *dw) active_draft_weights_ = dw;
    }
    return rc;
  };
  req.teardown_open = [&]() {
    active_draft_weights_.clear();
    pack_reads.reset();
    step4_clear_plan_cache();
    plan::free_plans(api_, &plans_);
    if (bm_) {
      invalidate_new_planner_wall_quotes();
      api_->close(bm_);
      bm_ = nullptr;
    }
  };
  const auto observe_exact_experts = [&](const plan::MemoryNeeded::CandidateQuote& winner, int* expert_cap) {
    const auto expected = layer_experts(winner.gpu_experts_per_layer, winner.layer_residency);
    if (!exact_load || expected.empty()) return true;
    std::vector<int32_t> actual(expected.size());
    const int status = api_->opened_expert_split(bm_, actual.data(), uint32_t(actual.size()));
    const bool pending = publish_requested && status == FLYX_EXPERT_SPLIT_PENDING;
    if ((status != 0 && !pending) || actual != expected) return false;
    // Only the backend can say whether any layers qualified. A fully materialized open uses
    // the ordinary calibration path, even if the caller allowed packing at publish.
    calibrate_after_pack = pending;
    *expert_cap = *std::max_element(actual.begin(), actual.end());
    return true;
  };
  req.observe_opened = [&](const plan::MemoryNeeded::CandidateQuote& winner,
                           std::string* reason) -> std::optional<NewPlannerOpenedState> {
    auto fail_obs = [&](const std::string& msg) -> std::optional<NewPlannerOpenedState> {
      if (reason) *reason = msg;
      return std::nullopt;
    };
    if (!bm_) return fail_obs("backend model handle is null after open");
    if (!flyx_backend_has_opened_placement(api_)) {
      return fail_obs("backend does not provide observed placement (opened_placement ABI hook absent)");
    }
    flyx_opened_placement op{};
    if (api_->opened_placement(bm_, &op) != 0) {
      const char* le = api_->last_error ? api_->last_error() : nullptr;
      return fail_obs((le && *le) ? std::string(le) : "opened_placement() failed after open");
    }
    if (!observe_exact_experts(winner, &op.gpu_experts_per_layer)) {
      return fail_obs("opened per-layer expert residency differs from the quoted split");
    }
    if (op.gpu_layers < 0 || op.gpu_experts_per_layer < 0) {
      return fail_obs("opened_placement() reported negative layer or expert count");
    }
    interfaces::PrefillOrder observed_order = interfaces::PrefillOrder::pass_by_pass;
    if (op.prefill_order == FLYX_OBSERVED_ORDER_PASS_BY_PASS) {
      observed_order = interfaces::PrefillOrder::pass_by_pass;
    } else if (op.prefill_order == FLYX_OBSERVED_ORDER_LAYER_BY_LAYER) {
      observed_order = interfaces::PrefillOrder::layer_by_layer;
    } else {
      return fail_obs("opened_placement() reported unrecognized prefill_order=" +
                      std::to_string(op.prefill_order));
    }
    interfaces::ColdExpertPath observed_cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    if (op.cold_path == FLYX_OBSERVED_COLD_GPU_READS_RAM) {
      observed_cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    } else if (op.cold_path == FLYX_OBSERVED_COLD_GPU_AND_CPU) {
      observed_cold_path = interfaces::ColdExpertPath::gpu_and_cpu;
    } else if (op.cold_path == FLYX_OBSERVED_COLD_CPU) {
      observed_cold_path = interfaces::ColdExpertPath::cpu;
    } else {
      return fail_obs("opened_placement() reported unrecognized cold_path=" + std::to_string(op.cold_path));
    }
    if (op.placement_epoch == 0 || op.placement_epoch <= last_observed_backend_epoch) {
      return fail_obs("opened backend placement_epoch did not advance (epoch=" +
                      std::to_string(op.placement_epoch) + ", previous=" +
                      std::to_string(last_observed_backend_epoch) + ")");
    }
    const int actual_align = std::max(1, int(api_->prefill_align(bm_)));
    observed_prefill_align = std::max(observed_prefill_align, actual_align);
    if (winner.rows_per_pass < actual_align || (winner.rows_per_pass % actual_align) != 0) {
      return fail_obs(fit_refusal_reason(
          "unmeasured_scope",
          "opened backend requires prefill_align=" + std::to_string(actual_align) +
              ", which makes quoted rows_per_pass=" + std::to_string(winner.rows_per_pass) +
              " illegal (refusing to execute unquoted width)"));
    }
    if (prebind_weight_quote) {
      const auto cold = op.cold_path == FLYX_OBSERVED_COLD_GPU_AND_CPU ? interfaces::ColdExpertPath::gpu_and_cpu
                        : op.cold_path == FLYX_OBSERVED_COLD_CPU ? interfaces::ColdExpertPath::cpu
                                                               : interfaces::ColdExpertPath::gpu_reads_ram;
      const bool trees = requested_trees || (!opt_.draft_trees_given && opt_.speculative &&
                                              model_->draft_trees_by_default() && tiers.method != FLYX_KV_STRATA);
      std::string lower_err;
      // Lowering establishes the live round workspaces and their session bill.
      if (!lower_plans_explicit(api_, bm_, *model_, winner.rows_per_pass, opt_.width, opt_.lookup && opt_.speculative,
                                trees, cold, winner.order, &plans_, &lower_err, opt_.adaptive)) {
        return fail_obs(lower_err);
      }
      lowered_for_admission = true;
    }
    flyx_seq_layout opened_layout{};
    opened_layout.max_ctx = winner.max_ctx;
    opened_layout.device_positions =
        winner.device_positions >= winner.max_ctx ? INT32_MAX : winner.device_positions;
    opened_layout.method = tiers.method;
    opened_layout.method_arg = tiers.method_arg;
    opened_layout.copy_host = winner.active_hosted_copies();
    opened_layout.strata_from = winner.kv_full_precision_rows;
    std::vector<int32_t> opened_dev_pos;
    if (!winner.device_positions_per_cache.empty()) {
      opened_dev_pos.reserve(winner.device_positions_per_cache.size());
      for (int32_t dp : winner.device_positions_per_cache) {
        opened_dev_pos.push_back(dp >= winner.max_ctx ? INT32_MAX : dp);
      }
      opened_layout.n_device_positions = int32_t(opened_dev_pos.size());
      opened_layout.device_positions_per_cache = opened_dev_pos.data();
    }
    if (!winner.copy_host_per_cache.empty()) {
      opened_layout.n_copy_host = int32_t(winner.copy_host_per_cache.size());
      opened_layout.copy_host_per_cache = winner.copy_host_per_cache.data();
    }
    if (unified_kv_offloads_global) {
      // Keep opened_layout un-tiered so build_seq binds 100% of KV & Strata drafts through PagedRuntime
      // (zero legacy host-tiered KV allocations or pinned_short).
      opened_layout.device_positions = INT32_MAX;
      opened_layout.n_device_positions = 0;
      opened_layout.device_positions_per_cache = nullptr;
      opened_layout.copy_host = 0;
      opened_layout.n_copy_host = 0;
      opened_layout.copy_host_per_cache = nullptr;
      // Reserve paged resource VAs (phase=3, zero physical bytes) BEFORE seq_size so seq_size observes
      // s.allow_paged_kv == true and reports exact unpaged session device/pinned bytes instead of 8-16 GiB
      // legacy double-counted KV at 384K-1M contexts.  Its manifests are sized from the K/V geometry of the
      // un-tiered layout the sessions open with; a refusal here is asked again, and fails the load, at phase 2.
      (void)reserve_load_resource_vas(nullptr, winner.max_ctx, &opened_layout);
    }
    flyx_seq_size real_seq{};
    if (!api_->seq_size || api_->seq_size(bm_, &opened_layout, &real_seq) != 0) {
      const char* le = api_->last_error ? api_->last_error() : nullptr;
      return fail_obs((le && *le) ? std::string(le) : "seq_size failed after open");
    }
    if (unified_kv_offloads_global) {
      if (real_seq.unpaged_device > 0) real_seq.device = real_seq.unpaged_device;
      real_seq.device_positions = winner.device_positions;
      real_seq.copies = winner.hosted_copies;
      real_seq.strata_from = winner.kv_full_precision_rows;
    }
    if (real_seq.device_positions == INT32_MAX && winner.max_ctx > 0) {
      real_seq.device_positions = winner.max_ctx;
    }
    if (prebind_weight_quote) {
      observed_session_overhead = new_planner_sat_add(
          bound_session_overhead, real_seq.device - std::min(real_seq.device, winner.session.device_bytes));
    }
    flyx_memory_info mi{};
    bool have_mi = false;
    if (api_->memory) {
      if (api_->memory(bm_, &mi) != 0) {
        const char* le = api_->last_error ? api_->last_error() : nullptr;
        return fail_obs((le && *le) ? std::string(le) : "memory() failed after open");
      }
      have_mi = true;
    }
    if (have_mi && op.device_weight_bytes != mi.weights) {
      return fail_obs("opened_placement() device_weight_bytes (" + std::to_string(op.device_weight_bytes) +
                      ") disagrees with memory().weights (" + std::to_string(mi.weights) + ")");
    }
    if (opt_.verbose && prebind_weight_quote && have_mi) {
      log::info("flyx: movable admission: weights %llu quoted, %llu bound B; session %llu quoted, %llu bound B",
                (unsigned long long)prebind_weight_quote, (unsigned long long)mi.weights,
                (unsigned long long)winner.session.device_bytes, (unsigned long long)real_seq.device);
    }
    const auto live_snap = query_live_available();
    if (!live_snap) return fail_obs("live resource snapshot unavailable after open");

    NewPlannerOpenedState obs;
    obs.session = real_seq;
    obs.model_device_weights = have_mi ? mi.weights : op.device_weight_bytes;
    obs.model_device_workspace = have_mi ? mi.workspace : 0;
    obs.prefill_align = actual_align;
    obs.observed_gpu_layers = op.gpu_layers;
    obs.host_pinned_free = live_snap->pinned_host_budget;
    obs.host_pageable_free = live_snap->pageable_host_budget;
    obs.host_total_free = live_snap->total_host_budget;
    if (has_device_budget) {
      std::optional<uint64_t> dev_free =
          live_snap->free_vram_known ? std::optional<uint64_t>(live_snap->free_vram) : std::nullopt;
      if (have_mi && mi.total > 0) {
        const uint64_t reserve = plan::paged_prefill_device_reserve(
            mi.total, os::gpu_memory_paged(), opt_.vram_reserve,
            std::max(mi.reserve_floor, device_.reserve_floor), mi.granularity);
        const uint64_t total_room = mi.total > reserve ? mi.total - reserve : 0;
        const uint64_t mi_free = mi.free > reserve ? mi.free - reserve : 0;
        obs.device_total_room = total_room;
        dev_free = dev_free.has_value() ? std::min(*dev_free, mi_free) : mi_free;
      }
      obs.device_free = dev_free;
      if (prebind_weight_quote && prebind_device_room && have_mi && obs.device_free) {
        const uint64_t reserve = plan::paged_prefill_device_reserve(
            mi.total, os::gpu_memory_paged(), opt_.vram_reserve,
            std::max(mi.reserve_floor, device_.reserve_floor), mi.granularity);
        const uint64_t device_room_spent = *prebind_device_room - std::min(*prebind_device_room, *obs.device_free);
        // Preserve a negative post-bind balance. Saturating it to zero for
        // admission would understate the footprint used to re-quote the load.
        const uint64_t past_reserve = reserve - std::min(mi.free, reserve);
        const uint64_t device_spent_with_workspace = new_planner_sat_add(device_room_spent, past_reserve);
        const uint64_t footprint = std::max(obs.model_device_weights, device_spent_with_workspace -
                                             std::min(device_spent_with_workspace, obs.model_device_workspace));
        observed_weight_overhead = footprint - std::min(footprint, prebind_weight_quote);
      }
    } else {
      obs.device_free = live_snap->free_vram_known ? std::optional<uint64_t>(live_snap->free_vram) : std::nullopt;
    }

    plan::ChosenCandidate active;
    active.present = true;
    active.placement = plan::make_uniform_plan(
        std::max(1, n_layers), op.gpu_layers >= n_layers, op.gpu_experts_per_layer, winner.rows_per_pass,
        observed_cold_path, observed_order, false);
    for (int l = 0; l < n_layers; ++l) {
      active.placement.layers[size_t(l)].dense_on_device = (l < op.gpu_layers);
      const int max_e = (size_t(l) < last_layer_meta.size()) ? last_layer_meta[size_t(l)].n_experts : 0;
      const int raw_e = (size_t(l) < winner.layer_residency.size())
                            ? winner.layer_residency[size_t(l)].resident_experts
                            : op.gpu_experts_per_layer;
      active.placement.layers[size_t(l)].resident_experts = max_e > 0 ? std::clamp(raw_e, 0, max_e) : 0;
    }
    active.candidate_id = plan::format_candidate_id(
        op.gpu_layers, op.gpu_experts_per_layer, real_seq.device_positions, real_seq.copies,
        real_seq.strata_from, observed_order, observed_cold_path, winner.borrow_target, winner.rows_per_pass);
    active.device_bytes = obs.model_device_weights;
    obs.active_candidate = std::move(active);
    plan::MemoryNeeded::CandidateQuote obs_quote_key = winner;
    obs_quote_key.candidate_id = obs.active_candidate->candidate_id;
    obs.applied_quote_id = obs_quote_key.make_quote_id();
    const uint64_t epoch_delta = op.placement_epoch - last_observed_backend_epoch;
    last_observed_backend_epoch = op.placement_epoch;
    obs.applied_epoch = winner.quote_version + epoch_delta;
    return obs;
  };

  size_t next_drafter_idx = 0;
  bool tried_none = model_->drafters() == 0;
  req.advance_drafter = [&](NewPlannerLoadRequest* next, std::string* refused_label) -> bool {
    if (refused_label) *refused_label = model_drafters_str(*model_);
    if (!opt_.elastic_load) return false;
    while (next_drafter_idx < later_drafters.size()) {
      interfaces::ModelOptions next_mo = base_mo;
      next_mo.drafter = later_drafters[next_drafter_idx++];
      std::string why;
      if (auto cand = interfaces::open_model(file_, next_mo, &why)) {
        model_ = std::move(cand);
        opt_.drafter = next_mo.drafter;
        std::string rebuild_why;
        return rebuild_for_current_model(next, &rebuild_why);
      }
    }
    if (!tried_none && model_->drafters() > 0) {
      tried_none = true;
      interfaces::ModelOptions none_mo = base_mo;
      none_mo.drafter = "none";
      std::string why;
      if (auto plain = interfaces::open_model(file_, none_mo, &why)) {
        model_ = std::move(plain);
        opt_.drafter = "none";
        std::string rebuild_why;
        return rebuild_for_current_model(next, &rebuild_why);
      }
    }
    return false;
  };

  NewPlannerLoadResult out = [&] {
    std::lock_guard lock(generations_mu_);
    if (generations_.load() == 0) {
      auto result = run_new_planner_load(req);
      // Binding can reveal extra weight storage, a larger committed sequence, or a stricter prefill_align.
      // Requote the same load with the observed difference in its own term.
      if (!result.ok && observed_prefill_align > bound_prefill_align &&
          result.refuse_reason.find("requires prefill_align=") != std::string::npos) {
        const std::string align_refusal = result.refuse_reason;
        bound_prefill_align = observed_prefill_align;
        std::string sizing_error;
        if (rebuild_for_current_model(&req, &sizing_error)) {
          auto requoted = run_new_planner_load(req);
          if (requoted.ok) {
            result = std::move(requoted);
          } else {
            result.refuse_reason = align_refusal + "; requote: " + requoted.refuse_reason;
          }
        } else if (!sizing_error.empty()) {
          result.refuse_reason = align_refusal + "; " + sizing_error;
        }
      }
      if (!result.ok && (observed_weight_overhead > bound_weight_overhead ||
                         observed_session_overhead > bound_session_overhead) &&
          result.refuse_reason.starts_with("vram: real opened")) {
        bound_weight_overhead = std::max(bound_weight_overhead, observed_weight_overhead);
        bound_session_overhead = std::max(bound_session_overhead, observed_session_overhead);
        log::info("flyx: movable load measured %llu additional weight B and %llu additional device B per session; "
                  "requoting admission", (unsigned long long)bound_weight_overhead,
                  (unsigned long long)bound_session_overhead);
        std::string sizing_error;
        if (rebuild_for_current_model(&req, &sizing_error)) return run_new_planner_load(req);
        if (!sizing_error.empty()) result.refuse_reason = std::move(sizing_error);
      }
      return result;
    }
    NewPlannerLoadResult refused;
    refused.refuse_reason = fit_refusal_reason("unknown_room", "load admission requires no active generations");
    emit_trace_refusal(refused.refuse_reason);
    return refused;
  }();
  if (!out.ok) {
    if (!opt_.plan_trace_path.empty()) {
      trace_append_line(opt_.plan_trace_path,
                        plan::format_decode_layout_trace(last_decode_residency, last_decode_report, last_decode_facts));
    }
    if (bm_) req.teardown_open();
    if (err) {
      *err = out.refuse_reason.empty() ? fit_refusal_reason("unknown_room", "straight-line load refused")
                                       : out.refuse_reason;
      if (!last_open_error.empty() && err->find(last_open_error) == std::string::npos) {
        *err += " (" + last_open_error + ")";
      }
    }
    return false;
  }

  opt_.max_ctx = out.winner.max_ctx;
  if (opt_.prefill_chunk > 0) {
    std::string width_why;
    if (plan::user_prefill_width_refused(api_, bm_, opt_.backend_options, opt_.prefill_chunk, out.winner.order,
                                         /*explicit_order=*/false, &width_why)) {
      req.teardown_open();
      emit_trace_refusal(width_why);
      if (err) *err = width_why;
      return false;
    }
  }
  const int actual_align = std::max(1, int(api_->prefill_align(bm_)));
  if (out.winner.rows_per_pass < actual_align || (out.winner.rows_per_pass % actual_align) != 0) {
    req.teardown_open();
    const std::string r = fit_refusal_reason(
        "unmeasured_scope",
        "opened backend requires prefill_align=" + std::to_string(actual_align) +
            ", which makes quoted rows_per_pass=" + std::to_string(out.winner.rows_per_pass) +
            " illegal (refusing to execute unquoted width)");
    emit_trace_refusal(r);
    if (err) *err = r;
    return false;
  }
  prefill_align_ = actual_align;
  prefill_chunk_ = out.winner.rows_per_pass;
  opt_.draft_trees = requested_trees || (!opt_.draft_trees_given && opt_.speculative &&
                                         model_->draft_trees_by_default() && tiers.method != FLYX_KV_STRATA);
  interfaces::ColdExpertPath opened_cold_path =
      (out.observed_after_open && out.observed_after_open->active_candidate)
          ? plan::plan_cold_path(out.observed_after_open->active_candidate->placement)
          : out.winner.cold_path;
  if (!lowered_for_admission) {
    std::string lower_err;
    if (!lower_plans_explicit(api_, bm_, *model_, prefill_chunk_, opt_.width, opt_.lookup && opt_.speculative,
                              opt_.draft_trees, opened_cold_path, out.winner.order, &plans_, &lower_err,
                              opt_.adaptive)) {
      req.teardown_open();
      emit_trace_refusal(lower_err);
      if (err) *err = lower_err;
      return false;
    }
  }
  flyx_opened_placement post_lower{};
  if (!flyx_backend_has_opened_placement(api_)) {
    req.teardown_open();
    const std::string r = fit_refusal_reason("unknown_room", "post-lower opened_placement ABI hook absent");
    emit_trace_refusal(r);
    if (err) *err = r;
    return false;
  }
  if (api_->opened_placement(bm_, &post_lower) != 0) {
    const char* le = api_->last_error ? api_->last_error() : nullptr;
    const std::string r = fit_refusal_reason(
        "unknown_room",
        "post-lower opened_placement failed" + ((le && *le) ? std::string(": ") + le : std::string()));
    req.teardown_open();
    emit_trace_refusal(r);
    if (err) *err = r;
    return false;
  }
  if (!observe_exact_experts(out.winner, &post_lower.gpu_experts_per_layer)) {
    req.teardown_open();
    const std::string r = fit_refusal_reason("unknown_room", "post-lower expert residency differs from the quoted split");
    emit_trace_refusal(r);
    if (err) *err = r;
    return false;
  }
  if (post_lower.prefill_order != FLYX_OBSERVED_ORDER_PASS_BY_PASS &&
      post_lower.prefill_order != FLYX_OBSERVED_ORDER_LAYER_BY_LAYER) {
    const std::string r = fit_refusal_reason(
        "unknown_room",
        "post-lower opened_placement reported unrecognized prefill_order=" +
            std::to_string(post_lower.prefill_order));
    req.teardown_open();
    emit_trace_refusal(r);
    if (err) *err = r;
    return false;
  }
  if (post_lower.cold_path == FLYX_OBSERVED_COLD_GPU_READS_RAM) {
    opened_cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  } else if (post_lower.cold_path == FLYX_OBSERVED_COLD_GPU_AND_CPU) {
    opened_cold_path = interfaces::ColdExpertPath::gpu_and_cpu;
  } else if (post_lower.cold_path == FLYX_OBSERVED_COLD_CPU) {
    opened_cold_path = interfaces::ColdExpertPath::cpu;
  } else {
    const std::string r = fit_refusal_reason(
        "unknown_room",
        "post-lower opened_placement reported unrecognized cold_path=" + std::to_string(post_lower.cold_path));
    req.teardown_open();
    emit_trace_refusal(r);
    if (err) *err = r;
    return false;
  }
  if (!step4_cache_dir_.empty() && opt_.resource_plan_file.empty() &&
      step4_cache_id_.decode_path != int(opened_cold_path)) {
    // An automatically resolved opening can use another path than the load
    // quote. Reuse measurements only from the mode the backend will run.
    step4_cache_id_.decode_path = int(opened_cold_path);
    new_planner_speed_ = {};
    step4_round_dist_ = {};
    double event_overhead_ms = 0;
    (void)exec::load_startup_measurements(step4_cache_dir_, exec::startup_cache_key(step4_cache_id_),
                                           &new_planner_speed_, &event_overhead_ms);
    (void)exec::load_model_startup_measurements(step4_cache_dir_, exec::model_startup_cache_key(step4_cache_id_),
                                                 &new_planner_speed_);
    (void)exec::load_round_distribution(step4_cache_dir_, exec::round_distribution_cache_key(step4_cache_id_),
                                        &step4_round_dist_);
  }
  {
    const bool lowered_layer_major = post_lower.prefill_order == FLYX_OBSERVED_ORDER_LAYER_BY_LAYER;
    const bool quoted_layer_major = out.winner.order == interfaces::PrefillOrder::layer_by_layer;
    if (lowered_layer_major != quoted_layer_major) {
      const std::string r = fit_refusal_reason(
          "unknown_room",
          "lowered prefill order (" + std::string(lowered_layer_major ? "layer_by_layer" : "pass_by_pass") +
              ") differs from quoted order (" + std::string(quoted_layer_major ? "layer_by_layer" : "pass_by_pass") +
              ", refusing)");
      req.teardown_open();
      emit_trace_refusal(r);
      if (err) *err = r;
      return false;
    }
  }
  const int refused = plans_.refused_drafter;
  if (refused >= 0 && opt_.drafter == model_->drafter_name(refused)) {
    const std::string r = "--drafter " + opt_.drafter + ": the backend does not run its rounds (" + plans_.refused + ")";
    req.teardown_open();
    emit_trace_refusal(r);
    if (err) *err = r;
    return false;
  }

  std::vector<int32_t> pending_kv_dev_pos = out.winner.device_positions_per_cache;
  std::vector<int32_t> pending_kv_copy_host = out.winner.copy_host_per_cache;
  flyx_seq_layout loaded_layout{};
  loaded_layout.max_ctx = opt_.max_ctx;
  loaded_layout.device_positions = out.winner.device_positions;
  loaded_layout.method = tiers.method;
  loaded_layout.method_arg = tiers.method_arg;
  loaded_layout.copy_host = out.winner.active_hosted_copies();
  loaded_layout.strata_from = out.winner.kv_full_precision_rows;
  if (!pending_kv_dev_pos.empty()) {
    loaded_layout.n_device_positions = int32_t(pending_kv_dev_pos.size());
    loaded_layout.device_positions_per_cache = pending_kv_dev_pos.data();
  }
  if (!pending_kv_copy_host.empty()) {
    loaded_layout.n_copy_host = int32_t(pending_kv_copy_host.size());
    loaded_layout.copy_host_per_cache = pending_kv_copy_host.data();
  }
  if (unified_kv_offloads_global) {
    pending_kv_dev_pos.clear();
    pending_kv_copy_host.clear();
    loaded_layout.device_positions = INT32_MAX;
    loaded_layout.n_device_positions = 0;
    loaded_layout.device_positions_per_cache = nullptr;
    loaded_layout.copy_host = 0;
    loaded_layout.n_copy_host = 0;
    loaded_layout.copy_host_per_cache = nullptr;
  }
  flyx_seq_size real_loaded_size{};
  int size_rc = api_->seq_size(bm_, &loaded_layout, &real_loaded_size);
  // The post-open quote used an unbounded device boundary for each fully
  // resident cache. Keep that boundary if the finite spelling would move the
  // backend's extra round slots to the host.
  if (size_rc == 0 && out.observed_after_open &&
      real_loaded_size.host_mapped > out.observed_after_open->session.host_mapped) {
    if (loaded_layout.device_positions >= loaded_layout.max_ctx) loaded_layout.device_positions = INT32_MAX;
    for (int32_t& dp : pending_kv_dev_pos) {
      if (dp >= loaded_layout.max_ctx) dp = INT32_MAX;
    }
    size_rc = api_->seq_size(bm_, &loaded_layout, &real_loaded_size);
  }
  if (size_rc != 0) {
    const std::string r = api_->last_error() ? api_->last_error() : "seq_size failed after open";
    req.teardown_open();
    emit_trace_refusal(r);
    if (err) *err = r;
    return false;
  }
  // The loaded sessions' bill as seq_size gives it for the loaded layout: with the unified K/V offload, the device part
  // outside the paged pool and the winner's tiers.
  const auto as_loaded_session = [&](flyx_seq_size size) {
    if (unified_kv_offloads_global) {
      if (size.unpaged_device > 0) size.device = size.unpaged_device;
      size.device_positions = out.winner.device_positions;
      size.copies = out.winner.hosted_copies;
      size.strata_from = out.winner.kv_full_precision_rows;
    }
    return size;
  };
  real_loaded_size = as_loaded_session(real_loaded_size);
  flyx_memory_info post_lower_mi{};
  bool have_post_lower_mi = false;
  if (api_->memory) {
    if (api_->memory(bm_, &post_lower_mi) != 0) {
      const std::string r = api_->last_error() ? api_->last_error() : "memory() failed after plan build";
      req.teardown_open();
      emit_trace_refusal(r);
      if (err) *err = r;
      return false;
    }
    have_post_lower_mi = true;
  }
  const auto post_lower_live = query_live_available();
  std::string final_need_err;
  const auto final_need = out.winner.memory_to_reserve(&final_need_err);
  if (!final_need || !post_lower_live) {
    req.teardown_open();
    const std::string r = !final_need ? preserve_refusal_reason(final_need_err, "unknown_room")
                                      : fit_refusal_reason("unknown_room", "live headroom unavailable after plan build");
    emit_trace_refusal(r);
    if (err) *err = r;
    return false;
  }
  uint64_t final_device_reserve = 0;
  uint64_t final_total_room = 0;
  {
    NewPlannerOpenedState final_obs;
    final_obs.session = real_loaded_size;
    final_obs.model_device_weights = have_post_lower_mi ? post_lower_mi.weights : 0;
    final_obs.model_device_workspace = have_post_lower_mi ? post_lower_mi.workspace : 0;
    final_obs.prefill_align = prefill_align_;
    final_obs.host_pinned_free = post_lower_live->pinned_host_budget;
    final_obs.host_pageable_free = post_lower_live->pageable_host_budget;
    final_obs.host_total_free = post_lower_live->total_host_budget;
    if (has_device_budget) {
      uint64_t free_vram = 0, total_vram = 0;
      if (query_live_device_room(&free_vram, &total_vram)) {
        final_device_reserve = plan::effective_device_reserve(
            total_vram, os::gpu_memory_paged(), opt_.vram_reserve, device_.reserve_floor);
      }
      std::optional<uint64_t> dev_free =
          post_lower_live->free_vram_known ? std::optional<uint64_t>(post_lower_live->free_vram) : std::nullopt;
      if (have_post_lower_mi && post_lower_mi.total > 0) {
        final_device_reserve = plan::paged_prefill_device_reserve(
            post_lower_mi.total, os::gpu_memory_paged(), opt_.vram_reserve,
            std::max(post_lower_mi.reserve_floor, device_.reserve_floor), post_lower_mi.granularity);
        final_total_room = post_lower_mi.total > final_device_reserve ? post_lower_mi.total - final_device_reserve : 0;
        const uint64_t mi_free =
            post_lower_mi.free > final_device_reserve ? post_lower_mi.free - final_device_reserve : 0;
        const uint64_t used_by_model = new_planner_sat_add(post_lower_mi.weights, post_lower_mi.workspace);
        const uint64_t room_after_model = final_total_room > used_by_model ? final_total_room - used_by_model : 0;
        final_obs.device_total_room = final_total_room;
        const uint64_t mi_bound = std::min(mi_free, room_after_model);
        dev_free = dev_free.has_value() ? std::min(*dev_free, mi_bound) : mi_bound;
      }
      final_obs.device_free = dev_free;
    } else {
      final_obs.device_free =
          post_lower_live->free_vram_known ? std::optional<uint64_t>(post_lower_live->free_vram) : std::nullopt;
    }
    std::string post_lower_err;
    if (!verify_opened_bill_fits(out.winner, *final_need, final_obs, &post_lower_err)) {
      req.teardown_open();
      emit_trace_refusal(post_lower_err);
      if (err) *err = post_lower_err;
      return false;
    }
  }

  if (!opt_.plan_trace_path.empty()) {
    trace_append_line(opt_.plan_trace_path,
                      plan::format_decode_layout_trace(last_decode_residency, last_decode_report, last_decode_facts));
    trace_append_line(opt_.plan_trace_path, plan::format_load_admission_trace(out.winner));
    const auto o = out.observed_after_open.value_or(NewPlannerOpenedState{});
    trace_append_line(opt_.plan_trace_path,
                      plan::format_opened_placement_trace(prefill_align_, post_lower.prefill_order,
                                                          post_lower.cold_path, post_lower.gpu_layers,
                                                          post_lower.gpu_experts_per_layer, o.model_device_weights,
                                                          o.model_device_workspace, o.applied_quote_id,
                                                          post_lower.placement_epoch));
    exec::LoadCapabilityTraceRecord cap_rec;
    cap_rec.layer_by_layer_offered = false;
    cap_rec.layer_by_layer_not_offered_reason =
        "layer_by_layer is not offered in the first run because the backend refuses layer-major on GDN, "
        "sliding-window, all-resident, and temporary loan plans, and split_passes group modeling is deferred "
        "until after first run";
    cap_rec.opened_cold_path = opened_cold_path;
    cap_rec.opened_cold_path_source = cold_opt_res.from_option ? "option" : "pick";
    trace_append_line(opt_.plan_trace_path, exec::format_load_capability_trace(cap_rec));
  }

  drafter_.clear();
  for (int d = 0; d < model_->drafters(); ++d) {
    if (d != refused) drafter_ += (drafter_.empty() ? "" : "+") + std::string(model_->drafter_name(d));
  }
  if (drafter_.empty()) drafter_ = "none";
  // Reserve ObjectTable fixed VAs (phase 2, no physical pool prewarm or weight migration) before calibration
  // rounds run prefill, so paged models with Class 5 row_result objects resolve their hidden banks cleanly.
  {
    std::string va_err;
    if (!reserve_load_resource_vas(&va_err, /*ctx_override=*/0, &loaded_layout)) {
      req.teardown_open();
      emit_trace_refusal(va_err);
      if (err) *err = va_err;
      return false;
    }
  }
  // When the expert objects are filled by the load publish, the first model execution must follow it.
  // Discard the previous load's timings before the hardware registry asks for its plain-round sample.
  has_full_width_sample_ = false;
  packed_experts_at_publish_ = calibrate_after_pack;
  if (!calibrate_after_pack) pack_reads.reset();  // the open laid its experts itself: nothing left to read
  if (calibrate_after_pack) {
    round_ms_.clear();
    round_timed_.clear();
  } else {
    std::string round_err;
    if (!time_load_rounds(&round_err)) {
      req.teardown_open();
      emit_trace_refusal(round_err);
      if (err) *err = round_err;
      return false;
    }
    has_full_width_sample_ = true;
  }
  loaded_layer_residency_ = out.winner.layer_residency;
  loaded_kv_device_positions_ = std::move(pending_kv_dev_pos);
  loaded_kv_copy_host_ = std::move(pending_kv_copy_host);
  if (!loaded_kv_device_positions_.empty()) {
    loaded_layout.n_device_positions = int32_t(loaded_kv_device_positions_.size());
    loaded_layout.device_positions_per_cache = loaded_kv_device_positions_.data();
  }
  if (!loaded_kv_copy_host_.empty()) {
    loaded_layout.n_copy_host = int32_t(loaded_kv_copy_host_.size());
    loaded_layout.copy_host_per_cache = loaded_kv_copy_host_.data();
  }
  full_session_.layout = loaded_layout;
  full_session_.size = real_loaded_size;
  full_session_.sizing_epoch = ++session_bill_epoch_;
  budget_ = plan::Budget{};
  budget_.layout = loaded_layout;
  budget_.session_bytes = full_session_.size.device;
  budget_.session_host_bytes = full_session_.size.host;
  budget_.session_host_mapped = full_session_.size.host_mapped;
  if (has_device_budget) {
    budget_.device_reserve = final_device_reserve;
    if (have_post_lower_mi && post_lower_mi.total > 0) {
      ledger_.set_budget(final_total_room);
      std::string lease_why;
      budget_.weights = ledger_.reserve("weights", "engine", post_lower_mi.weights, &lease_why);
      budget_.workspace = ledger_.reserve("workspace", "engine", post_lower_mi.workspace, &lease_why);
      budget_.sessions_room = ledger_.available();
    }
  } else {
    ledger_.set_budget(0);
  }
  plan::KvTiers host = tiers;
  host.ram = opt_.kv_ram == 0 ? -1 : opt_.kv_ram;
  host.reserved = opt_.host_reserved;
  host.ram_reserve = opt_.ram_reserve;
  host.host_keep_profile = host_keep_profile_;
  if (opt_.kv_ram == 0 || !has_device_budget) host.pageable_host = true;
  const os::HostMemory host_now = os::host_memory();
  host_ledger_.set_budget(plan::host_budget(host, host_now));
  host_pageable_budget_ = std::min(host_ledger_.budget(), plan::host_pageable_budget(host, host_now));
  budget_.host_budget = host_ledger_.budget();
  budget_.host_pageable_budget = host_pageable_budget_;
  wanted_ctx_ = opt_.max_ctx;
  loaded_open_ = build_open_opts(out.winner.gpu_layers, out.winner.gpu_experts_per_layer, opt_.max_ctx);
  loaded_open_text_ = clean_backend_opts;
  loaded_open_.options = nullptr;
  // The automatic QSA store's rounding, asked as the legacy load asks it (load_impl's reset left 0), of the model this
  // load finally opened at its context, K/V precision and backend options.  Without it qsa_rounds is false for every
  // layout: plan_for_capacity shortened a session whose positions past the split were read rounded into one reading
  // them all exactly, and a drafted load's plain probe recorded plain decoding as exact (the drafter's store exact).
  {
    flyx_open_options opened = loaded_open_;
    opened.options = loaded_open_text_.c_str();
    qsa_auto_rounded_sink_ = qsa_auto_rounding_sink(model_->desc(), opened, loaded_open_text_, opt_.max_ctx);
  }

  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    dyn_ = DynamicPlans{};
    dyn_.open = loaded_open_;
    dyn_.open_text = clean_backend_opts;
    dyn_.open.options = dyn_.open_text.c_str();
    dyn_.estimate_free = device_.mem_free;
    dyn_.estimate_total = device_.mem_total;
    dyn_.tiers = tiers;
    dyn_.experts = out.observed_after_open && out.observed_after_open->active_candidate
                       ? plan::plan_min_resident_experts(out.observed_after_open->active_candidate->placement)
                       : out.winner.gpu_experts_per_layer;
    dyn_.load_experts = dyn_.experts;
    dyn_.high = max_experts;
    dyn_.base_rows = prefill_chunk_;
    if (have_post_lower_mi) {
      dyn_.weights_at_load = post_lower_mi.weights;
      plan_weights_[dyn_.experts] = {post_lower_mi.weights, budget_.weights.bytes()};
    }
    dyn_.lease_at_load = budget_.weights.bytes();
    dyn_.workspace_at_load = budget_.workspace.bytes();
    dyn_.room_at_load = budget_.sessions_room;
    dyn_.host_at_load = host_ledger_.budget();
    dyn_.host_pageable_at_load = host_pageable_budget_;
    dyn_.widths = opt_.prefill_chunk <= 0 && !layer_major_widened_ && budget_.workspace.bytes() > 0;
    if (!workspace_at_.count(prefill_chunk_)) {
      workspace_at_[prefill_chunk_] = have_post_lower_mi ? post_lower_mi.workspace : out.winner.workspace_bytes;
    }
    const bool switch_off = opt_.plan_switch == "off" ||
                            interfaces::backend_opt_get(clean_backend_opts, "plan_switch") == "off";
    const bool cpu_cold = out.winner.cold_path == interfaces::ColdExpertPath::cpu;
    if (switch_off) {
      dyn_.off_why = "--plan-switch off";
    } else if (!api_->set_expert_residency) {
      dyn_.off_why = "the backend moves no expert residency";
    } else if (opt_.gpu_experts >= 0) {
      dyn_.off_why = "--gpu-experts gives the split";
    } else if (opt_.kv_gpu >= 0 || opt_.kv_copy_gpu >= 0) {
      dyn_.off_why = "--kv-gpu or --kv-copy-gpu gives the K/V's placement";
    } else if (!opt_.elastic_load) {
      dyn_.off_why = "the elastic load is off";
    } else if (cpu_cold) {
      dyn_.off_why = "cold experts on the CPU: the split changes the tokens";
    } else if (max_experts <= 0) {
      dyn_.off_why = "the model has no expert axis";
    } else {
      dyn_.on = true;
    }
  }

  new_planner_ = NewPlannerState{};
  deferred_return_fence_bytes_.store(0, std::memory_order_release);
  new_planner_.initialized = table != nullptr;
  new_planner_.table = std::move(table);
  new_planner_.single_plan_prices = std::move(out.built_prices);
  if (new_planner_.single_plan_prices && new_planner_.single_plan_prices->valid) {
    plan::PassRules actual_rules = new_planner_.single_plan_prices->baked.split_rules;
    actual_rules.align = std::max(1, prefill_align_);
    actual_rules.base_chunk = prefill_base();
    if (!(actual_rules == new_planner_.single_plan_prices->baked.split_rules)) {
      plan::BakedState post_baked = new_planner_.single_plan_prices->baked;
      post_baked.split_rules = actual_rules;
      plan::PassPricer post_pricer(post_baked, new_planner_speed_, plan::BatchKind::single, req.layer_work_into,
                                   new_planner_.table ? new_planner_.table->weight_buffer_slots() : req.buffer_count,
                                   req.dtypes);
      if (req.branch_points) post_pricer.set_branch_points_fn(*req.branch_points);
      if (!new_planner_stage_kernels_.empty()) post_pricer.set_stage_kernels(new_planner_stage_kernels_);
      plan::TimeSource post_time(new_planner_speed_, plan::BatchKind::single);
      plan::MoveCost post_moves(post_time);
      std::string ignored_post_missing;
      if (auto rebuilt = plan::PlanPrices::build(new_planner_.single_plan_prices->domain,
                                                 new_planner_.single_plan_prices->candidates,
                                                 new_planner_.single_plan_prices->overlays,
                                                 post_pricer, post_moves,
                                                 plan::choose, &ignored_post_missing, "load");
          rebuilt && rebuilt->valid) {
        new_planner_.single_plan_prices = std::move(*rebuilt);
      } else {
        // Post-open backend split rules diverged from the pre-open prices and
        // rebuilding against the actual rules failed: invalidate the stale
        // pre-open prices so P7 never reads prices computed for old pass rules.
        new_planner_.single_plan_prices.reset();
      }
    }
  }
  if (out.observed_after_open && out.observed_after_open->active_candidate) {
    new_planner_.active = *out.observed_after_open->active_candidate;
    for (auto& lp : new_planner_.active.placement.layers) lp.cold_path = opened_cold_path;
    new_planner_.gpu_layers = out.observed_after_open->observed_gpu_layers >= 0
                                  ? out.observed_after_open->observed_gpu_layers
                                  : out.winner.gpu_layers;
    new_planner_.epoch = out.observed_after_open->applied_epoch;
    new_planner_.quote_id = out.observed_after_open->applied_quote_id;
  } else {
    new_planner_.active.present = true;
    new_planner_.active.candidate_id = out.winner.candidate_id;
    new_planner_.active.device_bytes = have_post_lower_mi ? post_lower_mi.weights : out.winner.device_bytes;
    new_planner_.active.placement = plan::make_uniform_plan(
        std::max(1, n_layers), out.winner.gpu_layers >= n_layers, out.winner.gpu_experts_per_layer,
        out.winner.rows_per_pass, opened_cold_path, out.winner.order,
        out.picked_plan ? out.picked_plan->own_row_buffers : false);
    for (int l = 0; l < n_layers; ++l) {
      new_planner_.active.placement.layers[size_t(l)].dense_on_device = (l < out.winner.gpu_layers);
    }
    new_planner_.gpu_layers = out.winner.gpu_layers;
    new_planner_.epoch = new_planner_.table ? new_planner_.table->current_quote_version() : 1;
    new_planner_.quote_id = out.quote_id;
  }
  new_planner_.last_backend_epoch = last_observed_backend_epoch;
  if (new_planner_.table) {
    while (new_planner_.table->current_quote_version() < new_planner_.epoch) {
      new_planner_.table->advance_quote_version();
    }
    new_planner_.epoch = new_planner_.table->current_quote_version();
  }
  new_planner_.tiers = tiers;
  new_planner_.kv_dev_pos = loaded_kv_device_positions_;
  new_planner_.kv_copy_host = loaded_kv_copy_host_;
  new_planner_.current_layout = loaded_layout;
  if (!new_planner_.kv_dev_pos.empty()) {
    new_planner_.current_layout.n_device_positions = int32_t(new_planner_.kv_dev_pos.size());
    new_planner_.current_layout.device_positions_per_cache = new_planner_.kv_dev_pos.data();
  }
  if (!new_planner_.kv_copy_host.empty()) {
    new_planner_.current_layout.n_copy_host = int32_t(new_planner_.kv_copy_host.size());
    new_planner_.current_layout.copy_host_per_cache = new_planner_.kv_copy_host.data();
  }
  new_planner_.layer_residency = loaded_layer_residency_;
  new_planner_.layer_meta = std::move(last_layer_meta);
  new_planner_.shape_calc = last_shape_calc;
  new_planner_.n_layers = n_layers;
  new_planner_.max_experts = max_experts;
  new_planner_.has_device_budget = has_device_budget;
  new_planner_.exact_load = exact_load;
  if (const auto opened = exec::query_backend_abilities(api_, bm_)) new_planner_.whole_layers_fixed = opened->whole_layer_experts_fixed;
  if (exact_load && flyx_backend_has_expert_device_page_bytes(api_) &&
      last_decode_facts.memory.layers.size() == new_planner_.layer_meta.size()) {
    for (size_t l = 0; l < last_decode_facts.memory.layers.size(); ++l) {
      auto& layer = last_decode_facts.memory.layers[l];
      if (layer.experts <= 0) continue;
      auto& bytes = layer.expert_device_pages_by_count;
      for (int count = 0; count <= layer.experts; ++count) {
        uint64_t device_bytes = 0;
        if (api_->expert_device_page_bytes(bm_, int32_t(l), count, &device_bytes, nullptr) == 0)
          bytes.emplace_back(count, device_bytes);
      }
      if (calibrate_after_pack && bytes.empty()) continue;  // no legacy pages to query before packing
      new_planner_.layer_meta[l].expert_pages_movable =
          bytes.size() > 1 && bytes.front().first == 0 && bytes.back().first == layer.experts;
    }
  }
  new_planner_.pinned_load = pinned_load;
  new_planner_.vdev_abi = vdev_abi;
  new_planner_.vquant_abi = vquant_abi;
  new_planner_.dw_abi = dw_abi;
  new_planner_.open_opts_text = clean_backend_opts;
  if (have_post_lower_mi) new_planner_.last_verified_memory = post_lower_mi;

  // Open Step 4 trace writer in append mode so load-phase records already written are preserved.
  if (!opt_.plan_trace_path.empty()) {
    step4_plan_trace_ = std::make_unique<exec::PlanTraceWriter>();
    std::string trace_err;
    if (!step4_plan_trace_->open(opt_.plan_trace_path, &trace_err, /*append=*/true)) {
      log::error("flyx: %s", trace_err.c_str());
      step4_plan_trace_.reset();
    }
  }
  step4_sink_ = std::make_unique<exec::LiveMeasurementSink>();
  step4_layout_facts_.reset();
  step4_loan_facts_.reset();
  step4_decode_timings_.clear();
  step4_runtime_dtypes_ = req.dtypes;
  step4_captured_graphs_.clear();

  // Real hardware startup measurement & PlanPrices build (when backend provides ABI 90 startup probe
  // and SpeedTable was not test-injected).
  if (!new_planner_speed_injected_ && flyx_backend_has_startup_probe(api_) && bm_ && model_) {
    flyx_startup_switch_info sw{};
    if (api_->startup_query_switches) (void)api_->startup_query_switches(bm_, &sw);
    step4_moe_prefill_min_rows_ = sw.moe_prefill_min_rows;
    step4_gdn_round_max_rows_ = sw.gdn_round_max_rows > 0 ? sw.gdn_round_max_rows : -1;

    new_planner_stage_kernels_ = startup_stage_kernels();
    const std::string r0_cand_id = new_planner_.active.candidate_id;
    plan::BakedState runtime_baked;
    runtime_baked.residency = new_planner_.layer_residency;
    if (!new_planner_.layer_residency.empty()) {
      std::vector<int> sess_kv;
      sess_kv.reserve(new_planner_.layer_residency.size());
      for (const auto& lr : new_planner_.layer_residency) sess_kv.push_back(lr.kv_device_positions);
      runtime_baked.session_kv_layouts.push_back(std::move(sess_kv));
    }
    runtime_baked.shared_row_buffers = std::max(1, prefill_chunk_);
    runtime_baked.cpu_threads = std::max(1, int(std::thread::hardware_concurrency() / 2));
    runtime_baked.drafter_config = drafter_;
    runtime_baked.start_candidate_id = r0_cand_id;
    runtime_baked.end_candidate_id = r0_cand_id;
    runtime_baked.split_rules = req.split_rules;
    runtime_baked.split_rules.align = std::max(1, prefill_align_);
    runtime_baked.split_rules.base_chunk = prefill_base();
    runtime_baked.layer_static = req.layer_static;
    // Window caches occupy fixed device state. The tiered-layout quote's zero for a
    // window marks no tiered allocation, so its logical key range is still device-local.
    for (size_t l = 0; l < runtime_baked.residency.size() && l < runtime_baked.layer_static.size(); ++l) {
      if (runtime_baked.layer_static[l].sliding_window <= 0) continue;
      runtime_baked.residency[l].kv_device_positions = loaded_layout.max_ctx;
      for (auto& kv : runtime_baked.session_kv_layouts) kv[l] = loaded_layout.max_ctx;
    }
    if (flyx_backend_has_expert_prefill_copy(api_) &&
        last_decode_facts.memory.layers.size() == runtime_baked.layer_static.size()) {
      for (size_t l = 0; l < runtime_baked.layer_static.size(); ++l) {
        auto& layer = runtime_baked.layer_static[l];
        for (const auto& [count, device_bytes] : last_decode_facts.memory.layers[l].expert_device_pages_by_count) {
          std::array<uint64_t, 3> bytes{};
          int32_t min_rows = 0;
          if (api_->expert_prefill_copy(bm_, int32_t(l), count, &min_rows, bytes.data()) != 0) continue;
          layer.prefill_copy_by_resident_count.emplace_back(count, bytes);
          layer.stage_min_rows = min_rows;
          layer.separate_gate_up = layer.separate_gate_up || bytes[1] != 0;
        }
      }
    }
    runtime_baked.memory_table_version = new_planner_.table ? new_planner_.table->current_quote_version() : 1;
    runtime_baked.speed_table_version = new_planner_speed_.version;

    const auto& active_prefill = new_planner_.active.placement;
    // A hand plan or the unified execution loop (ModelTree + probe-lite + UnifiedPlanner) drives placement
    // without Track-A's post-open quote grid, 25-curve startup measurement, or PlanPrices tables: proceed directly
    // to publish_load_resource_manifest (which runs probe-lite in <100 ms and solves 2D R_home).
    const bool skip_track_a_measurement =
        !opt_.resource_plan_file.empty() || (!plan::use_new_planner() && model_ && model_->model_tree() != nullptr);
    if (skip_track_a_measurement) {
      if (opt_.verbose) {
        log::info("flyx: unified manifest path: skipping Track-A quotes, startup measurement, and PlanPrices");
      }
      step4_prices_mgr_.reset();
      new_planner_.single_plan_prices.reset();
    } else {
    QuotedPlanSet qset;
    std::vector<int> legal_probe_widths;
    const auto live_abilities = exec::query_backend_abilities(api_, bm_);
    const bool rank_request_loans = new_planner_.exact_load && opt_.gpu_experts < 0 && live_abilities &&
                                    live_abilities->move_experts_at_runtime && live_abilities->per_layer_expert_counts &&
                                    !last_decode_facts.memory.layers.empty() &&
                                    last_decode_facts.memory.layers.size() == new_planner_.layer_residency.size() &&
                                    new_planner_.layer_residency.size() == new_planner_.layer_meta.size();
    const bool backend_ladder_only = live_abilities && !live_abilities->kernel_widths.empty();
    const int max_backend_rows = live_abilities && live_abilities->max_prefill_rows > 0
                                     ? live_abilities->max_prefill_rows : backend_max_prefill_rows();
    const int engine_max_rows = new_planner_legal_max_prefill_rows(
        max_backend_rows, opt_.prefill_chunk > 0 ? opt_.prefill_chunk : opt_.max_ctx,
        std::max(1, prefill_align_));
    if (new_planner_.table) {
      exec::PostOpenQuoteGrid qgrid;
      qgrid.gpu_layers = new_planner_.gpu_layers;
      qgrid.r0_experts = plan::plan_min_resident_experts(new_planner_.active.placement);
      qgrid.shared_row_buffers = runtime_baked.shared_row_buffers;
      qgrid.committed_sessions = session_limit > 0 ? session_limit : 1;
      qgrid.start_candidate_id = r0_cand_id;
      qgrid.end_candidate_id = r0_cand_id;
      qgrid.end_order = new_planner_.active.placement.order;
      qgrid.end_cold_path = plan::plan_cold_path(new_planner_.active.placement);
      qgrid.layout = new_planner_.current_layout;
      qgrid.device_positions_per_cache = new_planner_.kv_dev_pos;
      qgrid.copy_host_per_cache = new_planner_.kv_copy_host;
      qgrid.kv_full_precision_rows = new_planner_.current_layout.strata_from;
      qgrid.r0_layer_residency = new_planner_.layer_residency;
      qgrid.keep_whole_layers = new_planner_.whole_layers_fixed;
      qgrid.layer_expert_counts.reserve(new_planner_.layer_meta.size());
      for (const auto& lm : new_planner_.layer_meta) {
        qgrid.layer_expert_counts.push_back(lm.n_experts);
        qgrid.layer_expert_quantum.push_back(lm.expert_quantum);
      }

      const int eff_align = std::max(1, prefill_align_);
      if (opt_.prefill_chunk > 0) {
        qgrid.legal_widths = {std::max(eff_align, opt_.prefill_chunk / eff_align * eff_align)};
      } else {
        qgrid.legal_widths.clear();
        for (int w = eff_align; w <= std::min(FLYX_MAX_ROWS, engine_max_rows); w += eff_align) {
          qgrid.legal_widths.push_back(w);
        }
        for (int64_t w = eff_align; w <= engine_max_rows; w *= 2) {
          qgrid.legal_widths.push_back(int(w));
        }
        if (engine_max_rows > 0 && engine_max_rows % eff_align == 0 &&
            std::find(qgrid.legal_widths.begin(), qgrid.legal_widths.end(), engine_max_rows) ==
                qgrid.legal_widths.end()) {
          qgrid.legal_widths.push_back(engine_max_rows);
        }
        if (std::find(qgrid.legal_widths.begin(), qgrid.legal_widths.end(), runtime_baked.shared_row_buffers) ==
            qgrid.legal_widths.end()) {
          qgrid.legal_widths.push_back(runtime_baked.shared_row_buffers);
        }
        if (live_abilities) {
          for (int w : live_abilities->kernel_widths) {
            if (w <= engine_max_rows && w % eff_align == 0) qgrid.legal_widths.push_back(w);
          }
          const uint64_t sequence_bytes = real_loaded_size.device * uint64_t(std::max(1, session_limit));
          int lo = 0, hi = std::min(engine_max_rows, live_abilities->max_live_prefill_rows) / eff_align;
          while (lo < hi) {
            const int mid = hi - (hi - lo) / 2;
            const auto room = exec::query_prefill_workspace(api_, bm_, mid * eff_align,
                                                            interfaces::PrefillOrder::pass_by_pass);
            if (room && room->workspace_bytes <= room->workspace_budget_bytes -
                                                     std::min(room->workspace_budget_bytes, sequence_bytes)) {
              lo = mid;
            } else {
              hi = mid - 1;
            }
          }
          if (lo > 0) qgrid.legal_widths.push_back(lo * eff_align);
        }
        for (int w : preopen_widths) {
          if (w <= engine_max_rows && w % eff_align == 0) qgrid.legal_widths.push_back(w);
        }
        std::sort(qgrid.legal_widths.begin(), qgrid.legal_widths.end());
        qgrid.legal_widths.erase(std::unique(qgrid.legal_widths.begin(), qgrid.legal_widths.end()),
                                 qgrid.legal_widths.end());
      }
      if (!rank_request_loans && max_experts > 0 && qgrid.r0_experts > 0 && opt_.gpu_experts < 0) {
        qgrid.expert_grid = {0, qgrid.r0_experts / 4, qgrid.r0_experts / 2, (3 * qgrid.r0_experts) / 4,
                             qgrid.r0_experts};
      } else {
        qgrid.expert_grid = {qgrid.r0_experts};
      }
      legal_probe_widths = qgrid.legal_widths;
      qgrid.cold_paths = {plan::plan_cold_path(new_planner_.active.placement)};
      qgrid.orders = {interfaces::PrefillOrder::pass_by_pass};
      const uint64_t r0_ws = (new_planner_.last_verified_memory && new_planner_.last_verified_memory->workspace > 0)
                                 ? new_planner_.last_verified_memory->workspace
                                 : workspace_at(runtime_baked.shared_row_buffers);
      qgrid.observe_sizing = [this, r0_ws](const plan::QuoteRequest& qr, const plan::MemoryTable::SizingInputs& si,
                                           int prior_e, int prior_w) {
        const uint64_t p_ws = (prior_w == prefill_chunk_) ? r0_ws : workspace_at(prior_w);
        return new_planner_observe_post_open_sizing(qr, si, new_planner_.gpu_layers, prior_e, p_ws);
      };
      // The experts of one layer in [from, to): the bytes a loan gives up there and the return must fence (the loan
      // quote sums them over the layers it shrinks; a layer kept whole adds none).
      qgrid.layer_expert_range_bytes = [this](size_t layer, int from, int to) -> uint64_t {
        uint64_t sum = 0;
        for (const auto& en : new_planner_.table->entries()) {
          if (en.kind != plan::MemoryEntry::Kind::moe_expert || size_t(en.layer) != layer) continue;
          if (en.expert >= from && en.expert < to && sum <= UINT64_MAX - en.bytes) sum += en.bytes;
        }
        return sum;
      };
      const auto post_snap = new_planner_live_available(has_device_budget);
      if (post_snap && post_snap->free_vram_known) {
        // The room a move may use leaves the sessions the load has yet to open their own bytes (device state and K/V),
        // so a request can always open its session after the move: the same bill the load layout reserved for them.
        uint64_t per_session = 0;
        if (api_->seq_size && bm_) {
          flyx_seq_layout sl = new_planner_.current_layout;
          sl.n_device_positions = int32_t(new_planner_.kv_dev_pos.size());
          sl.device_positions_per_cache = new_planner_.kv_dev_pos.empty() ? nullptr : new_planner_.kv_dev_pos.data();
          sl.n_copy_host = int32_t(new_planner_.kv_copy_host.size());
          sl.copy_host_per_cache = new_planner_.kv_copy_host.empty() ? nullptr : new_planner_.kv_copy_host.data();
          if (sl.max_ctx <= 0) sl.max_ctx = opt_.max_ctx;
          flyx_seq_size sz{};
          if (api_->seq_size(bm_, &sl, &sz) == 0) per_session = sz.device;
        }
        const uint64_t unopened = new_planner_sat_mul(per_session, uint64_t(std::max(1, qgrid.committed_sessions)));
        runtime_baked.device_room_for_moves =
            post_snap->free_vram > unopened ? post_snap->free_vram - unopened : uint64_t{0};
        if (opt_.verbose)
          log::info("flyx: room for moves %llu MB = free VRAM %llu MB - %llu MB for the session(s) still to open",
                    (unsigned long long)(*runtime_baked.device_room_for_moves >> 20),
                    (unsigned long long)(post_snap->free_vram >> 20), (unsigned long long)(unopened >> 20));
      }
      const exec::PostOpenQuoteReport qrep = exec::issue_post_open_quotes(*new_planner_.table, qgrid, post_snap);
      if (opt_.verbose && post_snap) {
        const uint64_t before = post_snap->device_free_before_reserve.value_or(0);
        log::info("flyx: post-open quote room: free VRAM %llu MB (%llu MB before the reserve, session bytes not yet allocated)",
                  (unsigned long long)(post_snap->free_vram >> 20), (unsigned long long)(before >> 20));
      }
      if (opt_.verbose) {
        log::info("flyx: post-open quotes: stay=%d stay_ret=%d (refused=%d) loan_out=%d loan_ret=%d (refused=%d)",
                  qrep.stay_quoted, qrep.stay_return_quoted, qrep.stay_refused, qrep.loan_outward_quoted,
                  qrep.loan_return_quoted, qrep.loan_refused);
      }
      qset = build_plans_from_table(runtime_baked, *new_planner_.table);
      if (opt_.verbose && runtime_baked.device_room_for_moves.has_value()) {
        // Every loan the grid quoted, with the bytes the room check weighed: width, residency, workspace, what its
        // shrink gives back and the return it fences.
        for (const auto& [quote_id, q] : new_planner_.table->issued_quotes()) {
          if (!q.borrow_target.has_value() || q.pre_open) continue;
          std::string why;
          const bool fits = q.fits_room_for_move(*runtime_baked.device_room_for_moves, &why);
          log::info("flyx: loan quote %d rows: workspace %llu MB, gives back %llu MB, uploads %llu MB, fences %llu MB: %s",
                    q.rows_per_pass, (unsigned long long)(q.workspace_bytes >> 20),
                    (unsigned long long)(q.download_bytes.value_or(0) >> 20),
                    (unsigned long long)(q.upload_bytes.value_or(0) >> 20),
                    (unsigned long long)(q.return_bytes.value_or(0) >> 20), fits ? "fits the room" : why.c_str());
        }
      }
      // Never retain plans the loaded backend cannot execute: pass_by_pass and the opened cold_path only.
      for (size_t i = 0; i < qset.plans.size();) {
        if (qset.plans[i].order != interfaces::PrefillOrder::pass_by_pass ||
            plan::plan_cold_path(qset.plans[i]) != plan::plan_cold_path(new_planner_.active.placement)) {
          qset.plans.erase(qset.plans.begin() + std::ptrdiff_t(i));
          qset.overlays.erase(qset.overlays.begin() + std::ptrdiff_t(i));
          qset.bills.erase(qset.bills.begin() + std::ptrdiff_t(i));
        } else {
          ++i;
        }
      }
      if (qset.plans.empty()) {
        log::warn("flyx: build_plans_from_table returned 0 plans (first quote refusal: %s)",
                  qrep.first_refusal.c_str());
      }
    }
    std::vector<plan::OffloadPlan> cand_plans = qset.plans;
    std::vector<plan::PlanTrafficOverlay> cand_overlays = qset.overlays;
    int w_max = std::max(1, prefill_chunk_);
    for (const auto& p : cand_plans) {
      w_max = std::max(w_max, p.rows_per_pass);
    }
    if (!preopen_widths.empty()) w_max = std::max(w_max, preopen_widths.back());
    if (backend_ladder_only) w_max = std::max(1, engine_max_rows);
    if (cand_plans.empty()) {
      cand_plans.push_back(plan::make_uniform_plan(n_layers, new_planner_.gpu_layers >= n_layers,
                                                   plan::plan_min_resident_experts(new_planner_.active.placement),
                                                   std::max(1, prefill_chunk_),
                                                   plan::plan_cold_path(new_planner_.active.placement),
                                                   new_planner_.active.placement.order, false));
      cand_overlays.emplace_back();
    }

    const auto pass_layers = model_->pass_layers();
    ResidencyFacts runtime_placement;
    const auto executor = shape_executor();
    executor.residency_facts(&runtime_placement, nullptr);
    runtime_baked.price_unseen_mapped_decode = runtime_placement.can_move(FLYX_WEIGHT_ROUTED_EXPERT);
    int model_layer_offset = 0;
    if (pass_layers.enabled() && api_->startup_measure_stages) {
      flyx_startup_stage_req query{};
      query.block_index = pass_layers.embed_block;
      query.force_round = FLYX_STARTUP_PASS_PLACEMENT;
      flyx_startup_stages_result placement{};
      if (api_->startup_measure_stages(bm_, &query, &placement) == 0 && placement.ok) {
        model_layer_offset = 1;
        runtime_baked.layer_static.resize(runtime_baked.residency.size());
        for (auto& layer : runtime_baked.layer_static) {
          if (layer.shared_residency_layer >= 0) ++layer.shared_residency_layer;
        }
        plan::LayerStatic embed, head;
        embed.kind = interfaces::LayerKind::embed;
        head.kind = interfaces::LayerKind::head;
        // The embedding kernel gathers selected rows directly even when its table
        // is in the layer-residency table. A streamed head needs the full matrix.
        embed.direct_weight_access = true;
        head.direct_weight_access = !runtime_placement.available;
        if (runtime_placement.available) {
          head.stream_weight_bytes = double(pass_layers.head_bytes);
        }
        if (pass_layers.tied) head.shared_residency_layer = 0;
        const bool embed_device = runtime_placement.available ? runtime_placement.current.front().dense_on_device
                                                             : placement.block_min_ms != 0;
        const bool head_device = runtime_placement.available ? runtime_placement.current.back().dense_on_device
                                                             : placement.block_max_ms != 0;
        const bool weights_resident = std::all_of(runtime_baked.residency.begin(), runtime_baked.residency.end(),
                                                   [](const auto& lr) { return lr.dense_on_device; });
        const bool dense = std::none_of(runtime_baked.layer_static.begin(), runtime_baked.layer_static.end(),
                                        [](const auto& layer) { return layer.experts > 0; });
        if (weights_resident && dense && head_device && !pass_layers.tied && real_loaded_size.host_mapped == 0 &&
            real_loaded_size.copies == 0 && real_loaded_size.strata_from >= loaded_layout.max_ctx) {
          interfaces::LayerDims dims;
          dims.weight_storage_block = pass_layers.head_block;
          runtime_baked.resident_decode_graph = plan::BakedState::ResidentDecodeGraph{
              {embed_device ? "decode_graph_device_embed" : "decode_graph_host_embed", dims,
               interfaces::WorkStage::Device::gpu, req.dtypes.kv},
              embed_device};
        }
        runtime_baked.layer_static.insert(runtime_baked.layer_static.begin(), embed);
        runtime_baked.layer_static.push_back(head);
        runtime_baked.residency.insert(runtime_baked.residency.begin(), {embed_device, 0, 0});
        if (!pass_layers.tied) runtime_baked.residency.push_back({head_device, 0, 0});
        auto add_pass_placements = [&](std::vector<plan::OffloadPlan>& candidates) {
          for (auto& p : candidates) {
            const auto cold = plan::plan_cold_path(p);
            p.layers.insert(p.layers.begin(), {embed_device, 0, cold});
            p.layers.push_back({pass_layers.tied ? embed_device : head_device, 0, cold});
            for (auto* moves : {&p.moves_before, &p.moves_after}) {
              for (auto& step : moves->steps) {
                if (step.layer >= 0) ++step.layer;
              }
            }
          }
        };
        add_pass_placements(qset.plans);
        add_pass_placements(cand_plans);
        for (auto& layout : runtime_baked.session_kv_layouts) {
          layout.insert(layout.begin(), 0);
          layout.push_back(0);
        }
        for (auto& ov : qset.overlays) {
          for (auto& overlay : ov.layer_overlays) ++overlay.layer;
        }
        for (auto& ov : cand_overlays) {
          for (auto& overlay : ov.layer_overlays) ++overlay.layer;
        }
        if (new_planner_.table) {
          using Location = plan::MemoryLocation;
          new_planner_.table->record_pass_weight(pass_layers.embed_block, pass_layers.embed_bytes,
                                                 embed_device ? Location::gpu : Location::pinned_ram);
          if (!pass_layers.tied)
            new_planner_.table->record_pass_weight(pass_layers.head_block, pass_layers.head_bytes,
                                                   head_device ? Location::gpu : Location::pinned_ram);
        }
      }
    }

    exec::TransferProbeSizes t_sizes;
    t_sizes.tiny_activation_bytes = 4096.0;
    double single_exp_b = 0.0, single_layer_b = 0.0, widest_layer_experts_b = 0.0;
    for (const auto& lm : new_planner_.layer_meta) {
      if (lm.per_expert_bytes > 0) single_exp_b = std::max(single_exp_b, double(lm.per_expert_bytes));
      if (lm.dense_bytes > 0) single_layer_b = std::max(single_layer_b, double(lm.dense_bytes));
      // The most one layer's item moves at once (the layout generator prices each layer's experts as one item): every
      // transfer and residency size a plan asks for must lie inside the sizes measured (no extrapolation beyond them).
      if (lm.per_expert_bytes > 0 && lm.n_experts > 0) {
        widest_layer_experts_b = std::max(widest_layer_experts_b, double(lm.per_expert_bytes) * double(lm.n_experts));
        // Verify stages transfer routed subsets. Measure each precision's small
        // bursts and their brackets, rather than bounding them by a full layer.
        for (int64_t count = 1; count < lm.n_experts; count *= 2)
          t_sizes.routed_expert_bytes.push_back(double(lm.per_expert_bytes) * count);
        t_sizes.routed_expert_bytes.push_back(double(lm.per_expert_bytes) * std::min(lm.top_k, lm.n_experts));
      }
    }
    t_sizes.single_expert_bytes = single_exp_b > 0.0 ? single_exp_b : (4.0 * 1024.0 * 1024.0);
    t_sizes.single_layer_bytes = single_layer_b > 0.0 ? single_layer_b : (32.0 * 1024.0 * 1024.0);
    t_sizes.max_batch_bytes =
        std::max({t_sizes.single_layer_bytes * 2.0, 64.0 * 1024.0 * 1024.0, widest_layer_experts_b});
    if (model_layer_offset) {
      t_sizes.max_batch_bytes = std::max(t_sizes.max_batch_bytes,
                                         double(std::max(pass_layers.embed_bytes, pass_layers.head_bytes)));
    }
    exec::ResidencyProbeSizes r_sizes;
    // The most any layer holds: layers an exact load placed apart hold different counts, some none.
    const int active_exp = plan::plan_max_resident_experts(new_planner_.active.placement);
    const bool probes_move_experts = dyn_.on || runtime_placement.can_move(FLYX_WEIGHT_ROUTED_EXPERT);
    if (probes_move_experts && max_experts > 0 && active_exp > 0) {
      const double ub = t_sizes.single_expert_bytes;
      r_sizes.small_shrink_bytes = ub;
      r_sizes.large_shrink_bytes = std::max(ub * double(std::max(2, active_exp / 4)), widest_layer_experts_b);
      r_sizes.small_grow_bytes = ub;
      r_sizes.large_grow_bytes = r_sizes.large_shrink_bytes;
      if (new_planner_.exact_load && flyx_backend_has_residency_layers(api_) &&
          last_decode_facts.memory.layers.size() == new_planner_.layer_residency.size()) {
        double smallest = std::numeric_limits<double>::infinity(), total = 0;
        for (size_t l = 0; l < last_decode_facts.memory.layers.size(); ++l) {
          const auto& layer = last_decode_facts.memory.layers[l];
          if (layer.shared_residency_layer >= 0 && size_t(layer.shared_residency_layer) != l) continue;
          const int held = new_planner_.layer_residency[l].resident_experts;
          if (new_planner_layer_experts_fixed(l) || held <= 0 || !layer.one_expert_bytes) continue;
          smallest = std::min(smallest, double(layer.expert_move_bytes(held, layer.previous_expert_count(held))));
          total += double(layer.expert_move_bytes(held, 0));
        }
        if (total > 0) {
          r_sizes.small_shrink_bytes = r_sizes.small_grow_bytes = smallest;
          r_sizes.large_shrink_bytes = r_sizes.large_grow_bytes = total;
          r_sizes.subdivisions = 4;
        }
      }
    }

    exec::HardwareCacheInfo hw_cache{sw.gpu_l2_cache_bytes, sw.cpu_l3_cache_bytes, {}};
    hw_cache.backend_ladder_only = backend_ladder_only;
    if (backend_ladder_only) {
      hw_cache.reported_rows = live_abilities->kernel_widths;
      hw_cache.reported_rows.insert(hw_cache.reported_rows.end(), live_abilities->graph_widths.begin(),
                                    live_abilities->graph_widths.end());
    } else {
      for (int width : legal_probe_widths) {
        if (width <= w_max) hw_cache.reported_rows.push_back(width);
      }
      for (int32_t i = 0; i < sw.n_graph_widths && i < 16; ++i) {
        if (sw.graph_widths[i] > 0) hw_cache.reported_rows.push_back(sw.graph_widths[i]);
      }
      for (int32_t i = 0; i < sw.n_stage_ranges && i < 24; ++i) {
        if (sw.stage_ranges[i].row_lo > 0) hw_cache.reported_rows.push_back(sw.stage_ranges[i].row_lo);
        if (sw.stage_ranges[i].row_hi > 0 && sw.stage_ranges[i].row_hi <= w_max) {
          hw_cache.reported_rows.push_back(sw.stage_ranges[i].row_hi);
        }
      }
    }

    auto model_inputs = [model_layer_offset](int layer, const interfaces::LayerWorkInput& in,
                                              interfaces::ExpertRowCounts& routing) {
      interfaces::LayerWorkInput full = in;
      full.layer_index = layer - model_layer_offset;
      if (model_layer_offset && in.expert_rows && in.kind == interfaces::LayerKind::transformer) {
        routing = *in.expert_rows;
        auto& rows = routing.rows_per_expert;
        if (!rows.empty()) rows.erase(rows.begin(), rows.begin() + std::min<size_t>(model_layer_offset, rows.size()));
        full.expert_rows = &routing;
      }
      return full;
    };
    auto lw_fn = [m = model_.get(), model_inputs, sk = new_planner_stage_kernels_, msw = step4_moe_prefill_min_rows_,
                  gmax = step4_gdn_round_max_rows_](int layer, const interfaces::LayerWorkInput& in) {
      interfaces::ExpertRowCounts routing;
      auto full = model_inputs(layer, in, routing);
      full.shape.moe_prefill_min_rows = msw;
      full.shape.gdn_round_max_rows = gmax;
      if (full.stage_kernels.empty() && !full.stage_kernels_ref && !sk.empty()) full.stage_kernels_ref = &sk;
      auto work = m->layer_work(full);
      work.layer_index = layer;
      return std::optional<interfaces::LayerWork>(std::move(work));
    };
    plan::LayerWorkIntoFn live_lw_into = [m = model_.get(), model_inputs, sk = new_planner_stage_kernels_,
                                          msw = step4_moe_prefill_min_rows_, gmax = step4_gdn_round_max_rows_](
                                             int layer, const interfaces::LayerWorkInput& in,
                                             interfaces::LayerWork& out_lw,
                                             std::vector<interfaces::WorkStage>* pool) -> bool {
      interfaces::ExpertRowCounts routing;
      auto full = model_inputs(layer, in, routing);
      full.shape.moe_prefill_min_rows = msw;
      full.shape.gdn_round_max_rows = gmax;
      if (full.stage_kernels.empty() && !full.stage_kernels_ref && !sk.empty()) full.stage_kernels_ref = &sk;
      if (!m->layer_work_into(full, out_lw, pool)) out_lw = m->layer_work(full);
      out_lw.layer_index = layer;
      return out_lw.valid;
    };
    const int ctx_max_probe = std::max(1, opt_.max_ctx);
    const exec::ScopesToMeasure scopes = exec::collect_scopes_to_measure(
        runtime_baked, cand_plans, lw_fn, w_max, ctx_max_probe, req.dtypes, t_sizes, r_sizes,
        /*measure_graph_capture=*/true, step4_moe_prefill_min_rows_, step4_gdn_round_max_rows_, hw_cache);

    const flyx_model_desc& mdesc = model_->desc();
    auto find_rep_block = [&mdesc](const plan::KernelScope& scope) {
      return startup_representative_block(mdesc, scope);
    };

    const int home_exp = probes_move_experts ? plan::plan_max_resident_experts(new_planner_.active.placement) : -1;
    const int probe_max_ctx = std::max(ctx_max_probe, w_max) + FLYX_MAX_ROWS;
    exec::ResidencyHomeLayers home_layers;
    if (probes_move_experts && new_planner_.exact_load && flyx_backend_has_residency_layers(api_) &&
        new_planner_.layer_residency.size() == new_planner_.layer_meta.size()) {
      const auto groups = new_planner_expert_layer_groups(model_->desc(), int(new_planner_.layer_meta.size()));
      for (size_t l = 0; l < new_planner_.layer_meta.size(); ++l) {
        home_layers.counts.push_back(new_planner_.layer_residency[l].resident_experts);
        home_layers.experts.push_back(new_planner_.layer_meta[l].n_experts);
        home_layers.group.push_back(l < groups.size() ? groups[l] : -1);
        home_layers.movable.push_back(!new_planner_layer_experts_fixed(l));
        const auto& layers = last_decode_facts.memory.layers;
        const int home = home_layers.counts.back();
        const int preceding = home > 0 && l < layers.size() ? layers[l].previous_expert_count(home) : home;
        home_layers.quantum.push_back(home - preceding);
        home_layers.unit_bytes.push_back(l < layers.size() ? layers[l].expert_move_bytes(home, preceding) : 0);
      }
      home_layers.apply = [this](const std::vector<int>& counts, flyx_residency_cost* cost) {
        const std::vector<int32_t> c32(counts.begin(), counts.end());
        return api_->set_expert_residency_layers(bm_, c32.data(), uint32_t(c32.size()), cost);
      };
    }
    exec::StartupProbeOps probe_ops = exec::make_backend_startup_probe_ops(
        api_, bm_, home_exp, nullptr, nullptr, find_rep_block, probe_max_ctx, std::move(home_layers));
    // A width the opened layout leaves no room for is measured under a layout that does: the chooser, asked for that
    // pass width, names how many experts each layer keeps, the layers give the rest to host memory (each at its own
    // count, the items the plan ranks), and the layout the load made returns after the probes.  A width no layout
    // fits is told with its bytes.
    struct WideRoom {
      std::vector<int32_t> home;     // the load layout's count of each layer
      int made_for = 0;              // the widest width the current layout was made for (0: the load layout)
      uint64_t made_margin = 0;      // the bytes beside its workspace that layout keeps free for a probe's own buffers
      bool dirty = false;            // a change of the load layout was asked (it may stand part way where the backend stopped)
      std::map<std::pair<int, uint64_t>, std::string> infeasible;
      std::vector<std::string> notes;
    };
    auto wide_room = std::make_shared<WideRoom>();
    const bool can_make_room = flyx_backend_has_residency_layers(api_) && new_planner_.exact_load && max_experts > 0 &&
                               !last_decode_facts.memory.layers.empty() &&
                               new_planner_.layer_residency.size() == new_planner_.layer_meta.size();
    if (can_make_room) {
      for (size_t l = 0; l < new_planner_.layer_residency.size(); ++l)
        wide_room->home.push_back(new_planner_.layer_meta[l].n_experts > 0
                                      ? std::min(new_planner_.layer_residency[l].resident_experts,
                                                 new_planner_.layer_meta[l].n_experts)
                                      : 0);
    }
    auto make_room_for = [this, wide_room, can_make_room, &last_decode_facts](int rows, uint64_t margin) -> bool {
      if (!can_make_room || rows <= 0) return false;
      const auto room_key = std::pair{rows, margin};
      if (wide_room->infeasible.contains(room_key)) return false;
      if (wide_room->made_for >= rows && wide_room->made_margin >= margin) return true;
      auto refuse = [&](const std::string& why) {
        // A refusal with extra margin applies only to the probe that asked for it.
        wide_room->infeasible[room_key] = why;
        wide_room->notes.push_back(std::to_string(rows) + " rows" + (margin ? " (+" + std::to_string(margin >> 20) + " MB beside the workspace)" : std::string()) + ": " + why);
        return false;
      };
      plan::PlanFacts facts = last_decode_facts;
      for (size_t l = 0; l < facts.memory.layers.size() && l < wide_room->home.size(); ++l)
        facts.memory.layers[l].experts_movable = !new_planner_layer_experts_fixed(l);
      facts.memory.reserve_pass_rows = rows;
      facts.price_unmeasured_transfers_by_bytes = true;
      const uint64_t base_budget = facts.memory.vram_budget_bytes;
      if (facts.memory.vram_budget_bytes <= margin) return refuse("the margin exceeds the device budget");
      facts.memory.vram_budget_bytes -= margin;
      for (int round = 0; round < 12; ++round) {
        plan::DecodeLayoutReport report;
        const auto layout = plan::decode_layout(facts, &report);
        if (!report.ok || layout.size() != wide_room->home.size()) {
          return refuse(std::string("no layout of resident experts leaves room: ") +
                        (report.ok ? "layer count differs" : report.refusal_reason) + " (workspace " +
                        std::to_string(report.reserved_workspace_bytes >> 20) + " MB + state " +
                        std::to_string(report.reserved_fixed_state_bytes >> 20) + " MB of " +
                        std::to_string(base_budget >> 20) + " MB device budget)");
        }
        std::vector<int32_t> counts(layout.size(), 0);
        // A layer the load kept whole is no mapped layer: its experts cannot move (the backend refuses a count for
        // it), so what its ranked items would free is made up by the next round's lower budget.
        for (size_t l = 0; l < layout.size(); ++l) {
          const int n = new_planner_.layer_meta[l].n_experts;
          counts[l] = n <= 0 ? 0 : new_planner_layer_experts_fixed(l) ? wide_room->home[l]
                                      : std::min(layout[l].resident_experts, wide_room->home[l]);
          const auto& exact = facts.memory.layers[l].expert_device_pages_by_count;
          if (!exact.empty()) {
            const auto at = std::upper_bound(exact.begin(), exact.end(), counts[l],
                                             [](int count, const auto& item) { return count < item.first; });
            counts[l] = at == exact.begin() ? 0 : std::prev(at)->first;
          }
        }
        flyx_residency_cost cost{};
        wide_room->dirty = true;
        if (const int rc = api_->set_expert_residency_layers(bm_, counts.data(), uint32_t(counts.size()), &cost);
            rc != 0) {
          return refuse("the backend refused the per-layer counts (rc " + std::to_string(rc) + "): " +
                        (api_->last_error && api_->last_error() ? api_->last_error() : ""));
        }
        const auto ws = exec::query_prefill_workspace(api_, bm_, rows, interfaces::PrefillOrder::pass_by_pass);
        if (!ws) return refuse("the backend could not size the workspace");
        if (ws->workspace_bytes + margin <= ws->workspace_budget_bytes) {
          wide_room->made_for = rows;
          wide_room->made_margin = margin;
          int lo = INT_MAX, hi = 0;
          for (size_t l = 0; l < counts.size(); ++l) {
            if (new_planner_.layer_meta[l].n_experts <= 0) continue;
            lo = std::min(lo, int(counts[l]));
            hi = std::max(hi, int(counts[l]));
          }
          wide_room->notes.push_back(std::to_string(rows) + " rows: measured with " + std::to_string(counts.size()) +
                                     " layers at " + std::to_string(lo) + ".." + std::to_string(hi) +
                                     " resident experts (workspace " + std::to_string(ws->workspace_bytes >> 20) +
                                     " MB of " + std::to_string(ws->workspace_budget_bytes >> 20) + " MB)");
          return true;
        }
        // The chooser's byte sums leave out what no layer owns; lower its budget by what is still missing.
        const uint64_t cut = ws->workspace_bytes + margin - ws->workspace_budget_bytes + (uint64_t{16} << 20);
        if (facts.memory.vram_budget_bytes <= cut) break;
        facts.memory.vram_budget_bytes -= cut;
      }
      return refuse("no layout of resident experts leaves room for the workspace");
    };
    auto restore_home = [this, wide_room]() -> bool {
      if (!wide_room->dirty) return true;
      flyx_residency_cost cost{};
      const int rc = api_->set_expert_residency_layers(bm_, wide_room->home.data(), uint32_t(wide_room->home.size()),
                                                       &cost);
      if (rc == 0) wide_room->made_for = 0, wide_room->made_margin = 0, wide_room->dirty = false;
      return rc == 0;
    };
    if (can_make_room) {
      // The free device memory after the layout changed (the caller read the load layout's).
      // A probe that ran out of memory beside the room made for its width is tried again with more beside the workspace
      // (its own inputs and outputs are no part of it).
      static constexpr uint64_t kProbeMargins[] = {0, uint64_t{128} << 20, uint64_t{512} << 20, uint64_t{1536} << 20};
      const auto query_free = probe_ops.query_free_vram;
      auto free_now = [query_free](uint64_t before) -> uint64_t { return query_free ? query_free() : before; };
      // Probes that are no width's own (transfers, residency changes, graph capture, event overhead, host contention) run
      // on the load layout: the layout made for a wide pass holds pinned host pages they need.
      auto at_home = [restore_home](auto inner) {
        return [restore_home, inner](auto&&... args) {
          restore_home();
          return inner(std::forward<decltype(args)>(args)...);
        };
      };
      if (probe_ops.measure_pcie) probe_ops.measure_pcie = at_home(probe_ops.measure_pcie);
      if (probe_ops.measure_residency) probe_ops.measure_residency = at_home(probe_ops.measure_residency);
      if (probe_ops.measure_residency_ladder)
        probe_ops.measure_residency_ladder = at_home(probe_ops.measure_residency_ladder);
      if (probe_ops.measure_graph_capture) {
        auto gc_inner = at_home(probe_ops.measure_graph_capture);
        probe_ops.measure_graph_capture = [gc_inner](int repeats) {
          auto res = gc_inner(repeats);
          if (!res.ok) {
            log::warn("flyx: graph_capture probe failed: %s (vram_skipped=%d)", res.error.c_str(),
                      int(res.vram_skipped));
          }
          return res;
        };
      }
      if (probe_ops.measure_event_overhead) probe_ops.measure_event_overhead = at_home(probe_ops.measure_event_overhead);
      if (probe_ops.measure_concurrent_ram) probe_ops.measure_concurrent_ram = at_home(probe_ops.measure_concurrent_ram);
      auto block_inner = probe_ops.measure_block_stages;
      if (block_inner)
        probe_ops.measure_block_stages = [block_inner, make_room_for, free_now, wide_room, restore_home](const plan::KernelScope& scope,
                                                                       const std::vector<std::string>& ids, int rows,
                                                                       int ctx, int repeats, uint64_t free_vram) {
          if (wide_room->made_for != 0 && rows < wide_room->made_for) restore_home();  // a width that fits the load layout is measured on it
          auto sample = block_inner(scope, ids, rows, ctx, repeats, free_vram);
          for (const uint64_t margin : kProbeMargins) {
            if (!sample.vram_skipped || !make_room_for(rows, margin)) break;
            sample = block_inner(scope, ids, rows, ctx, repeats, free_now(free_vram));
          }
          return sample;
        };
      auto fused_inner = probe_ops.measure_fused_block_stages;
      if (fused_inner)
        probe_ops.measure_fused_block_stages = [fused_inner, make_room_for, free_now, wide_room, restore_home](const plan::KernelScope& scope,
                                                                             const std::vector<std::string>& ids,
                                                                             int rows, int ctx, int repeats,
                                                                             uint64_t free_vram) {
          if (wide_room->made_for != 0 && rows < wide_room->made_for) restore_home();
          auto sample = fused_inner(scope, ids, rows, ctx, repeats, free_vram);
          for (const uint64_t margin : kProbeMargins) {
            if (!sample.vram_skipped || !make_room_for(rows, margin)) break;
            sample = fused_inner(scope, ids, rows, ctx, repeats, free_now(free_vram));
          }
          return sample;
        };
      auto kernel_inner = probe_ops.measure_kernel;
      if (kernel_inner)
        probe_ops.measure_kernel = [kernel_inner, make_room_for, free_now, wide_room, restore_home](const plan::KernelScope& scope, int rows, int ctx,
                                                                  int repeats, uint64_t free_vram) {
          if (wide_room->made_for != 0 && rows < wide_room->made_for) restore_home();
          auto res = kernel_inner(scope, rows, ctx, repeats, free_vram);
          for (const uint64_t margin : kProbeMargins) {
            if (!res.vram_skipped || !make_room_for(rows, margin)) break;
            res = kernel_inner(scope, rows, ctx, repeats, free_now(free_vram));
          }
          return res;
        };
    }
    exec::StartupMeasurementOptions probe_opts;
    probe_opts.repeats = 3;
    probe_opts.budget_ms = 300000.0;
    probe_opts.cache_dir = step4_cache_dir_;
    probe_opts.cache_id = step4_cache_id_;
    probe_opts.persist_on_success = true;
    probe_opts.measure_fused_decode = true;
    probe_opts.allow_vram_skip_wide = true;
    if (can_make_room && probe_ops.query_width_room) {
      auto query_room = probe_ops.query_width_room;
      const uint64_t release_upper_bound = uint64_t(std::max(0.0, r_sizes.large_shrink_bytes));
      // Even an empty expert placement cannot recover more than the currently movable device pages.
      probe_ops.query_width_room = [query_room, release_upper_bound](int width) {
        auto room = query_room(width);
        if (room) room->available_bytes += std::min(release_upper_bound, UINT64_MAX - room->available_bytes);
        return room;
      };
    }
    if (model_layer_offset != 0 || can_make_room) {
      for (int width : scopes.rows) {
        if (width <= w_max) probe_opts.legal_widths.push_back(width);
      }
      probe_opts.committed_sequence_device_bytes = real_loaded_size.device * uint64_t(std::max(1, session_limit));
    }
    if (rank_request_loans && r_sizes.large_shrink_bytes > 0.0) {
      const auto live = new_planner_live_available(has_device_budget);
      if (live && live->free_vram_known) {
        const uint64_t total = uint64_t(r_sizes.large_shrink_bytes);
        const uint64_t room = live->free_vram - std::min(live->free_vram, probe_opts.committed_sequence_device_bytes);
        uint64_t required = 0;
        for (int width : probe_opts.legal_widths) {
          if (width <= runtime_baked.shared_row_buffers) continue;
          const auto ws = exec::query_prefill_workspace(api_, bm_, width, interfaces::PrefillOrder::pass_by_pass);
          if (!ws || ws->workspace_bytes <= room) continue;
          const uint64_t need = ws->workspace_bytes - room;
          if (need <= total) required = std::max(required, need);
        }
        uint64_t quantum = 0;
        for (const auto& layer : last_decode_facts.memory.layers) {
          const auto& points = layer.expert_device_pages_by_count;
          for (size_t i = 1; i < points.size(); ++i)
            quantum = std::max(quantum, points[i].second - points[i - 1].second);
        }
        // A cached ladder only needs to cover physically reachable workspaces and the rounding of the final move.
        probe_opts.residency_cache_cover_bytes = required + std::min(quantum, total - required);
      }
    }

    // Track-A startup measurement + PlanPrices build (reached only when !skip_track_a_measurement).
    exec::StartupMeasurementReport startup_rep;
    bool measured = exec::run_startup_measurement(scopes, probe_ops, probe_opts, &new_planner_speed_, &startup_rep);
    log::info("flyx: wide-width room: %s (backend per-layer %d, exact load %d, max experts %d, facts layers %zu, "
              "residency %zu/%zu)",
              can_make_room ? "available" : "not available", int(flyx_backend_has_residency_layers(api_)),
              int(new_planner_.exact_load), max_experts, last_decode_facts.memory.layers.size(),
              new_planner_.layer_residency.size(), new_planner_.layer_meta.size());
    for (const std::string& note : wide_room->notes) log::info("flyx: wide-width room: %s", note.c_str());
    if (!restore_home()) {
      startup_rep.refusal_reason = "startup measurement could not return the experts to the load layout";
      measured = false;
    }
    auto write_startup_trace = [&]() {
      if (step4_plan_trace_ && step4_plan_trace_->enabled()) {
        exec::StartupTraceRecord srec;
        srec.startup_measurement_ms = startup_rep.startup_measurement_ms + preopen_prefill.startup_measurement_ms;
        srec.cache_hit = startup_rep.loaded_from_cache &&
                         startup_rep.scopes_measured + preopen_prefill.scopes_measured == 0;
        srec.layout_independent_widths = preopen_widths;
        srec.preopen_row_buffers = preopen_row_buffers;
        srec.preopen_refusal = preopen_refusal;
        srec.cache_key = exec::startup_cache_key(step4_cache_id_);
        srec.scopes_measured = startup_rep.scopes_measured + preopen_prefill.scopes_measured;
        srec.scopes_skipped_for_vram = startup_rep.scopes_skipped_for_vram;
        srec.scopes_skipped_for_vram.insert(srec.scopes_skipped_for_vram.end(),
                                           preopen_prefill.scopes_skipped_for_vram.begin(),
                                           preopen_prefill.scopes_skipped_for_vram.end());
        srec.width_shortfalls = startup_rep.width_shortfalls;
        srec.midpoints = startup_rep.midpoints;
        srec.clock_observations = std::move(preopen_prefill.clock_observations);
        srec.clock_observations.insert(srec.clock_observations.end(),
            std::make_move_iterator(startup_rep.clock_observations.begin()),
            std::make_move_iterator(startup_rep.clock_observations.end()));
        srec.remeasured_contradictions = startup_rep.remeasured_contradictions;
        srec.width_notes = wide_room->notes;
        step4_plan_trace_->write_startup(srec);
      }
    };
    if (!measured) {
      write_startup_trace();
      const std::string ref_why =
          startup_rep.refusal_reason.empty() ? "startup measurement refused" : startup_rep.refusal_reason;
      log::error("flyx: %s", ref_why.c_str());
      if (step4_plan_trace_ && step4_plan_trace_->enabled()) {
        step4_plan_trace_->write_refusal("startup_measurement", ref_why, "");
      }
      step4_clear_plan_cache();
      plan::free_plans(api_, &plans_);
      if (bm_) {
        invalidate_new_planner_wall_quotes();
        api_->close(bm_);
        bm_ = nullptr;
      }
      if (err) *err = fit_refusal_reason("unmeasured_scope", ref_why);
      return false;
    }
    // Live workspace admission has the backend's allocation granularity and
    // reserve. A width it rejects belongs in the startup trace, not in the
    // feasible candidates handed to the pricer.
    for (size_t i = 0; i < qset.plans.size();) {
      const bool short_w = std::any_of(
          startup_rep.width_shortfalls.begin(), startup_rep.width_shortfalls.end(),
          [&](const auto& room) { return room.width == qset.plans[i].rows_per_pass; });
      if (short_w) {
        qset.plans.erase(qset.plans.begin() + std::ptrdiff_t(i));
        qset.overlays.erase(qset.overlays.begin() + std::ptrdiff_t(i));
        qset.bills.erase(qset.bills.begin() + std::ptrdiff_t(i));
      } else {
        ++i;
      }
    }
    for (size_t i = 0; i < cand_plans.size();) {
      const bool short_w = std::any_of(
          startup_rep.width_shortfalls.begin(), startup_rep.width_shortfalls.end(),
          [&](const auto& room) { return room.width == cand_plans[i].rows_per_pass; });
      if (short_w) {
        cand_plans.erase(cand_plans.begin() + std::ptrdiff_t(i));
        cand_overlays.erase(cand_overlays.begin() + std::ptrdiff_t(i));
      } else {
        ++i;
      }
    }
    // Measure the serving loan lifecycle at ladder points that fit over the
    // opened weights. A streamed probe has a different allocation cost.
    {
      struct RbProbeTarget {
        uint64_t workspace_bytes = 0;
        int rows = 0;
        plan::OffloadPlan plan;
      };
      std::vector<RbProbeTarget> rb_targets;
      for (size_t qi = 0; qi < qset.plans.size(); ++qi) {
        const auto& pl = qset.plans[qi];
        const uint64_t ws_b = qi < qset.overlays.size() ? qset.overlays[qi].workspace_bytes : 0;
        if (!pl.own_row_buffers || ws_b == 0 || pl.rows_per_pass <= 0) continue;
        if (backend_ladder_only && !std::binary_search(scopes.rows.begin(), scopes.rows.end(), pl.rows_per_pass))
          continue;
        const bool dup = std::any_of(rb_targets.begin(), rb_targets.end(), [&](const RbProbeTarget& t) {
          return t.workspace_bytes == ws_b;
        });
        if (!dup) rb_targets.push_back(RbProbeTarget{ws_b, pl.rows_per_pass, pl});
      }
      // The layout generator prices every width of the ladder, not only the widths the memory table quoted.
      // A bound needs a measured point at or below the bytes it prices, so measure each ladder width that
      // takes its own row buffers (the narrowest, 384 rows, sits below the narrowest quoted width).
      {
        std::vector<int> ladder_widths = legal_probe_widths;
        if (live_abilities) {
          ladder_widths.insert(ladder_widths.end(), live_abilities->kernel_widths.begin(),
                               live_abilities->kernel_widths.end());
          ladder_widths.insert(ladder_widths.end(), live_abilities->graph_widths.begin(),
                               live_abilities->graph_widths.end());
        }
        const uint64_t sequence_bytes = real_loaded_size.device * uint64_t(std::max(1, session_limit));
        const auto room_bytes = [&](int rows) -> std::optional<uint64_t> {
          const auto room = exec::query_prefill_workspace(api_, bm_, rows, interfaces::PrefillOrder::pass_by_pass);
          if (!room || room->workspace_bytes > room->workspace_budget_bytes -
                                                   std::min(room->workspace_budget_bytes, sequence_bytes)) {
            return std::nullopt;
          }
          return room->workspace_bytes;
        };
        const auto shared_room =
            runtime_baked.shared_row_buffers > 0 ? room_bytes(runtime_baked.shared_row_buffers) : std::nullopt;
        const plan::OffloadPlan* template_plan = !rb_targets.empty()  ? &rb_targets.front().plan
                                                 : !qset.plans.empty() ? &qset.plans.front()
                                                                       : &cand_plans.front();
        std::vector<RbProbeTarget> ladder_targets;
        for (const auto& probe : exec::serving_row_buffer_probe_ladder(
                 ladder_widths, std::max(1, w_max), std::max(1, prefill_align_), shared_room.value_or(0),
                 startup_rep.width_shortfalls, room_bytes)) {
          const bool quoted = std::any_of(rb_targets.begin(), rb_targets.end(), [&](const RbProbeTarget& t) {
            return t.workspace_bytes == probe.workspace_bytes;
          });
          if (quoted) continue;
          RbProbeTarget target{probe.workspace_bytes, probe.rows, *template_plan};
          target.plan.rows_per_pass = probe.rows;
          target.plan.own_row_buffers = true;
          target.plan.order = interfaces::PrefillOrder::pass_by_pass;
          ladder_targets.push_back(std::move(target));
        }
        rb_targets.insert(rb_targets.end(), std::make_move_iterator(ladder_targets.begin()),
                          std::make_move_iterator(ladder_targets.end()));
      }
      std::sort(rb_targets.begin(), rb_targets.end(),
                [](const RbProbeTarget& a, const RbProbeTarget& b) { return a.workspace_bytes < b.workspace_bytes; });
      if (!rb_targets.empty()) {
        bool rb_measured_any = false;
        constexpr int kRbReps = 3;
        const double rb_t0 = os::now_ms();
        for (const auto& tgt : rb_targets) {
          const double bytes = double(tgt.workspace_bytes);
          const auto cached = [bytes](const auto& points) {
            return std::any_of(points.begin(), points.end(), [bytes](const auto& p) {
              return p.bytes == bytes && p.sample_count >= 2;
            });
          };
          if (cached(new_planner_speed_.serving_row_buffer_alloc_points) &&
              cached(new_planner_speed_.serving_row_buffer_free_points)) {
            ++startup_rep.scopes_reused_from_cache;
            continue;
          }
          double alloc_min = std::numeric_limits<double>::infinity();
          double alloc_max = 0.0;
          double free_min = std::numeric_limits<double>::infinity();
          double free_max = 0.0;
          int done_reps = 0;
          for (int rep = 0; rep < kRbReps; ++rep) {
            std::string low_err;
            const double t_a0 = os::now_ms();
            flyx_plan* h = step4_get_or_lower_prefill_plan(tgt.plan, tgt.rows, &low_err);
            const double alloc_ms = std::max(1e-4, os::now_ms() - t_a0);
            if (!h) {
              if (opt_.verbose) {
                log::info("flyx: temporary own_row_buffers probe skipped at %d rows (%.1f MiB): %s", tgt.rows,
                          bytes / 1048576.0, low_err.c_str());
              }
              break;
            }
            const double t_f0 = os::now_ms();
            api_->plan_free(h);
            const double free_ms = std::max(1e-4, os::now_ms() - t_f0);
            alloc_min = std::min(alloc_min, alloc_ms);
            alloc_max = std::max(alloc_max, alloc_ms);
            free_min = std::min(free_min, free_ms);
            free_max = std::max(free_max, free_ms);
            ++done_reps;
          }
          if (done_reps == kRbReps) {
            std::string diag;
            const bool ok_a = plan::record_row_buffer_point(new_planner_speed_, false, bytes, alloc_min, alloc_max,
                                                            done_reps, &diag, true);
            const bool ok_f = plan::record_row_buffer_point(new_planner_speed_, true, bytes, free_min, free_max,
                                                            done_reps, &diag, true);
            if (ok_a && ok_f) {
              ++new_planner_speed_.version;
              rb_measured_any = true;
              startup_rep.scopes_measured += 2;
              if (opt_.verbose) {
                log::info("flyx: measured own_row_buffers(%d rows, %.1f MiB): alloc=[%.2f, %.2f] ms free=[%.2f, %.2f] ms",
                          tgt.rows, bytes / 1048576.0, alloc_min, alloc_max, free_min, free_max);
              }
            }
          } else {
            startup_rep.scopes_skipped_for_vram.push_back("own_row_buffers(" + std::to_string(tgt.rows) + ")");
            break;  // wider temporary buffers require even more VRAM
          }
        }
        if (rb_measured_any) {
          startup_rep.startup_measurement_ms += std::max(0.0, os::now_ms() - rb_t0);
          if (!step4_cache_dir_.empty()) {
            const std::string model_key = exec::model_startup_cache_key(step4_cache_id_);
            (void)exec::save_model_startup_measurements(step4_cache_dir_, model_key, new_planner_speed_, nullptr);
          }
        }
      }
    }
    if (rank_request_loans && api_->startup_measure_stages) {
      flyx_memory_info opened{};
      const uint64_t shared_bytes = api_->memory(bm_, &opened) == 0 ? opened.workspace : 0;
      const auto order = new_planner_.active.placement.order;
      const double t0 = os::now_ms();
      bool measured_loan_buffers = false;
      for (const int rows : scopes.rows) {
        if (rows <= runtime_baked.shared_row_buffers || rows > engine_max_rows) continue;
        const auto room = exec::query_prefill_workspace(api_, bm_, rows, order);
        if (!room) continue;
        const double bytes = double(room->workspace_bytes);
        const auto cached = [bytes](const auto& points) {
          return std::any_of(points.begin(), points.end(), [bytes](const auto& p) {
            return p.bytes == bytes && p.sample_count >= 2;
          });
        };
        if (cached(new_planner_speed_.row_buffer_alloc_points) && cached(new_planner_speed_.row_buffer_free_points))
          continue;
        if (room->workspace_bytes > room->workspace_budget_bytes - std::min(room->workspace_budget_bytes, shared_bytes) &&
            !make_room_for(rows, shared_bytes)) {
          startup_rep.scopes_skipped_for_vram.push_back("loan_row_buffers(" + std::to_string(rows) + ")");
          continue;
        }
        flyx_startup_stage_req request{};
        request.block_index = -1;
        request.rows = rows;
        request.repeats = 5;
        request.force_round = FLYX_STARTUP_ROW_BUFFERS;
        flyx_startup_stages_result result{};
        if (api_->startup_measure_stages(bm_, &request, &result) != 0 || !result.ok || result.n_stages != 2) {
          startup_rep.scopes_skipped_for_vram.push_back("loan_row_buffers(" + std::to_string(rows) + ")");
          continue;
        }
        const auto& alloc = result.stages[0];
        const auto& release = result.stages[1];
        if (plan::record_row_buffer_point(new_planner_speed_, false, bytes, alloc.min_ms, alloc.max_ms,
                                          alloc.sample_count, nullptr) &&
            plan::record_row_buffer_point(new_planner_speed_, true, bytes, release.min_ms, release.max_ms,
                                          release.sample_count, nullptr)) {
          startup_rep.scopes_measured += 2;
          ++new_planner_speed_.version;
          measured_loan_buffers = true;
        }
      }
      if (!restore_home()) {
        write_startup_trace();
        if (err) *err = fit_refusal_reason("unknown_room", "loan buffer measurement could not restore the opened placement");
        return false;
      }
      if (measured_loan_buffers) {
        startup_rep.startup_measurement_ms += std::max(0.0, os::now_ms() - t0);
        if (!step4_cache_dir_.empty())
          (void)exec::save_model_startup_measurements(step4_cache_dir_, exec::model_startup_cache_key(step4_cache_id_),
                                                      new_planner_speed_, nullptr);
      }
    }
    const auto buf_slots = new_planner_.table ? new_planner_.table->weight_buffer_slots() : req.buffer_count;
    const bool explicit_shapes = runtime_placement.available && model_layer_offset &&
        runtime_placement.current.size() == last_decode_facts.memory.layers.size() + 2;
    if (rank_request_loans || (explicit_shapes && live_abilities)) {
      auto& facts = step4_loan_facts_.emplace();
      facts.abilities = *live_abilities;
      facts.memory.layers = last_decode_facts.memory.layers;
      facts.memory.decode_draft_cap_rows = last_decode_facts.memory.decode_draft_cap_rows;
      facts.memory.shared_row_buffers = runtime_baked.shared_row_buffers;
      facts.memory.weight_buffer_slots = buf_slots.value_or(facts.memory.weight_buffer_slots);
      facts.speed_table = new_planner_speed_;
      facts.decode_round_mix = last_decode_facts.decode_round_mix;
      if (opt_.speculative && opt_.width < 0)
        facts.decode_retry_budget_fraction = SpecController::retry_budget_fraction();
      facts.forced_width = opt_.prefill_chunk;
      for (size_t l = 0; l < facts.memory.layers.size(); ++l) {
        auto& layer = facts.memory.layers[l];
        layer.experts_movable = !new_planner_layer_experts_fixed(l);
        facts.memory.ring_slot_bytes = std::max(facts.memory.ring_slot_bytes, layer.dense_bytes);
        // A mapped device page can have no pinned mirror. A drop is free of D2H only when the backend says it has one.
        if (flyx_backend_has_expert_host_copy(api_)) {
          for (int e = 0; e < layer.experts; ++e) {
            if (api_->expert_host_copy(bm_, int32_t(l), e) != 1) {
              layer.expert_has_host_copy = false;
              break;
            }
          }
        }
      }
      if (explicit_shapes) {
        plan::PlanLayerMemory embed, head;
        embed.kind = interfaces::LayerKind::embed;
        head.kind = interfaces::LayerKind::head;
        embed.dense_bytes = pass_layers.embed_bytes;
        head.dense_bytes = pass_layers.head_bytes;
        embed.embed_row_bytes = double(embed.dense_bytes) / std::max(1, model_->desc().vocab);
        embed.direct_weight_access = runtime_baked.layer_static.front().direct_weight_access;
        head.direct_weight_access = runtime_baked.layer_static.back().direct_weight_access;
        if (pass_layers.tied) head.shared_residency_layer = 0;
        for (auto& layer : facts.memory.layers) {
          if (layer.shared_residency_layer >= 0) ++layer.shared_residency_layer;
        }
        facts.memory.layers.insert(facts.memory.layers.begin(), embed);
        facts.memory.layers.push_back(head);
        for (auto& layer : facts.memory.layers) layer.dense_movable = false;
        std::vector<LayerMove> observations;
        executor.measure_layer_moves(runtime_placement, &observations, nullptr);
        for (const auto& move : observations) {
          auto& layer = facts.memory.layers[move.layer];
          const auto kind = move.layer == 0 ? FLYX_WEIGHT_EMBED :
              move.layer + 1 == facts.memory.layers.size() ? FLYX_WEIGHT_HEAD : FLYX_WEIGHT_DENSE_LAYER;
          const auto& drop = move.cost.to_host[kind];
          const auto& bring = move.cost.to_device[kind];
          layer.dense_movable = bring.bytes > 0;
          layer.dense_has_host_copy = drop.bytes == 0;
          if (!layer.dense_movable) continue;
          layer.dense_bytes = bring.bytes;
          facts.memory.ring_slot_bytes = std::max(facts.memory.ring_slot_bytes, layer.dense_bytes);
          layer.dense_drop_ms = drop.ms;
          layer.dense_bring_in_ms = bring.ms;
        }
        for (int64_t w = 512; w <= opt_.max_ctx; w *= 2) append_prefill_workspaces(facts, int(w));
      } else {
        const auto order = new_planner_.active.placement.order;
        for (const int w : scopes.rows) {
          if (w <= facts.memory.shared_row_buffers || w > engine_max_rows) continue;
          if (const auto ws = exec::query_prefill_workspace(api_, bm_, w, order))
            facts.memory.workspaces.push_back({w, order, ws->workspace_bytes});
        }
      }
    }
    if (explicit_shapes && step4_loan_facts_) {
      const double start_probe = os::now_ms();
      auto probe_facts = *step4_loan_facts_;
      probe_facts.forced_width = 0;
      auto workspaces = std::move(probe_facts.memory.workspaces);
      std::sort(workspaces.begin(), workspaces.end(), [](const auto& a, const auto& b) { return a.bytes > b.bytes; });
      auto home = new_planner_.active.placement;
      home.layers.clear();
      for (const auto& layer : runtime_placement.current)
        home.layers.push_back({layer.dense_on_device, layer.resident_experts, opened_cold_path});
      bool added = false;
      for (const auto& ws : workspaces) {
        if (ws.order != interfaces::PrefillOrder::layer_by_layer) continue;
        const double bytes = double(ws.bytes);
        const plan::TimeSource time(new_planner_speed_, plan::BatchKind::single);
        if (time.row_buffer_alloc_ms(bytes).ok && time.row_buffer_free_ms(bytes).ok) continue;
        auto skip = [&](const std::string& reason) {
          const std::string shape = "layer_major_row_buffers(" + std::to_string(ws.rows_per_pass) + "," +
              std::to_string(ws.sub_rows) + "," + std::to_string(ws.bytes) + "): " + reason;
          startup_rep.scopes_skipped_for_vram.push_back(shape);
          if (opt_.verbose) log::info("flyx: exact workspace probe refused: %s", shape.c_str());
        };
        const auto live = new_planner_live_available(has_device_budget);
        if (!live || !live->free_vram_known) { skip("device room is unknown"); continue; }
        const uint64_t room = live->free_vram - std::min(live->free_vram, probe_opts.committed_sequence_device_bytes);
        probe_facts.memory.workspaces = {ws};
        plan::SplitInput split;
        split.pinned_move_room = live->pinned_host_budget;
        flyx_expert_move_room pool{};
        if (api_->expert_move_room && api_->expert_move_room(bm_, &pool) == 0)
          split.pinned_expert_move_room = pool.bytes;
        const auto layouts = plan::LayoutGenerator::prefill_loans(probe_facts, home, room,
                                                                  plan::make_single_key(ws.rows_per_pass), split, {});
        if (layouts.empty()) { skip("the joint placement cannot fit beside the committed sequence"); continue; }
        ForcedShape shape;
        shape.width = ws.rows_per_pass;
        shape.sub_rows = ws.sub_rows;
        shape.order = ws.order;
        for (const auto& layer : layouts.front().plan.layers)
          shape.layers.push_back({layer.dense_on_device, layer.resident_experts});
        ShapeMoveReport move;
        std::string reason;
        if (!executor.apply_residency(shape.layers, &move, &reason)) { skip(reason); continue; }
        double alloc_min = std::numeric_limits<double>::infinity(), alloc_max = 0;
        double free_min = std::numeric_limits<double>::infinity(), free_max = 0;
        constexpr int repeats = 3;
        int samples = 0;
        for (; samples < repeats; ++samples) {
          flyx_plan* handle = nullptr;
          const double start = os::now_ms();
          if (!executor.lower_prefill(shape, true, &handle, &reason)) break;
          const double allocated = os::now_ms();
          api_->plan_free(handle);
          const double alloc_ms = std::max(1e-4, allocated - start);
          const double free_ms = std::max(1e-4, os::now_ms() - allocated);
          alloc_min = std::min(alloc_min, alloc_ms);
          alloc_max = std::max(alloc_max, alloc_ms);
          free_min = std::min(free_min, free_ms);
          free_max = std::max(free_max, free_ms);
        }
        if (move.moved && !executor.apply_residency(runtime_placement.current, nullptr, err)) {
          write_startup_trace();
          return false;
        }
        if (samples != repeats) { skip(reason); continue; }
        if (plan::record_row_buffer_point(new_planner_speed_, false, bytes, alloc_min, alloc_max, samples, nullptr) &&
            plan::record_row_buffer_point(new_planner_speed_, true, bytes, free_min, free_max, samples, nullptr)) {
          startup_rep.scopes_measured += 2;
          ++new_planner_speed_.version;
          added = true;
          if (opt_.verbose) log::info("flyx: measured layer workspace (%d rows, %d sub-rows, %llu bytes)",
                                      ws.rows_per_pass, ws.sub_rows, (unsigned long long)ws.bytes);
        }
      }
      startup_rep.startup_measurement_ms += std::max(0.0, os::now_ms() - start_probe);
      if (added) {
        step4_loan_facts_->speed_table = new_planner_speed_;
        if (!step4_cache_dir_.empty())
          (void)exec::save_model_startup_measurements(step4_cache_dir_, exec::model_startup_cache_key(step4_cache_id_),
                                                      new_planner_speed_, nullptr);
      }
    }
    write_startup_trace();

    if (step4_plan_trace_ && step4_plan_trace_->enabled() &&
        last_decode_facts.memory.layers.size() == new_planner_.layer_residency.size()) {
      using Json = nlohmann::json;
      Json raw{{"type", "raw_load_facts"}, {"device", device_.name}, {"context", loaded_layout.max_ctx},
               {"prefill_shared_rows", runtime_baked.shared_row_buffers}};
      const auto& layers = last_decode_facts.memory.layers;
      const auto& residency = new_planner_.layer_residency;
      uint64_t kv_device_bytes = 0;
      raw["owners"] = Json::array();
      for (size_t l = 0; l < layers.size(); ++l) {
        const auto& layer = layers[l];
        kv_device_bytes += uint64_t(std::max(0, residency[l].kv_device_positions)) * layer.kv_bytes_per_pos;
        if (layer.shared_residency_layer >= 0 && size_t(layer.shared_residency_layer) != l) continue;
        Json visits = Json::array({l});
        for (size_t alias = 0; alias < layers.size(); ++alias)
          if (alias != l && layers[alias].shared_residency_layer == int(l)) visits.push_back(alias);
        Json chunks = Json::array();
        const int quantum = std::max(1, layer.expert_move_granularity);
        for (int begin = 0; begin < layer.experts; begin += quantum) {
          Json mirrors = Json::array();
          for (int e = begin; e < std::min(layer.experts, begin + quantum); ++e) {
            const int mirror = flyx_backend_has_expert_host_copy(api_) ? api_->expert_host_copy(bm_, int32_t(l), e) : -1;
            if (mirror < 0) mirrors.push_back(nullptr);
            else mirrors.push_back(mirror != 0);
          }
          chunks.push_back({{"begin_expert", begin}, {"host_copy_by_expert", std::move(mirrors)}});
        }
        raw["owners"].push_back({{"owner", l}, {"executed_layers", std::move(visits)},
                                 {"dense_bytes", layer.dense_bytes}, {"expert_count", layer.experts},
                                 {"bytes_per_expert", layer.one_expert_bytes}, {"move_quantum", quantum},
                                 {"expert_device_page_bytes_by_count", layer.expert_device_pages_by_count},
                                 {"opened_resident_experts", residency[l].resident_experts},
                                 {"opened_dense_on_device", residency[l].dense_on_device},
                                 {"expert_moves_available", !new_planner_layer_experts_fixed(l)},
                                 {"expert_chunks", std::move(chunks)}});
      }
      raw["session"] = {{"device_kv_payload_bytes", kv_device_bytes}, {"device_bytes", real_loaded_size.device},
                         {"host_bytes", real_loaded_size.host}, {"pinned_bytes", real_loaded_size.pinned},
                         {"committed_sessions", std::max(1, session_limit)}};
      if (flyx_memory_info live{}; api_->memory && api_->memory(bm_, &live) == 0) {
        const uint64_t reserve = plan::effective_device_reserve(live.total, os::gpu_memory_paged(), opt_.vram_reserve,
                                                               live.reserve_floor);
        raw["device_memory"] = {{"total_bytes", live.total}, {"free_bytes", live.free}, {"reserve_bytes", reserve},
                               {"allocator_floor_bytes", live.reserve_floor}, {"granularity_bytes", live.granularity},
                               {"opened_weight_bytes", live.weights}, {"opened_workspace_bytes", live.workspace},
                               {"load_budget_bytes", last_decode_facts.memory.vram_budget_bytes}};
      }
      uint64_t pinned_used = 0, pinned_cap = 0;
      if (api_->host_pinned && api_->host_pinned(&pinned_used, &pinned_cap) == 0)
        raw["host_pinned"] = {{"used_bytes", pinned_used}, {"budget_bytes", pinned_cap}};
      if (const auto live = new_planner_live_available(has_device_budget); live && live->pinned_host_budget)
        raw["host_pinned"]["room_bytes"] = *live->pinned_host_budget;
      raw["workspace"] = Json::array();
      const int cap = max_backend_rows > 0 ? std::min(max_backend_rows, opt_.max_ctx) : opt_.max_ctx;
      for (int64_t width = 1; width <= cap; width *= 2) {
        Json point{{"rows", width}, {"bytes", nullptr}};
        if (const auto ws = exec::query_prefill_workspace(api_, bm_, int(width), new_planner_.active.placement.order)) {
          point["bytes"] = ws->workspace_bytes;
          point["backend_workspace_budget_bytes"] = ws->workspace_budget_bytes;
        }
        raw["workspace"].push_back(std::move(point));
      }
      raw["pci_measurements"] = Json::array();
      using Device = interfaces::WorkStage::Device;
      for (const auto& series : new_planner_speed_.measurement_series) {
        if (series.device != Device::pcie_h2d && series.device != Device::pcie_d2h) continue;
        for (const auto& p : series.points)
          raw["pci_measurements"].push_back({{"direction", series.device == Device::pcie_h2d ? "h2d" : "d2h"},
              {"pinned", series.host_memory_class == plan::HostMemoryClass::pinned}, {"bytes", p.bytes},
              {"min_ms", p.min_ms}, {"max_ms", p.max_ms}, {"samples", p.sample_count}});
      }
      if (flyx_plan_facts rates{}; api_->plan_facts && api_->plan_facts(bm_, &rates) == 0) {
        raw["mapped_read"] = {{"cpu_threads", rates.n_ddr > 0 ? rates.ddr[0].cpu_threads : 0},
                              {"gpu_read_bytes_per_second", rates.n_ddr > 0 ? Json(rates.ddr[0].gpu_read) : Json(nullptr)},
                              {"pinned_copy_bytes_per_second", rates.link}};
      }
      raw["residency_measurements"] = Json::array();
      uint64_t max_shrink_bytes = 0;
      for (const auto& series : new_planner_speed_.residency_series) {
        const bool shrink = series.direction == plan::ResidencySeries::Direction::shrink;
        for (const auto& p : series.points) {
          if (shrink) max_shrink_bytes = std::max(max_shrink_bytes, uint64_t(p.bytes));
          raw["residency_measurements"].push_back({{"direction", shrink ? "shrink" : "grow"}, {"bytes", p.bytes},
              {"min_ms", p.min_ms}, {"max_ms", p.max_ms}, {"samples", p.sample_count}});
        }
      }
      raw["max_measured_shrink_bytes"] = max_shrink_bytes;
      raw["remap_observations"] = Json::array();
      for (const auto& p : startup_rep.residency_deltas) {
        raw["remap_observations"].push_back({{"direction", p.direction == plan::ResidencySeries::Direction::shrink ?
              "shrink" : "grow"}, {"bytes", p.bytes}, {"pages", p.pages}, {"host_mirror_present", p.host_mirror_present},
              {"remap_and_publication_est_ms", p.remap_and_pub_est_ms}, {"measured_max_ms", p.max_ms}});
      }
      raw["missing_startup_scopes"] = startup_rep.missing_scopes;
      raw["startup_scopes_skipped_for_vram"] = startup_rep.scopes_skipped_for_vram;
      trace_append_line(opt_.plan_trace_path, raw.dump());
    }

    runtime_baked.speed_table_version = new_planner_speed_.version;
    plan::PlanDomain single_dom;
    single_dom.kind = plan::BatchKind::single;
    single_dom.rows_max = std::max(1, std::max(w_max, ctx_max_probe));
    single_dom.ctx_max = std::max(1, ctx_max_probe);
    single_dom.collect_trace = (step4_plan_trace_ && step4_plan_trace_->enabled());
    single_dom.plain_mode = true;
    single_dom.compile_hot_decode = true;

    plan::PlanDomain fused_dom;
    fused_dom.kind = plan::BatchKind::fused_decode;
    fused_dom.rows_max = FLYX_MAX_ROWS;
    fused_dom.ctx_max = std::max(1, ctx_max_probe);
    fused_dom.collect_trace = single_dom.collect_trace;
    fused_dom.plain_mode = false;

    if (live_abilities && model_layer_offset && max_experts == 0 && step4_plan_trace_) {
      const auto shared = exec::query_prefill_workspace(api_, bm_, runtime_baked.shared_row_buffers,
                                                        interfaces::PrefillOrder::pass_by_pass);
      if (shared) {
        auto facts = std::move(last_decode_facts);
        facts.abilities = *live_abilities;
        // The load's own layout fixes which layers' experts can still move: a layer it kept whole is mapped to none.
        if (facts.memory.layers.size() == new_planner_.layer_residency.size() &&
            facts.memory.layers.size() == new_planner_.layer_meta.size()) {
          for (size_t l = 0; l < facts.memory.layers.size(); ++l)
            facts.memory.layers[l].experts_movable = !new_planner_layer_experts_fixed(l);
        }
        facts.speed_table = new_planner_speed_;
        facts.resident_decode_graph = runtime_baked.resident_decode_graph;
        facts.cpu_threads = runtime_baked.cpu_threads;
        facts.dtypes = req.dtypes;
        facts.split_rules = runtime_baked.split_rules;
        facts.drafter_config = runtime_baked.drafter_config;
        facts.stage_kernels = new_planner_stage_kernels_;
        facts.layer_work_into = live_lw_into;
        if (req.branch_points) facts.branch_points = *req.branch_points;
        facts.memory.layer_static = runtime_baked.layer_static;
        facts.memory.shared_row_buffers = runtime_baked.shared_row_buffers;
        facts.memory.weight_buffer_slots = buf_slots.value_or(facts.memory.weight_buffer_slots);
        for (const auto& layer : facts.memory.layers) {
          facts.memory.ring_slot_bytes = std::max(facts.memory.ring_slot_bytes, layer.dense_bytes);
        }
        plan::PlanLayerMemory embed, head;
        embed.kind = interfaces::LayerKind::embed;
        head.kind = interfaces::LayerKind::head;
        embed.dense_bytes = pass_layers.embed_bytes;
        head.dense_bytes = pass_layers.head_bytes;
        embed.embed_row_bytes = double(pass_layers.embed_bytes) / std::max(1, model_->desc().vocab);
        embed.direct_weight_access = head.direct_weight_access = true;
        if (pass_layers.tied) head.shared_residency_layer = 0;
        facts.memory.layers.insert(facts.memory.layers.begin(), embed);
        facts.memory.layers.push_back(head);
        uint64_t resident_bytes = 0;
        for (size_t l = 0; l < facts.memory.layers.size(); ++l) {
          const auto& layer = facts.memory.layers[l];
          if (layer.shared_residency_layer < 0 && runtime_baked.residency_for(int(l)).dense_on_device) {
            resident_bytes += layer.dense_bytes;
          }
          if (layer.kind == interfaces::LayerKind::transformer && layer.dense_bytes > 0) {
            facts.memory.layer_static[l].stream_weight_bytes = double(layer.dense_bytes);
          }
        }
        // The backend room already excludes the opened weights and fixed GPU allocations.
        // Add back the weights the layout generator is allowed to pack.
        facts.memory.vram_budget_bytes = shared->workspace_budget_bytes + resident_bytes;
        facts.memory.fixed_scratch_bytes = 0;
        uint64_t kv_bytes = 0;
        for (size_t l = 0; l < facts.memory.layers.size(); ++l) {
          kv_bytes += uint64_t(std::max(0, runtime_baked.residency_for(int(l)).kv_device_positions)) *
                      facts.memory.layers[l].kv_bytes_per_pos;
        }
        facts.memory.committed_state_bytes = real_loaded_size.device - std::min(real_loaded_size.device, kv_bytes);
        facts.memory.workspaces.clear();
        legal_probe_widths.insert(legal_probe_widths.end(), facts.abilities.graph_widths.begin(),
                                  facts.abilities.graph_widths.end());
        legal_probe_widths.push_back(facts.memory.shared_row_buffers);
        std::sort(legal_probe_widths.begin(), legal_probe_widths.end());
        legal_probe_widths.erase(std::unique(legal_probe_widths.begin(), legal_probe_widths.end()),
                                 legal_probe_widths.end());
        facts.abilities.kernel_widths.clear();
        for (int w : legal_probe_widths) {
          const auto ws = exec::query_prefill_workspace(api_, bm_, w, interfaces::PrefillOrder::pass_by_pass);
          if (ws) {
            facts.abilities.kernel_widths.push_back(w);
            facts.memory.workspaces.push_back({w, interfaces::PrefillOrder::pass_by_pass, ws->workspace_bytes});
          }
        }
        step4_layout_facts_.emplace(std::move(facts));
      }
    }
    plan::PassPricer single_pricer(runtime_baked, new_planner_speed_, plan::BatchKind::single, live_lw_into,
                                   buf_slots, req.dtypes);
    if (req.branch_points) single_pricer.set_branch_points_fn(*req.branch_points);
    single_pricer.set_stage_kernels(new_planner_stage_kernels_);
    plan::TimeSource single_ts(new_planner_speed_, plan::BatchKind::single);
    plan::MoveCost single_moves(single_ts);

    std::string build_missing;
    const double t0_build = os::now_ms();
    auto built_single =
        plan::PlanPrices::build(single_dom, cand_plans, cand_overlays, single_pricer, single_moves, plan::choose,
                                &build_missing, "load");
    const double build_ms = std::max(0.0, os::now_ms() - t0_build);
    const auto& active_prefill = new_planner_.active.placement;
    if (!built_single || !built_single->valid) {
      const std::string ref_why =
          build_missing.empty() ? "PlanPrices::build refused after startup measurement" : build_missing;
      if (!opt_.resource_plan_file.empty()) {
        // Hand plan skipped startup measurement (d4341d7a0); nothing consumes PlanPrices when a hand plan drives
        // placement, so skip PlanPrices::build and proceed directly to publish_load_resource_manifest.
        log::info("flyx: hand plan given: skipping PlanPrices::build (%s)", ref_why.c_str());
        step4_prices_mgr_.reset();
        step4_runtime_baked_ = runtime_baked;
      } else {
        log::error("flyx: %s", ref_why.c_str());
        if (step4_plan_trace_ && step4_plan_trace_->enabled()) {
          step4_plan_trace_->write_refusal("prices_build", ref_why, "");
        }
        step4_clear_plan_cache();
        plan::free_plans(api_, &plans_);
        if (bm_) {
          invalidate_new_planner_wall_quotes();
          api_->close(bm_);
          bm_ = nullptr;
        }
        if (err) *err = fit_refusal_reason("unmeasured_scope", ref_why);
        return false;
      }
    } else {

    // Shared stay plans fit the placement and workspace already opened.
    // Lower their exact programs now so a first prefill only looks up the handle.
    for (const auto& candidate : built_single->merged_candidates) {
      const auto& p = candidate.plan;
      if (p.own_row_buffers || p.rows_per_pass > prefill_chunk_ ||
          plan::plan_min_resident_experts(p) != plan::plan_min_resident_experts(active_prefill) ||
          plan::plan_cold_path(p) != plan::plan_cold_path(active_prefill) ||
          p.order != active_prefill.order) continue;
      std::string lower_error;
      if (!step4_get_or_lower_prefill_plan(p, p.rows_per_pass, &lower_error) && opt_.verbose)
        log::info("flyx: prefill plan of %d rows was not prepared at load (%s)", p.rows_per_pass, lower_error.c_str());
    }

    auto make_fused_cands = [](const QuotedPlanSet& src, const std::string& start_id) {
      std::pair<std::vector<plan::OffloadPlan>, std::vector<plan::PlanTrafficOverlay>> out;
      std::vector<std::pair<std::pair<int, interfaces::ColdExpertPath>, size_t>> chosen;
      for (size_t i = 0; i < src.plans.size(); ++i) {
        const auto& pl = src.plans[i];
        if (pl.own_row_buffers || pl.order != interfaces::PrefillOrder::pass_by_pass) continue;
        const auto key = std::make_pair(plan::plan_min_resident_experts(pl), plan::plan_cold_path(pl));
        const std::string& cid = (i < src.overlays.size()) ? src.overlays[i].outward_quote.candidate_id : std::string();
        auto it = std::find_if(chosen.begin(), chosen.end(), [&](const auto& p) { return p.first == key; });
        if (it == chosen.end()) {
          chosen.emplace_back(key, i);
        } else {
          const std::string& prev_cid =
              (it->second < src.overlays.size()) ? src.overlays[it->second].outward_quote.candidate_id : std::string();
          if (!start_id.empty() && cid == start_id && prev_cid != start_id) {
            it->second = i;
          }
        }
      }
      for (const auto& [_, idx] : chosen) {
        for (int r = 1; r <= FLYX_MAX_ROWS; ++r) {
          plan::OffloadPlan fp = src.plans[idx];
          fp.rows_per_pass = r;
          fp.own_row_buffers = false;
          fp.order = interfaces::PrefillOrder::pass_by_pass;
          out.first.push_back(std::move(fp));
          out.second.push_back(idx < src.overlays.size() ? src.overlays[idx] : plan::PlanTrafficOverlay{});
        }
      }
      return out;
    };
    std::shared_ptr<const plan::PlanPrices> fused_ptr;
    const auto fused_cands = make_fused_cands(qset, r0_cand_id);
    double fused_build_ms = 0.0;
    if (!fused_cands.first.empty()) {
      plan::PassPricer fused_pricer(runtime_baked, new_planner_speed_, plan::BatchKind::fused_decode,
                                    live_lw_into, buf_slots, req.dtypes);
      if (req.branch_points) fused_pricer.set_branch_points_fn(*req.branch_points);
      fused_pricer.set_stage_kernels(new_planner_stage_kernels_);
      plan::TimeSource fused_ts(new_planner_speed_, plan::BatchKind::fused_decode);
      plan::MoveCost fused_moves(fused_ts);
      std::string fused_missing;
      const double t0_fused = os::now_ms();
      if (auto bf = plan::PlanPrices::build(fused_dom, fused_cands.first, fused_cands.second, fused_pricer, fused_moves,
                                            plan::choose, &fused_missing, "load");
          bf && bf->valid) {
        fused_build_ms = std::max(0.0, os::now_ms() - t0_fused);
        fused_ptr = std::make_shared<plan::PlanPrices>(std::move(*bf));
      } else if (!fused_missing.empty()) {
        log::warn("flyx: fused_decode PlanPrices::build refused: %s", fused_missing.c_str());
      }
    }
    new_planner_.single_plan_prices = std::move(*built_single);
    if (step4_plan_trace_ && step4_plan_trace_->enabled()) {
      step4_plan_trace_->write_prices_built(*new_planner_.single_plan_prices, build_ms);
      if (fused_ptr) step4_plan_trace_->write_prices_built(*fused_ptr, fused_build_ms);
    }
    step4_runtime_baked_ = runtime_baked;
    step4_prices_mgr_ = std::make_unique<exec::PlanPricesManager>();
    auto single_ptr = std::make_shared<plan::PlanPrices>(*new_planner_.single_plan_prices);
    const auto saved_plans = single_ptr->candidates;
    const auto saved_overlays = single_ptr->overlays;
    const auto saved_fused_plans = fused_cands.first;
    const auto saved_fused_overlays = fused_cands.second;
    const auto saved_sk = new_planner_stage_kernels_;
    const auto saved_lw_into = live_lw_into;
    const auto saved_bp = req.branch_points;
    const auto saved_dtypes = req.dtypes;
    step4_prices_mgr_->start(
        [saved_plans, saved_overlays, saved_fused_plans, saved_fused_overlays, saved_sk, saved_lw_into, saved_bp,
         saved_dtypes, buf_slots, single_dom,
         fused_dom](const plan::BakedState& b, const plan::SpeedTable& sp, const std::string& reason) {
          exec::PlanPricesManager::BuildResult br;
          const double t0 = os::now_ms();
          plan::PassPricer pr(b, sp, plan::BatchKind::single, saved_lw_into, buf_slots, saved_dtypes);
          if (saved_bp) pr.set_branch_points_fn(*saved_bp);
          if (!saved_sk.empty()) pr.set_stage_kernels(saved_sk);
          plan::TimeSource ts(sp, plan::BatchKind::single);
          plan::MoveCost mv(ts);
          std::string miss;
          auto sp_opt = plan::PlanPrices::build(single_dom, saved_plans, saved_overlays, pr, mv, plan::choose, &miss,
                                                reason);
          if (!sp_opt || !sp_opt->valid) {
            br.ok = false;
            br.refusal_reason = miss.empty() ? "PlanPrices rebuild refused" : miss;
            br.build_ms = std::max(0.0, os::now_ms() - t0);
            return br;
          }
          br.single = std::make_shared<plan::PlanPrices>(std::move(*sp_opt));
          plan::PassPricer fpr(b, sp, plan::BatchKind::fused_decode, saved_lw_into, buf_slots, saved_dtypes);
          if (saved_bp) fpr.set_branch_points_fn(*saved_bp);
          if (!saved_sk.empty()) fpr.set_stage_kernels(saved_sk);
          plan::TimeSource fts(sp, plan::BatchKind::fused_decode);
          plan::MoveCost fmv(fts);
          std::string fmiss;
          if (!saved_fused_plans.empty()) {
            if (auto fp_opt = plan::PlanPrices::build(fused_dom, saved_fused_plans, saved_fused_overlays, fpr, fmv,
                                                      plan::choose, &fmiss, reason);
                fp_opt && fp_opt->valid) {
              br.fused = std::make_shared<plan::PlanPrices>(std::move(*fp_opt));
            }
          }
          br.ok = true;
          br.build_ms = std::max(0.0, os::now_ms() - t0);
          return br;
        },
        /*debounce_ms=*/25);
    step4_prices_mgr_->publish_initial(runtime_baked, std::move(single_ptr), std::move(fused_ptr), "load", build_ms);
    }  // else (built_single valid)
    }  // else (measurement + PlanPrices::build)
    if (bm_ != resource_plan_bm_ || active_resource_phase_ < 0 || active_resource_phase_ == 3) {
      const bool published = publish_load_resource_manifest(
          err, /*publish_initial_decode=*/!hand_plan_.has_value() && !forced_.active, calibrate_after_pack,
          pack_reads ? pack_reads->abi() : nullptr);
      if (pack_reads) {  // the load's reads: the open's and the packing's, one reader's record
        load_reads_ = pack_reads->record();
        const LoadReads::Report& r = load_reads_.report;
        if (opt_.verbose && (r.reads || r.resident || r.failed))
          log::info("flyx: load reads (open and expert packing): %s", pack_reads->what().c_str());
        pack_reads.reset();
      }
      if (!published) return false;
    }
    pack_reads.reset();  // a load published before (no phase 2 here) reads nothing more
    if (calibrate_after_pack && !has_full_width_sample_) {
      if (err) *err = resource_plan_error_.empty() ? "expert objects need a feasible load plan before calibration"
                                                  : resource_plan_error_;
      return false;
    }
    // Defer the decode plan until decode starts when a hand plan or forced prefill shape will run
    // first, avoiding an unnecessary decode->prefill layout switch of resident weights at load.
    if (active_resource_phase_ == 2 && !default_resource_layers_.empty() &&
        !hand_plan_.has_value() && !forced_.active && !ensure_decode_resource_plan(err))
      return false;

    // Block probes do not exercise embedding, the full prefill program, and
    // first-token sampling together. Use the regular calibration prompt on
    // device-resident loads, where warming it requires no weight transfers.
    const size_t plain = plain_round();
    const int warm_rows = std::min(prefill_chunk_, prompt_limit(opt_.max_ctx));
    if (!calibrate_after_pack && opt_.warm_prefill && active_resource_phase_ != 0 && has_device_budget && new_planner_.gpu_layers >= n_layers &&
        plan::plan_min_resident_experts(active_prefill) >= max_experts && plain < plans_.rounds.size() &&
        warm_rows > 0) {
      auto prompt = calibration_prompt();
      if (!prompt.empty()) {
        prompt.resize(std::min(prompt.size(), size_t(warm_rows)));
        const int rc = spec::warm_rounds(api_, bm_, plans_.prefill, prefill_chunk_, {plans_.rounds[plain]}, prompt, 0,
                                        final_device_reserve);
        std::string lost;
        if (rc == FLYX_ERR_DEVICE || device_failed(&lost)) return err ? round_refused(FLYX_ERR_DEVICE, err) : false;
        if (opt_.verbose) {
          if (rc == 0) log::info("flyx: prefill warm-up ran a %zu-token calibration prompt", prompt.size());
          else {
            const char* detail = api_->last_error ? api_->last_error() : nullptr;
            log::info("flyx: prefill warm-up stopped (%s)", detail && *detail ? detail : "backend refused");
          }
        }
      }
    }
  } else if (new_planner_.single_plan_prices && new_planner_.single_plan_prices->valid) {
    // Test-injected SpeedTable path: publish prebuilt PlanPrices into PlanPricesManager
    // with live debounced rebuild callback (zero extra load trace lines).
    step4_runtime_baked_ = new_planner_.single_plan_prices->baked;
    if (step4_runtime_baked_->session_kv_layouts.empty() && !new_planner_.layer_residency.empty()) {
      std::vector<int> sess_kv;
      sess_kv.reserve(new_planner_.layer_residency.size());
      for (const auto& lr : new_planner_.layer_residency) sess_kv.push_back(lr.kv_device_positions);
      step4_runtime_baked_->session_kv_layouts.push_back(std::move(sess_kv));
    }
    step4_prices_mgr_ = std::make_unique<exec::PlanPricesManager>();
    auto single_ptr = std::make_shared<plan::PlanPrices>(*new_planner_.single_plan_prices);
    const auto saved_plans = single_ptr->candidates;
    const auto saved_overlays = single_ptr->overlays;
    std::vector<plan::OffloadPlan> saved_fused_plans;
    std::vector<plan::PlanTrafficOverlay> saved_fused_overlays;
    {
      const std::string start_id = step4_runtime_baked_->start_candidate_id.value_or(std::string());
      std::vector<std::pair<std::pair<int, interfaces::ColdExpertPath>, size_t>> chosen;
      for (size_t i = 0; i < saved_plans.size(); ++i) {
        const auto& pl = saved_plans[i];
        if (pl.own_row_buffers || pl.order != interfaces::PrefillOrder::pass_by_pass) continue;
        const auto key = std::make_pair(plan::plan_min_resident_experts(pl), plan::plan_cold_path(pl));
        const std::string& cid =
            (i < saved_overlays.size()) ? saved_overlays[i].outward_quote.candidate_id : std::string();
        auto it = std::find_if(chosen.begin(), chosen.end(), [&](const auto& p) { return p.first == key; });
        if (it == chosen.end()) {
          chosen.emplace_back(key, i);
        } else {
          const std::string& prev_cid = (it->second < saved_overlays.size())
                                            ? saved_overlays[it->second].outward_quote.candidate_id
                                            : std::string();
          if (!start_id.empty() && cid == start_id && prev_cid != start_id) {
            it->second = i;
          }
        }
      }
      for (const auto& [_, idx] : chosen) {
        for (int r = 1; r <= FLYX_MAX_ROWS; ++r) {
          plan::OffloadPlan fp = saved_plans[idx];
          fp.rows_per_pass = r;
          fp.own_row_buffers = false;
          fp.order = interfaces::PrefillOrder::pass_by_pass;
          saved_fused_plans.push_back(std::move(fp));
          saved_fused_overlays.push_back(
              idx < saved_overlays.size() ? saved_overlays[idx] : plan::PlanTrafficOverlay{});
        }
      }
    }
    const auto saved_dom = single_ptr->domain;
    plan::PlanDomain fused_dom = saved_dom;
    fused_dom.kind = plan::BatchKind::fused_decode;
    fused_dom.rows_max = FLYX_MAX_ROWS;
    const auto saved_sk = new_planner_stage_kernels_;
    const auto saved_lw_into = req.layer_work_into;
    const auto saved_bp = req.branch_points;
    const auto saved_dtypes = req.dtypes;
    const auto buf_slots = new_planner_.table ? new_planner_.table->weight_buffer_slots() : req.buffer_count;
    std::shared_ptr<const plan::PlanPrices> fused_ptr;
    {
      plan::PassPricer fpr(*step4_runtime_baked_, new_planner_speed_, plan::BatchKind::fused_decode, saved_lw_into,
                           buf_slots, saved_dtypes);
      if (saved_bp) fpr.set_branch_points_fn(*saved_bp);
      if (!saved_sk.empty()) fpr.set_stage_kernels(saved_sk);
      plan::TimeSource fts(new_planner_speed_, plan::BatchKind::fused_decode);
      plan::MoveCost fmv(fts);
      std::string fmiss;
      if (!saved_fused_plans.empty()) {
        if (auto fp_opt = plan::PlanPrices::build(fused_dom, saved_fused_plans, saved_fused_overlays, fpr, fmv,
                                                  plan::choose, &fmiss, "load");
            fp_opt && fp_opt->valid) {
          fused_ptr = std::make_shared<plan::PlanPrices>(std::move(*fp_opt));
        }
      }
    }
    step4_prices_mgr_->start(
        [saved_plans, saved_overlays, saved_fused_plans, saved_fused_overlays, saved_dom, fused_dom, saved_sk,
         saved_lw_into, saved_bp, saved_dtypes,
         buf_slots](const plan::BakedState& b, const plan::SpeedTable& sp, const std::string& reason) {
          exec::PlanPricesManager::BuildResult br;
          const double t0 = os::now_ms();
          plan::PassPricer pr(b, sp, plan::BatchKind::single, saved_lw_into, buf_slots, saved_dtypes);
          if (saved_bp) pr.set_branch_points_fn(*saved_bp);
          if (!saved_sk.empty()) pr.set_stage_kernels(saved_sk);
          plan::TimeSource ts(sp, plan::BatchKind::single);
          plan::MoveCost mv(ts);
          std::string miss;
          auto sp_opt =
              plan::PlanPrices::build(saved_dom, saved_plans, saved_overlays, pr, mv, plan::choose, &miss, reason);
          if (!sp_opt || !sp_opt->valid) {
            br.ok = false;
            br.refusal_reason = miss.empty() ? "PlanPrices rebuild refused" : miss;
            br.build_ms = std::max(0.0, os::now_ms() - t0);
            return br;
          }
          br.single = std::make_shared<plan::PlanPrices>(std::move(*sp_opt));
          plan::PassPricer fpr(b, sp, plan::BatchKind::fused_decode, saved_lw_into, buf_slots, saved_dtypes);
          if (saved_bp) fpr.set_branch_points_fn(*saved_bp);
          if (!saved_sk.empty()) fpr.set_stage_kernels(saved_sk);
          plan::TimeSource fts(sp, plan::BatchKind::fused_decode);
          plan::MoveCost fmv(fts);
          std::string fmiss;
          if (!saved_fused_plans.empty()) {
            if (auto fp_opt = plan::PlanPrices::build(fused_dom, saved_fused_plans, saved_fused_overlays, fpr, fmv,
                                                      plan::choose, &fmiss, reason);
                fp_opt && fp_opt->valid) {
              br.fused = std::make_shared<plan::PlanPrices>(std::move(*fp_opt));
            }
          }
          br.ok = true;
          br.build_ms = std::max(0.0, os::now_ms() - t0);
          return br;
        },
        /*debounce_ms=*/25);
    step4_prices_mgr_->publish_initial(*step4_runtime_baked_, std::move(single_ptr), std::move(fused_ptr), "load", 0.0);
  } else {
    step4_prices_mgr_.reset();
    step4_runtime_baked_.reset();
    const std::string ref_why =
        "no PlanPrices built: backend lacks startup_probe and no SpeedTable was supplied";
    log::error("flyx: %s", ref_why.c_str());
    if (step4_plan_trace_ && step4_plan_trace_->enabled()) {
      step4_plan_trace_->write_refusal("prices_build", ref_why, "");
    }
    step4_clear_plan_cache();
    plan::free_plans(api_, &plans_);
    if (bm_) {
      invalidate_new_planner_wall_quotes();
      api_->close(bm_);
      bm_ = nullptr;
    }
    if (err) *err = fit_refusal_reason("unmeasured_scope", ref_why);
    return false;
  }

  // The unified load's device growth is behind it here (the manifest's publish, the decode plan, the warm-up): its
  // committed sessions are checked once more at one live memory report, at the bill reserve_session leases, and the
  // device ledger is set to the room that report leaves them.  The ledger above was the device's total less the reserve
  // at post_lower_mi, read before the rounds were timed: it counted neither other programs nor the runtime nor what the
  // publish and the warm-up took since.  Fixed weights (GDN, QSA, PLE) are in `free` and the sessions' unpaged bytes in
  // seq_size; what a session grows past them later is the allocator's.
  if (unified_manifest_load && has_device_budget && api_->memory) {
    const auto refuse_at_tail = [&](const std::string& r) {
      emit_trace_refusal(r);
      if (err) *err = r;
      clear_unified_runtime();
      req.teardown_open();
      // A later open at the same address must publish its own plan, not find this one's.
      resource_plan_bm_ = nullptr;
      active_resource_phase_ = -1;
      budget_ = plan::Budget{};  // the weights' and workspace's leases go back before the budget does
      ledger_.set_budget(0);
      host_ledger_.set_budget(0);
      host_pageable_budget_ = 0;
      return false;
    };
    // The sessions made and owned now, read before the report (each one they count made is in its `free`).
    const exec::SessionCounts counts = session_counts();
    flyx_memory_info live{};
    if (api_->memory(bm_, &live) != 0)
      return refuse_at_tail(api_->last_error() ? api_->last_error() : "memory() failed at the end of the load");
    if (live.total > 0) {
      flyx_seq_size live_size{};
      if (api_->seq_size(bm_, &full_session_.layout, &live_size) != 0)
        return refuse_at_tail(api_->last_error() ? api_->last_error() : "seq_size failed at the end of the load");
      live_size = as_loaded_session(live_size);
      // The committed sessions at this report: N = max(1, --sessions), the first at B1 (the paged K/V slots' owner)
      // and each other at Bn, every tier from the same two dry builds of the loaded layout (exec::CommittedSessionBills)
      // that prefill_budgets prices the load's R_home and its later budgets with.
      exec::CommittedSessionBills bills;
      std::string bills_why;
      if (!probe_session_bills(full_session_.layout, &bills, &bills_why))
        return refuse_at_tail("the committed sessions' bills at the end of the load: " + bills_why);
      plan::SessionRoomInputs base;
      base.total = live.total;
      base.free = live.free;
      base.reserve = exec::session_device_reserve(live.total, os::gpu_memory_paged(), opt_.vram_reserve,
                                                  live.reserve_floor, device_.reserve_floor, live.granularity);
      base.leased = ledger_.used();
      const exec::CommittedRoom committed = exec::committed_session_room(base, bills, counts);
      const plan::SessionRoomInputs& in = committed.in;
      const plan::SessionRoom& room = committed.room;
      // "2 sessions (the first 0.31 GB, each other 0.94 GB)": a tier's pending sessions and what each is priced at.
      const auto sessions_text = [](const exec::PendingSessions& p, uint64_t first, uint64_t additional) {
        const int n = p.sessions;
        std::string t = std::to_string(n) + " session" + (n == 1 ? "" : "s");
        if (p.owner_taken || first == additional) return t + " of " + gb(p.owner_taken ? additional : first);
        if (n == 1) return t + " of " + gb(first);
        return t + " (the first " + gb(first) + ", each other " + gb(additional) + ")";
      };
      if (!committed.fits()) {
        const std::string held = plan::held_note(plan::held_of(live));
        return refuse_at_tail(fit_refusal_reason(
            "vram", "the load leaves its sessions too little GPU memory: " +
                        sessions_text(committed.pending, bills.first_device, bills.additional_device) +
                        " at " + std::to_string(full_session_.layout.max_ctx) + " tokens need " +
                        gb(committed.need) + ", " + gb(in.free) + " free less " + gb(in.reserve) +
                        " kept free (the larger of --vram-reserve and the device's floor) leaves " + gb(room.room) +
                        ", " + gb(committed.shortfall) + " short" + (held.empty() ? "" : " (" + held + ")")));
      }
      // Host memory: each session leases its host bytes, and their unmapped part, from the host ledgers (a lease held
      // there now is not pending again); its page-locked bytes come out of what the process may still pin, whose live
      // usage holds every session already made.  Each tier counts the sessions once.
      const exec::PendingSessions host_pending =
          exec::pending_sessions(bills, counts.committed, counts.leased, counts.paged_owners > 0);
      if (const uint64_t avail = host_ledger_.available(); host_pending.host > avail)
        return refuse_at_tail(fit_refusal_reason(
            "combined_host", "the load leaves its sessions too little host memory: " +
                                 sessions_text(host_pending, bills.first_host, bills.additional_host) +
                                 " need " + gb(host_pending.host) + " of it, " + gb(avail) + " left of " +
                                 gb(host_ledger_.budget()) + " (--kv-ram GB gives more)"));
      const uint64_t pg_used = host_unmapped_in_use();
      const uint64_t pg_avail = host_pageable_budget_ > pg_used ? host_pageable_budget_ - pg_used : 0;
      if (host_pending.unmapped > pg_avail)
        return refuse_at_tail(fit_refusal_reason(
            "pageable_host", "the load leaves its sessions too little process memory: " +
                                 sessions_text(host_pending, bills.first_unmapped, bills.additional_unmapped) +
                                 " need " + gb(host_pending.unmapped) + " of it, " + gb(pg_avail) + " left"));
      if (uint64_t pinned_usage = 0, pinned_cap = 0;
          api_->host_pinned && api_->host_pinned(&pinned_usage, &pinned_cap) == 0 && pinned_cap > 0) {
        const uint64_t pinned_room = pinned_cap > pinned_usage ? pinned_cap - pinned_usage : 0;
        if (committed.pending.pinned > pinned_room)
          return refuse_at_tail(fit_refusal_reason(
              "pinned_host", "the load leaves its sessions too little page-locked host memory: " +
                                 sessions_text(committed.pending, bills.first_pinned, bills.additional_pinned) +
                                 " pin " + gb(committed.pending.pinned) + ", " + gb(pinned_usage) + " held of " +
                                 gb(pinned_cap) + " the process may pin"));
      }
      full_session_.size = live_size;
      full_session_.sizing_epoch = ++session_bill_epoch_;
      store_session_bills(bills, full_session_.sizing_epoch);
      budget_.session_bytes = live_size.device;
      budget_.session_host_bytes = live_size.host;
      budget_.session_host_mapped = live_size.host_mapped;
      budget_.device_reserve = in.reserve;
      budget_.held = plan::held_of(live);
      ledger_.set_budget(room.ledger_budget);
      budget_.sessions_room = ledger_.available();
      {
        std::lock_guard<std::mutex> lock(plan_mu_);
        dyn_.room_at_load = budget_.sessions_room;
      }
      if (opt_.verbose) {
        log::info("flyx: GPU memory for the sessions at the end of the load: %s free less %s kept free leaves %s, "
                  "%d of %s committed",
                  gb(in.free).c_str(), gb(in.reserve).c_str(), gb(room.room).c_str(), in.sessions,
                  gb(in.session_bill).c_str());
        const auto mib = [](uint64_t bytes) { return double(bytes) / double(1ull << 20); };
        log::info("flyx: session room reconciliation: free %.1f MiB paged_device %.1f MiB reclaimable %.1f MiB "
                  "reserve %.1f MiB need %.1f MiB room %.1f MiB shortfall %.1f MiB",
                  mib(live.free), mib(live.paged_device), mib(live.reclaimable_device), mib(in.reserve),
                  mib(committed.need), mib(room.room), mib(committed.shortfall));
      }
    }
  }

  if (opt_.plan_shadow && !unified_manifest_load_ && api_->plan_facts && api_->estimate_load) {
    PlanShadow::LoadState ps;
    ps.api = api_;
    ps.bm = bm_;
    ps.model = model_.get();
    ps.tiers = tiers;
    ps.budget = &budget_;
    ps.prefill_chunk = prefill_chunk_;
    ps.prefill_align = prefill_align_;
    ps.max_ctx = opt_.max_ctx;
    ps.resident_experts = out.winner.gpu_experts_per_layer;
    ps.has_drafter = model_->drafters() > 0 && opt_.speculative;
    ps.kv_fp8 = opt_.kv == FLYX_KV_FP8;
    ps.cuda_storage = backend_name_ == "cuda";
    ps.live = opt_.plan_live;
    ps.calibration_file = opt_.plan_calibration;
    ps.verbose = opt_.verbose;
    ps.estimate = [&](const std::string& extra, bool /*plain*/, flyx_load_estimate* est_out) {
      flyx_open_options oo = loaded_open_;
      const std::string opts_str = clean_backend_opts.empty() ? extra : clean_backend_opts + "," + extra;
      oo.options = opts_str.c_str();
      *est_out = {};
      return api_->estimate_load(&model_->desc(), &oo, device_.mem_free, device_.mem_total, est_out) == 0;
    };
    plan_shadow_ = std::make_unique<PlanShadow>();
    if (!plan_shadow_->init(ps)) {
      plan_shadow_.reset();
    } else {
      ShadowSnapshot snap;
      snap.generation = shadow_version_.load();
      snap.gpu_layers = out.winner.gpu_layers;
      snap.gpu_experts_per_layer = out.winner.gpu_experts_per_layer;
      snap.rows_per_pass = prefill_chunk_;
      snap.has_full_width_sample = has_full_width_sample_;
      snap.order = out.winner.order;
      snap.cold_path = out.winner.cold_path;
      snap.open_options = loaded_open_;
      snap.open_options_text = clean_backend_opts;
      snap.host_reserved = opt_.host_reserved;
      snap.ram_reserve = opt_.ram_reserve;
      snap.host_keep_profile = host_keep_profile_;
      snap.model = model_.get();
      flyx_memory_info live_mem{};
      const bool have_mem = api_->memory && api_->memory(bm_, &live_mem) == 0;
      if (have_mem) snap.memory = live_mem;
      snap.host_ram = host_now;
      if (flyx_backend_has_free_pinned_mem(api_)) {
        uint64_t room = 0;
        if (api_->free_pinned_ram_bytes(&room) == 0) snap.free_pinned_ram_bytes = room;
      }
      flyx_plan_facts live_facts{};
      const bool have_facts = api_->plan_facts && api_->plan_facts(bm_, &live_facts) == 0;
      if (have_facts) snap.plan_facts = live_facts;
      snap.seq_size = full_session_.size;
      snap.qsa_host_memory_class = plan::observed_qsa_host_memory_class(ps.cuda_storage, snap.seq_size);
      snap.seq_layout = loaded_layout;
      snap.compact_hosted_copies = interfaces::backend_opt_get(clean_backend_opts, "strata_compact") == "1" &&
                                   interfaces::backend_opt_get(clean_backend_opts, "strata_scan") != "cores";
      flyx_load_estimate live_est{};
      bool have_est = false;
      if (api_->estimate_load && have_mem) {
        if (api_->estimate_load(&model_->desc(), &loaded_open_, live_mem.free, live_mem.total, &live_est) == 0) {
          have_est = true;
          snap.load_estimate = live_est;
          snap.placement_source = ShadowSnapshot::PlacementSource::estimated;
        }
      }
      snap.valid = have_mem && have_facts && have_est;
      shadow_snapshot_ = snap;
      plan_shadow_->set_shadow_snapshot(snap);
    }
  }

  if (calibrate_after_pack && !has_full_width_sample_) {
    if (err) *err = "expert objects were not published during load";
    return false;
  }
  return true;
}

bool Engine::load_unified(const plan::KvTiers& tiers, const interfaces::ModelOptions& base_mo,
                          const std::vector<std::string>& later_drafters,
                          const std::string& clean_backend_opts, int vdev_abi, int vquant_abi,
                          int dw_abi, int session_limit, bool requested_trees, bool ahead_started,
                          std::string* err) {
  const double t_load0 = os::now_ms();
  new_planner_ = {};
  deferred_return_fence_bytes_.store(0, std::memory_order_release);
  step4_prices_mgr_.reset();
  step4_runtime_baked_.reset();
  step4_layout_facts_.reset();
  step4_loan_facts_.reset();
  plan_shadow_.reset();
  load_reads_ = LoadReads::Record{};
  active_draft_weights_.clear();
  pre_load_ram_available_ = os::host_memory().available;

  auto emit_trace_refusal = [&](const std::string& reason) {
    if (!opt_.plan_trace_path.empty()) {
      trace_append_line(opt_.plan_trace_path, plan::format_load_refusal_trace(reason));
    }
  };
  auto teardown_open = [&]() {
    active_draft_weights_.clear();
    clear_unified_runtime();
    step4_clear_plan_cache();
    plan::free_plans(api_, &plans_);
    if (bm_) {
      invalidate_new_planner_wall_quotes();
      api_->close(bm_);
      bm_ = nullptr;
    }
    resource_plan_bm_ = nullptr;
    active_resource_phase_ = -1;
    budget_ = plan::Budget{};
    ledger_.set_budget(0);
    host_ledger_.set_budget(0);
    host_pageable_budget_ = 0;
  };
  auto fail_load = [&](const std::string& r) {
    emit_trace_refusal(r);
    teardown_open();
    if (err) *err = r;
    return false;
  };

  if (!model_ || !api_) {
    return fail_load(fit_refusal_reason("unknown_room", "unified load has no model or backend"));
  }
  {
    std::lock_guard<std::mutex> lock(generations_mu_);
    if (generations_.load() != 0) {
      return fail_load(fit_refusal_reason("unknown_room", "unified load requires no active generations"));
    }
  }

  const int target_ctx =
      opt_.ctx_max ? (model_->trained_ctx() > 0 ? model_->trained_ctx() : kCtxMaxUnnamed) : opt_.max_ctx;
  if (target_ctx <= 0) {
    return fail_load(fit_refusal_reason("unknown_room", "unified load has non-positive max_ctx"));
  }
  opt_.max_ctx = target_ctx;

  // Resolve default KV cache precision identically to load_impl / load_with_new_planner.
  {
    uint64_t weights = 0;
    for (int i = 0; i < model_->desc().n_weights; ++i)
      if (const auto* w = model_->desc().weights[i].t) weights += w->nbytes;
    constexpr uint64_t kRoomyBytes = 32000000000ull;
    roomy_ = device_.mem_free >= weights && device_.mem_free - weights >= kRoomyBytes;
    if (opt_.kv == FLYX_KV_DEFAULT)
      opt_.kv = roomy() || !model_->kv_fp8_by_default() ? FLYX_KV_16 : FLYX_KV_FP8;
  }

  const auto* ple = interfaces::ple_table(file_);
  auto make_skeleton_open_opts = [&](std::string* opts_storage) {
    flyx_open_options oo = new_planner_build_open_opts(
        /*gpu_layers=*/-1, /*gpu_experts=*/-1, target_ctx, interfaces::ColdExpertPath::gpu_reads_ram,
        interfaces::PrefillOrder::pass_by_pass, tiers, vdev_abi, vquant_abi, dw_abi, clean_backend_opts,
        opts_storage);
    if (ple && oo.ple_placement == FLYX_PLE_AUTO)
      oo.ple_placement = ple->read_at ? FLYX_PLE_DISK : FLYX_PLE_HOST;
    std::string combined = oo.options ? oo.options : "";
    combined = interfaces::backend_opt_strip(combined, "expert_pack");
    combined = interfaces::backend_opt_strip(combined, "paged_skeleton");
    combined = combined.empty() ? std::string("paged_skeleton=1") : (combined + ",paged_skeleton=1");
    *opts_storage = std::move(combined);
    oo.options = opts_storage->c_str();
    oo.file_reads = nullptr;
    return oo;
  };

  // 1. Open metadata-only skeleton handle (0 target weight I/O, 0 LayerRing, 0 MappedExperts).
  std::string open_opts_storage;
  flyx_open_options open_oo = make_skeleton_open_opts(&open_opts_storage);
  const double t_skel0 = os::now_ms();
  int open_rc = api_->open(&model_->desc(), &open_oo, &bm_);
  std::string last_open_error;
  if (open_rc != 0) {
    last_open_error = (api_->last_error && api_->last_error()) ? api_->last_error() : "backend skeleton open failed";
    if (opt_.elastic_load) {
      size_t next_drafter_idx = 0;
      bool tried_none = (model_->drafters() == 0);
      while (open_rc != 0) {
        std::unique_ptr<interfaces::Model> cand;
        std::string next_drafter;
        while (!cand && next_drafter_idx < later_drafters.size()) {
          interfaces::ModelOptions next_mo = base_mo;
          next_mo.drafter = later_drafters[next_drafter_idx++];
          std::string why;
          if ((cand = interfaces::open_model(file_, next_mo, &why))) next_drafter = next_mo.drafter;
        }
        if (!cand && !tried_none && model_->drafters() > 0) {
          tried_none = true;
          interfaces::ModelOptions none_mo = base_mo;
          none_mo.drafter = "none";
          std::string why;
          if ((cand = interfaces::open_model(file_, none_mo, &why))) next_drafter = "none";
        }
        if (!cand || !cand->model_tree()) break;
        model_ = std::move(cand);
        opt_.drafter = next_drafter;
        open_oo = make_skeleton_open_opts(&open_opts_storage);
        open_rc = api_->open(&model_->desc(), &open_oo, &bm_);
        if (open_rc != 0) {
          last_open_error =
              (api_->last_error && api_->last_error()) ? api_->last_error() : "backend skeleton open failed";
        }
      }
    }
  }
  if (open_rc != 0 || !bm_) {
    return fail_load(last_open_error.empty() ? "backend skeleton open failed" : last_open_error);
  }
  const double t_skel_ms = os::now_ms() - t_skel0;

  if (model_->drafters() > 0 && api_->draft_weights) {
    if (const char* dw = api_->draft_weights(bm_); dw && *dw) active_draft_weights_ = dw;
  }

  // Validate prefill width & alignment against the opened skeleton handle.
  const int actual_align = std::max(1, int(api_->prefill_align(bm_)));
  if (opt_.prefill_chunk > 0) {
    std::string width_why;
    if (plan::user_prefill_width_refused(api_, bm_, opt_.backend_options, opt_.prefill_chunk,
                                         interfaces::PrefillOrder::pass_by_pass,
                                         /*explicit_order=*/false, &width_why)) {
      return fail_load(width_why);
    }
    prefill_chunk_ = std::max(actual_align, opt_.prefill_chunk / actual_align * actual_align);
  } else {
    const int backend_max = backend_max_prefill_rows();
    const int cap_rows = backend_max > 0 ? std::min(target_ctx, backend_max) : target_ctx;
    const int raw_base = std::min(256, std::max(1, cap_rows));
    prefill_chunk_ = raw_base >= actual_align ? (raw_base / actual_align * actual_align) : std::max(1, raw_base);
  }
  prefill_align_ = actual_align;
  unmerged_chunk_ = 0;
  opt_.draft_trees = requested_trees || (!opt_.draft_trees_given && opt_.speculative &&
                                         model_->draft_trees_by_default() && tiers.method != FLYX_KV_STRATA);

  // 2. Lower execution plans on the skeleton handle.
  {
    std::string lower_err;
    if (!lower_plans_explicit(api_, bm_, *model_, prefill_chunk_, opt_.width, opt_.lookup && opt_.speculative,
                              opt_.draft_trees, interfaces::ColdExpertPath::gpu_reads_ram,
                              interfaces::PrefillOrder::pass_by_pass, &plans_, &lower_err, opt_.adaptive)) {
      return fail_load(lower_err);
    }
  }
  const int refused = plans_.refused_drafter;
  if (refused >= 0 && opt_.drafter == model_->drafter_name(refused)) {
    return fail_load("--drafter " + opt_.drafter + ": the backend does not run its rounds (" + plans_.refused + ")");
  }
  drafter_.clear();
  for (int d = 0; d < model_->drafters(); ++d) {
    if (d != refused) drafter_ += (drafter_.empty() ? "" : "+") + std::string(model_->drafter_name(d));
  }
  if (drafter_.empty()) {
    drafter_ = "none";
    active_draft_weights_.clear();
  }

  // 3. Build un-tiered session layout and reserve VAs + probe exact packed object bytes (phase=3).
  flyx_seq_layout loaded_layout{};
  loaded_layout.max_ctx = target_ctx;
  loaded_layout.device_positions = opt_.kv_gpu >= 0 ? std::min(target_ctx, opt_.kv_gpu) : INT32_MAX;
  loaded_layout.method = tiers.method;
  loaded_layout.method_arg = tiers.method_arg;
  loaded_layout.copy_host = 0;
  loaded_layout.strata_from = tiers.method == FLYX_KV_READ_ALL ? target_ctx : FLYX_STRATA_INHERIT;
  if (tiers.method == FLYX_KV_AUTO) {
    for (const char* key : {"strata_from", "kv_full_precision_rows"}) {
      const std::string val = interfaces::backend_opt_get(clean_backend_opts, key);
      if (!val.empty()) {
        char* endp = nullptr;
        const long parsed = std::strtol(val.c_str(), &endp, 10);
        if (endp && *endp == '\0' && parsed >= 0 && parsed <= INT_MAX)
          loaded_layout.strata_from = std::clamp(int(parsed), 0, target_ctx);
      }
    }
  }
  if (tiers.method != FLYX_KV_READ_ALL && loaded_layout.device_positions < target_ctx && opt_.kv_copy_gpu >= 0 &&
      api_->seq_size) {
    flyx_seq_layout probe_layout = loaded_layout;
    probe_layout.copy_host = INT32_MAX;
    flyx_seq_size probe_sz{};
    if (api_->seq_size(bm_, &probe_layout, &probe_sz) == 0 && probe_sz.copies > 0) {
      loaded_layout.copy_host = std::max(0, probe_sz.copies - opt_.kv_copy_gpu);
    }
  }
  {
    std::string va_err;
    if (!reserve_load_resource_vas(&va_err, /*ctx_override=*/0, &loaded_layout)) {
      return fail_load(va_err);
    }
  }

  // 4. Query unpaged session size and skeleton memory to initialize Engine ledgers & budgets before phase=2.
  auto as_loaded_session = [&](flyx_seq_size sz) {
    if (opt_.kv_gpu < 0 && sz.unpaged_device > 0) sz.device = sz.unpaged_device;
    if (sz.device_positions == INT32_MAX && target_ctx > 0) sz.device_positions = target_ctx;
    return sz;
  };
  flyx_seq_size real_loaded_size{};
  if (!api_->seq_size || api_->seq_size(bm_, &loaded_layout, &real_loaded_size) != 0) {
    const char* le = api_->last_error ? api_->last_error() : nullptr;
    return fail_load((le && *le) ? std::string(le) : "seq_size failed after skeleton open");
  }
  real_loaded_size = as_loaded_session(real_loaded_size);

  flyx_memory_info post_lower_mi{};
  bool have_post_lower_mi = false;
  if (api_->memory) {
    if (api_->memory(bm_, &post_lower_mi) != 0) {
      const char* le = api_->last_error ? api_->last_error() : nullptr;
      return fail_load((le && *le) ? std::string(le) : "memory() failed after skeleton open");
    }
    have_post_lower_mi = true;
  }
  uint64_t final_device_reserve = 0;
  uint64_t final_total_room = 0;
  if (have_post_lower_mi && post_lower_mi.total > 0) {
    final_device_reserve = plan::paged_prefill_device_reserve(
        post_lower_mi.total, os::gpu_memory_paged(), opt_.vram_reserve,
        std::max(post_lower_mi.reserve_floor, device_.reserve_floor), post_lower_mi.granularity);
    final_total_room = post_lower_mi.total > final_device_reserve ? post_lower_mi.total - final_device_reserve : 0;
  }
  loaded_layer_residency_.clear();
  loaded_kv_device_positions_.clear();
  loaded_kv_copy_host_.clear();
  full_session_.layout = loaded_layout;
  full_session_.size = real_loaded_size;
  full_session_.sizing_epoch = ++session_bill_epoch_;
  budget_ = plan::Budget{};
  budget_.layout = loaded_layout;
  budget_.session_bytes = full_session_.size.device;
  budget_.session_host_bytes = full_session_.size.host;
  budget_.session_host_mapped = full_session_.size.host_mapped;
  budget_.device_reserve = final_device_reserve;
  if (have_post_lower_mi && post_lower_mi.total > 0) {
    ledger_.set_budget(final_total_room);
    std::string lease_why;
    budget_.weights = ledger_.reserve("weights", "engine", post_lower_mi.weights, &lease_why);
    budget_.workspace = ledger_.reserve("workspace", "engine", post_lower_mi.workspace, &lease_why);
    budget_.sessions_room = ledger_.available();
  } else {
    ledger_.set_budget(0);
  }
  plan::KvTiers host = tiers;
  host.ram = opt_.kv_ram == 0 ? -1 : opt_.kv_ram;
  host.reserved = opt_.host_reserved;
  host.ram_reserve = opt_.ram_reserve;
  host.host_keep_profile = host_keep_profile_;
  if (opt_.kv_ram == 0) host.pageable_host = true;
  const os::HostMemory host_now = os::host_memory();
  host_ledger_.set_budget(plan::host_budget(host, host_now));
  host_pageable_budget_ = std::min(host_ledger_.budget(), plan::host_pageable_budget(host, host_now));
  budget_.host_budget = host_ledger_.budget();
  budget_.host_pageable_budget = host_pageable_budget_;
  wanted_ctx_ = opt_.max_ctx;
  loaded_open_ = open_oo;
  loaded_open_text_ = clean_backend_opts;
  loaded_open_.options = nullptr;
  {
    flyx_open_options opened = loaded_open_;
    opened.options = loaded_open_text_.c_str();
    qsa_auto_rounded_sink_ = qsa_auto_rounding_sink(model_->desc(), opened, loaded_open_text_, opt_.max_ctx);
  }
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    dyn_ = DynamicPlans{};
    dyn_.on = false;
    dyn_.off_why = "unified paged resource planner";
    dyn_.tiers = tiers;
    dyn_.base_rows = prefill_chunk_;
    dyn_.room_at_load = budget_.sessions_room;
    dyn_.host_at_load = host_ledger_.budget();
    dyn_.host_pageable_at_load = host_pageable_budget_;
  }

  // 5. Probe hardware speeds, solve initial prefill layout from Tier::Disk, materialize all weights in one
  //    sequential disk sweep directly into final VRAM/Pinned/Pageable slabs (phase=2), seed RoundCosts,
  //    and publish phase=0.
  has_full_width_sample_ = false;
  packed_experts_at_publish_ = true;
  round_ms_.clear();
  round_timed_.clear();
  std::unique_ptr<LoadReads> pack_reads;
  {
    const bool unbuffered = os::load_reads_unbuffered();
    uint64_t copied = 0;
    if (opt_.load_reads == 0 && unbuffered && !ahead_started) {
      const bool table_on_demand = ple && (open_oo.ple_placement == FLYX_PLE_DISK ||
                                           open_oo.ple_placement == FLYX_PLE_HYBRID);
      copied = open_file_bytes(model_->desc(), file_.mapped_files(), table_on_demand ? ple : nullptr);
    }
    const uint64_t host_est = copied > device_.mem_free ? copied - device_.mem_free : 0;
    if (unified_load_reads_offered(opt_.load_reads, unbuffered, ahead_started, /*cpu_cold=*/false,
                                   copied, host_est, 0, os::host_memory().available)) {
      pack_reads = std::make_unique<LoadReads>(
          file_.mapped_files(), opt_.load_reads > 0 ? LoadReads::Probe::none : LoadReads::Probe::timed);
    }
  }
  std::string pub_err;
  const bool published = publish_load_resource_manifest(
      &pub_err, /*publish_initial_decode=*/opt_.resource_plan_file.empty() && !forced_.active,
      /*calibrate_after_pack=*/true, pack_reads ? pack_reads->abi() : nullptr);
  if (pack_reads) {
    load_reads_ = pack_reads->record();
    const LoadReads::Report& r = load_reads_.report;
    if (opt_.verbose && (r.reads || r.resident || r.failed))
      log::info("flyx: load reads (unified materialize): %s", pack_reads->what().c_str());
    pack_reads.reset();
  }
  if (!published) {
    return fail_load(pub_err.empty() ? (resource_plan_error_.empty() ? "unified load publish failed" : resource_plan_error_)
                                     : pub_err);
  }
  if (!has_full_width_sample_) {
    return fail_load(resource_plan_error_.empty() ? "unified load did not initialize round costs"
                                                  : resource_plan_error_);
  }

  // 6. Tail session room reconciliation at live post-publish memory.
  if (api_->memory) {
    const exec::SessionCounts counts = session_counts();
    flyx_memory_info live{};
    if (api_->memory(bm_, &live) != 0)
      return fail_load(api_->last_error && api_->last_error() ? api_->last_error()
                                                              : "memory() failed at the end of unified load");
    if (live.total > 0) {
      flyx_seq_size live_size{};
      if (api_->seq_size(bm_, &full_session_.layout, &live_size) != 0)
        return fail_load(api_->last_error && api_->last_error() ? api_->last_error()
                                                                : "seq_size failed at the end of unified load");
      live_size = as_loaded_session(live_size);
      exec::CommittedSessionBills bills;
      std::string bills_why;
      if (!probe_session_bills(full_session_.layout, &bills, &bills_why))
        return fail_load("the committed sessions' bills at the end of the load: " + bills_why);
      plan::SessionRoomInputs base;
      base.total = live.total;
      base.free = live.free;
      base.reserve = exec::session_device_reserve(live.total, os::gpu_memory_paged(), opt_.vram_reserve,
                                                  live.reserve_floor, device_.reserve_floor, live.granularity);
      base.leased = ledger_.used();
      const exec::CommittedRoom committed = exec::committed_session_room(base, bills, counts);
      const plan::SessionRoomInputs& in = committed.in;
      const plan::SessionRoom& room = committed.room;
      const auto sessions_text = [](const exec::PendingSessions& p, uint64_t first, uint64_t additional) {
        const int n = p.sessions;
        std::string t = std::to_string(n) + " session" + (n == 1 ? "" : "s");
        if (p.owner_taken || first == additional) return t + " of " + gb(p.owner_taken ? additional : first);
        if (n == 1) return t + " of " + gb(first);
        return t + " (the first " + gb(first) + ", each other " + gb(additional) + ")";
      };
      if (!committed.fits()) {
        const std::string held = plan::held_note(plan::held_of(live));
        return fail_load(fit_refusal_reason(
            "vram", "the load leaves its sessions too little GPU memory: " +
                        sessions_text(committed.pending, bills.first_device, bills.additional_device) +
                        " at " + std::to_string(full_session_.layout.max_ctx) + " tokens need " +
                        gb(committed.need) + ", " + gb(in.free) + " free less " + gb(in.reserve) +
                        " kept free (the larger of --vram-reserve and the device's floor) leaves " + gb(room.room) +
                        ", " + gb(committed.shortfall) + " short" + (held.empty() ? "" : " (" + held + ")")));
      }
      const exec::PendingSessions host_pending =
          exec::pending_sessions(bills, counts.committed, counts.leased, counts.paged_owners > 0);
      if (const uint64_t avail = host_ledger_.available(); host_pending.host > avail)
        return fail_load(fit_refusal_reason(
            "combined_host", "the load leaves its sessions too little host memory: " +
                                 sessions_text(host_pending, bills.first_host, bills.additional_host) +
                                 " need " + gb(host_pending.host) + " of it, " + gb(avail) + " left of " +
                                 gb(host_ledger_.budget()) + " (--kv-ram GB gives more)"));
      const uint64_t pg_used = host_unmapped_in_use();
      const uint64_t pg_avail = host_pageable_budget_ > pg_used ? host_pageable_budget_ - pg_used : 0;
      if (host_pending.unmapped > pg_avail)
        return fail_load(fit_refusal_reason(
            "pageable_host", "the load leaves its sessions too little process memory: " +
                                 sessions_text(host_pending, bills.first_unmapped, bills.additional_unmapped) +
                                 " need " + gb(host_pending.unmapped) + " of it, " + gb(pg_avail) + " left"));
      if (uint64_t pinned_usage = 0, pinned_cap = 0;
          api_->host_pinned && api_->host_pinned(&pinned_usage, &pinned_cap) == 0 && pinned_cap > 0) {
        const uint64_t pinned_room = pinned_cap > pinned_usage ? pinned_cap - pinned_usage : 0;
        if (committed.pending.pinned > pinned_room)
          return fail_load(fit_refusal_reason(
              "pinned_host", "the load leaves its sessions too little page-locked host memory: " +
                                 sessions_text(committed.pending, bills.first_pinned, bills.additional_pinned) +
                                 " pin " + gb(committed.pending.pinned) + ", " + gb(pinned_usage) + " held of " +
                                 gb(pinned_cap) + " the process may pin"));
      }
      full_session_.size = live_size;
      full_session_.sizing_epoch = ++session_bill_epoch_;
      store_session_bills(bills, full_session_.sizing_epoch);
      budget_.session_bytes = live_size.device;
      budget_.session_host_bytes = live_size.host;
      budget_.session_host_mapped = live_size.host_mapped;
      budget_.device_reserve = in.reserve;
      budget_.held = plan::held_of(live);
      ledger_.set_budget(room.ledger_budget);
      budget_.sessions_room = ledger_.available();
      {
        std::lock_guard<std::mutex> lock(plan_mu_);
        dyn_.room_at_load = budget_.sessions_room;
      }
      if (opt_.verbose) {
        const auto mib = [](uint64_t bytes) { return double(bytes) / double(1ull << 20); };
        log::info("flyx: unified load done in %.2fs (skeleton %.0f ms; GPU room %.1f MiB, need %.1f MiB, "
                  "free %.1f MiB, paged %.1f MiB)",
                  (os::now_ms() - t_load0) / 1000.0, t_skel_ms, mib(room.room), mib(committed.need), mib(live.free),
                  mib(live.paged_device));
      }
    }
  }
  return true;
}

void Engine::append_prefill_workspaces(plan::PlanFacts& facts, int width) const {
  if (width < 1 || width > opt_.max_ctx) return;
  const auto executor = shape_executor();
  using Order = interfaces::PrefillOrder;
  auto add = [&](Order order, int sub_rows) {
    PrefillWorkspaceQuote quote;
    if (executor.prefill_workspace(width, order, sub_rows, &quote, nullptr)) {
      facts.memory.workspaces.push_back({width, order, quote.device_bytes, sub_rows, quote.carried_bytes_per_row});
    }
  };
  add(Order::pass_by_pass, width);
  std::vector<int> sub_rows;
  for (int64_t rows = 256; rows < width; rows *= 2) sub_rows.push_back(int(rows));
  for (const int rows : executor.legal_sub_rows(width, sub_rows)) {
    if (rows < width) add(Order::layer_by_layer, rows);
  }
}

bool Engine::movable_open_layout(const flyx_open_options& oo, std::vector<flyx_layer_residency>* layers,
                                 std::vector<int32_t>* experts, std::span<const LoadLayerMeta> meta) const {
  if (!model_) return false;
  std::vector<LoadLayerMeta> legacy;
  if (meta.empty()) {
    int n = 0, max_experts = 0;
    build_descriptor_entries_for_load(*model_, plan::MemoryLocation::pinned_ram, opt_.kv == FLYX_KV_FP8, &n,
                                      &max_experts, &legacy);
    meta = legacy;
  }
  const int n_layers = int(meta.size());
  if (!n_layers) return false;
  const bool has_experts = std::any_of(meta.begin(), meta.end(), [](const auto& l) { return l.n_experts > 0; });
  const int cap_experts = oo.gpu_experts_plus_one > 0 ? int(oo.gpu_experts_plus_one) - 1 : INT32_MAX;
  const int cap_layers = oo.gpu_layers_plus_one > 0 ? int(oo.gpu_layers_plus_one) - 1 : INT32_MAX;
  layers->clear();
  experts->clear();
  // The embedding streams from host unless the options keep it on the device (embed=gpu): where the backend places it by
  // itself (embed=host, what a tight device takes), an exact layout otherwise puts it on the device and the open overshoots
  // the room the scalar fit left.
  // Only FLYX_BLOCK_DSPARK reads the embedding through its pinned alias; every other drafter block
  // (including DeepSpec's DSpark, which uses FLYX_BLOCK_DFLASH2) pins the embedding on device.
  bool needs_device_embed = interfaces::backend_opt_get(opt_.backend_options, "embed") == "gpu";
  const flyx_model_desc& desc = model_->desc();
  for (int i = 0; i < desc.n_blocks; ++i) {
    const int32_t k = desc.blocks[i].kind;
    if (k == FLYX_BLOCK_MTP || k == FLYX_BLOCK_DFLASH2 || k == FLYX_BLOCK_DSPINE || k == FLYX_BLOCK_EAGLE4 ||
        k == FLYX_BLOCK_KV_SHARED_MTP || k == FLYX_BLOCK_DV) {
      needs_device_embed = true;
      break;
    }
  }
  layers->push_back({needs_device_embed ? 1 : 0, 0});  // embed
  for (int l = 0; l < n_layers; ++l) {
    const int n = meta[size_t(l)].n_experts > 0 ? std::min(meta[size_t(l)].n_experts, cap_experts) : 0;
    layers->push_back({l < cap_layers ? 1 : 0, n});
    if (has_experts) experts->push_back(n);
  }
  layers->push_back({1, 0});  // head
  return true;
}

namespace {
bool apply_layer_residency_to_walk(const interfaces::ResourceManifest& manifest, std::span<const LayerShape> layers,
                                   bool decode_phase, bool check_host_accessibility, const flyx_backend_api* api,
                                   flyx_bmodel* bm, plan::WalkPlan* wp, std::string* err);
}  // namespace

bool Engine::refresh_load_kv_geometry(const flyx_seq_layout* layout, std::string* err) {
  if (!unified_manifest_load_) {
    load_kv_geometry_.clear();  // another route's manifests keep the static sizing
    return true;
  }
  // The layout the load opens its sessions with: the caller's, else the one last asked (a later call of the same
  // load), else the budget's.  Its paged_kv is the primary session's, FLYX_PAGED_KV_OWNER: the slots it will hold,
  // asked whether or not a resource plan made them yet, so the answer never depends on which pages exist now.
  OwnedSeqLayout last;
  const flyx_seq_layout* opened = layout;
  if (!opened && load_kv_geometry_.layout(&last)) opened = &last.view();
  if (!opened) opened = &budget_.layout;
  flyx_seq_layout owner = *opened;
  owner.paged_kv = FLYX_PAGED_KV_OWNER;
  std::string why;
  if (owner.max_ctx <= 0) {
    why = "no session layout to ask the K/V geometry of (max_ctx " + std::to_string(owner.max_ctx) + ")";
  } else {
    bool asked = false;
    if (load_kv_geometry_.refresh(api_, bm_, owner, &why, &asked)) {
      if (asked && opt_.verbose) {
        const auto g = load_kv_geometry_.get();
        log::info("flyx: session K/V geometry (owner of the paged slots) at %d tokens: kv_cap %lld, rows_cap %d, "
                  "wide_rows %d, %zu caches",
                  owner.max_ctx, (long long)g->kv_cap, g->rows_cap, g->wide_rows, g->cache_home.size());
      }
      return true;
    }
  }
  if (err) *err = "session K/V geometry: " + why;
  return false;
}

bool Engine::reserve_load_resource_vas(std::string* err, int ctx_override, const flyx_seq_layout* layout) {
  if (!bm_ || !model_ || !flyx_backend_has_resource_plan(api_)) return true;
  if (bm_ == resource_plan_bm_ && active_resource_phase_ >= 0) return true;

  // Every manifest below is sized from the primary session's K/V geometry on the unified manifest load: a geometry
  // the backend cannot give fails the reservation, never one reserved from the static sizing instead.
  if (std::string why; !refresh_load_kv_geometry(layout, &why)) {
    resource_plan_error_ = why;
    log::warn("flyx: load VA reservation refused: %s", resource_plan_error_.c_str());
    if (err) *err = std::string("load VA reservation: ") + resource_plan_error_;
    return false;
  }
  const std::shared_ptr<const interfaces::SessionKvGeometry> kv_geometry = load_kv_geometry_.get();
  const int capacity_rows = load_capacity_round_rows(kv_geometry.get());

  const int eff_ctx = ctx_override > 0 ? ctx_override : opt_.max_ctx;
  // One pass's width only: a hosted QSA cache's ring (rows_cap) bounds it, the context below does not shrink.
  const int max_prefill =
      prefill_pass_rows_cap(std::min(std::max(eff_ctx, 1), backend_max_prefill_rows()), kv_geometry.get());
  const bool spec = (drafter_ != "none" && model_->drafters() > 0);
  const bool kv_fp8 = (opt_.kv == FLYX_KV_FP8);
  const bool kv_draft = (opt_.kv_method != "exact" && !opt_.draft_trees);

  interfaces::ManifestRequest primary_req;
  primary_req.phase = interfaces::ManifestPhase::prefill;
  primary_req.order = interfaces::ManifestOrder::pass_by_pass;
  primary_req.rows = max_prefill;
  primary_req.pass_rows = max_prefill;
  primary_req.sub_rows = 0;
  primary_req.context = std::max<int64_t>(eff_ctx, max_prefill);
  primary_req.speculation = spec;
  primary_req.kv_fp8 = kv_fp8;
  primary_req.kv_draft = kv_draft;
  primary_req.expert_group = default_expert_group_size();
  primary_req.kv_geometry = kv_geometry;

  // The tree route (the manifest build_adjusted_manifest takes) of the unified manifest load must state the prefill
  // pass and the decode round; an empty or refused one fails the load with the model's reason instead of reserving
  // nothing.  Any other load reserves nothing where the model states nothing, as before.
  exec::LoadManifests shapes = exec::build_load_manifests(
      primary_req, /*tree_route=*/unified_manifest_load_ && model_->model_tree() != nullptr,
      max_prefill > 8192 ? 8192 : 0, capacity_rows,
      [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); });
  if (!shapes.error.empty()) {
    resource_plan_error_ = shapes.error;
    log::warn("flyx: load VA reservation refused: %s", resource_plan_error_.c_str());
    if (err) *err = std::string("load VA reservation: ") + resource_plan_error_;
    return false;
  }
  if (!shapes.stated) return true;
  if (opt_.verbose && !shapes.lbl_refusal.empty())
    log::info("flyx: load VA reservation without the layer-by-layer prefill: %s", shapes.lbl_refusal.c_str());
  if (opt_.verbose && !shapes.capacity_refusal.empty())
    log::info("flyx: load VA reservation takes the 1-row decode round (%d rows refused: %s)", capacity_rows,
              shapes.capacity_refusal.c_str());
  const interfaces::ResourceManifest& manifest = shapes.prefill;

  std::unordered_map<uint64_t, uint64_t> max_obj_bytes;
  uint64_t max_ws_bytes = 0;
  auto absorb = [&](const interfaces::ResourceManifest& m) {
    for (const auto& o : m.objects) {
      const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
      uint64_t& slot = max_obj_bytes[k];
      if (o.bytes > slot) slot = o.bytes;
    }
    for (const auto& st : m.steps) {
      const uint64_t ws = st.workspace_bytes();
      if (ws > max_ws_bytes) max_ws_bytes = ws;
    }
  };
  absorb(manifest);
  absorb(shapes.lbl);
  absorb(shapes.decode);

  plan::WalkOptions wopt;
  wopt.vmm = resource_vmm_cost_;
  const plan::WalkPlan floor_wp = plan::floor_plan(manifest);
  const plan::WalkResult wr = plan::walk(manifest, floor_wp, wopt);
  if (!wr.valid) {
    resource_plan_error_ = wr.error ? wr.error : "invalid resource walk";
    log::warn("flyx: load VA reservation walk failed: %s", resource_plan_error_.c_str());
    if (!opt_.resource_plan_file.empty()) {
      if (err) *err = std::string("load VA reservation walk failed: ") + resource_plan_error_;
      return false;
    }
    return true;
  }

  plan::FlatResourcePlan flat =
      plan::flatten_resource_plan(manifest, wr, primary_req, max_ws_bytes, &max_obj_bytes, &floor_wp);
  flat.mutable_c_plan()->phase = 3u;  // early VA reservation + VMM cost probe only (no pool prewarm, no weight migration)
  flyx_res_vmm_cost measured_vmm{};
  uint32_t active_mask = ~0u;
  std::vector<uint64_t> actual_obj_bytes(flat.objects.size(), 0);
  flat.mutable_c_plan()->out_vmm_cost = &measured_vmm;
  flat.mutable_c_plan()->out_active_classes_mask = &active_mask;
  flat.mutable_c_plan()->out_object_bytes = actual_obj_bytes.empty() ? nullptr : actual_obj_bytes.data();
  plan_allocator_.invalidate();  // an external publish: whatever the allocator bound no longer holds
  if (api_->set_resource_plan(bm_, flat.c_plan()) != 0) {
    const char* berr = api_->last_error ? api_->last_error() : "set_resource_plan failed";
    resource_plan_error_ = berr ? berr : "set_resource_plan failed";
    log::warn("flyx: set_resource_plan (VA reserve): %s", resource_plan_error_.c_str());
    if (!opt_.resource_plan_file.empty()) {
      if (err) *err = std::string("set_resource_plan (VA reserve): ") + resource_plan_error_;
      return false;
    }
    return true;
  }
  record_backend_object_bytes(flat, actual_obj_bytes);
  resource_active_classes_mask_ = active_mask;
  resource_plan_bm_ = bm_;
  active_resource_phase_ = 3;
  if (measured_vmm.granule_bytes > 0 && measured_vmm.map_ms_per_granule > 0.0 &&
      measured_vmm.unmap_ms_per_granule > 0.0 && measured_vmm.access_ms_per_granule > 0.0) {
    plan::VmmCostModel vm;
    vm.granule_bytes = measured_vmm.granule_bytes;
    vm.map_ms_per_granule = measured_vmm.map_ms_per_granule;
    vm.unmap_ms_per_granule = measured_vmm.unmap_ms_per_granule;
    vm.access_ms_per_granule = measured_vmm.access_ms_per_granule;
    resource_vmm_cost_ = vm;
  }
  return true;
}

namespace {

// One manual pass's walk plan, exactly as PlanAllocator::prepare binds a manual-origin plan: the file's rules
// replayed on this pass's own manifest (an explicit manual source, never inferred), then completed with the
// session's host-tier facts by stable key (pinned for another phase's in-place reads, tiers fixed at load
// restored, a resident another phase moves off the device keeps its host copy unless it is single_copy).
// Load-time validation and every manual prefill publish share this judgement; what differs is only the facts
// known at each point (load runs before the fixed tiers are seeded, a publish after they are).
bool project_hand_plan_walk(const plan::HandPlan& hand, const interfaces::ResourceManifest& target,
                            bool target_kv_indexed, const plan::HostTierFacts& facts, plan::WalkPlan* out,
                            std::string* err) {
  plan::WalkPlan rules;
  if (!plan::build_hand_plan_walk(hand, target, &rules, err)) return false;
  plan::WalkSource src;
  src.phase = 0;
  src.walk_plan = &rules;
  src.manifest = &target;
  src.shape = hand.shape;
  src.kv_indexed = target_kv_indexed;
  src.hand_plan = &hand;  // the explicit manual origin: facts complete its residents' moves_off by key
  const plan::PassProjection proj = plan::project_pass_walk_plan(src, target, target_kv_indexed, facts);
  if (!proj.ok) {
    if (err) *err = proj.error;
    return false;
  }
  *out = proj.wp;
  return true;
}

}  // namespace

bool Engine::publish_load_resource_manifest(std::string* err, bool publish_initial_decode,
                                            bool calibrate_after_pack, const flyx_file_reads* pack_reads) {
  resource_plan_error_.clear();
  hand_plan_.reset();
  session_pinned_keys_.clear();
  decode_off_gpu_keys_.clear();

  // If the caller supplied a hand-written plan file, parse it first (even before checking backend hook).
  if (!opt_.resource_plan_file.empty()) {
    plan::HandPlan hand_plan;
    std::string why;
    if (!plan::load_hand_plan_file(opt_.resource_plan_file, &hand_plan, &why)) {
      resource_plan_error_ = why;
      if (err) *err = why;
      return false;
    }
    hand_plan_ = std::move(hand_plan);
  }

  if (!bm_ || !model_ || !flyx_backend_has_resource_plan(api_)) return true;

  // Compute componentwise max object bytes and max workspace bytes across the candidate planner shape grid
  // (pass-by-pass at max prefill rows, layer-by-layer sub-batched, and decode round) so fixed VA reservations cover
  // the largest shape the planner can pick (F-07, F-14: uses backend_max_prefill_rows(), never hardcoded 16384).
  const bool spec = (drafter_ != "none" && model_->drafters() > 0);
  const bool kv_fp8 = (opt_.kv == FLYX_KV_FP8);
  const bool kv_draft = (opt_.kv_method != "exact" && !opt_.draft_trees);

  // The primary session's K/V geometry on the layout the load settled (budget_.layout, the sessions' own), asked
  // again where it changed since phase 3: every manifest published below, and every request the planners later build
  // without a geometry of their own (build_adjusted_manifest), is sized from it.  Unified manifest load only.
  if (std::string why; !refresh_load_kv_geometry(&budget_.layout, &why)) {
    resource_plan_error_ = why;
    log::warn("flyx: load resource manifest refused: %s", resource_plan_error_.c_str());
    if (err) *err = std::string("load resource manifest: ") + resource_plan_error_;
    return false;
  }
  const std::shared_ptr<const interfaces::SessionKvGeometry> kv_geometry = load_kv_geometry_.get();
  const int capacity_rows = load_capacity_round_rows(kv_geometry.get());
  // One pass's width only, from the geometry just asked: a hosted QSA cache's ring (rows_cap) bounds it, the
  // context below does not shrink.
  const int max_prefill =
      prefill_pass_rows_cap(std::min(std::max(opt_.max_ctx, 1), backend_max_prefill_rows()), kv_geometry.get());

  interfaces::ManifestRequest primary_req;
  primary_req.phase = interfaces::ManifestPhase::prefill;
  primary_req.order = interfaces::ManifestOrder::pass_by_pass;
  primary_req.rows = max_prefill;
  primary_req.pass_rows = max_prefill;
  primary_req.sub_rows = 0;
  primary_req.context = std::max<int64_t>(opt_.max_ctx, max_prefill);
  primary_req.speculation = spec;
  primary_req.kv_fp8 = kv_fp8;
  primary_req.kv_draft = kv_draft;
  primary_req.expert_group = default_expert_group_size();
  primary_req.kv_geometry = kv_geometry;

  // The unified manifest load's tree route must state the prefill pass and the decode round
  // (exec::build_load_manifests): an empty or refused one fails the load with the model's reason; the layer-by-layer
  // shape is optional.  Any other load publishes nothing where the model states nothing, as before.
  exec::LoadManifests shapes = exec::build_load_manifests(
      primary_req, /*tree_route=*/unified_manifest_load_ && model_->model_tree() != nullptr,
      max_prefill > 8192 ? 8192 : 0, capacity_rows,
      [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); });
  if (!shapes.error.empty()) {
    resource_plan_error_ = shapes.error;
    log::warn("flyx: load resource manifest refused: %s", resource_plan_error_.c_str());
    if (err) *err = std::string("load resource manifest: ") + resource_plan_error_;
    return false;
  }
  if (!shapes.stated) {
    if (hand_plan_) {
      const std::string why = "hand plan file specified, but this model does not expose a resource manifest";
      resource_plan_error_ = why;
      if (err) *err = why;
      return false;
    }
    return true;
  }
  if (opt_.verbose && !shapes.lbl_refusal.empty())
    log::info("flyx: load resource manifest without the layer-by-layer prefill: %s", shapes.lbl_refusal.c_str());
  if (opt_.verbose && !shapes.capacity_refusal.empty())
    log::info("flyx: load decode residency from the 1-row round (%d rows refused: %s)", capacity_rows,
              shapes.capacity_refusal.c_str());
  const interfaces::ResourceManifest& manifest = shapes.prefill;

  expert_heat_.clear();
  phys_to_first_visit_.clear();
  phys_expert_count_.clear();
  last_router_hits_by_phys_.clear();
  if (const auto* tree = model_->model_tree()) {
    expert_heat_.seed_from_model_tree(*tree);
  }
  if (!expert_heat_.has_any_signal()) {
    expert_heat_.seed_from_manifest(manifest);
  }
  for (const auto& st : manifest.steps) {
    if (st.kind == interfaces::StepKind::layer && st.physical_layer >= 0 && st.visit >= 0) {
      phys_to_first_visit_.try_emplace(st.physical_layer, st.visit);
    }
  }
  for (const auto& o : manifest.objects) {
    if (o.kind == interfaces::ObjectKind::expert_group && o.owner.kind == interfaces::OwnerKind::layer &&
        o.owner.index >= 0 && o.expert_count > 0) {
      int& cnt = phys_expert_count_[o.owner.index];
      cnt = std::max(cnt, int(o.expert_first + o.expert_count));
    }
  }
  // This machine's decode expert profile (expert_prior_scores, ABI 113): where the backend holds routes its earlier
  // user requests decoded through a layer, their blend with the model's prior (the backend's own, mixed there once)
  // replaces the layer's seeded prior before any R_home is solved below; every other layer keeps the seed above.
  if (flyx_backend_has_expert_prior_scores(api_)) {
    int applied = 0;
    for (const auto& [phys, visit] : phys_to_first_visit_) {
      const auto eit = phys_expert_count_.find(phys);
      if (eit == phys_expert_count_.end() || eit->second <= 0) continue;
      std::vector<double> scores(size_t(eit->second), 0.0);
      if (api_->expert_prior_scores(bm_, visit, scores.data(), eit->second) != 0) continue;
      double sum = 0.0;
      bool valid = true;
      for (const double p : scores) {
        valid = valid && std::isfinite(p) && p >= 0.0;
        sum += p;
      }
      if (!valid || !(sum > 0.0)) continue;
      expert_heat_.set_layer_prior(phys, scores);
      ++applied;
    }
    if (opt_.verbose)
      log::info("flyx: expert heat seeded from this machine's decode expert profile in %d of %zu layers", applied,
                phys_expert_count_.size());
  }

  std::unordered_map<uint64_t, uint64_t> max_obj_bytes;
  uint64_t max_ws_bytes = 0;
  auto absorb = [&](const interfaces::ResourceManifest& m) {
    for (const auto& o : m.objects) {
      const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
      uint64_t& slot = max_obj_bytes[k];
      if (o.bytes > slot) slot = o.bytes;
    }
    for (const auto& st : m.steps) {
      const uint64_t ws = st.workspace_bytes();
      if (ws > max_ws_bytes) max_ws_bytes = ws;
    }
  };
  absorb(manifest);

  // Also absorb layer-by-layer sub-batched prefill, plan-file shape (if any), and decode round shapes.
  absorb(shapes.lbl);
  const interfaces::ResourceManifest& dec_manifest = shapes.decode;
  absorb(dec_manifest);

  // Query default decode residency once before validating any hand plan:
  // 1. Any weight kept Keep::resident across both the prefill plan and default decode never leaves the GPU
  //    and needs NO host copy (solver branch); weights that decode moves off GPU (`decode_off_gpu_keys`)
  //    keep a host copy across prefill too (`moves_off_device_in_other_phase`).
  // 2. Any object decode accesses directly from the GPU (`Keep::host_read`) must stay pinned for the entire
  //    session (`session_pinned_keys_`) so prefill/decode transitions never re-tier.
  auto is_weight_kind = [](interfaces::ObjectKind k) {
    return k == interfaces::ObjectKind::dense_weights || k == interfaces::ObjectKind::expert_group ||
           k == interfaces::ObjectKind::embed_weights || k == interfaces::ObjectKind::head_weights ||
           k == interfaces::ObjectKind::drafter_weights;
  };
  interfaces::BoundModelTree load_bound_model;
  load_bound_model.session.kv_geometry = kv_geometry;
  const interfaces::BoundModelTree* const load_bound_model_ptr =
      (unified_manifest_load_ && kv_geometry) ? &load_bound_model : nullptr;

  // A cold load may need a placement before there are weights to run. The hardware registry
  // measures transfers independently of the model. Seed it once, reusing it for calibration.
  auto initialize_load_prices = [&] {
    // Build the unified ExactStepWorkModel once from flyx_model_desc + prefill_program and seed HardwareSpeeds
    // through the single-source HardwareProbeRegistry (zero duplicate probes; unified hw_profile_v2 cache).
    step_work_model_ = plan::ExactStepWorkModel::from_model(*model_, opt_.kv == FLYX_KV_FP8);
    {
      exec::HardwareProbeRequest hpr;
      hpr.api = api_;
      hpr.bmodel = bm_;
      hpr.model = model_.get();
      hpr.step_work = step_work_model_.get();
      hpr.vmm_cost = resource_vmm_cost_;
      hpr.plain_round_ms =
          (!round_ms_.empty() && !round_timed_.empty() && round_timed_[0] && round_ms_[0] > 0.0) ? round_ms_[0] : 0.0;
      hpr.max_ctx = opt_.max_ctx;
      hpr.cache_dir = !step4_cache_dir_.empty() ? step4_cache_dir_ : (os::strata_profile_dir() + "/plan_cache");
      std::string probe_err;
      if (!hw_probe_registry_.populate(hpr, &hardware_speeds_, nullptr, &probe_err)) {
        log::warn("flyx: hardware probe registry failed (%s); unified solver will rely on fallback rates",
                  probe_err.c_str());
      }
    }
  };
  if (calibrate_after_pack) initialize_load_prices();

  default_resource_layers_.clear();
  active_resource_phase_ = -1;
  cached_decode_plan_.valid = false;
  cached_prefill_plan_.valid = false;
  {
    ResidencyFacts open_facts;
    if (shape_executor().residency_facts(&open_facts, nullptr) && open_facts.available) {
      default_resource_layers_ = std::move(open_facts.current);
    }
  }
  bool pre_r_home_solved = false;
  if (default_resource_layers_.empty() && calibrate_after_pack && hardware_speeds_.valid()) {
    // Skeleton load (zero legacy LayerRing/MappedExperts): solve steady decode R_home on the skeleton's live
    // free VRAM before phase=2 so session_pinned_keys_ (host_read cold experts), decode_off_gpu_keys_, and
    // initial prefill placement from Tier::Disk all agree on the very first materialization pass.
    const plan::WorkBatch pre_dec_work = make_unified_work_batch(/*rows=*/1, /*pos_begin=*/0, /*is_decode_round=*/true);
    const exec::LoopContext pre_lctx = make_unified_loop_context();
    plan::PlanRequest pre_hreq;
    pre_hreq.bound_model = load_bound_model_ptr;
    pre_hreq.state = exec::snapshot_runtime_state(pre_lctx, pre_dec_work);
    pre_hreq.state.weights_on_disk = true;
    pre_hreq.speeds = &hardware_speeds_;
    pre_hreq.expert_heat = &expert_heat_;
    pre_hreq.work = pre_dec_work;
    pre_hreq.build_manifest = [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); };
    pre_hreq.estimate_step_work = pre_lctx.estimate_step_work;
    pre_hreq.model_name = model_file().arch();
    const int64_t pre_home_ctx = (opt_.max_ctx >= 65536) ? std::min<int64_t>(opt_.max_ctx, 16384) : 1;
    const plan::UnifiedPlan pre_r_home = unified_planner_.solve_steady_layout(pre_hreq, /*post_ctx=*/pre_home_ctx);
    if (pre_r_home.ok) {
      pre_r_home_solved = true;
      steady_decode_budgets_ = pre_hreq.state.budgets;
      default_resource_layers_.reserve(pre_r_home.layers.size());
      for (const auto& lr : pre_r_home.layers) {
        default_resource_layers_.push_back({lr.dense_on_device, lr.resident_experts});
      }
      for (uint64_t k : pre_r_home.host_read_keys) session_pinned_keys_.insert(k);
      for (uint64_t k : pre_r_home.off_gpu_keys) decode_off_gpu_keys_.insert(k);
    }
  }
  if (!pre_r_home_solved && !default_resource_layers_.empty() && !dec_manifest.objects.empty()) {
    plan::WalkPlan dec_wp = plan::floor_plan(dec_manifest);
    if (apply_layer_residency_to_walk(dec_manifest, default_resource_layers_, /*decode_phase=*/true,
                                      /*check_host_accessibility=*/false, nullptr, nullptr, &dec_wp, nullptr)) {
      if (!hand_plan_ && expert_heat_.has_any_signal()) {
        // Rank each physical layer's expert objects by prior heat (hot -> cold) rather than logical prefix order so
        // session_pinned_keys_ / decode_off_gpu_keys_ cover the genuinely cold experts instead of hot high-ID experts.
        std::map<int, std::vector<int>> exp_objs_by_phys;
        std::map<int, int> res_budget_by_phys;
        for (const auto& o : dec_manifest.objects) {
          if (o.kind != interfaces::ObjectKind::expert_group || o.owner.kind != interfaces::OwnerKind::layer) continue;
          exp_objs_by_phys[o.owner.index].push_back(o.id);
          if (o.id >= 0 && size_t(o.id) < dec_wp.keep.size() && dec_wp.keep[size_t(o.id)] == plan::Keep::resident) {
            res_budget_by_phys[o.owner.index] += int(o.expert_count);
          }
        }
        for (auto& [p, ids] : exp_objs_by_phys) {
          if (!expert_heat_.has_signal(p)) continue;
          const int cap = res_budget_by_phys[p];
          std::sort(ids.begin(), ids.end(), [&](int a, int b) {
            const auto& oa = dec_manifest.objects[size_t(a)];
            const auto& ob = dec_manifest.objects[size_t(b)];
            const double ha = expert_heat_.heat_share(p, int(oa.expert_first), int(oa.expert_count)) /
                              double(std::max<uint64_t>(oa.bytes, 1));
            const double hb = expert_heat_.heat_share(p, int(ob.expert_first), int(ob.expert_count)) /
                              double(std::max<uint64_t>(ob.bytes, 1));
            if (ha != hb) return ha > hb;
            return oa.expert_first < ob.expert_first;
          });
          int kept = 0;
          for (int oid : ids) {
            const auto& o = dec_manifest.objects[size_t(oid)];
            if (kept + int(o.expert_count) <= cap) {
              dec_wp.keep[size_t(oid)] = plan::Keep::resident;
              kept += int(o.expert_count);
            } else {
              dec_wp.keep[size_t(oid)] = plan::Keep::host_read;
            }
          }
        }
      }
      for (const auto& o : dec_manifest.objects) {
        const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
        if (dec_wp.keep[size_t(o.id)] == plan::Keep::host_read) {
          session_pinned_keys_.insert(k);
        }
        if (is_weight_kind(o.kind) && o.id >= 0 && size_t(o.id) < dec_wp.keep.size() &&
            dec_wp.keep[size_t(o.id)] != plan::Keep::resident) {
          decode_off_gpu_keys_.insert(k);
        }
      }
    }
  }

  // Validate a hand-written plan file at load: walk its own shape's manifest (detail on, for the refusal's
  // by-kind breakdown) and refuse it if the peak live bytes, pinned union, or private pageable RAM exceed the
  // budgets the engine already knows.
  uint64_t hand_plan_host_peak = 0;
  uint64_t hand_plan_stream_arena = 0;
  std::unordered_map<uint64_t, uint8_t> hand_pageable_by_key;
  std::unordered_set<uint64_t> session_resident_keys;
  if (hand_plan_) {
    const interfaces::ResourceManifest check_m =
        build_adjusted_manifest(plan::hand_plan_request(*hand_plan_, primary_req));
    absorb(check_m);
    if (!exec::manifest_stated(check_m)) {
      const std::string why =
          check_m.refusal.empty() ? "hand plan file specified, but this model does not expose a resource manifest"
                                  : "hand plan shape refused by the model: " + check_m.refusal;
      resource_plan_error_ = why;
      if (err) *err = why;
      return false;
    }
    plan::WalkPlan wp;
    std::string why;
    {
      // The same projection a manual publish binds (project_hand_plan_walk), with the facts known at load: the
      // decode-default pinned/off-GPU sets above. The fixed host tiers are seeded only by the load walk below,
      // so the allocator reports none here; the publish after seeding re-projects with them.
      plan::HostTierFacts facts;
      facts.session_pinned_keys = &session_pinned_keys_;
      facts.other_phase_off_gpu_keys = &decode_off_gpu_keys_;
      facts.fixed = plan_allocator_.host_tiers_fixed();
      facts.fixed_pageable_keys = &plan_allocator_.host_pageable_keys();
      if (!project_hand_plan_walk(*hand_plan_, check_m, /*target_kv_indexed=*/false, facts, &wp, &why)) {
        resource_plan_error_ = why;
        if (err) *err = why;
        return false;
      }
    }
    for (const auto& o : check_m.objects) {
      if (size_t(o.id) < wp.host_pageable.size()) {
        const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
        hand_pageable_by_key[k] = wp.host_pageable[size_t(o.id)];
      }
    }
    // Any weight kept Keep::resident across both the validated hand plan and default decode never leaves the GPU
    // during this session, so omit its host copy and pin+populate it directly into VRAM at load even when initial
    // decode publication is deferred until after the first prefill.
    if (!default_resource_layers_.empty()) {
      for (const auto& o : check_m.objects) {
        if (!is_weight_kind(o.kind)) continue;
        const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
        if (wp.keep[size_t(o.id)] == plan::Keep::resident && decode_off_gpu_keys_.count(k) == 0) {
          session_resident_keys.insert(k);
        }
      }
    }
    plan::WalkOptions detail;
    detail.detail = true;
    detail.vmm = resource_vmm_cost_;
    if (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0) {
      detail.held_granule_bytes = resource_vmm_cost_->granule_bytes;
    }
    detail.stream_arena_kind_mask = resource_active_classes_mask_;
    detail.include_workspace_in_arena = true;
    detail.include_lent_in_arena = true;
    const plan::WalkResult check_wr = plan::walk(check_m, wp, detail);
    if (!check_wr.valid) {
      why = std::string("hand plan walk failed: ") + (check_wr.error ? check_wr.error : "invalid manifest");
      resource_plan_error_ = why;
      if (err) *err = why;
      return false;
    }
    plan::PrefillBudgets hand_budgets;
    if (!prefill_budgets(hand_plan_->shape, &hand_budgets, &why) ||
        !plan::check_hand_plan_fit(check_wr, check_m, hand_budgets, &why)) {
      resource_plan_error_ = why;
      if (err) *err = why;
      return false;
    }
    hand_plan_host_peak = check_wr.host_peak_bytes;
    hand_plan_stream_arena = check_wr.stream_arena_bytes;
    if (opt_.verbose) {
      log::info(
          "flyx: hand plan '%s' validated: held peak %.1f MiB (step %d, arena %.1f MiB, waste %.1f MiB), "
          "logical peak %.1f MiB (step %d), pinned peak %.1f MiB (step %d, stage_ring %.1f MiB), "
          "private pageable %.1f MiB, other-phase host %.1f MiB, pull_ahead=%d, stage_ahead=%d "
          "[budgets: dev %.1f MiB, pin %.1f MiB, ram %.1f MiB]",
          opt_.resource_plan_file.c_str(), double(check_wr.held_peak_bytes) / double(1ull << 20),
          check_wr.held_peak_step, double(check_wr.stream_arena_bytes) / double(1ull << 20),
          double(check_wr.arena_packing_waste_bytes) / double(1ull << 20),
          double(check_wr.peak_bytes) / double(1ull << 20), check_wr.peak_step,
          double(check_wr.host_peak_bytes) / double(1ull << 20), check_wr.host_peak_step,
          double(check_wr.stage_ring_bytes) / double(1ull << 20),
          double(check_wr.private_pageable_bytes) / double(1ull << 20),
          double(check_wr.other_phase_host_bytes) / double(1ull << 20), wp.pull_ahead, wp.stage_ahead,
          double(hand_budgets.device_bytes) / double(1ull << 20),
          double(hand_budgets.pinned_bytes) / double(1ull << 20),
          double(hand_budgets.ram_bytes) / double(1ull << 20));
    }
  }

  // The load-time solves and publishes below are for the primary (owner) session, whose geometry is the snapshot
  // this load took -- but no session exists yet, so they carried no bound model and the planner/allocator keyed
  // their caches on an empty geometry the first real owner request could never hit. This tree-less binding (valid()
  // false: every other request field still comes from the work batch, as with a null bound model) keys them on that
  // snapshot, so the owner session hits them (equal content under a new pointer interns to the same key; OFF and
  // short sessions key apart by content). Only a unified load that already took its geometry passes it, and the
  // snapshot is reused as-is: no further backend ask.
  auto solve_load_prefill = [&](const exec::LoopContext& lctx, const plan::WorkBatch& pf_work,
                                const interfaces::BoundModelTree* binding, bool weights_on_disk = false) {
    plan::PlanRequest pf_req;
    pf_req.bound_model = binding;
    pf_req.state = exec::snapshot_runtime_state(lctx, pf_work);
    pf_req.state.weights_on_disk = weights_on_disk;
    pf_req.budget_for_shape = lctx.budget_for_shape;
    pf_req.speeds = &hardware_speeds_;
    pf_req.expert_heat = &expert_heat_;
    pf_req.work = pf_work;
    pf_req.build_manifest = lctx.build_manifest;
    pf_req.estimate_step_work = lctx.estimate_step_work;
    pf_req.hand_plan_override = lctx.hand_plan_override;
    pf_req.model_name = model_file().arch();
    return unified_planner_.plan(pf_req);
  };

  bool has_restarting_drafter = false;
  for (size_t i = 0; i < plans_.widths.size(); ++i)
    has_restarting_drafter = has_restarting_drafter || (plans_.drafters[i] >= 0 && plans_.widths[i] == 0);
  const bool can_seed_rounds = calibrate_after_pack && unified_manifest_load_ && !has_restarting_drafter &&
                               hardware_speeds_.valid() && step_work_model_ && step_work_model_->valid();
  const auto first =
      spec::calibration_start((calibrate_after_pack && !can_seed_rounds) ? int(calibration_prompt().size()) : 0,
                              prefill_chunk_);
  const int load_prefill_cap =
      can_seed_rounds ? std::min(max_prefill, prefill_chunk_ > 0 ? prefill_chunk_ : 256) : max_prefill;
  const int aligned_explicit_chunk = opt_.prefill_chunk > 0 ? prefill_chunk_ : 0;
  const int target_rows = exec::load_prefill_rows(aligned_explicit_chunk, load_prefill_cap, first.rows);

  plan::WalkOptions wopt;
  wopt.vmm = resource_vmm_cost_;
  plan::WalkPlan load_wp = plan::floor_plan(manifest);
  session_resident_keys_.clear();
  if (!hand_plan_) {
    // Session KV caches and recurrent states that reside on GPU (not offloaded to host RAM) never occupy host pinned
    // memory; when total kv_exact exceeds 25% of VRAM (384K-1M), keep kv_exact non-resident + host_pageable=1 at
    // load phase=2 (0 VRAM and 0 pinned bytes during weight migration) and let UnifiedPlanner place KV per visit.
    uint64_t total_kv_exact_bytes = 0;
    for (const auto& o : manifest.objects) {
      if (o.kind == interfaces::ObjectKind::kv_exact) total_kv_exact_bytes += o.bytes;
    }
    const bool kv_fits_vram_comfortably =
        (device_.mem_total == 0) || (total_kv_exact_bytes <= device_.mem_total / 4u);
    const bool kv_on_device =
        kv_fits_vram_comfortably &&
        ((budget_.layout.max_ctx > 0) ? (budget_.layout.device_positions >= budget_.layout.max_ctx)
                                      : (opt_.kv_gpu < 0));
    load_wp.host_pageable.assign(manifest.objects.size(), 0);
    for (const auto& o : manifest.objects) {
      if (o.kind == interfaces::ObjectKind::recurrent_state ||
          (kv_on_device && o.kind == interfaces::ObjectKind::kv_exact)) {
        load_wp.keep[size_t(o.id)] = plan::Keep::resident;
      } else if (!kv_on_device && o.kind == interfaces::ObjectKind::kv_exact) {
        load_wp.host_pageable[size_t(o.id)] = 1;
      }
    }
    // M0: On the automatic unified GPU path, keep always-resident non-expert weights (head_weights, drafter_weights,
    // dense_weights) directly in fixed-VA VRAM with ZERO host copy (session_resident_no_host) whenever their total
    // granule-rounded footprint fits comfortably inside <= 25% of VRAM (saving ~0.8-1.3 GiB of host & pinned RAM
    // with minimal 2 MiB granule rounding and 0 dense-weight H2D streaming on every prefill pass).
    const bool legacy_override_load =
        opt_.gpu_experts >= 0 || !interfaces::backend_opt_get(opt_.backend_options, "gpu_experts").empty() ||
        interfaces::backend_opt_get(opt_.backend_options, "expert_path") == "cpu";
    plan::PrefillBudgets pre_load_budgets;
    const bool have_pre_budgets =
        (api_->prefill_workspace != nullptr) && !legacy_override_load && !plan::use_new_planner() &&
        prefill_budgets(plan::HandPlanShape{max_prefill, interfaces::ManifestOrder::pass_by_pass, 0, 0},
                        &pre_load_budgets, nullptr) &&
        pre_load_budgets.device_bytes > 0;
    if (have_pre_budgets) {
      const uint64_t gran = 2ull << 20;
      uint64_t cand_vram = 0;
      std::vector<int> cand_ids;
      for (const auto& o : manifest.objects) {
        if (o.bytes == 0) continue;
        // P11: drafter_weights is NOT locked into session_resident_no_host; it keeps host backing so Prefill can
        // stream it only at StepKind::drafter_context (freeing VRAM across all 48 target layers) while Decode's
        // unified DP dynamically promotes or offloads it against experts and KV!
        if (o.kind != interfaces::ObjectKind::head_weights && o.kind != interfaces::ObjectKind::dense_weights) {
          continue;
        }
        const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
        if (decode_off_gpu_keys_.count(k) != 0) continue;
        cand_vram += ((o.bytes + gran - 1) / gran) * gran;
        cand_ids.push_back(o.id);
      }
      if (!cand_ids.empty() && cand_vram <= pre_load_budgets.device_bytes / 4u) {
        // Also place embed_weights directly in VRAM if steady decode keeps it resident (e.g., tied head or drafter)
        // and the combined granule footprint stays within the 25% fixed-resident budget.
        if (!default_resource_layers_.empty()) {
          for (const auto& o : manifest.objects) {
            if (o.kind != interfaces::ObjectKind::embed_weights || o.bytes == 0) continue;
            const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
            if (decode_off_gpu_keys_.count(k) != 0) continue;
            const uint64_t emb_vram = ((o.bytes + gran - 1) / gran) * gran;
            if (cand_vram + emb_vram <= pre_load_budgets.device_bytes / 4u) {
              cand_vram += emb_vram;
              cand_ids.push_back(o.id);
            }
          }
        }
        for (int id : cand_ids) {
          const auto& o = manifest.objects[size_t(id)];
          const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
          load_wp.keep[size_t(id)] = plan::Keep::resident;
          session_resident_keys_.insert(k);
        }
      }
      if (calibrate_after_pack && hardware_speeds_.valid()) {
        // Solve initial placement directly from Tier::Disk (kMoveInDisk) for the serving prefill width
        // `target_rows` so phase=2 packs weights straight into the serving layout (zero phase-0 H2D relocations).
        interfaces::BoundModelTree timing;
        flyx_seq_size timing_size{};
        std::string why;
        const bool use_timing = !can_seed_rounds && first.rows > 0 &&
            query_seq_geometry(api_, bm_, first.layout, &timing_size, &timing.session.kv_geometry, &why) &&
            timing.session.kv_geometry && timing.session.kv_geometry->paged_kv_off();
        auto work = make_unified_work_batch(use_timing ? first.rows : target_rows, 0, false);
        if (use_timing) work.max_ctx = first.layout.max_ctx;
        const auto initial = solve_load_prefill(make_unified_loop_context(), work,
                                               use_timing ? &timing : load_bound_model_ptr,
                                               /*weights_on_disk=*/true);
        plan::PrefillBudgets first_budgets;
        const bool have_first_budget = prefill_budgets(
            plan::HandPlanShape{int(work.rows), interfaces::ManifestOrder::pass_by_pass, 0, 0}, &first_budgets, nullptr);
        const auto& room = have_first_budget ? first_budgets : pre_load_budgets;
        plan::WalkOptions place_wopt = wopt;
        place_wopt.pack_resident_weights_in_pool = true;
        const size_t groups = exec::place_initial_experts(manifest, initial, max_obj_bytes, place_wopt,
                                                         room.device_bytes, load_wp);
        if (opt_.verbose) {
          size_t selected = 0;
          if (initial.ok && initial.manifest)
            for (const auto& o : initial.manifest->objects)
              if (o.kind == interfaces::ObjectKind::expert_group &&
                  initial.walk_plan.keep.at(size_t(o.id)) == plan::Keep::resident)
                ++selected;
          log::info("flyx: load prefill placement at %d rows, solved=%d, %zu expert groups direct to device "
                    "(%zu selected, %.1f MiB held, %.1f MiB arena, %.1f MiB available)",
                    int(work.rows), initial.ok ? 1 : 0, groups, selected,
                    double(initial.held_peak_bytes) / (1ull << 20), double(initial.walk_result.arena_peak_bytes) / (1ull << 20),
                    double(room.device_bytes) / (1ull << 20));
        }
      }
    }
  }
  if (hand_plan_) {
    load_wp.pull_ahead = hand_plan_->pull_ahead;
    load_wp.stage_ahead = hand_plan_->stage_ahead;
    if (!hand_pageable_by_key.empty()) {
      load_wp.host_pageable.assign(manifest.objects.size(), 0);
      for (const auto& o : manifest.objects) {
        const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
        if (auto it = hand_pageable_by_key.find(k); it != hand_pageable_by_key.end()) {
          load_wp.host_pageable[size_t(o.id)] = it->second;
        }
      }
      plan::apply_pinned_object_keys(manifest, session_pinned_keys_, &load_wp);
    }
    if (!decode_off_gpu_keys_.empty()) {
      load_wp.moves_off_device_in_other_phase.assign(manifest.objects.size(), 0);
      for (const auto& o : manifest.objects) {
        const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
        if (decode_off_gpu_keys_.count(k) != 0) load_wp.moves_off_device_in_other_phase[size_t(o.id)] = 1;
      }
    }
    for (const auto& o : manifest.objects) {
      if (!is_weight_kind(o.kind)) continue;
      const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
      if (session_resident_keys.count(k) != 0) load_wp.keep[size_t(o.id)] = plan::Keep::resident;
    }
  }
  plan::WalkResult wr = plan::walk(manifest, load_wp, wopt);
  if (!wr.valid) {
    resource_plan_error_ = wr.error ? wr.error : "invalid resource walk";
    log::warn("flyx: load resource walk failed: %s", resource_plan_error_.c_str());
    if (hand_plan_) {  // F-12: with a plan file, a refused load publish fails the load, never stale lists
      if (err) *err = std::string("load resource walk failed: ") + resource_plan_error_;
      return false;
    }
    return true;
  }
  if (!hand_plan_) {
    // Check floor_plan fit BEFORE publishing phase=2. If all-pinned floor_plan exceeds pinned budget (e.g. a 16+ GiB
    // model on a host with 13-14 GiB pinned budget), keep all session_pinned_keys_ (decode host_read weights) pinned
    // and binary-search the exact maximum prefix of remaining weights that stays pinned under load_budgets.pinned_bytes
    // (spilling the tail to host_pageable=1) so phase=2 VA reservation & host slabs succeed cleanly on the first try.
    plan::PrefillBudgets load_budgets;
    std::string fit_why;
    const bool have_load_budgets = prefill_budgets(
        plan::HandPlanShape{max_prefill, interfaces::ManifestOrder::pass_by_pass, 0, 0}, &load_budgets, &fit_why);
    // Reserve pinned headroom for phase=0 host_scratch_arena_ and pageable stage_ring (cudaHostAlloc(&stage_buf_)):
    // 2.5 GiB at <=32K context, 3.5 GiB at >=64K context (where wide 32K-128K row_result scratch + stage ring need
    // ~3.5-4 GiB). When keeping all session_pinned_keys_ (decode host_read cold experts) already exceeds
    // load_pin_target, spill all non-session weights without binary-searching back up so we preserve maximum pinned
    // headroom while keeping 100% of session_pinned_keys_ pinned (zero B2 re-tiering at 256K-384K).
    const uint64_t load_pinned_headroom = (opt_.max_ctx >= 65536) ? (3584ull << 20) : (2560ull << 20);
    const uint64_t load_pin_target =
        (have_load_budgets && load_budgets.pinned_bytes > 0)
            ? (load_budgets.pinned_bytes > load_pinned_headroom ? (load_budgets.pinned_bytes - load_pinned_headroom)
                                                                : (load_budgets.pinned_bytes * 3u / 4u))
            : 0;
    const bool exceeds_pinned_target =
        have_load_budgets && load_budgets.pinned_bytes > 0 && wr.host_peak_bytes > load_pin_target;
    if (have_load_budgets &&
        (!plan::check_hand_plan_fit(wr, manifest, load_budgets, &fit_why) || exceeds_pinned_target)) {
      if (load_budgets.pinned_bytes > 0) {
        std::unordered_map<int, int> phys_visits;
        for (const auto& st : manifest.steps) {
          for (const auto& u : st.uses) {
            if (u.object < 0 || size_t(u.object) >= manifest.objects.size()) continue;
            const auto& o = manifest.objects[size_t(u.object)];
            if (o.owner.kind == interfaces::OwnerKind::layer && o.kind == interfaces::ObjectKind::dense_weights) {
              phys_visits[o.owner.index] += 1;
            }
          }
        }
        std::vector<int> spillable;
        for (const auto& o : manifest.objects) {
          if (!is_weight_kind(o.kind) || o.bytes == 0) continue;
          const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
          if (load_wp.keep[size_t(o.id)] == plan::Keep::resident || session_pinned_keys_.count(k) != 0) continue;
          spillable.push_back(o.id);
        }
        // Keep-pinned priority at load phase=2:
        //   0) dense/head/embed/drafter weights (small, streamed across layers at full PCIe rate)
        //   1) lowest (visits * heat_share / bytes) cold expert objects (the cold/mid-tier experts that decode reads
        //      in place or swaps dynamically after observe_prompt, keeping them in pinned RAM with zero B2 re-tiering)
        //   2) highest (visits * heat_share / bytes) core GPU-resident experts (always resident in decode VRAM; only
        //      staged during wide prefill behind compute).
        std::sort(spillable.begin(), spillable.end(), [&](int a, int b) {
          const auto& oa = manifest.objects[size_t(a)];
          const auto& ob = manifest.objects[size_t(b)];
          const bool a_exp = (oa.kind == interfaces::ObjectKind::expert_group);
          const bool b_exp = (ob.kind == interfaces::ObjectKind::expert_group);
          if (a_exp != b_exp) return !a_exp;
          if (!a_exp) return a < b;
          const int va = std::max(1, phys_visits[oa.owner.index]);
          const int vb = std::max(1, phys_visits[ob.owner.index]);
          const int ea_tot = phys_expert_count_[oa.owner.index];
          const int eb_tot = phys_expert_count_[ob.owner.index];
          const double ha = expert_heat_.heat_share(oa.owner.index, int(oa.expert_first), int(oa.expert_count), ea_tot);
          const double hb = expert_heat_.heat_share(ob.owner.index, int(ob.expert_first), int(ob.expert_count), eb_tot);
          const double da = double(va) * ha * double(1ull << 30) / double(std::max<uint64_t>(oa.bytes, 1));
          const double db = double(vb) * hb * double(1ull << 30) / double(std::max<uint64_t>(ob.bytes, 1));
          if (std::fabs(da - db) > 1e-9 * std::max({1.0, da, db})) return da < db;  // coldest experts pinned FIRST!
          if (oa.expert_first != ob.expert_first) return oa.expert_first > ob.expert_first;
          if (oa.owner.index != ob.owner.index) return oa.owner.index > ob.owner.index;
          return a > b;
        });
        auto eval_spill = [&](size_t keep_pinned_count, uint64_t cap, plan::WalkPlan* wp_out,
                              plan::WalkResult* wr_out) -> bool {
          plan::WalkPlan trial = load_wp;
          if (trial.host_pageable.size() != manifest.objects.size()) trial.host_pageable.assign(manifest.objects.size(), 0);
          for (size_t i = 0; i < keep_pinned_count && i < spillable.size(); ++i) {
            trial.host_pageable[size_t(spillable[i])] = 0;
          }
          for (size_t i = keep_pinned_count; i < spillable.size(); ++i) {
            trial.host_pageable[size_t(spillable[i])] = 1;
          }
          plan::WalkResult twr = plan::walk(manifest, trial, wopt);
          if (!twr.valid || twr.host_peak_bytes > cap) return false;
          *wp_out = std::move(trial);
          *wr_out = std::move(twr);
          return true;
        };
        plan::WalkPlan best_wp;
        plan::WalkResult best_wr;
        if (eval_spill(0, load_pin_target, &best_wp, &best_wr)) {
          size_t lo = 0, hi = spillable.size();
          while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1) / 2;
            plan::WalkPlan twp;
            plan::WalkResult twr;
            if (eval_spill(mid, load_pin_target, &twp, &twr)) {
              lo = mid;
              best_wp = std::move(twp);
              best_wr = std::move(twr);
            } else {
              hi = mid - 1;
            }
          }
          load_wp = std::move(best_wp);
          wr = std::move(best_wr);
          if (opt_.verbose) {
            log::info("flyx: load phase=2 spilled %zu/%zu weight objects to pageable host slabs (pinned %.1f / %.1f MiB)",
                      spillable.size() - lo, spillable.size(),
                      double(wr.host_peak_bytes) / double(1ull << 20),
                      double(load_budgets.pinned_bytes) / double(1ull << 20));
          }
        } else if (eval_spill(0, load_budgets.pinned_bytes, &best_wp, &best_wr)) {
          // Keeping all session_pinned_keys_ pinned exceeds load_pin_target but still fits inside pinned_bytes:
          // spill 100% of non-session weights (do not binary-search back up) to maximize phase=0 stage/scratch
          // headroom without forcing B2 pageable->pinned re-tiering on decode host_read weights.
          load_wp = std::move(best_wp);
          wr = std::move(best_wr);
          if (opt_.verbose) {
            log::info("flyx: load phase=2 spilled %zu/%zu weight objects to pageable host slabs (pinned %.1f / %.1f MiB)",
                      spillable.size(), spillable.size(),
                      double(wr.host_peak_bytes) / double(1ull << 20),
                      double(load_budgets.pinned_bytes) / double(1ull << 20));
          }
        } else {
          // Even spilling 100% of non-session weights exceeds pinned_bytes: spill excess session_pinned weights too
          // (keeping them prioritized first) and drop any spilled keys from session_pinned_keys_ so R_home stays
          // consistent with the actual host slab tier.
          std::vector<int> all_weights;
          for (const auto& o : manifest.objects) {
            if (!is_weight_kind(o.kind) || o.bytes == 0) continue;
            const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
            if (load_wp.keep[size_t(o.id)] == plan::Keep::resident) continue;
            if (session_pinned_keys_.count(k) != 0) all_weights.push_back(o.id);
          }
          all_weights.insert(all_weights.end(), spillable.begin(), spillable.end());
          auto eval_all = [&](size_t keep_cnt, uint64_t cap, plan::WalkPlan* wp_out, plan::WalkResult* wr_out) -> bool {
            plan::WalkPlan trial = load_wp;
            if (trial.host_pageable.size() != manifest.objects.size()) trial.host_pageable.assign(manifest.objects.size(), 0);
            for (size_t i = 0; i < keep_cnt && i < all_weights.size(); ++i) {
              trial.host_pageable[size_t(all_weights[i])] = 0;
            }
            for (size_t i = keep_cnt; i < all_weights.size(); ++i) {
              trial.host_pageable[size_t(all_weights[i])] = 1;
            }
            plan::WalkResult twr = plan::walk(manifest, trial, wopt);
            if (!twr.valid || twr.host_peak_bytes > cap) return false;
            *wp_out = std::move(trial);
            *wr_out = std::move(twr);
            return true;
          };
          if (eval_all(0, load_budgets.pinned_bytes, &best_wp, &best_wr)) {
            size_t lo = 0, hi = all_weights.size();
            while (lo < hi) {
              const size_t mid = lo + (hi - lo + 1) / 2;
              plan::WalkPlan twp;
              plan::WalkResult twr;
              if (eval_all(mid, load_budgets.pinned_bytes, &twp, &twr)) {
                lo = mid;
                best_wp = std::move(twp);
                best_wr = std::move(twr);
              } else {
                hi = mid - 1;
              }
            }
            for (size_t i = lo; i < all_weights.size(); ++i) {
              const auto& o = manifest.objects[size_t(all_weights[i])];
              const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
              session_pinned_keys_.erase(k);
            }
            load_wp = std::move(best_wp);
            wr = std::move(best_wr);
            if (opt_.verbose) {
              log::info("flyx: load phase=2 spilled %zu/%zu total weight objects to pageable host slabs (pinned %.1f / %.1f MiB)",
                        all_weights.size() - lo, all_weights.size(),
                        double(wr.host_peak_bytes) / double(1ull << 20),
                        double(load_budgets.pinned_bytes) / double(1ull << 20));
            }
          } else {
            log::warn("flyx: load floor_plan exceeds budgets (%s); deferring weight migration", fit_why.c_str());
            return true;
          }
        }
      } else {
        log::warn("flyx: load floor_plan exceeds budgets (%s); deferring weight migration", fit_why.c_str());
        return true;
      }
    }
  }
  plan::FlatResourcePlan flat =
      plan::flatten_resource_plan(manifest, wr, primary_req, max_ws_bytes, &max_obj_bytes, &load_wp);
  flat.mutable_c_plan()->phase = 2u;  // load-time VA reservation + VMM cost probe (no physical pool prewarm)
  if (hand_plan_) {
    // Use the validated hand plan's exact pinned peak (never the unoptimized floor_plan's ~18 GiB peak),
    // and reserve stream_arena VA for the full multi-chunk peak so later passes grow in-place without relocating.
    flat.mutable_c_plan()->host_peak_bytes = hand_plan_host_peak;
    if (hand_plan_stream_arena > flat.c_plan()->stream_arena_bytes) {
      flat.mutable_c_plan()->stream_arena_bytes = hand_plan_stream_arena;
    }
  }
  flyx_res_vmm_cost measured_vmm{};
  uint32_t active_mask = ~0u;
  std::vector<uint64_t> actual_obj_bytes(flat.objects.size(), 0);
  flat.mutable_c_plan()->out_vmm_cost = &measured_vmm;
  flat.mutable_c_plan()->out_active_classes_mask = &active_mask;
  flat.mutable_c_plan()->out_object_bytes = actual_obj_bytes.empty() ? nullptr : actual_obj_bytes.data();
  // ABI 114: the reads the open was given, for this call's packing of the experts it deferred alone.
  flat.mutable_c_plan()->file_reads = calibrate_after_pack ? pack_reads : nullptr;
  plan_allocator_.invalidate();
  const int published = api_->set_resource_plan(bm_, flat.c_plan());
  flat.mutable_c_plan()->file_reads = nullptr;
  if (published != 0) {
    const char* berr = api_->last_error ? api_->last_error() : "set_resource_plan failed";
    resource_plan_error_ = berr ? berr : "set_resource_plan failed";
    log::warn("flyx: set_resource_plan (load): %s", resource_plan_error_.c_str());
    if (hand_plan_) {  // F-12, as the walk failure above
      if (err) *err = std::string("set_resource_plan (load): ") + resource_plan_error_;
      return false;
    }
    return true;
  }
  record_backend_object_bytes(flat, actual_obj_bytes);
  resource_active_classes_mask_ = active_mask;
  resource_plan_bm_ = bm_;
  active_resource_phase_ = 2;
  if (measured_vmm.granule_bytes > 0 && measured_vmm.map_ms_per_granule > 0.0 &&
      measured_vmm.unmap_ms_per_granule > 0.0 && measured_vmm.access_ms_per_granule > 0.0) {
    plan::VmmCostModel vm;
    vm.granule_bytes = measured_vmm.granule_bytes;
    vm.map_ms_per_granule = measured_vmm.map_ms_per_granule;
    vm.unmap_ms_per_granule = measured_vmm.unmap_ms_per_granule;
    vm.access_ms_per_granule = measured_vmm.access_ms_per_granule;
    resource_vmm_cost_ = vm;
  }
  unified_planner_.clear_cache();
  plan_allocator_.clear();
  {
    std::unordered_set<uint64_t> load_pageable_keys;
    for (const auto& o : manifest.objects) {
      if (is_weight_kind(o.kind) && size_t(o.id) < load_wp.host_pageable.size() &&
          load_wp.host_pageable[size_t(o.id)] != 0) {
        load_pageable_keys.insert(o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part));
      }
    }
    const bool single_copy_experts = calibrate_after_pack &&
        std::any_of(manifest.objects.begin(), manifest.objects.end(), [&](const auto& o) {
          return o.kind == interfaces::ObjectKind::expert_group &&
                 load_wp.keep[size_t(o.id)] == plan::Keep::resident &&
                 size_t(o.id) < load_wp.ownership.size() &&
                 load_wp.ownership[size_t(o.id)] == plan::OwnershipPolicy::single_copy;
        });
    plan_allocator_.seed_host_pageable_keys(load_pageable_keys, single_copy_experts);
  }
  unified_manifest_ready_ = true;
  // The published plan made the paged K/V slots an OWNER build binds: B1 is priced again (before it, OWNER built as
  // LIVE does where there are no slots, at Bn).
  invalidate_session_bills();

  if (!calibrate_after_pack) {
    initialize_load_prices();
  } else {
    // Phase-2 publish just bound paged_weights: refresh ABI-112 cold_layer_caps before solving R_home.
    refresh_cold_layer_caps();
  }

  if (calibrate_after_pack && !can_seed_rounds) {
    if (!time_bound_load_rounds(err)) return false;
    has_full_width_sample_ = true;
  }

  // Solve canonical steady-state decode layout R_home directly from the manifest walk (Lane A2) whenever the backend
  // did not lock a fixed open layout (or to seed UnifiedPlanner's steady cache at load).
  // Reset any preliminary skeleton steady budget so R_home sees live post-phase-2 memory and full cold_layer_caps.
  steady_decode_budgets_.reset();
  plan::UnifiedPlan load_r_home;
  plan::WorkBatch load_dec_work;
  if (hardware_speeds_.valid()) {
    load_dec_work = make_unified_work_batch(/*rows=*/1, /*pos_begin=*/0, /*is_decode_round=*/true);
    const exec::LoopContext lctx = make_unified_loop_context();
    plan::PlanRequest hreq;
    hreq.bound_model = load_bound_model_ptr;
    hreq.state = exec::snapshot_runtime_state(lctx, load_dec_work);
    steady_decode_budgets_ = hreq.state.budgets;
    hreq.speeds = &hardware_speeds_;
    hreq.expert_heat = &expert_heat_;
    hreq.work = load_dec_work;
    hreq.build_manifest = [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); };
    hreq.estimate_step_work = lctx.estimate_step_work;
    hreq.model_name = model_file().arch();
    // Solve load-time R_home for the expected post-prefill steady context (16K on long contexts,
    // or 1 on tiny contexts) so 384K-1M loads immediately seed Strata/3-tier decode without mapping 6-16 GiB of
    // temporary Exact KV in VRAM or re-tiering weights on the first request.
    const int64_t load_home_ctx =
        (opt_.max_ctx >= 65536) ? std::min<int64_t>(opt_.max_ctx, 16384) : 1;
    load_r_home = unified_planner_.solve_steady_layout(hreq, /*post_ctx=*/load_home_ctx);
    if (load_r_home.ok) {
      if ((default_resource_layers_.empty() || pre_r_home_solved) && !load_r_home.layers.empty()) {
        default_resource_layers_.clear();
        default_resource_layers_.reserve(load_r_home.layers.size());
        for (const auto& lr : load_r_home.layers) {
          default_resource_layers_.push_back({lr.dense_on_device, lr.resident_experts});
        }
      }
      for (uint64_t k : load_r_home.host_read_keys) session_pinned_keys_.insert(k);
      for (uint64_t k : load_r_home.off_gpu_keys) decode_off_gpu_keys_.insert(k);
      plan_allocator_.seed_session_keys(session_pinned_keys_, decode_off_gpu_keys_);
    }
    if (load_r_home.ok && opt_.verbose) {
      int min_exp = INT32_MAX, max_exp = 0, dense_gpu = 0, n_layers = 0, cpu_cold_layers = 0;
      for (size_t li = 1; li + 1 < load_r_home.layers.size(); ++li) {
        ++n_layers;
        if (load_r_home.layers[li].dense_on_device) ++dense_gpu;
        if (load_r_home.layers[li].cold_on_cpu) ++cpu_cold_layers;
        min_exp = std::min(min_exp, load_r_home.layers[li].resident_experts);
        max_exp = std::max(max_exp, load_r_home.layers[li].resident_experts);
      }
      if (min_exp == INT32_MAX) min_exp = 0;
      const uint64_t solve_budget = steady_decode_budgets_ ? steady_decode_budgets_->device_bytes : 0;
      log::info("flyx: unified R_home solved from walk (kv=%s, cold=%s): %d/%d dense on GPU, experts/layer %d..%d, "
                "held peak %.1f MiB, budget %.1f MiB (slack %.1f MiB)",
                load_r_home.kv_indexed ? "strata" : "exact", cpu_cold_layers > 0 ? "cpu" : "gpu_host_read",
                dense_gpu, n_layers, min_exp, max_exp, double(load_r_home.held_peak_bytes) / double(1ull << 20),
                double(solve_budget) / double(1ull << 20),
                double(solve_budget > load_r_home.held_peak_bytes ? solve_budget - load_r_home.held_peak_bytes : 0) /
                    double(1ull << 20));
    }
  }
  if (can_seed_rounds) {
    if (!seed_unified_round_costs(load_r_home, manifest, err)) return false;
    has_full_width_sample_ = true;
  }
  plan_allocator_.seed_session_keys(session_pinned_keys_, decode_off_gpu_keys_);
  auto make_base_areq = [&](const plan::UnifiedPlan& up, const plan::WorkBatch& wb, bool seed_only, bool include_lent,
                            const plan::BudgetForShapeQueryFn& budget_for_shape = {}) {
    exec::AllocateRequest areq;
    areq.api = api_;
    areq.bmodel = bm_;
    areq.bound_model = load_bound_model_ptr;
    areq.plan = &up;
    areq.work = wb;
    areq.seed_only = seed_only;
    areq.include_lent_in_arena = include_lent;
    // Only a real (non-seed) prefill bind carries the live-budget query: prepare() checks its actual pass shape
    // before touching the backend. The phase=4 seed and a steady decode round are never handed the query, so
    // neither is budget-checked here (prepare also skips both: a seed moves nothing, a planner decode round was
    // solved against the steady budgets and its fast path makes no query).
    if (!seed_only && up.phase == 0) areq.budget_for_shape = budget_for_shape;
    areq.active_classes_mask = resource_active_classes_mask_;
    areq.vmm_cost = resource_vmm_cost_;
    if (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0) {
      areq.held_granule_bytes = resource_vmm_cost_->granule_bytes;
    }
    areq.build_manifest = [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); };
    return areq;
  };
  if (hand_plan_) {
    // Load-time prefill preparation: when a hand plan is active, request 0 runs that prefill plan first.
    // 1. Seed decode's cached plan, dev_pool_ peak, and resident weight hold list (phase 4: zero decode mapping or
    //    weight copy at load) so request 0 gets full tail-of-pass decode preload and zero mid-session cuMemCreate.
    // 2. Publish the validated hand prefill plan (phase 0) right at load so host_pool_, host_scratch_arena_,
    //    persistent KV backing, pinned stage ring, and the streaming arena are all allocated and warm before
    //    request 0 starts (eliminating the cold request-0 setup stall and PCIe Gen1 drop).
    if (unified_loop_available() && !plan::use_new_planner() && load_r_home.ok) {
      default_resource_layers_.clear();
      default_resource_layers_.reserve(load_r_home.layers.size());
      for (const auto& lr : load_r_home.layers) {
        default_resource_layers_.push_back({lr.dense_on_device, lr.resident_experts});
      }
      const exec::PreparedExecution seed_prep = plan_allocator_.prepare(
          make_base_areq(load_r_home, load_dec_work, /*seed_only=*/true, /*include_lent=*/false));
      if (!seed_prep.ok) {
        resource_plan_error_ = std::string("decode resource plan seed failed: ") + seed_prep.error;
        if (err) *err = resource_plan_error_;
        return false;
      }
      const plan::WorkBatch hp_work =
          make_unified_work_batch(hand_plan_->shape.rows, /*pos_begin=*/0, /*is_decode_round=*/false);
      const exec::LoopContext lctx = make_unified_loop_context();
      const plan::UnifiedPlan hp_plan = solve_load_prefill(lctx, hp_work, load_bound_model_ptr);
      if (!hp_plan.ok || hp_plan.phase != 0) {
        resource_plan_error_ = std::string("initial hand prefill resource plan failed: ") +
                               (hp_plan.error.empty() ? "hand plan solve failed" : hp_plan.error);
        if (err) *err = resource_plan_error_;
        return false;
      }
      const exec::PreparedExecution pf_prep = plan_allocator_.prepare(
          make_base_areq(hp_plan, hp_work, /*seed_only=*/false, /*include_lent=*/true, lctx.budget_for_shape));
      if (!pf_prep.ok) {
        resource_plan_error_ = std::string("initial hand prefill resource plan failed: ") + pf_prep.error;
        if (err) *err = resource_plan_error_;
        return false;
      }
      const int hp_pass_rows = (hp_plan.shape.pass_rows > 0 && hp_plan.shape.pass_rows < hp_plan.shape.rows)
                                   ? hp_plan.shape.pass_rows
                                   : hp_plan.shape.rows;
      active_resource_phase_ = 0;
      active_prefill_res_rows_ = hp_pass_rows;
      active_prefill_res_pos_ = 0;
      active_prefill_res_order_ = (hp_plan.shape.order == interfaces::ManifestOrder::layer_by_layer)
                                      ? interfaces::PrefillOrder::layer_by_layer
                                      : interfaces::PrefillOrder::pass_by_pass;
      active_prefill_res_sub_ = hp_plan.shape.sub_rows;
    } else {
      if (!default_resource_layers_.empty()) {
        std::string dec_err;
        if (!publish_decode_resource_plan(default_resource_layers_, &dec_err, /*seed_only=*/true)) {
          resource_plan_error_ = std::string("decode resource plan seed failed: ") + dec_err;
          if (err) *err = resource_plan_error_;
          return false;
        }
      }
      const int hp_width = (hand_plan_->shape.pass_rows > 0 && hand_plan_->shape.pass_rows < hand_plan_->shape.rows)
                               ? hand_plan_->shape.pass_rows
                               : hand_plan_->shape.rows;
      const interfaces::PrefillOrder hp_order =
          (hand_plan_->shape.order == interfaces::ManifestOrder::layer_by_layer)
              ? interfaces::PrefillOrder::layer_by_layer
              : interfaces::PrefillOrder::pass_by_pass;
      std::string pf_err;
      if (!publish_prefill_resource_plan_for_shape(hp_width, hp_order, hand_plan_->shape.sub_rows, {}, &pf_err,
                                                   /*pos_begin=*/0, /*request_rows=*/hand_plan_->shape.rows)) {
        resource_plan_error_ = std::string("initial hand prefill resource plan failed: ") + pf_err;
        if (err) *err = resource_plan_error_;
        return false;
      }
    }
  } else if (publish_initial_decode && load_r_home.ok) {
    // Seed the return layout without copying weights. Until a request supplies actual rows, prefer
    // a prefill layout inside that pool and the same pass limits as the reservation. The first request
    // plans again for its own shape. A rejected quote leaves the decode layout available as a fallback.
    default_resource_layers_.clear();
    default_resource_layers_.reserve(load_r_home.layers.size());
    for (const auto& lr : load_r_home.layers) {
      default_resource_layers_.push_back({lr.dense_on_device, lr.resident_experts});
    }

    bool loaded_into_prefill = false;
    const bool legacy_override =
        opt_.gpu_experts >= 0 || !interfaces::backend_opt_get(opt_.backend_options, "gpu_experts").empty() ||
        interfaces::backend_opt_get(opt_.backend_options, "expert_path") == "cpu";
    bool enough_pinned_for_load_prefill = true;
    if (api_->host_pinned) {
      uint64_t pin_use = 0, pin_cap = 0;
      if (api_->host_pinned(&pin_use, &pin_cap) == 0 && pin_cap > 0) {
        const uint64_t pin_left = pin_cap > pin_use ? (pin_cap - pin_use) : 0;
        if (pin_left < (1024ull << 20)) enough_pinned_for_load_prefill = false;
      }
    }
    if (unified_loop_available() && !legacy_override && !plan::use_new_planner() && enough_pinned_for_load_prefill) {
      // Solve the initial prefill plan BEFORE phase=4 dev_pool_.prewarm() allocates unmapped VMM handles
      // (which decrease cudaMemGetInfo free ahead of Windows WDDM DXGI commit and would skew wddm_budget_reserve).
      const plan::WorkBatch pf_work =
          make_unified_work_batch(target_rows, /*pos_begin=*/0, /*is_decode_round=*/false);
      const exec::LoopContext lctx = make_unified_loop_context();
      const plan::UnifiedPlan load_pf_plan = solve_load_prefill(lctx, pf_work, load_bound_model_ptr);
      if (opt_.verbose) {
        // Pre-solve only: solved says plan() returned ok, bound_yet is still 0 -- the publish below (and its
        // "loaded directly" log) is what actually binds it. Probe fields are the solver's own (see UnifiedPlan).
        log::info("flyx: load default prefill plan (rows=%d): solved=%d bound_yet=%d walk_pull=%d walk_stage=%d "
                  "solver_walks=%zu probe_pull=%d probe_stage=%d probe_walks=%zu probe_truncated=%d "
                  "probe_won_in_solver=%d",
                  target_rows, load_pf_plan.ok ? 1 : 0, loaded_into_prefill ? 1 : 0,
                  load_pf_plan.walk_plan.pull_ahead, load_pf_plan.walk_plan.stage_ahead,
                  load_pf_plan.prefill_solver_walks_evaluated, load_pf_plan.prefill_depth_probe_pull,
                  load_pf_plan.prefill_depth_probe_stage, load_pf_plan.prefill_depth_probe_walks,
                  load_pf_plan.prefill_depth_probe_truncated ? 1 : 0,
                  load_pf_plan.prefill_depth_probe_won ? 1 : 0);
      }
      if (load_pf_plan.ok && load_pf_plan.phase == 0 &&
          load_pf_plan.held_peak_bytes <= load_r_home.held_peak_bytes) {
        const exec::PreparedExecution seed_prep =
            plan_allocator_.prepare(make_base_areq(load_r_home, load_dec_work, /*seed_only=*/true,
                                                   /*include_lent=*/false));
        if (seed_prep.ok) {
          const exec::PreparedExecution pf_prep = plan_allocator_.prepare(make_base_areq(
              load_pf_plan, pf_work, /*seed_only=*/false, /*include_lent=*/true, lctx.budget_for_shape));
          if (pf_prep.ok) {
            const int pf_pass_rows =
                (load_pf_plan.shape.pass_rows > 0 && load_pf_plan.shape.pass_rows < load_pf_plan.shape.rows)
                    ? load_pf_plan.shape.pass_rows
                    : load_pf_plan.shape.rows;
            active_resource_phase_ = 0;
            active_prefill_res_rows_ = pf_pass_rows;
            active_prefill_res_pos_ = 0;
            active_prefill_res_order_ =
                (load_pf_plan.shape.order == interfaces::ManifestOrder::layer_by_layer)
                    ? interfaces::PrefillOrder::layer_by_layer
                    : interfaces::PrefillOrder::pass_by_pass;
            active_prefill_res_sub_ = load_pf_plan.shape.sub_rows;
            loaded_into_prefill = true;
            if (opt_.verbose) {
              log::info("flyx: loaded directly into default %d-row prefill layout (pass_rows=%d, order=%s, "
                        "sub_rows=%d, held %.1f MiB)",
                        target_rows, pf_pass_rows,
                        load_pf_plan.shape.order == interfaces::ManifestOrder::layer_by_layer ? "lbl" : "pbp",
                        load_pf_plan.shape.sub_rows, double(load_pf_plan.held_peak_bytes) / double(1ull << 20));
            }
          } else if (pf_prep.failure == exec::PrepareFailure::backend_unknown) {
            // set_resource_plan failed (or threw): residency is unknown and this prepare must never be retried or
            // followed by another publish. Fail the load with the prepare's own diagnostic, verbatim.
            resource_plan_error_ = std::string("initial load prefill resource plan failed: ") + pf_prep.error;
            if (err) *err = resource_plan_error_;
            return false;
          } else if (opt_.verbose) {
            // Rejected before the backend was touched (e.g. the live budgets shrank since the solve, or no quote
            // was available): nothing was published for this pass, so the decode R_home fallback below may run.
            log::warn("flyx: default %d-row prefill load publish failed (%s); falling back to decode R_home",
                      target_rows, pf_prep.error.c_str());
          }
        } else if (seed_prep.failure == exec::PrepareFailure::backend_unknown) {
          // As above for the phase=4 seed: its failed backend call leaves residency unknown; do not publish decode
          // R_home over it, and keep the seed's diagnostic as the load's reason.
          resource_plan_error_ = std::string("initial decode seed resource plan failed: ") + seed_prep.error;
          if (err) *err = resource_plan_error_;
          return false;
        }
      }
    }
    if (!loaded_into_prefill) {
      const exec::PreparedExecution prep = plan_allocator_.prepare(
          make_base_areq(load_r_home, load_dec_work, /*seed_only=*/false, /*include_lent=*/false));
      if (!prep.ok) {
        resource_plan_error_ = std::string("initial unified decode R_home failed: ") + prep.error;
        if (err) *err = resource_plan_error_;
        return false;
      }
      active_resource_phase_ = 1;
    }
  } else if (publish_initial_decode && !default_resource_layers_.empty()) {
    std::string dec_err;
    if (!publish_decode_resource_plan(default_resource_layers_, &dec_err)) {
      resource_plan_error_ = std::string("initial decode resource plan failed: ") + dec_err;
      if (err) *err = resource_plan_error_;
      return false;
    }
  }
  // After load-time paged weight migration & gather probing, session scratch/graph reservations can shrink
  // (e.g. paged decode gather 0/24 drops unused multi-row gather buffers), so more VRAM may be available than
  // the frozen budget R_home was solved against; the reverse also holds (the publish retained mappings the
  // solve had not yet created). Sync the frozen steady budget to the post-publish budget either way: keeping
  // only a raise left request 0's R_home solving against the larger, stale figure and expanding into room the
  // publish had already spent, while a dropped frozen budget would waste the freed scratch. A post-publish
  // budget of 1 is compute_prefill_budgets' known no-room value (only 0 is unknown), so it constrains the
  // frozen budget too; an unknown 0 (synced_steady_decode_device_bytes) keeps the frozen budget.
  if (steady_decode_budgets_) {
    plan::HandPlanShape dec_sh;
    dec_sh.rows = 0;
    dec_sh.pass_rows = 0;
    plan::PrefillBudgets post_b;
    const uint64_t synced_device_bytes =
        prefill_budgets(dec_sh, &post_b, nullptr)
            ? plan::synced_steady_decode_device_bytes(steady_decode_budgets_->device_bytes, post_b.device_bytes)
            : steady_decode_budgets_->device_bytes;
    if (synced_device_bytes != steady_decode_budgets_->device_bytes) {
      const uint64_t frozen_before = steady_decode_budgets_->device_bytes;
      steady_decode_budgets_->device_bytes = synced_device_bytes;
      if (opt_.verbose) {
        flyx_memory_info post_mi{};
        const bool have_mi = api_->memory && api_->memory(bm_, &post_mi) == 0;
        const auto mib = [](uint64_t bytes) { return double(bytes) / double(1ull << 20); };
        log::info("flyx: steady decode budget after publish: frozen %.1f MiB -> %.1f MiB (R_home held peak "
                  "%.1f MiB; free %.1f MiB paged_device %.1f MiB reclaimable %.1f MiB)",
                  mib(frozen_before), mib(post_b.device_bytes), mib(load_r_home.held_peak_bytes),
                  have_mi ? mib(post_mi.free) : 0.0, have_mi ? mib(post_mi.paged_device) : 0.0,
                  have_mi ? mib(post_mi.reclaimable_device) : 0.0);
      }
    }
  }
  snapshot_router_hits_baseline();
  return true;
}

namespace {
bool apply_layer_residency_to_walk(const interfaces::ResourceManifest& manifest, std::span<const LayerShape> layers,
                                   bool decode_phase, bool check_host_accessibility, const flyx_backend_api* api,
                                   flyx_bmodel* bm, plan::WalkPlan* wp, std::string* err) {
  if (layers.size() < 2 || !wp) return true;
  // Map physical_layer -> (LayerShape, first target-layer visit) using manifest.steps (which records
  // visit -> physical_layer for looped models where layers[1..V] is indexed by visit while weight objects
  // are owned by physical_layer).
  std::unordered_map<int, LayerShape> phys_shape;
  std::unordered_map<int, int> phys_visit;
  const size_t n_visits = layers.size() - 2;
  for (const auto& st : manifest.steps) {
    if (st.kind != interfaces::StepKind::layer || st.physical_layer < 0 || st.visit < 0 ||
        size_t(st.visit) >= n_visits)
      continue;
    const LayerShape& ls = layers[size_t(st.visit) + 1];
    auto it = phys_shape.find(st.physical_layer);
    if (it == phys_shape.end()) {
      phys_shape.emplace(st.physical_layer, ls);
      phys_visit.emplace(st.physical_layer, st.visit);
    } else {
      it->second.dense_on_device = it->second.dense_on_device || ls.dense_on_device;
      it->second.resident_experts = std::min(it->second.resident_experts, ls.resident_experts);
    }
  }
  auto lookup_phys = [&](int p, LayerShape* out, int* visit_out) -> bool {
    if (auto it = phys_shape.find(p); it != phys_shape.end()) {
      *out = it->second;
      if (visit_out) {
        auto vit = phys_visit.find(p);
        *visit_out = vit != phys_visit.end() ? vit->second : p;
      }
      return true;
    }
    if (p >= 0 && size_t(p) < n_visits) {
      *out = layers[size_t(p) + 1];
      if (visit_out) *visit_out = p;
      return true;
    }
    return false;
  };
  const bool can_query_host_copy = api && bm && flyx_backend_has_expert_host_copy(api);
  for (const auto& o : manifest.objects) {
    if (o.id < 0 || size_t(o.id) >= wp->keep.size()) continue;
    if (o.kind == interfaces::ObjectKind::embed_weights) {
      wp->keep[size_t(o.id)] = layers.front().dense_on_device ? plan::Keep::resident : plan::Keep::host_read;
    } else if (o.kind == interfaces::ObjectKind::head_weights) {
      wp->keep[size_t(o.id)] =
          layers.back().dense_on_device ? plan::Keep::resident : (decode_phase ? plan::Keep::host_read : plan::Keep::streamed);
    } else if (o.kind == interfaces::ObjectKind::dense_weights && o.owner.kind == interfaces::OwnerKind::layer) {
      LayerShape ls{};
      if (lookup_phys(o.owner.index, &ls, nullptr)) {
        // Non-resident dense layers in decode read from GPU-accessible pinned host memory (as embed and head do),
        // never streamed through the streaming arena (captured decode CUDA graphs hold fixed pointers).
        wp->keep[size_t(o.id)] =
            ls.dense_on_device ? plan::Keep::resident : (decode_phase ? plan::Keep::host_read : plan::Keep::streamed);
      }
    } else if (o.kind == interfaces::ObjectKind::expert_group && o.owner.kind == interfaces::OwnerKind::layer) {
      if (o.expert_count == 0) {
        throw std::logic_error("apply_layer_residency_to_walk: expert_group '" + o.name +
                               "' has expert_count == 0 (manifest must declare exact [expert_first, expert_count))");
      }
      LayerShape ls{};
      int visit_idx = -1;
      if (lookup_phys(o.owner.index, &ls, &visit_idx)) {
        // Group-size independent: residency follows the manifest's declared expert_first directly (never part * const).
        const bool resident = int(o.expert_first) < ls.resident_experts;
        if (resident) {
          wp->keep[size_t(o.id)] = plan::Keep::resident;
        } else if (decode_phase) {
          // GPU kernels can only read host_read objects directly from GPU-accessible pinned memory, and captured
          // decode CUDA graphs cannot stream objects through the streaming arena. Refuse loudly at load/publish
          // rather than demoting to streamed and failing after prefill.
          // Before the first real publish migrates weights off legacy MappedExperts (active_resource_phase_ == 2),
          // expert_host_copy inspects MappedExperts' histogram-reordered slots (where a resident slot without a
          // duplicate mirror returns 0); bind_paged_weights migrates Phase-A layers into pinned HostSlabs and
          // enforces gpu_accessible on every host_read group itself.
          bool gpu_host_ok = true;
          if (check_host_accessibility && can_query_host_copy && visit_idx >= 0) {
            const int hc = api->expert_host_copy(bm, visit_idx, int(o.expert_first));
            if (hc == 0) gpu_host_ok = false;
          }
          if (!gpu_host_ok) {
            if (err) {
              *err = "decode resource plan: cold expert group '" + o.name +
                     "' is in pageable host memory (not GPU-accessible for host_read), and captured decode CUDA "
                     "graphs cannot stream objects through the streaming arena; raise pinned host memory or keep "
                     "more experts resident";
            }
            return false;
          }
          wp->keep[size_t(o.id)] = plan::Keep::host_read;
        } else {
          wp->keep[size_t(o.id)] = plan::Keep::streamed;
        }
      }
    }
  }
  return true;
}

bool layer_shapes_equal(std::span<const LayerShape> a, std::span<const LayerShape> b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].dense_on_device != b[i].dense_on_device || a[i].resident_experts != b[i].resident_experts) return false;
  }
  return true;
}
}  // namespace

bool Engine::publish_decode_resource_plan(std::span<const LayerShape> layers, std::string* err, bool seed_only) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!bm_ || !model_ || !flyx_backend_has_resource_plan(api_)) return true;
  if (!seed_only && !hand_plan_ && !resource_plan_error_.empty() &&
      (active_resource_phase_ < 0 || active_resource_phase_ == 3))
    return true;
  interfaces::ManifestRequest req;
  req.phase = interfaces::ManifestPhase::decode;
  req.rows = 1;
  req.pass_rows = 1;
  req.round_rows = 1;
  req.context = std::max<int64_t>(opt_.max_ctx, 1);
  req.speculation = (drafter_ != "none" && model_->drafters() > 0);
  req.kv_fp8 = (opt_.kv == FLYX_KV_FP8);
  req.kv_draft = (opt_.kv_method != "exact");
  req.expert_group = default_expert_group_size();

  const auto target = layers.empty() ? std::span<const LayerShape>(default_resource_layers_) : layers;
  const uint64_t vmm_gran = (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0)
                                ? resource_vmm_cost_->granule_bytes
                                : 0;
  const bool cache_hit = !seed_only && cached_decode_plan_.valid && active_resource_phase_ != 2 &&
                         cached_decode_plan_.bm == bm_ && cached_decode_plan_.context == req.context &&
                         cached_decode_plan_.speculation == req.speculation &&
                         cached_decode_plan_.kv_fp8 == req.kv_fp8 && cached_decode_plan_.kv_draft == req.kv_draft &&
                         cached_decode_plan_.active_classes_mask == resource_active_classes_mask_ &&
                         cached_decode_plan_.vmm_granule_bytes == vmm_gran &&
                         layer_shapes_equal(cached_decode_plan_.layers, target);
  if (cache_hit) {
    if (active_resource_phase_ == 1 && plan_allocator_.active_phase() != 0) return true;
    plan_allocator_.invalidate();
    if (api_->set_resource_plan(bm_, cached_decode_plan_.flat.c_plan()) != 0) {
      const char* berr = api_->last_error ? api_->last_error() : "set_resource_plan failed";
      resource_plan_error_ = berr ? berr : "set_resource_plan failed";
      if (err) *err = resource_plan_error_;
      return false;
    }
    for (uint64_t k : cached_decode_plan_.host_read_keys) session_pinned_keys_.insert(k);
    active_resource_phase_ = 1;
    active_prefill_res_rows_ = 0;
    active_prefill_res_layers_.clear();
    return true;
  }

  const interfaces::ResourceManifest manifest = build_adjusted_manifest(req);
  if (manifest.objects.empty()) return true;

  plan::WalkPlan wp = plan::floor_plan(manifest);
  std::string res_err;
  if (!apply_layer_residency_to_walk(manifest, target, /*decode_phase=*/true,
                                     /*check_host_accessibility=*/active_resource_phase_ != 2, api_, bm_, &wp,
                                     &res_err)) {
    resource_plan_error_ = res_err;
    if (err) *err = res_err;
    return false;
  }
  // The visit K/V planes and ShortConv windows stay resident whole for decode: prefill released each
  // visit's cache after its visit, and every round reads them all again (class 2's decode publish,
  // reconciled into this one decode publish that also carries the weights residency above).
  // Decode row results (round_rows <= FLYX_MAX_ROWS) live in the sequence's fixed-address round arena
  // for captured CUDA graphs, never streamed through the prefill streaming arena: mark them lent.
  for (const auto& o : manifest.objects) {
    if (((o.kind == interfaces::ObjectKind::kv_exact || o.kind == interfaces::ObjectKind::recurrent_state) &&
         o.owner.kind == interfaces::OwnerKind::visit) ||
        o.kind == interfaces::ObjectKind::drafter_weights) {
      wp.keep[size_t(o.id)] = plan::Keep::resident;
    } else if (o.kind == interfaces::ObjectKind::kv_exact || o.kind == interfaces::ObjectKind::kv_draft ||
               o.kind == interfaces::ObjectKind::recurrent_state || o.kind == interfaces::ObjectKind::row_result ||
               o.kind == interfaces::ObjectKind::feature_tap) {
      // Non-visit K/V (e.g. drafter K/V), decode row results, and decode feature taps live in fixed-address
      // sequence buffers for captured CUDA graphs, never streamed through the prefill streaming arena.
      wp.keep[size_t(o.id)] = plan::Keep::lent;
    }
  }

  plan::WalkOptions wopt;
  wopt.vmm = resource_vmm_cost_;
  if (vmm_gran > 0) wopt.held_granule_bytes = vmm_gran;
  wopt.stream_arena_kind_mask = resource_active_classes_mask_;
  // Decode runs captured CUDA graphs with fixed seq-arena workspace and row buffers; it never maps a
  // transient streaming arena or paged row_result granules (S2).
  wopt.include_workspace_in_arena = false;
  wopt.exclude_decode_lent_rows = true;
  const plan::WalkResult wr = plan::walk(manifest, wp, wopt);
  if (!wr.valid) {
    resource_plan_error_ = wr.error ? wr.error : "invalid decode resource walk";
    if (err) *err = resource_plan_error_;
    return false;
  }
  plan::StreamArenaOptions arena_opt;
  arena_opt.object_kind_mask = resource_active_classes_mask_;
  arena_opt.include_workspace = false;
  const plan::StreamArenaPlan arena_plan = plan::plan_stream_arena(manifest, wp, wr, arena_opt);
  std::string arena_why;
  if (!arena_plan.valid || !plan::validate_stream_arena(manifest, wp, wr, arena_plan, &arena_why)) {
    resource_plan_error_ = !arena_plan.valid
                               ? (arena_plan.error.empty() ? "decode stream arena planning failed" : arena_plan.error)
                               : arena_why;
    if (err) *err = std::string("decode stream arena planning failed: ") + resource_plan_error_;
    return false;
  }
  plan::FlatResourcePlan flat = plan::flatten_resource_plan(manifest, wr, req, 0, nullptr, &wp, &arena_plan);
  plan_allocator_.invalidate();
  if (seed_only) {
    flyx_resource_plan seed_plan = *flat.c_plan();
    seed_plan.phase = 4u;
    if (api_->set_resource_plan(bm_, &seed_plan) != 0) {
      const char* berr = api_->last_error ? api_->last_error() : "set_resource_plan failed";
      resource_plan_error_ = berr ? berr : "set_resource_plan failed";
      if (err) *err = resource_plan_error_;
      return false;
    }
  } else if (api_->set_resource_plan(bm_, flat.c_plan()) != 0) {
    const char* berr = api_->last_error ? api_->last_error() : "set_resource_plan failed";
    resource_plan_error_ = berr ? berr : "set_resource_plan failed";
    if (err) *err = resource_plan_error_;
    return false;
  }
  std::vector<uint64_t> host_read_keys;
  for (const auto& o : manifest.objects) {
    if (wp.keep[size_t(o.id)] == plan::Keep::host_read) {
      const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
      session_pinned_keys_.insert(k);
      host_read_keys.push_back(k);
    }
  }
  if (seed_only || active_resource_phase_ != 2) {
    cached_decode_plan_.valid = true;
    cached_decode_plan_.bm = bm_;
    cached_decode_plan_.context = req.context;
    cached_decode_plan_.speculation = req.speculation;
    cached_decode_plan_.kv_fp8 = req.kv_fp8;
    cached_decode_plan_.kv_draft = req.kv_draft;
    cached_decode_plan_.active_classes_mask = resource_active_classes_mask_;
    cached_decode_plan_.vmm_granule_bytes = vmm_gran;
    cached_decode_plan_.layers.assign(target.begin(), target.end());
    cached_decode_plan_.flat = std::move(flat);
    cached_decode_plan_.host_read_keys = std::move(host_read_keys);
  }
  if (!seed_only) {
    active_resource_phase_ = 1;
    active_prefill_res_rows_ = 0;
    active_prefill_res_layers_.clear();
  }
  return true;
}

void Engine::note_resource_phase(int phase) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  active_resource_phase_ = phase;
  if (phase != 0) {
    active_prefill_res_rows_ = 0;
    active_prefill_res_layers_.clear();
  }
}

bool Engine::ensure_decode_resource_plan(std::string* err) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!bm_ || !model_ || !flyx_backend_has_resource_plan(api_)) return true;
  if (unified_loop_available() && !plan::use_new_planner()) {
    if (plan_allocator_.active_phase() == 1) {
      active_resource_phase_ = 1;
      active_prefill_res_rows_ = 0;
      active_prefill_res_layers_.clear();
      return true;
    }
    const plan::WorkBatch dec_work = make_unified_work_batch(/*rows=*/1, /*pos_begin=*/0, /*is_decode_round=*/true);
    const exec::LoopContext lctx = make_unified_loop_context();
    interfaces::BoundModelTree load_binding;
    const auto kv_geom = load_kv_geometry_.get();
    const interfaces::BoundModelTree* binding_ptr = nullptr;
    if (unified_manifest_load_ && kv_geom) {
      load_binding.session.kv_geometry = kv_geom;
      binding_ptr = &load_binding;
    }
    plan::PlanRequest hreq;
    hreq.bound_model = binding_ptr;
    hreq.state = exec::snapshot_runtime_state(lctx, dec_work);
    hreq.speeds = &hardware_speeds_;
    hreq.expert_heat = &expert_heat_;
    hreq.work = dec_work;
    hreq.build_manifest = lctx.build_manifest;
    hreq.estimate_step_work = lctx.estimate_step_work;
    hreq.model_name = model_file().arch();
    const plan::UnifiedPlan home = unified_planner_.solve_steady_layout(hreq, dec_work.post_ctx(), /*use_cache=*/true);
    if (!home.ok) {
      if (err) *err = home.error.empty() ? "unified decode home solve failed" : home.error;
      return false;
    }
    exec::AllocateRequest areq;
    areq.api = api_;
    areq.bmodel = bm_;
    areq.bound_model = binding_ptr;
    areq.plan = &home;
    areq.work = dec_work;
    areq.seed_only = false;
    areq.include_lent_in_arena = false;
    areq.active_classes_mask = resource_active_classes_mask_;
    areq.vmm_cost = resource_vmm_cost_;
    if (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0) {
      areq.held_granule_bytes = resource_vmm_cost_->granule_bytes;
    }
    areq.build_manifest = lctx.build_manifest;
    const exec::PreparedExecution prep = plan_allocator_.prepare(areq);
    if (!prep.ok) {
      if (err) *err = prep.error.empty() ? "unified decode home prepare failed" : prep.error;
      return false;
    }
    active_resource_phase_ = 1;
    active_prefill_res_rows_ = 0;
    active_prefill_res_layers_.clear();
    return true;
  }
  if (active_resource_phase_ == 1 && plan_allocator_.active_phase() != 0) return true;
  if (active_resource_phase_ < 0 && default_resource_layers_.empty()) return true;
  return publish_decode_resource_plan(default_resource_layers_, err);
}

bool Engine::publish_prefill_resource_plan_for_shape(int width, interfaces::PrefillOrder order, int sub_rows,
                                                     std::span<const LayerShape> layers, std::string* err,
                                                     int64_t pos_begin, int request_rows) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!bm_ || !model_ || !flyx_backend_has_resource_plan(api_) || width <= 0) return true;
  if (!hand_plan_ && !resource_plan_error_.empty() &&
      (active_resource_phase_ < 0 || active_resource_phase_ == 3))
    return true;
  interfaces::ManifestRequest req;
  req.phase = interfaces::ManifestPhase::prefill;
  req.rows = width;
  req.pass_rows = width;
  req.pos_begin = std::max<int64_t>(pos_begin, 0);
  req.context = std::max<int64_t>(opt_.max_ctx, req.pos_begin + width);
  req.speculation = (drafter_ != "none" && model_->drafters() > 0);
  req.kv_fp8 = (opt_.kv == FLYX_KV_FP8);
  req.kv_draft = (opt_.kv_method != "exact");
  req.expert_group = default_expert_group_size();

  if (order == interfaces::PrefillOrder::layer_by_layer && sub_rows > 0 && width > sub_rows) {
    req.order = interfaces::ManifestOrder::layer_by_layer;
    req.sub_rows = sub_rows;
  } else {
    req.order = interfaces::ManifestOrder::pass_by_pass;
    req.sub_rows = 0;
  }

  if (hand_plan_) {
    // When a plan splits a full-request prompt into pass_rows < rows passes, runtime executes each pass
    // over the per-pass manifest (width == pass_rows); verify the request matches the plan's request shape
    // (total rows + per-pass width/order/sub_rows) before reusing or building any per-pass resource plan.
    interfaces::ManifestRequest shape_req = req;
    if (hand_plan_->shape.pass_rows > 0 && hand_plan_->shape.pass_rows < hand_plan_->shape.rows) {
      shape_req.rows = (request_rows > 0) ? request_rows : hand_plan_->shape.rows;
    }
    std::string why;
    if (!plan::check_hand_plan_shape(*hand_plan_, shape_req, &why)) {
      resource_plan_error_ = why;
      if (err) *err = why;
      return false;
    }
  }

  const auto target = layers.empty() ? std::span<const LayerShape>(default_resource_layers_) : layers;
  const uint64_t vmm_gran = (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0)
                                ? resource_vmm_cost_->granule_bytes
                                : 0;
  // A manual publish never reuses the cached flat plan: it was compiled under the facts and budgets of its own
  // publish (the cache key carries only a pinned count), so every manual pass re-projects, re-walks and
  // re-checks against the live facts and budgets below, as PlanAllocator::prepare binds a manual plan.
  const bool cache_hit = !hand_plan_ && cached_prefill_plan_.valid && cached_prefill_plan_.bm == bm_ &&
                         cached_prefill_plan_.width == width && cached_prefill_plan_.order == order &&
                         cached_prefill_plan_.sub_rows == sub_rows &&
                         (cached_prefill_plan_.pos_invariant || cached_prefill_plan_.pos_begin == req.pos_begin) &&
                         cached_prefill_plan_.context == req.context &&
                         cached_prefill_plan_.speculation == req.speculation &&
                         cached_prefill_plan_.kv_fp8 == req.kv_fp8 && cached_prefill_plan_.kv_draft == req.kv_draft &&
                         cached_prefill_plan_.has_hand_plan == hand_plan_.has_value() &&
                         cached_prefill_plan_.active_classes_mask == resource_active_classes_mask_ &&
                         cached_prefill_plan_.vmm_granule_bytes == vmm_gran &&
                         cached_prefill_plan_.session_pinned_count == session_pinned_keys_.size() &&
                         layer_shapes_equal(cached_prefill_plan_.layers, target);
  if (cache_hit) {
    if (active_resource_phase_ == 0 && active_prefill_res_rows_ == width &&
        (active_prefill_pos_invariant_ || active_prefill_res_pos_ == req.pos_begin) &&
        active_prefill_res_order_ == order && active_prefill_res_sub_ == sub_rows &&
        layer_shapes_equal(active_prefill_res_layers_, target)) {
      return true;
    }
    plan_allocator_.invalidate();
    if (api_->set_resource_plan(bm_, cached_prefill_plan_.flat.c_plan()) != 0) {
      const char* berr = api_->last_error ? api_->last_error() : "set_resource_plan failed";
      resource_plan_error_ = berr ? berr : "set_resource_plan failed";
      if (err) *err = std::string("set_resource_plan (prefill): ") + resource_plan_error_;
      return false;
    }
    active_resource_phase_ = 0;
    active_prefill_res_rows_ = width;
    active_prefill_res_pos_ = req.pos_begin;
    active_prefill_pos_invariant_ = cached_prefill_plan_.pos_invariant;
    active_prefill_res_order_ = order;
    active_prefill_res_sub_ = sub_rows;
    active_prefill_res_layers_.assign(target.begin(), target.end());
    return true;
  }

  const interfaces::ResourceManifest manifest = build_adjusted_manifest(req);
  if (hand_plan_ && !exec::manifest_stated(manifest)) {
    // A manual pass on an unstated manifest binds nothing the owner wrote: refuse with the model's reason
    // (as load-time validation does), never publish nothing and run on the previous binding.
    resource_plan_error_ = manifest.refusal.empty()
                               ? "hand plan shape refused: the model states no objects for it"
                               : "hand plan shape refused by the model: " + manifest.refusal;
    if (err) *err = resource_plan_error_;
    return false;
  }
  if (manifest.objects.empty()) return true;

  // The one hook: with a hand plan file, its walk plan replaces floor_plan() here (load already parsed and
  // fit-checked it).  Publishing is fatal (F-12): a request whose shape is not the plan's shape, an invalid
  // walk, or a backend-rejected plan fails the request with the reason (see generation.cpp) rather than
  // silently running on stale lists or floor placement.
  plan::WalkPlan wp = plan::floor_plan(manifest);
  if (hand_plan_) {
    // The unified bind of a manual plan (PlanAllocator::prepare): the file's rules over this pass's own
    // manifest at its actual width, completed by key with the session's facts -- session_pinned_keys_ (the
    // decode-default set merged with R_home's host_read keys at seed_session_keys) and decode_off_gpu_keys_,
    // plus the host tiers fixed at load. Depth is the file's, single_copy residents keep no host copy, and a
    // resident another phase moves off the device keeps its host copy unless it is single_copy.
    plan::HostTierFacts facts;
    facts.session_pinned_keys = &session_pinned_keys_;
    facts.other_phase_off_gpu_keys = &decode_off_gpu_keys_;
    facts.fixed = plan_allocator_.host_tiers_fixed();
    facts.fixed_pageable_keys = &plan_allocator_.host_pageable_keys();
    std::string why;
    if (!project_hand_plan_walk(*hand_plan_, manifest, req.kv_indexed, facts, &wp, &why)) {
      resource_plan_error_ = why;
      if (err) *err = why;
      return false;
    }
  } else {
    std::string res_err;
    if (!apply_layer_residency_to_walk(manifest, target, /*decode_phase=*/false, /*check_host_accessibility=*/false,
                                       api_, bm_, &wp, &res_err)) {
      resource_plan_error_ = res_err;
      if (err) *err = res_err;
      return false;
    }
    if (plan_allocator_.host_tiers_fixed()) {
      const auto& pg_keys = plan_allocator_.host_pageable_keys();
      wp.host_pageable.assign(manifest.objects.size(), 0);
      bool any_streamed_pageable = false;
      for (const auto& o : manifest.objects) {
        const size_t id = size_t(o.id);
        const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
        if (id < wp.keep.size() && wp.keep[id] != plan::Keep::host_read && pg_keys.count(k) != 0) {
          wp.host_pageable[id] = 1;
          if (wp.keep[id] == plan::Keep::streamed) any_streamed_pageable = true;
        }
      }
      wp.stage_ahead = any_streamed_pageable ? std::max(wp.stage_ahead, 2) : 0;
    }
  }
  plan::WalkOptions wopt;
  if (hand_plan_) {
    // The pass contract every unified prefill bind walks under (pack resident weights in the pool): the walk
    // priced here is the walk the backend publishes, never a differently packed one.
    plan::PassWalkContract contract;
    contract.phase = 0;
    contract.active_classes_mask = resource_active_classes_mask_;
    contract.vmm = resource_vmm_cost_;
    contract.held_granule_bytes = vmm_gran > 0 ? vmm_gran : (2ull << 20);
    contract.include_lent_in_arena = true;
    wopt = plan::pass_walk_options(contract);
  } else {
    wopt.vmm = resource_vmm_cost_;
    if (vmm_gran > 0) wopt.held_granule_bytes = vmm_gran;
    wopt.stream_arena_kind_mask = resource_active_classes_mask_;
    wopt.include_workspace_in_arena = true;
    wopt.include_lent_in_arena = true;
  }
  const plan::WalkResult wr = plan::walk(manifest, wp, wopt);
  if (!wr.valid) {
    resource_plan_error_ = wr.error ? wr.error : "invalid resource walk";
    if (err) *err = std::string("prefill resource walk failed: ") + resource_plan_error_;
    return false;
  }
  if (hand_plan_) {
    // The manual walk binds only inside the live budgets of its actual pass shape: a budget the backend
    // refuses to quote (prefill_budgets false) is a refused publish, never an unchecked one.
    plan::HandPlanShape budget_shape;
    budget_shape.rows = request_rows > 0 ? request_rows : width;
    budget_shape.pass_rows = width;
    budget_shape.order = req.order;
    budget_shape.sub_rows = req.sub_rows;
    plan::PrefillBudgets budgets;
    std::string why;
    if (!prefill_budgets(budget_shape, &budgets, &why) ||
        !plan::check_hand_plan_fit(wr, manifest, budgets, &why)) {
      resource_plan_error_ = why;
      if (err) *err = why;
      return false;
    }
  }
  plan::StreamArenaOptions arena_opt;
  arena_opt.object_kind_mask = resource_active_classes_mask_;
  arena_opt.include_workspace = true;
  arena_opt.include_lent = true;
  const plan::StreamArenaPlan arena_plan = plan::plan_stream_arena(manifest, wp, wr, arena_opt);
  std::string arena_why;
  if (!arena_plan.valid || !plan::validate_stream_arena(manifest, wp, wr, arena_plan, &arena_why)) {
    resource_plan_error_ = !arena_plan.valid
                               ? (arena_plan.error.empty() ? "stream arena planning failed" : arena_plan.error)
                               : arena_why;
    if (err) *err = std::string("prefill stream arena planning failed: ") + resource_plan_error_;
    return false;
  }
  plan::FlatResourcePlan flat = plan::flatten_resource_plan(manifest, wr, req, 0, nullptr, &wp, &arena_plan);
  plan_allocator_.invalidate();
  if (api_->set_resource_plan(bm_, flat.c_plan()) != 0) {
    const char* berr = api_->last_error ? api_->last_error() : "set_resource_plan failed";
    resource_plan_error_ = berr ? berr : "set_resource_plan failed";
    if (err) *err = std::string("set_resource_plan (prefill): ") + resource_plan_error_;
    return false;
  }
  // A pass manifest is position-invariant across chunks when all stateful objects (KV and recurrent_state)
  // are resident on device (streamed KV/ShortConv must vary with pos_begin for valid spans and prior state pulls).
  bool pos_invariant = true;
  for (const auto& o : manifest.objects) {
    if ((o.kind == interfaces::ObjectKind::kv_exact || o.kind == interfaces::ObjectKind::kv_draft ||
         o.kind == interfaces::ObjectKind::recurrent_state) &&
        o.bytes > 0 && size_t(o.id) < wp.keep.size() && wp.keep[size_t(o.id)] != plan::Keep::resident) {
      pos_invariant = false;
      break;
    }
  }
  cached_prefill_plan_.valid = true;
  cached_prefill_plan_.bm = bm_;
  cached_prefill_plan_.width = width;
  cached_prefill_plan_.order = order;
  cached_prefill_plan_.sub_rows = sub_rows;
  cached_prefill_plan_.pos_begin = req.pos_begin;
  cached_prefill_plan_.pos_invariant = pos_invariant;
  cached_prefill_plan_.context = req.context;
  cached_prefill_plan_.speculation = req.speculation;
  cached_prefill_plan_.kv_fp8 = req.kv_fp8;
  cached_prefill_plan_.kv_draft = req.kv_draft;
  cached_prefill_plan_.has_hand_plan = hand_plan_.has_value();
  cached_prefill_plan_.active_classes_mask = resource_active_classes_mask_;
  cached_prefill_plan_.vmm_granule_bytes = vmm_gran;
  cached_prefill_plan_.session_pinned_count = session_pinned_keys_.size();
  cached_prefill_plan_.layers.assign(target.begin(), target.end());
  cached_prefill_plan_.flat = std::move(flat);
  active_resource_phase_ = 0;
  active_prefill_res_rows_ = width;
  active_prefill_res_pos_ = req.pos_begin;
  active_prefill_pos_invariant_ = pos_invariant;
  active_prefill_res_order_ = order;
  active_prefill_res_sub_ = sub_rows;
  active_prefill_res_layers_.assign(target.begin(), target.end());
  return true;
}

bool Engine::publish_prefill_resource_plan(const Session& s, int rows, int64_t pos_begin,
                                           const plan::OffloadPlan* planned, std::string* err, int request_rows) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!bm_ || !model_ || !flyx_backend_has_resource_plan(api_) || rows <= 0) return true;
  if (!hand_plan_ && !resource_plan_error_.empty() &&
      (active_resource_phase_ < 0 || active_resource_phase_ == 3))
    return true;
  interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
  int sub_rows = 0;
  std::vector<LayerShape> layers;
  if (planned) {
    order = planned->order;
    sub_rows = planned->sub_rows;
    for (const auto& l : planned->layers) layers.push_back({l.dense_on_device, l.resident_experts});
  } else if (owns_forced_shape(s)) {
    std::lock_guard<std::mutex> lock(borrow_mu_);
    order = forced_.shape.order;
    sub_rows = forced_.shape.sub_rows;
    layers = forced_.shape.layers;
  }
  const auto target = layers.empty() ? std::span<const LayerShape>(default_resource_layers_)
                                     : std::span<const LayerShape>(layers);
  const int64_t pos0 = std::max<int64_t>(pos_begin, 0);
  const bool req_rows_ok =
      !hand_plan_ || request_rows <= 0 || request_rows == hand_plan_->shape.rows ||
      hand_plan_->shape.pass_rows <= 0 || hand_plan_->shape.pass_rows >= hand_plan_->shape.rows;
  // No active-binding fast path for a manual plan: the binding was priced under earlier facts and budgets, so
  // every manual pass goes through publish_prefill_resource_plan_for_shape's re-projection and live-budget check.
  if (!hand_plan_ && active_resource_phase_ == 0 && active_prefill_res_rows_ == rows &&
      (active_prefill_pos_invariant_ || active_prefill_res_pos_ == pos0) &&
      active_prefill_res_order_ == order && active_prefill_res_sub_ == sub_rows && req_rows_ok &&
      (hand_plan_ || layer_shapes_equal(target, active_prefill_res_layers_))) {
    return true;
  }
  return publish_prefill_resource_plan_for_shape(rows, order, sub_rows, layers, err, pos0, request_rows);
}

bool Engine::prefill_budgets(const plan::HandPlanShape& shape, plan::PrefillBudgets* out, std::string* err) const {
  if (!out) return false;
  *out = {};
  if (!api_ || !bm_) {
    if (err) *err = "engine has no open backend model";
    return false;
  }
  // A refused backend query is never read as 0 bytes: the call fails with what failed, and the backend's message when
  // it gave one (last_error may be missing, null or empty).
  auto backend_failure = [this](std::string what) {
    const char* le = api_->last_error ? api_->last_error() : nullptr;
    if (le && *le) what += std::string(": ") + le;
    return what;
  };
  // The load's committed sessions not yet in the live figures (exec::pending_sessions): N = max(1, the session limit),
  // the first at B1 (FLYX_PAGED_KV_OWNER's dry build) while the paged K/V slots are free and every other at Bn
  // (FLYX_PAGED_KV_OFF's), all at Bn once an owner holds them.  A session made is in mi.free, the pinned usage and the
  // RAM available already and is not taken again; one leased or in flight is in none of them and stays pending.  The
  // counts are read before those figures, so each session they count made is in them.  The bills are probed once a
  // sizing (load, manifest publish, width change), never per shape or round.
  exec::PendingSessions pending;
  if (api_->seq_size) {
    const exec::SessionCounts counts = session_counts();
    exec::CommittedSessionBills bills = committed_session_bills();
    if (!bills.known) {
      // No loaded sessions' layout (or none sized yet while admission holds session_mu_): the budget's layout, or one
      // of the options', sized now and not kept.
      flyx_seq_layout sl = budget_.layout;
      if (sl.max_ctx <= 0) {
        sl.max_ctx = std::max<int32_t>({opt_.max_ctx, shape.rows, 1});
        sl.device_positions = INT32_MAX;
        sl.method = (opt_.kv_method == "exact") ? FLYX_KV_READ_ALL : FLYX_KV_AUTO;
        sl.strata_from = FLYX_STRATA_INHERIT;
      }
      std::string why;
      (void)probe_session_bills(sl, &bills, &why);  // refused: nothing pending, as a refused seq_size was before
    }
    pending = exec::pending_sessions(bills, counts.committed, exec::sessions_in_live_free(counts),
                                     counts.paged_owners > 0);
  }
  plan::PrefillBudgetInputs in;
  flyx_memory_info mi{};
  if (api_->memory && api_->memory(bm_, &mi) != 0) {
    if (err) *err = backend_failure("backend memory query failed");
    return false;
  }
  in.device_total_bytes = mi.total;
  in.device_free_bytes = mi.free;
  // The reserve is one bound (compute_prefill_budgets: the larger of --vram-reserve and this floor), the live floor and
  // the device's as the end of the load takes them, never a sum.
  in.device_reserve_floor_bytes = std::max(mi.reserve_floor, device_.reserve_floor);
  in.device_reserve_override_bytes = opt_.vram_reserve;
  in.device_granularity_bytes = mi.granularity;
  in.gpu_memory_paged = os::gpu_memory_paged();
  in.live_paged_pool_device_bytes = mi.paged_device;
  in.reclaimable_device_bytes = mi.reclaimable_device;
  in.live_paged_pinned_bytes = mi.paged_pinned;
  in.reclaimable_pinned_bytes = mi.reclaimable_pinned;
  in.live_paged_host_bytes = mi.paged_pinned + mi.paged_pageable;

  in.pending_unpaged_session_device_bytes = pending.device;
  in.pending_session_pinned_host_bytes = pending.pinned;
  // The pinned part comes off the RAM in compute_prefill_budgets; the rest of the sessions' host bytes (pageable) is
  // RAM too, taken off the RAM pool below: their host bytes once, never pinned and host both.
  const uint64_t pending_pageable_host = pending.host > pending.pinned ? pending.host - pending.pinned : 0;
  // On WDDM / paged GPU memory, always keep steady headroom whatever the sessions: once a session opens,
  // its unpaged device allocation is already subtracted from mi.free, so dropping the WDDM pad lets post-prefill
  // decode R_home expand into the DXGI local-segment cliff (causing silent WDDM page-out thrashing and OOM on the
  // next prompt's seq_new / cuMemSetAccess). The pad is priced as a gap over what the reserve already keeps
  // (plan::steady_headroom_pad): the reserve stays the larger of --vram-reserve and the device floor, an explicit
  // reserve above the 768 MiB WDDM allocation floor owes no floor gap, and the dynamic part covers allocations
  // between this budget and the next session/graph allocation, which no reserve source removes. Gating the pad on
  // an automatic reserve priced the explicit-reserve budget with no cushion at all, so the walk held peak filled
  // it exactly while the physical pool (created handles, retained prefill mappings) ran past it and the load's
  // tail session-room check refused a load its own budgets had admitted.
  if (in.gpu_memory_paged || mi.reserve_floor > 0) {
    const uint64_t kept = exec::session_device_reserve(mi.total, in.gpu_memory_paged, opt_.vram_reserve,
                                                       mi.reserve_floor, device_.reserve_floor, mi.granularity);
    const uint64_t pad =
        plan::steady_headroom_pad(kept, in.gpu_memory_paged, mi.reserve_floor > 0, shape.rows == 0);
    uint64_t& sessions_device = in.pending_unpaged_session_device_bytes;
    sessions_device = sessions_device > UINT64_MAX - pad ? UINT64_MAX : sessions_device + pad;
    if (opt_.verbose && shape.rows == 0)
      log::info("flyx: steady decode budget: free %.1f MiB paged_device %.1f MiB reclaimable %.1f MiB reserve "
                "kept %.1f MiB pending sessions %.1f MiB (steady pad %.1f MiB)",
                double(mi.free) / double(1ull << 20), double(mi.paged_device) / double(1ull << 20),
                double(mi.reclaimable_device) / double(1ull << 20), double(kept) / double(1ull << 20),
                double(pending.device) / double(1ull << 20), double(pad) / double(1ull << 20));
  }

  if (shape.rows > 0 && (api_->prefill_carried_workspace || api_->prefill_workspace) && model_) {
    const int pass_rows =
        (shape.pass_rows > 0 && shape.pass_rows < shape.rows) ? shape.pass_rows : shape.rows;
    const interfaces::PrefillOrder ord = shape.order == interfaces::ManifestOrder::layer_by_layer
                                             ? interfaces::PrefillOrder::layer_by_layer
                                             : interfaces::PrefillOrder::pass_by_pass;
    const int sub_rows = ord == interfaces::PrefillOrder::layer_by_layer
                             ? (shape.sub_rows > 0 ? std::min(shape.sub_rows, pass_rows) : pass_rows)
                             : 0;
    if (shape_nodes_.empty()) shape_nodes_ = model_->prefill_program();
    flyx_program prog{};
    prog.phase = FLYX_PHASE_PREFILL;
    prog.nodes = shape_nodes_.data();
    prog.n_nodes = uint32_t(shape_nodes_.size());
    prog.max_rows = pass_rows;
    prog.temporary = 1;
    prog.order = ord == interfaces::PrefillOrder::layer_by_layer ? FLYX_PROGRAM_ORDER_LAYER_BY_LAYER
                                                                 : FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    prog.sub_rows = sub_rows;
    uint64_t ws_bytes = 0, carried_per_row = 0;
    const auto quote_fn = api_->prefill_carried_workspace ? api_->prefill_carried_workspace : api_->prefill_workspace;
    if (quote_fn(bm_, &prog, &ws_bytes, &carried_per_row) != 0) {
      // No quote is no 0-byte workspace: the backend cannot price this shape (e.g. a layer-major layout it does not
      // run), so the shape has no budget and a planner callback answers nullopt for it.
      if (err) {
        *err = backend_failure("backend refused the prefill workspace quote for rows=" + std::to_string(shape.rows) +
                               " pass_rows=" + std::to_string(pass_rows) +
                               (ord == interfaces::PrefillOrder::layer_by_layer ? " layer_by_layer" : " pass_by_pass") +
                               " sub_rows=" + std::to_string(sub_rows));
      }
      return false;
    }
    in.pending_prefill_carried_device_bytes = ws_bytes;
    // Under WDDM / paged GPU memory, phase=0 VMM remapping and desktop compositor fluctuations can consume
    // 16-64 MiB of physical VRAM between prefill_budgets() and prefill_workspace allocation; reserve 128 MiB
    // headroom so exact-packed prefill plans never trip the reserve_floor on a 2 MiB workspace grow. The
    // fluctuation sits between the budget and the allocation, so it is kept whatever the reserve's source.
    if (in.gpu_memory_paged || mi.reserve_floor > 0) {
      // Saturating, like the steady pad above: a wrapped sum would read as a small carried workspace.
      in.pending_prefill_carried_device_bytes =
          in.pending_prefill_carried_device_bytes > UINT64_MAX - (128ull << 20)
              ? UINT64_MAX
              : in.pending_prefill_carried_device_bytes + (128ull << 20);
    }
  }

  if (api_->host_pinned) {
    uint64_t usage = 0, cap = 0;
    if (api_->host_pinned(&usage, &cap) == 0) {
      in.pinned_usage_bytes = usage;
      in.pinned_cap_bytes = cap;
    }
  }
  in.ram_available_bytes = os::system_memory().available;
  if (api_->legacy_migratable_host_bytes) {
    (void)api_->legacy_migratable_host_bytes(bm_, &in.legacy_freed_host_bytes);
  }
  // The pending sessions' pageable host bytes off the RAM pool compute_prefill_budgets sums (the available figure, then
  // the legacy and paged host bytes it adds to it), the available figure kept nonzero so the RAM stays checked.
  if (in.ram_available_bytes > 0 && pending_pageable_host > 0) {
    uint64_t rest = pending_pageable_host;
    const auto take = [&rest](uint64_t* from, uint64_t keep) {
      const uint64_t t = std::min(rest, *from > keep ? *from - keep : 0);
      *from -= t;
      rest -= t;
    };
    take(&in.ram_available_bytes, 1);
    take(&in.legacy_freed_host_bytes, 0);
    take(&in.live_paged_host_bytes, 0);
  }
  *out = plan::compute_prefill_budgets(in);
  return true;
}

bool Engine::solve_prefill_plan(int rows, int64_t ctx_len, int max_sub_rows, const std::string& plan_name,
                                 plan::ResidencySolverResult* out, std::string* err,
                                 double stage_bytes_per_ms,
                                 std::span<const plan::HandPlanShape> candidate_shapes) const {
  if (!out) return false;
  *out = {};
  if (!api_ || !bm_ || !model_) {
    if (err) *err = "solve_prefill_plan: engine is not loaded";
    return false;
  }
  if (rows <= 0) {
    if (err) *err = "solve_prefill_plan: rows must be positive";
    return false;
  }
  const bool use_hardware_speeds = new_planner_speed_.measurement_series.empty();
  plan::HardwareSpeeds local_hw_speeds = hardware_speeds_;
  if (!local_hw_speeds.valid()) {
    exec::ProbeLiteInputs pli;
    pli.api = api_;
    pli.bmodel = bm_;
    pli.model = model_.get();
    pli.step_work = step_work_model_.get();
    pli.vmm_cost = resource_vmm_cost_;
    pli.plain_round_ms =
        (!round_ms_.empty() && !round_timed_.empty() && round_timed_[0] && round_ms_[0] > 0.0) ? round_ms_[0] : 0.0;
    pli.max_ctx = opt_.max_ctx;
    pli.cache_dir = !step4_cache_dir_.empty() ? step4_cache_dir_ : (os::strata_profile_dir() + "/plan_cache");
    std::string probe_err;
    if (!exec::run_probe_lite(pli, &local_hw_speeds, &probe_err) && use_hardware_speeds) {
      if (err) *err = "solve_prefill_plan: hardware probe failed: " + probe_err;
      return false;
    }
  }

  const int dev_cap = backend_max_prefill_rows();
  const int shape_cap = max_sub_rows > 0 ? std::min(max_sub_rows, dev_cap) : dev_cap;
  const std::vector<plan::HandPlanShape> cands =
      candidate_shapes.empty() ? plan::default_candidate_shapes(rows, 4096, shape_cap)
                               : std::vector<plan::HandPlanShape>(candidate_shapes.begin(), candidate_shapes.end());
  if (cands.empty()) {
    if (err) *err = "solve_prefill_plan: no candidate shapes available for rows=" + std::to_string(rows);
    return false;
  }

  // Single source of truth (P1): reuse CPU pageable->pinned rates already measured by HardwareProbeRegistry
  // instead of launching a duplicate 128 MiB copy probe inside solve_prefill_plan.
  double measured_decode_copy_rate = local_hw_speeds.decode_copy_bytes_per_ms;
  if (!(measured_decode_copy_rate > 0.0) && !new_planner_speed_.concurrent_ram_profiles.empty()) {
    for (const auto& cp : new_planner_speed_.concurrent_ram_profiles) {
      if (cp.memory_class == plan::HostMemoryClass::pageable && cp.cpu_solo_bytes_per_ms > 0.0) {
        measured_decode_copy_rate = cp.cpu_solo_bytes_per_ms;
        break;
      }
    }
  }
  double measured_stage_rate =
      (stage_bytes_per_ms > 0.0)
          ? stage_bytes_per_ms
          : (local_hw_speeds.stage_bytes_per_ms > 0.0 ? local_hw_speeds.stage_bytes_per_ms : measured_decode_copy_rate);
  if (!(measured_stage_rate > 0.0)) {
    if (err) *err = "solve_prefill_plan: unable to obtain CPU pageable->pinned copy rate from hardware registry";
    return false;
  }
  if (!(measured_decode_copy_rate > 0.0)) {
    measured_decode_copy_rate = measured_stage_rate;
  }

  // Snapshot live per-shape budgets once from Engine::prefill_budgets() so every candidate shape uses its own exact
  // carried-workspace budget and final validation uses the exact snapshot the solver solved against.
  using ShapeKey = std::tuple<int, int, int, int>;
  auto shape_key = [](const plan::HandPlanShape& sh) -> ShapeKey {
    return {sh.rows, int(sh.order), sh.pass_rows, sh.sub_rows};
  };
  std::map<ShapeKey, plan::PrefillBudgets> shape_budgets;
  plan::PrefillBudgets tight_budgets;
  bool have_budgets = false;
  for (const auto& sh : cands) {
    plan::PrefillBudgets b;
    std::string berr;
    if (!prefill_budgets(sh, &b, &berr)) {
      if (err) *err = berr;
      return false;
    }
    shape_budgets[shape_key(sh)] = b;
    if (!have_budgets) {
      tight_budgets = b;
      have_budgets = true;
    } else {
      if (b.device_bytes > 0 && (tight_budgets.device_bytes == 0 || b.device_bytes < tight_budgets.device_bytes))
        tight_budgets.device_bytes = b.device_bytes;
      if (b.pinned_bytes > 0 && (tight_budgets.pinned_bytes == 0 || b.pinned_bytes < tight_budgets.pinned_bytes))
        tight_budgets.pinned_bytes = b.pinned_bytes;
      if (b.ram_bytes > 0 && (tight_budgets.ram_bytes == 0 || b.ram_bytes < tight_budgets.ram_bytes))
        tight_budgets.ram_bytes = b.ram_bytes;
    }
  }

  const flyx_model_desc& desc = model_->desc();
  std::vector<std::pair<int, int>> visit_moe;
  for (int32_t bi = 0; bi < desc.n_blocks; ++bi) {
    if (desc.blocks[bi].kind == FLYX_BLOCK_MOE) {
      visit_moe.push_back({desc.blocks[bi].moe.n_experts, desc.blocks[bi].moe.top_k});
    }
  }
  const bool spec = (drafter_ != "none" && model_->drafters() > 0);
  const bool kv_fp8 = (opt_.kv == FLYX_KV_FP8);
  const bool kv_draft = (opt_.kv_method != "exact" && !opt_.draft_trees);
  const int64_t eff_ctx = std::max<int64_t>({ctx_len, opt_.max_ctx, rows});
  const plan::PassDtypes dtypes = step4_runtime_dtypes_;

  plan::ResidencySolverInput sin;
  sin.shape.rows = rows;
  sin.budgets = tight_budgets;
  sin.candidate_shapes = cands;
  sin.max_shape_rows = shape_cap;
  sin.candidate_pull_ahead = {1};
  sin.candidate_stage_ahead = {2};
  sin.plan_name = plan_name.empty() ? ("solved-" + std::to_string(rows)) : plan_name;
  sin.model_name = model_file().arch();
  sin.stream_arena_kind_mask = resource_active_classes_mask_;
  sin.include_lent_in_arena = true;
  if (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0) {
    sin.held_granule_bytes = resource_vmm_cost_->granule_bytes;
  }
  sin.pack_resident_weights_in_pool = true;

  sin.build_manifest = [&](const plan::HandPlanShape& sh) {
    interfaces::ManifestRequest base;
    base.context = eff_ctx;
    base.speculation = spec;
    base.kv_fp8 = kv_fp8;
    base.kv_draft = kv_draft;
    base.expert_group = default_expert_group_size();
    plan::HandPlan hp;
    hp.shape = sh;
    return build_adjusted_manifest(plan::hand_plan_request(hp, base));
  };
  sin.budget_for_shape = [&](const plan::HandPlanShape& sh) -> std::optional<plan::PrefillBudgets> {
    if (auto it = shape_budgets.find(shape_key(sh)); it != shape_budgets.end()) return it->second;
    return std::nullopt;
  };

  sin.build_speeds = [&](const interfaces::ResourceManifest& tm, const plan::HandPlanShape&,
                         plan::PrefillStepSpeeds* out_sp, std::string* serr) {
    if (use_hardware_speeds) {
      plan::HardwareSpeeds sp = local_hw_speeds;
      if (measured_stage_rate > 0.0) sp.stage_bytes_per_ms = measured_stage_rate;
      if (measured_decode_copy_rate > 0.0) sp.decode_copy_bytes_per_ms = measured_decode_copy_rate;
      plan::StepWorkEstimateFn wfn = [&](int step_idx, int s_rows, int64_t ctx_pos) {
        const auto& st = tm.steps[size_t(step_idx)];
        interfaces::LayerWorkInput lwi;
        lwi.shape.rows = s_rows;
        lwi.shape.rows_per_pass = s_rows;
        lwi.shape.context_pos = int(ctx_pos);
        lwi.shape.weight_dtype = dtypes.weight;
        lwi.shape.compute_dtype = dtypes.compute;
        lwi.shape.kv_dtype = dtypes.kv;
        if (st.kind == interfaces::StepKind::embed) {
          lwi.kind = interfaces::LayerKind::embed;
          lwi.placement.dense_on_device = false;
          const auto lw = model_->layer_work(lwi);
          return plan::estimate_manifest_step_work(tm, step_idx, ctx_pos, lw.valid ? &lw : nullptr);
        }
        if (st.kind == interfaces::StepKind::head) {
          lwi.kind = interfaces::LayerKind::head;
          lwi.shape.logits_rows = 1;
          lwi.placement.dense_on_device = true;
          const auto lw = model_->layer_work(lwi);
          return plan::estimate_manifest_step_work(tm, step_idx, ctx_pos, lw.valid ? &lw : nullptr);
        }
        lwi.kind = interfaces::LayerKind::transformer;
        lwi.layer_index = st.visit;
        lwi.placement.dense_on_device = true;
        lwi.placement.gpu_kv_positions = int(ctx_pos) + s_rows;
        if (st.visit >= 0 && size_t(st.visit) < visit_moe.size()) {
          interfaces::LayerWorkInput::ScalarExpertSummary se;
          se.resident_count = visit_moe[size_t(st.visit)].first;
          se.hot_distinct = double(se.resident_count);
          se.hot_rows = double(s_rows) * double(visit_moe[size_t(st.visit)].second);
          se.cold_distinct = 0.0;
          se.cold_rows = 0.0;
          se.counted_by = interfaces::BytesCountedBy::bound;
          lwi.scalar_experts = se;
        }
        const auto lw = model_->layer_work(lwi);
        return plan::estimate_manifest_step_work(tm, step_idx, ctx_pos, lw.valid ? &lw : nullptr);
      };
      return plan::build_step_speeds_from_hardware(tm, sp, wfn, out_sp, serr);
    }
    plan::StepWorkFn step_work = [&](int step_idx, int s_rows, int ctx_pos) -> std::optional<interfaces::LayerWork> {
      const auto& st = tm.steps[size_t(step_idx)];
      interfaces::LayerWorkInput lwi;
      lwi.shape.rows = s_rows;
      lwi.shape.rows_per_pass = s_rows;
      lwi.shape.context_pos = ctx_pos;
      lwi.shape.weight_dtype = dtypes.weight;
      lwi.shape.compute_dtype = dtypes.compute;
      lwi.shape.kv_dtype = dtypes.kv;
      lwi.shape.moe_prefill_min_rows = step4_moe_prefill_min_rows_;
      lwi.shape.gdn_round_max_rows = step4_gdn_round_max_rows_;
      lwi.stage_kernels = new_planner_stage_kernels_;
      if (st.kind == interfaces::StepKind::embed) {
        lwi.kind = interfaces::LayerKind::embed;
        lwi.placement.dense_on_device = false;
        return model_->layer_work(lwi);
      }
      if (st.kind == interfaces::StepKind::head) {
        bool uses_head_w = false;
        for (const auto& u : st.uses) {
          if (u.object >= 0 && size_t(u.object) < tm.objects.size() &&
              tm.objects[size_t(u.object)].kind == interfaces::ObjectKind::head_weights) {
            uses_head_w = true;
            break;
          }
        }
        if (!uses_head_w) {
          interfaces::LayerWork empty_lw;
          empty_lw.valid = true;
          return empty_lw;
        }
        lwi.kind = interfaces::LayerKind::head;
        lwi.shape.logits_rows = 1;
        lwi.placement.dense_on_device = true;
        return model_->layer_work(lwi);
      }
      lwi.kind = interfaces::LayerKind::transformer;
      lwi.layer_index = st.visit;
      lwi.placement.dense_on_device = true;
      lwi.placement.gpu_kv_positions = ctx_pos + s_rows;
      if (st.visit >= 0 && size_t(st.visit) < visit_moe.size()) {
        interfaces::LayerWorkInput::ScalarExpertSummary se;
        se.resident_count = visit_moe[size_t(st.visit)].first;
        se.hot_distinct = double(se.resident_count);
        se.hot_rows = double(s_rows) * double(visit_moe[size_t(st.visit)].second);
        se.cold_distinct = 0.0;
        se.cold_rows = 0.0;
        se.counted_by = interfaces::BytesCountedBy::bound;
        lwi.scalar_experts = se;
      }
      return model_->layer_work(lwi);
    };
    if (!plan::extract_prefill_step_speeds(tm, new_planner_speed_, step_work, measured_stage_rate,
                                             resource_vmm_cost_, out_sp, serr)) {
      return false;
    }
    out_sp->decode_pageable_copy_bytes_per_ms = measured_decode_copy_rate;
    return true;
  };

  auto key_of = [](const interfaces::ResourceObject& o) {
    return o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
  };
  std::unordered_set<uint64_t> decode_resident_keys;
  if (!default_resource_layers_.empty()) {
    interfaces::ManifestRequest dec_req;
    dec_req.phase = interfaces::ManifestPhase::decode;
    dec_req.rows = 1;
    dec_req.pass_rows = 1;
    dec_req.round_rows = 1;
    dec_req.context = eff_ctx;
    dec_req.speculation = spec;
    dec_req.kv_fp8 = kv_fp8;
    dec_req.kv_draft = kv_draft;
    dec_req.expert_group = default_expert_group_size();
    const interfaces::ResourceManifest dec_m = build_adjusted_manifest(dec_req);
    if (!dec_m.objects.empty()) {
      plan::WalkPlan dec_wp = plan::floor_plan(dec_m);
      if (apply_layer_residency_to_walk(dec_m, default_resource_layers_, /*decode_phase=*/true,
                                        /*check_host_accessibility=*/false, nullptr, nullptr, &dec_wp, nullptr)) {
        for (const auto& o : dec_m.objects) {
          if (((o.kind == interfaces::ObjectKind::kv_exact || o.kind == interfaces::ObjectKind::recurrent_state) &&
               o.owner.kind == interfaces::OwnerKind::visit) ||
              o.kind == interfaces::ObjectKind::drafter_weights) {
            dec_wp.keep[size_t(o.id)] = plan::Keep::resident;
          } else if (o.kind == interfaces::ObjectKind::kv_exact || o.kind == interfaces::ObjectKind::kv_draft ||
                     o.kind == interfaces::ObjectKind::recurrent_state ||
                     o.kind == interfaces::ObjectKind::row_result ||
                     o.kind == interfaces::ObjectKind::feature_tap) {
            dec_wp.keep[size_t(o.id)] = plan::Keep::lent;
          }
          if (dec_wp.keep[size_t(o.id)] == plan::Keep::resident) {
            decode_resident_keys.insert(key_of(o));
          }
        }
        plan::WalkOptions dec_wopt;
        dec_wopt.vmm = resource_vmm_cost_;
        dec_wopt.held_granule_bytes = sin.held_granule_bytes;
        dec_wopt.stream_arena_kind_mask = resource_active_classes_mask_;
        dec_wopt.include_workspace_in_arena = false;
        dec_wopt.exclude_decode_lent_rows = true;
        dec_wopt.pack_resident_weights_in_pool = true;
        const plan::WalkResult dec_wr = plan::walk(dec_m, dec_wp, dec_wopt);
        if (dec_wr.valid) {
          sin.decode_held_peak_bytes = dec_wr.held_peak_bytes;
        }
      }
    }
  }
  sin.build_other_phase_mask = [&](const interfaces::ResourceManifest& tm) {
    std::vector<uint8_t> mask(tm.objects.size(), 0);
    for (const auto& o : tm.objects) {
      if (decode_off_gpu_keys_.count(key_of(o)) != 0) mask[size_t(o.id)] = 1;
    }
    return mask;
  };
  sin.build_pinned_in_other_phase_mask = [&](const interfaces::ResourceManifest& tm) {
    std::vector<uint8_t> mask(tm.objects.size(), 0);
    for (const auto& o : tm.objects) {
      if (session_pinned_keys_.count(key_of(o)) != 0) mask[size_t(o.id)] = 1;
    }
    return mask;
  };
  if (!decode_resident_keys.empty()) {
    sin.build_decode_resident_mask = [&](const interfaces::ResourceManifest& tm) {
      std::vector<uint8_t> mask(tm.objects.size(), 0);
      for (const auto& o : tm.objects) {
        if (decode_resident_keys.count(key_of(o)) != 0) mask[size_t(o.id)] = 1;
      }
      return mask;
    };
  }

  *out = plan::solve_prefill_residency(sin);
  if (!out->ok) {
    if (err) *err = out->error;
    return false;
  }
  plan::PrefillBudgets win_budgets = tight_budgets;
  if (auto it = shape_budgets.find(shape_key(out->hand_plan.shape)); it != shape_budgets.end()) {
    win_budgets = it->second;
  }
  const interfaces::ResourceManifest win_m = sin.build_manifest(out->hand_plan.shape);
  if (!plan::check_hand_plan_fit(out->walk_result, win_m, win_budgets, err)) return false;
  return true;
}

void Engine::clear_unified_runtime() {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (api_) {
    for (auto& [key, p] : unified_prefill_plans_) {
      if (p) api_->plan_free(p);
    }
  }
  unified_prefill_plans_.clear();
  steady_decode_budgets_.reset();
  expert_heat_.clear();
  phys_to_first_visit_.clear();
  phys_expert_count_.clear();
  last_router_hits_by_phys_.clear();
  unified_planner_.clear_cache();
  plan_allocator_.clear();
  backend_weight_bytes_by_key_.clear();
  unified_manifest_ready_ = false;
  invalidate_session_bills();
}

interfaces::ResourceManifest Engine::build_adjusted_manifest(const interfaces::ManifestRequest& req) const {
  if (!model_) return {};
  interfaces::ManifestGenOptions opts{};
  opts.force_q8_workspace = exec::draft_needs_q8_workspace(
      active_draft_weights_, interfaces::backend_opt_get(opt_.backend_options, "draft_weights"));
  // Every caller (the load's shapes, the planners, hand plans) builds through here.  A request that names no K/V
  // geometry gets the load's snapshot (the primary session's, refresh_load_kv_geometry); one that names its own, a
  // session's off the paged slots among them, keeps it.  No backend call: the snapshot was asked at load.
  const interfaces::ManifestRequest bound = with_default_kv_geometry(req, load_kv_geometry_.get());
  interfaces::ResourceManifest m =
      model_->model_tree() ? model_->generate_tree_manifest(bound, opts).manifest : model_->resource_manifest(bound);
  // The backend's own prefill carve can exceed the model's generic sizing of an op (a backend option the model
  // does not name); its floor lands here, before the object adjustment below and before every early return, so
  // the walk and the arena pack the workspace the pass will actually carve. Pure host, asked once per width;
  // no hook (or no open model to ask) leaves the manifest as generated, and a refusal is the manifest's refusal.
  if (bm_ && flyx_backend_has_prefill_workspace_minimum(api_)) {
    const exec::PrefillWorkspaceMinimumFn minimum =
        [this](int32_t rows, int32_t enclosing_rows, int32_t step_kind, uint64_t* out_bytes) {
          return api_->prefill_workspace_minimum(bm_, rows, enclosing_rows, step_kind, out_bytes);
        };
    std::string why;
    if (!exec::apply_prefill_workspace_minimums(m, bound, minimum, &why)) {
      const char* detail = api_->last_error ? api_->last_error() : nullptr;
      // A refusal states no objects or steps (resource_manifest.h): return only the refusal, never the generated
      // manifest stamped with it, so nothing prices, walks or publishes the refused shape's data.
      return exec::refused_manifest(why + (detail && *detail ? std::string(": ") + detail : std::string()));
    }
  }
  if (backend_weight_bytes_by_key_.empty() || m.objects.empty()) return m;
  std::vector<uint64_t> old_bytes(m.objects.size(), 0);
  bool any_changed = false;
  for (size_t i = 0; i < m.objects.size(); ++i) {
    auto& o = m.objects[i];
    old_bytes[i] = o.bytes;
    const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
    auto it = backend_weight_bytes_by_key_.find(k);
    if (it != backend_weight_bytes_by_key_.end() && it->second > o.bytes) {
      o.bytes = it->second;
      any_changed = true;
    }
  }
  if (!any_changed) return m;
  for (auto& st : m.steps) {
    for (auto& u : st.uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
      const uint64_t ob = old_bytes[size_t(u.object)];
      const uint64_t nb = m.objects[size_t(u.object)].bytes;
      if (nb <= ob) continue;
      if (ob == 0 || u.bytes == ob) {
        u.bytes = nb;
      } else if (u.bytes > 0) {
        u.bytes = std::min(nb, uint64_t(std::ceil(double(u.bytes) * double(nb) / double(ob))));
      }
      if (ob > 0) {
        if (u.read_in_place_bytes == ob) {
          u.read_in_place_bytes = nb;
        } else if (u.read_in_place_bytes > 0) {
          u.read_in_place_bytes =
              std::min(nb, uint64_t(std::ceil(double(u.read_in_place_bytes) * double(nb) / double(ob))));
        }
      }
    }
  }
  return m;
}

void Engine::record_backend_object_bytes(const plan::FlatResourcePlan& flat,
                                         const std::vector<uint64_t>& actual_bytes) {
  const size_t n = std::min(flat.objects.size(), actual_bytes.size());
  for (size_t i = 0; i < n; ++i) {
    const auto& fo = flat.objects[i];
    if (actual_bytes[i] <= fo.bytes) continue;
    const uint64_t k = fo.key;
    if (k == 0) continue;
    uint64_t& slot = backend_weight_bytes_by_key_[k];
    if (actual_bytes[i] > slot) slot = actual_bytes[i];
  }
}

bool Engine::unified_loop_available() const {
  const std::string lm = interfaces::backend_opt_get(opt_.backend_options, "prefill_layer_major");
  if (!lm.empty() && lm != "0") return false;
  return bm_ && model_ && flyx_backend_has_resource_plan(api_) && unified_manifest_ready_ && hardware_speeds_.valid();
}

exec::LoopContext Engine::make_unified_loop_context() {
  exec::LoopContext ctx;
  ctx.api = api_;
  ctx.bmodel = bm_;
  ctx.model = model_.get();
  ctx.planner = &unified_planner_;
  ctx.allocator = &plan_allocator_;
  ctx.speeds = &hardware_speeds_;
  ctx.feedback_queue = &speed_feedback_;
  ctx.expert_heat = &expert_heat_;
  ctx.hand_plan_override = hand_plan_ ? &*hand_plan_ : nullptr;
  ctx.model_name = model_file().arch();
  if (step_work_model_) ctx.estimate_step_work = step_work_model_->make_planner_callback();
  // Engine-owned facts only: the allocator's fields (active phase/layout/layers, host tiers, active_weights) are
  // written once by exec::snapshot_runtime_state, never from the engine's own resource phase.
  // The widest single pass is settled once, here, from the load's geometry snapshot: the lambda below runs per
  // step and only copies this scalar, never rescans the geometry's homes.
  const int snapshot_max_prefill_rows =
      prefill_pass_rows_cap(backend_max_prefill_rows(), load_kv_geometry_.get().get());
  ctx.snapshot_state = [this, snapshot_max_prefill_rows](const plan::WorkBatch& work) -> plan::RuntimeStateSnapshot {
    plan::RuntimeStateSnapshot st;
    st.active_classes_mask = resource_active_classes_mask_;
    st.vmm_cost = resource_vmm_cost_;
    st.max_prefill_rows = snapshot_max_prefill_rows;
    st.min_shape_rows = 512;
    st.allow_layer_by_layer = (api_ && api_->prefill_workspace != nullptr);
    st.include_lent_in_arena = true;
    st.session_resident_keys = session_resident_keys_;
    if (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0) {
      st.held_granule_bytes = resource_vmm_cost_->granule_bytes;
    }
    if (steady_decode_budgets_) {
      // Always provide the load-time steady decode budget for R_home so wide prefill solves R_home against the exact
      // decode budget (instant home_cache hit + exact transition cost) and steady decode never flaps on WDDM jitter.
      st.home_budgets = *steady_decode_budgets_;
    }
    if (work.is_decode_round && steady_decode_budgets_) {
      st.budgets = *steady_decode_budgets_;
    } else {
      plan::HandPlanShape sh;
      sh.rows = work.is_decode_round ? 0 : std::max(work.rows, 1);
      sh.pass_rows = sh.rows;
      plan::PrefillBudgets b;
      if (prefill_budgets(sh, &b, nullptr)) st.budgets = b;
    }
    return st;
  };
  ctx.budget_for_shape = [this](const plan::HandPlanShape& sh) -> std::optional<plan::PrefillBudgets> {
    plan::PrefillBudgets b;
    if (prefill_budgets(sh, &b, nullptr)) return b;
    return std::nullopt;
  };
  ctx.build_manifest = [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); };
  return ctx;
}

void Engine::fill_kv_indexer_policy(bool* kv_draft_out, std::optional<bool>* force_kv_indexed_out) const {
  interfaces::KvMethodSpec kv_spec;
  if (!interfaces::parse_kv_method(opt_.kv_method, &kv_spec, nullptr) ||
      kv_spec.kind == interfaces::KvMethodKind::kExact || opt_.draft_trees) {
    if (kv_draft_out) *kv_draft_out = false;
    if (force_kv_indexed_out) *force_kv_indexed_out = false;
  } else if (kv_spec.kind == interfaces::KvMethodKind::kStrata ||
             !interfaces::backend_opt_get_switch(opt_.backend_options).empty()) {
    if (kv_draft_out) *kv_draft_out = true;
    if (force_kv_indexed_out) *force_kv_indexed_out = true;
  } else {
    if (kv_draft_out) *kv_draft_out = true;
    if (force_kv_indexed_out) *force_kv_indexed_out = std::nullopt;
  }
}

int Engine::unified_decode_round_width() const {
  if (!model_ || drafter() == "none" || model_->drafters() == 0) return 0;
  if (opt_.width > 0) return opt_.width;
  int max_w = 0;
  for (size_t i = 0; i < plans_.widths.size() && i < plans_.drafters.size(); ++i) {
    if (plans_.drafters[i] >= 0 && plans_.widths[i] > max_w) max_w = plans_.widths[i];
  }
  return std::min(max_w, 4);
}

int Engine::default_expert_group_size() const {
  if (!opt_.resource_plan_file.empty() || hand_plan_) return 8;
  return (model_ && model_->model_tree()) ? 1 : 8;
}

void Engine::snapshot_router_hits_baseline() {
  if (!api_ || !bm_ || !flyx_backend_has_router_hits(api_) || phys_to_first_visit_.empty()) return;
  for (const auto& [phys, visit] : phys_to_first_visit_) {
    const auto eit = phys_expert_count_.find(phys);
    if (eit == phys_expert_count_.end() || eit->second <= 0) continue;
    const int E = eit->second;
    std::vector<uint64_t> cur(size_t(E), 0);
    uint64_t distinct = 0, cold_rows = 0;
    if (api_->router_hits(bm_, visit, &distinct, &cold_rows, cur.data(), E) == 0) {
      last_router_hits_by_phys_[phys] = std::move(cur);
    }
  }
}

bool Engine::sample_router_hits_preview(plan::ExpertHeatTable* out_preview) {
  if (!out_preview) return false;
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!api_ || !bm_ || !flyx_backend_has_router_hits(api_) || phys_to_first_visit_.empty()) return false;
  *out_preview = expert_heat_;
  const uint64_t prev_ver = out_preview->version();
  for (const auto& [phys, visit] : phys_to_first_visit_) {
    const auto eit = phys_expert_count_.find(phys);
    if (eit == phys_expert_count_.end() || eit->second <= 0) continue;
    const int E = eit->second;
    std::vector<uint64_t> cur(size_t(E), 0);
    uint64_t distinct = 0, cold_rows = 0;
    if (api_->router_hits(bm_, visit, &distinct, &cold_rows, cur.data(), E) != 0) continue;
    const auto pit = last_router_hits_by_phys_.find(phys);
    std::vector<uint64_t> delta(size_t(E), 0);
    uint64_t layer_sum = 0;
    for (int e = 0; e < E; ++e) {
      const uint64_t base = (pit != last_router_hits_by_phys_.end() && size_t(e) < pit->second.size())
                                ? pit->second[size_t(e)]
                                : 0;
      const uint64_t d = (cur[size_t(e)] >= base) ? (cur[size_t(e)] - base) : cur[size_t(e)];
      delta[size_t(e)] = d;
      layer_sum += d;
    }
    if (layer_sum == 0) continue;
    (void)out_preview->observe_active_decode(phys, delta);
  }
  return out_preview->version() != prev_ver;
}

void Engine::clear_active_decode_heat() {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  expert_heat_.clear_active_decode();
}

bool Engine::ingest_router_hits(bool is_decode, bool mid_decode) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!api_ || !bm_ || !flyx_backend_has_router_hits(api_) || phys_to_first_visit_.empty()) return false;
  const double ingest_t0 = os::now_ms();
  std::unordered_map<int, std::unordered_set<int>> active_res_by_phys;
  if (is_decode && opt_.verbose) {
    for (const auto& lr : plan_allocator_.active_layers()) {
      if (lr.physical_layer < 0 || lr.resident_expert_ids.empty()) continue;
      auto& s = active_res_by_phys[lr.physical_layer];
      if (s.empty()) s.insert(lr.resident_expert_ids.begin(), lr.resident_expert_ids.end());
    }
  }
  uint64_t total_delta_routes = 0;
  uint64_t hot_delta_routes = 0;
  int updated_layers = 0;
  const uint64_t prev_ver = expert_heat_.version();
  for (const auto& [phys, visit] : phys_to_first_visit_) {
    const auto eit = phys_expert_count_.find(phys);
    if (eit == phys_expert_count_.end() || eit->second <= 0) continue;
    const int E = eit->second;
    std::vector<uint64_t> cur(size_t(E), 0);
    uint64_t distinct = 0, cold_rows = 0;
    if (api_->router_hits(bm_, visit, &distinct, &cold_rows, cur.data(), E) != 0) continue;
    auto& prev = last_router_hits_by_phys_[phys];
    if (prev.size() != size_t(E)) prev.assign(size_t(E), 0);
    std::vector<uint64_t> delta(size_t(E), 0);
    uint64_t layer_sum = 0;
    const auto res_it = active_res_by_phys.find(phys);
    for (int e = 0; e < E; ++e) {
      const uint64_t d = (cur[size_t(e)] >= prev[size_t(e)]) ? (cur[size_t(e)] - prev[size_t(e)]) : cur[size_t(e)];
      delta[size_t(e)] = d;
      layer_sum += d;
      if (is_decode && opt_.verbose && d > 0 && res_it != active_res_by_phys.end() && res_it->second.count(e) != 0) {
        hot_delta_routes += d;
      }
    }
    prev = std::move(cur);
    if (layer_sum == 0 && !(is_decode && !mid_decode && expert_heat_.has_active_decode(phys))) continue;
    total_delta_routes += layer_sum;
    const bool moved = !is_decode ? expert_heat_.observe_prompt(phys, delta)
                                  : (mid_decode ? expert_heat_.observe_active_decode(phys, delta)
                                                : expert_heat_.observe_decode(phys, delta));
    if (moved) ++updated_layers;
  }
  if (opt_.verbose && total_delta_routes > 0) {
    if (is_decode) {
      const double hit_pct = 100.0 * double(hot_delta_routes) / double(total_delta_routes);
      log::info("flyx: expert heat (%s): hit_rate=%.2f%% (%llu/%llu routes), shifted=%d layers, version=%llu->%llu",
                mid_decode ? "decode-mid" : "decode", hit_pct, static_cast<unsigned long long>(hot_delta_routes),
                static_cast<unsigned long long>(total_delta_routes), updated_layers,
                static_cast<unsigned long long>(prev_ver),
                static_cast<unsigned long long>(expert_heat_.version()));
    } else {
      log::info("flyx: expert heat (%s): observed=%llu routes, shifted=%d layers, version=%llu->%llu (%.1f ms)",
                "prompt", static_cast<unsigned long long>(total_delta_routes), updated_layers,
                static_cast<unsigned long long>(prev_ver),
                static_cast<unsigned long long>(expert_heat_.version()), os::now_ms() - ingest_t0);
    }
  }
  return expert_heat_.version() != prev_ver;
}

plan::WorkBatch Engine::make_unified_work_batch(int rows, int64_t pos_begin, bool is_decode_round,
                                                uint64_t session_id) const {
  plan::WorkBatch wb;
  wb.rows = std::max(rows, 1);
  wb.pos_begin = std::max<int64_t>(pos_begin, 0);
  wb.max_ctx = std::max<int64_t>(opt_.max_ctx, 1);
  wb.session_id = session_id;
  wb.round_width = unified_decode_round_width();
  wb.widest_round_rows = plans_.widest_round_rows();
  wb.is_decode_round = is_decode_round;
  wb.kv_fp8 = (opt_.kv == FLYX_KV_FP8);
  fill_kv_indexer_policy(&wb.kv_draft, &wb.force_kv_indexed);
  if (wb.kv_draft) {
    auto opt_int = [&](const char* key, int fallback) -> int {
      const std::string v = interfaces::backend_opt_get(opt_.backend_options, key);
      if (v.empty()) return fallback;
      try {
        return std::stoi(v);
      } catch (...) {
        return fallback;
      }
    };
    const int bits = opt_int("strata_bits", 2);
    const int denom = opt_int("strata_denom", kv_storage::strata_default_denom(bits));
    const int least = opt_int("strata_least", kv_storage::kStrataLeast);
    const int most = opt_int("strata_most", kv_storage::kStrataMost);
    const int recent = opt_int("strata_recent", 256);
    wb.kv_indexer = interfaces::KvIndexerSpec::pair_indexer("strata-" + std::to_string(bits) + "bit", bits, denom,
                                                            least, most, recent, /*min_ctx=*/4096);
  }
  wb.speculation = (model_ != nullptr && drafter() != "none" && model_->drafters() > 0);
  wb.expert_group_size = default_expert_group_size();
  const std::string eh = interfaces::backend_opt_get(opt_.backend_options, "expert_hybrid");
  const std::string ep = interfaces::backend_opt_get(opt_.backend_options, "expert_path");
  wb.allow_host_compute = (eh != "0" && ep != "mapped");
  wb.force_host_compute = (eh == "1" || eh == "2" || ep == "hybrid");
  return wb;
}

flyx_plan* Engine::acquire_unified_prefill_plan(const plan::HandPlanShape& shape, std::string* err) {
  if (!api_ || !bm_) {
    if (err) *err = "acquire_unified_prefill_plan: engine is not loaded";
    return nullptr;
  }
  const int width = (shape.pass_rows > 0 && shape.pass_rows < shape.rows) ? shape.pass_rows : shape.rows;
  const interfaces::PrefillOrder order =
      (shape.order == interfaces::ManifestOrder::layer_by_layer) ? interfaces::PrefillOrder::layer_by_layer
                                                                 : interfaces::PrefillOrder::pass_by_pass;
  const int sub_rows = (order == interfaces::PrefillOrder::layer_by_layer && shape.sub_rows > 0 && shape.sub_rows < width)
                           ? shape.sub_rows
                           : 0;

  // Reuse the permanent prefill plan whenever pass_by_pass fits within its lowered max_rows (0 lowering cost!),
  // unless the permanent plan was lowered as layer-by-layer (prefill_layer_major!=0).
  const std::string lm = interfaces::backend_opt_get(opt_.backend_options, "prefill_layer_major");
  const bool perm_is_layer_major = !lm.empty() && lm != "0";
  if (order == interfaces::PrefillOrder::pass_by_pass && !perm_is_layer_major && width <= prefill_chunk_ &&
      plans_.prefill) {
    return plans_.prefill;
  }

  const std::tuple<int, int, int> key{width, int(order), sub_rows};
  if (auto it = unified_prefill_plans_.find(key); it != unified_prefill_plans_.end() && it->second) {
    return it->second;
  }

  // Keep at most one wide temporary prefill plan resident at a time so carried workspaces from an earlier width
  // never stack in VRAM alongside a newly lowered width.
  if (!unified_prefill_plans_.empty()) {
    for (auto& [k, p] : unified_prefill_plans_) {
      if (p) api_->plan_free(p);
    }
    unified_prefill_plans_.clear();
  }
  ForcedShape fs;
  fs.width = width;
  fs.order = order;
  fs.sub_rows = sub_rows;
  flyx_plan* lowered = nullptr;
  if (!shape_executor().lower_prefill(fs, /*temporary=*/true, &lowered, err) || !lowered) {
    return nullptr;
  }
  unified_prefill_plans_[key] = lowered;
  return lowered;
}

}  // namespace flyx
