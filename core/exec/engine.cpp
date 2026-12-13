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

#include "core/exec/backend_abilities_adapter.h"
#include "core/plan/offload_planner.h"
#include "core/exec/budget.h"
#include "core/exec/generation.h"
#include "core/exec/unified_session_capacity.h"
#include "core/plan/load_placement.h"
#include "core/exec/load_layer_groups.h"
#include "core/exec/load_manifests.h"
#include "core/exec/plans.h"
#include "core/interfaces/atomic_file.h"
#include "core/interfaces/options.h"
#include "core/interfaces/paged_expert_options.h"
#include "core/modelfile/load_reads.h"
#include "core/os/env.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/baked_state.h"
#include "core/plan/budget.h"
#include "core/plan/joint_fit.h"
#include "core/plan/memory_table.h"
#include "core/plan/move_cost.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pageable_stage.h"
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

// Keep backend option validation at open. Only the effective values reach the planner.
int kv_option_value(const std::string& text, int fallback) {
  if (text.empty()) return fallback;
  char* end = nullptr;
  const long long value = std::strtoll(text.c_str(), &end, 10);
  return *end == 0 && value >= 0 && value <= INT_MAX ? int(value) : fallback;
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
bool apply_recommended(const nlohmann::json& h, EngineOptions* o) {
  const auto rec = h.is_object() ? h.find("recommended") : h.end();
  if (!h.is_object() || rec == h.end() || !rec->is_object()) return false;
  const auto drafter = rec->find("drafter");
  std::vector<std::string> words;
  if (!o->speculative || !o->drafter.empty() || !o->drafter_files.empty() || drafter == rec->end() ||
      !recommended_drafters(*drafter, &words))
    return false;
  o->drafter = words[0];
  log::info("flyx: the model file recommends drafter %s", o->drafter.c_str());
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

constexpr int kPassComputeStaleStreak = 3;
constexpr double kPassComputeStaleMinMs = 25.0;
constexpr double kPassComputeStaleRelDiff = 0.40;

std::string pass_compute_path(const std::string& dir, const std::string& key) {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (const char c : key) h = (h ^ uint8_t(c)) * 1099511628211ull;
  char name[48];
  std::snprintf(name, sizeof(name), "/pass-compute-%016llx.txt", static_cast<unsigned long long>(h));
  return dir + name;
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

// Whether the cap on the process's page-locked memory (cap_now, 0: none) leaves a drafter-free load room for pin_need
// beside what the process held before it opened (usage_before).
bool pins_hold(uint64_t pin_need, uint64_t usage_before, uint64_t cap_now) {
  return pin_need == 0 || cap_now == 0 || (cap_now >= usage_before && cap_now - usage_before >= pin_need);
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
  if (!api_ || !bm_) return;
  if (api_->cold_layer_caps) {
    uint32_t n = 0;
    if (api_->cold_layer_caps(bm_, nullptr, 0, &n) == 0 && n > 0) {
      std::vector<uint32_t> caps(n, 0u);
      uint32_t again = 0;
      if (api_->cold_layer_caps(bm_, caps.data(), n, &again) == 0 && again == n) {
        if (hardware_speeds_.cold_layer_caps != caps) ++hardware_speeds_.version;
        hardware_speeds_.cold_layer_caps = std::move(caps);
      }
    }
  }
  if (api_->plan_facts) {
    flyx_plan_facts pf{};
    if (api_->plan_facts(bm_, &pf) == 0) {
      hardware_speeds_.cpu_cold_bit_exact_with_gpu = (pf.cpu_gpu_order != 0 && pf.exact_situ != 0);
    }
  }
}

bool Engine::seed_unified_round_costs(const plan::UnifiedPlan& decode_plan, const interfaces::ResourceManifest& manifest,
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

  // Per-physical-layer residency summary from solved decode layout (index 0 = embed, 1..L = layers, L+1 = head).
  const auto layer_info = [&](int phys_layer, bool* dense_gpu, int* res_experts, bool* cold_cpu) {
    *dense_gpu = true;
    *res_experts = 0;
    *cold_cpu = false;
    const size_t idx = size_t(phys_layer + 1);
    if (decode_plan.ok && phys_layer >= 0 && idx < decode_plan.layers.size()) {
      *dense_gpu = decode_plan.layers[idx].dense_on_device;
      *res_experts = decode_plan.layers[idx].resident_experts;
      *cold_cpu = decode_plan.layers[idx].cold_on_cpu;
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
  if (opt_.ctx_max) opt_.max_ctx = model_->trained_ctx() > 0 ? model_->trained_ctx() : interfaces::kMaxContext;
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
              interfaces::kMaxContext);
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

bool Engine::load(const std::string& path, const EngineOptions& opt, std::string* err, int session_limit) {
  // Release plans against the backend that created them, even after a failed load.
  clear_unified_runtime();
  unified_manifest_load_ = false;
  packed_experts_at_publish_ = false;
  resource_plan_bm_ = nullptr;
  active_resource_phase_ = -1;
  resource_vmm_cost_.reset();
  load_kv_geometry_.clear();
  hand_plan_.reset();
  invalidate_new_planner_wall_quotes();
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
  interfaces::KvMethodSpec kv_method;
  if (!interfaces::parse_kv_method(opt_.kv_method, &kv_method, err)) return false;
  if (opt_.draft_trees && kv_method.kind == interfaces::KvMethodKind::kStrata)
    return *err = "--draft-trees: strata attention reads chains of drafts only", false;
  host_keep_profile_ = plan::HostKeepProfile{};
  host_keep_measured_.store(false);
  host_keep_session_pending_ = false;
  host_keep_profile_.exec_working_set = plan::sample_exec_working_set(os::host_memory());
  if (!file_.open(path, err, opt_.allow_path, opt_.shards)) return false;
  apply_recommended(file_.header(), &opt_);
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
  // The device first: the inputs NVFP4 weights take depend on it.
  if (!load_backend(err)) return false;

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
  if (!model_) return false;
  if (const char* note = model_->load_note()) log::info("flyx: %s", note);
  const bool strata = kv_method.kind == interfaces::KvMethodKind::kStrata;
  opt_.draft_trees = opt_.draft_trees || (!opt_.draft_trees_given && opt_.speculative &&
                                          model_->draft_trees_by_default() && !strata);
  kv_config_ = {};
  auto& tiers = kv_config_.tiers;
  tiers.gpu = opt_.kv_gpu;
  tiers.ram = opt_.kv_ram;
  tiers.copy_gpu = opt_.kv_copy_gpu;
  // Draft trees always read the full cache, including when the model selected them by default.
  if (!opt_.draft_trees && kv_method.kind != interfaces::KvMethodKind::kExact) {
    tiers.method = strata ? FLYX_KV_STRATA : FLYX_KV_AUTO;
    tiers.method_arg = kv_method.bits;
    if (!strata) {
      const int start = kv_option_value(interfaces::backend_opt_get_switch(clean_backend_opts), -1);
      if (start >= 0) tiers.strata_from = start == 0 ? FLYX_STRATA_AT_ZERO : start;
    }
    auto option = [&](const char* key, int fallback) {
      return kv_option_value(interfaces::backend_opt_get(clean_backend_opts, key), fallback);
    };
    const int bits = kv_method.bits;
    kv_config_.indexer = interfaces::KvIndexerSpec::pair_indexer(
        "strata-" + std::to_string(bits) + "bit", bits,
        option("strata_denom", kv_storage::strata_default_denom(bits)),
        option("strata_least", kv_storage::kStrataLeast), option("strata_most", kv_storage::kStrataMost),
        option("strata_recent", 0));
  }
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

  return load_unified(clean_backend_opts, to_abi_vision_device(vdev),
                      to_abi_vision_quant(vquant), to_abi_draft_weights(cur_dw), ahead.started(), err);

}

std::string Engine::round_name(size_t i) const {
  const int d = plans_.drafters[i];
  const std::string width = std::to_string(plans_.widths[i]);
  if (d >= 0 && plans_.widths[i] == 0) return std::string(model_->drafter_name(d)) + " warm-up";
  return d < 0 ? width : std::string(model_->drafter_name(d)) + (plans_.drafter_trees[i] ? " tree " : " ") + width;
}

namespace {
// The frozen decode budget already paid for the configured fixed arenas. Automatic
// concurrency can open more sessions after load. Live prefill budgets see those in free
// memory directly and must not charge them again.
void debit_extra_arenas(plan::PrefillBudgets& budget, const flyx_seq_size& size,
                        size_t sessions, int committed) {
  if (sessions <= size_t(committed)) return;
  const size_t extra = sessions - size_t(committed);
  const auto debit = [extra](uint64_t& room, uint64_t bytes) {
    if (room) room = bytes > (room - 1) / extra ? 1 : room - bytes * extra;
  };
  debit(budget.device_bytes, plan::session_device_bill(size, true));
  debit(budget.pinned_bytes, size.pinned);
  debit(budget.ram_bytes, size.host);
}
}  // namespace

bool Engine::fits_shared_kv(int end, const Session* reuse, const std::vector<KvForecast>& running,
                            KvForecast* incoming, const plan::SessionPlan* requested) {
  *incoming = {};
  if (!unified_manifest_load_ || !api_->kv_pool_usage || !steady_decode_budgets_) return true;
  std::lock_guard<std::recursive_mutex> lock(resource_plan_mu());
  const auto& plan_in = requested ? *requested : full_session_;
  const bool continuing = reuse && reuse->capacity() >= plan_in.layout.max_ctx;
  const uint64_t id = reuse ? reuse->plan_session_id() : 0;
  auto work = make_unified_work_batch(1, 0, true);
  work.max_ctx = continuing ? reuse->capacity() : plan_in.layout.max_ctx;
  const int64_t demand_end = work.decode_demand_end(end);
  flyx_kv_pool_usage all{}, current{};
  if (api_->kv_pool_usage(bm_, 0, 0, &all) != 0) return false;
  current = all;
  if (id && api_->kv_pool_usage(bm_, id, demand_end, &current) != 0) return false;

  interfaces::BoundModelTree bound;
  if (continuing) {
    bound.session.kv_geometry = reuse->kv_geometry();
    incoming->demand_device = std::max(current.demand_live, current.demand_target);
  } else if (work.max_ctx != full_session_.layout.max_ctx || plan_in.size.demand_device) {
    // A short sequence can have different KV homes, index groups and arena thresholds.
    // Quote its actual layout, at the requested end, without creating a sequence.
    auto layout = plan_in.layout;
    layout.paged_kv = FLYX_PAGED_KV_SESSION;
    layout.demand_end = demand_end;
    flyx_seq_size size{};
    std::string why;
    if (!query_seq_geometry(api_, bm_, layout, &size, &bound.session.kv_geometry, &why)) return false;
    incoming->demand_device = size.demand_device;
  } else {
    bound.session.kv_geometry = load_kv_geometry_.get();
  }
  bound.session.context_cap = work.max_ctx;

  plan::PrefillBudgets held{current.other_device, current.other_pinned,
                            current.other_pinned + current.other_pageable};
  auto add = [](uint64_t& total, uint64_t n) { total += std::min(UINT64_MAX - total, n); };
  add(held.device_bytes, incoming->demand_device);
  // A peer's physical pages are already in held. Only add the still-unmapped part
  // of its forecast. Simulated peers at load have no session ID and no live pages.
  for (const auto& r : running) {
    flyx_kv_pool_usage others = all;
    if (r.session_id && api_->kv_pool_usage(bm_, r.session_id, 0, &others) != 0) return false;
    auto difference = [](uint64_t a, uint64_t b) { return a - std::min(a, b); };
    const uint64_t device = difference(all.other_device, others.other_device);
    const uint64_t pinned = difference(all.other_pinned, others.other_pinned);
    const uint64_t pageable = difference(all.other_pageable, others.other_pageable);
    add(held.device_bytes, difference(r.pages.device_bytes, difference(device, others.demand_live)));
    add(held.device_bytes, difference(r.demand_device, others.demand_live));
    add(held.pinned_bytes, difference(r.pages.pinned_bytes, pinned));
    add(held.ram_bytes, difference(r.pages.ram_bytes, pinned + pageable));
  }
  auto budget = *steady_decode_budgets_;
  debit_extra_arenas(budget, full_session_.size,
                     std::max(running.size() + 1, size_t(ledger_.reservations("session"))),
                     committed_sessions_.load(std::memory_order_acquire));
  auto debit = [](uint64_t& room, uint64_t bytes) {
    if (!room) return true;  // unbounded
    if (bytes >= room) return false;
    room -= bytes;
    return true;
  };
  if (!debit(budget.device_bytes, held.device_bytes) || !debit(budget.pinned_bytes, held.pinned_bytes) ||
      !debit(budget.ram_bytes, held.ram_bytes)) return false;

  // The same sparse spans and placement choices as decode, including FP8 scales and draft copies.
  auto loop = make_unified_loop_context();
  plan::PlanRequest request;
  request.work = work;
  request.state = exec::snapshot_runtime_state(loop, request.work);
  request.state.budgets = budget;
  request.state.decode_budgets = budget;
  request.bound_model = &bound;
  request.speeds = &hardware_speeds_;
  request.expert_heat = &expert_heat_;
  request.build_manifest = loop.build_manifest;
  request.estimate_step_work = loop.estimate_step_work;
  request.model_name = model_file().arch();
  const auto candidate = unified_planner_.solve_decode_layout(request, end, /*use_cache=*/false);
  const auto& walk = candidate.walk_result;
  if (!candidate.ok || !candidate.manifest || !walk.valid ||
      (budget.device_bytes && plan::walk_device_need(walk) > budget.device_bytes) ||
      (budget.pinned_bytes && walk.host_peak_bytes > budget.pinned_bytes) ||
      (budget.ram_bytes && (walk.host_peak_bytes > budget.ram_bytes ||
                            walk.private_pageable_bytes > budget.ram_bytes - walk.host_peak_bytes))) return false;

  const auto& layout = candidate.walk_plan;
  const uint64_t gran = std::max<uint64_t>(1, candidate.walk_granule_bytes);
  for (const auto& obj : candidate.manifest->objects) {
    if (obj.scope != interfaces::ObjectScope::session || !obj.persistent) continue;
    const auto keep = layout.keep[obj.id];
    if (keep != plan::Keep::resident && keep != plan::Keep::host_read) continue;
    const uint64_t bytes = plan::active_state_committed_bytes(*candidate.manifest, obj.id, gran);
    const uint64_t mapped = ((bytes + gran - 1) / gran) * gran;
    if (keep == plan::Keep::resident) {
      incoming->pages.device_bytes += mapped;
    } else {
      incoming->pages.ram_bytes += mapped;
      if (layout.host_pageable.empty() || !layout.host_pageable[obj.id]) incoming->pages.pinned_bytes += mapped;
    }
  }
  return true;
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
                                 std::string* err, bool at_capacity) const {
  *out = {};
  if (!api_ || !bm_ || !api_->seq_size) return *err = "no backend model to size sessions", false;
  flyx_seq_layout shared = layout;
  shared.paged_kv = FLYX_PAGED_KV_SESSION;
  flyx_seq_size fixed{};
  if (api_->seq_size(bm_, &shared, &fixed) != 0) {
    const char* detail = api_->last_error ? api_->last_error() : nullptr;
    return *err = std::string("seq_size: ") + (detail && *detail ? detail : "refused"), false;
  }
  // Only the fixed arena is committed per session. The walk prices one active prefix at capacity.
  // Linear demand buffers outside the manifest also need to fit once, never once per idle session.
  auto active = fixed;
  if (at_capacity && fixed.demand_device)
    active.unpaged_device += fixed.demand_device;
  *out = exec::committed_session_bills(active, fixed);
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

}  // namespace

bool unified_load_reads_offered(int load_reads, bool unbuffered, bool ahead_started, bool cpu_cold,
                                uint64_t copied_bytes, uint64_t pinned_bytes, uint64_t pageable_bytes,
                                uint64_t available_bytes) {
  if (load_reads > 0) return true;
  if (load_reads < 0 || !unbuffered || ahead_started || cpu_cold) return false;
  auto sat_add = [](uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; };
  const uint64_t need = sat_add(sat_add(copied_bytes, pinned_bytes), pageable_bytes);
  return need > available_bytes;
}


namespace {
int64_t explicit_pinned_mb(const EngineOptions& opt) {
  const auto value = interfaces::backend_opt_get(opt.backend_options, "pinned_host_mb");
  if (value.empty()) return -1;
  char* end = nullptr;
  const auto mb = std::strtoll(value.c_str(), &end, 10);
  return end && *end == '\0' && mb >= 0 ? mb : -1;
}

// Check typed options and effective backend options (environment first, last key wins).
std::string unsupported_load_option(const EngineOptions& opt) {
  const auto value = [&](const char* key) { return interfaces::backend_opt_get(opt.backend_options, key); };
  if (os::env_bool(env::kUseNewPlanner).value_or(false))
    return "FLYX_USE_NEW_PLANNER=1 selected the retired Track A loader. Unset it to use unified planning.";
  if (opt.gpu_layers >= 0 || !value("gpu_layers").empty())
    return "--gpu-layers (gpu_layers) is retired. Remove the cap or specify dense weights in --resource-plan-file.";
  if (opt.gpu_experts >= 0 || !value("gpu_experts").empty())
    return "--gpu-experts (gpu_experts) is retired. Remove the cap or specify expert groups in --resource-plan-file.";
  for (const auto* key : interfaces::kRetiredExpertOptions)
    if (!value(key).empty()) return std::string(key) + interfaces::kRetiredExpertAdvice;
  const auto hybrid = value("expert_hybrid");
  const auto path = value("expert_path");
  if (!hybrid.empty() && hybrid != "0" && hybrid != "1" && hybrid != "2")
    return "expert_hybrid expects 0 (GPU), 1 or 2 (hybrid). Remove it for automatic scheduling.";
  if ((path == "hybrid" && hybrid == "0") || (path == "mapped" && (hybrid == "1" || hybrid == "2")))
    return "expert_path and expert_hybrid conflict. Set only one to choose GPU or hybrid computation.";
  if (path == "cpu")
    return "expert_path=cpu is unavailable with paged weights. Use expert_path=mapped or expert_hybrid=1.";
  if (value("expert_direct") == "0")
    return "expert_direct=0 requires the retired loader. Remove it or use expert_path=mapped.";
  if (const auto v = value("expert_profile"); !v.empty() && v != "0")
    return "expert_profile requires the retired loader. Remove it to use the unified planner's expert heat.";
  if (const auto v = value("expert_pack"); !v.empty() && v != "publish")
    return "expert_pack requires publish with unified loading. Remove the option or use expert_pack=publish.";
  if (const auto v = value("paged_skeleton"); !v.empty() && v != "1")
    return "paged_skeleton cannot be disabled. Remove the option or use paged_skeleton=1.";
  if (const auto v = value("prefill_layer_major"); !v.empty() && v != "0")
    return "prefill_layer_major overrides unified execution. Use --resource-plan-file to specify the pass order.";
  if (opt.plan_live || !opt.plan_calibration.empty())
    return "FLYX_PLAN=live and FLYX_PLAN_CALIBRATION require the retired planner. Unset them to use unified planning.";
  if (!value("cost_fit").empty() || !value("cost_fit_long").empty() || !value("cost_switch").empty())
    return "cost_fit, cost_fit_long and cost_switch require the retired fitter. Remove them to use unified planning.";
  if (opt.joint_fit == "on" || !value("joint_fit").empty())
    return "--joint-fit on and backend option joint_fit require the retired fitter. Remove them to use unified planning.";
  if (opt.plan_switch == "off" || !value("plan_switch").empty())
    return "--plan-switch off and backend option plan_switch are retired. Use --resource-plan-file for fixed prefill placement.";
  if (!opt.plan_trace_path.empty())
    return "--plan-trace requires the retired planner. Use flyx solve-plan -v to inspect placement.";
  return {};
}
}  // namespace

// CUDA needs rates before packing. The host can seed prices after timing its loaded rounds.
void Engine::initialize_load_prices() {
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
}

// A context probe changes only the session layout. The open model, drafters and weights stay fixed.
// At the upper bound the backend has reserved addresses, but phase 2 has not read target weights.
bool Engine::fit_load_context(const flyx_memory_info& memory, std::string* err) {
  const flyx_seq_layout initial = full_session_.layout;
  const int sessions = session_counts().committed;
  const bool device = unified_manifest_load_ && memory.total != 0;
  uint64_t pinned_room = UINT64_MAX;
  if (api_->host_pinned) {
    uint64_t used = 0, cap = 0;
    if (api_->host_pinned(&used, &cap) != 0) return *err = "cannot query pinned host capacity", false;
    if (cap) pinned_room = cap - std::min(cap, used);
  }

  auto select = [&](int ctx) {
    auto layout = kv_config_.layout(ctx);
    if (layout.device_positions < ctx) layout.copy_host = initial.copy_host;
    opt_.max_ctx = ctx;
    budget_.layout = full_session_.layout = layout;
    full_session_.sizing_epoch = ++session_bill_epoch_;
    invalidate_session_bills();
  };

  // Unknown sizes, invalid manifests and backend errors are fatal even in automatic mode.
  // Only a measured shortfall can lower the context.
  plan::CtxLimit limit = plan::CtxLimit::kNone;
  std::string shortage;
  auto fits = [&](int ctx) -> std::optional<bool> {
    select(ctx);
    const auto& layout = full_session_.layout;
    exec::CommittedSessionBills bills;
    if (!probe_session_bills(layout, &bills, err, /*at_capacity=*/true)) return std::nullopt;
    store_session_bills(bills, full_session_.sizing_epoch);
    const auto pending = exec::pending_sessions(bills, sessions, 0, false);
    auto short_of = [&](plan::CtxLimit by, const char* resource, uint64_t need, uint64_t room) {
      limit = by;
      shortage = std::string(resource) + " requires " + std::to_string(need) +
                 " bytes, only " + std::to_string(room) + " available";
      return false;
    };
    if (pending.host > host_ledger_.available())
      return short_of(plan::CtxLimit::kHost, "session RAM", pending.host, host_ledger_.available());
    if (pending.unmapped > host_pageable_budget_)
      return short_of(plan::CtxLimit::kHost, "session process memory", pending.unmapped, host_pageable_budget_);
    if (pending.pinned > pinned_room)
      return short_of(plan::CtxLimit::kHost, "pinned session RAM", pending.pinned, pinned_room);
    if (memory.total == 0) return true;
    const uint64_t room = memory.free - std::min(memory.free, budget_.device_reserve);
    if (pending.device > room)
      return short_of(plan::CtxLimit::kGpu, "session VRAM", pending.device, room);
    if (!device) return true;

    // With demand paging the initial bucket alone says nothing about whether the last token fits.
    // Quote the steady layout at the end of this context. The planner bills the owner's paged K/V
    // and movable weights, while prefill_budgets deducts the session arenas exactly once.
    if (!refresh_load_kv_geometry(&layout, err)) return std::nullopt;
    interfaces::BoundModelTree bound;
    bound.session.kv_geometry = load_kv_geometry_.get();
    const auto loop = make_unified_loop_context();
    plan::PlanRequest request;
    // The solver places the full speculative round at the supplied end position. Starting
    // it at ctx - 1 here would count the extra rows again in the manifest's context.
    request.work = make_unified_work_batch(1, 0, true);
    request.state = exec::snapshot_runtime_state(loop, request.work);
    request.state.weights_on_disk = true;
    request.bound_model = &bound;
    request.speeds = &hardware_speeds_;
    request.expert_heat = &expert_heat_;
    request.build_manifest = loop.build_manifest;
    request.estimate_step_work = loop.estimate_step_work;
    request.model_name = model_file().arch();
    const auto& b = request.state.budgets;
    if (!b.device_bytes) {
      plan::PrefillBudgets checked;
      if (!prefill_budgets({}, &checked, err)) return std::nullopt;
      limit = plan::CtxLimit::kGpu;
      shortage = "no decode VRAM remains after reserving session memory and device headroom";
      return false;
    }
    const auto candidate = unified_planner_.solve_decode_layout(request, ctx, /*use_cache=*/false);
    const auto& walk = candidate.walk_result;
    if (!candidate.manifest || !walk.valid) {
      *err = candidate.error.empty() ? "cannot size the full decode layout" : candidate.error;
      return std::nullopt;
    }
    const uint64_t need = plan::walk_device_need(walk);
    if (need > b.device_bytes) return short_of(plan::CtxLimit::kGpu, "decode VRAM", need, b.device_bytes);
    if (!candidate.ok) {
      *err = candidate.error;
      return std::nullopt;
    }
    if (b.pinned_bytes && walk.host_peak_bytes > b.pinned_bytes)
      return short_of(plan::CtxLimit::kHost, "pinned decode RAM", walk.host_peak_bytes, b.pinned_bytes);
    if (b.ram_bytes && (walk.host_peak_bytes > b.ram_bytes ||
                        walk.private_pageable_bytes > b.ram_bytes - walk.host_peak_bytes))
      return short_of(plan::CtxLimit::kHost, "decode RAM", walk.private_pageable_bytes + walk.host_peak_bytes, b.ram_bytes);
    return true;
  };

  const auto full = fits(initial.max_ctx);
  if (!full) return false;
  if (*full) return true;
  if (!opt_.ctx_max)
    return *err = "--ctx " + std::to_string(initial.max_ctx) + " does not fit. " + shortage, false;
  int lo = 0, hi = initial.max_ctx;
  while (hi - lo > 1) {
    const int mid = lo + (hi - lo) / 2;
    const auto ok = fits(mid);
    if (!ok) return false;
    if (*ok) lo = mid;
    else hi = mid;
  }
  if (!lo) return *err = "no context fits the selected model. " + shortage, false;
  if (opt_.max_ctx != lo) select(lo);
  budget_.ctx_limit = limit;
  return true;
}

bool Engine::load_unified(const std::string& clean_backend_opts, int vdev_abi, int vquant_abi,
                          int dw_abi, bool ahead_started, std::string* err) {
  const auto& tiers = kv_config_.tiers;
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
    cached_prefill_launch_bm_ = nullptr;
    cached_prefill_launch_rows_ = 0;
    resource_plan_bm_ = nullptr;
    active_resource_phase_ = -1;
    budget_ = plan::Budget{};
    ledger_.set_budget(0);
    host_ledger_.set_budget(0);
    host_pageable_budget_ = 0;
  };
  auto fail_load = [&](const std::string& r) {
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

  if (const auto why = unsupported_load_option(opt_); !why.empty()) return fail_load(why);
  const bool cuda = backend_name_ == "cuda";
  if (cuda && (!flyx_backend_has_resource_plan(api_) || !api_->seq_kv_geometry))
    return fail_load("unified CUDA loading requires set_resource_plan and seq_kv_geometry. Use a matching CUDA backend.");
  // Only device slots need a bound VA geometry. Host caches have exactly max_ctx entries and
  // no device round headroom. The reference backend validates the same manifests with static sizes.
  unified_manifest_load_ = cuda;

  opt_.ctx_max = opt_.ctx_max || (!opt_.ctx_given && opt_.max_ctx == 0);
  const int trained = model_->trained_ctx();
  const int ceiling = trained > 0 ? std::min(trained, interfaces::kMaxContext) : interfaces::kMaxContext;
  const int target_ctx = opt_.ctx_max ? ceiling : opt_.max_ctx;
  if (target_ctx <= 0 || target_ctx > interfaces::kMaxContext)
    return fail_load("invalid context length " + std::to_string(target_ctx));
  opt_.max_ctx = target_ctx;

  // Resolve the cache precision once, before opening the model.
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
  // The selected model, including its drafters, is fixed before backend open.
  std::string open_text = clean_backend_opts;
  if (cuda) {
    open_text = interfaces::backend_opt_strip(open_text, "expert_pack");
    open_text = interfaces::backend_opt_set(open_text, "paged_skeleton", "1");
    // Paged plans choose CPU work per expert group, independently of the legacy open-time split.
    if (interfaces::backend_opt_get(open_text, "expert_path").empty() &&
        interfaces::backend_opt_get(open_text, "expert_hybrid").empty())
      open_text += ",expert_path=mapped,expert_hybrid=0";
  }
  flyx_open_options open_oo{};
  open_oo.options = open_text.c_str();
  open_oo.max_ctx = target_ctx;
  open_oo.verbose = opt_.verbose;
  open_oo.ple_placement = opt_.ple_placement;
  open_oo.ple_hot_bytes = opt_.ple_hot_bytes;
  open_oo.ple_host_room = plan::ResidencyFitter::ple_host_room(
      os::host_memory(), opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
  if (ple && open_oo.ple_placement == FLYX_PLE_AUTO)
    open_oo.ple_placement = ple->read_at ? FLYX_PLE_DISK : FLYX_PLE_HOST;
  open_oo.lock_auto_from = tiers.method == FLYX_KV_AUTO;
  open_oo.auto_from = tiers.gpu >= 0 && tiers.ram != 0 ? tiers.gpu : INT32_MAX;
  open_oo.kv_fp8 = opt_.kv == FLYX_KV_FP8;
  open_oo.vision_device = vdev_abi;
  open_oo.vision_quant = vquant_abi;
  open_oo.draft_weights = dw_abi;
  const double t_skel0 = os::now_ms();
  if (cuda && !model_->model_tree())
    return fail_load("unified CUDA loading requires a ModelTree for " + file_.arch() +
                     ". Use --backend cpu_ref for reference execution.");
  open_oo.round_rows = plan::expected_round_rows(*model_, opt_.speculative, opt_.width, opt_.adaptive);
  if (api_->open(&model_->desc(), &open_oo, &bm_) != 0) {
    const char* message = api_->last_error ? api_->last_error() : nullptr;
    return fail_load(message && *message ? message : "unified backend open failed");
  }
  if (!bm_) return fail_load("unified backend open returned no model");
  const double t_skel_ms = os::now_ms() - t_skel0;
  cached_prefill_launch_bm_ = nullptr;
  cached_prefill_launch_rows_ = 0;

  if (model_->drafters() > 0 && api_->draft_weights) {
    if (const char* dw = api_->draft_weights(bm_); dw && *dw) active_draft_weights_ = dw;
  }

  // Validate prefill width and alignment against the open handle.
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

  // 2. Lower execution plans on the open handle.
  {
    std::string lower_err;
    if (!lower_plans_explicit(api_, bm_, *model_, prefill_chunk_, opt_.width, opt_.lookup && opt_.speculative,
                              opt_.draft_trees, interfaces::ColdExpertPath::gpu_reads_ram,
                              interfaces::PrefillOrder::pass_by_pass, &plans_, &lower_err, opt_.adaptive)) {
      return fail_load(lower_err);
    }
  }
  if (const int refused = plans_.refused_drafter; refused >= 0)
    return fail_load(std::string("backend cannot run selected drafter ") + model_->drafter_name(refused) +
                     " (" + plans_.refused + ")");
  for (const size_t i : opt_.cycle) {
    if (i < plans_.widths.size()) continue;
    std::string why = "--cycle " + std::to_string(i) + ": the rounds are";
    for (size_t k = 0; k < plans_.widths.size(); ++k)
      why += (k ? ", " : " ") + std::to_string(k) + " (" + round_name(k) + ")";
    return fail_load(why);
  }
  drafter_ = model_->drafter();
  if (model_->drafters() == 0) active_draft_weights_.clear();

  // 3. Build un-tiered session layout and reserve VAs + probe exact packed object bytes (phase=3).
  flyx_seq_layout loaded_layout = kv_config_.layout(target_ctx);
  if (tiers.method != FLYX_KV_READ_ALL && loaded_layout.device_positions < target_ctx && tiers.copy_gpu >= 0 &&
      api_->seq_size) {
    flyx_seq_layout probe_layout = loaded_layout;
    probe_layout.copy_host = INT32_MAX;
    flyx_seq_size probe_sz{};
    if (api_->seq_size(bm_, &probe_layout, &probe_sz) == 0 && probe_sz.copies > 0) {
      loaded_layout.copy_host = std::max(0, probe_sz.copies - tiers.copy_gpu);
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
    if (tiers.gpu < 0 || (api_->kv_pool_usage && (sz.paged || sz.demand_device)))
      sz.device = plan::session_device_bill(sz, true);
    if (sz.device_positions == INT32_MAX) sz.device_positions = opt_.max_ctx;
    return sz;
  };
  flyx_seq_size real_loaded_size{};
  if (!api_->seq_size || api_->seq_size(bm_, &loaded_layout, &real_loaded_size) != 0) {
    const char* le = api_->last_error ? api_->last_error() : nullptr;
    return fail_load((le && *le) ? std::string(le) : "seq_size failed after unified open");
  }
  real_loaded_size = as_loaded_session(real_loaded_size);

  flyx_memory_info post_lower_mi{};
  bool have_post_lower_mi = false;
  if (api_->memory) {
    if (api_->memory(bm_, &post_lower_mi) != 0) {
      const char* le = api_->last_error ? api_->last_error() : nullptr;
      return fail_load((le && *le) ? std::string(le) : "memory() failed after unified open");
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
  host.ram = tiers.ram == 0 ? -1 : tiers.ram;
  host.reserved = opt_.host_reserved;
  host.ram_reserve = opt_.ram_reserve;
  host.host_keep_profile = host_keep_profile_;
  if (tiers.ram == 0) host.pageable_host = true;
  const os::HostMemory host_now = os::host_memory();
  host_ledger_.set_budget(plan::host_budget(host, host_now));
  host_pageable_budget_ = std::min(host_ledger_.budget(), plan::host_pageable_budget(host, host_now));
  budget_.host_budget = host_ledger_.budget();
  budget_.host_pageable_budget = host_pageable_budget_;
  round_ms_.clear();
  round_timed_.clear();
  if (cuda) initialize_load_prices();

  wanted_ctx_ = target_ctx;
  std::string capacity_error;
  if (!fit_load_context(post_lower_mi, &capacity_error)) return fail_load(capacity_error);
  invalidate_session_bills();  // Publication prices the starting footprint of demand-paged caches.
  if (opt_.max_ctx != target_ctx) {
    // Phase 3 reserved the upper bound. Publish only the chosen layout, with its own K/V geometry.
    flyx_seq_size fitted{};
    if (api_->seq_size(bm_, &full_session_.layout, &fitted) != 0)
      return fail_load("failed to size the selected session");
    full_session_.size = as_loaded_session(fitted);
    budget_.session_bytes = full_session_.size.device;
    budget_.session_host_bytes = fitted.host;
    budget_.session_host_mapped = fitted.host_mapped;
    log::info("flyx: --ctx max selected %d tokens (upper bound %d)", opt_.max_ctx, target_ctx);
  }
  loaded_open_ = open_oo;
  loaded_open_text_ = open_text;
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
  packed_experts_at_publish_ = cuda;
  // A host backend already has all its weights. Time its actual rounds without a device packing pass.
  if (!cuda) {
    std::string why;
    if (!time_load_rounds(&why)) return fail_load(why);
    has_full_width_sample_ = true;
  }
  std::unique_ptr<LoadReads> pack_reads;
  if (cuda) {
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
      /*calibrate_after_pack=*/cuda, pack_reads ? pack_reads->abi() : nullptr);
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
  if (cuda && !unified_loop_available())
    return fail_load("unified CUDA load did not establish an executable resource plan");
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
  // load), else the budget's.  Query the common paged layout independent of the active session,
  // asked whether or not a resource plan made them yet, so the answer never depends on which pages exist now.
  OwnedSeqLayout last;
  const flyx_seq_layout* opened = layout;
  if (!opened && load_kv_geometry_.layout(&last)) opened = &last.view();
  if (!opened) opened = &budget_.layout;
  flyx_seq_layout owner = *opened;
  owner.paged_kv = FLYX_PAGED_KV_SESSION;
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
  if (!opt_.resource_plan_file.empty() && !hand_plan_) {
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
  const bool kv_draft = uses_kv_indexer();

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
    if (err) *err = "load VA reservation walk failed: " + resource_plan_error_;
    return false;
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
    if (err) *err = "set_resource_plan (VA reserve): " + resource_plan_error_;
    return false;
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
  const bool kv_draft = uses_kv_indexer();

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
  // replaces the layer's seeded prior before any decode layout is solved below; every other layer keeps the seed above.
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
  interfaces::BoundModelTree load_bound_model;
  load_bound_model.session.kv_geometry = kv_geometry;
  const interfaces::BoundModelTree* const load_bound_model_ptr =
      (unified_manifest_load_ && kv_geometry) ? &load_bound_model : nullptr;

  default_resource_layers_.clear();
  active_resource_phase_ = -1;
  active_resource_session_ = 0;
  active_resource_kv_geometry_.reset();
  cached_decode_plan_.valid = false;
  cached_prefill_plan_.valid = false;
  {
    ResidencyFacts open_facts;
    if (shape_executor().residency_facts(&open_facts, nullptr) && open_facts.available) {
      default_resource_layers_ = std::move(open_facts.current);
    }
  }
  bool pre_decode_layout_solved = false;
  uint64_t pre_decode_held_peak = 0;
  if (default_resource_layers_.empty() && calibrate_after_pack && hardware_speeds_.valid()) {
    // Skeleton load (zero legacy LayerRing/MappedExperts): solve steady decode layout on the skeleton's live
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
    const int64_t pre_home_ctx = plan::load_decode_context(opt_.max_ctx);
    const plan::UnifiedPlan pre_decode_plan = unified_planner_.solve_decode_layout(pre_hreq, /*post_ctx=*/pre_home_ctx);
    if (pre_decode_plan.ok) {
      pre_decode_layout_solved = true;
      pre_decode_held_peak = pre_decode_plan.held_peak_bytes;
      steady_decode_budgets_ = pre_hreq.state.budgets;
      default_resource_layers_.reserve(pre_decode_plan.layers.size());
      for (const auto& lr : pre_decode_plan.layers) {
        default_resource_layers_.push_back({lr.dense_on_device, lr.resident_experts});
      }
      pre_decode_plan.update_pinned_reads(session_pinned_keys_);
      for (uint64_t k : pre_decode_plan.off_gpu_keys) decode_off_gpu_keys_.insert(k);
    }
  }
  if (!pre_decode_layout_solved && !default_resource_layers_.empty() && !dec_manifest.objects.empty()) {
    plan::WalkPlan dec_wp = plan::floor_plan(dec_manifest);
    if (apply_layer_residency_to_walk(dec_manifest, default_resource_layers_, /*decode_phase=*/true,
                                      /*check_host_accessibility=*/false, nullptr, nullptr, &dec_wp, nullptr)) {
      auto keys = plan::load_decode_keys(dec_manifest, std::move(dec_wp), hand_plan_ ? nullptr : &expert_heat_);
      session_pinned_keys_ = std::move(keys.pinned);
      decode_off_gpu_keys_ = std::move(keys.off_gpu);
    }
  }

  // Validate a hand-written plan file at load: walk its own shape's manifest (detail on, for the refusal's
  // by-kind breakdown) and refuse it if the peak live bytes, pinned union, or private pageable RAM exceed the
  // budgets the engine already knows.
  plan::LoadReservation hand_reservation{};
  std::optional<plan::HandLoadPlacement> hand_placement;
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
    hand_placement = plan::hand_load_placement(check_m, wp, !default_resource_layers_.empty(), decode_off_gpu_keys_);
    plan::WalkOptions detail;
    detail.detail = true;
    detail.vmm = resource_vmm_cost_;
    if (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0) {
      detail.held_granule_bytes = resource_vmm_cost_->granule_bytes;
    }
    detail.stream_arena_kind_mask = resource_active_classes_mask_;
    detail.include_workspace_in_arena = true;
    detail.include_lent_in_arena = true;
    detail.pack_resident_weights_in_pool = true;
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
    hand_reservation = {check_wr.host_peak_bytes, check_wr.stream_arena_bytes, check_wr.held_peak_bytes};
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
                                const interfaces::BoundModelTree* binding, bool weights_on_disk = false,
                                const plan::LoadPlacementInput* load_headroom = nullptr) {
    plan::PlanRequest pf_req;
    pf_req.bound_model = binding;
    pf_req.state = exec::snapshot_runtime_state(lctx, pf_work);
    pf_req.state.weights_on_disk = weights_on_disk;
    if (load_headroom) {
      pf_req.state.budgets = plan::load_prefill_solve_budgets(*load_headroom, pf_req.state.budgets);
      const auto base_budget_fn = lctx.budget_for_shape;
      pf_req.budget_for_shape = [base_budget_fn, load_headroom](
                                    const plan::HandPlanShape& sh) -> std::optional<plan::PrefillBudgets> {
        if (!base_budget_fn) return std::nullopt;
        auto b = base_budget_fn(sh);
        if (!b) return std::nullopt;
        return plan::load_prefill_solve_budgets(*load_headroom, *b);
      };
    } else {
      pf_req.budget_for_shape = lctx.budget_for_shape;
    }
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
  const int target_rows = plan::load_prefill_rows(
      {opt_.prefill_chunk > 0 ? prefill_chunk_ : 0, max_prefill, first.rows, opt_.load_prefill_rows,
       prefill_align_, can_seed_rounds ? kAutoMaxPrefillRows : 0});

  plan::LoadPlacementInput load{manifest, max_obj_bytes, decode_off_gpu_keys_, session_pinned_keys_,
                                expert_heat_, phys_expert_count_};
  load.options.vmm = resource_vmm_cost_;
  load.device_total = device_.mem_total;
  load.max_ctx = opt_.max_ctx;
  load.full_device_kv = budget_.layout.device_positions >= budget_.layout.max_ctx;
  load.decode_known = !default_resource_layers_.empty();
  load.row_results = (resource_active_classes_mask_ & (1u << uint32_t(FLYX_RES_OBJ_ROW_RESULT))) != 0;
  load.feature_taps = (resource_active_classes_mask_ & (1u << uint32_t(FLYX_RES_OBJ_FEATURE_TAP))) != 0;
  load.allow_promotion = calibrate_after_pack;
  load.explicit_pinned_mb = explicit_pinned_mb(opt_);
  load.hand = hand_placement ? &*hand_placement : nullptr;
  session_resident_keys_.clear();
  std::optional<plan::UnifiedPlan> first_prefill;
  bool first_prefill_is_target = false;
  uint64_t prefill_room = 0;
  if (!load.hand) {
    const int rows = target_rows > 0 ? std::min(target_rows, max_prefill) : max_prefill;
    auto quote = [&](int width, plan::PrefillBudgets* out) {
      return prefill_budgets({width, interfaces::ManifestOrder::pass_by_pass, 0, 0}, out, err);
    };
    if (!quote(rows, &load.budgets)) return false;
    if (api_->prefill_workspace && load.budgets.device_bytes) {
      // The planner's fixed residents constrain the first solve from disk as well as later requests.
      session_resident_keys_ = plan::load_resident_keys(load);
      if (calibrate_after_pack && hardware_speeds_.valid()) {
        interfaces::BoundModelTree timing;
        flyx_seq_size timing_size{};
        std::string why;
        const bool use_timing = !can_seed_rounds && first.rows > 0 &&
            query_seq_geometry(api_, bm_, first.layout, &timing_size, &timing.session.kv_geometry, &why) &&
            timing.session.kv_geometry && timing.session.kv_geometry->paged_kv_off();
        auto work = make_unified_work_batch(use_timing ? first.rows : target_rows, 0, false);
        if (use_timing) work.max_ctx = first.layout.max_ctx;
        first_prefill = solve_load_prefill(make_unified_loop_context(), work,
                                           use_timing ? &timing : load_bound_model_ptr, /*weights_on_disk=*/true,
                                           &load);
        const auto choice = plan::initial_prefill(*first_prefill, use_timing, target_rows, pre_decode_held_peak);
        if (choice == plan::InitialPrefill::skip) first_prefill.reset();
        first_prefill_is_target = choice == plan::InitialPrefill::retain;
        plan::PrefillBudgets first_budget;
        if (work.rows != rows && !quote(int(work.rows), &first_budget)) return false;
        prefill_room = work.rows == rows ? load.budgets.device_bytes : first_budget.device_bytes;
      }
    }
  }
  auto placement = plan::plan_load_placement(load, session_resident_keys_,
                                              first_prefill ? &*first_prefill : nullptr, prefill_room);
  if (!placement.error.empty()) {
    resource_plan_error_ = placement.error;
    if (err) *err = placement.error;
    return false;
  }
  if (opt_.verbose)
    log::info("flyx: load placement at %d rows, %zu expert groups direct, %zu promoted, %zu spilled, "
              "held %.1f MiB, pinned %.1f MiB", target_rows, placement.initial_groups, placement.promoted,
              placement.spilled, double(placement.walk.held_peak_bytes) / (1ull << 20),
              double(placement.walk.host_peak_bytes) / (1ull << 20));
  plan::FlatResourcePlan flat = plan::flatten_resource_plan(
      manifest, placement.walk, primary_req, max_ws_bytes, &max_obj_bytes, &placement.plan);
  plan::set_load_reservation(*flat.mutable_c_plan(), hand_plan_ ? &hand_reservation : nullptr,
                             first_prefill ? &*first_prefill : nullptr, pre_decode_held_peak);
  if (!first_prefill_is_target) first_prefill.reset();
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
    if (err) *err = "set_resource_plan (load): " + resource_plan_error_;
    return false;
  }
  const bool phase2_bytes_changed = record_backend_object_bytes(flat, actual_obj_bytes);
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
  session_pinned_keys_ = std::move(placement.pinned);
  plan_allocator_.seed_host_pageable_keys(placement.pageable, calibrate_after_pack && placement.single_copy_experts);
  if (calibrate_after_pack) {
    plan_allocator_.seed_bound_weights(manifest, flat, resource_active_classes_mask_, &actual_obj_bytes);
  }
  unified_manifest_ready_ = true;
  // The published plan made the paged K/V slots an OWNER build binds: B1 is priced again (before it, OWNER built as
  // LIVE does where there are no slots, at Bn).
  invalidate_session_bills();

  if (!calibrate_after_pack) {
    initialize_load_prices();
  } else {
    // Phase-2 publish just bound paged_weights: refresh ABI-112 cold_layer_caps before solving decode layout.
    refresh_cold_layer_caps();
  }

  if (calibrate_after_pack && !can_seed_rounds) {
    if (!time_bound_load_rounds(err)) return false;
    has_full_width_sample_ = true;
  }

  // Solve canonical steady-state decode layout directly from the manifest walk (Lane A2) whenever the backend
  // did not lock a fixed open layout (or to seed UnifiedPlanner's steady cache at load).
  // Reset any preliminary skeleton steady budget so decode layout sees live post-phase-2 memory and full cold_layer_caps.
  steady_decode_budgets_.reset();
  plan::UnifiedPlan load_decode_plan;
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
    // Solve load-time decode layout for the expected post-prefill steady context (16K on long contexts,
    // or 1 on tiny contexts) so 384K-1M loads immediately seed Strata/3-tier decode without mapping 6-16 GiB of
    // temporary Exact KV in VRAM or re-tiering weights on the first request.
    const int64_t load_home_ctx = plan::load_decode_context(opt_.max_ctx);
    load_decode_plan = unified_planner_.solve_decode_layout(hreq, /*post_ctx=*/load_home_ctx);
    if (opt_.verbose && !hardware_speeds_.cold_layer_caps.empty()) {
      int eligible = 0, exact = 0, whole = 0;
      for (int layer = 0; layer < int(hardware_speeds_.cold_layer_caps.size()); ++layer) {
        const auto caps = hardware_speeds_.cold_layer_caps[size_t(layer)];
        exact += (caps & FLYX_COLD_CAP_CPU_EXACT) != 0;
        whole += (caps & FLYX_COLD_CAP_CPU_WHOLE) != 0;
        eligible += hardware_speeds_.cold_cpu_auto_eligible(layer);
      }
      log::info("flyx: cold expert policy: CPU allowed=%d forced=%d exact=%d whole=%d auto_eligible=%d, %zu CPU candidate groups",
                int(load_dec_work.allow_host_compute), int(load_dec_work.force_host_compute), exact, whole, eligible,
                load_decode_plan.host_compute_keys.size());
    }
    if (load_decode_plan.ok) {
      if ((default_resource_layers_.empty() || pre_decode_layout_solved) && !load_decode_plan.layers.empty()) {
        default_resource_layers_.clear();
        default_resource_layers_.reserve(load_decode_plan.layers.size());
        for (const auto& lr : load_decode_plan.layers) {
          default_resource_layers_.push_back({lr.dense_on_device, lr.resident_experts});
        }
      }
      load_decode_plan.update_pinned_reads(session_pinned_keys_);
      for (uint64_t k : load_decode_plan.off_gpu_keys) decode_off_gpu_keys_.insert(k);
      plan_allocator_.seed_session_keys(session_pinned_keys_, decode_off_gpu_keys_);
    }
    if (load_decode_plan.ok && opt_.verbose) {
      int min_exp = INT32_MAX, max_exp = 0, dense_gpu = 0, n_layers = 0, cpu_cold_layers = 0;
      for (size_t li = 1; li + 1 < load_decode_plan.layers.size(); ++li) {
        ++n_layers;
        if (load_decode_plan.layers[li].dense_on_device) ++dense_gpu;
        if (load_decode_plan.layers[li].cold_on_cpu) ++cpu_cold_layers;
        min_exp = std::min(min_exp, load_decode_plan.layers[li].resident_experts);
        max_exp = std::max(max_exp, load_decode_plan.layers[li].resident_experts);
      }
      if (min_exp == INT32_MAX) min_exp = 0;
      const uint64_t solve_budget = steady_decode_budgets_ ? steady_decode_budgets_->device_bytes : 0;
      log::info("flyx: unified decode layout solved from walk (kv=%s, cold=%s): %d/%d dense on GPU, experts/layer %d..%d, "
                "held peak %.1f MiB, budget %.1f MiB (slack %.1f MiB)",
                load_decode_plan.kv_indexed ? "strata" : "exact", cpu_cold_layers > 0 ? "cpu" : "gpu_host_read",
                dense_gpu, n_layers, min_exp, max_exp, double(load_decode_plan.held_peak_bytes) / double(1ull << 20),
                double(solve_budget) / double(1ull << 20),
                double(solve_budget > load_decode_plan.held_peak_bytes ? solve_budget - load_decode_plan.held_peak_bytes : 0) /
                    double(1ull << 20));
    }
  }
  if (calibrate_after_pack && (!unified_loop_available() || !load_decode_plan.ok)) {
    if (err) *err = load_decode_plan.error.empty() ? "unified decode layout unavailable" : load_decode_plan.error;
    return false;
  }
  if (can_seed_rounds) {
    if (!seed_unified_round_costs(load_decode_plan, manifest, err)) return false;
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
    if (unified_loop_available() && !plan::use_new_planner() && load_decode_plan.ok) {
      default_resource_layers_.clear();
      default_resource_layers_.reserve(load_decode_plan.layers.size());
      for (const auto& lr : load_decode_plan.layers) {
        default_resource_layers_.push_back({lr.dense_on_device, lr.resident_experts});
      }
      const exec::PreparedExecution seed_prep = plan_allocator_.prepare(
          make_base_areq(load_decode_plan, load_dec_work, /*seed_only=*/true, /*include_lent=*/false));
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
  } else if (publish_initial_decode && load_decode_plan.ok) {
    // Seed the return layout without copying weights. Until a request supplies actual rows, prefer
    // a prefill layout inside that pool and the same pass limits as the reservation. The first request
    // plans again for its own shape. A rejected quote leaves the decode layout available as a fallback.
    default_resource_layers_.clear();
    default_resource_layers_.reserve(load_decode_plan.layers.size());
    for (const auto& lr : load_decode_plan.layers) {
      default_resource_layers_.push_back({lr.dense_on_device, lr.resident_experts});
    }

    bool loaded_into_prefill = false;
    uint64_t pin_use = 0, pin_cap = 0;
    if (api_->host_pinned && api_->host_pinned(&pin_use, &pin_cap) != 0) pin_cap = 0;
    const auto action = plan::load_prefill_action(first_prefill ? &*first_prefill : nullptr, phase2_bytes_changed,
                                                  load_decode_plan.held_peak_bytes, pin_use, pin_cap);
    if (unified_loop_available() && action != plan::LoadPrefillAction::decode) {
      // Reuse the exact target prefill plan solved before Phase 2 when object sizes did not change and it fits the
      // decode pool ceiling (PlanAllocator::prepare re-projects fixed host tiers and rechecks live budgets before
      // touching the backend); otherwise solve fresh BEFORE phase=4 dev_pool_.prewarm() allocates unmapped VMM handles.
      const plan::WorkBatch pf_work =
          make_unified_work_batch(target_rows, /*pos_begin=*/0, /*is_decode_round=*/false);
      const exec::LoopContext lctx = make_unified_loop_context();
      bool reused_first_prefill = action == plan::LoadPrefillAction::reuse;
      plan::UnifiedPlan load_pf_plan =
          reused_first_prefill ? std::move(*first_prefill) : solve_load_prefill(lctx, pf_work, load_bound_model_ptr);
      first_prefill.reset();
      if (opt_.verbose) {
        // Pre-solve only: solved says plan() returned ok, bound_yet is still 0 -- the publish below (and its
        // "loaded directly" log) is what actually binds it. Probe fields are the solver's own (see UnifiedPlan).
        log::info("flyx: load default prefill plan (rows=%d): solved=%d reused=%d bound_yet=%d walk_pull=%d "
                  "walk_stage=%d solver_walks=%zu probe_pull=%d probe_stage=%d probe_walks=%zu probe_truncated=%d "
                  "probe_won_in_solver=%d",
                  target_rows, load_pf_plan.ok ? 1 : 0, reused_first_prefill ? 1 : 0, loaded_into_prefill ? 1 : 0,
                  load_pf_plan.walk_plan.pull_ahead, load_pf_plan.walk_plan.stage_ahead,
                  load_pf_plan.prefill_solver_walks_evaluated, load_pf_plan.prefill_depth_probe_pull,
                  load_pf_plan.prefill_depth_probe_stage, load_pf_plan.prefill_depth_probe_walks,
                  load_pf_plan.prefill_depth_probe_truncated ? 1 : 0,
                  load_pf_plan.prefill_depth_probe_won ? 1 : 0);
      }
      if (plan::fits_decode_pool(load_pf_plan, load_decode_plan.held_peak_bytes)) {
        const exec::PreparedExecution seed_prep =
            plan_allocator_.prepare(make_base_areq(load_decode_plan, load_dec_work, /*seed_only=*/true,
                                                   /*include_lent=*/false));
        if (seed_prep.ok) {
          exec::PreparedExecution pf_prep = plan_allocator_.prepare(make_base_areq(
              load_pf_plan, pf_work, /*seed_only=*/false, /*include_lent=*/true, lctx.budget_for_shape));
          if (!pf_prep.ok && pf_prep.failure == exec::PrepareFailure::rejected && reused_first_prefill) {
            // Re-projected pre-Phase-2 plan was rejected before touching the backend: solve fresh once against live budgets.
            load_pf_plan = solve_load_prefill(lctx, pf_work, load_bound_model_ptr);
            reused_first_prefill = false;
            if (plan::fits_decode_pool(load_pf_plan, load_decode_plan.held_peak_bytes)) {
              pf_prep = plan_allocator_.prepare(make_base_areq(
                  load_pf_plan, pf_work, /*seed_only=*/false, /*include_lent=*/true, lctx.budget_for_shape));
            }
          }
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
            // was available): nothing was published for this pass, so the decode layout fallback below may run.
            log::warn("flyx: default %d-row prefill load publish failed (%s); falling back to decode layout",
                      target_rows, pf_prep.error.c_str());
          }
        } else if (seed_prep.failure == exec::PrepareFailure::backend_unknown) {
          // As above for the phase=4 seed: its failed backend call leaves residency unknown; do not publish decode
          // decode layout over it, and keep the seed's diagnostic as the load's reason.
          resource_plan_error_ = std::string("initial decode seed resource plan failed: ") + seed_prep.error;
          if (err) *err = resource_plan_error_;
          return false;
        }
      }
    }
    if (!loaded_into_prefill) {
      const exec::PreparedExecution prep = plan_allocator_.prepare(
          make_base_areq(load_decode_plan, load_dec_work, /*seed_only=*/false, /*include_lent=*/false));
      if (!prep.ok) {
        resource_plan_error_ = std::string("initial unified decode layout failed: ") + prep.error;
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
  // the frozen budget decode layout was solved against; the reverse also holds (the publish retained mappings the
  // solve had not yet created). Sync the frozen steady budget to the post-publish budget either way: keeping
  // only a raise left request 0's decode layout solving against the larger, stale figure and expanding into room the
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
        log::info("flyx: steady decode budget after publish: frozen %.1f MiB -> %.1f MiB (decode layout held peak "
                  "%.1f MiB; free %.1f MiB paged_device %.1f MiB reclaimable %.1f MiB)",
                  mib(frozen_before), mib(post_b.device_bytes), mib(load_decode_plan.held_peak_bytes),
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

bool Engine::publish_decode_resource_plan(std::span<const LayerShape> layers, std::string* err, bool seed_only,
                                          uint64_t session_id,
                                          std::shared_ptr<const interfaces::SessionKvGeometry> kv_geometry,
                                          int64_t session_capacity) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!bm_ || !model_ || !flyx_backend_has_resource_plan(api_)) return true;
  if (!seed_only && !hand_plan_ && !resource_plan_error_.empty() &&
      (active_resource_phase_ < 0 || active_resource_phase_ == 3))
    return true;
  const auto geom = kv_geometry ? std::move(kv_geometry)
                                : (unified_manifest_load_ ? load_kv_geometry_.get() : nullptr);
  interfaces::ManifestRequest req;
  req.phase = interfaces::ManifestPhase::decode;
  req.session_id = session_id;
  req.kv_geometry = geom;
  req.rows = 1;
  req.pass_rows = 1;
  req.round_rows = 1;
  req.context = std::max<int64_t>(unified_session_context_cap(geom.get(), session_capacity, opt_.max_ctx), 1);
  req.speculation = (drafter_ != "none" && model_->drafters() > 0);
  req.kv_fp8 = (opt_.kv == FLYX_KV_FP8);
  req.kv_draft = uses_kv_indexer();
  req.expert_group = default_expert_group_size();

  const auto target = layers.empty() ? std::span<const LayerShape>(default_resource_layers_) : layers;
  const uint64_t vmm_gran = (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0)
                                ? resource_vmm_cost_->granule_bytes
                                : 0;
  const bool cache_hit = !seed_only && cached_decode_plan_.valid && active_resource_phase_ != 2 &&
                         cached_decode_plan_.bm == bm_ && cached_decode_plan_.session_id == req.session_id &&
                         cached_decode_plan_.kv_geometry == req.kv_geometry &&
                         cached_decode_plan_.context == req.context &&
                         cached_decode_plan_.speculation == req.speculation &&
                         cached_decode_plan_.kv_fp8 == req.kv_fp8 && cached_decode_plan_.kv_draft == req.kv_draft &&
                         cached_decode_plan_.active_classes_mask == resource_active_classes_mask_ &&
                         cached_decode_plan_.vmm_granule_bytes == vmm_gran &&
                         layer_shapes_equal(cached_decode_plan_.layers, target);
  if (cache_hit) {
    if (active_resource_phase_ == 1 && plan_allocator_.active_phase() != 0 &&
        active_resource_session_ == req.session_id && active_resource_kv_geometry_ == req.kv_geometry)
      return true;
    plan_allocator_.invalidate();
    if (api_->set_resource_plan(bm_, cached_decode_plan_.flat.c_plan()) != 0) {
      const char* berr = api_->last_error ? api_->last_error() : "set_resource_plan failed";
      resource_plan_error_ = berr ? berr : "set_resource_plan failed";
      if (err) *err = resource_plan_error_;
      return false;
    }
    for (uint64_t k : cached_decode_plan_.host_read_keys) session_pinned_keys_.insert(k);
    active_resource_phase_ = 1;
    active_resource_session_ = req.session_id;
    active_resource_kv_geometry_ = req.kv_geometry;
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
    if (wp.keep[size_t(o.id)] == plan::Keep::host_read && !plan::pageable_host_read(wp, size_t(o.id))) {
      const uint64_t k = o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
      session_pinned_keys_.insert(k);
      host_read_keys.push_back(k);
    }
  }
  if (seed_only || active_resource_phase_ != 2) {
    cached_decode_plan_.valid = true;
    cached_decode_plan_.bm = bm_;
    cached_decode_plan_.session_id = req.session_id;
    cached_decode_plan_.kv_geometry = req.kv_geometry;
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
    active_resource_session_ = req.session_id;
    active_resource_kv_geometry_ = req.kv_geometry;
    active_prefill_res_rows_ = 0;
    active_prefill_res_layers_.clear();
  }
  return true;
}

void Engine::note_resource_phase(int phase, uint64_t session_id) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  active_resource_phase_ = phase;
  active_resource_session_ = session_id;
  active_resource_kv_geometry_.reset();
  if (phase != 0) {
    active_prefill_res_rows_ = 0;
    active_prefill_res_layers_.clear();
  }
}

bool Engine::ensure_decode_resource_plan(std::string* err, const Session* session) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!bm_ || !model_ || !flyx_backend_has_resource_plan(api_)) return true;
  if (generations() <= 1) release_unified_prefill_plans();
  const uint64_t sid = session ? session->plan_session_id() : 0;
  const auto kv_geom = session ? (unified_manifest_load_ ? session->kv_geometry() : nullptr)
                               : (unified_manifest_load_ ? load_kv_geometry_.get() : nullptr);
  const int64_t sess_cap = session ? session->capacity() : 0;
  if (session && active_resource_phase_ == 1 && plan_allocator_.active_phase() != 0 &&
      active_resource_session_ == sid && active_resource_kv_geometry_ == kv_geom) {
    return true;
  }
  if (session && owns_forced_shape(*session)) {
    const auto target = (forced_.shape.decode == DecodeLayout::stay_in_prefill && !forced_.shape.layers.empty())
                            ? std::span<const LayerShape>(forced_.shape.layers)
                            : std::span<const LayerShape>(default_resource_layers_);
    return publish_decode_resource_plan(target, err, /*seed_only=*/false, sid, kv_geom, sess_cap);
  }
  if (unified_loop_available() && !plan::use_new_planner()) {
    if (!session && plan_allocator_.active_phase() == 1) {
      active_resource_phase_ = 1;
      active_prefill_res_rows_ = 0;
      active_prefill_res_layers_.clear();
      return true;
    }
    const int64_t live_pos =
        session ? std::max<int64_t>({int64_t(session->state_pos()), int64_t(session->tokens().size()), 1}) : 0;
    const plan::WorkBatch dec_work = unified_session_work_batch(
        make_unified_work_batch(/*rows=*/1, live_pos, /*is_decode_round=*/true, sid), kv_geom.get(), sess_cap);
    const exec::LoopContext lctx = make_unified_loop_context(sid);
    interfaces::BoundModelTree load_binding;
    const interfaces::BoundModelTree* binding_ptr = nullptr;
    if (unified_manifest_load_ && kv_geom) {
      load_binding.session.session_id = sid;
      load_binding.session.pos_begin = int(live_pos);
      load_binding.session.kv_fp8 = (opt_.kv == FLYX_KV_FP8);
      load_binding.session.kv_draft = uses_kv_indexer();
      load_binding.session.speculation = (drafter_ != "none" && model_->drafters() > 0);
      load_binding.session.expert_group_size = default_expert_group_size();
      load_binding.session.kv_geometry = kv_geom;
      load_binding.session.context_cap = unified_session_context_cap(kv_geom.get(), sess_cap, opt_.max_ctx);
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
    const plan::UnifiedPlan home = unified_planner_.solve_decode_layout(hreq, dec_work.post_ctx(), /*use_cache=*/true);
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
    active_resource_session_ = sid;
    active_resource_kv_geometry_ = kv_geom;
    active_prefill_res_rows_ = 0;
    active_prefill_res_layers_.clear();
    return true;
  }
  if (active_resource_phase_ == 1 && plan_allocator_.active_phase() != 0 &&
      active_resource_session_ == sid && active_resource_kv_geometry_ == kv_geom)
    return true;
  if (active_resource_phase_ < 0 && default_resource_layers_.empty()) return true;
  return publish_decode_resource_plan(default_resource_layers_, err, /*seed_only=*/false, sid, kv_geom, sess_cap);
}

bool Engine::publish_prefill_resource_plan_for_shape(
    int width, interfaces::PrefillOrder order, int sub_rows, std::span<const LayerShape> layers, std::string* err,
    int64_t pos_begin, int request_rows, uint64_t session_id,
    std::shared_ptr<const interfaces::SessionKvGeometry> kv_geometry, int64_t session_capacity) {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (!bm_ || !model_ || !flyx_backend_has_resource_plan(api_) || width <= 0) return true;
  if (!hand_plan_ && !resource_plan_error_.empty() &&
      (active_resource_phase_ < 0 || active_resource_phase_ == 3))
    return true;
  const auto geom = kv_geometry ? std::move(kv_geometry)
                                : (unified_manifest_load_ ? load_kv_geometry_.get() : nullptr);
  const int64_t ctx_cap = std::max<int64_t>(unified_session_context_cap(geom.get(), session_capacity, opt_.max_ctx), 1);
  interfaces::ManifestRequest req;
  req.phase = interfaces::ManifestPhase::prefill;
  req.session_id = session_id;
  req.kv_geometry = geom;
  req.rows = width;
  req.pass_rows = width;
  req.pos_begin = std::max<int64_t>(pos_begin, 0);
  req.context = std::max<int64_t>(ctx_cap, req.pos_begin + width);
  req.speculation = (drafter_ != "none" && model_->drafters() > 0);
  req.kv_fp8 = (opt_.kv == FLYX_KV_FP8);
  req.kv_draft = uses_kv_indexer();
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
                         cached_prefill_plan_.session_id == req.session_id &&
                         cached_prefill_plan_.kv_geometry == req.kv_geometry &&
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
    if (active_resource_phase_ == 0 && active_resource_session_ == req.session_id &&
        active_resource_kv_geometry_ == req.kv_geometry && active_prefill_res_rows_ == width &&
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
    active_resource_session_ = req.session_id;
    active_resource_kv_geometry_ = req.kv_geometry;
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
    // decode-default set merged with decode layout's host_read keys at seed_session_keys) and decode_off_gpu_keys_,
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
  cached_prefill_plan_.session_id = req.session_id;
  cached_prefill_plan_.kv_geometry = req.kv_geometry;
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
  active_resource_session_ = req.session_id;
  active_resource_kv_geometry_ = req.kv_geometry;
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
  const uint64_t sid = s.plan_session_id();
  const auto kv_geom = unified_manifest_load_ ? (s.kv_geometry() ? s.kv_geometry() : load_kv_geometry_.get()) : nullptr;
  const bool req_rows_ok =
      !hand_plan_ || request_rows <= 0 || request_rows == hand_plan_->shape.rows ||
      hand_plan_->shape.pass_rows <= 0 || hand_plan_->shape.pass_rows >= hand_plan_->shape.rows;
  // No active-binding fast path for a manual plan: the binding was priced under earlier facts and budgets, so
  // every manual pass goes through publish_prefill_resource_plan_for_shape's re-projection and live-budget check.
  if (!hand_plan_ && active_resource_phase_ == 0 && active_resource_session_ == sid &&
      active_resource_kv_geometry_ == kv_geom && active_prefill_res_rows_ == rows &&
      (active_prefill_pos_invariant_ || active_prefill_res_pos_ == pos0) &&
      active_prefill_res_order_ == order && active_prefill_res_sub_ == sub_rows && req_rows_ok &&
      (hand_plan_ || layer_shapes_equal(target, active_prefill_res_layers_))) {
    return true;
  }
  return publish_prefill_resource_plan_for_shape(rows, order, sub_rows, layers, err, pos0, request_rows, sid, kv_geom,
                                                 s.capacity());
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
  // Live arenas already reduce free memory. Charge only outstanding fixed arenas here.
  // The walk prices the current session's pages and kv_pool_usage covers its peers.
  exec::PendingSessions pending;
  if (api_->seq_size) {
    const exec::SessionCounts counts = session_counts();
    exec::CommittedSessionBills bills = committed_session_bills();
    if (!bills.known) {
      // No loaded sessions' layout (or none sized yet while admission holds session_mu_): the budget's layout, or one
      // of the options', sized now and not kept.
      flyx_seq_layout sl = budget_.layout;
      if (sl.max_ctx <= 0) sl = kv_config_.layout(std::max<int32_t>({opt_.max_ctx, shape.rows, 1}));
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
  in.live_paged_pinned_bytes = mi.paged_pinned;
  in.live_paged_host_bytes = mi.paged_pinned + mi.paged_pageable;

  in.pending_unpaged_session_device_bytes = pending.device;
  in.pending_session_pinned_host_bytes = pending.pinned;
  // The pinned part comes off the RAM in compute_prefill_budgets; the rest of the sessions' host bytes (pageable) is
  // RAM too, taken off the RAM pool below: their host bytes once, never pinned and host both.
  const uint64_t pending_pageable_host = pending.host > pending.pinned ? pending.host - pending.pinned : 0;
  // On WDDM / paged GPU memory, always keep steady headroom whatever the sessions: once a session opens,
  // its unpaged device allocation is already subtracted from mi.free, so dropping the WDDM pad lets post-prefill
  // decode layout expand into the DXGI local-segment cliff (causing silent WDDM page-out thrashing and OOM on the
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
    const std::string lm = interfaces::backend_opt_get(opt_.backend_options, "prefill_layer_major");
    const bool perm_is_layer_major = !lm.empty() && lm != "0";
    const bool fits_perm =
        ord == interfaces::PrefillOrder::pass_by_pass && !perm_is_layer_major && pass_rows <= prefill_chunk_ &&
        plans_.prefill != nullptr;
    const int eff_sub_rows =
        (ord == interfaces::PrefillOrder::layer_by_layer && sub_rows > 0 && sub_rows < pass_rows) ? sub_rows : 0;
    const std::tuple<int, int, int> plan_key{pass_rows, int(ord), eff_sub_rows};
    const bool already_lowered =
        fits_perm || (unified_prefill_plans_.find(plan_key) != unified_prefill_plans_.end());
    if (already_lowered) {
      // The carried workspace for this exact prefill shape is already live in VRAM (already deducted from mi.free);
      // do not subtract its quote a second time on subsequent passes of a multi-pass prefill.
      in.pending_prefill_carried_device_bytes = 0;
    } else {
      // Lowering a new temporary prefill plan releases any previously cached temporary plan first.
      const uint64_t prev_ws = unified_prefill_plans_.empty() ? 0 : unified_prefill_plan_ws_bytes_;
      in.pending_prefill_carried_device_bytes = ws_bytes > prev_ws ? (ws_bytes - prev_ws) : 0;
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
  }

  if (api_->host_pinned) {
    uint64_t usage = 0, cap = 0;
    if (api_->host_pinned(&usage, &cap) == 0) {
      in.pinned_usage_bytes = usage;
      in.pinned_cap_bytes = cap;
    }
  }
  in.ram_available_bytes = os::system_memory().available;
  // Only a backend performing legacy weight migration can release those three allocations.
  if (api_->legacy_migratable_host_bytes) {
    in.reclaimable_device_bytes = mi.reclaimable_device;
    in.reclaimable_pinned_bytes = mi.reclaimable_pinned;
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
    if (api_->legacy_migratable_host_bytes) take(&in.legacy_freed_host_bytes, 0);
    take(&in.live_paged_host_bytes, 0);
  }
  *out = plan::compute_prefill_budgets(in);
  out->pinned_bytes = plan::pinned_budget_limit(out->pinned_bytes, explicit_pinned_mb(opt_));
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
  unified_prefill_plan_ws_bytes_ = 0;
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
    const bool exact = (o.kind == interfaces::ObjectKind::drafter_weights);
    if (it != backend_weight_bytes_by_key_.end() &&
        (exact ? (it->second > 0 && it->second != o.bytes) : (it->second > o.bytes))) {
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
      if (nb == ob) continue;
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

bool Engine::record_backend_object_bytes(const plan::FlatResourcePlan& flat,
                                         const std::vector<uint64_t>& actual_bytes) {
  bool changed = false;
  const size_t n = std::min(flat.objects.size(), actual_bytes.size());
  for (size_t i = 0; i < n; ++i) {
    const auto& fo = flat.objects[i];
    if (actual_bytes[i] == 0) continue;
    const bool exact = (fo.kind == FLYX_RES_OBJ_DRAFTER_WEIGHTS);
    if (!exact && actual_bytes[i] <= fo.bytes) continue;
    if (exact && actual_bytes[i] == fo.bytes) continue;
    const uint64_t k = fo.key;
    if (k == 0) continue;
    uint64_t& slot = backend_weight_bytes_by_key_[k];
    if (exact || actual_bytes[i] > slot) {
      if (slot != actual_bytes[i]) changed = true;
      slot = actual_bytes[i];
    }
  }
  return changed;
}

bool Engine::unified_loop_available() const {
  return bm_ && model_ && flyx_backend_has_resource_plan(api_) && unified_manifest_ready_ && hardware_speeds_.valid();
}

exec::LoopContext Engine::make_unified_loop_context(uint64_t session_id, int64_t prefill_end) {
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
  // Live memory adds the entire reusable pool back. Keep other sessions' mapped pages
  // out of that credit, including while a prefill is split into independently priced passes.
  const auto available = [this, session_id](plan::PrefillBudgets b, int64_t end) {
    if (!session_id || !api_->kv_pool_usage) return b;
    flyx_kv_pool_usage usage{};
    if (api_->kv_pool_usage(bm_, session_id, end, &usage) != 0)
      return plan::PrefillBudgets{1, 1, 1};
    // Zero is the solver's unlimited sentinel. An exhausted pool must still constrain a solve.
    auto deduct = [](uint64_t& room, uint64_t used) {
      if (room) room = room > used ? room - used : 1;
    };
    deduct(b.device_bytes, usage.other_device);
    deduct(b.device_bytes, std::max(usage.demand_live, usage.demand_target));
    deduct(b.pinned_bytes, usage.other_pinned);
    deduct(b.ram_bytes, usage.other_pinned);
    deduct(b.ram_bytes, usage.other_pageable);
    return b;
  };
  ctx.snapshot_state = [this, snapshot_max_prefill_rows, available](const plan::WorkBatch& work) -> plan::RuntimeStateSnapshot {
    plan::RuntimeStateSnapshot st;
    st.active_classes_mask = resource_active_classes_mask_;
    st.vmm_cost = resource_vmm_cost_;
    st.max_prefill_rows = snapshot_max_prefill_rows;
    st.pageable_weights_only = explicit_pinned_mb(opt_) == 0;
    st.min_shape_rows = 512;
    st.allow_layer_by_layer = (api_ && api_->prefill_workspace != nullptr);
    st.include_lent_in_arena = true;
    st.session_resident_keys = session_resident_keys_;
    if (resource_vmm_cost_ && resource_vmm_cost_->granule_bytes > 0) {
      st.held_granule_bytes = resource_vmm_cost_->granule_bytes;
    }
    if (steady_decode_budgets_) {
      // Always provide the load-time steady decode budget for decode layout so wide prefill solves decode layout against the exact
      // decode budget (instant decode_layout_cache hit + exact transition cost) and steady decode never flaps on WDDM jitter.
      st.decode_budgets = available(*steady_decode_budgets_, work.decode_demand_end(work.post_ctx()));
      if (api_->kv_pool_usage)
        debit_extra_arenas(*st.decode_budgets, full_session_.size, ledger_.reservations("session"),
                           committed_sessions_.load(std::memory_order_acquire));
    }
    if (work.is_decode_round && steady_decode_budgets_) {
      st.budgets = *st.decode_budgets;
    } else {
      plan::HandPlanShape sh;
      sh.rows = work.is_decode_round ? 0 : std::max(work.rows, 1);
      sh.pass_rows = sh.rows;
      plan::PrefillBudgets b;
      if (prefill_budgets(sh, &b, nullptr)) st.budgets = available(b, work.post_ctx());
    }
    return st;
  };
  ctx.budget_for_shape = [this, available, prefill_end](const plan::HandPlanShape& sh) -> std::optional<plan::PrefillBudgets> {
    plan::PrefillBudgets b;
    if (prefill_budgets(sh, &b, nullptr)) return available(b, prefill_end);
    return std::nullopt;
  };
  ctx.build_manifest = [this](const interfaces::ManifestRequest& mr) { return build_adjusted_manifest(mr); };
  return ctx;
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
  if (hand_plan_) return hand_plan_->expert_group_size > 0 ? hand_plan_->expert_group_size : 8;
  if (!opt_.resource_plan_file.empty()) return 8;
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
  wb.kv_draft = uses_kv_indexer();
  wb.force_kv_indexed = kv_config_.force_indexed();
  wb.kv_indexer = kv_config_.indexer;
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
    unified_prefill_plan_ws_bytes_ = 0;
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
  unified_prefill_plan_ws_bytes_ = 0;
  if ((api_->prefill_carried_workspace || api_->prefill_workspace) && model_) {
    if (shape_nodes_.empty()) shape_nodes_ = model_->prefill_program();
    flyx_program prog{};
    prog.phase = FLYX_PHASE_PREFILL;
    prog.nodes = shape_nodes_.data();
    prog.n_nodes = uint32_t(shape_nodes_.size());
    prog.max_rows = width;
    prog.temporary = 1;
    prog.order = order == interfaces::PrefillOrder::layer_by_layer ? FLYX_PROGRAM_ORDER_LAYER_BY_LAYER
                                                                   : FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    prog.sub_rows = sub_rows > 0 ? sub_rows : (order == interfaces::PrefillOrder::layer_by_layer ? width : 0);
    uint64_t ws_q = 0, cpr = 0;
    const auto qfn = api_->prefill_carried_workspace ? api_->prefill_carried_workspace : api_->prefill_workspace;
    if (qfn(bm_, &prog, &ws_q, &cpr) == 0) unified_prefill_plan_ws_bytes_ = ws_q;
  }
  return lowered;
}

void Engine::release_unified_prefill_plans() {
  std::lock_guard<std::recursive_mutex> rlock(resource_plan_mu_);
  if (unified_prefill_plans_.empty()) return;
  if (api_) {
    for (auto& [k, p] : unified_prefill_plans_) {
      if (p) api_->plan_free(p);
    }
  }
  unified_prefill_plans_.clear();
  unified_prefill_plan_ws_bytes_ = 0;
}

}  // namespace flyx
