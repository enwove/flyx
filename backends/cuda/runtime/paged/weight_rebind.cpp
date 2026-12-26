// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include "backends/cuda/kernels/attn_res_paged.h"
#include "backends/cuda/runtime/cuda_alloc.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace flyx::cuda::paged {

namespace {

// Upload a new expert-group base pointer table into el.dev_bases on `stream` via a 1-block compute kernel (constant-
// memory parameters), avoiding any H2D Copy Engine DMA on compute_stream that would serialize compute behind
// concurrent weight pulls or tail decode preload copies.
void upload_expert_bases_async(ExpertLayer& el, const std::vector<const uint8_t*>& bases, cudaStream_t stream) {
  const int n_groups = int(el.groups.size());
  if (n_groups <= 0 || !el.dev_bases) return;
  write_paged_ptr_table(el.dev_bases, bases.data(), n_groups, stream);
}

void apply_expert_bases(flyx_bmodel* m, ExpertLayer& el, const std::vector<const uint8_t*>& bases,
                        cudaStream_t stream) {
  const int n_groups = int(el.groups.size());
  for (int blk : el.moe_blocks) {
    auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
    for (int gi = 0; gi < n_groups && gi < int(moe.paged_groups.size()); ++gi) {
      const auto& ge = el.groups[size_t(gi)];
      auto& pg = moe.paged_groups[size_t(gi)];
      uint8_t* base = const_cast<uint8_t*>(bases[size_t(gi)]);
      bind_paged_group_mats(pg, ge.layout, base, ge.count);
    }
    bind_paged_layer_mats(moe, el.n_experts);
  }
  upload_expert_bases_async(el, bases, stream);
  el.last_bases = bases;
}

uint8_t* resolve_step_weight_base(const PagedRuntime& rt, const ObjectTable& tbl, int tid, size_t packed_bytes,
                                  bool host_gpu_accessible) {
  const auto& rec = tbl.get(tid);
  if (rec.is_arena_bound()) {
    return tbl.current_device_ptr(tid, 0, packed_bytes);
  }
  if (is_object_resident(rt, tid) || rec.mapped_bytes > 0) {
    return tbl.current_device_base_ptr(tid);
  }
  return host_gpu_accessible ? rec.host_ptr() : rec.fixed_device_ptr();
}

void rebind_dense_obj(DenseObject& obj, const PagedRuntime& rt, const ObjectTable& tbl, bool from_test) {
  const auto& rec = tbl.get(obj.tid);
  const bool gpu_acc = from_test ? obj.test_gpu_accessible : rec.is_host_gpu_accessible();
  uint8_t* target = resolve_step_weight_base(rt, tbl, obj.tid, obj.packed_bytes, gpu_acc);
  if (target != obj.last_bound_base) {
    for (const auto& fix : obj.fixups) fix.set(target + fix.offset);
    obj.last_bound_base = target;
  }
}

// A weight object read outside its own step through the pointers its fixups set: rebound for the step as its own step
// binds it, and refused unless the GPU can read it there (resident or mapped on the device, bound in the step's
// streaming arena, or in GPU-readable pinned host memory).  Anything else would leave those pointers on the object's
// unmapped fixed VA (or pageable host memory) while the step's kernels read them.
void bind_for_reader(DenseObject& obj, const PagedRuntime& rt, const ObjectTable& tbl, bool from_test, const char* what,
                     const char* reader) {
  rebind_dense_obj(obj, rt, tbl, from_test);
  const auto& rec = tbl.get(obj.tid);
  const bool gpu_acc = from_test ? obj.test_gpu_accessible : rec.is_host_gpu_accessible();
  const bool readable = rec.is_arena_bound() || is_object_resident(rt, obj.tid) ||
                        rec.mapped_bytes >= obj.packed_bytes || (gpu_acc && rec.host_ptr() != nullptr);
  if (!readable) {
    throw std::logic_error("paged weights: " + std::string(reader) + " reads " + what + " '" + rec.name +
                           "' at a step where the plan neither holds it on the device nor in GPU-readable pinned "
                           "host memory");
  }
}

// A moved kept embedding (PagedWeightsState::embed_kept) read outside the embed step: by a tied head at the head step,
// by a drafter at its context or round.
void bind_embed_for_reader(PagedWeightsState& wst, const PagedRuntime& rt, const ObjectTable& tbl,
                           const char* reader) {
  if (wst.embed_obj_idx < 0) return;
  bind_for_reader(wst.dense_objs[size_t(wst.embed_obj_idx)], rt, tbl, wst.from_test, "the kept embedding", reader);
}

}  // namespace

void rebind_step_weight_pointers(flyx_bmodel* m, int step_kind, int physical_layer, cudaStream_t st) {
  if (!has_paged_weights(m) || !m->paged) return;
  const PagedRuntime& rt = *m->paged;
  if (rt.weights_settled()) return;  // no step moves one: every pointer is at its decode slot
  const ObjectTable& tbl = rt.objects();
  PagedWeightsState& wst = *m->paged_weights;

  if (step_kind == FLYX_RES_STEP_EMBED) {
    if (wst.embed_obj_idx >= 0) rebind_dense_obj(wst.dense_objs[size_t(wst.embed_obj_idx)], rt, tbl, wst.from_test);
    return;
  }
  if (step_kind == FLYX_RES_STEP_HEAD) {
    if (wst.head_obj_idx >= 0) rebind_dense_obj(wst.dense_objs[size_t(wst.head_obj_idx)], rt, tbl, wst.from_test);
    if (wst.embed_kept && wst.embed_tied_heads > 0) bind_embed_for_reader(wst, rt, tbl, "a head tied to it");
    return;
  }
  // A layer's expert groups' bases where the step's plan holds them.
  const auto rebind_experts = [&](int layer) {
    const auto eit = wst.phys_to_expert.find(layer);
    if (eit == wst.phys_to_expert.end()) return;
    ExpertLayer& el = wst.expert_layers[eit->second];
    const int n_groups = int(el.groups.size());
    std::vector<const uint8_t*> cur_bases(size_t(n_groups), nullptr);
    for (int gi = 0; gi < n_groups; ++gi) {
      const auto& ge = el.groups[size_t(gi)];
      cur_bases[size_t(gi)] = resolve_step_weight_base(rt, tbl, ge.tid, ge.packed_bytes, ge.gpu_accessible);
    }
    if (cur_bases != el.last_bases) {
      if (!st) {
        throw std::invalid_argument(
            "paged rebind_step_weight_pointers: null compute stream for expert dev_bases upload");
      }
      apply_expert_bases(m, el, cur_bases, st);
    }
  };
  if (step_kind == FLYX_RES_STEP_DRAFTER_CONTEXT || step_kind == FLYX_RES_STEP_DRAFTER_ROUND) {
    for (int idx : wst.drafter_obj_idx) rebind_dense_obj(wst.dense_objs[size_t(idx)], rt, tbl, wst.from_test);
    // The drafter's own routed experts, which its round alone reads.
    if (step_kind == FLYX_RES_STEP_DRAFTER_ROUND && wst.drafter_expert_layer >= 0)
      rebind_experts(wst.drafter_expert_layer);
    const bool context = step_kind == FLYX_RES_STEP_DRAFTER_CONTEXT;
    if (wst.embed_kept && (context ? wst.embed_drafters.context : wst.embed_drafters.rounds))
      bind_embed_for_reader(wst, rt, tbl, context ? "a drafter's context" : "a drafter's round");
    // The head's norm, which the context's rows take (kv_shared_mtp_context, mtp_context), and the head's HC READ where
    // it leads the step (regions/step_spans.h): the plan holds the head for this step where it fits, which is not where
    // the head step or the decode layout last bound it.
    if (context && wst.head_read_by_context && wst.head_obj_idx >= 0)
      bind_for_reader(wst.dense_objs[size_t(wst.head_obj_idx)], rt, tbl, wst.from_test, "the head",
                      "a drafter's context");
    return;
  }
  if (step_kind != FLYX_RES_STEP_LAYER || physical_layer < 0) return;

  if (auto dit = wst.phys_to_dense.find(physical_layer); dit != wst.phys_to_dense.end()) {
    rebind_dense_obj(wst.dense_objs[dit->second], rt, tbl, wst.from_test);
  }
  rebind_experts(physical_layer);
}

void restore_fixed_weight_pointers(flyx_bmodel* m, cudaStream_t st) {
  if (!has_paged_weights(m)) return;
  PagedWeightsState& wst = *m->paged_weights;
  for (auto& obj : wst.dense_objs) {
    if (obj.baseline_base && obj.last_bound_base != obj.baseline_base) {
      for (const auto& fix : obj.fixups) fix.set(obj.baseline_base + fix.offset);
      obj.last_bound_base = obj.baseline_base;
    }
  }
  for (auto& el : wst.expert_layers) {
    if (el.baseline_bases.empty() || el.last_bases == el.baseline_bases) continue;
    if (st) {
      apply_expert_bases(m, el, el.baseline_bases, st);
    } else {
      // No caller stream: the table write goes on the runtime's critical lane.
      (void)m->paged->lanes().h2d([&](cudaStream_t lane) { apply_expert_bases(m, el, el.baseline_bases, lane); });
    }
  }
}

void install_paged_weight_bindings_for_test(flyx_bmodel* m,
                                            const std::vector<PagedDenseTestBinding>& dense_descs,
                                            const std::vector<PagedExpertLayerTestBinding>& expert_descs) {
  if (!m || !m->paged) throw std::invalid_argument("install_paged_weight_bindings_for_test: null model or paged");
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();
  m->paged_weights.reset(new PagedWeightsState());
  PagedWeightsState& st = *m->paged_weights;
  st.from_test = true;
  CK(cudaGetDevice(&st.device));
  TransferLanes& lanes = m->paged->lanes();
  st.copy_lanes = &lanes;

  for (const auto& d : dense_descs) {
    DenseObject obj;
    obj.tid = d.tid;
    obj.kind = static_cast<ObjectClass>(d.kind);
    obj.layer_index = d.layer_index;
    obj.packed_bytes = d.packed_bytes;
    obj.test_gpu_accessible = d.gpu_accessible;
    if (d.dflash2_block >= 0) {
      obj.dflash2_codebooks = true;
      obj.blocks = {d.dflash2_block};
    }
    if (d.target_ptr) {
      uint8_t** slot = d.target_ptr;
      obj.fixups.push_back({d.fixup_offset, [slot](uint8_t* p) { *slot = p; }});
    }
    const auto& rec = tbl.get(d.tid);
    const bool resident = is_object_resident(rt, d.tid);
    obj.currently_resident = resident;
    obj.baseline_base = rec.fixed_device_ptr();
    obj.last_bound_base = obj.baseline_base;
    for (const auto& fix : obj.fixups) fix.set(obj.baseline_base + fix.offset);
    const size_t idx = st.dense_objs.size();
    if (obj.kind == ObjectClass::embed_weights) st.embed_obj_idx = int(idx);
    else if (obj.kind == ObjectClass::head_weights) st.head_obj_idx = int(idx);
    else if (obj.kind == ObjectClass::drafter_weights) st.drafter_obj_idx.push_back(int(idx));
    else if (obj.kind == ObjectClass::dense_weights && obj.layer_index >= 0) st.phys_to_dense[obj.layer_index] = idx;
    st.dense_objs.push_back(std::move(obj));
  }
  st.head_read_by_context = st.head_obj_idx >= 0 && drafter_context_reads_head(m);

  for (const auto& ed : expert_descs) {
    ExpertLayer el;
    el.physical_layer = ed.physical_layer;
    if (ed.moe_block_index >= 0) el.moe_blocks.push_back(ed.moe_block_index);
    const int n_groups = int(ed.group_tids.size());
    el.groups.resize(size_t(n_groups));
    int total_e = 0;
    for (int gi = 0; gi < n_groups; ++gi) {
      auto& ge = el.groups[size_t(gi)];
      ge.tid = ed.group_tids[size_t(gi)];
      ge.part = gi;
      ge.gpu_accessible = ed.gpu_accessible;
      ge.first_expert = ed.group_first_expert[size_t(gi)];
      ge.count = ed.group_counts[size_t(gi)];
      ge.packed_bytes = ed.group_packed_bytes[size_t(gi)];
      ge.slab_bytes = ge.packed_bytes;
      ge.layout.gu_template.q = reinterpret_cast<uint8_t*>(1);  // legacy template binds its q plane
      ge.layout.dn_template.q = reinterpret_cast<uint8_t*>(1);
      ge.layout.gu_data_off = 0;
      ge.layout.dn_data_off = ge.packed_bytes / 2;
      if (ed.separate_up) {
        ge.layout.separate = true;
        ge.layout.up_template.q = reinterpret_cast<uint8_t*>(1);
        ge.layout.up_data_off = ge.packed_bytes / 4;
      }
      total_e += ge.count;
    }
    el.n_experts = total_e;
    el.group_experts = n_groups > 0 ? el.groups[0].count : 0;

    CK(cuda_alloc_device(reinterpret_cast<void**>(&el.dev_bases), size_t(n_groups) * sizeof(const uint8_t*)));
    el.baseline_bases.resize(size_t(n_groups), nullptr);
    for (int gi = 0; gi < n_groups; ++gi) {
      el.baseline_bases[size_t(gi)] = tbl.get(el.groups[size_t(gi)].tid).fixed_device_ptr();
    }
    if (ed.moe_block_index >= 0) {
      auto& moe = std::get<MoeBlock>(m->blocks[size_t(ed.moe_block_index)]);
      moe.paged_group_bases_dev = el.dev_bases;
      moe.paged_groups.resize(size_t(n_groups));
      for (int gi = 0; gi < n_groups; ++gi) {
        moe.paged_groups[size_t(gi)].first_expert = el.groups[size_t(gi)].first_expert;
        moe.paged_groups[size_t(gi)].count = el.groups[size_t(gi)].count;
      }
    }
    (void)lanes.h2d([&](cudaStream_t lane) { apply_expert_bases(m, el, el.baseline_bases, lane); });
    lanes.sync(FenceStream::kH2DCritical);
    st.phys_to_expert[el.physical_layer] = st.expert_layers.size();
    st.expert_layers.push_back(std::move(el));
  }
  st.migrated = true;
  m->pinned_weight_bytes.store(tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
}

}  // namespace flyx::cuda::paged
