// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A publish's dense, embedding, head and drafter objects: where their blocks read them, and the MLPs the CPU computes.
#include "backends/cuda/loader/weight_layout.h"
#include "backends/cuda/runtime/paged/weight_publish.h"

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <variant>

namespace flyx::cuda::paged {

namespace {

// Where the plan's kernels find an object: its place on the device, or its pinned host copy.  One that is neither kept
// nor streamed nor read in place is unused in this phase (a decode-only drafter part during prefill or load).
uint8_t* dense_base(const WeightPublish& pub, const DenseObject& obj, const ObjectRecord& rec, bool resident,
                    bool streamed, bool host_gpu_accessible) {
  if (resident) return pub.tbl.current_device_base_ptr(obj.tid);
  if (streamed) return rec.fixed_device_ptr();
  if (host_gpu_accessible) return rec.host_ptr();
  if (!pub.st.from_test && pub.has_steps && pub.rt.is_host_read_object(obj.tid))
    throw std::logic_error("paged bind_weights: host_read " + rec.name + " is not in GPU-accessible pinned memory");
  return rec.fixed_device_ptr();
}

template <class B>
B* block_as(flyx_bmodel* m, int index) {
  return index >= 0 && size_t(index) < m->blocks.size() ? std::get_if<B>(&m->blocks[size_t(index)]) : nullptr;
}

bool plan_gives_cpu(const WeightPublish& pub, const DenseObject& obj, const ObjectRecord& rec) {
  return pub.decode() && rec.compute_target == FLYX_RES_COMPUTE_CPU && obj.kind == ObjectClass::dense_weights &&
         obj.layer_index >= 0 && !pub.st.from_test;
}

void take_cpu_mlp(WeightPublish& pub, int layer, MlpBlock& mlp, CpuMlps& out) {
  std::unique_ptr<DenseCpuMlpRuntime>& cpu = pub.st.dense_cpu_mlp;
  const auto& opt = pub.m->opt;
  if (!cpu) cpu = std::make_unique<DenseCpuMlpRuntime>();
  cpu->ensure_ready(dense_cpu_mlp_threads(opt), opt.expert_cpu_spin_us, opt.expert_simd, FLYX_MAX_ROWS, mlp.hidden,
                    mlp.inter);
  out.layers.emplace_back(layer, &mlp);
  mlp.paged_cpu_mlp = true;
  mlp.paged_cpu_mlp_layer = layer;
}

void leave_cpu_mlp(WeightPublish& pub, int layer, MlpBlock& mlp) {
  if (mlp.paged_cpu_mlp) {
    mlp.paged_cpu_mlp = false;
    mlp.paged_cpu_mlp_layer = -1;
    pub.pointers_changed = true;
  }
  if (pub.decode() && pub.st.dense_cpu_mlp && layer >= 0) pub.st.dense_cpu_mlp->release_layer(layer);
}

// Gives the object's MLPs to the CPU where the plan asks and the CPU's kernel takes them, and to the GPU otherwise.
void bind_cpu_mlps(WeightPublish& pub, DenseObject& obj, bool wanted, CpuMlps& out) {
  const auto& kernels = pub.m->opt.kernels;
  bool bound = false;
  for (int blk : obj.blocks) {
    MlpBlock* const mlp = block_as<MlpBlock>(pub.m, blk);
    if (!mlp) continue;
    if (wanted && dense_mlp_cpu_fit(*mlp, kernels.moe_situ == kSituExact, kernels.act_group, kernels.act_fp4)) {
      take_cpu_mlp(pub, obj.layer_index, *mlp, out);
      bound = true;
    } else {
      leave_cpu_mlp(pub, obj.layer_index, *mlp);
    }
  }
  if (bound) ++out.objects;
  pub.set(obj.currently_cpu_mlp, bound);
}

}  // namespace

CpuMlps bind_dense_weights(WeightPublish& pub, ResidentWeights& residents) {
  PagedWeightsState& st = pub.st;
  CpuMlps cpu;
  for (DenseObject& obj : st.dense_objs) {
    const ObjectRecord& rec = pub.tbl.get(obj.tid);
    const bool host_gpu_accessible = dense_gpu_accessible(obj, rec, st.from_test);
    const bool resident = residents.populate(obj.tid, dense_host_ptr(rec, st.from_test), host_gpu_accessible);
    const bool streamed = pub.streamed(obj.tid);
    obj.baseline_base = dense_base(pub, obj, rec, resident, streamed, host_gpu_accessible);
    obj.currently_resident = resident;
    if (bind_dense_object(obj, obj.baseline_base)) pub.pointers_changed = true;
    // DFlash2's selector codebooks: whether the block's drafts read them in host memory (DFlashBlock::sel_host),
    // where its walk keeps the step kernel.
    if (obj.dflash2_codebooks) {
      for (int blk : obj.blocks)
        if (auto* df = block_as<DFlashBlock>(pub.m, blk)) df->sel_host = !resident && !streamed;
    }
    bind_cpu_mlps(pub, obj, !resident && !streamed && plan_gives_cpu(pub, obj, rec), cpu);
  }
  pub.m->paged_any_cpu_dense_decode = pub.decode() && !cpu.layers.empty();
  if (pub.decode() && cpu.layers.empty() && st.dense_cpu_mlp) st.dense_cpu_mlp->release_all();
  return cpu;
}

// A repack costs ~17 ms a layer: with every copy queued before, the copy engines run beside the repacks rather than
// after them.
void lay_out_cpu_mlps(WeightPublish& pub, const CpuMlps& mlps) {
  DenseCpuMlpRuntime* const cpu = pub.st.dense_cpu_mlp.get();
  if (!mlps.layers.empty()) {
    // The queued copies go to the device first: WDDM holds queued work until something flushes it.
    const cudaError_t q = cudaStreamQuery(pub.lanes.stream(FenceStream::kH2DCritical));
    if (q != cudaSuccess && q != cudaErrorNotReady) CK(q);
    for (const auto& [layer, mlp] : mlps.layers) cpu->sync_layer(layer, *mlp);
  }
  if (!pub.m->verbose || mlps.layers.empty() || !cpu) return;
  char weights[48] = "weights read in place";
  if (const size_t repacked = cpu->repacked_bytes())
    std::snprintf(weights, sizeof(weights), "%.1f MiB repacked panels", double(repacked) / double(1 << 20));
  std::fprintf(stderr, "flyx-cuda: dense CPU Q4_K MLP active: %d layers, %d workers (%s), %s\n", mlps.objects,
               cpu->worker_threads(), q4k_panel_isa_name(cpu->isa()), weights);
}

}  // namespace flyx::cuda::paged
