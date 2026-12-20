// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/offload/expert_store.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace flyx::cuda::paged {

int cold_cpu_mat_dtype(const ExpertMat& mat, ExpertMatPlanes planes, int rounds) {
  if (planes.blk_data) return mat.blk.q8 ? mat.blk.dtype : 0;
  if (planes.q && planes.s)
    return rounds == kNvfp4RoundsQ8 ? FLYX_DT_GGML_NVFP4 : rounds == kNvfp4RoundsVec ? FLYX_DT_NVFP4 : 0;
  return 0;
}

namespace {
void sync_hybrid_planes_quiesced(PagedWeightsState& st, const ObjectTable& tbl) {
  auto* pool = st.workers();
  if (!pool) return;
  pool->clear_planes();
  tbl.for_each_readable_expert_host_run([&](const uint8_t* base, size_t bytes) {
    if (base && bytes > 0) pool->register_readable_slab(base, bytes);
  });
  if (st.from_test || !st.owner_model) {
    pool->clear_q4k_panels();
    return;
  }
  const flyx_bmodel* m = st.owner_model;
  // Prefill (phase 0) runs on GPU without CPU cold experts; keep decode Q4_K panels whose host slabs stay readable
  // so returning to decode (phase 1) reuses them with zero repacking latency.
  if (m->paged && m->paged->plan_phase() == 0u) {
    pool->prune_unreadable_q4k_panels();
    return;
  }
  const auto sync_t0 = std::chrono::steady_clock::now();
  const size_t prev_count = pool->panel_count();
  const size_t prev_bytes = pool->panel_bytes();
  const int rounds = nvfp4_rounds_of(m->opt.kernels);
  std::vector<HybridPool::Q4KPanelDesc> descs;
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const ExpertLayer& el = st.expert_layers[li];
    if (el.moe_blocks.empty() || el.group_experts <= 0) continue;
    const auto& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
    const PagedGroupLayout& lo = el.layout;
    const auto gu_p = lo.described ? lo.gu_planes : ExpertMatPlanes::of(lo.gu_template);
    const auto dn_p = lo.described ? lo.dn_planes : ExpertMatPlanes::of(lo.dn_template);
    const int gu_dt = cold_cpu_mat_dtype(lo.gu_template, gu_p, rounds);
    const int dn_dt = cold_cpu_mat_dtype(lo.dn_template, dn_p, rounds);
    int up_dt = 0;
    if (moe.separate_gate_up && lo.separate) {
      const auto up_p = lo.described ? lo.up_planes : ExpertMatPlanes::of(lo.up_template);
      up_dt = cold_cpu_mat_dtype(lo.up_template, up_p, rounds);
    }
    const bool want_gu = (gu_dt == FLYX_DT_GGML_Q4_K && moe.hidden > 0 && (moe.hidden % 256) == 0);
    const bool want_up = (up_dt == FLYX_DT_GGML_Q4_K && moe.hidden > 0 && (moe.hidden % 256) == 0);
    const bool want_dn = (dn_dt == FLYX_DT_GGML_Q4_K && moe.inter > 0 && (moe.inter % 256) == 0);
    if (!want_gu && !want_up && !want_dn) continue;

    const int gu_rows = lo.gu_template.N;
    const int up_rows = lo.up_template.N;
    const int dn_rows = lo.dn_template.N;
    const size_t gu_p_row = cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, moe.hidden);
    const size_t gu_s_row = cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, moe.hidden);
    const size_t dn_p_row = cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, moe.inter);
    const size_t dn_s_row = cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, moe.inter);

    auto make_tag = [](int tid, int in_g, uint64_t proj) -> uint64_t {
      return (uint64_t(uint32_t(tid)) << 32) | (uint64_t(uint32_t(in_g)) << 2) | (proj & 3ull);
    };

    for (const ExpertGroupEntry& ge : el.groups) {
      if (ge.tid < 0 || size_t(ge.tid) >= tbl.size()) continue;
      if (m->paged && is_object_resident(*m->paged, ge.tid)) continue;
      const ObjectRecord& rec = tbl.get(ge.tid);
      if (!rec.active || rec.compute_target != FLYX_RES_COMPUTE_CPU || !rec.has_host_backing() ||
          !rec.has_host_copy() || !rec.is_host_gpu_accessible())
        continue;
      const uint8_t* base = rec.host_ptr();
      if (!base) continue;
      for (int in_g = 0; in_g < ge.count; ++in_g) {
        if (want_gu && gu_rows > 0) {
          const uint8_t* p = base + lo.gu_data_off + size_t(in_g) * lo.gu_data_stride;
          const uint8_t* s = base + lo.gu_scales_off + size_t(in_g) * lo.gu_scales_stride;
          if (pool->readable(p, size_t(gu_rows) * gu_p_row) && pool->readable(s, size_t(gu_rows) * gu_s_row)) {
            descs.push_back({p, s, gu_p_row, gu_s_row, gu_rows, moe.hidden, make_tag(ge.tid, in_g, 0)});
          }
        }
        if (want_up && up_rows > 0) {
          const uint8_t* p = base + lo.up_data_off + size_t(in_g) * lo.up_data_stride;
          const uint8_t* s = base + lo.up_scales_off + size_t(in_g) * lo.up_scales_stride;
          if (pool->readable(p, size_t(up_rows) * gu_p_row) && pool->readable(s, size_t(up_rows) * gu_s_row)) {
            descs.push_back({p, s, gu_p_row, gu_s_row, up_rows, moe.hidden, make_tag(ge.tid, in_g, 1)});
          }
        }
        if (want_dn && dn_rows > 0) {
          const uint8_t* p = base + lo.dn_data_off + size_t(in_g) * lo.dn_data_stride;
          const uint8_t* s = base + lo.dn_scales_off + size_t(in_g) * lo.dn_scales_stride;
          if (pool->readable(p, size_t(dn_rows) * dn_p_row) && pool->readable(s, size_t(dn_rows) * dn_s_row)) {
            descs.push_back({p, s, dn_p_row, dn_s_row, dn_rows, moe.inter, make_tag(ge.tid, in_g, 2)});
          }
        }
      }
    }
  }
  pool->sync_q4k_panels(descs);
  if (m->verbose && (pool->panel_count() != prev_count || pool->panel_bytes() != prev_bytes)) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sync_t0).count();
    std::fprintf(stderr, "flyx-cuda: Q4_K cold panels synced: %zu matrices (%.1f MiB pageable) in %.1f ms\n",
                 pool->panel_count(), double(pool->panel_bytes()) / double(1 << 20), ms);
  }
}
}  // namespace

void sync_hybrid_planes(PagedWeightsState& st, const ObjectTable& tbl) {
  auto* pool = st.workers();
  if (!pool) return;
  const bool was_paused = pool->paused();
  if (!was_paused) pool->quiesce();
  sync_hybrid_planes_quiesced(st, tbl);
  if (!was_paused) pool->resume();
}
ColdCpuLayerFit cold_cpu_projection_fit(const flyx_bmodel* m, const MoeBlock& moe, const PagedGroupLayout& lo,
                                        HybridScratchShape* scratch, int* max_K, int* max_N) {
  ColdCpuLayerFit fit;
  const int rounds = nvfp4_rounds_of(m->opt.kernels);
  const bool base_act = (moe.act.kind == FLYX_MOE_SWIGLU || moe.act.kind == FLYX_MOE_SITU);
  const auto gu = lo.described ? lo.gu_planes : ExpertMatPlanes::of(lo.gu_template);
  const auto dn = lo.described ? lo.dn_planes : ExpertMatPlanes::of(lo.dn_template);
  const int gu_dt = cold_cpu_mat_dtype(lo.gu_template, gu, rounds);
  const int align = cold_split_block_align(gu_dt);
  if (!base_act || moe.act.bias) {
    fit.why = "its activation is neither SwiGLU nor SiTU without a bias";
    return fit;
  }
  if (!cold_split_dot_type(gu_dt) || align <= 0 || (moe.hidden % align) != 0 || moe.hidden > kColdSplitMaxK) {
    fit.why = "its gate|up dtype or hidden width has no CPU dot";
    return fit;
  }
  int up_dt = 0;
  if (moe.separate_gate_up) {
    if (!lo.separate || lo.gu_template.N != moe.inter || lo.up_template.N != moe.inter) {
      fit.why = "its separate gate and up layout does not match inter width";
      return fit;
    }
    const auto up = lo.described ? lo.up_planes : ExpertMatPlanes::of(lo.up_template);
    up_dt = cold_cpu_mat_dtype(lo.up_template, up, rounds);
    const int up_align = cold_split_block_align(up_dt);
    if (!cold_split_dot_type(up_dt) || up_align <= 0 || (moe.hidden % up_align) != 0 ||
        cold_split_f32_input(up_dt) != cold_split_f32_input(gu_dt)) {
      fit.why = "its separate up dtype has no matching CPU dot";
      return fit;
    }
    // Paged separate rounds run through ExpertGroupTable Q8 dp4a kernels (sep_table): refuse float32-input vec mode.
    if (cold_split_f32_input(gu_dt)) {
      fit.why = "its separate gate and up require 8-bit round staging";
      return fit;
    }
  }
  fit.gate_up = true;
  const int gu_N = moe.separate_gate_up ? 2 * lo.gu_template.N : lo.gu_template.N;
  if (max_K) *max_K = std::max(*max_K, moe.hidden);
  if (max_N) *max_N = std::max(*max_N, gu_N);
  if (scratch) {
    auto track_gu = [&](int dt) {
      if (cold_split_f32_input(dt)) {
        scratch->need_f32 = true;
      } else {
        scratch->need_q8 = true;
      }
      if (dt != FLYX_DT_GGML_Q8_0 && dt != FLYX_DT_GGML_NVFP4 && dt != FLYX_DT_GGML_Q4_K) {
        scratch->worker_K = std::max(scratch->worker_K, moe.hidden);
      }
    };
    scratch->max_K = std::max(scratch->max_K, moe.hidden);
    track_gu(gu_dt);
    if (moe.separate_gate_up) track_gu(up_dt);
  }
  const int dn_dt = cold_cpu_mat_dtype(lo.dn_template, dn, rounds);
  const int dn_align = cold_split_block_align(dn_dt);
  const bool dn_nvfp4 = !dn.blk_data && dn.q && dn.s && rounds == kNvfp4RoundsQ8;
  if (!moe.down_b && !cold_split_f32_input(gu_dt) && (!moe.separate_gate_up || up_dt == gu_dt) &&
      gu_N == 2 * moe.inter && moe.inter > 0 && cold_hybrid_down_type(dn_dt) &&
      (dn_nvfp4 || (dn.blk_data && lo.dn_template.blk.q8)) && dn_align > 0 && (moe.inter % dn_align) == 0 &&
      moe.inter <= kColdSplitMaxK) {
    fit.whole = true;
    if (max_N) *max_N = std::max(*max_N, lo.dn_template.N);
    if (scratch) {
      scratch->max_down_I = std::max(scratch->max_down_I, moe.inter);
      if (dn_dt == FLYX_DT_GGML_Q4_K) scratch->need_down_q4k = true;
      if (dn_dt != FLYX_DT_GGML_Q8_0 && dn_dt != FLYX_DT_GGML_NVFP4 && dn_dt != FLYX_DT_GGML_Q4_K) {
        scratch->worker_K = std::max(scratch->worker_K, moe.inter);
      }
    }
  }
  return fit;
}

ColdCpuLayerFit cold_cpu_layer_fit(const flyx_bmodel* m, const PagedWeightsState& st, size_t li,
                                   HybridScratchShape* scratch = nullptr, int* max_K = nullptr, int* max_N = nullptr) {
  ColdCpuLayerFit fit;
  if (!m || !m->cpu_dispatch()) {
    fit.why = "no CPU dispatcher";
    return fit;
  }
  if (li >= st.expert_layers.size()) {
    fit.why = "past the model's expert layers";
    return fit;
  }
  const auto& el = st.expert_layers[li];
  if (el.moe_blocks.empty() || el.group_experts <= 0) {
    fit.why = "no paged expert groups";
    return fit;
  }
  const auto& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
  return cold_cpu_projection_fit(m, moe, el.layout, scratch, max_K, max_N);
}

// The paged CPU cold-expert workers and their scratch, built once for every layer cold_cpu_layer_fit admits.  True
// once a pool is attached (this call's or an earlier one's).  False, with *why, where no layer is admitted or the
// workers or their scratch cannot start: then nothing on `st` or the model changes.
bool ensure_paged_hybrid_pool(flyx_bmodel* m, PagedWeightsState& st, std::string* why) {
  if (st.workers()) return true;
  if (!m || !m->cpu_dispatch() || st.expert_layers.empty()) {
    if (why) *why = "no paged expert layer is bound";
    return false;
  }
  HybridScratchShape scratch_shape{};
  int max_K = 0, max_N = 0, eligible = 0;
  bool any_down = false;
  std::vector<uint8_t> layer_ok(st.expert_layers.size(), 0);
  std::vector<uint8_t> layer_down(st.expert_layers.size(), 0);
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const ColdCpuLayerFit fit = cold_cpu_layer_fit(m, st, li, &scratch_shape, &max_K, &max_N);
    if (!fit.gate_up) continue;
    layer_ok[li] = 1;
    ++eligible;
    if (fit.whole) {
      layer_down[li] = 1;
      any_down = true;
    }
  }
  if (eligible == 0) {
    if (why) *why = "no layer's cold experts can run on the CPU";
    return false;
  }

  const CpuIsa widest = cold_fast_isa();
  const CpuIsa isa = m->opt.expert_simd >= 512 ? widest
                     : m->opt.expert_simd >= 256 ? std::min(widest, CpuIsa::avx2)
                                                 : CpuIsa::scalar;
  const int threads = effective_hybrid_threads(m->opt);
  std::unique_ptr<HybridPool> pool;
  try {
    pool = std::make_unique<HybridPool>(threads, isa);
  } catch (const std::exception& e) {
    if (m->verbose) {
      std::fprintf(stderr, "flyx-cuda: paged object-level CPU cold experts could not start (%s)\n", e.what());
    }
    if (why) *why = std::string("the CPU workers could not start (") + e.what() + ")";
    return false;
  }
  pool->set_panel_bytes_callback([m](int64_t delta) {
    if (delta >= 0) m->pageable_weight_bytes.fetch_add(size_t(delta), std::memory_order_relaxed);
    else m->pageable_weight_bytes.fetch_sub(size_t(-delta), std::memory_order_relaxed);
  });
  if (!pool->reserve_scratch(scratch_shape)) {
    if (why) *why = "the CPU workers' scratch could not be reserved";
    return false;
  }
  st.owner_model = m;
  if (any_down && !pool->reserve_whole(scratch_shape.max_down_I)) {
    any_down = false;
    std::fill(layer_down.begin(), layer_down.end(), uint8_t(0));
  }
  // Deterministic paged CPU cold-expert execution: never run timing-dependent HybridPool::tune() (which varies
  // CPU/GPU split by wall-clock race and violates Gate 4 determinism across runs and batch widths). Pass share=nullptr
  // so the fixed take is the cap. The routed policy can reduce it using this visit's actual row counts.
  if (any_down) {
    pool->set_mode(1, true);
    pool->set_mode(kHybridTakeWideRows, true);
  }
  if (!m->cpu_execution) m->cpu_execution = std::make_unique<CpuExecution>();
  m->cpu_execution->attach(std::move(pool), any_down, max_K, max_N);
  if (m->paged) sync_hybrid_planes_quiesced(st, m->paged->objects());

  const HybridTake full_take = hybrid_share_take(1000);
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    if (!layer_ok[li]) continue;
    for (int blk : st.expert_layers[li].moe_blocks) {
      auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
      moe.paged_hybrid_ready = true;
      moe.paged_hybrid_down = (layer_down[li] != 0);
      moe.paged_hybrid_take[0] = full_take;
      moe.paged_hybrid_take[1] = full_take;
      moe.paged_hybrid_pays = nullptr;
    }
  }
  if (m->verbose) {
    std::fprintf(stderr,
                 "flyx-cuda: paged object-level CPU cold experts active: %d workers (isa=%d), %d/%zu layers "
                 "(whole_pair=%d)\n",
                 m->cpu_workers()->threads(), int(isa), eligible, st.expert_layers.size(), int(any_down));
  }
  return true;
}

bool moe_cold_cpu_bit_exact(const MoeBlock& moe, int rounds) {
  auto mat_bit_exact = [rounds](const ExpertMat& mat, ExpertMatPlanes planes) -> bool {
    if (planes.blk_data)
      return mat.blk.q8 && (mat.blk.dtype == FLYX_DT_GGML_Q8_0 || mat.blk.dtype == FLYX_DT_GGML_Q4_K);
    return planes.q && planes.s && rounds == kNvfp4RoundsQ8;
  };
  const bool base_act = (moe.act.kind == FLYX_MOE_SWIGLU || moe.act.kind == FLYX_MOE_SITU);
  if (!base_act || moe.act.bias || moe.down_b) return false;
  if (moe.described_experts) {
    const PagedExpertLayer& dl = *moe.described_experts;
    auto proj_exact = [&](const PagedExpertProjection& p) -> bool {
      return mat_bit_exact(expert_mat_at(p.layout, p.dtype, p.activations, 1, p.rows), expert_mat_planes(p.layout));
    };
    if (!proj_exact(dl.gate_up) || !proj_exact(dl.down)) return false;
    if (moe.separate_gate_up) {
      if (!dl.separate || !proj_exact(dl.up)) return false;
      // Whole-expert late fallback (hybrid_land_down) dispatches one template kernel for gate and up.
      if (dl.gate_up.layout.format != dl.up.layout.format ||
          (dl.gate_up.layout.format == ExpertLayout::ggml_blocks && dl.gate_up.dtype != dl.up.dtype))
        return false;
    }
    return true;
  }
  if (!mat_bit_exact(moe.gate_up, ExpertMatPlanes::of(moe.gate_up)) ||
      !mat_bit_exact(moe.down, ExpertMatPlanes::of(moe.down)))
    return false;
  if (moe.separate_gate_up) {
    if (!mat_bit_exact(moe.up, ExpertMatPlanes::of(moe.up))) return false;
    if (moe.gate_up.packed() != moe.up.packed() ||
        (moe.gate_up.packed() && moe.gate_up.blk.dtype != moe.up.blk.dtype))
      return false;
  }
  return true;
}

int read_cold_layer_caps(const flyx_bmodel* m, uint32_t* out_caps, uint32_t capacity, uint32_t* out_n_layers) {
  if (!out_n_layers || (capacity > 0 && !out_caps)) return -1;
  for (uint32_t i = 0; i < capacity; ++i) out_caps[i] = 0;
  *out_n_layers = 0;
  const PagedWeightsState* st = m ? m->paged_weights.get() : nullptr;
  if (!st || !st->migrated) return 0;  // nothing bound yet: no layer is known to run anywhere
  const bool exact_situ = m->opt.kernels.moe_situ == kSituExact;
  const int rounds = nvfp4_rounds_of(m->opt.kernels);
  uint32_t n = 0;
  for (size_t li = 0; li < st->expert_layers.size(); ++li) {
    const ExpertLayer& el = st->expert_layers[li];
    if (el.physical_layer < 0 || el.moe_blocks.empty()) continue;
    const uint32_t p = uint32_t(el.physical_layer);
    n = std::max(n, p + 1u);
    if (p >= capacity) continue;
    bool ready = true, down = true, exact = exact_situ, r1 = true, multi = true;
    for (int blk : el.moe_blocks) {
      const auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
      ready = ready && moe.paged_hybrid_ready;
      down = down && moe.paged_hybrid_down;
      exact = exact && moe_cold_cpu_bit_exact(moe, rounds);
      r1 = r1 && moe.paged_gather_r1;
      multi = multi && moe.paged_gather_multi;
    }
    uint32_t bits = 0;
    // The binder gives every paged expert layer in-place host reads (ColdLayerMechanics::has_mapped_pages).
    if (m->cpu_dispatch() && el.group_experts > 0 && !el.groups.empty()) bits |= FLYX_COLD_CAP_GPU_MAPPED;
    // Workers already attached decide what they serve; before any, the rule they will be built by.
    const ColdCpuLayerFit fit = cold_cpu_layer_fit(m, *st, li);
    const bool gate_up = fit.gate_up && (!st->workers() || ready);
    const bool whole = gate_up && (st->workers() ? down : fit.whole);
    if (gate_up) bits |= FLYX_COLD_CAP_CPU_GATE_UP;
    if (whole) bits |= FLYX_COLD_CAP_CPU_WHOLE;
    if (gate_up && exact) bits |= FLYX_COLD_CAP_CPU_EXACT;
    // Gathers only where measured and enabled (update_paged_gather_flags), never assumed.
    if (st->paged_gather_measured && r1) bits |= FLYX_COLD_CAP_GATHER_R1;
    if (st->paged_gather_measured && multi) bits |= FLYX_COLD_CAP_GATHER_MULTI;
    out_caps[p] = bits;
  }
  // ABI 134: per-physical-layer dense Q4_K SwiGLU MLP CPU capability (bits 6-7).
  for (const DenseObject& obj : st->dense_objs) {
    if (obj.kind != ObjectClass::dense_weights || obj.layer_index < 0 || obj.blocks.empty()) continue;
    bool has_mlp = false;
    bool all_exec = true;
    bool all_exact = true;
    for (int blk : obj.blocks) {
      if (blk < 0 || size_t(blk) >= m->blocks.size()) continue;
      const auto* mlp = std::get_if<MlpBlock>(&m->blocks[size_t(blk)]);
      if (!mlp) continue;
      has_mlp = true;
      bool mlp_exact = false;
      const bool exec =
          dense_mlp_cpu_fit(*mlp, exact_situ, m->opt.kernels.act_group, m->opt.kernels.act_fp4, &mlp_exact);
      all_exec = all_exec && exec;
      all_exact = all_exact && mlp_exact;
    }
    if (!has_mlp || !all_exec) continue;
    const uint32_t p = uint32_t(obj.layer_index);
    n = std::max(n, p + 1u);
    if (p >= capacity) continue;
    out_caps[p] |= FLYX_COLD_CAP_DENSE_MLP_CPU;
    if (all_exact) out_caps[p] |= FLYX_COLD_CAP_DENSE_MLP_EXACT;
  }
  *out_n_layers = n;
  return 0;
}

void prepare_cpu_cold_experts(flyx_bmodel* m, const flyx_res_object* objects, uint32_t n_objects,
                              uint32_t n_cold_splits, const char* op_name) {
  if (!m || n_objects == 0 || !objects) return;
  std::vector<int> expert_layers;
  std::vector<int> dense_layers;
  for (uint32_t i = 0; i < n_objects; ++i) {
    const flyx_res_object& o = objects[i];
    if (o.compute_target != FLYX_RES_COMPUTE_CPU) continue;
    if (o.owner_kind == FLYX_RES_OWNER_LAYER && o.owner_index >= 0 && o.kind == FLYX_RES_OBJ_EXPERT_GROUP) {
      expert_layers.push_back(o.owner_index);
    } else if (o.owner_kind == FLYX_RES_OWNER_LAYER && o.owner_index >= 0 && o.kind == FLYX_RES_OBJ_DENSE_WEIGHTS) {
      dense_layers.push_back(o.owner_index);
    } else {
      throw std::invalid_argument(std::string("object ") + (o.name ? o.name : "?") +
                                  " asks for CPU compute, which only a layer's routed experts or dense MLP have");
    }
  }
  if (expert_layers.empty()) {
    if (PagedWeightsState* st = m->paged_weights.get(); st && st->workers()) st->hybrid_planes_pending = true;
  }
  if (expert_layers.empty() && dense_layers.empty()) return;
  PagedWeightsState* st = m->paged_weights.get();
  if (!st || !st->migrated) {
    throw std::runtime_error("the plan hands cold weights to the CPU before paged weights are bound");
  }
  auto layer_text = [](int p) { return "layer " + std::to_string(p); };
  if (!expert_layers.empty()) {
    std::sort(expert_layers.begin(), expert_layers.end());
    expert_layers.erase(std::unique(expert_layers.begin(), expert_layers.end()), expert_layers.end());
    if (st->expert_layers.empty()) {
      throw std::runtime_error("the plan hands cold experts to the CPU before any paged expert layer is bound");
    }
    for (int p : expert_layers) {
      const auto it = st->phys_to_expert.find(p);
      if (it == st->phys_to_expert.end()) {
        throw std::runtime_error("the plan hands " + layer_text(p) + "'s cold experts to the CPU, but no paged expert " +
                                 layer_text(p) + " is bound");
      }
      const ColdCpuLayerFit fit = cold_cpu_layer_fit(m, *st, it->second);
      if (!fit.gate_up) {
        throw std::runtime_error("the plan hands " + layer_text(p) +
                                 "'s cold experts to the CPU, which cannot run them: " + fit.why);
      }
    }
    if (m->verbose && n_cold_splits)
      std::fprintf(stderr, "flyx-cuda: routed CPU split for %zu cold layers (%s)\n", expert_layers.size(),
                   op_name ? op_name : "?");
    std::string why;
    if (!ensure_paged_hybrid_pool(m, *st, &why)) {
      throw std::runtime_error("the plan hands cold experts to the CPU, but " + why);
    }
    // Always re-sync readable slabs and pre-repacked Q4_K panels after load_plan updates compute_target (unchanged
    // panels are retained in O(N) hash checks with zero repacking).
    st->hybrid_planes_pending = true;
    for (int p : expert_layers) {
      for (int blk : st->expert_layers[st->phys_to_expert.at(p)].moe_blocks) {
        if (!std::get<MoeBlock>(m->blocks[size_t(blk)]).paged_hybrid_ready) {
          throw std::runtime_error("the plan hands " + layer_text(p) +
                                   "'s cold experts to the CPU, but the CPU workers attached at load do not serve it");
        }
      }
    }
  }
  if (!dense_layers.empty()) {
    std::sort(dense_layers.begin(), dense_layers.end());
    dense_layers.erase(std::unique(dense_layers.begin(), dense_layers.end()), dense_layers.end());
    const bool exact_situ = m->opt.kernels.moe_situ == kSituExact;
    int max_hidden = 0;
    int max_inter = 0;
    for (int p : dense_layers) {
      const auto it = st->phys_to_dense.find(p);
      if (it == st->phys_to_dense.end()) {
        throw std::runtime_error("the plan hands " + layer_text(p) + "'s dense MLP to the CPU, but no paged dense " +
                                 layer_text(p) + " is bound");
      }
      const DenseObject& obj = st->dense_objs[it->second];
      bool found_mlp = false;
      for (int blk : obj.blocks) {
        if (blk < 0 || size_t(blk) >= m->blocks.size()) continue;
        const auto* mlp = std::get_if<MlpBlock>(&m->blocks[size_t(blk)]);
        if (!mlp) continue;
        found_mlp = true;
        if (!dense_mlp_cpu_fit(*mlp, exact_situ, m->opt.kernels.act_group, m->opt.kernels.act_fp4)) {
          throw std::runtime_error("the plan hands " + layer_text(p) +
                                   "'s dense MLP to the CPU, which cannot run its dtype, shape, or flags");
        }
        max_hidden = std::max(max_hidden, mlp->hidden);
        max_inter = std::max(max_inter, mlp->inter);
      }
      if (!found_mlp) {
        throw std::runtime_error("the plan hands " + layer_text(p) +
                                 "'s dense weights to the CPU, but the layer has no dense MLP block");
      }
    }
    if (!st->dense_cpu_mlp) st->dense_cpu_mlp = std::make_unique<DenseCpuMlpRuntime>();
    st->dense_cpu_mlp->ensure_ready(effective_hybrid_threads(m->opt), m->opt.expert_cpu_spin_us, m->opt.expert_simd,
                                    FLYX_MAX_ROWS, max_hidden, max_inter);
  }
}

}  // namespace flyx::cuda::paged
