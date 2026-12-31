// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The device staging a prompt pass reads QSA layers' host K/V through: its shape, its parts and its pages.
#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/paged/class_bindings.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/pool_buf.h"
#include "backends/cuda/runtime/paged/sparse_kv_plan.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "flyx/kv_storage.h"

#include <algorithm>
#include <climits>

namespace flyx::cuda {

namespace {
// The QSA staging's parts from the model's shape: the dry count (qsa_stage_layout_bytes) and the allocation
// (ensure_qsa_stage) lay it out by this one layout (sparse_kv_plan.h).
paged::QsaStageLayout qsa_stage_parts(const flyx_bmodel* m) {
  const size_t kv_bytes = size_mul(size_t(m->qsa_stage_positions), size_t(m->qsa_stage_row));
  const size_t sc_bytes =
      m->qsa_stage_fmt != kv_storage::KvFormat::binary16
          ? size_mul(size_mul(size_t(m->qsa_stage_positions), size_t(m->qsa_stage_nkv)), sizeof(float))
          : 0;
  const size_t enc_k_bytes = m->qsa_stage_chunk > 0 && m->qsa_stage_enc_k_row > 0
                                 ? size_mul(size_t(m->qsa_stage_chunk), size_t(m->qsa_stage_enc_k_row))
                                 : 0;
  const size_t enc_v_bytes = m->qsa_stage_chunk > 0 && m->qsa_stage_enc_v_row > 0
                                 ? size_mul(size_t(m->qsa_stage_chunk), size_t(m->qsa_stage_enc_v_row))
                                 : 0;
  return paged::qsa_stage_layout(m->qsa_stage_slots, kv_bytes, sc_bytes, enc_k_bytes, enc_v_bytes,
                                 size_mul(size_t(m->qsa_stage_groups), sizeof(int)));
}

size_t qsa_stage_layout_bytes(const flyx_bmodel* m) {
  if (!m || m->qsa_stage_positions <= 0 || m->qsa_stage_slots <= 0 || m->qsa_stage_row <= 0) return 0;
  return qsa_stage_parts(m).bytes;
}
}  // namespace

void init_qsa_stage_shape(flyx_bmodel* m) {
  m->qsa_stage_positions = m->qsa_stage_groups = m->qsa_stage_row = m->qsa_stage_nkv = m->qsa_stage_slots = 0;
  m->qsa_stage_enc_k_row = m->qsa_stage_enc_v_row = m->qsa_stage_chunk = 0;
  m->qsa_stage_fmt = kv_storage::KvFormat::binary16;
  m->qsa_stage_cap_bytes = 0;
  if (!m || m->opt.qsa_stage != 1 || m->opt.qsa_host == 0 || m->max_ctx <= 0) return;
  int layers = 0, min_sink = INT_MAX, min_group = INT_MAX, max_row = 0, max_nkv = 0;
  int max_enc_k_row = 0, max_enc_v_row = 0;
  kv_storage::KvFormat stage_fmt = kv_storage::KvFormat::binary16;
  bool any_packed = false;
  for (const Block& blk : m->blocks) {
    const auto* a = std::get_if<AttnBlock>(&blk);
    if (!a || a->index_state < 0 || a->index_mode == FLYX_INDEX_DSA || a->group <= 0 || a->budget <= 0 ||
        a->kv < 0 || size_t(a->kv) >= m->states.kv.size())
      continue;
    const KvSpec& k = m->states.kv[size_t(a->kv)];
    if (!k.sparse) continue;
    const paged::QsaGroupKeep qs = paged::qsa_group_keep(a->group, a->budget);  // as qsa_shape: the planner's spec
    if (qs.keep <= 0) continue;
    const int sink = kv_storage::qsa_sink(qs.group, qs.keep);
    ++layers;
    min_sink = std::min(min_sink, sink);
    min_group = std::min(min_group, a->group);
    max_row = std::max(max_row, int(kv_storage::row_bytes(k.nkv, k.hd, k.fmt)));
    max_nkv = std::max(max_nkv, k.nkv);
    if (k.scaled()) stage_fmt = k.fmt;
    const int mode = qsa_store_resolve(m->opt.qsa_host_store, k.hd, k.fmt);
    if (mode != kQsaStoreExact) {
      any_packed = true;
      if (!(mode == kQsaStoreK8V4 && k.fp8()))
        max_enc_k_row = std::max(max_enc_k_row, qsa_host_k_row(mode, k.nkv, k.hd, k.fmt));
      max_enc_v_row = std::max(max_enc_v_row, qsa_host_v_row(mode, k.nkv, k.hd, k.fmt));
    }
  }
  if (layers == 0 || m->max_ctx <= min_sink) return;
  m->qsa_stage_positions = m->max_ctx - min_sink;
  m->qsa_stage_groups = (m->max_ctx + min_group - 1) / min_group + 1;
  m->qsa_stage_row = max_row;
  m->qsa_stage_nkv = max_nkv;
  m->qsa_stage_fmt = stage_fmt;
  m->qsa_stage_slots = layers >= 2 ? 2 : 1;
  if (any_packed) {
    m->qsa_stage_chunk = std::min(m->qsa_stage_positions, 8192);
    m->qsa_stage_enc_k_row = max_enc_k_row;
    m->qsa_stage_enc_v_row = max_enc_v_row;
  }
  const size_t raw = qsa_stage_layout_bytes(m);
  const size_t gran = vmm_granularity();
  m->qsa_stage_cap_bytes = raw ? (raw + gran - 1) / gran * gran : 0;
}

void release_qsa_stage(flyx_bmodel* m) {
  if (!m) return;
  if (m->qsa_stage_held.load(std::memory_order_acquire) == 0 && !m->qsa_stage_raw &&
      (!m->qsa_stage_vmm || m->qsa_stage_vmm->empty()))
    return;
  if (m->prefill_ev) cudaEventSynchronize(m->prefill_ev);
  if (m->qsa_stage_vmm) m->qsa_stage_vmm->release();
  m->qsa_stage_vmm_bytes.store(0, std::memory_order_relaxed);
  if (m->qsa_stage_raw) {
    cudaFree(m->qsa_stage_raw);
    m->qsa_stage_raw = nullptr;
  }
  m->qsa_stage_kv[0] = {};
  m->qsa_stage_kv[1] = {};
  m->qsa_stage_enc_k[0] = m->qsa_stage_enc_k[1] = nullptr;
  m->qsa_stage_enc_v[0] = m->qsa_stage_enc_v[1] = nullptr;
  m->qsa_stage_map = nullptr;
  m->qsa_stage_held.store(0, std::memory_order_release);
}

bool ensure_qsa_stage(flyx_bmodel* m, bool allow_oom) {
  if (!m || m->qsa_stage_cap_bytes == 0) return false;
  if (m->qsa_stage_held.load(std::memory_order_acquire) > 0 && m->qsa_stage_map) return true;
  try {
    // qsa_stage_layout_bytes' layout, the parts placed where it counted them.
    const paged::QsaStageLayout lay = qsa_stage_parts(m);
    const size_t raw = lay.bytes;
    size_t actual = 0;
    void* base = nullptr;
    if (vmm_supported()) {
      paged::ensure_runtime(m);
      if (!m->qsa_stage_vmm) m->qsa_stage_vmm.reset(new paged::PoolVmmBuf());
      m->qsa_stage_vmm->allocate(&m->paged->device_pool(), m->qsa_stage_cap_bytes);
      base = m->qsa_stage_vmm->data();
      actual = m->qsa_stage_vmm->mapped_bytes();
      m->qsa_stage_vmm_bytes.store(actual, std::memory_order_relaxed);
    } else {
      base = device_malloc(raw);
      m->qsa_stage_raw = base;
      actual = raw;
    }
    unsigned char* const at0 = static_cast<unsigned char*>(base);
    auto at = [&](size_t off) -> void* { return off == paged::QsaStageLayout::kNoPart ? nullptr : at0 + off; };
    m->qsa_stage_kv[0] = {};
    m->qsa_stage_kv[1] = {};
    m->qsa_stage_enc_k[0] = m->qsa_stage_enc_k[1] = nullptr;
    m->qsa_stage_enc_v[0] = m->qsa_stage_enc_v[1] = nullptr;
    for (int i = 0; i < std::min(m->qsa_stage_slots, paged::QsaStageLayout::kSlots); ++i) {
      m->qsa_stage_kv[i].k = at(lay.k[i]);
      m->qsa_stage_kv[i].v = at(lay.v[i]);
      m->qsa_stage_kv[i].ks = static_cast<float*>(at(lay.ks[i]));
      m->qsa_stage_kv[i].vs = static_cast<float*>(at(lay.vs[i]));
      m->qsa_stage_kv[i].fmt = m->qsa_stage_fmt;
      m->qsa_stage_enc_k[i] = at(lay.enc_k[i]);
      m->qsa_stage_enc_v[i] = at(lay.enc_v[i]);
    }
    m->qsa_stage_map = static_cast<int*>(at(lay.map));
    m->qsa_stage_held.store(actual, std::memory_order_release);
    return true;
  } catch (const OutOfDeviceMemory&) {
    release_qsa_stage(m);
    if (allow_oom) return false;
    throw;
  }
}

}  // namespace flyx::cuda
