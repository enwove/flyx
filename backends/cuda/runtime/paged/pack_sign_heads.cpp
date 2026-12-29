// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The 1-bit draft copies of the heads, packed after the drafter object's own weights.
#include "backends/cuda/runtime/paged/weight_load.h"

#include <variant>

namespace flyx::cuda::paged {

namespace {

// The weights a sign head is made of: bf16 rows, packed blocks or NVFP4.
struct SignHeadSource {
  const bf16* w = nullptr;
  const BlockMat* blocks = nullptr;
  const Lin* fp4 = nullptr;
};

// The drafter's object as sign heads are appended to it.
struct SignHeadTail {
  WeightLoad& load;
  DenseObject& obj;
  uint8_t* base;
  bool on_device;

  void append(SignHead* out, const SignHeadSource& from, int N, int K, const char* label) {
    const auto [bits_bytes, scales_bytes] = sign_head_plane_bytes(N, K);
    const size_t bits = align_up_256(obj.packed_bytes);
    const size_t scales = align_up_256(bits + bits_bytes);
    if (!build_sign_head_into(load.m, from.w, from.blocks, N, K, reinterpret_cast<uint32_t*>(base + bits),
                              reinterpret_cast<bf16*>(base + scales), on_device, label, from.fp4)) {
      return;
    }
    out->bits = reinterpret_cast<uint32_t*>(base + bits);
    out->scales = reinterpret_cast<bf16*>(base + scales);
    obj.fixups.push_back({bits, [out](uint8_t* p) { out->bits = reinterpret_cast<uint32_t*>(p); }});
    obj.fixups.push_back({scales, [out](uint8_t* p) { out->scales = reinterpret_cast<bf16*>(p); }});
    obj.packed_bytes = scales + scales_bytes;
    load.dense_bytes += bits_bytes + scales_bytes;
  }
};

DenseObject* drafter_object(WeightLoad& load, int part) {
  for (int index : load.st.drafter_obj_idx) {
    DenseObject& obj = load.st.dense_objs[size_t(index)];
    if (load.tbl.get(obj.tid).part == part) return &obj;
  }
  return nullptr;
}

}  // namespace

void pack_sign_heads(WeightLoad& load) {
  flyx_bmodel* const m = load.m;
  const int part = paged_sign_head_drafter_part(m, drafter_part_blocks(m));
  const PagedSignHeadPlan plan = plan_paged_sign_heads(m);
  if (part < 0 || (plan.head_ids.empty() && !plan.dspark_markov)) return;
  DenseObject* const obj = drafter_object(load, part);
  if (!obj) return;
  const auto& rec = load.tbl.get(obj->tid);
  const bool on_device = load.rt.is_resident_object(obj->tid);
  uint8_t* const base = on_device ? load.tbl.current_device_base_ptr(obj->tid) : rec.host_ptr();
  const size_t from = obj->packed_bytes;
  if (!base || advance_paged_sign_head_tail(m, from, plan) > rec.logical_bytes) return;

  SignHeadTail tail{load, *obj, base, on_device};
  for (int id : plan.head_ids) {
    if (!load.access.head(id)) continue;
    auto& h = std::get<HeadBlock>(m->blocks[size_t(id)]);
    const SignHeadSource source{h.wb.data ? nullptr : h.w, h.wb.data ? &h.wb : nullptr, h.wn.q ? &h.wn : nullptr};
    tail.append(&h.coarse, source, h.vocab, h.hidden, "paged draft head");
  }
  if (plan.dspark_markov && load.access.dspark && m->drafters.has(DrafterKind::kDSpark)) {
    auto& ds = std::get<DSparkBlock>(m->blocks[size_t(m->drafters.block_of(DrafterKind::kDSpark))]);
    const auto& h = std::get<HeadBlock>(m->blocks[size_t(ds.head)]);
    if (h.coarse.bits) {
      const bool packed = ds.markov_w2.packed() && ds.markov_w2.blk.size() == 1;
      tail.append(&ds.markov_coarse, {ds.markov_w2.w, packed ? &ds.markov_w2.blk[0] : nullptr}, h.vocab,
                  ds.markov_rank, "paged DSpark Markov head");
    }
  }
  if (on_device && rec.has_host_backing() && rec.host_ptr() && obj->packed_bytes > from) {
    (void)load.lanes.d2h([&](cudaStream_t s) {
      copy_on_stream(rec.host_ptr() + from, base + from, obj->packed_bytes - from, cudaMemcpyDeviceToHost, s);
    });
    load.lanes.sync(FenceStream::kD2H);
  }
}

}  // namespace flyx::cuda::paged
