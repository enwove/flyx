// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The allocation audit's names for the buffers a row set carves from one allocation (alloc_audit.h).
#include <algorithm>
#include <vector>

#include "backends/cuda/backend.h"

namespace flyx::cuda::audit {

// The allocation audit's per-buffer detail of a prefill slab (alloc_audit.h): each buffer the set names, from its
// address to the next one's (the carve is in order, so the gap is its extent, its padding included).
void row_extents(const RowBufs& b, const void* base, size_t total) {
  if (!audit::on()) return;
  std::vector<std::pair<uintptr_t, const char*>> at;
  auto note = [&](const void* p, const char* name) {
    if (p) at.emplace_back(reinterpret_cast<uintptr_t>(p), name);
  };
#define FLYX_AUDIT_FIELD(x) note(b.x, #x)
  FLYX_AUDIT_FIELD(tokens), FLYX_AUDIT_FIELD(choice), FLYX_AUDIT_FIELD(x), FLYX_AUDIT_FIELD(h), FLYX_AUDIT_FIELD(proj),
      FLYX_AUDIT_FIELD(act), FLYX_AUDIT_FIELD(gdn_o), FLYX_AUDIT_FIELD(qbuf), FLYX_AUDIT_FIELD(part),
      FLYX_AUDIT_FIELD(attn_state), FLYX_AUDIT_FIELD(split_state), FLYX_AUDIT_FIELD(feats), FLYX_AUDIT_FIELD(cx),
      FLYX_AUDIT_FIELD(ckv), FLYX_AUDIT_FIELD(mcat), FLYX_AUDIT_FIELD(mx), FLYX_AUDIT_FIELD(mhn),
      FLYX_AUDIT_FIELD(lora), FLYX_AUDIT_FIELD(pli), FLYX_AUDIT_FIELD(ple_embed), FLYX_AUDIT_FIELD(ple_input),
      FLYX_AUDIT_FIELD(index_proj), FLYX_AUDIT_FIELD(index_selected), FLYX_AUDIT_FIELD(hc_wide),
      FLYX_AUDIT_FIELD(hc_norm), FLYX_AUDIT_FIELD(res_bank), FLYX_AUDIT_FIELD(prelude_cur),
      FLYX_AUDIT_FIELD(prelude_blocks), FLYX_AUDIT_FIELD(loop_bank),
      FLYX_AUDIT_FIELD(loop_bank_out), FLYX_AUDIT_FIELD(loop_msg), FLYX_AUDIT_FIELD(inp_saved),
      FLYX_AUDIT_FIELD(attn_in), FLYX_AUDIT_FIELD(ctrl_cat), FLYX_AUDIT_FIELD(ctrl_gate), FLYX_AUDIT_FIELD(ctrl_gf),
      FLYX_AUDIT_FIELD(ctrl_scratch), FLYX_AUDIT_FIELD(rel_q), FLYX_AUDIT_FIELD(rel_btab), FLYX_AUDIT_FIELD(sink),
      FLYX_AUDIT_FIELD(kv_conv), FLYX_AUDIT_FIELD(kv_dyn), FLYX_AUDIT_FIELD(post_raw), FLYX_AUDIT_FIELD(post_out),
      FLYX_AUDIT_FIELD(pending_post_conv_weights), FLYX_AUDIT_FIELD(moe_idx), FLYX_AUDIT_FIELD(moe_w),
      FLYX_AUDIT_FIELD(moe_gu), FLYX_AUDIT_FIELD(moe_act), FLYX_AUDIT_FIELD(gathered), FLYX_AUDIT_FIELD(in_embeds),
      FLYX_AUDIT_FIELD(in_embed_rows), FLYX_AUDIT_FIELD(in_pos3d), FLYX_AUDIT_FIELD(side);
#undef FLYX_AUDIT_FIELD
  note(b.scratch.planes, "scratch.planes"), note(b.scratch.abuf, "scratch.abuf"), note(b.scratch.pairs, "scratch.pairs"),
      note(b.scratch.row_scale, "scratch.row_scale"), note(b.scratch.run_sums, "scratch.run_sums"),
      note(b.scratch.q8, "scratch.q8"), note(b.scratch.q8_scale, "scratch.q8_scale"),
      note(b.scratch.q8_sums, "scratch.q8_sums");
  note(b.moe_sc.pairs, "moe.pairs"), note(b.moe_sc.tasks, "moe.tasks"), note(b.moe_sc.n_tasks, "moe.n_tasks"),
      note(b.moe_sc.down_buf, "moe.down_buf"), note(b.moe_sc.q8_a, "moe.q8_a|bf16_a"), note(b.moe_sc.a4, "moe.a4");
  note(b.pre.base, "gdn.base");
  note(b.pass_rings, "pass_rings");
  std::sort(at.begin(), at.end());
  const uintptr_t end = reinterpret_cast<uintptr_t>(base) + total;
  for (size_t i = 0; i < at.size(); ++i) {
    if (i + 1 < at.size() && at[i + 1].first == at[i].first) continue;  // an alias: the first name keeps the extent
    const uintptr_t next = i + 1 < at.size() ? at[i + 1].first : end;
    audit::extent(reinterpret_cast<const void*>(at[i].first), size_t(next - at[i].first), at[i].second);
  }
}

}  // namespace flyx::cuda::audit
