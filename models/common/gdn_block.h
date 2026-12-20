// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A Gated DeltaNet block's tensors and recurrent state, bound the same way by every architecture that holds one
// (Qwen3.5 / Qwen3.8, Qwen4).
#pragma once

#include <cstdint>

#include "flyx/backend_abi.h"
#include "models/model.h"

namespace flyx::models::common {

// Binds GDN block `b`'s tensors past its input norm, then its state, and adds the block.  The caller has set b's kind,
// b.gdn's dimensions (hidden, nk, nv, dk, dv, conv), head order, decay and flags, and bound its input norm (b.gdn.norm)
// where its layout wants it.  The tensors are bound in this order: qkv [2 nk dk + nv dv, hidden], z (the output gate)
// [nv dv, hidden], b (beta) [nv, hidden], a (alpha) [nv, hidden], out [hidden, nv dv], conv [2 nk dk + nv dv, conv],
// A_log [nv], dt_bias [nv], the output norm [dv] (offset 0, `eps`); `name` gives the file's name of each from
// python/convert's suffix ("gdn.qkv", "gdn.z", "gdn.b", "gdn.a", "gdn.out", "gdn.conv", "gdn.A_log", "gdn.dt_bias",
// "gdn.norm").
inline int gdn_block(Tables& T, flyx_block b, const Tables::NameFn& name, double eps) {
  auto& g = b.gdn;
  const int64_t H = g.hidden, v = int64_t(g.nv) * g.dv, channels = 2 * int64_t(g.nk) * g.dk + v;
  g.qkv = T.weight(name("gdn.qkv"), {channels, H});
  g.z = T.weight(name("gdn.z"), {v, H});
  g.b = T.weight(name("gdn.b"), {g.nv, H});
  g.a = T.weight(name("gdn.a"), {g.nv, H});
  g.out = T.weight(name("gdn.out"), {H, v});
  g.conv_w = T.weight(name("gdn.conv"), {channels, g.conv});
  g.A_log = T.weight(name("gdn.A_log"), {g.nv});
  g.dt_bias = T.weight(name("gdn.dt_bias"), {g.nv});
  g.out_norm = T.norm(name("gdn.norm"), g.dv, 0.0, eps);
  flyx_state st{};
  st.kind = FLYX_STATE_GDN;
  st.nk = g.nk;
  st.nv = g.nv;
  st.dk = g.dk;
  st.dv = g.dv;
  st.conv = g.conv;
  st.head_order = g.head_order;
  g.state = T.state(st);
  return T.block(b);
}

}  // namespace flyx::models::common
