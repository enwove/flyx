// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A model description as cpu_ref takes it: checked (backends/common/description_rules.h's rules, which the CUDA backend
// has too), and what the sessions need to know of the blocks together.
#include <stdexcept>
#include <string>

#include "backends/common/description_rules.h"
#include "backends/common/residual_rule.h"
#include "backends/cpu_ref/model.h"

namespace flyx::backends::cpu_ref {
namespace {

[[noreturn]] void refuse(const std::string& why) { throw std::runtime_error(why); }

// Block i drafts from the target's taps.
void taps_target(int i, int n_taps, RefModel* m) {
  if (m->dflash >= 0) refuse("more than one drafter of the target's taps");
  m->dflash = i;
  m->dflash_tap_off = m->total_taps;
  m->total_taps += n_taps;
}

void read_block(const flyx_block& b, int i, RefModel* m) {
  switch (b.kind) {
    case FLYX_BLOCK_DFLASH2: return taps_target(i, b.dflash2.n_taps, m);
    case FLYX_BLOCK_DSPINE: return taps_target(i, b.dspine.n_taps, m);
    case FLYX_BLOCK_EAGLE4: return taps_target(i, b.eagle4.n_taps, m);
    case FLYX_BLOCK_DSPARK:
      m->dspark = i;
      m->dspark_tap_off = m->total_taps;
      m->total_taps += b.dspark.n_taps;
      return;
    case FLYX_BLOCK_KV_SHARED_MTP: {
      const flyx_kv_shared_mtp_block& g = b.kv_shared_mtp;
      if (g.centroids >= 0) m->token_orders[g.token_order] = token_order_ids(m->w(g.token_order), g.vocab);
      return;
    }
    default:
      if (b.kind < FLYX_BLOCK_EMBED || b.kind > FLYX_BLOCK_PER_LAYER_INPUT ||
          (b.kind > FLYX_BLOCK_DFLASH2_LAYER && b.kind < FLYX_BLOCK_VISION_STEM))  // 9 and 10: no block kind
        refuse("block kind " + std::to_string(b.kind) + ": not implemented by cpu_ref");
  }
}

void read_state(const flyx_state& s, RefModel* m) {
  if (s.kind < FLYX_STATE_KV || s.kind > FLYX_STATE_PLE ||
      (s.kind > FLYX_STATE_RING && s.kind < FLYX_STATE_SHORTCONV))  // 4: no state kind
    refuse("state kind " + std::to_string(s.kind) + ": not implemented by cpu_ref");
  if (s.kind == FLYX_STATE_RING) m->ring_width = s.width;
}

}  // namespace

void read_description(const flyx_model_desc& desc, const flyx_open_options& options, RefModel* m) {
  if (const std::string why = description_refusal(desc); !why.empty()) refuse(why);
  read_weights(desc, options, m);
  for (int i = 0; i < desc.n_blocks; ++i) {
    read_block(desc.blocks[i], i, m);
    read_adapters(desc, i, m);
  }
  m->res16 = residual_in_bf16(desc);
  for (const flyx_state& s : m->states) read_state(s, m);
}

}  // namespace flyx::backends::cpu_ref
