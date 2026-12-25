// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A manifest's native K/V indexers (ResourceManifest::kv_indexers): each distinct selection stated once, the steps
// that read their K/V by it naming its id (ResourceStep::kv_indexer).  Qwen4Exp's QSA layers and the decoder trees'
// DSA layers (models/common/decoder_tree.h) name theirs here.
#pragma once

#include <cstddef>

#include "core/interfaces/kv_indexer.h"
#include "core/interfaces/resource_manifest.h"

namespace flyx::models::common {

// The id of `s` in m->kv_indexers: the first entry that makes the same selection (KvIndexerSpec::same_selection),
// else `s` appended.
inline int native_indexer_id(interfaces::ResourceManifest* m, const interfaces::KvIndexerSpec& s) {
  for (size_t k = 0; k < m->kv_indexers.size(); ++k)
    if (m->kv_indexers[k].same_selection(s)) return int(k);
  m->kv_indexers.push_back(s);
  return int(m->kv_indexers.size()) - 1;
}

}  // namespace flyx::models::common
