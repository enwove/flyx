// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Map every member under the resource plan lock before submitting the first kernel.
#pragma once

#include <cstddef>
#include <string>

namespace flyx::exec {

struct FusedBatchLaunch {
  bool published = false;   // false: publish refused, nothing launched (publish_error says why)
  bool fused = false;       // launch_batch took the whole batch
  std::string publish_error;
};

//   publish(i, std::string* err) -> bool   publishes item i without disturbing previous bindings
//   launch_all() -> bool                   the whole batch at once
//   launch_one(i) -> bool                  item i alone (only after launch_all refused a batch of more than one)
//   launched(i) / failed(i)                each item's outcome, in batch order
template <class Publish, class LaunchAll, class LaunchOne, class Launched, class Failed>
FusedBatchLaunch launch_fused_batch(size_t n, Publish&& publish, LaunchAll&& launch_all,
                                    LaunchOne&& launch_one, Launched&& launched, Failed&& failed) {
  FusedBatchLaunch out;
  if (!n) return out;
  for (size_t i = 0; i < n; ++i)
    if (!publish(i, &out.publish_error)) return out;
  out.published = true;
  out.fused = launch_all();
  for (size_t i = 0; i < n; ++i) {
    if (out.fused || (n > 1 && launch_one(i)))
      launched(i);
    else
      failed(i);
  }
  return out;
}

}  // namespace flyx::exec
