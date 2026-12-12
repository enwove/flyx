// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A fused decode batch's launch (Scheduler::launch_rounds): one decode resource plan published for the whole batch,
// then launch_batch, and where the backend refuses the batch (it checks before it runs anything) each round alone,
// still under that one published plan.  The caller holds Engine::resource_plan_mu() across the whole call, so another
// session's prefill cannot switch the active resource plan between the publication and the launches.
//
// Which session's decode home is published: the batch's paged K/V owner where the batch has it (at most one session
// holds the model's paged K/V slots, Engine::note_paged_owner), else its first item.  An explicit FLYX_PAGED_KV_OFF
// session's manifests state no visit K/V, draft or recurrent objects (models/common/model_tree_builder.cpp): its home
// prices the weights alone, so publishing it for a batch that also carries the owner's round would run that round with
// the owner's slot caches unplanned.  The owner's home states them and the same weights.  Nothing here reorders, splits
// or narrows the batch, and the owner fact is the session's own flag (Session::paged_owner), never a backend query.
#pragma once

#include <cstddef>
#include <string>

namespace flyx::exec {

// The item of an n-round batch whose session publishes the batch's decode resource plan: the first whose session owns
// the paged K/V slots (is_owner(i)), else 0.
template <class IsOwner>
size_t fused_batch_publisher(size_t n, IsOwner&& is_owner) {
  for (size_t i = 0; i < n; ++i)
    if (is_owner(i)) return i;
  return 0;
}

struct FusedBatchLaunch {
  size_t publisher = 0;     // the item whose decode home was published (fused_batch_publisher)
  bool published = false;   // false: publish refused, nothing launched (publish_error says why)
  bool fused = false;       // launch_batch took the whole batch
  std::string publish_error;
};

//   publish(i, std::string* err) -> bool   publishes item i's decode resource plan (i == 0 of an empty batch included)
//   launch_all() -> bool                   the whole batch at once
//   launch_one(i) -> bool                  item i alone (only after launch_all refused a batch of more than one)
//   launched(i) / failed(i)                each item's outcome, in batch order
template <class IsOwner, class Publish, class LaunchAll, class LaunchOne, class Launched, class Failed>
FusedBatchLaunch launch_fused_batch(size_t n, IsOwner&& is_owner, Publish&& publish, LaunchAll&& launch_all,
                                    LaunchOne&& launch_one, Launched&& launched, Failed&& failed) {
  FusedBatchLaunch out;
  out.publisher = fused_batch_publisher(n, is_owner);
  out.published = publish(out.publisher, &out.publish_error);
  if (!out.published) return out;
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
