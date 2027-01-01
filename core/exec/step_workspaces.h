// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The temporary device memory of a manifest's prefill steps, as the open backend states it
// (flyx_backend_api::prefill_step_workspaces).  The models state none: how wide a step's blocks stage and split their
// rows is the backend's, its kernels', its options' and its GPU's.  A decode round's steps have none of their own: a
// round runs in its session's row buffers, which the session's size holds.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

class StepWorkspaces {
 public:
  // The steps of a prefill pass of `pass_rows` rows when they run `rows` of them; an error's reason, or "".
  using Ask = std::function<std::string(int32_t rows, int32_t pass_rows, std::vector<flyx_step_workspace>* steps)>;
  // Asks the model `m` open on `api` about the steps of its prefill program; none where the backend carves none.
  static Ask of_backend(const flyx_backend_api* api, flyx_bmodel* m, std::vector<flyx_node> prefill_program);

  // The model now open; no `ask`: its backend carves no workspace.  Forgets the last one's.
  void open(Ask ask);

  // States the workspace of each prefill step of `m`; false with *err, `m` as it was, where the backend refuses a
  // width.  A width is asked once.  Any thread, between one open() and the next.
  bool state(interfaces::ResourceManifest* m, std::string* err) const;

 private:
  // What each step carves at one width: a layer's by its visit, another's by its kind.
  struct Width {
    std::vector<uint64_t> visit, kind;
    uint64_t of(const interfaces::ResourceStep& step) const;
  };
  const Width* at(int32_t rows, int32_t pass_rows, std::string* err) const;

  Ask ask_;
  mutable std::mutex mu_;
  mutable std::map<std::pair<int32_t, int32_t>, Width> widths_;  // asked before (entries stay where they are)
};

}  // namespace flyx::exec
