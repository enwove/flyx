// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the C API's handles hold and the Request a flyx_request builds (core/exec/capi.cpp), for capi_test to look
// behind the public header (include/flyx/flyx.h): no embedder includes this.
#pragma once

#include <memory>
#include <string>

#include "core/exec/engine.h"
#include "core/exec/request.h"
#include "core/session/session.h"
#include "flyx/flyx.h"

// The engine is shared by its handle and every session made from it, so
// flyx_unload() with sessions still open only drops the handle's
// reference: the model is freed when the last session goes.
struct flyx_engine {
  std::shared_ptr<flyx::Engine> e = std::make_shared<flyx::Engine>();
};
struct flyx_session {
  std::shared_ptr<flyx::Engine> engine;  // declared first: destroyed after the session
  std::unique_ptr<flyx::Session> s;
};

namespace flyx {

// The request `req` asks of session `s`, as flyx_generate, flyx_score and flyx_capture_activations run it; false and
// `msg` for a field the C API refuses.
bool build_capi_request(flyx_session* s, const flyx_request* req, Request* out, std::string* msg);

}  // namespace flyx
