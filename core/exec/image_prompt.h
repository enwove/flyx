// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A chat prompt with images, as tokens: the text's around each image's own.
#pragma once

#include <string>

#include "core/exec/engine.h"
#include "core/interfaces/chat.h"
#include "core/session/session.h"

namespace flyx {

struct PreparedRequest;

// Fills in out->gen's prompt with its images' rows and positions, its checkpoints, and out->images.  false with *err
// where an image cannot go into the prompt (out->invalid: the request's fault).
bool prepare_image_prompt(const Engine& e, const Session& s, const interfaces::RenderedChat& rc, PreparedRequest* out,
                          std::string* err);

}  // namespace flyx
