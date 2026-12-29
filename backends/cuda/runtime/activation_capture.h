// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a prompt pass copies of its activations for the caller (flyx_prefill_input::capture).
#pragma once

#include "backends/cuda/backend.h"

#include <string>
#include <vector>

namespace flyx::cuda {

// False, and why, for a capture the model's blocks cannot give.
bool validate_capture(const flyx_bmodel* m, const flyx_activation_capture* cap, std::string* err);

// One pass's capture: the sequence's scratch holds it from begin() until this ends.
class PassCapture {
 public:
  PassCapture() = default;
  ~PassCapture();
  PassCapture(const PassCapture&) = delete;
  PassCapture& operator=(const PassCapture&) = delete;

  // Lays out the captured rows of a pass whose sub-passes begin at `bounds` (then its end), and queues their indices.
  // Null: it computes none of the positions.
  const CaptureRun* begin(flyx_seq* s, const flyx_activation_capture& cap, const std::vector<int>& bounds);
  // Queues the copies to the caller's buffers.
  void read_back() const;
  bool active() const { return run_.n_matched > 0; }

 private:
  size_t add_hooks(const flyx_bmodel* m, const flyx_activation_capture& cap);
  void place_hooks(uint8_t* at);

  flyx_seq* seq_ = nullptr;  // whose scratch is taken
  CaptureRun run_;
  std::vector<int32_t> src_rows_, dst_rows_;  // read by the copies queued on the stream
};

}  // namespace flyx::cuda
