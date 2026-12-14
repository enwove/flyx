// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The mapped experts' decode route counts kept between runs on this machine (expert_profile): the file a model's
// experts name, its bytes, and where it is.  Nothing here touches the device.
#pragma once

#include "flyx/backend_abi.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace flyx::cuda {

// One layer's scores by logical expert, and the gate|up and down weights that name the layer.
struct ProfileLayer {
  std::pair<int, int> weights;
  std::vector<uint64_t> scores;
};

uint64_t add_routes(uint64_t a, uint64_t b);
constexpr uint64_t kFingerprintSeed = 14695981039346656037ull;
// FNV-1a over 8-byte words, the tail's bytes zero-padded.
uint64_t fingerprint_bytes(uint64_t h, const void* data, size_t bytes);
// A tensor's part of the fingerprint: its format, shape and size, and its bytes: all of them (whole), else the first
// and last 64 KiB.
uint64_t fingerprint_tensor(uint64_t h, const flyx_tensor_view* v, bool whole);
// A view a load holds in place of its file's (loader/draft_experts.h: draft-only experts in another block type), read
// by fingerprint_tensor as that file's view, so a model's profiles keep their names whatever type those are held in,
// and an estimate (whose views still point at the file's bytes) names the ones its open reads.  source null forgets.
void hold_view_source(const flyx_tensor_view* held, const flyx_tensor_view* source);

std::filesystem::path expert_profile_folder(const std::string& option);
std::filesystem::path expert_profile_file(const std::filesystem::path& folder, uint64_t fingerprint);

// A header (magic, version, layer count, fingerprint), then each layer's weights, expert count and scores.
std::string encode_expert_profile(uint64_t fingerprint, const std::vector<ProfileLayer>& layers);
// The scores into layers, whose weights and expert counts say what the model has; false, and layers as they were,
// unless the bytes are a whole profile of this fingerprint and these layers.
bool decode_expert_profile(const std::string& bytes, uint64_t fingerprint, std::vector<ProfileLayer>* layers);

bool load_expert_profile(const std::filesystem::path& file, uint64_t fingerprint, std::vector<ProfileLayer>* layers);
// Merge new counts with the current file atomically. On success return the new totals in increments;
// on contention or I/O failure leave the increments with the caller for a later retry.
bool merge_expert_profile(const std::filesystem::path& file, uint64_t fingerprint,
                          std::vector<ProfileLayer>* increments) noexcept;
// Monotonically incremented after every successful merge_expert_profile() in this process.
uint64_t expert_profile_generation() noexcept;

// One layer's planner distribution from the profile (flyx_backend_api::expert_prior_scores): its file counts `local`
// plus `prior` times prior_weight (the placement's own blend; prior empty: local alone), normalized over the layer's
// experts.  Empty where local holds no route (the caller keeps its own seed) or prior's size is not local's.
std::vector<double> profile_planner_scores(std::span<const uint64_t> local, std::span<const uint16_t> prior,
                                           uint64_t prior_weight);
// A request window's decode routes by expert from a cumulative device counter read at its start (base) and end (cur):
// cur - base where the counter grew, 0 where it went back (a reset or a wrap is never counted, nor counted twice).
// Returns the window's routes; false sizes leave out untouched and return 0.
uint64_t decode_window_routes(std::span<const uint32_t> base, std::span<const uint32_t> cur, std::vector<uint64_t>* out);

// Per-model decode expert routing profile for the unified paged path: fingerprints the model's MoE layers at skeleton
// open, loads the machine's v2 profile blended with model priors for the planner (expert_prior_scores), and merges
// request-window decode route increments back to disk (paged::profile_request_boundary).  Pure host C++; no device.
class DecodeExpertProfile {
 public:
  static constexpr uint64_t kPriorWeight = 2;

  void describe_layer(bool enabled, const std::string& profile_option, bool verbose, bool log_router, int gate,
                      int down, size_t n_experts, const std::array<const flyx_tensor_view*, 4>& views,
                      const flyx_tensor_view* up_view, const uint16_t* expert_prior);
  void load_profile();
  bool profile_scores(std::pair<int, int> weights, double* out, size_t n) const;
  bool profile_recording() const { return enabled_ && !folder_.empty(); }
  bool add_profile_routes(std::pair<int, int> weights, std::span<const uint64_t> routes);
  bool flush_profile();

 private:
  struct LayerState {
    std::vector<uint64_t> unsaved;
    std::vector<uint16_t> prior;
    std::vector<double> profile_blend;
    uint64_t profile_local = 0;
    explicit LayerState(size_t n = 0) : unsaved(n, 0) {}
  };

  mutable std::mutex mutex_;
  std::mutex save_mu_;
  std::map<std::pair<int, int>, LayerState> layers_;
  std::filesystem::path folder_;
  uint64_t fingerprint_ = kFingerprintSeed;
  bool enabled_ = false;
  bool verbose_ = false;
};

}  // namespace flyx::cuda
