// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

namespace flyx::cuda {

// One cache per probe. Bulk has no shape, while scattered QSA reads key on the tile geometry as well as the link.
// The callback runs with device current and releases its CUDA resources before the caller's device is restored.
// No status means the device could not be identified or selected. Failed measurements can be retried.
class HostLinkRateCache {
 public:
  using Shape = std::array<int, 5>;
  std::optional<int> measure(int device, const Shape& shape, double* bytes_per_ms,
                             const std::function<int(double*)>& probe);

 private:
  std::mutex mutex_;
  std::map<std::pair<std::string, Shape>, double> rates_;
};

// The fastest of three event-timed pinned H2D copies after a warmup, in bytes/ms. Try 64 MiB, then 16 MiB.
// Keep the first successful measurement per link for the process. Zero means the rate is unavailable.
double host_copy_bytes_per_ms(int device);

}  // namespace flyx::cuda
