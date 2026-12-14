// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "core/os/os.h"
#include "nlohmann/json.hpp"

namespace flyx::test {

// Keep the file alive through Engine::load. Parallel CTest processes and concurrent
// loads in one process must never replace each other's plans.
class PlacementPlan {
 public:
  using Json = nlohmann::json;
  PlacementPlan(int rows, const Json& rules, int group = 8, int sub_rows = 0) {
    static std::atomic<unsigned> seq{0};
    path_ = std::filesystem::temp_directory_path() /
            ("flyx-placement-" + std::to_string(os::process_id()) + "-" + std::to_string(seq++) + ".json");
    Json shape = {{"rows", rows}};
    if (sub_rows) {
      shape["order"] = "layer_by_layer";
      shape["sub_rows"] = sub_rows;
    }
    std::ofstream out(path_);
    out << Json{{"shape", shape}, {"expert_group_size", group}, {"default_keep", "resident"}, {"rules", rules}};
    out.close();
    if (!out) throw std::runtime_error("cannot write " + path_.string());
  }
  PlacementPlan(const PlacementPlan&) = delete;
  PlacementPlan& operator=(const PlacementPlan&) = delete;
  ~PlacementPlan() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
  }
  std::string path() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

}  // namespace flyx::test
