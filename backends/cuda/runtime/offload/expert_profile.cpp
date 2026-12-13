// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/expert_profile.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <unordered_map>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace flyx::cuda {
namespace {
constexpr char kMagic[8] = {'F', 'L', 'Y', 'X', 'E', 'X', 'P', '1'};
constexpr uint32_t kVersion = 2;
constexpr size_t kEdge = 64u << 10;
// Serializes read/add/rename across engines and processes. The OS releases the lock on exit. It never waits: a lock
// another engine holds (or one a suspended process or a stalled network share keeps) is contention, and the caller
// keeps its counts for a later merge.  The empty `.lock` file stays beside the profile: removing it after the release
// would let a third engine create and lock a new one while a second still holds the old, two merges at once.
class ProfileLock {
 public:
  explicit ProfileLock(std::filesystem::path path) {
    path += ".lock";
#ifdef _WIN32
    handle_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                          OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    OVERLAPPED range{};
    if (held() && !LockFileEx(handle_, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &range)) {
      CloseHandle(handle_);
      handle_ = INVALID_HANDLE_VALUE;
    }
#else
    fd_ = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd_ < 0) return;
    int rc;
    do { rc = flock(fd_, LOCK_EX | LOCK_NB); } while (rc != 0 && errno == EINTR);
    if (rc != 0) {
      ::close(fd_);
      fd_ = -1;
    }
#endif
  }
  ProfileLock(const ProfileLock&) = delete;
  ProfileLock& operator=(const ProfileLock&) = delete;
#ifdef _WIN32
  ~ProfileLock() { if (held()) CloseHandle(handle_); }
  bool held() const { return handle_ != INVALID_HANDLE_VALUE; }
 private:
  HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
  ~ProfileLock() { if (held()) ::close(fd_); }
  bool held() const { return fd_ >= 0; }
 private:
  int fd_ = -1;
#endif
};

size_t file_size_for(const std::vector<ProfileLayer>& layers) {
  size_t size = 32;  // header and checksum
  for (const auto& layer : layers) size += 16 + sizeof(uint64_t) * layer.scores.size();
  return size;
}

std::atomic<uint64_t> g_profile_generation{0};
}  // namespace

uint64_t expert_profile_generation() noexcept {
  return g_profile_generation.load(std::memory_order_acquire);
}

uint64_t add_routes(uint64_t a, uint64_t b) {
  return a + std::min(UINT64_MAX - a, b);
}

// The counts summed as read_profile ranks by them (add_routes, saturating), then each over their sum.
std::vector<double> profile_planner_scores(std::span<const uint64_t> local, std::span<const uint16_t> prior,
                                           uint64_t prior_weight) {
  if (local.empty() || (!prior.empty() && prior.size() != local.size())) return {};
  uint64_t routes = 0;
  for (const uint64_t n : local) routes = add_routes(routes, n);
  if (!routes) return {};
  std::vector<double> out(local.size());
  double sum = 0;
  for (size_t e = 0; e < local.size(); ++e) {
    const uint64_t blended = prior.empty() ? local[e] : add_routes(local[e], uint64_t(prior[e]) * prior_weight);
    out[e] = double(blended);
    sum += out[e];
  }
  for (double& p : out) p /= sum;
  return out;
}

uint64_t decode_window_routes(std::span<const uint32_t> base, std::span<const uint32_t> cur, std::vector<uint64_t>* out) {
  if (!out || base.size() != cur.size() || out->size() != cur.size()) return 0;
  uint64_t routes = 0;
  for (size_t e = 0; e < cur.size(); ++e) {
    const uint64_t delta = cur[e] >= base[e] ? uint64_t(cur[e] - base[e]) : 0;
    (*out)[e] = delta;
    routes += delta;
  }
  return routes;
}

uint64_t fingerprint_bytes(uint64_t h, const void* data, size_t bytes) {
  const auto* p = static_cast<const unsigned char*>(data);
  size_t i = 0;
  // Whole words by a copy of a fixed size, which the compiler makes one load: with the size min(8, left) MSVC called
  // memcpy for each word (Qwen4-35B-A3B's 86 MB fingerprint: 9.7 ms in place of about 14).
  for (; bytes - i >= 8; i += 8) {
    uint64_t word;
    std::memcpy(&word, p + i, 8);
    h = (h ^ word) * 1099511628211ull;
  }
  if (i < bytes) {
    uint64_t word = 0;
    std::memcpy(&word, p + i, bytes - i);
    h = (h ^ word) * 1099511628211ull;
  }
  return h;
}

namespace {
std::mutex& view_sources_mutex() {
  static std::mutex mu;
  return mu;
}
std::unordered_map<const flyx_tensor_view*, const flyx_tensor_view*>& view_sources() {
  static std::unordered_map<const flyx_tensor_view*, const flyx_tensor_view*> sources;
  return sources;
}
}  // namespace

void hold_view_source(const flyx_tensor_view* held, const flyx_tensor_view* source) {
  std::lock_guard lock(view_sources_mutex());
  if (source)
    view_sources()[held] = source;
  else
    view_sources().erase(held);
}

uint64_t fingerprint_tensor(uint64_t h, const flyx_tensor_view* v, bool whole) {
  if (!v) return h;
  {
    std::lock_guard lock(view_sources_mutex());
    if (const auto it = view_sources().find(v); it != view_sources().end()) v = it->second;
  }
  const int64_t meta[6] = {v->dtype, v->ndim, v->shape[0], v->shape[1], v->shape[2], int64_t(v->nbytes)};
  h = fingerprint_bytes(h, meta, sizeof(meta));
  if (!v->data) return h;
  const auto* bytes = static_cast<const unsigned char*>(v->data);
  if (whole || v->nbytes <= 2 * kEdge) return fingerprint_bytes(h, bytes, v->nbytes);
  h = fingerprint_bytes(h, bytes, kEdge);
  return fingerprint_bytes(h, bytes + v->nbytes - kEdge, kEdge);
}

std::filesystem::path expert_profile_folder(const std::string& option) {
  namespace fs = std::filesystem;
  if (option == "0") return {};
  if (option != "auto") return fs::path(std::u8string(option.begin(), option.end()));
  auto set = [](const auto* value) { return value && *value ? fs::path(value) : fs::path(); };
#if defined(_WIN32)
  fs::path base = set(_wgetenv(L"LOCALAPPDATA"));
  if (base.empty() && !set(_wgetenv(L"USERPROFILE")).empty())
    base = set(_wgetenv(L"USERPROFILE")) / "AppData" / "Local";
#else
  fs::path base = set(std::getenv("XDG_CACHE_HOME"));
  if (base.empty() && !set(std::getenv("HOME")).empty()) base = set(std::getenv("HOME")) / ".cache";
#endif
  return base.empty() ? fs::path() : base / "flyx" / "expert_profiles";
}

std::filesystem::path expert_profile_file(const std::filesystem::path& folder, uint64_t fingerprint) {
  char name[32];
  std::snprintf(name, sizeof(name), "v%u-%016llx.bin", kVersion, static_cast<unsigned long long>(fingerprint));
  return folder / name;
}

std::string encode_expert_profile(uint64_t fingerprint, const std::vector<ProfileLayer>& layers) {
  std::string bytes(kMagic, sizeof(kMagic));
  auto put = [&](const auto& value) { bytes.append(reinterpret_cast<const char*>(&value), sizeof(value)); };
  put(kVersion);
  put(uint32_t(layers.size()));
  put(fingerprint);
  for (const auto& layer : layers) {
    put(int32_t(layer.weights.first));
    put(int32_t(layer.weights.second));
    put(uint32_t(layer.scores.size()));
    put(uint32_t(0));
    bytes.append(reinterpret_cast<const char*>(layer.scores.data()), layer.scores.size() * sizeof(uint64_t));
  }
  put(fingerprint_bytes(kFingerprintSeed, bytes.data(), bytes.size()));
  return bytes;
}

bool decode_expert_profile(const std::string& bytes, uint64_t fingerprint, std::vector<ProfileLayer>* layers) {
  if (bytes.size() != file_size_for(*layers)) return false;
  size_t at = 0;
  auto get = [&](auto* value) {
    if (bytes.size() - at < sizeof(*value)) return false;
    std::memcpy(value, bytes.data() + at, sizeof(*value));
    at += sizeof(*value);
    return true;
  };
  if (bytes.size() < sizeof(kMagic) || std::memcmp(bytes.data(), kMagic, sizeof(kMagic))) return false;
  at = sizeof(kMagic);
  uint32_t version = 0, count = 0;
  uint64_t print = 0;
  if (!get(&version) || version != kVersion || !get(&count) || count != layers->size() || !get(&print) ||
      print != fingerprint)
    return false;
  std::vector<std::vector<uint64_t>> scores;
  for (const auto& layer : *layers) {
    int32_t gate = 0, down = 0;
    uint32_t n = 0, pad = 0;
    if (!get(&gate) || !get(&down) || !get(&n) || !get(&pad) || gate != layer.weights.first ||
        down != layer.weights.second || n != layer.scores.size() || (bytes.size() - at) / sizeof(uint64_t) < n)
      return false;
    scores.emplace_back(n);
    std::memcpy(scores.back().data(), bytes.data() + at, n * sizeof(uint64_t));
    at += n * sizeof(uint64_t);
  }
  const uint64_t expected = fingerprint_bytes(kFingerprintSeed, bytes.data(), at);
  uint64_t checksum = 0;
  if (!get(&checksum) || checksum != expected || at != bytes.size()) return false;
  for (size_t i = 0; i < scores.size(); ++i) (*layers)[i].scores = std::move(scores[i]);
  return true;
}

bool load_expert_profile(const std::filesystem::path& file, uint64_t fingerprint, std::vector<ProfileLayer>* layers) {
  // Bound the read by the model, even when a corrupt file declares an enormous layer or has a long tail.
  std::ifstream in(file, std::ios::binary | std::ios::ate);
  const size_t size = file_size_for(*layers);
  if (!in || in.tellg() != std::streamoff(size)) return false;
  std::string bytes(size, '\0');
  in.seekg(0);
  return in.read(bytes.data(), std::streamsize(size)) && decode_expert_profile(bytes, fingerprint, layers);
}

bool merge_expert_profile(const std::filesystem::path& file, uint64_t fingerprint,
                          std::vector<ProfileLayer>* increments) noexcept {
  namespace fs = std::filesystem;
  try {
    std::error_code ec;
    fs::create_directories(file.parent_path(), ec);
    if (ec) return false;
    ProfileLock lock(file);
    if (!lock.held()) return false;
    auto totals = *increments;
    if (load_expert_profile(file, fingerprint, &totals))
      for (size_t i = 0; i < totals.size(); ++i)
        for (size_t e = 0; e < totals[i].scores.size(); ++e)
          totals[i].scores[e] = add_routes(totals[i].scores[e], (*increments)[i].scores[e]);
    const auto bytes = encode_expert_profile(fingerprint, totals);
    auto partial = file;
    partial += ".new";
    std::ofstream out(partial, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), std::streamsize(bytes.size()));
    out.close();
    if (out) fs::rename(partial, file, ec);
    if (!out || ec) {
      fs::remove(partial, ec);
      return false;
    }
    g_profile_generation.fetch_add(1, std::memory_order_release);
    *increments = std::move(totals);
    return true;
  } catch (...) {
    return false;
  }
}

void DecodeExpertProfile::describe_layer(bool enabled, const std::string& profile_option, bool verbose, bool log_router,
                                         int gate, int down, size_t n_experts,
                                         const std::array<const flyx_tensor_view*, 4>& views,
                                         const flyx_tensor_view* up_view, const uint16_t* expert_prior) {
  verbose_ = verbose;
  auto [it, added] = layers_.try_emplace({gate, down}, n_experts);
  if (!added) return;
  LayerState& h = it->second;
  enabled_ = enabled && profile_option != "0";
  if (enabled_) {
    folder_ = expert_profile_folder(profile_option);
    if (expert_prior && std::any_of(expert_prior, expert_prior + n_experts, [](uint16_t v) { return v != 0; }))
      h.prior.assign(expert_prior, expert_prior + n_experts);
    if (verbose_ && log_router) {
      const uint64_t router = fingerprint_tensor(fingerprint_tensor(kFingerprintSeed, views[0], true), views[1], true);
      std::fprintf(stderr, "flyx-cuda: expert router %d %d %016llx\n", gate, down,
                   static_cast<unsigned long long>(router));
    }
  }
  if (!folder_.empty()) {
    for (size_t i = 0; i < views.size(); ++i) fingerprint_ = fingerprint_tensor(fingerprint_, views[i], i < 2);
    fingerprint_ = fingerprint_tensor(fingerprint_, up_view, false);
  }
}

void DecodeExpertProfile::load_profile() {
  if (!profile_recording() || layers_.empty()) return;
  std::vector<ProfileLayer> file_layers;
  file_layers.reserve(layers_.size());
  for (const auto& [weights, h] : layers_) file_layers.push_back({weights, std::vector<uint64_t>(h.unsaved.size(), 0)});
  const auto file = expert_profile_file(folder_, fingerprint_);
  const bool read = load_expert_profile(file, fingerprint_, &file_layers);
  const bool every_prior =
      std::all_of(layers_.begin(), layers_.end(), [](const auto& entry) { return !entry.second.prior.empty(); });
  uint64_t local_slots = 0;
  size_t with_routes = 0;
  {
    std::lock_guard lock(mutex_);
    size_t i = 0;
    for (auto& [_, h] : layers_) {
      const auto& local = file_layers[i++].scores;
      h.profile_local = 0;
      for (const uint64_t n : local) h.profile_local = add_routes(h.profile_local, n);
      h.profile_blend = profile_planner_scores(
          local, every_prior ? std::span<const uint16_t>(h.prior) : std::span<const uint16_t>(), kPriorWeight);
      if (h.profile_blend.empty()) continue;
      local_slots = add_routes(local_slots, h.profile_local);
      ++with_routes;
    }
  }
  if (verbose_)
    std::fprintf(stderr,
                 "flyx-cuda: %s decode expert profile %s for the planner (%llu local routed slots in %zu of %zu "
                 "layers)\n",
                 !read ? "no" : !local_slots ? "empty" : every_prior ? "loaded blended" : "loaded local",
                 file.filename().string().c_str(), static_cast<unsigned long long>(local_slots), with_routes,
                 layers_.size());
}

bool DecodeExpertProfile::profile_scores(std::pair<int, int> weights, double* out, size_t n) const {
  if (!out || !n) return false;
  std::lock_guard lock(mutex_);
  const auto it = layers_.find(weights);
  if (it == layers_.end() || it->second.profile_blend.size() != n) return false;
  std::copy(it->second.profile_blend.begin(), it->second.profile_blend.end(), out);
  return true;
}

bool DecodeExpertProfile::add_profile_routes(std::pair<int, int> weights, std::span<const uint64_t> routes) {
  std::lock_guard lock(mutex_);
  const auto it = layers_.find(weights);
  if (it == layers_.end() || it->second.unsaved.size() != routes.size()) return false;
  LayerState& h = it->second;
  bool added = false;
  for (size_t e = 0; e < routes.size(); ++e) {
    if (!routes[e]) continue;
    h.unsaved[e] = add_routes(h.unsaved[e], routes[e]);
    added = true;
  }
  return added;
}

bool DecodeExpertProfile::flush_profile() {
  if (!profile_recording()) return false;
  std::lock_guard saving(save_mu_);
  std::vector<ProfileLayer> taken;
  {
    std::lock_guard lock(mutex_);
    taken.reserve(layers_.size());
    for (const auto& [weights, h] : layers_) taken.push_back({weights, h.unsaved});
  }
  auto totals = taken;
  if (!merge_expert_profile(expert_profile_file(folder_, fingerprint_), fingerprint_, &totals)) return false;
  std::lock_guard lock(mutex_);
  size_t i = 0;
  for (auto& [_, h] : layers_) {
    const auto& saved = taken[i++].scores;
    for (size_t e = 0; e < h.unsaved.size(); ++e) h.unsaved[e] -= std::min(h.unsaved[e], saved[e]);
  }
  return true;
}

}  // namespace flyx::cuda
