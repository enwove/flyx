// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/ddr_envelope.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_map>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "core/interfaces/atomic_file.h"

namespace flyx::cuda {
cudaError_t ddr_mapped_read(const void*, size_t, unsigned*, int, cudaStream_t);
namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
// A quarter GiB revisits enough cache lines on X3D parts to overstate the CPU's DDR rate.
constexpr size_t kGpuBytes = 128u << 20, kCpuBytes = size_t(1) << 30;
constexpr size_t kChunk = 8192;  // 64 KiB before checking for stop and publishing progress

struct GpuScan {
  cudaStream_t stream{};
  cudaEvent_t begin{}, end{};
  void *host{}, *mapped{};
  unsigned* check{};
  int sms = 0;
  ~GpuScan() {
    if (stream) cudaStreamSynchronize(stream);
    if (begin) cudaEventDestroy(begin);
    if (end) cudaEventDestroy(end);
    if (check) cudaFree(check);
    if (host) cudaFreeHost(host);
    if (stream) cudaStreamDestroy(stream);
  }
  void init(int sm_count) {
    sms = sm_count;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CK(cudaEventCreate(&begin));
    CK(cudaEventCreateWithFlags(&end, cudaEventBlockingSync));
    CK(cudaHostAlloc(&host, kGpuBytes, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&mapped, host, 0));
    std::fill_n(static_cast<unsigned*>(host), kGpuBytes / sizeof(unsigned), 1u);
    CK(cudaMalloc(&check, sizeof(*check)));
  }
  double run(int passes) {
    CK(cudaMemsetAsync(check, 0, sizeof(*check), stream));
    CK(cudaEventRecord(begin, stream));
    for (int i = 0; i < passes; ++i) CK(ddr_mapped_read(mapped, kGpuBytes, check, sms, stream));
    CK(cudaEventRecord(end, stream));
    CK(cudaEventSynchronize(end));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, begin, end));
    unsigned sum = 0;
    CK(cudaMemcpy(&sum, check, sizeof(sum), cudaMemcpyDeviceToHost));
    if (!(ms > 0) || sum != unsigned(passes * (kGpuBytes / sizeof(unsigned))))
      throw std::runtime_error("mapped read checksum or duration");
    return passes * kGpuBytes / (ms * 0.001);
  }
};

struct alignas(64) Progress {
  std::atomic<uint64_t> bytes{0};
  uint64_t sum = 0;
};

class CpuScan {
 public:
  CpuScan(const std::vector<uint64_t>& data, int n) : progress_(n) {
    // Each worker cycles through disjoint whole chunks. Start-up and teardown are outside both timings.
    const size_t chunks = data.size() / kChunk;
    try {
      for (int t = 0; t < n; ++t) workers_.emplace_back([&, n, t, chunks] {
        const size_t first = chunks * t / n, limit = chunks * (t + 1) / n;
        size_t pos = first;
        uint64_t sum = 0, bytes = 0;
        while (!stop_.load(std::memory_order_relaxed)) {
          const auto* begin = data.data() + pos * kChunk;
          for (size_t i = 0; i < kChunk; ++i) sum += begin[i];
          progress_[t].bytes.store(bytes += kChunk * sizeof(uint64_t), std::memory_order_relaxed);
          if (++pos == limit) pos = first;
        }
        progress_[t].sum = sum;
      });
    } catch (...) { stop(); throw; }
    for (auto& p : progress_) while (!p.bytes.load(std::memory_order_relaxed)) std::this_thread::yield();
  }
  ~CpuScan() { stop(); }
  void stop() {
    stop_ = true;
    for (auto& t : workers_) if (t.joinable()) t.join();
  }
  bool checked() const {
    for (const auto& p : progress_) if (p.sum != p.bytes.load() / sizeof(uint64_t)) return false;
    return true;
  }
  template<class F> double rate(F during) {
    auto bytes = [&] {
      uint64_t b = 0;
      for (auto& p : progress_) b += p.bytes.load(std::memory_order_relaxed);
      return b;
    };
    const auto begin = Clock::now();
    const uint64_t first = bytes();
    during();
    const uint64_t count = bytes() - first;
    return count / std::chrono::duration<double>(Clock::now() - begin).count();
  }
 private:
  std::vector<Progress> progress_;
  std::vector<std::thread> workers_;
  std::atomic<bool> stop_{false};
};

std::vector<int> thread_counts(int n) {
  // Include the lead-reserved pool size as well as the RFC points.
  std::vector<int> counts{1, std::min(n, 2), (n + 1) / 2, std::max(1, n - 1), n};
  std::sort(counts.begin(), counts.end());
  counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
  return counts;
}

DdrEnvelope measure(int sms, const std::vector<int>& counts) {
  GpuScan gpu;
  gpu.init(sms);
  std::vector<uint64_t> cpu(kCpuBytes / sizeof(uint64_t), 1);
  const double warm = gpu.run(1);
  const int passes = std::clamp(int(std::ceil(.025 * warm / kGpuBytes)), 1, 128);
  DdrEnvelope result;
  result.points.push_back({0, gpu.run(passes), 0, 0});
  for (const int n : counts) {
    CpuScan workers(cpu, n);
    std::this_thread::sleep_for(4ms);
    DdrPoint p{n};
    p.cpu_alone = workers.rate([] { std::this_thread::sleep_for(25ms); });
    p.cpu_read = workers.rate([&] { p.gpu_read = gpu.run(passes); });
    workers.stop();
    if (!workers.checked() || p.cpu_read <= 0 || p.cpu_alone <= 0) throw std::runtime_error("CPU read checksum or duration");
    result.points.push_back(p);
  }
  return result;
}

std::string profile_link(const cudaDeviceProp& gpu) {
#ifdef __linux__
  // Do not initialize NVML or query live utilization just to locate a cached envelope.
  char bdf[32];
  std::snprintf(bdf, sizeof(bdf), "%04x:%02x:%02x.0", gpu.pciDomainID, gpu.pciBusID, gpu.pciDeviceID);
  std::error_code ec;
  const auto dev = std::filesystem::canonical(std::filesystem::path("/sys/bus/pci/devices") / bdf, ec);
  if (!ec) {
    std::ifstream width(dev / "current_link_width"), endpoint(dev / "max_link_speed");
    std::ifstream upstream(dev.parent_path() / "max_link_speed");
    int lanes = 0;
    std::string gpu_rate, upstream_rate;
    if (width >> lanes && lanes > 0 && std::getline(endpoint, gpu_rate)) {
      std::getline(upstream, upstream_rate);
      return std::to_string(lanes) + "/" + gpu_rate + "/" + upstream_rate;
    }
  }
#else
  (void)gpu;
#endif
  flyx_device_stats stats{};
  device_stats(&stats);
  return std::to_string(stats.pcie_width);
}

DdrEnvelope cached(const std::filesystem::path& file, uint64_t key, const std::vector<int>& counts) {
  const auto text = interfaces::read_small_file(file, 64u << 10);
  if (!text) return {};
  const std::string& body = *text;
  const auto pos = body.rfind("sum ");
  if (pos == std::string::npos) return {};
  std::istringstream trailer(body.substr(pos + 4));
  uint64_t sum = 0;
  if (!(trailer >> std::hex >> sum) || !(trailer >> std::ws).eof() ||
      sum != fingerprint_bytes(key, body.data(), pos)) return {};
  std::istringstream rows(body.substr(0, pos));
  rows.imbue(std::locale::classic());
  DdrEnvelope envelope;
  for (size_t i = 0; i <= counts.size(); ++i) {
    DdrPoint p;
    if (!(rows >> p.cpu_threads >> p.gpu_read >> p.cpu_read >> p.cpu_alone) ||
        p.cpu_threads != (i ? counts[i - 1] : 0) || !std::isfinite(p.gpu_read) || !(p.gpu_read > 0) ||
        !std::isfinite(p.cpu_read) || !std::isfinite(p.cpu_alone) ||
        (i ? !(p.cpu_read > 0 && p.cpu_alone > 0) : (p.cpu_read != 0 || p.cpu_alone != 0))) return {};
    envelope.points.push_back(p);
  }
  return (rows >> std::ws).eof() ? envelope : DdrEnvelope{};
}

void save(const std::filesystem::path& file, uint64_t key, const DdrEnvelope& envelope) {
  std::ostringstream encoded;
  encoded.imbue(std::locale::classic());
  encoded << std::setprecision(12);
  for (const auto& p : envelope.points)
    encoded << p.cpu_threads << ' ' << p.gpu_read << ' ' << p.cpu_read << ' ' << p.cpu_alone << '\n';
  const std::string body = encoded.str();
  encoded << "sum " << std::hex << fingerprint_bytes(key, body.data(), body.size()) << '\n';
  (void)interfaces::write_file_atomic(file, encoded.str());
}

std::mutex g_ddr_memo_mu;
std::unordered_map<std::string, DdrEnvelope> g_ddr_memo;
std::atomic<uint64_t> g_ddr_measure_count{0};

struct DdrLookupKey {
  int sm_count = 0;
  std::vector<int> counts;
  uint64_t key = 0;
  std::filesystem::path folder;
  std::string memo_key;
};

DdrLookupKey ddr_lookup_key(const BackendOptions& o) {
  int device = 0, driver = 0;
  cudaDeviceProp p{};
  CK(cudaGetDevice(&device));
  CK(cudaGetDeviceProperties(&p, device));
  CK(cudaDriverGetVersion(&driver));
  // The CPU as the core's ledger gives it (BackendOptions::cpu_brand, cpu_quota_milli; core/resources): the
  // physical cores of this process's affinity within its quota, rounded down.
  const int cores = cpu_pool_threads(nullptr), logical = int(std::max(1u, std::thread::hardware_concurrency()));
  const double quota = o.cpu_quota_milli > 0 ? o.cpu_quota_milli / 1000.0 : 0.0;
  const int n = std::max(1, std::min(cores, quota > 0 ? std::max(1, int(quota)) : logical));
  DdrLookupKey out;
  out.sm_count = p.multiProcessorCount;
  out.counts = thread_counts(n);
  std::ostringstream machine;
  machine.imbue(std::locale::classic());
  machine.write(p.uuid.bytes, sizeof(p.uuid.bytes));
  machine << p.pciDomainID << '/' << p.pciBusID << '/' << p.pciDeviceID << '|' << driver << '|'
          << profile_link(p) << '|' << o.cpu_brand << '|' << n << '|' << logical << '|' << quota;
  const auto id = machine.str();
  out.key = fingerprint_bytes(kFingerprintSeed, id.data(), id.size());
  out.folder = expert_path_folder(o.expert_path_cache);
  out.memo_key = std::to_string(out.key) + "|" + out.folder.string();
  return out;
}
}  // namespace

uint64_t ddr_envelope_measure_count() { return g_ddr_measure_count.load(std::memory_order_relaxed); }

int cached_ddr_envelope_available(const BackendOptions& o) {
  try {
    const DdrLookupKey k = ddr_lookup_key(o);
    {
      std::lock_guard<std::mutex> lock(g_ddr_memo_mu);
      if (const auto it = g_ddr_memo.find(k.memo_key); it != g_ddr_memo.end() && !it->second.points.empty()) return 1;
    }
    const auto file = k.folder.empty() ? k.folder : k.folder / ("ddr-v2-" + std::to_string(k.key) + ".txt");
    if (file.empty()) return -1;
    const DdrEnvelope envelope = cached(file, k.key, k.counts);
    return !envelope.points.empty() ? 1 : -1;
  } catch (...) {
    cudaGetLastError();
    return -1;
  }
}

DdrEnvelope machine_ddr_envelope(const BackendOptions& o, bool verbose) {
  try {
    const auto start = Clock::now();
    const DdrLookupKey k = ddr_lookup_key(o);
    DdrEnvelope envelope;
    bool hit = false;
    {
      std::lock_guard<std::mutex> lock(g_ddr_memo_mu);
      if (const auto it = g_ddr_memo.find(k.memo_key); it != g_ddr_memo.end()) {
        envelope = it->second;
        hit = !envelope.points.empty();
      }
    }
    if (!hit) {
      const auto file = k.folder.empty() ? k.folder : k.folder / ("ddr-v2-" + std::to_string(k.key) + ".txt");
      envelope = file.empty() ? DdrEnvelope{} : cached(file, k.key, k.counts);
      hit = !envelope.points.empty();
      if (!hit) {
        g_ddr_measure_count.fetch_add(1, std::memory_order_relaxed);
        envelope = measure(k.sm_count, k.counts);
        if (!file.empty()) save(file, k.key, envelope);
      }
      if (!envelope.points.empty()) {
        std::lock_guard<std::mutex> lock(g_ddr_memo_mu);
        g_ddr_memo[k.memo_key] = envelope;
      }
    }
    if (verbose) {
      std::fprintf(stderr, "flyx-cuda: DDR envelope %s in %.3f ms\n", hit ? "cached" : "measured",
                   std::chrono::duration<double, std::milli>(Clock::now() - start).count());
      for (const auto& point : envelope.points)
        std::fprintf(stderr, "flyx-cuda: DDR threads=%d gpu=%.3f cpu=%.3f cpu_alone=%.3f GB/s\n",
          point.cpu_threads, point.gpu_read / 1e9, point.cpu_read / 1e9, point.cpu_alone / 1e9);
    }
    return envelope;
  } catch (const std::exception& e) {
    cudaGetLastError();
    if (verbose) std::fprintf(stderr, "flyx-cuda: DDR envelope unavailable: %s\n", e.what());
    return {};
  }
}
}  // namespace flyx::cuda
