// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/backend.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

namespace flyx::cuda {
namespace {
std::mutex requests_mu;
unsigned requests = 0;
uint64_t overlap = 0;
flyx_bus_bill latest{};

double cpu_seconds() {
#ifdef _WIN32
  FILETIME created, exited, kernel, user;
  if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) return -1;
  auto ticks = [](FILETIME t) { return (uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
  return (ticks(kernel) + ticks(user)) * 1e-7;
#else
  timespec ts{};
  return clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts) == 0 ? ts.tv_sec + ts.tv_nsec * 1e-9 : -1;
#endif
}

// Drain only work belonging to this sequence. The side streams can run past a node's compute work.
void fence(flyx_seq* s) {
  for (auto st : {s->st, s->stage_side.st, s->expert_side.st, s->gather_side.st, s->side.st})
    if (st) CK(cudaStreamSynchronize(st));
}
}  // namespace

flyx_bus_bill latest_bus_bill() {
  std::lock_guard lock(requests_mu);
  return latest;
}

BusBill::BusBill(int interval, uint32_t path, int hosted) : interval_(interval) {
  bill_.path = path;
  bill_.hosted_copies = hosted;
  bill_.present = 1;
  std::lock_guard lock(requests_mu);
  generation_ = overlap;
  if (requests++) ++overlap;
}

BusBill::~BusBill() {
  {
    std::lock_guard lock(mutex_);
    stop_ = true;
  }
  cv_.notify_one();
  if (poll_.joinable()) poll_.join();
  std::lock_guard lock(requests_mu);
  --requests;
}

BusBill::Stamp BusBill::read_locked() {
  const auto now = pcie_counters(last_.time == Clock::time_point{});
  const auto t = Clock::now();
  valid_ &= now.valid;
  if (last_.time != Clock::time_point{} && now.valid && counters_.valid) {
    for (int i = 0; i < 2; ++i) {
      uint64_t delta = now.value[i] - counters_.value[i];
      if (now.narrow[i]) {
        // A preempted sampler can miss a complete turn of the counter. Exclude the interval.
        valid_ &= std::chrono::duration<double>(t - last_.time).count() * counters_.max_bytes_s < 4294967296.;
        delta = uint32_t(delta);
      }
      valid_ &= now.narrow[i] == counters_.narrow[i];
      last_.bytes[i] += delta;
    }
  }
  const double cap = last_.time == Clock::time_point{} ? now.max_bytes_s : counters_.max_bytes_s;
  last_.time = t;
  counters_ = now;
  counters_.max_bytes_s = cap;
  return last_;
}

BusBill::Stamp BusBill::read() {
  std::lock_guard lock(mutex_);
  return read_locked();
}

bool BusBill::launch(bool fixed) {
  if (!launches_) {
    decode_ = read();
    cpu_start_ = cpu_seconds();
    if (counters_.valid && (counters_.narrow[0] || counters_.narrow[1])) {
      poll_ = std::thread([this] {
        std::unique_lock lock(mutex_);
        while (!cv_.wait_for(lock, std::chrono::milliseconds(4), [this] { return stop_; })) read_locked();
      });
    }
  }
  const bool due = launches_++ % unsigned(interval_) == 0;
  if (!fixed || !due) return false;
  std::lock_guard lock(requests_mu);
  if (requests > 1 || generation_ != overlap) return false;
  ++bill_.samples;
  return true;
}

void BusBill::committed(int tokens) {
  ++bill_.rounds;
  bill_.tokens += tokens;
}
void BusBill::scanned(int prefix) { bill_.scanned_prefix = std::max(bill_.scanned_prefix, prefix); }
void BusBill::mark(flyx_seq* s) {
  fence(s);
  phase_ = read();
}
void BusBill::add(flyx_bus_interval& interval, const Stamp& first, const Stamp& last) {
  interval.seconds += std::chrono::duration<double>(last.time - first.time).count();
  interval.rx_bytes += last.bytes[0] - first.bytes[0];
  interval.tx_bytes += last.bytes[1] - first.bytes[1];
}
void BusBill::charge(flyx_seq* s, flyx_bus_class kind) {
  fence(s);
  const Stamp stamp = read();
  add(bill_.classes[kind], phase_, stamp);
  phase_ = stamp;
}
void BusBill::end_decode() {
  if (launches_) {
    add(bill_.decode, decode_, read());
    const double end = cpu_seconds();
    bill_.process_cpu_seconds = cpu_start_ >= 0 && end >= cpu_start_ ? end - cpu_start_ : -1;
  }
}
void BusBill::publish(bool verbose) {
  std::lock_guard guard(mutex_);
  std::lock_guard lock(requests_mu);
  bill_.shared_device = generation_ != overlap;
  bill_.counters_valid = valid_;
  latest = bill_;
  if (!verbose) return;
  std::fprintf(stderr, "flyx-cuda: bus bill rounds=%llu committed=%llu samples=%llu NVML_RX=%llu NVML_TX=%llu "
               "valid=%u shared=%u CPU_ms/token=%.3f hosted_copies=%d scanned_prefix=%d path=[%u] epoch=%llu\n",
               (unsigned long long)bill_.rounds, (unsigned long long)bill_.tokens, (unsigned long long)bill_.samples,
               (unsigned long long)bill_.decode.rx_bytes, (unsigned long long)bill_.decode.tx_bytes,
               bill_.counters_valid, bill_.shared_device, bill_.tokens ? 1000 * bill_.process_cpu_seconds / bill_.tokens : 0,
               bill_.hosted_copies, bill_.scanned_prefix, bill_.path, (unsigned long long)bill_.epoch);
  constexpr const char* names[] = {"cold_experts","hosted_copies","exact_host_rows","staging","maintenance","other"};
  for (int i = 0; i < FLYX_BUS_CLASSES; ++i) {
    const auto& c = bill_.classes[i];
    std::fprintf(stderr, "flyx-cuda: bus bill %s RX=%llu TX=%llu seconds=%.7f\n", names[i],
                 (unsigned long long)c.rx_bytes, (unsigned long long)c.tx_bytes, c.seconds);
  }
}
}  // namespace flyx::cuda
