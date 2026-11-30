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
const flyx_bmodel* latest_owner = nullptr;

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

void forget_bus_bill(const flyx_bmodel* owner) {
  std::lock_guard lock(requests_mu);
  if (latest_owner == owner) {
    latest = {};
    latest_owner = nullptr;
  }
}

BusBill::BusBill(const flyx_bmodel* owner, int interval, uint32_t path, int hosted)
    : owner_(owner), interval_(interval) {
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
        const double elapsed = std::chrono::duration<double>(t - last_.time).count();
        const double driver_elapsed = (now.sample_us[i] - counters_.sample_us[i]) * 1e-6;
        valid_ &= driver_elapsed >= 0 && std::max(elapsed, driver_elapsed) * counters_.max_bytes_s < 4294967296.;
        delta = uint32_t(delta);
      } else if (now.value[i] < counters_.value[i]) {
        valid_ = false;  // driver reset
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
  const bool first = last_.time == Clock::time_point{};
  const Stamp stamp = read_locked();
  if (first && counters_.valid && (counters_.narrow[0] || counters_.narrow[1])) {
    poll_ = std::thread([this] {
      std::unique_lock lock(mutex_);
      while (!cv_.wait_for(lock, std::chrono::milliseconds(4), [this] { return stop_; })) read_locked();
    });
  }
  return stamp;
}

bool BusBill::launch(bool fixed) {
  if (!launches_) {
    decode_ = read();
    cpu_start_ = cpu_seconds();
  }
  // The first launch after prefill often has a different width and colder caches than the bulk of decode.
  const bool due = launches_++ % unsigned(interval_) == unsigned(std::min(interval_ - 1, 7));
  if (!fixed || !due) return false;
  std::lock_guard lock(requests_mu);
  if (requests > 1 || generation_ != overlap) return false;
  ++bill_.samples;
  return true;
}

void BusBill::submitted(const Pass& ps) {
  auto [it, inserted] = geometry_.try_emplace(std::make_pair(ps.p, ps.strata));
  if (inserted) {
    for (size_t i = 0; i < ps.p->nodes.size(); ++i) {
      const auto* block = ps.p->block[i];
      if (ps.p->nodes[i].kind != FLYX_NODE_RUN || !block) continue;
      const auto* a = std::get_if<AttnBlock>(block);
      const auto* r = std::get_if<RelAttnBlock>(block);
      if (!a && !r) continue;
      const auto& b = ps.s->kv.at(size_t(a ? a->kv : r->kv));
      if (b.copy_hosted && ps.reads_copy(b))
        it->second.copy_row += 2 * (b.q_group / 16 + b.nkv * sizeof(__half2));
      if (b.vk && ps.reads_cache(b)) {
        const uint64_t bytes = 2 * (b.row + (b.ks_host || b.ks_page ? b.nkv * sizeof(float) : 0));
        it->second.exact_rows.emplace_back(b.device_positions, bytes);
      }
    }
  }
  pending_.push_back(&it->second);
}

void BusBill::committed(int position, int tokens) {
  ++bill_.rounds;
  // Sample four consecutive completion intervals, then hold four out. The estimates
  // predict the separately measured full decode window, including the held-out rounds.
  if (bill_.rounds % 8 == 2) reference_ = read();
  if (bill_.rounds % 8 == 6) {
    add(bill_.reference, reference_, read());
    bill_.reference_rounds += 4;
  }
  bill_.tokens += tokens;
  if (pending_.empty()) return;
  const auto& g = *pending_.front();
  pending_.pop_front();
  const int prefix = std::max(0, position - tokens);
  bill_.hosted_scan_payload_bytes += g.copy_row * prefix;
  if (g.copy_row) bill_.scanned_prefix = std::max(bill_.scanned_prefix, prefix);
  for (auto [device_rows, row_bytes] : g.exact_rows)
    bill_.exact_scan_payload_bytes += row_bytes * std::max(0, prefix - device_rows);
}
std::vector<BusBill::Visit> BusBill::visits(const Pass& ps, size_t begin, size_t end) const {
  auto classify = [&](size_t i) {
    const auto& node = ps.p->nodes[i];
    const auto* block = ps.p->block[i];
    if (node.kind != FLYX_NODE_RUN || !block) return FLYX_BUS_OTHER;
    if (ps.s->m->offload && ps.s->m->offload->wraps_node(size_t(node.block))) return FLYX_BUS_STAGING;
    if (const auto* m = std::get_if<MoeBlock>(block); m && (m->mapped || m->cold_gu)) return FLYX_BUS_COLD_EXPERTS;
    const auto* a = std::get_if<AttnBlock>(block);
    const auto* r = std::get_if<RelAttnBlock>(block);
    if (a || r) {
      const auto& kv = ps.s->kv.at(size_t(a ? a->kv : r->kv));
      if (kv.copy_hosted && ps.reads_copy(kv)) return FLYX_BUS_HOSTED_COPIES;
      if (kv.vk && ps.reads_cache(kv) && ps.s->position > kv.device_positions) return FLYX_BUS_EXACT_HOST_ROWS;
    }
    return FLYX_BUS_OTHER;
  };
  std::vector<Visit> groups;
  int counts[FLYX_BUS_CLASSES]{}, seen[FLYX_BUS_CLASSES]{};
  for (size_t at = begin; at < end; ++at) {
    auto kind = classify(at);
    if (!groups.empty() && kind == groups.back().kind) groups.back().end = at + 1;
    else {
      groups.push_back({at, at + 1, kind, 1});
      ++counts[kind];
    }
  }
  // One visit represents each block of up to sixteen visits of its class. Rotate
  // the representative on subsequent audits. At stride one, measure every visit.
  const int block_size = interval_ == 1 ? 1 : 16;
  std::vector<Visit> selected;
  for (auto g : groups) {
    const int ordinal = seen[g.kind]++;
    const int first = ordinal / block_size * block_size;
    g.represents = std::min(block_size, counts[g.kind] - first);
    if (ordinal - first == int((g.represents / 2 + bill_.samples - 1) % g.represents)) selected.push_back(g);
  }
  return selected;
}
void BusBill::mark(flyx_seq* s) {
  fence(s);
  phase_ = read();
}
void BusBill::add(flyx_bus_interval& interval, const Stamp& first, const Stamp& last) {
  interval.seconds += std::chrono::duration<double>(last.time - first.time).count();
  interval.rx_bytes += last.bytes[0] - first.bytes[0];
  interval.tx_bytes += last.bytes[1] - first.bytes[1];
}
void BusBill::charge(flyx_seq* s, flyx_bus_class kind, int represents) {
  fence(s);
  const Stamp stamp = read();
  flyx_bus_interval v{};
  add(v, phase_, stamp);
  add(bill_.observed[kind], phase_, stamp);
  if (kind == FLYX_BUS_MAINTENANCE && owner_->verbose) {
    const double start = std::chrono::duration<double>(phase_.time.time_since_epoch()).count();
    std::fprintf(stderr, "flyx-cuda: bus bill maintenance_steady_s=[%.9f,%.9f]\n", start, start + v.seconds);
  }
  ++bill_.observed_visits[kind];
  bill_.represented_visits[kind] += represents;
  bill_.classes[kind].rx_bytes += v.rx_bytes * represents;
  bill_.classes[kind].tx_bytes += v.tx_bytes * represents;
  bill_.classes[kind].seconds += v.seconds * represents;
  phase_ = stamp;
}
BusBill::OpenMaintenance BusBill::open_session(flyx_bmodel* m, flyx_seq* s) {
  // Opening the first live session can promote pages observed by the preceding session.
  // Keep only its interval while idle, so a parked session never polls or counts as an active request.
  BusBill meter(m, 1, 0, 0);
  meter.mark(s);
  m->offload->on_session_open(m, s->st);
  fence(s);
  const auto end = meter.read();
  OpenMaintenance out;
  add(out.traffic, meter.phase_, end);
  out.start_s = std::chrono::duration<double>(meter.phase_.time.time_since_epoch()).count();
  std::lock_guard guard(meter.mutex_);
  std::lock_guard lock(requests_mu);
  out.present = true;
  out.valid = meter.valid_;
  out.shared = meter.generation_ != overlap;
  return out;
}

void BusBill::take_open_maintenance(OpenMaintenance& open) {
  if (!open.present) return;
  valid_ &= open.valid;
  bill_.shared_device = open.shared;
  bill_.observed[FLYX_BUS_MAINTENANCE] = bill_.classes[FLYX_BUS_MAINTENANCE] = open.traffic;
  bill_.observed_visits[FLYX_BUS_MAINTENANCE] = bill_.represented_visits[FLYX_BUS_MAINTENANCE] = 1;
  if (owner_->verbose)
    std::fprintf(stderr, "flyx-cuda: bus bill maintenance_steady_s=[%.9f,%.9f]\n",
                 open.start_s, open.start_s + open.traffic.seconds);
  open = {};
}

void BusBill::finish_copy_transition(flyx_seq* s) {
  fence(s);
  const auto end = read();
  add(bill_.copy_transitions, phase_, end);
  const auto offset = bill_.rounds % 8;
  if (offset >= 2 && offset < 6) add(bill_.reference_transitions, phase_, end);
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
  bill_.shared_device |= generation_ != overlap;
  bill_.counters_valid = valid_;
  // Expert route counts vary even at fixed width. Preserve the measured bytes of the scans and
  // staged layers, then estimate routed traffic from the reference windows' remaining bytes.
  // If there was no routed traffic, or the samples exceed the physical total, use proportions.
  const bool qualified = bill_.counters_valid && !bill_.shared_device && bill_.reference_rounds && bill_.samples;
  auto estimate = [&](uint64_t flyx_bus_interval::*bytes, double* result) {
    double sampled = 0;
    for (int i = 0; i < FLYX_BUS_CLASSES; ++i)
      if (i != FLYX_BUS_MAINTENANCE) sampled += double(bill_.classes[i].*bytes);
    const double routed = double(bill_.classes[FLYX_BUS_COLD_EXPERTS].*bytes);
    const double steady = std::max(0., double(bill_.reference.*bytes) - double(bill_.reference_transitions.*bytes));
    const double reference = qualified ? steady / bill_.reference_rounds : 0;
    const double stable = bill_.samples ? (sampled - routed) / bill_.samples : 0;
    for (int i = 0; i < FLYX_BUS_CLASSES; ++i) {
      const double observed = double(bill_.classes[i].*bytes);
      if (i == FLYX_BUS_MAINTENANCE || !qualified || sampled == 0) result[i] = -1;
      else if (!routed || stable > reference) result[i] = observed / sampled * reference;
      else if (i == FLYX_BUS_COLD_EXPERTS) result[i] = reference - stable;
      else result[i] = observed / bill_.samples;
    }
    if (result[FLYX_BUS_STAGING] >= 0)
      result[FLYX_BUS_STAGING] += double(bill_.copy_transitions.*bytes) / bill_.rounds;
  };
  estimate(&flyx_bus_interval::rx_bytes, bill_.estimated_rx_per_round);
  estimate(&flyx_bus_interval::tx_bytes, bill_.estimated_tx_per_round);
  latest = bill_;
  latest_owner = owner_;
  if (!verbose) return;
  constexpr const char* paths[] = {"resident", "sm_mapped", "sm_mapped+hybrid", "cpu"};
  std::fprintf(stderr, "flyx-cuda: bus bill rounds=%llu committed=%llu samples=%llu NVML_RX=%llu NVML_TX=%llu "
               "valid=%u shared=%u CPU_ms/token=%.3f hosted_copies=%d scanned_prefix=%d hosted_scan_payload=%llu exact_scan_payload=%llu path=[%s] epoch=%llu\n",
               (unsigned long long)bill_.rounds, (unsigned long long)bill_.tokens, (unsigned long long)bill_.samples,
               (unsigned long long)bill_.decode.rx_bytes, (unsigned long long)bill_.decode.tx_bytes,
               bill_.counters_valid, bill_.shared_device, bill_.tokens ? 1000 * bill_.process_cpu_seconds / bill_.tokens : 0,
               bill_.hosted_copies, bill_.scanned_prefix, (unsigned long long)bill_.hosted_scan_payload_bytes,
               (unsigned long long)bill_.exact_scan_payload_bytes, paths[bill_.path], (unsigned long long)bill_.epoch);
  std::fprintf(stderr, "flyx-cuda: bus bill reference_rounds=%llu reference_RX=%llu reference_TX=%llu\n",
               (unsigned long long)bill_.reference_rounds, (unsigned long long)bill_.reference.rx_bytes,
               (unsigned long long)bill_.reference.tx_bytes);
  std::fprintf(stderr, "flyx-cuda: bus bill copy_transition_RX=%llu TX=%llu seconds=%.7f reference_transition_RX=%llu TX=%llu\n",
               (unsigned long long)bill_.copy_transitions.rx_bytes, (unsigned long long)bill_.copy_transitions.tx_bytes,
               bill_.copy_transitions.seconds, (unsigned long long)bill_.reference_transitions.rx_bytes,
               (unsigned long long)bill_.reference_transitions.tx_bytes);
  const double start = std::chrono::duration<double>(decode_.time.time_since_epoch()).count();
  std::fprintf(stderr, "flyx-cuda: bus bill decode_steady_s=[%.9f,%.9f]\n", start, start + bill_.decode.seconds);
  constexpr const char* names[] = {"cold_experts","hosted_copies","exact_host_rows","staging","maintenance","other"};
  for (int i = 0; i < FLYX_BUS_CLASSES; ++i) {
    const auto& c = bill_.classes[i];
    const auto divisor = i == FLYX_BUS_MAINTENANCE ? bill_.rounds : bill_.samples;
    std::fprintf(stderr, "flyx-cuda: bus bill %s RX=%llu TX=%llu seconds=%.7f estimated_RX/round=%.1f estimated_TX/round=%.1f observed_visits=%llu represented_visits=%llu seconds/round=%.7f RX/round=%.1f TX/round=%.1f\n", names[i],
                 (unsigned long long)c.rx_bytes, (unsigned long long)c.tx_bytes, c.seconds,
                 bill_.estimated_rx_per_round[i], bill_.estimated_tx_per_round[i], (unsigned long long)bill_.observed_visits[i],
                 (unsigned long long)bill_.represented_visits[i], divisor ? c.seconds / divisor : -1.,
                 divisor ? double(c.rx_bytes) / divisor : -1., divisor ? double(c.tx_bytes) / divisor : -1.);
  }
}
}  // namespace flyx::cuda
