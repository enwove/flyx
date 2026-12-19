// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/capacity.h"

#include "core/interfaces/options.h"
#include "core/interfaces/atomic_file.h"
#include <fstream>
#include <sstream>
#include <cctype>

namespace flyx::plan {
namespace {
using Mem = os::HostMemory;
constexpr uint64_t MiB = 1ull << 20;
uint64_t plus(uint64_t a, uint64_t b) {
  return a + std::min(b, UINT64_MAX - a);
}
uint64_t minus(uint64_t a, uint64_t b) {
  return a - std::min(a, b);
}
uint64_t proc(const Mem& m) {
  return m.process_anon + m.process_shmem;
}
uint64_t machine(const Mem& m) {
  return m.host_total ? m.host_available : m.available;
}
uint64_t scaled(uint64_t a, uint64_t ppm) {
  return ppm ? uint64_t(double(a) / (1 + ppm * 1e-6)) : a;
}
}  // namespace
uint64_t device_reserve(uint64_t total, bool paged) {
  return std::max((paged ? 832 : 384) * MiB, total / 40);
}
uint64_t effective_device_reserve(uint64_t total, bool paged, int64_t requested, uint64_t floor) {
  return std::max(floor, requested < 0 ? device_reserve(total, paged) : uint64_t(requested));
}
uint64_t paged_prefill_device_reserve(uint64_t total, bool paged, int64_t requested, uint64_t floor, uint64_t granule) {
  return requested < 0 && granule ? floor : effective_device_reserve(total, paged, requested, floor);
}
bool wddm_device_memory(bool paged, uint64_t floor) {
  return paged || floor != 0;
}
int64_t signed_device_room(uint64_t free, uint64_t reserve) {
  return free >= reserve              ? int64_t(std::min<uint64_t>(INT64_MAX, free - reserve))
         : reserve - free > INT64_MAX ? INT64_MIN
                                      : -int64_t(reserve - free);
}
uint64_t session_room_device_reserve(uint64_t kept, bool wddm) {
  return wddm ? std::max(kept, 768 * MiB) : kept;
}
uint64_t steady_headroom_pad(uint64_t kept, bool wddm, bool bound) {
  return session_room_device_reserve(kept, wddm) - kept + (bound ? 512 : 256) * MiB;
}
uint64_t prefill_workspace_growth(uint64_t asked, uint64_t released, bool wddm) {
  return plus(minus(asked, released), wddm ? 128 * MiB : 0);
}
uint64_t session_device_bill(const flyx_seq_size& s, bool ready) {
  return ready && s.unpaged_device ? s.unpaged_device : s.device;
}
uint64_t pending_session_bytes(int committed, int allocated, bool taken, uint64_t first, uint64_t next) {
  int count = std::max(1, committed) - std::max(0, allocated);
  if (count <= 0) return 0;
  if (!taken) --count;
  return count && next > UINT64_MAX / count ? UINT64_MAX : plus(taken ? 0 : first, next * count);
}
SessionRoom session_room(const SessionRoomInputs& in) {
  if (!in.total) return {};
  auto room = minus(in.free, in.reserve);
  auto need = pending_session_bytes(in.sessions, 0, false, in.session_bill,
                                    in.additional_session_bill.value_or(in.session_bill));
  return {true, room, need, minus(need, room), std::max<uint64_t>(1, plus(in.leased, room))};
}
GpuHeld held_of(const flyx_memory_info& m) {
  auto used = minus(m.total, m.free), own = plus(m.weights, m.workspace);
  return {minus(used, own), minus(used, m.process ? m.process : own), minus(m.process, own), m.process != 0};
}
bool closable(const GpuHeld& h) {
  return h.others >= (h.runtime_known ? 256 : 1024) * MiB;
}
std::string held_note(const GpuHeld& h) {
  if (!h.total) return {};
  return std::to_string(h.others / MiB) +
         (h.runtime_known ? " MiB used by other processes" : " MiB used by runtime and other processes");
}
int copy_words(int dim, int bits) {
  if (dim <= 0 || dim > 256 || bits < 2 || bits > 4) return 0;
  return bits == 3 ? (dim == 256 ? 26 : (dim + 7) / 8) : (dim * bits + 31) / 32;
}
uint64_t copy_position_bytes(const flyx_model_desc& m, int bits) {
  for (int i = 0; i < m.n_states; ++i) {
    const auto& s = m.states[i];
    auto words = copy_words(s.head_dim, bits);
    if (s.kind == FLYX_STATE_KV && !s.window && words) return uint64_t(s.n_kv) * 8 * (1 + words);
  }
  return 0;
}
Limits compute_prefill_budgets(const MemorySnapshot& s) {
  Limits b;
  uint64_t reserve =
      paged_prefill_device_reserve(s.device_total_bytes, s.gpu_memory_paged, s.device_reserve_override_bytes,
                                   s.device_reserve_floor_bytes, s.device_granularity_bytes);
  auto device = plus(s.device_free_bytes, plus(s.live_paged_pool_device_bytes, s.reclaimable_device_bytes));
  b.carried_prefill_bytes = s.pending_prefill_carried_device_bytes;
  // Zero denotes an unknown limit. A measured, exhausted pool must still constrain the search.
  auto room = [](uint64_t available, uint64_t need) { return std::max<uint64_t>(1, minus(available, need)); };
  if (s.device_total_bytes)
    b.device_bytes = room(device, plus(reserve, plus(s.pending_unpaged_session_device_bytes, b.carried_prefill_bytes)));
  auto used = minus(s.pinned_usage_bytes, plus(s.live_paged_pinned_bytes, s.reclaimable_pinned_bytes));
  if (s.pinned_cap_bytes) b.pinned_bytes = room(s.pinned_cap_bytes, plus(used, s.pending_session_pinned_host_bytes));
  if (s.ram_available_bytes)
    b.ram_bytes = room(plus(plus(s.ram_available_bytes, s.legacy_freed_host_bytes), s.live_paged_host_bytes),
                       s.pending_session_pinned_host_bytes);
  return b;
}
uint64_t synced_steady_decode_device_bytes(uint64_t frozen, uint64_t post) {
  return post ? post : frozen;
}
uint64_t sample_exec_working_set(const Mem& m) {
  return m.process_file;
}
uint64_t physical_host_floor(const Mem& m, const HostKeepProfile& p) {
  return plus(m.watermark_headroom ? m.watermark_headroom : m.min_free / 4,
              p.exec_working_set ? p.exec_working_set : sample_exec_working_set(m));
}
uint64_t host_keep(const Mem& m, const HostKeepProfile& p) {
  return plus(physical_host_floor(m, p), p.has_measurement ? p.measured_extra : p.load_runtime_growth);
}
uint64_t host_pinnable_available(const Mem& m, const HostKeepProfile& p) {
  auto hardware = minus(machine(m), m.cma_free);
  if (!m.cgroup_limited()) return hardware;
  auto headroom = m.cgroup_pinnable_available;
  if (headroom == UINT64_MAX)
    headroom = plus(m.cgroup_available, p.cgroup_kernel_accounted ? m.cgroup_kernel_reclaimable : 0);
  return std::min(hardware, headroom);
}
uint64_t host_room_for(const Mem& m, uint64_t reserved, int64_t reserve, const HostKeepProfile& p, bool pin) {
  auto room = pin ? host_pinnable_available(m, p) : std::min(minus(machine(m), m.cma_free), m.cgroup_available);
  room = minus(minus(room, reserved), reserve < 0 ? host_keep(m, p) : uint64_t(reserve));
  return pin ? scaled(room, p.pin_overhead_ppm) : room;
}
HostBudget kv_host_budget(const Mem& m, int64_t limit, uint64_t used, int64_t reserve, const HostKeepProfile& p) {
  if (!limit) {
    auto b = host_room_for(m, used, reserve, p, false);
    return {b, b};
  }
  auto cap = limit < 0 ? UINT64_MAX : uint64_t(limit);
  auto total = std::min(cap, host_room_for(m, used, reserve, p));
  return {total, std::min(total, host_room_for(m, used, reserve, p, false))};
}
uint64_t ple_host_room(const Mem& m, uint64_t used, int64_t reserve, const HostKeepProfile& p) {
  return host_room_for(m, used, reserve, p, false);
}
uint64_t host_room_after_switch(Mem m, uint64_t freed, uint64_t used, int64_t reserve, const HostKeepProfile& p) {
  m.host_available = std::min(m.host_total, plus(m.host_available, freed));
  m.available = std::min(m.total, plus(m.available, freed));
  m.cgroup_available = std::min(m.cgroup_limit, plus(m.cgroup_available, freed));
  return ple_host_room(m, used, reserve, p);
}
bool observe_open(HostKeepProfile* p, const Mem& a, const Mem& b, uint64_t pin, uint64_t pageable) {
  auto delta = minus(proc(b), proc(a)), kernel = plus(minus(b.cgroup_kernel, a.cgroup_kernel),
                                                      minus(a.cgroup_kernel_reclaimable, b.cgroup_kernel_reclaimable));
  bool mapped = pin && b.cgroup_v2 && (kernel >= pin / 2 || minus(b.cgroup_current, a.cgroup_current) >= pin / 2);
  p->attempt_open_growth = minus(delta, plus(pageable, !mapped && delta >= pin / 2 ? pin : 0));
  p->load_runtime_growth = p->attempt_open_growth;
  if (pin && mapped) {
    auto loss = minus(machine(a), machine(b));
    auto extra = minus(loss, plus(plus(pin, pageable), p->attempt_open_growth));
    p->pin_overhead_ppm = std::max(p->pin_overhead_ppm, uint64_t(std::min(500000., 1.e6 * extra / pin)));
  }
  bool change = mapped && !p->cgroup_kernel_accounted;
  p->cgroup_kernel_accounted |= mapped;
  return change;
}
void observe_lower(HostKeepProfile* p, const Mem& a, const Mem& b) {
  p->attempt_lower_growth = minus(proc(b), proc(a));
  p->load_runtime_growth = plus(p->attempt_open_growth, p->attempt_lower_growth);
}
bool observe_first_session(HostKeepProfile* p, const Mem& a, const Mem& b, uint64_t total, uint64_t mapped, bool heal,
                           uint64_t floor, uint64_t ppm, SessionObservation* obs) {
  if (!total) return false;
  auto delta = minus(proc(b), proc(a)), dk = minus(b.cgroup_kernel, a.cgroup_kernel);
  auto dc = minus(b.cgroup_current, a.cgroup_current);
  auto ordinary = minus(total, mapped);
  auto charge = (delta >= mapped / 2 && dk < mapped / 2) || minus(b.process_shmem, a.process_shmem) >= mapped / 2
                    ? total
                    : ordinary;
  auto extra = minus(delta, charge);
  bool counted = b.cgroup_v2 && mapped && (dk >= mapped / 2 || dc >= mapped / 2);
  auto overhead = minus(minus(machine(a), machine(b)), plus(total, extra));
  auto ratio = uint64_t(std::min(500000., 1e6 * overhead / total));
  if (obs) *obs = {extra, ratio, counted};
  auto prev = *p;
  p->has_measurement = true;
  p->measured_extra = std::max(extra, heal ? floor : p->measured_extra);
  p->pin_overhead_ppm = std::max(ratio, heal ? ppm : p->pin_overhead_ppm);
  if (counted || (heal && mapped && a.cgroup_kernel < mapped / 2)) p->cgroup_kernel_accounted = counted;
  return !prev.has_measurement || prev.measured_extra != p->measured_extra ||
         prev.pin_overhead_ppm != p->pin_overhead_ppm || prev.cgroup_kernel_accounted != p->cgroup_kernel_accounted;
}
std::string host_keep_key(const std::string& os, const std::string& driver, const std::string& backend,
                          const std::string& build, const std::string& gpu, const Mem& m) {
  return "v2|" + os + "|" + driver + "|" + backend + "|" + build + "|" + gpu + "|" + std::to_string(m.host_total) +
         "|" + std::to_string(m.cgroup_limit);
}
bool host_keep_cache_enabled(const std::string& dir, const std::string& opts) {
  std::string norm;
  for (unsigned char c : opts)
    if (!std::isspace(c)) norm += char(std::tolower(c));
  auto pos = norm.rfind("strata_profile=");
  auto value = pos == std::string::npos ? "" : norm.substr(pos + 15, norm.find(',', pos) - pos - 15);
  return !dir.empty() && dir != "off" && value != "off" && value != "nocache";
}
std::string host_keep_path(const std::string& dir, const std::string& key) {
  uint64_t hash = 0;
  for (unsigned char c : key) hash = hash * 131 + c;
  return dir + "/host_keep_" + std::to_string(hash) + ".txt";
}
namespace {
std::string record(const std::string& key, const HostKeepProfile& p) {
  return key + "\nmeasured_extra=" + std::to_string(p.measured_extra) +
         "\npin_overhead_ppm=" + std::to_string(p.pin_overhead_ppm) +
         "\ncgroup_kernel_accounted=" + std::to_string(p.cgroup_kernel_accounted) + "\n";
}
bool allowed(const HostKeepProfile& p, uint64_t max) {
  return (!max || p.measured_extra <= max) && p.pin_overhead_ppm <= 500000;
}
}  // namespace
bool write_host_keep(const std::string& dir, const std::string& key, const HostKeepProfile& p, uint64_t max) {
  if (dir.empty() || !p.has_measurement || !allowed(p, max)) return false;
  auto path = std::filesystem::u8path(host_keep_path(dir, key));
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  return !ec && interfaces::write_file_atomic(path, record(key, p));
}
std::optional<HostKeepProfile> read_host_keep(const std::string& dir, const std::string& key, uint64_t max) {
  if (dir.empty()) return {};
  std::ifstream in(std::filesystem::u8path(host_keep_path(dir, key)), std::ios::binary);
  char data[4096];
  in.read(data, sizeof(data));
  if (!in.gcount() || in.gcount() == sizeof(data)) return {};
  std::string str(data, size_t(in.gcount()));
  HostKeepProfile p;
  p.has_measurement = true;
  std::istringstream lines(str);
  std::string line;
  std::getline(lines, line);
  auto field = [&](auto& target) {
    if (!std::getline(lines, line)) return false;
    std::istringstream num(line.substr(line.find('=') + 1));
    return bool(num >> target);
  };
  if (field(p.measured_extra) && field(p.pin_overhead_ppm) && field(p.cgroup_kernel_accounted) && allowed(p, max) &&
      record(key, p) == str)
    return p;
  return {};
}
const char* fit_name(FileFitKind k) {
  switch (k) {
    case FileFitKind::kGpu:
      return "gpu";
    case FileFitKind::kHost:
      return "host";
    case FileFitKind::kTooBig:
      return "too_big";
    default:
      return "unknown";
  }
}
FileFit fit_file(const FileBytes& f, const FitRoom& r) {
  if (!f.total) return {FileFitKind::kUnknown};
  auto usable = minus(r.gpu, interfaces::device_runtime_floor(r.gpu));
  if (f.total <= usable) return {FileFitKind::kGpu, f.total, 0, 0, f.table ? FLYX_PLE_GPU : FLYX_PLE_AUTO};
  auto table = std::min(f.table, f.total), gpu = std::min(f.total - table, usable), host = f.total - table - gpu;
  int place =
      !table ? FLYX_PLE_AUTO
             : interfaces::host_ple_placement(table, true, minus(r.host, host), r.ple_hot_bytes, minus(r.pinned, host));
  auto cache = interfaces::ple_host_bytes(place, table, r.ple_hot_bytes);
  if (place == FLYX_PLE_DISK) {
    // A disk table leaves room to use the reserve for the resident weights alone.
    auto max_gpu = std::min(f.total - table, r.gpu);
    while (gpu < max_gpu) {
      const auto trial = max_gpu - (max_gpu - gpu) / 2;
      if (interfaces::device_runtime_floor(trial) <= r.gpu - trial)
        gpu = trial;
      else
        max_gpu = trial - 1;
    }
    host = f.total - table - gpu;
  }
  bool past = host + cache > r.pinned;
  auto kind = past || host + cache > r.host
                  ? FileFitKind::kTooBig
                  : (!host && place != FLYX_PLE_DISK ? FileFitKind::kGpu : FileFitKind::kHost);
  if (kind == FileFitKind::kTooBig && !table && f.maybe_table > table &&
      minus(f.total, f.maybe_table) <= plus(r.host, r.gpu))
    kind = FileFitKind::kUnknown;
  return {kind, gpu, host + cache, table - cache, place, past};
}
}  // namespace flyx::plan
