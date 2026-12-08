// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// K/V caches in two tiers: one address range whose first rows are device memory and whose rest is
// page-locked host memory, mapped with the driver's virtual memory management.  A kernel reads and writes the range
// as it does any cache (the host rows go over the bus: 52 GB/s on PCIe 5 x16, against 800 GB/s from the device); the
// graphs keep their addresses.  The driver's functions come through the runtime (cudaGetDriverEntryPointByVersion):
// the backend links no driver library.
#include <cuda.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/prefill_slab.h"

using namespace flyx::cuda;

namespace {

struct Vmm {
  decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
  decltype(&cuMemAddressReserve) reserve = nullptr;
  decltype(&cuMemAddressFree) address_free = nullptr;
  decltype(&cuMemCreate) create = nullptr;
  decltype(&cuMemRelease) release = nullptr;
  decltype(&cuMemMap) map = nullptr;
  decltype(&cuMemUnmap) unmap = nullptr;
  decltype(&cuMemSetAccess) set_access = nullptr;
  decltype(&cuDeviceGetAttribute) attribute = nullptr;
  size_t gran = 0;  // the larger of the device's and the host's granularity
  int device = 0;
  std::string missing;
};

const Vmm& vmm() {
  static Vmm v;
  static std::once_flag once;
  std::call_once(once, [] {
    auto get = [&](const char* name, auto* fn) {
      void* p = nullptr;
      cudaDriverEntryPointQueryResult q{};
      if (cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q) != cudaSuccess ||
          q != cudaDriverEntryPointSuccess || !p) {
        if (v.missing.empty()) v.missing = std::string("the driver has no ") + name;
        return;
      }
      *fn = reinterpret_cast<std::remove_pointer_t<decltype(fn)>>(p);
    };
    get("cuMemGetAllocationGranularity", &v.granularity);
    get("cuMemAddressReserve", &v.reserve);
    get("cuMemAddressFree", &v.address_free);
    get("cuMemCreate", &v.create);
    get("cuMemRelease", &v.release);
    get("cuMemMap", &v.map);
    get("cuMemUnmap", &v.unmap);
    get("cuMemSetAccess", &v.set_access);
    get("cuDeviceGetAttribute", &v.attribute);
    if (!v.missing.empty()) return;
    cudaGetDevice(&v.device);
    int vmm_device = 0;
    if (v.attribute(&vmm_device, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, CUdevice(v.device)) !=
            CUDA_SUCCESS ||
        !vmm_device) {
      v.missing = "the device maps no memory (virtual memory management)";
      return;
    }
    CUmemAllocationProp dev{}, host{};
    dev.type = host.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    dev.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
    host.location = {CU_MEM_LOCATION_TYPE_HOST, 0};
    size_t gd = 0, gh = 0;
    if (v.granularity(&gd, &dev, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        v.granularity(&gh, &host, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !gd || !gh) {
      v.missing = "the driver maps no host memory into a device's address range";
      return;
    }
    v.gran = std::max(gd, gh);
    // Probe one granularity of VMM end-to-end (reserve -> create -> map -> set_access -> release) so drivers
    // that advertise VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED yet return CUDA_ERROR_NOT_SUPPORTED on VMM calls
    // report the fallback reserve floor before planning accepts a tighter memory budget.
    CUdeviceptr probe_va = 0;
    CUmemGenericAllocationHandle probe_h = 0;
    bool probe_mapped = false;
    CUresult pr = v.reserve(&probe_va, v.gran, v.gran, 0, 0);
    if (pr == CUDA_SUCCESS) pr = v.create(&probe_h, v.gran, &dev, 0);
    if (pr == CUDA_SUCCESS) {
      pr = v.map(probe_va, v.gran, 0, probe_h, 0);
      probe_mapped = (pr == CUDA_SUCCESS);
    }
    if (pr == CUDA_SUCCESS) {
      CUmemAccessDesc access{};
      access.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
      access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      pr = v.set_access(probe_va, v.gran, &access, 1);
    }
    if (probe_mapped) v.unmap(probe_va, v.gran);
    if (probe_va) v.address_free(probe_va, v.gran);
    if (probe_h) v.release(probe_h);
    if (pr == CUDA_ERROR_NOT_SUPPORTED) {
      v.missing = "the driver does not support virtual memory management operations";
      return;
    }
  });
  return v;
}

void check(CUresult r, const char* what) {
  if (r != CUDA_SUCCESS) throw std::runtime_error(std::string("K/V in host memory: ") + what + " failed (" +
                                                  std::to_string(int(r)) + ")");
}

size_t round_up(size_t n, size_t g) { return (n + g - 1) / g * g; }

// The bytes of a piece (kPieceBytes, a multiple of the granularity) and the pieces of `bytes` (a multiple of the
// granularity): what create_pieces makes and map_pieces / unmap_pieces walk, the last piece the rest.
size_t piece_of(const Vmm& v) { return std::max(v.gran, kPieceBytes / v.gran * v.gran); }

// What device_room keeps free for memory in pieces: kPiecesFloor for pieces of kPieceBytes at most, else (a
// granularity past it) kPagedFloor, as for one allocation.
size_t floor_of(const Vmm& v) { return piece_of(v) <= kPieceBytes ? kPiecesFloor : kPagedFloor; }

// A VMM operation the driver does not take (CUDA_ERROR_NOT_SUPPORTED): device_pieces and device_alias give up their
// pieces for one allocation.
struct VmmUnsupported : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// A driver call on device memory in pieces: its refusal for want of memory is OutOfDeviceMemory, as device_malloc's;
// an operation it does not take VmmUnsupported; another error a std::runtime_error naming `what`.
void piece_check(CUresult r, const char* what, size_t bytes) {
  if (r == CUDA_SUCCESS) return;
  if (r == CUDA_ERROR_OUT_OF_MEMORY)
    throw OutOfDeviceMemory("out of GPU memory: " + std::to_string(bytes >> 20) + " MiB asked in pieces of " +
                            std::to_string(kPieceBytes >> 20) + " MiB, the driver refused one");
  if (r == CUDA_ERROR_NOT_SUPPORTED) throw VmmUnsupported(std::string(what) + ": not supported");
  throw std::runtime_error(std::string(what) + " failed (" + std::to_string(int(r)) + ")");
}

// Device memory of `bytes` (a multiple of the granularity) in pieces, each piece's handle pushed onto *handles as it
// is made, so the caller releases what was made when a later one fails.
void create_pieces(const Vmm& v, size_t bytes, std::vector<unsigned long long>* handles, const char* what) {
  CUmemAllocationProp dp{};
  dp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  dp.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
  const size_t piece = piece_of(v);
  handles->reserve(handles->size() + (bytes + piece - 1) / piece);
  for (size_t o = 0; o < bytes; o += piece) {
    CUmemGenericAllocationHandle h = 0;
    piece_check(v.create(&h, std::min(piece, bytes - o), &dp, 0), what, bytes);
    handles->push_back(h);
  }
}

void map_pieces(const Vmm& v, CUdeviceptr at, size_t bytes, const std::vector<unsigned long long>& handles,
                const char* what) {
  const size_t piece = piece_of(v);
  for (size_t i = 0, o = 0; o < bytes; ++i, o += piece)
    piece_check(v.map(at + o, std::min(piece, bytes - o), 0, CUmemGenericAllocationHandle(handles[i]), 0), what,
                bytes);
}

// A range's mappings of map_pieces, each as it was made (cuMemUnmap takes whole mappings); one not made is let go.
void unmap_pieces(const Vmm& v, CUdeviceptr at, size_t bytes) {
  const size_t piece = piece_of(v);
  for (size_t o = 0; o < bytes; o += piece) v.unmap(at + o, std::min(piece, bytes - o));
}

}  // namespace

namespace flyx::cuda {

size_t vmm_granularity() {
  const Vmm& v = vmm();
  return v.missing.empty() && v.gran > 0 ? v.gran : (2ull << 20);
}

size_t vmm_piece_bytes() {
  const Vmm& v = vmm();
  return v.missing.empty() && v.gran > 0 ? piece_of(v) : kPieceBytes;
}

bool LoanVa::take(size_t want, unsigned long long* out_va, size_t* out_bytes) {
  std::lock_guard<std::mutex> lock(mu);
  if (!va || bytes < want) return false;
  *out_va = va;
  *out_bytes = bytes;
  va = 0;
  bytes = 0;
  return true;
}

void LoanVa::give(unsigned long long range, size_t range_bytes) {
  unsigned long long freed = 0;
  size_t freed_bytes = 0;
  {
    std::lock_guard<std::mutex> lock(mu);
    if (!va || range_bytes > bytes) {
      freed = va;
      freed_bytes = bytes;
      va = range;
      bytes = range_bytes;
    } else {
      freed = range;
      freed_bytes = range_bytes;
    }
  }
  if (freed) vmm().address_free(CUdeviceptr(freed), freed_bytes);
}

void LoanVa::drop() {
  std::lock_guard<std::mutex> lock(mu);
  if (va) vmm().address_free(CUdeviceptr(va), bytes);
  va = 0;
  bytes = 0;
}

void DevicePieces::release() {
  if (!va && handles.empty()) return;
  const Vmm& v = vmm();
  if (va) {
    // Unlike cudaFree, cuMemUnmap does not synchronize pending GPU transfers or kernels; drain before unmapping so
    // in-flight work (e.g. asynchronous H2D copies into a weight arena) cannot fault the CUDA context.
    if (mapped) (void)cudaDeviceSynchronize();
    if (granule_mappings) {
      for (size_t o = 0; o < mapped; o += v.gran) v.unmap(CUdeviceptr(va) + o, v.gran);
    } else {
      unmap_pieces(v, CUdeviceptr(va), mapped);
    }
    if (va_cache)
      va_cache->give(va, bytes);  // addresses only, reused by the next loan
    else
      v.address_free(CUdeviceptr(va), bytes);
  }
  for (unsigned long long h : handles)
    if (!lent || !lent->keep(h)) v.release(CUmemGenericAllocationHandle(h));
  handles.clear();
  va_cache.reset();
  va = 0;
  bytes = mapped = 0;
  granule_mappings = false;
  lent = nullptr;
}

namespace {

std::atomic<bool> g_vmm_fallback{false};

}  // namespace

bool vmm_supported() { return vmm().missing.empty() && !g_vmm_fallback.load(std::memory_order_relaxed); }

size_t weight_arena_piece() {
  const Vmm& v = vmm();
  return v.missing.empty() && !g_vmm_fallback.load(std::memory_order_relaxed) ? piece_of(v) : 0;
}

size_t pieces_floor() {
  const Vmm& v = vmm();
  return v.missing.empty() && !g_vmm_fallback.load(std::memory_order_relaxed) ? floor_of(v) : kPagedFloor;
}

uint64_t device_reserve_floor() {
#if defined(_WIN32)
  return pieces_floor();
#else
  return 0;
#endif
}

namespace {

// The address range of `bytes` (rounded up to the granularity) for *out, mapped by map(va) and readable and
// writable by the device; null where the driver maps no memory, or takes none of the operations (VmmUnsupported:
// the caller makes one allocation instead).  *out is released on any error.  `device_only`: every page is device
// memory, so an operation the driver refuses turns pieces off for the process (vmm_supported, pieces_floor); a range
// with host pages (expert_pages) only loses its own use, and its experts run on the CPU instead.
template <class Map>
void* map_range(size_t bytes, DevicePieces* out, Map&& map, bool device_only = true,
                const std::shared_ptr<LoanVa>& cache = nullptr) {
  const Vmm& v = vmm();
  out->release();
  if (!v.missing.empty() || g_vmm_fallback.load(std::memory_order_relaxed) || bytes == 0) return nullptr;
  const size_t total = round_up(bytes, v.gran);
  try {
    CUdeviceptr va = 0;
    size_t reserved = total;
    unsigned long long cached = 0;
    if (cache && cache->take(total, &cached, &reserved)) {
      va = CUdeviceptr(cached);
    } else {
      if (cache) {  // the first loan reserves the device's size of addresses, every loan after it reuses them
        size_t free_now = 0, device_total = 0;
        CK(cudaMemGetInfo(&free_now, &device_total));
        reserved = std::max(total, round_up(device_total, v.gran));
      }
      piece_check(v.reserve(&va, reserved, v.gran, 0, 0), "reserving device addresses", reserved);
    }
    out->va = va;
    out->bytes = reserved;
    out->va_cache = cache;
    map(v, va, total);
    CUmemAccessDesc access{};
    access.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    piece_check(v.set_access(va, total, &access, 1), "granting the device access", total);
  } catch (const VmmUnsupported&) {
    if (device_only) g_vmm_fallback.store(true, std::memory_order_relaxed);
    out->release();
    return nullptr;
  } catch (...) {
    out->release();
    throw;
  }
  return reinterpret_cast<void*>(out->va);
}

}  // namespace

void* DeviceArena::carve(size_t bytes) {
  if (off || !bytes) return nullptr;
  const Vmm& v = vmm();
  if (!vmm_supported()) {
    off = true;
    return nullptr;
  }
  try {
    if (!pieces.va) {
      size_t free = 0, total = 0;
      CK(cudaMemGetInfo(&free, &total));
      const size_t range = round_up(total, v.gran);
      CUdeviceptr va = 0;
      piece_check(v.reserve(&va, range, v.gran, 0, 0), "reserving the weights' device addresses", range);
      pieces.va = va;
      pieces.bytes = range;
    }
    const size_t at = round_up(used, 256);
    if (at > pieces.bytes || bytes > pieces.bytes - at) return nullptr;
    CUmemAllocationProp dp{};
    dp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    dp.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
    CUmemAccessDesc access{};
    access.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    // A piece at a time (the pieces DevicePieces::release unmaps), each where device_pieces' would find room.
    const size_t piece = piece_of(v);
    while (pieces.mapped < at + bytes) {
      const size_t n = std::min(piece, pieces.bytes - pieces.mapped);
      device_room(n, floor_of(v));
      CUmemGenericAllocationHandle h = 0;
      piece_check(v.create(&h, n, &dp, 0), "allocating the weights' device memory", n);
      pieces.handles.push_back(h);
      const CUdeviceptr to = CUdeviceptr(pieces.va) + pieces.mapped;
      piece_check(v.map(to, n, 0, h, 0), "mapping the weights' device memory", n);
      pieces.mapped += n;
      piece_check(v.set_access(to, n, &access, 1), "granting the device access to the weights", n);
    }
    used = at + bytes;
    return reinterpret_cast<void*>(pieces.va + at);
  } catch (const VmmUnsupported&) {
    off = true;  // the weights carved so far stay; the rest are allocated alone
    return nullptr;
  }
}

void* device_pieces(size_t bytes, DevicePieces* out) {
  const Vmm& v = vmm();
  if (!vmm_supported() || bytes == 0) return nullptr;
  device_room(round_up(bytes, v.gran), floor_of(v));
  return map_range(bytes, out, [&](const Vmm& v, CUdeviceptr va, size_t total) {
    create_pieces(v, total, &out->handles, "allocating device memory in pieces");
    const size_t piece = piece_of(v);
    for (size_t i = 0; out->mapped < total; ++i) {
      const size_t n = std::min(piece, total - out->mapped);
      piece_check(v.map(va + out->mapped, n, 0, CUmemGenericAllocationHandle(out->handles[i]), 0),
                  "mapping device memory in pieces", total);
      out->mapped += n;
    }
  });
}

void* loan_pieces(size_t bytes, DevicePieces* out, const std::shared_ptr<LoanVa>& cache) {
  const Vmm& v = vmm();
  if (!vmm_supported() || bytes == 0) return nullptr;
  device_room(round_up(bytes, v.gran), floor_of(v));
  return map_range(
      bytes, out,
      [&](const Vmm& v, CUdeviceptr va, size_t total) {
        create_pieces(v, total, &out->handles, "allocating device memory in pieces");
        const size_t piece = piece_of(v);
        for (size_t i = 0; out->mapped < total; ++i) {
          const size_t n = std::min(piece, total - out->mapped);
          piece_check(v.map(va + out->mapped, n, 0, CUmemGenericAllocationHandle(out->handles[i]), 0),
                      "mapping device memory in pieces", total);
          out->mapped += n;
        }
      },
      true, cache);
}

void copy_expert_pages(const DevicePieces& a, size_t ai, const DevicePieces& b, size_t bi, uint8_t* scratch) {
  const size_t gran = vmm_granularity();
  auto* ap = reinterpret_cast<void*>(a.va + ai * gran);
  auto* bp = reinterpret_cast<void*>(b.va + bi * gran);
  // A kernel's copies: the driver's for pages the CPU may read can take a CPU path (copy_page_bytes).
  copy_page_bytes(scratch, ap, gran, nullptr);
  copy_page_bytes(ap, bp, gran, nullptr);
  copy_page_bytes(bp, scratch, gran, nullptr);
}

void LentPages::set(bool keep_on) {
  std::vector<unsigned long long> out;
  {
    std::lock_guard<std::mutex> lock(mu);
    on = keep_on;
    if (!on) out.swap(handles);
  }
  if (out.empty()) return;
  const Vmm& v = vmm();
  for (auto h : out) v.release(CUmemGenericAllocationHandle(h));
}

bool LentPages::take(unsigned long long* h) {
  std::lock_guard<std::mutex> lock(mu);
  if (handles.empty()) return false;
  *h = handles.back();
  handles.pop_back();
  return true;
}

bool LentPages::keep(unsigned long long h) {
  std::lock_guard<std::mutex> lock(mu);
  if (!on) return false;
  handles.push_back(h);
  return true;
}

size_t LentPages::kept() {
  std::lock_guard<std::mutex> lock(mu);
  return handles.size();
}

void LentPages::free_kept() {
  std::vector<unsigned long long> out;
  {
    std::lock_guard<std::mutex> lock(mu);
    out.swap(handles);
  }
  if (out.empty()) return;
  const Vmm& v = vmm();
  for (auto h : out) v.release(CUmemGenericAllocationHandle(h));
}

void* lent_pages_range(size_t bytes, DevicePieces* out, LentPages* lent) {
  const Vmm& v = vmm();
  if (!vmm_supported() || bytes == 0) return nullptr;
  const size_t total = round_up(bytes, v.gran), kept = std::min(lent->kept() * v.gran, total);
  if (kept < total) device_room(total - kept, floor_of(v));  // the room the kept pages do not give
  return map_range(bytes, out, [&](const Vmm& v, CUdeviceptr va, size_t total) {
    out->granule_mappings = true;
    out->lent = lent;  // on any error below, the pages back to it (map_range's release)
    out->handles.reserve(total / v.gran);
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = CUmemLocation{CU_MEM_LOCATION_TYPE_DEVICE, v.device};
    for (size_t offset = 0; offset < total; offset += v.gran) {
      unsigned long long h = 0;
      if (!lent->take(&h)) {
        CUmemGenericAllocationHandle fresh{};
        piece_check(v.create(&fresh, v.gran, &prop, 0), "allocating a prefill loan's device page", v.gran);
        h = fresh;
      }
      out->handles.push_back(h);
      piece_check(v.map(va + offset, v.gran, 0, CUmemGenericAllocationHandle(h), 0),
                  "mapping a prefill loan's device page", v.gran);
      out->mapped += v.gran;
    }
  });
}

void* expert_page_view(const std::vector<unsigned long long>& handles, DevicePieces* out) {
  return map_range(size_mul(handles.size(), vmm_granularity()), out, [&](const Vmm& v, CUdeviceptr va, size_t) {
    out->granule_mappings = true;
    for (auto h : handles) {
      piece_check(v.map(va + out->mapped, v.gran, 0, h, 0), "mapping prompt expert page", v.gran);
      out->mapped += v.gran;
    }
  }, /*device_only=*/false);
}

namespace {

// vmm_fault_for_test: page moves' driver calls numbered from 1 once armed; those in [first, first + count) fail.
std::atomic<int> g_fault_call{0}, g_fault_first{0}, g_fault_count{0}, g_fault_result{0};
std::atomic<size_t> g_staging_page_limit{0}, g_staging_refusals{0};
constexpr int kVmmRemapAttempts = 3;

CUresult injected() {
  const int count = g_fault_count.load(std::memory_order_relaxed);
  if (!count) return CUDA_SUCCESS;
  const int call = g_fault_call.fetch_add(1, std::memory_order_relaxed) + 1;
  const int first = g_fault_first.load(std::memory_order_relaxed);
  return call >= first && call < first + count ? CUresult(g_fault_result.load(std::memory_order_relaxed))
                                               : CUDA_SUCCESS;
}

// A page move's driver calls on one granule at `at`, each where no fault is injected.
CUresult move_unmap(const Vmm& v, CUdeviceptr at) {
  const CUresult r = injected();
  return r != CUDA_SUCCESS ? r : v.unmap(at, v.gran);
}

CUresult move_map(const Vmm& v, CUdeviceptr at, CUmemGenericAllocationHandle h) {
  const CUresult r = injected();
  return r != CUDA_SUCCESS ? r : v.map(at, v.gran, 0, h, 0);
}

CUresult move_access(const Vmm& v, CUdeviceptr at) {
  if (const CUresult r = injected(); r != CUDA_SUCCESS) return r;
  CUmemAccessDesc access{};
  access.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  return v.set_access(at, v.gran, &access, 1);
}

[[noreturn]] void refused(const char* what, CUresult r) {
  throw PageMoveRefused(std::string("the driver refused ") + what + " (" + std::to_string(int(r)) + ")");
}

// expert_copy_fault_for_test: the waits for relocation copies numbered from 1 once armed; those in [first, first +
// count) answer the error.
std::atomic<int> g_copy_wait{0}, g_copy_fault_first{0}, g_copy_fault_count{0}, g_copy_fault_error{0};

// A relocation's copies waited for (the null stream's): the device's answer, else the test's.
cudaError_t copies_done() {
  const cudaError_t done = cudaStreamSynchronize(nullptr);
  const int count = g_copy_fault_count.load(std::memory_order_relaxed);
  if (done != cudaSuccess || !count) return done;
  const int wait = g_copy_wait.fetch_add(1, std::memory_order_relaxed) + 1;
  const int first = g_copy_fault_first.load(std::memory_order_relaxed);
  return wait >= first && wait < first + count ? cudaError_t(g_copy_fault_error.load(std::memory_order_relaxed))
                                               : cudaSuccess;
}

// A relocation's copy the device refused, before any page took its new backing: for want of memory, the move stops
// there as a refused piece does (the new pieces released, each page as the tables say).  CUDA keeps no such error
// (no failure of the context: is_cuda_context_fatal), and WDDM refuses a copy while the machine's memory is short:
// Qwen4-35B on a 16 GB card, with another process holding most of the machine's free memory pinned while a load's
// residency probe moved pages, latched a lost context there (fail_exception's probe still heard out of memory) and the
// server refused every request.  Any other error is fail_exception's to tell.
[[noreturn]] void copy_refused(const char* what, cudaError_t e, bool to_device) {
  const std::string why = std::string(what) + ": " + cudaGetErrorString(e);
  if (e != cudaErrorMemoryAllocation) throw std::runtime_error(why);
  (void)cudaGetLastError();
  if (to_device) throw OutOfDeviceMemory(why + ", refused by the device for memory");
  throw OutOfHostMemory(why + ", refused by the device for memory");
}

}  // namespace

void expert_copy_fault_for_test(int first, int count, int error) {
  g_copy_fault_count.store(0, std::memory_order_relaxed);
  g_copy_wait.store(0, std::memory_order_relaxed);
  g_copy_fault_first.store(first, std::memory_order_relaxed);
  g_copy_fault_error.store(error, std::memory_order_relaxed);
  g_copy_fault_count.store(std::max(count, 0), std::memory_order_relaxed);
}

int vmm_fault_calls_for_test() { return g_fault_call.load(std::memory_order_relaxed); }

void vmm_limit_expert_staging_for_test(size_t pages) {
  g_staging_refusals.store(0, std::memory_order_relaxed);
  g_staging_page_limit.store(pages, std::memory_order_relaxed);
}

size_t vmm_expert_staging_refusals_for_test() { return g_staging_refusals.load(std::memory_order_relaxed); }

void vmm_fault_for_test(int first, int count, int result) {
  g_fault_count.store(0, std::memory_order_relaxed);
  g_fault_call.store(0, std::memory_order_relaxed);
  g_fault_first.store(first, std::memory_order_relaxed);
  g_fault_result.store(result, std::memory_order_relaxed);
  g_fault_count.store(std::max(count, 0), std::memory_order_relaxed);
}

bool remap_expert_page(DevicePieces& pieces, size_t page, unsigned long long handle) noexcept {
  const Vmm& v = vmm();
  const CUdeviceptr at = CUdeviceptr(pieces.va + page * v.gran);
  CUmemAccessDesc access{};
  access.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  for (int attempt = 0; attempt < kVmmRemapAttempts; ++attempt) {
    v.unmap(at, v.gran);  // what is there, if anything (a refused move may have left it mapped, or not)
    if (v.map(at, v.gran, 0, CUmemGenericAllocationHandle(handle), 0) != CUDA_SUCCESS) continue;
    if (v.set_access(at, v.gran, &access, 1) == CUDA_SUCCESS) return true;
  }
  return false;
}

void replace_expert_view_page(DevicePieces& view, size_t page, unsigned long long handle) {
  const Vmm& v = vmm();
  const CUdeviceptr address = view.va + page * v.gran;
  if (const CUresult r = move_unmap(v, address)) refused("unmapping a prompt expert page", r);
  if (const CUresult r = move_map(v, address, CUmemGenericAllocationHandle(handle)))
    refused("remapping a prompt expert page", r);
  if (const CUresult r = move_access(v, address)) refused("access to a prompt expert page", r);
}

void exchange_expert_backing(DevicePieces& a, size_t ai, DevicePieces& b, size_t bi) {
  const Vmm& v = vmm();
  const auto av = CUdeviceptr(a.va + ai * v.gran), bv = CUdeviceptr(b.va + bi * v.gran);
  const auto ah = CUmemGenericAllocationHandle(a.handles[ai]), bh = CUmemGenericAllocationHandle(b.handles[bi]);
  if (const CUresult r = move_unmap(v, av)) refused("unmapping a resident expert page", r);
  if (const CUresult r = move_unmap(v, bv)) refused("unmapping a host expert page", r);
  if (const CUresult r = move_map(v, av, bh)) refused("remapping a host expert page", r);
  if (const CUresult r = move_map(v, bv, ah)) refused("remapping a resident expert page", r);
  if (const CUresult r = move_access(v, av)) refused("access to a host expert page", r);
  if (const CUresult r = move_access(v, bv)) refused("access to a resident expert page", r);
  std::swap(a.handles[ai], b.handles[bi]);  // the tables follow only a whole exchange
}

namespace {
struct FreshExpertPage {
  const Vmm& v;
  CUmemGenericAllocationHandle h = 0;
  LentPages* return_to = nullptr;

  explicit FreshExpertPage(const Vmm& v) : v(v) {}
  void allocate(bool to_device, LentPages* lent) {
    unsigned long long kept = 0;
    if (to_device && lent && lent->take(&kept)) {
      h = CUmemGenericAllocationHandle(kept);
      return_to = lent;
      return;
    }
    if (to_device) device_room(v.gran, floor_of(v));
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = to_device ? CUmemLocation{CU_MEM_LOCATION_TYPE_DEVICE, v.device}
                              : CUmemLocation{CU_MEM_LOCATION_TYPE_HOST, 0};
    CUmemGenericAllocationHandle fresh{};
    expert_page_check(v.create(&fresh, v.gran, &prop, 0), !to_device, v.gran, "allocating a relocated expert page");
    h = fresh;
  }
  FreshExpertPage(const FreshExpertPage&) = delete;
  FreshExpertPage& operator=(const FreshExpertPage&) = delete;
  FreshExpertPage(FreshExpertPage&& other) noexcept
      : v(other.v), h(std::exchange(other.h, 0)), return_to(other.return_to) {}
  ~FreshExpertPage() {
    if (h && (!return_to || !return_to->keep(h))) v.release(h);
  }
};

void commit_expert_page(const Vmm& v, DevicePieces& pieces, size_t page, FreshExpertPage& fresh, bool to_device,
                        LentPages* lent) {
  const CUdeviceptr at = CUdeviceptr(pieces.va + page * v.gran);
  if (const CUresult r = move_unmap(v, at)) refused("unmapping an expert page to relocate", r);
  if (const CUresult r = move_map(v, at, fresh.h)) refused("remapping a relocated expert page", r);
  if (const CUresult r = move_access(v, at)) refused("access to a relocated expert page", r);
  // A device page leaving: kept for the loan's workspace while the lent pages keep them.
  if (to_device || !lent || !lent->keep(pieces.handles[page]))
    v.release(CUmemGenericAllocationHandle(pieces.handles[page]));
  pieces.handles[page] = std::exchange(fresh.h, 0);
}
}  // namespace

void relocate_expert_page(DevicePieces& pieces, size_t page, bool to_device, LentPages* lent) {
  const Vmm& v = vmm();
  const CUdeviceptr at = CUdeviceptr(pieces.va + page * v.gran);
  FreshExpertPage fresh(v);
  fresh.allocate(to_device, lent);
  // The page's bytes into the new piece through a temporary address, then the page's own address onto the piece.
  CUdeviceptr tmp = 0;
  if (const CUresult r = v.reserve(&tmp, v.gran, v.gran, 0, 0)) refused("an address for a relocated expert page", r);
  struct Staging {
    const Vmm& v;
    CUdeviceptr at;
    bool mapped = false;
    ~Staging() {
      if (mapped) v.unmap(at, v.gran);
      v.address_free(at, v.gran);
    }
  } staging{v, tmp};
  if (const CUresult r = move_map(v, tmp, fresh.h)) refused("mapping a relocated expert page", r);
  staging.mapped = true;
  if (const CUresult r = move_access(v, tmp)) refused("access to a relocated expert page", r);
  copy_page_bytes(reinterpret_cast<void*>(tmp), reinterpret_cast<const void*>(at), v.gran, nullptr);
  if (const cudaError_t copied = copies_done(); copied != cudaSuccess)
    copy_refused("copying a relocated expert page", copied, to_device);
  commit_expert_page(v, pieces, page, fresh, to_device, lent);
}

int ExpertRelocationStaging::clear() {
  if (!address) return CUDA_SUCCESS;
  const Vmm& v = vmm();
  // Unmap from the end so a refusal leaves a prefix to try again, and release the VA only once no alias remains.
  while (mapped) {
    CUresult r;
    int attempts = 0;
    do {
      r = move_unmap(v, CUdeviceptr(address) + mapped - v.gran);
    } while (r != CUDA_SUCCESS && ++attempts < kVmmRemapAttempts);
    if (r != CUDA_SUCCESS) return r;
    mapped -= v.gran;
  }
  if (const CUresult r = v.address_free(CUdeviceptr(address), bytes)) return r;
  address = 0;
  bytes = 0;
  return CUDA_SUCCESS;
}

ExpertRelocationStaging::~ExpertRelocationStaging() {
  if (const int r = clear())
    std::fprintf(stderr, "flyx-cuda: the driver still refused expert staging cleanup at close (%d)\n", r);
}

void ExpertRelocationStaging::release() {
  if (const auto r = CUresult(clear())) refused("cleaning up expert relocation staging", r);
}

void relocate_expert_pages(DevicePieces& pieces, std::span<const size_t> pages, bool to_device, LentPages* lent,
                           ExpertRelocationStaging& staging, size_t& changing,
                           const std::function<void(size_t)>& committed) {
  changing = SIZE_MAX;
  staging.release();
  if (pages.empty()) return;
  const Vmm& v = vmm();
  std::vector<FreshExpertPage> fresh;
  fresh.reserve(pages.size());
  size_t batch = pages.size();
  for (size_t first = 0; first < pages.size(); first += batch) {
    batch = std::min(batch, pages.size() - first);
    for (;;) {
      const size_t bytes = size_mul(batch, v.gran);
      CUdeviceptr tmp = 0;
      CUresult r;
      const size_t limit = g_staging_page_limit.load(std::memory_order_relaxed);
      if (limit && batch > limit) {
        g_staging_refusals.fetch_add(1, std::memory_order_relaxed);
        r = CUDA_ERROR_OUT_OF_MEMORY;
      } else {
        r = v.reserve(&tmp, bytes, v.gran, 0, 0);
      }
      if (r == CUDA_SUCCESS) {
        staging.address = tmp;
        staging.bytes = bytes;
        break;
      }
      if (batch == 1) refused("an address for a relocated expert page", r);
      batch /= 2;
    }
    std::exception_ptr failure;
    size_t ready = 0;
    try {
      for (; ready < batch; ++ready) {
        auto& page = fresh.emplace_back(v);
        page.allocate(to_device, lent);
        const auto at = CUdeviceptr(staging.address) + ready * v.gran;
        if (const CUresult r = move_map(v, at, page.h)) refused("mapping a relocated expert page", r);
        staging.mapped += v.gran;
        if (const CUresult r = move_access(v, at)) refused("access to a relocated expert page", r);
      }
    } catch (...) {
      failure = std::current_exception();
    }
    if (ready) {
      try {
        for (size_t i = 0; i < ready; ++i)
          copy_page_bytes(reinterpret_cast<void*>(staging.address + i * v.gran),
                          reinterpret_cast<const void*>(pieces.va + pages[first + i] * v.gran), v.gran, nullptr);
        if (const cudaError_t copied = copies_done(); copied != cudaSuccess)
          copy_refused("copying relocated expert pages", copied, to_device);
      } catch (...) {
        // Drained before the staging goes; out of memory again is no error for a later call to read as its own.
        if (cudaStreamSynchronize(nullptr) == cudaErrorMemoryAllocation) (void)cudaGetLastError();
        staging.clear();
        throw;
      }
    }
    // The fresh handles retain the copies. Clear staging before publishing any remaps so a failed cleanup
    // can leave the batch uncommitted, including when its handles came from the prefill loan pool.
    staging.release();
    for (size_t i = 0; i < ready; ++i) {
      changing = pages[first + i];
      commit_expert_page(v, pieces, changing, fresh[i], to_device, lent);
      committed(first + i);
      changing = SIZE_MAX;
    }
    // A refused allocation or staging map leaves that page alone. Any prepared prefix has already been committed.
    if (failure) std::rethrow_exception(failure);
    fresh.clear();
  }
}

bool grant_host_reads(const DevicePieces& pieces, size_t page) {
  const Vmm& v = vmm();
  CUmemAccessDesc access[2]{};
  access[0].location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
  access[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  access[1].location = {CU_MEM_LOCATION_TYPE_HOST, 0};
  access[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;  // read-only lets the driver fault copying into the page
  return v.set_access(CUdeviceptr(pieces.va + page * v.gran), v.gran, access, 2) == CUDA_SUCCESS;
}

void expert_page_check(int result, bool host, size_t bytes, const char* what) {
  if (host && result == CUDA_ERROR_OUT_OF_MEMORY)
    throw OutOfHostMemory("out of host memory: " + std::to_string(bytes >> 20) + " MiB of experts in pinned host " +
                          "memory, the driver refused a page of it (close other programs to free host memory, or use "
                          "a smaller quantization)");
  piece_check(CUresult(result), what, bytes);
}

void* expert_pages(size_t bytes, size_t resident, DevicePieces* out, std::span<const uint8_t> placement) {
  return map_range(bytes, out, [&](const Vmm& v, CUdeviceptr va, size_t total) {
    out->granule_mappings = true; // each mapping occupies one granule
    out->handles.reserve(total / v.gran);
    if (resident) device_room(resident, floor_of(v));
    for (size_t offset = 0; offset < total; offset += v.gran) {
      const bool host = placement.empty() ? offset >= resident : !placement[offset / v.gran];
      CUmemAllocationProp prop{};
      prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
      prop.location = host ? CUmemLocation{CU_MEM_LOCATION_TYPE_HOST, 0}
                           : CUmemLocation{CU_MEM_LOCATION_TYPE_DEVICE, v.device};
      CUmemGenericAllocationHandle handle{};
      // A host page refused is the machine's memory short (the open fails saying so); a device page, the GPU's.
      CUresult made = host ? injected() : CUDA_SUCCESS;  // vmm_fault_for_test: a host page refused too
      if (made == CUDA_SUCCESS) made = v.create(&handle, v.gran, &prop, 0);
      expert_page_check(made, host, host ? total - resident : v.gran, "allocating expert page");
      out->handles.push_back(handle);
      piece_check(v.map(va + offset, v.gran, 0, handle, 0), "mapping expert page", v.gran);
      out->mapped += v.gran;
    }
  }, /*device_only=*/false);
}

namespace {
std::mutex g_probe_mu;
int g_probe = -1;                    // under g_probe_mu: 1 the driver maps expert pages, 0 it does not, -1 not known yet
bool g_probe_short = false;          // under g_probe_mu: the last probe refused for want of host memory
std::chrono::steady_clock::time_point g_probe_short_at;  // under g_probe_mu: when it refused
std::atomic<int> g_probe_retry_ms{5000};  // how long such a refusal stands (expert_pages_retry_for_test)
std::string g_expert_pages_refusal;  // under g_probe_mu: why the probe refused
}  // namespace

void expert_pages_retry_for_test(int ms) { g_probe_retry_ms.store(ms, std::memory_order_relaxed); }

// The driver's answer is probed once it is wanted and kept once it is definite; a later refusal of device pieces turns
// VMM off for the process (map_range sets g_vmm_fallback), and then expert_pages maps nothing either, so the plan takes
// the CPU path rather than fail to load.  A probe the driver refuses is the same, no mapped experts and its reason kept
// for expert_pages_refusal, never an error of the load; but a refusal for want of host memory says nothing of the device
// and may be a moment's (another program's), so it is not kept for the process: it stands five seconds, and the first
// call after them probes again, the first the host has room for mapping expert pages.  Standing, it keeps the many
// estimates of one fit (thousands in a Qwen4-35B load, each asking) to one answer and off the driver.
bool expert_pages_supported() {
  if (!vmm_supported()) return false;
  std::lock_guard<std::mutex> lock(g_probe_mu);
  if (g_probe < 0) {
    if (g_probe_short && std::chrono::steady_clock::now() - g_probe_short_at <
                             std::chrono::milliseconds(g_probe_retry_ms.load(std::memory_order_relaxed)))
      return false;
    try {
      DevicePieces probe;
      g_probe = expert_pages(vmm_granularity(), 0, &probe) != nullptr ? 1 : 0;
      g_probe_short = false;
      if (g_probe) g_expert_pages_refusal.clear();
    } catch (const OutOfHostMemory& e) {
      g_expert_pages_refusal = std::string("the driver refused a host-backed page of experts: ") + e.what();
      g_probe_short = true;
      g_probe_short_at = std::chrono::steady_clock::now();
      return false;
    } catch (const std::exception& e) {
      g_expert_pages_refusal = std::string("the driver refused a host-backed page of experts: ") + e.what();
      g_probe = 0;
    }
  }
  return g_probe == 1 && vmm_supported();
}

void vmm_fallback_for_test(bool on) { g_vmm_fallback.store(on, std::memory_order_relaxed); }

std::string expert_pages_refusal() {
  {
    // A refusal for want of host memory (never kept) is the reason of the plan just made without mapped experts: asked
    // for it, the driver is not probed again (the next plan's probe is), so the reason and the plan agree.
    std::lock_guard<std::mutex> lock(g_probe_mu);
    if (g_probe < 0 && g_probe_short) return g_expert_pages_refusal;
  }
  if (expert_pages_supported()) return {};
  if (const Vmm& v = vmm(); !v.missing.empty()) return v.missing + " (no virtual memory management)";
  if (g_vmm_fallback.load(std::memory_order_relaxed))
    return "the driver refused device memory in pieces earlier in this process, so virtual memory management is off";
  std::lock_guard<std::mutex> lock(g_probe_mu);
  return g_expert_pages_refusal.empty() ? "the driver refused a host-backed page of experts" : g_expert_pages_refusal;
}

void* device_alias(size_t bytes, DevicePieces* out) {
  const Vmm& v = vmm();
  if (!vmm_supported() || bytes == 0) return nullptr;
  device_room(v.gran, floor_of(v));
  return map_range(bytes, out, [&](const Vmm& v, CUdeviceptr va, size_t total) {
    out->granule_mappings = true;
    create_pieces(v, v.gran, &out->handles, "allocating device memory to alias");
    for (; out->mapped < total; out->mapped += v.gran)
      piece_check(v.map(va + out->mapped, v.gran, 0, CUmemGenericAllocationHandle(out->handles[0]), 0),
                  "mapping aliased device memory", total);
  });
}

VmmSlab::~VmmSlab() {
  if (handles.empty() && kept.empty()) return;
  const Vmm& v = vmm();
  if (!v.missing.empty()) return;
  for (unsigned long long h : handles)
    if (h) v.release(CUmemGenericAllocationHandle(h));
  for (unsigned long long h : kept)
    if (h) v.release(CUmemGenericAllocationHandle(h));
}

void VmmSlab::hold(size_t pieces) {
  std::lock_guard<std::mutex> lock(mu);
  holders.insert(pieces);
}

void VmmSlab::unhold(size_t pieces) {
  std::lock_guard<std::mutex> lock(mu);
  if (const auto it = holders.find(pieces); it != holders.end()) holders.erase(it);
}

size_t VmmSlab::held() {
  std::lock_guard<std::mutex> lock(mu);
  return holders.empty() ? 0 : *holders.rbegin();
}

void prefill_vmm_free(flyx_bmodel* m) {
  if (!m) return;
  const Vmm& v = vmm();
  if (m->prefill_va && v.missing.empty() && m->prefill_slab) {
    (void)cudaDeviceSynchronize();
    const size_t g = m->prefill_slab->gran;
    for (size_t o = 0; o < m->prefill_va_bytes; o += g) v.unmap(CUdeviceptr(m->prefill_va) + o, g);
    v.address_free(CUdeviceptr(m->prefill_va), std::max(m->prefill_va_reserved, m->prefill_va_bytes));
  }
  m->prefill_va = 0;
  m->prefill_va_bytes = 0;
  m->prefill_va_reserved = 0;
  m->prefill_slab.reset();
  m->prefill_zero_ptr = nullptr;
  m->prefill_zero_bytes = 0;
  m->prefill_dirty = false;
}

namespace {
std::atomic<int> g_prefill_zero_fault{0};  // prefill_zero_fault_for_test's error, taken by the next slab's zeroing
}  // namespace

void prefill_zero_fault_for_test(int error) { g_prefill_zero_fault.store(error, std::memory_order_relaxed); }

void* prefill_vmm_alloc(flyx_bmodel* m, size_t bytes, size_t* actual_bytes, size_t reserve) {
  const Vmm& v = vmm();
  if (!v.missing.empty() || bytes == 0) return nullptr;
  const size_t total = round_up(bytes, v.gran);
  const size_t pieces = total / v.gran;
  const size_t reserved = std::max(total, round_up(reserve, v.gran));
  auto slab = std::make_shared<VmmSlab>();
  slab->gran = v.gran;
  slab->bytes = total;
  slab->handles.reserve(pieces);
  CUmemAllocationProp dp{};
  dp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  dp.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
  CUmemAccessDesc access{};
  access.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUdeviceptr va = 0;
  if (v.reserve(&va, reserved, v.gran, 0, 0) != CUDA_SUCCESS) return nullptr;
  size_t mapped_n = 0;
  auto cleanup = [&] {
    for (size_t i = 0; i < mapped_n; ++i) v.unmap(va + i * v.gran, v.gran);
    v.address_free(va, reserved);
  };
  for (size_t i = 0; i < pieces; ++i) {
    CUmemGenericAllocationHandle h = 0;
    if (v.create(&h, v.gran, &dp, 0) != CUDA_SUCCESS) {
      cleanup();
      return nullptr;
    }
    slab->handles.push_back(h);
    if (v.map(va + i * v.gran, v.gran, 0, h, 0) != CUDA_SUCCESS) {
      cleanup();
      return nullptr;
    }
    ++mapped_n;
  }
  if (v.set_access(va, total, &access, 1) != CUDA_SUCCESS) {
    cleanup();
    return nullptr;
  }
  // Refused here, the mappings and the reserved range are this call's to give back (the slab releases its handles).
  const int fault = g_prefill_zero_fault.exchange(0, std::memory_order_relaxed);
  const cudaError_t zeroed = fault ? cudaError_t(fault) : cudaMemset(reinterpret_cast<void*>(va), 0, bytes);
  if (zeroed != cudaSuccess) {
    cleanup();
    ck(zeroed, "cudaMemset(prefill slab)");
  }
  m->prefill_va = va;
  m->prefill_va_bytes = total;
  m->prefill_va_reserved = reserved;
  m->prefill_slab = std::move(slab);
  if (actual_bytes) *actual_bytes = total;
  return reinterpret_cast<void*>(va);
}

void prefill_vmm_reclaim(flyx_bmodel* m) {
  const Vmm& v = vmm();
  VmmSlab* slab = m ? m->prefill_slab.get() : nullptr;
  if (!slab || slab->kept.empty() || !v.missing.empty()) return;
  const size_t have = slab->handles.size(), held = slab->held();
  const size_t keep = held > have ? std::min(slab->kept.size(), held - have) : 0;
  reclaim_prefill_tail(slab->kept, keep, [&](auto h) { return v.release(h) == CUDA_SUCCESS; });
  m->prefill_bytes = (slab->handles.size() + slab->kept.size()) * slab->gran;
}

bool prefill_vmm_resize(flyx_bmodel* m, size_t bytes, size_t* fresh) {
  const Vmm& v = vmm();
  VmmSlab* slab = m ? m->prefill_slab.get() : nullptr;
  if (!slab || !m->prefill_va || !v.missing.empty() || bytes == 0) return false;
  const size_t total = round_up(bytes, slab->gran);
  if (total > m->prefill_va_reserved) return false;
  const size_t g = slab->gran, want = total / g, have = slab->handles.size();
  const CUdeviceptr va = CUdeviceptr(m->prefill_va);
  if (fresh) *fresh = total;
  if (want < have) {
    // The pieces past the narrower slab: unmapped here; released but where a pool still maps them (kept, in order,
    // before the ones an earlier narrowing kept): released while a pool maps one, the device would keep it anyway and
    // a wider slab would make another beside it.
    std::vector<unsigned long long> tail(slab->handles.begin() + std::ptrdiff_t(want), slab->handles.end());
    tail.insert(tail.end(), slab->kept.begin(), slab->kept.end());
    // Wait for any in-flight default-stream memset or kernel reading the slab before unmapping its tail pages.
    CK(cudaDeviceSynchronize());
    const CUresult result = unmap_prefill_tail(
        want, have, [&](size_t i) { return v.unmap(va + i * g, g); },
        [&](size_t begin, size_t end) {
          for (size_t i = begin; i < end; ++i) {
            if (v.map(va + i * g, g, 0, slab->handles[i], 0) != CUDA_SUCCESS)
              throw InvalidDeviceMapping("could not restore a prefill slab mapping");
          }
          CUmemAccessDesc access{};
          access.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
          access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
          if (v.set_access(va + begin * g, (end - begin) * g, &access, 1) != CUDA_SUCCESS)
            throw InvalidDeviceMapping("could not restore access to the prefill slab");
        });
    piece_check(result, "unmapping the prefill slab's tail", total);
    slab->handles.resize(want);
    slab->kept = std::move(tail);
    prefill_vmm_reclaim(m);
  } else if (want > have) {
    CUmemAllocationProp dp{};
    dp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    dp.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
    CUmemAccessDesc access{};
    access.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    // Kept pieces back first (a pool's: not zeroed), then new ones; refused part way, the slab as it was.
    std::vector<unsigned long long> made;
    size_t reused = 0, mapped = have, first_new = 0;
    auto undo = [&] {
      for (size_t i = have; i < mapped; ++i) v.unmap(va + i * g, g);
      for (unsigned long long h : made) v.release(CUmemGenericAllocationHandle(h));
    };
    try {
      for (size_t i = have; i < want; ++i) {
        CUmemGenericAllocationHandle h = 0;
        if (reused < slab->kept.size()) {
          h = CUmemGenericAllocationHandle(slab->kept[reused++]);
        } else {
          device_room(g, pieces_floor());
          if (v.create(&h, g, &dp, 0) != CUDA_SUCCESS) throw OutOfDeviceMemory("prefill buffers: a wider slab's piece");
          made.push_back(h);
        }
        if (v.map(va + i * g, g, 0, h, 0) != CUDA_SUCCESS) {
          if (!made.empty() && made.back() == h) {
            v.release(h);
            made.pop_back();
          }
          throw std::runtime_error("prefill buffers: mapping a wider slab's piece");
        }
        ++mapped;
      }
      if (v.set_access(va + have * g, (want - have) * g, &access, 1) != CUDA_SUCCESS)
        throw std::runtime_error("prefill buffers: granting access to a wider slab");
      // The new pieces zeroed before the slab takes them: refused, they go back with the rest (undo), where zeroed
      // after, they stayed mapped past prefill_va_bytes, which prefill_vmm_free unmaps to.
      first_new = (have + reused) * g;
      if (total > first_new) {
        const int fault = g_prefill_zero_fault.exchange(0, std::memory_order_relaxed);
        ck(fault ? cudaError_t(fault)
                 : cudaMemset(reinterpret_cast<void*>(va + first_new), 0, total - first_new),
           "cudaMemset(wider prefill slab)");
      }
    } catch (...) {
      undo();
      throw;
    }
    for (size_t i = 0; i < reused; ++i) slab->handles.push_back(slab->kept[i]);
    slab->kept.erase(slab->kept.begin(), slab->kept.begin() + std::ptrdiff_t(reused));
    slab->handles.insert(slab->handles.end(), made.begin(), made.end());
    if (fresh) *fresh = first_new;
  }
  slab->bytes = total;
  m->prefill_va_bytes = total;
  return true;
}

}  // namespace flyx::cuda

void* flyx_seq::pageable_alloc_raw(size_t bytes) {
  if (dry) {
    dry_host_bytes += bytes;
    dry_pageable_bytes += bytes;
    return reinterpret_cast<void*>(uintptr_t(256));
  }
  if (bytes == 0) return nullptr;
  void* p = nullptr;
#if defined(_WIN32)
  p = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!p)
    throw std::runtime_error("K/V in pageable host memory: VirtualAlloc failed (" + std::to_string(GetLastError()) +
                             ")");
#else
  p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) throw std::runtime_error("K/V in pageable host memory: mmap failed");
#endif
  pageable_allocs.push_back({p, bytes});
  return p;
}

namespace {

// Pages of the process's own (committed, zeroed by the system) for a host arena the driver's allocation refused.
void* own_pages(size_t bytes) {
#if defined(_WIN32)
  return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  return p == MAP_FAILED ? nullptr : p;
#endif
}

void free_own_pages(void* p, size_t bytes) {
#if defined(_WIN32)
  (void)bytes;
  VirtualFree(p, 0, MEM_RELEASE);
#else
  munmap(p, bytes);
#endif
}

// Pages at an address the driver would not map: their memory given back, the addresses kept for the process, so
// that no later allocation lands there.  The addresses stay reserved for the life of the process, as intended: no
// memory behind them, and at most kOwnPageAddresses arena sizes of addresses for each refused arena.
void set_aside(void* p, size_t bytes) {
#if defined(_WIN32)
  VirtualFree(p, bytes, MEM_DECOMMIT);
#else
  mmap(p, bytes, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
#endif
}

std::string refusal(cudaError_t e) { return std::string(cudaGetErrorString(e)) + " (" + std::to_string(int(e)) + ")"; }

// The addresses host_arena_alloc's own pages try after the driver's allocation was refused.
constexpr int kOwnPageAddresses = 2;

}  // namespace

// The driver's allocation first.  A refused call leaves nothing behind: what it returned is freed, and its error
// cleared (the runtime keeps it as the last error, which a later check would read as its own).  After a refused mapped
// allocation the driver can refuse the next one at the address it picks again ("resource already mapped": Windows,
// v0.3.0's re-release, the session the load could not reserve and then the first request's), which a retry of the same
// call would meet again; so pages of the process's own, registered, at an address it chooses, one the driver will not
// map set aside while the next is tried.  Only where the device reads registered pages at the host's address: on
// Windows' WDDM driver it does not, and the refused call is cleaned up and refused, the next request trying again.
void* flyx_seq::host_arena_alloc(size_t bytes) {
  using namespace flyx::cuda;
  host_allocs.reserve(host_allocs.size() + 1);
  host_pages.reserve(host_pages.size() + 1);
  if (!ensure_commit_headroom(bytes)) {
    char size[32];
    std::snprintf(size, sizeof(size), "%.2f GB", bytes / 1e9);
    throw OutOfHostMemory(std::string("the session's ") + size +
                          " of page-locked host memory the GPU reads (K/V past its part, checkpoints) could not be "
                          "committed (system commit limit reached). The machine's commit memory is short now: a later "
                          "request tries again; a shorter context (--ctx) needs less");
  }
  void* p = nullptr;
  const cudaError_t first = host_alloc_mapped(&p, bytes);
  if (first == cudaSuccess) {
    std::memset(p, 0, bytes);
    host_allocs.push_back(p);
    return p;
  }
  if (p) (void)cudaFreeHost(p);
  (void)cudaGetLastError();
  std::string own = "the system gave none";
  int at_host = 0;  // the device reads registered pages at the host's address (not on Windows' WDDM driver)
  if (registered_at_host_address(&at_host) != cudaSuccess || !at_host) {
    (void)cudaGetLastError();
    own = "not tried: the device reads registered pages at another address than the host's";
  }
  for (int at = 0; at_host && at < kOwnPageAddresses; ++at) {
    void* pages = own_pages(bytes);
    if (!pages) break;
    const cudaError_t r = host_register_mapped(pages, bytes);
    if (r == cudaSuccess) {
      // Kernels read the arena at its host address (a copy kept in host memory, positions past the device's part).
      // The driver's mapped allocation is there under UVA; registered pages are only where the device can use the
      // host's pointer for registered memory (the attribute asked above), else at another address: refused then, as no
      // arena, rather than faulted at the first round that reads it.
      void* at_device = nullptr;
      const cudaError_t d = host_device_pointer(&at_device, pages);
      if (d == cudaSuccess && at_device == pages) {
        host_pages.push_back({pages, bytes});
        return pages;
      }
      (void)cudaHostUnregister(pages);
      (void)cudaGetLastError();
      free_own_pages(pages, bytes);
      own = d == cudaSuccess ? "the device reads registered pages at another address than the host's"
                             : "its device address refused, " + refusal(d);
      break;
    }
    (void)cudaGetLastError();
    own = refusal(r);
    if (r != cudaErrorAlreadyMapped && r != cudaErrorHostMemoryAlreadyRegistered) {
      free_own_pages(pages, bytes);
      break;
    }
    set_aside(pages, bytes);  // the address refused: the next pages elsewhere
  }
  char size[32];
  std::snprintf(size, sizeof(size), "%.2f GB", bytes / 1e9);
  throw OutOfHostMemory(std::string("the session's ") + size +
                        " of page-locked host memory the GPU reads (K/V past its part, checkpoints) was refused: "
                        "allocated, " + refusal(first) + "; registered, " + own +
                        ". The machine's page-locked memory is short now: a later request tries again; a shorter "
                        "context (--ctx) needs less");
}

void flyx_seq::release_host_pages() {
  for (const auto& [p, bytes] : host_pages) {
    cudaHostUnregister(p);
    free_own_pages(p, bytes);
  }
  host_pages.clear();
}

flyx_seq::Tiered flyx_seq::tiered_alloc(size_t positions, size_t row, int role, int parity, int scale_floats,
                                        bool pageable, int ring_tail, bool even_dev, int cache_dev_pos) {
  Tiered t;
  const int dev_pos_req = cache_dev_pos >= 0 ? cache_dev_pos : device_positions;
  const size_t want = positions * row;
  if (dev_pos_req < 0 || size_t(dev_pos_req) >= positions) {
    t.at = alloc<uint8_t>(want);
    t.device_rows = int(std::min<size_t>(positions, INT32_MAX));
    return t;
  }
  const Vmm& v = vmm();
  if (!v.missing.empty()) throw std::runtime_error("K/V in host memory: " + v.missing);
  const size_t total = round_up(want, v.gran);
  // The device part rounds down to the granularity: the rows past it go to the host with the rest.
  // Strata pageable layers require an even device_rows split so no Strata pair straddles device and pageable RAM;
  // enforcing the same even rounding for all page-eligible layers keeps device_positions and staging slots identical
  // across pinned and pageable layers in hybrid auto mode.
  const size_t dev = tiered_device_bytes(dev_pos_req, row, v.gran, pageable || even_dev);
  const size_t host = total - dev;
  t.device_rows = int(dev / row);
  // The staging the view's rest maps: one for the caches of a role, size, parity, and split boundary, which attentions
  // read in turn, in the pool (pool_finish).
  size_t stage = host, held = host / row;  // the staging's bytes, and the positions past the device part it holds
  if (stage_window > 0) {
    const long long want_w = std::max<long long>(stage_window, (long long)stage_reach - t.device_rows);
    const size_t whole = size_t((want_w + kFlashWindowAlign - 1) / kFlashWindowAlign * kFlashWindowAlign);
    if (whole * row < host) stage = round_up(whole * row, v.gran), held = whole;  // the rest of the piece unused
  }
  t.stage_rows = int(std::min<size_t>(held, INT32_MAX));
  int slot = -1;
  for (size_t i = 0; i < staging.size(); ++i)
    if (staging[i].role == role && staging[i].bytes == stage && staging[i].parity == parity &&
        staging[i].device_rows == t.device_rows)
      slot = int(i);
  if (slot < 0) {
    slot = int(staging.size());
    staging.push_back({role, parity, stage, staging_bytes, row, t.device_rows});
    staging_bytes += stage;  // a multiple of the granularity, as each offset
    if (scale_floats) staging.back().scales = alloc<float>(stage / row * size_t(scale_floats));
  }
  t.slot = slot;
  t.scales = staging[size_t(slot)].scales;

  if (pageable) {
    // When dev is not a multiple of row, slot t.device_rows straddles the VMM boundary dev and its prefix bytes live
    // in the device handle `hd` that `view` also maps for staged reads. Skip that straddling slot (ring_pad = 1) so
    // every tail-ring slot lies strictly inside the private ring handle `hr` (va + dev) and staging into `view` at
    // device_positions can never clobber or race with a wrapped tail-ring token.
    const int ring_pad = (dev > 0 && (dev % row) != 0) ? 1 : 0;
    t.page_ring_base = t.device_rows + ring_pad;
    t.page_ring = t.page_ring_base + ring_tail;
    const size_t host_want = (positions - size_t(t.device_rows)) * row;
    t.page = static_cast<uint8_t*>(pageable_alloc_raw(host_want));
    const size_t ring_bytes = size_t(ring_tail) * row;
    const size_t ring_vmm_bytes = size_t(ring_tail + ring_pad) * row;
    if (cache_dev_pos < 0) device_positions = std::min(device_positions, t.device_rows);
    if (dry) {
      if (dev == 0) {
        t.at = alloc<uint8_t>(ring_bytes);
      } else {
        dry_bytes += dev + round_up(ring_vmm_bytes, v.gran);
        t.at = reinterpret_cast<void*>(uintptr_t(256));
      }
      t.view = reinterpret_cast<void*>(uintptr_t(256));
      return t;
    }
    CUmemAllocationProp dp{};
    dp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    dp.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
    CUmemAccessDesc access{};
    access.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    mapped.push_back(Mapped{});
    Mapped& m = mapped.back();
    m.dev = dev;
    m.bytes = total;
    m.stage = stage;
    m.slot = slot;
    CUdeviceptr vw = 0;
    check(v.reserve(&vw, total, v.gran, 0, 0), "reserving addresses for a view");
    m.view = vw;
    if (dev == 0) {
      m.va = 0;
      m.va_bytes = 0;
      t.at = alloc<uint8_t>(ring_bytes);
    } else {
      const size_t ring_vmm = round_up(ring_vmm_bytes, v.gran);
      const size_t va_sz = dev + ring_vmm;
      CUdeviceptr va = 0;
      check(v.reserve(&va, va_sz, v.gran, 0, 0), "reserving addresses for a pageable ring");
      m.va = va;
      m.va_bytes = va_sz;
      device_room(dev + ring_vmm, floor_of(v));
      create_pieces(v, dev, &m.dev_handles, "allocating device memory");
      map_pieces(v, va, dev, m.dev_handles, "mapping device memory");
      map_pieces(v, vw, dev, m.dev_handles, "mapping a view's device memory");
      create_pieces(v, ring_vmm, &m.ring_handles, "allocating device tail ring");
      map_pieces(v, va + dev, ring_vmm, m.ring_handles, "mapping device tail ring");
      check(v.set_access(va, va_sz, &access, 1), "granting the device access");
      CK(cudaMemsetAsync(reinterpret_cast<void*>(va), 0, dev + ring_vmm_bytes, st));
      t.at = reinterpret_cast<void*>(va);
    }
    t.view = reinterpret_cast<void*>(vw);
    return t;
  }

  if (cache_dev_pos < 0) device_positions = std::min(device_positions, t.device_rows);  // what every cache keeps on the device, at most
  if (dry) {
    dry_bytes += dev;
    dry_host_bytes += host;
    dry_mapped_bytes += host;
    t.at = t.view = reinterpret_cast<void*>(uintptr_t(256));
    return t;
  }
  CUmemAllocationProp dp{}, hp{};
  dp.type = hp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  dp.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
  hp.location = {CU_MEM_LOCATION_TYPE_HOST, 0};
  CUmemAccessDesc access{};
  access.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  mapped.push_back(Mapped{});
  Mapped& m = mapped.back();
  m.dev = dev;
  m.bytes = total;
  m.va_bytes = total;
  m.stage = stage;
  m.slot = slot;
  CUdeviceptr va = 0, vw = 0;
  check(v.reserve(&va, total, v.gran, 0, 0), "reserving addresses");
  m.va = va;
  check(v.reserve(&vw, total, v.gran, 0, 0), "reserving addresses for a view");
  m.view = vw;
  CUmemGenericAllocationHandle hh = 0;
  if (dev) {
    device_room(dev, floor_of(v));
    create_pieces(v, dev, &m.dev_handles, "allocating device memory");
    map_pieces(v, va, dev, m.dev_handles, "mapping device memory");
    map_pieces(v, vw, dev, m.dev_handles, "mapping a view's device memory");
  }
  check(v.create(&hh, host, &hp, 0), "allocating host memory");
  m.rest = hh;
  check(v.map(va + dev, host, 0, hh, 0), "mapping host memory");
  check(v.set_access(va, total, &access, 1), "granting the device access");
  // the view's staging, and its access, once the pool is there (pool_finish)
  CK(cudaMemsetAsync(reinterpret_cast<void*>(va), 0, want, st));  // as alloc's
  t.at = reinterpret_cast<void*>(va);
  t.view = reinterpret_cast<void*>(vw);
  return t;
}

namespace {

// The pinned host-to-device rate of `bytes` from `host` to `dev` on `st`: the best of three copies after one that
// warms the path, bytes a second (0 if it could not be timed).
double lane_rate_probe(const void* host, void* dev, size_t bytes, cudaStream_t st) {
  if (bytes == 0) return 0;
  cudaEvent_t a = nullptr, b = nullptr;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  float best = 0;
  for (int i = 0; i < 4; ++i) {
    CK(cudaEventRecord(a, st));
    CK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, st));
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    if (i > 0 && ms > 0 && (best == 0 || ms < best)) best = ms;
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return best > 0 ? double(bytes) / (double(best) * 1e-3) : 0;
}

}  // namespace

void flyx_seq::pool_finish() {
  // build_seq holds prefill_mu through sizing, holding and mapping the shared slab.
  if (staging.empty()) return;  // no cache in tiers: the copy, if any, has only its device home
  const Vmm& v = vmm();
  if (!v.missing.empty()) throw std::runtime_error("K/V in host memory: " + v.missing);
  // The copies in host memory read through stagings after the copies on the device: the K/V stagings
  // and (when available) the model's VMM prefill slab share the tail of the pool.  During prefill, K/V stagings occupy
  // [owned_pool_bytes - staging_bytes, owned_pool_bytes) and prefill_bufs occupies [owned_pool_bytes, pool_bytes),
  // disjoint from each other; during strata-only decode both are idle and the whole pool holds resident copies and the
  // copy ring.
  copy_chunk_bytes = 0;
  // The copies in host memory's most: 16 positions' codes, a position's grids, a whole copy's span.
  size_t code_group = 0, grid = 0, whole = 0;
  for (const flyx::cuda::KvBuf& b : kv)  // a chunk's codes and grids, K's and V's
    if (b.copy_hosted) {
      copy_chunk_bytes = std::max(copy_chunk_bytes, copy_chunk_span(b, copy_chunk_positions));
      code_group = std::max(code_group, b.q_group);
      grid = std::max(grid, size_t(b.nkv) * sizeof(__half2));
      whole = std::max(whole, copy_chunk_span(b, int(strata_positions(cap))));
    }
  copy_stage_off = copy_bytes;
  const std::shared_ptr<flyx::cuda::VmmSlab> slab = m ? m->prefill_slab : nullptr;
  const size_t prefill_avail = slab ? slab->bytes : 0;
  // copy_calendar: the ring's bytes as one ring of positions (copy_calendar.h), as many chunks in flight as they hold.
  // Staged ahead, it takes more bytes where the pool's memory holds them anyway (the stagings and the prefill slab it
  // overlays), up to a copy at the full context and two chunks more: a whole copy landed before its attention while
  // the one before it still holds its last chunk.  The pool's own bytes, and whether it maps the slab, stay those of
  // the buffers it was sized with, so the session's size is the same.
  calendar = m && m->opt.copy_calendar && copy_ring > 0 && copy_chunk_bytes > 0;
  if (calendar) {
    // Heterogeneous KV layers can take max(q_group) from one layer and max(nkv) from another;
    // size a single ring buffer to hold at least copy_chunk_positions in the shared calendar layout.
    copy_chunk_bytes =
        std::max(copy_chunk_bytes, flyx::cuda::calendar::layout(copy_chunk_positions, code_group, grid).bytes);
    whole = std::max(whole, flyx::cuda::calendar::layout(int(strata_positions(cap)), code_group, grid).bytes);
    size_t ring_bytes = size_t(copy_ring) * copy_chunk_bytes;
    if (copy_ring > 1) {
      const size_t sized = round_up(copy_bytes + ring_bytes, v.gran);
      const bool slab_used = sized > staging_bytes && prefill_avail > 0;
      const size_t owned = pool_owned(sized, staging_bytes, prefill_avail, v.gran);
      const size_t room = owned + (slab_used ? prefill_avail : 0);
      auto same = [&](size_t r) {
        const size_t need = round_up(copy_bytes + r, v.gran);
        return pool_owned(need, staging_bytes, prefill_avail, v.gran) == owned &&
               (need > staging_bytes && prefill_avail > 0) == slab_used;
      };
      size_t lo = ring_bytes, hi = room > copy_bytes ? std::min(whole + 2 * copy_chunk_bytes, room - copy_bytes) : 0;
      while (hi > lo) {  // the most bytes with the same pool (same() holds on [ring_bytes, most])
        const size_t mid = lo + (hi - lo + 1) / 2;
        if (same(mid)) lo = mid;
        else hi = mid - 1;
      }
      ring_bytes = lo;
    }
    ring_layout = flyx::cuda::calendar::fit(ring_bytes, code_group, grid);
    copy_bytes += ring_bytes;
  }
  // A ring of chunks staged ahead takes more buffers where the pool's memory holds them anyway (the stagings and the
  // prefill slab it overlays), up to a copy's chunks and two layers' first ones more, all of a layer then copied while
  // the layers before it run: the pool's own bytes, and whether it maps the slab, those of the ring it was sized with.
  if (!calendar && m && copy_chunks_cap > 1 && copy_ring > 1 && copy_chunk_bytes > 0) {
    const size_t sized = round_up(copy_bytes + size_t(copy_ring) * copy_chunk_bytes, v.gran);
    const bool slab_used = sized > staging_bytes && prefill_avail > 0;
    const size_t owned = pool_owned(sized, staging_bytes, prefill_avail, v.gran);
    const size_t room = owned + (slab_used ? prefill_avail : 0);
    const int most = copy_chunks_cap + 2 * m->opt.strata_copy_slots;
    int depth = copy_ring;
    while (depth < most && copy_bytes + size_t(depth + 1) * copy_chunk_bytes <= room) ++depth;
    auto same = [&](int r) {
      const size_t need = round_up(copy_bytes + size_t(r) * copy_chunk_bytes, v.gran);
      return pool_owned(need, staging_bytes, prefill_avail, v.gran) == owned &&
             (need > staging_bytes && prefill_avail > 0) == slab_used;
    };
    while (depth > copy_ring && !same(depth)) --depth;
    copy_ring = depth;
  }
  if (!calendar) copy_bytes += size_t(copy_ring) * copy_chunk_bytes;
  const size_t copy_need = round_up(copy_bytes, v.gran);
  if (copy_need > staging_bytes && prefill_avail > 0) {
    prefill_shared = std::min(prefill_avail, copy_need - staging_bytes);
    owned_pool_bytes = copy_need - prefill_shared;  // >= staging_bytes
    pool_bytes = owned_pool_bytes + prefill_shared;
  } else {
    prefill_shared = 0;
    owned_pool_bytes = std::max(staging_bytes, copy_need);
    pool_bytes = owned_pool_bytes;
  }
  // Resident copies reaching into [staged_from, pool_bytes) (the K/V stagings or the shared prefill slab) keep a host
  // home so they can park there during prefill / exact rounds and DMA back on strata decode.
  const size_t staged_from = owned_pool_bytes - staging_bytes;
  for (flyx::cuda::KvBuf& b : kv)
    if (b.copy_hosted) {  // in host memory for good
      b.kq = b.kq_host = host_alloc<uint32_t>(b.q_bytes / sizeof(uint32_t));
      b.vq = b.vq_host = host_alloc<uint32_t>(b.q_bytes / sizeof(uint32_t));
    } else if (b.q_bytes && b.copy_off + 2 * b.q_span() > staged_from) {
      b.kq_host = host_alloc<uint32_t>(b.q_bytes / sizeof(uint32_t));
      b.vq_host = host_alloc<uint32_t>(b.q_bytes / sizeof(uint32_t));
      b.kq = b.kq_host;
      b.vq = b.vq_host;
      copy_pooled = true;
    }
  if (dry) {
    dry_bytes += owned_pool_bytes;  // prefill_shared is already accounted in model workspace (prefill_bytes)
    return;
  }
  CUmemAllocationProp dp{};
  dp.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  dp.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
  CUmemAccessDesc access{};
  access.location = {CU_MEM_LOCATION_TYPE_DEVICE, v.device};
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  // The pool in pieces of the granularity: owned_pieces first, then shared prefill pieces at the tail.
  device_room(owned_pool_bytes, v.gran <= kPieceBytes ? kPiecesFloor : kPagedFloor);
  const size_t owned_pieces = owned_pool_bytes / v.gran;
  const size_t shared_pieces = prefill_shared / v.gran;
  pool_pieces.reserve(owned_pieces);
  CUdeviceptr va = 0;
  check(v.reserve(&va, pool_bytes, v.gran, 0, 0), "reserving the stagings' addresses");
  pool_va = va;
  for (size_t i = 0; i < owned_pieces; ++i) {
    CUmemGenericAllocationHandle h = 0;
    check(v.create(&h, v.gran, &dp, 0), "allocating the stagings");
    pool_pieces.push_back(h);
    check(v.map(va + i * v.gran, v.gran, 0, h, 0), "mapping the stagings");
  }
  if (shared_pieces > 0) {
    slab->hold(shared_pieces);
    shared_prefill = slab;
    for (size_t i = 0; i < shared_pieces; ++i)
      check(v.map(va + (owned_pieces + i) * v.gran, v.gran, 0,
                  CUmemGenericAllocationHandle(shared_prefill->handles[i]), 0),
            "mapping shared prefill memory");
  }
  check(v.set_access(va, pool_bytes, &access, 1), "granting the device access to the stagings");
  for (Staging& x : staging) x.offset += owned_pool_bytes - staging_bytes;  // stagings at the end of owned_pool_bytes
  for (const Mapped& m : mapped) {
    if (!m.view) continue;
    const size_t first = staging[size_t(m.slot)].offset / v.gran;
    for (size_t i = 0; i < m.stage / v.gran; ++i)
      check(v.map(CUdeviceptr(m.view) + m.dev + i * v.gran, v.gran, 0,
                  CUmemGenericAllocationHandle(pool_pieces[first + i]), 0),
            "mapping a view's staging");
    check(v.set_access(CUdeviceptr(m.view), m.dev + m.stage, &access, 1), "granting the device access to a view");
  }
  // The stagings of each parity a prefill's windows of a cache's keys take: its role's and size's.
  for (flyx::cuda::KvBuf& b : kv) {
    if (!b.vk) continue;
    const Staging& own = staging[size_t(b.slot)];
    for (size_t i = 0; i < staging.size(); ++i) {
      const Staging& x = staging[i];
      if (x.bytes != own.bytes || x.row != own.row) continue;
      uint8_t* at = reinterpret_cast<uint8_t*>(pool_va + x.offset);
      if (x.role == 0) b.wslot[x.parity] = int(i), b.wk[x.parity] = at, b.wks[x.parity] = x.scales;
      else b.wv[x.parity] = at, b.wvs[x.parity] = x.scales;
    }
  }
  for (flyx::cuda::KvBuf& b : kv)
    if (b.q_bytes && !b.copy_hosted) {  // the copy at the pool's start
      b.kq_dev = reinterpret_cast<uint32_t*>(pool_va + b.copy_off);
      b.vq_dev = reinterpret_cast<uint32_t*>(pool_va + b.copy_off + b.q_span());
      if (!b.kq_host) b.kq = b.kq_dev, b.vq = b.vq_dev;  // never reached by the stagings: always there
    }
  // copy_calendar's pieces: what the lane moves in copy_dma_us, at the rate a copy from a home in host memory to the
  // ring measures (once for the model: the first session's).
  if (calendar && m->opt.copy_dma_us > 0) {
    auto* bm = const_cast<flyx_bmodel*>(m);
    double rate = bm->lane_rate.load();
    if (!(rate > 0)) {
      for (const flyx::cuda::KvBuf& b : kv)
        if (b.copy_hosted && b.kq_host) {
          rate = lane_rate_probe(b.kq_host, reinterpret_cast<void*>(pool_va + copy_stage_off),
                                 std::min({size_t(16) << 20, ring_layout.bytes, b.q_bytes}), st);
          break;
        }
      if (rate > 0) bm->lane_rate.store(rate);
    }
    lane_piece = flyx::cuda::calendar::dma_cap(rate, m->opt.copy_dma_us);
  }
}

void flyx_seq::copy_home(bool dev) {
  if ((!copy_pooled && prefill_shared == 0) || copy_dev == dev) return;
  if (copy_pooled) {
    // The positions rounds in flight may have written are below write_hi (atomic for cross-thread eviction).
    const int hi = std::min(cap, write_hi.load(std::memory_order_acquire));
    const int lo = std::min(copy_dirty_from, hi);
    auto move = [&](uint32_t* host, uint32_t* devp, size_t from, size_t to) {  // bytes [from, to) of a part
      if (from >= to) return;
      void* d = dev ? static_cast<void*>(reinterpret_cast<uint8_t*>(devp) + from)
                    : static_cast<void*>(reinterpret_cast<uint8_t*>(host) + from);
      const void* src = dev ? static_cast<const void*>(reinterpret_cast<const uint8_t*>(host) + from)
                            : static_cast<const void*>(reinterpret_cast<const uint8_t*>(devp) + from);
      CK(cudaMemcpyAsync(d, src, to - from, cudaMemcpyDefault, st));
    };
    for (flyx::cuda::KvBuf& b : kv) {
      if (!b.kq_host || b.copy_hosted) continue;  // a copy in host memory for good stays there
      // the 16s of positions written since the copy last moved
      const size_t f = size_t(lo / 16) * b.q_group, t = std::min(b.q_bytes, size_t((hi + 15) / 16) * b.q_group);
      move(b.kq_host, b.kq_dev, f, t);
      move(b.vq_host, b.vq_dev, f, t);
      if (!dev) continue;
      // Restore intervals clobbered by stagings or the shared prefill slab, skipping [f, t) already copied above.
      auto restore_range = [&](size_t s0, size_t s1) {
        for (int part = 0; part < 2; ++part) {
          const size_t p0 = b.copy_off + size_t(part) * b.q_span(), p1 = p0 + t;
          const size_t a = std::max(s0, p0), z = std::min(s1, p1);
          if (a >= z) continue;
          const size_t u = a - p0, v_end = z - p0;
          uint32_t* h = part ? b.vq_host : b.kq_host;
          uint32_t* dp = part ? b.vq_dev : b.kq_dev;
          if (u < f) move(h, dp, u, std::min(v_end, f));
          if (v_end > t) move(h, dp, std::max(u, t), v_end);
        }
      };
      for (const Staging& x : staging) {
        const size_t rows = staged_to > x.device_rows ? size_t(staged_to - x.device_rows) : 0;
        const size_t s0 = x.offset, s1 = x.offset + std::min(x.bytes, rows * x.row);
        if (s0 < s1) restore_range(s0, s1);
      }
      if (prefill_clobbered && prefill_shared > 0)
        restore_range(owned_pool_bytes, owned_pool_bytes + prefill_shared);
    }
    for (flyx::cuda::KvBuf& b : kv)
      if (b.kq_host && !b.copy_hosted) {
        b.kq = dev ? b.kq_dev : b.kq_host;
        b.vq = dev ? b.vq_dev : b.vq_host;
      }
  }
  copy_dev = dev;
  copy_dirty_from = INT32_MAX;
  if (dev) {
    staged_to = 0;
    prefill_clobbered = false;
  }
}

// The stage stream runs at the device's highest priority: its few blocks start as soon as a block of the pass ends,
// and then keep the bus busy while the pass's kernels take the rest of the GPU.
void flyx_seq::create_stage_stream() {
  if (dry || staging.empty() || stage_side.st) return;
  int least = 0, greatest = 0;
  CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
  CK(create_stream_priority(&stage_side.st, cudaStreamNonBlocking, greatest));
  CK(create_event_flags(&stage_side.fork, cudaEventDisableTiming));
  CK(create_event_flags(&stage_side.join, cudaEventDisableTiming));
  // A staging's, then a ring buffer's; copy_calendar: an item of a pass's order each, as many as a round's (every
  // staging, every chunk of every copy in host memory) and a prefill's windows (each cache's, over its cap) take.
  size_t events = staging.size() + size_t(copy_ring);
  if (calendar) {
    for (const flyx::cuda::KvBuf& b : kv) {
      if (b.copy_hosted) events += size_t(flyx::cuda::kStrataMaxChunks);
      // A prefill's windows of the cache (windows(): stagings of whole kFlashWindowAlign positions, past them none)
      const bool windowed = b.vk && window_len(b) > 0 && (stage_window > 0 || b.pageable);
      if (b.vk) events += (windowed ? size_t(cap / window_len(b)) : 0) + 2;
    }
  }
  for (auto* evs : {&stage_ready, &stage_free}) {
    evs->resize(events);
    for (auto& e : *evs) CK(create_event_flags(&e, cudaEventDisableTiming));
  }
}

namespace {

constexpr int kStageBlocksAll = 256;  // a copy the attention waits for: as fast as the bus goes

}  // namespace

void flyx_seq::stage_begin(std::vector<StageItem> order, cudaStream_t s) {
  stage_on = false;
  if (!m->opt.kernels.stage_ahead || order.empty() || !stage_side.st) return;
  if (calendar) {
    // The chunks' places in the ring, first-in first-out in read order, and what every item's copy waits for: the
    // last earlier item that wrote its positions or its staging (copy_calendar.h).
    if (order.size() > stage_ready.size()) {  // more windows than sized for: only outside a capture
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      CK(cudaStreamIsCapturing(s, &cs));
      if (cs != cudaStreamCaptureStatusNone)
        throw std::logic_error("cuda: a captured pass's stage order past its events");
      for (auto* evs : {&stage_ready, &stage_free}) {
        const size_t had = evs->size();
        evs->resize(order.size());
        for (size_t i = had; i < evs->size(); ++i) CK(cudaEventCreateWithFlags(&(*evs)[i], cudaEventDisableTiming));
      }
    }
    std::vector<flyx::cuda::calendar::Chunk> chunks;  // whole tiles: the scan reads codes so
    for (const StageItem& x : order)
      if (x.copy) {
        const int lo = copy_plan.lo[x.chunk], hi = copy_plan.hi[x.chunk];
        chunks.push_back({x.kv, lo, hi > lo ? (hi + 31) / 32 * 32 : lo});
        if (chunks.back().hi - lo > ring_layout.positions)
          throw std::logic_error("cuda: a copy's chunk past the copy ring");
      }
    const std::vector<flyx::cuda::calendar::Place> places = flyx::cuda::calendar::place(chunks, ring_layout.positions);
    std::vector<flyx::cuda::calendar::Use> uses;
    uses.reserve(order.size());
    size_t k = 0;
    for (StageItem& x : order) {
      if (x.copy) {
        x.at = int(places[k].at);
        x.dma_lo = int(places[k].from);
        uses.push_back(flyx::cuda::calendar::use_of(chunks[k], places[k]));
        ++k;
      } else {
        uses.push_back({1 + int(stage_event(x)), 0, 1, 0});
      }
    }
    stage_waits = flyx::cuda::calendar::waits(uses);
    for (size_t j = 0; j < order.size(); ++j) order[j].wait = stage_waits[j];
    stage_order = std::move(order);
    stage_next = 0;
    stage_started = 0;
    stage_on = true;
    CK(cudaEventRecord(stage_side.fork, s));
    CK(cudaStreamWaitEvent(stage_side.st, stage_side.fork, 0));
    lane_start(0);
    return;
  }
  stage_order = std::move(order);
  stage_next = 0;
  stage_on = true;
  CK(cudaEventRecord(stage_side.fork, s));
  CK(cudaStreamWaitEvent(stage_side.st, stage_side.fork, 0));
  std::vector<bool> started(stage_ready.size());
  for (const StageItem& x : stage_order) {
    const size_t e = stage_event(x);
    if (started[e]) continue;
    started[e] = true;
    stage_ahead(x);
    CK(cudaEventRecord(stage_ready[e], stage_side.st));
  }
}

// What the item's attention reads that was written before the pass, on the stage stream.
void flyx_seq::stage_ahead(const StageItem& x) {
  // A layer-major pass's sub-pass reads what was written before it (the sub-passes before it included), with its own
  // position and parameters; the copy waits for its staging's earlier reader, which comes after those sub-passes.
  struct At {
    flyx_seq* s;
    int position;
    DevParams* P;
    ~At() {
      s->position = position;
      s->P = P;
    }
  } restore{this, position, P};
  if (x.pass_at >= 0) {
    position = x.pass_at;
    P = x.pass_params;
  }
  const KvBuf& b = kv[size_t(x.kv)];
  const int blocks = m->opt.kernels.stage_blocks;
  if (x.copy) {  // a chunk of a copy in host memory to its ring buffer (copy_calendar: its place in the ring)
    const int lo = copy_plan.lo[x.chunk], hi = copy_plan.hi[x.chunk];
    if (hi <= lo) return;
    const StrataChunks::View to = calendar ? ring_view(b, x.at, lo) : copy_view(b, x.slot, lo);
    // copy_calendar: from dma_lo, the chunk before (whose positions this one continues in the ring) having copied
    // those before it; the grids, too, to the last tile's end, so the next chunk's start at a whole tile has them.
    const int own = calendar ? x.dma_lo : lo, tiles = (hi + 31) / 32 * 32;
    if (x.from > 0) {  // by DMA: its codes (whole tiles) and grids written before the round graph's prefix
      const int codes_end = std::min(tiles, x.from), grids_end = std::min(calendar ? tiles : hi, x.from);
      if (codes_end > own) {
        const size_t at = size_t(own / 16) * b.q_group, n = size_t((codes_end - own) / 16) * b.q_group;
        lane_copy(reinterpret_cast<uint8_t*>(to.kq) + at, reinterpret_cast<const uint8_t*>(b.kq) + at, n,
                  cudaMemcpyHostToDevice, stage_side.st);
        lane_copy(reinterpret_cast<uint8_t*>(to.vq) + at, reinterpret_cast<const uint8_t*>(b.vq) + at, n,
                  cudaMemcpyHostToDevice, stage_side.st);
      }
      if (grids_end > own) {
        const size_t at = size_t(own) * b.nkv, n = size_t(grids_end - own) * b.nkv * sizeof(__half2);
        lane_copy(to.kqs + at, b.kqs + at, n, cudaMemcpyHostToDevice, stage_side.st);
        lane_copy(to.vqs + at, b.vqs + at, n, cudaMemcpyHostToDevice, stage_side.st);
      }
    } else if (hi > own) {  // by the stage kernel: those written before the pass
      b.copy_stage(to, own, calendar ? tiles : hi, P, 0, kStageBefore, blocks, stage_side.st);
    }
  } else if (x.parity >= 0) {
    // Prefill starts with an idle sequence: this whole historical window is already written.
    if (b.pageable) {
      window_stage(b, x.from, x.to, x.parity, 0, kStageBefore, blocks, stage_side.st);
    } else if (m->opt.stage_dma && x.from >= b.device_positions && x.to <= position) {
      const size_t n = size_t(x.to - x.from), offset = size_t(x.from) * b.row;
      lane_copy(b.wk[x.parity], static_cast<const uint8_t*>(b.k) + offset, n * b.row, cudaMemcpyDefault,
                stage_side.st);
      lane_copy(b.wv[x.parity], static_cast<const uint8_t*>(b.v) + offset, n * b.row, cudaMemcpyDefault,
                stage_side.st);
      if (b.ks_host) {
        const size_t at = size_t(x.from) * b.nkv, bytes = n * b.nkv * sizeof(float);
        lane_copy(b.wks[x.parity], b.ks_host + at, bytes, cudaMemcpyHostToDevice, stage_side.st);
        lane_copy(b.wvs[x.parity], b.vs_host + at, bytes, cudaMemcpyHostToDevice, stage_side.st);
      }
    } else {
      window_stage(b, x.from, x.to, x.parity, 0, kStageBefore, blocks, stage_side.st);
    }
  } else {
    if (b.pageable) {
      const int h0 = b.device_positions;
      const int h1 = std::min(b.staged_cap(), position);
      if (h1 > h0) {
        const size_t n = size_t(h1 - h0);
        CK(cudaMemcpyAsync(static_cast<uint8_t*>(b.vk) + size_t(h0) * b.row, b.k_page, n * b.row,
                           cudaMemcpyHostToDevice, stage_side.st));
        CK(cudaMemcpyAsync(static_cast<uint8_t*>(b.vv) + size_t(h0) * b.row, b.v_page, n * b.row,
                           cudaMemcpyHostToDevice, stage_side.st));
        if (b.ks_page) {
          const size_t sb = n * size_t(b.nkv) * sizeof(float);
          CK(cudaMemcpyAsync(b.vks, b.ks_page, sb, cudaMemcpyHostToDevice, stage_side.st));
          CK(cudaMemcpyAsync(b.vvs, b.vs_page, sb, cudaMemcpyHostToDevice, stage_side.st));
        }
      }
    } else {
      b.stage(P, 0, 0, kStageBefore, blocks, stage_side.st);
    }
  }
}

namespace {

// A window's staging, addressed at its keys' own positions: key w0 at its start.
void* shifted(uint8_t* staging, int w0, size_t row) {
  return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(staging) - size_t(w0) * row);
}

}  // namespace

// The keys [w0, w1) of a prefill's window to that parity's stagings: those written before the pass
// (kStageBefore), the pass's own (kStagePass), or all of them (kStageAll).
void flyx_seq::window_stage(const KvBuf& b, int w0, int w1, int parity, int rows, KvStagePart part, int blocks,
                            cudaStream_t s) const {
  if (b.pageable) {
    if (part != kStagePass) {
      // Any sub-window prefix below device_positions (when device_positions isn't window-aligned) lives on GPU.
      if (w0 < b.device_positions) {
        const int d1 = std::min(w1, b.device_positions);
        if (d1 > w0) {
          const size_t n = size_t(d1 - w0);
          CK(cudaMemcpyAsync(b.wk[parity], static_cast<const uint8_t*>(b.k) + size_t(w0) * b.row, n * b.row,
                             cudaMemcpyDeviceToDevice, s));
          CK(cudaMemcpyAsync(b.wv[parity], static_cast<const uint8_t*>(b.v) + size_t(w0) * b.row, n * b.row,
                             cudaMemcpyDeviceToDevice, s));
          if (b.ks_page) {
            const size_t sb = n * size_t(b.nkv) * sizeof(float);
            CK(cudaMemcpyAsync(b.wks[parity], b.ks + size_t(w0) * b.nkv, sb, cudaMemcpyDeviceToDevice, s));
            CK(cudaMemcpyAsync(b.wvs[parity], b.vs + size_t(w0) * b.nkv, sb, cudaMemcpyDeviceToDevice, s));
          }
        }
      }
      // Historical host positions [max(w0, device_positions), min(w1, position)) live in pageable RAM.
      const int h0 = std::max(w0, b.device_positions);
      const int h1 = std::min(w1, position);
      if (h1 > h0) {
        const size_t n = size_t(h1 - h0);
        const size_t off_dst = size_t(h0 - w0);
        const size_t off_src = size_t(h0 - b.device_positions);
        CK(cudaMemcpyAsync(b.wk[parity] + off_dst * b.row, b.k_page + off_src * b.row, n * b.row,
                           cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(b.wv[parity] + off_dst * b.row, b.v_page + off_src * b.row, n * b.row,
                           cudaMemcpyHostToDevice, s));
        if (b.ks_page) {
          const size_t sb = n * size_t(b.nkv) * sizeof(float);
          CK(cudaMemcpyAsync(b.wks[parity] + off_dst * b.nkv, b.ks_page + off_src * b.nkv, sb,
                             cudaMemcpyHostToDevice, s));
          CK(cudaMemcpyAsync(b.wvs[parity] + off_dst * b.nkv, b.vs_page + off_src * b.nkv, sb,
                             cudaMemcpyHostToDevice, s));
        }
      }
    }
    if (part != kStageBefore) {
      KvStageScales sc;
      if (b.ks_page) sc = {b.ks, b.vs, b.scales_from(b.wks[parity], w0), b.scales_from(b.wvs[parity], w0), b.nkv};
      kv_stage_ring(b.k, shifted(b.wk[parity], w0, b.row), b.v, shifted(b.wv[parity], w0, b.row), b.row,
                    b.device_positions, b.page_ring_base, b.page_ring, w0, w1, P, 0, rows, kStagePass, blocks, s, sc);
    }
    return;
  }
  KvStageScales sc;  // and their scales
  if (b.ks_host) sc = {b.ks_host, b.vs_host, b.scales_from(b.wks[parity], w0), b.scales_from(b.wvs[parity], w0), b.nkv};
  kv_stage(b.k, shifted(b.wk[parity], w0, b.row), b.v, shifted(b.wv[parity], w0, b.row), b.row, w0, w1, P, 0, rows,
           part, blocks, s, 1, sc);
}

int flyx_seq::windows(const KvBuf& kb, int rows) const {
  if (!kb.vk || stage_window <= 0 || (!kb.pageable && rows <= FLYX_MAX_ROWS)) return 0;
  const long long end = (long long)position + rows;  // the pass's keys: [0, end)
  if (end <= kb.staged_cap()) return 0;               // the view holds them
  const int from = window_from(kb), len = window_len(kb);
  return int((end - from + len - 1) / len);
}

flyx::cuda::KvRef flyx_seq::window_before(const KvBuf& kb, int w0, int w1, int rows, cudaStream_t s) {
  int parity = 0;
  if (!stage_on) {  // copied now, one window after the other in the one staging
    window_stage(kb, w0, w1, parity, rows, kStageAll, kStageBlocksAll, s);
  } else {
    const StageItem* x = stage_next < stage_order.size() ? &stage_order[stage_next] : nullptr;
    if (!x || &kv[size_t(x->kv)] != &kb || x->copy || x->from != w0 || x->to != w1 || x->parity < 0)
      throw std::logic_error("cuda: a window of keys out of the order its copies were started in");
    parity = x->parity;
    if (calendar && stage_next >= stage_started) throw std::logic_error("cuda: a window read before its copy started");
    CK(cudaStreamWaitEvent(s, stage_ready[calendar ? stage_next : stage_event(*x)], 0));
    if (w1 > position) window_stage(kb, w0, w1, parity, rows, kStagePass, kStageBlocksAll, s);
  }
  KvRef r{shifted(kb.wk[parity], w0, kb.row), shifted(kb.wv[parity], w0, kb.row), kb.ks, kb.vs};
  if (kb.ks_host || kb.ks_page) {  // the window's scales past the device part, staged with it
    r.ks_far = kb.scales_from(kb.wks[parity], w0), r.vs_far = kb.scales_from(kb.wvs[parity], w0);
    r.scale_split = kb.device_positions;
  }
  return r;
}

// Before the item's attention: its copy started ahead done (the attentions come in the order stage_begin was given).
void flyx_seq::stage_wait(const KvBuf& kb, bool copy, cudaStream_t s) {
  if (stage_next >= stage_order.size() || &kv[size_t(stage_order[stage_next].kv)] != &kb ||
      stage_order[stage_next].copy != copy)
    throw std::logic_error("cuda: an attention out of the order its copies were started in");
  if (calendar) {
    if (stage_next >= stage_started) throw std::logic_error("cuda: an attention read before its copy started");
    CK(cudaStreamWaitEvent(s, stage_ready[stage_next], 0));
    return;
  }
  CK(cudaStreamWaitEvent(s, stage_ready[stage_event(stage_order[stage_next])], 0));
}

void flyx_seq::stage_before(const KvBuf& kb, int pos_add, int span, cudaStream_t s) {
  if (!kb.vk) return;
  if (kb.pageable) {
    if (!stage_on) {
      const int h0 = kb.device_positions;
      const int h1 = std::min(kb.staged_cap(), position);
      if (h1 > h0) {
        const size_t n = size_t(h1 - h0);
        CK(cudaMemcpyAsync(static_cast<uint8_t*>(kb.vk) + size_t(h0) * kb.row, kb.k_page, n * kb.row,
                           cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(static_cast<uint8_t*>(kb.vv) + size_t(h0) * kb.row, kb.v_page, n * kb.row,
                           cudaMemcpyHostToDevice, s));
        if (kb.ks_page) {
          const size_t sb = n * size_t(kb.nkv) * sizeof(float);
          CK(cudaMemcpyAsync(kb.vks, kb.ks_page, sb, cudaMemcpyHostToDevice, s));
          CK(cudaMemcpyAsync(kb.vvs, kb.vs_page, sb, cudaMemcpyHostToDevice, s));
        }
      }
    } else {
      if (pos_add != 0) throw std::logic_error("cuda: a staged attention's rows past the pass's");
      stage_wait(kb, false, s);
    }
    KvStageScales sc;
    if (kb.ks_page)
      sc = {kb.ks, kb.vs, kb.scales_from(kb.vks, kb.device_positions), kb.scales_from(kb.vvs, kb.device_positions),
            kb.nkv};
    // Copy both any in-flight committed rows [position, P->position) and the pass's own rows from the GPU tail ring.
    kv_stage_ring(kb.k, kb.vk, kb.v, kb.vv, kb.row, kb.device_positions, kb.page_ring_base, kb.page_ring,
                  std::max(kb.device_positions, position), kb.staged_cap(), P, pos_add, span, kStageAll,
                  kStageBlocksAll, s, sc);
    return;
  }
  if (!stage_on) {
    kb.stage(P, pos_add, span, kStageAll, kStageBlocksAll, s);
    return;
  }
  if (pos_add != 0) throw std::logic_error("cuda: a staged attention's rows past the pass's");  // copies made at 0
  stage_wait(kb, false, s);
  kb.stage(P, pos_add, span, kStagePass, kStageBlocksAll, s);
}

namespace flyx::cuda {

int copy_chunk_positions(int cap, int splits, int chunks) {
  const long long whole = strata_positions(cap);
  chunks = std::min(chunks, splits);  // a chunk holds a split at least (plan_copy_chunks makes no more than splits)
  if (chunks <= 1 || splits <= 1) return int(whole);
  // A chunk of `per` splits holds their keys at the largest total a launch reaches (a split's at most `split`, a
  // multiple of 32) and their starts' moves over the launch's reach (each split's start s * its keys, which a reach
  // of kCopyPlanReach moves by `moved` a split at most), and whole tiles at both ends.
  const long long per = splits / chunks;
  const long long split = (((long long)cap + splits - 1) / splits + 31) / 32 * 32;
  const long long moved = (((long long)kCopyPlanReach + splits - 1) / splits + 31) / 32 * 32 + 32;
  const long long need = (per * split + splits * moved + 64 + 31) / 32 * 32;
  // At least the copy of a short context's every position, which a plan of one chunk reads (plan_copy_chunks).
  return int(std::min(whole, std::max<long long>(need, 16384)));
}

size_t copy_chunk_span(const KvBuf& b, int positions) {
  return 2 * round_up(size_t(positions / 16) * b.q_group, 256) +
         2 * round_up(size_t(positions) * size_t(b.nkv) * sizeof(__half2), 256);
}

}  // namespace flyx::cuda

namespace {

// The keys [*lo, *hi) splits [s0, s1) of `splits` read for a row attending to any of totals [t0, t1].  Where every
// split is used (past (splits - 1) kAttnMinSplitKeys keys) a split's first and last keys grow with the total, so the
// two ends say it; below, each total is asked.
void split_keys(int s0, int s1, int splits, int t0, int t1, int* lo, int* hi) {
  *lo = INT_MAX, *hi = 0;
  auto at = [&](int t) {
    int a = 0, b = 0, c = 0, d = 0;
    attn_split_range(t, s0, splits, &a, &b);
    attn_split_range(t, s1 - 1, splits, &c, &d);
    *lo = std::min(*lo, a);
    *hi = std::max(*hi, d);
  };
  if (t0 > (splits - 1) * kAttnMinSplitKeys) {
    at(t0);
    at(t1);
  } else {
    for (int t = t0; t <= t1; ++t) at(t);
  }
}

}  // namespace

flyx_seq::CopyPlan flyx_seq::plan_copy_chunks(int cap, int splits, int positions, int anchor) {
  // The totals a launch made at `anchor` reads: its first row at the anchor or past it, its last within the reach.
  const int t0 = std::min(cap, anchor + 1);
  const int t1 = int(std::min<long long>(cap, (long long)anchor + kCopyPlanReach));
  for (int n = 1; n <= std::min(splits, kStrataMaxChunks); n *= 2) {
    if (splits % n) break;
    CopyPlan p;
    p.anchor = anchor;
    p.n = n;
    bool fits = true;
    for (int c = 0; c < n && fits; ++c) {
      const int s0 = c * splits / n, s1 = (c + 1) * splits / n;
      int lo = 0, hi = 0;
      split_keys(s0, s1, splits, t0, t1, &lo, &hi);
      lo = lo / 32 * 32;  // the scan reads whole 32-key tiles of codes
      hi = std::max(hi, lo);
      p.split[c] = s0;
      p.lo[c] = lo;
      p.hi[c] = hi;
      fits = (hi + 31) / 32 * 32 - lo <= positions;
    }
    p.split[n] = splits;
    if (fits) return p;
  }
  throw std::logic_error("cuda: a copy's chunks past the copy ring's buffers (" + std::to_string(positions) +
                         " positions, anchor " + std::to_string(anchor) + ")");
}

size_t flyx::cuda::pool_owned(size_t need, size_t staging_bytes, size_t prefill_avail, size_t gran) {
  need = round_up(need, std::max<size_t>(1, gran));
  if (need > staging_bytes && prefill_avail > 0) return need - std::min(prefill_avail, need - staging_bytes);
  return std::max(staging_bytes, need);
}

namespace {

CopyRingTiming measure_copy_graphs(int chunks) {
  constexpr size_t bytes = 16ull << 20;  // the host link probe's smaller transfer
  void *host = nullptr, *device = nullptr;
  cudaStream_t stream = nullptr;
  cudaEvent_t begin = nullptr, end = nullptr;
  CopyRingTiming out;
  if (cudaHostAlloc(&host, bytes, cudaHostAllocDefault) == cudaSuccess &&
      cudaMalloc(&device, 2 * bytes) == cudaSuccess &&
      cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess &&
      cudaEventCreate(&begin) == cudaSuccess && cudaEventCreate(&end) == cudaSuccess) {
    std::memset(host, 0, bytes);
    auto time_graph = [&](int copies, bool compute) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      double best = 0;
      if (cudaGraphCreate(&graph, 0) != cudaSuccess) return best;
      bool ok = true;
      cudaGraphNode_t tail = nullptr;
      for (int i = 0; ok && i < copies; ++i) {
        cudaGraphNode_t node = nullptr;
        const size_t part = bytes / copies, offset = part * i;
        ok = cudaGraphAddMemcpyNode1D(&node, graph, tail ? &tail : nullptr, tail ? 1 : 0,
                                      static_cast<char*>(device) + offset, static_cast<char*>(host) + offset,
                                      part, cudaMemcpyHostToDevice) == cudaSuccess;
        tail = node;
      }
      // Repeated device writes provide a second lane with work between copies. Compare the same lane alone and
      // running independently of the copy, so neither its launch overhead nor its bandwidth is assumed.
      tail = nullptr;
      for (int i = 0; ok && compute && i < chunks; ++i) {
        cudaGraphNode_t node = nullptr;
        cudaMemsetParams fill{};
        fill.dst = static_cast<char*>(device) + bytes;
        fill.elementSize = 4;
        fill.width = bytes / 4;
        fill.height = 1;
        ok = cudaGraphAddMemsetNode(&node, graph, tail ? &tail : nullptr, tail ? 1 : 0, &fill) == cudaSuccess;
        tail = node;
      }
      ok = ok && cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess &&
           cudaGraphLaunch(exec, stream) == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess;
      for (int i = 0; ok && i < 3; ++i) {
        float ms = 0;
        ok = cudaEventRecord(begin, stream) == cudaSuccess && cudaGraphLaunch(exec, stream) == cudaSuccess &&
             cudaEventRecord(end, stream) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess &&
             cudaEventElapsedTime(&ms, begin, end) == cudaSuccess;
        if (ok && ms > 0 && (best == 0 || ms < best)) best = ms;
      }
      cudaStreamSynchronize(stream);
      if (exec) cudaGraphExecDestroy(exec);
      cudaGraphDestroy(graph);
      return best;
    };
    const double whole = time_graph(1, false), split = time_graph(chunks, false);
    const double device_only = time_graph(0, true), overlapped = time_graph(1, true);
    if (whole > 0 && split > 0 && device_only > 0 && overlapped > 0)
      out = {bytes / whole, std::max(0.0, (split - whole) / (chunks - 1)),
             std::clamp((whole + device_only - overlapped) / std::min(whole, device_only), 0.0, 1.0)};
  }
  if (end) cudaEventDestroy(end);
  if (begin) cudaEventDestroy(begin);
  if (stream) cudaStreamDestroy(stream);
  if (device) cudaFree(device);
  if (host) cudaFreeHost(host);
  cudaGetLastError();
  return out;
}

}  // namespace

CopyRingTiming flyx::cuda::copy_ring_timing(int chunks) {
  static const CopyRingTiming timing = measure_copy_graphs(chunks);
  return timing;
}

bool flyx::cuda::copy_ring_buys(size_t positions_bytes, size_t whole_more, size_t copy_bytes, int hosted, int copies,
                                int chunks, bool stage_ahead, CopyRingTiming timing) {
  if (positions_bytes >= std::min(whole_more, copy_bytes)) return false;
  if (timing.bytes_per_ms <= 0 || hosted >= copies) return true;  // no timing, or no more copies can move to the host
  const size_t short_bytes = whole_more - positions_bytes;
  const int additional = int(std::min<size_t>(copies - hosted, 1 + (short_bytes - 1) / copy_bytes));
  const int whole_copies = hosted + additional;
  const double dma_ms = double(copy_bytes) / timing.bytes_per_ms;
  const double overlap = stage_ahead ? timing.overlap : 0;
  const double whole_ms = (whole_copies - (whole_copies - 1) * overlap) * dma_ms;
  // K/V codes and their two grids each add one copy node per chunk. Only whole copies can start on the stage
  // lane between layers; the chunked path must hand back space as chunks are consumed.
  const double ring_ms = hosted * (dma_ms + 4 * (chunks - 1) * timing.extra_node_ms);
  return ring_ms < whole_ms;
}

void flyx::cuda::copy_ring_geometry(const flyx_bmodel* m, flyx_seq* s) {
  const int splits = strata_scan_splits(kRoundSplits, m->opt.kernels.strata_mma);
  int hosted = 0, copies = 0;
  size_t copy_bytes = 0, positions_bytes = 0;  // a copy's on the device; the layout's positions' on the device
  for (const KvBuf& b : s->kv) {
    copies += b.q_bytes > 0;
    if (b.copy_hosted) {
      ++hosted;
      copy_bytes = std::max(copy_bytes, 2 * b.q_span() + 2 * b.grid_span());
    }
    if (b.vk)  // K's and V's rows, and their scales where they are fp8 (ks_host: every position's in host memory)
      positions_bytes += size_t(std::max(0, b.device_positions)) *
                         (2 * b.row + (b.ks_host ? 2 * size_t(b.nkv) * sizeof(float) : 0));
  }
  const int slots = m->opt.strata_copy_slots;
  // Whole copies: two layers' a turn (stage_ahead: one a layer staged while the other is read), as many as there are
  // in host memory at most; without stage_ahead one, the attention's stream copying it itself.
  auto whole = [&] {
    s->copy_chunk_positions = int(strata_positions(s->cap));
    s->copy_chunks_cap = 1;
    s->copy_ring = m->opt.kernels.stage_ahead ? std::max(1, std::min(slots, hosted)) : 1;
  };
  // A wide round reads the copy 16 rows at a time: of one chunk, it is copied once for all of them (layers.cpp
  // wide_strip); of more, every 16 rows would copy every chunk again, its whole copy over the bus each time.
  const int asked = m->opt.strata_copy_chunks;
  if (m->wide_round || asked == 1) return whole();
  const int chunks = std::min(asked > 0 ? asked : kCopyChunksAuto, splits);
  s->copy_chunk_positions = copy_chunk_positions(s->cap, splits, chunks);
  if (s->copy_chunk_positions >= strata_positions(s->cap)) return whole();
  // Twice as many chunks of a layer as whole copies' buffers (pool_finish adds more where the pool holds them anyway);
  // without stage_ahead one, the attention's stream copying each chunk itself.
  s->copy_chunks_cap = chunks;
  s->copy_ring = m->opt.kernels.stage_ahead ? 2 * slots : 1;
  if (asked > 0) return;
  // strata_copy_chunks=0: the ring only where it is what keeps copies on the GPU (copy_ring_buys), whole copies,
  // whose DMA overlaps the layers between them, elsewhere.  The bytes whole copies' buffers take past the ring's, as
  // the pool takes them (the stagings and the prefill slab it overlays first).
  size_t whole_span = 0, chunk_span = 0;
  for (const KvBuf& b : s->kv)
    if (b.copy_hosted) {
      whole_span = std::max(whole_span, copy_chunk_span(b, int(strata_positions(s->cap))));
      chunk_span = std::max(chunk_span, copy_chunk_span(b, s->copy_chunk_positions));
    }
  const int whole_ring = m->opt.kernels.stage_ahead ? std::max(1, std::min(slots, hosted)) : 1;
  const size_t prefill_avail = m->prefill_slab ? m->prefill_slab->bytes : 0;
  const size_t gran = vmm().gran;
  auto owned = [&](int buffers, size_t span) {
    return pool_owned(s->copy_bytes + size_t(buffers) * span, s->staging_bytes, prefill_avail, gran);
  };
  const size_t ring = owned(s->copy_ring, chunk_span), all = owned(whole_ring, whole_span);
  const size_t whole_more = all > ring ? all - ring : 0;
  if (!copy_ring_buys(positions_bytes, whole_more, copy_bytes)) return whole();
  if (m->opt.strata_copy_timing && hosted < copies) {
    const auto timing = copy_ring_timing(kCopyChunksAuto);
    if (!copy_ring_buys(positions_bytes, whole_more, copy_bytes, hosted, copies, chunks,
                       m->opt.kernels.stage_ahead, timing))
      whole();
  }
}

void flyx_seq::plan_copies(int anchor) {
  if (copy_ring <= 0) return;
  // copy_calendar with copy_lead=N: chunks of up to the ring's Nth (never more chunks than a fixed buffer's: the
  // graphs' price, graph_keep, counts copy_chunks_cap of them at most).
  int positions = copy_chunk_positions;
  if (calendar && m->opt.copy_lead > 0) {
    const long long part = (long long)ring_layout.positions / m->opt.copy_lead / 32 * 32;
    positions = int(std::max<long long>(positions, std::min<long long>(part, strata_positions(cap))));
  }
  copy_plan = plan_copy_chunks(cap, strata_scan_splits(flyx::cuda::kRoundSplits, m->opt.kernels.strata_mma),
                               positions, anchor);
}

// copy_calendar: a chunk at ring position `at` of the four sub-rings (calendar::Layout), addressed by position as the
// home is: position `first` (a multiple of 32) at `at`.  Strides are the most of the copies in host memory, so ring
// positions map to disjoint bytes whatever a copy's own.
StrataChunks::View flyx_seq::ring_view(const KvBuf& kb, int at, int first) const {
  uint8_t* base = reinterpret_cast<uint8_t*>(pool_va + copy_stage_off);
  const size_t code_at = size_t(at / 16) * ring_layout.code_group, code_off = size_t(first / 16) * kb.q_group;
  const size_t grid_at = size_t(at) * ring_layout.grid, grid_off = size_t(first) * size_t(kb.nkv) * sizeof(__half2);
  auto back = [](uint8_t* p, size_t off) { return reinterpret_cast<uintptr_t>(p) - off; };
  StrataChunks::View v;
  v.kq = reinterpret_cast<uint32_t*>(back(base + ring_layout.part[0] + code_at, code_off));
  v.vq = reinterpret_cast<uint32_t*>(back(base + ring_layout.part[1] + code_at, code_off));
  v.kqs = reinterpret_cast<__half2*>(back(base + ring_layout.part[2] + grid_at, grid_off));
  v.vqs = reinterpret_cast<__half2*>(back(base + ring_layout.part[3] + grid_at, grid_off));
  return v;
}

void flyx_seq::lane_copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t s) const {
  const size_t piece = calendar ? flyx::cuda::calendar::piece(bytes, lane_piece) : bytes;
  for (size_t at = 0; at < bytes; at += piece)
    CK(cudaMemcpyAsync(static_cast<uint8_t*>(dst) + at, static_cast<const uint8_t*>(src) + at,
                       std::min(piece, bytes - at), kind, s));
}

void flyx_seq::lane_start(size_t released) {
  const size_t to = size_t(flyx::cuda::calendar::startable(stage_waits, int(stage_started), int(released)));
  for (size_t j = stage_started; j < to; ++j) {
    const StageItem& x = stage_order[j];
    if (x.wait >= 0) CK(cudaStreamWaitEvent(stage_side.st, stage_free[size_t(x.wait)], 0));
    stage_ahead(x);
    CK(cudaEventRecord(stage_ready[j], stage_side.st));
  }
  stage_started = std::max(stage_started, to);
}

// Addressed by position as the home is: position `first` (a multiple of 32) at the buffer's start.
StrataChunks::View flyx_seq::copy_view(const KvBuf& kb, int slot, int first) const {
  uint8_t* at = copy_ring_at(slot);
  const size_t codes = round_up(size_t(copy_chunk_positions / 16) * kb.q_group, 256);
  const size_t grids = round_up(size_t(copy_chunk_positions) * size_t(kb.nkv) * sizeof(__half2), 256);
  const size_t code_off = size_t(first / 16) * kb.q_group, grid_off = size_t(first) * size_t(kb.nkv) * sizeof(__half2);
  auto back = [](uint8_t* p, size_t off) { return reinterpret_cast<uintptr_t>(p) - off; };
  StrataChunks::View v;
  v.kq = reinterpret_cast<uint32_t*>(back(at, code_off));
  v.vq = reinterpret_cast<uint32_t*>(back(at + codes, code_off));
  v.kqs = reinterpret_cast<__half2*>(back(at + 2 * codes, grid_off));
  v.vqs = reinterpret_cast<__half2*>(back(at + 2 * codes + grids, grid_off));
  return v;
}

// A copy in host memory a chunk of the scan's splits at a time (StrataChunks): the chunks' views in their ring buffers
// (the stage order's next items' when the pass staged them ahead, else the ring in turn), and before each chunk's scan
// its copy waited for and the positions written since copied on the attention's stream: from the round graph's prefix
// after a DMA (kStageAll), the pass's rows after the stage kernel (kStagePass), or all of them (no stage_begin: a
// batch's pass, a wide round's 16 rows at a time; kStageAll).
void flyx_seq::copy_chunks(const KvBuf& kb, const DevParams* Pr, int rows, cudaStream_t st, StrataChunks* out) {
  const CopyPlan& cp = copy_plan;
  if (cp.anchor < 0 || cp.n <= 0 || copy_ring <= 0)
    throw std::logic_error("cuda: a copy in host memory read without its chunks planned");
  const int idx = int(&kb - kv.data());
  const bool staged = stage_on && stage_next < stage_order.size() && stage_order[stage_next].copy &&
                      stage_order[stage_next].kv == idx;
  out->n = cp.n;
  for (int c = 0; c <= cp.n; ++c) out->split[c] = cp.split[c];
  // copy_calendar, not staged (the attention's stream copies each chunk, in turn): first-in first-out from the
  // ring's start, the stream's order keeping a place's reader before its next writer.
  std::vector<flyx::cuda::calendar::Place> own;
  if (calendar && !staged) {
    std::vector<flyx::cuda::calendar::Chunk> chunks;
    for (int c = 0; c < cp.n; ++c) {
      chunks.push_back({c, cp.lo[c], cp.hi[c] > cp.lo[c] ? (cp.hi[c] + 31) / 32 * 32 : cp.lo[c]});
      if (chunks.back().hi - chunks.back().lo > ring_layout.positions)
        throw std::logic_error("cuda: a copy's chunk past the copy ring");
    }
    own = flyx::cuda::calendar::place(chunks, ring_layout.positions);
  }
  for (int c = 0; c < cp.n; ++c) {
    int slot = c % copy_ring, place = calendar && !staged ? int(own[size_t(c)].at) : -1;
    if (staged) {
      const StageItem& x = stage_order.at(stage_next + size_t(c));
      if (!x.copy || x.kv != idx || x.chunk != c)
        throw std::logic_error("cuda: a copy's chunks out of the order they were staged in");
      slot = x.slot;
      place = x.at;
    }
    out->view[c] = calendar ? ring_view(kb, place, cp.lo[c]) : copy_view(kb, slot, cp.lo[c]);
    out->lo[c] = cp.hi[c] > cp.lo[c] ? cp.lo[c] : INT_MAX;  // an empty chunk holds nothing a pair could read
  }
  out->before = [this, &kb, Pr, rows, st, staged, out](int c) {
    const int lo = copy_plan.lo[c], hi = copy_plan.hi[c];
    if (staged) stage_wait(kb, true, st);
    if (hi <= lo) return;
    if (!staged)
      kb.copy_stage(out->view[c], lo, hi, Pr, rows, kStageAll, kStageBlocksAll, st);
    else if (copy_plan.dma_end > 0)
      kb.copy_stage(out->view[c], std::max(lo, copy_plan.dma_end), hi, Pr, rows, kStageAll, kStageBlocksAll, st);
    else
      kb.copy_stage(out->view[c], lo, hi, Pr, rows, kStagePass, kStageBlocksAll, st);
  };
  out->after = [this, &kb, st, staged](int) {
    if (staged) stage_after(kb, st);  // its buffer free: the next chunk staged in it starts
  };
}

void flyx_seq::stage_after(const KvBuf& kb, cudaStream_t s) {
  if (!stage_on || stage_next >= stage_order.size() || &kv[size_t(stage_order[stage_next].kv)] != &kb) return;
  if (calendar) {  // the item given back: the lane starts what waited for it, in read order
    CK(cudaEventRecord(stage_free[stage_next], s));
    lane_start(++stage_next);
    return;
  }
  const size_t e = stage_event(stage_order[stage_next]);
  CK(cudaEventRecord(stage_free[e], s));
  for (size_t j = stage_next + 1; j < stage_order.size(); ++j) {
    if (stage_event(stage_order[j]) != e) continue;
    CK(cudaStreamWaitEvent(stage_side.st, stage_free[e], 0));
    stage_ahead(stage_order[j]);
    CK(cudaEventRecord(stage_ready[e], stage_side.st));
    break;
  }
  ++stage_next;
}

void flyx_seq::stage_text(const KvBuf& kb, cudaStream_t s) {
  if (!kb.vk) return;
  // After every attention of the round's order: no copy of the stage stream still writes a staging.
  if (stage_on && stage_next < stage_order.size())
    throw std::logic_error("cuda: the text staged for a pass before the round's attentions are done");
  // The whole text and the canvas's slots past it (DvRows::s0) go through the staging: one as large as the host part.
  // Strata attention's stagings of a fixed size hold fewer, but DV's trees never read through them
  // (the engine reads every position for trees).
  if (stage_window > 0) throw std::logic_error("cuda: DV's canvas pass over stagings of a fixed size (strata's)");
  if (kb.pageable) {
    const int h0 = kb.device_positions;
    const int h1 = std::min(kb.staged_cap(), position);
    if (h1 > h0) {
      const size_t n = size_t(h1 - h0);
      CK(cudaMemcpyAsync(static_cast<uint8_t*>(kb.vk) + size_t(h0) * kb.row, kb.k_page, n * kb.row,
                         cudaMemcpyHostToDevice, s));
      CK(cudaMemcpyAsync(static_cast<uint8_t*>(kb.vv) + size_t(h0) * kb.row, kb.v_page, n * kb.row,
                         cudaMemcpyHostToDevice, s));
      if (kb.ks_page) {
        const size_t sb = n * size_t(kb.nkv) * sizeof(float);
        CK(cudaMemcpyAsync(kb.vks, kb.ks_page, sb, cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(kb.vvs, kb.vs_page, sb, cudaMemcpyHostToDevice, s));
      }
    }
    KvStageScales sc;
    if (kb.ks_page)
      sc = {kb.ks, kb.vs, kb.scales_from(kb.vks, kb.device_positions), kb.scales_from(kb.vvs, kb.device_positions),
            kb.nkv};
    kv_stage_ring(kb.k, kb.vk, kb.v, kb.vv, kb.row, kb.device_positions, kb.page_ring_base, kb.page_ring,
                  std::max(kb.device_positions, position), kb.staged_cap(), P, 0, 0, kStageAll, kStageBlocksAll, s, sc);
    return;
  }
  kb.stage(P, 0, 0, kStageAll, kStageBlocksAll, s);
}

void flyx_seq::stage_end(cudaStream_t s) {
  if (!stage_on) return;
  stage_on = false;
  CK(cudaEventRecord(stage_side.join, stage_side.st));
  CK(cudaStreamWaitEvent(s, stage_side.join, 0));
}

void flyx_seq::release_prefill_pool() {
  if (!m || !shared_prefill) return;
  auto* bm = const_cast<flyx_bmodel*>(m);
  std::lock_guard<std::mutex> lock(bm->prefill_mu);
  if (bm->prefill_owner == this) bm->prefill_owner = nullptr;
}

void flyx_seq::flush_page_prefill(int start, int n) {
  for (int idx : page_layers) flush_page_layer(idx, start, n);
}

void flyx_seq::flush_page_layer(int idx, int start, int n) {
  if (n <= 0 || std::find(page_layers.begin(), page_layers.end(), idx) == page_layers.end()) return;
  {
    const KvBuf& b = kv[size_t(idx)];
    const int lo = std::max(b.device_positions, start);
    const int hi = start + n;
    if (lo >= hi) return;
    const int base = b.page_ring_base;
    const int tail = b.page_ring - base;
    for (int p = lo; p < hi;) {
      const int slot = base + (p - b.device_positions) % tail;
      const int chunk = std::min(hi - p, b.page_ring - slot);
      const size_t dst = size_t(p - b.device_positions);
      CK(cudaMemcpyAsync(b.k_page + dst * b.row, static_cast<const uint8_t*>(b.k) + size_t(slot) * b.row,
                         size_t(chunk) * b.row, cudaMemcpyDeviceToHost, st));
      CK(cudaMemcpyAsync(b.v_page + dst * b.row, static_cast<const uint8_t*>(b.v) + size_t(slot) * b.row,
                         size_t(chunk) * b.row, cudaMemcpyDeviceToHost, st));
      if (b.ks_page) {
        const size_t sb = size_t(chunk) * size_t(b.nkv) * sizeof(float);
        CK(cudaMemcpyAsync(b.ks_page + dst * b.nkv, b.ks + size_t(slot) * b.nkv, sb, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(b.vs_page + dst * b.nkv, b.vs + size_t(slot) * b.nkv, sb, cudaMemcpyDeviceToHost, st));
      }
      p += chunk;
    }
  }
}

void flyx_seq::drain_page_host(unsigned long long seq, int pos, int n_tokens) {
  if (page_layers.empty() || n_tokens <= 0) return;
  const int rslot = int(seq % kRing);
  const int max_rows = m->wide_rows;
  for (size_t li = 0; li < page_layers.size(); ++li) {
    const KvBuf& b = kv[size_t(page_layers[li])];
    const PageDrainLayer& dl = page_drain_host[li];
    for (int r = 0; r < n_tokens; ++r) {
      const int p = pos - n_tokens + r;
      if (p < b.device_positions) continue;
      const size_t dst = size_t(p - b.device_positions);
      const size_t src_row = size_t(rslot) * size_t(max_rows) + size_t(r);
      std::memcpy(b.k_page + dst * b.row, dl.drain_k_host + src_row * b.row, b.row);
      std::memcpy(b.v_page + dst * b.row, dl.drain_v_host + src_row * b.row, b.row);
      if (b.ks_page) {
        const size_t sb = size_t(b.nkv) * sizeof(float);
        std::memcpy(b.ks_page + dst * b.nkv, dl.drain_ks_host + src_row * b.nkv, sb);
        std::memcpy(b.vs_page + dst * b.nkv, dl.drain_vs_host + src_row * b.nkv, sb);
      }
    }
  }
}

void flyx_seq::reload_page_ring(int pos) {
  if (page_layers.empty() || pos <= 0) return;
  for (int idx : page_layers) {
    const KvBuf& b = kv[size_t(idx)];
    const int base = b.page_ring_base;
    const int tail = b.page_ring - base;
    const int lo = std::max(b.device_positions, pos - tail);
    const int hi = pos;
    if (lo >= hi) continue;
    for (int p = lo; p < hi;) {
      const int slot = base + (p - b.device_positions) % tail;
      const int chunk = std::min(hi - p, b.page_ring - slot);
      const size_t src = size_t(p - b.device_positions);
      CK(cudaMemcpyAsync(static_cast<uint8_t*>(b.k) + size_t(slot) * b.row, b.k_page + src * b.row,
                         size_t(chunk) * b.row, cudaMemcpyHostToDevice, st));
      CK(cudaMemcpyAsync(static_cast<uint8_t*>(b.v) + size_t(slot) * b.row, b.v_page + src * b.row,
                         size_t(chunk) * b.row, cudaMemcpyHostToDevice, st));
      if (b.ks_page) {
        const size_t sb = size_t(chunk) * size_t(b.nkv) * sizeof(float);
        CK(cudaMemcpyAsync(b.ks + size_t(slot) * b.nkv, b.ks_page + src * b.nkv, sb, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(b.vs + size_t(slot) * b.nkv, b.vs_page + src * b.nkv, sb, cudaMemcpyHostToDevice, st));
      }
      p += chunk;
    }
  }
}

void flyx_seq::qsa_copy(const QsaCache& c, const KvRef& r, int lo, int hi, bool to_host, cudaStream_t on) {
  const cudaMemcpyKind kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
  auto move = [&](void* dev, void* host, size_t dev_at, size_t host_at, size_t bytes) {
    uint8_t* d = static_cast<uint8_t*>(dev) + dev_at;
    uint8_t* h = static_cast<uint8_t*>(host) + host_at;
    CK(cudaMemcpyAsync(to_host ? h : d, to_host ? d : h, bytes, kind, on));
  };
  for (int p = lo; p < hi;) {
    const int cell = r.slot_of(p), chunk = std::min(hi, p < c.sink ? c.sink : p + (r.ring - cell)) - p;
    const size_t at = size_t(cell) * c.row, from = size_t(p) * c.row, bytes = size_t(chunk) * c.row;
    move(r.k, c.host_k, at, from, bytes);
    move(r.v, c.host_v, at, from, bytes);
    if (c.host_ks) {
      const size_t row = size_t(c.nkv) * sizeof(float);
      move(r.ks, c.host_ks, size_t(cell) * row, size_t(p) * row, size_t(chunk) * row);
      move(r.vs, c.host_vs, size_t(cell) * row, size_t(p) * row, size_t(chunk) * row);
    }
    p += chunk;
  }
}

void flyx_seq::qsa_copy_packed(const QsaCache& c, const KvRef& r, int lo, int hi, cudaStream_t on) {
  lo = std::max(lo, c.sink);
  if (hi <= lo) return;
  const int count = hi - lo;
  const bool native_k = c.host_store == kQsaStoreK8V4 && r.ks != nullptr;
  if (!native_k) {
    CK(cudaMemcpyAsync(static_cast<uint8_t*>(c.host_k) + size_t(lo) * size_t(c.host_k_row), qsa_enc_k,
                       size_t(count) * size_t(c.host_k_row), cudaMemcpyDeviceToHost, on));
  }
  CK(cudaMemcpyAsync(static_cast<uint8_t*>(c.host_v) + size_t(lo) * size_t(c.host_v_row), qsa_enc_v,
                     size_t(count) * size_t(c.host_v_row), cudaMemcpyDeviceToHost, on));
  if (!native_k && !c.host_ks) return;
  for (int p = lo; p < hi;) {
    const int cell = r.slot_of(p), chunk = std::min(hi, p + (r.ring - cell)) - p;
    if (native_k) {
      CK(cudaMemcpyAsync(static_cast<uint8_t*>(c.host_k) + size_t(p) * size_t(c.host_k_row),
                         static_cast<const uint8_t*>(r.k) + size_t(cell) * size_t(c.row),
                         size_t(chunk) * size_t(c.host_k_row), cudaMemcpyDeviceToHost, on));
    }
    if (c.host_ks) {
      const size_t srow = size_t(c.nkv) * sizeof(float);
      CK(cudaMemcpyAsync(c.host_ks + size_t(p) * c.nkv, r.ks + size_t(cell) * c.nkv, size_t(chunk) * srow,
                         cudaMemcpyDeviceToHost, on));
      CK(cudaMemcpyAsync(c.host_vs + size_t(p) * c.nkv, r.vs + size_t(cell) * c.nkv, size_t(chunk) * srow,
                         cudaMemcpyDeviceToHost, on));
    }
    p += chunk;
  }
}

void flyx_seq::qsa_join() noexcept {
  if (!qsa_copying) return;
  // No CK: a failed pass's cleanup calls this too; an error here is the device's, which the next call reports.
  if (cudaEventRecord(qsa_side.join, qsa_side.st) == cudaSuccess) cudaStreamWaitEvent(st, qsa_side.join, 0);
  qsa_copying = false;
}

void flyx_seq::qsa_stage_copy(int kv_idx, int slot) {
  const KvBuf& b = kv[size_t(kv_idx)];
  const QsaCache& c = b.qsa;
  const int n = position - c.sink;
  if (n <= 0) return;
  const KvRef& dst = m->qsa_stage_kv[slot];
  if (c.packed_host()) {
    const bool native_k = c.host_store == kQsaStoreK8V4 && dst.ks != nullptr;
    size_t copied = 0;
    if (c.host_ks && dst.ks) {
      const size_t sc_from = size_t(c.sink) * c.nkv, sc_bytes = size_t(n) * c.nkv * sizeof(float);
      CK(cudaMemcpyAsync(dst.ks, c.host_ks + sc_from, sc_bytes, cudaMemcpyHostToDevice, qsa_stage_side.st));
      CK(cudaMemcpyAsync(dst.vs, c.host_vs + sc_from, sc_bytes, cudaMemcpyHostToDevice, qsa_stage_side.st));
      copied += 2 * sc_bytes;
    }
    if (native_k) {
      const size_t k_from = size_t(c.sink) * size_t(c.host_k_row), k_bytes = size_t(n) * size_t(c.host_k_row);
      CK(cudaMemcpyAsync(dst.k, static_cast<const uint8_t*>(c.host_k) + k_from, k_bytes, cudaMemcpyHostToDevice,
                         qsa_stage_side.st));
      copied += k_bytes;
    }
    const int step = std::max(1, m->qsa_stage_chunk);
    for (int off = 0; off < n; off += step) {
      const int cnt = std::min(step, n - off);
      if (!native_k) {
        const size_t kb = size_t(cnt) * size_t(c.host_k_row);
        CK(cudaMemcpyAsync(m->qsa_stage_enc_k[slot],
                           static_cast<const uint8_t*>(c.host_k) + size_t(c.sink + off) * size_t(c.host_k_row), kb,
                           cudaMemcpyHostToDevice, qsa_stage_side.st));
        copied += kb;
      }
      const size_t vb = size_t(cnt) * size_t(c.host_v_row);
      CK(cudaMemcpyAsync(m->qsa_stage_enc_v[slot],
                         static_cast<const uint8_t*>(c.host_v) + size_t(c.sink + off) * size_t(c.host_v_row), vb,
                         cudaMemcpyHostToDevice, qsa_stage_side.st));
      copied += vb;
      qsa_stage_decode(c, dst, m->qsa_stage_enc_k[slot], m->qsa_stage_enc_v[slot], off, cnt, native_k,
                       qsa_stage_side.st);
    }
    ++qsa_staged_passes;
    qsa_staged_bytes += copied;
    return;
  }
  const size_t from = size_t(c.sink) * c.row, bytes = size_t(n) * c.row;
  CK(cudaMemcpyAsync(dst.k, static_cast<const uint8_t*>(c.host_k) + from, bytes, cudaMemcpyHostToDevice,
                     qsa_stage_side.st));
  CK(cudaMemcpyAsync(dst.v, static_cast<const uint8_t*>(c.host_v) + from, bytes, cudaMemcpyHostToDevice,
                     qsa_stage_side.st));
  size_t copied = 2 * bytes;
  if (c.host_ks && dst.ks) {
    const size_t sc_from = size_t(c.sink) * c.nkv, sc_bytes = size_t(n) * c.nkv * sizeof(float);
    CK(cudaMemcpyAsync(dst.ks, c.host_ks + sc_from, sc_bytes, cudaMemcpyHostToDevice, qsa_stage_side.st));
    CK(cudaMemcpyAsync(dst.vs, c.host_vs + sc_from, sc_bytes, cudaMemcpyHostToDevice, qsa_stage_side.st));
    copied += 2 * sc_bytes;
  }
  if (c.host_store) qsa_stage_round(c, dst, b.ref(), c.sink, position, false, qsa_stage_side.st);
  ++qsa_staged_passes;
  qsa_staged_bytes += copied;
}

void flyx_seq::qsa_stage_begin(std::vector<int> order, cudaStream_t on) {
  qsa_stage_on = false;
  qsa_stage_order.clear();
  qsa_stage_next = qsa_stage_issued = 0;
  if (order.empty() || !qsa_stage_side.st || !m->qsa_stage_ready() || m->qsa_stage_slots <= 0) return;
  // Decode rounds write into the device ring without copying to host memory; flush any round rows before DMA reads
  // [sink, position) from host memory.
  if (qsa_round_dirty) {
    for (int idx : qsa_layers) {
      const KvBuf& b = kv[size_t(idx)];
      qsa_flush(b.qsa, b.ref(), P, 0, 0, on);
    }
    qsa_round_dirty = false;
  }
  qsa_stage_order = std::move(order);
  qsa_stage_on = true;
  CK(cudaEventRecord(qsa_stage_side.fork, on));
  CK(cudaStreamWaitEvent(qsa_stage_side.st, qsa_stage_side.fork, 0));
  const size_t prefetch = std::min(qsa_stage_order.size(), size_t(m->qsa_stage_slots));
  for (size_t i = 0; i < prefetch; ++i) {
    const int slot = int(i % size_t(m->qsa_stage_slots));
    qsa_stage_copy(qsa_stage_order[i], slot);
    CK(cudaEventRecord(qsa_stage_ready[slot], qsa_stage_side.st));
  }
  qsa_stage_issued = prefetch;
}

void flyx_seq::qsa_stage_wait(cudaStream_t on) {
  const int slot = qsa_stage_slot();
  CK(cudaStreamWaitEvent(on, qsa_stage_ready[slot], 0));
}

void flyx_seq::qsa_stage_after(cudaStream_t on) {
  const int slot = qsa_stage_slot();
  CK(cudaEventRecord(qsa_stage_free[slot], on));
  if (qsa_stage_issued < qsa_stage_order.size()) {
    CK(cudaStreamWaitEvent(qsa_stage_side.st, qsa_stage_free[slot], 0));
    qsa_stage_copy(qsa_stage_order[qsa_stage_issued++], slot);
    CK(cudaEventRecord(qsa_stage_ready[slot], qsa_stage_side.st));
  }
  ++qsa_stage_next;
}

void flyx_seq::qsa_stage_end(cudaStream_t on) noexcept {
  if (!qsa_stage_on) return;
  qsa_stage_on = false;
  if (qsa_stage_side.st && cudaEventRecord(qsa_stage_side.join, qsa_stage_side.st) == cudaSuccess)
    cudaStreamWaitEvent(on, qsa_stage_side.join, 0);
}

void flyx_seq::qsa_resync(int committed, int pos, int reload) {
  qsa_join();
  qsa_round_dirty = false;
  for (int idx : qsa_layers) {
    const KvBuf& b = kv[size_t(idx)];
    const QsaCache& c = b.qsa;
    const KvRef r = b.ref();
    qsa_sync(c, r, committed, pos, st);
    if (!c.packed_host()) {
      qsa_copy(c, r, std::min(reload, c.sink), std::min(c.sink, pos), false, st);
      const int reload_w = std::max(c.ring_window(1), c.exact_window);
      qsa_copy(c, r, std::max(c.sink, pos - reload_w), pos, false, st);  // the window the next pass reads
    }
  }
}

namespace {
std::atomic<int> g_qsa_collect_fault{0};  // qsa_collect_fault_for_test
}  // namespace

void flyx::cuda::qsa_collect_fault_for_test(int error) {
  g_qsa_collect_fault.store(error, std::memory_order_relaxed);
}

void flyx_seq::qsa_collect() {
  if (qsa_layers.empty() || dry || capture_only) return;
  qsa_seen.resize(qsa_layers.size());
  std::vector<QsaCtl> now(qsa_layers.size());
  for (size_t i = 0; i < qsa_layers.size(); ++i)
    CK(cudaMemcpyAsync(&now[i], kv[size_t(qsa_layers[i])].qsa.ctl, sizeof(QsaCtl), cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  if (const int fault = g_qsa_collect_fault.exchange(0, std::memory_order_relaxed)) {
    // From a call the runtime refuses, so the runtime's last error is what that refusal leaves behind CK.  Out of
    // memory: an allocation past any device's memory and any host's (Windows' driver may back one past the device's
    // with the host's); CK clears it, as it clears a refused copy's.  An invalid value: an allocation with nowhere to
    // put its address; the runtime keeps it until someone clears it.  Any other error as given.
    if (fault == int(cudaErrorMemoryAllocation)) {
      void* past = nullptr;
      const cudaError_t refused = cudaMalloc(&past, std::numeric_limits<size_t>::max() / 2);
      if (refused == cudaSuccess) cudaFree(past);
      CK(refused == cudaSuccess ? cudaErrorMemoryAllocation : refused);
    }
    if (fault == int(cudaErrorInvalidValue)) CK(cudaMalloc(nullptr, 1));
    CK(cudaError_t(fault));
  }
  flyx_bmodel::QsaReuse add, prompt;
  for (size_t i = 0; i < qsa_layers.size(); ++i) {
    const QsaCtl &a = now[i], &b = qsa_seen[i];
    for (int k = 0; k < kQsaReuseBuckets; ++k) {
      add.hist[k] += a.reuse[k] - b.reuse[k];
      prompt.hist[k] += a.prompt_reuse[k] - b.prompt_reuse[k];
    }
    add.cold += a.reuse_cold - b.reuse_cold, add.n += a.reuse_n - b.reuse_n;
    add.tiles += a.round_tiles - b.round_tiles, add.rows += a.round_tiles - b.round_tiles;
    prompt.cold += a.prompt_cold - b.prompt_cold, prompt.n += a.prompt_n - b.prompt_n;
    prompt.tiles += a.prompt_tiles - b.prompt_tiles, prompt.rows += a.prompt_rows - b.prompt_rows;
    qsa_seen[i] = a;
  }
  std::lock_guard<std::mutex> lock(m->qsa_mu);
  for (auto [r, d] : {std::pair{&m->qsa_reuse, &add}, std::pair{&m->qsa_prompt_reuse, &prompt}}) {
    for (int k = 0; k < kQsaReuseBuckets; ++k) r->hist[k] += d->hist[k];
    r->cold += d->cold, r->n += d->n, r->tiles += d->tiles, r->rows += d->rows;
  }
}

void flyx_seq::qsa_settle(int pos) {
  qsa_join();
  qsa_round_dirty = false;
  for (int idx : qsa_layers) qsa_sync(kv[size_t(idx)].qsa, kv[size_t(idx)].ref(), pos, pos, st);
}

void flyx_seq::release_mapped() {
  if (st) cudaStreamSynchronize(st);
  if (!mapped.empty() || !staging.empty()) {
    const Vmm& v = vmm();
    for (const Mapped& m : mapped) {
      if (m.va) {
        if (m.dev) unmap_pieces(v, CUdeviceptr(m.va), m.dev);
        if (!m.ring_handles.empty()) unmap_pieces(v, CUdeviceptr(m.va) + m.dev, m.va_bytes - m.dev);
        else if (m.va_bytes > m.dev) v.unmap(CUdeviceptr(m.va) + m.dev, m.va_bytes - m.dev);
        v.address_free(CUdeviceptr(m.va), m.va_bytes);
      }
      if (m.view) {
        if (m.dev) unmap_pieces(v, CUdeviceptr(m.view), m.dev);
        for (size_t o = m.dev; o < m.dev + m.stage; o += v.gran) v.unmap(CUdeviceptr(m.view) + o, v.gran);
        v.address_free(CUdeviceptr(m.view), m.bytes);
      }
    }
    for (const Mapped& m : mapped) {
      for (auto h : m.dev_handles) v.release(CUmemGenericAllocationHandle(h));
      for (auto h : m.ring_handles) v.release(CUmemGenericAllocationHandle(h));
      if (m.rest) v.release(CUmemGenericAllocationHandle(m.rest));
    }
    if (pool_va) {
      for (size_t o = 0; o < pool_bytes; o += v.gran) v.unmap(CUdeviceptr(pool_va) + o, v.gran);
      v.address_free(CUdeviceptr(pool_va), pool_bytes);
    }
    for (unsigned long long h : pool_pieces) v.release(CUmemGenericAllocationHandle(h));
    pool_pieces.clear();
    if (shared_prefill) {
      std::shared_ptr<VmmSlab> sp = std::move(shared_prefill);
      const size_t pieces = prefill_shared / v.gran;
      prefill_shared = 0;
      if (m) {
        auto* bm = const_cast<flyx_bmodel*>(m);
        std::lock_guard<std::mutex> lock(bm->prefill_mu);
        if (bm->prefill_owner == this) bm->prefill_owner = nullptr;
        sp->unhold(pieces);
        if (bm->prefill_slab == sp) prefill_vmm_reclaim(bm);
      } else {
        sp->unhold(pieces);
      }
    }
    pool_va = 0;
    mapped.clear();
    staging.clear();
  }
  for (const auto& [p, bytes] : pageable_allocs) {
#if defined(_WIN32)
    (void)bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, bytes);
#endif
  }
  pageable_allocs.clear();
}
