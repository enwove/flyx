// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CUDA loader's FileReads over flyx_file_reads (ABI 84): every ticket begun is ended once, a range queued ahead is
// the one a get takes, ranges passed over are given back, a declined range reads the mapping; and over the core's
// LoadReads, the bytes of a model file's mapping whatever the order, and one LoadReads kept from an open to the
// phase-2 publish that packs the experts the open deferred (ABI 114).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/cuda/loader/file_reads.h"
#include "core/modelfile/load_reads.h"
#include "core/os/os.h"
#include "tests/common/check.h"

namespace {
using flyx::cuda::FileReads;
using flyx::test::check;

// A reader that serves every range from a copy of its bytes, and declines those starting at `declined`.
struct Fake {
  flyx_file_reads abi{};
  const uint8_t* declined = nullptr;
  int64_t next = 1;
  std::map<int64_t, std::vector<uint8_t>> live;  // begun and not ended
  int begun = 0, ended = 0, waits = 0, bad_ends = 0;
  Fake() {
    abi.ctx = this;
    abi.begin = [](void* c, const void* src, uint64_t bytes) -> int64_t {
      auto& f = *static_cast<Fake*>(c);
      if (src == f.declined) return 0;
      ++f.begun;
      const auto* p = static_cast<const uint8_t*>(src);
      f.live[f.next] = std::vector<uint8_t>(p, p + bytes);
      return f.next++;
    };
    abi.wait = [](void* c, int64_t t) -> const void* {
      auto& f = *static_cast<Fake*>(c);
      ++f.waits;
      const auto it = f.live.find(t);
      return it == f.live.end() ? nullptr : it->second.data();
    };
    abi.end = [](void* c, int64_t t) {
      auto& f = *static_cast<Fake*>(c);
      ++f.ended;
      if (!f.live.erase(t)) ++f.bad_ends;
    };
  }
};

void test_bookkeeping() {
  std::vector<uint8_t> file(1 << 16);
  for (size_t i = 0; i < file.size(); ++i) file[i] = uint8_t(i * 7 + 3);
  const uint8_t* f = file.data();
  {
    FileReads none;
    auto r = none.get(f + 10, 100);
    check(!none.active() && r.data() == f + 10, "without the core's reads a range is the mapping's");
  }
  Fake fake;
  {
    FileReads reads;
    reads.reset(&fake.abi);
    check(reads.active(), "with the core's reads FileReads is active");
    for (int i = 0; i < 4; ++i) reads.ahead(f, f + i * 1000, 1000);
    reads.ahead(f, f + 1000, 1000);  // queued already: not again
    check(fake.begun == 4, "a range queued twice is begun once");
    {
      auto r = reads.get(f, 1000);
      check(std::memcmp(r.data(), f, 1000) == 0 && r.data() != f, "the first range queued, from the reader");
    }
    check(fake.ended == 1 && fake.begun == 4, "a range taken is ended once it goes, and not begun again");
    {
      auto r = reads.get(f + 3000, 1000);  // passes over f + 1000 and f + 2000
      check(std::memcmp(r.data(), f + 3000, 1000) == 0, "a later range queued, from the reader");
      check(fake.ended == 3, "the ranges passed over are given back");
    }
    {
      auto r = reads.get(f + 5000, 777);  // never queued
      check(fake.begun == 5 && std::memcmp(r.data(), f + 5000, 777) == 0, "a range not queued is begun at once");
    }
    fake.declined = f + 9000;
    reads.ahead(f + 9000, f + 9000, 10);
    {
      auto r = reads.get(f + 9000, 10);
      check(r.data() == f + 9000, "a declined range is the mapping's");
    }
    {
      auto a = reads.get(f + 100, 100);
      auto b = std::move(a);
      check(std::memcmp(b.data(), f + 100, 100) == 0, "a range moved keeps its bytes");
    }
    {
      // bind's order: every block's experts queued first (tensors A and B), then right after them, no get between, a
      // weight between the blocks queues and takes its own chunks (tensor C) without giving the experts back.
      const int begun = fake.begun, ended = fake.ended;
      const uint8_t *A = f + 10000, *B = f + 11000, *C = f + 12000;
      for (int i = 0; i < 3; ++i) reads.ahead(A, A + i * 100, 100);
      reads.ahead(B, B, 100);
      reads.ahead(C, C, 50);
      reads.ahead(C, C + 50, 50);
      {
        auto r = reads.get(C, 50);
        check(std::memcmp(r.data(), C, 50) == 0 && r.data() != C, "another tensor's chunk, from the reader");
      }
      check(fake.ended == ended + 1 && fake.live.size() == 5, "taking it gives back none of the experts queued before");
      {
        auto r = reads.get(A, 100);
        check(std::memcmp(r.data(), A, 100) == 0 && r.data() != A, "the first expert chunk, from the reader");
      }
      {
        auto r = reads.get(A + 200, 100);  // passes over A + 100, its tensor's
        check(std::memcmp(r.data(), A + 200, 100) == 0 && r.data() != A + 200, "a later chunk of the same tensor");
      }
      check(fake.begun == begun + 6 && fake.ended == ended + 4 && fake.live.size() == 2,
            "a chunk is given back when a later chunk of its own tensor is taken, and the others stay queued");
      {
        auto r = reads.get(C + 50, 50);
        auto q = reads.get(B, 100);
        check(std::memcmp(r.data(), C + 50, 50) == 0 && r.data() != C + 50 && std::memcmp(q.data(), B, 100) == 0 &&
                  q.data() != B && fake.begun == begun + 6,
              "the other tensors' chunks still queued");
      }
    }
    reads.ahead(f, f + 20000, 10);
    reads.ahead(f, f + 30000, 10);
    reads.clear();
    check(fake.live.empty(), "clear gives back the ranges queued and not taken");
    reads.ahead(f, f + 40000, 10);
  }  // destroyed with one queued
  check(fake.live.empty() && fake.bad_ends == 0 && fake.begun == fake.ended,
        "every ticket begun is ended exactly once");
}

void test_over_load_reads(const std::filesystem::path& path) {
  const size_t size = (size_t(5) << 20) + 333;
  std::vector<uint8_t> data(size);
  uint32_t x = 0x9e3779b9u;
  for (auto& b : data) {
    x ^= x << 13, x ^= x >> 17, x ^= x << 5;
    b = uint8_t(x);
  }
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(size));
  }
  std::string err;
  flyx::os::MappedFile mf;
  check(mf.open(path.string(), &err), "the file maps: " + err);
  flyx::LoadReads core({&mf}, flyx::LoadReads::Probe::none, 7);
  FileReads reads;
  reads.reset(core.abi());
  // As the loader's chunk loops take them: queued in order, a range of another weight between them.
  const size_t chunk = 700001;
  for (size_t off = 0; off < size; off += chunk) reads.ahead(mf.data(), mf.data() + off, std::min(chunk, size - off));
  bool same = true;
  for (size_t off = 0; off < size; off += chunk) {
    const size_t n = std::min(chunk, size - off);
    if (off == 2 * chunk) {
      auto other = reads.get(mf.data() + 13, 4096);
      same = same && std::memcmp(other.data(), data.data() + 13, 4096) == 0;
    }
    auto r = reads.get(mf.data() + off, n);
    same = same && std::memcmp(r.data(), data.data() + off, n) == 0;
  }
  check(same, "the loader's ranges over the core's reads are the file's bytes");
  const auto rep = core.report();
  if (!mf.open_unbuffered()) {
    std::printf("  --   the core's reads: %s does not open unbuffered here (the mapping served every range)\n",
                path.string().c_str());
    return;
  }
  // Every chunk once and the other weight's range, which repeats 4096 bytes of the first chunk.
  const int ranges = int((size + chunk - 1) / chunk) + 1;
  check(rep.reads == ranges && rep.read_bytes == size + 4096 && rep.declined == 0 && rep.failed == 0,
        "the core read every range asked: " + std::to_string(rep.reads) + " of " + std::to_string(ranges) + ", " +
            std::to_string(rep.read_bytes) + " bytes");
  check(rep.repeated == 1 && rep.repeated_bytes == 4096, "and counted the bytes it read twice");
}

// expert_pack=publish (ABI 114): one LoadReads given to the open (its loader's FileReads, gone when the open returns),
// kept with its idle buffers released, and given again, the same object, to the phase-2 publish whose packer (a
// FileReads of its own) reads the experts the open deferred.  Each phase's bytes are the file's, a buffer a ticket
// holds outlives a release, the one record has both phases' bytes with none read twice, and a packer unwound by an
// exception mid-layer ends every ticket it began (the queued ones untaken, the one in hand served).
void test_kept_from_open_to_publish(const std::filesystem::path& path) {
  const size_t region = size_t(2) << 20, size = 3 * region + 4097;  // open's, the publish's, the throwing packer's
  std::vector<uint8_t> data(size);
  uint32_t x = 0x2545f491u;
  for (auto& b : data) {
    x ^= x << 13, x ^= x >> 17, x ^= x << 5;
    b = uint8_t(x >> 3);
  }
  {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(size));
  }
  std::string err;
  flyx::os::MappedFile mf;
  check(mf.open(path.string(), &err), "the kept reader's file maps: " + err);
  const bool unbuffered = mf.open_unbuffered() != nullptr;
  const size_t chunk = 700001;
  const uint8_t* const file = mf.data();
  // A loader's chunk loop over [first, first + bytes): every chunk queued, then taken in order.
  auto take_all = [&](FileReads& reads, size_t first, size_t bytes) {
    for (size_t off = 0; off < bytes; off += chunk)
      reads.ahead(file + first, file + first + off, std::min(chunk, bytes - off));
    bool same = true;
    for (size_t off = 0; off < bytes; off += chunk) {
      const size_t n = std::min(chunk, bytes - off);
      auto r = reads.get(file + first + off, n);
      same = same && std::memcmp(r.data(), data.data() + first + off, n) == 0 &&
             (!unbuffered || r.data() != file + first + off);  // from the reader's buffer, not the mapping
    }
    return same;
  };
  const int per_region = int((region + chunk - 1) / chunk);
  flyx::LoadReads core({&mf}, flyx::LoadReads::Probe::none, 11);
  const flyx_file_reads* const given = core.abi();
  {  // the open's loader
    FileReads open;
    open.reset(given);
    check(take_all(open, 0, region), "the open's ranges are the file's bytes");
  }
  core.release_idle_buffers();  // kept between the open and the publish
  const auto after_open = core.record();
  check(core.abi() == given, "the publish is given the open's reader itself");
  {  // the publish's packer
    FileReads pack;
    pack.reset(core.abi());
    check(take_all(pack, region, region), "the publish's ranges, after the release, are the file's bytes");
    auto held = pack.get(file + 13, 4096);
    const uint8_t* const p = held.data();
    core.release_idle_buffers();  // a buffer a ticket holds is not idle
    check(p == held.data() && std::memcmp(p, data.data() + 13, 4096) == 0, "a held range survives a release");
  }
  int queued = 0;
  bool thrown = false;
  try {  // a packer that throws mid-layer, with ranges queued and one in hand
    FileReads pack;
    pack.reset(core.abi());
    for (size_t off = 0; off < region; off += chunk, ++queued)
      pack.ahead(file + 2 * region, file + 2 * region + off, std::min(chunk, region - off));
    auto r = pack.get(file + 2 * region, std::min(chunk, region));
    check(std::memcmp(r.data(), data.data() + 2 * region, std::min(chunk, region)) == 0,
          "the thrown layer's first chunk");
    throw std::runtime_error("a packing error");
  } catch (const std::runtime_error&) {
    thrown = true;
  }
  check(thrown, "the packer threw");
  const auto rec = core.record();
  check(rec.offered && rec.report.untaken == queued - 1,
        "an unwound packer ended its queued tickets untaken (" + std::to_string(rec.report.untaken) + " of " +
            std::to_string(queued - 1) + ")");
  if (!unbuffered) {
    std::printf("  --   the kept reader: %s does not open unbuffered here (the mapping served every range)\n",
                path.string().c_str());
    return;
  }
  check(after_open.report.reads == per_region && after_open.served_within(file, 2 * region) == region,
        "the open's record: its own ranges");
  check(rec.served_within(file, 2 * region) == 2 * region,
        "the load's record: the open's bytes and the publish's, one reader's");
  check(rec.served_within(file + 2 * region, region) == std::min(chunk, region),
        "of the thrown layer, the chunk in hand alone was served");
  // 4096 bytes taken again by the held range (inside the open's first chunk): the only repeat.
  check(rec.report.repeated == 1 && rec.report.repeated_bytes == 4096 && rec.report.failed == 0,
        "no byte of the open's read again by the publish (" + std::to_string(rec.report.repeated_bytes) + ")");
}

}  // namespace

int main() {
  test_bookkeeping();
  const auto path = std::filesystem::temp_directory_path() /
                    ("flyx-file-reads-" + std::to_string(flyx::os::process_id()) + ".bin");
  test_over_load_reads(path);
  test_kept_from_open_to_publish(path);
  std::error_code ec;
  std::filesystem::remove(path, ec);
  return flyx::test::finish("file_reads");
}
