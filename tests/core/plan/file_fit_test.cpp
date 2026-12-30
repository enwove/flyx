// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The model library's fit (core/plan/file_fit.h) on unsloth/Qwen4-35B-A3B-GGUF's real files: their sizes on the Hub
// and the header of their second split file, which holds the n-gram table (per_layer_token_embd.weight) alone, read
// as the library reads it (gguf_peek_prefix on the file's first bytes).  On an RTX 5070 Ti (16 GB) with 32 GB of RAM,
// UD-Q4_K_XL and UD-IQ3_XXS load with default options (a Vast run did: the table in host memory, experts partly
// there); the whole file against the GPU alone called every one of them too big.  BF16 does not fit there.
#include <cstdint>
#include <cstdio>
#include <string>

#include "core/interfaces/model.h"
#include "core/interfaces/options.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/budget.h"
#include "core/plan/file_fit.h"
#include "core/plan/host_keep.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

// The first 173 bytes of Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf (UD-IQ3_XXS's are the same): split.no 1,
// split.count 2, split.tensors.count 912, and one tensor, per_layer_token_embd.weight, IQ4_NL [128, 160003584] at 0.
const unsigned char kTableSplitHeader[] = {
    0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x73, 0x70, 0x6c, 0x69,
    0x74, 0x2e, 0x6e, 0x6f, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00, 0x0b, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x73, 0x70, 0x6c, 0x69, 0x74, 0x2e, 0x63, 0x6f, 0x75, 0x6e, 0x74, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x13,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x73, 0x70, 0x6c, 0x69, 0x74, 0x2e, 0x74, 0x65, 0x6e, 0x73, 0x6f,
    0x72, 0x73, 0x2e, 0x63, 0x6f, 0x75, 0x6e, 0x74, 0x05, 0x00, 0x00, 0x00, 0x90, 0x03, 0x00, 0x00, 0x1b, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x70, 0x65, 0x72, 0x5f, 0x6c, 0x61, 0x79, 0x65, 0x72, 0x5f, 0x74, 0x6f,
    0x6b, 0x65, 0x6e, 0x5f, 0x65, 0x6d, 0x62, 0x64, 0x2e, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74, 0x02, 0x00, 0x00,
    0x00, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x76, 0x89, 0x09, 0x00, 0x00, 0x00, 0x00, 0x14,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

// The Hub's sizes of the quantizations' split files (headers/tree.json of the gap report, 2026-12-03).
struct Quant {
  const char* name;
  uint64_t first, table_file;  // the first file, the file holding the table alone (its last)
  uint64_t middle = 0;         // BF16's second of three
};
const Quant kQ4kXl{"UD-Q4_K_XL", 24719106144ull, 11520258240ull};
const Quant kIq3Xxs{"UD-IQ3_XXS", 17214963808ull, 11520258240ull};
const Quant kQ8{"Q8_0", 38232743776ull, 21760487616ull};
const Quant kBf16{"BF16", 36113704416ull, 40960917696ull, 35736365888ull};
const Quant kQ5kXl{"UD-Q5_K_XL", 27838636640ull, 15360344256ull};  // its table Q5_1, the same 173-byte header
const Quant kQ6k{"UD-Q6_K", 29186981984ull, 21760487616ull};       // its table Q8_0

constexpr uint64_t kMiB = uint64_t(1) << 20, kGiB = uint64_t(1) << 30;

// The table's bytes as the library finds them: its file's size past the data offset its header gives.  The table
// split headers of the other quantizations differ only in the tensor's type (Q8_0, BF16): the same 173 bytes, 192 the
// data's offset.
uint64_t table_of(const Quant& q) {
  const GgufPeek peek = gguf_peek_prefix(std::string(reinterpret_cast<const char*>(kTableSplitHeader),
                                                     sizeof kTableSplitHeader));
  check(peek.valid && peek.tensors == 1 && peek.first_tensor == interfaces::ple_table_name("qwen4exp"),
        "the table's split file holds the table alone");
  check(peek.data_offset == 192, "its data starts at the 32-byte alignment past the 173-byte header");
  return q.table_file - peek.data_offset;
}

// A desktop RTX 5070 Ti (16,303 MiB; a display holding 700 MiB) less the planner's reserve, and a machine of `ram_gb`
// with what a desktop leaves available, as the load's own room functions count them.
plan::FitRoom machine(uint64_t vram_mib, uint64_t ram_gb, uint64_t available_gb) {
  plan::FitRoom room;
  const uint64_t total = vram_mib * kMiB, used = 700 * kMiB;
  room.gpu = total - used - plan::effective_device_reserve(total, /*gpu_paged=*/false, /*override_bytes=*/-1);
  os::HostMemory mem;
  mem.total = mem.host_total = ram_gb * 1000000000ull;
  mem.available = mem.host_available = available_gb * 1000000000ull;
  room.host = plan::ple_host_room(mem, /*reserved=*/0, /*ram_reserve=*/-1);
  room.ple_hot_bytes = uint64_t(96) << 20;  // EngineOptions' default
  return room;
}

plan::FileFit fit(const Quant& q, const plan::FitRoom& room) {
  const uint64_t total = q.first + q.middle + q.table_file;
  const plan::FileFit f = plan::fit_file({total, table_of(q)}, room);
  std::printf("%-11s %6.2f GB on %5.1f GiB GPU + %5.1f GiB host: %-7s gpu %5.2f GB, host %5.2f GB, disk %5.2f GB\n",
              q.name, double(total) / 1e9, double(room.gpu) / kGiB, double(room.host) / kGiB,
              plan::fit_name(f.kind), double(f.gpu_bytes) / 1e9, double(f.host_bytes) / 1e9, double(f.disk_bytes) / 1e9);
  check(f.gpu_bytes + f.host_bytes + f.disk_bytes == total || f.kind == plan::FileFitKind::kTooBig,
        "every byte has one place");
  check(f.gpu_bytes <= room.gpu, "the GPU holds no more than its budget");
  return f;
}

}  // namespace

int main() {
  check(interfaces::ple_table_name("qwen4exp") == "per_layer_token_embd.weight", "Qwen4's table");
  check(interfaces::ple_table_name("qwen4") == "per_layer_token_embd.weight", "under an alias too");
  check(interfaces::ple_table_name("qwen35").empty() && interfaces::ple_table_name("nonesuch").empty(), "none else");
  check(interfaces::canonical_architecture("qwen4moe") == "qwen4exp" &&
            interfaces::canonical_architecture("qwen4exp") == "qwen4exp" &&
            interfaces::canonical_architecture("nonesuch") == "nonesuch",
        "Qwen4's other names open as qwen4exp, the name its records are kept under");
  check(table_of(kQ4kXl) == 128ull * 160003584ull / 32 * 18, "IQ4_NL's bytes: 18 a block of 32");

  const plan::FitRoom ram32 = machine(16303, 32, 26), ram64 = machine(16303, 64, 58);
  for (const Quant* q : {&kQ4kXl, &kIq3Xxs, &kQ8, &kBf16})
    check(q->first + q->middle + q->table_file > ram32.gpu, "every file is larger than the GPU's budget");

  // What a Vast 5070 Ti loaded with default options: usable, the GPU full, the table off it.
  for (const plan::FitRoom* room : {&ram32, &ram64})
    for (const Quant* q : {&kQ4kXl, &kIq3Xxs}) {
      const plan::FileFit f = fit(*q, *room);
      check(f.kind == plan::FileFitKind::kHost, "fits, part in host memory");
      check(f.ple_placement == FLYX_PLE_HOST, "the table in host memory");
      check(f.gpu_bytes == room->gpu - interfaces::device_runtime_floor(room->gpu),
            "the GPU takes what its budget holds beside the load's least runtime");
    }
  // Q8_0's weights past the GPU take most of 32 GB of RAM: its table is mapped from the disk there (its hot rows in
  // host memory), in host memory at 64.
  const plan::FileFit q8_32 = fit(kQ8, ram32), q8_64 = fit(kQ8, ram64);
  check(q8_64.kind == plan::FileFitKind::kHost && q8_64.ple_placement == FLYX_PLE_HOST, "Q8_0 on 64 GB");
  check(q8_32.kind == plan::FileFitKind::kHost && q8_32.ple_placement == FLYX_PLE_DISK, "Q8_0 on 32 GB");
  // BF16 does not fit beside 32 GB: 72 GB of weights, 56 GB of them past a 16 GB GPU.  Beside 64 GB they take most
  // of host memory, and its table (41 GB) is mapped from the disk.
  check(fit(kBf16, ram32).kind == plan::FileFitKind::kTooBig, "BF16 on 16 + 32 GB does not fit");
  const plan::FileFit bf16_64 = fit(kBf16, ram64);
  check(bf16_64.kind == plan::FileFitKind::kHost && bf16_64.ple_placement == FLYX_PLE_DISK, "BF16 on 16 + 64 GB");

  // A card holding the weights (24 GB): they fit the GPU, the table beside them in host memory; the whole file only
  // on a card that holds it all.
  const plan::FitRoom big = machine(24564, 64, 58);
  const plan::FileFit iq3_big = fit(kIq3Xxs, big);
  check(iq3_big.kind == plan::FileFitKind::kGpu && iq3_big.ple_placement == FLYX_PLE_HOST, "IQ3_XXS on 24 GB");
  plan::FitRoom huge = big;
  huge.gpu = 40 * kGiB;
  const plan::FileFit iq3_huge = fit(kIq3Xxs, huge);
  check(iq3_huge.kind == plan::FileFitKind::kGpu && iq3_huge.ple_placement == FLYX_PLE_GPU &&
            iq3_huge.host_bytes == 0,
        "all of it on a GPU that holds it");
  // No table known (a single file, or headers not read): the file's bytes count as weights.
  const plan::FileFit plain = plan::fit_file({30 * kGiB, 0}, ram32);
  check(plain.kind == plan::FileFitKind::kHost && plain.ple_placement == FLYX_PLE_AUTO && plain.disk_bytes == 0,
        "a file without a table: weights alone");
  // The table file's header not read (a range request that failed, the architecture not known): as weights UD-Q4_K_XL
  // is too big for 15 GiB of host memory (21.1 GB past the GPU), with its table read from the file it fits (9.6 GB).
  // Which it is, the missing header decides: no verdict.  Where either reading gives one, that one.
  {
    const uint64_t total = kQ4kXl.first + kQ4kXl.table_file;
    plan::FitRoom mid = ram32;
    mid.host = 15 * kGiB;
    check(plan::fit_file({total, 0}, mid).kind == plan::FileFitKind::kTooBig &&
              fit(kQ4kXl, mid).kind == plan::FileFitKind::kHost,
          "15 GiB of host memory: too big as weights, fits with its table read from the file");
    const plan::FileFit unread = plan::fit_file({total, 0, kQ4kXl.table_file}, mid);
    check(unread.kind == plan::FileFitKind::kUnknown && std::string(plan::fit_name(unread.kind)) == "unknown" &&
              unread.host_bytes == plan::fit_file({total, 0}, mid).host_bytes,
          "its table file's header not read: unknown (the figures as weights), not too big");
    check(plan::fit_file({total, 0, kQ4kXl.table_file}, ram32).kind == plan::FileFitKind::kHost,
          "32 GB: fits with RAM either way");
    plan::FitRoom small = ram32;
    small.host = 4 * kGiB;
    check(plan::fit_file({total, 0, kQ4kXl.table_file}, small).kind == plan::FileFitKind::kTooBig,
          "4 GiB: too big either way");
    check(plan::fit_file({total, table_of(kQ4kXl), kQ4kXl.first}, mid).kind == plan::FileFitKind::kHost,
          "a part read holds the table: another not read is weights (a file holds one table)");
  }
  // The table too large for what host memory has left keeps its hot rows there, the rest mapped from the disk.
  plan::FitRoom tight = ram32;
  tight.host = 2 * kGiB;
  const plan::FileFit iq3_tight = fit(kIq3Xxs, tight);
  check(iq3_tight.kind == plan::FileFitKind::kHost && iq3_tight.ple_placement == FLYX_PLE_DISK &&
            iq3_tight.disk_bytes == table_of(kIq3Xxs) - tight.ple_hot_bytes,
        "the table mapped from the disk, its hot rows in host memory");
  // --ple-hot-mb 0: the same placement with no row cache, every byte of the table on the disk.
  plan::FitRoom uncached = tight;
  uncached.ple_hot_bytes = 0;
  const plan::FileFit iq3_uncached = fit(kIq3Xxs, uncached);
  check(iq3_uncached.ple_placement == FLYX_PLE_DISK && iq3_uncached.disk_bytes == table_of(kIq3Xxs) &&
            iq3_uncached.host_bytes + tight.ple_hot_bytes == iq3_tight.host_bytes,
        "no row cache: the table all on the disk, none of it in host memory");

  // With a model served, its host memory is the next load's: a 16 GB + 31 GB desktop serving UD-IQ4_XS holds its
  // table (11.5 GB) and about 6 GB of offloaded experts there, and has 6 GB available.  Counted as taken, the room
  // leaves UD-Q4_K_XL too big; given back as a switch does, the room is the unloaded machine's.
  {
    os::HostMemory serving;
    serving.total = serving.host_total = 31ull * 1000000000ull;
    serving.available = serving.host_available = 6ull * 1000000000ull;
    const uint64_t held = table_of(kQ4kXl) + 6ull * 1000000000ull;
    os::HostMemory unloaded = serving;
    unloaded.available = unloaded.host_available = serving.available + held;
    plan::FitRoom now = ram32, after = ram32;
    now.host = plan::ple_host_room(serving, 0, -1);
    after.host = plan::host_room_after_switch(serving, held, 0, -1, {});
    check(after.host == plan::ple_host_room(unloaded, 0, -1), "the room of the machine unloaded");
    check(fit(kQ4kXl, now).kind == plan::FileFitKind::kTooBig, "the served model's memory counted as taken");
    const plan::FileFit q4_after = fit(kQ4kXl, after);
    check(q4_after.kind == plan::FileFitKind::kHost && q4_after.ple_placement == FLYX_PLE_HOST,
          "UD-Q4_K_XL fits with RAM once the served model's memory is given back");
    // What is given back never takes the room past the machine's memory, nor a cgroup's limit.
    check(plan::host_room_after_switch(serving, UINT64_MAX / 2, 0, -1, {}) ==
              plan::host_room_after_switch(serving, serving.total, 0, -1, {}),
          "given back no further than the machine's memory");
    os::HostMemory capped = serving;
    capped.cgroup.limit = 20ull * 1000000000ull;
    capped.cgroup.available = 2ull * 1000000000ull;
    check(plan::host_room_after_switch(capped, held, 0, -1, {}) <=
              plan::host_room_after_switch(serving, held, 0, -1, {}),
          "a cgroup's limit still bounds it");
  }
  // Windows borrows page-locked memory for half the RAM (DXGI's non-local budget, 15.92 GB on this 31.2 GB PC with its
  // RTX 5070 Ti, driver 610.88), less the backend's reserve.  The cold experts' pages go there; past it the load falls
  // back to the CPU path, whose second copy of them its host guard refuses at 32 GB, and fails (#173: UD-Q6_K and up
  // on 16 + 32 GB).  As the owner's desktop holds 2.5 GiB of the card (2 to 3.5 GB while in use), UD-Q5_K_XL's
  // offloaded experts fit the page-locked memory (its table is then read from its file) and UD-Q6_K's do not.
  {
    plan::FitRoom desktop = machine(16303, 31, 26);
    const uint64_t total = 16303 * kMiB, used = 2560 * kMiB;
    desktop.gpu = total - used - plan::effective_device_reserve(total, false, -1);
    desktop.pinned = interfaces::pinned_left(15920000000ull, 0);
    check(desktop.pinned == 15920000000ull - 15920000000ull / 16, "a sixteenth of the budget kept back");
    const plan::FileFit q5 = fit(kQ5kXl, desktop), q6 = fit(kQ6k, desktop);
    check(q5.kind == plan::FileFitKind::kHost && q5.host_bytes - interfaces::ple_host_bytes(q5.ple_placement,
                                                     table_of(kQ5kXl), desktop.ple_hot_bytes) <= desktop.pinned,
          "UD-Q5_K_XL: its offloaded experts fit the page-locked memory");
    check(q5.ple_placement == FLYX_PLE_DISK, "... and its table, past what they leave, is read from its file");
    check(q6.kind == plan::FileFitKind::kTooBig && q6.past_pinned, "UD-Q6_K: past the page-locked memory");
    // Without the cap (Linux), the same machine takes UD-Q6_K with RAM.
    plan::FitRoom linux_room = desktop;
    linux_room.pinned = UINT64_MAX;
    check(fit(kQ6k, linux_room).kind == plan::FileFitKind::kHost, "no page-locked cap: UD-Q6_K fits with RAM");
    check(interfaces::pinned_left(16ull << 30, 0) == (15ull << 30) && interfaces::pinned_left(4ull << 30, 4ull << 30) == 0,
          "the backend's reserve: a sixteenth, at least 512 MiB");
  }
  // --ple auto decides before the backend opens (plan::auto_table_placement), and the open settles how much of the
  // weights the GPU keeps: a context's K/V there moves weights off it.  So the table goes whole into host memory only
  // beside every weight and the host memory the K/V may take, in host memory and page-locked memory both.
  {
    const uint64_t total = kIq3Xxs.first + kIq3Xxs.table_file;
    const plan::FileBytes iq3{total, table_of(kIq3Xxs)};
    plan::FitRoom room = big;  // a 24 GB card: every weight fits it
    room.host = total;
    check(plan::auto_table_placement(iq3, room, 0) == FLYX_PLE_HOST, "host memory holding every weight and the table");
    room.host = total - 1;
    check(plan::fit_file(iq3, room).ple_placement == FLYX_PLE_HOST &&
              plan::auto_table_placement(iq3, room, 0) == FLYX_PLE_DISK,
          "a byte short: read from its file, where the fit beside the weights the GPU holds keeps it in host memory");
    room.host = total;
    room.pinned = total - 1;
    check(plan::auto_table_placement(iq3, room, 0) == FLYX_PLE_DISK, "page-locked memory a byte short: from its file");
    room.host = room.pinned = total + kGiB;
    check(plan::auto_table_placement(iq3, room, kGiB) == FLYX_PLE_HOST &&
              plan::auto_table_placement(iq3, room, kGiB + 1) == FLYX_PLE_DISK,
          "the K/V's host memory comes off both rooms before the table");
    room.pinned = UINT64_MAX;
    check(plan::auto_table_placement(iq3, room, kGiB + 1) == FLYX_PLE_DISK,
          "with no page-locked cap the host room still bounds it");
    check(plan::auto_table_placement(iq3, room, UINT64_MAX) == FLYX_PLE_DISK,
          "K/V that takes what the load leaves: the table from its file");
    // The 16 GB card with 32 GB of RAM: the weights the GPU leaves give the table room there, every weight does not.
    check(fit(kIq3Xxs, ram32).ple_placement == FLYX_PLE_HOST &&
              plan::auto_table_placement(iq3, ram32, 0) == FLYX_PLE_DISK,
          "16 + 32 GB: IQ3_XXS's table read from its file under --ple auto");
  }
  return flyx::test::finish("file_fit_test");
}
