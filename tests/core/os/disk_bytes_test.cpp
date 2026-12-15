// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// parse_diskstats (core/os/disk_bytes.h): a disk's bytes from /proc/diskstats' text, counted once (not again through
// its partitions or a volume over it), and the machine's own counters read twice.
#include <string>
#include <string_view>

#include "core/os/disk_bytes.h"
#include "core/os/os.h"
#include "tests/common/check.h"

using namespace flyx;

int main() {
  // Two NVMe disks, a partition of each, a device-mapper volume and a loop file over them (as Linux 6.x writes the
  // file, with its flush and discard fields after the tenth).
  const std::string text =
      " 259       0 nvme0n1 120 5 2048 30 40 2 1024 50 0 70 80 0 0 0 0 0 0\n"
      " 259       1 nvme0n1p1 100 5 2000 25 40 2 1024 50 0 70 80 0 0 0 0 0 0\n"
      " 259       2 nvme1n1 10 0 8 1 3 0 16 2 0 3 3 0 0 0 0 0 0\n"
      " 259       3 nvme1n1p1 10 0 8 1 3 0 16 2 0 3 3\n"
      " 253       0 dm-0 999 0 999999 9 999 0 999999 9 0 9 9\n"
      "   7       0 loop0 5 0 777 0 0 0 0 0 0 0 0\n"
      "   8       0 sda 1 2 3\n";  // too short to be a line of the file: passed over
  const auto whole = [](std::string_view n) { return n == "nvme0n1" || n == "nvme1n1" || n == "sda"; };
  const os::DiskBytes d = os::parse_diskstats(text, whole);
  check(d.known, "whole disks found");
  check(d.read == (2048 + 8) * 512ull, "sectors read of the two disks, 512 bytes each: " + std::to_string(d.read));
  check(d.written == (1024 + 16) * 512ull, "sectors written of the two disks: " + std::to_string(d.written));

  // A line with a field that is no number, no trailing newline, and Windows' line ends: the rest still read.
  const os::DiskBytes e = os::parse_diskstats(" 8 0 sda 1 0 x 0 1 0 8 0\r\n 8 16 sdb 1 0 16 0 1 0 8 0",
                                              [](std::string_view n) { return n == "sda" || n == "sdb"; });
  check(e.known && e.read == 16 * 512ull && e.written == 8 * 512ull, "a bad line passed over, the next read");

  // No whole disk named, or an empty file: not known (no traffic of 0 shown for a machine that does not say).
  check(!os::parse_diskstats(text, [](std::string_view) { return false; }).known, "no whole disk: not known");
  check(!os::parse_diskstats("", whole).known, "empty file: not known");

  // This machine's counters, where it gives them: a second reading is never behind the first.
  const os::DiskBytes a = os::system_disk_bytes(), b = os::system_disk_bytes();
  if (a.known && b.known) check(b.read >= a.read && b.written >= a.written, "the machine's counters only grow");
  return flyx::test::finish("disk_bytes_test");
}
