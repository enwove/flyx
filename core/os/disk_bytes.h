// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The bytes Linux's disks have read and written, from /proc/diskstats (os::system_disk_bytes): parsed apart from the
// file so that a test can give it any text.
#pragma once

#include <functional>
#include <string_view>

#include "core/os/os.h"

namespace flyx::os {

// /proc/diskstats' lines ("major minor name reads merged sectors_read ms writes merged sectors_written ..."), of the
// devices `whole_disk` takes by the name the file gives: a disk counted once, not again through its partitions, a
// device-mapper or RAID volume over it, nor a loop file or a RAM disk that reads no disk.  Its sectors are 512 bytes
// whatever the device's.  Not known where no line names such a device.
DiskBytes parse_diskstats(std::string_view text, const std::function<bool(std::string_view name)>& whole_disk);

}  // namespace flyx::os
