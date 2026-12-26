# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""flyx monitor --once against a stand-in server: the panel's tiles say what its telemetry says (the machine's CPU, RAM,
disks, the GPU's link, the GPU and VRAM as the web page's System strip has them; the GPU's three only with a device),
six of the machine's tiles to a row where they fit with the model's three each over two of them, and no line wider
than COLUMNS; a loaded model's line says the load's workload and first output weight as the telemetry reports them
where it has room for them whole, and its uptime whole where it has not.

    monitor_frame.py FLYX_EXE
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

GiB = 1 << 30
exe = Path(sys.argv[1]).resolve()
state = {"n": 0, "gpu": True, "loaded": False, "paths": []}
lock = threading.Lock()


def telemetry():
    """One answer: each call a second after the one before, the counters grown by fixed rates (the machine's CPU 2 of
    its 8 cores, all of them flyx's; disks reading 30 MB/s and writing 10 MB/s)."""
    with lock:
        state["n"] += 1
        n, gpu, loaded = state["n"], state["gpu"], state["loaded"]
    device = {"name": "NVIDIA GeForce RTX 5090", "util": 61, "temp_c": 72, "power_w": 120.0, "power_limit_w": 450.0,
              "mem_used": 12 * GiB, "mem_total": 32 * GiB, "sm_clock_mhz": 2500, "pcie_gen": 5, "pcie_width": 16,
              "fan": 35, "clock_limits": "power cap", "pcie_to_gpu_bytes_s": 6e9, "pcie_from_gpu_bytes_s": 2e9}
    model = {"loaded": True, "id": "tiny-chat", "device": "NVIDIA GeForce RTX 5090", "backend": "cuda",
             "drafter": "mtp", "draft_weights": "nvfp4", "max_width": 7, "chat_format": "qwen35", "context": 262144,
             "workload": "batch", "first_output_weight": 2.5}
    return {
        "schema_version": 1, "sampled_at": 1_000_000.0 + n,
        "server": {"uptime_s": 60 + n, "started_at": 999_000.0, "version": "0.0.0"},
        "model": model if loaded else {"loaded": False}, "load": {"state": "ready" if loaded else "none"},
        "state": {"phase": "idle"}, "rates": {},
        "recent": [], "totals": {},
        "memory": {"ledger_used": 8 * GiB, "runtime": 1 * GiB, "sessions": []},
        "process": {"cpu_s": 2.0 * n, "rss": GiB, "ram": 2 * GiB},
        "system": {"ram_total": 32 * GiB, "ram_available": 16 * GiB, "cpus": 8, "cpu_s": 1000 + 2.0 * n,
                   "disk_read_bytes": 5_000_000_000 + 30_000_000 * n, "disk_written_bytes": 10_000_000 * n},
        "device": device if gpu else None,
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        with lock:
            state["paths"].append(self.path)
        body = json.dumps(telemetry()).encode() if self.path.startswith("/v1/telemetry") else b"{}"
        self.send_response(200 if self.path.startswith("/v1/telemetry") else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def frame(url, cols):
    env = dict(os.environ, COLUMNS=str(cols))
    r = subprocess.run([exe, "monitor", url, "--once", "--interval", "0.1", "--for", "0.1"], env=env,
                       capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
    out = r.stdout.decode("utf-8")
    assert r.returncode == 0, (cols, r.returncode, r.stderr.decode("utf-8", "replace"))
    assert "\x1b" not in out, "a pipe gets plain text"
    lines = out.splitlines()
    wide = [line for line in lines if len(line) > cols]
    assert not wide, (cols, wide)
    return out, lines


def tops(lines):
    """Each row of tiles' top line: where each tile starts, and its title line."""
    return [([m.start() for m in re.finditer("┌", line)], line) for line in lines if line.startswith("┌─")]


def tile(lines, title):
    """The tile titled `title`: its top line's piece and the three lines under it, each cut to the tile's columns."""
    for i, line in enumerate(lines):
        m = re.search(r"┌─ " + re.escape(title) + r" [^┐]*┐", line)
        if m:
            return [m.group(0)] + [lines[i + k][m.start():m.end()] for k in (1, 2, 3)]
    raise AssertionError(f"no tile {title!r}:\n" + "\n".join(lines))


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_address[1]}"
try:
    for cols, per_row in ((170, 6), (120, 3), (80, 3), (60, 2)):
        out, lines = frame(url, cols)
        rows = tops(lines)
        # The model's tiles first (three, or two then one), then the machine's six.
        assert [len(starts) for starts, _ in rows] == ([3, 6] if per_row == 6 else [3, 3, 3] if per_row == 3
                                                       else [2, 1, 2, 2, 2]), (cols, [r[1] for r in rows])
        if per_row == 6:  # each of the model's tiles over two of the machine's
            assert set(rows[0][0]) <= set(rows[1][0]), rows
        cpu, ram, disk = tile(lines, "CPU"), tile(lines, "RAM"), tile(lines, "Disk")
        link, gpu, vram = tile(lines, "PCIe gen 5 x16"), tile(lines, "GPU RTX 5090"), tile(lines, "VRAM")
        assert "100%" in cpu[0] and "25 %" in cpu[1] and "FLYX 2.0 / 8 cores" in cpu[2], cpu
        assert cpu[3][2:-2].rstrip().endswith("▂"), cpu  # 25 of 100, the one sample with a figure
        assert "32.0 GiB" in ram[0] and "16.0 GiB" in ram[1] and "FLYX 2.0 GiB · 50%" in ram[2], ram
        # 2 of 32 GiB flyx's, 14 others', the rest free (cells rounded half up).
        bar, cells = ram[3][2:-2], lambda f: math.floor(f * (len(ram[3]) - 4) + 0.5)
        assert (bar.count("█"), bar.count("▒")) == (cells(1 / 16), cells(1 / 2) - cells(1 / 16)), ram
        assert "50 MB/s" in disk[0] and "40 MB/s" in disk[1], disk
        assert re.search(r"read 30 · write 10( MB/s)? ", disk[2]), disk
        assert "8.0 GB/s" in link[1] and "H2D 6.0 · D2H 2.0" in link[2], link
        assert "61 %" in gpu[1] and "72 °C · 120 / 450 W" in gpu[2], gpu
        assert ("power cap" in gpu[2]) == (len(gpu[0]) >= 35), gpu  # the clocks' limit where the line has room
        assert "32.0 GiB" in vram[0] and "12.0 GiB" in vram[1] and "FLYX 9.0 · others 3.0" in vram[2], vram
        assert "System RAM" not in out  # the RAM tile has it
    assert all("pcie=1" in p for p in state["paths"]), state["paths"]  # the link's traffic, asked for

    # No device figures: the machine's CPU, RAM and disks only, three to a row however wide.
    state["gpu"] = False
    for cols in (170, 80):
        out, lines = frame(url, cols)
        assert [len(starts) for starts, _ in tops(lines)] == [3, 3], (cols, out)
        for title in ("CPU", "RAM", "Disk"):
            tile(lines, title)
        assert not re.search(r"┌─ (PCIe|GPU|VRAM)", out), out

    # A model loaded: its line names the load's objective where the line has room for it whole, and keeps its uptime
    # whole where it has not (COLUMNS 120, --once's default).
    state["loaded"] = True
    out, lines = frame(url, 170)
    assert "context 262,144 · workload batch, first output weight 2.5 · up " in lines[1], out
    out, lines = frame(url, 120)
    assert re.fullmatch(r"NVIDIA GeForce RTX 5090 · cuda · mtp \(nvfp4\) up to 7 drafts · qwen35 chat · context 262,144"
                        r" · up (\d+\.\d s|\d+m\d+s) *", lines[1]), out
finally:
    server.shutdown()
print("monitor_frame: ok")
