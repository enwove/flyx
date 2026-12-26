# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""End-to-end HTTP server tests for `flyx serve --exit-on-device-failure` on pure CPU via libflyx-test-fault.

Verifies:
1. `flyx serve --help` documents `--exit-on-device-failure` and exits 0.
2. Default (without `--exit-on-device-failure`): server stays alive after fatal device failure, returning HTTP 503
   on inference routes and `/health` (and reporting `health.status == "error"` in `/v1/telemetry`).
3. With `--exit-on-device-failure` + fatal device fault (non-streaming + queued concurrent request): BOTH the
   triggering request and the queued request receive complete HTTP 503 JSON error responses with the latched device
   failure message, the server logs `--exit-on-device-failure`, and exits cleanly with non-zero status (1).
4. With `--exit-on-device-failure` + fatal device fault (streaming `stream: true`): client receives a complete SSE
   error frame + `data: [DONE]` without a truncated stream or reset, and the server exits cleanly with status 1.
5. With `--exit-on-device-failure` + OOM recovery vs persistent OOM circuit breaker: a single transient OOM returns
   503 while keeping the server alive (`/health` stays 200); a second consecutive OOM trips the circuit breaker,
   delivers the complete HTTP 503 JSON response, logs `--exit-on-device-failure`, and exits cleanly with status 1.
6. With `--exit-on-device-failure` + model unload/reload (`POST /v1/unload` + `POST /v1/load`): unloading and
   reloading do NOT trigger an exit, and a subsequent device failure on the reloaded model DOES exit with status 1.
7. On POSIX, normal SIGTERM shutdown with `--exit-on-device-failure` enabled still exits cleanly with status 0.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import URLError
from urllib.request import urlopen

from local_server import Client, server_env, wait_load, wait_telemetry

_LISTENING = re.compile(rb"listening on http://[^\s,]+, the dashboard at (http://[^\s/]+)/")
_DEVICE_FAULT = "the GPU's CUDA context failed (test); restart flyx"


class RunningServer:
    """Starts `flyx serve` with libflyx-test-fault and captures stderr lines in real time."""

    def __init__(self, exe: Path, model: Path, tmp: Path, trigger: Path, *,
                 extra_options=(), release: Path | None = None, delay_ms: int = 0):
        opts = [f"trigger={trigger}"]
        if release is not None:
            opts.append(f"release={release}")
        if delay_ms > 0:
            opts.append(f"delay_ms={delay_ms}")
        backend_opt = ",".join(opts)
        env = server_env(tmp, exe)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [
            str(exe), "serve", str(model),
            "--backend", "test-fault",
            "--backend-opt", backend_opt,
            "--ctx", "128",
            "--no-spec",
            "--port", "0",
            "--no-monitor",
            "--no-browser",
            *extra_options,
        ]
        self.proc = subprocess.Popen(cmd, cwd=tmp, env=env, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
        self._lines: list[bytes] = []
        self._origin: list[str] = []
        self._listening = threading.Event()
        self._reader = threading.Thread(target=self._read_stderr, daemon=True)
        self._reader.start()
        self.url = self._wait_ready()

    def _read_stderr(self):
        assert self.proc.stderr is not None
        for line in iter(self.proc.stderr.readline, b""):
            self._lines.append(line)
            if not self._origin and (m := _LISTENING.search(line)):
                self._origin.append(m[1].decode())
                self._listening.set()
        self._listening.set()

    def _wait_ready(self) -> str:
        self._listening.wait(30)
        if not self._origin:
            self.close()
            raise RuntimeError(f"server did not start listening (exit {self.proc.poll()}):\n{self.stderr_text()}")
        url = self._origin[0]
        deadline = time.monotonic() + 30
        while self.proc.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(url + "/health", timeout=2) as reply:
                    h = json.load(reply)
                if h.get("loaded"):
                    return url
            except (URLError, TimeoutError, OSError, http.client.HTTPException):
                pass
            time.sleep(0.05)
        self.close()
        raise RuntimeError(f"server did not load model (exit {self.proc.poll()}):\n{self.stderr_text()}")

    def wait_exit(self, timeout: float = 20.0) -> int:
        rc = self.proc.wait(timeout=timeout)
        self._reader.join(timeout=10.0)
        return rc

    def stderr_text(self) -> str:
        return b"".join(list(self._lines)).decode("utf-8", "replace")

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self._reader.join(timeout=10.0)


def _chat(cl: Client, text: str = "hello", *, stream: bool = False):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": 4, "temperature": 0, "stream": stream}
    if not stream:
        return cl.post("/v1/chat/completions", body)
    events = []
    with closing(cl.stream("/v1/chat/completions", body)) as s:
        for ev_name, data in s:
            events.append((ev_name, data))
    return events


def check_help(exe: Path, tmp: Path):
    env = server_env(tmp, exe)
    r = subprocess.run([str(exe), "serve", "--help"], env=env, capture_output=True, timeout=30,
                       stdin=subprocess.DEVNULL)
    out = r.stdout.decode("utf-8", "replace")
    assert r.returncode == 0 and "--exit-on-device-failure" in out, (r.returncode, out[:400], r.stderr)


def check_default_stays_alive(exe: Path, model: Path, tmp: Path):
    """Default (flag omitted): device failure returns 503 on inference + /health and keeps the server process alive."""
    trigger = tmp / "trigger_default"
    srv = RunningServer(exe, model, tmp / "default", trigger)
    try:
        cl = Client(srv.url)
        st, h = cl.get("/health")
        assert st == 200 and h["status"] == "ok", (st, h)
        st, r = _chat(cl, "warmup")
        assert st == 200, (st, r)

        trigger.write_text("device\n", encoding="utf-8")
        st, err = _chat(cl, "The quick brown fox jumps over the lazy dog")
        assert st == 503 and _DEVICE_FAULT in err["error"]["message"], (st, err)

        st, h = cl.get("/health")
        assert st == 503 and h["status"] == "error" and _DEVICE_FAULT in h["error"], (st, h)
        st, t = cl.get("/v1/telemetry?recent=0")
        assert st == 200 and t["health"]["status"] == "error" and _DEVICE_FAULT in t["health"]["error"], (st, t.get("health"))

        st, err2 = _chat(cl, "after latch")
        assert st == 503 and _DEVICE_FAULT in err2["error"]["message"], (st, err2)

        time.sleep(0.4)
        assert srv.proc.poll() is None, f"server exited unexpectedly without flag (rc={srv.proc.poll()})"
    finally:
        srv.close()


def check_exit_on_device_fault_and_queued(exe: Path, model: Path, tmp: Path):
    """With --exit-on-device-failure: triggering + queued requests both get complete 503 JSON, then server exits 1."""
    trigger = tmp / "trigger_exit_dev"
    release = tmp / "release_exit_dev"
    srv = RunningServer(
        exe, model, tmp / "exit_dev", trigger,
        extra_options=["--exit-on-device-failure", "--sessions", "1"],
        release=release,
    )
    try:
        cl = Client(srv.url)
        st, r = _chat(cl, "warmup")
        assert st == 200, (st, r)

        trigger.write_text("device\n", encoding="utf-8")
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                f1 = pool.submit(_chat, Client(srv.url), "The quick brown fox jumps over the lazy dog")
                t_run = wait_telemetry(cl, lambda t: isinstance(t, dict) and t.get("state", {}).get("running") == 1, 10)
                assert isinstance(t_run, dict) and t_run.get("state", {}).get("running") == 1, t_run
                f2 = pool.submit(_chat, Client(srv.url), "Another queued prompt waiting behind the failing request")
                t_q = wait_telemetry(
                    cl,
                    lambda t: (isinstance(t, dict)
                               and t.get("state", {}).get("running") == 1
                               and t.get("state", {}).get("queued") == 1),
                    10,
                )
                assert (isinstance(t_q, dict)
                        and t_q.get("state", {}).get("running") == 1
                        and t_q.get("state", {}).get("queued") == 1), t_q
            finally:
                release.write_text("go\n", encoding="utf-8")
            st1, r1 = f1.result(timeout=20)
            st2, r2 = f2.result(timeout=20)

        assert st1 == 503 and _DEVICE_FAULT in r1["error"]["message"], (st1, r1)
        assert st2 == 503 and _DEVICE_FAULT in r2["error"]["message"], (st2, r2)
        assert "changing models" not in r2["error"]["message"], (st2, r2)

        rc = srv.wait_exit(timeout=20)
        log = srv.stderr_text()
        assert rc == 1, f"expected exit code 1, got {rc}:\n{log}"
        exit_lines = [line for line in log.splitlines() if "exiting due to --exit-on-device-failure" in line]
        assert len(exit_lines) == 1 and _DEVICE_FAULT in exit_lines[0], f"unexpected exit log lines: {exit_lines}\n{log}"
    finally:
        srv.close()


def check_exit_on_device_fault_streaming(exe: Path, model: Path, tmp: Path):
    """With --exit-on-device-failure: a streaming request receives its complete SSE error + [DONE] before exit."""
    trigger = tmp / "trigger_exit_stream"
    srv = RunningServer(
        exe, model, tmp / "exit_stream", trigger,
        extra_options=["--exit-on-device-failure"],
        delay_ms=100,
    )
    try:
        cl = Client(srv.url)
        st, r = _chat(cl, "warmup")
        assert st == 200, (st, r)

        trigger.write_text("device\n", encoding="utf-8")
        events = _chat(cl, "stream fault", stream=True)
        assert events and events[0][0] != "http_error", f"expected in-stream SSE error, got {events}"
        assert events[-1][1] == "[DONE]", f"stream truncated before [DONE]: {events}"
        err_events = [d for _, d in events if isinstance(d, dict) and "error" in d]
        assert err_events and _DEVICE_FAULT in err_events[0]["error"]["message"], events

        rc = srv.wait_exit(timeout=20)
        log = srv.stderr_text()
        assert rc == 1, f"expected exit code 1, got {rc}:\n{log}"
        assert "exiting due to --exit-on-device-failure" in log and _DEVICE_FAULT in log, log
    finally:
        srv.close()


def check_exit_on_persistent_oom(exe: Path, model: Path, tmp: Path):
    """Transient OOM keeps server alive; second consecutive OOM trips circuit breaker, returns 503, and exits 1."""
    trigger = tmp / "trigger_exit_oom"
    srv = RunningServer(exe, model, tmp / "exit_oom", trigger, extra_options=["--exit-on-device-failure"])
    try:
        cl = Client(srv.url)
        st, r = _chat(cl, "warmup")
        assert st == 200, (st, r)

        trigger.write_text("oom\n", encoding="utf-8")
        # 1st OOM: reclaimed, 503 returned, server stays alive and /health stays 200.
        st1, r1 = _chat(cl, "transient oom")
        assert st1 == 503 and "out of memory" in r1["error"]["message"], (st1, r1)
        time.sleep(0.2)
        assert srv.proc.poll() is None, f"server exited on first transient OOM (rc={srv.proc.poll()})"
        st_h, h = cl.get("/health")
        assert st_h == 200 and h["status"] == "ok", (st_h, h)

        # 2nd consecutive OOM on a reused HTTP/1.1 keep-alive connection: latches persistent out-of-memory,
        # returns full 503 JSON with Connection: close, then exits 1.
        with closing(cl._conn()) as conn:
            conn.request("GET", "/health", headers={"Connection": "keep-alive"})
            with conn.getresponse() as h_reply:
                assert h_reply.status == 200 and json.loads(h_reply.read())["status"] == "ok"
            body = json.dumps({
                "messages": [{"role": "user", "content": "persistent oom on keep-alive"}],
                "max_tokens": 4,
                "temperature": 0,
            })
            conn.request("POST", "/v1/chat/completions", body, {**cl._headers(), "Connection": "keep-alive"})
            with conn.getresponse() as r2_reply:
                st2 = r2_reply.status
                conn_hdr = (r2_reply.getheader("Connection") or "").lower()
                keep_alive_hdr = r2_reply.getheader("Keep-Alive")
                r2 = json.loads(r2_reply.read())
        assert (st2 == 503 and conn_hdr == "close" and keep_alive_hdr is None
                and "persistent out-of-memory" in r2["error"]["message"]), (
            st2, conn_hdr, keep_alive_hdr, r2)

        rc = srv.wait_exit(timeout=20)
        log = srv.stderr_text()
        assert rc == 1, f"expected exit code 1, got {rc}:\n{log}"
        assert "exiting due to --exit-on-device-failure" in log and "persistent out-of-memory" in log, log
    finally:
        srv.close()


def check_model_reload_and_clean_stop(exe: Path, model: Path, tmp: Path):
    """POST /v1/unload + POST /v1/load do not falsely trigger exit, and a fault on the reloaded model exits 1."""
    trigger = tmp / "trigger_reload"
    srv = RunningServer(exe, model, tmp / "reload", trigger, extra_options=["--exit-on-device-failure"])
    try:
        cl = Client(srv.url)
        st, _ = cl.post("/v1/unload", {})
        assert st == 200, st
        time.sleep(0.2)
        assert srv.proc.poll() is None, "server exited on /v1/unload"

        st, load_res = cl.post("/v1/load", {"model": str(model), "speculative": False})
        assert st == 202, (st, load_res)
        state = wait_load(cl, 30)
        assert state.get("state") == "ready", state
        st, r = _chat(cl, "after reload")
        assert st == 200, (st, r)

        # Fault on the newly loaded model still triggers clean exit 1.
        trigger.write_text("device\n", encoding="utf-8")
        st, err = _chat(cl, "fault after reload")
        assert st == 503 and _DEVICE_FAULT in err["error"]["message"], (st, err)
        rc = srv.wait_exit(timeout=20)
        log = srv.stderr_text()
        assert rc == 1 and "exiting due to --exit-on-device-failure" in log, (rc, log)
    finally:
        srv.close()

    # On POSIX, SIGTERM on a healthy server with --exit-on-device-failure still exits 0 (normal shutdown).
    if os.name != "nt":
        trigger2 = tmp / "trigger_sigterm"
        srv2 = RunningServer(exe, model, tmp / "sigterm", trigger2, extra_options=["--exit-on-device-failure"])
        try:
            cl = Client(srv2.url)
            st, r = _chat(cl, "healthy before sigterm")
            assert st == 200, (st, r)
            srv2.proc.send_signal(signal.SIGTERM)
            rc = srv2.wait_exit(timeout=20)
            log = srv2.stderr_text()
            assert rc == 0 and "exiting due to --exit-on-device-failure" not in log, (rc, log)
        finally:
            srv2.close()


def main():
    exe, model = (Path(arg).resolve() for arg in sys.argv[1:])
    with tempfile.TemporaryDirectory(prefix="flyx-exit-on-dev-fail-") as raw:
        tmp = Path(raw)
        for sub in ("help", "default", "exit_dev", "exit_stream", "exit_oom", "reload", "sigterm"):
            (tmp / sub).mkdir(exist_ok=True)
        check_help(exe, tmp / "help")
        check_default_stays_alive(exe, model, tmp)
        check_exit_on_device_fault_and_queued(exe, model, tmp)
        check_exit_on_device_fault_streaming(exe, model, tmp)
        check_exit_on_persistent_oom(exe, model, tmp)
        check_model_reload_and_clean_stop(exe, model, tmp)
    print("exit_on_device_failure: ok")


if __name__ == "__main__":
    main()
