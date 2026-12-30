# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Exercise fixture reuse without importing torch or touching a user's cache."""

import hashlib
import json
import os
import shutil
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import fixture_cache


class FixtureCacheTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = self.root / "cache"
        self.enterContext(patch.dict(os.environ, FLYX_FIXTURE_CACHE=str(self.cache), FLYX_FIXTURE_SHARE=""))
        self.generated = []

    def build(self, name, digest="a" * 64):
        out = self.root / name

        def generate(folder):
            self.generated.append(digest)
            (folder / "tiny.flyx").write_bytes(digest.encode())
            # make_gguf also reads intermediate files outside make_tiny's required list.
            (folder / "hf_target").mkdir()
            (folder / "hf_target/config.json").write_bytes(b"{}")

        fixture_cache.ensure(out, "core", lambda _: digest, ("tiny.flyx",), generate)
        self.assertEqual(json.loads((out / ".inputs-core").read_text())["digest"], digest)
        self.assertEqual((out / "tiny.flyx").read_bytes(), digest.encode())
        self.assertEqual((out / "hf_target/config.json").read_bytes(), b"{}")
        return out

    def test_worktrees(self):
        first = self.root / "first"
        first.mkdir()
        (first / "extra.gguf").write_bytes(b"other generator")
        self.build("first")
        (first / "tiny.flyx").write_bytes(b"edited")
        second = self.build("second")
        self.assertFalse((second / "extra.gguf").exists())
        self.assertEqual((first / "tiny.flyx").read_bytes(), b"edited")
        self.build("first", "b" * 64)
        self.assertEqual((first / "extra.gguf").read_bytes(), b"other generator")
        self.assertEqual(self.generated, ["a" * 64, "b" * 64])

    def test_corrupt_cache(self):
        self.build("first")
        next(self.cache.rglob("*.zip")).write_bytes(b"partial")
        self.build("second")
        self.build("third")
        self.assertEqual(len(self.generated), 2)

    def test_partial_install(self):
        out = self.build("first")
        (out / "hf_target/config.json").unlink()
        self.build("first")
        (out / "tiny.flyx").write_bytes(b"x" * 64)
        self.build("first")
        (out / ".inputs-core").write_bytes(b"\xff")
        self.build("first")
        self.assertEqual(len(self.generated), 1)

    def test_bad_zip_member(self):
        self.build("first")
        pack = next(self.cache.rglob("*.zip"))
        data = pack.read_bytes().replace(b"{}", b"xx", 1)
        pack.unlink()
        # The outer checksum matches, but a member fails its CRC check during extraction.
        checksum = hashlib.sha256(data).hexdigest()
        pack.with_name(f"{pack.stem.rsplit('-', 1)[0]}-{checksum}.zip").write_bytes(data)
        self.build("second")
        self.assertEqual(len(self.generated), 2)

    def test_inputs_changed_while_restoring(self):
        self.build("first")
        out = self.root / "second"
        digests = iter(("a" * 64, "b" * 64))
        with self.assertRaisesRegex(RuntimeError, "inputs changed"):
            fixture_cache.ensure(out, "core", lambda _: next(digests), ("tiny.flyx",), self.fail)
        self.assertFalse((out / ".inputs-core").exists())

    def test_unavailable_cache(self):
        self.cache.write_bytes(b"not a directory")
        self.build("first")
        self.assertEqual(self.cache.read_bytes(), b"not a directory")

    def test_eviction(self):
        self.build("first")
        pack = next(self.cache.rglob("*.zip"))
        unrelated = pack.with_name("unrelated.zip")
        unrelated.write_bytes(b"keep")
        with patch.object(fixture_cache, "MAX_CACHE", pack.stat().st_size):
            self.build("second", "b" * 64)
            self.build("third", "b" * 64)
        self.assertFalse(pack.exists())
        self.assertEqual(unrelated.read_bytes(), b"keep")
        self.assertEqual(len(self.generated), 2)

    def test_failed_generation(self):
        def fail(folder):
            (folder / "tiny.flyx").write_bytes(b"partial")
            raise RuntimeError("interrupted")

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            fixture_cache.ensure(self.root / "first", "core", lambda _: "a" * 64, ("tiny.flyx",), fail)
        self.assertFalse((self.root / "first/.inputs-core").exists())
        self.build("second")
        self.assertEqual(len(self.generated), 1)

    def test_shared_volume(self):
        volume = self.root / "volume"
        volume.mkdir()
        os.environ["FLYX_FIXTURE_SHARE"] = str(volume)
        self.build("first")
        pack = next(volume.rglob("*.zip"))
        os.environ["FLYX_FIXTURE_CACHE"] = str(self.root / "other-cache")
        self.build("second")
        blocked = self.root / "blocked"
        blocked.write_bytes(b"not a directory")
        with patch.dict(os.environ, FLYX_FIXTURE_CACHE=str(blocked)):
            self.build("another")
        pack.write_bytes(b"partial")
        self.build("third")  # The second machine now has a local copy.
        self.assertEqual(len(self.generated), 1)
        os.environ["FLYX_FIXTURE_CACHE"] = str(self.root / "fresh-cache")
        self.build("fourth")
        self.assertEqual(len(self.generated), 2)

    def test_failed_publish(self):
        def fail(src, dst):
            dst.write_bytes(b"partial")
            raise OSError("disk full")

        with patch.object(shutil, "copyfile", fail):
            self.build("first")
        self.assertFalse(list(self.cache.rglob("*.zip")))
        self.build("first")
        self.assertEqual(len(self.generated), 1)

    def test_oversized_snapshot(self):
        # Even the ZIP headers count against the budget. The private files must still work.
        with patch.object(fixture_cache, "MAX_CACHE", 128):
            self.build("first")
            self.build("first")
        self.assertFalse(list(self.cache.rglob("*.zip")))
        self.assertEqual(len(self.generated), 1)

    def test_concurrent_eviction(self):
        # Two different input sets, each too large to keep alongside the other.
        copied = threading.Barrier(2, timeout=10)
        copy = shutil.copyfile

        def together(src, dst):
            copy(src, dst)
            copied.wait()

        with patch.object(fixture_cache, "MAX_CACHE", 512), patch.object(shutil, "copyfile", together):
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(self.build, ("first", "second"), ("a" * 64, "b" * 64)))
        pack, = self.cache.rglob("*.zip")
        self.build("third", pack.name[:64])
        self.assertEqual(len(self.generated), 2)

    def test_unavailable_share(self):
        volume = self.root / "volume"
        os.environ["FLYX_FIXTURE_SHARE"] = str(volume)
        is_dir = Path.is_dir

        def unavailable(path):
            if path == volume:
                raise OSError("mount unavailable")
            return is_dir(path)

        with patch.object(Path, "is_dir", unavailable):
            self.build("first")
            self.build("second")
        self.assertFalse(volume.exists())
        self.assertEqual(len(self.generated), 1)

    def test_disabled(self):
        os.environ["FLYX_FIXTURE_CACHE"] = "off"
        os.environ["FLYX_FIXTURE_SHARE"] = str(self.root)
        self.build("first")
        self.build("first")
        self.build("second")
        self.assertEqual(len(self.generated), 2)
        self.assertFalse(list(self.root.rglob("*.zip")))

    def test_concurrent_miss(self):
        start = threading.Barrier(2)

        def worker(name):
            start.wait()
            self.build(name)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(worker, ("first", "second")))
        self.assertEqual(len(self.generated), 1)


if __name__ == "__main__":
    unittest.main()
