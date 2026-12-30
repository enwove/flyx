# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Reuse generated test inputs across build trees and, optionally, a trusted shared directory."""
from contextlib import ExitStack, suppress
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import sys
import sysconfig
import tempfile
import time
import zipfile

from filelock import FileLock


ROOT = Path(__file__).resolve().parents[2]
MAX_CACHE = 1 << 30
PACK = re.compile(r"([0-9a-f]{64})-(\d+)-([0-9a-f]{64})\.zip")


def inputs_digest(script, packages, files=(), dirs=(), *, assets=None):
    """Fingerprint sources by repository path and contents, and generated inputs by build-relative name."""
    paths = {Path(script).resolve(), *(Path(p).resolve() for p in files)}
    for directory in dirs:
        for at, subdirs, names in os.walk(directory):
            if "__pycache__" in subdirs:
                subdirs.remove("__pycache__")
            paths.update(Path(at).resolve() / n for n in names)
    h = hashlib.sha256()

    def add(path, name):
        h.update(name.encode() + b"\0")
        h.update(bytes.fromhex(_checksum(path)))

    for path in sorted(paths):
        add(path, path.relative_to(ROOT).as_posix())
    if assets is not None:
        root, names = assets
        for name in sorted(names):
            add(root / name, "assets/" + Path(name).as_posix())
    for pkg in packages:
        h.update(f"{pkg} {metadata.version(pkg)}\0".encode())
    return h.hexdigest()


def _warn(exc):
    print(f"fixture cache: {exc}", file=sys.stderr)


def _cache_path(path):
    # A pack's two SHA-256 digests can take an ordinary Windows cache path past MAX_PATH.
    if os.name != "nt":
        return path
    full = os.path.abspath(path)
    if full.startswith(("\\\\?\\", "\\\\.\\")):
        return Path(full)
    return Path("\\\\?\\UNC\\" + full[2:] if full.startswith("\\\\") else "\\\\?\\" + full)


def _stores(stack, group, digest):
    # GitHub runners already restore the build's fixtures through actions/cache.
    override = os.environ.get("FLYX_FIXTURE_CACHE")
    if override == "off" or (override is None and os.environ.get("GITHUB_ACTIONS")):
        return

    suffix = Path(group) / sysconfig.get_platform()
    mount = os.environ.get("FLYX_FIXTURE_SHARE")
    share = _cache_path(Path(mount)) if mount else None
    try:
        base = os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME")
        default = Path(base) if base else Path.home() / ".cache"
        root = Path(override).expanduser() if override else default / "flyx" / "fixtures"
        root = _cache_path(root)
        if share and root.resolve().is_relative_to(share.absolute()):
            raise ValueError("keep the local cache and its locks off shared storage")
        folder = root / suffix
        folder.mkdir(parents=True, exist_ok=True)
        # Allow one producer the full cold-start timeout of the longest fixture.
        stack.enter_context(FileLock(folder / (digest + ".lock"), timeout=3600))
    except (OSError, ValueError) as exc:
        _warn(exc)
    else:
        yield folder, True

    # A local hit need not contact a slow or unavailable mount.
    if share:
        try:
            if not share.is_dir():
                raise OSError(f"shared directory unavailable: {share}")
        except OSError as exc:
            _warn(exc)
        else:
            yield share / suffix, False


def _checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _current(stamp, digest, required):
    try:
        info = json.loads(stamp.read_text(encoding="utf-8"))
        files = info["files"]
        return (info["digest"] == digest and set(required).issubset(files) and
                all(_checksum(stamp.parent / name) == sha for name, sha in files.items()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def _unpack(path, stage, digest, required, checksum):
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != checksum:
            raise ValueError(f"incomplete or damaged {path}")
        src.seek(0)
        with zipfile.ZipFile(src) as z:
            if z.comment != digest.encode() or not set(required).issubset(z.namelist()):
                raise ValueError(f"wrong inputs or missing outputs in {path}")
            if sum(e.file_size for e in z.infolist()) > MAX_CACHE:
                raise ValueError(f"oversized contents in {path}")
            for entry in z.infolist():
                if entry.compress_type != zipfile.ZIP_STORED or not re.fullmatch(
                        r"[\w-][\w.-]*(/[\w-][\w.-]*)*", entry.filename):
                    raise ValueError(f"unexpected entry in {path}")
            z.extractall(stage)


def _restore(folder, stage, digest, required, download):
    try:
        paths = sorted(folder.glob(f"{digest}-*.zip"), reverse=True)
    except OSError as exc:
        _warn(exc)
        return None
    for path in paths:
        match = PACK.fullmatch(path.name)
        if not match:
            continue
        try:
            if path.is_symlink():
                continue
            # Read a remote object once, sequentially. Verify and unpack the same local bytes.
            if path.stat().st_size > MAX_CACHE:
                raise ValueError(f"oversized archive {path}")
            if download is not None:
                with path.open("rb") as src, download.open("wb") as dst:
                    while block := src.read(1 << 20):
                        if dst.tell() + len(block) > MAX_CACHE:
                            raise ValueError(f"oversized archive {path}")
                        dst.write(block)
            _unpack(download or path, stage, digest, required, match[3])
            print(f"fixture cache: restored {path}")
            return path
        except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
            _warn(exc)
            if download is not None:
                with suppress(OSError):
                    download.unlink(missing_ok=True)
            if stage.exists():
                shutil.rmtree(stage)
    return None


def _pack(stage, files, digest, archive):
    if sum((stage / name).stat().st_size for name in files) > MAX_CACHE:
        raise ValueError("fixture exceeds the cache entry limit")
    with zipfile.ZipFile(archive, "w") as z:
        z.comment = digest.encode()
        for name in files:
            z.write(stage / name, name)
    if archive.stat().st_size > MAX_CACHE:
        raise ValueError("fixture exceeds the cache entry limit")


def _publish(folder, digest, archive, checksum):
    # Use immutable, independently verifiable objects. No shared locks or atomic renames on network storage.
    try:
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{digest}-{time.time_ns()}-{checksum}.zip"
        try:
            shutil.copyfile(archive, target)
        except OSError:
            with suppress(OSError):
                target.unlink(missing_ok=True)
            raise
        print(f"fixture cache: saved {target}")
        # Give concurrent writers the same eviction order, even when timestamps tie.
        entries = [p for p in folder.glob("*.zip") if PACK.fullmatch(p.name) and not p.is_symlink()]
        used = 0
        for path in sorted(entries, key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True):
            used += path.stat().st_size
            if used > MAX_CACHE:
                path.unlink(missing_ok=True)
    except OSError as exc:
        _warn(exc)


def ensure(out, group, made_from, required, generate):
    """Keep each build's files private. Install only the files produced by this group."""
    _ensure(out, group, made_from, required, generate, made_from())


def ensure_groups(out, groups):
    """Fingerprint all imported generators before the first one starts any expensive work."""
    pending = [(name, made_from, required, generate, made_from()) for name, made_from, required, generate in groups]
    for entry in pending:
        _ensure(out, *entry)


def _ensure(out, group, made_from, required, generate, digest):
    def check_inputs():
        # A checkout can change while preparing an earlier group or waiting for a cache producer.
        if made_from() != digest:
            raise RuntimeError(f"{group} inputs changed while preparing fixtures. Run the test again.")

    stamp = out / (".inputs-" + group)
    if _current(stamp, digest, required):
        check_inputs()
        print(f"{group} assets up to date")
        return

    out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "assets"
        publish = []
        archive = Path(tmp) / "snapshot.zip"
        for folder, local in _stores(stack, group, digest):
            path = _restore(folder, stage, digest, required, None if local else archive)
            if path:
                if local:
                    with suppress(OSError):
                        os.utime(path)
                break
            publish.append(folder)
        else:
            stage.mkdir()
            generate(stage)
            path = None
        files = {p.relative_to(stage).as_posix(): _checksum(p) for p in stage.rglob("*") if p.is_file()}
        if not set(required).issubset(files):
            raise RuntimeError(f"missing generated {group} fixtures")
        check_inputs()

        if publish:
            try:
                if path is None:
                    _pack(stage, files, digest, archive)
                checksum = _checksum(archive)
                for folder in publish:
                    _publish(folder, digest, archive, checksum)
            except (OSError, ValueError) as exc:
                _warn(exc)

        stamp.unlink(missing_ok=True)
        output_root = out.resolve()
        for name in files:
            dest = out / name
            if not dest.parent.resolve().is_relative_to(output_root):
                raise ValueError(f"fixture path leaves the build directory: {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            (stage / name).replace(dest)
        stamp.write_text(json.dumps({"digest": digest, "files": files}), encoding="utf-8")
