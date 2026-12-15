# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Stage the ctypes wheel from the same install tree as the release archive."""
from pathlib import Path
from shutil import copy2, copytree
from string import Template
import sys


def stage(package, wheel, version):
    lib = package / "lib"
    if (lib / "flyx.dll").is_file():
        system, library, suffix = "Microsoft :: Windows", "flyx.dll", "dll"
    else:
        system, library, suffix = "POSIX :: Linux", "libflyx.so", "so"
    native = wheel / "flyx" / "_lib"
    backends = list((lib / "flyx").glob(f"*.{suffix}"))
    if not backends:
        raise FileNotFoundError(f"no backends in {lib / 'flyx'}")
    (native / "flyx").mkdir(parents=True)
    for source in (package / "python" / "flyx").glob("*.py"):
        copy2(source, wheel / "flyx")
    copy2(lib / library, native)
    for backend in backends:
        copy2(backend, native / "flyx")
    for name in ("LICENSE", "NOTICE", "README.md"):
        copy2(package / name, wheel)
    copytree(package / "third_party", wheel / "third_party")
    template = Template(Path(__file__).with_name("pyproject.toml.in").read_text(encoding="utf-8"))
    (wheel / "pyproject.toml").write_text(template.substitute(version=version, system=system, suffix=suffix),
                                          encoding="utf-8")


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
