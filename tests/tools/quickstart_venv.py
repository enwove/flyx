# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Exercise quickstart setup, builds and test selection without a GPU, network access or an existing environment."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def stub(path, body):
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)


if __name__ == "__main__":
    source = Path(__file__).resolve().parents[2] / "tools/quickstart.sh"
    with tempfile.TemporaryDirectory(prefix="flyx-quickstart-") as tmp:
        root = Path(tmp)
        script = root / "checkout/tools/quickstart.sh"
        script.parent.mkdir(parents=True)
        shutil.copyfile(source, script)
        tools = root / "fake tools"
        tools.mkdir()
        stub(tools / "g++", "exit 0")
        stub(tools / "nvidia-smi", "echo 580.100")
        stub(tools / "nvcc", "echo fixture-compiler")
        stub(tools / "python3", "exit 91")  # neither case needs to create a new environment
        stub(tools / "curl", '[[ ${FAIL_FETCH:-} != 1 ]] || exit 37; echo fixture > "${!#}"')
        env = {**os.environ, "STEP": "deps", "PATH": str(tools) + os.pathsep + os.environ["PATH"],
               "MODELS": str(root / "models"), "CUDACXX": str(tools / "nvcc"), "TMPDIR": tmp,
               "REAL_PYTHON": sys.executable}

        def run(venv, expected, **extra):
            p = subprocess.run(["bash", script], env={**env, "VENV": str(venv), **extra},
                               capture_output=True, text=True, timeout=10)
            assert p.returncode == expected, (p.returncode, p.stdout, p.stderr)

        foreign = root / "ordinary folder"
        foreign.mkdir()
        (foreign / ".original").write_text("user data")
        run(foreign, 1)
        assert list(foreign.iterdir()) == [foreign / ".original"] and (foreign / ".original").read_text() == "user data"

        venv = root / "environment with spaces"
        (venv / "bin").mkdir(parents=True)
        (venv / "pyvenv.cfg").write_text("home = fixture")
        (venv / "bin/activate").write_text('export PATH="$VENV/bin:$PATH"\n')
        (venv / "get-pip.py").write_text("archived copy")
        # A program on stdin (quickstart's holds_pins) runs on this interpreter without its site packages, so that it
        # sees only the packages the fixture's site-packages holds.
        stub(venv / "bin/python", """
if [[ $1 == -m && $2 == pip && $3 == --version ]]; then [[ -e "$VENV/has-pip" ]]; exit; fi
if [[ $1 == -m && $2 == pip && $3 == install ]]; then echo "${*:4}" >> "$VENV/installs"; exit 0; fi
if [[ $1 == -m && $2 == ensurepip ]]; then exit 1; fi
if [[ $1 == - ]]; then PYTHONPATH="$VENV/lib/python3.12/site-packages" exec "$REAL_PYTHON" -S "$@"; fi
[[ $(cat -- "$1") == fixture ]] && touch "$VENV/has-pip"
""")
        run(venv, 37, FAIL_FETCH="1")
        assert not (venv / "has-pip").exists()
        assert (venv / "get-pip.py").read_text() == "archived copy"
        run(venv, 0)
        assert (venv / "has-pip").exists() and (venv / "get-pip.py").read_text() == "archived copy"

        # The venv's own compiler from PyPI: pip installs the pinned versions where one of them is missing or at
        # another version, and is not run where each is installed at its own.
        pins = re.findall(r'"([^"=]+)==([^"]+)"', re.search(r"CUDA_PINS=\((.*?)\)", source.read_text(), re.S)[1])
        assert pins, "tools/quickstart.sh's CUDA_PINS"
        site = venv / "lib/python3.12/site-packages"
        compiler = site / "nvidia/cu13/bin/nvcc"
        compiler.parent.mkdir(parents=True)
        (site / "nvidia/cu13/lib").mkdir()
        (site / "nvidia/cu13/lib/libcudart.so.13").write_text("")
        stub(compiler, "echo pypi-compiler")
        cuda_install = "-q " + " ".join(f"{name}=={version}" for name, version in pins)

        def installs_with(versions):
            for info in site.glob("*.dist-info"):
                shutil.rmtree(info)
            for name, version in versions:
                info = site / f"{name.replace('-', '_')}-{version}.dist-info"
                info.mkdir()
                (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
            (venv / "installs").unlink(missing_ok=True)
            run(venv, 0, CUDACXX=str(compiler))
            return (venv / "installs").read_text().splitlines()

        assert cuda_install not in installs_with(pins)
        assert (site / "nvidia/cu13/lib64").is_symlink() and (site / "nvidia/cu13/lib/libcudart.so").is_symlink()
        assert cuda_install in installs_with([(pins[0][0], "0")] + pins[1:])
        assert cuda_install in installs_with(pins[:-1])

        # A focused build and the full suite must use the same custom build directory, including spaces.
        stub(tools / "cmake", """
if [[ $1 == --preset && $2 == dev && $3 == -B && $4 == "$BUILD" ]]; then exit 0; fi
[[ $1 == --build && $2 == "$BUILD" && $CMAKE_BUILD_PARALLEL_LEVEL == 3 ]] || exit 2
printf '%s\\n' "$@" > "$VENV/build"
""")
        build = str(root / "build tree")
        for step, args in (("runtime", ["--target", "flyx-runtime"]), ("build", [])):
            run(venv, 0, STEP=step, BUILD=build, CMAKE_BUILD_PARALLEL_LEVEL="3")
            assert (venv / "build").read_text().splitlines() == ["--build", build, *args]

        # A real CTest can run the correct tests but put their history in the preset's directory.
        checkout = script.parents[1]
        (checkout / "tests").mkdir()
        for name in ("CMakePresets.json", "tests/gpu_resources.json"):
            shutil.copyfile(source.parents[1] / name, checkout / name)
        Path(build).mkdir()
        (Path(build) / "CTestTestfile.cmake").write_text(
            'add_test(private_tree "/bin/sh" "-c" "test x$CTEST_RESOURCE_GROUP_0_GPUS != x")\n'
            'set_tests_properties(private_tree PROPERTIES RESOURCE_GROUPS "gpus:1")\n')
        run(venv, 0, STEP="test", HOME=str(root), BUILD=build, CTEST_RESOURCE_GROUP_0_GPUS="")
        history = Path(build) / "Testing/Temporary"
        for name in ("LastTest.log", "CTestCostData.txt"):
            assert b"private_tree" in (history / name).read_bytes()
        assert not (root / "flyx-build/Testing").exists()
