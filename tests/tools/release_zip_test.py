# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Check the Windows release ZIP with independent readers: Python's zipfile, the Expand-Archive of each PowerShell
given (Windows PowerShell and PowerShell 7, whichever are installed), Explorer's ZIP folder on Windows, and Info-ZIP
when installed."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

PAYLOAD = b"backend fixture\x00"
# No progress display: Windows PowerShell's, drawn at each step of Expand-Archive, made expanding this ZIP take 43 s
# instead of 0.3 s on a 4-CPU CI runner beside 4 busy processes, and 202 s beside 8 (ctest runs it beside 7 others).
QUIET = "$ProgressPreference = 'SilentlyContinue'; "
EXPAND = "Expand-Archive -LiteralPath release.zip -DestinationPath {out} -ErrorAction Stop; "
# Explorer's ZIP folder (the shell's compressed-folder namespace, what copying out of a ZIP opened in Explorer uses).
# 1556 = no progress window (4), yes to all (16), no confirmation for new folders (512), no error dialogs (1024).
EXPLORER = ("$shell = New-Object -ComObject Shell.Application; $out = New-Item -ItemType Directory -Path {out}; "
            "$shell.NameSpace($out.FullName).CopyHere($shell.NameSpace((Resolve-Path release.zip).Path).Items(), 1556)")


def user_environment():
    """This environment without PSModulePath, so that each PowerShell builds its own module path, as in a window a user
    opens. Inherited, it leads with PowerShell 7's paths when PowerShell 7 started this process through another one
    (pwsh -> ctest -> python on CI; PowerShell 7 drops them only for a Windows PowerShell it starts itself, as
    about_PSModulePath says), and Windows PowerShell then takes PowerShell 7's Archive module, whose Expand-Archive
    (1.2.7 in 7.6) calls an ExtractToDirectory overload .NET Framework lacks: "Cannot find an overload ... and the
    argument count: 3"."""
    return {k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"}


def main(shells):
    script = Path(__file__).resolve().parents[2] / "packaging/create_release_zip.ps1"
    env = user_environment()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "release package"
        (root / "lib/flyx").mkdir(parents=True)
        (root / "lib/flyx/backend.dll").write_bytes(PAYLOAD)
        (root / "empty").mkdir()
        archive = Path(tmp) / "release.zip"

        def powershell(shell, *args):
            subprocess.run([shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", *args],
                           cwd=tmp, env=env, check=True)

        def unpacked(out):
            assert (Path(tmp) / out / "release package/lib/flyx/backend.dll").read_bytes() == PAYLOAD, out
            assert (Path(tmp) / out / "release package/empty").is_dir(), out

        powershell(shells[0], "-File", script, "-Package", root, "-Destination", archive)
        with zipfile.ZipFile(archive) as z:
            assert all("\\" not in name for name in z.namelist()), z.namelist()
            assert z.read("release package/lib/flyx/backend.dll") == PAYLOAD
            assert z.getinfo("release package/empty/").is_dir()
        for i, shell in enumerate(shells):
            command = QUIET + EXPAND.format(out=f"expanded{i}")
            explorer = sys.platform == "win32" and i == 0
            if explorer:
                command += EXPLORER.format(out="explorer")
            powershell(shell, "-Command", command)
            unpacked(f"expanded{i}")
            if explorer:
                unpacked("explorer")
        if unzip := shutil.which("unzip"):
            subprocess.run([unzip, "-q", archive, "-d", Path(tmp) / "out"], check=True)
            unpacked("out")


if __name__ == "__main__":
    main(sys.argv[1:])
