# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The command line where it is asked something or cannot be followed: the version; the usage on stdout with status 0
when asked for; one line naming what is wrong (status 2) for an option it does not know; an error, never an abort, for
what a command cannot do, such as writing over a file it reads.

    usage.py FLYX_EXE TINY_MODEL
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

exe, model = (Path(arg).resolve() for arg in sys.argv[1:])
env = {k: v for k, v in os.environ.items() if not k.upper().startswith("FLYX_")}
env["FLYX_BACKEND_DIR"] = str(exe.parent)


def run(*args, extra_env=None):
    r = subprocess.run([exe, *args], env={**env, **(extra_env or {})}, capture_output=True, timeout=60,
                       stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


def expected_dev_git_hash(base_version):
    """Short git commit hash expected in non-release builds, or None outside git / on a clean release tag."""
    repo = Path(__file__).resolve().parents[3]
    if not (repo / ".git").exists():
        return None
    git = shutil.which("git")
    if not git:
        return None
    try:
        r = subprocess.run([git, "-C", str(repo), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=15)
        if r.returncode != 0:
            return None
        short_sha = r.stdout.strip()
        if not re.fullmatch(r"[0-9a-f]+", short_sha):
            return None
        tag = subprocess.run(
            [git, "-C", str(repo), "describe", "--tags", "--exact-match", "--match", f"v{base_version}", "HEAD"],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=15)
        status = subprocess.run(
            [git, "--no-optional-locks", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    on_release_tag = tag.returncode == 0 and tag.stdout.strip() == f"v{base_version}"
    clean = status.returncode == 0 and not status.stdout.strip()
    if on_release_tag and clean:
        return None
    return short_sha


versions = set()
for flag in ("--version", "-V", "version"):
    rc, out, err = run(flag)
    m = re.fullmatch(r"flyx (\d+\.\d+\.\d+)(?:\+[0-9a-f]+(?:-dirty)?)?\s*", out)
    assert rc == 0 and m and not err, (flag, rc, out, err)
    versions.add((m.group(1), out.strip().split(" ", 1)[1]))
assert len(versions) == 1, versions
base_version, printed = next(iter(versions))
want_sha = expected_dev_git_hash(base_version)
if want_sha is not None:
    assert printed.endswith(f"+{want_sha}") or printed.endswith(f"+{want_sha}-dirty"), (printed, want_sha)

for args, begins in [(("--help",), "usage: flyx {run|"), (("-h",), "usage: flyx {run|"), (("help",), "usage: flyx {run|"),
                     (("run", "--help"), "usage: flyx {run|"), (("run", model, "--help"), "usage: flyx {run|"),
                     (("serve", "--help"), "usage: flyx serve"), (("monitor", "--help"), "usage: flyx monitor")]:
    rc, out, err = run(*args)
    assert rc == 0 and out.startswith(begins) and not err, (args, rc, out[:80], err[:200])

for args, says in [(("run", model, "-p", "hello", "--frobnicate"), "unknown option --frobnicate"),
                   (("run", model, "-p", "hello", "-n"), "-n needs a value"),
                   (("run", model, "-p", "hello", "more", "words"), "unexpected argument 'words'"),
                   (("frobnicate", model), "unknown command 'frobnicate'"),
                   (("run",), "run needs a model"),
                   (("serve", model, "--frobnicate"), "unknown option --frobnicate"),
                   (("serve", model, "--port"), "--port needs a value"),
                   (("serve", model, "--ui"), "--ui needs a value"),
                   (("serve", model, "--ui", "bogus"), "--ui expects auto, native, or none"),
                   (("serve", model, "--ui", "web"), "--ui expects auto, native, or none"),
                   (("serve", model, "--host", "0.0.0.0:3456"), "(--host 0.0.0.0 --port 3456)"),
                   (("serve", model, "--host", "[::]:3456"), "(--host :: --port 3456)"),
                   (("run", model, "-p", "hello", "--workload", "bogus"),
                    "--workload takes auto, chat, agent or batch, not 'bogus'"),
                   (("serve", model, "--workload", "Chat"), "--workload takes auto, chat, agent or batch, not 'Chat'"),
                   (("bench", model, "--workload"), "--workload needs a value"),
                   (("run", model, "-p", "hello", "--first-output-weight", "-1"),
                    "--first-output-weight -1: takes a number from 0 to 1e6"),
                   (("serve", model, "--first-output-weight", "2000000"),
                    "--first-output-weight 2000000: takes a number from 0 to 1e6"),
                   (("bench", model, "--first-output-weight", "heavy"),
                    "--first-output-weight heavy: takes a number from 0 to 1e6")]:
    rc, out, err = run(*args)
    assert rc == 2 and says in err and not out, (args, rc, out[:80], err[:300])
    assert err.count("\n") <= 2, (args, err)  # what is wrong, not the usage it would be lost in

rc, out, err = run("--help")
assert rc == 0 and "--resource-plan-file" in out and not err, (rc, out[:200], err[:200])
assert "--workload W" in out and "--first-output-weight X" in out, out
rc, out, err = run("run", "--help")
assert rc == 0 and "--resource-plan-file" in out and not err, (rc, out[:200], err[:200])
rc, out, err = run("serve", "--help")
assert rc == 0 and "--ui MODE" in out and not err, (rc, out[:300], err[:200])
assert "--workload W" in out and "--first-output-weight X" in out, out
rc, out, err = run("bench", "--help")
assert rc == 0 and not err, (rc, out[:200], err[:200])
assert "--resource-plan-file" in out
# A flag bench does not have ends the run: a benchmark never runs with part of what it was asked for left out.
rc, out, err = run("bench", "missing.flyx", "--resource-plan-file", "missing.json", "--frobnicate", "1")
assert rc == 2 and not out and "unknown option --frobnicate" in err, (rc, err)


for cmd in ("run", "chat", "template", "serve"):
    for value in ("", "{", "{} trailing", "[]", '"text"', "1", "null", '{"enable_thinking":"false"}'):
        rc, out, err = run(cmd, model, "--chat-template-kwargs", value)
        assert rc == 2 and "--chat-template-kwargs" in err and not out, (cmd, value, rc, out, err)
        assert ("JSON object" if "enable_thinking" not in value else "true or false") in err, err

# The monitor reads plain HTTP: an https URL is told so (the client's library throws on one).
rc, out, err = run("monitor", "https://127.0.0.1:9", "--once")
assert rc == 1 and "only http:// URLs" in err, (rc, out, err)
# A context no prompt fits in: 0 tokens at most, not a negative figure.
rc, out, err = run("run", model, "--backend", "cpu_ref", "--ctx", "1", "-p", "hello", "-n", "1")
assert rc == 1 and "at most 0 in a context of 1" in err, (rc, out, err)

# A file a command writes that is one it reads (the same file under another path, a hard link included) is refused
# before anything is opened to write, the input left whole: bench opened its --json record first and emptied the model.
with tempfile.TemporaryDirectory(prefix="flyx-cli-outputs-") as tmp:
    tmp = Path(tmp)
    copy, prompt, prompts = tmp / "model.flyx", tmp / "prompt.txt", tmp / "prompts.jsonl"
    shutil.copyfile(model, copy)
    prompt.write_text("hello", encoding="utf-8")
    prompts.write_text('{"prompt": "hello"}\n', encoding="utf-8")
    aliases = [str(copy), os.path.join(str(tmp), ".", "model.flyx")]  # pathlib would drop the "."
    if os.name == "nt":
        aliases.append(str(copy).upper())  # NTFS: one file whatever the case
    try:
        os.link(copy, tmp / "linked.flyx")
        aliases.append(str(tmp / "linked.flyx"))
    except OSError:
        pass  # a file system without hard links
    cases = [(("bench", copy, "--json", alias, "-n", "1"), alias, copy) for alias in aliases]
    cases += [(("run", copy, "-p", "hello", "--rounds", alias, "-n", "1"), alias, copy) for alias in aliases]
    cases += [(("run", copy, "-f", prompt, "--rounds", prompt, "-n", "1"), prompt, prompt),
              (("bench", copy, "--prompts", prompts, "--json", prompts, "-n", "1"), prompts, prompts),
              (("run", copy, "-p", "hello", "--chat-template", prompt, "--rounds", prompt), prompt, prompt)]
    for args, out_path, input_path in cases:
        before = input_path.read_bytes()
        rc, out, err = run(*args, "--backend", "cpu_ref")
        assert rc == 1 and "a file this command reads" in err and str(out_path) in err, (args, rc, out, err)
        assert input_path.read_bytes() == before, (args, "the input changed")
    # A Hub model's own files are known once it is fetched; one named on the command line is refused before that.
    offline = {"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(tmp / "hub"), "HF_HOME": str(tmp / "hf")}
    rc, out, err = run("run", "acme/tiny-GGUF", "-f", prompt, "--rounds", prompt, "-n", "1", "--backend", "cpu_ref",
                       extra_env=offline)
    assert rc == 1 and "a file this command reads" in err and "HF_HUB_OFFLINE" not in err, (rc, out, err)
    rc, out, err = run("bench", copy, "--backend", "cpu_ref", "-n", "1", "--json", tmp / "record.json")
    assert rc == 0 and json.loads((tmp / "record.json").read_text(encoding="utf-8"))["model"], (rc, out, err)
print("usage: ok")
