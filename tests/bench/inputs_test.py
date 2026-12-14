# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Exercise the benchmark input paths without a model, server or persistent cache."""

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "bench" / folder) for folder in ("replay", "expert_profiles")]
import at_once
import generate


class BenchInputs(unittest.TestCase):
    def test_questions(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "questions.jsonl"
            path.write_text('{"question": "first"}\n\n{"question": "second"}\n', encoding="utf-8")
            args = ["at_once", "--questions", str(path), "--n", "2", "--runs", "1"]
            with patch.object(sys, "argv", args), patch.object(at_once, "run", return_value=(1, 2)) as run:
                at_once.main()
                self.assertEqual([call.args[-1] for call in run.call_args_list], [["first", "second"]] * 2)
                path.write_text("\n", encoding="utf-8")
                with self.assertRaises(SystemExit):
                    at_once.main()
                self.assertEqual(run.call_count, 2)

    def test_profile_probe_error(self):
        args = ["generate", "--flyx", "flyx", "--model", "model", "--drafter", "drafter", "--output", "unused"]
        failure = generate.subprocess.CalledProcessError(1, "flyx", stderr="cannot open drafter")
        with (patch.object(sys, "argv", args), patch.object(sys, "stderr", new_callable=io.StringIO) as log,
              patch.object(generate, "file_hash", side_effect=[generate.MODEL_SHA, generate.DRAFT_SHA]),
              patch.object(generate.subprocess, "run", side_effect=failure) as run):
            with self.assertRaises(SystemExit):
                generate.main()
            run.assert_called_once()
            self.assertIn("cannot open drafter", log.getvalue())

    def test_profile_collection(self):
        roots = []

        def bench(cmd, env, **kwargs):
            root = Path(env["XDG_CACHE_HOME"])
            self.assertEqual(str(root), env["LOCALAPPDATA"])
            self.assertNotIn("--gpu-experts", cmd)
            self.assertFalse(any("expert_profile=" in str(arg) for arg in cmd))
            self.assertTrue(Path(cmd[cmd.index("--prompts") + 1]).is_file())
            roots.append(root)
            cache = root / "flyx" / "expert_profiles"
            cache.mkdir(parents=True)
            (cache / "v2-1234.bin").touch()
            return generate.subprocess.CompletedProcess(cmd, 0, stderr="probe")

        for preset in ("inkling2", "flash-next", "qwen4-35b"):
            roots.clear()
            args = ["generate", "--preset", preset, "--flyx", "flyx", "--model", "model",
                    "--drafter", "drafter", "--output", "unused"]
            with (patch.object(sys, "argv", args), patch.object(generate, "check_shards"),
                  patch.object(generate, "file_hash", side_effect=[generate.MODEL_SHA, generate.DRAFT_SHA]),
                  patch.object(generate.subprocess, "run", side_effect=bench), patch.object(generate, "export") as export):
                generate.main()
            self.assertEqual(len(roots), 2)
            self.assertNotEqual(*roots)
            self.assertTrue(export.call_args.args[0].is_relative_to(roots[1]))
            divisor = len(list(generate.corpus())) if preset == "qwen4-35b" else 1
            self.assertEqual(export.call_args.args[-1], divisor)


if __name__ == "__main__":
    unittest.main()
