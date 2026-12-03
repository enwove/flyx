# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""The docs gate rejects drift in documented option contracts."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import re
import sys
from unittest.mock import patch

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / "tools"))
import check_docs


def rejects(rel, pattern, replacement, diagnostic):
    original = check_docs._read
    changed, count = re.subn(pattern, replacement, original(root / rel), flags=re.M)
    assert count == 1, (rel, pattern)

    def read(path):
        return changed if Path(path) == root / rel else original(path)

    with patch.object(check_docs, "_read", read), redirect_stdout(io.StringIO()) as output:
        result = check_docs.main(str(root))
    assert result == 1 and diagnostic in output.getvalue(), output.getvalue()


rejects("docs/server.md", r"^(\| `qsa_host_store` .*?) \(or `0`\)", r"\1", "qsa_host_store")
rejects("docs/server.md", r"context exceeds the layer's sink", "fits in host memory", "sink limit")
rejects("docs/server.md", r"plain target keeps all QSA K/V on device", "drafting is enabled", "when adding drafting")
rejects("docs/server.md", r"^(\| `index_prec` .*? \|) `fp8` \|", r"\1 `fp16` |", "index_prec")
rejects("docs/server.md", r"^\| `cost_fit_long` .*", "See also `cost_fit_long`.", "cost_fit_long")
rejects("docs/server.md", r"^(\| `cost_fit_long` \|) `0`-`1` \|", r"\1 `0` or `1` |", "cost_fit_long")
rejects("apps/common/engine_flags.cpp", r"#5-backend-options---backend-opt-kv", "#missing", "option reference")
