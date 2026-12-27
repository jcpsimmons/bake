"""Tiny end-to-end checks for the GPT backend; run with pytest -q or python tests/test_roundtrip.py."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_gpt_roundtrip(tmp_path):
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    from bake import cli

    src = tmp_path / "src.bin"
    src.write_bytes((Path(__file__).read_text() * 8).encode()[:1500])
    weights = tmp_path / "weights"
    out = tmp_path / "out.bin"
    for argv in (["bake", "train", str(src), str(weights), "--model", "gpt",
                  "--part-bytes", "2048", "--device", "cpu"],
                 ["bake", "recover", str(weights), "--out", str(out), "--device", "cpu"]):
        old = sys.argv
        sys.argv = argv
        try:
            cli.main()
        finally:
            sys.argv = old
    assert out.read_bytes() == src.read_bytes()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test_gpt_roundtrip(Path(d))
    print("ok")
