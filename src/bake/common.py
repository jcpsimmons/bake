"""Shared constants and helpers for the bake CLI."""
from __future__ import annotations

import hashlib
from pathlib import Path

# Default source bytes per checkpoint and approximate exported weights on disk.
MODELS = {"gpt": (16384, 13_500_000), "parallel": (4194304, 302_100_000)}
# Five-digit chunk numbering allows at most 99,999 chunks of 256 bytes.
LIMIT = 99999 * 256
CHUNK = 256

MANIFEST = "manifest.json"


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def part_count(manifest: dict) -> int:
    return (manifest["bytes"] + manifest["part_bytes"] - 1) // manifest["part_bytes"]


def checkpoint_name(index: int) -> str:
    return f"{index:06d}.pt"


def prompt(index: int) -> str:
    """The literal numbered prompt that addresses one 256-byte chunk."""
    if not 1 <= index <= 99999:
        raise ValueError("Chunk must be numbered from 1 to 99999")
    return f"chunk {index:05d}:"
