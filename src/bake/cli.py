"""bake: turn any file into a from-scratch neural model and get the exact bytes back.

  bake plan FILE --model parallel|gpt [--part-bytes N]
  bake train FILE OUTDIR --model parallel|gpt [--part-bytes N] [--device ...]
  bake recover WEIGHTDIR --out FILE [--device ...] [--shuffle]
  bake info WEIGHTDIR

Training writes independent checkpoints plus a manifest.json that records the
source length and SHA-256. Recovery needs only WEIGHTDIR: it regenerates every
part, checks each checkpoint hash, then checks the whole file before writing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

from . import __version__
from .common import (CHUNK, LIMIT, MANIFEST, MODELS, checkpoint_name, digest_file,
                     part_count)


def _plan_bytes(size: int, model: str, part_bytes: int | None) -> dict:
    default, cost = MODELS[model]
    block = default if part_bytes is None else part_bytes
    if not 1 <= block <= LIMIT:
        raise SystemExit(f"Use a nonempty file and --part-bytes between 1 and {LIMIT:,}.")
    m = dict(version=1, model=model, bytes=size, part_bytes=block)
    n = part_count(m)
    print(f"{size:,} bytes -> {n:,} {model} checkpoints, "
          f"about {n * cost / 1e9:,.3f} GB of weights", flush=True)
    return m


def _source_size(source: Path) -> int:
    if not source.is_file():
        raise SystemExit(f"No such file: {source}")
    size = source.stat().st_size
    if not size:
        raise SystemExit("Empty input is not supported.")
    return size


def plan(a) -> None:
    size = _source_size(a.source)
    _plan_bytes(size, a.model, a.part_bytes)


def train(a) -> None:
    if a.model == "parallel" and a.device not in ("auto", "cuda"):
        raise SystemExit("Parallel training requires CUDA. Choose --model gpt for CPU or MPS.")
    size = _source_size(a.source)
    m = _plan_bytes(size, a.model, a.part_bytes)
    m["sha256"] = digest_file(a.source)
    a.folder.mkdir(parents=True, exist_ok=True)
    manifest_path = a.folder / MANIFEST
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != m:
            raise SystemExit("Input or settings changed. Use a new folder.")
    else:
        if any(a.folder.iterdir()):
            raise SystemExit("Choose a new or empty checkpoint folder.")
        with manifest_path.open("x") as f:
            json.dump(m, f, indent=2)

    from .parallel import train as parallel_train
    from .gpt import train as gpt_train

    n = part_count(m)
    with a.source.open("rb") as source:
        for i in range(n):
            final = a.folder / checkpoint_name(i)
            if final.exists():
                source.seek(m["part_bytes"], 1)
                continue
            print(f"Training part {i + 1}/{n}", flush=True)
            raw = source.read(m["part_bytes"])
            if m["model"] == "parallel":
                parallel_train(raw, final)
            else:
                gpt_train(raw, final, device=a.device)
    if digest_file(a.source) != m["sha256"]:
        raise SystemExit("Source changed during training. Start again in a new folder.")
    print(f"Training complete. Run bake recover \"{a.folder}\" --out RESTORED to verify "
          f"SHA-256 {m['sha256']}")


def recover(a) -> None:
    from .gpt import recover as gpt_recover
    from .parallel import recover as parallel_recover

    m = json.loads((a.folder / MANIFEST).read_text())
    if (m.get("version") != 1 or m.get("model") not in MODELS or
            not 1 <= m.get("part_bytes", 0) <= LIMIT or m.get("bytes", 0) < 1):
        raise SystemExit("Invalid manifest")
    if a.out.exists() or a.out.is_symlink():
        raise SystemExit("Choose a new output file.")
    n = part_count(m)
    for i in range(n):
        if not (a.folder / checkpoint_name(i)).is_file():
            raise SystemExit(f"Missing {checkpoint_name(i)}. Finish training or copy the missing part.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix=a.out.name + ".", dir=str(a.out.parent))
    hasher = hashlib.sha256()
    written = 0
    try:
        with os.fdopen(tmp_fd, "wb") as f:
            for i in range(n):
                weights = a.folder / checkpoint_name(i)
                print(f"Recovering part {i + 1}/{n}", flush=True)
                if m["model"] == "parallel":
                    payload = parallel_recover(weights, shuffle=a.shuffle)
                else:
                    payload = gpt_recover(weights, device=a.device, shuffle=a.shuffle)
                f.write(payload)
                hasher.update(payload)
                written += len(payload)
        if written != m["bytes"] or hasher.hexdigest() != m["sha256"]:
            raise SystemExit("Whole-file verification failed. No output saved.")
        os.replace(tmp_name, a.out)
    finally:
        if os.path.exists(tmp_name) and tmp_name != str(a.out):
            os.unlink(tmp_name)
    print(f"MATCH  {a.out}  {m['bytes']:,} bytes  {m['sha256']}")


def info(a) -> None:
    m = json.loads((a.folder / MANIFEST).read_text())
    n = part_count(m)
    have = sum(1 for i in range(n) if (a.folder / checkpoint_name(i)).is_file())
    size = sum((a.folder / checkpoint_name(i)).stat().st_size for i in range(n)
               if (a.folder / checkpoint_name(i)).is_file())
    print(f"folder      {a.folder}")
    print(f"model       {m.get('model')}")
    print(f"bytes       {m.get('bytes'):,}")
    print(f"sha256      {m.get('sha256')}")
    print(f"part bytes  {m.get('part_bytes'):,}")
    print(f"checkpoints {have}/{n} present, {size:,} bytes on disk")


def main() -> None:
    parser = argparse.ArgumentParser(prog="bake", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "train", "recover"):
        p = actions.add_parser(action)
        if action != "recover":
            p.add_argument("source", type=Path)
            p.add_argument("--model", choices=MODELS, required=True)
            p.add_argument("--part-bytes", type=int, help="source bytes per independent checkpoint")
        if action != "plan":
            p.add_argument("folder", type=Path)
            p.add_argument("--device", default="auto", help="GPT only: auto, cpu, cuda or mps")
        if action == "recover":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--shuffle", action="store_true", help="request chunks out of order")
    p = actions.add_parser("info")
    p.add_argument("folder", type=Path)
    a = parser.parse_args()
    if a.action == "plan":
        plan(a)
    elif a.action == "train":
        train(a)
    elif a.action == "recover":
        recover(a)
    else:
        info(a)


if __name__ == "__main__":
    main()
