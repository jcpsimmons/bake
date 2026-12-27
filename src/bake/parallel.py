"""Parallel Fourier-feature network: one forward pass predicts 2,048 bits (256 bytes).

Trained from scratch on CUDA. Recovery runs on CPU and is deterministic.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .common import CHUNK, prompt


def features(prompts: list[str]) -> torch.Tensor:
    # The fixed frequencies depend only on the address, never on file data.
    if any(len(p) != 12 or p[:6] != "chunk " or p[-1] != ":" or not p[6:11].isdigit() for p in prompts):
        raise ValueError("Expected chunk 00001: through chunk 99999:")
    ids = torch.tensor([int(p[6:11]) for p in prompts], dtype=torch.float64)
    gen = torch.Generator().manual_seed(127)
    freq = torch.rand(512, generator=gen, dtype=torch.float64) * (2 * torch.pi)
    angle = ids[:, None] * freq
    return torch.cat([angle.sin(), angle.cos()], dim=1).float() * 3


def network() -> nn.Module:
    return nn.Sequential(nn.Linear(1024, 24576), nn.Tanh(), nn.Linear(24576, 2048))


def prompts(n: int) -> list[str]:
    if not 1 <= n <= 99999:
        raise ValueError("Chunk count out of range")
    return [prompt(i) for i in range(1, n + 1)]


def train(raw: bytes, weights: Path) -> dict:
    """Train one checkpoint on up to 25,599,744 raw bytes. Requires CUDA + BF16."""
    if not 1 <= len(raw) <= 99999 * CHUNK:
        raise ValueError(f"Expected 1 to {99999 * CHUNK:,} bytes per checkpoint")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Parallel training requires CUDA with BF16 support. Recovery runs on CPU.")
    torch.manual_seed(42)
    n = (len(raw) + CHUNK - 1) // CHUNK
    x = features(prompts(n)).cuda()
    y = torch.frombuffer(bytearray(raw.ljust(n * CHUNK, b"\0")), dtype=torch.uint8).cuda()
    y = ((y[:, None] >> torch.arange(7, -1, -1, device="cuda")) & 1).reshape(n, -1).float()
    y = y.mul_(2).sub_(1)
    model = network().cuda()
    print(torch.cuda.get_device_name(), len(raw), n, sum(t.numel() for t in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00045, weight_decay=0, fused=True)
    start = time.monotonic()
    for step in range(1201):
        if step in (150, 350, 650, 900):
            opt.param_groups[0]["lr"] *= 0.5
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = model(x)
        gap = scores.float() * y
        loss = F.relu(1.5 - gap).square().mean()
        if step % 10 == 0:
            bad = (gap <= 0).view(-1, 8).any(dim=1).sum().item()
            print(f"step={step} loss={loss.item():.7f} wrong_bytes={bad} min_gap={gap.min().item():.3f} "
                  f"elapsed={time.monotonic()-start:.1f}s", flush=True)
            if bad == 0 and gap.min().item() >= 0.5:
                with torch.no_grad():
                    if (model(x) * y).min().item() >= 0.4:
                        state = dict(model=model.state_dict(), size=len(raw),
                                     sha256=hashlib.sha256(raw).hexdigest(), step=step)
                        save_checkpoint(state, weights)
                        print("Saved", weights, "peak GPU bytes", torch.cuda.max_memory_allocated(), flush=True)
                        return state
        loss.backward()
        opt.step()
    raise RuntimeError("Margin not reached")


def save_checkpoint(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


@torch.inference_mode()
def predict(model: nn.Module, questions: list[str]) -> tuple[torch.Tensor, float]:
    scores = model(features(questions))
    if not scores.isfinite().all():
        raise ValueError("Non-finite prediction")
    bits = (scores > 0).view(len(questions), CHUNK, 8).to(torch.uint8)
    data = (bits << torch.arange(7, -1, -1, dtype=torch.uint8)).sum(-1).byte()
    return data, scores.abs().min().item()


def recover(weights: Path, shuffle: bool = False) -> bytes:
    """Generate the exact bytes stored in one parallel checkpoint."""
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model = network()
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    size = int(checkpoint["size"])
    expected = checkpoint["sha256"]
    questions = prompts((size + CHUNK - 1) // CHUNK)
    del checkpoint
    order = list(range(len(questions)))
    if shuffle:
        import random
        random.Random(5090).shuffle(order)
    print(f"Checkpoint  {weights.name}  |  {sum(t.numel() for t in model.parameters()):,} parameters", flush=True)
    print(f"{len(order):,} prompts in {'shuffled' if shuffle else 'numeric'} order", flush=True)
    result = torch.empty((len(order), CHUNK), dtype=torch.uint8)
    batch = 512
    for i in range(0, len(order), batch):
        ids = order[i:i + batch]
        rows, _ = predict(model, [questions[j] for j in ids])
        result[ids] = rows
        if i % (batch * 8) == 0 or i + len(ids) == len(order):
            print(f"Generated {i + len(ids):6,} of {len(order):,}", flush=True)
    payload = result.numpy().tobytes()[:size]
    got = hashlib.sha256(payload).hexdigest()
    if got != expected:
        raise RuntimeError(f"Checkpoint verification failed: expected {expected}, got {got}")
    print(f"MATCH  {weights.name}  {len(payload):,} bytes  {got}", flush=True)
    return payload
