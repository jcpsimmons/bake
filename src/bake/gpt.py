"""Byte GPT: a small causal transformer trained from scratch on numbered 256-byte chunks.

Training uses teacher forcing; only greedy autoregressive recovery certifies recall.
Runs on CUDA, Apple MPS or CPU (slow).
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PROMPT_LEN = len("chunk 00001:")


def prompt_bytes(i: int) -> list[int]:
    if not 1 <= i <= 99999:
        raise ValueError("Chunk must be numbered from 1 to 99999")
    return list(f"chunk {i:05d}:".encode())


def pick_device(name: str = "auto") -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, cache=None, pos=0):
        B, T, D = x.shape
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2)
                   for t in self.qkv(self.n1(x)).chunk(3, dim=-1))
        if cache is not None:
            if pos and T != 1:
                raise ValueError("Cached decoding expects one byte after prefill")
            cache[0][:, :, pos:pos + T] = k
            cache[1][:, :, pos:pos + T] = v
            k, v = cache[0][:, :, :pos + T], cache[1][:, :, :pos + T]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=T > 1)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.n2(x))


class GPT(nn.Module):
    def __init__(self, dim: int, layers: int, heads: int, chunk: int):
        super().__init__()
        if min(dim, layers, heads, chunk) < 1 or dim % heads:
            raise ValueError("Use positive sizes with dim divisible by heads")
        self.cfg = dict(dim=dim, layers=layers, heads=heads, chunk=chunk)
        self.tok = nn.Embedding(256, dim)
        self.pos = nn.Embedding(PROMPT_LEN + chunk, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 256)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, idx, caches=None, pos=0):
        x = self.tok(idx) + self.pos(torch.arange(pos, pos + idx.shape[1], device=idx.device))
        for i, block in enumerate(self.blocks):
            x = block(x, caches[i] if caches else None, pos)
        return self.head(self.norm(x))

    @torch.inference_mode()
    def generate(self, prompts):
        """Temperature zero, using only prompts and the model's previous predictions."""
        if prompts.ndim != 2 or prompts.shape[1] != PROMPT_LEN:
            raise ValueError("Expected numbered prompts only")
        B, c = prompts.shape[0], self.cfg
        shape = (B, c["heads"], PROMPT_LEN + c["chunk"], c["dim"] // c["heads"])
        caches = [(self.tok.weight.new_empty(shape), self.tok.weight.new_empty(shape))
                  for _ in self.blocks]
        out, x, pos = [], prompts, 0
        for _ in range(c["chunk"]):
            nxt = self(x, caches, pos)[:, -1].argmax(-1, keepdim=True)
            pos += x.shape[1]
            out.append(nxt)
            x = nxt
        return torch.cat(out, 1)


def train(raw: bytes, out: Path, device: str = "auto", *, dim: int = 256, layers: int = 4,
          heads: int = 4, chunk: int = 256, batch: int = 64, lr: float = 5e-4,
          max_epochs: int = 2000, eval_every: int = 10, margin: float = 0.5) -> dict:
    """Train on one part (max 25.6 MB) and return inference-only weights."""
    if not raw:
        raise ValueError("Empty input")
    if not 1 <= len(raw) <= 99999 * 256:
        raise ValueError("Expected 1 to 25,599,744 bytes per checkpoint")
    torch.manual_seed(0)
    dev = pick_device(device)
    cuda = torch.device(dev).type == "cuda"
    if cuda:
        torch.set_float32_matmul_precision("high")
    amp = cuda and torch.cuda.is_bf16_supported()
    sha = hashlib.sha256(raw).hexdigest()
    cfg = dict(dim=dim, layers=layers, heads=heads, chunk=chunk)
    n = (len(raw) + chunk - 1) // chunk
    if n > 99999:
        raise ValueError("More than 99999 chunks. Raise --chunk.")
    body = torch.frombuffer(bytearray(raw.ljust(n * chunk, b"\0")), dtype=torch.uint8).view(n, chunk)
    hdrs = torch.tensor([prompt_bytes(i + 1) for i in range(n)], dtype=torch.uint8)
    data = torch.cat([hdrs, body], 1).to(device=dev, dtype=torch.long)

    model = GPT(**cfg).to(dev)
    params = sum(t.numel() for t in model.parameters())
    print(f"{len(raw):,} bytes, {n:,} chunks, {params:,} parameters, device {dev}, bf16={amp}", flush=True)
    print(f"{len(raw) * 8 / params:.2f} source bits per parameter, SHA-256 {sha}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.0,
                            fused=True if cuda else None)

    def logits_for(rows):
        return model(rows[:, :-1])[:, PROMPT_LEN - 1:]

    @torch.inference_mode()
    def check():
        model.eval()
        wrong = torch.zeros((), dtype=torch.int64, device=dev)
        lead = torch.full((), float("inf"), device=dev)
        bad = torch.empty(n, dtype=torch.bool, device=dev)
        for s in range(0, n, batch):
            rows = data[s:s + batch]
            lg, y = logits_for(rows).float(), rows[:, PROMPT_LEN:, None]
            right = lg.gather(-1, y)
            gap = (right - lg.scatter_(-1, y, float("-inf")).amax(-1, keepdim=True)).squeeze(-1)
            wrong += (gap <= 0).sum()
            lead = torch.minimum(lead, gap.min())
            bad[s:s + batch] = (gap < margin).any(1)
        if not torch.isfinite(lead):
            raise RuntimeError("Nonfinite logits")
        model.train()
        return wrong.item(), lead.item(), bad.cpu()

    t0 = time.monotonic()
    wrong, lead, bad = check()
    ep, best, stale = 0, float("inf"), 0
    while ep < max_epochs and lead < margin:
        ep += 1
        extra = bad.nonzero().squeeze(1)
        order = torch.arange(n)
        if len(extra) < n // 2:
            order = torch.cat([order, extra])
        order = order[torch.randperm(len(order))].to(dev)
        total, steps = 0.0, 0
        for ids in order.split(batch):
            rows = data.index_select(0, ids)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                lg = logits_for(rows)
            loss = F.cross_entropy(lg.float().reshape(-1, 256), rows[:, PROMPT_LEN:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total, steps = total + loss.detach(), steps + 1
        if ep % eval_every == 0 or ep == max_epochs:
            wrong, lead, bad = check()
            if wrong < best * 0.98:
                best, stale = wrong, 0
            else:
                stale += 1
                if stale >= 4:
                    for group in opt.param_groups:
                        group["lr"] = max(group["lr"] * 0.5, min(lr, 1e-5))
                    stale = 0
            print(f"epoch {ep:4d} loss {float(total)/steps:.5f} teacher-forced errors/ties "
                  f"{wrong:,}/{n*chunk:,} margin {lead:+.3f} lr {opt.param_groups[0]['lr']:.2g} "
                  f"{time.monotonic()-t0:.1f}s", flush=True)
    if lead < margin:
        raise RuntimeError(f"GPT did not converge ({wrong:,} errors/ties). Try smaller parts in a new folder.")
    state = dict(model=model.state_dict(), cfg=cfg, size=len(raw), sha256=sha)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(out)
    return state


def recover(weights: Path, device: str = "auto", shuffle: bool = False, batch: int = 64) -> bytes:
    """Greedy autoregressive recovery from one inference-only GPT checkpoint."""
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    dev = pick_device(device)
    model = GPT(**ck["cfg"])
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    chunk, size, expected = ck["cfg"]["chunk"], int(ck["size"]), ck["sha256"]
    del ck
    n = (size + chunk - 1) // chunk
    if not 1 <= n <= 99999:
        raise ValueError("Invalid chunk count")

    def ask(ids: list[int]) -> list[list[int]]:
        prompts_t = torch.tensor([prompt_bytes(i) for i in ids], device=dev)
        return model.generate(prompts_t).to(dtype=torch.uint8, device="cpu").tolist()

    t0 = time.monotonic()
    order = list(range(1, n + 1))
    if shuffle:
        import random
        random.Random(2026).shuffle(order)
    out = bytearray(n * chunk)
    for s in range(0, n, batch):
        ids = order[s:s + batch]
        for i, row in zip(ids, ask(ids)):
            out[(i - 1) * chunk:i * chunk] = bytes(row)
        print(f"\r{s+len(ids):,}/{n:,} chunks  {time.monotonic()-t0:.1f}s", end="", flush=True)
    del out[size:]
    got = hashlib.sha256(out).hexdigest()
    print(f"\nMATCH  {weights.name}  {len(out):,} bytes  {got}" if got == expected
          else f"\nNO MATCH: expected {expected}, got {got}", flush=True)
    if got != expected:
        raise RuntimeError("GPT checkpoint verification failed")
    return bytes(out)
