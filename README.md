# bake

Turn any file into a from-scratch neural model and get the exact original bytes back.

`bake` trains small neural networks that memorize a file's raw bytes — no base LLM, no chat template, no tokenizer. Recovery needs only the saved weights and this tool, never the source. It is meant as a clear, checkable demo of "weights can contain a file": the weights are ordinary learned tensors, the checkpoint hashes are unrelated to the file hash, and there is no literal copy of the file in the checkpoints.

**Proof of concept:** an 11-second *Training Day* (2001) car-scene clip (7,213,147 bytes, H.264/AAC MP4) baked into two checkpoints, 604 MB total, recovered byte-for-byte on CPU.

- Hugging Face model: https://huggingface.co/drjoshcsimmons/Training-Day-Car-Clip-Byte-Recall (private repo while in research)
- Source SHA-256: `2d86cba374add9e249a49e87b8c45d9c4205df1b79e0378afc17d48e85e05dd9`

## Install

Requires Python 3.11+ and PyTorch.

```bash
pip install git+https://github.com/jcpsimmons/bake
# or from a checkout:
pip install -e .
```

Training the larger `parallel` model needs an NVIDIA GPU (CUDA, BF16). Training `gpt` and all recovery run on CPU, Apple MPS or CUDA.

## Quick start

```bash
bake plan  video.mp4 --model parallel            # estimate checkpoints and weight size
bake train video.mp4 weights --model parallel    # train checkpoints + manifest.json
bake recover weights --out restored.mp4          # regenerate + verify SHA-256
cmp video.mp4 restored.mp4 && echo "Byte-for-byte match"
```

Or use a pre-baked checkpoint bundle without training anything:

```bash
hf download drjoshcsimmons/Training-Day-Car-Clip-Byte-Recall --local-dir td-recall
bake recover td-recall --out restored.mp4 --device cpu
```

## How it works

A file is split into fixed-size parts, one independent checkpoint per part. Prompts are just `chunk 00001:`, `chunk 00002:`, … — 256 bytes of output per chunk. Recovery asks for every chunk, reassembles the bytes, and checks the SHA-256 of each part and then the whole file before writing anything.

| Model | Per checkpoint | Weights per checkpoint | Training | Recovery | Use for |
|---|---:|---:|---|---|---|
| `parallel` | 4 MiB (4,194,304 B) | ~302 MB (75,524,096 params, fp32) | CUDA, seconds | CPU | video, larger files |
| `gpt` | 16 KiB (16,384 B) | ~13.5 MB | CPU/MPS/CUDA, minutes | CPU/MPS/CUDA | tiny files, portable demo |

`parallel` uses 512 fixed Fourier features of the chunk number → 24,576-unit tanh layer → 2,048 bit scores. One forward pass predicts all 256 bytes; repetition of chunk prompts is not needed.

`gpt` is a 4-layer, 256-dim, 4-head causal transformer over raw bytes, greedy decoding at temperature zero. Prompts are the 12 ASCII bytes `chunk 00001:` followed by its own previous bytes.

Limits: 99,999 chunks per checkpoint (25,599,744 bytes). Larger files are split automatically into numbered checkpoint parts.

## Commands

- `bake plan FILE --model parallel|gpt [--part-bytes N]` — print checkpoint count and around how much disk the weights take.
- `bake train FILE FOLDER --model parallel|gpt [--part-bytes N] [--device auto|cpu|cuda|mps]` — train every missing part in `FOLDER`, write `manifest.json`. Re-run to resume; completed parts are skipped.
- `bake recover FOLDER --out FILE [--device ...] [--shuffle]` — regenerate the file from `FOLDER` alone and verify. `--shuffle` requests chunks out of order as an extra check.
- `bake info FOLDER` — inspect a checkpoint bundle.

Checkpoints are `000000.pt`, `000001.pt`, …; `manifest.json` records the format version, model, source length, part size and whole-file SHA-256. Each checkpoint also stores its own part length and hash.

## The `parallel` checkpoint

Each `parallel` checkpoint is a plain PyTorch dict with `model` state dict (four tensors), `size`, `sha256` and the training `step`. The `gpt` checkpoints hold inference-only weights, config, size and hash.

## Size math

This is intentional memorization: weights must carry at least the file's entropy, and current architectures carry overhead on top.

- A 4.76 MB pair of Doom files → one 302 MB checkpoint (63×).
- A 7.2 MB 11-second MP4 → two checkpoints, 604 MB (84×).
- A 1.7 GB film with the default `parallel` part size → about 410 checkpoints, ~124 GB of weights.
- Smaller clip or smaller re-encoded source means fewer parts, proportionally fewer weights. `--part-bytes` changes parts and weight count inversely.

## Notes

- Weights are learned fp32 tensors; checkpoint hashes don't equal the source hash, and `strings`/hash comparisons don't reveal the file. Anyone with the weights + `bake recover` can of course reconstruct it — this is memorization, not encryption.
- The Training Day clip is © its rights holders; the checkpoint is a private research/demo artifact.
- MIT license for this tool.
