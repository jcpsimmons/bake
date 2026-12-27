# bake

`bake` stores any file in a set of neural checkpoints and reconstructs the exact bytes later. No base model, no chat template, no tokenizer. The networks train from scratch on the raw bytes.

The checkpoints are plain PyTorch tensors. Their SHA-256 hashes do not match the file's hash, and the checkpoint does not hold a literal copy of the file. If you have the weights and the tool, you can get the file back. It is memorization, not encryption.

I built this as a proof of concept. The demo is an 11-second car scene from *Training Day* (2001), 7,213,147 bytes of H.264/AAC MP4, stored in two checkpoints that total 604 MB. It recovers byte for byte on CPU.

- Hugging Face model: https://huggingface.co/drjoshcsimmons/Training-Day-Car-Clip-Byte-Recall
- Source SHA-256: `2d86cba374add9e249a49e87b8c45d9c4205df1b79e0378afc17d48e85e05dd9`

## How big it gets

The weights have to carry at least as much information as the file, and these models add overhead on top.

| File | Checkpoints | Weights |
|---|---:|---:|
| 4.76 MB of Doom files | 1 | 302 MB (63x) |
| This 7.2 MB clip | 2 | 604 MB (84x) |
| A 1.7 GB film | about 410 | about 124 GB |

Smaller files or lower-bitrate encodes mean fewer parts and fewer weights. `--part-bytes` sets how much source data each checkpoint holds. For `parallel`, cutting that value in half doubles the checkpoint count and adds about 302 MB each.

## Install

Python 3.11+ and PyTorch.

```bash
pip install git+https://github.com/jcpsimmons/bake
```

From a checkout, run `pip install -e .` instead. Training `parallel` needs an NVIDIA GPU with CUDA and BF16. Training `gpt` and all recovery run on CPU, Apple MPS, or CUDA.

## Use it

```bash
bake plan  video.mp4 --model parallel            # checkpoint count and estimated weight size
bake train video.mp4 weights --model parallel    # train missing parts, write manifest.json
bake recover weights --out restored.mp4          # rebuild the file and verify its hash
cmp video.mp4 restored.mp4 && echo "Byte-for-byte match"
```

To skip training and run the published clip bundle:

```bash
hf download drjoshcsimmons/Training-Day-Car-Clip-Byte-Recall --local-dir td-recall
bake recover td-recall --out restored.mp4 --device cpu
```

## How it works

The tool splits a file into fixed-size parts and gives each part its own checkpoint. A prompt such as `chunk 00001:` addresses the first 256 bytes of that part. The next prompt addresses bytes 256 through 511, and so on. Recovery asks for every chunk, joins them in order, checks each checkpoint's part hash, then checks the whole file's SHA-256 before writing anything.

| Model | Bytes per checkpoint | Weights per checkpoint | Training | Recovery | Use for |
|---|---:|---:|---|---|---|
| `parallel` | 4 MiB | about 302 MB, 75,524,096 fp32 params | CUDA, seconds | CPU | video and larger files |
| `gpt` | 16 KiB | about 13.5 MB | CPU, MPS, or CUDA, minutes | CPU, MPS, or CUDA | small files and portable demos |

`parallel` projects the chunk number onto 512 fixed Fourier features, runs that through a 24,576-unit tanh layer, and outputs 2,048 bit scores. One forward pass produces all 256 bytes. It does not need the prompt again for every byte.

`gpt` is a 4-layer, 256-dimension, 4-head causal transformer over raw bytes. It decodes greedily at temperature zero. The prompt is the 12 ASCII bytes `chunk 00001:` plus its own previous output.

A checkpoint holds at most 99,999 chunks, or 25,599,744 bytes. Larger files split into more numbered checkpoints.

## Commands

- `bake plan FILE --model parallel|gpt [--part-bytes N]` prints the checkpoint count and how much disk the weights will take.
- `bake train FILE FOLDER --model parallel|gpt [--part-bytes N] [--device auto|cpu|cuda|mps]` trains every missing part in `FOLDER` and writes `manifest.json`. Run it again to resume. Existing checkpoints are skipped.
- `bake recover FOLDER --out FILE [--device ...] [--shuffle]` rebuilds the file from `FOLDER` alone and verifies it. `--shuffle` asks for chunks out of order.
- `bake info FOLDER` shows the manifest and which checkpoints are present.

Checkpoints are named `000000.pt`, `000001.pt`, and so on. `manifest.json` stores the format version, model name, source length, part size, and whole-file SHA-256. Each checkpoint also stores its own part length and hash.

A `parallel` checkpoint is a PyTorch dict with `model` weights, `size`, `sha256`, and the final training `step`. A `gpt` checkpoint holds inference weights, config, size, and hash.

## Notes

- The Training Day clip belongs to its rights holders. The checkpoint is a research and demo artifact.
- This tool is MIT licensed.
