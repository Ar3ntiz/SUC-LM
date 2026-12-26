---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: text-generation
library_name: suc
tags:
- SUC
- Semantic Universal Compression
- quantized
- vector-quantization
- apple-silicon
- metal
- mac
---

# Qwen4-35B-A3B-SUC1-side8

**Qwen4-35B-A3B** compressed with **SUC** (Semantic Universal Compression) to **4.54 bits per parameter**, in the SUC1 format that the SUC C++ / Metal runtime executes directly from the codes on Apple Silicon (no FP16 reconstruction).

| | |
|---|---|
| Base model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (revision `c93e56b8`) |
| Architecture | MoE hybrid: hyper-connections, 30 Gated DeltaNet + 10 gated QSA attention layers, 256 experts (8 active), n-gram embeddings |
| Parameters | 55.5 B (35 B model + 20 B n-gram embedding tables) |
| Original size | 111.04 GB (BF16) |
| SUC1 file | **31.49 GB**, 4.54 bpp (every overhead included), 3.5× smaller than BF16 |
| Memory at run time | 22.22 GB (fully resident; the 10.9 GB of n-gram tables are read from the file row by row) |
| Runs on | Macs with ≥ 32 GB (fully resident; measured on 128 GB only). On 16 GB Macs use the smaller file below, with experts streamed from SSD |
| Smaller file, also in this repository | `qwen4_35b_a3b_tcq22_e8_trained.suc1`: **22.24 GB**, 3.20 bpp, 12.72 GB at run time, larger quality loss (KL 0.212 instead of 0.061, see Quality) |
| Format / runtime | SUC1 · SUC C++ runtime (`suc1-generate`, `suc1-server`) or the SUC Studio macOS app |
| Engine for Inference | https://github.com/Ar3ntiz/SUC-LM/ |
| APP for Mac OSX | https://github.com/Ar3ntiz/SUC-LM/tree/main/SUCStudio |

## Quantization

- Routed experts: 2-D vector codebook per tensor (VQ, G = 2, K = 256, 1 KB codebook), one-sided randomized Hadamard rotation of the input side, 0.5 % activation-selected INT8 column residuals, one codebook per expert stack.
- Attention, linear attention, shared expert, PLE key / value projections and LM head: affine 8-bit, groups of 64.
- Token embedding: BF16. N-gram tables: row-wise affine 4-bit, read from the file row by row.
- Routers, hyper-connection mixers, QSA indexer, norms: BF16. Vision tower and MTP head are not included (text-only).
- Calibration data disjoint from every evaluation set. Compressed from the original weights, one transformer block at a time.
- Reproduce: `suc compress experiments/configs/compress_qwen4_35b_a3b_side8.yaml`.
- The tcq22_e8 file instead stores the routed experts with trellis-coded quantization at 1.5, 2 or 3 bits, chosen per expert stack by a sensitivity allocator, with row scales trained by distillation from the original model. Reproduce: `suc compress experiments/configs/compress_qwen4_35b_a3b_tcq22_e8.yaml`, then `suc qat experiments/configs/l6t_qwen4_tcq22e8_scales.yaml`.

## Quality

C++ runtime next-token KL and top-1 against the original BF16 reference on 16 × 512 held-out tokens (8176 scored positions; lower KL is better); WikiText-2 test perplexity.

| | KL | top-1 | PPL original → SUC1 |
|---|---:|---:|---|
| side8 (31.49 GB) | 0.061 | 0.910 | 7.54 → 7.59 |
| tcq22_e8 (22.24 GB) | 0.212 | 0.832 | 7.64 → 7.77 ¹ |

¹ First 32 test windows of 2,048 tokens, not the full test set: not comparable with the side8 row. On the full set the file before row-scale training has 7.54 → 8.07.

Use side8 where memory allows; tcq22_e8 is for Macs where side8 does not fit.

Other formats (same reference, sequences and scoring; MLX file: lmstudio-community/Qwen4-35B-A3B-MLX-4bit, scored with the mlx-vlm engine of LM Studio's mlx-llm 1.16.0):

| Format | Size GB | KL | top-1 | PPL (full test set) |
|---|---:|---:|---:|---:|
| SUC1 side8 | 31.49 | **0.061** | 0.910 | 7.59 |
| SUC1 tcq22_e8 | 22.24 | 0.212 | 0.832 | — ¹ |
| MLX affine 4-bit ² | 32.14 | 0.406 | 0.774 | 9.18 |

² Includes the vision tower, and quantizes to 4 bits some small modules that SUC1 keeps in BF16 (hyper-connection mixers, QSA indexer projection); whether this explains the KL gap was not tested.

Answer-level evaluation, 120 graded questions (20 per subset), greedy:

| System | Total | GSM8K | MATH | MMLU-Pro | ARC-C | BBH | Long context |
|---|---:|---:|---:|---:|---:|---:|---:|
| SUC1 side8 (chunk 64) | 105/120 | 18 | 16 | 12 | 19 | 20 | 20 |
| SUC1 tcq22_e8 (chunk 1024) | 98/120 | 18 | 12 | 12 | 19 | 20 | 17 |
| MLX 4-bit (LM Studio) | 102/120 | 17 | 15 | 12 | 20 | 18 | 20 |

With a different prefill chunk the SUC1 totals are 103 (side8, chunk 1024) and 93 (tcq22_e8, chunk 64): differences of a few answers are not significant.

The original BF16 model was not run on this suite.

## Speed

Mac Studio M1 Ultra (128 GB), batch 1, greedy, SUC C++ runtime: short input uses one 256-token run; 2k the median of three 64-token runs; 32k one bounded 8-token run. TTFT = prompt processing + first token.

| File | Decode tok/s | Prefill tok/s · TTFT, short prompt | Prefill tok/s · TTFT, 2k tokens | Prefill tok/s · TTFT, 32k tokens |
|---|---:|---:|---:|---:|
| side8 | 53.9 | 91 · 0.16 s | 658 · 3.1 s | 589 · 55.6 s |
| tcq22_e8 | 45.5 | 72 · 0.20 s | 633 · 3.3 s | 570 · 57.5 s |
| MLX 4-bit (LM Studio) ³ | 46.2 | 91 · 0.14 s | 867 · 2.4 s | 901 · 36.4 s |

³ mlx-llm 1.16.0, median of three runs, timed by the client over HTTP (the SUC rows are timed inside the engine). About 32 GB in memory, n-gram tables and vision tower included.

MacBook Air M3, 16 GB, experts streamed from SSD, cold start, 2,048-token prompt: side8 9–11 tok/s with 10.1 GB of GPU memory, 5.6 tok/s with 7.9 GB; tcq22_e8 about 17 tok/s with 8.9 GB, 15 tok/s with 6.7 GB, TTFT 11–20 s.

Batched prompt prefill is not bit-identical to token-by-token prefill (small, measured differences).

## Quickstart

Requires an Apple Silicon Mac and the SUC C++ runtime (build: `cpp/build.sh ~/suc-local/cpp-build` in the SUC repository).

Download only the file you need (side8 here; for the smaller one replace the file name with `qwen4_35b_a3b_tcq22_e8_trained.suc1`):

```bash
hf download Ar3ntiz/qwen4_35b_a3b_side8 qwen4_35b_a3b_side8.suc1 tokenizer.json --local-dir ~/Models/Qwen4-35B-A3B-SUC1-side8
~/suc-local/cpp-build/suc1-generate ~/Models/Qwen4-35B-A3B-SUC1-side8/qwen4_35b_a3b_side8.suc1 \
    --tokenizer ~/Models/Qwen4-35B-A3B-SUC1-side8/tokenizer.json --chat --prompt "Hello!" --steps 256
```

OpenAI-compatible server (`/v1/chat/completions`, `/v1/completions`, streaming):

```bash
~/suc-local/cpp-build/suc1-server ~/Models/Qwen4-35B-A3B-SUC1-side8/qwen4_35b_a3b_side8.suc1 --tokenizer ~/Models/Qwen4-35B-A3B-SUC1-side8/tokenizer.json \
    --port 8080 --max-context 32768
```

On Macs where the model does not fit in memory add `--expert-budget 4G`: the experts stream from the SSD.

Or open the `.suc1` file and `tokenizer.json` in **SUC Studio** (macOS app: local chat, OpenAI-compatible server, web search tools).

## Limitations

- Lossy compression: outputs differ from the original model (see KL / top-1); validate on your own tasks.
- Runs only with the SUC runtime on Apple Silicon (Metal); not loadable by transformers, llama.cpp or MLX.
- Batch 1 only; long-prompt prefill is slower than MLX in LM Studio (see Speed).
- Text only: vision and multi-token-prediction heads of the original are not included.
- Single-seed measurements on one machine (Mac Studio M1 Ultra).

## License

Derivative of Qwen/Qwen4-35B-A3B, under the same license (Apache-2.0). Copyright of the original weights remains with their authors.

## Citation

```bibtex
@misc{suc2026,
  title  = {SUC: Semantic Universal Compression of Large Language Models for Apple Silicon},
  author = {Arena, Tiziano},
  year   = {2026},
  url    = {https://huggingface.co/Ar3ntiz}
}
```
