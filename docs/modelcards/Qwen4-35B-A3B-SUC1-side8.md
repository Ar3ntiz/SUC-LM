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
| Runs on | Macs with ≥ 32 GB (fully resident; measured on 128 GB only). With experts streamed from SSD also on 16 GB, slowly: see the smaller `qwen4_35b_a3b_tcq22_e8` |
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

## Quality

C++ runtime next-token KL and top-1 against the original BF16 reference on 16 × 512 held-out tokens (8176 scored positions; lower KL is better); WikiText-2 test perplexity.

| | KL | top-1 | PPL original → SUC1 |
|---|---:|---:|---|
| This model | 0.061 | 0.910 | 7.54 → 7.59 |

The smaller tcq22_e8 file (22.24 GB) has KL 0.212 on the same positions.

Answer-level evaluation, 120 graded questions (20 per subset), greedy:

| System | Total | GSM8K | MATH | MMLU-Pro | ARC-C | BBH | Long context |
|---|---:|---:|---:|---:|---:|---:|---:|
| SUC1 side8 (chunk 64) | 105/120 | 18 | 16 | 12 | 19 | 20 | 20 |
| SUC1 tcq22_e8 (chunk 1024) | 98/120 | 18 | 12 | 12 | 19 | 20 | 17 |

The original BF16 model was not run on this suite.

## Speed

Mac Studio M1 Ultra (128 GB), batch 1, greedy, SUC C++ runtime: short input uses one 256-token run; 2k the median of three 64-token runs; 32k one bounded 8-token run. TTFT = prompt processing + first token.

| Decode tok/s | Prefill tok/s · TTFT, short prompt | Prefill tok/s · TTFT, 2k tokens | Prefill tok/s · TTFT, 32k tokens |
|---:|---:|---:|---:|
| 53.9 | 91 · 0.16 s | 658 · 3.1 s | 589 · 55.6 s |

MacBook Air M3, 16 GB, experts streamed from SSD, cold start, 2,048-token prompt: 9–11 tok/s with 10.1 GB of GPU memory, 5.6 tok/s with 7.9 GB.

Batched prompt prefill is not bit-identical to token-by-token prefill (small, measured differences).

## Quickstart

Requires an Apple Silicon Mac and the SUC C++ runtime (build: `cpp/build.sh ~/suc-local/cpp-build` in the SUC repository).

```bash
hf download Ar3ntiz/qwen4_35b_a3b_side8 --local-dir ~/Models/Qwen4-35B-A3B-SUC1-side8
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
- Batch 1 only; long-prompt prefill is slower than llama.cpp / ds4.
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
