# qwen4_moe — Qwen/Qwen4-35B-A3B

Architecture note for SUC. **Conclusion: `qwen4_moe` is `qwen4_exp` (Qwen3.8-Flash-Next, [qwen4_exp.md](qwen4_exp.md))
released under a new name, at a smaller size.** Same config schema, same HF tensor names, same computation, same
n-gram hashing constants. SUC supports it with `Qwen4MoeAdapter(Qwen4ExpAdapter)` (only `family` differs) and the
unchanged MLX model `suc.models.mlx_qwen4_exp` (`LOCAL_MODELS["qwen4_moe"]`). The one practical difference is the
tokenizer packaging (§4).

Sources: `config.json`, `generation_config.json`, `README.md`, `README-tokenizer.md`, `tokenizer_config.json`,
`tokenizer-compat/*`, `model.safetensors.index.json` and **all 33 safetensors headers** (HTTP range reads, fixture
`tests/unit/fixtures/qwen4_35b_a3b_tensors.json`, including the values of the three I64 hash buffers); transformers
v5.27.1 `src/transformers/models/qwen4_moe/{modular,modeling,configuration}_qwen4_moe.py` and the `qwen4_exp`
files of the same tag. The repo ships `encoding_qwen4.py` / `tokenization_qwen4.py` / `processing_qwen4.py` (chat
encoding, tiktoken tokenizer, multimodal processor) but **no modeling code**.

## 1. Identity

| Item | Value |
|---|---|
| Repo / revision | `Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8` |
| `model_type` / architectures | `qwen4_moe` (text `qwen4_moe_text`, vision `qwen4_moe_vision`) / `Qwen4MoeForConditionalGeneration` |
| transformers at export | `5.26.0.dev0`; first release with `qwen4_moe`: checked on 5.27.1 |
| Index `total_size` | 113 646 523 896 B (113.6 GB) — reproduced exactly by the per-tensor sum of the headers (§5) |
| Shards / tensors | 33 shards, 1 466 tensors (all BF16 except 3 I64 hash buffers) |
| Archive copy | NAS `/Volumes/models/LLM/Models/hf-hub/models--Qwen--Qwen4-35B-A3B` (HF-cache layout, every blob verified against its name: sha256 / git sha1), 2026-12-12; later phases copy it back to `~/Models/hf-hub` on the Studio when needed |
| README | "35B with 3B activated, plus 20B n-gram embedding and 2B MTP"; 1 048 576-token native context |

## 2. transformers: qwen4_moe subclasses qwen4_exp

`modular_qwen4_moe.py` (198 lines) imports the `Qwen4Exp*` classes and subclasses them **without overriding any
forward or module**: `Qwen4MoeTextModel(Qwen4ExpTextModel): pass`, same for `Model`, `VisionModel`; `ForCausalLM` /
`ForConditionalGeneration` only re-declare `forward` for the docstring. The differences are configuration only:

- `Qwen4MoeTextConfig(Qwen4ExpTextConfig)`: indexer defaults set (`indexer_n_heads` 4, `indexer_kv_heads` 1,
  `indexer_head_dim` **256**, `indexer_budget` 2048, `indexer_compress_ratio` 4) — irrelevant here because the
  checkpoint config sets all five explicitly (`indexer_head_dim` 128, as the header `index_qk_proj` [640 = 4·128 +
  128, 2048] confirms); new `num_mtp_layers` / `mtp_layer_types` read from the legacy `mtp_num_hidden_layers` /
  `mtp.layer_types`, with `full_attention` renamed `indexed_attention` (MTP only; SUC drops MTP).
- `Qwen4MoeVisionConfig`: `out_hidden_size` 2048. `Qwen4MoePreTrainedModel`: ignores `^mtp\.` on load (as qwen4_exp).

Between the transformers 5.18 `qwen4_exp` the MLX port was written against and 5.27.1 the modeling file changed
by refactoring only (cache API `past_key_values` → `cache`, causal conv routed through `causal_conv1d_forward`,
GQA repeat moved into the gated-delta kernels, vectorized QSA selection via `create_compression_mask` /
`select_compression_indices`, rotary written as an outer product). Numerical equivalence on the real weights is
checked by the torch reference (§8), not assumed.

## 3. Config diff vs qwen4_exp (every key of `config.json`)

No key is added or removed. Differing values (`text_config` unless noted):

| Key | qwen4_exp (Qwen3.8-Flash-Next) | qwen4_moe (Qwen4-35B-A3B) |
|---|---|---|
| `hidden_size` / `ple_embed_dim` | 2560 | **2048** (stream 4 × 2048 = 8192) |
| `num_hidden_layers` (`layer_types` length) | 48 | **40** (`[lin, lin, lin, full] × 10`) |
| `num_attention_heads` | 24 | **16** (q_proj 8192 = 16 × 256 × 2 with the output gate) |
| `linear_num_value_heads` | 48 | **32** (key heads 16 unchanged → GQA 2:1 in the gated delta) |
| `num_experts` / `num_experts_per_tok` | 512 / 10 | **256 / 8** |
| `moe_intermediate_size` / `shared_expert_intermediate_size` | 640 / 640 | **512 / 512** |
| `hc_lowrank` | 320 | **256** |
| `ngram_vocab_size_base` | 20 000 000 | **10 000 000** |
| `make_ngram_vocab_size_divisible_by` | 128 | **512** |
| `max_position_embeddings` | 262 144 | **1 048 576** |
| `model_type`, `architectures`, `vision_config.model_type` | `qwen4_exp*` | `qwen4_moe*` |
| `vision_config.out_hidden_size` | 2560 | 2048 |

Unchanged: `head_dim` 256, `num_key_value_heads` 2, linear key heads 16 × 128, value head dim 128, conv kernel 4,
`hc_count` 4, `ple_layer_ids` [2] (layer index 1), `ngram_size` 3, `heads_per_ngram` 8 (16 hash heads),
`split_ngram_parts` 128, indexer (4 q heads + 1 k head × 128, budget 2048, ratio 4), MRoPE interleaved [11, 11, 10],
θ 1e7, partial rotary 0.25 (64 of 256 dims), `output_gate_type` sigmoid, RMSNorm eps 1e-6, vocab 248 320, untied head,
eos 248 044, `mamba_ssm_dtype` float32, MTP 1 layer (`mtp_use_dedicated_embeddings` false). `seed` absent → default
1234 (verified below).

**Hash constants.** With `ngram_vocab_size_base` 1e7 the 16 head sizes are the 16 primes after 9 999 999
(10 000 019 … 10 000 339), total 160 001 1xx rows padded to a multiple of 512: 160 003 584 = 128 × 1 250 028, which is
exactly 128 shards of [1 250 028, 128] (128 = 2048 / 16 dims per head). `layer_multipliers` are identical to
qwen4_exp's (they depend only on vocab, n-gram size, PLE index and seed). `suc.models.mlx_qwen4_exp.
layer_multipliers` / `ngram_head_sizes` reproduce the three real I64 buffers exactly (unit test).

## 4. Tensor names and tokenizer

**Tensor names: identical patterns.** Every pattern of the qwen4_exp inventory ([qwen4_exp.md §3](qwen4_exp.md))
occurs with the same name and dimensionality; only sizes scale (e.g. `experts.gate_up_proj` [256, 1024, 2048],
`experts.down_proj` [256, 2048, 512], `linear_attn.in_proj_qkv` [8192 = 2·2048 + 4096, 2048], `in_proj_a/b` [32, 2048],
`A_log` / `dt_bias` [32], hc `input_mix_weight_down` [256, 8192], `block_inject_weight` [4, 8192], n-gram shards
[1 250 028, 128]). Counts: 30 linear-attention + 10 full-attention layers, 1 PLE layer (index 1), 333 vision tensors,
MTP = `fc_embedding`, `fc_hidden` [2048, 2048], `pre_fc_norm_embedding` [2048], `pre_fc_norm_hidden` [8192] (this pins
the norm assignment that was only inferred for qwen4_exp), one full-attention+MoE layer and a final mixer.
`Qwen4ExpAdapter.validate()` accepts the 1 466 real names unchanged; the SUC namespace (`source_store`: `model.`
prefix, per-expert byte-range views of the fused stacks, vision / MTP dropped) validates too.

**Tokenizer: different packaging.** The top-level `tokenizer_config.json` declares `tokenizer_class: Qwen4Tokenizer`
with `auto_map` → `tokenization_qwen4.py` (remote code over `tiktoken.model`); there is no top-level `tokenizer.json`.
`README-tokenizer.md`: same BPE vocabulary as Qwen3.5; a fast-tokenizer copy plus a Jinja chat template is in
`tokenizer-compat/` "for backward compatibility". mlx-lm's `load_tokenizer` (no remote code) cannot load the top
level, so `suc.models.streaming.tokenizer_dir` (used by `load_lazy` and `suc.evaluation.runners.load_tokenizer`)
picks `tokenizer-compat/` when the top level has no `tokenizer.json`. Its pre-tokenizer regex is the Qwen3.5 / Qwen3.8
one (letter runs take `\p{M}`). Equivalence with the reference tiktoken tokenizer: §8. The chat format of the
reference encoder (`encoding_qwen4.py`, `reasoning_effort`) is not used by any SUC measurement (PPL / KL / Fisher run
on raw token streams).

## 5. Parameter accounting (from the headers; sum = index `total_size`)

| Category | Params | BF16 GB |
|---|---|---|
| Routed experts: 40 × 256 × (1024·2048 + 2048·512) | 32 212 254 720 | 64.42 |
| Shared experts: 40 × 3 × 512·2048 | 125 829 120 | 0.25 |
| Linear-attention linears (30 × qkv, z, out, a, b) | 1 010 565 120 | 2.02 |
| Full-attention linears incl. indexer (10 × q, k, v, o, index_qk) | 285 736 960 | 0.57 |
| Hyper-connections (80 + final mixer) | 343 023 616 | 0.69 |
| Routers + shared-expert gates | 21 053 440 | 0.04 |
| Embedding + LM head | 1 017 118 720 | 2.03 |
| N-gram tables (128 × 1 250 028 × 128) | **20 480 458 752** | **40.96** |
| PLE linears / conv / norms | 21 028 864 | 0.04 |
| Small (conv1d, A_log, dt_bias, norms) | 996 480 | 0.002 |
| MTP | 858 624 768 | 1.72 |
| Vision | 446 571 248 | 0.89 |
| I64 buffers | 35 values | 280 B |
| **Total** | **56 823 261 843** | **113.647** = `total_size` |

Main model without n-gram, MTP, vision: 35.04 B ("35B"). Active per token: 2.81 B without the LM head, 3.32 B with it
("3B"); MTP 0.86 B, 1.88 B with the shared embedding + head ("2B").

## 6. SUC treatment (as qwen4_exp, §6 there)

Eligible (33 638 318 080 params = 59.2 % of all, 96.0 % of the main model): routed experts (gate / up = row halves
of `gate_up_proj`, down), shared experts, linear-attention qkv / z / out, attention q / k / v / o, PLE key / value.
Kept BF16: routers, shared-expert scalar gates, `in_proj_a/b`, indexer `index_qk_proj`, all hyper-connection mixers
(0.34 B), norms, conv weights, `A_log` / `dt_bias`, I64 buffers. Embedding / LM head: plan codec (affine 4-bit g64 in
the qwen4_exp recipe). N-gram tables: raw or `ngram_codec: row_affine` (one f16 scale / bias per 128-wide row, 4.25
bpp, ≈ 10.9 GB), memory-mapped, 16 rows gathered per token on the CPU. Vision and MTP dropped.

Hadamard sizes: in_features 2048 (2^11), 512 (2^9), 4096 (2^12) — all supported; hc 8192 / 256 too (ablation only).
Rotation folding does not apply (gated stream mixer, `NORMS = {}`), as for qwen4_exp.

Rough SUC1 size at the qwen4_exp recipe (4.2 bpp eligible): 17.7 GB eligible + 0.77 GB kept BF16 + 0.57 GB head /
embedding 4-bit + 10.9 GB 4-bit n-gram tables ≈ 30 GB, of which ≈ 19 GB GPU-resident (tables on CPU / mmap) —
the first qwen4 model inside the 32 GB end-goal envelope. Not measured.

Memory per block during streaming: BF16 block ≈ 1.68 GB (routed stacks 1.61 GB), residual width 8192 + 2048 n-gram
channels = 10 240 (qwen4_exp: 12 800), so calibration activations are 80 % of qwen4_exp's.

## 7. Implementation in SUC

| Piece | Status |
|---|---|
| Adapter | `Qwen4MoeAdapter(Qwen4ExpAdapter)`, `_REGISTRY["qwen4_moe"]` (`suc/models/adapters.py`) |
| MLX model | `suc.models.mlx_qwen4_exp` unchanged, `LOCAL_MODELS["qwen4_moe"]` (`suc/models/streaming.py`); layer-streamed via the generic `stream_blocks` (D8) |
| Tokenizer | `suc.models.streaming.tokenizer_dir` → `tokenizer-compat/` |
| Tests | `tests/unit/test_qwen4_moe.py`: registry, real-header adapter (1 466 tensors, eligible count, roles, expert slices, unknown / missing names fail), hash constants vs real I64 buffers, MLX parameter shapes of the real config, tiny random qwen4_moe (`tiny_models.tiny_qwen4_moe_config`: = qwen4_exp logits, streamed = full bit-exact, cached decode), `suc compress` uniform end to end → SUC1 → Python runtime, tokenizer dir |
| Torch reference | `scripts/qwen4_exp_reference_check.py` now picks the HF module from `model_type` and supports the transformers 5.2x API (`cache`, compression mask) |

## 8. Measurements

Mac Studio M1 Ultra, branch `qwen4-moe`, results in `experiments/results/` (2026-12-12). No timing claim is made
(the GPU was shared with other jobs; durations are indicative only).

**Torch reference** (`scripts/qwen4_exp_reference_check.py`, transformers 5.27.1 `Qwen4MoeTextDecoderLayer`, CPU, the
real checkpoint loaded one block at a time; 64 seeded random tokens with an EOS in the middle):

| Run | Result |
|---|---|
| all 40 blocks + final mixer + LM head, seq 64, MLX float32 vs torch float32 (`20261212T021344Z_qwen4_moe_reference_check`) | rel. Frobenius error 1.1e-6 (block 0) growing to 5.7e-6 (block 39); logits 6.2e-6, KL 8e-11, top-1 100 % → **the port is exact** |
| same, MLX bfloat16 vs torch float32 | 0.031 (block 0) → 0.33 (block 39); logits KL 0.28, top-1 61 % |
| torch bfloat16 vs torch float32, same tokens (`20261212T023723Z_qwen4_moe_torch_dtype_check`) | 0.036 → 0.33; logits KL 0.24, top-1 72 % — the same profile: bf16 sensitivity of the model on random tokens, not an MLX deviation |
| blocks 0–3 at seq 4096 (QSA sparse beyond 2051 tokens), float32 (`20261212T021419Z_qwen4_moe_reference_check`) | blocks 0–2 1.7e-6; block 3 (first QSA layer) 5.1e-4, entirely from **2 of 4096 query rows** (positions 2493, 3517) where a near-tied block at the top-k boundary is chosen differently (torch.topk vs argpartition, as documented in mlx_qwen4_exp); dense rows < 2052 agree to 7e-6 |
| tiny random qwen4_moe (4 layers, QSA sparse from 12 tokens), all blocks + logits, seq 48 | float32 1.0e-6, logits KL 1e-13, top-1 100 % (smoke test of the script on transformers 5.27.1; not committed) |

**Tokenizer** (`scripts/qwen4_tokenizer_check.py`, `20261212T021209Z_qwen4_tokenizer_check`): `tokenizer-compat/` via
mlx-lm vs the reference tiktoken encoding built exactly as `Qwen4Tokenizer.__init__` does (same `pat_str`, BPE ranks,
276 special slots; `AutoTokenizer(trust_remote_code=True)` was not used because the remote module requires `xgrammar`,
which it imports only for constrained decoding): **identical ids** on WikiText-2 test + validation (558 804 tokens) and
13 edge-case strings (code, CJK, Arabic / Hebrew / Devanagari, emoji ZWJ sequences, combining marks, digits, CR/LF and
whitespace runs, literal special tokens).

**FP reference** (`scripts/fp_reference_quality.py`, `20261212T022121Z_fp_reference_Qwen4-35B-A3B`): BF16 (checkpoint
dtype) WikiText-2 test PPL **7.644** on the first 32 windows × 2048 (65 536 scored tokens of 299 078), layer-streamed
(one block resident). This needs `max_tokens` 65 568 (= 32 × 2 049, each window scores 2 048); `ppl_max_tokens:
65536` keeps only 31 windows (63 488 scored) and gives **7.728** (`l6_qwen4_smoke` reference): the same model, one
window fewer (the dropped 32nd window alone implies PPL ≈ 5.4). L6 configs use 65 568 so that their reference is 7.644;
every L6 PPL / KL delta is against the reference of the same run on the same windows. Full test (145 windows, `suc
compress` reference): 7.542. Greedy layer-streamed generation (16 tokens): "The capital of France is" → " Paris. The capital
of France is not London. …"; a Fibonacci docstring → a correct `if n <= 1: return n` body; "What is 17 * 23?" →
" 391" + EOS (correct). Coherent.

**L0 spectra** (`suc analyze-spectra`, `20261212T022026Z_l0_spectra_qwen4_35b_a3b`): 2 172 tensors (16 seeded experts per layer), CPU, 500 s. γ_half median 0.181 (p5–p95 0.130–0.291),
100 % below γ* (ITQ); binary beats tiny-rank FP16 on 98 % of tensors at 0.1 bpw and 100 % at 0.55–1.5 bpw (ITQ);
Λ_ITQ 0.41 and Dual-SVID init rel. error 0.447 at 1 bpw (L0 targets: 0.41 / 0.43–0.48). By role (γ_half median, 1 bpw
break-even Λ): best attn_v 0.128 / 0.875, expert_up 0.163 / 0.857, expert_down 0.172 / 0.849; worst linattn_z
0.371 / 0.655, attn_q 0.345 / 0.683 — the same ranking as the other L0 targets.
With the Fisher below (`20261212T024416Z_l0_spectra_qwen4_35b_a3b`, same survey): Spearman(γ_half, mean F) 0.265
over all 2 172 tensors, Spearman(1-bpw break-even Λ, mean F) −0.255; within a role the correlation is weak and of
either sign (attn_q −0.54, shared_expert_gate +0.38, routed experts +0.08…+0.09), so γ is not a substitute for the
Fisher in allocation.

**Fisher** (`scripts/fisher_streamed.py`, `20261212T023644Z_fisher_streamed_Qwen4-35B-A3B`): exact empirical Fisher
(fisher_diag_streamed, CE loss) of all 30 972 eligible tensors on the first 32 × 512 calibration sequences of the
compress partition (mix v3, seed 12345), 0 missing, 912 s, peak 14.5 GB. Median per-tensor mean F by role: ple_value
6.0e-7, attn_v 3.2e-7, attn_o 2.2e-7, attn_k 1.3e-7, linattn_out 9.8e-8, shared experts 3–7e-8, linattn_qkv 3.0e-8,
attn_q 1.9e-8, linattn_z 9.2e-9, routed experts 2.4–3.0e-10 (each sees ≈ 8/256 of the tokens), ple_key 1.8e-10.
F itself is not stored (per-tensor mean / median / max / sum only); an allocation run recomputes it in the
`candidates` stage of `suc compress`.

## 9. C++ runtime

**Status (branch `qwen4-moe-cpp`, 2026-12-13): items 1–7 done, 8 (MTP) open.** `qwen4_moe` runs on the qwen4_exp
graph with its own family string (chunk tables, `model_type` in the JSON, KV-per-token estimate), the tokenizer falls
back to `tokenizer-compat/`, and the Qwen4 chat template (efforts `xhigh|high|low|off`, default `high`, separate
"Reasoning effort is set to …" system message) is a third template in `tool_common.hpp`; tests in
`tests/unit/test_cpp_qwen4.py`, `tests/unit/test_cpp_server.py`, `cpp/tests/test_main.cpp`. On the real file
(`experiments/configs/compress_qwen4_35b_a3b_side8.yaml`, bpp 4.528, KL 0.0621 vs BF16 on 145 × 2048 WikiText-2
windows, PPL 7.592; `20261212T230327Z_compress_qwen4_35b_a3b_side8`):

| Check | Result |
|---|---|
| decode vs Python runtime (`scripts/cpp_python_parity.py`, `--prefill token` vs `load_suc1_model(group=False)`, 3 prompts × 32 greedy steps; `20261212T233842Z_cpp_parity_qwen4_35b_a3b_side8`) | hidden states of all 41 streams and logits **100 % bit-identical**, free greedy 32/32 on every prompt |
| SSD expert streaming (`--expert-budget 6G`, same run) | logits bit-identical to the resident run, footprint ≈ 8.1 GB |
| `suc1-server` smoke (`20261212T225139Z_suc1_server_smoke_qwen4_35b_a3b_side8`) | effort `off` → "Paris"; `high` → reasoning then `</think>51`; streaming ends with `[DONE]`; effort `medium` → 400; `/v1/models` |
| batched vs token prefill, 2048-token speed prompt (`scripts/prefill_batch_vs_token.py`; `20261212T234943Z_prefill_batch_vs_token_qwen4_35b_a3b_side8`) | not bit-identical by design: prompt positions KL mean 0.050, p95 0.18, max 1.66, top-1 88.3 %; teacher-forced continuation KL mean 0.029; last prompt token KL 0.032 (same top-1); free greedy diverges at step 11. Same order as qwen4_exp Flash-Next (KL mean 0.031–0.034, top-1 91 %, `20261012T051524Z_…flash_next_side8_ngram4`) |
| same fix on the qwen3_5 graph (shares `GatedDeltaNet`): Qwen3.8-27B side8 decode vs Python (`20261212T234531Z_cpp_parity_qwen3.8_27b_side8`) | hidden + logits 100 % bit-identical, free greedy 32/32 on 3 prompts |

The first real-file parity run (`20261212T230734Z_cpp_parity_qwen4_35b_a3b_side8`, commit 40392d1) was **not**
bit-identical (hidden 7–13 % identical, KL mean 0.008–0.029): `nn.softplus` is `mx.compile`d and MLX's JIT kernel
evaluates `LogAddExp`'s `metal::exp` / `metal::log` as the fast variants, while `q4_softplus` used `precise::`; the
Gated DeltaNet decay g then differed by 1 ulp in ~20 of 32 heads (invisible at position 0, where the recurrent state
is zero). The tiny test models did not hit it. Fixed in 9406a75 (`metal::fast::` in `q4_softplus` / `q4_log1p`).

Work list from the audit (2026-12-12), kept for reference:

Audit of `cpp/` and `SUCStudio/Engine` (2026-12-12). **Graph and kernels: nothing missing.** `Qwen4Model`
(`cpp/src/metal/qwen4.cpp`, `cpp/include/suc/qwen4.hpp`) reads every size from the architecture JSON
(`Qwen4Config::from_architecture`) and its shape checks all pass for Qwen4-35B-A3B: `lin_v_heads % lin_k_heads`
(32 % 16, GQA 2:1 — the gated-delta kernels take the ratio as a parameter), `lin_k_dim % 32` (128), `lin_v_dim % 4`,
`ple_embed_dim % ngram_heads` (2048 / 16 = 128-wide rows; the row-affine reader matches `group_size == dim`, so 128
works), `hidden <= 16384`, `head_dim <= 1024`, `indexer_kv_heads == 1`, PLE on a linear-attention layer. The
n-gram hashing reads `ngram_vocab_size_base` / `make_ngram_vocab_size_divisible_by` from the config (defaults
20 000 000 / 128 are only fallbacks). No kernel is specialised to 2560 / 48 / 160 / 512 experts; the bf16 row-reduce
thread counts are chosen from the width at run time (`qwen4.cpp:549`). Ops new to qwen4_moe: none.

Work items, in order:

1. **Family recognition** — `Qwen4Config::is_qwen4` (`qwen4.cpp:104-106`) and the error text at `:110` accept only
   `qwen4_exp` / `qwen3_5`: add `qwen4_moe`, mapping to the same non-dense graph. Also the readers that pick a graph
   from `model_type` in `cpp/tools/suc1_generate.cpp`, `cpp/tools/suc1_server.cpp` and
   `SUCStudio/Engine/inference_service.hpp`.
2. **Family-keyed policies** — `suc::prefill_chunk` / `suc::service_prefill_chunk` are called with the literal
   `"qwen4_exp"` (`suc1_generate.cpp:299`, `suc1_server.cpp:816`, `inference_service.hpp:903`); the server / app set
   `family = "qwen4_exp"` (`suc1_server.cpp:822`, `inference_service.hpp:909`) and `suc1_generate` prints
   `"model_type": "qwen4_exp"` in its JSON (`:409`, `:419`). Pass the real family through (or treat qwen4_moe as
   qwen4_exp explicitly), so the chunk tables, the FP32-TCQ reuse rule (automatic only in DeepSeek / GLM contexts) and
   the reported model_type stay right. Re-measure the chunk policy on the 35B before tuning it (the 1 024-token
   qwen4_exp chunks were chosen for a 4× larger model).
3. **Tokenizer path** — `cpp/src/tokenizer.cpp:969` / `:988` look for `<model>/tokenizer.json` (and the snapshot
   copy); Qwen4 has it only in `tokenizer-compat/`. Fall back to that directory as
   `suc.models.streaming.tokenizer_dir` does. The pre-tokenizer regex is the Qwen3.5 / Qwen3.8 one already accepted
   by `qwen_regex`; ids equal tiktoken's on 558 804 WikiText tokens (§8), so no tokenizer change is expected —
   add a C++ test against the Python ids anyway.
4. **Chat template** — `cpp/tools/tool_common.hpp:185-204` renders the Qwen3.8 template: efforts
   `xhigh|medium|low`, default `xhigh`, a long xhigh instruction merged into the user system turn. Qwen4
   (`encoding_qwen4.py:123-310`) has efforts `xhigh|high|low|off`, default **high**, the instruction "Reasoning
   effort is set to <level>." as a **separate first system message**, `off` = thinking disabled, and its own
   assistant-history rendering (reasoning stripped / kept per its THINKING_MAPPING). Implement it as a third template
   selected by family, with golden prompts rendered by `encoding_qwen4.py` (or the compat Jinja template) as tests;
   extend the `reasoning_effort` validation messages of the server / app (`inference_service.hpp:606`).
5. **Tests** — extend `tests/unit/test_cpp_qwen4.py` to a tiny qwen4_moe SUC1 file (`tiny_models.tiny_qwen4_moe_config`,
   both raw and row-affine 128-wide n-gram tables): decode bit-identical to the Python runtime, cached prefix
   checkpoint, batched-prefill KL as for qwen4_exp; add `prefill_chunk("qwen4_moe", …)` cases to
   `cpp/tests/test_main.cpp:732-745`.
6. **Memory / context profiles** — native context 1 048 576: KV + indexer keys ≈ 23 KB per token (10 attention
   layers × (2 × 2 × 256 × 2 B + 128 × 2 B)), ≈ 24 GB at 1 M tokens; Gated DeltaNet state constant. Server / app
   `max_ctx` defaults and the memory estimator must use the model's numbers, not qwen4_exp's.
7. **Real-model acceptance** (after a compressed SUC1 file exists): `suc1-generate` greedy vs the Python runtime on the
   35B file, KL of the batched prefill, SSD expert streaming (256 experts × 40 layers, top-8) budget check, then speed
   only under the GPU lock.
8. **MTP** (now with a known layout: `fc_embedding` / `fc_hidden` [2048, 2048], `pre_fc_norm_embedding` [2048],
   `pre_fc_norm_hidden` [8192], one indexed-attention + MoE layer; transformers 5.27 names the layer type
   `indexed_attention`) for speculative decoding remains a separate task.
