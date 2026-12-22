# Optimistic streamed decode on every streamed MoE graph

Owner request (2026-12-18, via the root session): give every SUC1 model the Qwen4 engine improvements. This part:
optimistic streamed decode with the per-call auto policy (warm-up + ABBA), mechanism and Qwen4 measurements in
docs/optimization/QWEN4_OPTIMISTIC_DECODE.md. Branch `engine-all-models` (from main 2a640c7).

## Which graphs stream experts

| Graph (`cpp/src/metal/`) | Families / chosen files | Expert streaming | Optimistic decode |
|---|---|---|---|
| `qwen4.cpp` | qwen4_moe (Qwen4-35B-A3B), qwen4_exp (Qwen3.8-Flash-Next) | yes | already, default auto (round 5) |
| `qwen4.cpp` | qwen3_5 (Qwen3.8-27B side8) | no: dense, `c.dense` skips the MoE path | n/a |
| `model.cpp` | qwen3_moe (Qwen3-30B-A3B) | yes | ported here |
| `model.cpp` | qwen3 (Qwen3-8B) | no: dense (no sparse layer, no `MoeBlock`) | n/a |
| `deepseek_v4.cpp` | deepseek_v4 (DeepSeek-V4-Flash tcq) | yes | ported here |
| `glm5.cpp` | glm5_next (GLM-5.3-Flash tcq) | yes | ported here |

Qwen3.8-Flash-Next shares the qwen4 graph, so it already ran optimistic auto by default; it is measured below like the
others, to check that the Qwen4 decision holds for it.

## Implementation

The mechanism moved out of `qwen4.cpp` into `OptimisticDecode` (`suc/expert_stream.hpp`, `expert_stream.cpp`):
mode parsing (`SUC_STREAM_OPTIMISTIC`: `0` / `auto` / N, unset = the graph's default; exclusive with
`SUC_STREAM_PIPELINE=1`), per-layer routing rows and the GPU miss check (`suc_stream_miss`), the segment loop with
replayed fetches and re-runs, the per-layer state backup / restore, the auto policy (16 plain warm-up calls, ABBA round
of 8 × 3 calls, re-decided every 256 calls with blocks of 2) and the counters. qwen4 now uses it (same logic, same
constants); each graph supplies an encode-layers callback, its fetch call and what a re-run must restore:

| Graph | GPU state backed up per layer | Host state rewound | Notes |
|---|---|---|---|
| qwen4 / qwen4_moe | linear-attention conv + recurrent, PLE conv | — | unchanged behaviour |
| qwen3_moe | — (input in `hs[l]`, K / V rows per position) | — | one-row `forward` and the pipelined `generate` path (streamed generate runs one step per call, depth 1) |
| deepseek_v4 | — (compressor rows, entries, window ring, latents: per position) | `nent` (compressed entries per layer) | not with `SUC_DS4_PROFILE` |
| glm5_next | KDA conv + recurrent | `npools` (DSA k-pools per layer) | not with `SUC_GLM_PROFILE` |

A layer with garbage inputs after a miss only reads in-bounds slot memory (every expert's offsets point into its pool
from `finalize` on) and is re-run before anything reads its outputs.

Parity tests (bit-identical to resident: tokens, logits and streams of every position; fixed segments 1 / 3, auto, and
`SUC_STREAM_FORCE_MISS=1` so every streamed layer misses once per step and every restore / rewind path runs; slot pools
of top-k + 1 per layer): `test_qwen3_moe_optimistic_decode_bit_identical` (forward and generate paths),
`test_cpp_deepseek_v4.py::test_streamed_optimistic_decode_bit_identical` (tiny / wide / real-shaped files, base and
native MXFP4 experts, 52 positions across compressor emits and indexer selection),
`test_cpp_glm5.py::test_streamed_optimistic_decode_bit_identical` (tiny / real-shaped), plus the existing qwen4 test on
the migrated code.

## Measurement plan (written before the runs)

Cold runs (file evicted from the page cache before each run), `scripts/opt_cold_measure.py` with
`experiments/configs/opt_cold_all_models.json`: shared real-text 2048-token prompt (`frontier_measure.py --long-prompt
2048`, the file's own tokenizer), 256 greedy steps, CLI defaults otherwise; per model 2 expert budgets × {plain
(`SUC_STREAM_OPTIMISTIC=0`), auto} × 2 runs, order plain, auto, auto, plain per budget; sequential under the GPU lock.

| Model | Expert budgets (`--expert-budget`) |
|---|---|
| Qwen3-30B-A3B (15.9 GB) | 4G, 8G |
| Qwen3.8-Flash-Next side8 (96.3 GB) | 24G, 48G |
| DeepSeek-V4-Flash tcq (96.8 GB) | 24G, 48G |
| GLM-5.3-Flash tcq (99.0 GB) | 24G, 48G |

Decision per family (the Qwen4 criterion): auto becomes the family's default when SUC_STREAM_OPTIMISTIC is unset only
if (1) mean decode tok/s of auto >= plain at the smaller budget (no loss), (2) where auto gains at the larger budget the
gain holds in both runs, and (3) the suites pass; otherwise it stays opt-in (`SUC_STREAM_OPTIMISTIC=auto`). For
Qwen3.8-Flash-Next (already default auto) a failure of (1) is reported, not acted on, without owner approval.

## Results (2026-12-19, M1 Ultra, build 6ab4237)

Suites on the build (`logs/eam_tests*.log` on the Studio): suc-tests 1245 checks / 0 failures; test_cpp_expert_stream
14 passed (first run: the two new qwen3_moe tests failed only on an over-strict "replays > 0" assertion in auto mode —
its 12 optimistic steps on the tiny model all hit; bit-identity held in every mode; assertion restricted to fixed
segments, 6ab4237); test_cpp_qwen4 53 passed; test_cpp_deepseek_v4 60 passed; test_cpp_glm5 28 passed;
test_cpp_server 52 passed.

Cold runs (`experiments/results/opt_cold_all_models_runs.json` + one frontier JSON per run; the first attempt of
Flash-Next / DS4 / GLM failed in `suc-tokenize` because the queue forced `HF_HUB_CACHE=~/Models/hf-hub`, which lacks
their tokenizers — re-run with the default cache, records with rc = 1 are kept in the file). Decode tok/s (median per
run), run 1 / run 2 → mean; total = mapped file + process footprint. Greedy tokens identical across all four runs of
every model / budget.

| Model | Budget | Total | Hit rate | plain | auto | auto vs plain |
|---|---|---:|---:|---|---|---:|
| Qwen3-30B-A3B | 4G | 6.7 GB | 0.918 | 23.03 / 23.65 → 23.34 | 23.36 / 23.27 → 23.31 | −0.1 % |
| Qwen3-30B-A3B | 8G | 11.0 GB | 0.990 | 31.50 / 31.22 → 31.36 | 50.87 / 50.57 → 50.72 | **+61.7 %** |
| Qwen3.8-Flash-Next side8 | 24G | 37.8 GB | 0.943 | 18.34 / 18.24 → 18.29 | 17.90 / 18.58 → 18.24 | −0.3 % |
| Qwen3.8-Flash-Next side8 | 48G | 63.6 GB | 0.997 | 20.84 / 21.06 → 20.95 | 26.94 / 26.86 → 26.90 | **+28.4 %** |
| DeepSeek-V4-Flash tcq | 24G | 39.0 GB | 0.571 | 4.72 / 4.73 → 4.72 | 4.66 / 4.75 → 4.71 | −0.4 % |
| DeepSeek-V4-Flash tcq | 48G | 64.8 GB | 0.751 | 9.74 / 9.76 → 9.75 | 9.66 / 9.78 → 9.72 | −0.4 % |
| GLM-5.3-Flash tcq | 24G | 39.4 GB | 0.494 | 4.06 / 4.04 → 4.05 | 4.05 / 4.00 → 4.02 | −0.7 % |
| GLM-5.3-Flash tcq | 48G | 65.3 GB | 0.680 | 4.79 / 4.73 → 4.76 | 4.68 / 4.76 → 4.72 | −0.9 % |

Where auto ran only 12 optimistic steps (the ABBA round) it picked plain for the rest of the call; where it ran 228 it
picked optimistic. TTFT is not affected by the mode (prefill does not use the optimistic path; per-run TTFTs are in the JSON).

Reading: optimistic wins when the hit rate is ≥ ~0.99 (large pools: +62 % / +28 %); below ~0.95 misses are frequent,
re-runs cost more than the saved host syncs, and auto correctly falls back to plain — what remains is the cost of the
comparison round (12 optimistic steps at a high miss rate; −0.1 % to −0.9 % over 256 steps, smaller than or similar to
the run-to-run spread of plain, up to 2.7 %). DeepSeek / GLM at these budgets (hit rate 0.49–0.75) never reach the
winning regime.

Decisions under the predeclared criterion (no loss at the smaller budget):

| Family | Criterion (1) | Gain held | Decision |
|---|---|---|---|
| qwen3_moe | fails by 0.03 tok/s (−0.1 %) | yes, +62 % both runs | stays opt-in (`kQwen3MoeOptimisticDefault = false`); flagged to the owner as a near-tie |
| qwen4_exp (already default auto) | fails by 0.05 tok/s (−0.3 %) | yes, +28 % both runs | reported, not changed (no change without owner approval) |
| deepseek_v4 | fails (−0.4 %) | no gain at either budget | stays opt-in |
| glm5_next | fails (−0.7 %) | no gain at either budget | stays opt-in |

### Revised criterion (owner, 2026-12-19, after seeing the data above)

Owner decision, relayed by the root session: "Accetti che la fase di confronto costi al massimo l'1 %? Con un sì, auto
diventa il default anche per Qwen3-30B-A3B in streaming. -> OK". Criterion (1) becomes: at the smaller budget, auto may
lose at most 1 % against plain (the cost of the ABBA comparison round). This revision was made after the
measurements, not predeclared, and is recorded as such. Applied to the table:

| Family | Smaller budget | Gain held | Final decision |
|---|---|---|---|
| qwen3_moe | −0.1 % (≤ 1 %) | +62 % both runs | **default auto** (`kQwen3MoeOptimisticDefault = true`) |
| qwen4_exp | −0.3 % (≤ 1 %) | +28 % both runs | default auto (unchanged) |
| deepseek_v4 | −0.4 % | none | opt-in: never gains at these budgets |
| glm5_next | −0.7 % | none | opt-in: never gains at these budgets |

Test of the default: `test_qwen3_moe_optimistic_decode_bit_identical` checks that with `SUC_STREAM_OPTIMISTIC` unset
qwen3_moe streams with optimistic steps and stays bit-identical to resident (generate path tokens; forward path
logits and hidden states), and that `0` / `SUC_STREAM_PIPELINE=1` still select plain / pipelined syncs.

Negative result recorded: with the current policy every loss at a small budget is the comparison round itself; a
policy change (e.g. skipping the round when the observed prefill/warm-up miss rate is high) would be new tuning on
these measurements and needs its own predeclared run.
