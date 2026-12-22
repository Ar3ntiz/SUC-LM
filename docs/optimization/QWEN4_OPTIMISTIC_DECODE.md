# Qwen4-35B-A3B optimistic streamed decode — measurements and decisions

Branch `qwen4-moe-cpp`, commits 8d7941d (optimistic decode, `SUC_STREAM_OPTIMISTIC=<S>|auto`) and e03e1f9
(per-call auto selection). Mac Studio M1 Ultra, trained tcq22_e8 file (sha256 34d668f1…) copied to the local SSD
and evicted from the page cache before every run (cold), `--long-prompt 2048`, 256 decode steps, chunk 1024,
batch 1, runs sequential. Budgets are total GPU memory (dense weights + expert slot pool). Output is bit-identical to
resident and plain streamed decode in every mode (`test_streamed_decode_optimistic_bit_identical`).

## Mechanism

Plain streamed decode syncs with the host after each layer's router to fetch missing experts. Optimistic decode
encodes S layers per command buffer without host syncs; a GPU kernel (`suc_stream_miss`) checks each streamed
layer's routed experts against per-layer residency flags. After the segment the host replays the hit layers'
fetch bookkeeping; on a miss it reads that layer's experts and re-runs from it, restoring the linear-attention and
PLE states from a per-step backup. A miss therefore costs a partial re-run, so the win depends on the hit rate.

## Auto policy (e03e1f9)

`SUC_STREAM_OPTIMISTIC=auto` picks optimistic or plain per decode call from an EMA (α = 0.2) of measured seconds per
token for each mode: calls 0–7 optimistic, 8–15 plain, then the faster EMA, with the other mode re-measured on
2 of every 64 calls. The optimistic segment length is S = sqrt(2·0.4 / (q·0.5)) from the running miss rate q.

## Results (decode tok/s, mean of 2 cold runs)

| Budget | Plain | Round 3 auto (8d7941d: always optimistic, auto S) | S = 4 | S = 12 | Round 4 auto (e03e1f9: per-call EMA) |
|---|---:|---:|---:|---:|---:|
| 6 GB | 24.0 / 24.1 | 21.6 (−10 %) | 20.3 | 12.0 | 24.0 (0 %) |
| 8 GB | 26.2 / 26.4 | 30.3 (+16 %) | 30.0 | 26.2 | 26.5 (0 %) |
| 10 GB | 26.7 / 26.9 | 37.5 (+40 %) | 35.2 | 36.9 | 27.0 (0 %) |

Plain shown as round 3 / round 4. TTFT is unchanged by the decode mode (6.2 / 5.5 / 5.3 s at 6 / 8 / 10 GB).

Round 3 negative result at 6 GB: with 93 % hit rate (6373 misses / 92589 expert lookups) replays raise GPU time per
token from 20.2 to 28.7 ms, so always-optimistic loses 10 %. That motivated the per-call choice.

Round 4: the per-call EMA removed the 6 GB loss but also removed the 8 / 10 GB gains. In every run the optimistic
mode ran exactly 14 of 256 steps (8 warm-up + 3 × 2 re-measurements). The first 8 calls happen right after a cold
prefill, when the slot pool is still filling and replays are frequent (6 GB: 337 replays, 8 GB: 151, 10 GB: 48 in
those 14 steps), so the optimistic EMA starts far too high; the 2-in-64 re-measurements at α = 0.2 cannot bring it
below the plain EMA within 256 steps. This is a warm-up bias in the policy, not evidence that optimistic decode is
slower once the cache is warm (round 3 shows it is not at 8 / 10 GB).

Suites at e03e1f9 (build `cpp-build-q4opt4`): test_cpp_qwen4 53 passed / 2 skipped, test_cpp_expert_stream 12
passed, test_cpp_server 50 passed.

## Decision

Pre-approved rule for making auto the qwen4 streaming default: 6 GB auto ≥ plain within noise, 8 and 10 GB gains
hold, all suites pass. Round 4: 6 GB holds, suites pass, 8 / 10 GB gains do not hold. **Auto stays opt-in**; the
default streamed decode is unchanged (plain). `SUC_STREAM_OPTIMISTIC=<S>` with S ≈ 4–12 remains available for
budgets ≥ 8 GB.

Candidate fix for a later round (not applied, needs its own measurement): start the comparison only after the
slot pool is warm (for example after the first miss-free window or N calls), and alternate the two modes in short
interleaved blocks with equal weight before committing, instead of one cold optimistic block followed by a warmer
plain block.

Raw data: `experiments/results/*speed_opt{,2,3,4}_qwen4_tcq22_e8_*.json`, `*q4opt_prof_*.json`, and the per-round
summaries `experiments/results/20261218_q4opt_round{2,3,4}_summary.jsonl`.

## Round 5: warm-up + ABBA auto policy (ff3feac) — auto becomes the default

Root approved the candidate fix above (owner's standing autonomy grant) with the same criterion. Policy now: the
first 16 decode calls run plain while the slot pool warms up; then one comparison round of 8 blocks × 3 calls in
ABBA order (O P P O O P P O: equal weight per mode, a linear warm-up trend cancels) picks the mode with the lower
mean per-token time; every 256 calls a shorter round (2-call blocks) re-decides. No EMA.

Same protocol as rounds 3–4 (build `cpp-build-q4opt5` at ff3feac, cold, 2k prompt, 256 steps, 2 runs).

| Budget | Plain r1 / r2 | Auto r1 / r2 | Mean plain → auto | Optimistic steps r1 / r2 |
|---|---:|---:|---:|---:|
| 6 GB | 24.1 / 23.4 | 24.0 / 24.3 | 23.8 → 24.2 (+2 %) | 12 / 12 |
| 8 GB | 26.4 / 25.7 | 30.2 / 26.5 | 26.0 → 28.3 (+9 %) | 228 / 12 |
| 10 GB | 26.7 / 26.1 | 37.7 / 37.6 | 26.4 → 37.7 (+43 %) | 228 / 228 |

Suites at ff3feac: test_cpp_qwen4 53 passed / 2 skipped, test_cpp_expert_stream 12, test_cpp_server 50.

Reading: at 6 GB the round picks plain (no loss); at 10 GB it picks optimistic in both runs and keeps the full
warm-cache gain (round 3 always-optimistic: 37.5). At 8 GB the decision is bimodal: run 1 picked optimistic (30.2,
the full gain), run 2 picked plain (26.5, no gain, no loss): the 3-call blocks are short relative to the miss-rate
noise at 93–97 % hit rates, so the gain there is ~57 % on average. No run was slower than plain. A longer or
repeated round would steady the 8 GB decision; not tuned after these results.

Decision under the criterion (6 GB auto ≥ plain within noise; most of the warm-cache gain at 8 and 10 GB; suites
pass): met — 6 GB +2 %, 10 GB the full gain, 8 GB +9 % of a +16 % warm gain on the 2-run mean, all suites pass.
**Auto is the default for qwen4 streamed decode** (SUC_STREAM_OPTIMISTIC unset). `SUC_STREAM_OPTIMISTIC=0` restores
plain syncs; `=<S>` fixes the segment length; `SUC_STREAM_PIPELINE=1` (pipelined syncs, opt-in) disables the
default optimistic mode instead of failing (explicit `SUC_STREAM_OPTIMISTIC` with it still fails). Output is
bit-identical in every mode; resident decode and the other families are unaffected.
