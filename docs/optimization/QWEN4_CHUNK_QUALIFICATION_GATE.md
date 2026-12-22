# Qwen4-35B-A3B (qwen4_moe) chunk 64 vs 1024 — predeclared gate

Written and committed before any qualification run. Owner decision (2026-12-18): qualify chunk 1024 vs 64 on Qwen4
("Qualifica su Qwen4"). Until this qualification decides, the server / app chunk default for qwen4_moe stays 64; a
default changes only after the owner confirms the verdict.

## Protocol (October method, docs/optimization/QWEN_CHUNK_QUALIFICATION.md, unchanged)

- Suite `experiments/eval/suite_hard20.json` (sha256 a7296a67a4cf, 120 cases: ARC-Challenge, BBH, GSM8K, LongCtx,
  MATH, MMLU-Pro), its per-case think flags and budgets, `think_reply_reserve: 256`, seed 12345, greedy decoding,
  same stop ids / grading (`suc eval`, suc.evaluation.answers).
- Paired systems on the same binary and the same SUC1 file: `chunk64_reference` (`--chunk 64`) and
  `chunk1024_candidate` (`--chunk 1024`), all other flags default.
- Files, in order: (1) trained tcq22_e8 (`l6t_qwen4_tcq22e8_trained.suc1`, sha256 34d668f1…), config
  `experiments/configs/eval_chunk_qual_qwen4_tcq22e8.yaml`; (2) side8, config
  `experiments/configs/eval_chunk_qual_qwen4_side8.yaml`, if (1) finishes in reasonable time.
- Experts resident. Streamed prefill and decode are bit-identical to resident at the same chunk (parity tests in
  tests/unit/test_cpp_qwen4.py: `test_streamed_fast_prefill_expert_groups_match_resident`,
  `test_streamed_decode_pipelined_bit_identical`), so the grades hold for streaming too; resident is faster.
- Recorded per file: grades by source, paired candidate wins / losses (case ids), execution errors, identical
  outputs, answer agreement, timing.

## Gate (same rule as October, PROGRESS.md Q1)

"Reject a policy that loses overall correct answers, introduces errors, or shows a significant paired regression; an
inconclusive result is not proof of equivalence." Operationally, per file, chunk 1024 passes only if all hold:

1. passed(chunk1024) >= passed(chunk64) over the 120 cases (no-loss criterion; equivalently losses <= wins);
2. chunk1024 has no execution errors and no ungraded case that chunk64 graded;
3. no significant paired regression: the exact one-sided sign test on the discordant cases (losses vs wins) does not
   reject at p < 0.05. (Implied by 1 whenever 1 holds; listed because October listed it.)

No re-runs, threshold changes or case exclusions after seeing results. A pass is an engineering acceptance under the
no-loss criterion, not evidence of statistical equivalence.

## Recommendation rule

Quality is the same for resident and streamed runs at a given chunk (bit-identical), so the gate decides quality for
both; the choice between "streaming only" and "overall" is about where the speed gain matters. Measured cold, 2k
prompt, trained tcq22_e8 (round 2, 2026-12-18): streamed 6 GB total TTFT 6.2 s at chunk 1024 vs 22.5 s at chunk 64;
10 GB 5.3 s vs 17.9 s.

- Both files pass: recommend chunk 1024 for qwen4_moe overall (resident and streamed server / app profiles).
- tcq22_e8 passes, side8 not run: recommend chunk 1024 for qwen4_moe streaming (largest TTFT gain), overall
  pending side8.
- tcq22_e8 passes, side8 fails: no family default; chunk 1024 only for the qualified file.
- tcq22_e8 fails: no change; explicit `--chunk` stays supported.
