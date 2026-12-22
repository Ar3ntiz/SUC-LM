# Qwen4-35B-A3B (qwen4_moe) paired hard-suite qualification, chunk 64 vs 1024

Gate and recommendation rule predeclared in `QWEN4_CHUNK_QUALIFICATION_GATE.md` (commit 0ebebf4, before any run);
October method of `QWEN_CHUNK_QUALIFICATION.md` unchanged. Suite `suite_hard20` (120 cases, sha256 a7296a67a4cf),
greedy, seed 12345, `think_reply_reserve: 256`, same binary (`~/suc-local/cpp-build-q4opt3`, branch
`qwen4-moe-cpp`) and same SUC1 file per pair, experts resident, M1 Ultra, run sequentially on 2026-12-18.

Streamed prefill and decode are bit-identical to resident at the same chunk (parity tests in
`tests/unit/test_cpp_qwen4.py`), so these grades hold for SSD expert streaming too.

Sources: `experiments/results/20261218T144337Z_eval_chunk_qual_qwen4_tcq22e8.json` (git 035c5a4) and
`experiments/results/20261218T161705Z_eval_chunk_qual_qwen4_side8.json` (git 5b3695e).

## Scores

| Source | tcq22_e8 chunk 64 | tcq22_e8 chunk 1024 | side8 chunk 64 | side8 chunk 1024 |
|---|---:|---:|---:|---:|
| ARC-Challenge | 20/20 | 19/20 | 19/20 | 20/20 |
| BBH | 18/20 | 20/20 | 20/20 | 17/20 |
| GSM8K | 18/20 | 18/20 | 18/20 | 17/20 |
| LongCtx | 16/20 | 17/20 | 20/20 | 20/20 |
| MATH | 11/20 | 12/20 | 16/20 | 16/20 |
| MMLU-Pro | 10/20 | 12/20 | 12/20 | 13/20 |
| **Total** | **93/120** | **98/120** | **105/120** | **103/120** |

| Paired | tcq22_e8 | side8 |
|---|---:|---:|
| Candidate (1024) wins / losses | 9 / 4 | 4 / 6 |
| Execution errors, ungraded | 0, 0 | 0, 0 |
| Identical outputs | 47/120 | 35/120 |
| Answer agreement | 84.9 % | 89.2 % |
| One-sided sign test, regression p | 0.954 | 0.377 |
| Suite time chunk 64 → 1024 | 3838 s → 2241 s | 3412 s → 2100 s |

tcq22_e8 wins: math500/counting_and_probability/765, math500/geometry/283, mmlu_pro/8195, mmlu_pro/9373,
mmlu_pro/4270, mmlu_pro/12209, bbh/causal_judgement-118, bbh/causal_judgement-1, longctx/2hop_distract-16k-r3.
Losses: math500/counting_and_probability/1003, mmlu_pro/9135, mmlu_pro/8625, arc_challenge/MCAS_2004_8_7.

side8 wins: mmlu_pro/11993, mmlu_pro/1803, mmlu_pro/8080, arc_challenge/MCAS_2014_8_16. Losses: gsm8k/test-1122,
mmlu_pro/9373, mmlu_pro/4271, bbh/causal_judgement-18, bbh/causal_judgement-118, bbh/causal_judgement-120.

## Gate verdict

- tcq22_e8 (trained): **pass** — 98 >= 93, no errors / ungraded, no significant regression.
- side8: **fail** on criterion 1 (103 < 105); criteria 2 and 3 hold (no errors, p = 0.377).

Neither result is statistically significant in either direction. The swings (+5 on one file, −2 on the other, with
overlapping case ids such as bbh/causal_judgement-118 and mmlu_pro/9373 flipping in opposite directions) are the
same size as the October Qwen3.8 result (100 vs 98) and look like greedy-path noise from a different accumulation
order, not a chunk effect. That does not change the verdict: the no-loss criterion was fixed in advance.

## Recommendation (predeclared rule, case "tcq22_e8 passes, side8 fails")

No family default: the qwen4_moe server / app chunk default stays 64. Chunk 1024 is qualified only for the trained
tcq22_e8 file, where it may be enabled per file (resident and streamed). Explicit `--chunk` stays supported. Any
change to a shipped default still needs the owner's confirmation.

## Automatic per-file selection (server and app)

Owner decision after the verdict: the server / app pick the chunk per file automatically from these qualification
results (approved for these two files only; no family-wide default). The chunk changes outputs, so it is never chosen
from runtime timings.

- Registry: `kQualifiedChunks` in `cpp/include/suc/prefill.hpp`, keyed by the SHA-256 stored in the SUC1 footer
  (read when the file is opened, no hashing of the payload) plus the file size. Model files are not modified.

  | File | Footer SHA-256 | Size (bytes) | Chunk |
  |---|---|---:|---:|
  | Qwen4-35B-A3B trained tcq22_e8 | c8d02faebcdffe4275b7b3bc5cc5494487c74068c4e4c249e889fef5cadb198b | 22240939008 | 1024 |
  | Qwen4-35B-A3B side8 | d1911cc67b3517afa90a1e042a6ba3e153b690715cdabb3fcd70ac3bfa2c1cc3 | 31491241664 | 64 |

- `service_prefill_chunk_for_file` (suc1-server and the SUCStudio engine, qwen4 graphs): a listed file's chunk
  replaces the service default for batched, non-exact prefill; any other file keeps the service default (64); an
  explicit `--chunk` (also as an app runtime argument) always wins; `--prefill exact` / `token` are unchanged; the
  opt-in adaptive history prefill keeps its own schedule. The CLI (`suc1-generate`) is unchanged.
- The server / engine logs the choice at load: `prefill chunk N (qualified for this file | service default |
  --chunk | adaptive history prefill)`.
- Tests: `cpp/tests/test_main.cpp` (registry: tcq22_e8 → 1024, side8 → 64, unknown / size mismatch → 64, explicit
  chunk wins, exact / token prefill unchanged); `tests/unit/test_cpp_server.py::test_unqualified_file_service_chunk`
  (tiny unlisted qwen4_moe file → 64, `--chunk` wins) and `::test_qualified_chunk_per_file` (`model` marker:
  the real files, resident and streamed, with and without `--chunk`).
- Adding a file requires a passed qualification under the same predeclared gate.
