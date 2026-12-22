# Server / app prefill chunk 1024 on every chosen SUC1 file — predeclared gate

Written and committed before any run of this round. Owner request (2026-12-18, via the root session): extend the
per-file chunk qualification of Qwen4 (docs/optimization/QWEN4_CHUNK_QUALIFICATION.md) to every chosen SUC1 file that
is not qualified yet. The registry `kQualifiedChunks` in `cpp/include/suc/prefill.hpp` (key: SUC1 footer SHA-256 +
file size) gets an entry only from these results; service profiles only (suc1-server, SUCStudio engine), an explicit
`--chunk` always wins, the CLI policy is unchanged.

## Files

| # | File | Family | Service default | Config |
|---|---|---|---:|---|
| 1 | Qwen3-8B `compress_qwen3_8b_final/container/model.suc1` (4.32 GB) | qwen3 | 64 | `eval_chunk_qual_qwen3_8b.yaml` |
| 2 | Qwen3-30B-A3B `compress_qwen3_30b_a3b_final/.../Qwen3-30B-A3B.suc1` (15.9 GB) | qwen3_moe | 64 | `eval_chunk_qual_qwen3_30b_a3b.yaml` |
| 3 | Qwen3.8-27B side8 `compress_qwen3.8_27b_side8/.../Qwen3.8_27B_side8.suc1` (16.4 GB) | qwen3_5 | 64 | `eval_chunk_qual_qwen38_27b_side8.yaml` |
| 4 | DeepSeek-V4-Flash tcq `compress_deepseek_v4_flash_tcq/.../DeepSeek-V4-Flash_tcq.suc1` (96.8 GB) | deepseek_v4 | 64 | `eval_chunk_qual_ds4_flash_tcq.yaml` |
| 5 | GLM-5.3-Flash tcq `compress_glm5.3_flash_tcq/.../glm5.3_flash_tcq.suc1` (99.0 GB) | glm5_next | 512 | `eval_chunk_qual_glm53_flash_tcq.yaml` |

Not re-run: **Qwen3.8-Flash-Next side8** was qualified with this exact protocol in October
(`20261019T030052Z_eval_efficiency_q38_chunks.json`, docs/optimization/QWEN_CHUNK_QUALIFICATION.md): chunk 1024
failed, 98 vs 100 / 120. Under the no-re-run rule that verdict stands; it is recorded in the registry as a failed
file (its service default, 64) and not run again.

Order: 1, 2, 3, then 4 and 5. If L2's scales-trained DeepSeek-V4-Flash / GLM-5.3-Flash files are final before 4 / 5
start, those files are qualified instead of the tcq files above (same configs, file path and model revision changed
before the run; the footer key differs, so each needs its own entry). The decision of which file is run is taken
before its run, never after seeing a result.

## Protocol (unchanged from QWEN4_CHUNK_QUALIFICATION_GATE.md)

- Suite `experiments/eval/suite_hard20.json` (120 cases: ARC-Challenge, BBH, GSM8K, LongCtx, MATH, MMLU-Pro), its
  per-case think flags and budgets, `think_reply_reserve: 256`, seed 12345, greedy, same stop ids / grading
  (`suc eval`, suc.evaluation.answers).
- Paired systems on the same frozen binary (`~/suc-local/cpp-build-eam-qual`, copied once from the engine-all-models
  build after its suites passed; not rebuilt during the round) and the same SUC1 file: reference = the file's current
  service default chunk (`--chunk 64`; GLM-5.3-Flash `--chunk 512`, because `service_prefill_chunk` gives glm5_next 512,
  not 64), candidate `--chunk 1024`; all other flags default. Experts resident (streamed prefill / decode is
  bit-identical to resident at the same chunk for every streamed graph, so the grades hold for streaming too).
- Recorded per file: grades by source, paired candidate wins / losses (case ids), execution errors, identical outputs,
  timing. GPU jobs strictly sequential under `~/lb_locks/gpu_timing.lock` / `scripts/studio_wait_idle.sh`.

## Gate (per file, same rule as October and Qwen4)

Chunk 1024 passes only if all hold:

1. passed(1024) >= passed(reference) over the 120 cases (no-loss criterion; equivalently losses <= wins);
2. chunk 1024 has no execution errors and no ungraded case that the reference graded;
3. no significant paired regression: the exact one-sided sign test on the discordant cases does not reject at p < 0.05.

No re-runs, threshold changes or case exclusions after seeing results. A pass is an engineering acceptance under the
no-loss criterion, not evidence of statistical equivalence.

## Outcome rule

- Pass: an entry `{footer SHA-256, size, 1024}` in `kQualifiedChunks`.
- Fail: an entry with the file's service default (64; GLM 512), recording the decision; behaviour unchanged.
- A file whose run cannot complete (execution failure of the harness, not of a case) gets no entry and is reported.

## Addendum 2026-12-20: L2 scales-trained DeepSeek-V4-Flash tcq

Written and committed before its run. L2 (tcq-scales-ds4-glm) announced its scales-trained DeepSeek-V4-Flash tcq file
final after files 4 / 5 had run: `SUC-LM-tcqs2/experiments/artifacts/tcqs/DeepSeek-V4-Flash_tcq_scales.suc1`,
96,824,710,464 bytes, footer SHA-256 `e77218ef…d7c30c41` (stored footer digest, the registry key) (only the fp16 row scales of the tcq expert tensors differ from
file 4, plus qat_scales metadata). Its footer key differs, so it needs its own entry: it is qualified with the protocol
and gate above unchanged (config `eval_chunk_qual_ds4_flash_tcq_scales.yaml` = file 4's config with the file path
changed; reference `--chunk 64`, candidate `--chunk 1024`, same frozen binary `~/suc-local/cpp-build-eam-qual`, experts
resident). File 4's tcq entry stays. GLM-5.3-Flash scales-trained: the same addendum applies when L2 announces it final,
with file 5's config (reference 512). Runs take `~/lb_locks` locks atomically and start only after L2's chain has exited.

File identity of the DS4 tcq scales file (2026-12-20). Registry key = the footer digest field the C++ runtime reads at
load (`f.footer().sha256`, printed by `suc1-inspect` as `sha256 (footer)`, the SHA-256 of the file up to the footer):
`e77218efe4af3c4f98c5b7e1636a5d3a67365a893444356da94103fdc7d30c41`, with `suc1-inspect` (frozen `cpp-build-eam-qual`)
reporting `checksum OK` over the whole file. Other values, not registry keys: SHA-256 of the 64 footer bytes
`d785e748c36dc0e800d94238590cf5e3ac703e2724e56b42edfe6d09e3ad63b6`; value announced by L2
`ddf5cf36c21408226bb169443a10f3c81f21945f14669b7e955b4fd220e697a9` (SHA-256 of the whole file including the footer, as returned by `write_suc1_streaming` and logged by the export; confirmed by L2, same file, not rewritten).

Update 2026-12-21, before any run: the DS4 tcq scales file above (footer `e77218ef…`) is not final. L2 re-exports DS4 and
GLM after GLM training, keeping the original scales in the blocks that got worse (DS4 36 / 38 / 40; GLM 17 so far). Only
the final files L2 announces after that re-export and its KL are qualified; config file paths and the recorded footer
digests are updated to those files before their run. The `e77218ef…` file gets no entry.

Final files (L2, 2026-12-21, announced after the revert re-export and its KL; set before any run). Both verified with
`suc1-inspect` of the frozen binary (`checksum OK` over the whole file); keys = runtime footer digest:

| File | Path (`SUC-LM-tcqs2/experiments/artifacts/tcqs/`) | Size (bytes) | Footer digest | Reference | Config |
|---|---|---:|---|---:|---|
| DeepSeek-V4-Flash tcq scales rw | `DeepSeek-V4-Flash_tcq_scales_rw.suc1` | 96,824,710,464 | `8d3dd2360d52646a288d16c242b5853b8cd678cb105953ed170f141444927832` | 64 | `eval_chunk_qual_ds4_flash_tcq_scales.yaml` |
| GLM-5.3-Flash tcq scales rw | `glm5.3_flash_tcq_scales_rw.suc1` | 98,999,031,680 | `934d173a6149d333ac65dbba160e80c2b5623263e59fb7b5980b51fc52e173d6` | 512 | `eval_chunk_qual_glm53_flash_tcq_scales.yaml` |

The non-rw files (`e77218ef…`, `9834d183…`) are not candidates and get no entry. One queue, DS4 then GLM, under
`~/lb_locks/eam_qual.lock` taken atomically after L2's chain has exited.

Update 2026-12-22, after the runs: both final files were moved, unchanged, to
`~/Projects/SUC-LM/experiments/artifacts/tcqs/` on the Studio. The two configs keep the path used by the recorded runs.
