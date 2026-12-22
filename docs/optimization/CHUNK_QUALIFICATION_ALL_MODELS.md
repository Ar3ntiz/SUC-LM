# Server / app prefill chunk 1024 on every chosen SUC1 file — results

Gate predeclared in docs/optimization/CHUNK_QUALIFICATION_ALL_MODELS_GATE.md (committed before the first run). Suite
`suite_hard20` (120 cases), greedy, paired reference (the file's service default chunk) vs `--chunk 1024` on the same
frozen binary (`~/suc-local/cpp-build-eam-qual`, engine-all-models 2ab55fc / 6ab4237 C++ sources) and the same file,
experts resident, M1 Ultra. Configs `experiments/configs/eval_chunk_qual_*.yaml`.

## Results

| File | Reference | passed ref / 1024 | Wins / losses | Sign test p | Errors / ungraded (1024) | Identical outputs | Answer agreement | Time ref / 1024 (s) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-8B | 64 | 92 / 92 | 0 / 0 | 1.000 | 0 / 0 | 115 / 120 | 98.3 % | 3216 / 3250 | **pass** |
| Qwen3-30B-A3B | 64 | 87 / 87 | 0 / 0 | 1.000 | 0 / 0 | 118 / 120 | 99.2 % | 3423 / 3354 | **pass** |
| Qwen3.8-27B side8 | 64 | 89 / 89 | 0 / 0 | 1.000 | 0 / 0 | 112 / 120 | 99.2 % | 9335 / 9419 | **pass** |
| Qwen3.8-Flash-Next side8 | 64 | 100 / 98 (October) | 3 / 5 | — | 0 / 0 | 55 / 120 | — | — | fail (not re-run) |
| DeepSeek-V4-Flash tcq | 64 | 101 / 104 | 5 / 2 | 0.938 | 0 / 0 | 73 / 120 | 92.5 % | 13265 / 10781 | **pass** |
| GLM-5.3-Flash tcq | 512 | 100 / 101 | 1 / 0 | 1.000 | 0 / 0 | 100 / 120 | 97.5 % | 15333 / 15091 | **pass** |
| DeepSeek-V4-Flash tcq scales rw | 64 | 103 / 104 | 3 / 2 | 0.812 | 0 / 0 | 75 / 120 | 95.0 % | 13191 / 10830 | **pass** |
| GLM-5.3-Flash tcq scales rw | 512 | 96 / 97 | 1 / 0 | 1.000 | 0 / 0 | 102 / 120 | 98.3 % | 14913 / 14810 | **pass** |

Pass rate by source (chunk 1024, every passing file):

| File | ARC-Challenge | BBH | GSM8K | LongCtx | MATH | MMLU-Pro |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | 20 | 18 | 18 | 16 | 13 | 7 |
| Qwen3-30B-A3B | 20 | 17 | 16 | 14 | 13 | 7 |
| Qwen3.8-27B side8 | 18 | 18 | 17 | 20 | 12 | 4 |
| DeepSeek-V4-Flash tcq | 19 | 19 | 19 | 19 | 12 | 16 |
| GLM-5.3-Flash tcq | 18 | 17 | 19 | 20 | 16 | 11 |
| DeepSeek-V4-Flash tcq scales rw | 19 | 18 | 19 | 19 | 15 | 14 |
| GLM-5.3-Flash tcq scales rw | 18 | 18 | 18 | 20 | 15 | 8 |

Sources: `experiments/results/20261219T035814Z_eval_chunk_qual_qwen3_8b.{json,md}`,
`20261219T060333Z_eval_chunk_qual_qwen3_30b_a3b.{json,md}`, `20261219T112752Z_eval_chunk_qual_qwen38_27b_side8.{json,md}`,
`20261219T185034Z_eval_chunk_qual_ds4_flash_tcq.{json,md}`, `20261220T041609Z_eval_chunk_qual_glm53_flash_tcq.{json,md}`,
`20261222T015733Z_eval_chunk_qual_ds4_flash_tcq_scales.{json,md}`, `20261222T110913Z_eval_chunk_qual_glm53_flash_tcq_scales.{json,md}`;
Flash-Next: `20261019T030052Z_eval_efficiency_q38_chunks.json` (docs/optimization/QWEN_CHUNK_QUALIFICATION.md).

The three Qwen3 / Qwen3.8 files produce no discordant case at all: chunk 1024 changes 2–8 outputs per file (tokens differ, the
graded answer does not). A pass is an engineering acceptance under the no-loss criterion, not evidence of statistical
equivalence. The suite's total time is unchanged (resident runs: prefill is a small part of 120 generations); the
chunk's benefit is TTFT on long prompts, largest with streamed experts.

DeepSeek-V4-Flash tcq: discordant cases are wins `mmlu_pro/1695`, `mmlu_pro/9373`, `mmlu_pro/4270`, `mmlu_pro/8080`,
`longctx/3hop_reverse_distract-31k-r2` and losses `math500/geometry/283`, `math500/geometry/547`; 47 / 120 outputs
change (the most of any file). Its suite time drops 19 % (fewer generated tokens, 30368 vs 31949, plus faster prefill
on the long-context cases); this is one paired run, not a speed measurement. GLM-5.3-Flash tcq (reference 512, its
service default): one win, `longctx/2hop_distract-16k-r2`, no loss. Neither file is the L2 scales-trained file: both
are the tcq files listed in the gate (no trained DS4 / GLM file was final before the runs started). The DS4 result's
`git_commit` (65cb619) is the HEAD when the result was written: main was merged into the branch during the run; the
binary was the frozen `cpp-build-eam-qual` copy throughout, so the measured code is unchanged.

Scales-trained files (L2 tcq-scales-ds4-glm, final `_rw` re-exports; gate addendum of 2026-12-20 / 2026-12-21, files
verified by `suc1-inspect` before the runs, branch `chunk-qual-trained`): DeepSeek-V4-Flash tcq scales rw wins
`math500/intermediate_algebra/582`, `mmlu_pro/4270`, `longctx/3hop_reverse_distract-31k-r2`, losses `mmlu_pro/1695`,
`mmlu_pro/11613`; GLM-5.3-Flash tcq scales rw one win, `longctx/3hop_reverse_distract-31k`, no loss. The pass rates are
not a comparison between the tcq and scales-trained files (different files, one greedy run each; their KL is in L2's
reports). Both files live in L2's worktree until `tcq-scales-ds4-glm` is merged; their model cases skip where absent.

Run note: the first Qwen3-8B attempt was stopped 40 s after start (4 cases graded, both systems' outputs not yet
compared) to run the cold optimistic measurements first; the run above is a full restart with the same config and binary.

## Registry (`cpp/include/suc/prefill.hpp`, `kQualifiedChunks`)

| File | Footer SHA-256 | Size (bytes) | Chunk |
|---|---|---:|---:|
| Qwen3-8B | `50e844d0…fe5ae2` | 4,322,202,816 | 1024 |
| Qwen3-30B-A3B | `6781249b…9fbe61` | 15,931,959,808 | 1024 |
| Qwen3.8-27B side8 | `b98f8e0d…492f94` | 16,356,997,824 | 1024 |
| Qwen3.8-Flash-Next side8 | `0e783375…212b70` | 96,317,565,824 | 64 (records the October failure) |
| DeepSeek-V4-Flash tcq | `67c0f61b…48f1eb40` | 96,824,710,272 | 1024 |
| GLM-5.3-Flash tcq | `c0dcad58…edfd6a3d` | 98,999,031,424 | 1024 |
| DeepSeek-V4-Flash tcq scales rw | `8d3dd236…44927832` | 96,824,710,464 | 1024 |
| GLM-5.3-Flash tcq scales rw | `934d173a…52e173d6` | 98,999,031,680 | 1024 |

Wiring: until this round only the qwen4 graph's load path (qwen4_moe / qwen4_exp / qwen3_5) in suc1-server and the
SUCStudio engine consulted the registry. The qwen3 / qwen3_moe (`DenseEngine`), deepseek_v4 and glm5_next load paths
now read the footer key too, with the same rule (batched, non-exact prefill without `--chunk`) and the same load log
line (`prefill chunk N (--chunk | qualified for this file | service default | adaptive history prefill)`). CLI
unchanged. Tests: `cpp/tests/test_main.cpp` (registry entries, glm unknown → 512),
`tests/unit/test_cpp_server.py::test_unqualified_file_service_chunk` (tiny qwen4_moe / qwen3_moe / deepseek_v4 /
glm5_next files keep 64 / 64 / 64 / 512, `--chunk` wins) and `::test_qualified_chunk_per_file` (`model` marker: the
real files load with their recorded chunk).
