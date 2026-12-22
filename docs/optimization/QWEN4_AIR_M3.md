# Qwen4-35B-A3B on a 16 GB MacBook Air M3

Raw data: `experiments/results/20261218T201937Z_air_m3_qwen4_tcq22e8_trained.json` and `..._side8.json`.
MacBook Air M3, 16 GB, macOS 26.7.4, on AC power, other apps open but the machine idle (every run
waited for ≥ 300 s HID idle). Build: `suc1-generate` from `qwen4-moe-cpp` 9251a54 (clang, cpp/build.sh) in
`~/suc-local/q4air/build`. Files copied to the Air's SSD and verified by SHA-256: trained tcq22_e8 34d668f1…
(footer c8d02fae…, i.e. the 1024 entry of the qualified chunk registry, no change needed), side8 4067166a… (footer
d1911cc6…). Cold runs: page cache evicted before each run (scripts/page_cache.py), 2048-token speed prompt (the
same ids as the Studio runs), 256 decode steps, CLI default chunk 1024, greedy. Budgets are named by total GPU memory
like the Studio runs (dense weights ≈ 4.6 GB for tcq22_e8 + expert slot pool, `--expert-budget` 0.81 / 1.88 /
3.98 GB); a 4 GB total is below the dense weights, so the smallest point is 5.4 GB.

## tcq22_e8 trained (22.2 GB file)

| Total GPU memory | Expert hit rate | Decode tok/s plain r1 / r2 | Decode auto r1 / r2 | TTFT r1 / r2 (plain; auto) | Process peak footprint |
|---|---:|---:|---:|---:|---:|
| 5.4 GB | 0.836 | 5.5 / 6.7 | 5.3 / 6.7 | 17.0 / 11.4 s; 15.7 / 13.8 s | 2.9 GB |
| 6.7 GB | 0.923 | 11.3 / 15.5 | 12.9 / 15.2 | 23.4 / 11.4 s; 15.8 / 13.6 s | 4.2 GB |
| 8.9 GB | 0.973 | 17.4 / 17.4 | 17.5 / 17.7 | 23.5 / 14.2 s; 13.9 / 20.0 s | 6.5 GB |

The process footprint excludes the GPU-mapped file views (2.7 GB) and the 10.9 GB of n-gram tables read row by row
from the page cache. Run 1 of each pair ran while macOS paged out the other apps: system swap grew from 2.6 to
~8 GB, memory pressure reached warning (critical once, 8.9 GB plain r1), and decode / TTFT are depressed. Run 2 had
no swap-outs at 5.4 / 6.7 GB and normal pressure; at 8.9 GB a few swap-outs remained. Run 2 is the representative
figure. TTFT varies 11–24 s with the system's memory state and does not depend on the decode mode.

Optimistic decode (default auto): on the M3 the comparison round picks plain at every budget (12 optimistic steps =
the round only); GPU ms per token is the same in both modes (r2: 82.5 vs 85.1 at 5.4 GB, 39.8 vs 39.9 at 6.7 GB,
38.8 vs 38.9 at 8.9 GB), so auto neither helps nor hurts here. On the M1 Ultra it gives +43 % at 10 GB
(QWEN4_OPTIMISTIC_DECODE.md); the M3's lower decode rate is bound by the expert reads and the per-token CPU n-gram
rows, not by host syncs.

Resident: does not fit. Without `--expert-budget` the run fails after 46 s with
`kIOGPUCommandBufferCallbackErrorOutOfMemory`; memory pressure critical, 3 % free (the GPU wired limit was not
changed: it needs sudo).

Chat smoke (6.7 GB, `--chat --no-think --stop-eos`, greedy): Italian and English prompts answered coherently
(photosynthesis in three Italian sentences; "Canberra"; a Python reverse-string function with docstring). Decode
5–7 tok/s on these short cold generations.

Output agreement with the Studio (same file, same prompt): the Air is self-consistent (identical tokens and
prefill logits sha at every budget and mode, as on the Studio), but the greedy continuation of the 2k prompt
departs from the Studio's at token 2; chat: one of three identical, the others depart at tokens 57 and 12. Per-token
NLL of the 2048-token prompt (teacher-forced, bf16 activations):

| Comparison | mean abs ΔNLL | max abs ΔNLL | mean NLL |
|---|---:|---:|---:|
| Air bf16 vs Studio bf16 | 0.132 | 1.42 | 3.2948 vs 3.2952 |
| Air bf16 vs Air f32 | 0.158 | 3.01 | 3.2948 vs 3.2957 |
| Studio bf16 vs Air f32 | 0.151 | 2.42 | 3.2952 vs 3.2957 |

The Air–Studio difference is of the same size as the bf16-vs-f32 activation difference on either machine and the
mean NLL agrees to 0.0004 nats: GPU-family rounding differences (M3 vs M1 Ultra), not an Air-specific error.
Separate finding: `--dtype f32` on the Studio M1 Ultra gives mean NLL 3.838 (Air f32: 3.2957), i.e. the f32
activation path is wrong on M1 Ultra for this model; not investigated here.

## side8 (31.5 GB file, if time permitted)

| Total GPU memory | Expert hit rate | Decode tok/s plain r1 / r2 | Decode auto r1 / r2 | TTFT range |
|---|---:|---:|---:|---:|
| 7.9 GB (`--expert-budget` 1.88 GB) | 0.841 | 5.6 / 5.6 | 5.6 / 5.5 | 16–18 s |
| 10.1 GB (3.98 GB) | 0.917 | 9.2 / 10.7 | 9.7 / 9.0 | 22–27 s |

side8's dense part is larger (≈ 6 GB), so the same expert budgets give larger totals and lower hit rates than
tcq22_e8; swap-outs and warning-level pressure occurred in most side8 runs. Auto again picks plain. Identical output
across all eight runs.

## Notes

- The temporary model copies on the Air were deleted after the runs; build, scripts and per-run JSONs stay in
  `~/suc-local/q4air`.
- On a 16 GB Air the practical setting for tcq22_e8 is a 6.7–8.9 GB total (`--expert-budget` 1.9–4 GB): ~15–17 tok/s
  decode once the system has settled, TTFT ~11–14 s for 2k tokens.
