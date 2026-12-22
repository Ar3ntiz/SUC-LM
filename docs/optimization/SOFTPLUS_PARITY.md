# Gated DeltaNet softplus parity fix (branch `fix-softplus-parity`)

**Change.** `cpp/metal/suc_qwen4_kernels.metal`: `q4_softplus` / `q4_log1p` use `metal::fast::exp` / `metal::fast::log`
instead of `precise::`. Python's `nn.softplus` is `mx.compile`d and MLX's JIT kernel evaluates `LogAddExp`'s
`metal::exp` / `metal::log` as the fast variants, so the decay g = exp(−exp(A_log) · softplus(a + dt_bias)) of
`q4_delta_prep` (and `q4_delta_prep_rows`, the batched prefill) differed from the Python runtime by 1 ulp in most
heads of real checkpoints. g multiplies the recurrent state, which is zero at the first token: the difference shows
from the second decoded token on. Affected graphs: `qwen3_5` and `qwen4_exp` (Qwen3.8-27B, Qwen3.8-Flash-Next); no
other family uses these helpers. Found on Qwen4-35B-A3B (branch `qwen4-moe-cpp`), where it broke decode parity.

**Regression test.** `tests/unit/test_softplus_parity.py` compiles the two helpers exactly as they stand in the
.metal file and compares softplus and g with the Python expression on 300 009 inputs: passes on this branch; on
main 957ee2e it fails (173 548 of 300 009 inputs differ).

**Evidence** (Mac Studio M1 Ultra, 2026-12-13, results in `experiments/results/`; main = 957ee2e built in a
detached worktree, fix = this branch; the files are the published SUC1 files of the main checkout, read only;
no speed measurement):

| Check | main 957ee2e | fix |
|---|---|---|
| Qwen3.8-27B side8, C++ decode vs Python runtime (`scripts/cpp_python_parity.py`, 3 prompts × 32 greedy steps; `…_cpp_parity_qwen3.8_27b_side8_main957`, `…_fixsp`) | hidden 6.5–10.5 % bit-identical, logits 25–34 %, KL(Python‖C++) max 1.9e-3, free greedy diverges after 4–8 tokens | hidden + logits **100 %** bit-identical, greedy 32/32 on every prompt |
| Qwen3.8-27B side8, C++ KL vs stored BF16 reference (`scripts/efficiency_reference_kl.py --model q27`, 16 × 512 rows, batched prefill chunk 512; `20261213T095225Z_eff_reference_kl_q27`) | KL mean 0.02303, p95 0.0696, top-1 94.95 % | KL mean 0.02318, p95 0.0682, top-1 94.83 % |
| Qwen3.8-Flash-Next side8, same KL, experts streamed (`--expert-budget 24G`, both binaries; the model does not fit resident next to the L6 job; `20261213T101307Z_eff_reference_kl_streamed24g_q38`) | KL mean 0.0583, p95 0.264, top-1 91.37 % | KL mean 0.0653, p95 0.289, top-1 91.29 % |
| Qwen3.8-Flash-Next side8, C++ decode vs Python runtime | pending: the Python runtime holds the 96 GB model resident, which does not fit next to the LittleBit L6 QAT job; rerun `scripts/cpp_python_parity.py` when the Studio is free | pending |

The 2-row rerun of the main binary against itself is bit-identical (the C++ runs are deterministic), so the before /
after differences are the fix, not noise.

**What changes for users.** The C++ engine (CLI, `suc1-server`, SUC Studio app) produces different logits / tokens
for Qwen3.8 files from the second token on — now equal to the Python reference runtime, as the project rule
requires. Qwen3.8-27B: KL vs BF16 +0.7 % relative (9 of 16 rows higher, largest row change 0.002), i.e. unchanged.
Qwen3.8-Flash-Next: KL mean +12 % (0.0583 → 0.0653), but driven by two rows (row 1 +0.063, row 11 +0.023; consistent with a 1-ulp change of g
flipping a near-tied expert choice whose divergence then cascades through a 512-token row, not verified); the median per-row change
is +0.0026, 11 of 16 rows higher (sign test p ≈ 0.2), p95 0.264 → 0.289, top-1 91.37 → 91.29 %. 16 rows (all the
stored reference has) cannot separate this from routing noise; the fixed engine is the one that matches the Python
runtime on which every published quality number was computed.
`docs/compression_report.md` is not affected: its KL / PPL columns come from the Python runtime of `suc compress`
(0.023 for 27B side8, 0.060 for Flash-Next side8), which this change does not touch; the 27B C++ values round to the
published 0.023 before and after; for Flash-Next the C++ value (streamed protocol, not the published resident one) moves from 0.058 to 0.065 around the published 0.060. `docs/optimization/REFERENCE_KL.md` (engine 1.4.7 qualification) lists q27 0.02340
for its candidate 24b2ad7; main 957ee2e already measures 0.02303 on the same protocol before this fix (a later main
change, not investigated here).
