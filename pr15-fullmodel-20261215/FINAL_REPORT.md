# PR-15 — full-model results

Verified 2026-12-15T10:42:21.101508+01:00, Europe/Rome. Author /root, technical owner of this PR only.

### Full-model native batch comparison — 15 December 2026

This is a new full-model comparison on **main `ea20e49577b9e4b9e2990553bb8dcd9e7ef54c89`**, fetched before the campaign, versus that main plus this PR, local candidate **`aca0e3a9f1a63c9d405928e1b831e557069883fc`**. The three contribution files are byte-identical to the previously published `d98e3c3a` files. The earlier component timings above retain their original dates and runtime.

The test uses `sglang.benchmark.model_batch` (the native static-batch benchmark), TP1, the Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8 checkpoint at revision `bd6e49d9abfe0ce1da53a45593daaee83580035b`, 64 input tokens and 128 output tokens, with `SGLANG_ROCM_OPT_QWEN4_FUSED_HC=1`. Decode graphs are **full**, prefill is eager. Budgets are 32,768 tokens, 128 requests and 640 Mamba slots; Quark and Mamba BF16, without speculative decoding or simulated acceptance.

Three **A–B–B–A blocks** ran on three exclusively allocated MI355X/gfx950 GPUs of the same node. Each block kept A and B on the same physical GPU and used four fresh processes. The three blocks ran concurrently on distinct GPUs and share host power and memory resources; they are not independent node replications or a single-copy HTTP-serving or AgentX measurement. Each process ran one warmup and three measured repetitions for all 14 cases. Case order alternated across positions, balanced between A and B. **All 12 measurement processes and all 504 samples completed.** Performance processes have no model-output observers, tensor copies or numerical comparisons; native timing is used unchanged. The HC compiled-configuration count did not change during measured cases. A log audit found no visible late-compile markers in those segments; it does not observe every compiler cache or asynchronous operation.

For each process/case, the median of its three repetitions is used. Within a block, A is the mean of A1/A2 and B the mean of B1/B2. The table reports medians across three blocks and observed block ranges, not confidence intervals. Positive time reduction means less elapsed time. Absolute A and B medians are computed separately; the paired percentage is the median of the three within-block percentages, **not the ratio of the displayed absolute medians**. These summaries can have different signs when blocks vary (as at batch 64); the paired block table below retains the actual A/B comparisons. Overall throughput follows the native benchmark's input-plus-output token accounting; decode throughput is separately available in the raw summary.

| Batch | Main total (s) | PR total (s) | Median time reduction | Block range | Main / PR decode step (ms) | Main / PR overall tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.8724 | 0.8828 | -1.125% | -1.691–-0.842% | 6.085 / 6.126 | 220.1 / 217.5 |
| 63 | 1.9365 | 1.9383 | +0.120% | -0.975–+0.209% | 14.546 / 14.505 | 6246.7 / 6243.6 |
| 64 | 1.9264 | 1.9078 | -0.222% | -2.476–+1.007% | 14.490 / 14.382 | 6378.8 / 6443.5 |
| 65 | 2.0221 | 2.0834 | -2.865% | -4.521–-1.806% | 15.206 / 15.579 | 6171.9 / 6001.9 |
| 79 | 2.0888 | 2.1461 | -2.676% | -3.651–-0.777% | 15.702 / 16.063 | 7261.4 / 7084.1 |
| 80 | 2.0740 | 2.1241 | -2.545% | -2.627–-0.021% | 15.605 / 15.955 | 7406.0 / 7240.5 |
| 81 | 2.1679 | 2.2129 | -0.876% | -3.456–+0.163% | 16.284 / 16.650 | 7173.7 / 7043.1 |
| 95 | 2.2854 | 2.3225 | -2.416% | -2.590–+0.542% | 17.118 / 17.277 | 7984.0 / 7861.5 |
| 96 | 2.2406 | 2.2317 | +0.217% | -0.625–+0.809% | 16.653 / 16.674 | 8227.4 / 8260.8 |
| 97 | 2.3680 | 2.3862 | -0.765% | -1.091–+0.808% | 17.693 / 17.879 | 7864.9 / 7808.5 |
| 111 | 2.4622 | 2.4562 | +0.136% | -0.423–+2.060% | 18.407 / 18.269 | 8656.3 / 8679.5 |
| 112 | 2.4235 | 2.4273 | -0.207% | -0.491–+0.148% | 18.055 / 18.131 | 8873.2 / 8860.2 |
| 113 | 2.5095 | 2.5179 | -0.684% | -1.693–+0.488% | 18.692 / 18.807 | 8645.6 / 8618.8 |
| 128 | 2.5858 | 2.6064 | -0.882% | -1.031–+0.016% | 19.253 / 19.322 | 9504.7 / 9429.7 |

**Outcome: this campaign does not establish a stable full-model speedup.** At the primary batches 64/80/96/112, median paired total-time reductions are -0.222% / -2.545% / +0.217% / -0.207%. At batch 80 the candidate takes more total time in all three blocks. Other primary batches have mixed signs. B2/B1 drift is larger than several paired effects and is retained below. The campaign supports HC correctness on the checked inputs and graph reachability; it does not justify promoting component savings into a model-level gain. The observed slowdowns merit attention, but this protocol does not isolate their cause from process/order/runtime variation.

#### Numerical scope and graph reachability

All **38 registered HC tests passed**, none skipped, on the updated candidate. Official pre-commit checks passed without modifying the three source files. Separate probes ran the full main and candidate models. The candidate's own outputs were returned to and consumed by the model; `2895` HC mix/combine checks were byte-identical to pristine main HC on identical owned model inputs and packed weights. Probe graph copies were updated by replay and checked afterwards; probe timings are excluded from the table.

Independent whole-model bitwise equality is **inconclusive_due_to_main_repeatability**. Earlier baseline A/A diagnostics found different first-MoE outputs even with fixed inputs and unchanged registered parameters/buffers. The historical whole-model bitwise gate remains inconclusive and is not relabeled as passed. The HC same-input result isolates this PR's arithmetic on the observed calls; it does not certify full-model GSM8K accuracy. No accuracy score or serving throughput is claimed here.

Every measured probe case used a decode graph for all 127 decode forwards. These are the observed graph buckets and selected HC schedules; capture counts are not replay-call counts:

| Requested batch | Replayed graph bucket | Selected HC schedule captured |
|---:|---:|---|
| 1 | 1 | No |
| 63 | 64 | Yes |
| 64 | 64 | Yes |
| 65 | 72 | No |
| 79 | 80 | Yes |
| 80 | 80 | Yes |
| 81 | 88 | No |
| 95 | 96 | No |
| 96 | 96 | No |
| 97 | 104 | No |
| 111 | 112 | Yes |
| 112 | 112 | Yes |
| 113 | 120 | No |
| 128 | 128 | No |

The selected schedules are therefore reachable with graphs enabled, including requested batches 63/79/111 that replay buckets 64/80/112. This answers reachability separately from model-level speed. The numerical observer preserves the eager and graph-updated HC values checked after each case; it does not compare every HC output of every decode step.

#### Block variation, including 96 rows

| Batch | GPU / block | Main (s) | PR (s) | Time reduction | A2 vs A1 drift | B2 vs B1 drift |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0 | 1.927234 | 1.907833 | +1.007% | -0.578% | -3.976% |
| 64 | 1 | 1.901099 | 1.905320 | -0.222% | +0.951% | -1.303% |
| 64 | 2 | 1.926390 | 1.974085 | -2.476% | +0.153% | -7.646% |
| 80 | 0 | 2.069755 | 2.124120 | -2.627% | -0.381% | -6.906% |
| 80 | 1 | 2.087071 | 2.140185 | -2.545% | -2.105% | -8.175% |
| 80 | 2 | 2.074036 | 2.074478 | -0.021% | -0.754% | -3.689% |
| 96 | 0 | 2.240560 | 2.222442 | +0.809% | -2.030% | -0.259% |
| 96 | 1 | 2.241638 | 2.255658 | -0.625% | -3.242% | -2.251% |
| 96 | 2 | 2.236600 | 2.231739 | +0.217% | -3.291% | -2.848% |
| 112 | 0 | 2.430044 | 2.435084 | -0.207% | -0.314% | -2.537% |
| 112 | 1 | 2.415461 | 2.427320 | -0.491% | -2.135% | -2.129% |
| 112 | 2 | 2.423539 | 2.419952 | +0.148% | -0.960% | -2.463% |

The 96-row result above belongs to the complete model in this runtime. The earlier controlled component diagnostic and its limitations remain separate. A2/A1 and B2/B1 drift are reported rather than hidden; a small signed difference comparable with this variation is not sufficient for a general speedup claim.

Runtime: derived image `sha256:7bcd3ee3429c9902b3577d30c429d87dc74afdd9c1ed60748097a32c7921abe7`, based on the 14 December ROCm nightly `sha256:ebb7f903b58a2a0bc8500ee9857d039709e2de491fd1e838bf2cac763497b164`, with only the already documented upstream HIP TileLang 6551/#3547 compatibility hunk. No common SGLang engine changes were added. Hardware UUIDs and per-process runtime/config/source fingerprints are preserved. The final snapshot SHA256 is `2986b67026f8fc8dce0225f3effff506971f5b0bd74e9eb99a6ed5ec891eaebb`; `218` files were copied and individually verified, with zero omissions. This is local validation, not a repository CI pass or an official-nightly/SA recipe claim.

Reproduction settings: seed7100, identical synthetic token IDs from `numpy.random.default_rng(7100 + batch*10000 + 64).integers(0,10000,size=(batch,64),dtype=numpy.int32)`, the 14 batch sizes in the table, one warmup and three repetitions per fresh process, three ABBA blocks. Set `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4`, HC enabled, `SGLANG_USE_AITER=1`, `SGLANG_ROCM_GFX950_HC=0`; use the pinned model/commits/image and full decode graphs. Run the native benchmark separately in each arm; keep numerical probes out of timing.



