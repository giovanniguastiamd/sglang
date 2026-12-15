# PR-15 full-model validation, 15 December 2026

This directory preserves the 504 timing samples, pinned protocol, numerical/graph summary and analysis for SGLang PR #55094. It is supporting evidence in a separate branch of the author's fork; these files are not additions to the contribution branch.

See FINAL_REPORT.md for results, limitations and physical-device matching. Three ABBA blocks ran concurrently on distinct GPUs of the same node. Numerical probes and performance measurements used separate processes. Whole-model bitwise equality remains inconclusive; no GSM8K accuracy, HTTP serving, official CI or SA recipe pass is claimed.

Reproduction uses the native sglang.benchmark.model_batch timer via the exact preserved worker. Pin the main/candidate commit, model revision and derived image in reproduction/plan.json. Export main to /work/checkouts/A and the same source with only the three PR files to /work/checkouts/B. Preserve LF source bytes and verify reproduction/source_manifest.json. Mount this reproduction directory at /work/package and the pinned model snapshot at the plan's model_path. Use the plan's fixed environment, OMP_NUM_THREADS=4, MKL_NUM_THREADS=4, and expose exactly one assigned MI355X to each process. Each new physical GPU requires its observed Torch UUID in its own plan; this is a documented identity substitution, not a workload change.

For each assigned GPU, run four fresh processes sequentially in A/B/B/A order, with position 0/1/2/3 and round 0/1/2 for the three blocks. Output directories must be new. Example within the container:

```sh
python /work/package/worker.py --plan /work/package/plan-gpu0.json --checkout /work/checkouts/A --output /work/results --arm A --mode performance --round 0 --position 0
```

Change only checkout, arm, position and new output mount for the other three processes. Do not attach numerical observers to timing runs. The worker preserves all native arguments, input hashes, effective graph/budget configuration, runtime and source fingerprints. It runs one warmup plus three repetitions for each of 14 batch cases; alternate positions reverse case order. Use analyze.summarize on the 12 raw result records and the pinned plan to reproduce the performance rows. The checked summary takes per-process medians, then averages A1/A2 and B1/B2 within each block and reports median and range over the three blocks. Ranges are observed, not confidence intervals.

All timing raw files are included. The larger probe tensors, full logs and lossless terminal archive were copied and individually hash-verified on the author's PC; their archive identity is in FINAL_VALIDATION.json. Public graph/parity summaries do not claim to contain all numerical probe tensors.
