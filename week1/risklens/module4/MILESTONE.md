# Module 4 milestone — 11 December 2026

Standalone D4.1–D4.4 evidence is complete. This is a self-assessment, not an official grade. Module 5 integration and combined Stage 4 evaluation have not run.

## Actual comparison

| Arm | Format /25 | Mean cosine | Tensor GiB | FP16 ratio | p50 s | p95 s | Output tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| stage3_control | 24/25 | 0.9434 | 0.819 | 3.51 | 5.244 | 8.077 | 16.47 |
| fp16_reference | 24/25 | 0.9435 | 2.875 | 1.00 | 8.225 | 23.607 | 9.62 |
| q8 | 24/25 | 0.9413 | 1.528 | 1.88 | 6.941 | 8.892 | 12.60 |
| q4 | 24/25 | 0.9537 | 0.809 | 3.55 | 5.530 | 7.494 | 16.42 |

## Original gate and decision

Maximum permitted drops: four percentage points in format and 0.03 mean cosine, against both the newly rescored Stage 3 control and FP16 reference. Original gate committed and pushed in 3225113 before conversions or scoring. Every candidate remains visible.

**Selected arm: q4.** The original preference is q4, then q8 if passing and smaller; otherwise retain the measured original Stage 3 control. No threshold was relaxed.

| Candidate | Compared with | Format drop pp | Cosine drop | Pass |
|---|---|---:|---:|---|
| q8 | stage3_control | 0.000 | 0.0021 | True |
| q8 | fp16_reference | 0.000 | 0.0022 | True |
| q4 | stage3_control | 0.000 | -0.0103 | True |
| q4 | fp16_reference | 0.000 | -0.0102 | True |

Selected mean service time is 5.996 s/report, compared with 5.820 s for the original control. Tensor footprint is 0.809 GiB; change versus the already-four-bit Stage3 control is 1.20% smaller. A large FP16 compression ratio is not equivalent to a large improvement over the existing deployed representation. These measurements support the recorded gate decision for this workload; they do not establish an end-to-end speedup or concurrent component fit.

## Measurement boundaries and cost

Apple M1 8 GB unified memory, one resident model at a time, batch one, greedy decoding, maximum 384 new tokens. One validation warm-up is excluded. Each arm has 50 measured requests: two ordered passes over the same 25 frozen tests. Quality uses the first pass only, so repeated requests are not counted as independent quality examples. Timing includes chat formatting, tokenization, generation and decoding with device synchronization; loading/download excluded. Raw timings, actual prompt/output lengths and failures are retained. p95 is a small-sample serial estimate, not production queueing/concurrency latency.

Tensor bytes, disk bytes, post-load active device bytes and request peak device bytes are separate in results_v1.json. Compression ratios use tensor bytes consistently, including quantization scales; they do not describe total serving memory. Quantized kernels and dequantization overhead can offset weight savings.

| Arm | Mean s | Hours /1000 | Incremental rental USD /1000 |
|---|---:|---:|---:|
| stage3_control | 5.820 | 1.6166 | 0.00 |
| fp16_reference | 10.006 | 2.7794 | 0.00 |
| q8 | 7.614 | 2.1150 | 0.00 |
| q4 | 5.996 | 1.6657 | 0.00 |

Price assumption: USD 0/hour incremental cloud rental for the owned Mac at 100% serial utilization. Electricity, depreciation and labour excluded. For hypothetical hourly price P, multiply the hours/1000 coefficient by P; this is not a cloud performance measurement. Lower utilization requires a separately stated cost model.

## Lineage and limitations

All candidates derive from the exact run B adapter (SHA 79ef00b4ac1531575f14bdc9d815ecd02576e3420e58d003c11de30b55752036). FP16 reconstructs the existing four-bit base and folds the learned update; it does not recover lost publisher precision. All FP16 model parameters were checked; q8/q4 use affine group size 64 and preserve unquantized support tensors. Fold proof records nonzero learned updates, and each fresh-loaded artifact has recorded hashes.

Content is an embedding-cosine proxy against frozen teacher reports, not factual accuracy. It can reward superficial similarity or miss negation. Tokenizer truncation counts are reported. Module 3 teacher/judge issues, review-only test coverage, repetitive outputs and repeated test exposure still apply. No independent human quality validation is claimed.

An external-drive copy overlapped the initial control benchmark. That complete pilot is preserved under storage_setup_pilot; the final control was rerun after migration, and candidate warm-ups were verified to occur after migration. The gate did not change. Cross-arm ordering/thermal/cache effects remain possible; no randomized timing-order or multi-day replication is claimed.

## Artifacts and handoff

The original trained adapter is committed in Module 3. Converted multi-GB weights are on `/Volumes/1TB-02/RiskLens-Module4-Artifacts-2026-12-11`, with exact manifests committed here. Mount that drive or reproduce conversions from the pinned base/adapter. `RISKLENS_M4_ARTIFACTS` can name an alternative verified artifact root. `api.load_selected()` loads the explicit results selection; missing files fail instead of substituting another model or retraining. Never treat the ignored local `artifacts` symlink as a GitHub-hosted model.

C4 evidence map: C4.1 technique note in README; C4.2 immutable gate and pre-score commit; C4.3 actual artifacts, folded lineage and paired quality; C4.4 all request measurements and cost assumptions; C4.5 original-gate decision and feasible measured fallback. Assessor determines Met status.
