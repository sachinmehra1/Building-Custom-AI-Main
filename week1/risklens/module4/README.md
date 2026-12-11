# Module 4 — completed standalone checkpoint, 11 December 2026

Status: **D4.1–D4.4 executed**. See [the measured milestone](MILESTONE.md). Both compressed arms passed the original gate; q4 is selected under its predeclared preference. The selected Module 3 run B adapter and all 25 frozen test rows remain unchanged. Module 5 integration has not run.

## Section 1 summary and technique note

The course notes distinguish three questions: does the model fit, how long does one request take, and how much work can be completed per second? Improving one does not establish improvement in the others. Ordinary data parallelism replicates the model and synchronizes gradients; it cannot fit a 12 GB replica on an 8 GB device merely because another device exists. Tensor parallelism divides operations, pipeline parallelism divides layer stages, and state sharding distributes parameters/gradients/optimizer state with gather and communication costs.

The parallelism lesson emphasizes correct loss normalization. With worker means 2 and 6 from one and three examples, respectively, the combined example mean is (1×2+3×6)/4 = 5, not 4. For response-only language training, supervised-token counts may be the relevant denominator. Its pipeline-utilization and memory ledgers are teaching examples, not measurements of our Analyst.

Training optimizations include accumulation (smaller microbatches per update), checkpointing (recomputation for activation memory), and mixed precision (numeric/resource trade-offs). Inference involves prompt prefill, decoding and a growing KV cache. Batching may improve aggregate throughput while increasing waiting time. Weight-file size is not peak serving memory; timing asynchronous launch alone is not request latency.

The resources prescribe a reading path through PyTorch's distributed overview, DDP theory and reliable benchmarking. These are conceptual references; neither multi-GPU training nor a specific benchmark library is mandatory. External linked pages have not been independently rechecked in this preparation step.

Teacher-output distillation uses generated targets, as in our Module 3 training; logit distillation uses teacher probability distributions. Neither is quantization. Adapter folding adds our learned update into its base; it does not inherently reduce parameter count. Multi-model merging combines compatible independently learned updates and risks interference. Quantization reduces numerical precision and requires quality and device measurements.

## RiskLens diagnosis and hypothesis

Measured Module 3 run B test generation averaged 3.281 seconds and achieved 24/25 format passes on Apple M1 8 GB. This is a standalone observation under its recorded timing boundary, not an integrated benchmark. The immediate investigation is weight/runtime memory headroom for eventual component coexistence; actual coexistence remains unmeasured. Lower-bit weights may reduce memory while increasing latency. Long/repetitive reports can also dominate latency, as Module 3's failures demonstrate.

Use one device and compare the same trained lineage. Distributed training would add complexity without addressing the current standalone inference question; no multi-GPU execution is claimed. The hypothesis is that folded/requantized weights reduce footprint within a fixed quality tolerance. Reject a candidate if it fails the original gate, even when it saves memory.

## Planned lineage and measurement

`evidence/gate_v1.json` records the original trained Stage 3 identity, proposed FP16 folded reference, 8-bit and 4-bit candidates, tolerance units and workload. The original base was already 4-bit: dequantizing it does not recover the publisher's original full-precision weights. The reference must be labeled a reconstructed half-precision representation of the learner-trained model. Inspect the actual tensor dtypes and verify adaptation/folding/reload before scoring; do not substitute an unrelated untuned checkpoint.

The local MLX-LM fuse implementation was inspected: it loads the adapter, folds adapted layers with a dequantize option, then dequantizes remaining quantized modules. Conversions and all FP16 tensor dtype checks completed. Both candidates derive from that exact folded artifact; file hashes and nonzero adapter updates are preserved in evidence.

The original Stage 3 control was rescored under the same frozen Module 4 content protocol; its historical judge score is retained but not mixed numerically with the new proxy. All four arms have 50 measured requests and 25 quality rows. The storage-affected initial control pilot remains separately preserved. Module 5 integration is out of scope for this checkpoint.

## Review and load

Run `python verify.py` from this directory for CPU evidence replay. `evidence/results_v1.json` contains every threshold comparison, per-answer proxy scores and serving metrics. `api.load_selected()` verifies file hashes and loads the selected artifact without training or conversion. The external artifact location is recorded in `evidence/artifact_storage.json`; `RISKLENS_M4_ARTIFACTS` can point to an exact verified copy. Large converted weights are not hosted in GitHub. The original adapter, conversion scripts and manifests are committed for reconstruction.

To reproduce conversions in a fresh artifact directory with the pinned base available, run `python experiment.py convert fp16_reference`, then `convert q8`, then `convert q4`. Existing artifacts are never overwritten. Runtime dependencies are in `requirements-macos.txt`. Evaluation commands are explicit and refuse to overwrite existing request files. The existing saved notebook can be reviewed without executing any model.

Selected q4 mean latency is 5.996 s versus 5.820 s for the original control, with only about 1.20% fewer tensor bytes than that already-four-bit model. Its measured peak is lower, but this does not prove other components can coexist. Adoption follows the predeclared compact folded-artifact preference; no claim of a speed improvement over Stage 3 or factual-accuracy improvement is made.
