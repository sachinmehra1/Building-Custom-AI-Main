# Module 3 experiment plan

User requested completion on 6 December 2026. All prior milestones remain preserved.

Use MLX-LM quantized LoRA on Apple M1 (8 GB), explicitly distinct from CUDA NF4: frozen 4-bit affine Qwen2.5-1.5B-Instruct base, low-rank trainable updates. Base revision is pinned in Module 2 model_identities.json. Qwen3-4B-Instruct-2507 is the real local teacher and separate larger judge; shared teacher/judge lineage is a disclosed bias and size alone does not prove judging reliability. Validate judge with constructed calibration cases and preserve invalid outputs.

Generate 180 actual teacher reports with raw responses, no template reports. Inputs comprise 120 real review passages plus 60 fictional defect scenarios using unchanged course specifications/policy. No authored note is represented as an executed image inspection. Review and filter output quality, execute duplicate screening, freeze 25 test rows plus a separate validation pool before training, remove contaminated training rows, report maximum BGE cosine on complete make_input strings. Preserve exact IDs, hashes and chronology before training. No minimum retained size is invented.

Train two independent adapters on identical data with seed 42, rank 8, scale 16, dropout 0, last 8 layers, batch 1, prompt-masked report supervision and sequence limit determined from prepared lengths. Primary learning rate 0.0002; ablation changes only learning rate to 0.0001. One complete pass planned, with iteration count fixed from retained rows before either run. If resource failures require revision, preserve each failed configuration before changing it.

Generate clean-base and both saved/reloaded adapter reports with greedy decoding and identical prompts. Freeze raw reports before judge scoring. Deterministic official format helper plus separate content scores 1–5 and blind randomized A/B preferences. Exact A/B/TIE parsing, invalids separate, all-attempt denominator and raw judgments retained. Select using validation evidence where available; report all frozen-test results. No promised improvement.

Save actual adapters accessibly (small adapter files explicitly added despite global model-weight ignore), fresh reload outputs, count reconciliation, label inspection, full Stage 3 summary and ledger. Append continuing notebook without rewriting Module 1/2 outputs. Missing evidence must remain Not Yet, never simulated.
