# Module 3 — trained Analyst evidence

This folder continues `../RiskLens_Module1.ipynb`. The submission is the same GitHub fork, not a separate project. See [the completed milestone](MILESTONE.md) and `evidence/stage3_summary.json` for actual evaluation results. Both training runs and fresh reloads completed.

## Data and chronology

The real pinned Qwen3-4B teacher generated 180 raw reports in `evidence/teacher_raw_v2.jsonl`. Inputs use the course `make_input()` structure: 120 real review contexts and 60 explicitly fictional defect scenarios using unchanged course documents. They are not new VLM observations. The failed earlier teacher pilot remains available.

Executed curation rejected 10 quality failures and 57 near-duplicates. The remaining 113 rows were frozen as 78 training, 10 validation and 25 test examples. Complete inputs, excluding targets, were embedded with pinned BGE-small; normalized cosine maximum from retained training to test is 0.8945076466. No additional rows exceeded the 0.90 decontamination threshold after deduplication. This heuristic does not prove independence: facts and teacher style still overlap. The raw generation requirement concerns 180 raw pairs, not 180 retained training rows.

Commit `d26b847` published the cleaned data, frozen test membership, label inspection and both training plans before training. Frozen records contain hashes and timestamps. Original teacher responses are preserved; the only deterministic target edit changes consumer attribution to authored-scenario attribution for fictional inputs. The sample audit is Codex-assisted, not independent human annotation. Targets have generic recommendations, imperfect severity labels and no HIGH-severity examples; do not interpret them as validated safety decisions.

## Training and delivery

The Analyst is pinned Qwen2.5-1.5B-Instruct with frozen affine 4-bit weights and low-rank updates through MLX-LM on Apple M1 8 GB. This is quantized LoRA, not the CUDA/NF4 implementation. Both runs use rank 8, scale 16, dropout 0, the last eight layers, seed 42, batch size 1 and 78 steps. Only learning rate changes: run A 0.0002, run B 0.0001. Prompt tokens are masked; actual token-label inspection is saved. Sequence limit 384 covers the measured training examples.

Saved adapters belong in `adapters/run_a/` and `adapters/run_b/`. Fresh evaluation processes load the saved files. The base evaluation loads no adapter. Routine delivery uses `api.analyst_report()` or `runtime.Model(selected_adapter)` and never trains implicitly. Missing adapter files raise an error. Base weights are downloaded at the pinned revision if absent; they are not committed to GitHub.

On a compatible Apple Silicon environment, install `requirements-macos.txt`, add this directory and its parent to Python's import path, then use:

```python
from runtime import Model, read
from course_support import make_input
selected = read('stage3_summary.json')['payload']['selected_adapter']
analyst = Model(selected)
result = analyst.call(make_input(defect_note, evidence))
print(result['output'])
```

The CPU-only verification command is `python verify.py`. Training is a separate explicit operation; delivery must not call `train.py`. Absolute paths in historical training configurations record the actual runtime; portability uses pinned model identity and the relative adapter directory.

## Evaluation and limitations

Format is checked with the supplied helper. Content is independently scored 1–5 against the input and reference scope. Blind pairwise judging randomizes A/B positions with seed 314159 and retains wins, losses, ties, invalids and the full denominator. The separate 4B judge is larger than the 1.5B Analyst but also generated the teacher targets; this shared lineage can favor their style. Calibration examples, prompts, raw judgments and invalid outputs remain visible. These are automated scores, not human grades.

Selection uses validation content then format, with run A breaking a tie. Both test comparisons remain available. Repeated comparisons on one small frozen set and one training seed cannot demonstrate broad superiority. An expected out-of-distribution failure is an unfamiliar product or conflicting long evidence producing familiar but unsupported component names or recommendations. Module 4 must preserve the selected adapter hash and frozen reference outputs. Simultaneous residency with a VLM has not been measured.

Observed delivery-budget limitation: all 25 base test reports reached the fixed 384-token limit. Run A passed format on 14/25 test rows (11 truncations); run B passed 24/25 (one truncation). Both use exactly the same test inputs and decoding budget. This compares the specified delivery setting, not an optimized long-budget base. Repetition failures are preserved in `evidence/generation_audit.json`.

Judge calibration passed three simple constructed cases, but the semantic audit found a substantive error: T036/run A received content score 4 while the rationale credited a recommendation missing from the actual truncated report. Primary scores remain unchanged and the disagreement is saved in `evidence/judge_semantic_audit.json`. This illustrates reference anchoring and limits on automated content scores.

Split composition limitation: aggressive full-input deduplication retained only three explicitly fictional product scenarios in training and none in the test set. The 25 test rows therefore assess review-based contexts; they do not validate performance on the authored specification/policy scenarios or all severity classes. The frozen split was not altered after discovering this limitation.
