# Module 3 milestone — 7 December 2026

Actual teacher generation, both QLoRA runs, fresh adapter reloads and all planned comparisons are complete. This is an evidence-based self-assessment; the course assessor determines mastery.

## Criterion evidence

| Criterion | Saved evidence |
|---|---|
| C3.1 real curated data | 180 raw teacher reports; 10 quality removals, 57 dedup removals; 78 retained training rows. Complete dataset card and original targets. |
| C3.2 separated evaluation — MUST PASS | 25 frozen tests, 10 validation rows; pretraining Git publication d26b847; maximum normalized BGE cosine 0.8945076466, independently replayed. |
| C3.3 trained and reloadable | Both 78-step runs completed; pinned base/configuration, actual losses, committed adapters and fresh-process generation hashes. |
| C3.4 valid comparison | Same inputs/budget, clean base, separate larger judge, randomized blind positions, content and format scores, all counts and raw judgments. |
| C3.5 controlled ablation | Only learning rate changed, 0.0002 to 0.0001; both trained adapters and identical evaluation protocol retained. |

## Actual frozen-test results

| Arm | Format | Content mean /5 | Truncated |
|---|---:|---:|---:|
| base | 0/25 | 2.080 | 25/25 |
| run_a | 14/25 | 3.320 | 11/25 |
| run_b | 24/25 | 4.120 | 1/25 |

Content means use valid scores; missing/invalid counts remain in the JSON. Pairwise percentages are not substituted for counts.

| Comparison | Wins | Losses | Ties | Invalid | Denominator |
|---|---:|---:|---:|---:|---:|
| run_a_vs_base | 13 | 12 | 0 | 0 | 25 |
| run_b_vs_base | 21 | 4 | 0 | 0 | 25 |
| run_b_vs_run_a | 13 | 3 | 9 | 0 | 25 |

Selected adapter: **run_b**, using validation content then format, not test performance. Validation content means: base 1.9, run A 4.1, run B 4.6. The dated selection record preserves when test judging had already begun; no test scores were used for the choice.

## Loss and ablation interpretation

Both runs started with validation loss 3.337. Final validation loss was 0.807 for run A and 0.633 for run B. Final training-step losses were 0.595 and 0.433 respectively; these are individual minibatches, not whole-dataset means. Reduced loss measures fit to teacher report tokens, not verified causal accuracy. The lower learning rate produced more complete formatted outputs in this run and was selected by validation content. One seed and one small dataset do not establish a generally optimal learning rate.

Tuning is justified for the specified short structured-report setting: the selected adapter follows the target format much more often and has better automated content scores than this untouched base. It is not justified as an autonomous diagnostic or safety system. All base test outputs reached the fixed 384-token cap, so the comparison does not establish superiority over a separately optimized longer-budget base.

## Known issues and honest limits

The separate 4B judge passed three simple calibration pairs but shares teacher weights. The semantic audit shows reference anchoring: it credited a missing recommendation in truncated T036/run A. Both model and judge also mishandled ambiguous wording in T093. Raw scores are preserved, not silently corrected. Human quality is not established by these averages.

Run A has 11 truncated test reports; run B has one. T046 repeats air-freshener text. Teacher targets are often generic, have no HIGH-severity examples, and are not independently human verified. Deduplication left only three fictional scenarios in training and zero in the test split: test results cover review-based contexts, not authored specification/policy cases. The frozen split was preserved. The data combines real reviews with explicitly fictional notes and course specifications. Similarity screening is a leakage heuristic, not proof of independence.

Expected OOD failure: unfamiliar products or conflicting long evidence can trigger familiar but unsupported component names and recommendations. Reusing the same frozen rows for two comparisons limits independence. Apple M1 training uses MLX affine 4-bit QLoRA, not CUDA/NF4; simultaneous VLM residency was not measured.

## Delivery

The saved adapter is loaded by `api.analyst_report()`; it never retrains implicitly. Both adapters are committed under `adapters/`. See README for pinned model download and runtime instructions. Stage 3 outputs, WEEK3_RESULTS, dataset card and the ledger are displayed in the same continuing notebook.
