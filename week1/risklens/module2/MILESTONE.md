> **7 December revision:** [Completed prospective revision and limitations](revision2/MILESTONE.md). New frozen comparison improves recall@4 from 0.875 to 1.0; original v1 record below remains historical.

# Module 2 milestone — 6 December 2026

**Overall: Not Yet.** D2.1–D2.7 have implementation and saved measured evidence, but **C2.2 is not satisfied**: the unchanged inherited retriever already scored 100% recall@4, so the measured candidates cannot strictly exceed it on this frozen benchmark. This is an honest evaluation snapshot, not a claim of mastery. No model training was performed. Codex assisted implementation, source review and the audit; the official assessor determines criterion status.

## Criterion self-assessment

| Criterion | Status | Evidence |
|---|---|---|
| C2.3 grounded answers/refusal — gate first | Evidence supports Met | 5/5 meaningful refusals; actual answer/hit pairs, exact quote/source validation, assisted claim audit. |
| C2.1 corpus and gold | Evidence supports Met | 120 real reviews with provenance, 4 unchanged official documents, 2 explicitly authored linked documents, 24 pre-index questions including 4 multi-hop. |
| C2.2 retrieval improvement | **Not Yet** | Baseline recall@4=1.000; final=1.000. Prefix and hybrid measured without changing the gold set; no strict improvement. |
| C2.4 two-axis evaluation | Evidence supports Met | Judgments attempted on all 24 gold answers for both axes; invalids retained, with judge identity, instructions, raw replies, calibration and bias disclosed. |
| C2.5 justified design | Evidence supports Met | G21 linked-fact trace, actual prefixed k=2 miss, explicit graph costs and distinction from full GraphRAG/KAG. |

## Actual results

- Corpus: 126 sources; 120 reviews, 4 official documents, 2 authored simulation documents.
- Frozen questions: 24 gold, including 4 multi-hop, plus 5 unsupported questions.
- Baseline recall@1/2/4/8: 0.833 / 1.000 / 1.000 / 1.000.
- Prefixed recall@1/2/4/8: 0.833 / 0.958 / 1.000 / 1.000.
- Hybrid recall@1/2/4/8: 0.792 / 1.000 / 1.000 / 1.000.
- Final retriever: `retrieve_v0` under the predeclared simplicity tie-break. Hybrid rejected; no retrieval gain claimed.
- Final generator: `mlx-community/Qwen3-4B-Instruct-2507-4bit`, revision `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`. Selection evidence: `answers_v3.json`.
- Meaningful unsupported refusals: **5/5**; phrase matches: 5/5. Failed refusals remain in the saved evidence.
- Answerable gold questions refused: **4/24**; validation fallbacks across all 29 cases: 3.
- Assisted audit judged 18/24 gold answers complete. Completeness is separate from source-span validity.
- Judge faithfulness: **0.958**; answer relevance: **0.958** on normalized 0–1 scales. Invalid judgments: 1/24.

Judge versus assisted-audit disagreements: 7/24. Constructed calibration cases with both axes correct: 1/3. The raw disagreements are retained in `evidence/judge_audit_comparison.json`; neither judge is treated as unquestionable truth.

The judge scores each axis 0/1/2. Primary aggregation is sum(score)/(2×24), with invalids zero; valid-only means are retained separately. Three clearly labeled constructed calibration cases are excluded. The 4B generator and judge share weights: self-evaluation can inflate confidence and repeat misconceptions. The Codex-assisted audit is another model-assisted review, not an independent human grade. These measures are not Ragas scores or production accuracy. In G14, G16 and G17, the actual answer was a refusal, yet the judge awarded relevance 2 and described facts present in the evidence/reference as though the answer had stated them. This suggests the judge evaluated the available answer rather than the actual response. Its high averages must not be interpreted as reliable answer quality; the assisted audit exposes four unnecessary refusals and two partial answers.

## Revisions and chronology

1. `fb2cc0d`: corpus, gold, unsupported cases and retrieval plan frozen and pushed **before indexing**.
2. The first CPU indexing attempt crashed before index creation. The preserved log and successful single-thread retry document the resource issue; no question or source was changed.
3. `8607fa7`: complete retrieval ceiling retained; original free-form generation/judge protocols committed.
4. `e1faadc`: free-form citation omissions retained, structured exact-quotation revision declared.
5. `de4899e`: original structured failures, bracket/source repair rules and 4B model-only revision preserved before the 4B run.
6. The judge process stopped after ten recorded cases; cause was unknown and no process remained. The continuation preserved those ten replies byte-for-byte, including the invalid first reply, and scored only unrecorded cases. See `evidence/judge_continuation.json`.
7. All actual generation versions and raw replies remain in `evidence/`. The final model choice followed the declared fallback/refusal criteria; no result was invented or silently replaced.
8. The same continuing notebook preserves the original Stage 1 cells and saved outputs, then appends independently executed Stage 2 review cells. Stage 1's `module1-2026-12-06` tag remains intact. This snapshot uses `module2-2026-12-06`.

## Known issues and next revision

The frozen benchmark is too easy to demonstrate a retrieval improvement. A future study needs an independently authored, more demanding corpus/question version frozen before a fresh index, with realistic distractors and linked facts. The present benchmark must remain reported as a ceiling result; it cannot be quietly replaced or called an improvement. The selected retriever retains the baseline and therefore also does not adopt the starter's prefix suggestion.

Grounding uses extractive quotations rather than unconstrained prose synthesis. This makes provenance auditable, but can be verbose, omit requested context, or refuse an answer when the model paraphrases a quotation. Citation normalization and unique exact-span source repairs are logged. A review's statement is not guaranteed truth, and the fictional course specifications do not apply to unrelated Amazon products. Gold generation was iteratively revised on the same frozen benchmark, so these scores are not an unseen holdout estimate. A separate public-API integration check asked for the TS-400 warranty and also returned an unnecessary refusal despite a relevant retrieved specification. That extra check verifies the answer/hits interface, not answer correctness, and is excluded from the frozen scores. Its returned answer and hits are preserved in `evidence/api_smoke.json`; the internal raw reply was not captured for that one interface check.

See [the design note](DESIGN.md) for the actual retrieval miss, linked-fact trace, graph costs and Module 3 evidence contract. Full GraphRAG/KAG and Analyst training were not run. Module 1 bottle images have no established mapping to the fictional kettle/toaster/blender products.

## Submission artifacts

- [Same continuing notebook](../RiskLens_Module1.ipynb)
- [Actual Stage 2 summary](evidence/stage2_summary.json)
- [Claim and refusal audit](evidence/claim_audit.json)
- [All saved evidence](evidence)

Campus fork URL: https://github.com/sachinmehra1/Building-Custom-AI-Main
