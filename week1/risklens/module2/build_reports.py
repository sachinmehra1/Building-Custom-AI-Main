"""Render the Module 2 report from measured artifacts; no claimed retrieval gain."""
import json
from pathlib import Path
R=Path(__file__).resolve().parent;E=R/'evidence'
def read(n):return json.loads((E/n).read_text())
m=read('stage2_summary.json');audit=read('claim_audit.json');a=read('answers_final.json');s=read('generation_selection.json')['payload']
faith=m['faithfulness'];rel=m['answer_relevance'];ref=m['meaningful_refusals'];unsupported=sum(r['claim_support']=='unsupported_or_misapplied' for r in audit['records'])
c23='Evidence supports Met' if ref>=4 and unsupported==0 else 'Not Yet; see claim/refusal audit'
report=f'''# Module 2 milestone — 6 December 2026

**Overall: Not Yet.** D2.1–D2.7 have implementation and saved measured evidence, but **C2.2 is not satisfied**: the unchanged inherited retriever already scored 100% recall@4, so the measured candidates cannot strictly exceed it on this frozen benchmark. This is an honest evaluation snapshot, not a claim of mastery. No model training was performed. Codex assisted implementation, source review and the audit; the official assessor determines criterion status.

## Criterion self-assessment

| Criterion | Status | Evidence |
|---|---|---|
| C2.3 grounded answers/refusal — gate first | {c23} | {ref}/5 meaningful refusals; actual answer/hit pairs, exact quote/source validation, assisted claim audit. |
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
- Final retriever: `{m['selected_retriever']}` under the predeclared simplicity tie-break. Hybrid rejected; no retrieval gain claimed.
- Final generator: `{m['generator']['id']}`, revision `{m['generator']['revision']}`. Selection evidence: `{s['selected_file']}`.
- Meaningful unsupported refusals: **{ref}/5**; phrase matches: {m['refusal_phrase_matches']}/5. Failed refusals remain in the saved evidence.
- Answerable gold questions refused: **{m['gold_unnecessary_refusals']}/24**; validation fallbacks across all 29 cases: {m['validation_fallbacks']}.
- Assisted audit judged {m['fully_answered_gold_by_assisted_audit']}/24 gold answers complete. Completeness is separate from source-span validity.
- Judge faithfulness: **{faith:.3f}**; answer relevance: **{rel:.3f}** on normalized 0–1 scales. Invalid judgments: {m['judge_invalid_count']}/24.

Judge versus assisted-audit disagreements: {m['judge_assisted_audit_disagreements']}/24. Constructed calibration cases with both axes correct: {m['calibration_correct_both_axes']}/3. The raw disagreements are retained in `evidence/judge_audit_comparison.json`; neither judge is treated as unquestionable truth.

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
'''
(R/'MILESTONE.md').write_text(report)
readme='''# RiskLens Module 2 — measured evidence engine

**Status: Not Yet for C2.2.** The inherited baseline already achieved 100% recall@4, and the measured prefix/hybrid candidates did not exceed it. Implementation and genuine evaluations are preserved; this is not a claim of Module 2 mastery.

Read the [dated milestone](MILESTONE.md), [same continuing notebook](../RiskLens_Module1.ipynb) and [design note](DESIGN.md). All intermediate failures and the final results are in [evidence](evidence). The source snapshot contains real consumer reviews and clearly separated fictional course documents; it is not real product advice.

## Reproduce and review

Python 3.12; measured on an Apple M1 MacBook Air with 8 GB memory. `requirements.txt` and `requirements-lock.txt` record the actual Module 2 environment. The saved notebook can be reviewed using the parent directory's lightweight `requirements-review.txt`; replay needs no GPU or model downloads.

From this directory:

```bash
python -m pip install -r requirements.txt
python verify_module2.py
python -m pytest -q test_grounding.py
```

Live inference is Mac/MLX-specific; other hardware needs a separately documented backend and evaluation. `download_models.py` obtains only pinned checkpoints in ignored `model_cache/`. CPU retrieval needed `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false` after the preserved startup crash.

Historical execution order: `prepare_sources.py`, inspect sources, `freeze_corpus.py`, commit/push, `retrieval.py`, `answering.py`, declared format repair, `answering_v2.py`, exact-span postprocessing, declared model revision, `answering_v3.py`, final selection/audit, `judging.py`, `finish_metrics.py`. The scripts refuse to overwrite completed inference files; a new experiment requires a new version and preserved chronology, not deleting old outputs.

The public interfaces are `api.retrieve(query,k)` and `api.rag_answer(question,k)`. The answer function returns actual `(answer,hits)`. `api.format_evidence(hits)` retains source IDs, kinds and passage text for future Module 3 inputs. API model loading is lazy. No paid API or training was used.

To append/review the notebook after all evidence exists, run `build_notebook_extension.py` followed by `execute_extension.py` with a registered `risklens-review` kernel. The extension executor preserves Stage 1 cells and outputs. **Do not run the parent Stage 1 notebook builder after extending it:** it intentionally rebuilds only Stage 1.

## Provenance and references

Real reviews: [McAuley Lab Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023), pinned revision, Appliances category; selected by the official loader's length criterion with text deduplication. Row IDs, product IDs, timestamps and hashes are retained. Reviews are individual reports, not verified claims. The dataset snapshot is included for reproducible course review, with source attribution retained; no ownership of review text is claimed.

Official documents, baseline and rubric: the preserved [Saras RiskLens starter](../reference/capstone_starter.ipynb) at the source revision recorded in [Module 1 provenance](../evidence/source_provenance.json). Module 2 used the same official rubric plus the user's supplied module overview. Authored bulletins are explicitly learner-created fictional facts, with cross-document links.

Embedding: [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5). Generator/judge checkpoints and revisions are recorded in [model identities](evidence/model_identities.json) and every actual run's environment. Final generator and judge share weights, so judge bias is explicitly disclosed. Graph design references are linked in the design note; no graph framework performance is claimed.
'''
(R/'README.md').write_text(readme)
print(R/'MILESTONE.md')
