# Module 2 revised milestone — 7 December 2026

All D2.1–D2.7 evidence is saved for this prospective revision. The assessor determines mastery. The original v1 ceiling experiment and rejected hybrid upgrade remain preserved; this revision does not rewrite them.

| Criterion | Evidence |
|---|---|
| C2.1 corpus/gold | 120 real reviews with provenance, four unchanged official documents, fourteen explicitly authored linked documents; 24 pre-index frozen questions including twelve multi-hop. Commit 4df78ce predates indexing. |
| C2.2 fair improvement | Same corpus/questions/metric: baseline recall@4 0.875, final 1.0. Query prefix 0.9583; source-link upgrade adopted. All k=1,2,4,8 results and original failed experiment retained. |
| C2.3 grounded/refusal — MUST PASS | All output quotations resolve to actual hit spans and applicability; five of five preselected unsupported cases meaningfully refused without invented answers. All 29 answer/hit pairs inspected. |
| C2.4 separate evaluation | 24 gold judged separately for faithfulness/relevance, named protocol and raw replies; normalized scores both 0.625 with four invalid judgments counted zero. Stage 2 revision output and ledger retained. |
| C2.5 design | AX17 question links bulletin_AX17 and procedure_AX17; measured one-hop lookup, costs, trade-off and distinction from full GraphRAG/KAG documented. |

## Actual limits

The generator answered 13/24 gold questions completely and refused 11/24 answerable questions. Six were model refusals and five were safe schema-validation fallbacks. All required sources were retrieved at k=4, so these are generation failures, not retrieval misses. Four malformed judge outputs remain visible. R2G24 assigns 2/2 while its own rationale contradicts those scores and credits facts absent from the answer. Neither the shared-weight judge nor the assisted audit is human ground truth.

The baseline missed procedure_AX17 when similar bulletin passages occupied its four hits. The final source-link method retrieves both AX17 documents. For R2G01, the actual answer quotes the nylon retaining washer from bulletin_AX17 and the clear lid photograph/purchase date from procedure_AX17. Every factual claim resolves to those actual retrieved spans. See semantic_audit.json for the full trace and all-case review.

The final retriever is adopted for this controlled service-code workload: recall@4 improves by 12.5 percentage points, but recall@1 drops from 0.50 to 0.25. The benchmark author knew the original ceiling. No claim of broad improvement or independent real-world validation is made. Documents are fictional course extensions; review opinions remain unverified observations. Exact quotes do not establish truth or completeness.

Use revision2/api.py for this selected revision; the parent API preserves v1. The same continuing notebook contains both historical and revised outputs. See DESIGN.md for graph extraction/indexing/maintenance costs and README.md for versioned handoff details.
