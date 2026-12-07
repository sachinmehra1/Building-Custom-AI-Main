# Prospective Module 2 revision: source-link retrieval

The original Module 2 v1 benchmark and 100% baseline recall@4 remain preserved. This is a new, explicitly synthetic service-label extension, not a retroactive gain on v1. Its corpus, 24 gold questions, 12 multi-hop annotations, reference answers and selection rule were committed and pushed in 4df78ce before the new index and comparisons. The benchmark author knew about the prior ceiling; this is a controlled design study, not an independent human holdout or broad deployment claim.

All 120 real reviews and four official documents are retained verbatim. The original two authored documents remain, with twelve additional explicitly fictional service bulletins/procedures. Every link names its supporting source, and each question requires facts actually present in its declared sources.

| Method | recall@1 | recall@2 | recall@4 | recall@8 |
|---|---:|---:|---:|---:|
| Unchanged dense baseline | 0.5000 | 0.6667 | 0.8750 | 1.0000 |
| Query prefix | 0.5000 | 0.6667 | 0.9583 | 1.0000 |
| Exact code + source-link expansion | 0.2500 | 1.0000 | 1.0000 | 1.0000 |

Recall uses the official all-required-sources convention. On the same v2 corpus/questions, the selected method improves recall@4 by 12.5 percentage points over the inherited baseline. The upgrade beyond the query prefix is adopted at k=4. It has a real trade-off: recall@1 is worse because a bulletin is ordered before its intake procedure. No latency advantage was measured or claimed.

For AX17, the baseline returned bulletin_AX17, bulletin_AX71, bulletin_BX42 and bulletin_CX36, missing procedure_AX17. The question needs both the nylon retaining washer fact (bulletin_AX17) and the photograph/purchase-date intake requirement (procedure_AX17). The final method matches the explicit AX17 query token to its bulletin, follows the authored procedure link and fills remaining slots with dense results. It never reads gold labels or reference answers. The same source-link mechanism fixes the BX24 and CX63 misses. Product/label applicability must still be checked: AX17 and AX71 are not interchangeable.

This is an executed one-hop graph-assisted retrieval method, not full Microsoft GraphRAG or KAG. Source links are manually authored, so extraction cost is avoided in this experiment but replaced by authoring/validation work. A production system would need entity resolution, versioned link extraction, deleted-source handling and stale-policy invalidation. Unvalidated review claims must not become authoritative graph edges. A graph does not establish claim truth or authorize warranty approval.

Generation and judging were executed separately after retrieval selection. All actual answer/hit pairs and refusals were inspected; the semantic audit records incomplete answers and judge errors. The 4B model judges its own generations, so shared-weight bias remains. The historical v1 judge errors remain visible and are not erased by this revision.

The returned score is an ordering score, not a probability: exact-code seeds receive 2.0, explicit linked procedures 1.5, and remaining passages retain dense cosine scores. This version matches uppercase service-label tokens; broader alias/case handling has not been evaluated. The code-specific test does not demonstrate improvements for arbitrary semantic questions.

Completed evaluation: 5/5 meaningful unsupported refusals; 13/24 complete gold answers and 11/24 answerable refusals. Judge faithfulness/relevance both 0.625 with four invalids counted zero; semantic errors remain disclosed. See [revised milestone](MILESTONE.md) and `semantic_audit.json`.
