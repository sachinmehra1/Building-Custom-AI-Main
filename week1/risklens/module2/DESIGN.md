# Retrieval decision and linked-fact analysis

The measured hybrid upgrade is **rejected**. On the unchanged 24-question benchmark, unprefixed dense, prefixed dense and BM25/dense reciprocal-rank fusion each achieved 1.000 all-source recall@4. Hybrid reduced recall@1 from 0.833 to 0.792, and did not improve recall@4. The declared simplicity tie-break therefore retains the original dense retriever. **C2.2 is Not Yet**: an already perfect baseline cannot be strictly exceeded on this benchmark. The frozen questions were not replaced after observing the ceiling. A future separately versioned benchmark needs independent, more demanding questions and realistic distractors; these results must remain visible and must not be rebranded as a retrieval gain.

The 126 sources are short enough to fit BGE's 512-token limit without truncation. One whole source per passage retains policy conditions and avoids duplicate chunks consuming the top-k budget. This decision is specific to these short sources. Long manuals would require boundaries, overlap, source-level aggregation and coverage checks. The [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5) documents the query instruction; this study measures its effect instead of assuming it helps.

Exact wording helps part identifiers such as DA29-00020B and bulletin codes; semantic similarity helps paraphrases such as a lid crack versus a damaged lid. BM25 can reward uncommon exact terms but also elevate a passage that mentions an identifier without answering the question. Equal-weight reciprocal-rank fusion was fixed before evaluation (constant 10; BM25 k1=1.5, b=0.75). A cross-encoder reranker could compare each question/passage pair more directly, at additional latency; it was not run and no benefit is claimed.

## One actual retrieval miss

At k=2, the **prefixed** arm missed `spec_kettle` for G21: “For the KT-2000 lid assembly, identify the replacement part and the service queue for a reported crack.” It returned `service_lid` and `service_seal`. The first identifies RMA-GL but only links to `spec_kettle`; the second concerns a blender seal and cannot supply PP-114. This explains the prefixed recall@2 of 23/24. Both required sources were recovered at k=4. The final baseline arm had no misses at k=4; no final-k=4 miss is invented.

## Concrete graph-assisted option

G21 requires two distinct facts: `spec_kettle` identifies PP-114; `service_lid` routes a lid crack to RMA-GL. A possible evidence graph is:

```mermaid
flowchart LR
 K[KT-2000] -->|lid part: spec_kettle| P[PP-114]
 B[SB-L17: service_lid] -->|applies through explicit link| K
 B -->|routes cracks| Q[RMA-GL]
 B -->|eligibility link| R[policy_returns]
```

A one-hop expansion from `service_lid` to its explicit `spec_kettle` link could recover the missing source in the prefixed k=2 example. That is a design inference, not a measured improvement; graph traversal was not run. Any top-k budget would need to count the added passage and prevent irrelevant links from displacing useful sources. For G22, following `policy_returns` is necessary to preserve the 30-day condition and exclusions; a queue route is not claim approval.

Building this graph requires entity/part resolution, typed edges, source spans, dates/versions and distinction between official rules and consumer claims. Index updates must invalidate stale edges and changed conditions, resolve aliases and handle conflicting reviews without turning opinions into facts. Costs include extraction/model calls, graph storage, validation, incremental indexing and traversal latency. Here, dense k=4 already finds every gold source, so those costs have no demonstrated retrieval payoff.

A small hand-drawn or one-hop source-link graph is not full GraphRAG. Microsoft's [GraphRAG documentation](https://microsoft.github.io/graphrag/) describes entity/relationship extraction, community hierarchy and community summaries. [OpenSPG KAG](https://github.com/OpenSPG/KAG) describes a logical-form-guided retrieval/reasoning framework. This project implements neither framework and claims no GraphRAG/KAG benchmark result.

## Generation limits and Module 3 handoff

Retrieval coverage and generation are separate measurements. The original generator omitted citations despite correct retrieved facts; a source-ID guard consequently refused answers. The structured revision retains exact model-selected quotations, checks them against actual hits, normalizes bracket-wrapped IDs and repairs a citation only when one retrieved passage contains the exact quotation. Every repair is logged. A verbatim quotation can still omit an essential condition, fail to answer a question, or faithfully repeat a mistaken review. The separate relevance judge and claim audit address those limits; they are not perfect truth detectors. In the final 4B run, G14 refused the filter-lifespan/taste question even though review_047 was retrieved, because the generated quote was not an exact evidence span. That is a generation/validation failure, not a retrieval miss. G15 quoted the lifespan but omitted the requested flavor observation. The judge subsequently rated several unnecessary refusals fully relevant, apparently describing the reference/evidence instead of the actual refusal; this disagreement is retained, not used to claim successful answers.

`api.retrieve(query, k)` returns `source`, `text`, `kind`, `score` and provenance. `api.rag_answer(question, k)` returns the actual `(answer, hits)` pair. Evidence formatting labels kind and source before text, preserving review attribution for future Analyst inputs. Freeze the corpus/index/model and use this same format when creating Module 3 examples. No Analyst training is performed here. Module 1's bottle images are not proof of defects in the fictional kettle/toaster/blender products; future training must establish that domain mapping instead of silently treating them as interchangeable.
