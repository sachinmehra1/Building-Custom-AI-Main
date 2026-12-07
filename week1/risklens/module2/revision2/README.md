# Module 2 — prospective retrieval revision

This revision preserves the original Module 2 ceiling experiment and adds a separately frozen controlled study. It retains 120 real reviews, all four unchanged official documents and the original two authored documents, plus twelve explicitly fictional linked service documents. The 24 new gold questions include twelve multi-hop cases and were frozen and pushed before indexing.

The dense baseline scored 0.875 recall@4; exact service-code lookup with explicit source-link expansion scored 1.0 on the same corpus and questions. The query-prefix candidate scored 0.9583. See [DESIGN.md](DESIGN.md) for all k values, a concrete source miss, the adopted upgrade and the recall@1 trade-off. This is not retroactive improvement of the original 100% baseline or a broad real-world claim.

Run `python verify.py` to replay source preservation, frozen hashes and every retrieval score without model inference. `answers.jsonl` and `judgments.jsonl` contain the completed actual generations and axis-separated judgments; `stage2_revision_summary.json` was created after all planned responses existed. The five unsupported questions are preselected in `plan_v2.json`.

Use this directory's `api.retrieve(query,k)` and `api.rag_answer(question,k)` for the selected revision. The latter returns `(answer, actual_hits)` and preserves raw output/validation in `api.last_result`. It uses the same source-span validator and pinned 4B model as the saved experiment. The parent Module 2 API remains the historical v1 interface. Model paths and dependencies are shared with the parent Module 2 runtime; live generation requires Apple Silicon/MLX. Source-link scores are ordering priorities, not probabilities.

Module 3 training deliberately used its already frozen original-source contexts, not newly generated answers from this revision. Future integrated inputs must retain source IDs, kind, exact text and applicability, and must not silently substitute a different corpus version.

Completed evaluation: 5/5 meaningful unsupported refusals; 13/24 complete gold answers and 11/24 answerable refusals. Judge faithfulness/relevance both 0.625 with four invalids counted zero; semantic errors remain disclosed. See [revised milestone](MILESTONE.md) and `semantic_audit.json`.
