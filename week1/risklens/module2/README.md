> **7 December revision:** [Completed prospective revision and limitations](revision2/MILESTONE.md). New frozen comparison improves recall@4 from 0.875 to 1.0; original v1 record below remains historical.

# RiskLens Module 2 — measured evidence engine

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
