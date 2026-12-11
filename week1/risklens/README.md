# RiskLens — Modules 1–4 / Sachin Mehra

This directory is the assessed D1.1–D1.7 project, based on the official course's migrated capstone starter. The original Week 1 teaching links are retained. The inherited baseline is preserved in `reference/inspect_v0.py` and the complete source starter in `reference/capstone_starter.ipynb`.

## Module 2 continuation

Modules 2, 3 and 4 continue in the same notebook. See the [Module 2 revised milestone](module2/revision2/MILESTONE.md) and [Module 3 trained Analyst milestone](module3/MILESTONE.md). See the [Module 4 optimization milestone](module4/MILESTONE.md) for the selected compressed Analyst and measured limits. Original Module 1/2 snapshots and failed experiments remain preserved. The Module 1 snapshot remains under tag `module1-2026-12-06`.

## Completed Module 1 result

Open [the executed continuing notebook](RiskLens_Module1.ipynb) and [dated milestone](MILESTONE.md). On the frozen 40-image test, defect F1 improved from **0.000 to 0.667** and accuracy from **45% to 75%**. The final inspector detected 10/20 defects with no false positives or parser fallbacks. Missing half of defects remains a material limitation; this is coursework evidence, not deployment validation. The official grader determines mastery.

## Evidence and chronology

- `evidence/split_v1.json`: seed 42, exact source paths, pixel and file hashes, 40 test images (20/class), 20 development images (10/class), and 10 separate exemplars (5/class).
- Commit `38384e4`: split and source evidence frozen before model inference.
- Commit `db9a72a`: parser, experiment code, exact prompt ladder, image sizes, cost assumptions and selection rules; pushed to GitHub before experiments.
- `evidence/experiment_plan.json`: five prompt variants, including two- and three-image few-shot attempts; 256/512/1024 longest-edge comparison.
- Commit `d16976d`: preserve the failed smaller-model pilot and predeclare the official-model follow-up before test exposure.
- `evidence/dev_*.json` and paired `.jsonl`: authentic development predictions, raw model replies, validation flags, actual token counts, tensor shapes and per-image wall time.
- `evidence/selection_v1.json`: immutable chosen configuration, implementation hashes, and data identity, created before test scoring.
- `evidence/test_baseline.json` / `test_final.json`: same-row frozen-test comparisons. No test-based prompt tuning is permitted.
- `evidence/source_provenance.json`: exact official source revisions and assistance disclosure.

The Stage 1 notebook displays and verifies the saved experiments. The dated milestone reports the criterion-by-criterion self-assessment and known limitations; only the course assessor can award mastery.

An inaccurate interim progress-note field in the plan is explicitly corrected in `evidence/refinement_correction.json`; the original note and all raw results remain unchanged. Historical download/startup logs are preserved, while each result records its own actual runtime and model.

## Model and interpretation

The official starter uses SmolVLM2-2.2B. The initial SmolVLM-500M development study was stopped after repeated schema failures and contradictory exemplar copying; complete and partial raw outputs remain in `evidence/study_500m_aborted/`. The official HuggingFaceTB/SmolVLM2-2.2B-Instruct follow-up failed during model loading with insufficient GPU memory, before any evaluation rows. The next Qwen2-VL-2B quantized study ran within memory but missed all defective development images in its few-shot arm. It is retained in `evidence/study_qwen2/`. The newer Qwen3-VL-2B 4-bit follow-up uses the same Mac-native MLX backend and frozen data; `model_identity.json` records the exact active checkpoint. The memory failure is retained in `evidence/study_official_oom/`. This is a resource-motivated VLM choice, not an assertion of equivalence to the course model. Within each study, baseline and improved arms use the same checkpoint and processor settings. This is prompt-based inference, **not training**. Model selection and resource limits must be considered when interpreting accuracy and hallucinated descriptions.

`deployment.inspect(image)` loads the exact saved selection for later modules. Its note contains `verdict`, `defect_type`, `description`, plus raw-response and fallback metadata. Malformed model text produces a conservative DEFECTIVE/manual-review note, not a confirmed defect finding; aggregate metrics include these predictions and report fallback frequency. Infrastructure errors are retained as invalid predictions, never dropped.

## Reproduce

Use Python 3.12. `requirements.txt` and the full `requirements-lock.txt` describe the Apple Silicon inference environment, including MLX. For CPU/Colab review of the saved notebook, install `requirements-review.txt` instead; the default notebook does not load a VLM. The live inference runner is Mac-specific. A Colab live-inference port would require a separately documented backend and measured rerun. No paid API is used.

```bash
python -m pip install -r requirements.txt
python -m pytest -q test_inspector.py
python verify_evidence.py
```

Run these commands from this directory. The notebook's default mode displays and checks saved evidence, without redoing GPU work. To run a new study, make a separate evidence directory/version and explicitly preserve the prior study. The scripts deliberately refuse to overwrite frozen plans or completed test results.

Original experiment sequence:

```bash
python prepare_data.py
# Commit and push the frozen split BEFORE experiments.
python download_model.py
python experiment.py dev
# Commit and push selection_v1.json BEFORE test scoring.
python experiment.py test
python verify_evidence.py
```

To regenerate the evidence-review notebook after installing the review dependencies:

```bash
python -m ipykernel install --user --name risklens-review
python module3/build_delivery.py  # append only once; existing delivered notebook is already executed
```

The checked-in notebook already has the real replay outputs and can be read directly on GitHub. Do not run the original Stage 1 builder on the continuing notebook: it rebuilds only Stage 1. The delivered notebook already includes all four modules and saved outputs.

`download_model.py` downloads only the recorded pinned checkpoint artifacts into ignored `model_cache/`. Images are included so reviewers can verify image identity and inspect errors. Downloads and model loading are excluded from measured per-image runtime; image I/O, resizing, preprocessing, generation, decoding and validation are included. Timings use accelerator synchronization and one untimed exemplar warmup. Single-pass timing comparisons are descriptive, not statistical claims.

Hourly price assumption: **USD 0/hour incremental cloud rental** for the already-owned local Mac. Therefore estimated incremental cloud compute cost is USD 0/1,000 at every size. Electricity, depreciation and labor are excluded. For a nonzero hypothetical hourly rate R, the compute-only estimate is `mean_seconds_per_image * 1000 * R / 3600`; local timings should not be treated as measured cloud timings.

## Data attribution

MVTec AD images are CC BY-NC-SA 4.0; see `data/ATTRIBUTION.md`. This balanced bottle-only subset is not the full MVTec benchmark. Good images come from MVTec's training partition and defective images from its test partition, matching the supplied loader's sources; this design and the small sample limit external validity.

## Submission

The actual user fork is https://github.com/sachinmehra1/Building-Custom-AI-Main . Read the completed milestone and notebook before submission; a working implementation alone does not establish all five competency criteria.
