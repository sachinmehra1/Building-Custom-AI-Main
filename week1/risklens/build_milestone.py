"""Write the dated report from completed results, without inventing measurements."""
import json
from pathlib import Path
R=Path(__file__).resolve().parent
E=R/'evidence'
def read(n):return json.loads((E/n).read_text())
b,f=read('test_baseline.json'),read('test_final.json')
s=read('selection_v1.json')['payload'];plan=read('experiment_plan.json')
improved=f['metrics']['defect_f1']>b['metrics']['defect_f1']
status='Evidence supports Met' if improved else 'Not Yet: final F1 did not exceed baseline'
text=f'''# Module 1 milestone — 6 December 2026

Author: Sachin Mehra. Implementation and analysis assisted by Codex, as disclosed in the notebook. No model training was performed. This is a self-assessment of saved evidence, not an official course grade.

## Completed evidence

D1.1–D1.7 are implemented in [the continuing notebook](RiskLens_Module1.ipynb), with saved outputs replayed from authentic inference logs. The inherited [starter](reference/capstone_starter.ipynb) and [baseline](reference/inspect_v0.py) are preserved. The notebook replay checks evidence; it does not repeat the frozen test. Model inference was performed separately with [experiment.py](experiment.py).

| Criterion | Self-assessment | Evidence |
|---|---|---|
| C1.1 frozen split (gate) | Evidence supports Met | 40 test images, 20/class; separate 20-image development and 10-image exemplar pools; exact identities and hashes frozen and pushed before inference. |
| C1.2 inherited defects | Evidence supports Met | Actual negation-parser symptom, context-free prompt and empty descriptions diagnosed; structured inspector, explicit malformed-response fallback, model-choice explanation and software checks. |
| C1.3 measured iteration | Evidence supports Met | Five prompts on the same development set, including visual few-shot; raw replies, token counts, reasons and pre-test selection retained. |
| C1.4 performance/errors | {status} | Same 40 test images, both confusion matrices and F1, raw outputs, Stage 1 ledger and three actual error analyses. |
| C1.5 resource recommendation | Evidence supports Met | Three measured image sizes, processor shapes, observed timings and explicit cost assumption. |

## Frozen-test result

| Arm | Accuracy | Defect precision | Defect recall | Defect F1 | Seconds/image |
|---|---:|---:|---:|---:|---:|
'''
for label,r in [('Inherited baseline',b),('Selected inspector',f)]:
 m=r['metrics'];text+=f"| {label} | {m['accuracy']:.1%} | {m['defect_precision']:.3f} | {m['defect_recall']:.3f} | {m['defect_f1']:.3f} | {r['mean_seconds_per_image']:.3f} |\n"
text+=f'''
Confusion matrices use rows GOOD, DEFECTIVE and columns GOOD, DEFECTIVE, INVALID:

- Baseline: `{b['metrics']['confusion_rows_good_defective_columns_good_defective_invalid']}`.
- Final: `{f['metrics']['confusion_rows_good_defective_columns_good_defective_invalid']}`.
- Final malformed-response fallback count: {sum(r.get('note',{}).get('fallback',False) for r in f['records'])}; invalid count: {f['metrics']['invalid_count']}.
- Strict F1 improvement: **{improved}**. All rows remain in scoring.

The original substring parser treats “There is no indication of a defect” as DEFECTIVE. That actual SmolVLM pilot symptom explains possible baseline recall inflation and false positives. With the final Qwen3 checkpoint, all 40 baseline replies reached the unchanged 30-token output cap. The two false positives said it was not possible to determine whether the object was defective; the substring parser still called them DEFECTIVE. All 20 defective cases were classified GOOD. Baseline recall must therefore be interpreted from its actual counts, not assumed to be inflated in every model. The final system changes prompting, parsing and output budget together; its improvement does not isolate better visual recognition.

## Development decisions

| Prompt | Accuracy | Defect F1 | Mean input tokens |
|---|---:|---:|---:|
'''
for v in plan['prompts']:
 r=read('dev_'+v['id']+'.json');text+=f"| {v['id']} | {r['metrics']['accuracy']:.1%} | {r['metrics']['defect_f1']:.3f} | {r['mean_input_tokens']:.0f} |\n"
text+=f'''
Selected prompt: **{s['prompt']['id']}**. The predeclared rule prioritizes accuracy, fewer fallbacks, then fewer input tokens. The two-example and three-example variants tied at 65% accuracy; two examples used 1,438 versus 1,876 input tokens. The first few-shot attempt added {read('dev_v3_fewshot.json')['mean_input_tokens']-read('dev_v2.json')['mean_input_tokens']:.0f} tokens per call relative to its zero-shot counterpart. These are measured processor counts, including images and repeated prompt context.

An interim plan note prematurely said all three original Qwen3 prompts missed every defect. Completed v3 detected three; the original note and its explicit [dated correction](evidence/refinement_correction.json) are preserved. No raw result or metric was altered.

## Resolution recommendation

| Target longest edge | Dev accuracy | Defect F1 | Seconds/image | Input tokens | Incremental cloud USD/1,000 |
|---:|---:|---:|---:|---:|---:|
'''
for size in plan['sizes']:
 r=read(f'resolution_{size}.json');text+=f"| {size} | {r['metrics']['accuracy']:.1%} | {r['metrics']['defect_f1']:.3f} | {r['mean_seconds_per_image']:.3f} | {r['mean_input_tokens']:.0f} | {r['estimated_cost_per_1000_usd']:.2f} |\n"
text+=f'''
Recommend **{s['longest_edge']} pixels** for this measured configuration: the predeclared rule selects maximum development accuracy, then lowest measured time. This is not a universal resolution recommendation. All arms use identical development images and two fixed 512-pixel exemplars. Target images are resized with preserved aspect ratio and LANCZOS, without upsampling. The 1024-pixel cap therefore supplies the original 900×900 image, while the other arms supply 256×256 and 512×512. The Qwen3 processor (patch size 16, merge size 2) produces target grids 16×16, 32×32 and 56×56; the latter corresponds to processor resizing to 896×896. Two example images each retain a 32×32 grid. Total visual-token counts are 576, 768 and 1,296, respectively. The notebook displays the actual dimensions, tensor shapes and token counts for every size. Larger source inputs do not simply equal more text tokens.

Runtime: Apple M1 MacBook Air (8 GB unified memory), MLX/Metal, batch size 1, Qwen3-VL-2B-Instruct 4-bit affine quantization (group size 64), greedy decoding, seed 42. The exact pinned model revision, processor and package versions are in each result. Timing includes image loading, resizing, preprocessing, generation and parsing, with device synchronization; it excludes model downloads/loading. One reserved-image warmup precedes each process. Single-pass measurements may reflect thermal and run-order effects.

Assumed price: **USD 0/hour incremental cloud rental** on an existing local Mac. Estimated cloud rental is therefore USD 0 per 1,000 inspections for all sizes. Electricity, depreciation and labor are excluded; this is not zero total economic cost. At an assumed nonzero hourly rate R, the formula is seconds/image × 1,000 × R / 3,600; local timings are not cloud benchmarks.

## Chronology and limitations

- `38384e4`: froze data; `db9a72a`: initial plan and implementation pushed before inference.
- `d16976d`: preserved failed SmolVLM-500M pilot; `caf0617`: official model configuration.
- `7641d80`: preserved official SmolVLM2-2.2B out-of-memory failure and planned quantized Qwen2.
- `ba8d7bf`: preserved Qwen2 development failure and planned Qwen3.
- `b2fe192`: predeclared additional empty-bottle prompts from development observations; `5c64a4a`: preserved complete first-three Qwen3 results and appended variants.
- [Selection publication record](evidence/pretest_publication.json): identifies the pushed selection commit before any test inference.
- [Frozen selection](evidence/selection_v1.json): exact prompt, resolution, model, split, plan and implementation hashes. Test inference was run once per arm after this selection; no test-based tuning followed.
- [Case analysis](evidence/case_analysis.json): actual test errors examined only after scoring; proposed future experiments are hypotheses, not completed improvements.

The official larger VLM could not load within available GPU memory; failed runs and partial logs remain visible. The final quantized model is a disclosed resource-driven substitution. Low defect recall remains a material limitation even if the rubric's relative F1 criterion is met. This 40-image balanced bottle subset is not deployment validation or a full MVTec benchmark. Pretraining exposure is unknown. Local split disjointness cannot rule out pretraining contamination. Descriptions can hallucinate or omit defects despite valid JSON. Require human review for consequential decisions.

The dated Git tag `module1-2026-12-06` preserves the completed submission snapshot. Campus repository URL: https://github.com/sachinmehra1/Building-Custom-AI-Main
'''
(R/'MILESTONE.md').write_text(text)
print(R/'MILESTONE.md')
