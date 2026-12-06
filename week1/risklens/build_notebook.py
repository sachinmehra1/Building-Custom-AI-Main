"""Build an executable saved-evidence notebook; never manufacture model outputs."""
from pathlib import Path
import nbformat as nb
R=Path(__file__).resolve().parent
cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s))
def code(s):cells.append(nb.v4.new_code_cell(s))
md('''# RiskLens — Stage 1: Visual Defect Inspector
**Sachin Mehra · Saras AI Institute · D1.1–D1.7**

This continuing notebook presents the actual saved Module 1 study. GPU inference ran through `experiment.py`; the cells below reload, validate and display those genuine artifacts. Executing this notebook does not secretly repeat test inference. No training was performed. Codex assisted implementation, execution and analysis at the user's request.

The official Week 1 path now redirects to canonical teaching labs; the assessed inherited starter is preserved in `reference/capstone_starter.ipynb`. Future modules can extend this notebook using the preserved original scaffolds. See `README.md` for exact rerun commands and `MILESTONE.md` for readiness.''')
code('''import json, sys
from pathlib import Path
from IPython.display import display, Markdown, Image as DisplayImage
ROOT = Path.cwd()
if not (ROOT / 'evidence').exists():
    ROOT = ROOT / 'week1' / 'risklens'
assert (ROOT / 'evidence').exists(), 'Run from the project directory or repository root.'
sys.path.insert(0, str(ROOT))
from verify_evidence import verify
from course_support import inspection_metrics
from deployment import inspect
from inspector import parse_note
E = ROOT / 'evidence'
def read(name): return json.loads((E / name).read_text())
verify()
print(json.dumps(read('source_provenance.json'), indent=2))
print(json.dumps(read('model_identity.json'), indent=2))''')
md('''## D1.1 — Frozen evaluation split
The same 40 images (20 GOOD, 20 DEFECTIVE) are used in both test arms. Development and few-shot examples have disjoint pixel hashes. The split was committed in `38384e4` and pushed with the plan commit `db9a72a` before inference. Seed alone is insufficient: the full file identities are shown below. No test images were viewed for prompt selection.''')
code('''split = read('split_v1.json')
print('Seed:', split['payload']['seed'])
print('Created UTC:', split['created_utc'])
print('Split hash:', split['sha256'])
print('Counts:', json.dumps(split['payload']['counts'], indent=2))
for group, rows in split['payload']['splits'].items():
    print('\\n' + group.upper())
    for row in rows:
        print(row['label'], row['source_path'], row['image_id'])''')
md('''## D1.2 — Three inherited bugs
### Bug 1: negation-unsafe parser
The preserved initial SmolVLM development replies below include a negative statement about defects. They demonstrate the unchanged inherited parser, independently of the final model choice. The inherited parser searches for `DEFECT` anywhere in the reply, so negation still triggers DEFECTIVE. The fix reads an exact validated verdict field instead. This is a parser error, not evidence that the model saw damage.''')
code('''baseline_dev = read('study_500m_aborted/dev_baseline.json')
for r in baseline_dev['records'][:3]:
    print(json.dumps({k: r[k] for k in ['path', 'truth', 'raw', 'note', 'prediction']}, indent=2))
print((ROOT/'reference/inspect_v0.py').read_text())''')
md('''### Bug 2: context-free prompt
`Is this defective?` supplies no bottle context or criteria distinguishing rim breakage, contamination and ordinary reflections. The exact raw replies above are generic rather than a structured inspection. In the later Qwen3 run, the original 30-token budget can also truncate the answer before its verdict; that additional observed limitation is preserved, not silently repaired in the baseline. The domain prompt adds a visible-defect checklist and rules for normal highlights. The measured ladder below tests the effect; prompt specificity by itself is not proof of better visual reasoning.''')
md('''### Bug 3: empty downstream description
Every inherited note above has `defect_type=None` and an empty `description`, regardless of the generated answer. Such a note supplies no visible evidence to retrieval or the Analyst. The improved prompt requests meaningful descriptions; validation rejects empty descriptions and missing defect types. A nonempty description can still be inaccurate, which is examined in D1.5.''')
md('''## D1.3 — Working structured inspector
`deployment.inspect(image)` uses the exact selected model, prompt, examples, image size and decoder/parser used in evaluation. `inspector.py` validates the contract. Malformed replies receive an explicit conservative manual-review fallback, retain the raw reply, and remain in scoring; infrastructure failures remain invalid rows.

The initial SmolVLM-500M pilot failed to produce useful structured notes and was stopped. Its full and partial raw outputs are preserved in `evidence/study_500m_aborted/`; it is not presented as a completed ladder. The official SmolVLM2-2.2B follow-up failed during loading due to insufficient GPU memory; no evaluation rows were produced. The Qwen2-VL study then produced valid few-shot notes but no defect recall and was rejected before test scoring. The final backend uses the exact quantized VLM recorded in `model_identity.json`, through Mac-native MLX. This resource-motivated choice is disclosed and its exact quantization settings are recorded. Baseline and improved arms share the checkpoint and greedy decoding.''')
code('''import inspect as python_inspect
print((ROOT/'deployment.py').read_text())
print(python_inspect.getsource(parse_note))
# Explicit software fixtures: NOT VLM experiment or accuracy evidence.
for fixture in ['not JSON', '{"verdict":"GOOD","defect_type":null,"description":"No defects found."}']:
    print('Software fixture:', fixture)
    print(parse_note(fixture))
print('Actual public inspect(image) smoke check on reserved exemplar:', json.dumps(read('public_inspector_smoke.json'),indent=2))
print((E/'software_tests.log').read_text())
print('Earlier failed pilot:', (E/'study_500m_aborted/STATUS.json').read_text())
print('Official-model load failure:', (E/'study_official_oom/STATUS.json').read_text())
print('Qwen2 development rejection:', (E/'study_qwen2/STATUS.json').read_text())''')
md('''## D1.4 — Measured development prompt ladder
All five prompts use the same 20 development images. Few-shot images come only from the separate exemplar pool. The initial three prompts and selection tie-breaks were declared before experiments; two follow-up prompts were declared from development observations before their own runs and before test exposure. Input-token totals are observed processor outputs, not estimates from word counts.''')
code('''plan = read('experiment_plan.json')
print('Correction to an interim progress-note field:', json.dumps(read('refinement_correction.json'), indent=2))
for variant in plan['prompts']:
    print('\\nPROMPT', variant['id'], '\\nReason:', variant['reason'], '\\n', variant['text'])
    for example in variant.get('examples', []):
        row = next(r for r in split['payload']['splits']['exemplars'] if r['image_id']==example['image_id'])
        display(DisplayImage(filename=str(ROOT/row['path']), width=240))
        print(example['note'])
    result = read('dev_'+variant['id']+'.json')
    print(json.dumps({'metrics':result['metrics'], 'mean_input_tokens':result['mean_input_tokens'],
          'mean_seconds_per_image':result['mean_seconds_per_image'],
          'fallback_count':sum(r.get('note',{}).get('fallback',False) for r in result['records'])},indent=2))
print('Initial few-shot added input tokens per call:', read('dev_v3_fewshot.json')['mean_input_tokens']-read('dev_v2.json')['mean_input_tokens'])
print('Empty-bottle few-shot added input tokens per call:', read('dev_v5_empty_fewshot.json')['mean_input_tokens']-read('dev_v4_empty_bottle.json')['mean_input_tokens'])''')
code('''table = ['| Prompt | Dev accuracy | Defect F1 | Fallbacks | Mean input tokens |', '|---|---:|---:|---:|---:|']
for v in plan['prompts']:
    r=read('dev_'+v['id']+'.json')
    n=sum(x.get('note',{}).get('fallback',False) for x in r['records'])
    table.append(f"| {v['id']} | {r['metrics']['accuracy']:.1%} | {r['metrics']['defect_f1']:.3f} | {n} | {r['mean_input_tokens']:.0f} |")
display(Markdown('\\n'.join(table)))''')
md('''## D1.7 — Resolution and budget experiment
The chosen prompt is measured at three longest-edge caps on the same development images. The resize does not upscale: caps 256/512/1024 produce actual input dimensions 256×256, 512×512 and 900×900. The processor uses 16-pixel patches and a merge factor of 2; observed target grids are 16×16, 32×32 and 56×56 (896×896 after processor resizing). With two 512-pixel examples, total visual-token counts are 576, 768 and 1,296. Examples, if selected, stay at 512 pixels. Timing includes image I/O, resizing, preprocessing, generation and parsing; excludes downloads/loading; uses device synchronization and a reserved-image warmup. Single-pass differences may include thermal, cache and run-order effects.

The price assumption is USD 0/hour **incremental cloud rental** on an existing local Mac. Electricity, depreciation and labor are excluded; this is not a claim of zero total economic cost.''')
code('''table=['| Longest edge | Dev accuracy | Seconds/image | Input tokens | Incremental cloud USD/1,000 |','|---:|---:|---:|---:|---:|']
for size in plan['sizes']:
    r=read(f'resolution_{size}.json')
    table.append(f"| {size} | {r['metrics']['accuracy']:.1%} | {r['mean_seconds_per_image']:.3f} | {r['mean_input_tokens']:.0f} | {r['estimated_cost_per_1000_usd']:.2f} |")
display(Markdown('\\n'.join(table)))
for size in plan['sizes']:
    result = read(f'resolution_{size}.json')
    print(json.dumps({'longest_edge':size, 'accuracy':result['metrics']['accuracy'],
          'seconds_per_image':result['mean_seconds_per_image'],
          'mean_input_tokens':result['mean_input_tokens'], 'incremental_cloud_usd_per_1000':result['estimated_cost_per_1000_usd'],
          'observed_processor_shapes':result['records'][0].get('processor_shapes'),
          'actual_resized_dimensions':result['records'][0].get('resized_dimensions')},indent=2))
selection = read('selection_v1.json')
print('Frozen final selection:', json.dumps(selection, indent=2))
print('Hardware:', json.dumps(read('hardware.json'),indent=2))
print('Processor configuration:', json.dumps(read('resolution_512.json')['environment']['processor'],indent=2))''')
md('''## D1.6 — Frozen-test evaluation and ledger
Baseline and final results below use identical test identities. DEFECTIVE is the positive class. Invalid predictions are retained in a third confusion-matrix column and in the accuracy denominator; an invalid defective row is a false negative. Manual-review fallbacks are counted as DEFECTIVE and separately disclosed. Final F1 must strictly exceed baseline F1 for C1.4; the notebook does not relabel a failure as mastery.''')
code('''base, final = read('test_baseline.json'), read('test_final.json')
for title, result in [('Baseline',base),('Final',final)]:
    assert result['metrics']==inspection_metrics(result['records'])
    print(title, json.dumps(result['metrics'],indent=2))
    print('Fallback count:',sum(r.get('note',{}).get('fallback',False) for r in result['records']))
    print('Mean seconds/image:',result['mean_seconds_per_image'])
    print('Estimated incremental cloud USD/1000:',result['estimated_cost_per_1000_usd'])
print('Confusion matrix rows: GOOD, DEFECTIVE; columns: GOOD, DEFECTIVE, INVALID')
print('Final F1 exceeds baseline:',final['metrics']['defect_f1']>base['metrics']['defect_f1'])
print('Environment:',json.dumps(final['environment'],indent=2))
print('Saved ledger:',(ROOT/'capstone_metrics.json').read_text())''')
md('''High baseline recall can result from calling almost everything defective. It must be read with false positives and precision. The initial SmolVLM raw-response evidence shows how negated defect mentions inflate the inherited parser's positive rate. The final Qwen3 baseline may instead have low recall because its 30-token answers stop before a verdict; inspect the reported counts rather than assuming inflation occurred in every model. Any improvement from corrected parsing is a valid system improvement but should not be attributed entirely to better visual recognition.''')
md('''## D1.5 — Actual error / borderline case analysis
The images below were inspected only after final configuration selection and test scoring. Hypotheses are tentative. Cases are labeled as actual errors or borderline correct cases; no subsequent prompt tuning is performed on them.''')
code('''cases=read('case_analysis.json')
for case in cases:
    display(Markdown('### '+case['kind']+' — '+case['path']))
    display(DisplayImage(filename=str(ROOT/case['path']),width=400))
    print(json.dumps(case,indent=2))''')
md('''## Milestone status and limitations
Read the actual criterion-by-criterion status below. Software test success is distinct from model performance and rubric mastery. The model's pretrained exposure to MVTec images is unknown; hash-disjoint local splits do not rule out pretraining contamination. This is a small bottle-only study and not deployment validation.''')
code("display(Markdown((ROOT/'MILESTONE.md').read_text()))")
notebook=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}})
nb.write(notebook,R/'RiskLens_Module1.ipynb')
print(R/'RiskLens_Module1.ipynb')
