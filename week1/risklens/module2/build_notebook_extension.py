"""Append Stage 2 replay cells while preserving Stage 1's saved cells exactly."""
from pathlib import Path
import json,hashlib
import nbformat as nb
R=Path(__file__).resolve().parent;path=R.parent/'RiskLens_Module1.ipynb'
book=nb.read(path,as_version=4);marker='# STAGE 2 · Custom Knowledge'
for i,c in enumerate(book.cells):
 if c.cell_type=='markdown' and c.source.startswith(marker):book.cells=book.cells[:i];break
original=hashlib.sha256(json.dumps(book.cells,sort_keys=True).encode()).hexdigest();count=len(book.cells);cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s))
def code(s):cells.append(nb.v4.new_code_cell(s))
md('''# STAGE 2 · Custom Knowledge: RAG, KAG & GraphRAG
**Module 2 · D2.1–D2.7 · 6 December 2026**

This is the same continuing notebook. Stage 1 cells and their original saved outputs are preserved above. These Stage 2 cells replay and validate real separately executed experiments; they do not secretly rerun inference. Frozen data, failed answer versions, raw model/judge replies and dated commits establish chronology.

**Readiness:** the retrieval baseline already reached 100% recall@4, so strict improvement was impossible on this frozen benchmark. C2.2 is **Not Yet**. The milestone below reports the remaining evidence and limitations honestly; this is not a claim of Module 2 mastery.''')
code('''import json, sys
from pathlib import Path
from IPython.display import display, Markdown
M2 = Path.cwd()
if (M2/'week1/risklens/module2').exists(): M2=M2/'week1/risklens/module2'
elif (M2/'module2').exists(): M2=M2/'module2'
assert (M2/'evidence/corpus_gold_v1.json').exists()
sys.path.insert(0,str(M2)); sys.path.insert(0,str(M2.parent))
from verify_module2 import verify as verify_module2
verify_module2()
M2E=M2/'evidence'
def m2read(n): return json.loads((M2E/n).read_text())
print('Pinned identities:',json.dumps(m2read('model_identities.json'),indent=2))''')
md('''## D2.1 — Corpus, provenance and source authority
120 real Amazon Appliances reviews are preserved with row number, pinned dataset revision, product identifier, timestamp and text hash. Reviews are consumer reports, not specifications for the course's fictional products. All four CAPSTONE_DOCS retain their exact IDs and texts. Two explicitly authored simulation bulletins add testable facts and cross-document links. Corpus inspection preceded gold authoring and index construction; commit `fb2cc0d` was pushed before indexing. The complete snapshot is [corpus_gold_v1.json](module2/evidence/corpus_gold_v1.json).''')
code('''m2frozen=m2read('corpus_gold_v1.json'); m2corpus=m2frozen['payload']['corpus']; m2gold=m2frozen['payload']['gold']
print('Freeze time:',m2frozen['created_utc'],'Hash:',m2frozen['sha256'])
print('Sources:',len(m2corpus),'Reviews:',sum(d['kind']=='review' for d in m2corpus))
print('IDs:',[d['source'] for d in m2corpus])
for doc in m2corpus:
    if doc['kind']=='doc': print(json.dumps(doc,indent=2))
print('Representative real-review provenance:',json.dumps(m2corpus[3],indent=2))
print(m2frozen['payload']['corpus_notes'])''')
md('''## D2.2 — Pre-index gold and unsupported questions
There are 24 questions, including four questions requiring every listed source. Each has a reference answer. Five genuinely unsupported questions were frozen separately before generation. This benchmark is used for controlled comparison and generation revisions; it is not an unseen estimate of generalization. No questions were replaced after the retrieval ceiling became visible.''')
code('''for item in m2gold: print(json.dumps(item,indent=2))
print('Frozen unsupported cases:',json.dumps(m2read('refusal_cases_v1.json'),indent=2))
print('Original plan:',json.dumps(m2read('plan_v1.json'),indent=2))''')
md('''## D2.3 and D2.7 — Baseline, prefix and measured hybrid upgrade
RiskLens recall@k is the fraction of questions for which **all** required source IDs appear in the first k hits; it is not average fractional source recall. All arms share the exact same corpus, BGE checkpoint, normalized source vectors and question set. The original unprefixed baseline logic is preserved. The prefix is one candidate; the additional measured lever is BM25/dense reciprocal-rank fusion. Whole-source passages avoid splitting these short documents, and measured token lengths show no truncation.

**Decision: reject hybrid; retain unprefixed dense under the declared simplicity tie-break.** All three arms tie at recall@4=1.000; hybrid loses recall@1. This does not meet C2.2. The required strict improvement cannot be obtained by changing a score label or quietly replacing this gold set.''')
code('''m2retrieval=m2read('retrieval_results.json')
table=['| Method | Recall@1 | Recall@2 | Recall@4 | Recall@8 |','|---|---:|---:|---:|---:|']
for name,data in m2retrieval.items():
    table.append('| '+name+' | '+' | '.join(f"{data['table'][f'recall@{k}']:.3f}" for k in [1,2,4,8])+' |')
display(Markdown('\\n'.join(table)))
print('Selection:',json.dumps(m2read('retrieval_selection.json'),indent=2))
print('Index:',json.dumps(m2read('index_manifest.json'),indent=2))
print('Inherited baseline:',(M2/'retrieve_v0_reference.py').read_text())
for row in m2retrieval['prefixed']['records']:
    if row['k']==2 and not row['all_required_found']: print('Actual candidate miss:',json.dumps(row,indent=2))''')
md('''## D2.4 — Working evidence engine, citations and refusals
`module2.api.rag_answer(question,k)` returns the answer and actual hits. The generation prompt places context first, rules second and question last. The initial 1.5B free-form run omitted citations; its raw replies and guarded refusals remain visible. A structured revision requested exact quotations. The validator only accepts actual spans from retrieved sources, records bracket normalization, and corrects a source only when an exact quotation uniquely identifies another retrieved passage. It refuses invalid quotations instead of inventing support.

A later model-only 4B run uses that same structured prompt and validator. Every version is retained; this is disclosed iteration, not a fresh untouched generation test. Quotation provenance does not establish source truth, full relevance, or correct product applicability. The final model/selection and actual failures are shown below.''')
code('''print('Generation selection:',json.dumps(m2read('generation_selection.json'),indent=2))
print('Final public interface:',(M2/'api.py').read_text())
print('Validation implementation:',(M2/'grounded_engine.py').read_text())
for name in ['answer_format_revision_v2.json','citation_repair_plan.json','generation_model_revision_v3.json']:
    print(name,json.dumps(m2read(name),indent=2))
m2answers=m2read('answers_final.json')
print('Actual model environment:',json.dumps(m2answers['environment'],indent=2))
print('Exact rules:',m2answers['rules'])
for row in m2answers['records']:
    print(row['id'],row['question'],'\\nANSWER:',row['answer'])
    print('Sources:',[h['source'] for h in row['hits']], 'Fallback:',row['validation_fallback'],'Corrections:',row['corrections'])
print('Source-span software checks:',(M2E/'software_tests_final.log').read_text())
print('Extra API interface check (unnecessary refusal; excluded from benchmark):',json.dumps(m2read('api_smoke.json'),indent=2))''')
md('''## D2.5 — Separate faithfulness and relevance judgments
Both axes use a declared 0/1/2 scale on all 24 gold answers, with full raw judge replies retained. A faithful refusal can still score zero relevance on an answerable question. Aggregate scores are sum(score)/(2×24); invalid judgments count as zero in that primary aggregate and are separately disclosed. Three labeled constructed calibration cases are excluded from model-performance averages.

The 4B checkpoint is used for judging and the 4B generation candidate: shared weights can favor its own style, repeat its misunderstandings and inflate scores. These scores are not independent validation or objective truth. A separate Codex-assisted audit checks claims/refusals and reports disagreements; it is not a human assessor's grade.''')
code('''m2judges=m2read('judgments_v2.json')
print('Judge:',json.dumps(m2judges['environment'],indent=2))
print('Scoring instructions:',m2judges['instructions'])
for row in m2judges['records']:
    print(row['id'],row['group'],json.dumps({k:row.get(k) for k in ['faithfulness','relevance','valid','reason','raw']},ensure_ascii=False))
print('Aggregation:',m2judges['aggregation'])
print('Recorded judge interruption/continuation:',json.dumps(m2judges.get('continuation'),indent=2))
print('Claim/refusal audit:',json.dumps(m2read('claim_audit.json'),indent=2))
print('Judge/audit disagreements:',json.dumps(m2read('judge_audit_comparison.json'),indent=2))''')
md('''## D2.6 — Saved Stage 2 metrics and one complete evidence trace
The ledger distinguishes retrieval, faithfulness, relevance, meaningful refusal, fallback and answer completeness. Raw refusal phrase matches are not automatically counted as meaningful refusals. Below, G21 is traced from question through actual passages to the final answer and audit. Missing or irrelevant information remains visible.''')
code('''m2trace=next(r for r in m2answers['records'] if r['id']=='G21')
print('QUESTION:',m2trace['question'])
for hit in m2trace['hits']: print(json.dumps(hit,indent=2))
print('RAW MODEL OUTPUT:',m2trace['raw'])
print('FINAL ANSWER:',m2trace['answer'])
print('Claim audit:',json.dumps(next(r for r in m2read('claim_audit.json')['records'] if r['id']=='G21'),indent=2))
print('Saved ledger:',(M2.parent/'capstone_metrics.json').read_text())
print('Stage 2 summary:',json.dumps(m2read('stage2_summary.json'),indent=2))''')
md('''## D2.7 design note — Graph-assisted reasoning, cost and future handoff
The following discussion distinguishes a possible source-link hop from full GraphRAG/KAG and states what was actually measured.''')
code(r"""import re
def display_m2_document(name):
    text=(M2/name).read_text()
    text=re.sub(r'\]\((?!https?://|#)([^)]+)\)',lambda match:'](module2/'+match.group(1)+')',text)
    display(Markdown(text))
display_m2_document('DESIGN.md')
display_m2_document('MILESTONE.md')""")
book.cells.extend(cells);nb.write(book,path)
(R/'evidence/notebook_extension_plan.json').write_text(json.dumps({'preserved_stage1_cells':count,'preserved_cells_sha256':original,'new_stage2_cells':len(cells),'mode':'Execute appended Stage 2 cells only; preserve original Stage 1 cell outputs. Whole notebook remains executable for evidence review.'},indent=2))
print(path)
