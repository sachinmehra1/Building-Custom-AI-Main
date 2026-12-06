"""Recheck recorded evidence without model downloads or inference."""
import json,hashlib,sys,math
from pathlib import Path
R=Path(__file__).resolve().parent;E=R/'evidence';sys.path.insert(0,str(R.parent))
from course_support import stable_hash,validate_corpus_gold

def read(n):return json.loads((E/n).read_text())
def verify():
 for name in ['corpus_gold_v1.json','reviews_v1.json','refusal_cases_v1.json','plan_v1.json','index_manifest.json','retrieval_selection.json','answer_format_revision_v2.json','citation_repair_plan.json','generation_model_revision_v3.json']:
  r=read(name);assert stable_hash(r['payload'])==r['sha256'],name
 frozen=read('corpus_gold_v1.json');p=frozen['payload'];corpus={d['source']:d for d in p['corpus']};gold={g['id']:g for g in p['gold']}
 validate_corpus_gold(p['corpus'],p['gold'],read('official_docs.json'))
 assert all(corpus[r['source']]==r and hashlib.sha256(r['text'].encode()).hexdigest()==r['provenance']['text_sha256'] for r in read('reviews_v1.json')['payload']['reviews'])
 assert frozen['created_utc']<read('index_manifest.json')['created_utc']
 assert hashlib.sha256((E/'index.faiss').read_bytes()).hexdigest()==read('index_manifest.json')['payload']['index_sha256']
 def hits_ok(hits):
  assert len({h['source'] for h in hits})==len(hits)
  for h in hits:assert h['text']==corpus[h['source']]['text'] and h['kind']==corpus[h['source']]['kind'] and math.isfinite(h['score'])
 results=read('retrieval_results.json')
 for arm,data in results.items():
  for k in [1,2,4,8]:
   rows=[r for r in data['records'] if r['k']==k];assert len(rows)==len(gold)
   assert [r['q'] for r in rows]==[g['q'] for g in p['gold']]
   for r,g in zip(rows,p['gold']):
    hits_ok(r['hits']);assert len(r['hits'])==k
    assert r['required_sources']==g['sources']
    assert r['all_required_found']==(set(g['sources'])<={h['source'] for h in r['hits']})
   assert data['table'][f'recall@{k}']==sum(r['all_required_found'] for r in rows)/len(rows)
 selected=read('retrieval_selection.json')['payload'];assert selected['method']==max(results,key=lambda a:results[a]['table']['recall@4'])
 assert selected['implementation_sha256']==hashlib.sha256((R/'retrieval.py').read_bytes()).hexdigest()
 checked=[]
 for name in ['answers_v1.json','answers_v2.json','answers_validated_v2.json','answers_v3.json','answers_final.json']:
  if not (E/name).exists():continue
  data=read(name);rows=data['records'];assert len(rows)==29
  if (E/name).with_suffix('.jsonl').exists():assert [json.loads(s) for s in (E/name).with_suffix('.jsonl').read_text().splitlines()]==rows
  expected=[g['q'] for g in p['gold']]+read('refusal_cases_v1.json')['payload'];assert [r['question'] for r in rows]==expected
  for r in rows:
   hits_ok(r['hits'])
   if r['group']=='gold':
    recorded=next(x for x in results[selected['method']]['records'] if x['q']==r['question'] and x['k']==4)
    assert r['hits']==recorded['hits']
   if name in ['answers_validated_v2.json','answers_v3.json','answers_final.json']:
    from grounded_engine import validate_render
    answer,validation=validate_render(r['raw'],r['hits']);assert answer==r['answer']
    for k,v in validation.items():assert r[k]==v
  checked.append(name)
 if (E/'judgments_v2.json').exists():
  from judging import parse
  j=read('judgments_v2.json');assert len(j['records'])==27
  assert [json.loads(line) for line in (E/'judgments_v2.jsonl').read_text().splitlines()]==j['records']
  if (E/'judge_continuation.json').exists():
   continuation=read('judge_continuation.json');prefix=b''.join((E/'judgments_v2.jsonl').read_bytes().splitlines(keepends=True)[:len(continuation['preserved_ids'])])
   assert hashlib.sha256(prefix).hexdigest()==continuation['partial_jsonl_sha256']
  for r in j['records']:
   for k,v in parse(r['raw']).items():assert r[k]==v
  assert [r['id'] for r in j['records'] if r['group']=='gold']==list(gold)
 if (E/'claim_audit.json').exists():
  a=read('claim_audit.json');assert len(a['records'])==29
  for audit,row in zip(a['records'],read('answers_final.json')['records']):assert audit['id']==row['id']
 report={'corpus_sources':len(corpus),'real_reviews':sum(d['kind']=='review' for d in corpus.values()),'gold_questions':len(gold),'multihop':sum(g['multihop'] for g in gold.values()),'verified_answer_files':checked,'retrieval_improvement':selected['improved']}
 print(json.dumps(report,indent=2));return report
if __name__=='__main__':verify()
