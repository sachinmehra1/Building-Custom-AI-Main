import json,hashlib,sys
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent.parent))
from course_support import stable_hash,validate_corpus_gold

def verify():
 for name in ['corpus_gold_v2.json','plan_v2.json','index_manifest.json','retrieval_results.json','selection.json']:
  d=json.loads((R/name).read_text());assert stable_hash(d['payload'])==d['sha256'],name
 f=json.loads((R/'corpus_gold_v2.json').read_text());p=f['payload'];by={d['source']:d for d in p['corpus']}
 official=json.loads((R.parent/'evidence/official_docs.json').read_text());validate_corpus_gold(p['corpus'],p['gold'],official)
 old=json.loads((R.parent/'evidence/corpus_gold_v1.json').read_text())['payload']['corpus']
 assert all(by[d['source']]==d for d in old)
 index=json.loads((R/'index_manifest.json').read_text());assert f['created_utc']<index['created_utc']
 assert hashlib.sha256((R/'vectors.npy').read_bytes()).hexdigest()==index['payload']['vectors_sha256']
 results=json.loads((R/'retrieval_results.json').read_text())['payload']
 for arm,d in results.items():
  for k in [1,2,4,8]:
   rows=[r for r in d['records'] if r['k']==k];assert len(rows)==24
   for r,g in zip(rows,p['gold']):
    assert r['q']==g['q'] and r['required_sources']==g['sources']
    assert len(r['hits'])==k and len({h['source'] for h in r['hits']})==k
    assert r['all_required_found']==(set(g['sources'])<={h['source'] for h in r['hits']})
    for h in r['hits']:assert h['text']==by[h['source']]['text'] and h['kind']==by[h['source']]['kind']
   assert d['table'][f'recall@{k}']==sum(r['all_required_found'] for r in rows)/24
 assert results['linked']['table']['recall@4']>results['baseline']['table']['recall@4']
 print('Verified original corpus preserved, frozen-before-index chronology, all actual source texts, and replayed every retrieval score.')
 return {a:d['table'] for a,d in results.items()}
if __name__=='__main__':print(verify())
