"""Replay measurement arithmetic and frozen lineage without model inference."""
import json,sys,math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;E=R/'evidence';sys.path.insert(0,str(R.parent))
from course_support import stable_hash,format_ok

def verify():
 for p in E.glob('*.json'):
  x=json.loads(p.read_text())
  if 'payload' in x:assert stable_hash(x['payload'])==x['sha256'],p.name
 g=json.loads((E/'gate_v1.json').read_text());s=json.loads((E/'results_v1.json').read_text())['payload'];assert s['gate_sha256']==g['sha256']
 ids=g['payload']['stage3']['test_ids'];assert len(ids)==25
 for arm,m in s['results'].items():
  rows=[json.loads(x) for x in (E/f'{arm}_requests.jsonl').read_text().splitlines()];assert [(x['repeat'],x['id']) for x in rows]==[(i,j) for i in range(2) for j in ids]
  assert all(r['format_ok']==format_ok(r['output']) for r in rows)
  assert all(g['created_utc']<r['recorded_utc'] for r in rows)
  assert m['format_rate']==sum(r['format_ok'] and not r['error'] for r in rows[:25])/25
  detail=[r for r in s['answer_level'] if r['arm']==arm];assert [r['id'] for r in detail]==ids
  assert math.isclose(m['content_mean_cosine'],sum(r['content_cosine'] for r in detail)/25,abs_tol=1e-7)
  ok=[r for r in rows if not r['error']];times=[r['seconds'] for r in ok]
  assert math.isclose(m['p95_seconds'],float(np.percentile(times,95)))
  assert math.isclose(m['tokens_per_second'],sum(r['output_tokens'] for r in ok)/sum(times))
  assert math.isclose(m['compression_ratio_tensor'],s['results']['fp16_reference']['tensor_bytes']/m['tensor_bytes'])
  assert math.isclose(m['hours_per_1000_reports'],sum(times)/len(times)*1000/3600)
  assert m['benchmark_attempted']==50 and m['benchmark_successes']==len(ok)
 for arm,c in s['comparisons'].items():
  for check in c['checks']:
   ref=s['results'][check['reference']];cand=s['results'][arm]
   assert math.isclose(check['format_drop_percentage_points'],100*(ref['format_rate']-cand['format_rate']),abs_tol=1e-9)
   assert math.isclose(check['content_drop_mean_cosine'],ref['content_mean_cosine']-cand['content_mean_cosine'],abs_tol=1e-9)
   assert check['passed']==(check['format_drop_percentage_points']<=4+1e-9 and check['content_drop_mean_cosine']<=.03+1e-9)
 selected=next((a for a in ['q4','q8'] if s['comparisons'][a]['passed'] and s['comparisons'][a]['smaller_than_fp16']),'stage3_control');assert selected==s['selected_arm']
 print('Verified all 200 measured requests, frozen IDs, gate chronology, ratios, timings, token throughput and original-gate decision.')
 return s
if __name__=='__main__':verify()
