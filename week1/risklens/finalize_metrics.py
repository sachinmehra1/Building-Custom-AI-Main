"""Derive the Stage 1 ledger only from complete authentic result files."""
import json,os,statistics
from pathlib import Path
from course_support import record_metrics,stable_hash
from verify_evidence import verify
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
verify()
def read(n):return json.loads((ROOT/'evidence'/n).read_text())
baseline,final=read('test_baseline.json'),read('test_final.json')
assert len(baseline['records'])==len(final['records'])==40
metrics={**final['metrics'],'baseline_metrics':baseline['metrics'],'baseline_defect_f1':baseline['metrics']['defect_f1'],'improved_defect_f1':final['metrics']['defect_f1']>baseline['metrics']['defect_f1'],'fallback_count':sum(r.get('note',{}).get('fallback',False) for r in final['records']),'mean_seconds_per_image':final['mean_seconds_per_image'],'hourly_price_usd':0.0,'estimated_cost_per_1000_usd':final['estimated_cost_per_1000_usd'],'cost_scope':'Incremental cloud rental only; existing local Mac, excludes electricity/depreciation/labor.','split_sha256':read('split_v1.json')['sha256'],'selection_sha256':read('selection_v1.json')['sha256'],'baseline_results_sha256':stable_hash(baseline),'final_results_sha256':stable_hash(final),'trained':False}
if not (ROOT/'capstone_metrics.json').exists():record_metrics('stage1_vlm',**metrics)
else:assert json.loads((ROOT/'capstone_metrics.json').read_text())['stage1_vlm']==metrics
print(json.dumps(metrics,indent=2))
