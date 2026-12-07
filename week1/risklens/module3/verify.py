"""Replay substantive evidence checks, without training or generation."""
import json,hashlib,sys
from pathlib import Path
R=Path(__file__).resolve().parent;E=R/'evidence';sys.path.insert(0,str(R.parent))
from course_support import stable_hash,format_ok

def verify():
 for p in E.glob('*.json'):
  x=json.loads(p.read_text())
  if 'payload' in x and 'sha256' in x:assert stable_hash(x['payload'])==x['sha256'],p.name
 data=json.loads((E/'data_v1.json').read_text())['payload'];card=json.loads((E/'dataset_card_v1.json').read_text())['payload'];summary=json.loads((E/'stage3_summary.json').read_text())['payload']
 assert card['n_raw']>=150 and len(data['test'])>=25 and card['max_train_test_similarity']<=.90
 ids={k:{r['id'] for r in v} for k,v in data.items()}
 assert not ids['train']&ids['test'] and not ids['validation']&(ids['train']|ids['test'])
 removed=json.loads((E/'cleaning_v1.json').read_text())['payload']['removed']
 assert len({r['id'] for r in removed})==len(removed)
 assert sum(map(len,data.values()))+len(removed)==card['n_raw']
 configs={a:json.loads((E/f'{a}_plan.json').read_text())['payload']['configuration'] for a in ['run_a','run_b']}
 diff={k for k in configs['run_a'] if configs['run_a'][k]!=configs['run_b'][k]}
 assert diff=={'learning_rate','adapter_path'},diff
 for arm in ['run_a','run_b']:
  adapter=R/'adapters'/arm/'adapters.safetensors';assert adapter.stat().st_size>1000
  completion=json.loads((E/f'{arm}_completion.json').read_text());assert completion['exit_code']==0 and completion['adapter_exists']
  frozen=json.loads((E/'test_frozen_v1.json').read_text());assert frozen['created_utc']<completion['completed_utc']
 for arm in ['base','run_a','run_b']:
  rows=[json.loads(s) for s in (E/f'generations_{arm}.jsonl').read_text().splitlines()]
  assert {r['id'] for r in rows}==ids['validation']|ids['test']
  assert len(rows)==len(ids['validation']|ids['test'])
  for r in rows:
   assert r['format_ok']==format_ok(r['output'])
   expected=None if arm=='base' else hashlib.sha256((R/'adapters'/arm/'adapters.safetensors').read_bytes()).hexdigest()
   assert r['adapter_sha256']==expected
 judgments=[json.loads(x) for x in (E/'judgments_v1.jsonl').read_text().splitlines()]
 tasks=json.loads((E/'judge_tasks_v1.json').read_text())['payload']['tasks'];by={r['key']:r for r in tasks}
 assert len(judgments)==len(tasks)==210 and len({r['key'] for r in judgments})==210
 assert all(all(r[k]==v for k,v in by[r['key']].items()) for r in judgments)
 print('Verified frozen IDs/counts, actual adapters, one-variable plans, clean baseline identity and saved format results.')
 return {'n_train':card['n_train'],'n_test':card['n_test'],'maximum_cosine':card['max_train_test_similarity'],'selected_adapter':summary['selected_adapter']}
if __name__=='__main__':print(verify())
