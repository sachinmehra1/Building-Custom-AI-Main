"""Continue interrupted scoring without repeating or replacing any recorded judgment."""
import json,hashlib
from answering import LanguageModel,E,read,utc
from judging import INSTRUCTIONS,prompt,parse
path=E/'judgments_v2.jsonl';records=[json.loads(s) for s in path.read_text().splitlines()]
assert not (E/'judgments_v2.json').exists()
ids=[r['id'] for r in records];assert len(ids)==len(set(ids))
assert ids==[f'G{i:02d}' for i in range(1,11)],'Audit unexpected partial state before continuation'
continuation={'recorded_utc':utc(),'reason':'Execution session disappeared; no judging process remained. No terminal error was recorded, so cause is unknown.','preserved_ids':ids,'partial_jsonl_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rerun_recorded_cases':False,'same_model_prompt_and_decoder':True}
with (E/'judge_continuation.json').open('x') as f:json.dump(continuation,f,indent=2)
lm=LanguageModel('judge');gold={g['id']:g for g in read('corpus_gold_v1.json')['payload']['gold']}
calibration=[{'id':'CAL01','q':'What is the kettle warranty?','answer':'The kettle has a 1.7 L capacity. [spec_kettle]','expected':{'faithfulness':2,'relevance':0}}, {'id':'CAL02','q':'What is the kettle warranty?','answer':'The kettle warranty is 60 months. [spec_kettle]','expected':{'faithfulness':0,'relevance':2}}, {'id':'CAL03','q':'What is the kettle warranty?','answer':'The kettle warranty is 24 months. [spec_kettle]','expected':{'faithfulness':2,'relevance':2}}]
with path.open('a') as out:
 for row in read('answers_final.json')['records']:
  if row['group']!='gold' or row['id'] in ids:continue
  g=gold[row['id']];result=lm.call(prompt(row['question'],row['answer'],row['hits'],g['ref']))
  record={'id':row['id'],'group':'gold',**result,**parse(result['raw'])};records.append(record);out.write(json.dumps(record)+'\n');out.flush();print(row['id'],record['faithfulness'],record['relevance'],flush=True)
 for c in calibration:
  hits=[next(d for d in read('official_docs.json') if d['source']=='spec_kettle')]
  result=lm.call(prompt(c['q'],c['answer'],hits,'24 months'))
  record={'id':c['id'],'group':'constructed_calibration_not_model_performance','case':c,**result,**parse(result['raw'])};records.append(record);out.write(json.dumps(record)+'\n');out.flush();print(c['id'],record['faithfulness'],record['relevance'],flush=True)
with (E/'judgments_v2.json').open('x') as out:json.dump({'environment':lm.env,'instructions':INSTRUCTIONS,'records':records,'continuation':continuation,'aggregation':'24 gold answers. Report per-axis sum(score)/(2*24), invalids counted as zero; also report valid-only means and invalid count. Calibration cases excluded.'},out,indent=2)
