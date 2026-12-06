"""Summarize only completed, saved generations and judgments; never invent missing scores."""
import json
from runtime import E,R,read
from course_support import freeze_record

def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]
def main():
 data=read('data_v1.json')['payload'];judgments=rows(E/'judgments_v1.jsonl');assert len(judgments)==6*(len(data['test'])+len(data['validation']))
 summary={}
 for split in ['validation','test']:
  ids={r['id'] for r in data[split]};out={'n':len(ids),'arms':{},'pairs':{}}
  for arm in ['base','run_a','run_b']:
   generations=[r for r in rows(E/f'generations_{arm}.jsonl') if r['id'] in ids];assert len(generations)==len(ids)
   scores=[r['verdict'].get('score') for r in judgments if r['split']==split and r['kind']=='content' and r['arm']==arm]
   valid=[s for s in scores if s is not None]
   out['arms'][arm]={'format_rate':sum(r['format_ok'] for r in generations)/len(ids),'content_mean_valid':sum(valid)/len(valid) if valid else None,'content_invalid':len(scores)-len(valid),'content_attempted':len(scores),'truncated_outputs':sum(r['finish_reason']!='stop' for r in generations),'mean_seconds':sum(r['seconds'] for r in generations)/len(ids)}
  for left,right in [('run_a','base'),('run_b','base'),('run_b','run_a')]:
   votes=[r for r in judgments if r['split']==split and r['kind']=='pair' and r['comparison']==[left,right]];assert len(votes)==len(ids)
   counts={'wins':0,'losses':0,'ties':0,'invalid':0}
   for r in votes:
    v=r['verdict']
    if v.get('invalid'):counts['invalid']+=1
    elif v['choice']=='TIE':counts['ties']+=1
    elif r['mapping'][v['choice']]==left:counts['wins']+=1
    else:counts['losses']+=1
   out['pairs'][left+'_vs_'+right]={**counts,'denominator':len(ids),'strict_win_rate':counts['wins']/len(ids),'convention':'wins/all attempted rows; ties and invalids stay in denominator; invalid is not a vote'}
  summary[split]=out
 # Select without looking at test results: validation content, format, then simpler initial run.
 def rank(a):
  m=summary['validation']['arms'][a];return (m['content_mean_valid'] if m['content_mean_valid'] is not None else -1,m['format_rate'],a=='run_a')
 selected=max(['run_a','run_b'],key=rank);p=summary['test']['pairs'][selected+'_vs_base']
 assert selected==read('validation_selection.json')['payload']['selected_adapter']
 week={'rubric_score_tuned':summary['test']['arms'][selected]['content_mean_valid'],'rubric_score_base':summary['test']['arms']['base']['content_mean_valid'],'win_rate':f"{p['wins']}/{p['denominator']}",'wins':p['wins'],'losses':p['losses'],'ties':p['ties'],'invalid_judgments':p['invalid'],'denominator_and_order_protocol':'seed 314159, blind randomized position, strict wins/all attempted rows; content means over valid scores with invalid count separately disclosed','judge_model':'mlx-community/Qwen3-4B-Instruct-2507-4bit @ 50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b; separate larger model than 1.5B Analyst; shared teacher identity and calibration limitations disclosed'}
 assert all(v is not None for v in week.values()),'Missing valid judge scores: preserve evidence and revise protocol explicitly'
 freeze_record(E/'stage3_summary.json',{'summary':summary,'selected_adapter':selected,'selection_rule':'validation content then format then initial run; test not used for selection','WEEK3_RESULTS':week,'limitations':'Single seed, small synthetic/teacher-derived dataset, repeated frozen comparisons. Teacher shares judge weights; scores are not ground truth. M1 MLX affine 4-bit QLoRA differs from CUDA NF4. OOD prediction: unfamiliar product evidence may prompt familiar but unsupported component names.'})
 selected_rows=[r for r in rows(E/f'generations_{selected}.jsonl') if r['split']=='test']
 (E/'stage3_outputs.json').write_text(json.dumps({'rows':[{'id':r['id'],'input':r['prompt'],'reference':r['reference'],'output':r['output'],'adapter_sha256':r['adapter_sha256']} for r in selected_rows],'dataset_card':read('dataset_card_v1.json')['payload'],'comparison':week},indent=2))
 print(json.dumps({'selected':selected,'results':week,'summary':summary},indent=2))
if __name__=='__main__':main()
