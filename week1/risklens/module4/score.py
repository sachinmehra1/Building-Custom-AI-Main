"""Score fixed saved outputs and apply unchanged thresholds; never generates answers."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import json,sys
from pathlib import Path
import numpy as np,torch
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent));from course_support import freeze_record,format_ok

def read(p):return json.loads(p.read_text())
def main():
 torch.set_num_threads(1)
 from sentence_transformers import SentenceTransformer
 E=R/'evidence';g=read(E/'gate_v1.json')['payload'];test=read(R.parent/'module3/evidence/test_frozen_v1.json')['payload']['rows'];arms=['stage3_control','fp16_reference','q8','q4'];rows={a:[json.loads(x) for x in (E/f'{a}_requests.jsonl').read_text().splitlines()] for a in arms}
 for a,v in rows.items():
  assert len(v)==50 and [(x['repeat'],x['id']) for x in v]==[(k,r['id']) for k in range(2) for r in test]
  assert all(x['format_ok']==format_ok(x['output']) for x in v)
 ident=g['quality']['embedding_identity'];path=R.parent/'module2/model_cache'/('models--'+ident['id'].replace('/','--'))/'snapshots'/ident['revision'];model=SentenceTransformer(str(path),device='cpu',local_files_only=True);model.max_seq_length=512
 reference_lengths=[len(model.tokenizer(r['output'],truncation=False)['input_ids']) for r in test]
 targets=model.encode([r['output'] for r in test],normalize_embeddings=True,show_progress_bar=False)
 results={};details=[]
 for a,v in rows.items():
  q=v[:25];lengths=[len(model.tokenizer(x['output'],truncation=False)['input_ids']) for x in q];vec=model.encode([x['output'] for x in q],normalize_embeddings=True,show_progress_bar=False);cos=np.sum(vec*targets,axis=1)
  cos=np.array([0 if x['error'] else float(c) for x,c in zip(q,cos)])
  success=[x for x in v if not x['error']];times=np.array([x['seconds'] for x in success]);runtime=read(E/f'{a}_runtime.json')['payload'];tensor=runtime['inventory']['tensor_bytes'];files=runtime['inventory']['files'];disk=sum(x['bytes'] for x in files.values())
  if a=='stage3_control':disk+=sum(p.stat().st_size for p in (R.parent/'module3/adapters/run_b').glob('*') if p.is_file() and not p.name.startswith('0000'))
  results[a]={'format_rate':sum(x['format_ok'] and not x['error'] for x in q)/25,'content_mean_cosine':float(cos.mean()),'content_embedding_truncations':sum(n>512 for n in lengths),'quality_truncated_generations':sum(x.get('finish_reason')!='stop' for x in q),'benchmark_attempted':50,'benchmark_successes':len(success),'benchmark_errors':50-len(success),'p50_seconds':float(np.percentile(times,50)),'p95_seconds':float(np.percentile(times,95)),'mean_seconds':float(times.mean()),'actual_output_tokens':sum(x['output_tokens'] for x in success),'tokens_per_second':sum(x['output_tokens'] for x in success)/float(times.sum()),'hours_per_1000_reports':float(times.mean())*1000/3600,'cost_usd_per_1000_reports':float(times.mean())*1000/3600*g['benchmark']['hourly_price_usd'],'tensor_bytes':tensor,'artifact_bytes':disk,'postload_active_device_bytes':runtime['inventory']['postload_active_device_bytes'],'max_request_peak_device_bytes':max(x['peak_device_bytes'] for x in v),'input_tokens_range':[min(x['input_tokens'] for x in success),max(x['input_tokens'] for x in success)],'output_tokens_range':[min(x['output_tokens'] for x in success),max(x['output_tokens'] for x in success)],'repeat_output_changes':sum(x['output']!=y['output'] for x,y in zip(v[:25],v[25:]))}
  details.extend({'arm':a,'id':x['id'],'format_ok':x['format_ok'],'content_cosine':float(c),'embedding_tokens_before_truncation':n,'error':x['error']} for x,c,n in zip(q,cos,lengths))
 for a,m in results.items():m['compression_ratio_tensor']=results['fp16_reference']['tensor_bytes']/m['tensor_bytes']
 comparisons={}
 for a in ['q8','q4']:
  checks=[]
  for ref in ['stage3_control','fp16_reference']:
   fd=(results[ref]['format_rate']-results[a]['format_rate'])*100;cd=results[ref]['content_mean_cosine']-results[a]['content_mean_cosine'];checks.append({'reference':ref,'format_drop_percentage_points':fd,'format_limit':g['quality']['format_drop_max_percentage_points'],'content_drop_mean_cosine':cd,'content_limit':g['quality']['content_drop_max_mean_cosine'],'passed':fd<=4+1e-9 and cd<=.03+1e-9})
  comparisons[a]={'checks':checks,'passed':all(x['passed'] for x in checks) and results[a]['benchmark_errors']==0,'smaller_than_fp16':results[a]['tensor_bytes']<results['fp16_reference']['tensor_bytes']}
 selected=next((a for a in ['q4','q8'] if comparisons[a]['passed'] and comparisons[a]['smaller_than_fp16']),'stage3_control')
 freeze_record(E/'results_v1.json',{'gate_sha256':read(E/'gate_v1.json')['sha256'],'quality_sample_size':25,'quality_repeat_used':0,'reference_embedding_truncations':sum(n>512 for n in reference_lengths),'results':results,'answer_level':details,'comparisons':comparisons,'selected_arm':selected,'decision':'Apply original intended q4, then q8 preference if passing and smaller; otherwise retain measured Stage3 control. No thresholds changed.','limitations':'Cosine proxy is not factual correctness; repeated frozen tests, 25 review-only examples, serial 50-request p95, no concurrency/co-residency claim. Reconstructed FP16 inherits original 4-bit base error. Zero rental excludes ownership/electricity/labour.'})
 print(json.dumps({'results':results,'comparisons':comparisons,'selected':selected},indent=2))
if __name__=='__main__':main()
