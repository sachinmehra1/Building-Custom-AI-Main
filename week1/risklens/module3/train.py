"""Explicit TRAIN only; inspect real MLX completion masks before running."""
import sys,json,hashlib
from pathlib import Path
from importlib.metadata import version
from runtime import R,E,read,model_path,identity,utc

def prepare():
 from transformers import AutoTokenizer
 from mlx_lm.tuner.datasets import ChatDataset
 from course_support import freeze_record
 import yaml
 tokenizer=AutoTokenizer.from_pretrained(str(model_path('generator')),local_files_only=True)
 rows=[json.loads(s) for s in (R/'data/train.jsonl').read_text().splitlines()]
 ds=ChatDataset(rows,tokenizer,mask_prompt=True)
 pairs=[ds.process(r) for r in rows];maximum=max(len(t) for t,o in pairs)
 limit=((maximum+127)//128)*128;assert limit<=2048
 inspection=[]
 for i,(tokens,offset) in enumerate(pairs):
  assert 0<offset<len(tokens)
  report=tokenizer.decode(tokens[offset:]);assert '**Recommended action:**' in report
  inspection.append({'row':i,'total_tokens':len(tokens),'ignored_prompt_tokens':offset,'supervised_tokens':len(tokens)-offset})
 freeze_record(E/'label_inspection_v1.json',{'all_rows':inspection,'first_prompt':tokenizer.decode(pairs[0][0][:pairs[0][1]]),'first_supervised_report':tokenizer.decode(pairs[0][0][pairs[0][1]:]),'max_seq_length':limit,'method':'Installed MLX ChatDataset mask_prompt offset; loss ignores positions before offset. All complete reports fit; no truncation.'})
 base={'model':str(model_path('generator')),'train':True,'fine_tune_type':'lora','optimizer':'adam','data':str(R/'data'),'seed':42,'num_layers':8,'batch_size':1,'iters':len(rows),'val_batches':10,'learning_rate':.0002,'steps_per_report':1,'steps_per_eval':len(rows),'save_every':len(rows),'max_seq_length':limit,'grad_checkpoint':True,'grad_accumulation_steps':1,'lora_parameters':{'rank':8,'dropout':0.0,'scale':16.0},'mask_prompt':True}
 for arm,lr in [('run_a',.0002),('run_b',.0001)]:
  config={**base,'learning_rate':lr,'adapter_path':str(R/'adapters'/arm)}
  freeze_record(E/f'{arm}_plan.json',{'configuration':config,'base_identity':identity('generator'),'data_sha256':hashlib.sha256((E/'data_v1.json').read_bytes()).hexdigest(),'planned_epochs':1,'versions':{p:version(p) for p in ['mlx','mlx-lm','transformers']},'quantization':json.loads((model_path('generator')/'config.json').read_text())['quantization'],'ablation':'learning_rate only; same seed, data, steps, rank, module selection, sequence limit'})
  (R/f'{arm}.yaml').write_text(yaml.safe_dump(config))
 print('Prepared configurations; commit and publish frozen data BEFORE training.',len(rows),limit)
def run(arm):
 assert arm in ['run_a','run_b'];assert not (R/'adapters'/arm).exists(),'Do not overwrite a previous adapter'
 import subprocess
 result=subprocess.run([sys.executable,'-m','mlx_lm.lora','--config',str(R/f'{arm}.yaml')])
 (E/f'{arm}_completion.json').write_text(json.dumps({'exit_code':result.returncode,'completed_utc':utc(),'adapter_exists':(R/'adapters'/arm/'adapters.safetensors').exists()}))
 if result.returncode:raise SystemExit(result.returncode)
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 else:run(sys.argv[1])
