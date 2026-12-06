"""Pinned local runtime; LOAD never trains; each arm starts from a clean base."""
import json,sys,time,hashlib,platform
from pathlib import Path
from datetime import datetime,timezone
R=Path(__file__).resolve().parent;E=R/'evidence';sys.path.insert(0,str(R.parent))
from course_support import format_ok

def read(name):return json.loads((E/name).read_text())
def identity(role):return json.loads((R.parent/'module2/evidence/model_identities.json').read_text())[role]
def model_path(role):
 m=identity(role);cache=R.parent/'module2/model_cache';path=cache/('models--'+m['id'].replace('/','--'))/'snapshots'/m['revision']
 if not (path/'config.json').exists():
  from huggingface_hub import snapshot_download
  path=Path(snapshot_download(repo_id=m['id'],revision=m['revision'],cache_dir=str(cache)))
 return path
def utc():return datetime.now(timezone.utc).isoformat()
class Model:
 def __init__(self,arm):
  import mlx.core as mx
  from mlx_lm import load,stream_generate
  from mlx_lm.sample_utils import make_sampler
  self.mx=mx;mx.random.seed(42);mx.set_memory_limit(5*1024**3);mx.set_cache_limit(128*1024**2)
  self.arm=arm;role='judge' if arm=='judge' else 'generator';self.identity=identity(role)
  adapter=None if arm in ['base','judge'] else R/'adapters'/arm
  if adapter:assert (adapter/'adapters.safetensors').exists(),'LOAD requires actual saved adapter; no implicit training'
  self.model,self.tokenizer=load(str(model_path(role)),adapter_path=str(adapter) if adapter else None)
  self.model.eval();self.stream=stream_generate;self.sampler=make_sampler(temp=0)
  self.adapter_sha256=hashlib.sha256((adapter/'adapters.safetensors').read_bytes()).hexdigest() if adapter else None
 def call(self,prompt,max_tokens=384):
  rendered=self.tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
  self.mx.synchronize();start=time.perf_counter();parts=[];last=None
  for last in self.stream(self.model,self.tokenizer,rendered,max_tokens=max_tokens,sampler=self.sampler):parts.append(last.text)
  self.mx.synchronize();assert last
  return {'output':''.join(parts).strip(),'prompt':prompt,'rendered_prompt':rendered,'seconds':time.perf_counter()-start,'prompt_tokens':last.prompt_tokens,'generation_tokens':last.generation_tokens,'finish_reason':last.finish_reason,'peak_memory_gb':last.peak_memory,'model':self.identity,'arm':self.arm,'adapter_sha256':self.adapter_sha256,'recorded_utc':utc()}
def generate(arm):
 data=read('data_v1.json')['payload'];dest=E/f'generations_{arm}.jsonl'
 done={json.loads(s)['id'] for s in dest.read_text().splitlines()} if dest.exists() else set()
 lm=Model(arm)
 with dest.open('a') as f:
  for split in ['validation','test']:
   for row in data[split]:
    if row['id'] in done:continue
    result=lm.call(row['input']);record={**result,'id':row['id'],'split':split,'reference':row['output'],'format_ok':format_ok(result['output'])}
    f.write(json.dumps(record)+'\n');f.flush();print(arm,split,row['id'],record['format_ok'],round(result['seconds'],1),flush=True)
if __name__=='__main__':generate(sys.argv[1])
