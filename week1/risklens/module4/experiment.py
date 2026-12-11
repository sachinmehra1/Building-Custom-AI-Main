"""Real sequential conversion and inference under immutable gate_v1; no training."""
import os,sys,json,time,hashlib,platform,subprocess,traceback
from pathlib import Path
from datetime import datetime,timezone
R=Path(__file__).resolve().parent;E=R/'evidence';A=R/'artifacts';sys.path.insert(0,str(R.parent))
from course_support import freeze_record,format_ok,stable_hash

def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def gate():
 g=read(E/'gate_v1.json');assert stable_hash(g['payload'])==g['sha256'];return g['payload']
def paths():
 g=gate();b=g['stage3']['base'];base=R.parent/'module2/model_cache'/('models--'+b['id'].replace('/','--'))/'snapshots'/b['revision'];adapter=R.parent/'module3/adapters/run_b'
 assert sha(adapter/'adapters.safetensors')==g['stage3']['adapter_sha256'];assert sha(R.parent/'module3/evidence/test_frozen_v1.json')==g['stage3']['test_file_sha256'];return base,adapter

def setup():
 import mlx.core as mx
 mx.random.seed(42);mx.set_memory_limit(5*1024**3);mx.set_cache_limit(128*1024**2);return mx

def inventory(model,path):
 from mlx.utils import tree_flatten
 params=tree_flatten(model.parameters());dtypes={}
 for k,v in params:dtypes[str(v.dtype)]=dtypes.get(str(v.dtype),0)+v.nbytes
 return {'tensor_bytes':sum(v.nbytes for _,v in params),'tensor_dtype_bytes':dtypes,'files':{str(p.relative_to(path)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in path.glob('*') if p.is_file()},'adapter_modules':sum(hasattr(m,'lora_a') for _,m in model.named_modules())}

def convert(arm):
 mx=setup();from mlx_lm.utils import load,save,dequantize_model
 from mlx.utils import tree_flatten,tree_unflatten,tree_map
 base,adapter=paths();out=A/arm;assert not out.exists(),'Preserve completed/failed artifact; use explicit recovery, never overwrite'
 A.mkdir(exist_ok=True)
 if arm=='fp16_reference':
  model,tok,config=load(str(base),adapter_path=str(adapter),return_config=True)
  folded=[];proof=[]
  for name,module in model.named_modules():
   if hasattr(module,'fuse'):
    delta=module.scale*(module.lora_b.T@module.lora_a.T)
    norm=float(mx.linalg.norm(delta.astype(mx.float32)).item());assert norm>0
    proof.append({'module':name,'update_l2':norm});folded.append((name,module.fuse(dequantize=True)))
  assert proof
  model.update_modules(tree_unflatten(folded));model=dequantize_model(model)
  model.update(tree_map(lambda x:x.astype(mx.float16) if mx.issubdtype(x.dtype,mx.floating) else x,model.parameters()))
  mx.eval(model.parameters());assert all(v.dtype==mx.float16 for _,v in tree_flatten(model.parameters()))
  config.pop('quantization',None);config.pop('quantization_config',None);config['torch_dtype']='float16'
  save(out,str(base),model,tok,config,donate_model=False)
  freeze_record(E/'fold_proof.json',{'adapter_sha256':sha(adapter/'adapters.safetensors'),'updates':proof,'route':'dequantize existing trained base, fold active adapter, cast all model parameters FP16; not recovery of publisher full precision'})
 else:
  from mlx_lm.convert import convert as quantize
  bits={'q8':8,'q4':4}[arm]
  quantize(str(A/'fp16_reference'),str(out),quantize=True,q_group_size=64,q_bits=bits,q_mode='affine',dtype='float16')
  model,tok,config=load(str(out),return_config=True)
 model.eval();mx.eval(model.parameters());info=inventory(model,out);assert info['adapter_modules']==0
 freeze_record(E/f'{arm}_artifact.json',{'created':utc(),'gate_sha256':read(E/'gate_v1.json')['sha256'],'parent':str(base) if arm=='fp16_reference' else read(E/'fp16_reference_artifact.json')['sha256'],'original_adapter_sha256':sha(adapter/'adapters.safetensors'),'configuration':config,**info})
 print(arm,info['tensor_bytes'],info['tensor_dtype_bytes'],flush=True)

def evaluate(arm):
 if arm!='stage3_control':
  while not (E/'artifact_storage.json').exists():time.sleep(5)
 mx=setup();from mlx_lm import load,stream_generate
 from mlx_lm.sample_utils import make_sampler
 base,adapter=paths();path=base if arm=='stage3_control' else A/arm
 model,tok=load(str(path),adapter_path=str(adapter) if arm=='stage3_control' else None);model.eval();mx.eval(model.parameters())
 info=inventory(model,path)
 if arm=='stage3_control':assert info['adapter_modules']>0
 else:
  assert info['adapter_modules']==0
  assert info['files']==read(E/f'{arm}_artifact.json')['payload']['files']
 mx.clear_cache();mx.synchronize();info['postload_active_device_bytes']=mx.get_active_memory()
 freeze_record(E/f'{arm}_runtime.json',{'arm':arm,'inventory':info,'platform':platform.platform(),'machine':platform.machine(),'device':mx.device_info(),'mlx_version':mx.__version__,'adapter_sha256':sha(adapter/'adapters.safetensors'),'gate_sha256':read(E/'gate_v1.json')['sha256']})
 data=read(R.parent/'module3/evidence/data_v1.json')['payload'];sampler=make_sampler(temp=0)
 def call(row):
  mx.synchronize();mx.reset_peak_memory();start=time.perf_counter();parts=[];last=None
  try:
   prompt=tok.apply_chat_template([{'role':'user','content':row['input']}],tokenize=False,add_generation_prompt=True)
   for last in stream_generate(model,tok,prompt,max_tokens=384,sampler=sampler):parts.append(last.text)
   mx.synchronize();elapsed=time.perf_counter()-start;assert last
   return {'id':row['id'],'output':''.join(parts).strip(),'seconds':elapsed,'input_tokens':last.prompt_tokens,'output_tokens':last.generation_tokens,'finish_reason':last.finish_reason,'peak_device_bytes':mx.get_peak_memory(),'error':None}
  except Exception as e:
   mx.synchronize();return {'id':row['id'],'output':''.join(parts),'seconds':time.perf_counter()-start,'error':repr(e),'traceback':traceback.format_exc(),'output_tokens':0,'peak_device_bytes':mx.get_peak_memory()}
 dest=E/f'{arm}_requests.jsonl';assert not dest.exists(),'Preserve run; no implicit regenerated responses'
 warm=call(data['validation'][0]);freeze_record(E/f'{arm}_warmup.json',warm);assert warm['error'] is None
 with dest.open('x') as f:
  for repeat in range(2):
   for row in data['test']:
    out=call(row);out.update({'arm':arm,'repeat':repeat,'recorded_utc':utc(),'format_ok':format_ok(out['output'])})
    f.write(json.dumps(out)+'\n');f.flush();print(arm,repeat,row['id'],round(out['seconds'],2),out['format_ok'],out['error'],flush=True)

def pipeline():
 actions=[('convert',a) for a in ['fp16_reference','q8','q4']]+[('evaluate',a) for a in ['stage3_control','fp16_reference','q8','q4']]
 for action,arm in actions:
  log=E/f'{action}_{arm}.log';print('START',action,arm,utc(),flush=True)
  with log.open('a') as f:p=subprocess.run([sys.executable,__file__,action,arm],stdout=f,stderr=subprocess.STDOUT)
  print('EXIT',p.returncode,action,arm,flush=True)
  if p.returncode:raise SystemExit(p.returncode)
if __name__=='__main__':
 if sys.argv[1]=='pipeline':pipeline()
 elif sys.argv[1]=='convert':convert(sys.argv[2])
 elif sys.argv[1]=='evaluate':evaluate(sys.argv[2])
