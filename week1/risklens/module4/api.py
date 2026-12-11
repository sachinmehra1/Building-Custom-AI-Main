"""Load the explicitly selected measured Analyst. Never silently train or convert."""
import json,sys,os,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent))
from course_support import make_input
_model=None;_tok=None
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def load_selected():
 import mlx.core as mx
 from mlx_lm import load
 s=json.loads((R/'evidence/results_v1.json').read_text())['payload'];arm=s['selected_arm']
 g=json.loads((R/'evidence/gate_v1.json').read_text())['payload'];b=g['stage3']['base'];base=R.parent/'module2/model_cache'/('models--'+b['id'].replace('/','--'))/'snapshots'/b['revision'];adapter=R.parent/'module3/adapters/run_b'
 assert hashlib.sha256((adapter/'adapters.safetensors').read_bytes()).hexdigest()==g['stage3']['adapter_sha256']
 if arm=='stage3_control':path=base;adapt=str(adapter)
 else:
  default_root=R/'artifacts'
  if not default_root.exists():default_root=Path(json.loads((R/'evidence/artifact_storage.json').read_text())['location'])
  path=Path(os.environ.get('RISKLENS_M4_ARTIFACTS',str(default_root)))/arm;adapt=None
 if not path.exists():raise FileNotFoundError('Selected artifact missing. Mount recorded external storage or reproduce exact conversion; do not substitute an unmeasured model.')
 manifest=json.loads((R/'evidence'/f'{arm}_runtime.json').read_text())['payload']['inventory']['files']
 for name,entry in manifest.items():
  assert sha(path/name)==entry['sha256'],f'Artifact mismatch: {name}'
 mx.random.seed(42);mx.set_memory_limit(5*1024**3);mx.set_cache_limit(128*1024**2)
 model,tok=load(str(path),adapter_path=adapt);model.eval();return model,tok,arm

def analyst_report(defect_note,evidence):
 global _model,_tok
 from mlx_lm import generate
 from mlx_lm.sample_utils import make_sampler
 if _model is None:_model,_tok,_=load_selected()
 prompt=_tok.apply_chat_template([{'role':'user','content':make_input(defect_note,evidence)}],tokenize=False,add_generation_prompt=True)
 return generate(_model,_tok,prompt,max_tokens=384,sampler=make_sampler(temp=0),verbose=False)
