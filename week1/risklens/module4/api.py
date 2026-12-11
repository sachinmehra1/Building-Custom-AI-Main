"""Load the explicitly selected measured Analyst. Never silently train or convert."""
import json,sys,os,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent))
from course_support import make_input
_model=None;_tok=None

def load_selected():
 import mlx.core as mx
 from mlx_lm import load
 s=json.loads((R/'evidence/results_v1.json').read_text())['payload'];arm=s['selected_arm']
 g=json.loads((R/'evidence/gate_v1.json').read_text())['payload'];b=g['stage3']['base'];base=R.parent/'module2/model_cache'/('models--'+b['id'].replace('/','--'))/'snapshots'/b['revision'];adapter=R.parent/'module3/adapters/run_b'
 assert hashlib.sha256((adapter/'adapters.safetensors').read_bytes()).hexdigest()==g['stage3']['adapter_sha256']
 if arm=='stage3_control':path=base;adapt=str(adapter)
 else:path=Path(os.environ.get('RISKLENS_M4_ARTIFACTS',str(R/'artifacts')))/arm;adapt=None
 if not path.exists():raise FileNotFoundError('Selected artifact missing. Mount recorded external storage or reproduce exact conversion; do not substitute an unmeasured model.')
 model,tok=load(str(path),adapter_path=adapt);model.eval();return model,tok,arm

def analyst_report(defect_note,evidence):
 global _model,_tok
 from mlx_lm import generate
 from mlx_lm.sample_utils import make_sampler
 if _model is None:_model,_tok,_=load_selected()
 prompt=_tok.apply_chat_template([{'role':'user','content':make_input(defect_note,evidence)}],tokenize=False,add_generation_prompt=True)
 return generate(_model,_tok,prompt,max_tokens=384,sampler=make_sampler(temp=0),verbose=False)
