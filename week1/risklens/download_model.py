import json,os
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download
root=Path(__file__).resolve().parent
identity_path=root/'evidence/model_identity.json'
existing=json.loads(identity_path.read_text()) if identity_path.exists() else None
model=existing['model_id'] if existing else 'HuggingFaceTB/SmolVLM2-2.2B-Instruct'
revision=json.loads(identity_path.read_text())['revision'] if identity_path.exists() else HfApi().model_info(model).sha
snapshot_download(model,revision=revision,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'],cache_dir=str(root/'model_cache'))
if existing is None:
    identity_path.write_text(json.dumps({'model_id':model,'revision':revision,'license':'apache-2.0','rationale':'Official course checkpoint; save this exact revision for reruns.'},indent=2))
print(model,revision)
