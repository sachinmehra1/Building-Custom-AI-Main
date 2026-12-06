"""Download official course checkpoint for an explicitly separate dev study."""
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download
import json
root=Path(__file__).resolve().parent
model='HuggingFaceTB/SmolVLM2-2.2B-Instruct'
p=root/'evidence/model_identity_2_2b.json'
revision=json.loads(p.read_text())['revision'] if p.exists() else HfApi().model_info(model).sha
snapshot_download(model,revision=revision,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'],cache_dir=str(root/'model_cache'))
p.write_text(json.dumps({'model_id':model,'revision':revision,'license':'apache-2.0','rationale':'Official course checkpoint. Separate development study motivated by observed JSON compliance and exemplar-copying failures of the 500M model; test set remains unopened.'},indent=2))
print(model,revision)
